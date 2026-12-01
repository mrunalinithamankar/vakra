"""Build a grouped local split from the downloaded Capability 1 training data.

Run from the repository root with python -m scripts.split_capability1_training.
Use --destination to regenerate into a new directory for comparison.
"""

import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
import unicodedata

from environment.configs.generate_task_1_tool_universe_mapping import (
    SELECTION_ONLY_TOOLS,
    SLOT_FILLING_ONLY_TOOLS,
)

SOURCE = Path("data/train/capability_1_bi_apis")
DESTINATION = Path("data/capability1_local_split")
SEED = 42
SIMILARITY = 0.82


def read_records(path):
    return json.loads(path.read_bytes())


def write_json(path, content, *, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(content, stream, ensure_ascii=False,
                  indent=None if compact else 2, separators=(",", ":") if compact else None)
        stream.write("\n")


def index_records(records, domain):
    indexed = {}
    for record in records:
        uid = record["uuid"]
        if uid in indexed or record["domain"] != domain:
            raise ValueError(f"Duplicate UUID or incorrect domain in {domain}: {uid}")
        indexed[uid] = record
    return indexed


def normalized_query(query):
    query = unicodedata.normalize("NFKC", query).casefold()
    query = re.sub(r"\d+(?:[.,]\d+)*", " number ", query)
    return tuple(re.findall(r"\w+", query))


def tool_template(calls, init_args):
    schema = {key: value for key, value in init_args.items() if key != "database_path"}
    labels = {call["label"]: index for index, call in enumerate(calls) if call.get("label")}
    steps = []
    for call in calls[1:]:
        arguments = {}
        for key, value in call["arguments"].items():
            if isinstance(value, str) and value.startswith("$") and value.endswith("$"):
                value = {"step": labels.get(value[1:-1], value)}
            elif key in {"value", "values", "input_1", "input_2", "limit", "n"}:
                value = {"literal": type(value).__name__}
            arguments[key] = value
        steps.append((call["name"], arguments))
    return sha256(json.dumps([schema, steps], sort_keys=True).encode()).hexdigest()


def routing_type(calls):
    for call in calls:
        name = call["name"]
        if name in SELECTION_ONLY_TOOLS or name.startswith("get_"):
            return "selection"
        if name in SLOT_FILLING_ONLY_TOOLS:
            return "slot_filling"
    return "slot_filling"


def inspect_training():
    inputs = {path.stem: path for path in sorted((SOURCE / "input").glob("*.json"))}
    outputs = {path.stem: path for path in sorted((SOURCE / "output").glob("*.json"))}
    if not inputs or inputs.keys() != outputs.keys():
        raise ValueError(f"Missing or unpaired official training files under {SOURCE}")

    questions = {}
    universes = {}
    features = {}
    for domain, path in inputs.items():
        domain_inputs = index_records(read_records(path), domain)
        domain_outputs = index_records(read_records(outputs[domain]), domain)
        if domain_inputs.keys() != domain_outputs.keys() or questions.keys() & domain_inputs.keys():
            raise ValueError(f"Unmatched or repeated training UUIDs in {domain}")
        for uid, question in domain_inputs.items():
            turns = question["dialogue"]["turns"]
            answers = domain_outputs[uid]["output"]
            if len(turns) != 1 or len(answers) != 1 or turns[0]["query"] != answers[0]["query"]:
                raise ValueError(f"Unexpected input and reference pairing for {uid}")
            reference = answers[0]
            if "answer" not in reference:
                raise ValueError(f"Missing reference answer for {uid}")
            calls = reference["sequence"]["tool_call"]
            if not calls or calls[0]["name"] != "initialize_active_data":
                raise ValueError(f"Missing reference initialization for {uid}")
            init_args = dict(calls[0]["arguments"])
            init_args["database_path"] = f"data/databases/{domain}/{domain}.sqlite"
            universes[uid] = {"domain": domain, "server_type": routing_type(calls),
                              "init_args": init_args}
            features[uid] = (normalized_query(turns[0]["query"]), tool_template(calls, init_args))
        questions.update(domain_inputs)
    return inputs, outputs, questions, universes, features


def related_groups(questions, features):
    parents = {uid: uid for uid in questions}
    text_index = {}
    templates = {}
    by_domain = defaultdict(list)

    def root(uid):
        while parents[uid] != uid:
            parents[uid] = parents[parents[uid]]
            uid = parents[uid]
        return uid

    def join(left, right):
        parents[root(left)] = root(right)

    for uid in sorted(questions):
        domain = questions[uid]["domain"]
        tokens, template = features[uid]
        join(uid, text_index.setdefault(tokens, uid))
        join(uid, templates.setdefault((domain, template), uid))
        for other, other_tokens in by_domain[domain]:
            if min(len(tokens), len(other_tokens)) < 5:
                continue
            matcher = SequenceMatcher(None, tokens, other_tokens, autojunk=False)
            if matcher.real_quick_ratio() >= SIMILARITY and matcher.ratio() >= SIMILARITY:
                join(uid, other)
        by_domain[domain].append((uid, tokens))

    groups = defaultdict(list)
    for uid in sorted(questions):
        groups[root(uid)].append(uid)
    return sorted(groups.values())


def choose_validation(questions, groups):
    # Keep cross-domain groups in development so the remaining choices can be
    # stratified independently by domain without splitting any group.
    by_domain = defaultdict(list)
    for group in groups:
        domains = {questions[uid]["domain"] for uid in group}
        if len(domains) == 1:
            by_domain[next(iter(domains))].append(group)
    totals = Counter(question["domain"] for question in questions.values())
    rng = random.Random(SEED)

    # For each domain, enumerate reachable counts with whole groups. Then find
    # the closest global total, minimizing squared deviation from domain quotas.
    states = {0: (0, [])}
    for domain, total in sorted(totals.items()):
        domain_groups = by_domain[domain]
        rng.shuffle(domain_groups)
        choices = {0: []}
        for group in domain_groups:
            for count, selected in list(choices.items()):
                choices.setdefault(count + len(group), selected + group)
        interior = {count: selected for count, selected in choices.items() if 0 < count < total}
        if interior:
            choices = interior
        else:
            choices = {0: []}
        next_states = {}
        for global_count, (cost, selected) in states.items():
            for count, domain_ids in choices.items():
                combined_count = global_count + count
                combined_cost = cost + (5 * count - total) ** 2
                prior = next_states.get(combined_count)
                if prior is None or combined_cost < prior[0]:
                    next_states[combined_count] = combined_cost, selected + domain_ids
        states = next_states

    target = round(len(questions) / 5)
    count = min(states, key=lambda size: (abs(size - target), states[size][0], size))
    return set(states[count][1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    args = parser.parse_args()
    destination = args.destination
    if destination.exists():
        parser.error(f"destination already exists: {destination}")

    inputs, outputs, questions, universes, features = inspect_training()
    groups = related_groups(questions, features)
    validation = choose_validation(questions, groups)
    memberships = {uid: "validation" if uid in validation else "development" for uid in questions}
    counts = {domain: dict.fromkeys(("development", "validation"), 0) for domain in inputs}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".capability1-split-", dir=destination.parent) as temp:
        staged = Path(temp) / "dataset"
        for domain in inputs:
            domain_inputs = read_records(inputs[domain])
            domain_outputs = read_records(outputs[domain])
            for split in ("development", "validation"):
                split_inputs = [record for record in domain_inputs if memberships[record["uuid"]] == split]
                split_outputs = [record for record in domain_outputs if memberships[record["uuid"]] == split]
                counts[domain][split] = len(split_inputs)
                if split_inputs:
                    write_json(staged / split / "input" / f"{domain}.json", split_inputs)
                    write_json(staged / split / "output" / f"{domain}.json", split_outputs, compact=True)

        for split in ("development", "validation"):
            write_json(staged / split / "mcp_tool_universes.json", {
                uid: universes[uid] for uid in sorted(universes) if memberships[uid] == split
            })
        write_json(staged / "manifest.json", {
            "source_root": str(SOURCE),
            "seed": SEED,
            "target_fractions": {"development": 0.8, "validation": 0.2},
            "counts": {"total": len(questions), **dict(Counter(memberships.values()))},
            "domains": {domain: {"total": sum(split_counts.values()), **split_counts}
                        for domain, split_counts in counts.items()},
            "source_files": {
                str(path): sha256(path.read_bytes()).hexdigest()
                for path in [*inputs.values(), *outputs.values()]
            },
            "generated_files": ["manifest.json", *sorted(
                str(path.relative_to(staged)) for path in staged.rglob("*.json")
            )],
            "grouping": {
                "rules": [
                    "Identical normalized question tokens across domains. Unicode NFKC, casefolded, "
                    "punctuation ignored and numbers replaced with a common token.",
                    f"Within-domain token sequence similarity >= {SIMILARITY} for questions with "
                    "at least five tokens each.",
                    "Identical within-domain reference tool-chain templates, preserving initialization "
                    "schema and tool arguments with selected literals and intermediate labels normalized.",
                    "Connected components of the above rules are assigned together.",
                ],
                "groups": [{"split": memberships[group[0]], "uuids": group} for group in groups],
            },
            "limitations": [
                "Relatedness is heuristic. Semantic paraphrases outside these rules may remain undetected.",
                "Cross-domain groups and domains without a feasible validation group stay in development.",
                "The local splits use official training records and do not estimate gated test performance.",
                "MCP mappings provide only reference initialization arguments and route, without answers "
                "or downstream reference tool calls.",
            ],
        })
        staged.rename(destination)
    print(f"Built {destination}: {len(questions) - len(validation)} development, "
          f"{len(validation)} validation across {len(inputs)} domains")


if __name__ == "__main__":
    main()
