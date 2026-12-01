"""Prepare, evaluate, and score the frozen Capability 1 candidate."""

import argparse
import csv
from collections import Counter
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import random
import re

from scripts import run_capability1_cross_domain as batch


BASELINE = Path("output/capability1-first100-answer-audit.pe6XLbY8/question-comparisons.csv")
FEEDBACK = (1, 4, 35, 40, 52, 56, 57, 58, 59, 65, 66, 67, 69, 70, 92, 97)
CONTROLS = (3, 13, 51, 54, 55, 61, 68, 73, 84, 85, 91, 93)
TRANSFER = ("book_publishing_company", "codebase_comments", "coinmarketcap", "food_inspection",
            "mondial_geo", "professional_basketball")
PLAN = "targeted-development.json"


def baseline_rows():
    csv.field_size_limit(32_000_000)
    with BASELINE.open(newline="") as src:
        return {int(row["position"]): row for row in csv.DictReader(src)}


def references(domain):
    path = batch.SPLIT_ROOT / "development" / "output" / f"{domain}.json"
    return {item["uuid"]: item["output"][0] for item in json.loads(path.read_text())}


def stratum(reference):
    names = [call["name"].casefold() for call in reference["sequence"]["tool_call"]]
    if any("sort" in name or "group" in name or "argmax" in name or "argmin" in name for name in names):
        operation = "rank_or_group"
    elif any("aggregate" in name or name.startswith("compute_data_") for name in names):
        operation = "aggregate"
    elif any("filter" in name or name.startswith("select_data_") for name in names):
        operation = "filtered_projection"
    else:
        operation = "other"
    answer = reference["answer"]
    size = ("list_51_plus" if len(answer) > 50 else "list_2_to_50" if len(answer) > 1 else "list_0_or_1"
            ) if isinstance(answer, list) else "scalar"
    return operation, size


def create_selection():
    baseline = baseline_rows()
    seen = {row["uuid"] for row in baseline.values()}
    chosen = [
        {"domain": baseline[pos]["domain"], "uuid": baseline[pos]["uuid"], "cohort": cohort,
         "baseline_position": pos}
        for cohort, positions in (("feedback", FEEDBACK), ("control", CONTROLS)) for pos in positions
    ]
    rng = random.Random(42)
    for domain in TRANSFER:
        groups = {}
        for uid, reference in sorted(references(domain).items()):
            if uid not in seen:
                groups.setdefault(stratum(reference), []).append(uid)
        strata = sorted(groups)
        first = rng.choice(strata)
        other = [item for item in strata if item[0] != first[0]] or [item for item in strata if item != first]
        uid = rng.choice(groups[first])
        second = rng.choice(other) if other else first
        for key, selected in ((first, uid), (second, rng.choice([u for u in groups[second] if u != uid]))):
            chosen.append({"domain": domain, "uuid": selected, "cohort": "transfer",
                           "operation": key[0], "size": key[1]})
    if len(chosen) != 40 or len({item["uuid"] for item in chosen}) != 40:
        raise ValueError("The fixed selection must contain 40 distinct development questions.")
    return {"seed": 42, "questions": chosen, "independent_reference_controls": {
        "false_agreement_outside_batch": {"position": 12, "uuid": baseline[12]["uuid"]},
        "independently_correct_reference_disagreement": {"position": 92, "uuid": baseline[92]["uuid"]},
    }}


def compare(answer, expected):
    """Automatic subset of the original rubric. Route other cases to review."""
    strict = answer == (expected if isinstance(expected, str) else json.dumps(expected, ensure_ascii=False))
    if strict:
        return True, "agreement"
    try:
        actual = json.loads(answer)
    except (ValueError, TypeError):
        actual = answer
    if answer is not None and type(actual) is type(expected) and (
        json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
    ):
        return False, "agreement"
    if isinstance(expected, (int, float)) and not isinstance(expected, bool) and isinstance(actual, (str, int, float)):
        try:
            text = str(actual)
            if "," in text and not re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
                return False, "review"
            a, b = Decimal(text.replace(",", "")), Decimal(str(expected))
            if a.is_finite() and a == b:
                return False, "agreement"
        except InvalidOperation:
            pass
    return False, "review"


def score(freeze, output, selection):
    baseline = baseline_rows()
    by_domain = {domain: references(domain) for domain in {item["domain"] for item in selection}}
    counts = batch.read_ledger(output / "provider-budget.jsonl")
    records = []
    for item in selection:
        domain, uid = item["domain"], item["uuid"]
        checkpoint = output / domain / uid / "checkpoint.json"
        if not checkpoint.exists():
            continue
        result = batch.load_checkpoint(checkpoint, uid)
        cached = baseline.get(item.get("baseline_position"), {})
        expected = by_domain[domain][uid]["answer"]
        turn = result["output"][0] if result.get("output") else {}
        answer = turn.get("answer")
        status = result["status"]
        exact, verdict = compare(answer, expected) if status == "success" else (False, "execution_failure")
        if status == "success" and verdict == "review" and answer == cached.get("generated_answer"):
            saved = cached["stored_reference_verdict"]
            if saved in ("correct", "incorrect"):
                verdict = "agreement" if saved == "correct" else "disagreement"
        diagnostics = result.get("diagnostics", [])
        usage = [event.get("usage") for event in diagnostics
                 if event.get("channel") == "provider" and event.get("phase") == "finish"]
        attempts = counts[f"1:{domain}:{uid}:0"]
        records.append(item | {
            "status": status, "error": result.get("error"), "expected": expected, "answer": answer,
            "strict_exact_match": exact, "content_status": verdict,
            "baseline_content_status": cached.get("stored_reference_verdict"),
            "baseline_independent_status": cached.get("independent_verdict"),
            "baseline_input_tokens": cached.get("input_tokens_reported"),
            "baseline_transport_attempts": cached.get("tamu_attempts"),
            "transport_attempts": attempts, "usage_records": sum(entry is not None for entry in usage),
            "attempts_without_recorded_usage": attempts - sum(entry is not None for entry in usage),
            "input_tokens_reported": sum(entry.get("prompt_tokens", 0) for entry in usage if entry),
            "output_tokens_reported": sum(entry.get("completion_tokens", 0) for entry in usage if entry),
            "runtime_seconds": result.get("duration_s"), "checkpoint": str(checkpoint),
            "bi_tool_sequence": [call["name"] for call in turn.get("sequence", {}).get("tool_call", [])],
            "verified_contract": any(event.get("channel") == "bi_contract" and event.get("status") == "verified"
                                     for event in diagnostics),
            "export_pages_completed": sum(event.get("tool") == "export_list" and event.get("phase") == "finish"
                                          and event.get("status") == "completed" for event in diagnostics),
        })
    groups = {"all": records}
    for group in ("feedback", "control", "transfer"):
        groups[group] = [row for row in records if row["cohort"] == group]
    groups["zero_inference"] = [row for row in records if not row["transport_attempts"]]
    groups["model_assisted_or_attempted"] = [row for row in records if row["transport_attempts"]]
    metrics = {name: {
        "checkpoints": len(rows), "execution_success": sum(row["status"] == "success" for row in rows),
        "strict_exact": sum(row["strict_exact_match"] for row in rows),
        "content_status_counts": Counter(row["content_status"] for row in rows),
        "transport_attempts": sum(row["transport_attempts"] for row in rows),
        "reported_input_tokens": sum(row["input_tokens_reported"] for row in rows),
        "reported_output_tokens": sum(row["output_tokens_reported"] for row in rows),
        "runtime_seconds": sum(row["runtime_seconds"] or 0 for row in rows),
    } for name, rows in groups.items()}
    batch.atomic_json(output / "offline-comparison.json", {
        "freeze": str(freeze), "rubric": "Raw exact match and conservative automatic content checks. "
        "Review other responses using the original human-reviewed equivalence rubric. "
        "Baseline independent adjudications are evidence to revisit, not candidate verdicts.",
        "planned": len(selection), "metrics": metrics, "questions": records,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-selection", action="store_true")
    mode.add_argument("--preflight-only", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--score-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.freeze = args.freeze.resolve()
    if args.prepare_selection:
        with (args.freeze / PLAN).open("x") as file:
            json.dump(create_selection(), file, ensure_ascii=False, indent=2)
            file.write("\n")
        return
    if args.output is None:
        parser.error("--output is required")
    batch.check("sha256sum", "--check", "--quiet", "SHA256SUMS", cwd=args.freeze)
    batch.check("sha256sum", "--check", "--quiet", "-", input=(args.freeze / "candidate-operations.sha256").read_text())
    plan = json.loads((args.freeze / PLAN).read_text())
    selection = plan["questions"]
    context = json.loads((args.freeze / "evaluation-context.json").read_text())
    planned = context["retargeted_batch_size"]
    limit = context["provider_requests_total"]
    if type(planned) is not int or not 1 <= planned <= 40 or len(selection) != planned:
        parser.error("Candidate selection differs from the frozen batch size")
    if (context["provider_requests_per_question"] != batch.QUESTION_LIMIT
            or context["automatic_retries"] != 0 or limit != planned * batch.QUESTION_LIMIT):
        parser.error("Candidate budget differs from the frozen four-attempt policy")
    batch.GLOBAL_LIMIT = limit
    args.through = planned
    args.selection = [(item["domain"], item["uuid"]) for item in selection]
    if not args.score_only:
        batch.run(args)
    if not args.preflight_only:
        score(args.freeze, args.output.resolve(), selection)


if __name__ == "__main__":
    main()
