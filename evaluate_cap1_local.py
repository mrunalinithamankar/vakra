import csv
import json
import re
from pathlib import Path

REF = Path("data/train/capability_1_bi_apis/output")
OUT = Path("output/cap1_accuracy")
OUT.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "mini_full": Path("output/cap1_full_baseline/mini"),
    "gpt41_full": Path("output/cap1_full_baseline/gpt41"),
    "mini_address": Path("output/tamus_cap1_gpt41mini_address_full"),
    "gpt41_address": Path("output/tamus_cap1_gpt41_address_full"),
}

def normalize(s):
    return re.sub(r"\s+", " ", str(s).casefold()).strip()

def numbers(s):
    pattern = r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\w.])"
    result = []
    for match in re.findall(pattern, str(s)):
        try:
            result.append(float(match.replace(",", "")))
        except ValueError:
            pass
    return result

def compare(expected, actual):
    text = str(actual or "")
    if not text.strip():
        return "incorrect"

    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        vals = numbers(text)
        target = float(expected)
        hits = [v for v in vals if abs(v - target) <= 1e-7 * max(1, abs(target))]
        if not hits:
            return "incorrect"
        if len(vals) == 1:
            return "likely_correct"
        return "review"

    if isinstance(expected, str):
        e = normalize(expected)
        a = normalize(text)
        if a == e:
            return "likely_correct"
        if e and re.search(r"(?<!\w)" + re.escape(e) + r"(?!\w)", a):
            return "review"
        return "incorrect"

    if isinstance(expected, list):
        if not expected:
            if normalize(text) in {"[]", "none", "no results", "empty list", "no records"}:
                return "likely_correct"
            return "review"

        try:
            parsed = json.loads(text)
            if isinstance(parsed, list) and parsed == expected:
                return "likely_correct"
        except (ValueError, TypeError):
            pass

        # Lists embedded in prose require human inspection.
        return "review"

    return "review"

details = []
summary = []

for label, folder in SOURCES.items():
    if not folder.exists():
        continue

    for prediction_file in sorted(folder.glob("*.json")):
        reference_file = REF / prediction_file.name
        if not reference_file.exists():
            continue

        references = {
            item["uuid"]: item
            for item in json.loads(reference_file.read_text())
        }
        predictions = json.loads(prediction_file.read_text())

        counts = {"likely_correct": 0, "review": 0, "incorrect": 0, "execution_failed": 0}
        matched = set()

        for pred in predictions:
            uid = pred.get("uuid")
            if uid not in references:
                continue
            matched.add(uid)
            ref = references[uid]
            expected_turns = ref.get("output", [])
            actual_turns = pred.get("output", [])

            if pred.get("status") != "success":
                verdict = "execution_failed"
            elif not expected_turns or not actual_turns:
                verdict = "review"
            else:
                turn_verdicts = []
                for i, expected_turn in enumerate(expected_turns):
                    if i >= len(actual_turns):
                        turn_verdicts.append("incorrect")
                    else:
                        turn_verdicts.append(compare(
                            expected_turn.get("answer"),
                            actual_turns[i].get("answer")
                        ))
                if "incorrect" in turn_verdicts:
                    verdict = "incorrect"
                elif "review" in turn_verdicts:
                    verdict = "review"
                else:
                    verdict = "likely_correct"

            counts[verdict] += 1
            details.append({
                "model_run": label,
                "domain": prediction_file.stem,
                "uuid": uid,
                "status": pred.get("status", ""),
                "verdict": verdict,
                "question": " | ".join(str(t.get("query", "")) for t in expected_turns),
                "expected": json.dumps([t.get("answer") for t in expected_turns], ensure_ascii=False),
                "predicted": json.dumps([t.get("answer") for t in actual_turns], ensure_ascii=False),
            })

        missing = len(set(references) - matched)
        total = sum(counts.values()) + missing
        summary.append({
            "model_run": label,
            "domain": prediction_file.stem,
            "total": total,
            **counts,
            "missing": missing,
            "likely_correct_pct": round(100 * counts["likely_correct"] / total, 1) if total else 0,
        })

def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

save_csv(OUT / "details.csv", details)
save_csv(OUT / "summary.csv", summary)

print("LOCAL CAPABILITY 1 EVALUATION")
print("=" * 65)

for label in SOURCES:
    group = [r for r in summary if r["model_run"] == label]
    if not group:
        continue
    totals = {key: sum(r[key] for r in group) for key in
              ["total", "likely_correct", "review", "incorrect", "execution_failed", "missing"]}
    print(f"\n{label}: {len(group)} domains, {totals['total']} questions")
    print(f"  Likely correct:    {totals['likely_correct']}")
    print(f"  Needs review:      {totals['review']}")
    print(f"  Incorrect:         {totals['incorrect']}")
    print(f"  Execution failed:  {totals['execution_failed']}")
    print(f"  Missing:           {totals['missing']}")

print(f"\nSaved: {OUT / 'summary.csv'}")
print(f"Saved: {OUT / 'details.csv'}")
print("\nNOTE: Heuristic estimates, NOT official benchmark accuracy.")
print("Review items must be checked before reporting accuracy.")
