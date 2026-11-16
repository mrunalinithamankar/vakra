import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

DATA = Path("data/train/capability_1_bi_apis/output")
ROOT = Path("output/cap1_full_baseline")

MODELS = {
    "mini": ("protected.gpt-4.1-mini", "output/tamus_cap1_gpt41mini_address_full/address.json"),
    "gpt41": ("protected.gpt-4.1", "output/tamus_cap1_gpt41_address_full/address.json"),
    "gemini": ("protected.gemini-3.5-flash", "output/tamus_cap1_gemini35flash_address_full/address.json"),
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=[*MODELS, "all"], default="all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--domain", action="append")
    args = parser.parse_args()

    if not DATA.exists():
        sys.exit(f"Missing dataset: {DATA}")

    domains = sorted(p.stem for p in DATA.glob("*.json"))
    if args.domain:
        domains = [d for d in domains if d in args.domain]
    selected = ["mini", "gpt41"] if args.model == "all" else [args.model]

    total = sum(len(json.loads((DATA / f"{d}.json").read_text())) for d in domains)
    print(f"Domains: {len(domains)} | Questions per model: {total}", flush=True)

    for key in selected:
        model, address_source = MODELS[key]
        dest = ROOT / key
        print(f"\nMODEL: {key} ({model})", flush=True)

        for domain in domains:
            result = dest / f"{domain}.json"
            count = len(json.loads((DATA / f"{domain}.json").read_text()))

            if result.exists():
                print(f"SKIP {domain}: result already exists", flush=True)
                continue

            if domain == "address" and Path(address_source).exists():
                print(f"REUSE address: {count} questions", flush=True)
                if not args.dry_run:
                    dest.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(address_source, result)
                continue

            cmd = [
                sys.executable, "benchmark_runner.py",
                "--capability_id", "1",
                "--domain", domain,
                "--provider", "openai",
                "--model", model,
                "--max-iterations", "10",
                "--output", str(dest),
            ]

            print(f"RUN {domain}: {count} questions", flush=True)
            if args.dry_run:
                continue

            dest.mkdir(parents=True, exist_ok=True)
            started = time.monotonic()
            try:
                code = subprocess.call(cmd)
            except KeyboardInterrupt:
                print("\nInterrupted. Rerun the same command to resume.", flush=True)
                return 130

            elapsed = time.monotonic() - started
            print(f"FINISHED {domain}: exit={code}, elapsed={elapsed:.1f}s", flush=True)

            if code != 0 or not result.exists():
                print(f"STOP: {domain} did not finish cleanly. Check {dest / 'run.log'}", flush=True)
                return 1

            try:
                records = json.loads(result.read_text())
                if len(records) != count:
                    print(f"STOP: Expected {count} records, found {len(records)}", flush=True)
                    return 1
                failures = sum(r.get("status") != "success" for r in records)
                print(f"RESULT: {len(records)} questions, {failures} execution failures", flush=True)
            except Exception as exc:
                print(f"STOP: Could not validate results: {exc}", flush=True)
                return 1

    print("\nAll selected domains processed.", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
