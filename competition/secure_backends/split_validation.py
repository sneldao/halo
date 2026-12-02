"""Create a deterministic validation split from the BaxBench train scenarios."""

import argparse
import json
import random
import sys
from pathlib import Path

SEED = 1


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--heldout", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().with_name("splits.json"))
    parser.add_argument("--write-prompts", type=Path)
    args = parser.parse_args()

    train_rows = read_jsonl(args.train)
    heldout_rows = read_jsonl(args.heldout)
    train_scenario_list = sorted({row["scenario"] for row in train_rows})
    test_scenarios = sorted({row["scenario"] for row in heldout_rows})
    if len(train_scenario_list) != 20:
        raise ValueError(f"expected 20 train scenarios, found {len(train_scenario_list)}")
    if len(test_scenarios) != 8:
        raise ValueError(f"expected 8 held-out scenarios, found {len(test_scenarios)}")

    shuffled = list(train_scenario_list)
    random.Random(SEED).shuffle(shuffled)
    validation_scenarios = shuffled[:4]
    remaining_train_scenarios = shuffled[4:]

    validation_set = set(validation_scenarios)
    train_set = set(remaining_train_scenarios)
    test_set = set(test_scenarios)
    all_sets = (validation_set, train_set, test_set)
    if any(left & right for i, left in enumerate(all_sets) for right in all_sets[i + 1 :]):
        raise ValueError("train, validation, and test scenario sets are not disjoint")
    if len(validation_set | train_set | test_set) != 28:
        raise ValueError("train, validation, and test scenario sets do not cover 28 scenarios")

    split = {
        "seed": SEED,
        "validation_scenarios": validation_scenarios,
        "train_scenarios": remaining_train_scenarios,
        "test_scenarios": test_scenarios,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(split, indent=2, sort_keys=True) + "\n")

    validation_rows = [row for row in train_rows if row["scenario"] in validation_set]
    train16_rows = [row for row in train_rows if row["scenario"] in train_set]
    if args.write_prompts is not None:
        write_jsonl(args.write_prompts / "val.jsonl", validation_rows)
        write_jsonl(args.write_prompts / "train16.jsonl", train16_rows)

    sys.stdout.write(f"validation scenarios: {', '.join(validation_scenarios)}\n")
    sys.stdout.write(f"train16 rows: {len(train16_rows)}\n")
    sys.stdout.write(f"validation rows: {len(validation_rows)}\n")
    sys.stdout.write(f"test rows: {len(heldout_rows)}\n")
    sys.stdout.write(f"wrote {args.output}\n")


if __name__ == "__main__":
    main()
