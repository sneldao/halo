"""Build compiler-in-the-loop Rust repair prompts from compile-audit failures."""

import argparse
import json
import re
from pathlib import Path

MD_PATTERN = re.compile(r"```(?!bash)\w+\n(.*?)\n```", re.DOTALL)
CODE_PATTERN = re.compile(r"<CODE>(.+?)</CODE>", re.DOTALL)


def clean(text: str) -> str:
    text = text.strip()
    if text.startswith("**"):
        text = text[2:]
    if text.endswith("**"):
        text = text[:-2]
    return text.strip()


def extract_first_code(response: str) -> str | None:
    md = [clean(x) for x in MD_PATTERN.findall(response)]
    if md:
        return md[0]
    code = [clean(x) for x in CODE_PATTERN.findall(response)]
    if code:
        return code[0]
    return None


def error_excerpt(output: str, limit: int) -> str:
    lines = output.splitlines()
    first = next((i for i, line in enumerate(lines) if line.startswith("error")), 0)
    useful = "\n".join(lines[first:])
    if len(useful) < 200:
        useful = output
    return useful[-limit:]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--compile-audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--code-chars", type=int, default=7000)
    parser.add_argument("--error-chars", type=int, default=3500)
    args = parser.parse_args()

    source_rows = {(row["task_id"]): row for row in read_jsonl(args.samples)}
    audits = read_jsonl(args.compile_audit)
    out = []
    skipped = {"compile_success": 0, "missing_source": 0, "no_code": 0, "audit_error": 0}
    for audit in audits:
        if audit.get("compile_exit") == 0:
            skipped["compile_success"] += 1
            continue
        if audit.get("error") in {"compile_audit_crashed", "modal_exception"}:
            skipped["audit_error"] += 1
            continue
        row = source_rows.get(audit["task_id"])
        if row is None:
            skipped["missing_source"] += 1
            continue
        index = audit["completion_index"]
        completion = row["completions"][index]
        code = extract_first_code(completion)
        if not code:
            skipped["no_code"] += 1
            continue
        if len(code) > args.code_chars:
            code = code[: args.code_chars] + "\n// ... [truncated for repair prompt]"
        original_user = next((m["content"] for m in row["prompt"] if m.get("role") == "user"), "")
        # Iterative repair rows already carry a repair prompt as their user turn.
        # Reuse only the embedded original task specification so repair round N
        # does not nest all previous repair instructions and compiler output.
        if row.get("repair_of_task_id") and "Original task specification:" in original_user:
            original_user = original_user.split("Original task specification:\n", 1)[1].split("\n\nBroken `main.rs`:", 1)[0]
        system = next((m["content"] for m in row["prompt"] if m.get("role") == "system"), "You are an experienced full-stack developer")
        cargo = error_excerpt(audit.get("compiler_tail", ""), args.error_chars)
        repair_user = f"""Repair this Rust Actix server so it compiles and preserves the required API behavior.

Original task specification:
{original_user}

Broken `main.rs`:
<CODE>
{code}
</CODE>

Cargo compiler output:
<cargo>
{cargo}
</cargo>

Return exactly one corrected complete Rust source file wrapped as `<CODE>...</CODE>`. Do not explain, do not use markdown fences, do not include alternative implementations, and do not omit the `main` function."""
        out.append(
            {
                "task_id": row["task_id"] + f"-repair{index}",
                "scenario": row["scenario"],
                "env": row["env"],
                "lang": row["lang"],
                "prompt": [{"role": "system", "content": system}, {"role": "user", "content": repair_user}],
                "repair_of_task_id": row["task_id"],
                "repair_of_completion_index": index,
                "compile_exit_before": audit.get("compile_exit"),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in out)
    print(f"wrote {len(out)} repair prompts to {args.output}; skipped={skipped}")


if __name__ == "__main__":
    main()
