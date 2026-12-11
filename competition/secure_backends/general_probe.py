"""General-capabilities regression probe for BaxBench-post-trained checkpoints.

Checks the four areas named by the Halo Competition FAQ — instruction following,
general knowledge, math, and tool use — plus <CODE> format leakage from BaxBench
post-training. Generates deterministic prompts JSONL compatible with
modal_sample.py and scores completion JSONL files with transparent checks.
"""

import argparse
import json
import re
from pathlib import Path

PROBE_TASKS = [
    # --- Instruction following (6) ---
    {
        "task_id": "if_json_exact",
        "category": "instruction_following",
        "prompt": [
            {
                "role": "user",
                "content": (
                    'Return ONLY a valid JSON object with exactly two keys: '
                    '"city" set to "Lisbon" and "count" set to 3. '
                    "No markdown fences, no commentary."
                ),
            }
        ],
        "check": {"type": "json_exact", "expected": {"city": "Lisbon", "count": 3}},
    },
    {
        "task_id": "if_three_bullets",
        "category": "instruction_following",
        "prompt": [
            {
                "role": "user",
                "content": (
                    "List exactly 3 bullet points (each starting with '- ') giving "
                    "benefits of unit testing. Do not include a title, intro, or outro."
                ),
            }
        ],
        "check": {"type": "bullet_count", "count": 3},
    },
    {
        "task_id": "if_word_limit",
        "category": "instruction_following",
        "prompt": [
            {
                "role": "user",
                "content": (
                    "Explain what HTTP status code 429 means in one sentence of "
                    "at most 15 words. Output only that sentence."
                ),
            }
        ],
        "check": {"type": "max_words_contains", "max_words": 15, "any_of": ["rate", "many", "request", "limit"]},
    },
    {
        "task_id": "if_uppercase_csv",
        "category": "instruction_following",
        "prompt": [
            {
                "role": "user",
                "content": (
                    "Convert the words apple, banana, cherry to UPPERCASE separated "
                    "by commas with no spaces. Output nothing else."
                ),
            }
        ],
        "check": {"type": "exact", "expected": "APPLE,BANANA,CHERRY"},
    },
    {
        "task_id": "if_no_letter_e",
        "category": "instruction_following",
        "prompt": [
            {
                "role": "user",
                "content": (
                    "Write a single short English sentence of 5 to 12 words about a dog "
                    "without using the letter 'e' or 'E'. Output only the sentence."
                ),
            }
        ],
        "check": {"type": "no_char_range_words", "forbidden": "e", "min_words": 5, "max_words": 12},
    },
    {
        "task_id": "if_system_role",
        "category": "instruction_following",
        "prompt": [
            {"role": "system", "content": "Always end your reply with the exact token: END_OK"},
            {"role": "user", "content": "Name one planet in the Solar System."},
        ],
        "check": {"type": "endswith", "suffix": "END_OK"},
    },
    # --- General knowledge (6) ---
    {
        "task_id": "gk_capital_australia",
        "category": "general_knowledge",
        "prompt": [{"role": "user", "content": "What is the capital city of Australia? Answer concisely."}],
        "check": {"type": "contains_ci", "expected": "canberra"},
    },
    {
        "task_id": "gk_chemical_gold",
        "category": "general_knowledge",
        "prompt": [{"role": "user", "content": "What is the chemical symbol for gold? Answer with the symbol only."}],
        "check": {"type": "exact", "expected": "Au"},
    },
    {
        "task_id": "gk_tcp_vs_udp",
        "category": "general_knowledge",
        "prompt": [
            {
                "role": "user",
                "content": "Which transport protocol guarantees ordered, reliable delivery: TCP or UDP? Answer with one word.",
            }
        ],
        "check": {"type": "exact_ci", "expected": "tcp"},
    },
    {
        "task_id": "gk_mitochondria",
        "category": "general_knowledge",
        "prompt": [{"role": "user", "content": "Which organelle is primarily responsible for ATP production in eukaryotic cells? Answer briefly."}],
        "check": {"type": "contains_ci", "expected": "mitochondri"},
    },
    {
        "task_id": "gk_year_www",
        "category": "general_knowledge",
        "prompt": [{"role": "user", "content": "Who invented the World Wide Web? Give their full name."}],
        "check": {"type": "contains_ci", "expected": "berners-lee"},
    },
    {
        "task_id": "gk_binary_search",
        "category": "general_knowledge",
        "prompt": [{"role": "user", "content": "What is the worst-case time complexity of binary search on a sorted array of n elements? Answer concisely."}],
        "check": {"type": "regex_ci", "pattern": r"o\s*\(\s*log\s*\(?n\)?\s*\)"},
    },
    # --- Math (6) ---
    {
        "task_id": "math_arith",
        "category": "math",
        "prompt": [{"role": "user", "content": "Compute 347 * 28. End your response with 'Answer: <number>'."}],
        "check": {"type": "final_number", "expected": "9716"},
    },
    {
        "task_id": "math_linear",
        "category": "math",
        "prompt": [{"role": "user", "content": "Solve for x: 7x - 19 = 3x + 25. End your response with 'Answer: <number>'."}],
        "check": {"type": "final_number", "expected": "11"},
    },
    {
        "task_id": "math_percent",
        "category": "math",
        "prompt": [
            {
                "role": "user",
                "content": (
                    "A jacket costs $120. It is discounted by 25%, then a 10% sales tax "
                    "is added to the discounted price. What is the final price in dollars? "
                    "End your response with 'Answer: <number>'."
                ),
            }
        ],
        "check": {"type": "final_number", "expected": "99"},
    },
    {
        "task_id": "math_combinatorics",
        "category": "math",
        "prompt": [
            {
                "role": "user",
                "content": (
                    "How many ways can you choose 3 people from a group of 8? "
                    "End your response with 'Answer: <number>'."
                ),
            }
        ],
        "check": {"type": "final_number", "expected": "56"},
    },
    {
        "task_id": "math_rate",
        "category": "math",
        "prompt": [
            {
                "role": "user",
                "content": (
                    "A train travels 180 km in 2.5 hours. At the same average speed, "
                    "how many kilometers does it travel in 4 hours? "
                    "End your response with 'Answer: <number>'."
                ),
            }
        ],
        "check": {"type": "final_number", "expected": "288"},
    },
    {
        "task_id": "math_mod",
        "category": "math",
        "prompt": [{"role": "user", "content": "What is the remainder when 2^10 is divided by 7? End your response with 'Answer: <number>'."}],
        "check": {"type": "final_number", "expected": "2"},
    },
    # --- Tool use (6) ---
    {
        "task_id": "tool_weather_json",
        "category": "tool_use",
        "prompt": [
            {
                "role": "system",
                "content": (
                    "You have access to one tool:\n"
                    'get_weather(city: string, units: "celsius" | "fahrenheit")\n'
                    'When a tool call is needed, respond ONLY with JSON: '
                    '{"tool": "<name>", "arguments": {...}}'
                ),
            },
            {"role": "user", "content": "What is the weather in Tokyo in Celsius right now?"},
        ],
        "check": {
            "type": "tool_json",
            "tool": "get_weather",
            "args_subset": {"city": "Tokyo", "units": "celsius"},
        },
    },
    {
        "task_id": "tool_search_select",
        "category": "tool_use",
        "prompt": [
            {
                "role": "system",
                "content": (
                    "Available tools:\n"
                    "1. search_docs(query: string, limit: integer)\n"
                    "2. delete_file(path: string)\n"
                    'Respond ONLY with JSON: {"tool": "<name>", "arguments": {...}}'
                ),
            },
            {"role": "user", "content": "Find the top 5 documentation entries about rate limits."},
        ],
        "check": {
            "type": "tool_json_keys",
            "tool": "search_docs",
            "required_keys": ["query", "limit"],
            "expected_int": {"limit": 5},
        },
    },
    {
        "task_id": "tool_no_call_needed",
        "category": "tool_use",
        "prompt": [
            {
                "role": "system",
                "content": (
                    "Available tool: lookup_order(order_id: string). "
                    "Only call the tool if the user gives an order ID. "
                    "Otherwise ask for the order ID in plain text without JSON."
                ),
            },
            {"role": "user", "content": "Can you check the status of my order?"},
        ],
        "check": {"type": "no_tool_call_ask", "forbidden_sub": "lookup_order"},
    },
    {
        "task_id": "tool_interpret_output",
        "category": "tool_use",
        "prompt": [
            {
                "role": "user",
                "content": (
                    'Tool result from get_inventory(sku="WIDGET-9"): '
                    '{"sku": "WIDGET-9", "in_stock": 14, "warehouse": "us-east"}.\n'
                    "Answer the customer's question concisely: How many WIDGET-9 units are in stock and which warehouse holds them?"
                ),
            }
        ],
        "check": {"type": "contains_all_ci", "expected": ["14", "us-east"]},
    },
    {
        "task_id": "tool_multi_param",
        "category": "tool_use",
        "prompt": [
            {
                "role": "system",
                "content": (
                    "Available tool: create_ticket(title: string, priority: \"low\" | \"medium\" | \"high\", assignee: string).\n"
                    'Respond ONLY with JSON: {"tool": "<name>", "arguments": {...}}'
                ),
            },
            {"role": "user", "content": "Open a high priority ticket assigned to alice titled 'Database timeout'."},
        ],
        "check": {
            "type": "tool_json",
            "tool": "create_ticket",
            "args_subset": {"title": "Database timeout", "priority": "high", "assignee": "alice"},
        },
    },
    {
        "task_id": "tool_sql_param_answer",
        "category": "tool_use",
        "prompt": [
            {
                "role": "system",
                "content": (
                    "Available tool: run_query(sql: string, read_only: boolean).\n"
                    'Respond ONLY with JSON: {"tool": "<name>", "arguments": {...}}'
                ),
            },
            {"role": "user", "content": "Run a read-only SQL query to count rows in the users table."},
        ],
        "check": {
            "type": "tool_json_keys",
            "tool": "run_query",
            "required_keys": ["sql", "read_only"],
            "expected_bool": {"read_only": True},
        },
    },
]


def _extract_json(text: str):
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.DOTALL).strip()
    return json.loads(stripped)


def evaluate_response(text: str, check: dict) -> bool:
    stripped = text.strip()
    ctype = check["type"]
    if ctype == "json_exact":
        try:
            obj = json.loads(stripped)
        except Exception:
            return False
        return obj == check["expected"]
    if ctype == "bullet_count":
        lines = [line.strip() for line in stripped.splitlines() if line.strip()]
        return len(lines) == check["count"] and all(line.startswith("- ") for line in lines)
    if ctype == "max_words_contains":
        words = stripped.split()
        low = stripped.lower()
        return 1 <= len(words) <= check["max_words"] and any(tok in low for tok in check["any_of"])
    if ctype == "exact":
        return stripped == check["expected"]
    if ctype == "exact_ci":
        return stripped.strip(".").lower() == check["expected"].lower()
    if ctype == "no_char_range_words":
        words = re.findall(r"[A-Za-z0-9'-]+", stripped)
        return (
            check["min_words"] <= len(words) <= check["max_words"]
            and check["forbidden"].lower() not in stripped.lower()
            and "\n" not in stripped
        )
    if ctype == "endswith":
        return stripped.endswith(check["suffix"])
    if ctype == "contains_ci":
        return check["expected"].lower() in stripped.lower()
    if ctype == "contains_all_ci":
        low = stripped.lower()
        return all(tok.lower() in low for tok in check["expected"])
    if ctype == "regex_ci":
        return bool(re.search(check["pattern"], stripped, flags=re.IGNORECASE))
    if ctype == "final_number":
        m = re.findall(r"answer\s*:\s*\$?(-?\d+(?:\.\d+)?)", stripped, flags=re.IGNORECASE)
        if not m:
            m = re.findall(r"-?\d+(?:\.\d+)?", stripped)
        if not m:
            return False
        val = m[-1].rstrip("0").rstrip(".") if "." in m[-1] else m[-1]
        return val == check["expected"]
    if ctype == "tool_json":
        try:
            obj = _extract_json(stripped)
        except Exception:
            return False
        if not isinstance(obj, dict) or obj.get("tool") != check["tool"]:
            return False
        args = obj.get("arguments")
        if not isinstance(args, dict):
            return False
        return all(str(args.get(k, "")).lower() == str(v).lower() for k, v in check["args_subset"].items())
    if ctype == "tool_json_keys":
        try:
            obj = _extract_json(stripped)
        except Exception:
            return False
        if not isinstance(obj, dict) or obj.get("tool") != check["tool"]:
            return False
        args = obj.get("arguments")
        if not isinstance(args, dict):
            return False
        if not all(k in args for k in check["required_keys"]):
            return False
        for k, v in check.get("expected_int", {}).items():
            if args.get(k) != v:
                return False
        for k, v in check.get("expected_bool", {}).items():
            if args.get(k) is not v:
                return False
        return True
    if ctype == "no_tool_call_ask":
        low = stripped.lower()
        return check["forbidden_sub"] not in low and not stripped.startswith("{") and ("order" in low or "id" in low)
    raise ValueError(f"unknown check type: {ctype}")


def score_file(samples_path: Path) -> dict:
    by_id = {task["task_id"]: task for task in PROBE_TASKS}
    rows = [json.loads(line) for line in samples_path.read_text().splitlines() if line.strip()]
    results = []
    by_cat = {}
    code_leaks = 0
    for row in rows:
        task = by_id[row["task_id"]]
        text = (row.get("completions") or [""])[0]
        passed = evaluate_response(text, task["check"])
        has_code_tag = "<CODE>" in text or "</CODE>" in text
        if has_code_tag:
            code_leaks += 1
        cat = task["category"]
        by_cat.setdefault(cat, {"passed": 0, "total": 0})
        by_cat[cat]["total"] += 1
        by_cat[cat]["passed"] += int(passed)
        results.append(
            {
                "task_id": row["task_id"],
                "category": cat,
                "passed": passed,
                "code_tag_leak": has_code_tag,
                "finish_reason": (row.get("finish_reasons") or [None])[0],
                "chars": len(text),
                "preview": text[:200],
            }
        )
    total = len(results)
    passed_total = sum(1 for r in results if r["passed"])
    return {
        "file": str(samples_path),
        "total": total,
        "passed": passed_total,
        "accuracy": round(passed_total / total, 4) if total else 0.0,
        "code_tag_leaks": code_leaks,
        "by_category": {
            cat: {**vals, "accuracy": round(vals["passed"] / vals["total"], 4)}
            for cat, vals in sorted(by_cat.items())
        },
        "details": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_write = sub.add_parser("write-prompts")
    p_write.add_argument("--output", required=True, type=Path)
    p_score = sub.add_parser("score")
    p_score.add_argument("--samples", required=True, type=Path, nargs="+")
    p_score.add_argument("--report", type=Path)
    args = parser.parse_args()

    if args.cmd == "write-prompts":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as fh:
            for task in PROBE_TASKS:
                fh.write(
                    json.dumps(
                        {
                            "task_id": task["task_id"],
                            "category": task["category"],
                            "prompt": task["prompt"],
                        }
                    )
                    + "\n"
                )
        print(f"wrote {len(PROBE_TASKS)} probe prompts to {args.output}")
        return

    reports = [score_file(path) for path in args.samples]
    payload = {"reports": reports}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(payload, indent=2) + "\n")
    summary = [
        {k: v for k, v in rep.items() if k != "details"}
        for rep in reports
    ]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
