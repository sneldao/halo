"""Sample chat completions for JSONL prompts with offline vLLM."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import vllm
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--lora", type=Path)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--enforce-eager", action="store_true",
                        help="skip torch.compile/CUDA-graph capture (needed for archs whose compile hangs, e.g. mistral3/pixtral on vllm 0.32)")
    parser.add_argument("--limit-mm-images", type=int,
                        help="cap image inputs per prompt; 0 disables multimodal image inputs")
    args = parser.parse_args()

    if args.temperature == 0 and args.n != 1:
        parser.error("greedy sampling (temperature 0) requires --n 1")
    if args.n < 1:
        parser.error("--n must be positive")

    rows = read_jsonl(args.prompts)
    if args.limit is not None:
        rows = rows[: args.limit]
    messages_list = [row["prompt"] for row in rows]

    llm_args = {
        "model": args.model,
        "max_model_len": args.max_model_len,
    }
    if args.revision.lower() not in {"", "none"}:
        llm_args["revision"] = args.revision
    if args.enforce_eager:
        llm_args["enforce_eager"] = True
    if args.limit_mm_images is not None:
        llm_args["limit_mm_per_prompt"] = {"image": args.limit_mm_images}
    lora_request = None
    if args.lora is not None:
        llm_args.update({"enable_lora": True, "max_lora_rank": 64})
        lora_request = LoRARequest("adapter", 1, str(args.lora))
    total_start = time.perf_counter()
    llm = LLM(**llm_args)
    sampling_params = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    start = time.perf_counter()
    outputs = llm.chat(messages_list, sampling_params, lora_request=lora_request)
    elapsed = time.perf_counter() - start

    result_rows = []
    total_tokens = 0
    for row, output in zip(rows, outputs, strict=True):
        completions = [item.text for item in output.outputs]
        finish_reasons = [item.finish_reason for item in output.outputs]
        num_tokens = [len(item.token_ids) for item in output.outputs]
        total_tokens += sum(num_tokens)
        result_rows.append(
            {
                **row,
                "completions": completions,
                "finish_reasons": finish_reasons,
                "num_tokens": num_tokens,
                "sampling": {
                    "model": args.model,
                    "revision": args.revision,
                    "lora": str(args.lora) if args.lora is not None else None,
                    "n": args.n,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "max_tokens": args.max_tokens,
                    "seed": args.seed,
                    "vllm": vllm.__version__,
                },
            }
        )
    write_jsonl_atomic(args.output, result_rows)
    total_elapsed = time.perf_counter() - total_start
    rate = total_tokens / elapsed if elapsed else 0.0
    sys.stderr.write(
        f"wrote {len(result_rows)} rows to {args.output}; total wall time {total_elapsed:.1f}s; "
        f"generation wall time {elapsed:.1f}s; {total_tokens} completion tokens; {rate:.1f} tokens/s\n"
    )


if __name__ == "__main__":
    main()
