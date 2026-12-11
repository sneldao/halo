"""Sample chat completions for JSONL prompts with offline vLLM."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


ANALYSIS_OPEN = "<|channel|>analysis<|message|>"
FINAL_OPEN = "<|channel|>final<|message|>"


def parse_harmony(text: str) -> tuple[str, str]:
    """Split a raw Harmony completion into (thinking, content).

    thinking = text between <|channel|>analysis<|message|> and <|end|> ("" if absent).
    content  = text after <|channel|>final<|message|>, trailing <|return|>/<|end|> stripped;
               "" when the final channel never opened (e.g. truncated inside analysis).
    """
    thinking = ""
    if ANALYSIS_OPEN in text:
        after = text.split(ANALYSIS_OPEN, 1)[1]
        thinking = after.split("<|end|>", 1)[0]
    content = ""
    if FINAL_OPEN in text:
        content = text.split(FINAL_OPEN, 1)[1]
        for marker in ("<|return|>", "<|end|>"):
            idx = content.find(marker)
            if idx != -1:
                content = content[:idx]
        content = content.strip()
    return thinking, content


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
    parser.add_argument("--harmony", action="store_true",
                        help="gpt-oss: keep special tokens and split each completion into analysis "
                             "(thinking) + final (content) on Harmony channel markers")
    parser.add_argument("--reasoning-effort", type=str, default=None,
                        help="chat_template_kwargs reasoning_effort for the harmony template "
                             "(e.g. low); requires a template that reads it")
    parser.add_argument("--disable-thinking", action="store_true",
                        help="pass chat_template_kwargs enable_thinking=False "
                             "(e.g. gemma4 non-thinking mode)")
    parser.add_argument("--gpu-memory-utilization", type=float, default=None,
                        help="vLLM gpu_memory_utilization override (e.g. 0.9)")
    args = parser.parse_args()

    import vllm
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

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
    if args.gpu_memory_utilization is not None:
        llm_args["gpu_memory_utilization"] = args.gpu_memory_utilization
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
        skip_special_tokens=not args.harmony,
    )

    chat_kwargs = {}
    template_kwargs = {}
    if args.reasoning_effort:
        template_kwargs["reasoning_effort"] = args.reasoning_effort
    if args.disable_thinking:
        template_kwargs["enable_thinking"] = False
    if template_kwargs:
        chat_kwargs["chat_template_kwargs"] = template_kwargs

    start = time.perf_counter()
    outputs = llm.chat(messages_list, sampling_params, lora_request=lora_request, **chat_kwargs)
    elapsed = time.perf_counter() - start

    result_rows = []
    total_tokens = 0
    for row, output in zip(rows, outputs, strict=True):
        raw_texts = [item.text for item in output.outputs]
        if args.harmony:
            parsed = [parse_harmony(t) for t in raw_texts]
            thinkings = [t for t, _ in parsed]
            completions = [c for _, c in parsed]
        else:
            thinkings = None
            completions = raw_texts
        finish_reasons = [item.finish_reason for item in output.outputs]
        num_tokens = [len(item.token_ids) for item in output.outputs]
        total_tokens += sum(num_tokens)
        result_rows.append(
            {
                **row,
                "completions": completions,
                **({"thinkings": thinkings} if thinkings is not None else {}),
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
                    **({"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}),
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
