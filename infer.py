import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


SYSTEM_PROMPT = (
    "你是一名电竞内容编辑，请根据给定的比赛信息生成一段简洁、自然、"
    "像赛事实时战报的中文内容。"
)


def build_prompt(match_info: str) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        "### 指令\n请根据比赛信息生成一段电竞战报。\n\n"
        f"### 输入\n{match_info}\n\n"
        "### 输出\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference with a base model and optional LoRA adapter."
    )
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter_path", default="")
    parser.add_argument(
        "--match_info",
        default="赛事：英雄联盟高校赛；对阵：蓝队 vs 红队；比分：2比1；关键亮点：决胜局大龙团战打出0换3后直接一波结束比赛。",
    )
    parser.add_argument("--max_new_tokens", type=int, default=120)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=dtype,
    )

    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path)

    model.to(device)
    model.eval()

    prompt = build_prompt(args.match_info)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = decoded.split("### 输出", 1)[-1].strip()
    print("\n=== 生成结果 ===\n")
    print(answer)


if __name__ == "__main__":
    main()
