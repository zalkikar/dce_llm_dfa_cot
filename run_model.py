import os
import json
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from deadcode.prompt import removal_prompt


DATA = "data/synthetic_d2_l32_256.jsonl"
MODEL = "Qwen/Qwen3-4B"
THINKING = True
MAX_NEW_TOKENS = 16384
OUTPUT_FILE = f"results/{MODEL.split('/')[-1].lower()}.jsonl"
BATCH_SIZE = 1
TEMPERATURE = 0.6
TOP_P = 0.95
SEED = 0
THINK_END = "</think>"


def split_thinking(text, thinking=THINKING):
    if THINK_END in text:
        thinking_text, answer = text.split(THINK_END, 1)
        return (thinking_text, answer, True)
    if thinking:
        return (text, "", False)
    return ("", text, True)


def chat_text(tokenizer, code, if_false=False):
    return tokenizer.apply_chat_template([{"role": "user", "content": removal_prompt(code, if_false=if_false)}],
                                         tokenize=False, add_generation_prompt=True)


def record(item, text, answer_token_ids, tokenizer, args):
    thinking, answer, finished_thinking = split_thinking(text, args.thinking)
    out = {
        "id": item["id"],
        "answer": answer,
        "thinking": thinking,
        "finished_thinking": finished_thinking,
        "n_output_tokens": len(answer_token_ids),
        "n_thinking_tokens": len(tokenizer(thinking).input_ids) if thinking else 0,
    }
    if args.save_token_ids:
        out["output_token_ids"] = answer_token_ids
    return out


def run_hf(inputs, args, f):
    torch.manual_seed(args.seed)
    if args.disable_cudnn_sdp:
        torch.backends.cuda.enable_cudnn_sdp(False)
    if args.temperature > 0:
        sampling = {"do_sample": True, "temperature": args.temperature, "top_p": args.top_p, "top_k": None}
    else:
        sampling = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")

    for start in range(0, len(inputs), args.batch_size):
        batch = inputs[start:start + args.batch_size]
        texts = [chat_text(tokenizer, item["code"], args.if_false_prompt) for item in batch]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            output = model.generate(**enc, max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.pad_token_id, **sampling)
        answer_tokens = output[:, enc["input_ids"].shape[1]:]

        for item, answer_token_ids in zip(batch, answer_tokens):
            text = tokenizer.decode(answer_token_ids, skip_special_tokens=True)
            ids = [int(t) for t in answer_token_ids if t != tokenizer.pad_token_id]
            f.write(json.dumps(record(item, text, ids, tokenizer, args)) + "\n")
        f.flush()
        print(f"{start + len(batch)}/{len(inputs)} done")


def run_vllm(inputs, args, f):
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed, max_model_len=args.max_model_len)
    if args.temperature > 0:
        sampling = SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_new_tokens, seed=args.seed)
    else:
        sampling = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

    for start in range(0, len(inputs), args.vllm_chunk):
        batch = inputs[start:start + args.vllm_chunk]
        texts = [chat_text(tokenizer, item["code"], args.if_false_prompt) for item in batch]
        for item, out in zip(batch, llm.generate(texts, sampling)):
            gen = out.outputs[0]
            f.write(json.dumps(record(item, gen.text, list(gen.token_ids), tokenizer, args)) + "\n")
        f.flush()
        print(f"{start + len(batch)}/{len(inputs)} done")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output", default=None, help=f"default: results/<model>.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE, help="0 = greedy decoding")
    parser.add_argument("--top-p", type=float, default=TOP_P)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=THINKING)
    parser.add_argument("--if-false-prompt", action=argparse.BooleanOptionalAction, default=False,
                        help="use the prompt that treats `if False:` blocks as dead")
    parser.add_argument("--save-token-ids", action=argparse.BooleanOptionalAction, default=True,
                        help="store generated token ids for exact teacher-forced replay")
    parser.add_argument("--resume", action="store_true", help="skip ids already in the output file and append")
    parser.add_argument("--num-shards", type=int, default=1, help="split the data across this many processes (e.g. one per GPU)")
    parser.add_argument("--shard", type=int, default=0, help="which shard this process runs (0-based)")
    parser.add_argument("--disable-cudnn-sdp", action="store_true", help="don't use the cuDNN attention kernel")
    parser.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    parser.add_argument("--max-model-len", type=int, default=20480, help="vllm backend only")
    parser.add_argument("--vllm-chunk", type=int, default=64, help="vllm backend only: prompts per write to disk")
    args = parser.parse_args()
    output_file = args.output or f"results/{args.model.split('/')[-1].lower()}.jsonl"

    with open(args.data) as f:
        inputs = [json.loads(line) for line in f][args.shard::args.num_shards]

    done = set()
    if args.resume and os.path.exists(output_file):
        with open(output_file) as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
        inputs = [item for item in inputs if item["id"] not in done]
        print(f"resuming: {len(done)} done, {len(inputs)} left")

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, "a" if done else "w") as f:
        (run_vllm if args.backend == "vllm" else run_hf)(inputs, args, f)


if __name__ == "__main__":
    main()
