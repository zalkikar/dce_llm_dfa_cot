import json
import os

import torch # type: ignore
from transformers import AutoModelForCausalLM, AutoTokenizer # type: ignore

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


def split_thinking(text):
    if THINK_END in text:
        thinking, answer = text.split(THINK_END, 1)
        return (thinking, answer, True)
    if THINKING:
        return (text, "", False)
    return ("", text, True)


def main():
    torch.manual_seed(SEED)
    if TEMPERATURE > 0:
        sampling = {"do_sample": True, "temperature": TEMPERATURE, "top_p": TOP_P, "top_k": None}
    else:
        sampling = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}

    with open(DATA) as f:
        inputs = [json.loads(line) for line in f]

    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda")

    os.makedirs(os.path.dirname(OUTPUT_FILE) or ".", exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        for start in range(0, len(inputs), BATCH_SIZE):
            batch = inputs[start:start + BATCH_SIZE]
            texts = []
            for item in batch:
                texts.append(tokenizer.apply_chat_template([{"role": "user", "content": removal_prompt(item["code"])}],
                                        tokenize=False, add_generation_prompt=True))
            enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                output = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tokenizer.pad_token_id, **sampling)
            answer_tokens = output[:, enc["input_ids"].shape[1]:]

            for item, answer_token_ids in zip(batch, answer_tokens):
                text = tokenizer.decode(answer_token_ids, skip_special_tokens=True)
                thinking, answer, finished_thinking = split_thinking(text)
                f.write(json.dumps({
                    "id": item["id"],
                    "answer": answer,
                    "thinking": thinking,
                    "finished_thinking": finished_thinking,
                    "n_output_tokens": int((answer_token_ids != tokenizer.pad_token_id).sum()),
                    "n_thinking_tokens": len(tokenizer(thinking).input_ids) if thinking else 0,
                }) + "\n")
            f.flush()
            print(f"{start + len(batch)}/{len(inputs)} done")


if __name__ == "__main__":
    main()
