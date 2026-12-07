import os
import json
import torch
import argparse
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from run_model import MODEL, chat_text


def line_end_positions(text, code, offsets):
    start = text.index(code)
    positions, pos = [], start
    for line in code.splitlines():
        end_char = pos + len(line.rstrip()) - 1
        positions.append(next(i for i, (a, b) in enumerate(offsets) if a <= end_char < b))
        pos += len(line) + 1
    return positions


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--out", default="activations")
    parser.add_argument("--if-false-prompt", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--heads", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-per-cell", type=int, default=None,
                        help="only the first this-many problems of each (d, N) cell (default: all)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    cfg = model.config
    n_heads, head_dim = cfg.num_attention_heads, getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)

    captured = {}
    hooks = []
    if args.heads:
        for i, layer in enumerate(model.model.layers):
            def hook(module, inputs, i=i):
                captured[i] = inputs[0][0]
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(hook))

    with open(args.data) as f:
        items = [json.loads(line) for line in f]
    if args.max_per_cell:
        seen = {}
        items = [it for it in items
                 if seen.setdefault((it["params"]["d"], it["params"]["N"]), []).append(1) or
                 len(seen[(it["params"]["d"], it["params"]["N"])]) <= args.max_per_cell]

    for n, item in enumerate(items):
        path = os.path.join(args.out, f"{item['id']}.npz")
        if os.path.exists(path):
            continue
        text = chat_text(tokenizer, item["code"], args.if_false_prompt)
        enc = tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
        positions = line_end_positions(text, item["code"], enc.pop("offset_mapping")[0].tolist())
        with torch.no_grad():
            out = model(**enc.to(model.device), output_hidden_states=True)

        idx = torch.tensor(positions, device=model.device)
        hidden = torch.stack([h[0, idx] for h in out.hidden_states], dim=1)
        saved = {"hidden": hidden.float().cpu().numpy().astype(np.float16)}
        if args.heads:
            heads = torch.stack([captured[i][idx] for i in range(len(model.model.layers))], dim=1)
            saved["heads"] = heads.view(len(positions), -1, n_heads, head_dim).float().cpu().numpy().astype(np.float16)

        dead = set(item["dead_lines"])
        np.savez(path, **saved,
                 states=np.array(item["states_after"]),
                 dead=np.array([num in dead for num in range(1, len(positions) + 1)]),
                 levels=np.array([0] + [s[0] for s in item["symbols"]]),
                 kinds=np.array(["header"] + [str(s[1]) for s in item["symbols"]]),
                 line_positions=np.array(positions),
                 d=item["params"]["d"], N=item["params"]["N"])
        if (n + 1) % 50 == 0:
            print(f"{n + 1}/{len(items)} done")

    for h in hooks:
        h.remove()


if __name__ == "__main__":
    main()
