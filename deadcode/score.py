import argparse
import difflib
import json
import re

CODE_BLOCK_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def to_lines(code):
    lines = (line.rstrip() for line in code.splitlines())
    return [line for line in lines if line]


def score(record, answer):
    code = CODE_BLOCK_RE.findall(answer)
    if not code:
        return {"format_ok": False, "correct": False}

    response = to_lines(code[-1])
    original_code_lines = to_lines(record["code"])

    deleted, other_edits = set(), 0
    matcher = difflib.SequenceMatcher(None, original_code_lines, response, autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "delete":
            deleted.update(range(i1 + 1, i2 + 1))  # 1-based line numbers
        elif op in ("replace", "insert"):
            other_edits += max(i2 - i1, j2 - j1)

    dead = set(record["dead_lines"])
    return {
        "format_ok": True,
        "correct": response == to_lines(record["reference_output"]),
        "copied_input": response == original_code_lines,
        "missed_dead": dead - deleted,
        "deleted_live": deleted - dead,
        "other_edits": other_edits,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--answers", required=True)
    args = parser.parse_args()

    dataset = {item["id"]: item for item in load_jsonl(args.data)}
    answers = load_jsonl(args.answers)

    scores = {}
    for response in answers:
        scores[response["id"]] = score(dataset[response["id"]], response["answer"])

    total = sum(s["correct"] for s in scores.values())
    n = len(scores)
    print(f"exact-match accuracy: {total}/{n} = {total / n:.1%}")

    for key in ("copied_input", "missed_dead", "deleted_live", "other_edits"):
        count = sum(bool(score.get(key)) for score in scores.values())
        print(f" {key}: {count}/{n} = {count / n:.1%}")


if __name__ == "__main__":
    main()
