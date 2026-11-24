import re

LIVE = 0
TERMINATOR_RE = re.compile(r"(return|raise|break|continue)\b")


def dead(j):
    # The state DEAD@j
    return j


def step(state, symbol):
    level, is_terminator = symbol
    if state != LIVE and level >= state:
        # True means "delete this line"
        return (state, True)
    if is_terminator:
        # False means "keep this line"
        return (dead(level), False)
    return (LIVE, False)


def run(symbols):
    state = LIVE
    states_before, states_after, deleted = [], [], []
    for symbol in symbols:
        states_before.append(state)
        state, delete = step(state, symbol)
        states_after.append(state)
        deleted.append(delete)
    return states_before, states_after, deleted


def line_symbol(line, indent_unit="    "):
    level = 0
    while line.startswith(indent_unit):
        line = line[len(indent_unit):]
        level += 1
    is_terminator = TERMINATOR_RE.match(line) is not None
    return (level, is_terminator)


def label(code, indent_unit="    "):
    lines = code.splitlines()
    symbols = [line_symbol(line, indent_unit) for line in lines[1:]]
    states_before, states_after, deleted = run(symbols)
    kept = [lines[0]] + [line for line, dead in zip(lines[1:], deleted) if not dead]
    return {
        "symbols": symbols,
        "states_before": [LIVE] + states_before,
        "states_after": [LIVE] + states_after,
        "dead_lines": [num for num, dead in enumerate(deleted, start=2) if dead],
        "reference_output": "\n".join(kept) + "\n",
    }


def remove_dead(code, indent_unit="    "):
    return label(code, indent_unit)["reference_output"]
