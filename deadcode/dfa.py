import re

LIVE = 0
TERMINATOR_RE = re.compile(r"(return|raise|break|continue)\b")
IF_FALSE_RE = re.compile(r"if False:\s*$")
PLAIN, TERMINATOR, IF_FALSE = "plain", "terminator", "if_false"


def dead(j):
    # The state DEAD@j
    return j


def step(state, symbol):
    level, kind = symbol
    if state != LIVE and level >= state:
        return (state, True)
    if kind == TERMINATOR:
        return (dead(level), False)
    if kind == IF_FALSE:
        return (dead(level + 1), True)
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
    if TERMINATOR_RE.match(line):
        return (level, TERMINATOR)
    if IF_FALSE_RE.match(line):
        return (level, IF_FALSE)
    return (level, PLAIN)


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
