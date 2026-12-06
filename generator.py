import ast
import json
import random
import argparse
from collections import Counter
from deadcode import dfa, reach_ast
from deadcode.entities.data_class import Line


D_VALUES = [2]
N_VALUES = [32]
REGION_VALUES = [2]


TERMINATOR_KINDS = ("return", "raise", "break", "continue")


MAX_TRIES = 2000
P_NESTING = 0.4
P_DEAD_TERMINATOR = 0.25
P_IF_FALSE = 0.5
MAX_LOCALS = 7
N_TEST_INPUTS = 1000


FUNC_NAMES = [
    "f", "g", "h", "compute", "process", "update", "solve", "combine",
    "helper", "calculate", "transform", "evaluate", "resolve", "adjust", "normalize", "merge",
    "convert", "handle", "apply", "analyze", "select", "refine", "scan", "aggregate",
]
PARAM_NAMES = [
    "size", "limit", "offset", "width", "height", "length", "number", "value",
    "weight", "threshold", "capacity", "factor", "margin", "radius", "budget", "rate",
    "bound", "target", "amount", "quantity", "balance", "duration", "distance", "period",
]
LOCAL_NAMES = [
    "x", "y", "z", "total", "count", "acc", "val", "res",
    "tmp", "score", "delta", "ratio", "diff", "shift", "bonus", "penalty",
    "bias", "extra", "gain", "cost", "stage", "carry", "mark", "peak",
]
LOOP_NAMES = ["i", "j", "k", "m"]


def split(rng, length, parts):
    bounds = [0, *sorted(rng.sample(range(1, length), parts - 1)), length]
    return [b - a for a, b in zip(bounds, bounds[1:])]


def generate_nesting_block(rng, available_length, level, max_level, in_loop):
    constructs = [["if"], ["for"]]
    if available_length >= 4:
        constructs.append(["if", "else"])
    if available_length >= 6:
        constructs.append(["if", "elif", "else"])
    selected_construct = rng.choice(constructs)
    is_in_loop_body = in_loop or selected_construct == ["for"]

    lines = []
    body_sizes = split(rng, available_length - len(selected_construct), len(selected_construct))
    for construct, body_size in zip(selected_construct, body_sizes):
        lines.append(Line(level, construct, in_loop))
        lines += generate_block(rng, body_size, level + 1, max_level, is_in_loop_body)
    return lines


def generate_block(rng, line_count, level, max_level, in_loop):
    lines = []
    while len(lines) < line_count:
        available_space = line_count - len(lines)
        if available_space >= 2 and level < max_level and rng.random() < P_NESTING:
            length = rng.randint(2, available_space)
            lines += generate_nesting_block(rng, length, level, max_level, in_loop)
        else:
            lines.append(Line(level, "plain", in_loop))
    return lines


def make_skeleton(rng, d, N):
    body = generate_block(rng, N - 1, level=1, max_level=d + 1, in_loop=False)
    return body + [Line(1, "return", False)]


def pick_terminator(rng, line):
    return rng.choice(TERMINATOR_KINDS if line.in_loop else ("return", "raise"))


def place_terminators(rng, lines, n_dead_code_blocks):
    starts_daed_code_block, ends_block = [], []
    for i in range(len(lines) - 1):
        if lines[i].kind != "plain":
            continue
        if lines[i + 1].level >= lines[i].level:
            starts_daed_code_block.append(i)
        elif lines[i + 1].level < lines[i].level:
            ends_block.append(i)

    if len(starts_daed_code_block) < n_dead_code_blocks:
        return False
    for i in rng.sample(starts_daed_code_block, n_dead_code_blocks):
        lines[i].kind = pick_terminator(rng, lines[i])
    for i in rng.sample(ends_block, min(len(ends_block), rng.randint(0, 2))):
        lines[i].kind = pick_terminator(rng, lines[i])
    return True

def has_no_else(lines, i):
    level = lines[i].level
    for line in lines[i + 1:]:
        if line.level <= level:
            return not (line.level == level and line.kind in ("elif", "else"))
    return True


def place_if_false(rng, lines, n_if_false):
    candidates = [i for i, line in enumerate(lines) if line.kind == "if" and has_no_else(lines, i)]
    if len(candidates) < n_if_false:
        return False
    for i in rng.sample(candidates, n_if_false):
        lines[i].kind = "if_false"
    return True


def skeleton_symbols(lines):
    def kind(line):
        if line.kind in TERMINATOR_KINDS:
            return dfa.TERMINATOR
        if line.kind == "if_false":
            return dfa.IF_FALSE
        return dfa.PLAIN
    return [(line.level, kind(line)) for line in lines]


def dead_region_causes(symbols, states_before, deleted):
    causes = []
    for i, ((level, kind), state, is_dead) in enumerate(zip(symbols, states_before, deleted)):
        if not is_dead:
            continue
        covered = state != dfa.LIVE and level >= state
        if not covered:
            causes.append("if_false")
        elif i == 0 or not deleted[i - 1]:
            causes.append("terminator")
    return causes


def add_dead_terminators(rng, lines, deleted):
    for line, is_dead_code in zip(lines, deleted):
        if is_dead_code and line.kind == "plain" and rng.random() < P_DEAD_TERMINATOR:
            line.kind = pick_terminator(rng, line)


def fill_the_skeleton(rng, lines):
    params = rng.sample(PARAM_NAMES, rng.randint(1, 3))
    usable_local_variable_names = rng.sample(LOCAL_NAMES, MAX_LOCALS)
    variables_in_use = list(params)
    loop_variables_in_use = {}

    for line in lines:
        loop_variables_in_use = {level: variable_name for level, variable_name in loop_variables_in_use.items() if level < line.level}
        readable_variables = variables_in_use + list(loop_variables_in_use.values())

        if line.kind == "plain":
            if line.level == 1 and usable_local_variable_names and rng.random() < 0.5:
                name = usable_local_variable_names.pop()
                line.text = f"{name} = {random_expression(rng, readable_variables)}"
                variables_in_use.append(name)
            else:
                op = rng.choice(["+=", "-=", "*="])
                target = rng.choice(variables_in_use)
                others = [name for name in readable_variables if name != target]
                expr = random_expression(rng, others) if others else str(rng.randint(2, 10000))
                line.text = f"{target} {op} {expr}"
        elif line.kind in ("if", "elif"):
            line.text = f"{line.kind} {random_condition(rng, readable_variables)}:"
        elif line.kind == "if_false":
            line.text = "if False:"
        elif line.kind == "else":
            line.text = "else:"
        elif line.kind == "for":
            var = rng.choice([variable for variable in LOOP_NAMES if variable not in loop_variables_in_use.values()])
            line.text = f"for {var} in range({random_range(rng, readable_variables)}):"
            loop_variables_in_use[line.level] = var
        elif line.kind == "return":
            line.text = f"return {use_all_variables(rng, variables_in_use)}"
        elif line.kind == "raise":
            line.text = f"raise ValueError({use_all_variables(rng, variables_in_use)})"
        else:
            line.text = line.kind
    return params


def use_all_variables(rng, variables):
    variables = rng.sample(variables, len(variables))
    style = rng.choice(["sum", "mixed", "tuple"] if len(variables) > 1 else ["sum", "mixed"])
    if style == "tuple":
        return ", ".join(variables)
    if style == "sum":
        expr = " + ".join(variables)
    else:
        expr = variables[0]
        for name in variables[1:]:
            expr += f" {rng.choice(['+', '-', '*'])} {name}"
    if rng.random() < 0.3:
        expr += f" + {rng.randint(2, 10000)}"
    return expr


def random_expression(rng, available_variables):
    var = rng.choice(available_variables)
    number = rng.randint(2, 10000)
    options = [f"{number}", f"{var}", f"{var} + {number}", f"{var} - {number}", f"{var} * {number}"]
    others = [variable_name for variable_name in available_variables if variable_name != var]
    if others:
        options.append(f"{var} - {rng.choice(others)}")
    return rng.choice(options)


def random_condition(rng, variables):
    var = rng.choice(variables)
    number = rng.randint(1, 10000)
    return rng.choice([f"{var} > {number}", f"{var} < {number}", f"{var} >= {number}", f"{var} <= {number}", f"{var} == {number}", f"{var} % 2 == 0", f"{var} % 3 == 1"])


def random_range(rng, variables):
    number = rng.randint(2, 5)
    return rng.choice([f"{number}", f"{rng.choice(variables)} % {number}"])


def render(fname, params, lines):
    out = [f"def {fname}({', '.join(params)}):"]
    out += ["    " * line.level + line.text for line in lines]
    return "\n".join(out) + "\n"


def has_redundant_continue(code, at_loop_end=False):
    if isinstance(code, str):
        code = ast.parse(code).body[0].body
    for i, statement in enumerate(code):
        last = i == len(code) - 1
        if isinstance(statement, ast.Continue) and last and at_loop_end:
            return True
        if isinstance(statement, ast.If):
            if (has_redundant_continue(statement.body, last and at_loop_end)
                    or has_redundant_continue(statement.orelse, last and at_loop_end)):
                return True
        if isinstance(statement, ast.For) and has_redundant_continue(statement.body, True):
            return True
    return False

def try_once(rng, depth, line_count, n_dead_code_blocks, n_if_false):
    lines = make_skeleton(rng, depth, line_count)
    if max(line.level for line in lines) != depth + 1:
        return (None, "wrong depth")
    if not place_if_false(rng, lines, n_if_false):
        return (None, "too few spots for if False")
    if not place_terminators(rng, lines, n_dead_code_blocks):
        return (None, "too few spots for terminators")

    symbols = skeleton_symbols(lines)
    states_before, _, deleted = dfa.run(symbols)
    causes = dead_region_causes(symbols, states_before, deleted)
    if causes.count("terminator") != n_dead_code_blocks or causes.count("if_false") != n_if_false:
        return (None, "wrong number of dead code blocks")
    add_dead_terminators(rng, lines, deleted)

    params = fill_the_skeleton(rng, lines)
    function_name = rng.choice(FUNC_NAMES)
    generated_code = render(function_name, params, lines)

    labels = dfa.label(generated_code)
    if labels["dead_lines"] != reach_ast.dead_lines(generated_code):
        return (None, "DFA disagrees with AST")
    try:
        ast.parse(labels["reference_output"])
    except SyntaxError:
        return (None, "empty block after removal")
    if has_redundant_continue(labels["reference_output"]):
        return (None, "redundant continue")

    return {
        "code": generated_code,
        "reference_output": labels["reference_output"],
        "dead_lines": labels["dead_lines"],
        "symbols": labels["symbols"],
        "states_before": labels["states_before"],
        "states_after": labels["states_after"],
        "stats": {
            "n_dead_lines": len(labels["dead_lines"]),
        },
    }, None


def generate_sample(seed, depth, line_count, n_dead_code_blocks, rejections):
    rng = random.Random(seed)
    n_if_false = sum(rng.random() < P_IF_FALSE for _ in range(n_dead_code_blocks)) if depth > 0 else 0
    for _ in range(MAX_TRIES):
        record, reason = try_once(rng, depth, line_count, n_dead_code_blocks - n_if_false, n_if_false)
        if record is not None:
            params = {"d": depth, "N": line_count, "n_regions": n_dead_code_blocks}
            return {"seed": seed, "params": params, **record}
        rejections[reason] += 1
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/generated_samples.jsonl")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--d", type=int, nargs="+", default=D_VALUES, help="nesting depths")
    parser.add_argument("--N", type=int, nargs="+", default=N_VALUES, help="line counts")
    parser.add_argument("--block", type=int, nargs="+", default=REGION_VALUES, help="dead code block")
    parser.add_argument("--p-if-false", type=float, default=P_IF_FALSE,
                        help="chance each dead region is an `if False:` block (0 = terminator regions only)")
    args = parser.parse_args()
    globals()["P_IF_FALSE"] = args.p_if_false

    rejections = Counter()
    records, skipped = [], []
    seed = args.seed
    for depth in args.d:
        for line_count in args.N:
            for dead_code_block_count in args.block:
                for sample_count in range(args.samples):
                    sample = generate_sample(seed, depth, line_count, dead_code_block_count, rejections)
                    seed += 1
                    if sample is None:
                        skipped.append((depth, line_count, dead_code_block_count))
                        break
                    sample_id = f"d{depth}_N{line_count}_r{dead_code_block_count}_{sample_count:03d}"
                    records.append({"id": sample_id, **sample})

    with open(args.output, "w") as f:
        for sample in records:
            f.write(json.dumps(sample) + "\n")

    print(f"wrote {len(records)} instances to {args.output}")
    print(f"skipped {len(skipped)} infeasible cells (d, N, n_regions): {skipped}")
    print("rejections by reason:")
    for reason, count in rejections.most_common():
        print(f"  {count:8d}  {reason}")


if __name__ == "__main__":
    main()
