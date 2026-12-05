import ast

TERMINATORS = (ast.Return, ast.Raise, ast.Break, ast.Continue)


def can_complete(statement):
    if isinstance(statement, TERMINATORS):
        return False
    if isinstance(statement, ast.If):
        return block_can_complete(statement.body) or block_can_complete(statement.orelse)
    return True


def is_if_false(statement):
    return (isinstance(statement, ast.If)
            and isinstance(statement.test, ast.Constant)
            and statement.test.value is False)


def block_can_complete(block):
    return all(can_complete(stmt) for stmt in block)


def dead_lines(code):
    parse_ast_body = ast.parse(code).body[0]
    dead = set()

    def visit(code):
        reachable = True
        for statement in code:
            if not reachable:
                dead.update(range(statement.lineno, statement.end_lineno + 1))
                continue
            if is_if_false(statement):
                dead.update(range(statement.lineno, statement.end_lineno + 1))
                continue
            if isinstance(statement, ast.If):
                visit(statement.body)
                visit(statement.orelse)
            elif isinstance(statement, ast.For):
                visit(statement.body)
            reachable = can_complete(statement)

    visit(parse_ast_body.body)
    return sorted(dead)
