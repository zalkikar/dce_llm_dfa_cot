REMOVAL_TEMPLATE = """Remove all dead code from the Python function below.

Dead code here means statements that can never execute because no path through the control flow reaches them. Judge this from the control flow
alone: assume every if/elif condition can be either true or false, and every loop can run any number of times.

Remove only those statements. Do not rename, reorder, reformat, or otherwise
change any other line. Do not remove any statement that the control flow
can reach, even if it looks redundant.

```python
{code}```

Output the complete resulting function in a single ```python code block."""


REMOVAL_TEMPLATE_IF_FALSE = """Remove all dead code from the Python function below.

Dead code here means statements that can never execute because no path through the control flow reaches them. Judge this from the control flow
alone: assume every if/elif condition can be either true or false, except the literal condition `False`, which is always false, and every loop can run any number of times.

Remove only those statements. Do not rename, reorder, reformat, or otherwise
change any other line. Do not remove any other statement that the control flow
can reach, even if it looks redundant.

```python
{code}```

Output the complete resulting function in a single ```python code block."""


def removal_prompt(code, if_false=False):
    template = REMOVAL_TEMPLATE_IF_FALSE if if_false else REMOVAL_TEMPLATE
    return template.format(code=code)
