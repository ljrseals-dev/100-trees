"""Coding task bank with context-window variants, structural + execution grading."""
from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass, field

@dataclass
class CodingTask:
    task_id: str
    category: str
    instruction: str
    expected_contains: list[str]
    forbidden_contains: list[str] = field(default_factory=list)
    test_py: str | None = None

    def grade_structural(self, text: str) -> bool:
        low = text.lower()
        if any(f.lower() in low for f in self.forbidden_contains):
            return False
        # A required call such as "range(" must not match the suffix of
        # the function name "parse_range(".
        return all(
            re.search(r"(?<![a-z0-9_])" + re.escape(expected.lower()), low) is not None
            for expected in self.expected_contains
        )

_CODE_BLOCK = re.compile(r"```(?:python|py)?\n(.*?)```", re.DOTALL)

def _extract_code(text: str) -> str:
    m = _CODE_BLOCK.search(text)
    return m.group(1) if m else text

def grade_execute(task: CodingTask, text: str, timeout: float = 5.0) -> bool:
    """Runs model output + task tests in a subprocess. Use with --exec only."""
    if not task.test_py:
        return False
    body = _extract_code(text) + "\n" + task.test_py + "\nprint('OK')\n"
    try:
        r = subprocess.run([sys.executable, "-c", body], capture_output=True,
                           text=True, timeout=timeout)
        return r.returncode == 0 and "OK" in r.stdout
    except subprocess.TimeoutExpired:
        return False

_FILLER = "def _helper_{i}(x):\n    return x + {i}\n\n"

def _pad_to(ctx_tokens: int, task_md: str, task_id: str, category: str) -> str:
    target = max(64, int(ctx_tokens / 1.3))
    parts, n, i = [], 0, 0
    while n < target - 200:
        chunk = f"# file_{i}.py\n" + _FILLER.format(i=i) * 3
        parts.append(chunk)
        n += len(chunk.split())
        i += 1
    header = f"TASK_ID: {task_id}\nCATEGORY: {category}\n\n"
    return header + "\n".join(parts) + "\n\n" + task_md

def build_prompt(task: CodingTask, window: int) -> str:
    md = (f"# Task: {task.category}\n\n{task.instruction}\n\n"
          "Return ONLY a python code block with your answer.")
    return _pad_to(window, md, task.task_id, task.category)

TASKS: list[CodingTask] = [
    CodingTask(
        "bug_fix_v1", "bug_fix",
        "The function `sum_evens` below is buggy. Fix it so it returns the sum of "
        "even numbers in a list.\n\n```python\n"
        "def sum_evens(xs):\n    s = 0\n    for x in xs:\n"
        "        if x % 2 == 1:\n            s += x\n    return s\n```",
        expected_contains=["def sum_evens", "x % 2 == 0"],
        forbidden_contains=["x % 2 == 1"],
        test_py="assert sum_evens([1,2,3,4]) == 6\nassert sum_evens([]) == 0\n",
    ),
    CodingTask(
        "feature_v1", "feature",
        "Implement `parse_range(s)` that parses 'a-b' into inclusive ints "
        "('1-5' -> [1,2,3,4,5]).",
        expected_contains=["def parse_range", "range("],
        test_py="assert parse_range('1-5') == [1,2,3,4,5]\n"
                "assert parse_range('3-3') == [3]\n",
    ),
    CodingTask(
        "refactor_v1", "refactor",
        "Rename every occurrence of `process` to `transform` in this code.\n\n"
        "```python\ndef process(data):\n    out = []\n    for x in data:\n"
        "        out.append(process_one(x))\n    return out\n\n"
        "def process_one(x):\n    return x * 2\n```",
        expected_contains=["def transform(", "def transform_one("],
        forbidden_contains=["def process("],
    ),
    CodingTask(
        "test_write_v1", "test_write",
        "Write 3 pytest tests for this function.\n\n```python\n"
        "def fizzbuzz(n):\n    if n % 15 == 0: return 'FizzBuzz'\n"
        "    if n % 3 == 0: return 'Fizz'\n    if n % 5 == 0: return 'Buzz'\n"
        "    return str(n)\n```",
        expected_contains=["def test_", "fizzbuzz(15)", "FizzBuzz"],
    ),
    CodingTask(
        "api_design_v1", "api_design",
        "Design a REST endpoint to fetch a user's recent orders. Include HTTP "
        "method, path, and 200-response shape.",
        expected_contains=["GET", "/users/", "orders"],
    ),
]

MOCK_ANSWERS = {
    "bug_fix_v1": "```python\ndef sum_evens(xs):\n    s = 0\n    for x in xs:\n"
                  "        if x % 2 == 0:\n            s += x\n    return s\n```",
    "feature_v1": "```python\ndef parse_range(s):\n    a, b = s.split('-')\n"
                  "    return list(range(int(a), int(b) + 1))\n```",
    "refactor_v1": "```python\ndef transform(data):\n    out = []\n    for x in data:\n"
                   "        out.append(transform_one(x))\n    return out\n\n"
                   "def transform_one(x):\n    return x * 2\n```",
    "test_write_v1": "```python\ndef test_fizzbuzz_15():\n    assert fizzbuzz(15) == 'FizzBuzz'\n\n"
                     "def test_fizzbuzz_3():\n    assert fizzbuzz(3) == 'Fizz'\n\n"
                     "def test_fizzbuzz_5():\n    assert fizzbuzz(5) == 'Buzz'\n```",
    "api_design_v1": "```\nGET /users/{id}/orders\n200: {\"orders\": [...]}\n```",
}
MOCK_WRONG = {
    "bug_fix_v1": "```python\ndef sum_evens(xs):\n    return sum(xs)\n```",
    "feature_v1": "```python\ndef parse_range(s):\n    return [int(s)]\n```",
    "refactor_v1": "```python\ndef process(data):\n    return data\n```",
    "test_write_v1": "```python\n# no tests\n```",
    "api_design_v1": "```\nPOST /x\n```",
}
