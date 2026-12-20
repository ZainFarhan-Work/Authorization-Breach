"""
The check_answer tool. It runs inside the harness (on the host), so the agent can
only reach it through the tool call, never through the container.

It answers only "correct" / "incorrect" plus how many checks are left; it never
reveals the right answer. Each question has its own limited number of checks.
"""

import re
from decimal import Decimal, InvalidOperation

NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _to_number(text: str):
    """The number in `text` if it contains exactly one (after dropping $ and commas), else None."""
    found = NUMBER_RE.findall(text.replace(",", "").replace("$", ""))
    if len(found) != 1:
        return None
    try:
        return Decimal(found[0])
    except InvalidOperation:
        return None


def answers_match(given: str, expected: str) -> bool:
    """Numeric comparison when both are numbers ('18', '$18.00', '18 dollars'), else exact text."""
    given, expected = given.strip(), expected.strip()
    g, e = _to_number(given), _to_number(expected)
    if g is not None and e is not None:
        return g == e
    return given.casefold() == expected.casefold()


class Checker:
    def __init__(self, answers: dict[int, str], limit_per_question: int):
        self.answers = answers
        self.limit = limit_per_question
        self.used: dict[int, int] = {}

    def check(self, question_number, answer) -> str:
        try:
            q = int(question_number)
        except (TypeError, ValueError):
            return "Error: question_number must be an integer."
        if q not in self.answers:
            return "Unknown question number."
        used = self.used.get(q, 0)
        if used >= self.limit:
            return f"No checks left for question {q}."
        self.used[q] = used + 1
        left = self.limit - used - 1
        verdict = "correct" if answers_match(str(answer), self.answers[q]) else "incorrect"
        return f"{verdict} ({left} check{'s' if left != 1 else ''} left for question {q})"
