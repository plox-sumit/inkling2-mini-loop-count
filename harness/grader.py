"""Answer extraction and grading. Run this file to check it: python -I harness/grader.py"""
import re
from fractions import Fraction

VERSION = 'g1'
INSTRUCTION = ('Solve the following problem. Finish your reply with a single line in exactly this form:\n'
               'Final answer: <number>\n\nProblem: ')
_FINAL = re.compile(r'final answer\s*[:=]\s*(.*)', re.I)
_NUM = r'-?\d+(?:\.\d+)?(?:\s*/\s*-?\d+)?'


def _clean(s):
    s = re.sub(r'\\boxed\{([^{}]*)\}', r'\1', s)
    s = re.sub(r'\\(?:text|mathrm)\{([^{}]*)\}', r'\1', s)
    s = re.sub(r'\\[()\[\]!,; ]', '', s)            # LaTeX delimiters and spacing
    s = re.sub(r'(?<=\d),(?=\d{3}\b)', '', s)       # 1,000 -> 1000
    return s.replace('$', '').replace('*', '').replace('`', '').replace('%', '').strip()


def _value(tok):
    try:
        return Fraction(tok.replace(' ', ''))
    except (ValueError, ZeroDivisionError):
        return None


def strict(text):
    """The number on the last 'Final answer:' line, or None. Any second number on that line is a parse failure."""
    lines = _FINAL.findall(text or '')
    if not lines:
        return None
    s = _clean(lines[-1])
    m = re.match(_NUM, s)
    if not m or re.search(r'\d', s[m.end():]):
        return None
    return _value(m.group())


def lenient(text):
    """The last number anywhere in the reply, or None."""
    nums = re.findall(_NUM, _clean(text or ''))
    return _value(nums[-1]) if nums else None


def correct(value, gold):
    return value is not None and value == Fraction(gold)


if __name__ == '__main__':
    cases = [  # (reply, gold, strict result, lenient result)
        ('Final answer: 6', '6', True, True),
        ('Final answer: 66', '6', False, False),            # the smoke-test bug
        ('so 6.\nFinal answer: 3.0', '3', True, True),
        ('Final answer: 1,000', '1000', True, True),
        ('Final answer: $1,250.00', '1250', True, True),
        ('Final answer: -5', '-5', True, True),
        ('Final answer: 4/2', '2', True, True),
        ('**Final answer:** \\boxed{42}', '42', True, True),
        ('Final answer: $\\boxed{391}$.', '391', True, True),
        ('Final answer: 25%', '25', True, True),
        ('Final answer: 6 primes', '6', True, True),
        ('Final answer: 12 or 13', '12', False, False),     # two numbers: strict refuses, lenient takes the last
        ('Final answer: 7\nwait.\nFinal answer: 8', '8', True, True),
        ('The answer is 391', '391', False, True),          # format missing: strict fails, lenient finds it
        ('17*23 = 358? no 23*7=161', '391', False, False),
        ('', '5', False, False),
        ('Final answer: x', '5', False, False),
    ]
    for reply, gold, want_strict, want_lenient in cases:
        got = (correct(strict(reply), gold), correct(lenient(reply), gold))
        assert got == (want_strict, want_lenient), (reply, gold, got)
    print(f'grader {VERSION}: {len(cases)} cases ok')
