"""Emphasis marks in a prompt: `red++`, `+++red`, `(wet street)-`, `(a phrase)1.3`, `(a phrase:1.3)`.

    parse_emphasis("a red++ car, (wet street)-, night")
    -> [("a", 1.0), ("red", 1.21), ("car,", 1.0), ("wet street", 0.9), (", night", 1.0)]

Each plus sign multiplies the weight by `up` (1.1), each minus sign by `down` (0.9). Marks before and after the same
target multiply, and so do nested parentheses. The result is clamped to 0..2. The suffix form is compel's syntax; the
prefix form (`+++red`) is our own addition.

A mark only counts where it cannot be ordinary text:
  * after a word:  the signs touch a letter or digit and are followed by a space, the end, `)` or punctuation
  * before a word: the signs come at the start or after a space, `(`, `,`, `;` or `:`, and a letter or `(` follows
  * a number is a weight only right after `)`, or as `:number` just before `)` (0 to 2, not after a digit)
So `blue-green`, `sci-fi`, `f/1.8`, `-5 degrees`, `1+1`, `(12:30)` and a lone ` - ` stay as they are. Parentheses
without a mark stay in the text. `\\+ \\- \\( \\)` give the plain character; `c++` needs that (`c\\+\\+`).

This module only splits the text. What a weight does to the embedding is in sd_engine.PromptEncoder. No dependencies,
and bad input never raises: it comes back as plain text.
"""
from __future__ import annotations

import re

W_MIN, W_MAX = 0.0, 2.0
_TAIL = ",.;:!?\"'"            # punctuation that may sit between a word and the space after it
_LEAD = "\"'"
_RUN = re.compile(r"\++|-+")
_NUM = re.compile(r"\d+(?:\.\d+)?|\.\d+")
_SUFFIX = re.compile(r"^(.*[^\W_])(\++|-+)$", re.S)
_COLON = re.compile(r"(?<!\d):\s*(\d+(?:\.\d+)?|\.\d+)\s*$")
# Escaped characters are swapped for private-use code points while parsing, so no rule can mistake them for marks.
_ESC = {"+": "\ue000", "-": "\ue001", "(": "\ue002", ")": "\ue003"}
_UNESC = {v: k for k, v in _ESC.items()}


class _Out:
    def __init__(self):
        self.items, self.space = [], True      # (text, weight, touches the text before it)

    def emit(self, text, weight):
        if text:
            self.items.append((text, weight, not self.space))
            self.space = False


def _pairs(s: str) -> dict:
    """Index of the matching `)` for every balanced `(`."""
    stack, match = [], {}
    for i, c in enumerate(s):
        if c == "(":
            stack.append(i)
        elif c == ")" and stack:
            match[stack.pop()] = i
    return match


def _mark(run: str, up: float, down: float) -> float:
    return (up if run[0] == "+" else down) ** len(run)


def _ends(s: str, k: int, hi: int) -> bool:
    return k >= hi or s[k].isspace() or s[k] == ")" or s[k] in _TAIL


def _prefix(s: str, i: int, lo: int, hi: int, match: dict) -> int:
    """End of a prefix run that starts at i, or -1 when the signs there are ordinary text."""
    if s[i] not in "+-" or not (i == lo or s[i - 1].isspace() or s[i - 1] in "(,;:"):
        return -1
    k = _RUN.match(s, i, hi).end()
    if k < hi and ((s[k].isalpha()) or (s[k] == "(" and k in match)):
        return k
    return -1


def _parse(s: str, lo: int, hi: int, scale: float, up: float, down: float, match: dict, out: _Out, depth: int = 0):
    if depth > 50:                      # absurd nesting: keep the rest as plain text instead of recursing further
        out.emit(s[lo:hi], scale); return
    i = lo
    while i < hi:
        c = s[i]
        if c.isspace():
            out.space = True; i += 1; continue
        w, marked = 1.0, False
        k = _prefix(s, i, lo, hi, match)
        if k >= 0:
            w, marked, i, c = _mark(s[i:k], up, down), True, k, s[k]
        if c == "(" and i in match and match[i] < hi:
            j = match[i]; inner_hi, k = j, j + 1
            m = _RUN.match(s, k, hi) or _NUM.match(s, k, hi)
            if m and _ends(s, m.end(), hi):
                t = m.group(); k = m.end(); marked = True
                w *= _mark(t, up, down) if t[0] in "+-" else float(t)
            m = _COLON.search(s, i + 1, j)
            if m and float(m.group(1)) <= W_MAX:
                w *= float(m.group(1)); inner_hi = m.start(); marked = True
            if not marked:
                out.emit("(", scale)
            _parse(s, i + 1, inner_hi, scale * w, up, down, match, out, depth + 1)
            if not marked:
                out.emit(")", scale)
            i = k; continue
        if c in "()":                   # unbalanced: plain text
            out.emit(c, scale); i += 1; continue
        j = i + 1
        while j < hi and not s[j].isspace() and s[j] not in "()":
            if s[j - 1] in ",;:" and _prefix(s, j, lo, hi, match) >= 0:
                break                   # "red,--fog": the mark after the comma starts a new target
            j += 1
        a, b = i, j
        while a < b and s[a] in _LEAD:
            a += 1
        while b > a and s[b - 1] in _TAIL:
            b -= 1
        core = s[a:b]
        m = _SUFFIX.match(core) if not (j < hi and s[j] == "(") else None
        if m:
            core = m.group(1); w *= _mark(m.group(2), up, down)
        out.emit(s[i:a], scale); out.emit(core, scale * w); out.emit(s[b:j], scale)
        i = j


def parse_emphasis(prompt: str, up: float = 1.1, down: float = 0.9) -> list[tuple[str, float]]:
    """Split a prompt into (text, weight) pieces with the marks removed. Neighbours of equal weight are joined."""
    try:
        s = re.sub(r"\\([+\-()])", lambda m: _ESC[m.group(1)], prompt)
        out = _Out()
        _parse(s, 0, len(s), 1.0, up, down, _pairs(s), out)
        items = out.items
    except Exception:                   # a parser bug must not take the stream down
        return [(prompt, 1.0)] if prompt.strip() else []
    res: list[tuple[str, float]] = []
    for text, w, glued in items:
        for k, v in _UNESC.items():
            text = text.replace(k, v)
        w = round(min(max(w, W_MIN), W_MAX), 6)
        if res and res[-1][1] == w:     # joined the way it was typed, so the tokenizer sees the same punctuation runs
            res[-1] = (res[-1][0] + ("" if glued else " ") + text, w)
        else:
            res.append((text, w))
    return res


def has_emphasis(pieces: list[tuple[str, float]]) -> bool:
    return any(w != 1.0 for _, w in pieces)


def plain_text(pieces: list[tuple[str, float]]) -> str:
    """The prompt without its marks."""
    return " ".join(t for t, _ in pieces)


def strip_marks(prompt: str) -> str:
    """The prompt for an encoder that knows no weights: marks removed. A prompt without marks comes back untouched."""
    plain = plain_text(parse_emphasis(prompt))
    return plain if plain != " ".join(prompt.split()) else prompt
