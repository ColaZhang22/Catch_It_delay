#!/usr/bin/env python3
"""Count stylistic patterns that make academic prose read as machine-written.

Usage:  python3 style_check.py [dir]      (default: this folder)
        python3 style_check.py iterations/v2

Only prose is scanned: comments, math, tables, algorithms, labels, refs and
cites are stripped first. The counts are a screening aid, not a verdict;
every hit is listed with its line so it can be judged in context.
"""
import glob
import os
import re
import statistics
import sys

_ARGS = [a for a in sys.argv[1:] if not a.startswith("-")]
ROOT = _ARGS[0] if _ARGS else os.path.dirname(os.path.abspath(__file__))

# (name, regex). Case-insensitive. Each one is a habit, not an error.
PATTERNS = [
    ("emph/textbf run-in headline", r"\\(?:emph|textbf)\{[A-Z][^}]{12,}\.\}"),
    ("rhetorical question", r"\?"),
    ("not X but Y / X, not Y", r"\bnot (?:by |a |an |the )?\w+(?: \w+){0,6},? but\b|, not (?:by |only )?\w+[^.]{0,30}\."),
    ("rather than", r"\brather than\b"),
    ("cleft 'is what'", r"\b(?:is|are) (?:precisely |exactly )?what\b"),
    ("intensifier", r"\b(?:precisely|exactly|essential|crucial(?:ly)?|critical(?:ly)?|notably|importantly|fundamental(?:ly)?|significantly)\b"),
    ("buzzword", r"\b(?:novel|leverag\w*|seamless\w*|comprehensive\w*|holistic|paradigm|landscape|delve\w*|pivotal|harness\w*|underscore\w*|showcase\w*|realm|myriad|intricate)\b"),
    ("connective filler", r"\b(?:furthermore|moreover|additionally|in summary|taken together|put differently|in other words|in short)\b"),
    ("judgment adjective", r"\b(?:natural(?:ly)?|demanding|gracefully|elegant\w*|simple|straightforward|remarkabl\w*|striking\w*)\b"),
    ("personification", r"\b(?:lives on|takes over|works as intended|suffices|decides|belief|knows|wants)\b"),
    ("slogan words", r"\b(?:whatever|however many|nothing measurable|buy nothing|costs? nothing|does not fit|at all)\b"),
]


def strip(text):
    text = re.sub(r"(?<!\\)%.*", "", text)
    for env in ["equation", r"equation\*", "align", "aligned", "tabular", "algorithmic", "cases"]:
        text = re.sub(r"\\begin\{%s\}.*?\\end\{%s\}" % (env, env),
                      lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    text = re.sub(r"\\(?:label|ref|eqref|cite|includegraphics|input|graphicspath)(?:\[[^]]*\])?\{[^}]*\}", "R", text)
    text = re.sub(r"\$[^$]*\$", "X", text)
    return text


def sentences(text):
    flat = re.sub(r"\\[a-zA-Z]+\*?", " ", text)
    flat = re.sub(r"[{}~]", " ", flat)
    flat = re.sub(r"\s+", " ", flat)
    flat = re.sub(r"\b(?:e\.g|i\.e|vs|Fig|Figs|Eq|Sec|et al)\.", "ABBR", flat)
    out = [s.strip() for s in re.split(r"(?<=[.?!])\s+(?=[A-Z])", flat)]
    return [s for s in out if len(s.split()) >= 3]


def main():
    files = [os.path.join(ROOT, "main.tex")] + sorted(glob.glob(os.path.join(ROOT, "sections", "*.tex")))
    hits = {name: [] for name, _ in PATTERNS}
    colons = semis = 0
    lengths = []
    for path in files:
        raw = open(path, encoding="utf-8").read()
        body = strip(raw)
        if path.endswith("main.tex"):
            m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, flags=re.S)
            body = m.group(1) if m else ""
        for lineno, line in enumerate(body.split("\n"), 1):
            for name, rx in PATTERNS:
                for mm in re.finditer(rx, line, flags=re.I):
                    hits[name].append(f"{os.path.relpath(path, ROOT)}:{lineno}: {mm.group(0)[:60]}")
        prose = re.sub(r"\\(?:caption|section|subsection|subsubsection)\{", "", body)
        colons += len(re.findall(r"[a-z)]:\s", prose))
        semis += prose.count(";")
        lengths += [len(s.split()) for s in sentences(prose)]

    print(f"scanned: {ROOT}")
    total = 0
    for name, _ in PATTERNS:
        total += len(hits[name])
        print(f"  {name:32s} {len(hits[name]):4d}")
    print(f"  {'prose colons':32s} {colons:4d}")
    print(f"  {'semicolons':32s} {semis:4d}")
    n = len(lengths)
    short = sum(1 for x in lengths if x <= 8)
    print(f"  sentences {n}, mean {statistics.mean(lengths):.1f} words, sd {statistics.pstdev(lengths):.1f}, "
          f"<=8 words {short} ({100*short/n:.0f}%)")
    print(f"  pattern hits total {total}")
    if "-v" in sys.argv or "--list" in sys.argv:
        for name, _ in PATTERNS:
            for h in hits[name]:
                print(f"    [{name}] {h}")


if __name__ == "__main__":
    main()
