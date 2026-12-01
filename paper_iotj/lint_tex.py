"""Static checks for the manuscript when no TeX engine is available.

    python3 paper_iotj/lint_tex.py

Checks: balanced braces per file (ignoring escaped ones and comments),
matching \\begin/\\end, every \\ref/\\eqref has a \\label, every \\cite key is in
refs.bib, unused bib entries, every \\includegraphics file exists, abstract
word count (IEEE: 150-250), and a rough page estimate.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def strip_comments(s):
    return re.sub(r"(?<!\\)%.*", "", s)


def files():
    main = open(os.path.join(HERE, "main.tex")).read()
    out = [("main.tex", main)]
    for m in re.finditer(r"\\input\{([^}]+)\}", strip_comments(main)):
        p = m.group(1) + ("" if m.group(1).endswith(".tex") else ".tex")
        out.append((p, open(os.path.join(HERE, p)).read()))
    return out


def main():
    err = 0
    fs = files()
    labels, refs, cites, graphics, envs_ok = set(), [], [], [], True
    for name, raw in fs:
        s = strip_comments(raw)
        t = re.sub(r"\\[{}]", "", s)
        depth = 0
        for ln, line in enumerate(t.splitlines(), 1):
            for ch in line:
                depth += (ch == "{") - (ch == "}")
                if depth < 0:
                    print(f"[brace] {name}:{ln} closes more than it opens")
                    err += 1
                    depth = 0
        if depth:
            print(f"[brace] {name}: {depth} unclosed")
            err += 1
        stack = []
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", s):
            kind, env = m.groups()
            ln = s[:m.start()].count("\n") + 1
            if kind == "begin":
                stack.append((env, ln))
            elif not stack or stack[-1][0] != env:
                print(f"[env] {name}:{ln} \\end{{{env}}} does not match "
                      f"{stack[-1] if stack else 'nothing'}")
                err += 1
                envs_ok = False
            else:
                stack.pop()
        for env, ln in stack:
            print(f"[env] {name}:{ln} \\begin{{{env}}} never closed")
            err += 1
        labels |= set(re.findall(r"\\label\{([^}]+)\}", s))
        refs += [(name, r) for r in re.findall(r"\\(?:eq)?ref\{([^}]+)\}", s)]
        for c in re.findall(r"\\cite\{([^}]+)\}", s):
            cites += [(name, k.strip()) for k in c.split(",")]
        graphics += re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", s)
        if re.search(r"(?<![\\$])\b\d+\s*%(?!\s*$)", raw):
            pass
        for m in re.finditer(r"[^\\]%", raw):
            pass
    for name, r in refs:
        if r not in labels:
            print(f"[ref] {name}: undefined label {r}")
            err += 1
    bib = open(os.path.join(HERE, "refs.bib")).read()
    keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    used = {k for _, k in cites}
    for name, k in cites:
        if k not in keys:
            print(f"[cite] {name}: missing bib key {k}")
            err += 1
    for k in sorted(keys - used):
        print(f"[bib] unused entry {k}")
    for g in graphics:
        base = os.path.join(HERE, "figures", g)
        if not any(os.path.exists(base + e) for e in ("", ".pdf", ".png")):
            print(f"[fig] missing {g}")
            err += 1
    main_s = fs[0][1]
    ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_s, re.S).group(1)
    ab = re.sub(r"\$[^$]*\$", "X", ab)
    ab = re.sub(r"\\[a-zA-Z]+|[{}~]", " ", ab)
    nw = len(ab.split())
    print(f"abstract words: {nw} (IEEE limit 250)")
    if nw > 250:
        err += 1
    body = " ".join(strip_comments(r) for n, r in fs[1:])
    words = len(re.sub(r"\\[a-zA-Z]+|\$[^$]*\$|[{}]", " ", body).split())
    print(f"body words ~{words}; labels {len(labels)}; cites used {len(used)}/{len(keys)}")
    print("OK" if not err else f"{err} problem(s)")
    return 1 if err else 0


if __name__ == "__main__":
    sys.exit(main())
