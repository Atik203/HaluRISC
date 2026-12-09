"""Reliable section/paragraph analysis for the Elsevier manuscript."""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(r"G:/PROJECT/HaluRISC/Journal_Paper_Updated")
TEX = (ROOT / "Template.tex").read_text(encoding="utf-8")
BODY = TEX.split(r"\begin{document}", 1)[1]
START = BODY.find(r"\section{Introduction}")
BODY = BODY[START:]

ENVS = r"(figure\*?|table\*?|equation\*?|align\*?|algorithm\*?|algorithmic)"
BODY = re.sub(rf"\\begin\{{{ENVS}\}}.*?\\end\{{\1\}}", " ", BODY, flags=re.S)
BODY = re.sub(r"%.*", "", BODY)
for cmd in ("cite", "ref", "label", "url", "citep", "citet"):
    BODY = re.sub(rf"\\{cmd}\{{[^}}]*\}}", " ", BODY)

sections = []
cur = None
for line in BODY.splitlines():
    m = re.match(r"\\(section|subsection)\*?\{([^}]*)\}", line.strip())
    if m:
        if m.group(1) == "section":
            cur = {"name": m.group(2), "paras": [], "subs": []}
            sections.append(cur)
        elif cur is not None:
            cur["subs"].append(m.group(2))
        continue
    if cur is not None:
        cur["paras"].append(line)

report = []
for s in sections:
    text = "\n".join(s["paras"])
    paras = []
    for block in re.split(r"\n\s*\n", text):
        b = block.strip()
        if not b:
            continue
        w = len(re.sub(r"\\[a-zA-Z]+(\[[^\]]*\])?(\{[^{}]*\})?", " ", b).split())
        if w >= 20:
            paras.append((w, " ".join(b.split())[:80]))
    ws = [p[0] for p in paras]
    report.append({
        "name": s["name"],
        "subs": s["subs"],
        "words": sum(ws),
        "paras": len(ws),
        "median": round(float(np.median(ws)), 1) if ws else 0,
        "under_100": sum(1 for w in ws if w < 100),
        "under_60": sum(1 for w in ws if w < 60),
        "short": [p for p in paras if p[0] < 100],
    })

print(f"{'section':24s} {'words':>6s} {'paras':>6s} {'median':>7s} {'<100':>5s} {'<60':>4s} subs")
for r in report:
    print(f"{r['name']:24s} {r['words']:6d} {r['paras']:6d} {r['median']:7.1f} "
          f"{r['under_100']:5d} {r['under_60']:4d} {len(r['subs'])}")
print("\nshort paragraphs (<100 words):")
for r in report:
    for w, txt in r["short"]:
        print(f"  {r['name'][:20]:20s} {w:3d}  {txt}")

(ROOT / "out" / "style_analysis_v2.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
