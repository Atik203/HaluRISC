"""Write a section-by-section sentence diff (old 0%-AI text vs current)."""
import re
from difflib import SequenceMatcher
from pathlib import Path

OLD = Path(r"G:/PROJECT/HaluRISC/Journal_Paper/Template.tex").read_text(encoding="utf-8")
NEW = Path(r"G:/PROJECT/HaluRISC/Journal_Paper_Updated/Template.tex").read_text(encoding="utf-8")
OUT = Path(r"G:/PROJECT/HaluRISC/Journal_Paper_Updated/CHANGED_SENTENCES.md")

ENVS = r"(figure\*?|table\*?|equation\*?|align\*?|algorithm\*?|algorithmic)"


def clean(t):
    t = re.sub(rf"\\begin\{{{ENVS}\}}.*?\\end\{{\1\}}", " ", t, flags=re.S)
    t = re.sub(r"(?<!\\)%.*", "", t)
    for cmd in ("cite", "ref", "label", "url", "citep", "citet", "ead"):
        t = re.sub(rf"\\{cmd}\{{[^}}]*\}}", " ", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t)
    t = t.replace("{", " ").replace("}", " ")
    return re.sub(r"\s+", " ", t).strip()


def sections(t):
    out, cur, buf = {}, None, []
    for line in t.splitlines():
        m = re.match(r"\\section\*?\{([^}]*)\}", line.strip())
        if m:
            if cur:
                out[cur] = clean("\n".join(buf))
            cur, buf = m.group(1), []
        elif cur:
            buf.append(line)
    if cur:
        out[cur] = clean("\n".join(buf))
    return out


def abstract(t):
    i = t.find(r"\begin{abstract}") + len(r"\begin{abstract}")
    j = t.find(r"\end{abstract}")
    return clean(t[i:j])


def sents(t):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if len(s.split()) >= 4]


o, n = sections(OLD), sections(NEW)
pairs = [
    ("Abstract", abstract(OLD), abstract(NEW)),
    ("Introduction (old Intro + Related Work)", o.get("Introduction", "") + " " + o.get("Related Work", ""),
     n.get("Introduction", "")),
    ("Conventional Method", o.get("Conventional Method", ""), n.get("Conventional Method", "")),
    ("Proposed Method", o.get("Proposed Method", ""), n.get("Proposed Method", "")),
    ("Experiments", o.get("Experiments", ""), n.get("Experiments", "")),
    ("Results (old Results + Threats)", o.get("Results", "") + " " + o.get("Threats to Validity", ""),
     n.get("Results", "")),
    ("Conclusion", o.get("Conclusion", ""), n.get("Conclusion", "")),
]

lines = ["# Changed sentences — old (0% AI) vs updated Elsevier", "",
         "Rewrite only the `+ NEW` lines that are not supported by an unchanged sentence.",
         "Every number and claim is preserved; the task is voice, not content.", ""]

for name, a, b in pairs:
    os_, ns_ = sents(a), sents(b)
    sm = SequenceMatcher(None, os_, ns_, autojunk=False)
    lines.append(f"## {name}")
    lines.append(f"- Old sentences: {len(os_)} | New sentences: {len(ns_)}")
    changed = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        for s in os_[i1:i2]:
            lines.append(f"- OLD: {s}")
            changed += 1
        for s in ns_[j1:j2]:
            lines.append(f"+ NEW: {s}")
            changed += 1
    lines.append(f"- Changed/added/removed sentence records: {changed}")
    lines.append("")

OUT.write_text("\n".join(lines), encoding="utf-8")
print("wrote", OUT, "| lines", len(lines))
