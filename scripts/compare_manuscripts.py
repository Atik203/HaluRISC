"""Compare the original (0% AI) Elsevier manuscript with the updated one."""
import re
from difflib import SequenceMatcher
from pathlib import Path

OLD = Path(r"G:/PROJECT/HaluRISC/Journal_Paper/Template.tex").read_text(encoding="utf-8")
NEW = Path(r"G:/PROJECT/HaluRISC/Journal_Paper_Updated/Template.tex").read_text(encoding="utf-8")

ENVS = r"(figure\*?|table\*?|equation\*?|align\*?|algorithm\*?|algorithmic)"


def body(t):
    if r"\begin{document}" in t:
        t = t.split(r"\begin{document}", 1)[1]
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
                out[cur] = body("\n".join(buf))
            cur, buf = m.group(1), []
        elif cur:
            buf.append(line)
    if cur:
        out[cur] = body("\n".join(buf))
    return out


def abstract(t):
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", t, re.S)
    return body(m.group(1)) if m else ""


def sentences(t):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if len(s.split()) >= 3]


def compare(old, new):
    ow, nw = old.split(), new.split()
    sim = SequenceMatcher(None, ow, nw, autojunk=False).ratio()
    os_, ns_ = sentences(old), sentences(new)
    sm = SequenceMatcher(None, os_, ns_, autojunk=False)
    same = sum(blk.size for blk in sm.get_matching_blocks())
    return {
        "old_words": len(ow), "new_words": len(nw), "delta": len(nw) - len(ow),
        "sim": round(100 * sim, 1),
        "old_sents": len(os_), "new_sents": len(ns_),
        "unchanged_sents": same,
        "changed_sents": len(ns_) - same,
        "old_lines": round(len(ow) / 12), "new_lines": round(len(nw) / 12),
    }


o, n = sections(OLD), sections(NEW)
print("ABSTRACT", compare(abstract(OLD), abstract(NEW)))

pairs = [
    ("Introduction", o.get("Introduction", "") + " " + o.get("Related Work", ""), n.get("Introduction", "")),
    ("Related Work (standalone)", o.get("Related Work", ""), ""),
    ("Conventional Method", o.get("Conventional Method", ""), n.get("Conventional Method", "")),
    ("Proposed Method", o.get("Proposed Method", ""), n.get("Proposed Method", "")),
    ("Experiments", o.get("Experiments", ""), n.get("Experiments", "")),
    ("Results + Threats", o.get("Results", "") + " " + o.get("Threats to Validity", ""), n.get("Results", "")),
    ("Conclusion", o.get("Conclusion", ""), n.get("Conclusion", "")),
]

print(f"\n{'section':28s} {'old_w':>6s} {'new_w':>6s} {'delta':>6s} {'sim%':>6s} "
      f"{'old_s':>6s} {'new_s':>6s} {'same_s':>6s} {'changed_s':>9s} {'lines':>10s}")
for name, a, b in pairs:
    if not b:
        print(f"{name:28s} {len(a.split()):6d} {0:6d} {-len(a.split()):6d} removed")
        continue
    c = compare(a, b)
    print(f"{name:28s} {c['old_words']:6d} {c['new_words']:6d} {c['delta']:+6d} {c['sim']:6.1f} "
          f"{c['old_sents']:6d} {c['new_sents']:6d} {c['unchanged_sents']:6d} {c['changed_sents']:9d} "
          f"{c['old_lines']:4d}->{c['new_lines']:<4d}")
