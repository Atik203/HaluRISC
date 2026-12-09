"""Analyse manuscript structure, prose rhythm, figures, and captions."""
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(r"G:/PROJECT/HaluRISC/Journal_Paper_Updated")
TEX = (ROOT / "Template.tex").read_text(encoding="utf-8")
BODY = TEX.split(r"\begin{document}")[1]

# ---- sections and subsections -------------------------------------------------
parts = re.split(r"\\(section|subsection)\{([^}]*)\}", BODY)
sections, current = [], {"name": "preamble", "words": 0, "subs": []}
for i in range(1, len(parts), 3):
    kind, name, txt = parts[i], parts[i + 1], parts[i + 2]
    words = len(re.sub(r"\\[a-zA-Z]+(\[[^\]]*\])?(\{[^{}]*\})?", " ", txt).split())
    if kind == "section":
        sections.append(current)
        current = {"name": name, "words": words, "subs": []}
    else:
        current["subs"].append((name, words))
        current["words"] += words
sections.append(current)
sections = [s for s in sections if s["name"] != "preamble"]

# ---- paragraphs ---------------------------------------------------------------
def strip_envs(text):
    for env in ("figure", "table", "equation", "align", "algorithm", "algorithmic"):
        text = re.sub(rf"\\begin\{{{env}\*?\}}.*?\\end\{{{env}\*?\}}", " ", text, flags=re.S)
    text = re.sub(r"%.*", "", text)
    return text

paras = []
for block in re.split(r"\n\s*\n", strip_envs(BODY)):
    b = block.strip()
    if not b or b.startswith(r"\section") or b.startswith(r"\subsection"):
        continue
    w = len(re.sub(r"\\[a-zA-Z]+(\[[^\]]*\])?(\{[^{}]*\})?", " ", b).split())
    if w >= 5:
        paras.append(w)

# ---- abstract -----------------------------------------------------------------
abs_txt = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", TEX, re.S).group(1)
abs_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", abs_txt.strip()) if s.strip()]
abs_lens = [len(s.split()) for s in abs_sents]

# ---- conclusion ---------------------------------------------------------------
concl = re.search(r"\\section\{Conclusion\}(.*?)\\section\*", BODY, re.S)
concl_words = len(re.sub(r"\\[a-zA-Z]+(\[[^\]]*\])?(\{[^{}]*\})?", " ", concl.group(1)).split()) if concl else 0

# ---- figures ------------------------------------------------------------------
figs = []
for m in re.finditer(r"\\begin\{figure\*?\}(.*?)\\end\{figure\*?\}", BODY, re.S):
    block = m.group(1)
    cap = re.search(r"\\caption\{(.*?)\}\s*(?:\\label|$)", block, re.S)
    lab = re.search(r"\\label\{([^}]+)\}", block)
    inc = re.search(r"\\includegraphics\[([^\]]*)\]\{([^}]+)\}", block)
    wspec = re.search(r"width\s*=\s*([0-9.]+)\s*\\(?:line|text)width", inc.group(1)) if inc else None
    figs.append({
        "label": lab.group(1) if lab else "",
        "caption": re.sub(r"\s+", " ", cap.group(1)).strip() if cap else "",
        "file": inc.group(2) if inc else "",
        "width_frac": float(wspec.group(1)) if wspec else 1.0,
    })

TEXT_WIDTH_CM = 16.0
for f in figs:
    p = ROOT / f["file"]
    if p.exists():
        w, h = Image.open(p).size
        disp_cm = TEXT_WIDTH_CM * f["width_frac"]
        f["px"] = [w, h]
        f["dpi_at_display"] = round(w / (disp_cm / 2.54))
    else:
        f["px"] = None
        f["dpi_at_display"] = None
    f["caption_words"] = len(f["caption"].split())

out = {
    "sections": sections,
    "paragraphs": {
        "count": len(paras),
        "median_words": float(np.median(paras)),
        "under_60": sorted([p for p in paras if p < 60]),
        "under_100_count": sum(1 for p in paras if p < 100),
    },
    "abstract": {"words": len(abs_txt.split()), "sentences": abs_sents, "sentence_lengths": abs_lens,
                 "mean_sentence": round(float(np.mean(abs_lens)), 1)},
    "conclusion_words": concl_words,
    "figures": figs,
}
(ROOT / "out" / "style_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

print("SECTIONS")
for s in sections:
    print(f"  {s['name']:24s} {s['words']:5d}  subs={len(s['subs'])}")
print(f"\nparagraphs {len(paras)} | median {np.median(paras):.0f} words | <100 words: "
      f"{out['paragraphs']['under_100_count']} | <60: {len(out['paragraphs']['under_60'])}")
print(f"abstract {len(abs_txt.split())} words | sentences {len(abs_sents)} | mean {np.mean(abs_lens):.1f}"
      f" | max {max(abs_lens)}")
print(f"conclusion {concl_words} words")
print("\nFIGURES")
for i, f in enumerate(figs, 1):
    print(f"  Fig{i:2d} {f['label']:22s} {str(f['px']):12s} dpi~{f['dpi_at_display']} "
          f"caption {f['caption_words']:2d}w | {f['caption'][:70]}")
