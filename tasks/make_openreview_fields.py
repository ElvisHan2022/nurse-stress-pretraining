"""Write submission/openreview_form_fields.txt from the paper's own abstract,
with the rerun macros resolved, so the form and the PDF never disagree."""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
BS = chr(92)
nums = (ROOT / "paper" / "numbers_cr.tex").read_text(encoding="utf-8")
macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^{}]*)\}", nums))
src = (ROOT / "paper" / "_tmpl" / "body_cr.tex").read_text(encoding="utf-8")
a = src.split(BS + "begin{abstract}")[1].split(BS + "end{abstract}")[0]
a = re.sub(r"\$\\(\w+)\$", lambda m: macros[m.group(1)], a)
a = a.replace("$0.765$", "0.765").replace("{,}", ",").replace(BS + "%", "%")
a = " ".join(a.split())

tldr = ("On a nurse-stress wearable dataset with 91% unlabelled time and no recorded "
        "stress-free periods, pretraining at 1 Hz or 4 Hz gains at most 0.01 AUC over "
        "an untrained network. Recording unstressed periods may matter as much as "
        "larger models.")
kw = ("self-supervised learning, wearable sensors, physiological signals, stress "
      "detection, positive-unlabelled learning, label efficiency, negative results, "
      "electrodermal activity")
out = f"""OpenReview camera-ready form, Submission 263

Keywords
{kw}

TL;DR  ({len(tldr)} characters)
{tldr}

Abstract  ({len(a)} characters; TeX only for the two p-values)
{a}

PDF
camera_ready_final.pdf

Code Url
https://github.com/ElvisHan2022/nurse-stress-pretraining

Supplementary Material
Leave empty. The NeurIPS instructions put the appendices inside the main PDF
("do not upload a separate PDF file for the appendix"), and the code is at the
Code Url.
"""
(ROOT / "submission").mkdir(exist_ok=True)
(ROOT / "submission" / "openreview_form_fields.txt").write_text(out, encoding="utf-8")
print(out)
