"""Assemble the camera-ready paper/main.tex.

  preamble (workshop + final mode)  -> written here
  body                              -> _tmpl/body_cr.tex
  bibliography                      -> copied verbatim from the reviewed main.tex
                                       (git 67042fc), or from _tmpl/bib_cr.tex once saved
  appendix                          -> _tmpl/appendix_cr.tex + appendix_tables.tex
  checklist                         -> checklist.tex
"""
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
PAPER = HERE.parent
bib_cache = HERE / "bib_cr.tex"
if not bib_cache.exists():
    old = (PAPER / "main.tex").read_text(encoding="utf-8")
    m = re.search(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", old, re.S)
    assert m, "bibliography not found in main.tex"
    bib_cache.write_text(m.group(0) + "\n", encoding="utf-8")
bib = bib_cache.read_text(encoding="utf-8")

preamble = r"""\documentclass{article}

% Camera-ready version for the New in ML workshop at NeurIPS 2026.
% Every rerun figure comes from numbers_cr.tex, written by
% tasks/make_paper_numbers.py from the result files.
\usepackage[dblblindworkshop,final,nonatbib]{neurips_2026}
\workshoptitle{New in ML}

\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{hyperref}
\usepackage{url}
\usepackage{booktabs}
\usepackage{amsfonts}
\usepackage{amsmath}
\usepackage{nicefrac}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{positioning}

\input{numbers_cr}
\newcommand{\CodeURL}{\url{https://github.com/ElvisHan2022/nurse-stress-pretraining}}

\title{Pretraining and Self-Supervised Learning for Detecting Nurse Stress from Wearables}

\author{%
  Elvis Han
  \And
  Eric Guan
}

\begin{document}

\maketitle

"""

doc = (preamble
       + (HERE / "body_cr.tex").read_text(encoding="utf-8")
       + "\n\\clearpage\n" + bib + "\n\\newpage\n\n\\appendix\n\n"
       + (HERE / "appendix_cr.tex").read_text(encoding="utf-8")
       + "\n\\input{appendix_tables}\n\n\\newpage\n\\input{checklist}\n\n\\end{document}\n")
(PAPER / "main.tex").write_text(doc, encoding="utf-8")
print("wrote main.tex,", doc.count("\n"), "lines; pending markers in source:",
      doc.count("\\PEND{"))
