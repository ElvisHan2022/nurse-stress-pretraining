# Pretraining and Self-Supervised Learning for Detecting Nurse Stress from Wearables

Code for the paper of the same name by Elvis Han and Eric Guan, New in ML
workshop at NeurIPS 2026. The compiled paper is `paper/main.pdf`.

## Data

The data are not included. Download the deposit by Hosseini et al. from Dryad,
doi:10.5061/dryad.5hqbzkh6f, described in *Scientific Data* 9:255 (2022). Place
it so that these paths exist:

```
data/Stress_dataset/<nurse>/<session>/EDA.csv   (and ACC, BVP, HR, IBI, TEMP, tags)
data/SurveyResults.xlsx
```

or set `NS_DATA` to the folder that holds `Stress_dataset/` and
`SurveyResults.xlsx`.

## Environment

Python 3.11 on CPU, no GPU needed.

```
pip install -r requirements.txt
```

## Order of the scripts

Each script reads the files written by the ones before it. Outputs go to
`reports/audit/` (small tables, included here) and `derived/` (large
intermediate files, not included).

1. Audit: `audit_a1.py`, `audit_a2.py`, `audit_a3.py`, then `audit_a4.py` to
   `audit_a12.py`, with `audit_a6.py` before `audit_a7.py`, `audit_a8.py` and
   `audit_a9.py`.
2. Window table and exclusions: `phase1_freeze.py`.
3. Calm comparison group: `phase2_negatives.py`, `phase2_falsify.py`,
   `phase2_ratio_sensitivity.py`.
4. Baseline and label treatments: `phase3_features.py`, `phase3_baseline.py`,
   `phase3_metrics.py`, `phase3_controls.py`, `phase3_pu.py`,
   `phase3_pu_tuned.py`.
5. Pretraining and the label-efficiency sweep: `phase4_corpus.py`,
   `phase4_pretrain.py`, `phase5_finetune.py`. `NS_HZ` sets the sampling rate
   (1 or 4) and `NS_SEEDS` the seeds, for example `NS_HZ=4 NS_SEEDS=0,1,2`.
6. Severity: `phase6_severity.py`.

`bash tasks/run_camera_ready.sh` runs the reruns added for the camera-ready
version: the tuned positive-unlabelled learner, and pretraining with the
label-efficiency sweep at 1 Hz and 4 Hz over three seeds. The 4 Hz sweep in the
paper was run split across parallel processes with
`bash tasks/run_sweep_4hz_parallel.sh`, which gives the same episode draws as
a single run.

## Rebuilding the paper

```
python tasks/make_appendix_tables.py
bash tasks/rebuild_paper.sh
```

`rebuild_paper.sh` writes every rerun number from the result files, assembles
`paper/main.tex` and runs pdflatex twice.

Every number in the appendix tables and every rerun figure in the text is read
from `reports/audit/` by these scripts rather than typed by hand.

## License

MIT, see `LICENSE`. The dataset has its own terms on Dryad.
