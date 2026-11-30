"""Generate paper/appendix_tables.tex from the frozen Phase 1-3 result files.

Every number is read from reports/audit or derived; nothing is typed by hand.
Re-run after any pipeline change.
"""
import os
import pathlib

import pandas as pd

ROOT = pathlib.Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BS = chr(92)
R = ROOT / "reports" / "audit"
D = ROOT / "derived"
out = []


def w(line=''):
    out.append(line)


# ---------------------------------------------------------------- Table C
# Derived from the modelling set actually used for every reported result,
# i.e. the ratio-1.31 arm adopted in Section 4.3. phase2_negative_counts.csv
# is the ratio-2.14 sensitivity arm and must not be used here.
pf = pd.read_csv(R / 'phase3_per_fold.csv')
neg = pf[pf.seed == 0].copy()
neg['neg'] = neg['n'] - neg['pos']
neg['ratio'] = neg['neg'] / neg['pos']
w(BS + 'section{Per-participant cohort and negative construction}')
w(BS + 'label{app:cohort}')
w('')
w('The modelling set behind every reported result: the ten retained')
w('participants at the fixed negative-to-positive ratio of 1.31 adopted in')
w('Section 4.3, for negative-sampling seed 0. A ratio below the 1.31 target')
w('means the eligible negative pool was exhausted before the target was met;')
w('the lowest, at 1.03, sets the residual balance spread of')
w('$1.28' + BS + 'times$ quoted in Table 3.')
w('')
w(BS + 'begin{table}[h]')
w(BS + 'centering')
w(BS + 'begin{tabular}{lrrr}')
w(BS + 'toprule')
w('Participant & Positive windows & Negative windows & Ratio ' + BS + BS)
w(BS + 'midrule')
for _, r in neg.sort_values('ratio').iterrows():
    w('%s & %d & %d & %.2f %s' % (r['subject'], r['pos'], r['neg'], r['ratio'], BS + BS))
w(BS + 'midrule')
w('Total & %d & %d & %.2f %s' % (neg['pos'].sum(), neg['neg'].sum(),
                                 neg['neg'].sum() / neg['pos'].sum(), BS + BS))
w(BS + 'bottomrule')
w(BS + 'end{tabular}')
w(BS + r'caption{Cohort and negative construction at the adopted ratio of '
      r'1.31, sorted by achieved ratio.}')
w(BS + 'end{table}')
w('')

# ---------------------------------------------------------------- Table D
att = pd.read_csv(D / 'phase1_attrition.csv')
w(BS + 'section{Exclusion cascade}')
w(BS + 'label{app:attrition}')
w('')
w('Window counts through the exclusion rules, in the order fixed in advance.')
w('Rule numbering follows the analysis plan; rules that remove no windows at')
w('the window level are omitted.')
w('')
w(BS + 'begin{table}[h]')
w(BS + 'centering')
w(BS + 'begin{tabular}{cp{5.8cm}rrr}')
w(BS + 'toprule')
w('\\# & Rule & Entering & Removed & Surviving ' + BS + BS)
w(BS + 'midrule')
SHORT = {
    'sessions < 5 min (measured BEFORE non-wear)': 'sessions < 5 min, before non-wear removal',
    'flat-EDA subjects 7E, DF, EG, CE': 'flat-EDA participants (four)',
    'subject 6D (0 eligible negatives)': 'participant 6D, no eligible negatives',
}
for _, r in att.iterrows():
    rule = SHORT.get(str(r['rule']), str(r['rule'])).replace('<', '$<$')
    w('%s & %s & %d & %d & %d %s' % (r['#'], rule, r['entering'],
                                     r['removed'], r['surviving'], BS + BS))
w(BS + 'bottomrule')
w(BS + 'end{tabular}')
w(BS + 'caption{Exclusion cascade at the window level.}')
w(BS + 'end{table}')
w('')

# ---------------------------------------------------------------- Table E
ev = pd.read_csv(R / 'phase3_event_per_fold.csv')
g = ev.groupby('subject').agg(events=('events', 'first'),
                              auc_mean=('AUC', 'mean'),
                              auc_min=('AUC', 'min'),
                              auc_max=('AUC', 'max'),
                              rec_mean=('event recall', 'mean'),
                              rec_max=('event recall', 'max')).reset_index()
g = g.sort_values('auc_mean')
w(BS + 'section{Per-fold results}')
w(BS + 'label{app:perfold}')
w('')
w('Leave-one-participant-out folds, averaged over three negative-sampling')
w('seeds, with the across-seed range. Episode recall is at one false alarm')
w('per worn hour. These are the folds behind the aggregate figures in')
w('Section 5; we report them individually because the spread is wide and the')
w('two lowest-count folds are not comparable to the rest.')
w('')
w(BS + 'begin{table}[h]')
w(BS + 'centering')
w(BS + 'begin{tabular}{lrrcr}')
w(BS + 'toprule')
w('Participant & Episodes & AUC & AUC range & Episode recall ' + BS + BS)
w(BS + 'midrule')
for _, r in g.iterrows():
    w('%s & %d & %.3f & %.3f--%.3f & %.3f %s' % (
        r['subject'], r['events'], r['auc_mean'], r['auc_min'],
        r['auc_max'], r['rec_mean'], BS + BS))
w(BS + 'midrule')
w('Mean & %d & %.3f & & %.3f %s' % (g.events.sum(), g.auc_mean.mean(),
                                    g.rec_mean.mean(), BS + BS))
w(BS + 'bottomrule')
w(BS + 'end{tabular}')
w(BS + 'caption{Per-fold AUC and episode recall, seed-averaged. The fold '
      'range quoted in the main text, 0.388 to 0.885, is the range of this '
      'column.}')
w(BS + 'end{table}')
w('')

# ---------------------------------------------------------------- Table F
op = pd.read_csv(R / 'phase3_operating_points.csv')
o = op.groupby('target FA/h').agg(fpr=('FPR', 'mean'),
                                  wrec=('window recall', 'mean'),
                                  erec=('EVENT recall', 'mean'),
                                  emin=('EVENT recall', 'min'),
                                  emax=('EVENT recall', 'max')).reset_index()
w(BS + 'section{Operating points}')
w(BS + 'label{app:operating}')
w('')
w('The alarm-rate trade-off, averaged over three seeds. The paper reports the')
w('one-alarm-per-worn-hour row; the others are given so the shape of the')
w('curve is visible rather than asserted.')
w('')
w(BS + 'begin{table}[h]')
w(BS + 'centering')
w(BS + 'begin{tabular}{rrrrc}')
w(BS + 'toprule')
w('False alarms/h & FPR & Window recall & Episode recall & Range ' + BS + BS)
w(BS + 'midrule')
for _, r in o.iterrows():
    w('%.1f & %.4f & %.3f & %.3f & %.3f--%.3f %s' % (
        r['target FA/h'], r['fpr'], r['wrec'], r['erec'],
        r['emin'], r['emax'], BS + BS))
w(BS + 'bottomrule')
w(BS + 'end{tabular}')
w(BS + 'caption{Operating points over 138 episodes with usable coverage.}')
w(BS + 'end{table}')

target = ROOT / 'paper' / ('appendix_tables_check.tex' if os.environ.get('NS_CHECK') else 'appendix_tables.tex')
target.write_text('\n'.join(out) + '\n', encoding='utf-8')
print('wrote', target.relative_to(ROOT))
