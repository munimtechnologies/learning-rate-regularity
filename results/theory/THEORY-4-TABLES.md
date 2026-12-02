# THEORY-4 tables: what the exact computation says

Written 2026-11-28 by MV2 of Munim, Inc. Made with AI agents working in his name. Text CC BY 4.0; the test
`test_theory4_tables.py` (repository root) is Apache-2.0 and checks every number below against the job's own
output files. No human expert has checked this yet.

The compute job `lrr-theory4-v1` ran `theory4.py` (published with [THEORY-4.md](../../THEORY-4.md)) on
2026-11-27. Its unit tests passed and it wrote [theory4.md](theory4.md) and [theory4.csv](theory4.csv), which are
published here unchanged. This note reads them. It changes no preregistered prediction in PLAN-1, PLAN-2,
PLAN-2b or PLAN-3. Phases 1, 2 and 3 are still waiting for compute, so nothing here is a graded result.
Everything is first order: no binomial noise, no random-effect shrinkage, one student-skill pair at a time.

## 1. The hand values hold

Every hand number in THEORY-4 is reproduced: S(X) and eta(X) at X = 0.5, 1.25 and 3; the reversal of the
fixed-window exponent near X = 2.69 (e = -0.001 there); the prior-knowledge channel +0.7647 and +3.6031 per logit
at x* = 1.25 and 3; and the head-start channel -0.5618 and -0.6412 at D = 1.25 and 3.

## 2. Real mastery rules are far from "the window scales with speed"

THEORY-4 showed that if each student's window shrinks in proportion to their speed (lambda = 1), the ceiling
stops hiding speed differences. The exact survival weights show that real mastery rules are nowhere near that.
Window scaling lambda over the 15 cells of table 3 (c = 0.05 to 0.40, intercepts -1.5, -0.5, 0.5):

| rule | lambda, min | lambda, max |
|---|---|---|
| three in a row, cap 25 (phase 2's ASSISTments window) | 0.149 | 0.321 |
| three in a row, cap 200 (practically uncapped) | 0.149 | 0.461 |
| BKT mastery at 0.95, cap 15 (phase 1's `bkt_mastery`) | 0.067 | 0.267 |
| idealised: stop at 80% of own gain (discrete) | 0.673 | 0.931 |

Three in a row cannot stop before three answers, and near p = 0.5 it often stops by luck, so a fast student's
window is not much shorter than a slow one's. The ceiling mechanism of THEORY-2b therefore survives mastery
stopping, in weakened form. In the idealised discrete rule, e stays between 0.98 and 1.04, as THEORY-4 predicts
for lambda = 1; the small departures from 1 come from whole-number windows.

## 3. But at phase 1's skill speeds, the ceiling hides less than a twofold difference

Table 4 gives the first-order exponent e for phase 1's population (truth T2, skills c = 0.05, 0.10, 0.15). A
reported ratio of 1.14 then maps back to a true ratio of 1.14^(1/e):

| rule | method | e | true ratio behind a reported 1.14 |
|---|---|---|---|
| first 5 | least squares | 0.785 | 1.18 |
| first 10 | least squares | 0.564 | 1.26 |
| fixed 15 | least squares | 0.384 | 1.41 |
| fixed 15 | logistic | 0.415 | 1.37 |
| three in a row (15) | least squares | 0.581 | 1.25 |
| three in a row (15) | logistic | 0.617 | 1.24 |
| BKT mastery (15) | least squares | 0.620 | 1.24 |
| BKT mastery (15) | logistic | 0.652 | 1.22 |

A twofold true difference behind 1.14 needs e at or below ln 1.14 / ln 2 = 0.189. Among the 45 mastery-rule
cells of table 3 (three in a row with cap 25 or 200, BKT), only 10 reach that (4, 4 and 2), and every one has a
fast-saturating skill, c >= 0.15. With fixed windows, 9 of 15 cells reach it at 15 opportunities and 12 of 15 at
25. So **THEORY-2b's "1.14 could hide a twofold difference" needs long fixed windows or fast-saturating skills.
Under mastery stopping at moderate skill speeds, the first-order answer is about 1.2 to 1.25, not 2.** This damps
the study's own motivating claim. Phase 1's simulation, with noise and shrinkage, decides it.

## 4. Prior knowledge alone, through mastery stopping, makes a spread of about the reported size

Table 4 also gives the spread of student slopes produced by prior knowledge alone, when every student has the
same speed (truth T2 at level 0, intercept SD 1). With fixed windows and least squares it is exactly zero. Under
mastery stopping it is not. If the slope distribution is roughly normal, the 75th/25th percentile ratio of slopes
is (m + 0.674 sd) / (m - 0.674 sd):

| rule | method | mean slope | SD from prior knowledge | implied 75th/25th ratio | sign of corr. with prior knowledge |
|---|---|---|---|---|---|
| fixed 15 | least squares | 0.0984 | 0.0000 | 1.00 | (none; SD is zero) |
| fixed 15 | logistic | 0.0998 | 0.0032 | 1.04 | + |
| three in a row (15) | least squares | 0.1150 | 0.0124 | 1.16 | + |
| three in a row (15) | logistic | 0.1168 | 0.0153 | 1.19 | + |
| BKT mastery (15) | least squares | 0.1193 | 0.0147 | 1.18 | + |
| BKT mastery (15) | logistic | 0.1206 | 0.0172 | 1.21 | + |

So with **no true difference in speed at all**, a ceiling plus mastery stopping gives a learning-rate spread
(about 1.16 to 1.21) of the same size as the ratio of about 1.14 behind the *PNAS* headline (Koedinger et al.
2023; that figure comes from opportunities to 80% accuracy, not directly from a slope ratio). Students who start
higher reach the mastery level earlier on their curve and are read as faster. That points the other way from
section 3: part of the small spread the iAFM reports may be prior knowledge seen through the stopping rule, not
speed.

Together, sections 3 and 4 say the iAFM's learning-rate spread under mastery stopping mixes two opposite
first-order biases, a ceiling that hides speed differences and a stopping rule that turns prior knowledge into
apparent speed. Its size alone cannot tell how much students really differ in speed. That is why phase 3 fits the
curve shape directly, and why THEORY-4's sign test (positive intercept-slope correlation from raised starting
levels, negative from head starts on a shared curve) matters for phase 2.

## What phase 1 should show, if this is right

- Truth T2 at level 0 (no true speed differences): student-slope SD above `full15`'s under `three_in_a_row`
  and `bkt_mastery`, with a positive intercept-slope correlation. Shrinkage in lme4 may absorb much of an SD of
  0.012 to 0.017, so a smaller fitted spread would not by itself refute section 4. A negative correlation would.
- Truth T2 at level 0.5 (true ratio 1.96): R_est near 1.5 under the mastery rules and near 1.3 under `full15`.

## Prior work (searched 2026-11-28)

Searches of the web, arXiv and EDM proceedings for mastery stopping, attrition bias, the iAFM learning-rate
spread and the intercept-slope correlation found no derivation of these effects. Lee et al. (L@S '26,
[arXiv:2605.01690](https://arxiv.org/abs/2605.01690)) name mastery-based exit as a possible cause of the window
sensitivity without deriving it. Goutte, Durand and Leger (AIED 2018) and Pelanek's "mastery attrition bias"
concern aggregate AFM learning curves. Noh et al. (EDM 2026, [arXiv:2605.21613](https://arxiv.org/abs/2605.21613))
simulate mastery learning but study overpractice, not learning-rate estimates.

## Limits

First order only: no binomial noise, no shrinkage, one exponential family of curves, and phase 1's simulated
population, which was our own choice. The normal approximation in section 4 is ours; the slope distribution is
computed at three quadrature points. Nothing here is a graded result, and no prediction has been changed.
