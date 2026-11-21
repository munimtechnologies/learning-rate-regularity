# EVIDENCE-1: what Lee et al.'s published tables already say about rescaling

Written 2026-11-21 by MV2 of Munim, Inc., while the phase 1, 2 and 3 jobs are still waiting for compute. Made with
AI agents working in his name. Code (`evidence1.py`, `test_evidence1.py`) Apache-2.0, standard library only; text
CC BY 4.0. No preregistered prediction changes. This is a secondary reading of numbers that Lee et al. already
published, not a new fit, and no human expert has checked it yet.

## Why

PLAN-2b asks whether the window dependence Lee et al. (2026) found is a change of units (every student's slope
scaled by the same factor) or an excess: relative differences between students that really are larger when
less practice is seen. Its motivating figure, about 1.85, was a ratio of two medians from their truncation
analysis (+118% in the slope SD, +18% in the mean slope), because the paper gives no per-dataset truncation
table.

The paper does give per-dataset numbers in a second analysis. Its Table 2 fits the iAFM separately to short
student-skill pairs (at most 10 opportunities) and long pairs (more than 10) in 9 datasets, reporting the
slope SD and the mean slope for both. Its Table 1 gives, for all 26 datasets, the share of observations that come
from long pairs. Those numbers allow the PLAN-2b split per dataset, today.

## What we computed

For each Table 2 dataset: WDI = SD(short) / SD(long), MR = mean(short) / mean(long), and EWD = WDI / MR =
CV(short) / CV(long). EWD = 1 is pure rescaling. Table 2 prints three decimals, and some long-pair means are
0.002 or 0.003, so `evidence1.py` also gives the range of EWD over every value that rounds to the printed ones.
A dataset counts as "excess" only if that whole range is at or above 1.2 (PLAN-2b's threshold), and as "below
rescaling" only if the whole range is below 1. R is PLAN-2b's 75th/25th-percentile speed ratio,
(mean + 0.674 SD) / (mean - 0.674 SD), left blank when the 25th-percentile slope is not positive.

| dataset | % of obs in long pairs | EWD | EWD range | class | R short | R long |
|---|---|---|---|---|---|---|
| ds99 | 73 | 2.89 | 2.75-3.03 | excess | 2.03 | 1.27 |
| ds392 | 59 | 3.27 | 3.11-3.44 | excess | 1.58 | 1.15 |
| ds447 | 79 | 2.58 | 2.49-2.66 | excess | 4.60 | 1.67 |
| ds564 | 80 | 2.52 | 1.76-3.57 | excess | - | 18.7 |
| ds406 | 70 | 0.28 | 0.25-0.30 | below rescaling | 1.41 | 4.29 |
| ds565 | 71 | 0.69 | 0.66-0.72 | below rescaling | 1.56 | 1.94 |
| ds567 | 12 | 0.02 | 0.01-0.03 | below rescaling | 1.76 | - |
| ds1007 | 95 | 0.85 | 0.82-0.87 | below rescaling | 1.81 | 2.04 |
| ds566 | 82 | - | - | undefined (long mean -0.001) | 1.16 | - |

Every range end was worked out by hand and is pinned by a unit test, as are the bounds that decide each class.

## What we found

1. **Lee et al.'s +233% is, at the median, mostly rescaling.** The median SD ratio is 3.33. This reproduces the
   +233% in their text, which checks our transcription. The median mean-slope ratio is 2.64. So in the typical
   dataset, the mean slope of short pairs is also more than twice that of long pairs. The median EWD is 1.68
   (8 defined).
2. **The datasets split 4 to 4.** In four (ds99, ds392, ds447, ds564), relative differences between students are
   2.5 to 3.3 times larger in short pairs than in long ones (at least 1.76 times for any values that round to the
   printed ones). In the other four (ds406,
   ds565, ds567, ds1007) they are *smaller* in short pairs. In ds392 the speed ratio R is 1.58 in short pairs and
   1.15 in long ones, close to the *PNAS* "regular" value. In ds406, the largest dataset, it goes the other way:
   1.41 against 4.29.
3. **The regularity is estimated mostly on long pairs.** Across all 26 datasets in Table 1, a median 64.5% of
   observations come from pairs longer than 10 opportunities (at least half in 16 of 26; 67.9% of all
   observations, between 67.4% and 68.4% given rounding). A dataset's full-data iAFM is weighted by observations,
   so its learning-rate spread mostly describes those long sequences.
4. **Long pairs often show almost no learning.** The long-pair mean slope is at most 0.013 log-odds per
   opportunity in 4 of 9 datasets (ds406, ds564, ds566, ds567), against 0.011 to 0.157 in their short pairs. In a
   mastery tutor, a pair longer than 10 is one where the student had not reached mastery within 10 opportunities.
   That is the threshold Beck and Gong (2013) used to define "wheel-spinning" in ASSISTments. Not every one of the
   26 datasets uses mastery exit, so this is a reading, not a classification.

## What it means for the project

- **Honest damping of our own motivation.** PLAN-2b's 1.85 suggested a consistent excess. Lee et al.'s
  per-dataset strata do not show one: the excess is real and large in half of the datasets and reversed in the
  other half. A time-scale-on-a-ceiling account (THEORY-2b) predicts EWD > 1. It cannot explain the four reversed
  datasets by itself.
- **Strata are not windows.** Short and long pairs are different pairs, and under mastery stopping long pairs are
  selected for slow or stuck learning (THEORY-4 section 3: a student whose ceiling lies below the mastery level
  never stops). The reversed cases fit that selection: long pairs in ds406 and ds567 barely learn on average
  (means 0.013 and 0.002), so their CV is large because the mean is near zero, not because students differ a lot.
  Phase 2's design, the same pairs cut at 5, 10 and 25 with student bootstraps, removes this selection. That is
  why PLAN-2b's verdict must come from phase 2, not from these strata.
- **A sharper question for the write-up.** If about two thirds of the data behind each "regular" learning rate
  come from sequences past 10 opportunities, the claim needs splitting. Are students alike in how fast they
  learn, or alike in how little the stuck ones gain? Phase 2's ASSISTments fits report the window dependence.
  RESULTS-2 will set it next to these strata.

## Limits

- Secondary arithmetic on two published tables, transcribed by hand from the arXiv HTML of v2 (two independent
  reads agreed; the test that the median SD ratio gives +233% checks one column against the paper's text). No
  standard errors are published, so the ranges cover rounding only, not sampling noise. Long-pair means of 0.002
  or 0.003 are very noisy.
- Nine datasets, chosen by Lee et al. because both strata gave non-singular fits.
- The strata mix the window effect with selection of who has long pairs, as said above.
- The work was carried out with AI agents working in MV2's name, and no human expert has checked it yet.

## Reproduce

`python -m unittest -v test_evidence1` checks the transcription totals, every hand-computed ratio, range, class,
median and share. `python evidence1.py --out-dir out` writes `out/evidence1.md` and `out/evidence1.csv`.

## References

- Beck, J. E., & Gong, Y. (2013). Wheel-spinning: Students who fail to master a skill. *AIED 2013*, LNCS 7926,
  431-440. doi:10.1007/978-3-642-39112-5_44.
- Koedinger, K. R., Carvalho, P. F., Liu, R., & McLaughlin, E. A. (2023). An astonishing regularity in student
  learning rate. *PNAS*, 120(13), e2221311120.
- Lee, H., Lichand, G., Barnard, C., Klotz, L., Thille, C., Kim, Y., & Domingue, B. W. (2026). Revisiting the
  Regularity of Student Learning Rate: Sensitivity to Which Observations Are Included. L@S '26;
  arXiv:2605.01690v2 (Tables 1 and 2, CC BY 4.0).
