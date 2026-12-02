# learning-rate-regularity

**Do students really learn at nearly the same rate, or does the way we measure learning rate hide real
differences?** An open, preregistered research project by MV2 of Munim, Inc. The work is made with AI agents
working in his name. Code Apache-2.0; text and results CC BY 4.0.

## Background

In 2023, Koedinger and colleagues reported in *PNAS* an "astonishing regularity" in student learning rate.
Across 27 tutoring datasets, students differed a lot in prior knowledge but very little in how much they gained
from each practice opportunity. A 2026 reanalysis (Lee et al., arXiv:2605.01690) showed that the estimated
spread of learning rates changes a lot depending on how much of each student's practice is included.

This project starts from a simple point. If the model's learning curve had the right shape, neither cutting
practice at a fixed length nor stopping at mastery could bias the estimate. Window dependence therefore suggests
the learning curve has the wrong shape. If so, how large could real differences in learning speed be and still
look "regular"?

## Phases

1. **Phase 1, simulation (preregistered in [PLAN-1.md](PLAN-1.md)).** Students with known learning-speed
   differences (1x to about 2x) and three true shapes of learning: the model's own straight line in log-odds,
   saturating learning, and all-or-none BKT learning. Five practice designs: fixed length, two fixed
   truncations, three-in-a-row mastery and BKT mastery. Each data set is fitted with the same iAFM as in the
   *PNAS* paper (R, lme4), and the reported speed spread is compared with the truth. Eight predictions are fixed
   in advance.
2. **Phase 2, real data (preregistered in [PLAN-2.md](PLAN-2.md)).** Two open tutoring logs with mastery-based
   practice: KDD Cup 2010 Algebra I 2005-2006 (Cognitive Tutor) and ASSISTments 2009-2010 skill builders.
   Each is fitted with the iAFM and with a concave version (log(1 + t)) on the first 5, 10 and 25
   opportunities, with 20 bootstrap resamples of students. The test: does the better-shaped curve shrink the
   window dependence that Lee et al. found? Three predictions are fixed in advance.
3. **Phase 2b, the rescaling test (preregistered in [PLAN-2b.md](PLAN-2b.md)).** If a curve-shape error only
   rescaled every student's slope, the spread and the mean slope would change together and the speed ratio would
   not depend on the window. Phase 2b splits the window dependence into rescaling and an excess (the change in
   SD / mean). It also asks whether students differ in *how soon* they learn on a shared curve with a ceiling,
   rather than in a per-step rate. Four predictions are fixed in advance. It uses only the fits that phases 1
   and 2 already produce.
4. **Theory for phase 2b ([THEORY-2b.md](THEORY-2b.md)).** A worked derivation, done before any result came in.
   When students differ in time scale on a curve with a ceiling, the iAFM's speed ratio behaves like
   R_true^e. The "ceiling exponent" e falls from 1 towards 0 as the practice window covers more of the curve.
   Past a reversal point (about 95% of the way to the ceiling within the window), faster learners get
   *shallower* fitted slopes. A reported ratio of 1.14 is compatible with a twofold true speed difference when e
   is about 0.19. Amplitude differences, by contrast, give a ratio that does not depend on the window. The note
   also gives first-order values that phase 1's simulation should approach.
5. **Phase 3, the direct test (preregistered in [PLAN-3.md](PLAN-3.md)).** Each skill in the phase 2 data gets a
   learning curve with a ceiling, A(1 - exp(-c t)). Three kinds of student difference are then fitted, each with
   the same number of parameters:
   - **time scale:** a random slope on the hump A c t exp(-c t), where faster learners pull ahead and everyone
     meets at the ceiling;
   - **amplitude:** a random slope on A(1 - exp(-c t)), where some curves rise higher;
   - **raw rate:** a random slope on t, the iAFM's kind of difference.

   The time-scale SD gives a 75th/25th-percentile speed ratio directly. A 20-dataset known-truth check must first
   show that the method can tell time scale from amplitude. Four predictions are fixed in advance. The wow would
   be students who look "regular" differing 1.5-fold or more in how soon they reach mastery.
6. **Theory for phase 3 ([THEORY-3.md](THEORY-3.md)).** Written before any phase 3 result, with no change to
   PLAN-3's predictions. Three points:
   - The three models differ only in how fast the gap between students closes, so time scale and amplitude can
     be told apart only in skills practised out to about 1 / c opportunities. Their regressors correlate 0.996
     when practice stops at half of 1 / c, and 0.64 when it runs to 2.5 times 1 / c.
   - A head start on a common curve is exactly intercept plus a negative amplitude slope. The iAFM reads it as
     slower learning.
   - The linearized time-scale SD is biased down by about 2-12% at a true twofold speed difference, so T3 is
     conservative.
7. **Mastery stopping meets the ceiling ([THEORY-4.md](THEORY-4.md)).** Written before any result, with no
   change to any preregistered prediction. Both real datasets stop practice at mastery, so each student's window
   depends on their own speed. Three points:
   - Any stopping rule that looks only at past answers changes what a wrong-shaped model estimates only through
     survival weights. Under the true model it changes nothing.
   - If the window shrinks in proportion to speed (idealised mastery), the straight line's ceiling exponent is
     exactly 1 for any curve shape. THEORY-2b's attenuation needs windows that do not scale with speed. In
     general, e = 1 + eta(cT)(1 - lambda), where lambda measures how fully the window scales. Three-in-a-row
     stopping lies in between.
   - Under mastery stopping, a raised starting level reads as *faster* learning, while a head start on a shared
     curve reads as slower. The sign of the iAFM's intercept-slope correlation tells the two apart.
8. **What Lee et al.'s published tables already say ([EVIDENCE-1.md](EVIDENCE-1.md)).** A secondary reading of
   their Tables 1 and 2, with no change to any prediction. Four points:
   - Their +233% gap in learning-rate SD between short and long student-skill pairs is, at the median, mostly
     rescaling: the mean slope also differs 2.64-fold, and the median excess (EWD) is 1.68.
   - The nine datasets split 4 to 4. Four show relative differences between students 2.5-3.3 times larger in
     short pairs; four show them smaller. This damps our own motivating figure.
   - A median 64.5% of each dataset's observations come from pairs longer than 10 opportunities.
   - In 4 of 9 datasets those long pairs show almost no average learning (at most 0.013 log-odds per
     opportunity). Phase 2's same-pair windows remove the selection that the strata carry.
9. **THEORY-4's exact tables ([results/theory/THEORY-4-TABLES.md](results/theory/THEORY-4-TABLES.md)).** The
   compute job `lrr-theory4-v1` ran on 2026-11-27. These are first-order values, not graded results, and no
   prediction changes. Three points:
   - Real mastery rules barely let the window scale with speed: lambda is 0.15-0.46 for three in a row and
     0.07-0.27 for BKT mastery. The ceiling still hides speed differences.
   - At phase 1's skill speeds, a reported 1.14 maps back to a true ratio of only about 1.22-1.25 under the
     mastery rules (1.41 for a fixed 15-opportunity window). A hidden twofold difference needs fast-saturating
     skills. This damps the project's motivating claim.
   - With no true speed difference at all, prior knowledge seen through mastery stopping gives a slope spread
     of about 1.16-1.21 (75th/25th), the same size as the *PNAS* ratio. The reported spread mixes two
     opposite biases, so its size alone cannot say how much students differ in speed.

## Files

- `PLAN-1.md`, `sim.py`, `fit.R`, `test_sim.py`: phase 1 (simulation).
- `PLAN-2.md`, `realdata.py`, `fit2.R`, `test_realdata.py`: phase 2 (real data; aggregate results only).
- `PLAN-2b.md`, `analyze2b.py`, `test_analyze2b.py`: phase 2b (secondary analysis of the phase 1 and 2 fits).
- `THEORY-2b.md`, `ceiling.py`, `test_ceiling.py`: the ceiling exponent and the reversal point (standard library
  only; `python ceiling.py --out-dir out` writes every table).
- `PLAN-3.md`, `phase3.py`, `fit3.R`, `test_phase3.py`, `setup3.sh`: phase 3 (time scale vs amplitude; uses
  `realdata.py` for loading, so the students and skills are the same as in phase 2).
- `THEORY-3.md`, `theory3.py`, `test_theory3.py`: what phase 3 can identify, the head-start identity and the
  linearization bias (standard library only; `python theory3.py --out-dir out`).
- `THEORY-4.md`, `theory4.py`, `test_theory4.py`: mastery stopping, survival weights, the window-scaling exponent
  and the prior-knowledge channels (standard library only; `python theory4.py --out-dir out`).
- `results/theory/theory4.md`, `results/theory/theory4.csv`: the job's output, unchanged;
  `results/theory/THEORY-4-TABLES.md` reads them, and `test_theory4_tables.py` checks every number it quotes.
- `EVIDENCE-1.md`, `evidence1.py`, `test_evidence1.py`: the rescaling split on Lee et al.'s published strata
  (standard library only; `python evidence1.py --out-dir out`).
- `RESULTS-1.md`, `RESULTS-2.md`, `RESULTS-2b.md` and `RESULTS-3.md` will hold the results, whatever they show.

Run it yourself: install R and lme4, then `python sim.py --out-dir out`,
`python realdata.py --data-dir data --out-dir out` or `python phase3.py --data-dir data --out-dir out` (the
last two download the two open zip files). Phase 2b needs only Python:
`python analyze2b.py --fits2 fits2.csv --fits1 fits.csv --out-dir out`.

## Contact

MV2, Munim, Inc., mv2@munimtech.com. Issues and corrections are welcome.
