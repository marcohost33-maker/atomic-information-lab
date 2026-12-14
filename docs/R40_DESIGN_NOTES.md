# R40 design notes (candidate, NOT registered)

Status: input for the next registered run. Nothing here is a registration, a prediction or a
result. It collects what the cross-family review of R39 (007acc2, 2026-12-09, reviewed head
`978da03`; NR-01 to NR-03, recorded in `docs/HYBRID_LADDER_PROTOCOL.md` under *Cross-family review
of the outcome*) and an external literature check of the same day ask of R40. The protocol of R40
fixes its own rules before any run; these notes do not bind it.

Provenance: every rule names its source. "Own derivation" means derived here and checked
numerically, not taken from a publication. "Policy" means a design choice for which no
established procedure was found.

## Rules

1. **Primary score: paired Brier difference against the simulated bit `Y`, not against a
   reference filter `R`.** If `Y | observations ~ Bernoulli(T)` and the candidates `A`, `B`
   depend only on the observations and their own random streams, then
   `E[(B-Y)^2 - (A-Y)^2 | obs] = (B-T)^2 - (A-T)^2`, because the term `T(1-T)` cancels. The
   difference of expected Brier scores against `Y` therefore equals `D_T` exactly, while the
   difference against `R` is `D_T - 2 E[(B-A)(R-T)]` and can flip sign (R39 review: `T=.5,
   A=.6, B=.7, R=.8` gives `.03` against `Y` in expectation and `-.03` against `R`).
   Source: strict propriety of the Brier score, Gneiting & Raftery (2007), JASA 102:359-378,
   eq. (7); the cancellation is an own derivation (checked numerically, deviation <= 2.2e-16).

2. **`Y` comes from the same model that defines `T`; it never enters a filter.** Both filters see
   the same observation sequence (pairing lowers variance; it is not needed for unbiasedness),
   each with its own random stream. Own derivation from rule 1.

3. **Log score only as a secondary score, with a pre-registered clip.** A degenerate particle
   set can output 0 or 1 and make the log score infinite. Policy.

4. **The unit of inference is the base-setting cluster, not the cell.** The 40 cells share 8
   base settings and one model (R39 review NR-03). Primary test: t-test on the 8 cluster means
   of the paired difference with 7 degrees of freedom (Ibragimov & Mueller, t-statistic based
   inference with few clusters; conservative for alpha <= 0.0833 by Bakirov & Szekely).
   Robustness: exact sign-flip test over all 2^8 = 256 sign patterns. Diebold-Mariano and
   Giacomini-White frame the comparison but rest on time-series asymptotics that 8 clusters do
   not support.

5. **The number of confirmatory comparisons is limited by the cluster count.** With 8 clusters
   the smallest exact two-sided p of the sign-flip test is 2/256 = 0.0078. Holm at family-wise
   0.05 needs 0.05/k >= 0.0078, so at most k = 6 confirmatory comparisons can ever be rejected
   by that test; more clusters are needed for more. If a wild cluster bootstrap is used, use
   Webb six-point weights, not Rademacher (Webb, QED working paper 1315: Rademacher weights
   "perform poorly with fewer than eleven clusters").

6. **`R` only as a diagnostic.** Report `D_R` together with the Cauchy-Schwarz bound
   `|D_R - D_T| <= 2 sqrt(E[(B-A)^2] U)`, where `U` is an upper limit on `E[(R-T)^2]`. A sign
   against `R` counts only where `|D_R|` exceeds that bound. `U` must cover bias as well as
   variance: spread over seeds measures variance only; bias needs an N / 2N / 4N ladder of the
   reference or a second, independent reference family (SMC bias is of order 1/N). Policy; no
   established certification procedure was found.

7. **Where `T` is exact, measure the reference directly.** On short plans or finite state spaces
   compute `T` exactly (forward algorithm) and report `E[(R-T)^2]` there; R39 already has exact
   short plans as a positive control. Policy.

8. **Cost matching is registered, one arm primary.** Efficiency is variance times cost (Glynn &
   Whitt 1992). Register equal particle count and equal deterministic cost (particle-steps) as
   separate arms and name one primary; wall-clock time on a laptop is reported only.

## What R40 must not do

- No claim about real instruments from synthetic simulations (R39 review).
- No threshold tuned on R38/R39 data reused as confirmatory: freeze the R39 thresholds (9N/16 and
  N/4) and draw new plan lengths and strata before any result is seen (R39 review, NEXT).
- No count of confirmations read as calibration (12 of 12 is not calibration; R39 review NR-03).

## Sources (retrieved 2026-12-09)

- Gneiting, T. & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and
  estimation. JASA 102(477), 359-378.
- Ibragimov, R. & Mueller, U. K. t-statistic based correlation and heterogeneity robust
  inference (slides, princeton.edu/~umueller/tstat_slides.pdf).
- Webb, M. D. Reworking wild bootstrap based inference for clustered errors. Queen's
  University QED Working Paper 1315.
- Cameron, A. C., Gelbach, J. B. & Miller, D. L. (2008). Bootstrap-based improvements for
  inference with clustered errors. RESTAT (NBER t0344).
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scand. J. Statist.
- Glynn, P. W. & Whitt, W. (1992). The asymptotic efficiency of simulation estimators.
  Operations Research 40(3).
- Diebold, F. X. (2015). Comparing predictive accuracy, twenty years later (NBER w18391);
  Giacomini, R. & White, H. (2006). Econometrica 74(6), 1545-1578. Framing only.
