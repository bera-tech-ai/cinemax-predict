# Cinemax Predict — Backtest Report (Improvement round 2)

Date: 2026-12-08. Model: the fix-round model is still the live model — this
round tried to beat it and did not. Read the verdict first.

## Verdict (plain): round 2 made the model WORSE — reverted

Every round-2 change hurt out-of-sample on the walk-forward folds, and the
fix-round `corrected` model remains the best on **every** pooled market.
The live model therefore reverts to `corrected` (stored in
`predictions.model_params` under key `live`; the round-2 fit is preserved
under key `round2` for the record). The launch bar is unchanged and still
not met: BTTS and over/under do not beat their base rates.

Pooled F1+F2 (n = 322), pick accuracy vs naive base rate:

| Market | Baseline | Corrected (live) | v2 | v2b | Base rate |
|---|---|---|---|---|---|
| 1X2 favourite | 47.5% | **49.1%** | 46.9% | 46.9% | 33.3% |
| 1X2 Brier | 0.634 | **0.629** | 0.640 | 0.637 | 0.667 |
| Over 2.5 goals | 58.7% | **58.7%** | 53.7% | 53.7% | 57.5% |
| BTTS yes | 56.2% | **56.5%** | 55.9% | 55.9% | 56.5% |
| Over 9.5 corners | 57.5% | **57.5%** | 46.9% | 46.9% | 52.5% |
| Over 3.5 cards | 57.5% | **57.5%** | 55.9% | 55.9% | 51.9% |

The v2 numbers are worse than `corrected` on all six markets pooled, and
worse than the naive base rate on over/under (53.7% vs 57.5%) and corners
(46.9% vs 52.5%). Nothing here is cherry-picked: v2 loses to `corrected`
in all three folds on favourite accuracy and Brier, and on over/under in
all three folds. The details — including *why* each change failed — are
below, because the failure modes are the useful part.

## What round 2 tried, and why each piece failed

### 1. Shots-on-target blend (the goals-model upgrade)

The goals lambda was blended with a shots-on-target lambda:
λ = w·λ_goals + (1−w)·λ_SOT, where λ_SOT comes from a team's SOT-for
rate relative to the league average times the opponent's SOT-against
rate, times league average goals. SOT is the right signal to try: the
feed's total-shots field is dead (all zeros in all 481 stored matches —
a real data finding, not a code bug), while SOT is real (avg 5.4 per
home team per game). Off-target shots are real too, so total shots could
be reconstructed as SOT + off-target if SOT alone ever looks promising.

**Why it failed.** The blend weight fitted on the nested holdout is
unstable across folds — w = 0.25 (F1), 0.75 (F2), 1.0 (F3) — no stable
optimum, which already says the SOT signal adds little reliable
information beyond goals. Worse, the SOT channel carries a *stronger*
home advantage than goals do (league SOT home/away ratio ≈ 1.42 in the
Premier League, vs ≈ 1.33 for goals), and the gamma correction was
fitted for the goals channel, so blending SOT in reintroduces the home
bias the fix round cured: in F1 (w = 0.25, mostly SOT) the v2 model
predicted 54.6% home wins vs 48.0% actual, against 46.0% for
`corrected`. Pooled, v2 predicts 51.8% home wins vs 45.3% actual —
the home overrating is back. A SOT blend would need its own
home-advantage correction for the SOT channel, fitted separately; that
was not done here.

### 2. Platt calibration of the totals probabilities

Each totals market got a 2-parameter logistic correction
(p_cal = sigmoid(a + b·logit(p))), fitted on a 21-day nested holdout
inside the training window. **It overfit badly.** The fitted parameters
swing wildly between folds — e.g. corners: F1 (a=1.25, b=0.175), F2
(a=−0.15, b=0.375), F3 (a=0, b=0.55) — because a 21-day holdout
(~110–190 matches) does not pin down 2 parameters per market. The F1
fit is the smoking gun: it flattened every corners probability to
≈0.78, so the model picked "over" on nearly every F1 test match and
scored 46.6% (the always-over rate) against 58.1% for `corrected`.
Pooled, Platt made the totals probabilities *less* calibrated, not
more: corners predicted 60.5% over vs 52.5% actual (raw: 49.2%),
cards 64.6% vs 51.9% (raw: 58.4%). Two parameters on ~150 matches
cannot fix a calibration gap; it needs a much larger calibration set
or a single global intercept.

### 3. Gamma shrinkage (Premier League fix)

Per-league gamma is now shrunk toward the n-weighted cross-league mean
(K = 60 effective matches): PL 0.85 → 0.88, Serie A 0.79 → 0.83,
Bundesliga 0.87 → 0.89, LaLiga 1.05 → 1.01, UCL 1.03 → 0.99. It helped
exactly the league it targeted — PL Brier improved 0.672 → 0.651 with
favourite accuracy unchanged at 41.5% — but hurt Serie A (favourite
60.0% → 53.8%), LaLiga (47.4% → 43.9%) and UCL (Brier 0.664 → 0.705),
so the pooled effect is negative. The PL diagnosis itself is in the
home-win rates: PL home wins were 37.5% in F1's training window vs
48.0% in its test window, 40.4% vs 42.5% in F2, 42.4% vs 36.7% in F3.
PL home advantage genuinely *moves around* window to window; any fixed
gamma fitted on past data will be wrong out of sample about half the
time, and shrinking it only softens the mistake.

### 4. Bivariate Poisson (Maher)

Correlation c fitted at 0.05 in all three folds (nested-holdout
log-likelihood better than independent by ~2–11 points) and 0 on the
live full-window fit. Out of sample it adds nothing: v2b ≈ v2 on every
market (pooled Brier 0.637 vs 0.640; per-league numbers nearly
identical). The Dixon–Coles correction already handles the low-score
region, so there is no extra correlation left to model.

### 5. Widened rho grid

UCL's rho now fits at 0.42 (past the old +0.30 edge), with the narrow
(±0.30) fit kept at 0.30 so the `corrected` variant still reproduces
the fix-round model exactly. The wider grid is kept — it is the
correct fit for UCL — but rho contributes almost nothing anywhere
else, as in the fix round.

## Method (round 2)

- Same walk-forward folds as the fix round (F1 n=148, F2 n=174, F3
  n=126). **No fresh holdout (F4):** the incremental collector found
  no finished matches after 2026-12-07 yet (Dec 8 games are this
  evening), so F1+F2 remain the pooled headline (n=322).
- Four variants on identical folds: `baseline` (Phase 1), `corrected`
  (fix round), `v2` (shrunk gamma, wide-grid rho, goals+SOT blend,
  Platt totals), `v2b` (v2 with Maher bivariate scorelines, no DC).
- Round-2 parameters (w, c, Platt) are fitted per fold on a 21-day
  nested holdout inside that fold's training window only — never on
  the test fold. Ratings + gamma/rho for the nested fit come from the
  pre-holdout window (computeRatings with persist:false; the DB is
  untouched).
- **Verification:** F3 `baseline` (45.2%, Brier 0.671) and F3
  `corrected` (47.6%, 0.663) reproduce the fix-round numbers exactly,
  so the refactor changed nothing about the old models.
- The live fit (full window, nested holdout 2026-11-17..2026-12-07,
  n=174): w=0.75, c=0. Saved to `predictions.model_params` under key
  `round2`; key `live` is the `corrected` model.

## Fitted round-2 parameters per fold

| Fold | Nested holdout | n | w | c | ll(v2) | ll(v2b) |
|---|---|---|---|---|---|---|
| F1 | 2026-10-04..10-24 | 156 | 0.25 | 0.05 | −523.11 | −511.98 |
| F2 | 2026-10-20..11-09 | 191 | 0.75 | 0.05 | −602.20 | −599.86 |
| F3 | 2026-11-03..11-23 | 114 | 1.00 | 0.05 | −355.03 | −352.76 |

Platt (a, b) per fold — note the instability, especially F1's corners
(1.25, 0.175) and cards (1.25, 0.125):

| Fold | Over 2.5 | BTTS | Corners | Cards |
|---|---|---|---|---|
| F1 | (0.475, 0.275) | (0.475, 0.100) | (1.250, 0.175) | (1.250, 0.125) |
| F2 | (−0.425, 1.200) | (0.000, 0.550) | (−0.150, 0.375) | (−0.200, 0.900) |
| F3 | (−0.225, 0.875) | (−0.125, 0.700) | (0.000, 0.550) | (−0.125, 1.200) |

## Results — per fold

| Fold | Variant | Fav acc. | Brier | Over 2.5 | BTTS | Corners | Cards |
|---|---|---|---|---|---|---|---|
| F1 | baseline | 51.4% | 0.611 | 60.8% (57.4) | 57.4% (56.1) | 58.1% (46.6) | 56.1% (53.4) |
| F1 | corrected | 52.0% | 0.607 | 62.2% (57.4) | 56.1% (56.1) | 58.1% (46.6) | 56.1% (53.4) |
| F1 | v2 | 49.3% | 0.627 | 57.4% (57.4) | 56.1% (56.1) | 46.6% (46.6) | 53.4% (53.4) |
| F1 | v2b | 49.3% | 0.626 | 57.4% (57.4) | 56.1% (56.1) | 46.6% (46.6) | 53.4% (53.4) |
| F2 | baseline | 44.3% | 0.654 | 56.9% (57.5) | 55.2% (56.9) | 56.9% (57.5) | 58.6% (50.6) |
| F2 | corrected | 46.6% | 0.648 | 55.7% (57.5) | 56.9% (56.9) | 56.9% (57.5) | 58.6% (50.6) |
| F2 | v2 | 44.8% | 0.652 | 50.6% (57.5) | 55.7% (56.9) | 47.1% (57.5) | 58.0% (50.6) |
| F2 | v2b | 44.8% | 0.646 | 50.6% (57.5) | 55.7% (56.9) | 47.1% (57.5) | 58.0% (50.6) |
| F3 | baseline | 45.2% | 0.671 | 57.9% (60.3) | 59.5% (60.3) | 56.3% (58.7) | 57.9% (50.8) |
| F3 | corrected | 47.6% | 0.663 | 57.9% (60.3) | 59.5% (60.3) | 56.3% (58.7) | 57.9% (50.8) |
| F3 | v2 | 46.0% | 0.660 | 50.8% (60.3) | 51.6% (60.3) | 56.3% (58.7) | 55.6% (50.8) |
| F3 | v2b | 46.0% | 0.655 | 50.8% (60.3) | 49.2% (60.3) | 56.3% (58.7) | 55.6% (50.8) |

Base rates in brackets. v2 loses to `corrected` on favourite accuracy
and Brier in all three folds, and on over/under in all three folds.

## Calibration, pooled (mean predicted probability vs actual frequency)

| Outcome | Corrected pred. | v2 pred. | Actual |
|---|---|---|---|
| Home win | 46.6% | 51.8% | 45.3% |
| Draw | 21.9% | 21.2% | 22.0% |
| Away win | 31.5% | 27.0% | 32.6% |
| Over 2.5 | 60.8% | 57.9% | 57.5% |
| BTTS yes | 60.4% | 58.6% | 56.5% |
| Over 9.5 corners | 49.2% | 60.5% | 52.5% |
| Over 3.5 cards | 58.4% | 64.6% | 51.9% |

The 1X2 calibration the fix round achieved is broken again by v2
(home overrated by 6.5 points, away underrated by 5.6). The totals
calibration is worse too: Platt pushed corners and cards further from
actual, not closer.

## Per-league 1X2, pooled F1+F2

| League | n | Corrected fav | Corrected Brier | v2 fav | v2 Brier |
|---|---|---|---|---|---|
| Serie A | 65 | 60.0% | 0.572 | 53.8% | 0.591 |
| Ligue 1 | 52 | 51.9% | 0.625 | 48.1% | 0.635 |
| Bundesliga | 47 | 51.1% | 0.642 | 51.1% | 0.649 |
| LaLiga | 57 | 47.4% | 0.616 | 43.9% | 0.640 |
| Premier League | 65 | 41.5% | 0.672 | 41.5% | 0.651 |
| Champions League | 36 | 38.9% | 0.664 | 41.7% | 0.705 |

The only league where v2 beats `corrected` is the Premier League's
Brier (0.651 vs 0.672) — the shrinkage working as designed, but not
enough to offset the damage elsewhere. The Premier League remains the
weakest league on favourite accuracy (41.5%) in both variants.

## Daily refresh (new in this round)

`node collect.js --incremental` collects only days not yet stored
(from the last stored date to today), skips the stats API call for
matches that already have stats, and recomputes ratings over the FULL
stored window — never over just the new days. Verified by running it
twice in a row: the second run fetched almost nothing (2 day-lists, 0
stats calls) and left the ratings byte-identical (md5 hashes of
`team_ratings` and `league_averages` unchanged). Daily command (run
from `~/workspace/cinemax-predict`):

```sh
node collect.js --incremental
```

`--since YYYY-MM-DD` does the same from a given date. No schedule was
set up; that is a separate step. The collector also now writes the
narrow-grid gamma/rho to `league_averages.gamma_narrow` /
`rho_narrow`, which is what the live `corrected` model reads.

## What would have to improve next

1. **The SOT blend needs its own home-advantage correction.** The
   SOT channel's home tilt (≈1.42 in the PL) exceeds the goals
   channel's (≈1.33). Either fit a separate gamma for the SOT lambda,
   or blend on venue-neutralised SOT rates. Do not re-try the plain
   blend — it was tested and it hurts.
2. **Totals calibration needs a bigger calibration set or a simpler
   correction.** A single global intercept per market, fitted on the
   full training window's out-of-fold predictions, would be stabler
   than 2-parameter Platt on 21 days. Or skip calibration: the raw
   totals probabilities were already close (over 60.8% vs 57.5%
   actual, BTTS 60.4% vs 56.5%).
3. **More history.** The collector running daily grows the window;
   re-backtest monthly. The most reliable gains so far came from more
   data, not cleverer models.
4. **BTTS / over-under remain the hard markets.** Plain Poisson plus
   the fix-round corrections cannot beat always-yes / always-over on
   them. A genuinely different goals model (e.g. expected goals from
   shot quality, or a team-form model with more features) is the next
   real step — not another tweak to this one. Injuries / lineups
   (already planned) may help the 1X2 edge further.

---

# Cinemax Predict — Backtest Report (Phase 1 fix round)

Date: 2026-12-08. Model: Poisson goals model + fitted home-advantage
correction (gamma) + Dixon–Coles draw correction (rho). No LLM involved.

## What changed since the first backtest

The first backtest (below, kept as history) found two problems: the model
overrated home wins by ~12 points (53.4% predicted vs 41.3% actual) and
its 1X2 Brier score (0.671) was no better than guessing a third each.
The fix round changed the model in two ways, both fitted from the training
data — nothing hardcoded:

1. **Home-advantage correction (gamma).** The old model took home
   advantage straight from the league's home/away goal averages. Now a
   per-league correction factor gamma is fitted by maximum likelihood on
   the training matches: expected home goals are multiplied by gamma and
   away goals divided by it, which corrects the home/away *split* while
   preserving total goals (the totals markets were already well
   calibrated). Gamma < 1 means the raw goal averages overstated home
   advantage. Fitted gamma runs 0.79–1.05 across leagues — home advantage
   genuinely differs by league (Bundesliga's raw goal ratio is 1.56,
   Serie A's is 1.15), so one global factor would be wrong.
2. **Dixon–Coles draw correction (rho).** The four low scorelines (0-0,
   1-0, 0-1, 1-1) get the standard Dixon–Coles adjustment, with rho
   fitted per league by the same maximum-likelihood grid search
   (gamma 0.70–1.10, rho −0.30–+0.30). Negative rho adds draws; positive
   rho removes them. The scoreline matrix is renormalised after the
   adjustment so probabilities still sum to 1.

## Method (fix round)

- **Walk-forward validation, 3 folds.** Ratings and gamma/rho are fitted
  on each fold's training window only, then scored on that fold's test
  window. Two variants are scored on identical folds: `baseline` (the
  Phase 1 model exactly — gamma = 1, rho = 0) and `corrected` (fitted
  gamma + rho). The F3 baseline reproduces the first backtest's numbers
  exactly, which verifies the refactor changed nothing about the old model.
  - F1: train 2026-08-25..2026-10-24, test 2026-10-25..2026-11-08 (n=148)
  - F2: train 2026-08-25..2026-11-09, test 2026-11-10..2026-12-07 (n=174)
  - F3: train 2026-08-25..2026-11-23, test 2026-11-24..2026-12-07 (n=126,
    the original holdout, kept for continuity; it overlaps F2's test
    window, so it is NOT pooled)
- **Pooled headline: F1+F2 (n=322, non-overlapping test windows).**
- A "pick" means taking the side with probability > 0.5. Every market is
  scored against its naive base rate — the accuracy of always picking the
  majority outcome.

## Fitted gamma / rho (full-window live fit, 701 matches)

| League | gamma | rho | Training n |
|---|---|---|---|
| Premier League | 0.85 | 0.00 | 129 |
| LaLiga | 1.05 | −0.13 | 135 |
| Serie A | 0.79 | +0.14 | 129 |
| Bundesliga | 0.87 | +0.10 | 103 |
| Ligue 1 | 1.02 | −0.05 | 108 |
| Champions League | 1.03 | +0.30 | 97 |

Notes: gamma below 1 in four leagues means the raw goal averages
overstated home advantage there. Rho is small and inconsistent in sign
across leagues and folds (LaLiga negative, UCL positive) — there is no
stable, league-wide draw signal in this data. UCL's rho sits at the
+0.30 grid edge in every fold: UCL genuinely has far fewer draws than
Poisson predicts (8.9% in training), and the grid should be widened for
it. That is a follow-up, not a silent fix — it only affects 36 pooled
matches.

## Results — pooled F1+F2 (n = 322)

| Market | Baseline pick acc. | Corrected pick acc. | Naive base rate |
|---|---|---|---|
| 1X2 favourite | 47.5% | **49.1%** | 33.3% (random) |
| 1X2 Brier score | 0.634 | **0.629** | 0.667 (always ⅓,⅓,⅓) |
| Over 2.5 goals | 58.7% | 58.7% | 57.5% (always "over") |
| BTTS yes | 56.2% | 56.5% | 56.5% (always "yes") |
| Over 9.5 corners | 57.5% | 57.5% | 52.5% (always "over") |
| Over 3.5 cards | 57.5% | 57.5% | 51.9% (always "over") |

## Calibration, pooled (mean predicted probability vs actual frequency)

| Outcome | Baseline predicted | Corrected predicted | Actual |
|---|---|---|---|
| Home win | 51.1% | **46.6%** | 45.3% |
| Draw | 21.8% | 21.9% | 22.0% |
| Away win | 27.0% | **31.5%** | 32.6% |
| Over 2.5 | 61.6% | 60.8% | 57.5% |
| BTTS yes | 60.2% | 60.4% | 56.5% |
| Over 9.5 corners | 49.2% | 49.2% | 52.5% |
| Over 3.5 cards | 58.4% | 58.4% | 51.9% |

The home/away calibration gap is fixed: baseline overrated home wins by
5.8 points and underrated away wins by 5.6; the corrected model is within
~1 point on all three outcomes. The draw probability barely moved
(21.8% → 21.9%) because the fitted rhos are small and mixed in sign —
and pooled, draws were 22.0% actual, so there was no draw gap to fix on
this sample. The draw problem in the first backtest (26.2% actual draws
in F3) was partly that one window being draw-heavy: F1 had only 17.6%
draws, F2 25.9%, F3 26.2%. Draw rates swing a lot window to window.
One remaining calibration wrinkle: the totals probabilities run a few
points hot on the "over/yes" side (over 2.5 predicted 60.8% vs 57.5%
actual; BTTS 60.4% vs 56.5%; cards 58.4% vs 51.9%), even though the
picks still beat their base rates on corners and cards.

## Per-fold results

| Fold | Variant | n | Fav acc. | Brier | Over 2.5 | BTTS | Corners | Cards |
|---|---|---|---|---|---|---|---|---|
| F1 | baseline | 148 | 51.4% | 0.611 | 60.8% (57.4) | 57.4% (56.1) | 58.1% (46.6) | 56.1% (53.4) |
| F1 | corrected | 148 | 52.0% | 0.607 | 62.2% (57.4) | 56.1% (56.1) | 58.1% (46.6) | 56.1% (53.4) |
| F2 | baseline | 174 | 44.3% | 0.654 | 56.9% (57.5) | 55.2% (56.9) | 56.9% (57.5) | 58.6% (50.6) |
| F2 | corrected | 174 | 46.6% | 0.648 | 55.7% (57.5) | 56.9% (56.9) | 56.9% (57.5) | 58.6% (50.6) |
| F3 | baseline | 126 | 45.2% | 0.671 | 57.9% (60.3) | 59.5% (60.3) | 56.3% (58.7) | 57.9% (50.8) |
| F3 | corrected | 126 | 47.6% | 0.663 | 57.9% (60.3) | 59.5% (60.3) | 56.3% (58.7) | 57.9% (50.8) |

Base rates in brackets. The correction improves favourite accuracy and
Brier in **every** fold. Totals markets are untouched by gamma/rho except
through the 1X2 split (gamma preserves total goals), so over/under, BTTS,
corners and cards are identical between variants except for rounding —
their movement between folds is the data, not the fix.

## Per-league 1X2, pooled F1+F2 (corrected)

| League | n | Favourite accuracy | Brier |
|---|---|---|---|
| Serie A | 65 | 60.0% | 0.572 |
| Ligue 1 | 52 | 51.9% | 0.625 |
| Bundesliga | 47 | 51.1% | 0.642 |
| LaLiga | 57 | 47.4% | 0.616 |
| Premier League | 65 | 41.5% | 0.672 |
| Champions League | 36 | 38.9% | 0.664 |

Two leagues stay weak: the Premier League (41.5% favourite accuracy,
Brier 0.672 — worse than uniform) and the Champions League (38.9%).
Worse, the correction slightly *hurt* the Premier League (baseline was
43.1% / 0.654): its fitted gamma (0.80–0.90) overshoots out of sample.
Serie A is the strongest league by a clear margin.

## Verdict (plain)

The fix worked, but the model still does not pass as a whole. Plainly:

- **Fixed:** the calibration problem this round targeted. The 1X2
  probabilities are now well calibrated (home/away within ~1 point of
  actual, pooled) and the Brier score beats uniform in every fold
  (pooled 0.629 vs 0.667; the first backtest's 0.671 did not). Favourite
  picking improved in every fold (pooled 49.1% vs 33.3% random).
- **Still failing:** BTTS has no edge at all (56.5% vs a 56.5% base
  rate), over/under beats its base rate by only ~1 point pooled and
  loses to it in two of the three folds, and the Premier League and
  Champions League remain weak — the Premier League's Brier is worse
  than guessing a third each. The Dixon–Coles correction contributed
  almost nothing: fitted rhos are small, mixed in sign, and the draw
  probability barely moved.
- **What does have a real edge, pooled:** picking the 1X2 favourite
  (49.1%), over 9.5 corners (+5.0 points over base), over 3.5 cards
  (+5.6 points). Those three, and only those, beat their naive base
  rates on the pooled 322-match sample.

So: a site could honestly show the favourite, corners and cards markets
with these calibrated probabilities — but showing over/under and BTTS as
confident predictions would still be misleading, and the Premier League
(the league most users would look at first) is the model's worst. **No
site goes live on these numbers yet.** The bar stays where it was.

What would have to improve next:

1. **More history.** 701 matches is still small; the collector running
   daily grows the training window by itself, and the walk-forward
   backtest should be re-run monthly. Per-league numbers on n=36–65 are
   still noisy.
2. **Premier League / Champions League.** Investigate why the PL is the
   weakest league and why the gamma correction overshoots there; widen
   the rho grid for UCL (its fit sits at the +0.30 edge).
3. **BTTS / over-under.** These need a better goals model than plain
   Poisson (e.g. a bivariate or zero-inflated variant), or they stay
   unshown.
4. **Injuries / lineups** (already planned for later) may help the
   1X2 edge further — a missing star striker is exactly the kind of
   signal a goals model cannot see in scores alone.

---

# Original Phase 1 backtest (kept as history)

Date: 2026-12-08. Model: Poisson goals model, no LLM involved.

## Method

- **Train window:** finished matches 2026-08-25 → 2026-11-23 (575 matches).
- **Holdout:** finished matches 2026-11-24 → 2026-12-07 (126 matches).
- No leakage: holdout matches never entered the ratings. Ratings are
  recency-weighted (30-day half-life) attack/defence strengths, shrunk
  toward the league average for thin histories.
- **Leagues:** Premier League, LaLiga, Serie A, Bundesliga, Ligue 1,
  Champions League.
- A "pick" means taking the side with probability > 0.5 (favourite for 1X2,
  over for totals). Every market is scored against its naive base rate —
  the accuracy of always picking the majority outcome — because beating
  the base rate is the real test, not beating 50%.

## Data collected

- 701 finished matches stored (105 days, 2026-08-25 → 2026-12-07), 137 team
  ratings, 481 matches with full per-match stats.
- 220 of the 701 matches have no stats: the stats endpoint only returns
  per-match stats (corners, cards, etc.) for roughly the last ~60 days.
  Goals/scores are always present, so 1X2 / over-under / BTTS train on the
  full window while corners/cards train on the stats-covered window only.
- 21 Sep – 6 Oct 2026 had no league matches at all — a combined three-week
  international break (verified against the real fixture calendar), not a
  data gap. A second break (9–17 Nov) also sits inside the training window.
- UCL qualifying matches in August are labelled Champions League by the
  provider, so a few qualifier minnows sit in the UCL ratings.

## Results (n = 126)

| Market | Model pick accuracy | Naive base rate | Verdict |
|---|---|---|---|
| 1X2 favourite | **45.2%** | 33.3% (random) | Real edge in picking winners |
| 1X2 Brier score | 0.671 | 0.667 (always ⅓,⅓,⅓) | **No better than uniform — probabilities miscalibrated** |
| Over 2.5 goals | 57.9% | 60.3% (always "over") | Does not beat naive |
| BTTS yes | 59.5% | 60.3% (always "yes") | Does not beat naive |
| Over 9.5 corners | 56.3% | 58.7% (always "over") | Does not beat naive |
| Over 3.5 cards | **57.9%** | 50.8% (always "over") | Real edge (+7.1 pts) |

## Calibration (mean predicted probability vs actual frequency)

| Outcome | Predicted | Actual |
|---|---|---|
| Home win | 53.4% | 41.3% |
| Draw | 21.6% | 26.2% |
| Away win | 25.1% | 32.5% |
| Over 2.5 | 60.7% | 60.3% |
| BTTS yes | 58.5% | 60.3% |
| Over 9.5 corners | 50.8% | 58.7% |
| Over 3.5 cards | 56.0% | 50.8% |

The goals markets are well calibrated. The 1X2 probabilities are not: the
model overrates home teams and underrates draws (the classic Poisson
weakness — independent Poissons produce too few draws) and away wins.

## Per-league 1X2 favourite accuracy (small samples — noisy)

| League | n | Favourite accuracy | Brier |
|---|---|---|---|
| Serie A | 20 | 65.0% | 0.558 |
| Ligue 1 | 18 | 55.6% | 0.647 |
| Bundesliga | 18 | 44.4% | 0.728 |
| LaLiga | 22 | 40.9% | 0.682 |
| Champions League | 18 | 38.9% | 0.673 |
| Premier League | 30 | 33.3% | 0.719 |

Premier League favourite accuracy is exactly random (33.3%) on this
holdout — the model's weakest league here.

## Verdict (plain, Phase 1)

The model is **not** a winning predictor as it stands. It has one genuine
skill — picking the 1X2 favourite (45% vs 33% random) — and one totals
market with a real edge (cards over 3.5). But its 1X2 probabilities are
no better calibrated than guessing a third each, and on over/under, BTTS
and corners it loses to the lazy strategy of always picking the majority
outcome. A site that showed these numbers as confident predictions would
be misleading users.

## Note on the first backtest run

The first run produced corners/cards numbers that were wrong: pg returns
NUMERIC columns as strings, and the model added them (`"4.5" + "4.2"`),
which silently produced NaN and made the model always pick "under".
Found via the calibration diagnostic (predicted corners were NaN), fixed
by coercing all rating fields to numbers inside `model.js`, and the
backtest was re-run. The numbers above are from the corrected re-run.
The 1X2 / over-under / BTTS numbers were unaffected (they only multiply,
which coerces strings correctly).
