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
