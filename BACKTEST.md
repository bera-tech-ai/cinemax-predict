# Cinemax Predict — Backtest Report (Phase 1)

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

## Verdict (plain)

The model is **not** a winning predictor as it stands. It has one genuine
skill — picking the 1X2 favourite (45% vs 33% random) — and one totals
market with a real edge (cards over 3.5). But its 1X2 probabilities are
no better calibrated than guessing a third each, and on over/under, BTTS
and corners it loses to the lazy strategy of always picking the majority
outcome. A site that showed these numbers as confident predictions would
be misleading users.

What would have to improve before this is worth showing to users:

1. **Draw correction** — the Poisson model undercounts draws. A
   Dixon–Coles style adjustment (or any low-score correlation fix) is the
   standard repair and directly targets the Brier gap.
2. **Home-advantage recalibration** — the model overrates home wins by
   ~12 points on this holdout.
3. **A bigger holdout** — 126 matches is small; per-league numbers swing
   wildly. Re-run the backtest monthly as history grows, and only trust
   markets that beat their base rate on a larger sample.
4. **Longer stats history** — corners/cards train on ~60 days only because
   the provider drops older per-match stats. If the collector runs daily
   from now on, that window grows by itself.

## Note on the first backtest run

The first run produced corners/cards numbers that were wrong: pg returns
NUMERIC columns as strings, and the model added them (`"4.5" + "4.2"`),
which silently produced NaN and made the model always pick "under".
Found via the calibration diagnostic (predicted corners were NaN), fixed
by coercing all rating fields to numbers inside `model.js`, and the
backtest was re-run. The numbers above are from the corrected re-run.
The 1X2 / over-under / BTTS numbers were unaffected (they only multiply,
which coerces strings correctly).
