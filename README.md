# Cinemax Predict

Standalone football match-prediction site. Phase 1 (this repo, so far) is the
data collector, the ratings store, the Poisson prediction model, and the
backtest. No website yet — that comes after the backtest numbers are shown
and judged.

## How predictions work

No LLM is involved in the numbers. A Poisson goals model is fitted on
historical match data from the Cinemax API sports feed:

- Each team gets home/away attack and defence strengths (goals scored and
  conceded per game, divided by the league average), with recent games
  weighted more than old ones (exponential decay, 30-day half-life) and
  thin histories shrunk toward the league average.
- Expected goals feed a Poisson scoreline distribution, which gives
  P(home/draw/away), P(over/under 2.5) and P(both teams to score).
- Two fitted corrections, both learned from the training data by maximum
  likelihood (see BACKTEST.md): a per-league home-advantage factor gamma
  (the raw goal averages overstated home advantage) and a Dixon–Coles
  rho for the low scorelines (0-0, 1-0, 0-1, 1-1). Stored per league in
  `league_averages` (`gamma_narrow`, `rho_narrow` — the narrow-grid
  (±0.30 rho) fits the live model uses; `home_advantage`/`dc_rho` hold
  the shrunk-gamma / wide-grid rho from the round-2 experiment).
- Round 2 (2026-12-08) tried a shots-on-target expected-goals blend, a
  Platt totals calibration, gamma shrinkage and a bivariate Poisson —
  all fitted on nested holdouts and tested on the walk-forward folds.
  Every one of them hurt out-of-sample, so the live model reverts to the
  fix-round model above. Full numbers and failure modes in BACKTEST.md.
  The code for the round-2 variants is kept (`model.js` variants `v2` /
  `v2b`, `calibrate.js`) for the record, but the live model is
  `corrected` (see `predictions.model_params`, key `live`).
- Corners and cards use the same treatment on per-match stats (team
  averages → Poisson totals → P(over 9.5 corners), P(over 3.5 cards)).
- Penalties and red cards are reported as probabilities only, from
  historical rates. Nobody can honestly predict "there WILL be a penalty".
- First-goal method: the feed records penalty goals but NEVER how a goal
  was scored (goal events carry reason UNKNOWN), so the split is league
  penalty share vs the rest — header share is not in our data and is not
  guessed.

## Data (verified live)

- Source: Cinemax API (`/sports/matches?date=`, `/sports/match/stats`,
  `/sports/match/events`, `/sports/match/h2h`, `/sports/standings`).
- Leagues: Premier League, LaLiga, Serie A, Bundesliga, Ligue 1,
  Champions League. History window: last ~90 days.
- Storage: Neon, isolated schema `predictions` (same database as the API).
- Two honest limits found while collecting:
  - The stats endpoint only returns per-match stats (corners, cards, etc.)
    for roughly the last ~60 days; older matches return empty stats.
    Goals/scores are always present, so 1X2 / over-under / BTTS train on
    the full window while corners/cards train on the stats-covered window.
  - The provider duplicates match events (same goal/card two or three
    times) — anything using events must dedupe by type + minute + player.
  - 21 Sep – 6 Oct 2026 had no league matches at all: a combined
    three-week international break (verified against the real fixture
    calendar), not a data gap.

## Files

- `collect.js` — pulls finished matches + stats day by day, upserts into
  Neon, then refreshes ratings. Re-runnable. Incremental mode:
  `node collect.js --incremental` collects only days not yet stored and
  recomputes ratings over the FULL stored window (the daily command);
  `--since YYYY-MM-DD` does the same from a given date.
- `ratings.js` — recency-weighted attack/defence + corners/cards rates,
  shrinkage toward league average. Also fits per-league gamma/rho
  (narrow ±0.30 and wide ±0.50 grids) and per-team shots-on-target
  rates (the feed's total-shots field is dead — all zeros — so only
  SOT is stored).
- `model.js` — Poisson model: `predict(homeRating, awayRating,
  leagueAvg, opts)` → probabilities. Variants: `baseline`, `corrected`
  (live), `v2` (SOT blend + Platt + shrunk gamma, round-2 experiment),
  `v2b` (v2 with Maher bivariate scorelines).
- `calibrate.js` — fits the round-2 parameters (blend weight, bivariate
  c, Platt) on a nested holdout inside the training window.
- `backtest.js` — walk-forward folds F1/F2/F3 (and F4 if fresh matches
  exist past 2026-12-07), four variants, writes `backtest-results.json`
  and the live fit to `model-params.json` + `predictions.model_params`.
- `BACKTEST.md` — the backtest report.
- `init-db.js` — creates the `predictions` schema and tables.
- `lib/api.js` — Cinemax API client (admin key from Neon, never printed).

## Run

```sh
node init-db.js     # once
node collect.js     # refresh history + ratings (defaults: 2026-08-25..2026-12-07)
node collect.js --incremental   # DAILY refresh: only new days, ratings over the full stored window
node backtest.js    # walk-forward folds, four model variants, writes backtest-results.json
```

Injuries are a Phase 2 addition (needs a second data source, API-Football).
