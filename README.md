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
  `league_averages` (`home_advantage`, `dc_rho`).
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
  Neon, then refreshes ratings. Re-runnable.
- `ratings.js` — recency-weighted attack/defence + corners/cards rates,
  shrinkage toward league average.
- `model.js` — pure Poisson model: `predict(homeRating, awayRating,
  leagueAvg)` → probabilities.
- `backtest.js` — trains on 2026-08-25..2026-11-23, predicts the holdout
  2026-11-24..2026-12-07, reports favourite accuracy, Brier score and
  per-market hit rates vs base rates.
- `BACKTEST.md` — the backtest report.
- `init-db.js` — creates the `predictions` schema and tables.
- `lib/api.js` — Cinemax API client (admin key from Neon, never printed).

## Run

```sh
node init-db.js     # once
node collect.js     # refresh history + ratings (defaults: 2026-08-25..2026-12-07)
node backtest.js    # re-trains on the pre-holdout window and scores the holdout
```

Injuries are a Phase 2 addition (needs a second data source, API-Football).
