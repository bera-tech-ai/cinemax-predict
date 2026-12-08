"use strict";
// Cinemax Predict — Phase 1 backtest.
// Trains ratings on 2026-08-25..2026-11-23 only, then predicts the holdout
// (finished matches 2026-11-24..2026-12-07) and scores the predictions.
// No leakage: the holdout matches never enter the ratings.
// After scoring, ratings are recomputed over the FULL window so the DB is
// left in its live state.
// Writes backtest-results.json and prints the headline numbers.
require('/home/hatch/workspace/cloud-bera-merged-test/setenv.js');
const { Client } = require('/home/hatch/workspace/cinemax-api/node_modules/pg');
const fs = require('fs');
const { computeRatings } = require('./ratings');
const { predict } = require('./model');
const { normalizeTeam } = require('./lib/api');

const TRAIN_START = '2026-08-25';
const TRAIN_END = '2026-11-23';
const HOLDOUT_START = '2026-11-24';
const HOLDOUT_END = '2026-12-07';
const FULL_END = '2026-12-07';
const LEAGUE_IDS = [
  '4663840386660596064', '8879209637879380320', '4807955574736451936',
  '2628213355089131872', '2249910986390010208', '1391412307422509408',
];

function outcome(hs, as) { return hs > as ? 'H' : hs === as ? 'D' : 'A'; }

async function main() {
  const pg = new Client({ connectionString: process.env.DATABASE_URL });
  await pg.connect();

  console.log(`training ratings on ${TRAIN_START}..${TRAIN_END} (holdout excluded)…`);
  const tr = await computeRatings(pg, { trainStart: TRAIN_START, trainEnd: TRAIN_END, leagueIds: LEAGUE_IDS, cutoffDate: TRAIN_END });
  console.log(`trained on ${tr.matchesUsed} matches, ${tr.teamsRated} team ratings`);

  const ratings = await pg.query('SELECT * FROM predictions.team_ratings');
  const leagues = await pg.query('SELECT * FROM predictions.league_averages');
  const ratingMap = new Map(ratings.rows.map((r) => [`${r.team_norm}|${r.league_id}`, r]));
  const leagueMap = new Map(leagues.rows.map((r) => [r.league_id, r]));

  const hold = await pg.query(
    `SELECT m.match_id, m.date, m.league_id, m.league_name, m.home_team, m.away_team,
            m.home_team_norm, m.away_team_norm, m.home_score, m.away_score
     FROM predictions.matches m
     WHERE m.date >= $1 AND m.date <= $2 AND m.status = 'MatchEnded'
       AND m.league_id = ANY($3) AND m.home_score IS NOT NULL
     ORDER BY m.date`,
    [HOLDOUT_START, HOLDOUT_END, LEAGUE_IDS]
  );
  const statRows = await pg.query(
    `SELECT match_id, stat_code, home_value, away_value FROM predictions.match_stats
     WHERE stat_code IN ('STAT_TYPE_CORNER_KICKS','STAT_TYPE_YELLOW_CARDS','STAT_TYPE_RED_CARDS')`
  );
  const statsByMatch = {};
  for (const s of statRows.rows) {
    (statsByMatch[s.match_id] = statsByMatch[s.match_id] || {})[s.stat_code] = {
      home: Number(s.home_value), away: Number(s.away_value),
    };
  }
  console.log(`holdout matches: ${hold.rows.length}`);

  const agg = {
    n: 0, favCorrect: 0, brierSum: 0,
    over: { n: 0, correct: 0, base: 0 },
    btts: { n: 0, correct: 0, base: 0 },
    corners: { n: 0, correct: 0, base: 0 },
    cards: { n: 0, correct: 0, base: 0 },
    byLeague: {},
  };
  const rows = [];
  for (const m of hold.rows) {
    const league = leagueMap.get(m.league_id);
    if (!league) continue;
    const h = ratingMap.get(`${m.home_team_norm}|${m.league_id}`) || null;
    const a = ratingMap.get(`${m.away_team_norm}|${m.league_id}`) || null;
    const p = predict(h, a, {
      avg_goals_home: Number(league.avg_goals_home),
      avg_goals_away: Number(league.avg_goals_away),
      avg_corners: Number(league.avg_corners),
      avg_cards: Number(league.avg_cards),
      avg_pens: Number(league.avg_pens),
      avg_reds: Number(league.avg_reds),
      penalty_share: league.penalty_share == null ? null : Number(league.penalty_share),
    });
    const actual = outcome(m.home_score, m.away_score);
    const probs = { H: p.homeWin, D: p.draw, A: p.awayWin };
    const fav = Object.entries(probs).sort((x, y) => y[1] - x[1])[0][0];
    const brier = (probs.H - (actual === 'H' ? 1 : 0)) ** 2
      + (probs.D - (actual === 'D' ? 1 : 0)) ** 2
      + (probs.A - (actual === 'A' ? 1 : 0)) ** 2;
    const total = m.home_score + m.away_score;
    const overActual = total > 2.5;
    const bttsActual = m.home_score > 0 && m.away_score > 0;
    const st = statsByMatch[m.match_id] || {};
    const cornersTotal = st.STAT_TYPE_CORNER_KICKS
      ? st.STAT_TYPE_CORNER_KICKS.home + st.STAT_TYPE_CORNER_KICKS.away : null;
    const cardsTotal = st.STAT_TYPE_YELLOW_CARDS && st.STAT_TYPE_RED_CARDS
      ? st.STAT_TYPE_YELLOW_CARDS.home + st.STAT_TYPE_YELLOW_CARDS.away
        + st.STAT_TYPE_RED_CARDS.home + st.STAT_TYPE_RED_CARDS.away : null;

    agg.n += 1;
    if (fav === actual) agg.favCorrect += 1;
    agg.brierSum += brier;
    const L = (agg.byLeague[m.league_name] = agg.byLeague[m.league_name] || { n: 0, favCorrect: 0, brierSum: 0 });
    L.n += 1; if (fav === actual) L.favCorrect += 1; L.brierSum += brier;

    const pick = (prob, actualBool, bucket) => {
      const over = prob > 0.5;
      bucket.n += 1;
      if (over === actualBool) bucket.correct += 1;
      if (actualBool) bucket.base += 1;
    };
    pick(p.over25, overActual, agg.over);
    pick(p.bttsYes, bttsActual, agg.btts);
    if (cornersTotal !== null) pick(p.over95Corners, cornersTotal > 9.5, agg.corners);
    if (cardsTotal !== null) pick(p.over35Cards, cardsTotal > 3.5, agg.cards);

    rows.push({
      date: m.date.toISOString().slice(0, 10), league: m.league_name,
      match: `${m.home_team} ${m.home_score}-${m.away_score} ${m.away_team}`,
      fav, actual, favProb: probs[fav], brier: +brier.toFixed(3),
      pOver25: p.over25, overActual, pBtts: p.bttsYes, bttsActual,
      expCorners: p.expCorners, cornersActual: cornersTotal,
      expCards: p.expCards, cardsActual: cardsTotal,
    });
  }

  const pct = (x) => (100 * x).toFixed(1) + '%';
  const summary = {
    trainWindow: `${TRAIN_START}..${TRAIN_END}`,
    holdoutWindow: `${HOLDOUT_START}..${HOLDOUT_END}`,
    n: agg.n,
    x12: {
      favouriteAccuracy: agg.n ? agg.favCorrect / agg.n : null,
      randomBaseline: 1 / 3,
      brier: agg.n ? agg.brierSum / agg.n : null,
      brierRandomBaseline: 2 / 3,
    },
    over25: {
      n: agg.over.n,
      pickAccuracy: agg.over.n ? agg.over.correct / agg.over.n : null,
      baseRateOver: agg.over.n ? agg.over.base / agg.over.n : null,
    },
    btts: {
      n: agg.btts.n,
      pickAccuracy: agg.btts.n ? agg.btts.correct / agg.btts.n : null,
      baseRateYes: agg.btts.n ? agg.btts.base / agg.btts.n : null,
    },
    cornersOver95: {
      n: agg.corners.n,
      pickAccuracy: agg.corners.n ? agg.corners.correct / agg.corners.n : null,
      baseRateOver: agg.corners.n ? agg.corners.base / agg.corners.n : null,
    },
    cardsOver35: {
      n: agg.cards.n,
      pickAccuracy: agg.cards.n ? agg.cards.correct / agg.cards.n : null,
      baseRateOver: agg.cards.n ? agg.cards.base / agg.cards.n : null,
    },
    byLeague: Object.fromEntries(Object.entries(agg.byLeague).map(([k, v]) => [k, {
      n: v.n, favouriteAccuracy: v.n ? +(v.favCorrect / v.n).toFixed(3) : null,
      brier: v.n ? +(v.brierSum / v.n).toFixed(3) : null,
    }])),
  };
  console.log(JSON.stringify(summary, null, 1));
  fs.writeFileSync(__dirname + '/backtest-results.json', JSON.stringify({ summary, rows }, null, 1));

  console.log('restoring live ratings over the full window…');
  await computeRatings(pg, { trainStart: TRAIN_START, trainEnd: FULL_END, leagueIds: LEAGUE_IDS, cutoffDate: FULL_END });
  await pg.end();
  console.log('backtest done');
}

main().catch((e) => { console.error('ERR', e.message); process.exit(1); });
