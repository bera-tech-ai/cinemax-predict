"use strict";
// Cinemax Predict — Phase 1 fix-round backtest.
// Walk-forward validation: ratings (with fitted gamma/rho) are trained on
// each fold's training window only, then scored on that fold's test window.
// Two variants are scored on identical folds:
//   baseline  — Phase 1 model exactly (gamma = 1, rho = 0)
//   corrected — fitted gamma + Dixon-Coles rho
// Folds (non-overlapping test windows, so F1+F2 pool honestly):
//   F1: train 2026-08-25..2026-10-24, test 2026-10-25..2026-11-08
//   F2: train 2026-08-25..2026-11-09, test 2026-11-10..2026-12-07
//   F3: train 2026-08-25..2026-11-23, test 2026-11-24..2026-12-07 (the
//       original Phase 1 holdout, kept for continuity; overlaps F2's test)
// After scoring, ratings are recomputed over the FULL window so the DB is
// left in its live state. Writes backtest-results.json.
require('/home/hatch/workspace/cloud-bera-merged-test/setenv.js');
const { Client } = require('/home/hatch/workspace/cinemax-api/node_modules/pg');
const fs = require('fs');
const { computeRatings } = require('./ratings');
const { predict } = require('./model');

const TRAIN_START = '2026-08-25';
const FULL_END = '2026-12-07';
const LEAGUE_IDS = [
  '4663840386660596064', '8879209637879380320', '4807955574736451936',
  '2628213355089131872', '2249910986390010208', '1391412307422509408',
];
const FOLDS = [
  { name: 'F1', trainStart: TRAIN_START, trainEnd: '2026-10-24', testStart: '2026-10-25', testEnd: '2026-11-08' },
  { name: 'F2', trainStart: TRAIN_START, trainEnd: '2026-11-09', testStart: '2026-11-10', testEnd: '2026-12-07' },
  { name: 'F3', trainStart: TRAIN_START, trainEnd: '2026-11-23', testStart: '2026-11-24', testEnd: '2026-12-07' },
];

function outcome(hs, as) { return hs > as ? 'H' : hs === as ? 'D' : 'A'; }

function newAgg() {
  return {
    n: 0, favCorrect: 0, brierSum: 0,
    over: { n: 0, correct: 0, base: 0, predSum: 0 },
    btts: { n: 0, correct: 0, base: 0, predSum: 0 },
    corners: { n: 0, correct: 0, base: 0, predSum: 0 },
    cards: { n: 0, correct: 0, base: 0, predSum: 0 },
    cal: { pH: 0, pD: 0, pA: 0, aH: 0, aD: 0, aA: 0 },
    byLeague: {},
  };
}

function scoreMatch(agg, p, m, st) {
  const actual = outcome(m.home_score, m.away_score);
  const probs = { H: p.homeWin, D: p.draw, A: p.awayWin };
  const fav = Object.entries(probs).sort((x, y) => y[1] - x[1])[0][0];
  const brier = (probs.H - (actual === 'H' ? 1 : 0)) ** 2
    + (probs.D - (actual === 'D' ? 1 : 0)) ** 2
    + (probs.A - (actual === 'A' ? 1 : 0)) ** 2;
  const total = m.home_score + m.away_score;
  const overActual = total > 2.5;
  const bttsActual = m.home_score > 0 && m.away_score > 0;
  const cornersTotal = st.STAT_TYPE_CORNER_KICKS
    ? st.STAT_TYPE_CORNER_KICKS.home + st.STAT_TYPE_CORNER_KICKS.away : null;
  const cardsTotal = st.STAT_TYPE_YELLOW_CARDS && st.STAT_TYPE_RED_CARDS
    ? st.STAT_TYPE_YELLOW_CARDS.home + st.STAT_TYPE_YELLOW_CARDS.away
      + st.STAT_TYPE_RED_CARDS.home + st.STAT_TYPE_RED_CARDS.away : null;

  agg.n += 1;
  if (fav === actual) agg.favCorrect += 1;
  agg.brierSum += brier;
  agg.cal.pH += probs.H; agg.cal.pD += probs.D; agg.cal.pA += probs.A;
  agg.cal.aH += actual === 'H' ? 1 : 0;
  agg.cal.aD += actual === 'D' ? 1 : 0;
  agg.cal.aA += actual === 'A' ? 1 : 0;
  const L = (agg.byLeague[m.league_name] = agg.byLeague[m.league_name] || { n: 0, favCorrect: 0, brierSum: 0 });
  L.n += 1; if (fav === actual) L.favCorrect += 1; L.brierSum += brier;

  const pick = (prob, actualBool, bucket) => {
    bucket.n += 1;
    bucket.predSum += prob;
    if ((prob > 0.5) === actualBool) bucket.correct += 1;
    if (actualBool) bucket.base += 1;
  };
  pick(p.over25, overActual, agg.over);
  pick(p.bttsYes, bttsActual, agg.btts);
  if (cornersTotal !== null) pick(p.over95Corners, cornersTotal > 9.5, agg.corners);
  if (cardsTotal !== null) pick(p.over35Cards, cardsTotal > 3.5, agg.cards);
  return { fav, actual, brier, overActual, bttsActual, cornersTotal, cardsTotal };
}

function summarise(agg) {
  const pct = (x) => (x == null ? null : +x.toFixed(3));
  const cal = agg.n ? {
    predHome: +(agg.cal.pH / agg.n).toFixed(3), actualHome: +(agg.cal.aH / agg.n).toFixed(3),
    predDraw: +(agg.cal.pD / agg.n).toFixed(3), actualDraw: +(agg.cal.aD / agg.n).toFixed(3),
    predAway: +(agg.cal.pA / agg.n).toFixed(3), actualAway: +(agg.cal.aA / agg.n).toFixed(3),
    predOver25: agg.over.n ? +(agg.over.predSum / agg.over.n).toFixed(3) : null,
    actualOver25: agg.over.n ? +(agg.over.base / agg.over.n).toFixed(3) : null,
    predBtts: agg.btts.n ? +(agg.btts.predSum / agg.btts.n).toFixed(3) : null,
    actualBtts: agg.btts.n ? +(agg.btts.base / agg.btts.n).toFixed(3) : null,
    predCornersOver: agg.corners.n ? +(agg.corners.predSum / agg.corners.n).toFixed(3) : null,
    actualCornersOver: agg.corners.n ? +(agg.corners.base / agg.corners.n).toFixed(3) : null,
    predCardsOver: agg.cards.n ? +(agg.cards.predSum / agg.cards.n).toFixed(3) : null,
    actualCardsOver: agg.cards.n ? +(agg.cards.base / agg.cards.n).toFixed(3) : null,
  } : null;
  return {
    n: agg.n,
    x12: {
      favouriteAccuracy: agg.n ? pct(agg.favCorrect / agg.n) : null,
      randomBaseline: 1 / 3,
      brier: agg.n ? pct(agg.brierSum / agg.n) : null,
      brierUniformBaseline: 2 / 3,
    },
    over25: { n: agg.over.n, pickAccuracy: agg.over.n ? pct(agg.over.correct / agg.over.n) : null, baseRateOver: agg.over.n ? pct(agg.over.base / agg.over.n) : null },
    btts: { n: agg.btts.n, pickAccuracy: agg.btts.n ? pct(agg.btts.correct / agg.btts.n) : null, baseRateYes: agg.btts.n ? pct(agg.btts.base / agg.btts.n) : null },
    cornersOver95: { n: agg.corners.n, pickAccuracy: agg.corners.n ? pct(agg.corners.correct / agg.corners.n) : null, baseRateOver: agg.corners.n ? pct(agg.corners.base / agg.corners.n) : null },
    cardsOver35: { n: agg.cards.n, pickAccuracy: agg.cards.n ? pct(agg.cards.correct / agg.cards.n) : null, baseRateOver: agg.cards.n ? pct(agg.cards.base / agg.cards.n) : null },
    calibration: cal,
    byLeague: Object.fromEntries(Object.entries(agg.byLeague).map(([k, v]) => [k, {
      n: v.n, favouriteAccuracy: v.n ? pct(v.favCorrect / v.n) : null,
      brier: v.n ? pct(v.brierSum / v.n) : null,
    }])),
  };
}

async function main() {
  const pg = new Client({ connectionString: process.env.DATABASE_URL });
  await pg.connect();

  const foldResults = {};
  const pooled = { baseline: newAgg(), corrected: newAgg() };

  for (const fold of FOLDS) {
    console.log(`\n=== ${fold.name}: training ${fold.trainStart}..${fold.trainEnd}, testing ${fold.testStart}..${fold.testEnd} ===`);
    const tr = await computeRatings(pg, { trainStart: fold.trainStart, trainEnd: fold.trainEnd, leagueIds: LEAGUE_IDS, cutoffDate: fold.trainEnd });
    console.log(`trained on ${tr.matchesUsed} matches, ${tr.teamsRated} team ratings`);
    for (const [id, f] of Object.entries(tr.fits)) {
      const L = tr.leagueAvgs[id];
      console.log(`  fit ${L.leagueName}: gamma=${f.gamma.toFixed(2)} rho=${f.rho.toFixed(2)} (n=${f.n})`);
    }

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
      [fold.testStart, fold.testEnd, LEAGUE_IDS]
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
    console.log(`test matches: ${hold.rows.length}`);

    const aggB = newAgg();
    const aggC = newAgg();
    const rows = [];
    for (const m of hold.rows) {
      const league = leagueMap.get(m.league_id);
      if (!league) continue;
      const h = ratingMap.get(`${m.home_team_norm}|${m.league_id}`) || null;
      const a = ratingMap.get(`${m.away_team_norm}|${m.league_id}`) || null;
      const leagueObj = {
        avg_goals_home: Number(league.avg_goals_home),
        avg_goals_away: Number(league.avg_goals_away),
        avg_corners: Number(league.avg_corners),
        avg_cards: Number(league.avg_cards),
        avg_pens: Number(league.avg_pens),
        avg_reds: Number(league.avg_reds),
        penalty_share: league.penalty_share == null ? null : Number(league.penalty_share),
        home_advantage: league.home_advantage == null ? null : Number(league.home_advantage),
        dc_rho: league.dc_rho == null ? null : Number(league.dc_rho),
      };
      const st = statsByMatch[m.match_id] || {};
      const pb = predict(h, a, leagueObj, { variant: 'baseline' });
      const pc = predict(h, a, leagueObj, { variant: 'corrected' });
      const sb = scoreMatch(aggB, pb, m, st);
      const sc = scoreMatch(aggC, pc, m, st);
      if (fold.name !== 'F3') { // F3 overlaps F2's test window; keep pooled double-count free
        scoreMatch(pooled.baseline, pb, m, st);
        scoreMatch(pooled.corrected, pc, m, st);
      }
      rows.push({
        date: m.date.toISOString().slice(0, 10), league: m.league_name,
        match: `${m.home_team} ${m.home_score}-${m.away_score} ${m.away_team}`,
        baseline: { fav: sb.fav, actual: sb.actual, brier: +sb.brier.toFixed(3) },
        corrected: { fav: sc.fav, actual: sc.actual, brier: +sc.brier.toFixed(3) },
      });
    }
    foldResults[fold.name] = {
      trainWindow: `${fold.trainStart}..${fold.trainEnd}`,
      testWindow: `${fold.testStart}..${fold.testEnd}`,
      fits: Object.fromEntries(Object.entries(tr.fits).map(([id, f]) => [tr.leagueAvgs[id].leagueName, { gamma: f.gamma, rho: f.rho, n: f.n }])),
      baseline: summarise(aggB),
      corrected: summarise(aggC),
      rows,
    };
    const sb = foldResults[fold.name].baseline;
    const sc = foldResults[fold.name].corrected;
    console.log(`${fold.name} baseline : n=${sb.n} fav=${(100 * sb.x12.favouriteAccuracy).toFixed(1)}% brier=${sb.x12.brier}`);
    console.log(`${fold.name} corrected: n=${sc.n} fav=${(100 * sc.x12.favouriteAccuracy).toFixed(1)}% brier=${sc.x12.brier}`);
  }

  const pooledSummary = {
    testWindow: 'F1+F2 pooled (non-overlapping): 2026-10-25..2026-11-08 + 2026-11-10..2026-12-07',
    baseline: summarise(pooled.baseline),
    corrected: summarise(pooled.corrected),
  };
  console.log('\n=== POOLED F1+F2 ===');
  console.log(JSON.stringify(pooledSummary, null, 1));
  console.log('\n=== F3 (original holdout, for continuity) ===');
  console.log(JSON.stringify({ baseline: foldResults.F3.baseline, corrected: foldResults.F3.corrected }, null, 1));

  const out = {
    method: 'walk-forward, 3 folds; baseline = Phase 1 model (gamma=1, rho=0); corrected = fitted gamma + Dixon-Coles rho',
    folds: foldResults,
    pooledF1F2: pooledSummary,
  };
  fs.writeFileSync(__dirname + '/backtest-results.json', JSON.stringify(out, null, 1));

  console.log('\nrestoring live ratings over the full window…');
  const res = await computeRatings(pg, { trainStart: TRAIN_START, trainEnd: FULL_END, leagueIds: LEAGUE_IDS, cutoffDate: FULL_END });
  console.log('live ratings restored:', JSON.stringify({ teamsRated: res.teamsRated, matchesUsed: res.matchesUsed }));
  for (const [id, f] of Object.entries(res.fits)) {
    console.log(`  live fit ${res.leagueAvgs[id].leagueName}: gamma=${f.gamma.toFixed(2)} rho=${f.rho.toFixed(2)} (n=${f.n})`);
  }
  await pg.end();
  console.log('backtest done');
}

main().catch((e) => { console.error('ERR', e.message); process.exit(1); });
