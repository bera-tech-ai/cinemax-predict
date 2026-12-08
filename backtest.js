"use strict";
// Cinemax Predict — round 2 backtest.
// Walk-forward validation: ratings (with fitted gamma/rho) are trained on
// each fold's training window only, then scored on that fold's test window.
// Round-2 model parameters (blend weight, bivariate correlation, Platt
// calibration) are fitted on a NESTED holdout inside each fold's training
// window (see calibrate.js) — they never see the test fold.
// Four variants are scored on identical folds:
//   baseline  — Phase 1 model exactly (gamma = 1, rho = 0, goals only)
//   corrected — fix-round model (narrow-grid gamma/rho, goals only)
//   v2        — round 2: shrunk gamma, wide-grid rho, goals+SOT blend,
//               Platt-calibrated totals
//   v2b       — v2 with a Maher bivariate-Poisson scoreline matrix
//               (correlation c) instead of independent Poissons + DC
// Folds (non-overlapping test windows, so F1+F2 pool honestly):
//   F1: train 2026-08-25..2026-10-24, test 2026-10-25..2026-11-08
//   F2: train 2026-08-25..2026-11-09, test 2026-11-10..2026-12-07
//   F3: train 2026-08-25..2026-11-23, test 2026-11-24..2026-12-07 (the
//       original Phase 1 holdout, kept for continuity; overlaps F2's test)
//   F4: added only if the collector has stored finished matches after
//       2026-12-07 (train ..2026-12-07, test 2026-12-08..max date), and
//       only if the test window holds >= 20 matches.
// After scoring, ratings are recomputed over the FULL window so the DB is
// left in its live state, and the live model parameters are fitted and
// saved to predictions.model_params + model-params.json.
// Writes backtest-results.json.
require('/home/hatch/workspace/cloud-bera-merged-test/setenv.js');
const { Client } = require('/home/hatch/workspace/cinemax-api/node_modules/pg');
const fs = require('fs');
const { computeRatings } = require('./ratings');
const { fitModelParams, saveModelParams, leagueObjFromFit } = require('./calibrate');
const { predict } = require('./model');

const TRAIN_START = '2026-08-25';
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

// Home-win rate per league over a date window (PL diagnosis: is home
// advantage in the test window different from the training window?).
async function homeWinRates(pg, start, end) {
  const r = await pg.query(
    `SELECT league_name, count(*) n, avg(CASE WHEN home_score > away_score THEN 1 ELSE 0 END) hw
     FROM predictions.matches
     WHERE date >= $1 AND date <= $2 AND status = 'MatchEnded'
       AND league_id = ANY($3) AND home_score IS NOT NULL
     GROUP BY league_name`,
    [start, end, LEAGUE_IDS]
  );
  return Object.fromEntries(r.rows.map((x) => [x.league_name, { n: Number(x.n), homeWinRate: +Number(x.hw).toFixed(3) }]));
}

async function main() {
  const pg = new Client({ connectionString: process.env.DATABASE_URL });
  await pg.connect();

  // Fresh holdout? Only if the collector has stored finished matches
  // after 2026-12-07, and only if there are >= 20 of them.
  const mx = await pg.query(`SELECT max(date)::text mx FROM predictions.matches`);
  const maxDate = mx.rows[0].mx;
  const folds = [...FOLDS];
  if (maxDate > '2026-12-07') {
    const cnt = await pg.query(
      `SELECT count(*) n FROM predictions.matches WHERE date > '2026-12-07' AND date <= $1 AND status = 'MatchEnded' AND league_id = ANY($2)`,
      [maxDate, LEAGUE_IDS]
    );
    if (Number(cnt.rows[0].n) >= 20) {
      folds.push({ name: 'F4', trainStart: TRAIN_START, trainEnd: '2026-12-07', testStart: '2026-12-08', testEnd: maxDate });
      console.log(`F4 added: fresh holdout 2026-12-08..${maxDate} (n=${cnt.rows[0].n})`);
    } else {
      console.log(`no fresh holdout: only ${cnt.rows[0].n} finished matches after 2026-12-07 (need >= 20)`);
    }
  } else {
    console.log('no fresh holdout: no stored matches after 2026-12-07 yet');
  }
  const fullEnd = maxDate;

  const foldResults = {};
  const pooled = { baseline: newAgg(), corrected: newAgg(), v2: newAgg(), v2b: newAgg() };
  const variants = ['baseline', 'corrected', 'v2', 'v2b'];

  for (const fold of folds) {
    console.log(`\n=== ${fold.name}: training ${fold.trainStart}..${fold.trainEnd}, testing ${fold.testStart}..${fold.testEnd} ===`);
    const tr = await computeRatings(pg, { trainStart: fold.trainStart, trainEnd: fold.trainEnd, leagueIds: LEAGUE_IDS, cutoffDate: fold.trainEnd });
    console.log(`trained on ${tr.matchesUsed} matches, ${tr.teamsRated} team ratings`);
    for (const [id, f] of Object.entries(tr.fits)) {
      const L = tr.leagueAvgs[id];
      console.log(`  fit ${L.leagueName}: gamma raw=${f.gamma.toFixed(2)} shrunk=${f.gammaShrunk.toFixed(2)} rho=${f.rho.toFixed(2)} narrow=${f.rhoNarrow.toFixed(2)} (n=${f.n})`);
    }

    const params = await fitModelParams(pg, { trainStart: fold.trainStart, trainEnd: fold.trainEnd, leagueIds: LEAGUE_IDS, calibDays: 21 });
    console.log(`  round-2 params (nested holdout ${params.calibWindow}, n=${params.calibN}): w=${params.blendWeight} c=${params.bivarC} llV2=${params.loglikV2} llV2b=${params.loglikV2b}`);
    console.log(`  Platt v2: over25 a=${params.plattV2.over25.a} b=${params.plattV2.over25.b}; btts a=${params.plattV2.btts.a} b=${params.plattV2.btts.b}; corners a=${params.plattV2.corners.a} b=${params.plattV2.corners.b}; cards a=${params.plattV2.cards.a} b=${params.plattV2.cards.b}`);

    const trainHw = await homeWinRates(pg, fold.trainStart, fold.trainEnd);
    const testHw = await homeWinRates(pg, fold.testStart, fold.testEnd);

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

    const aggs = Object.fromEntries(variants.map((v) => [v, newAgg()]));
    const rows = [];
    for (const m of hold.rows) {
      const L = tr.leagueAvgs[m.league_id];
      if (!L) continue;
      const leagueObj = leagueObjFromFit(L, tr.fits[m.league_id]);
      const h = tr.ratings.get(`${m.league_id}|${m.home_team_norm}`) || null;
      const a = tr.ratings.get(`${m.league_id}|${m.away_team_norm}`) || null;
      const st = statsByMatch[m.match_id] || {};
      const preds = {
        baseline: predict(h, a, leagueObj, { variant: 'baseline' }),
        corrected: predict(h, a, leagueObj, { variant: 'corrected' }),
        v2: predict(h, a, leagueObj, { variant: 'v2', blendWeight: params.blendWeight, platt: params.plattV2 }),
        v2b: predict(h, a, leagueObj, { variant: 'v2b', blendWeight: params.blendWeight, bivarC: params.bivarC, platt: params.plattV2b }),
      };
      const scored = {};
      for (const v of variants) {
        scored[v] = scoreMatch(aggs[v], preds[v], m, st);
        if (fold.name === 'F1' || fold.name === 'F2' || fold.name === 'F4') scoreMatch(pooled[v], preds[v], m, st);
      }
      rows.push({
        date: m.date.toISOString().slice(0, 10), league: m.league_name,
        match: `${m.home_team} ${m.home_score}-${m.away_score} ${m.away_team}`,
        baseline: { fav: scored.baseline.fav, actual: scored.baseline.actual, brier: +scored.baseline.brier.toFixed(3) },
        corrected: { fav: scored.corrected.fav, actual: scored.corrected.actual, brier: +scored.corrected.brier.toFixed(3) },
        v2: { fav: scored.v2.fav, actual: scored.v2.actual, brier: +scored.v2.brier.toFixed(3) },
        v2b: { fav: scored.v2b.fav, actual: scored.v2b.actual, brier: +scored.v2b.brier.toFixed(3) },
      });
    }
    foldResults[fold.name] = {
      trainWindow: `${fold.trainStart}..${fold.trainEnd}`,
      testWindow: `${fold.testStart}..${fold.testEnd}`,
      fits: Object.fromEntries(Object.entries(tr.fits).map(([id, f]) => [tr.leagueAvgs[id].leagueName, {
        gammaRaw: f.gamma, gammaShrunk: +f.gammaShrunk.toFixed(3), gammaNarrow: f.gammaNarrow,
        rho: f.rho, rhoNarrow: f.rhoNarrow, n: f.n,
      }])),
      params,
      homeWinRates: { train: trainHw, test: testHw },
      baseline: summarise(aggs.baseline),
      corrected: summarise(aggs.corrected),
      v2: summarise(aggs.v2),
      v2b: summarise(aggs.v2b),
      rows,
    };
    for (const v of variants) {
      const s = foldResults[fold.name][v];
      console.log(`${fold.name} ${v.padEnd(9)}: n=${s.n} fav=${(100 * s.x12.favouriteAccuracy).toFixed(1)}% brier=${s.x12.brier} over25=${(100 * s.over25.pickAccuracy).toFixed(1)}% btts=${(100 * s.btts.pickAccuracy).toFixed(1)}%`);
    }
  }

  const pooledNames = folds.filter((f) => f.name === 'F1' || f.name === 'F2' || f.name === 'F4').map((f) => f.name).join('+');
  const pooledSummary = {
    testWindow: `pooled ${pooledNames} (non-overlapping)`,
    baseline: summarise(pooled.baseline),
    corrected: summarise(pooled.corrected),
    v2: summarise(pooled.v2),
    v2b: summarise(pooled.v2b),
  };
  console.log(`\n=== POOLED ${pooledNames} ===`);
  console.log(JSON.stringify(pooledSummary, null, 1));
  console.log('\n=== F3 (original holdout, for continuity) ===');
  console.log(JSON.stringify({
    baseline: foldResults.F3.baseline, corrected: foldResults.F3.corrected,
    v2: foldResults.F3.v2, v2b: foldResults.F3.v2b,
  }, null, 1));

  const out = {
    method: 'walk-forward, folds F1/F2/F3 (+F4 if fresh data); baseline = Phase 1 model (gamma=1, rho=0); corrected = fix-round model (narrow-grid gamma/rho); v2 = round 2 (shrunk gamma, wide-grid rho, goals+SOT blend, Platt totals); v2b = v2 with Maher bivariate-Poisson scorelines',
    folds: foldResults,
    pooled: pooledSummary,
  };
  fs.writeFileSync(__dirname + '/backtest-results.json', JSON.stringify(out, null, 1));

  console.log('\nrestoring live ratings over the full window…');
  const res = await computeRatings(pg, { trainStart: TRAIN_START, trainEnd: fullEnd, leagueIds: LEAGUE_IDS, cutoffDate: fullEnd });
  console.log('live ratings restored:', JSON.stringify({ teamsRated: res.teamsRated, matchesUsed: res.matchesUsed }));
  for (const [id, f] of Object.entries(res.fits)) {
    console.log(`  live fit ${res.leagueAvgs[id].leagueName}: gamma raw=${f.gamma.toFixed(2)} shrunk=${f.gammaShrunk.toFixed(2)} rho=${f.rho.toFixed(2)} (n=${f.n})`);
  }

  console.log('\nfitting live model parameters over the full window…');
  const liveParams = await fitModelParams(pg, { trainStart: TRAIN_START, trainEnd: fullEnd, leagueIds: LEAGUE_IDS, calibDays: 21 });
  await saveModelParams(pg, liveParams);
  fs.writeFileSync(__dirname + '/model-params.json', JSON.stringify(liveParams, null, 1));
  console.log('live params saved to predictions.model_params + model-params.json:', JSON.stringify({
    blendWeight: liveParams.blendWeight, bivarC: liveParams.bivarC,
    calibWindow: liveParams.calibWindow, calibN: liveParams.calibN,
  }));

  await pg.end();
  console.log('backtest done');
}

main().catch((e) => { console.error('ERR', e.message); process.exit(1); });
