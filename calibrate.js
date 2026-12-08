"use strict";
// Cinemax Predict — round 2 model-parameter fitting.
// Fits, on a NESTED holdout inside the training window only (so nothing
// fitted here ever sees the test fold):
//   - blendWeight w: goals-lambda vs SOT-lambda, by scoreline
//     log-likelihood on the nested holdout.
//   - bivarC c: Maher bivariate-Poisson correlation, by the same
//     log-likelihood (independent+DC vs bivariate compared head to head).
//   - Platt (a, b) per totals market (over 2.5, BTTS, corners, cards):
//     p_cal = sigmoid(a + b * logit(p)), by log-loss on the nested
//     holdout. Platt is fitted separately for the v2 and v2b variants,
//     since their raw totals probabilities differ slightly.
// The nested holdout is the last CALIB_DAYS (default 21) of the training
// window; ratings + gamma/rho are fitted on the earlier part only via
// computeRatings with persist:false, so the DB is untouched.
//   fitModelParams(db, { trainStart, trainEnd, leagueIds, calibDays })
//     -> { blendWeight, bivarC, loglikV2, loglikV2b, calibN, calibWindow,
//          plattV2: { over25, btts, corners, cards },
//          plattV2b: { over25, btts, corners, cards } }
//   saveModelParams(db, params) — writes the live fit to
//     predictions.model_params (key 'live').

const { computeRatings } = require('./ratings');
const { scorelineMatrix, predict } = require('./model');

function addDays(dateStr, days) {
  const d = new Date(dateStr + 'T00:00:00Z');
  d.setUTCDate(d.getUTCDate() + days);
  return d.toISOString().slice(0, 10);
}
function logit(p) {
  const pc = Math.min(0.999, Math.max(0.001, p));
  return Math.log(pc / (1 - pc));
}
function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }

function leagueObjFromFit(L, fit) {
  return {
    avg_goals_home: L.avgGh, avg_goals_away: L.avgGa,
    avg_corners: L.avgCorners, avg_cards: L.avgCards,
    avg_pens: L.avgPens, avg_reds: L.avgReds,
    penalty_share: L.penShare,
    home_advantage: L.gamma, dc_rho: L.rho,
    gamma_narrow: fit.gammaNarrow, rho_narrow: fit.rhoNarrow,
    avg_sot_home: L.avgSotHome, avg_sot_away: L.avgSotAway,
  };
}

// Fit Platt (a, b) for one market by log-loss, coarse grid + two
// refinements. Deterministic. Only 2 parameters on ~100+ points, so
// overfitting risk is small.
function fitPlatt(pairs) {
  if (!pairs.length) return { a: 0, b: 1, logLoss: null, n: 0 };
  const loss = (a, b) => {
    let s = 0;
    for (const { p, y } of pairs) {
      const pc = sigmoid(a + b * logit(p));
      s -= y * Math.log(Math.max(pc, 1e-9)) + (1 - y) * Math.log(Math.max(1 - pc, 1e-9));
    }
    return s / pairs.length;
  };
  let best = { a: 0, b: 1, loss: loss(0, 1) };
  for (let a = -1.5; a <= 1.5; a += 0.25) {
    for (let b = 0.3; b <= 3.0; b += 0.15) {
      const l = loss(a, b);
      if (l < best.loss) best = { a, b, loss: l };
    }
  }
  for (const step of [0.1, 0.025]) {
    const { a: ba, b: bb } = best;
    for (let a = ba - step * 2; a <= ba + step * 2 + 1e-9; a += step) {
      for (let b = Math.max(0.1, bb - step * 2); b <= bb + step * 2 + 1e-9; b += step) {
        const l = loss(a, b);
        if (l < best.loss) best = { a, b, loss: l };
      }
    }
  }
  return { a: +best.a.toFixed(3), b: +best.b.toFixed(3), logLoss: +best.loss.toFixed(4), n: pairs.length };
}

async function fitModelParams(db, { trainStart, trainEnd, leagueIds, calibDays = 21 }) {
  const fitEnd = addDays(trainEnd, -calibDays);
  const calibStart = addDays(fitEnd, 1);

  // 1. Ratings on the pre-calibration window only (in memory, DB untouched).
  const pre = await computeRatings(db, {
    trainStart, trainEnd: fitEnd, leagueIds, cutoffDate: fitEnd, persist: false,
  });

  // 2. Calibration matches + their corners/cards actuals.
  const hold = await db.query(
    `SELECT m.match_id, m.date, m.league_id, m.league_name, m.home_team_norm, m.away_team_norm, m.home_score, m.away_score
     FROM predictions.matches m
     WHERE m.date >= $1 AND m.date <= $2 AND m.status = 'MatchEnded'
       AND m.league_id = ANY($3) AND m.home_score IS NOT NULL
     ORDER BY m.date`,
    [calibStart, trainEnd, leagueIds]
  );
  const statRows = await db.query(
    `SELECT match_id, stat_code, home_value, away_value FROM predictions.match_stats
     WHERE stat_code IN ('STAT_TYPE_CORNER_KICKS','STAT_TYPE_YELLOW_CARDS','STAT_TYPE_RED_CARDS')`
  );
  const statsByMatch = {};
  for (const s of statRows.rows) {
    (statsByMatch[s.match_id] = statsByMatch[s.match_id] || {})[s.stat_code] = {
      home: Number(s.home_value), away: Number(s.away_value),
    };
  }
  const ctx = (m) => {
    const L = pre.leagueAvgs[m.league_id];
    if (!L) return null;
    return {
      league: leagueObjFromFit(L, pre.fits[m.league_id]),
      h: pre.ratings.get(`${m.league_id}|${m.home_team_norm}`) || null,
      a: pre.ratings.get(`${m.league_id}|${m.away_team_norm}`) || null,
    };
  };

  // 3a. Blend weight w by scoreline log-likelihood (v2: independent + DC).
  let bestW = { w: 1, ll: -Infinity, n: 0 };
  for (const w of [0, 0.25, 0.5, 0.75, 1]) {
    let ll = 0, n = 0;
    for (const m of hold.rows) {
      const c = ctx(m);
      if (!c || m.home_score > 10 || m.away_score > 10) continue;
      const sm = scorelineMatrix(c.h, c.a, c.league, { variant: 'v2', blendWeight: w });
      const p = sm.cell[m.home_score][m.away_score] / sm.total;
      if (p > 0) { ll += Math.log(p); n += 1; }
    }
    if (ll > bestW.ll) bestW = { w, ll, n };
  }

  // 3b. Bivariate correlation c by the same log-likelihood (v2b, no DC),
  // at the chosen w. Compared head to head with the v2 log-likelihood:
  // if no c beats it, the bivariate family adds nothing and c = 0.
  let bestC = { c: 0, ll: bestW.ll, n: bestW.n };
  for (const c of [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]) {
    let ll = 0, n = 0;
    for (const m of hold.rows) {
      const cx = ctx(m);
      if (!cx || m.home_score > 10 || m.away_score > 10) continue;
      const sm = scorelineMatrix(cx.h, cx.a, cx.league, { variant: 'v2b', blendWeight: bestW.w, bivarC: c });
      const p = sm.cell[m.home_score][m.away_score] / sm.total;
      if (p > 0) { ll += Math.log(p); n += 1; }
    }
    if (ll > bestC.ll) bestC = { c, ll, n };
  }

  // 4. Platt fits, separately for v2 and v2b raw totals probabilities.
  const collectPairs = (variant) => {
    const pairs = { over25: [], btts: [], corners: [], cards: [] };
    for (const m of hold.rows) {
      const c = ctx(m);
      if (!c) continue;
      const p = predict(c.h, c.a, c.league, {
        variant, blendWeight: bestW.w, bivarC: bestC.c,
      });
      pairs.over25.push({ p: p.over25, y: (m.home_score + m.away_score) > 2.5 ? 1 : 0 });
      pairs.btts.push({ p: p.bttsYes, y: (m.home_score > 0 && m.away_score > 0) ? 1 : 0 });
      const st = statsByMatch[m.match_id] || {};
      const cornersTotal = st.STAT_TYPE_CORNER_KICKS
        ? st.STAT_TYPE_CORNER_KICKS.home + st.STAT_TYPE_CORNER_KICKS.away : null;
      const cardsTotal = st.STAT_TYPE_YELLOW_CARDS && st.STAT_TYPE_RED_CARDS
        ? st.STAT_TYPE_YELLOW_CARDS.home + st.STAT_TYPE_YELLOW_CARDS.away
          + st.STAT_TYPE_RED_CARDS.home + st.STAT_TYPE_RED_CARDS.away : null;
      if (cornersTotal !== null) pairs.corners.push({ p: p.over95Corners, y: cornersTotal > 9.5 ? 1 : 0 });
      if (cardsTotal !== null) pairs.cards.push({ p: p.over35Cards, y: cardsTotal > 3.5 ? 1 : 0 });
    }
    return pairs;
  };
  const pairsV2 = collectPairs('v2');
  const pairsV2b = collectPairs('v2b');
  const plattOf = (pairs) => ({
    over25: fitPlatt(pairs.over25),
    btts: fitPlatt(pairs.btts),
    corners: fitPlatt(pairs.corners),
    cards: fitPlatt(pairs.cards),
  });

  return {
    blendWeight: bestW.w,
    bivarC: bestC.c,
    loglikV2: +bestW.ll.toFixed(2),
    loglikV2b: +bestC.ll.toFixed(2),
    calibN: bestW.n,
    calibWindow: `${calibStart}..${trainEnd}`,
    plattV2: plattOf(pairsV2),
    plattV2b: plattOf(pairsV2b),
  };
}

async function saveModelParams(db, params) {
  await db.query(
    `INSERT INTO predictions.model_params (key, value, updated_at)
     VALUES ('live', $1::jsonb, now())
     ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()`,
    [JSON.stringify(params)]
  );
}

module.exports = { fitModelParams, saveModelParams, leagueObjFromFit, fitPlatt };
