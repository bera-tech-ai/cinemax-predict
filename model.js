"use strict";
// Cinemax Predict — goals model, round 2.
// Pure, deterministic functions. No LLM, no network, no paid service.
//   predict(homeRating, awayRating, league, opts) -> probabilities
//   scorelineMatrix(homeRating, awayRating, league, opts) -> 11x11 matrix
// Ratings come from predictions.team_ratings (see ratings.js); leagueAvg
// from predictions.league_averages, which also carries the fitted
// home_advantage (gamma, shrunk toward the cross-league mean in round 2)
// and dc_rho per league. A null rating falls back to a league-average
// team (attack/defence 1.0, corners/cards/SOT at league mean).
//
// Variants (opts.variant):
//   'baseline'  — Phase 1 model exactly (gamma = 1, rho = 0, goals only)
//   'corrected' — fix-round model (narrow-grid gamma/rho, goals only)
//   'v2'        — round 2: shrunk gamma, wide-grid rho, goals lambda
//                 blended with a shots-on-target lambda, Platt-calibrated
//                 totals probabilities
//   'v2b'       — v2 with a Maher bivariate-Poisson scoreline matrix
//                 (correlation c) instead of independent Poissons + DC
// The plain-Poisson path is kept as 'baseline'/'corrected' for A/B
// comparison; it is not deleted.
//
// Goals lambda, round 2. Two independent estimates of each team's
// expected goals are blended:
//   lambdaGoals — from goals scored/conceded (the Phase 1 estimate).
//   lambdaSot   — from shots-on-target volume: a team's SOT-for rate
//                 relative to the league average, times the opponent's
//                 SOT-against rate relative to the league average,
//                 times the league's average goals. Assumes league-
//                 average finishing; team finishing skill is mostly
//                 noise, so it is not modelled. NOTE: the feed's total
//                 shots field is dead (all zeros), so the blend uses
//                 shots-on-target only.
//   lambda = w * lambdaGoals + (1 - w) * lambdaSot, w fitted on a
//   nested holdout inside the training window (see calibrate.js).
//
// Totals calibration (Platt): the totals probabilities ran hot on the
// over/yes side in both earlier rounds. Each totals market gets a
// 2-parameter logistic correction, p_cal = sigmoid(a + b*logit(p)),
// fitted on a nested holdout inside the training window only — never
// on the test fold. 1X2 probabilities are NOT Platt-corrected; their
// calibration was fixed in the fix round and must not be disturbed.
//
// First-goal method: our data records penalty goals but NEVER how a goal
// was scored (goal events carry reason UNKNOWN), so the split is
// { penalty: <league penalty share of goals>, openPlayOrHeader: <rest>,
//   header: null } — header share is NOT in our data and is not guessed.

const MAX_GOALS = 10;
const LOG_FACT = [0];
for (let i = 1; i <= MAX_GOALS; i++) LOG_FACT[i] = LOG_FACT[i - 1] + Math.log(i);

function poissonPmf(k, lambda) {
  if (lambda <= 0) return k === 0 ? 1 : 0;
  return Math.exp(-lambda + k * Math.log(lambda) - LOG_FACT[k]);
}
function poissonCdf(k, lambda) {
  let s = 0;
  for (let i = 0; i <= k; i++) s += poissonPmf(i, lambda);
  return s;
}

// Maher bivariate-Poisson pmf: goals share a common component lam3,
// which induces positive correlation c between the two counts.
// c = 0 reduces exactly to independent Poissons.
function bivarPmf(x, y, lamH, lamA, c) {
  const lam3 = c * Math.sqrt(Math.max(lamH, 0) * Math.max(lamA, 0));
  const lam1 = Math.max(lamH - lam3, 0.0001);
  const lam2 = Math.max(lamA - lam3, 0.0001);
  let s = 0;
  for (let k = 0; k <= Math.min(x, y); k++) {
    s += poissonPmf(k, lam3) * poissonPmf(x - k, lam1) * poissonPmf(y - k, lam2);
  }
  return s;
}

// Dixon–Coles adjustment for the four low scorelines. tau multiplies the
// independent-Poisson probability of that scoreline. rho < 0 (the usual
// fitted value) raises 0-0 and 1-1 and lowers 1-0 and 0-1 — i.e. more
// draws, which independent Poissons undercount. Clamped to a small
// positive floor so a log-likelihood never sees a negative probability.
function dixonColesTau(hs, as, lambda, mu, rho) {
  if (rho === 0 || rho == null) return 1;
  let t = 1;
  if (hs === 0 && as === 0) t = 1 - lambda * mu * rho;
  else if (hs === 1 && as === 0) t = 1 + lambda * rho;
  else if (hs === 0 && as === 1) t = 1 + mu * rho;
  else if (hs === 1 && as === 1) t = 1 - rho;
  return Math.max(t, 0.05);
}

function platt(p, ab) {
  if (!ab || ab.a == null || ab.b == null) return p;
  const pc = Math.min(0.999, Math.max(0.001, p));
  const z = ab.a + ab.b * Math.log(pc / (1 - pc));
  return 1 / (1 + Math.exp(-z));
}

function fallbackTeam(league) {
  const num = (v, dflt) => { const n = Number(v); return Number.isFinite(n) ? n : dflt; };
  const avgC = num(league.avg_corners, 0);
  const avgK = num(league.avg_cards, 0);
  const avgSotH = num(league.avg_sot_home, 5);
  const avgSotA = num(league.avg_sot_away, 4);
  return {
    attack_home: 1, attack_away: 1, defence_home: 1, defence_away: 1,
    corners_for: avgC / 2, corners_against: avgC / 2,
    cards_for: avgK / 2, cards_against: avgK / 2,
    penalty_rate: num(league.avg_pens, 0) / 2,
    red_rate: num(league.avg_reds, 0) / 2,
    sot_for_home: avgSotH, sot_for_away: avgSotA,
    sot_against_home: avgSotA, sot_against_away: avgSotH,
  };
}

// Build the scoreline matrix for a match. Returns the normalised cell
// matrix plus the lambdas and corrections used, so the calibration
// fitter can score scoreline log-likelihoods directly.
function scorelineMatrix(homeRating, awayRating, league, opts) {
  // pg returns NUMERIC columns as strings; coerce everything to numbers
  // here so the model works on raw DB rows. Addition on strings would
  // concatenate ("4.5"+"4.2") and poison corners/cards with NaN.
  const num = (v, dflt) => { const n = Number(v); return Number.isFinite(n) ? n : dflt; };
  const norm = (r) => ({
    attack_home: num(r.attack_home, 1),
    attack_away: num(r.attack_away, 1),
    defence_home: num(r.defence_home, 1),
    defence_away: num(r.defence_away, 1),
    corners_for: num(r.corners_for, 0),
    corners_against: num(r.corners_against, 0),
    cards_for: num(r.cards_for, 0),
    cards_against: num(r.cards_against, 0),
    penalty_rate: num(r.penalty_rate, 0),
    red_rate: num(r.red_rate, 0),
    sot_for_home: num(r.sot_for_home, 0),
    sot_for_away: num(r.sot_for_away, 0),
    sot_against_home: num(r.sot_against_home, 0),
    sot_against_away: num(r.sot_against_away, 0),
  });
  const h = homeRating ? norm(homeRating) : fallbackTeam(league);
  const a = awayRating ? norm(awayRating) : fallbackTeam(league);
  const avgGh = num(league.avg_goals_home, 1.3);
  const avgGa = num(league.avg_goals_away, 1.2);
  const avgSotH = num(league.avg_sot_home, 0);
  const avgSotA = num(league.avg_sot_away, 0);

  const variant = (opts && opts.variant) || 'corrected';
  // Gamma / rho per variant. 'corrected' uses the narrow-grid fit
  // (rho within ±0.30) so it reproduces the fix-round model exactly;
  // v2/v2b use the shrunk gamma and the wide-grid rho.
  let gamma = 1;
  let rho = 0;
  if (variant === 'corrected') {
    gamma = num(league.gamma_narrow != null ? league.gamma_narrow : league.home_advantage, 1);
    rho = num(league.rho_narrow != null ? league.rho_narrow : league.dc_rho, 0);
  } else if (variant === 'v2' || variant === 'v2b') {
    gamma = num(league.home_advantage, 1);
    rho = num(league.dc_rho, 0);
  }
  if (!(gamma > 0)) gamma = 1;
  // v2b replaces Dixon-Coles with the bivariate correlation; applying
  // both would double-correct the draws.
  const bivarC = variant === 'v2b' ? num(opts && opts.bivarC, 0) : 0;
  if (variant === 'v2b') rho = 0;

  // Goals-based lambdas (Phase 1 formula, gamma-corrected split).
  const xGhGoals = h.attack_home * a.defence_away * avgGh * gamma;
  const xGaGoals = a.attack_away * h.defence_home * avgGa / gamma;

  // SOT-based lambdas. A ratio of 1 means "league-average SOT volume";
  // missing/zero league averages or team rates fall back to 1.
  const ratio = (v, avg) => (v > 0 && avg > 0 ? v / avg : 1);
  const xGhSot = avgGh * ratio(h.sot_for_home, avgSotH) * ratio(a.sot_against_away, avgSotA) * gamma;
  const xGaSot = avgGa * ratio(a.sot_for_away, avgSotA) * ratio(h.sot_against_home, avgSotH) / gamma;

  // Blend weight w: 1 = goals only (baseline/corrected), fitted value
  // for v2/v2b (see calibrate.js).
  const w = (variant === 'v2' || variant === 'v2b')
    ? num(opts && opts.blendWeight, 1) : 1;
  const lambdaH = w * xGhGoals + (1 - w) * xGhSot;
  const lambdaA = w * xGaGoals + (1 - w) * xGaSot;

  const cell = [];
  let total = 0;
  for (let i = 0; i <= MAX_GOALS; i++) {
    cell[i] = [];
    for (let j = 0; j <= MAX_GOALS; j++) {
      let p;
      if (bivarC > 0) {
        p = bivarPmf(i, j, lambdaH, lambdaA, bivarC);
      } else {
        p = poissonPmf(i, lambdaH) * poissonPmf(j, lambdaA)
          * dixonColesTau(i, j, lambdaH, lambdaA, rho);
      }
      cell[i][j] = p;
      total += p;
    }
  }
  return {
    cell, total, lambdaH, lambdaA, lambdaGoalsH: xGhGoals, lambdaGoalsA: xGaGoals,
    lambdaSotH: xGhSot, lambdaSotA: xGaSot, gamma, rho, blendWeight: w, bivarC,
    home: h, away: a, avgGh, avgGa,
  };
}

function predict(homeRating, awayRating, league, opts) {
  const num = (v, dflt) => { const n = Number(v); return Number.isFinite(n) ? n : dflt; };
  const variant = (opts && opts.variant) || 'corrected';
  const m = scorelineMatrix(homeRating, awayRating, league, opts);
  const { cell, total, lambdaH, lambdaA } = m;
  const h = m.home;
  const a = m.away;

  let pHome = 0, pDraw = 0, pAway = 0, pOver25 = 0, pBtts = 0;
  for (let i = 0; i <= MAX_GOALS; i++) {
    for (let j = 0; j <= MAX_GOALS; j++) {
      const p = cell[i][j] / total;
      if (i > j) pHome += p;
      else if (i === j) pDraw += p;
      else pAway += p;
      if (i + j > 2.5) pOver25 += p;
      if (i > 0 && j > 0) pBtts += p;
    }
  }

  // Corners: each team's total-corners rate, averaged.
  const lambdaCorners = (h.corners_for + h.corners_against + a.corners_for + a.corners_against) / 2;
  // Cards: yellow + red per team, averaged the same way.
  const lambdaCards = (h.cards_for + h.cards_against + a.cards_for + a.cards_against) / 2;
  // Penalty / red card: at least one in the match.
  const lambdaPens = (h.penalty_rate || 0) + (a.penalty_rate || 0);
  const lambdaReds = (h.red_rate || 0) + (a.red_rate || 0);

  // Totals calibration (round 2): Platt-correct the totals probabilities
  // only. 1X2 is left alone — its calibration was fixed in the fix round.
  const plattParams = (variant === 'v2' || variant === 'v2b') && opts && opts.platt ? opts.platt : null;
  const over25 = platt(pOver25, plattParams && plattParams.over25);
  const bttsYes = platt(pBtts, plattParams && plattParams.btts);
  const over95Corners = platt(1 - poissonCdf(9, lambdaCorners), plattParams && plattParams.corners);
  const over35Cards = platt(1 - poissonCdf(3, lambdaCards), plattParams && plattParams.cards);

  const penShare = league.penalty_share == null ? null : Number(league.penalty_share);
  return {
    xGHome: +lambdaH.toFixed(3),
    xGAway: +lambdaA.toFixed(3),
    lambdaSotHome: +m.lambdaSotH.toFixed(3),
    lambdaSotAway: +m.lambdaSotA.toFixed(3),
    gamma: +m.gamma.toFixed(4),
    rho: +m.rho.toFixed(4),
    blendWeight: +m.blendWeight.toFixed(3),
    bivarC: +m.bivarC.toFixed(3),
    homeWin: +pHome.toFixed(4),
    draw: +pDraw.toFixed(4),
    awayWin: +pAway.toFixed(4),
    over25: +over25.toFixed(4),
    under25: +(1 - over25).toFixed(4),
    bttsYes: +bttsYes.toFixed(4),
    bttsNo: +(1 - bttsYes).toFixed(4),
    expCorners: +lambdaCorners.toFixed(2),
    over95Corners: +over95Corners.toFixed(4),
    under95Corners: +(1 - over95Corners).toFixed(4),
    expCards: +lambdaCards.toFixed(2),
    over35Cards: +over35Cards.toFixed(4),
    under35Cards: +(1 - over35Cards).toFixed(4),
    penaltyAwarded: +(1 - Math.exp(-lambdaPens)).toFixed(4),
    redCard: +(1 - Math.exp(-lambdaReds)).toFixed(4),
    firstGoal: {
      penalty: penShare,
      openPlayOrHeader: penShare == null ? null : +(1 - penShare).toFixed(4),
      header: null, // not in our data; not guessed
    },
  };
}

module.exports = { predict, poissonPmf, poissonCdf, bivarPmf, fallbackTeam, dixonColesTau, scorelineMatrix, platt };
