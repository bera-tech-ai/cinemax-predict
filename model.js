"use strict";
// Cinemax Predict — Poisson goals model, with a fitted home-advantage
// correction (gamma) and a Dixon-Coles draw correction (rho).
// Pure, deterministic functions. No LLM, no network, no paid service.
//   predict(homeRating, awayRating, league, opts) -> probabilities
// Ratings come from predictions.team_ratings (see ratings.js); leagueAvg
// from predictions.league_averages, which also carries the fitted
// home_advantage (gamma) and dc_rho per league. A null rating falls back
// to a league-average team (attack/defence 1.0, corners/cards at league
// mean). opts.variant 'baseline' reproduces the Phase 1 model (gamma = 1,
// rho = 0) for A/B backtesting; 'corrected' (default) uses the fits.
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

function fallbackTeam(league) {
  const num = (v) => { const n = Number(v); return Number.isFinite(n) ? n : 0; };
  const avgC = num(league.avg_corners);
  const avgK = num(league.avg_cards);
  return {
    attack_home: 1, attack_away: 1, defence_home: 1, defence_away: 1,
    corners_for: avgC / 2, corners_against: avgC / 2,
    cards_for: avgK / 2, cards_against: avgK / 2,
    penalty_rate: num(league.avg_pens) / 2,
    red_rate: num(league.avg_reds) / 2,
  };
}

function predict(homeRating, awayRating, league, opts) {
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
  });
  const h = homeRating ? norm(homeRating) : fallbackTeam(league);
  const a = awayRating ? norm(awayRating) : fallbackTeam(league);
  const avgGh = num(league.avg_goals_home, 1.3);
  const avgGa = num(league.avg_goals_away, 1.2);

  // Home-advantage correction (gamma) and Dixon-Coles draw correlation
  // (rho), fitted per league by maximum likelihood on the training
  // matches (see ratings.js). gamma scales home goals up and away goals
  // down, preserving total goals — it corrects the *split*, which is
  // where the Phase 1 model was biased (home overrated, away underrated),
  // while the totals markets were already well calibrated.
  // Variant 'baseline' reproduces the Phase 1 model exactly (gamma = 1,
  // rho = 0) so the backtest can A/B the correction on identical folds.
  const variant = (opts && opts.variant) || 'corrected';
  const gammaRaw = variant === 'baseline' ? 1
    : num(league.home_advantage, 1);
  // Guard: a null/missing/zero gamma must mean "no correction" (1), never 0.
  const gamma = gammaRaw > 0 ? gammaRaw : 1;
  const rho = variant === 'baseline' ? 0
    : num(league.dc_rho, 0);

  const xGh = h.attack_home * a.defence_away * avgGh * gamma;
  const xGa = a.attack_away * h.defence_home * avgGa / gamma;

  // Scoreline distribution: independent Poissons, Dixon-Coles adjusted
  // on the four low scorelines, then renormalised so the matrix sums to 1.
  const cell = [];
  let total = 0;
  for (let i = 0; i <= MAX_GOALS; i++) {
    cell[i] = [];
    const pi = poissonPmf(i, xGh);
    for (let j = 0; j <= MAX_GOALS; j++) {
      const p = pi * poissonPmf(j, xGa) * dixonColesTau(i, j, xGh, xGa, rho);
      cell[i][j] = p;
      total += p;
    }
  }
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

  const penShare = league.penalty_share == null ? null : Number(league.penalty_share);
  return {
    xGHome: +xGh.toFixed(3),
    xGAway: +xGa.toFixed(3),
    gamma: +gamma.toFixed(4),
    rho: +rho.toFixed(4),
    homeWin: +pHome.toFixed(4),
    draw: +pDraw.toFixed(4),
    awayWin: +pAway.toFixed(4),
    over25: +pOver25.toFixed(4),
    under25: +(1 - pOver25).toFixed(4),
    bttsYes: +pBtts.toFixed(4),
    bttsNo: +(1 - pBtts).toFixed(4),
    expCorners: +lambdaCorners.toFixed(2),
    over95Corners: +(1 - poissonCdf(9, lambdaCorners)).toFixed(4),
    under95Corners: +poissonCdf(9, lambdaCorners).toFixed(4),
    expCards: +lambdaCards.toFixed(2),
    over35Cards: +(1 - poissonCdf(3, lambdaCards)).toFixed(4),
    under35Cards: +poissonCdf(3, lambdaCards).toFixed(4),
    penaltyAwarded: +(1 - Math.exp(-lambdaPens)).toFixed(4),
    redCard: +(1 - Math.exp(-lambdaReds)).toFixed(4),
    firstGoal: {
      penalty: penShare,
      openPlayOrHeader: penShare == null ? null : +(1 - penShare).toFixed(4),
      header: null, // not in our data; not guessed
    },
  };
}

module.exports = { predict, poissonPmf, poissonCdf, fallbackTeam, dixonColesTau };
