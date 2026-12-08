"use strict";
// Ratings computation for Cinemax Predict.
// Pure arithmetic on the stored matches + match_stats tables.
//   computeRatings(db, { trainStart, trainEnd, leagueIds, cutoffDate })
//     - trainStart/trainEnd: ISO dates (inclusive) of finished matches to learn from
//     - cutoffDate: the "as of" date for recency weights (defaults to trainEnd)
//     - writes predictions.league_averages + predictions.team_ratings
// Recency: exponential decay, weight = 0.5 ^ (ageDays / 30).
// Shrinkage: a team's rates are pulled toward the league average with
// strength k = 4 effective matches, so thin histories don't produce wild
// attack/defence numbers. Attack/defence are clamped to [0.25, 2.5].

const { poissonPmf, dixonColesTau } = require('./model');

const HALF_LIFE_DAYS = 30;
const SHRINK_K = 4;

// Fit the home-advantage correction (gamma) and Dixon-Coles draw
// correlation (rho) for one league by maximum likelihood on its training
// matches, given the final team ratings. gamma scales home goals up and
// away goals down (xGh * gamma, xGa / gamma), preserving total goals;
// rho adjusts the four low scorelines (0-0, 1-0, 0-1, 1-1).
// Grid search: gamma 0.70..1.10, rho -0.50..+0.50, step 0.01. The rho grid
// was widened from ±0.30 (round 2): UCL's fit sat at the +0.30 edge in
// every fold. The best fit inside the old ±0.30 range is tracked
// separately (gammaNarrow/rhoNarrow) so the backtest's 'corrected'
// variant still reproduces the fix-round model exactly.
// The log-likelihood splits cleanly: the Poisson part depends on gamma
// only, the tau part on (gamma, rho) for low scorelines only.
// Returns { gamma, rho, gammaNarrow, rhoNarrow, loglik, n }.
function fitGammaRho(leagueMatches, ratingFor, avgGh, avgGa) {
  const prepared = [];
  for (const m of leagueMatches) {
    const h = ratingFor(m.home_team_norm) || { attack_home: 1, attack_away: 1, defence_home: 1, defence_away: 1 };
    const a = ratingFor(m.away_team_norm) || { attack_home: 1, attack_away: 1, defence_home: 1, defence_away: 1 };
    const lam0 = h.attack_home * a.defence_away * avgGh;
    const mu0 = a.attack_away * h.defence_home * avgGa;
    if (!(lam0 > 0) || !(mu0 > 0)) continue;
    prepared.push({ hs: m.home_score, as: m.away_score, lam0, mu0 });
  }
  if (prepared.length < 20) return { gamma: 1, rho: 0, gammaNarrow: 1, rhoNarrow: 0, loglik: null, n: prepared.length };
  let best = { gamma: 1, rho: 0, loglik: -Infinity };
  let bestNarrow = { gamma: 1, rho: 0, loglik: -Infinity };
  for (let gi = 70; gi <= 110; gi++) {
    const gamma = gi / 100;
    let base = 0;
    const low = [];
    for (const p of prepared) {
      const lam = p.lam0 * gamma;
      const mu = p.mu0 / gamma;
      base += Math.log(poissonPmf(p.hs, lam)) + Math.log(poissonPmf(p.as, mu));
      if ((p.hs === 0 || p.hs === 1) && (p.as === 0 || p.as === 1)) low.push({ hs: p.hs, as: p.as, lam, mu });
    }
    for (let ri = -50; ri <= 50; ri++) {
      const rho = ri / 100;
      let ll = base;
      for (const p of low) ll += Math.log(dixonColesTau(p.hs, p.as, p.lam, p.mu, rho));
      if (ll > best.loglik) best = { gamma, rho, loglik: ll };
      if (Math.abs(rho) <= 0.30 && ll > bestNarrow.loglik) bestNarrow = { gamma, rho, loglik: ll };
    }
  }
  best.n = prepared.length;
  best.gammaNarrow = bestNarrow.gamma;
  best.rhoNarrow = bestNarrow.rho;
  best.loglikNarrow = bestNarrow.loglik;
  return best;
}

function weightFor(matchDate, cutoffDate) {
  const ageMs = new Date(cutoffDate) - new Date(matchDate);
  const ageDays = Math.max(0, ageMs / 86400000);
  return Math.pow(0.5, ageDays / HALF_LIFE_DAYS);
}
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// Fetch finished matches + their stats for the training window.
async function loadTrainingData(db, trainStart, trainEnd, leagueIds) {
  const m = await db.query(
    `SELECT match_id, date, league_id, league_name, home_team, away_team,
            home_team_norm, away_team_norm, home_score, away_score
     FROM predictions.matches
     WHERE date >= $1 AND date <= $2 AND status = 'MatchEnded'
       AND league_id = ANY($3)
       AND home_score IS NOT NULL AND away_score IS NOT NULL
     ORDER BY date`,
    [trainStart, trainEnd, leagueIds]
  );
  const ids = m.rows.map((r) => r.match_id);
  const stats = {};
  if (ids.length) {
    const s = await db.query(
      `SELECT match_id, stat_code, home_value, away_value
       FROM predictions.match_stats WHERE match_id = ANY($1)`,
      [ids]
    );
    for (const row of s.rows) {
      (stats[row.match_id] = stats[row.match_id] || {})[row.stat_code] = {
        home: Number(row.home_value),
        away: Number(row.away_value),
      };
    }
  }
  return { matches: m.rows, stats };
}

async function computeRatings(db, { trainStart, trainEnd, leagueIds, cutoffDate, persist = true }) {
  const cutoff = cutoffDate || trainEnd;
  const { matches, stats } = await loadTrainingData(db, trainStart, trainEnd, leagueIds);

  // ---- league averages + per-team accumulators ----
  const leagues = {}; // leagueId -> { name, wSum, gh, ga, corners, cards, penGoals, goals }
  const teams = {}; // leagueId|teamNorm -> acc
  const key = (leagueId, norm) => `${leagueId}|${norm}`;

  function teamAcc(leagueId, leagueName, norm, name) {
    const k = key(leagueId, norm);
    if (!teams[k]) {
      teams[k] = {
        leagueId, leagueName, norm, name,
        w: 0, wStats: 0, wStatsH: 0, wStatsA: 0,
        wHome: 0, wAway: 0,
        gfHome: 0, gaHome: 0, gfAway: 0, gaAway: 0,
        cornersFor: 0, cornersAgainst: 0,
        cardsFor: 0, cardsAgainst: 0,
        pens: 0, reds: 0,
        games: 0,
        // Shots-on-target, home/away split (round 2: the expected-goals
        // blend). Rates are per game; wStatsH/A are the recency-weight
        // sums for home/away games with stats. NOTE: the feed's total
        // shots field (STAT_TYPE_SHOTS) is dead — all zeros in all 481
        // stored matches — so the blend uses SOT only. Off-target shots
        // are real too, so total shots could be reconstructed as
        // SOT + off-target if SOT alone underperforms.
        sotForH: 0, sotAgainstH: 0, sotForA: 0, sotAgainstA: 0,
      };
    }
    return teams[k];
  }

  for (const m of matches) {
    const w = weightFor(m.date, cutoff);
    const L = (leagues[m.league_id] = leagues[m.league_id] || {
      name: m.league_name, wSum: 0, wStats: 0, wShots: 0, gh: 0, ga: 0, corners: 0, cards: 0, penGoals: 0, goals: 0, goalsStats: 0, pens: 0, reds: 0, count: 0,
      sotH: 0, sotA: 0,
    });
    L.wSum += w; L.gh += w * m.home_score; L.ga += w * m.away_score;
    L.goals += w * (m.home_score + m.away_score); L.count += 1;

    const st = stats[m.match_id] || {};
    const num = (code, side) => {
      const v = st[code] && st[code][side];
      return Number.isFinite(v) ? v : null;
    };
    const cH = num('STAT_TYPE_CORNER_KICKS', 'home');
    const cA = num('STAT_TYPE_CORNER_KICKS', 'away');
    const yH = num('STAT_TYPE_YELLOW_CARDS', 'home');
    const yA = num('STAT_TYPE_YELLOW_CARDS', 'away');
    const rH = num('STAT_TYPE_RED_CARDS', 'home');
    const rA = num('STAT_TYPE_RED_CARDS', 'away');
    const pH = num('STAT_TYPE_PENALTY', 'home');
    const pA = num('STAT_TYPE_PENALTY', 'away');
    const sotH = num('STAT_TYPE_SHOTS_ON_TARGET', 'home');
    const sotA = num('STAT_TYPE_SHOTS_ON_TARGET', 'away');
    if (cH !== null && cA !== null) {
      L.wStats += w; L.corners += w * (cH + cA);
      L.goalsStats += w * (m.home_score + m.away_score);
    }
    if (yH !== null && yA !== null && rH !== null && rA !== null) { L.cards += w * (yH + yA + rH + rA); L.reds += w * (rH + rA); }
    if (pH !== null && pA !== null) { L.penGoals += w * (pH + pA); L.pens += w * (pH + pA); }
    if (sotH !== null && sotA !== null) {
      L.wShots += w; L.sotH += w * sotH; L.sotA += w * sotA;
    }

    const home = teamAcc(m.league_id, m.league_name, m.home_team_norm, m.home_team);
    const away = teamAcc(m.league_id, m.league_name, m.away_team_norm, m.away_team);
    home.w += w; home.wHome += w; home.gfHome += w * m.home_score; home.gaHome += w * m.away_score; home.games += 1;
    away.w += w; away.wAway += w; away.gfAway += w * m.away_score; away.gaAway += w * m.home_score; away.games += 1;
    if (cH !== null && cA !== null) {
      home.wStats += w; away.wStats += w;
      home.cornersFor += w * cH; home.cornersAgainst += w * cA; away.cornersFor += w * cA; away.cornersAgainst += w * cH;
    }
    if (yH !== null && yA !== null && rH !== null && rA !== null) {
      home.cardsFor += w * (yH + rH); home.cardsAgainst += w * (yA + rA);
      away.cardsFor += w * (yA + rA); away.cardsAgainst += w * (yH + rH);
    }
    if (pH !== null && pA !== null) { home.pens += w * pH; away.pens += w * pA; }
    if (rH !== null && rA !== null) { home.reds += w * rH; away.reds += w * rA; }
    if (sotH !== null && sotA !== null) {
      home.wStatsH += w; away.wStatsA += w;
      home.sotForH += w * sotH; home.sotAgainstH += w * sotA;
      away.sotForA += w * sotA; away.sotAgainstA += w * sotH;
    }
  }

  // ---- league averages (in memory first; gamma/rho fitted below) ----
  const leagueAvgs = {};
  for (const [leagueId, L] of Object.entries(leagues)) {
    const avgGh = L.wSum ? L.gh / L.wSum : 0;
    const avgGa = L.wSum ? L.ga / L.wSum : 0;
    const avgCorners = L.wStats ? L.corners / L.wStats : 0;
    const avgCards = L.wStats ? L.cards / L.wStats : 0;
    const avgPens = L.wStats ? L.pens / L.wStats : null;
    const avgReds = L.wStats ? L.reds / L.wStats : null;
    const penShare = L.goalsStats > 0 ? L.penGoals / L.goalsStats : null;
    leagueAvgs[leagueId] = {
      leagueId, leagueName: L.name, avgGh, avgGa, avgCorners, avgCards, avgPens, avgReds, penShare, count: L.count,
      avgSotHome: L.wShots ? L.sotH / L.wShots : 0,
      avgSotAway: L.wShots ? L.sotA / L.wShots : 0,
      gamma: 1, rho: 0,
    };
  }

  // ---- final team ratings (in memory) ----
  const finalRatings = new Map();
  for (const t of Object.values(teams)) {
    const L = leagueAvgs[t.leagueId];
    if (!L || !L.avgGh || !L.avgGa) continue;
    const shrink = (raw, prior, wSum) => (raw * wSum + prior * SHRINK_K) / (wSum + SHRINK_K);
    const r = {
      norm: t.norm, name: t.name, leagueId: t.leagueId, leagueName: t.leagueName,
      attack_home: clamp(shrink(t.wHome ? t.gfHome / t.wHome / L.avgGh : 1, 1, t.wHome), 0.25, 2.5),
      attack_away: clamp(shrink(t.wAway ? t.gfAway / t.wAway / L.avgGa : 1, 1, t.wAway), 0.25, 2.5),
      defence_home: clamp(shrink(t.wHome ? t.gaHome / t.wHome / L.avgGh : 1, 1, t.wHome), 0.25, 2.5),
      defence_away: clamp(shrink(t.wAway ? t.gaAway / t.wAway / L.avgGa : 1, 1, t.wAway), 0.25, 2.5),
      corners_for: shrink(t.wStats ? (t.cornersFor / t.wStats) : L.avgCorners / 2, L.avgCorners / 2, t.wStats),
      corners_against: shrink(t.wStats ? (t.cornersAgainst / t.wStats) : L.avgCorners / 2, L.avgCorners / 2, t.wStats),
      cards_for: shrink(t.wStats ? (t.cardsFor / t.wStats) : L.avgCards / 2, L.avgCards / 2, t.wStats),
      cards_against: shrink(t.wStats ? (t.cardsAgainst / t.wStats) : L.avgCards / 2, L.avgCards / 2, t.wStats),
      penalty_rate: shrink(t.wStats ? (t.pens / t.wStats) : 0, 0, t.wStats),
      red_rate: shrink(t.wStats ? (t.reds / t.wStats) : 0, 0, t.wStats),
      // Shots-on-target per game, home/away split, shrunk toward the
      // league per-game average. Priors cross over for "against": SOT a
      // team concedes at home are SOT by away teams (avgSotAway), and
      // vice versa. Clamped to sane ranges.
      sot_for_home: clamp(shrink(t.wStatsH ? t.sotForH / t.wStatsH : L.avgSotHome, L.avgSotHome, t.wStatsH), 0, 20),
      sot_for_away: clamp(shrink(t.wStatsA ? t.sotForA / t.wStatsA : L.avgSotAway, L.avgSotAway, t.wStatsA), 0, 20),
      sot_against_home: clamp(shrink(t.wStatsH ? t.sotAgainstH / t.wStatsH : L.avgSotAway, L.avgSotAway, t.wStatsH), 0, 20),
      sot_against_away: clamp(shrink(t.wStatsA ? t.sotAgainstA / t.wStatsA : L.avgSotHome, L.avgSotHome, t.wStatsA), 0, 20),
      games: t.games,
    };
    finalRatings.set(`${t.leagueId}|${t.norm}`, r);
  }

  // ---- fit gamma / rho per league on the same training matches ----
  const fits = {};
  for (const [leagueId, L] of Object.entries(leagueAvgs)) {
    const lm = matches.filter((m) => m.league_id === leagueId);
    const fit = fitGammaRho(lm, (norm) => finalRatings.get(`${leagueId}|${norm}`), L.avgGh, L.avgGa);
    L.gamma = fit.gamma;
    L.rho = fit.rho;
    L.gammaNarrow = fit.gammaNarrow;
    L.rhoNarrow = fit.rhoNarrow;
    fits[leagueId] = fit;
  }

  // ---- partial pooling of gamma toward the cross-league mean ----
  // Per-league gamma is noisy on ~100 matches; the fix round showed it
  // overshooting out of sample in the Premier League (fitted 0.80–0.90,
  // hurt Brier). Shrink each league's gamma toward the n-weighted mean
  // of all leagues' gammas, with strength K = 60 effective matches:
  // gamma_shrunk = pooled + (gamma - pooled) * n / (n + K). The shrunk
  // value is what the v2 model uses (and what is stored); the raw fit
  // stays in fits[].gamma for the 'corrected' comparison variant.
  const GAMMA_SHRINK_K = 60;
  let pooledNum = 0, pooledDen = 0;
  for (const f of Object.values(fits)) { if (f.n > 0) { pooledNum += f.gamma * f.n; pooledDen += f.n; } }
  const pooledGamma = pooledDen ? pooledNum / pooledDen : 1;
  for (const [leagueId, L] of Object.entries(leagueAvgs)) {
    const f = fits[leagueId];
    const s = f.n / (f.n + GAMMA_SHRINK_K);
    f.gammaRaw = f.gamma;
    f.gammaShrunk = pooledGamma + (f.gamma - pooledGamma) * s;
    L.gamma = f.gammaShrunk;
  }

  // ---- write league averages (with fitted gamma / rho) ----
  if (persist) {
  for (const [leagueId, L] of Object.entries(leagueAvgs)) {
    await db.query(
      `INSERT INTO predictions.league_averages
         (league_id, league_name, avg_goals_home, avg_goals_away, avg_corners, avg_cards, avg_pens, avg_reds, penalty_share, home_advantage, dc_rho, matches_count, updated_at,
          avg_sot_home, avg_sot_away, gamma_narrow, rho_narrow)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12, now(), $13,$14,$15,$16)
       ON CONFLICT (league_id) DO UPDATE SET league_name=EXCLUDED.league_name,
         avg_goals_home=EXCLUDED.avg_goals_home, avg_goals_away=EXCLUDED.avg_goals_away,
         avg_corners=EXCLUDED.avg_corners, avg_cards=EXCLUDED.avg_cards,
         avg_pens=EXCLUDED.avg_pens, avg_reds=EXCLUDED.avg_reds,
         penalty_share=EXCLUDED.penalty_share, home_advantage=EXCLUDED.home_advantage,
         dc_rho=EXCLUDED.dc_rho, matches_count=EXCLUDED.matches_count, updated_at=now(),
         avg_sot_home=EXCLUDED.avg_sot_home, avg_sot_away=EXCLUDED.avg_sot_away,
         gamma_narrow=EXCLUDED.gamma_narrow, rho_narrow=EXCLUDED.rho_narrow`,
      [leagueId, L.leagueName, L.avgGh, L.avgGa, L.avgCorners, L.avgCards, L.avgPens, L.avgReds, L.penShare, L.gamma, L.rho, L.count,
       L.avgSotHome, L.avgSotAway, L.gammaNarrow, L.rhoNarrow]
    );
  }
  }

  // ---- write team ratings ----
  let rated = 0;
  if (persist) {
  for (const r of finalRatings.values()) {
    await db.query(
      `INSERT INTO predictions.team_ratings
         (team_norm, team_name, league_id, league_name, attack_home, attack_away,
          defence_home, defence_away, corners_for, corners_against, cards_for,
          cards_against, penalty_rate, red_rate, matches_played, updated_at,
          sot_for_home, sot_for_away, sot_against_home, sot_against_away)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15, now(),
               $16,$17,$18,$19)
       ON CONFLICT (team_norm, league_id) DO UPDATE SET team_name=EXCLUDED.team_name,
         league_name=EXCLUDED.league_name, attack_home=EXCLUDED.attack_home,
         attack_away=EXCLUDED.attack_away, defence_home=EXCLUDED.defence_home,
         defence_away=EXCLUDED.defence_away, corners_for=EXCLUDED.corners_for,
         corners_against=EXCLUDED.corners_against, cards_for=EXCLUDED.cards_for,
         cards_against=EXCLUDED.cards_against, penalty_rate=EXCLUDED.penalty_rate,
         red_rate=EXCLUDED.red_rate, matches_played=EXCLUDED.matches_played, updated_at=now(),
         sot_for_home=EXCLUDED.sot_for_home, sot_for_away=EXCLUDED.sot_for_away,
         sot_against_home=EXCLUDED.sot_against_home, sot_against_away=EXCLUDED.sot_against_away`,
      [r.norm, r.name, r.leagueId, r.leagueName, r.attack_home, r.attack_away, r.defence_home, r.defence_away,
       r.corners_for, r.corners_against, r.cards_for, r.cards_against, r.penalty_rate, r.red_rate, r.games,
       r.sot_for_home, r.sot_for_away, r.sot_against_home, r.sot_against_away]
    );
    rated += 1;
  }
  } else {
    rated = finalRatings.size;
  }
  return { leagueAvgs, ratings: finalRatings, teamsRated: rated, matchesUsed: matches.length, fits };
}

module.exports = { computeRatings, weightFor, fitGammaRho };
