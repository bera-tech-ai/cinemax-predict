"use strict";
// Calibration diagnostic: mean predicted probability vs actual frequency,
// per market, on the same train/holdout split as backtest.js.
// (Recomputes train-window ratings, diagnoses, restores live ratings.)
require('/home/hatch/workspace/cloud-bera-merged-test/setenv.js');
const { Client } = require('/home/hatch/workspace/cinemax-api/node_modules/pg');
const { computeRatings } = require('./ratings');
const { predict } = require('./model');

const TRAIN_START = '2026-08-25';
const TRAIN_END = '2026-11-23';
const HOLDOUT_START = '2026-11-24';
const HOLDOUT_END = '2026-12-07';
const FULL_END = '2026-12-07';
const LEAGUE_IDS = [
  '4663840386660596064', '8879209637879380320', '4807955574736451936',
  '2628213355089131872', '2249910986390010208', '1391412307422509408',
];

async function main() {
  const pg = new Client({ connectionString: process.env.DATABASE_URL });
  await pg.connect();
  await computeRatings(pg, { trainStart: TRAIN_START, trainEnd: TRAIN_END, leagueIds: LEAGUE_IDS, cutoffDate: TRAIN_END });
  const ratings = await pg.query('SELECT * FROM predictions.team_ratings');
  const leagues = await pg.query('SELECT * FROM predictions.league_averages');
  const ratingMap = new Map(ratings.rows.map((r) => [`${r.team_norm}|${r.league_id}`, r]));
  const leagueMap = new Map(leagues.rows.map((r) => [r.league_id, r]));
  const hold = await pg.query(
    `SELECT m.*, s.home_value AS ch, s.away_value AS ca
     FROM predictions.matches m
     LEFT JOIN predictions.match_stats s ON s.match_id = m.match_id AND s.stat_code = 'STAT_TYPE_CORNER_KICKS'
     WHERE m.date >= $1 AND m.date <= $2 AND m.status = 'MatchEnded'
       AND m.league_id = ANY($3) AND m.home_score IS NOT NULL`,
    [HOLDOUT_START, HOLDOUT_END, LEAGUE_IDS]
  );
  const cardRows = await pg.query(
    `SELECT match_id,
       SUM(CASE WHEN stat_code='STAT_TYPE_YELLOW_CARDS' THEN home_value+away_value ELSE 0 END) AS y,
       SUM(CASE WHEN stat_code='STAT_TYPE_RED_CARDS' THEN home_value+away_value ELSE 0 END) AS r
     FROM predictions.match_stats
     WHERE stat_code IN ('STAT_TYPE_YELLOW_CARDS','STAT_TYPE_RED_CARDS') GROUP BY 1`
  );
  const cardsByMatch = new Map(cardRows.rows.map((x) => [x.match_id, Number(x.y || 0) + Number(x.r || 0)]));

  let n = 0;
  const sum = { pH: 0, pD: 0, pA: 0, pO25: 0, pBtts: 0, pC95: 0, pK35: 0, expC: 0, expK: 0 };
  const act = { H: 0, D: 0, A: 0, o25: 0, btts: 0, c95: 0, k35: 0, cTot: 0, kTot: 0, cN: 0, kN: 0 };
  for (const m of hold.rows) {
    const league = leagueMap.get(m.league_id);
    if (!league) continue;
    const p = predict(
      ratingMap.get(`${m.home_team_norm}|${m.league_id}`) || null,
      ratingMap.get(`${m.away_team_norm}|${m.league_id}`) || null,
      { avg_goals_home: +league.avg_goals_home, avg_goals_away: +league.avg_goals_away, avg_corners: +league.avg_corners, avg_cards: +league.avg_cards, avg_pens: +league.avg_pens, avg_reds: +league.avg_reds, penalty_share: league.penalty_share == null ? null : +league.penalty_share }
    );
    n += 1;
    sum.pH += p.homeWin; sum.pD += p.draw; sum.pA += p.awayWin;
    sum.pO25 += p.over25; sum.pBtts += p.bttsYes; sum.pC95 += p.over95Corners; sum.pK35 += p.over35Cards;
    sum.expC += p.expCorners; sum.expK += p.expCards;
    const o = m.home_score > m.away_score ? 'H' : m.home_score === m.away_score ? 'D' : 'A';
    act[o] += 1;
    if (m.home_score + m.away_score > 2.5) act.o25 += 1;
    if (m.home_score > 0 && m.away_score > 0) act.btts += 1;
    if (m.ch != null && m.ca != null) {
      const tot = +m.ch + +m.ca; act.cTot += tot; act.cN += 1;
      if (tot > 9.5) act.c95 += 1;
    }
    if (cardsByMatch.has(m.match_id)) {
      const tot = cardsByMatch.get(m.match_id); act.kTot += tot; act.kN += 1;
      if (tot > 3.5) act.k35 += 1;
    }
  }
  const f = (x) => (x / n).toFixed(3);
  console.log(JSON.stringify({
    n,
    homeWin: { predicted: f(sum.pH), actual: f(act.H) },
    draw: { predicted: f(sum.pD), actual: f(act.D) },
    awayWin: { predicted: f(sum.pA), actual: f(act.A) },
    over25: { predicted: f(sum.pO25), actual: f(act.o25) },
    btts: { predicted: f(sum.pBtts), actual: f(act.btts) },
    cornersOver95: { predicted: f(sum.pC95), actual: f(act.c95) },
    cardsOver35: { predicted: f(sum.pK35), actual: f(act.k35) },
    expCornersMean: (sum.expC / n).toFixed(2), actualCornersMean: (act.cTot / act.cN).toFixed(2),
    expCardsMean: (sum.expK / n).toFixed(2), actualCardsMean: (act.kTot / act.kN).toFixed(2),
  }, null, 1));
  await computeRatings(pg, { trainStart: TRAIN_START, trainEnd: FULL_END, leagueIds: LEAGUE_IDS, cutoffDate: FULL_END });
  await pg.end();
  console.log('diag done, live ratings restored');
}

main().catch((e) => { console.error('ERR', e.message); process.exit(1); });
