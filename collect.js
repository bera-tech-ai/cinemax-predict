"use strict";
// Cinemax Predict — Phase 1 collector.
// Pulls finished matches day by day from the Cinemax API (Vercel copy),
// stores them + per-match stats in Neon `predictions`, then refreshes
// league averages + team ratings over the FULL stored window.
// Re-runnable: matches/stats are upserted by id, ratings are recomputed.
//
// Usage:
//   node collect.js [startDate] [endDate]
//     defaults: start 2026-08-25, end 2026-12-07 (full backfill window)
//   node collect.js --incremental
//     collects only days not yet stored (from the last stored date to
//     today), then refreshes ratings over the FULL stored window.
//     Safe to run daily: the second run fetches almost nothing.
//   node collect.js --since YYYY-MM-DD
//     same as --incremental but from the given date instead of the last
//     stored date.
// Ratings are ALWAYS recomputed over the full stored window (min..max
// date in predictions.matches), never over just the collected window —
// otherwise a small daily run would overwrite the ratings with 2 days
// of data.
// Env: DATABASE_URL via setenv.js (loaded by lib/api).
require('/home/hatch/workspace/cloud-bera-merged-test/setenv.js');
const { Client } = require('/home/hatch/workspace/cinemax-api/node_modules/pg');
const { apiGet, sleep, normalizeTeam } = require('./lib/api');
const { computeRatings } = require('./ratings');

const LEAGUES = {
  '4663840386660596064': 'Premier League',
  '8879209637879380320': 'LaLiga',
  '4807955574736451936': 'Serie A',
  '2628213355089131872': 'Bundesliga',
  '2249910986390010208': 'Ligue 1',
  '1391412307422509408': 'Champions League',
};
const LEAGUE_IDS = Object.keys(LEAGUES);

const STAT_CODES = new Set([
  'STAT_TYPE_GOALS', 'STAT_TYPE_PENALTY', 'STAT_TYPE_ASSISTS',
  'STAT_TYPE_SHOTS', 'STAT_TYPE_SHOTS_ON_TARGET', 'STAT_TYPE_SHOTS_OFF_TARGET',
  'STAT_TYPE_CORNER_KICKS', 'STAT_TYPE_FOULS', 'STAT_TYPE_OFFSIDES',
  'STAT_TYPE_YELLOW_CARDS', 'STAT_TYPE_RED_CARDS', 'STAT_TYPE_POSSESSION',
  'STAT_TYPE_FREE_KICKS', 'STAT_TYPE_SAVES', 'STAT_TYPE_PASSES',
  'STAT_TYPE_TACKLES', 'STAT_TYPE_SUBSTITUTIONS',
]);

function* dateRange(start, end) {
  const d = new Date(start + 'T00:00:00Z');
  const e = new Date(end + 'T00:00:00Z');
  while (d <= e) {
    yield d.toISOString().slice(0, 10);
    d.setUTCDate(d.getUTCDate() + 1);
  }
}

// The /sports/matches response is a league-grouped object; collect every
// object that looks like a match (id + status + team1/team2).
function collectMatches(data, out) {
  if (Array.isArray(data)) { for (const v of data) collectMatches(v, out); return; }
  if (data && typeof data === 'object') {
    if (data.id && data.status && data.team1 && data.team2) { out.push(data); return; }
    for (const v of Object.values(data)) collectMatches(v, out);
  }
}

async function main() {
  const argv = process.argv.slice(2);
  const incremental = argv.includes('--incremental');
  const sinceIdx = argv.indexOf('--since');
  const sinceArg = sinceIdx >= 0 ? argv[sinceIdx + 1] : null;
  const positional = argv.filter((a) => !a.startsWith('--') && a !== sinceArg);
  let start = positional[0] || '2026-08-25';
  let end = positional[1] || '2026-12-07';
  const pg = new Client({ connectionString: process.env.DATABASE_URL });
  await pg.connect();
  const stats = { days: 0, matchesSeen: 0, finished: 0, statsOk: 0, statsEmpty: 0, statsErr: 0, statsSkipped: 0 };

  if (incremental || sinceArg) {
    const w = await pg.query('SELECT min(date)::text mn, max(date)::text mx FROM predictions.matches');
    const today = new Date().toISOString().slice(0, 10);
    if (incremental) {
      if (w.rows[0].mx) start = w.rows[0].mx; // re-collect the last stored day too (late finishers)
      else console.log('no stored matches — falling back to the full backfill window');
    } else {
      start = sinceArg;
    }
    end = today;
    console.log(`incremental: collecting ${start}..${end} (stored window ${w.rows[0].mn || 'none'}..${w.rows[0].mx || 'none'})`);
  }

  // Matches that already have a full set of stats stored: skip the
  // per-match stats API call for them (the upsert below would write
  // identical values). This is what makes a second incremental run
  // cheap — only genuinely new matches hit the stats endpoint.
  const haveStats = new Set(
    (await pg.query('SELECT DISTINCT match_id FROM predictions.match_stats')).rows.map((r) => r.match_id)
  );

  for (const day of dateRange(start, end)) {
    stats.days += 1;
    let data;
    try {
      data = await apiGet(`/sports/matches?date=${day}`);
    } catch (e) {
      console.log(`${day}: matches fetch FAILED: ${e.message.slice(0, 120)}`);
      continue;
    }
    const found = [];
    collectMatches(data, found);
    const wanted = found.filter((m) => LEAGUES[m.leagueId] && m.status === 'MatchEnded');
    stats.matchesSeen += found.length;
    stats.finished += wanted.length;

    for (const m of wanted) {
      const homeScore = m.team1.score === '' || m.team1.score == null ? null : parseInt(m.team1.score, 10);
      const awayScore = m.team2.score === '' || m.team2.score == null ? null : parseInt(m.team2.score, 10);
      await pg.query(
        `INSERT INTO predictions.matches
           (match_id, date, league_id, league_name, home_team, away_team,
            home_team_norm, away_team_norm, home_score, away_score, status)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
         ON CONFLICT (match_id) DO UPDATE SET home_score=EXCLUDED.home_score,
           away_score=EXCLUDED.away_score, status=EXCLUDED.status`,
        [String(m.id), day, String(m.leagueId), LEAGUES[m.leagueId],
         m.team1.name, m.team2.name,
         normalizeTeam(m.team1.name), normalizeTeam(m.team2.name),
         Number.isFinite(homeScore) ? homeScore : null,
         Number.isFinite(awayScore) ? awayScore : null, m.status]
      );
      // Per-match stats (polite: short pause between calls). Skipped
      // when the match already has stats stored (see haveStats above).
      if (haveStats.has(String(m.id))) { stats.statsSkipped += 1; continue; }
      await sleep(120);
      try {
        const periods = await apiGet(`/sports/match/stats?matchId=${m.id}`);
        const full = Array.isArray(periods)
          ? periods.find((p) => p.period === 'MATCH_PERIOD_FULL_TIME') || periods[0]
          : null;
        const items = (full && Array.isArray(full.items) ? full.items : [])
          .filter((it) => STAT_CODES.has(it.code));
        let inserted = 0;
        for (const it of items) {
          const hv = parseFloat(it.home);
          const av = parseFloat(it.away);
          if (!Number.isFinite(hv) && !Number.isFinite(av)) continue;
          await pg.query(
            `INSERT INTO predictions.match_stats (match_id, stat_code, home_value, away_value)
             VALUES ($1,$2,$3,$4)
             ON CONFLICT (match_id, stat_code) DO UPDATE SET
               home_value=EXCLUDED.home_value, away_value=EXCLUDED.away_value`,
            [String(m.id), it.code, Number.isFinite(hv) ? hv : null, Number.isFinite(av) ? av : null]
          );
          inserted += 1;
        }
        if (inserted > 0) stats.statsOk += 1; else stats.statsEmpty += 1;
      } catch (e) {
        stats.statsErr += 1;
        if (stats.statsErr <= 5) console.log(`  stats failed for ${m.id}: ${e.message.slice(0, 100)}`);
      }
    }
    if (stats.days % 10 === 0 || day === end) {
      console.log(`${day}: days=${stats.days} finished=${stats.finished} statsOk=${stats.statsOk} empty=${stats.statsEmpty} err=${stats.statsErr}`);
    }
  }

  console.log('collection done:', JSON.stringify(stats));
  // Ratings are ALWAYS recomputed over the full stored window, never
  // over just the collected window (see header comment).
  const w = await pg.query('SELECT min(date)::text mn, max(date)::text mx, count(*) n FROM predictions.matches');
  if (Number(w.rows[0].n) === 0) { console.log('no matches stored — nothing to rate'); await pg.end(); return; }
  const res = await computeRatings(pg, { trainStart: w.rows[0].mn, trainEnd: w.rows[0].mx, leagueIds: LEAGUE_IDS, cutoffDate: w.rows[0].mx });
  console.log(`ratings refreshed over full stored window ${w.rows[0].mn}..${w.rows[0].mx}:`, JSON.stringify({ teamsRated: res.teamsRated, matchesUsed: res.matchesUsed }));
  for (const [id, L] of Object.entries(res.leagueAvgs)) {
    console.log(`  ${L.leagueName}: avgGH=${L.avgGh.toFixed(2)} avgGA=${L.avgGa.toFixed(2)} corners=${L.avgCorners.toFixed(1)} cards=${L.avgCards.toFixed(1)} penShare=${L.penShare === null ? 'n/a' : L.penShare.toFixed(3)} n=${L.count}`);
  }
  await pg.end();
}

main().catch((e) => { console.error('ERR', e.message); process.exit(1); });
