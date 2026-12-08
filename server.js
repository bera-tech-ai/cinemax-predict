"use strict";
// Cinemax Predict — v1 website server (zero framework, pg only).
// - Serves the static site from webroot/.
// - GET /api/fixtures          upcoming matches (today + next 2 days,
//                              Africa/Nairobi dates) in the 6 modelled
//                              leagues, each with the headline prediction.
// - GET /api/match?id=&date=   full prediction card for one match.
// Predictions come from model.js predict() with the live variant stored
// in predictions.model_params (the fix-round `corrected` model). The
// maths is not changed here; this file only wraps it for the site.
// Secrets: DATABASE_URL and CX_API_KEY come from the environment (set
// as sensitive Vercel env vars). Locally, DATABASE_URL falls back to
// the workspace setenv.js and CX_API_KEY is fetched from Neon if unset.
// Neither value is ever sent to the browser or printed.
const http = require("http");
const fs = require("fs");
const path = require("path");
const { predict } = require("./model");

if (!process.env.DATABASE_URL) {
  const local = "/home/hatch/workspace/cloud-bera-merged-test/setenv.js";
  if (fs.existsSync(local)) require(local);
}
const { Pool } = require("pg");

const PORT = process.env.PORT || 3000;
const API_BASE = (process.env.API_BASE || "https://moviebox-pi-six.vercel.app").replace(/\/$/, "") + "/api/v1";
const ROOT = path.join(__dirname, "webroot");
const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".png": "image/png", ".jpg": "image/jpeg", ".svg": "image/svg+xml", ".ico": "image/x-icon", ".json": "application/json" };
const LEAGUE_ORDER = ["Premier League", "LaLiga", "Serie A", "Bundesliga", "Ligue 1", "Champions League"];
const LEAGUE_DISPLAY = { LaLiga: "La Liga" };
const TZ = "Africa/Nairobi";

let pool = null;
function db() {
  if (!pool) {
    if (!process.env.DATABASE_URL) throw new Error("DATABASE_URL is not configured");
    pool = new Pool({ connectionString: process.env.DATABASE_URL, max: 2, idleTimeoutMillis: 30000 });
  }
  return pool;
}

// --- small in-memory caches (serverless-friendly, best-effort) ---
const cache = new Map();
async function cached(key, ttlMs, fn) {
  const hit = cache.get(key);
  if (hit && hit.exp > Date.now()) return hit.val;
  const val = await fn();
  cache.set(key, { val, exp: Date.now() + ttlMs });
  return val;
}

// --- Cinemax API (fixtures / standings / h2h / events) ---
let cxKey = process.env.CX_API_KEY || null;
async function getCxKey() {
  if (cxKey) return cxKey;
  const r = await db().query(
    `SELECT k.api_key FROM cinemax_api.api_keys k
       JOIN cinemax_api.users u ON u.id = k.user_id
      WHERE u.is_admin = true AND k.status = 'active'
      ORDER BY k.created_at DESC LIMIT 1`
  );
  if (!r.rows.length) throw new Error("no Cinemax API key available");
  cxKey = r.rows[0].api_key;
  return cxKey;
}
async function apiGet(p) {
  const key = await getCxKey();
  let lastErr = null;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const res = await fetch(API_BASE + p, { headers: { "X-API-Key": key, Accept: "application/json" } });
      const text = await res.text();
      let json = null;
      try { json = JSON.parse(text); } catch { /* non-JSON */ }
      if (res.ok && json && json.success) return json.data;
      lastErr = new Error(`GET ${p} -> HTTP ${res.status}`);
    } catch (e) { lastErr = e; }
    await new Promise((r) => setTimeout(r, 800 * (attempt + 1)));
  }
  throw lastErr || new Error("API did not answer");
}

// --- team-name matching ---
// Same normalisation the collector used, so site lookups line up with
// stored ratings. real/atletico/athletic/club are NOT stripped —
// stripping them merged Real Madrid with Atletico Madrid (both "madrid")
// and reduced Athletic Club to "" (fixed 2026-12-08; ratings recomputed).
// Exact-name matches win; ambiguous normalised matches are refused so
// we never show another team's numbers. Keep identical to lib/api.js.
function normalizeTeam(name) {
  return String(name || "")
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/\b(fc|cf|sc|ac|as|ssc|us|ud|rc)\b/g, "")
    .replace(/[^a-z0-9]/g, "")
    .trim();
}
const AMBIGUOUS_NORMS = new Set(["madrid", "paris", "manchester", ""]);
function tokens(name) {
  return String(name || "").toLowerCase().replace(/[^a-z0-9 ]/g, " ").split(/\s+/).filter(Boolean);
}
function sameTeam(a, b) {
  if (!a || !b) return false;
  if (String(a).toLowerCase() === String(b).toLowerCase()) return true;
  const na = normalizeTeam(a), nb = normalizeTeam(b);
  if (na && na === nb && !AMBIGUOUS_NORMS.has(na)) return true;
  const ta = tokens(a), tb = tokens(b);
  const subset = (x, y) => x.length > 0 && x.every((t) => y.includes(t));
  if ((subset(ta, tb) || subset(tb, ta)) && !AMBIGUOUS_NORMS.has(na) && !AMBIGUOUS_NORMS.has(nb)) return true;
  return false;
}

// --- model data (ratings + league averages + live variant) ---
async function loadModelData() {
  return cached("model-data", 10 * 60 * 1000, async () => {
    const [leagues, ratings, params] = await Promise.all([
      db().query("SELECT * FROM predictions.league_averages"),
      db().query("SELECT * FROM predictions.team_ratings"),
      db().query("SELECT value FROM predictions.model_params WHERE key = 'live'"),
    ]);
    const leagueById = new Map(leagues.rows.map((r) => [String(r.league_id), r]));
    const byExact = new Map(); // leagueId|lower name -> row
    const byNorm = new Map();  // leagueId|norm -> row (only when unique)
    const normCount = new Map();
    for (const r of ratings.rows) {
      byExact.set(`${r.league_id}|${r.team_name.toLowerCase()}`, r);
      const k = `${r.league_id}|${r.team_norm}`;
      normCount.set(k, (normCount.get(k) || 0) + 1);
      byNorm.set(k, r);
    }
    for (const [k, n] of normCount) if (n > 1) byNorm.delete(k);
    const live = (params.rows[0] && params.rows[0].value) || {};
    const variant = ["baseline", "corrected", "v2", "v2b"].includes(live.variant) ? live.variant : "corrected";
    return { leagueById, byExact, byNorm, variant };
  });
}
function ratingFor(md, leagueId, teamName) {
  const exact = md.byExact.get(`${leagueId}|${String(teamName).toLowerCase()}`);
  if (exact) return exact;
  const norm = normalizeTeam(teamName);
  if (!norm || AMBIGUOUS_NORMS.has(norm)) return null; // never borrow a rival's rating
  return md.byNorm.get(`${leagueId}|${norm}`) || null;
}

function predictMatch(md, leagueRow, homeName, awayName) {
  const hr = ratingFor(md, String(leagueRow.league_id), homeName);
  const ar = ratingFor(md, String(leagueRow.league_id), awayName);
  const p = predict(hr, ar, leagueRow, { variant: md.variant });
  const sides = [
    { side: "home", name: homeName, prob: p.homeWin },
    { side: "draw", name: "Draw", prob: p.draw },
    { side: "away", name: awayName, prob: p.awayWin },
  ].sort((x, y) => y.prob - x.prob);
  return {
    ...p,
    favourite: sides[0],
    homeRatingMatches: hr ? hr.matches_played : 0,
    awayRatingMatches: ar ? ar.matches_played : 0,
    homeRatingFound: !!hr,
    awayRatingFound: !!ar,
  };
}

// --- dates (Africa/Nairobi) ---
function nairobiToday() {
  return new Intl.DateTimeFormat("en-CA", { timeZone: TZ, year: "numeric", month: "2-digit", day: "2-digit" }).format(new Date());
}
function addDays(iso, n) {
  const d = new Date(iso + "T12:00:00Z");
  d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
}

// --- fixtures ---
async function fixturesForDate(md, date) {
  return cached("fixtures:" + date, 5 * 60 * 1000, async () => {
    const groups = await apiGet("/sports/matches?date=" + encodeURIComponent(date));
    const out = [];
    for (const g of Array.isArray(groups) ? groups : []) {
      const leagueRow = md.leagueById.get(String(g.leagueId));
      if (!leagueRow) continue; // only the 6 modelled leagues
      const matches = (g.matches || [])
        .filter((m) => m.status === "MatchNotStart" && m.team1 && m.team2)
        .sort((a, b) => a.startTime - b.startTime)
        .map((m) => {
          const pred = predictMatch(md, leagueRow, m.team1.name, m.team2.name);
          return {
            id: String(m.id), date, leagueId: String(g.leagueId),
            league: LEAGUE_DISPLAY[leagueRow.league_name] || leagueRow.league_name,
            round: m.round || "", startTime: m.startTime, status: m.status,
            home: { name: m.team1.name, abbr: m.team1.abbreviation || "", avatar: m.team1.avatar || "" },
            away: { name: m.team2.name, abbr: m.team2.abbreviation || "", avatar: m.team2.avatar || "" },
            prediction: {
              homeWin: pred.homeWin, draw: pred.draw, awayWin: pred.awayWin,
              favourite: pred.favourite,
              expCorners: pred.expCorners, over95Corners: pred.over95Corners,
              expCards: pred.expCards, over35Cards: pred.over35Cards,
            },
          };
        });
      if (matches.length) {
        out.push({
          leagueId: String(g.leagueId),
          league: LEAGUE_DISPLAY[leagueRow.league_name] || leagueRow.league_name,
          leagueKey: leagueRow.league_name, matches,
        });
      }
    }
    out.sort((a, b) => LEAGUE_ORDER.indexOf(a.leagueKey) - LEAGUE_ORDER.indexOf(b.leagueKey));
    return out;
  });
}

async function handleFixtures(res) {
  const md = await loadModelData();
  const today = nairobiToday();
  const dates = [today, addDays(today, 1), addDays(today, 2)];
  const days = await Promise.all(dates.map(async (date) => ({ date, leagues: await fixturesForDate(md, date) })));
  sendJson(res, 200, { ok: true, generatedAt: new Date().toISOString(), timezone: TZ, variant: md.variant, days });
}

// --- match card pieces ---
function formFromScopes(scopes, scopeName, teamName) {
  const seen = new Set();
  const list = [];
  for (const s of Array.isArray(scopes) ? scopes : []) {
    if (s.scope !== scopeName) continue;
    for (const m of s.matches || []) {
      const k = `${m.startTime}|${m.homeName}|${m.awayName}`;
      if (seen.has(k)) continue;
      seen.add(k);
      list.push(m);
    }
  }
  list.sort((a, b) => b.startTime - a.startTime);
  return list.slice(0, 5).map((m) => {
    const hs = parseInt(m.homeScore, 10), as = parseInt(m.awayScore, 10);
    const isHome = sameTeam(m.homeName, teamName);
    const gf = isHome ? hs : as, ga = isHome ? as : hs;
    return {
      startTime: m.startTime, homeName: m.homeName, awayName: m.awayName,
      homeScore: hs, awayScore: as,
      result: gf > ga ? "W" : gf < ga ? "L" : "D",
    };
  });
}
function meetingsFromScopes(scopes, homeName, awayName) {
  const seen = new Set();
  const list = [];
  for (const s of Array.isArray(scopes) ? scopes : []) {
    for (const m of s.matches || []) {
      const pair = (sameTeam(m.homeName, homeName) && sameTeam(m.awayName, awayName)) ||
                   (sameTeam(m.homeName, awayName) && sameTeam(m.awayName, homeName));
      if (!pair) continue;
      const k = `${m.startTime}|${m.homeName}|${m.awayName}`;
      if (seen.has(k)) continue;
      seen.add(k);
      list.push(m);
    }
  }
  list.sort((a, b) => b.startTime - a.startTime);
  return list.slice(0, 5).map((m) => ({
    startTime: m.startTime, homeName: m.homeName, awayName: m.awayName,
    homeScore: parseInt(m.homeScore, 10), awayScore: parseInt(m.awayScore, 10),
  }));
}
async function standingFor(leagueId, teamName) {
  const groups = await cached("standings:" + leagueId, 10 * 60 * 1000,
    () => apiGet("/sports/standings?leagueId=" + encodeURIComponent(leagueId)));
  for (const g of Array.isArray(groups) ? groups : []) {
    for (const row of g.rows || []) {
      if (sameTeam(row.teamName, teamName)) {
        return {
          rank: row.rank, points: row.points, played: row.played,
          won: row.won, drawn: row.drawn, lost: row.lost,
          goalsFor: row.goalsFor, goalsAgainst: row.goalsAgainst,
          goalDifference: row.goalDifference,
        };
      }
    }
  }
  return null;
}
async function suspensionsFor(teamName) {
  // Players sent off in the team's last finished match we hold.
  try {
    const norm = normalizeTeam(teamName);
    const r = await db().query(
      `SELECT match_id, date::text AS date, league_name, home_team, away_team
         FROM predictions.matches
        WHERE status = 'MatchEnded'
          AND (lower(home_team) = lower($1) OR lower(away_team) = lower($1)
               OR ($2 <> '' AND $2 <> 'madrid' AND (home_team_norm = $2 OR away_team_norm = $2)))
        ORDER BY date DESC LIMIT 1`,
      [teamName, norm]
    );
    if (!r.rows.length) return { players: [], lastMatch: null };
    const last = r.rows[0];
    const wasHome = sameTeam(last.home_team, teamName);
    const events = await cached("events:" + last.match_id, 30 * 60 * 1000,
      () => apiGet("/sports/match/events?matchId=" + encodeURIComponent(last.match_id)));
    const seen = new Set();
    const players = [];
    for (const e of Array.isArray(events) ? events : []) {
      if (!/RED_CARD/.test(e.type || "")) continue; // straight red + second yellow
      const k = `${e.type}|${e.minute}|${e.playerName}`;
      if (seen.has(k)) continue; // provider duplicates events
      seen.add(k);
      const sideIsHome = e.side === "TEAM_SIDE_HOME";
      if (sideIsHome !== wasHome || !e.playerName) continue;
      players.push({ player: e.playerName, minute: e.minute });
    }
    return {
      players,
      lastMatch: { date: last.date, league: last.league_name, homeTeam: last.home_team, awayTeam: last.away_team },
    };
  } catch {
    return { players: [], lastMatch: null };
  }
}

function explain(fixture, pred, form) {
  const pct = (p) => Math.round(p * 100) + "%";
  const fav = pred.favourite;
  const formLine = (list) => {
    if (!list.length) return null;
    const w = list.filter((m) => m.result === "W").length;
    const d = list.filter((m) => m.result === "D").length;
    const l = list.filter((m) => m.result === "L").length;
    return `they come in ${w}W-${d}D-${l}L from their last ${list.length}`;
  };
  const parts = [];
  if (fav.side === "draw") {
    parts.push(`The model makes this one tight — the draw is the single most likely result at ${pct(fav.prob)}, ahead of ${fixture.home.name} (${pct(pred.homeWin)}) and ${fixture.away.name} (${pct(pred.awayWin)}).`);
  } else {
    const favForm = fav.side === "home" ? formLine(form.home) : formLine(form.away);
    parts.push(`${fav.name} are favourites at ${pct(fav.prob)}${favForm ? " — " + favForm : ""}.`);
  }
  parts.push(`Expected goals: ${fixture.home.name} ${pred.xGHome.toFixed(2)}, ${fixture.away.name} ${pred.xGAway.toFixed(2)}. The model expects about ${pred.expCorners.toFixed(1)} corners and ${pred.expCards.toFixed(1)} cards.`);
  parts.push("These are probabilities from past results, not promises — favourites lose every week.");
  return parts.join(" ");
}

async function handleMatch(res, q) {
  const id = q.get("id");
  if (!id) return sendJson(res, 400, { ok: false, message: "Match id is required." });
  const md = await loadModelData();
  const today = nairobiToday();
  const searchDates = q.get("date")
    ? [q.get("date")]
    : [today, addDays(today, 1), addDays(today, 2)];
  let fixture = null;
  for (const date of searchDates) {
    const leagues = await fixturesForDate(md, date);
    for (const g of leagues) {
      const found = g.matches.find((m) => m.id === String(id));
      if (found) { fixture = found; break; }
    }
    if (fixture) break;
  }
  if (!fixture) return sendJson(res, 404, { ok: false, message: "That match is not in the next few days of our six leagues." });

  const leagueRow = md.leagueById.get(fixture.leagueId);
  const pred = predictMatch(md, leagueRow, fixture.home.name, fixture.away.name);

  const [scopes, homeStanding, awayStanding, homeSusp, awaySusp] = await Promise.all([
    cached("h2h:" + fixture.id, 10 * 60 * 1000,
      () => apiGet("/sports/match/h2h?matchId=" + encodeURIComponent(fixture.id))).catch(() => []),
    standingFor(fixture.leagueId, fixture.home.name).catch(() => null),
    standingFor(fixture.leagueId, fixture.away.name).catch(() => null),
    suspensionsFor(fixture.home.name),
    suspensionsFor(fixture.away.name),
  ]);
  const form = {
    home: formFromScopes(scopes, "H2H_SCOPE_HOME_TEAM_RECENT", fixture.home.name),
    away: formFromScopes(scopes, "H2H_SCOPE_AWAY_TEAM_RECENT", fixture.away.name),
  };
  sendJson(res, 200, {
    ok: true,
    fixture,
    prediction: pred,
    explanation: explain(fixture, pred, form),
    form,
    standings: { home: homeStanding, away: awayStanding },
    meetings: meetingsFromScopes(scopes, fixture.home.name, fixture.away.name),
    suspensions: { home: homeSusp, away: awaySusp },
  });
}

// --- http plumbing ---
function sendJson(res, status, obj) {
  res.writeHead(status, { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" });
  res.end(JSON.stringify(obj));
}
function handler(req, res) {
  const raw = req.url || "/";
  let p = decodeURIComponent(raw.split("?")[0]);
  const prefix = p.match(/^\/web\/[^/]+(\/.*)?$/); // BeraHost serves under /web/<slug>
  if (prefix) p = prefix[1] || "/";
  const q = new URL(raw, "http://x").searchParams;
  const guard = (fn) => fn().catch((e) => {
    console.error("predict api error:", e.message);
    if (!res.headersSent) sendJson(res, 502, { ok: false, message: "Predictions are unavailable right now. Please try again." });
  });
  if (p === "/api/fixtures" && req.method === "GET") return void guard(() => handleFixtures(res));
  if (p === "/api/match" && req.method === "GET") return void guard(() => handleMatch(res, q));
  if (p === "/api/health") return sendJson(res, 200, { ok: true, service: "cinemax-predict" });
  if (p.startsWith("/api/")) return sendJson(res, 404, { ok: false, message: "Not found." });
  const filePath = p === "/" ? "/index.html" : p;
  const file = path.join(ROOT, filePath);
  if (!file.startsWith(ROOT) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
    res.writeHead(404, { "Content-Type": "text/plain" });
    return res.end("Not found");
  }
  res.writeHead(200, { "Content-Type": TYPES[path.extname(file)] || "application/octet-stream", "Cache-Control": "no-store" });
  fs.createReadStream(file).pipe(res);
}

// Vercel imports this file as a serverless handler (api/index.js); run
// directly it listens for local testing.
module.exports = handler;
if (require.main === module) {
  http.createServer(handler).listen(PORT, "0.0.0.0", () => console.log("cinemax-predict listening on", PORT));
}
