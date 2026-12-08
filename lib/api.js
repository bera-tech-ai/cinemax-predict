"use strict";
// Shared helpers for Cinemax Predict Phase 1.
// Loads DATABASE_URL via setenv.js, fetches the Cinemax API admin key from
// Neon, and wraps the Cinemax API (Vercel copy). The key is never printed.
require('/home/hatch/workspace/cloud-bera-merged-test/setenv.js');
const { Client } = require('/home/hatch/workspace/cinemax-api/node_modules/pg');

const API_BASE = 'https://moviebox-pi-six.vercel.app/api/v1';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let adminKey = null;
async function getAdminKey() {
  if (adminKey) return adminKey;
  const pg = new Client({ connectionString: process.env.DATABASE_URL });
  await pg.connect();
  try {
    const r = await pg.query(
      `SELECT k.api_key FROM cinemax_api.api_keys k JOIN cinemax_api.users u ON u.id = k.user_id WHERE u.is_admin = true AND k.status = 'active' ORDER BY k.created_at DESC LIMIT 1`
    );
    if (!r.rows.length) throw new Error('no admin key found in Neon');
    adminKey = r.rows[0].api_key;
    return adminKey;
  } finally {
    await pg.end();
  }
}

// GET a Cinemax API path; returns the unwrapped `data` field.
// Throws on non-OK envelope so callers can see the real error.
async function apiGet(path, { retries = 2 } = {}) {
  const key = await getAdminKey();
  let lastErr = null;
  for (let attempt = 0; attempt <= retries; attempt++) {
    const res = await fetch(API_BASE + path, { headers: { 'X-API-Key': key } });
    const text = await res.text();
    let json = null;
    try { json = JSON.parse(text); } catch { /* non-JSON */ }
    if (res.ok && json && json.success) return json.data;
    lastErr = new Error(`GET ${path} -> HTTP ${res.status}: ${text.slice(0, 200)}`);
    await sleep(1500 * (attempt + 1));
  }
  throw lastErr;
}

// Normalise a team name so the same team matches across endpoints/days.
// Lowercase, fold accents, drop common club prefixes/suffixes and
// non-alphanumerics. NOTE: real/atletico/athletic/club are NOT stripped —
// stripping them merged Real Madrid with Atletico Madrid (both "madrid")
// and reduced Athletic Club to "". Keep this identical to server.js.
function normalizeTeam(name) {
  return String(name || '')
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/\b(fc|cf|sc|ac|as|ssc|us|ud|rc)\b/g, '')
    .replace(/[^a-z0-9]/g, '')
    .trim();
}

module.exports = { API_BASE, sleep, getAdminKey, apiGet, normalizeTeam };
