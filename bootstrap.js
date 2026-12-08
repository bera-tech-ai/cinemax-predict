"use strict";
// Bootstrap check: test the admin key and resolve the six target leagues.
const { apiGet } = require('./lib/api');

const TARGETS = [
  'premier league',
  'la liga',
  'serie a',
  'bundesliga',
  'ligue 1',
  'champions league',
];

(async () => {
  const leagues = await apiGet('/sports/leagues');
  console.log('key OK — leagues returned:', Array.isArray(leagues) ? leagues.length : typeof leagues);
  const list = Array.isArray(leagues) ? leagues : leagues.leagues || [];
  for (const l of list) {
    const name = l.leagueName || l.name || '';
    const id = l.leagueId || l.id || '';
    console.log(`- ${name} | id=${id}`);
  }
  console.log('--- target resolution:');
  for (const t of TARGETS) {
    const hit = list.find((l) => String(l.leagueName || l.name || '').toLowerCase().includes(t));
    console.log(t, '=>', hit ? `${hit.leagueName || hit.name} (${hit.leagueId || hit.id})` : 'NOT FOUND');
  }
})().catch((e) => { console.error('ERR', e.message); process.exit(1); });
