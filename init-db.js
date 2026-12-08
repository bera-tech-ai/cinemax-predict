"use strict";
// Creates the isolated `predictions` schema and its tables in Neon.
require('/home/hatch/workspace/cloud-bera-merged-test/setenv.js');
const { Client } = require('/home/hatch/workspace/cinemax-api/node_modules/pg');

(async () => {
  const pg = new Client({ connectionString: process.env.DATABASE_URL });
  await pg.connect();
  await pg.query(`CREATE SCHEMA IF NOT EXISTS predictions`);
  // Additive-only migration for the Phase 1 fix round (home advantage +
  // Dixon-Coles rho fitted per league). Safe to re-run.
  await pg.query(`ALTER TABLE predictions.league_averages
    ADD COLUMN IF NOT EXISTS home_advantage NUMERIC,
    ADD COLUMN IF NOT EXISTS dc_rho NUMERIC`);
  await pg.query(`
    CREATE TABLE IF NOT EXISTS predictions.matches (
      match_id TEXT PRIMARY KEY,
      date DATE NOT NULL,
      league_id TEXT NOT NULL,
      league_name TEXT NOT NULL,
      home_team TEXT NOT NULL,
      away_team TEXT NOT NULL,
      home_team_norm TEXT NOT NULL,
      away_team_norm TEXT NOT NULL,
      home_score INT,
      away_score INT,
      status TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_matches_league_date ON predictions.matches (league_id, date);
    CREATE INDEX IF NOT EXISTS idx_matches_home_norm ON predictions.matches (home_team_norm);
    CREATE INDEX IF NOT EXISTS idx_matches_away_norm ON predictions.matches (away_team_norm);

    CREATE TABLE IF NOT EXISTS predictions.match_stats (
      match_id TEXT NOT NULL REFERENCES predictions.matches(match_id) ON DELETE CASCADE,
      stat_code TEXT NOT NULL,
      home_value NUMERIC,
      away_value NUMERIC,
      PRIMARY KEY (match_id, stat_code)
    );

    CREATE TABLE IF NOT EXISTS predictions.team_ratings (
      team_norm TEXT NOT NULL,
      team_name TEXT NOT NULL,
      league_id TEXT NOT NULL,
      league_name TEXT NOT NULL,
      attack_home NUMERIC NOT NULL,
      attack_away NUMERIC NOT NULL,
      defence_home NUMERIC NOT NULL,
      defence_away NUMERIC NOT NULL,
      corners_for NUMERIC NOT NULL,
      corners_against NUMERIC NOT NULL,
      cards_for NUMERIC NOT NULL,
      cards_against NUMERIC NOT NULL,
      penalty_rate NUMERIC NOT NULL,
      red_rate NUMERIC NOT NULL,
      matches_played INT NOT NULL,
      updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
      PRIMARY KEY (team_norm, league_id)
    );

    CREATE TABLE IF NOT EXISTS predictions.league_averages (
      league_id TEXT PRIMARY KEY,
      league_name TEXT NOT NULL,
      avg_goals_home NUMERIC NOT NULL,
      avg_goals_away NUMERIC NOT NULL,
      avg_corners NUMERIC NOT NULL,
      avg_cards NUMERIC NOT NULL,
      avg_pens NUMERIC,
      avg_reds NUMERIC,
      penalty_share NUMERIC,
      home_advantage NUMERIC,
      dc_rho NUMERIC,
      matches_count INT NOT NULL,
      updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    );
  `);
  await pg.end();
  console.log('predictions schema ready');
})().catch((e) => { console.error('ERR', e.message); process.exit(1); });
