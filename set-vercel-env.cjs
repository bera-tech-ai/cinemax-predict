// Set DATABASE_URL + CX_API_KEY on the cinemax-predict Vercel project.
// Values are fetched in-memory and never printed (scrubbed from output).
require('/home/hatch/workspace/cloud-bera-merged-test/setenv.js');
const { Client } = require('/home/hatch/workspace/cinemax-api/node_modules/pg');
const { execFile } = require('child_process');

function setEnv(key, value) {
  return new Promise((resolve, reject) => {
    const args = JSON.stringify({
      idOrName: 'cinemax-predict',
      upsert: 'true',
      requestBody: { key, value, type: 'sensitive', target: ['production', 'preview'] },
    });
    execFile('vercel', ['call-tool', '--name', 'create_project_env', '--arguments-json', args],
      { maxBuffer: 1024 * 1024 }, (err, stdout) => {
        if (err) return reject(err);
        const out = String(stdout).split(value).join('[REDACTED]');
        if (/isError|error/i.test(out) && !/"created"/.test(out)) {
          return reject(new Error('create_project_env failed for ' + key + ': ' + out.slice(0, 400)));
        }
        console.log(key, 'set:', out.slice(0, 300).replace(/\s+/g, ' '));
        resolve();
      });
  });
}

(async () => {
  const databaseUrl = process.env.DATABASE_URL;
  if (!databaseUrl) throw new Error('DATABASE_URL not loaded');
  const pg = new Client({ connectionString: databaseUrl });
  await pg.connect();
  const r = await pg.query(
    `SELECT k.api_key FROM cinemax_api.api_keys k
       JOIN cinemax_api.users u ON u.id = k.user_id
      WHERE u.is_admin = true AND k.status = 'active'
      ORDER BY k.created_at DESC LIMIT 1`
  );
  await pg.end();
  if (!r.rows.length) throw new Error('no admin key found');
  await setEnv('DATABASE_URL', databaseUrl);
  await setEnv('CX_API_KEY', r.rows[0].api_key);
  console.log('both env vars set');
})().catch((e) => { console.error('ERR', e.message); process.exit(1); });
