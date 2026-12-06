// Boundary test of the real TypeScript handler with a deterministic clock.
// No DB, network or biometric model is used; run in an isolated Node process.
// Node 24+: node --experimental-vm-modules streamlit_app/evaluation/test_scan_timing.mjs
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { stripTypeScriptTypes } from 'node:module';
import vm from 'node:vm';

const filename = new URL('../../backend/src/routes/staff_scan.routes.ts', import.meta.url);
const source = stripTypeScriptTypes(await readFile(filename, 'utf8'));

async function scenario(verdict, hasEmbeddings = true, live = true) {
  let clock = 0;
  const context = vm.createContext({ Buffer, Response, performance: { now: () => clock } });
  class Elysia {
    post(_path, handler) { this.handler = handler; return this; }
  }
  const candidate = { id: 'E1', patientId: 'P1', patient: { id: 'P1', fullName: 'Test', status: 'active' }, embeddingVector: Buffer.alloc(2048) };
  const modules = {
    elysia: { Elysia, t: { Object: x => x, String: () => ({}), Boolean: () => ({}), Optional: x => x } },
    '../db': { db: { query: { faceEmbeddings: { findMany: async () => {
      clock += 11; return hasEmbeddings ? [candidate] : [];
    } } } } },
    '../services/embedding-match': {
      loadThresholds: async () => { clock += 7; return {}; },
      matchOne: () => { clock += 13; return { bestMatch: candidate, bestDistance: 0.1, secondBestDistance: 0.9 }; },
      decide: () => { clock += 3; return verdict; },
    },
    '../services/patient-rate-limit': { consume: () => true },
    '../plugins/auth-guard.plugin': { requireStaffAuth: async () => ({ ok: true, session: { sub: 'S1', fullName: 'Test staff' } }) },
    '../services/auth.service': { recordAuditLog: async () => { clock += 17; } },
  };
  const module = new vm.SourceTextModule(source, { context });
  await module.link(async name => {
    const values = modules[name];
    assert.ok(values, `unexpected import ${name}`);
    return new vm.SyntheticModule(Object.keys(values), function () {
      for (const [key, value] of Object.entries(values)) this.setExport(key, value);
    }, { context });
  });
  await module.evaluate();
  const response = await module.namespace.staffScanRoutes.handler({
    request: { headers: { get: () => null } },
    body: { embedding: Buffer.alloc(2048).toString('base64'), livenessPassed: live },
    status: (_code, body) => body,
  });
  return response;
}

for (const verdict of ['green', 'red', 'gray']) {
  const result = await scenario(verdict);
  assert.equal(result.status, verdict);
  assert.equal(result.dbReadTimeMs, 18);
  assert.equal(result.matchingTimeMs, 13);
  assert.equal(result.decisionTimeMs, 3);
  assert.equal(result.processingTimeMs, verdict === 'green' ? 51 : 34);
}
const empty = await scenario('gray', false);
assert.equal(empty.processingTimeMs, 11);
assert.equal(empty.matchingTimeMs, 0);
const spoof = await scenario('green', true, false);
assert.equal(spoof.status, 'red');
assert.equal(spoof.processingTimeMs, 34);
console.log('PASS: green/red/gray/empty/liveness paths include the correct timing boundaries.');
