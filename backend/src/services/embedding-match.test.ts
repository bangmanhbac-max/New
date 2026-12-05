import { test, expect } from 'bun:test';
import { cosineDistance, decide, matchOne, type EmbeddingCandidate } from './embedding-match';

// ─── cosineDistance ─────────────────────────────────────────────────────────────

test('cosineDistance identical vectors returns 0', () => {
  const vec = Buffer.alloc(8); // 2 Float32s
  vec.writeFloatLE(0.5, 0);
  vec.writeFloatLE(0.5, 4);
  // Floating-point arithmetic: expect near-zero, not exact 0
  expect(cosineDistance(vec, vec)).toBeCloseTo(0, 6);
});

test('cosineDistance orthogonal vectors returns 1', () => {
  const a = Buffer.alloc(8);
  a.writeFloatLE(1, 0);
  a.writeFloatLE(0, 4);
  const b = Buffer.alloc(8);
  b.writeFloatLE(0, 0);
  b.writeFloatLE(1, 4);
  // Dot product = 0 → distance = 1
  expect(cosineDistance(a, b)).toBeCloseTo(1, 5);
});

test('cosineDistance throws on length mismatch', () => {
  const a = Buffer.alloc(8);
  const b = Buffer.alloc(16);
  expect(() => cosineDistance(a, b)).toThrow(/length mismatch/i);
});

// ─── decide ─────────────────────────────────────────────────────────────────────

const T = { t_match: 0.35, t_reject: 0.50, margin: 0.10 };

test('GREEN: d1=0.30 <= t_match AND d2=0.45, margin=0.15 >= 0.10', () => {
  expect(decide(0.30, 0.45, T)).toBe('green');
});

test('RED-margin: d1=0.30 <= t_match but d2=0.34, margin=0.04 < 0.10', () => {
  expect(decide(0.30, 0.34, T)).toBe('red');
});

test('RED-ambiguous: d1=0.40, t_match=0.35 < d1=0.40 < t_reject=0.50', () => {
  expect(decide(0.40, 0.55, T)).toBe('red');
});

test('RED: d1=0.33 <= t_match but d2=null → no margin check possible', () => {
  expect(decide(0.33, null, T)).toBe('red');
});

test('GRAY: d1=0.60 > t_reject=0.50', () => {
  expect(decide(0.60, 0.70, T)).toBe('gray');
});

test('GRAY: no candidates (d1=null)', () => {
  expect(decide(null, null, T)).toBe('gray');
});

test('GREEN: d1 exactly at t_match (0.35), d2=0.50, margin=0.15 >= 0.10', () => {
  expect(decide(0.35, 0.50, T)).toBe('green');
});

test('GREEN: d1 below t_match, d2 exactly at margin (0.10 diff)', () => {
  expect(decide(0.30, 0.40, T)).toBe('green');
});

test('RED: d1=0.34 < t_match but d2=0.35, margin=0.01 < 0.10', () => {
  expect(decide(0.34, 0.35, T)).toBe('red');
});

// ─── matchOne ───────────────────────────────────────────────────────────────────

function makeCandidate(
  id: string,
  patientId: string,
  fullName: string,
  status: string,
  floats: number[],
): EmbeddingCandidate {
  const buf = Buffer.alloc(floats.length * 4);
  for (let i = 0; i < floats.length; i++) buf.writeFloatLE(floats[i], i * 4);
  return {
    id,
    patientId,
    patient: { id: patientId, fullName, status },
    embeddingVector: buf,
  };
}

// Two nearly-identical embeddings (distance ≈ 0) + one far-away
// All use 2 Float32 values (8 bytes each) so cosineDistance never throws.
const C1 = makeCandidate('e1', 'p1', 'Alice', 'active', [0.9, 0.1]);
const C2 = makeCandidate('e2', 'p2', 'Bob',   'active', [0.85, 0.1]);
const C3 = makeCandidate('e3', 'p3', 'Carol', 'active', [0.1, 0.9]); // far

const ALL = [C1, C2, C3];

test('matchOne returns the closest active embedding', () => {
  const input = Buffer.alloc(8);
  input.writeFloatLE(0.9, 0);
  input.writeFloatLE(0.1, 4);
  const result = matchOne(input, ALL);
  expect(result.bestMatch?.id).toBe('e1');
  expect(result.bestDistance).not.toBeNull();
  expect(result.bestDistance!).toBeLessThan(0.1);
});

test('matchOne secondBestDistance is the runner-up', () => {
  const input = Buffer.alloc(8);
  input.writeFloatLE(0.9, 0);
  input.writeFloatLE(0.1, 4);
  const result = matchOne(input, ALL);
  expect(result.secondBestDistance).not.toBeNull();
  // e1 and e2 are close; e3 is far
  expect(result.secondBestDistance!).toBeLessThan(0.3);
  expect(result.secondBestDistance!).toBeGreaterThan(result.bestDistance!);
});

test('matchOne skips inactive patients', () => {
  const inactive = makeCandidate('e4', 'p4', 'Dave', 'deleted', [0.9, 0.1]);
  const input = Buffer.alloc(8);
  input.writeFloatLE(0.9, 0);
  input.writeFloatLE(0.1, 4);
  const result = matchOne(input, [inactive]);
  expect(result.bestMatch).toBeNull();
  expect(result.bestDistance).toBeNull();
});

test('matchOne empty list returns nulls', () => {
  const input = Buffer.alloc(8);
  input.writeFloatLE(0.9, 0);
  input.writeFloatLE(0.1, 4);
  const result = matchOne(input, []);
  expect(result.bestMatch).toBeNull();
  expect(result.bestDistance).toBeNull();
  expect(result.secondBestDistance).toBeNull();
});
