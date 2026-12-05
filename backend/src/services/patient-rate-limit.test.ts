import { test, expect, beforeEach, afterEach } from 'bun:test';
import { consume, remaining, clearAll } from './patient-rate-limit';

// ─── Helpers ────────────────────────────────────────────────────────────────────

const IP = '192.168.1.42';
const T0 = 1_000_000_000_000; // artificial "now" at test start

/** Convert ms-offset from T0 into an absolute timestamp */
function ts(msFromT0: number): number {
  return T0 + msFromT0;
}

// ─── Setup / Teardown ──────────────────────────────────────────────────────────

beforeEach(() => {
  clearAll();
});

afterEach(() => {
  clearAll();
});

// ─── Tests ─────────────────────────────────────────────────────────────────────

test('under-limit: first 5 requests all succeed', () => {
  for (let i = 0; i < 5; i++) {
    expect(consume(IP, ts(i * 10_000))).toBe(true);
  }
});

test('at-limit: 6th request in the same 60-second window is denied', () => {
  for (let i = 0; i < 5; i++) consume(IP, ts(i * 10_000));
  expect(consume(IP, ts(50_000))).toBe(false);
});

test('at-limit: denied request does not consume a token', () => {
  for (let i = 0; i < 5; i++) consume(IP, ts(i * 10_000));

  // 6th — denied, tokens left = 0
  expect(consume(IP, ts(50_000))).toBe(false);
  expect(remaining(IP, ts(50_000))).toBe(0);

  // 7th — still denied; the 6th did not eat a token
  expect(consume(IP, ts(55_000))).toBe(false);
  expect(remaining(IP, ts(55_000))).toBe(0);
});

test('reset-after-window: exactly at 60 s the window expires and a new bucket starts', () => {
  for (let i = 0; i < 5; i++) consume(IP, ts(i * 10_000));

  expect(consume(IP, ts(55_000))).toBe(false);
  expect(remaining(IP, ts(55_000))).toBe(0);

  // t=60_000: elapsed = 60_000 ms = WINDOW_MS → bucket is pruned, new window
  expect(consume(IP, ts(60_000))).toBe(true);
  expect(remaining(IP, ts(60_000))).toBe(4);

  expect(consume(IP, ts(61_000))).toBe(true);
  expect(remaining(IP, ts(61_000))).toBe(3);
});

test('remaining: unused IP has full quota', () => {
  expect(remaining('10.0.0.99', ts(0))).toBe(5);
});

test('remaining: decreases after each consume', () => {
  expect(remaining(IP, ts(0))).toBe(5);
  consume(IP, ts(1_000));
  expect(remaining(IP, ts(1_000))).toBe(4);
  consume(IP, ts(2_000));
  expect(remaining(IP, ts(2_000))).toBe(3);
});

test('different IPs have independent quotas', () => {
  const ipA = '10.0.0.1';
  const ipB = '10.0.0.2';

  for (let i = 0; i < 5; i++) consume(ipA, ts(i * 10_000));
  expect(consume(ipA, ts(50_000))).toBe(false); // ipA exhausted

  expect(consume(ipB, ts(50_000))).toBe(true); // ipB still has quota
  expect(remaining(ipB, ts(50_000))).toBe(4);
});
