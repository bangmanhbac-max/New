/**
 * patient-rate-limit.ts
 * --------------------
 * Pure in-memory token-bucket rate limiter keyed by IP address.
 * Used to protect the patient kiosk endpoints from a curious user
 * repeatedly POSTing to /api/patient/checkin.
 *
 * Limits: 5 requests per 60-second window per IP.
 * Pure TypeScript — no external dependencies.
 */

interface Bucket {
  tokens: number;      // remaining tokens in this window
  windowStart: number; // ms timestamp when this window began
}

// ─── Constants ─────────────────────────────────────────────────────────────────

const MAX_TOKENS = 5;
const WINDOW_MS  = 60_000; // 60 seconds

// ─── Store ─────────────────────────────────────────────────────────────────────

/** In-memory bucket store. Key: IP address string. */
const buckets = new Map<string, Bucket>();

/**
 * Prune buckets whose window has expired.
 * Call this periodically (e.g. on every request or via setInterval).
 */
function pruneStaleBuckets(now: number = Date.now()): void {
  for (const [ip, bucket] of buckets) {
    if (now - bucket.windowStart >= WINDOW_MS) {
      buckets.delete(ip);
    }
  }
}

/**
 * Consume one token for the given IP.
 *
 * @param ip  Client IP address.
 * @param now Current timestamp in ms (injectable for testability).
 * @returns  true  — token consumed, request may proceed.
 *           false — no token available, rate-limit applies.
 */
export function consume(ip: string, now: number = Date.now()): boolean {
  // Prune BEFORE reading so we can distinguish "new IP" from "expired window"
  pruneStaleBuckets(now);

  const existing = buckets.get(ip);

  if (!existing) {
    // New IP: start with MAX_TOKENS - 1 (one consumed now)
    buckets.set(ip, { tokens: MAX_TOKENS - 1, windowStart: now });
    return true;
  }

  // Prune again on the specific bucket in case the > boundary was crossed
  // between the global prune and this check (avoids a TOCTOU gap)
  if (now - existing.windowStart > WINDOW_MS) {
    buckets.set(ip, { tokens: MAX_TOKENS - 1, windowStart: now });
    return true;
  }

  if (existing.tokens <= 0) {
    return false; // rate-limited — do NOT decrement
  }

  existing.tokens -= 1;
  return true;
}

/**
 * How many tokens remain for this IP right now.
 * Returns 0 when fully exhausted.
 */
export function remaining(ip: string, now: number = Date.now()): number {
  pruneStaleBuckets(now);

  const existing = buckets.get(ip);

  if (!existing) {
    return MAX_TOKENS;
  }

  if (now - existing.windowStart > WINDOW_MS) {
    return MAX_TOKENS;
  }

  return existing.tokens;
}

/**
 * Reset the bucket for a given IP (for testing).
 */
export function resetBucket(ip: string): void {
  buckets.delete(ip);
}

/**
 * Clear all buckets (for testing).
 */
export function clearAll(): void {
  buckets.clear();
}
