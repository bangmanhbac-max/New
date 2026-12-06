/**
 * staff_scan.routes.ts
 * --------------------
 * The recognition endpoint used by the Streamlit app.
 *
 * POST /api/staff/scan
 *   Body: { embedding: string, livenessPassed?: boolean }
 *          // embedding: base64 of 2048 raw Float32Array bytes
 *          // livenessPassed: whether the blink challenge was observed
 *   Response (200): { status: 'green' | 'red' | 'gray', patientId?, patientName?, distance?, margin?, reason?, processingTimeMs }
 *   Response (422): { error, code, message }  // invalid embedding
 *   Response (429): { error, code, message }  // rate limited
 *
 * Behaviour:
 *   - Decodes the 2048-byte buffer from base64
 *   - Loads all active face_embeddings from the DB
 *   - Runs cosine-distance match against all of them
 *   - Applies the dual-threshold decision (green/gray/red)
 *   - Downgrades GREEN to RED when livenessPassed is false
 *   - Returns the decision — nothing is recorded
 *
 * Rate-limit: 5 requests/min per IP.
 */

import { Elysia, t } from 'elysia';
import { db } from '../db';
import { matchOne, loadThresholds, decide } from '../services/embedding-match';
import { consume } from '../services/patient-rate-limit';
import { requireStaffAuth } from '../plugins/auth-guard.plugin';
import { recordAuditLog } from '../services/auth.service';

// ─── base64 helper ─────────────────────────────────────────────────────────────

function base64ToBuffer(base64: string): Buffer {
  const clean = base64.replace(/^data:application\/octet-stream;base64,/, '');
  return Buffer.from(clean, 'base64');
}

// ─── Rate-limit helper ─────────────────────────────────────────────────────────

function rateLimitCheck(ip: string): Response | null {
  if (!consume(ip)) {
    return new Response(
      JSON.stringify({
        error: 'Too Many Requests',
        code: 'RATE_LIMITED',
        message: 'Exceeded 5 requests per minute. Please wait.',
      }),
      {
        status: 429,
        headers: { 'Content-Type': 'application/json' },
      },
    );
  }
  return null;
}

// ─── Routes ────────────────────────────────────────────────────────────────────

export const staffScanRoutes = new Elysia({
  name: 'staff-scan-routes',
  prefix: '/api/staff',
}).post(
  '/scan',
  async ({ request, body, status }) => {
    const auth = await requireStaffAuth(request);
    if (!auth.ok) {
      return status(401, {
        error: 'Unauthorized',
        code: auth.code,
        message: auth.message,
      });
    }

    const ip =
      request.headers.get('x-forwarded-for')?.split(',')[0]?.trim() ??
      request.headers.get('cf-connecting-ip')?.trim() ??
      'unknown';

    const rl = rateLimitCheck(ip);
    if (rl) return rl;

    const startTime = performance.now();
    let matchingTimeMs = 0;
    let decisionTimeMs = 0;
    let dbReadTimeMs = 0;
    // Evaluate at the return site, after matching, liveness and audit logging.
    const timingPayload = () => ({
      processingTimeMs: performance.now() - startTime,
      matchingTimeMs, decisionTimeMs, dbReadTimeMs,
    });

    const { embedding, livenessPassed } = body as {
      embedding: string;
      livenessPassed?: boolean;
    };

    if (!embedding) {
      return status(422, {
        error: 'Validation Error',
        code: 'VALIDATION_ERROR',
        message: 'embedding is required (base64 of 2048 raw Float32Array bytes)',
      });
    }

    let inputVector: Buffer;
    try {
      inputVector = base64ToBuffer(embedding);
    } catch {
      return status(422, {
        error: 'Validation Error',
        code: 'VALIDATION_ERROR',
        message: 'embedding is not valid base64',
      });
    }
    if (inputVector.length !== 2048) {
      return status(422, {
        error: 'Validation Error',
        code: 'VALIDATION_ERROR',
        message: `embedding must be exactly 2048 bytes (512 floats × 4), got ${inputVector.length}`,
      });
    }

    // Load all embeddings and filter to active patients in JS (Drizzle doesn't
    // support JOINs in .findMany where clauses natively, so we fetch + filter).
    const dbStarted = performance.now();
    const allEmbeddings = await db.query.faceEmbeddings.findMany({
      with: { patient: { columns: { id: true, fullName: true, status: true } } },
    });

    const mapped = allEmbeddings
      .filter((e) => e.patient?.status === 'active')
      .map((e) => ({
        id: e.id,
        patientId: e.patientId,
        patient: e.patient ?? null,
        embeddingVector: e.embeddingVector,
      }));

    dbReadTimeMs = performance.now() - dbStarted;

    if (mapped.length === 0) {
      // No active enrollments → return gray with a clear reason
      return {
        status: 'gray',
        reason: 'no_enrollments',
        ...timingPayload(),
      };
    }

    const configStarted = performance.now();
    const thresholds = await loadThresholds();
    dbReadTimeMs += performance.now() - configStarted;
    const matchStarted = performance.now();
    const { bestMatch, bestDistance, secondBestDistance } = matchOne(inputVector, mapped);
    matchingTimeMs = performance.now() - matchStarted;
    const decisionStarted = performance.now();
    let decision = decide(bestDistance, secondBestDistance, thresholds);

    // The liveness challenge is a hard gate. A face that did not produce a
    // verified blink can never be GREEN, no matter how close the embedding is.
    // Without this, a printed photo held in front of the webcam would match the
    // enrolled patient and produce a false GREEN — the exact failure NFR-02
    // ("0 misidentifications") forbids.
    const livenessOk = livenessPassed === true;
    if (!livenessOk && decision === 'green') {
      decision = 'red';
    }

    decisionTimeMs = performance.now() - decisionStarted;

    // Build response
    if (decision === 'green' && bestMatch) {
      await recordAuditLog({
        staffId: auth.session.sub,
        staffName: auth.session.fullName,
        action: 'patient_scan',
        outcome: 'granted',
        detail: `Identified patient ${bestMatch.patient?.fullName ?? bestMatch.patientId}`,
      });
      return {
        status: 'green',
        patientId: bestMatch.patientId,
        patientName: bestMatch.patient?.fullName ?? '',
        distance:
          bestDistance !== null ? parseFloat(bestDistance.toFixed(6)) : null,
        margin:
          secondBestDistance !== null && bestDistance !== null
            ? parseFloat((secondBestDistance - bestDistance).toFixed(6))
            : null,
        ...timingPayload(),
      };
    }
    if (decision === 'gray') {
      return {
        status: 'gray',
        reason: 'no_match',
        ...timingPayload(),
      };
    }
    return {
      status: 'red',
      reason: livenessOk ? 'ambiguous_match' : 'liveness_failed',
      distance:
        bestDistance !== null ? parseFloat(bestDistance.toFixed(6)) : null,
      margin:
        secondBestDistance !== null && bestDistance !== null
          ? parseFloat((secondBestDistance - bestDistance).toFixed(6))
          : null,
      ...timingPayload(),
    };
  },
  {
    body: t.Object({
      embedding: t.String(),
      livenessPassed: t.Optional(t.Boolean()),
    }),
  },
);
