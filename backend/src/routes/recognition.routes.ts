import { Elysia } from 'elysia';
import { t } from 'elysia';
import { eq } from 'drizzle-orm';
import { db } from '../db';
import { patients } from '../db/schema';
import { matchOne, loadThresholds, decide } from '../services/embedding-match';
import { requireStaffAuth } from '../plugins/auth-guard.plugin';

/**
 * Recognition routes — stateless patient recognition against stored embeddings.
 * Protected by biometric staff authentication (requireStaffAuth).
 */

function base64ToBuffer(base64: string): Buffer {
  const clean = base64.replace(/^data:application\/octet-stream;base64,/, '');
  return Buffer.from(clean, 'base64');
}

export const recognitionRoutes = new Elysia({
  name: 'recognition-routes',
  prefix: '/api',
})
  .onBeforeHandle(async ({ request, set }) => {
    const auth = await requireStaffAuth(request);
    if (!auth.ok) {
      set.status = 401;
      return {
        error: 'Unauthorized',
        code: auth.code,
        message: auth.message,
      };
    }
  })

  // POST /api/recognize — face recognition against stored embeddings
  .post(
    '/recognize',
    async ({ body, status }) => {
      const { embeddingVector, livenessPassed } = body as {
        embeddingVector: string;
        livenessPassed?: boolean;
      };

      if (!embeddingVector) {
        return status(422, {
          error: 'Validation Error', code: 'VALIDATION_ERROR',
          details: { message: 'embeddingVector is required' },
        });
      }

      const startTime = Date.now();
      const inputVector = base64ToBuffer(embeddingVector);

      const allEmbeddings = await db.query.faceEmbeddings.findMany({
        with: { patient: { columns: { id: true, fullName: true, status: true } } },
      });

      if (allEmbeddings.length === 0) {
        return status(404, {
          error: 'No embeddings found',
          code: 'NO_EMBEDDINGS',
          details: null,
        });
      }

      // Load configurable dual-thresholds (t_match / t_reject / margin)
      const thresholds = await loadThresholds();

      // Find best + second-best candidate using the shared service
      const { bestMatch, bestDistance, secondBestDistance } = matchOne(
        inputVector,
        allEmbeddings.map((e) => ({
          id: e.id,
          patientId: e.patientId,
          patient: e.patient ?? null,
          embeddingVector: e.embeddingVector,
        })),
      );

      // Dual-threshold decision
      let decision = decide(bestDistance, secondBestDistance, thresholds);

      // A face that did not pass the liveness challenge can never be GREEN.
      // This is what stops a printed photo or a phone screen from producing a
      // false match (NFR-02: 0 misidentifications).
      const livenessOk = livenessPassed === true;
      if (!livenessOk && decision === 'green') {
        decision = 'red';
      }

      const processingTimeMs = Date.now() - startTime;

      if (!bestMatch) {
        return status(200, {
          matched: false,
          status: 'red',
          distance: null,
          processingTimeMs,
          message: 'No match found',
        });
      }

      return status(200, {
        matched: true,
        patientId: bestMatch.patientId,
        patientName: bestMatch.patient?.fullName ?? '',
        status: decision,
        distance: bestDistance !== null ? parseFloat(bestDistance.toFixed(6)) : null,
        processingTimeMs,
      });
    },
    {
      body: t.Object({
        embeddingVector: t.String(),
        livenessPassed: t.Optional(t.Boolean()),
      }),
    }
  )

  // POST /api/recognize/verify — cross-verification with secondary ID.
  // Stateless: compares the entered identifier against the patient record and
  // returns a verdict. Nothing is persisted.
  .post(
    '/recognize/verify',
    async ({ body, status }) => {
      const { patientId, secondaryId } = body as {
        patientId: string; secondaryId: string;
      };

      if (!patientId || !secondaryId) {
        return status(422, {
          error: 'Validation Error', code: 'VALIDATION_ERROR',
          details: { message: 'patientId and secondaryId are required' },
        });
      }

      const patient = await db.query.patients.findFirst({ where: eq(patients.id, patientId) });
      if (!patient) return status(404, { error: 'Patient not found', code: 'NOT_FOUND' });

      const match = patient.phone === secondaryId || patientId === secondaryId;

      return status(200, {
        patientId,
        secondaryIdMatch: match,
        verified: match,
        message: match ? 'Cross-verification successful' : 'Secondary ID mismatch',
      });
    },
    {
      body: t.Object({
        patientId: t.String(),
        secondaryId: t.String(),
      }),
    }
  );