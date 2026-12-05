import { Elysia } from 'elysia';
import { t } from 'elysia';
import { eq, desc } from 'drizzle-orm';
import { db } from '../db';
import { faceEmbeddings, patients } from '../db/schema';
import { requireStaffAuth } from '../plugins/auth-guard.plugin';

/**
 * Embeddings routes — manage face embeddings for patients.
 * Protected by biometric staff authentication (requireStaffAuth).
 */

function base64ToBuffer(base64: string): Buffer {
  const clean = base64.replace(/^data:application\/octet-stream;base64,/, '');
  return Buffer.from(clean, 'base64');
}

export const embeddingsRoutes = new Elysia({
  name: 'embeddings-routes',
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

  // POST /api/patients/:id/embeddings — store face embedding
  .post(
    '/patients/:id/embeddings',
    async ({ params: { id }, body, status }) => {
      const { embeddingVector, captureQuality } = body as {
        embeddingVector: string;
        captureQuality?: number;
      };

      if (!embeddingVector) {
        return status(422, {
          error: 'Validation Error', code: 'VALIDATION_ERROR',
          details: { message: 'embeddingVector is required' },
        });
      }

      const patient = await db.query.patients.findFirst({ where: eq(patients.id, id) });
      if (!patient) return status(404, { error: 'Patient not found', code: 'NOT_FOUND' });

      const [created] = await db.insert(faceEmbeddings).values({
        id: crypto.randomUUID(),
        patientId: id,
        embeddingVector: base64ToBuffer(embeddingVector),
        captureQuality: captureQuality ?? 0,
        createdAt: new Date(),
      }).returning();

      return status(201, {
        id: created.id,
        patientId: created.patientId,
        captureQuality: created.captureQuality,
        createdAt: created.createdAt,
        message: 'Embedding stored successfully',
      });
    },
    {
      params: t.Object({ id: t.String() }),
      body: t.Object({
        embeddingVector: t.String(),
        captureQuality: t.Optional(t.Number()),
      }),
    }
  )

  // GET /api/patients/:id/embeddings — list embeddings for a patient
  .get(
    '/patients/:id/embeddings',
    async ({ params: { id }, status }) => {
      const patient = await db.query.patients.findFirst({ where: eq(patients.id, id) });
      if (!patient) return status(404, { error: 'Patient not found', code: 'NOT_FOUND' });

      const embeddings = await db.query.faceEmbeddings.findMany({
        where: eq(faceEmbeddings.patientId, id),
        orderBy: [desc(faceEmbeddings.createdAt)],
        // Never load the raw vector into the response path.
        columns: {
          id: true,
          patientId: true,
          captureQuality: true,
          createdAt: true,
        },
      });

      return status(200, {
        data: embeddings.map((e) => ({
          id: e.id,
          patientId: e.patientId,
          captureQuality: e.captureQuality,
          createdAt: e.createdAt,
        })),
      });
    },
    { params: t.Object({ id: t.String() }) }
  )

  // DELETE /api/embeddings/:id — delete embedding
  .delete(
    '/embeddings/:id',
    async ({ params: { id }, status }) => {
      const existing = await db.query.faceEmbeddings.findFirst({ where: eq(faceEmbeddings.id, id) });
      if (!existing) return status(404, { error: 'Embedding not found', code: 'NOT_FOUND' });

      await db.delete(faceEmbeddings).where(eq(faceEmbeddings.id, id));
      return status(200, { id, message: 'Embedding deleted successfully' });
    },
    { params: t.Object({ id: t.String() }) }
  );