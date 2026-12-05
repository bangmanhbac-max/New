import { Elysia } from 'elysia';
import { t } from 'elysia';
import { eq, like, and, desc } from 'drizzle-orm';
import { db } from '../db';
import { patients, faceEmbeddings, medicalRecords } from '../db/schema';
import { matchOne, loadThresholds } from '../services/embedding-match';
import { requireStaffAuth } from '../plugins/auth-guard.plugin';
import { recordAuditLog } from '../services/auth.service';

/**
 * Patients routes — CRUD for patient records and their face embeddings.
 * Protected by biometric staff authentication (requireStaffAuth).
 */

// ─── Embedding vector validation (FR-02) ────────────────────────────────────

/** A face embedding is exactly 2048 bytes — 512 Float32 values. */
const EMBEDDING_BYTES = 2048;

const BASE64_RE = /^[A-Za-z0-9+/]+={0,2}$/;

/**
 * Strictly decode a base64 embedding vector.
 * `Buffer.from(x, 'base64')` silently ignores invalid characters, so the
 * input is validated against the base64 alphabet *before* decoding.
 * Returns null when the string is not valid base64.
 */
function decodeEmbeddingVector(base64: string): Buffer | null {
  if (typeof base64 !== 'string' || base64.length === 0) return null;
  const clean = base64.replace(/^data:application\/octet-stream;base64,/, '');
  if (clean.length % 4 !== 0 || !BASE64_RE.test(clean)) return null;
  return Buffer.from(clean, 'base64');
}

/** One embedding to be stored for a patient. */
interface IncomingEmbedding {
  /** Decoded plaintext vector (2048 bytes). */
  buffer: Buffer;
  /** Per-frame capture quality, 0..1. Defaults to 0.0. */
  quality: number;
  /** Best-effort capture angle — metadata only; the schema has no angle column. */
  angle: 'front' | 'left' | 'right' | null;
}

/**
 * Normalise the client-supplied angle label.
 * The Streamlit capture flow uses 'straight' / 'left' / 'right' / 'up' /
 * 'down'; the API contract uses 'front' / 'left' / 'right'. 'straight' is
 * mapped to 'front'; anything unknown becomes null.
 */
function normalizeAngle(angle: unknown): 'front' | 'left' | 'right' | null {
  if (typeof angle !== 'string') return null;
  const value = angle.trim().toLowerCase();
  if (value === 'front' || value === 'straight') return 'front';
  if (value === 'left') return 'left';
  if (value === 'right') return 'right';
  return null;
}

export const patientsRoutes = new Elysia({ name: 'patients-routes', prefix: '/api/patients' })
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

  // GET /api/patients — list with search and pagination
  .get(
    '/',
    async ({ query, status }) => {
      const page = Math.max(1, parseInt(query.page as string) || 1);
      const limit = Math.min(100, Math.max(1, parseInt(query.limit as string) || 20));
      const offset = (page - 1) * limit;
      const search = (query.search as string) || '';

      const conditions = [eq(patients.status, 'active')];
      if (search) conditions.push(like(patients.fullName, `%${search}%`));

      const results = await db.query.patients.findMany({
        where: and(...conditions),
        orderBy: [desc(patients.createdAt)],
        limit,
        offset,
      });

      return status(200, { data: results, pagination: { page, limit, offset } });
    },
    {
      query: t.Object({
        page: t.Optional(t.String()),
        limit: t.Optional(t.String()),
        search: t.Optional(t.String()),
      }),
    }
  )

  // GET /api/patients/:id — single patient
  .get(
    '/:id',
    async ({ params: { id }, status }) => {
      const patient = await db.query.patients.findFirst({
        where: and(eq(patients.id, id), eq(patients.status, 'active')),
        with: {
          embeddings: {
            columns: { id: true, patientId: true, captureQuality: true, createdAt: true },
          },
          medicalRecords: {
            orderBy: [desc(medicalRecords.createdAt)],
          },
        },
      });

      if (!patient) return status(404, { error: 'Patient not found', code: 'NOT_FOUND' });

      return status(200, patient);
    },
    { params: t.Object({ id: t.String() }) }
  )

  // POST /api/patients — create patient
  .post(
    '/',
    async ({ request, body, status }) => {
      const auth = await requireStaffAuth(request);
      const {
        fullName, dob, phone, sex, bloodType, consentTimestamp,
        occupation, ethnicity, nationality, address, workplace,
        insuranceCategory, insuranceExpiry, insuranceNumber,
        emergencyContact, emergencyPhone,
        embedding, embeddings,
      } = body as {
        fullName: string; dob: string; phone?: string; sex: 'M' | 'F' | 'O';
        bloodType?: string; consentTimestamp: string;
        occupation?: string; ethnicity?: string; nationality?: string;
        address?: string; workplace?: string;
        insuranceCategory?: 'bhyt' | 'fee' | 'free' | 'other';
        insuranceExpiry?: string; insuranceNumber?: string;
        emergencyContact?: string; emergencyPhone?: string;
        /** Legacy single-vector form — base64 of 2048 bytes (512 Float32). */
        embedding?: string;
        /** FR-02 multi-frame form — one row per captured frame. */
        embeddings?: Array<{ vector: string; quality?: number; angle?: string }>;
      };

      if (!fullName || !dob || !sex || !consentTimestamp) {
        return status(422, {
          error: 'Validation Error', code: 'VALIDATION_ERROR',
          details: { message: 'fullName, dob, sex, and consentTimestamp are required' },
        });
      }

      const id = crypto.randomUUID();
      const now = new Date();

      // ── FR-02 — collect the embeddings to store ─────────────────────────
      // Two accepted shapes:
      //   1. `embeddings: [...]` — one entry per captured frame. Each entry
      //      becomes its own `face_embeddings` row with its own
      //      `capture_quality`, so the per-frame quality signal and the
      //      "3 angles" requirement stay verifiable in the database.
      //   2. `embedding: "<base64>"` — legacy single-vector form. Kept for
      //      backwards compatibility with existing callers; it produces
      //      exactly one row with capture_quality 0.0.
      const incoming: IncomingEmbedding[] = [];

      if (embeddings !== undefined) {
        if (!Array.isArray(embeddings) || embeddings.length === 0) {
          return status(422, {
            error: 'Validation Error', code: 'VALIDATION_ERROR',
            details: { message: 'embeddings must contain at least one captured frame' },
          });
        }

        for (let i = 0; i < embeddings.length; i++) {
          const entry = embeddings[i]!;
          const buffer = decodeEmbeddingVector(entry?.vector ?? '');
          if (buffer === null) {
            return status(422, {
              error: 'Validation Error', code: 'VALIDATION_ERROR',
              details: { message: `embeddings[${i}] is not valid base64` },
            });
          }
          if (buffer.length !== EMBEDDING_BYTES) {
            return status(422, {
              error: 'Validation Error', code: 'VALIDATION_ERROR',
              details: { message: `embeddings[${i}] must be exactly ${EMBEDDING_BYTES} bytes (512 floats × 4 bytes), got ${buffer.length}` },
            });
          }
          incoming.push({
            buffer,
            quality: typeof entry.quality === 'number' && Number.isFinite(entry.quality)
              ? entry.quality
              : 0.0,
            angle: normalizeAngle(entry.angle),
          });
        }
      } else if (embedding) {
        // Legacy single-embedding path.
        const buffer = decodeEmbeddingVector(embedding);
        if (buffer === null) {
          return status(422, {
            error: 'Validation Error', code: 'VALIDATION_ERROR',
            details: { message: 'embedding is not valid base64' },
          });
        }
        if (buffer.length !== EMBEDDING_BYTES) {
          return status(422, {
            error: 'Validation Error', code: 'VALIDATION_ERROR',
            details: { message: `embedding must be exactly ${EMBEDDING_BYTES} bytes (512 floats × 4 bytes), got ${buffer.length}` },
          });
        }
        incoming.push({ buffer, quality: 0.0, angle: null });
      }

      if (incoming.length > 0) {
        // ── FR-02 — duplicate-patient check before saving ────────────────
        // Compare the incoming embedding(s) against every embedding of
        // ACTIVE patients. Only a confident match (<= t_match) is rejected;
        // the ambiguous band is not a duplicate. With multiple frames the
        // closest incoming frame decides.
        const allEmbeddings = await db.query.faceEmbeddings.findMany({
          with: { patient: { columns: { id: true, fullName: true, status: true } } },
        });
        const activeEmbeddings = allEmbeddings.filter(
          (e) => e.patient?.status === 'active',
        );

        if (activeEmbeddings.length > 0) {
          const thresholds = await loadThresholds();
          const candidates = activeEmbeddings.map((e) => ({
            id: e.id,
            patientId: e.patientId,
            patient: e.patient ?? null,
            embeddingVector: e.embeddingVector,
          }));

          let duplicate: { patientId: string; distance: number } | null = null;
          for (const frame of incoming) {
            const { bestMatch, bestDistance } = matchOne(frame.buffer, candidates);
            if (
              bestMatch !== null && bestDistance !== null &&
              bestDistance <= thresholds.t_match &&
              (duplicate === null || bestDistance < duplicate.distance)
            ) {
              duplicate = { patientId: bestMatch.patientId, distance: bestDistance };
            }
          }

          if (duplicate !== null) {
            return status(409, {
              error: 'Duplicate Patient',
              code: 'DUPLICATE_PATIENT',
              details: {
                message: 'A similar face is already enrolled.',
                patientId: duplicate.patientId,
                distance: parseFloat(duplicate.distance.toFixed(6)),
              },
            });
          }
        }

        const patientRow = {
          id,
          fullName,
          dob,
          phone: phone ?? null,
          sex,
          bloodType: bloodType ?? null,
          occupation: occupation ?? null,
          ethnicity: ethnicity ?? null,
          nationality: nationality ?? null,
          address: address ?? null,
          workplace: workplace ?? null,
          insuranceCategory: insuranceCategory ?? null,
          insuranceExpiry: insuranceExpiry ?? null,
          insuranceNumber: insuranceNumber ?? null,
          emergencyContact: emergencyContact ?? null,
          emergencyPhone: emergencyPhone ?? null,
          consentTimestamp: new Date(consentTimestamp),
          status: 'active' as const,
          createdAt: now,
          updatedAt: now,
        };

        // Transaction: patient + all face_embeddings in one shot, so a
        // partial enrolment is impossible.
        await db.transaction(async (tx) => {
          await tx.insert(patients).values(patientRow);

          await tx.insert(faceEmbeddings).values(
            incoming.map((frame) => ({
              id: crypto.randomUUID(),
              patientId: id,
              embeddingVector: frame.buffer,
              captureQuality: frame.quality,
              createdAt: now,
            }))
          );
        });

        if (auth.ok) {
          await recordAuditLog({
            staffId: auth.session.sub,
            staffName: auth.session.fullName,
            action: 'patient_create',
            outcome: 'granted',
            detail: `Registered patient ${fullName} (${incoming.length} face frames)`,
          });
        }

        return status(201, {
          id,
          message: 'Patient created successfully',
          embeddingStored: true,
          embeddingCount: incoming.length,
          // The `face_embeddings` table has no angle column, so the capture
          // angle is echoed back for the caller's own bookkeeping.
          embeddingAngles: incoming.map((frame) => frame.angle),
        });
      }

      await db.insert(patients).values({
        id,
        fullName,
        dob,
        phone: phone ?? null,
        sex,
        bloodType: bloodType ?? null,
        occupation: occupation ?? null,
        ethnicity: ethnicity ?? null,
        nationality: nationality ?? null,
        address: address ?? null,
        workplace: workplace ?? null,
        insuranceCategory: insuranceCategory ?? null,
        insuranceExpiry: insuranceExpiry ?? null,
        insuranceNumber: insuranceNumber ?? null,
        emergencyContact: emergencyContact ?? null,
        emergencyPhone: emergencyPhone ?? null,
        consentTimestamp: new Date(consentTimestamp),
        status: 'active',
        createdAt: now,
        updatedAt: now,
      });

      if (auth.ok) {
        await recordAuditLog({
          staffId: auth.session.sub,
          staffName: auth.session.fullName,
          action: 'patient_create',
          outcome: 'granted',
          detail: `Registered patient ${fullName} (0 face frames)`,
        });
      }

      return status(201, { id, message: 'Patient created successfully', embeddingStored: false });
    },
    {
      body: t.Object({
        fullName: t.String(),
        dob: t.String(),
        phone: t.Optional(t.String()),
        sex: t.Union([t.Literal('M'), t.Literal('F'), t.Literal('O')]),
        bloodType: t.Optional(t.String()),
        occupation: t.Optional(t.String()),
        ethnicity: t.Optional(t.String()),
        nationality: t.Optional(t.String()),
        address: t.Optional(t.String()),
        workplace: t.Optional(t.String()),
        insuranceCategory: t.Optional(
          t.Union([t.Literal('bhyt'), t.Literal('fee'), t.Literal('free'), t.Literal('other')]),
        ),
        insuranceExpiry: t.Optional(t.String()),
        insuranceNumber: t.Optional(t.String()),
        emergencyContact: t.Optional(t.String()),
        emergencyPhone: t.Optional(t.String()),
        consentTimestamp: t.String(),
        // Legacy single-vector form (backwards compatible).
        embedding: t.Optional(t.String()),
        // FR-02 multi-frame form — one row per captured frame.
        embeddings: t.Optional(
          t.Array(
            t.Object({
              vector: t.String(),
              quality: t.Optional(t.Number()),
              angle: t.Optional(t.String()),
            })
          )
        ),
      }),
    }
  )

  // PUT /api/patients/:id — update patient
  .put(
    '/:id',
    async ({ params: { id }, body, status }) => {
      const existing = await db.query.patients.findFirst({
        where: and(eq(patients.id, id), eq(patients.status, 'active')),
      });
      if (!existing) return status(404, { error: 'Patient not found', code: 'NOT_FOUND' });

      const {
        fullName, dob, phone, sex, bloodType,
        occupation, ethnicity, nationality, address, workplace,
        insuranceCategory, insuranceExpiry, insuranceNumber,
        emergencyContact, emergencyPhone,
      } = body as {
        fullName?: string; dob?: string; phone?: string; sex?: 'M' | 'F' | 'O';
        bloodType?: string; occupation?: string; ethnicity?: string;
        nationality?: string; address?: string; workplace?: string;
        insuranceCategory?: 'bhyt' | 'fee' | 'free' | 'other';
        insuranceExpiry?: string; insuranceNumber?: string;
        emergencyContact?: string; emergencyPhone?: string;
      };

      const updates: Partial<typeof patients.$inferInsert> = { updatedAt: new Date() };
      if (fullName !== undefined) updates.fullName = fullName;
      if (dob !== undefined) updates.dob = dob;
      if (phone !== undefined) updates.phone = phone || null;
      if (sex !== undefined) updates.sex = sex;
      if (bloodType !== undefined) updates.bloodType = bloodType || null;
      if (occupation !== undefined) updates.occupation = occupation || null;
      if (ethnicity !== undefined) updates.ethnicity = ethnicity || null;
      if (nationality !== undefined) updates.nationality = nationality || null;
      if (address !== undefined) updates.address = address || null;
      if (workplace !== undefined) updates.workplace = workplace || null;
      if (insuranceCategory !== undefined) updates.insuranceCategory = insuranceCategory;
      if (insuranceExpiry !== undefined) updates.insuranceExpiry = insuranceExpiry || null;
      if (insuranceNumber !== undefined) updates.insuranceNumber = insuranceNumber || null;
      if (emergencyContact !== undefined) updates.emergencyContact = emergencyContact || null;
      if (emergencyPhone !== undefined) updates.emergencyPhone = emergencyPhone || null;

      await db.update(patients).set(updates).where(eq(patients.id, id));
      return status(200, { id, message: 'Patient updated successfully' });
    },
    {
      params: t.Object({ id: t.String() }),
      body: t.Object({
        fullName: t.Optional(t.String()),
        dob: t.Optional(t.String()),
        phone: t.Optional(t.String()),
        sex: t.Optional(t.Union([t.Literal('M'), t.Literal('F'), t.Literal('O')])),
        bloodType: t.Optional(t.String()),
        occupation: t.Optional(t.String()),
        ethnicity: t.Optional(t.String()),
        nationality: t.Optional(t.String()),
        address: t.Optional(t.String()),
        workplace: t.Optional(t.String()),
        insuranceCategory: t.Optional(
          t.Union([t.Literal('bhyt'), t.Literal('fee'), t.Literal('free'), t.Literal('other')]),
        ),
        insuranceExpiry: t.Optional(t.String()),
        insuranceNumber: t.Optional(t.String()),
        emergencyContact: t.Optional(t.String()),
        emergencyPhone: t.Optional(t.String()),
      }),
    }
  )

  // DELETE /api/patients/:id — soft delete
  .delete(
    '/:id',
    async ({ params: { id }, status }) => {
      const existing = await db.query.patients.findFirst({ where: eq(patients.id, id) });
      if (!existing) return status(404, { error: 'Patient not found', code: 'NOT_FOUND' });

      await db.update(patients).set({ status: 'deleted', updatedAt: new Date() }).where(eq(patients.id, id));
      return status(200, { id, message: 'Patient deleted successfully' });
    },
    { params: t.Object({ id: t.String() }) }
  );