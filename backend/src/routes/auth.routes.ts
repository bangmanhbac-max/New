import { Elysia, t } from 'elysia';
import { eq, desc } from 'drizzle-orm';
import { db } from '../db';
import { staff, staffEmbeddings, auditLogs } from '../db/schema';
import {
  EMBEDDING_BYTES,
  decodeEmbeddingVector,
  loadThresholds,
  matchStaff,
  decideStaff,
} from '../services/embedding-match';
import {
  signStaffToken,
  recordAuditLog,
  type StaffRole,
} from '../services/auth.service';
import { requireStaffAuth } from '../plugins/auth-guard.plugin';

interface IncomingStaffEmbedding {
  buffer: Buffer;
  quality: number;
}

function parseIncomingEmbeddings(
  embeddings?: Array<{ vector: string; quality?: number }>,
  embedding?: string,
): { ok: true; items: IncomingStaffEmbedding[] } | { ok: false; message: string } {
  const items: IncomingStaffEmbedding[] = [];

  if (embeddings !== undefined) {
    if (!Array.isArray(embeddings) || embeddings.length === 0) {
      return { ok: false, message: 'embeddings must contain at least one captured frame' };
    }
    for (let i = 0; i < embeddings.length; i++) {
      const entry = embeddings[i]!;
      const buffer = decodeEmbeddingVector(entry?.vector ?? '');
      if (buffer === null) {
        return { ok: false, message: `embeddings[${i}] is not valid base64` };
      }
      if (buffer.length !== EMBEDDING_BYTES) {
        return {
          ok: false,
          message: `embeddings[${i}] must be exactly ${EMBEDDING_BYTES} bytes, got ${buffer.length}`,
        };
      }
      items.push({
        buffer,
        quality:
          typeof entry.quality === 'number' && Number.isFinite(entry.quality)
            ? entry.quality
            : 0.0,
      });
    }
    return { ok: true, items };
  }

  if (embedding) {
    const buffer = decodeEmbeddingVector(embedding);
    if (buffer === null) {
      return { ok: false, message: 'embedding is not valid base64' };
    }
    if (buffer.length !== EMBEDDING_BYTES) {
      return {
        ok: false,
        message: `embedding must be exactly ${EMBEDDING_BYTES} bytes, got ${buffer.length}`,
      };
    }
    items.push({ buffer, quality: 0.0 });
    return { ok: true, items };
  }

  return { ok: false, message: 'At least one face embedding is required for staff enrollment' };
}

async function getActiveEnrolledStaffCount(): Promise<number> {
  const rows = await db.query.staffEmbeddings.findMany({
    with: { staff: { columns: { id: true, status: true } } },
  });
  const activeIds = new Set(
    rows.filter((r) => r.staff?.status === 'active').map((r) => r.staffId),
  );
  return activeIds.size;
}

// ─── Ephemeral Popup Relay (RAM-only, 10-min TTL) ────────────────────────────
// Fallback channel alongside `window.postMessage` so capture/login popups work
// even when browser privacy settings or nested iframes sever `window.opener`.
interface RelayEntry {
  frames: string[];
  auth: {
    token: string;
    staff: {
      id: string;
      fullName: string;
      role: StaffRole;
      department: string;
    };
  } | null;
  expiresAt: number;
}

const RELAY_TTL_MS = 10 * 60 * 1000;
const relayStore = new Map<string, RelayEntry>();

function getOrCreateRelay(sid: string): RelayEntry {
  const now = Date.now();
  for (const [k, v] of relayStore.entries()) {
    if (v.expiresAt <= now) relayStore.delete(k);
  }
  const existing = relayStore.get(sid);
  if (existing) {
    existing.expiresAt = now + RELAY_TTL_MS;
    return existing;
  }
  const created: RelayEntry = { frames: [], auth: null, expiresAt: now + RELAY_TTL_MS };
  relayStore.set(sid, created);
  return created;
}

export const authRoutes = new Elysia({
  name: 'auth-routes',
  prefix: '/api/auth',
})

  // GET /api/auth/bootstrap-status — public check for initial setup
  .get('/bootstrap-status', async ({ status }) => {
    const staffCount = await getActiveEnrolledStaffCount();
    return status(200, {
      hasEnrolledStaff: staffCount > 0,
      staffCount,
    });
  })

  // POST /api/auth/staff-bootstrap — enroll the VERY FIRST authorized staff
  // member when the system has no enrolled staff yet. Locked automatically once
  // any active staff embedding exists.
  .post(
    '/staff-bootstrap',
    async ({ body, status }) => {
      const existingCount = await getActiveEnrolledStaffCount();
      if (existingCount > 0) {
        return status(403, {
          error: 'Forbidden',
          code: 'BOOTSTRAP_LOCKED',
          message:
            'Authorized staff already exist. Authenticate via face scan to enroll additional staff.',
        });
      }

      const { fullName, role, department, licenseNumber, embedding, embeddings } =
        body as {
          fullName: string;
          role: StaffRole;
          department: string;
          licenseNumber?: string;
          embedding?: string;
          embeddings?: Array<{ vector: string; quality?: number }>;
        };

      const parsed = parseIncomingEmbeddings(embeddings, embedding);
      if (!parsed.ok) {
        return status(422, {
          error: 'Validation Error',
          code: 'VALIDATION_ERROR',
          details: { message: parsed.message },
        });
      }

      const id = crypto.randomUUID();
      const now = new Date();

      await db.transaction(async (tx) => {
        await tx.insert(staff).values({
          id,
          fullName: fullName.trim(),
          role,
          department: department.trim(),
          licenseNumber: licenseNumber?.trim() || null,
          status: 'active',
          createdAt: now,
          updatedAt: now,
        });

        await tx.insert(staffEmbeddings).values(
          parsed.items.map((item) => ({
            id: crypto.randomUUID(),
            staffId: id,
            embeddingVector: item.buffer,
            captureQuality: item.quality,
            createdAt: now,
          })),
        );
      });

      const token = signStaffToken({
        id,
        fullName: fullName.trim(),
        role,
        department: department.trim(),
      });

      await recordAuditLog({
        staffId: id,
        staffName: fullName.trim(),
        action: 'staff_bootstrap',
        outcome: 'granted',
        detail: `Initial ${role} enrolled (${parsed.items.length} face frames)`,
      });

      return status(201, {
        token,
        staff: {
          id,
          fullName: fullName.trim(),
          role,
          department: department.trim(),
          licenseNumber: licenseNumber?.trim() || null,
        },
      });
    },
    {
      body: t.Object({
        fullName: t.String({ minLength: 1 }),
        role: t.Union([t.Literal('doctor'), t.Literal('nurse'), t.Literal('admin')]),
        department: t.String({ minLength: 1 }),
        licenseNumber: t.Optional(t.String()),
        embedding: t.Optional(t.String()),
        embeddings: t.Optional(
          t.Array(
            t.Object({
              vector: t.String(),
              quality: t.Optional(t.Number()),
            }),
          ),
        ),
      }),
    },
  )

  // POST /api/auth/staff-login — biometric face authentication for staff
  .post(
    '/staff-login',
    async ({ body, status }) => {
      const startTime = Date.now();
      const { embedding, livenessPassed } = body as {
        embedding: string;
        livenessPassed?: boolean;
      };

      const inputVector = decodeEmbeddingVector(embedding ?? '');
      if (inputVector === null || inputVector.length !== EMBEDDING_BYTES) {
        return status(422, {
          error: 'Validation Error',
          code: 'VALIDATION_ERROR',
          message: `embedding must be valid base64 of ${EMBEDDING_BYTES} bytes (512 floats × 4)`,
        });
      }

      const allEmbeddings = await db.query.staffEmbeddings.findMany({
        with: {
          staff: {
            columns: {
              id: true,
              fullName: true,
              role: true,
              department: true,
              status: true,
            },
          },
        },
      });

      const activeCandidates = allEmbeddings
        .filter((e) => e.staff?.status === 'active')
        .map((e) => ({
          id: e.id,
          staffId: e.staffId,
          staff: e.staff ?? null,
          embeddingVector: e.embeddingVector,
        }));

      if (activeCandidates.length === 0) {
        return status(401, {
          status: 'gray',
          reason: 'no_staff_enrolled',
          error: 'Unauthorized',
          code: 'NO_STAFF_ENROLLED',
          message: 'No authorized medical staff have been enrolled yet.',
          processingTimeMs: Date.now() - startTime,
        });
      }

      const thresholds = await loadThresholds();
      const { bestStaff, bestDistance, secondBestDistance, activeStaffCount } =
        matchStaff(inputVector, activeCandidates);

      let decision = decideStaff(
        bestDistance,
        secondBestDistance,
        thresholds,
        activeStaffCount,
      );

      // Hard liveness gate: spoofs (printed photo / phone screen) can NEVER authenticate
      const livenessOk = livenessPassed === true;
      if (!livenessOk && decision === 'green') {
        decision = 'red';
      }

      const processingTimeMs = Date.now() - startTime;
      const distanceOut =
        bestDistance !== null ? parseFloat(bestDistance.toFixed(6)) : null;
      const marginOut =
        secondBestDistance !== null && bestDistance !== null
          ? parseFloat((secondBestDistance - bestDistance).toFixed(6))
          : null;

      if (decision === 'green' && bestStaff) {
        const token = signStaffToken({
          id: bestStaff.id,
          fullName: bestStaff.fullName,
          role: bestStaff.role,
          department: bestStaff.department,
        });

        await recordAuditLog({
          staffId: bestStaff.id,
          staffName: bestStaff.fullName,
          action: 'staff_login',
          outcome: 'granted',
          detail: `Biometric auth granted (d=${distanceOut}, role=${bestStaff.role})`,
        });

        return status(200, {
          status: 'green',
          token,
          staff: {
            id: bestStaff.id,
            fullName: bestStaff.fullName,
            role: bestStaff.role,
            department: bestStaff.department,
          },
          distance: distanceOut,
          margin: marginOut,
          processingTimeMs,
        });
      }

      const reason = !livenessOk
        ? 'liveness_failed'
        : decision === 'gray'
          ? 'no_match'
          : 'ambiguous_match';

      await recordAuditLog({
        staffId: bestStaff?.id ?? null,
        staffName: bestStaff?.fullName ?? 'Unknown',
        action: 'staff_login',
        outcome: 'denied',
        detail: `Denied (${reason}, d=${distanceOut})`,
      });

      return status(401, {
        status: decision,
        reason,
        error: 'Unauthorized',
        code: 'ACCESS_DENIED',
        message: !livenessOk
          ? 'Liveness check failed — spoof attempt blocked.'
          : 'Face not recognized as authorized medical staff.',
        distance: distanceOut,
        margin: marginOut,
        processingTimeMs,
      });
    },
    {
      body: t.Object({
        embedding: t.String(),
        livenessPassed: t.Optional(t.Boolean()),
      }),
    },
  )

  // GET /api/auth/me — current authenticated staff profile
  .get('/me', async ({ request, status }) => {
    const auth = await requireStaffAuth(request);
    if (!auth.ok) {
      return status(401, {
        error: 'Unauthorized',
        code: auth.code,
        message: auth.message,
      });
    }
    return status(200, {
      staff: {
        id: auth.session.sub,
        fullName: auth.session.fullName,
        role: auth.session.role,
        department: auth.session.department,
        exp: auth.session.exp,
      },
    });
  })

  // GET /api/auth/staff — list authorized staff (requires authenticated staff)
  .get('/staff', async ({ request, status }) => {
    const auth = await requireStaffAuth(request);
    if (!auth.ok) {
      return status(401, { error: 'Unauthorized', code: auth.code, message: auth.message });
    }

    const rows = await db.query.staff.findMany({
      orderBy: [desc(staff.createdAt)],
      with: {
        embeddings: {
          columns: { id: true, captureQuality: true, createdAt: true },
        },
      },
    });

    return status(200, { data: rows });
  })

  // POST /api/auth/staff — enroll another doctor/nurse/admin (requires authenticated staff)
  .post(
    '/staff',
    async ({ request, body, status }) => {
      const auth = await requireStaffAuth(request);
      if (!auth.ok) {
        return status(401, { error: 'Unauthorized', code: auth.code, message: auth.message });
      }

      const { fullName, role, department, licenseNumber, embedding, embeddings } =
        body as {
          fullName: string;
          role: StaffRole;
          department: string;
          licenseNumber?: string;
          embedding?: string;
          embeddings?: Array<{ vector: string; quality?: number }>;
        };

      const parsed = parseIncomingEmbeddings(embeddings, embedding);
      if (!parsed.ok) {
        return status(422, {
          error: 'Validation Error',
          code: 'VALIDATION_ERROR',
          details: { message: parsed.message },
        });
      }

      // Duplicate face check against active staff
      const existing = await db.query.staffEmbeddings.findMany({
        with: {
          staff: {
            columns: { id: true, fullName: true, role: true, department: true, status: true },
          },
        },
      });
      const activeCandidates = existing
        .filter((e) => e.staff?.status === 'active')
        .map((e) => ({
          id: e.id,
          staffId: e.staffId,
          staff: e.staff ?? null,
          embeddingVector: e.embeddingVector,
        }));

      if (activeCandidates.length > 0) {
        const thresholds = await loadThresholds();
        for (const item of parsed.items) {
          const { bestStaff, bestDistance } = matchStaff(item.buffer, activeCandidates);
          if (bestStaff && bestDistance !== null && bestDistance <= thresholds.t_match) {
            return status(409, {
              error: 'Duplicate Staff Face',
              code: 'DUPLICATE_STAFF',
              details: {
                message: `This face is already enrolled under ${bestStaff.fullName}.`,
                staffId: bestStaff.id,
                distance: parseFloat(bestDistance.toFixed(6)),
              },
            });
          }
        }
      }

      const id = crypto.randomUUID();
      const now = new Date();

      await db.transaction(async (tx) => {
        await tx.insert(staff).values({
          id,
          fullName: fullName.trim(),
          role,
          department: department.trim(),
          licenseNumber: licenseNumber?.trim() || null,
          status: 'active',
          createdAt: now,
          updatedAt: now,
        });

        await tx.insert(staffEmbeddings).values(
          parsed.items.map((item) => ({
            id: crypto.randomUUID(),
            staffId: id,
            embeddingVector: item.buffer,
            captureQuality: item.quality,
            createdAt: now,
          })),
        );
      });

      await recordAuditLog({
        staffId: auth.session.sub,
        staffName: auth.session.fullName,
        action: 'staff_enroll',
        outcome: 'granted',
        detail: `Enrolled ${fullName.trim()} (${role}, ${department.trim()})`,
      });

      return status(201, {
        id,
        fullName: fullName.trim(),
        role,
        department: department.trim(),
        embeddingCount: parsed.items.length,
      });
    },
    {
      body: t.Object({
        fullName: t.String({ minLength: 1 }),
        role: t.Union([t.Literal('doctor'), t.Literal('nurse'), t.Literal('admin')]),
        department: t.String({ minLength: 1 }),
        licenseNumber: t.Optional(t.String()),
        embedding: t.Optional(t.String()),
        embeddings: t.Optional(
          t.Array(
            t.Object({
              vector: t.String(),
              quality: t.Optional(t.Number()),
            }),
          ),
        ),
      }),
    },
  )

  // DELETE /api/auth/staff/:id — revoke staff access
  .delete(
    '/staff/:id',
    async ({ request, params: { id }, status }) => {
      const auth = await requireStaffAuth(request);
      if (!auth.ok) {
        return status(401, { error: 'Unauthorized', code: auth.code, message: auth.message });
      }

      const target = await db.query.staff.findFirst({ where: eq(staff.id, id) });
      if (!target) {
        return status(404, { error: 'Staff member not found', code: 'NOT_FOUND' });
      }

      const activeCount = await getActiveEnrolledStaffCount();
      if (target.status === 'active' && activeCount <= 1) {
        return status(400, {
          error: 'Bad Request',
          code: 'LAST_STAFF_PROTECTED',
          message: 'Cannot revoke the last remaining authorized staff member.',
        });
      }

      await db
        .update(staff)
        .set({ status: 'suspended', updatedAt: new Date() })
        .where(eq(staff.id, id));

      await recordAuditLog({
        staffId: auth.session.sub,
        staffName: auth.session.fullName,
        action: 'staff_revoke',
        outcome: 'granted',
        detail: `Revoked access for ${target.fullName}`,
      });

      return status(200, { id, message: 'Staff access revoked' });
    },
    { params: t.Object({ id: t.String() }) },
  )

  // GET /api/auth/logs — recent biometric access & EMR audit logs
  .get('/logs', async ({ request, status }) => {
    const auth = await requireStaffAuth(request);
    if (!auth.ok) {
      return status(401, { error: 'Unauthorized', code: auth.code, message: auth.message });
    }

    const logs = await db.query.auditLogs.findMany({
      orderBy: [desc(auditLogs.createdAt)],
      limit: 50,
    });

    return status(200, { data: logs });
  })

  // ── Popup relay endpoints (ephemeral RAM-only session bridge) ──────────────
  .post(
    '/relay/:sid/frame',
    ({ params: { sid }, body, status }) => {
      const { embedding } = body as { embedding: string };
      const buf = decodeEmbeddingVector(embedding ?? '');
      if (!buf || buf.length !== EMBEDDING_BYTES) {
        return status(422, { error: 'Validation Error', code: 'VALIDATION_ERROR' });
      }
      const entry = getOrCreateRelay(sid);
      if (entry.frames.length < 10 && !entry.frames.includes(embedding)) {
        entry.frames.push(embedding);
      }
      return status(200, { count: entry.frames.length });
    },
    {
      params: t.Object({ sid: t.String({ minLength: 8, maxLength: 128 }) }),
      body: t.Object({ embedding: t.String() }),
    },
  )

  .post(
    '/relay/:sid/auth',
    ({ params: { sid }, body, status }) => {
      const { token, staff: staffInfo } = body as {
        token: string;
        staff: { id: string; fullName: string; role: StaffRole; department: string };
      };
      if (!token || !staffInfo?.id) {
        return status(422, { error: 'Validation Error', code: 'VALIDATION_ERROR' });
      }
      const entry = getOrCreateRelay(sid);
      entry.auth = { token, staff: staffInfo };
      return status(200, { ok: true });
    },
    {
      params: t.Object({ sid: t.String({ minLength: 8, maxLength: 128 }) }),
      body: t.Object({
        token: t.String(),
        staff: t.Object({
          id: t.String(),
          fullName: t.String(),
          role: t.Union([t.Literal('doctor'), t.Literal('nurse'), t.Literal('admin')]),
          department: t.String(),
        }),
      }),
    },
  )

  .get(
    '/relay/:sid',
    ({ params: { sid }, status }) => {
      const entry = relayStore.get(sid);
      if (!entry || entry.expiresAt <= Date.now()) {
        return status(200, { frames: [], auth: null });
      }
      return status(200, { frames: entry.frames, auth: entry.auth });
    },
    { params: t.Object({ sid: t.String({ minLength: 8, maxLength: 128 }) }) },
  );
