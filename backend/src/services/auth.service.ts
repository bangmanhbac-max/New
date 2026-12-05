import { createHmac, timingSafeEqual } from 'crypto';
import { db } from '../db';
import { auditLogs } from '../db/schema';

export type StaffRole = 'doctor' | 'nurse' | 'admin';

export interface StaffSession {
  sub: string;
  fullName: string;
  role: StaffRole;
  department: string;
  iat: number;
  exp: number;
}

const DEFAULT_TTL_SECONDS = 8 * 60 * 60; // 8-hour clinical shift

function getAuthSecret(): string {
  return process.env.AUTH_SECRET || 'emr-biometric-offline-demo-secret-key';
}

function toBase64Url(input: Buffer | string): string {
  const buf = typeof input === 'string' ? Buffer.from(input, 'utf8') : input;
  return buf.toString('base64url');
}

function fromBase64Url(input: string): Buffer {
  return Buffer.from(input, 'base64url');
}

/**
 * Issue an HMAC-SHA256 signed JWT-style session token for an authenticated
 * medical staff member.
 */
export function signStaffToken(
  staff: {
    id: string;
    fullName: string;
    role: StaffRole;
    department: string;
  },
  ttlSeconds: number = DEFAULT_TTL_SECONDS,
): string {
  const now = Math.floor(Date.now() / 1000);
  const header = toBase64Url(JSON.stringify({ alg: 'HS256', typ: 'JWT' }));
  const payload: StaffSession = {
    sub: staff.id,
    fullName: staff.fullName,
    role: staff.role,
    department: staff.department,
    iat: now,
    exp: now + ttlSeconds,
  };
  const body = toBase64Url(JSON.stringify(payload));
  const data = `${header}.${body}`;
  const sig = createHmac('sha256', getAuthSecret()).update(data).digest();
  return `${data}.${toBase64Url(sig)}`;
}

/**
 * Verify a staff session token and return its claims, or null if invalid/expired.
 */
export function verifyStaffToken(token: string): StaffSession | null {
  if (!token || typeof token !== 'string') return null;
  const parts = token.split('.');
  if (parts.length !== 3) return null;

  const [header, body, sigB64] = parts;
  if (!header || !body || !sigB64) return null;

  const data = `${header}.${body}`;
  const expectedSig = createHmac('sha256', getAuthSecret()).update(data).digest();

  let actualSig: Buffer;
  try {
    actualSig = fromBase64Url(sigB64);
  } catch {
    return null;
  }

  if (
    actualSig.length !== expectedSig.length ||
    !timingSafeEqual(actualSig, expectedSig)
  ) {
    return null;
  }

  try {
    const parsed = JSON.parse(fromBase64Url(body).toString('utf8')) as StaffSession;
    if (!parsed.sub || !parsed.role || typeof parsed.exp !== 'number') {
      return null;
    }
    const now = Math.floor(Date.now() / 1000);
    if (parsed.exp <= now) {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

/**
 * Best-effort audit log writer for biometric authentication and EMR access events.
 */
export async function recordAuditLog(entry: {
  staffId?: string | null;
  staffName?: string | null;
  action: string;
  outcome: 'granted' | 'denied';
  detail?: string;
}): Promise<void> {
  try {
    await db.insert(auditLogs).values({
      id: crypto.randomUUID(),
      staffId: entry.staffId ?? null,
      staffName: entry.staffName ?? null,
      action: entry.action,
      outcome: entry.outcome,
      detail: entry.detail ?? null,
      createdAt: new Date(),
    });
  } catch (err) {
    console.error('[audit] failed to record audit log:', err);
  }
}
