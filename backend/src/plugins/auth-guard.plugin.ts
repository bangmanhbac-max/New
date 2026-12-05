import { eq, and } from 'drizzle-orm';
import { db } from '../db';
import { staff } from '../db/schema';
import { verifyStaffToken, type StaffSession } from '../services/auth.service';

export interface AuthCheckOk {
  ok: true;
  session: StaffSession;
}

export interface AuthCheckFail {
  ok: false;
  code: 'AUTH_REQUIRED' | 'INVALID_TOKEN' | 'ACCOUNT_SUSPENDED';
  message: string;
}

/**
 * Validate `Authorization: Bearer <token>` against HMAC signature and active
 * staff status in SQLite.
 */
export async function requireStaffAuth(
  request: Request,
): Promise<AuthCheckOk | AuthCheckFail> {
  const authHeader = request.headers.get('authorization');
  if (!authHeader || !authHeader.startsWith('Bearer ')) {
    return {
      ok: false,
      code: 'AUTH_REQUIRED',
      message:
        'Biometric staff authentication is required to access medical records.',
    };
  }

  const token = authHeader.slice('Bearer '.length).trim();
  const session = verifyStaffToken(token);
  if (!session) {
    return {
      ok: false,
      code: 'INVALID_TOKEN',
      message: 'Session token is invalid or expired. Please scan your face again.',
    };
  }

  const activeStaff = await db.query.staff.findFirst({
    where: and(eq(staff.id, session.sub), eq(staff.status, 'active')),
    columns: { id: true, fullName: true, role: true, department: true },
  });

  if (!activeStaff) {
    return {
      ok: false,
      code: 'ACCOUNT_SUSPENDED',
      message: 'Staff account is no longer active or has been revoked.',
    };
  }

  return {
    ok: true,
    session: {
      ...session,
      fullName: activeStaff.fullName,
      role: activeStaff.role,
      department: activeStaff.department,
    },
  };
}
