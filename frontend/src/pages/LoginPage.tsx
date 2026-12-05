import { type FC, useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useMutation, useQuery } from '@tanstack/react-query';
import {
  ShieldCheck,
  ScanSmiley,
  VideoCamera,
  CheckCircle,
  LockKey,
  Warning,
  Trash,
} from '@phosphor-icons/react';
import { api } from '@/lib/api';
import { useAuth, type StaffProfile } from '@/context/AuthContext';
import { Select } from '@/components/Common/Select';

const STREAMLIT_ORIGIN = new URL(__STREAMLIT_URL__).origin;
const EMBEDDING_BYTES = 2048;
const MIN_FRAMES = 3;
const MAX_FRAMES = 5;

function decodeBase64Bytes(base64: string): Uint8Array | null {
  try {
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return bytes;
  } catch {
    return null;
  }
}

export const LoginPage: FC = () => {
  const navigate = useNavigate();
  const { isAuthenticated, loginWithSession } = useAuth();

  // First-time bootstrap form state
  const [fullName, setFullName] = useState('');
  const [role, setRole] = useState<'doctor' | 'nurse' | 'admin'>('doctor');
  const [department, setDepartment] = useState('General Medicine');
  const [licenseNumber, setLicenseNumber] = useState('');
  const [frames, setFrames] = useState<string[]>([]);
  const [authError, setAuthError] = useState<string | null>(null);
  const [relaySid, setRelaySid] = useState<string | null>(null);

  useEffect(() => {
    if (isAuthenticated) {
      navigate('/dashboard', { replace: true });
    }
  }, [isAuthenticated, navigate]);

  const {
    data: bootstrap,
    isLoading: checkingStatus,
    refetch: refetchStatus,
  } = useQuery({
    queryKey: ['auth-bootstrap-status'],
    queryFn: async () => {
      const res = await api.get<{
        hasEnrolledStaff: boolean;
        staffCount: number;
      }>('/auth/bootstrap-status');
      return res.data;
    },
  });

  // Listen for either `emr:staff-authenticated` (login) or `emr:face-captured` (bootstrap)
  useEffect(() => {
    function handleMessage(event: MessageEvent) {
      if (event.origin !== STREAMLIT_ORIGIN) return;
      const data = event.data as {
        type?: string;
        token?: string;
        staff?: StaffProfile;
        embedding?: string;
      };

      if (
        data?.type === 'emr:staff-authenticated' &&
        typeof data.token === 'string' &&
        data.staff
      ) {
        setAuthError(null);
        loginWithSession(data.token, data.staff);
        navigate('/dashboard', { replace: true });
        return;
      }

      if (data?.type === 'emr:face-captured' && typeof data.embedding === 'string') {
        const bytes = decodeBase64Bytes(data.embedding);
        if (!bytes || bytes.length !== EMBEDDING_BYTES) return;
        setFrames((prev) => (prev.length >= MAX_FRAMES ? prev : [...prev, data.embedding!]));
      }
    }

    window.addEventListener('message', handleMessage);
    return () => window.removeEventListener('message', handleMessage);
  }, [loginWithSession, navigate]);

  const bootstrapMutation = useMutation({
    mutationFn: async () => {
      const res = await api.post<{ token: string; staff: StaffProfile }>(
        '/auth/staff-bootstrap',
        {
          fullName,
          role,
          department,
          licenseNumber: licenseNumber || undefined,
          embeddings: frames.map((vector) => ({ vector, quality: 1.0 })),
        },
      );
      return res.data;
    },
    onSuccess: (data) => {
      loginWithSession(data.token, data.staff);
      navigate('/dashboard', { replace: true });
    },
    onError: (err: unknown) => {
      const message =
        (err as { response?: { data?: { message?: string; details?: { message?: string } } } })
          ?.response?.data?.details?.message ??
        (err as { response?: { data?: { message?: string } } })?.response?.data?.message ??
        'Failed to enroll initial staff account.';
      setAuthError(message);
    },
  });

  // Poll backend relay as a bulletproof fallback in case popup `window.opener` is severed
  useEffect(() => {
    if (!relaySid) return;
    let active = true;
    const timer = window.setInterval(() => {
      void (async () => {
        try {
          const res = await api.get<{
            frames: string[];
            auth: { token: string; staff: StaffProfile } | null;
          }>(`/auth/relay/${relaySid}`);
          if (!active) return;

          if (res.data.auth?.token && res.data.auth.staff) {
            setRelaySid(null);
            setAuthError(null);
            loginWithSession(res.data.auth.token, res.data.auth.staff);
            navigate('/dashboard', { replace: true });
            return;
          }

          if (Array.isArray(res.data.frames) && res.data.frames.length > 0) {
            setFrames((prev) => {
              const next = [...prev];
              for (const f of res.data.frames) {
                if (next.length >= MAX_FRAMES) break;
                if (!next.includes(f)) next.push(f);
              }
              return next;
            });
          }
        } catch {
          // ignore transient poll errors
        }
      })();
    }, 800);

    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [relaySid, loginWithSession, navigate]);

  const openBiometricLogin = () => {
    setAuthError(null);
    const sid = crypto.randomUUID();
    setRelaySid(sid);
    window.open(
      `${__STREAMLIT_URL__}/?mode=staff_login&sid=${encodeURIComponent(sid)}`,
      'emr-staff-auth',
      'width=920,height=740',
    );
  };

  const openBootstrapCapture = () => {
    setAuthError(null);
    const sid = relaySid ?? crypto.randomUUID();
    setRelaySid(sid);
    window.open(
      `${__STREAMLIT_URL__}/?mode=capture&sid=${encodeURIComponent(sid)}`,
      'emr-staff-capture',
      'width=920,height=740',
    );
  };

  const needsBootstrap = bootstrap && !bootstrap.hasEnrolledStaff;

  return (
    <div className="flex min-h-dvh flex-col justify-center bg-slate-50 px-4 py-10">
      <div className="mx-auto w-full max-w-xl">
        <div className="mb-6 text-center">
          <div className="mx-auto mb-3 flex size-14 items-center justify-center rounded-2xl bg-teal-600 text-white shadow-md shadow-teal-600/20">
            <LockKey size={28} weight="fill" />
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            EMR Biometric Access Gate
          </h1>
          <p className="mt-1.5 text-sm text-slate-500">
            Authorized medical staff verification required before viewing patient records
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm sm:p-8">
          {checkingStatus ? (
            <div className="space-y-3 py-6">
              <div className="h-5 w-48 animate-pulse rounded bg-slate-100" />
              <div className="h-24 animate-pulse rounded-xl bg-slate-100" />
            </div>
          ) : needsBootstrap ? (
            <div className="space-y-5">
              <div className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4">
                <Warning size={20} className="mt-0.5 shrink-0 text-amber-600" />
                <div className="text-sm text-amber-900">
                  <p className="font-semibold">Initial Setup: Enroll First Authorized Staff</p>
                  <p className="mt-0.5 text-amber-800">
                    No authorized staff faces exist yet. Register the first Doctor or Admin
                    with {MIN_FRAMES}&ndash;{MAX_FRAMES} face frames to activate biometric protection.
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div className="sm:col-span-2">
                  <label className="mb-1.5 block text-sm font-medium text-slate-700">
                    Full Name <span className="text-red-500">*</span>
                  </label>
                  <input
                    type="text"
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder="Dr. Nguyen Van A"
                    className="w-full rounded-lg border border-slate-300 px-3 py-2.5 text-sm text-slate-900 focus:border-teal-500 focus:outline-none focus:ring-2 focus:ring-teal-500/20"
                  />
                </div>

                <div>
                  <label
                    htmlFor="bootstrap-role"
                    className="mb-1.5 block text-sm font-medium text-slate-700"
                  >
                    Role
                  </label>
                  <Select
                    id="bootstrap-role"
                    placeholder="Select role"
                    value={role}
                    options={[
                      { value: 'doctor', label: 'Doctor' },
                      { value: 'nurse', label: 'Nurse' },
                      { value: 'admin', label: 'Administrator' },
                    ]}
                    onChange={(v) => setRole(v as 'doctor' | 'nurse' | 'admin')}
                  />
                </div>

                <div>
                  <label className="mb-1.5 block text-sm font-medium text-slate-700">
                    Department <span className="text-red-500">*</span>
                  </label>
                  <input
                    type="text"
                    value={department}
                    onChange={(e) => setDepartment(e.target.value)}
                    placeholder="Internal Medicine"
                    className="w-full rounded-lg border border-slate-300 px-3 py-2.5 text-sm text-slate-900 focus:border-teal-500 focus:outline-none focus:ring-2 focus:ring-teal-500/20"
                  />
                </div>

                <div className="sm:col-span-2">
                  <label className="mb-1.5 block text-sm font-medium text-slate-700">
                    Medical License ID (Optional)
                  </label>
                  <input
                    type="text"
                    value={licenseNumber}
                    onChange={(e) => setLicenseNumber(e.target.value)}
                    placeholder="MD-2026-001"
                    className="w-full rounded-lg border border-slate-300 px-3 py-2.5 text-sm text-slate-900 focus:border-teal-500 focus:outline-none focus:ring-2 focus:ring-teal-500/20"
                  />
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <div className="text-sm font-semibold text-slate-900">
                      Biometric Face Enrollment
                    </div>
                    <div className="text-xs text-slate-500">
                      Captured {frames.length} / {MAX_FRAMES} frames (minimum {MIN_FRAMES})
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    {frames.length > 0 && (
                      <button
                        type="button"
                        onClick={() => setFrames([])}
                        className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-100"
                      >
                        <Trash size={14} />
                        Clear
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={openBootstrapCapture}
                      disabled={frames.length >= MAX_FRAMES}
                      className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
                    >
                      <VideoCamera size={15} />
                      Capture Face
                    </button>
                  </div>
                </div>
              </div>

              {authError && (
                <div className="rounded-lg bg-red-50 px-3.5 py-2.5 text-sm text-red-700">
                  {authError}
                </div>
              )}

              <button
                type="button"
                disabled={
                  bootstrapMutation.isPending ||
                  !fullName.trim() ||
                  !department.trim() ||
                  frames.length < MIN_FRAMES
                }
                onClick={() => bootstrapMutation.mutate()}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-teal-600 px-4 py-3 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-teal-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <CheckCircle size={18} weight="fill" />
                {bootstrapMutation.isPending
                  ? 'Activating Biometric Gate...'
                  : 'Complete Setup & Unlock EMR'}
              </button>
            </div>
          ) : (
            <div className="space-y-6">
              <div className="rounded-xl border border-teal-200 bg-teal-50/70 p-4">
                <div className="flex items-start gap-3">
                  <ShieldCheck size={22} weight="fill" className="mt-0.5 shrink-0 text-teal-600" />
                  <div className="text-sm text-teal-900">
                    <p className="font-semibold">Zero-Trust Biometric Protection Active</p>
                    <p className="mt-1 text-teal-800">
                      Patient records are locked. Scan your live face with EdgeFace + MiniFASNet
                      anti-spoofing to verify your staff identity ({bootstrap?.staffCount ?? 0}{' '}
                      enrolled operator{(bootstrap?.staffCount ?? 0) === 1 ? '' : 's'}).
                    </p>
                  </div>
                </div>
              </div>

              <button
                type="button"
                onClick={openBiometricLogin}
                className="flex w-full items-center justify-center gap-2.5 rounded-xl bg-teal-600 px-5 py-3.5 text-base font-semibold text-white shadow-sm transition-colors hover:bg-teal-700"
              >
                <ScanSmiley size={22} weight="bold" />
                Authenticate with Face Scan
              </button>

              {authError && (
                <div className="rounded-lg bg-red-50 px-4 py-3 text-sm text-red-700">
                  {authError}
                </div>
              )}

              <div className="flex items-center justify-between border-t border-slate-100 pt-4 text-xs text-slate-400">
                <span>Offline LAN · No raw face photos stored</span>
                <button
                  type="button"
                  onClick={() => refetchStatus()}
                  className="font-medium text-teal-700 hover:underline"
                >
                  Refresh status
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
