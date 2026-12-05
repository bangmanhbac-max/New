import { type FC, useEffect, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  ShieldCheck,
  UserPlus,
  VideoCamera,
  Trash,
  CheckCircle,
  X,
  ClockCounterClockwise,
} from '@phosphor-icons/react';
import { api } from '@/lib/api';
import { useAuth } from '@/context/AuthContext';
import { Select } from '@/components/Common/Select';

interface StaffRow {
  id: string;
  fullName: string;
  role: 'doctor' | 'nurse' | 'admin';
  department: string;
  licenseNumber: string | null;
  status: 'active' | 'suspended';
  createdAt: string | number;
  embeddings: Array<{ id: string; captureQuality: number }>;
}

interface AuditLogRow {
  id: string;
  staffId: string | null;
  staffName: string | null;
  action: string;
  outcome: 'granted' | 'denied';
  detail: string | null;
  createdAt: string | number;
}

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

export const StaffPage: FC = () => {
  const queryClient = useQueryClient();
  const { staff: currentStaff } = useAuth();
  const [showEnroll, setShowEnroll] = useState(false);

  const [fullName, setFullName] = useState('');
  const [role, setRole] = useState<'doctor' | 'nurse' | 'admin'>('doctor');
  const [department, setDepartment] = useState('');
  const [licenseNumber, setLicenseNumber] = useState('');
  const [frames, setFrames] = useState<string[]>([]);
  const [enrollError, setEnrollError] = useState<string | null>(null);
  const [relaySid, setRelaySid] = useState<string | null>(null);

  const { data: staffList = [], isLoading: loadingStaff } = useQuery({
    queryKey: ['authorized-staff'],
    queryFn: async () => {
      const res = await api.get<{ data: StaffRow[] }>('/auth/staff');
      return res.data.data ?? [];
    },
  });

  const { data: logs = [], isLoading: loadingLogs } = useQuery({
    queryKey: ['auth-audit-logs'],
    queryFn: async () => {
      const res = await api.get<{ data: AuditLogRow[] }>('/auth/logs');
      return res.data.data ?? [];
    },
  });

  useEffect(() => {
    if (!showEnroll) return;
    function handleMessage(event: MessageEvent) {
      if (event.origin !== STREAMLIT_ORIGIN) return;
      const data = event.data as { type?: string; embedding?: string };
      if (data?.type === 'emr:face-captured' && typeof data.embedding === 'string') {
        const bytes = decodeBase64Bytes(data.embedding);
        if (!bytes || bytes.length !== EMBEDDING_BYTES) return;
        setFrames((prev) => (prev.length >= MAX_FRAMES ? prev : [...prev, data.embedding!]));
      }
    }
    window.addEventListener('message', handleMessage);
    return () => window.removeEventListener('message', handleMessage);
  }, [showEnroll]);

  useEffect(() => {
    if (!showEnroll || !relaySid) return;
    let active = true;
    const timer = window.setInterval(() => {
      void (async () => {
        try {
          const res = await api.get<{ frames: string[] }>(`/auth/relay/${relaySid}`);
          if (!active || !Array.isArray(res.data.frames)) return;
          setFrames((prev) => {
            const next = [...prev];
            for (const f of res.data.frames) {
              if (next.length >= MAX_FRAMES) break;
              if (!next.includes(f)) next.push(f);
            }
            return next;
          });
        } catch {
          // ignore transient poll errors
        }
      })();
    }, 800);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [showEnroll, relaySid]);

  const enrollMutation = useMutation({
    mutationFn: async () => {
      const res = await api.post('/auth/staff', {
        fullName,
        role,
        department,
        licenseNumber: licenseNumber || undefined,
        embeddings: frames.map((vector) => ({ vector, quality: 1.0 })),
      });
      return res.data;
    },
    onSuccess: () => {
      setShowEnroll(false);
      setFullName('');
      setDepartment('');
      setLicenseNumber('');
      setFrames([]);
      setEnrollError(null);
      queryClient.invalidateQueries({ queryKey: ['authorized-staff'] });
      queryClient.invalidateQueries({ queryKey: ['auth-audit-logs'] });
    },
    onError: (err: unknown) => {
      const message =
        (err as { response?: { data?: { details?: { message?: string }; message?: string } } })
          ?.response?.data?.details?.message ??
        (err as { response?: { data?: { message?: string } } })?.response?.data?.message ??
        'Failed to enroll staff member.';
      setEnrollError(message);
    },
  });

  const revokeMutation = useMutation({
    mutationFn: async (id: string) => {
      await api.delete(`/auth/staff/${id}`);
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['authorized-staff'] });
      queryClient.invalidateQueries({ queryKey: ['auth-audit-logs'] });
    },
  });

  const openCapture = () => {
    setEnrollError(null);
    const sid = relaySid ?? crypto.randomUUID();
    setRelaySid(sid);
    window.open(
      `${__STREAMLIT_URL__}/?mode=capture&sid=${encodeURIComponent(sid)}`,
      'emr-staff-enroll',
      'width=920,height=740',
    );
  };

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Authorized Medical Staff
          </h1>
          <p className="mt-1 text-sm text-slate-500">
            Manage clinicians allowed to unlock EMR records via biometric face authentication
          </p>
        </div>
        <button
          onClick={() => setShowEnroll(true)}
          className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-4 py-2.5 text-sm font-medium text-white shadow-sm transition-colors hover:bg-teal-700"
        >
          <UserPlus size={16} weight="bold" />
          Enroll Staff Member
        </button>
      </div>

      {/* Staff roster */}
      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        <div className="flex items-center gap-2 border-b border-slate-100 px-5 py-4">
          <ShieldCheck size={18} weight="fill" className="text-teal-600" />
          <h2 className="text-sm font-semibold text-slate-900">Enrolled Operators</h2>
        </div>
        {loadingStaff ? (
          <div className="p-5 text-sm text-slate-400">Loading staff roster...</div>
        ) : staffList.length === 0 ? (
          <div className="p-5 text-sm text-slate-500">No staff enrolled.</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-100 bg-slate-50 text-xs font-semibold uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-5 py-3">Name</th>
                  <th className="px-5 py-3">Role</th>
                  <th className="px-5 py-3">Department</th>
                  <th className="px-5 py-3">Face Frames</th>
                  <th className="px-5 py-3">Status</th>
                  <th className="px-5 py-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {staffList.map((member) => {
                  const isSelf = member.id === currentStaff?.id;
                  return (
                    <tr key={member.id} className="hover:bg-slate-50/70">
                      <td className="px-5 py-3.5 font-medium text-slate-900">
                        {member.fullName}
                        {isSelf && (
                          <span className="ml-2 rounded-full bg-teal-50 px-2 py-0.5 text-[11px] font-semibold text-teal-700">
                            You
                          </span>
                        )}
                        {member.licenseNumber && (
                          <div className="text-xs font-normal text-slate-400">
                            License: {member.licenseNumber}
                          </div>
                        )}
                      </td>
                      <td className="px-5 py-3.5 uppercase text-xs font-semibold text-slate-600">
                        {member.role}
                      </td>
                      <td className="px-5 py-3.5 text-slate-600">{member.department}</td>
                      <td className="px-5 py-3.5 tabular-nums text-slate-600">
                        {member.embeddings?.length ?? 0}
                      </td>
                      <td className="px-5 py-3.5">
                        <span
                          className={[
                            'inline-flex rounded-full px-2.5 py-0.5 text-xs font-medium',
                            member.status === 'active'
                              ? 'bg-emerald-50 text-emerald-700'
                              : 'bg-slate-100 text-slate-500',
                          ].join(' ')}
                        >
                          {member.status}
                        </span>
                      </td>
                      <td className="px-5 py-3.5 text-right">
                        {member.status === 'active' && !isSelf && (
                          <button
                            onClick={() => {
                              if (confirm(`Revoke EMR access for ${member.fullName}?`)) {
                                revokeMutation.mutate(member.id);
                              }
                            }}
                            className="inline-flex items-center gap-1 rounded-lg border border-red-200 px-2.5 py-1 text-xs font-medium text-red-600 hover:bg-red-50"
                          >
                            <Trash size={13} />
                            Revoke
                          </button>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Security audit log */}
      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        <div className="flex items-center gap-2 border-b border-slate-100 px-5 py-4">
          <ClockCounterClockwise size={18} className="text-slate-500" />
          <h2 className="text-sm font-semibold text-slate-900">
            Biometric Access &amp; Security Audit Log
          </h2>
        </div>
        {loadingLogs ? (
          <div className="p-5 text-sm text-slate-400">Loading audit logs...</div>
        ) : logs.length === 0 ? (
          <div className="p-5 text-sm text-slate-500">No security events recorded yet.</div>
        ) : (
          <ul className="divide-y divide-slate-100">
            {logs.slice(0, 20).map((log) => (
              <li
                key={log.id}
                className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 text-sm"
              >
                <div className="min-w-0">
                  <span
                    className={[
                      'mr-2 inline-flex rounded-md px-2 py-0.5 text-xs font-semibold uppercase',
                      log.outcome === 'granted'
                        ? 'bg-emerald-50 text-emerald-700'
                        : 'bg-red-50 text-red-700',
                    ].join(' ')}
                  >
                    {log.outcome}
                  </span>
                  <span className="font-medium text-slate-900">
                    {log.staffName || 'Unknown'}
                  </span>
                  <span className="mx-1.5 text-slate-300">&middot;</span>
                  <span className="font-mono text-xs text-slate-500">{log.action}</span>
                  {log.detail && (
                    <span className="ml-2 text-xs text-slate-500">{log.detail}</span>
                  )}
                </div>
                <span className="text-xs text-slate-400 tabular-nums">
                  {new Date(Number(log.createdAt)).toLocaleString()}
                </span>
              </li>
            ))}
          </ul>
        )}
      </section>

      {/* Enroll modal */}
      {showEnroll && (
        <div
          role="dialog"
          aria-modal="true"
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-sm"
        >
          <div className="w-full max-w-lg rounded-2xl bg-white shadow-xl">
            <div className="flex items-center justify-between border-b border-slate-100 px-6 py-4">
              <h2 className="text-base font-semibold text-slate-900">
                Enroll Authorized Staff
              </h2>
              <button
                onClick={() => setShowEnroll(false)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
              >
                <X size={18} />
              </button>
            </div>
            <div className="space-y-4 p-6">
              <div>
                <label className="mb-1 block text-sm font-medium text-slate-700">
                  Full Name *
                </label>
                <input
                  type="text"
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  placeholder="Dr. Tran Thi B"
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label
                    htmlFor="staff-role-select"
                    className="mb-1 block text-sm font-medium text-slate-700"
                  >
                    Role
                  </label>
                  <Select
                    id="staff-role-select"
                    placeholder="Role"
                    value={role}
                    options={[
                      { value: 'doctor', label: 'Doctor' },
                      { value: 'nurse', label: 'Nurse' },
                      { value: 'admin', label: 'Admin' },
                    ]}
                    onChange={(v) => setRole(v as 'doctor' | 'nurse' | 'admin')}
                  />
                </div>
                <div>
                  <label className="mb-1 block text-sm font-medium text-slate-700">
                    Department *
                  </label>
                  <input
                    type="text"
                    value={department}
                    onChange={(e) => setDepartment(e.target.value)}
                    placeholder="Cardiology"
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                  />
                </div>
              </div>
              <div>
                <label className="mb-1 block text-sm font-medium text-slate-700">
                  License ID (Optional)
                </label>
                <input
                  type="text"
                  value={licenseNumber}
                  onChange={(e) => setLicenseNumber(e.target.value)}
                  placeholder="MD-2026-002"
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                />
              </div>
              <div className="flex items-center justify-between rounded-xl border border-slate-200 bg-slate-50 p-4">
                <div>
                  <div className="text-sm font-medium text-slate-900">Face Captures</div>
                  <div className="text-xs text-slate-500">
                    {frames.length} / {MAX_FRAMES} frames (min {MIN_FRAMES})
                  </div>
                </div>
                <button
                  type="button"
                  onClick={openCapture}
                  disabled={frames.length >= MAX_FRAMES}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
                >
                  <VideoCamera size={14} />
                  Open Scanner
                </button>
              </div>
              {enrollError && (
                <p className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">
                  {enrollError}
                </p>
              )}
              <button
                type="button"
                disabled={
                  enrollMutation.isPending ||
                  !fullName.trim() ||
                  !department.trim() ||
                  frames.length < MIN_FRAMES
                }
                onClick={() => enrollMutation.mutate()}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-teal-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-teal-700 disabled:opacity-50"
              >
                <CheckCircle size={16} weight="fill" />
                {enrollMutation.isPending ? 'Saving...' : 'Save Authorized Staff'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
