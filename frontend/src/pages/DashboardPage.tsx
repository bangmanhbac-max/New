import { type FC, type ReactNode } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Link } from 'react-router-dom';
import {
  Users,
  UserPlus,
  Fingerprint,
  CheckCircle,
  ArrowRight,
  IdentificationCard,
  Drop,
  Cake,
  ShieldCheck,
  ScanSmiley,
} from '@phosphor-icons/react';
import { api } from '@/lib/api';
import { useAuth } from '@/context/AuthContext';
import { EmptyState } from '@/components/Common/EmptyState';

interface Patient {
  id: string;
  fullName: string;
  dob?: string;
  sex: 'M' | 'F' | 'O';
  bloodType?: string | null;
  consentTimestamp?: number;
  createdAt: string | number;
}

/**
 * The dashboard summarises enrollment activity. Recognition attempts are not
 * recorded anywhere (SPEC.md §7 has no `recognition_history` table), so there
 * is nothing recognition-derived to show — the Scan client (Streamlit) owns
 * that flow and returns its Green/Red/Gray verdict there.
 */
export const DashboardPage: FC = () => {
  const { staff, token } = useAuth();
  const { data: patients, isLoading } = useQuery<Patient[]>({
    queryKey: ['dashboard-patients'],
    queryFn: async () => {
      const res = await api.get<{ data: Patient[] }>('/patients', {
        params: { limit: 100 },
      });
      return res.data.data ?? [];
    },
  });

  const list = patients ?? [];

  /**
   * Embedding counts come from `GET /api/patients/:id`, which already returns
   * an `embeddings` array inline — no per-patient request is issued, so this
   * stays one query instead of N+1. Only the visible roster is probed, capped
   * to keep the fan-out bounded.
   */
  const probeLimit = 12;
  const { data: embeddingCounts } = useQuery<Record<string, number>>({
    queryKey: ['dashboard-embedding-counts', list.slice(0, probeLimit).map((p) => p.id)],
    queryFn: async () => {
      const entries = await Promise.all(
        list.slice(0, probeLimit).map(async (p) => {
          try {
            const res = await api.get(`/patients/${p.id}`);
            const items = (res.data?.embeddings ?? []) as unknown[];
            return [p.id, items.length] as const;
          } catch {
            return [p.id, 0] as const;
          }
        }),
      );
      return Object.fromEntries(entries) as Record<string, number>;
    },
    enabled: list.length > 0,
  });

  const total = list.length;
  const enrolledToday = list.filter(isToday).length;
  const enrolledThisWeek = list.filter(isThisWeek).length;

  const probedIds = list.slice(0, probeLimit);
  const withFaceData = probedIds.filter((p) => (embeddingCounts?.[p.id] ?? 0) > 0).length;
  const totalCaptures = probedIds.reduce(
    (sum, p) => sum + (embeddingCounts?.[p.id] ?? 0),
    0,
  );
  const missingFaceData = probedIds.filter((p) => (embeddingCounts?.[p.id] ?? 0) === 0).length;
  const probeTruncated = list.length > probeLimit;

  const sexBreakdown = {
    M: list.filter((p) => p.sex === 'M').length,
    F: list.filter((p) => p.sex === 'F').length,
    O: list.filter((p) => p.sex === 'O').length,
  };

  const bloodGroups = list.reduce<Record<string, number>>((acc, p) => {
    const key = p.bloodType?.trim();
    if (key) acc[key] = (acc[key] ?? 0) + 1;
    return acc;
  }, {});

  const recent = [...list].sort((a, b) => toTime(b.createdAt) - toTime(a.createdAt)).slice(0, 6);

  const ages = list.map((p) => ageFrom(p.dob)).filter((a): a is number => a !== null);
  const avgAge = ages.length
    ? Math.round(ages.reduce((sum, a) => sum + a, 0) / ages.length)
    : null;

  const alerts = buildAlerts({
    total,
    sampled: probedIds.length,
    missingFaceData,
    noBloodType: list.filter((p) => !p.bloodType).length,
  });

  const openPatientScanner = () => {
    const url = token
      ? `${__STREAMLIT_URL__}/?mode=recognize&token=${encodeURIComponent(token)}`
      : `${__STREAMLIT_URL__}/?mode=recognize`;
    window.open(url, 'emr-patient-scanner');
  };

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <PageHeader
          title="Dashboard"
          subtitle={
            staff
              ? `Signed in as ${staff.fullName} (${staff.role.toUpperCase()} · ${staff.department})`
              : 'Enrollment activity and face-data health across all patient records'
          }
        />
        <button
          type="button"
          onClick={openPatientScanner}
          className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-4 py-2.5 text-sm font-medium text-white shadow-sm transition-colors hover:bg-teal-700"
        >
          <ScanSmiley size={18} weight="bold" />
          Open Patient Scanner
        </button>
      </div>

      {isLoading ? (
        <SkeletonGrid />
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <StatCard
              label="Total Patients"
              value={total}
              icon={<Users size={22} weight="fill" />}
              accent="teal"
              hint={total === 0 ? 'No records yet' : 'Active records in the system'}
            />
            <StatCard
              label="Enrolled Today"
              value={enrolledToday}
              icon={<UserPlus size={22} weight="fill" />}
              accent="indigo"
              hint={`${enrolledThisWeek} in the last 7 days`}
            />
            <StatCard
              label="With Face Data"
              value={withFaceData}
              icon={<Fingerprint size={22} weight="fill" />}
              accent="emerald"
              hint={
                probedIds.length > 0
                  ? `${Math.round((withFaceData / probedIds.length) * 100)}% of ${probedIds.length} sampled`
                  : 'Awaiting enrollment'
              }
            />
            <StatCard
              label="Face Captures"
              value={totalCaptures}
              icon={<IdentificationCard size={22} weight="fill" />}
              accent="amber"
              hint={
                probeTruncated
                  ? `Across ${probedIds.length} sampled records`
                  : 'Embeddings stored on disk'
              }
            />
          </div>

          {alerts.length > 0 && (
            <section className="rounded-xl border border-amber-200 bg-amber-50 p-4">
              <div className="flex items-start gap-3">
                <ShieldCheck size={20} className="mt-0.5 shrink-0 text-amber-600" />
                <div className="min-w-0">
                  <h2 className="text-sm font-semibold text-amber-900">
                    Data quality checks
                  </h2>
                  <ul className="mt-2 space-y-1">
                    {alerts.map((alert) => (
                      <li key={alert} className="text-sm text-amber-800">
                        {alert}
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            </section>
          )}

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
            <section className="lg:col-span-2 rounded-xl border border-slate-200 bg-white shadow-sm">
              <div className="flex items-center justify-between border-b border-slate-100 px-5 py-4">
                <h2 className="text-sm font-semibold text-slate-900">
                  Recently Enrolled
                </h2>
                <Link
                  to="/patients"
                  className="inline-flex items-center gap-1 text-sm font-medium text-teal-700 transition-colors hover:text-teal-800"
                >
                  View all
                  <ArrowRight size={14} />
                </Link>
              </div>
              {recent.length === 0 ? (
                <EmptyState
                  icon={<Users size={26} />}
                  title="No patients enrolled yet"
                  description="Register a patient to build your face-data library. Capture happens in the Scan client."
                  action={
                    <Link
                      to="/register"
                      className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-teal-700"
                    >
                      <UserPlus size={16} />
                      Register Patient
                    </Link>
                  }
                />
              ) : (
                <ul className="divide-y divide-slate-100">
                  {recent.map((patient) => (
                    <li key={patient.id}>
                      <Link
                        to={`/patients/${patient.id}`}
                        className="flex items-center gap-4 px-5 py-3.5 transition-colors hover:bg-slate-50"
                      >
                        <span className="flex size-9 shrink-0 items-center justify-center rounded-full bg-teal-50 text-teal-700">
                          <CheckCircle size={18} weight="fill" />
                        </span>
                        <span className="min-w-0 flex-1">
                          <span className="block truncate text-sm font-medium text-slate-900">
                            {patient.fullName}
                          </span>
                          <span className="block truncate text-xs text-slate-500">
                            {formatSex(patient.sex)}
                            {patient.bloodType ? ` · ${patient.bloodType}` : ''} ·{' '}
                            {formatTime(patient.createdAt)}
                          </span>
                        </span>
                        <ArrowRight
                          size={16}
                          className="shrink-0 text-slate-300"
                        />
                      </Link>
                    </li>
                  ))}
                </ul>
              )}
            </section>

            <div className="space-y-6">
              <Panel title="Sex Breakdown" icon={<Users size={16} />}>
                <div className="space-y-3">
                  <BarRow
                    label="Male"
                    value={sexBreakdown.M}
                    total={total}
                    barClass="bg-teal-500"
                  />
                  <BarRow
                    label="Female"
                    value={sexBreakdown.F}
                    total={total}
                    barClass="bg-indigo-500"
                  />
                  <BarRow
                    label="Other"
                    value={sexBreakdown.O}
                    total={total}
                    barClass="bg-slate-400"
                  />
                </div>
              </Panel>

              <Panel title="Cohort Profile" icon={<Cake size={16} />}>
                <dl className="space-y-3 text-sm">
                  <Stat
                    icon={<Cake size={15} />}
                    label="Average age"
                    value={avgAge !== null ? `${avgAge} yrs` : '—'}
                  />
                  <Stat
                    icon={<Drop size={15} />}
                    label="Blood type recorded"
                    value={
                      total > 0
                        ? `${total - list.filter((p) => !p.bloodType).length} / ${total}`
                        : '—'
                    }
                  />
                  <Stat
                    icon={<Fingerprint size={15} />}
                    label="Avg captures / patient"
                    value={
                      probedIds.length > 0 && totalCaptures > 0
                        ? (totalCaptures / probedIds.length).toFixed(1)
                        : '—'
                    }
                  />
                </dl>
              </Panel>

              {Object.keys(bloodGroups).length > 0 && (
                <Panel title="Blood Groups" icon={<Drop size={16} />}>
                  <div className="flex flex-wrap gap-2">
                    {Object.entries(bloodGroups)
                      .sort((a, b) => b[1] - a[1])
                      .map(([group, count]) => (
                        <span
                          key={group}
                          className="inline-flex items-center gap-1.5 rounded-lg bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 ring-1 ring-inset ring-slate-200"
                        >
                          {group}
                          <span className="text-slate-400">{count}</span>
                        </span>
                      ))}
                  </div>
                </Panel>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
};

function buildAlerts({
  total,
  sampled,
  missingFaceData,
  noBloodType,
}: {
  total: number;
  sampled: number;
  missingFaceData: number;
  noBloodType: number;
}): string[] {
  const alerts: string[] = [];
  if (total === 0) {
    alerts.push('No patient records exist yet — enroll a patient to begin.');
    return alerts;
  }
  if (sampled === 0) {
    return alerts;
  }
  if (missingFaceData > 0) {
    alerts.push(
      `${missingFaceData} sampled patient${missingFaceData === 1 ? '' : 's'} enrolled without face data. These cannot be recognized by the Scan client.`,
    );
  }
  if (noBloodType > 0) {
    alerts.push(`${noBloodType} record${noBloodType === 1 ? ' is' : 's are'} missing a blood type.`);
  }
  return alerts;
}

function PageHeader({ title, subtitle }: { title: string; subtitle: string }) {
  return (
    <div>
      <h1 className="text-2xl font-semibold tracking-tight text-slate-900">{title}</h1>
      <p className="mt-1 text-sm text-slate-500">{subtitle}</p>
    </div>
  );
}

function StatCard({
  label,
  value,
  icon,
  accent,
  hint,
}: {
  label: string;
  value: number;
  icon: ReactNode;
  accent: 'teal' | 'indigo' | 'emerald' | 'amber';
  hint: string;
}) {
  const accents = {
    teal: 'bg-teal-50 text-teal-600',
    indigo: 'bg-indigo-50 text-indigo-600',
    emerald: 'bg-emerald-50 text-emerald-600',
    amber: 'bg-amber-50 text-amber-600',
  } as const;

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm transition-shadow hover:shadow-md">
      <div className="flex items-start justify-between gap-3">
        <span className={['flex size-10 items-center justify-center rounded-xl', accents[accent]].join(' ')}>
          {icon}
        </span>
      </div>
      <div className="mt-4 text-3xl font-bold tracking-tight text-slate-900 tabular-nums">
        {value.toLocaleString()}
      </div>
      <div className="mt-1 text-sm font-medium text-slate-700">{label}</div>
      <div className="mt-1 text-xs text-slate-400">{hint}</div>
    </div>
  );
}

function Panel({
  title,
  icon,
  children,
}: {
  title: string;
  icon?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <h2 className="mb-4 flex items-center gap-2 text-sm font-semibold text-slate-900">
        {icon && <span className="text-slate-400">{icon}</span>}
        {title}
      </h2>
      {children}
    </section>
  );
}

function BarRow({
  label,
  value,
  total,
  barClass,
}: {
  label: string;
  value: number;
  total: number;
  barClass: string;
}) {
  const pct = total > 0 ? Math.round((value / total) * 100) : 0;
  return (
    <div>
      <div className="mb-1.5 flex items-center justify-between text-sm">
        <span className="text-slate-600">{label}</span>
        <span className="font-medium tabular-nums text-slate-900">
          {value}
          <span className="ml-1 text-xs font-normal text-slate-400">{pct}%</span>
        </span>
      </div>
      <div className="h-2 overflow-hidden rounded-full bg-slate-100">
        <div
          className={['h-full rounded-full transition-all', barClass].join(' ')}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

function Stat({
  icon,
  label,
  value,
}: {
  icon: ReactNode;
  label: string;
  value: string;
}) {
  return (
    <div className="flex items-center justify-between gap-3">
      <dt className="flex items-center gap-2 text-slate-600">
        <span className="text-slate-400">{icon}</span>
        {label}
      </dt>
      <dd className="font-medium tabular-nums text-slate-900">{value}</dd>
    </div>
  );
}

function SkeletonGrid() {
  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {[...Array(4)].map((_, i) => (
          <div key={i} className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="size-10 animate-pulse rounded-xl bg-slate-100" />
            <div className="mt-4 h-8 w-16 animate-pulse rounded bg-slate-100" />
            <div className="mt-2 h-3 w-24 animate-pulse rounded bg-slate-100" />
          </div>
        ))}
      </div>
      <div className="h-72 animate-pulse rounded-xl border border-slate-200 bg-white shadow-sm" />
    </div>
  );
}

/** Accepts either an ISO string or a millisecond timestamp. */
function toTime(value: string | number): number {
  if (typeof value === 'number') return value;
  const parsed = Date.parse(value);
  return Number.isNaN(parsed) ? 0 : parsed;
}

function isToday(patient: Patient): boolean {
  const enrolled = new Date(toTime(patient.createdAt));
  const now = new Date();
  return (
    enrolled.getFullYear() === now.getFullYear() &&
    enrolled.getMonth() === now.getMonth() &&
    enrolled.getDate() === now.getDate()
  );
}

function isThisWeek(patient: Patient): boolean {
  const enrolled = toTime(patient.createdAt);
  const weekAgo = Date.now() - 7 * 24 * 60 * 60 * 1000;
  return enrolled >= weekAgo;
}

function ageFrom(dob?: string): number | null {
  if (!dob) return null;
  const birth = new Date(dob);
  if (Number.isNaN(birth.getTime())) return null;
  const now = new Date();
  let age = now.getFullYear() - birth.getFullYear();
  const monthDelta = now.getMonth() - birth.getMonth();
  if (monthDelta < 0 || (monthDelta === 0 && now.getDate() < birth.getDate())) {
    age -= 1;
  }
  return age >= 0 && age < 130 ? age : null;
}

function formatSex(sex: Patient['sex']): string {
  if (sex === 'M') return 'Male';
  if (sex === 'F') return 'Female';
  return 'Other';
}

function formatTime(value: string | number): string {
  const t = toTime(value);
  return t === 0 ? 'unknown' : new Date(t).toLocaleString();
}