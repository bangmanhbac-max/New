import { type FC } from 'react';
import { useNavigate } from 'react-router-dom';
import { Eye, Trash } from '@phosphor-icons/react';
import { EmptyState } from '@/components/Common/EmptyState';

interface Patient {
  id: string;
  fullName: string;
  dob?: string;
  sex?: string;
  bloodType?: string;
  phone?: string;
  consentTimestamp?: number;
  status?: string;
}

interface PatientTableProps {
  patients: Patient[];
  isLoading: boolean;
  onDelete: (id: string) => void;
}

export const PatientTable: FC<PatientTableProps> = ({
  patients,
  isLoading,
  onDelete,
}) => {
  const navigate = useNavigate();

  if (isLoading) {
    return (
      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        <div className="space-y-3 p-5">
          {[...Array(5)].map((_, i) => (
            <div key={i} className="h-11 animate-pulse rounded-lg bg-slate-100" />
          ))}
        </div>
      </div>
    );
  }

  if (patients.length === 0) {
    return (
      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        <EmptyState
          icon={<UsersIcon />}
          title="No patients registered"
          description="Register a new patient to get started with face recognition."
        />
      </div>
    );
  }

  return (
    <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-slate-200 bg-slate-50">
              {['Name', 'ID', 'Sex', 'Blood Type', 'Phone', 'Registered'].map((h) => (
                <th
                  key={h}
                  className="whitespace-nowrap px-4 py-3 text-xs font-semibold uppercase tracking-wide text-slate-500"
                >
                  {h}
                </th>
              ))}
              <th className="px-4 py-3 text-right text-xs font-semibold uppercase tracking-wide text-slate-500">
                Actions
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {patients.map((p) => (
              <tr
                key={p.id}
                className="group transition-colors hover:bg-slate-50"
              >
                <td className="px-4 py-3">
                  <button
                    onClick={() => navigate(`/patients/${p.id}`)}
                    className="text-sm font-medium text-slate-900 hover:text-teal-700"
                  >
                    {p.fullName}
                  </button>
                </td>
                <td className="whitespace-nowrap px-4 py-3 font-mono text-xs text-slate-500">
                  {shortId(p.id)}
                </td>
                <td className="px-4 py-3 text-sm text-slate-600">
                  {formatSex(p.sex)}
                </td>
                <td className="px-4 py-3 text-sm text-slate-600">
                  {p.bloodType ?? <Dash />}
                </td>
                <td className="px-4 py-3 text-sm text-slate-600">
                  {p.phone ?? <Dash />}
                </td>
                <td className="whitespace-nowrap px-4 py-3 text-sm text-slate-500">
                  {p.consentTimestamp ? formatDate(p.consentTimestamp) : <Dash />}
                </td>
                <td className="px-4 py-3">
                  <div className="flex items-center justify-end gap-2">
                    <button
                      onClick={() => navigate(`/patients/${p.id}`)}
                      title="View patient"
                      aria-label={`View ${p.fullName}`}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-600 transition-colors hover:bg-slate-50 hover:text-slate-900"
                    >
                      <Eye size={13} />
                      View
                    </button>
                    <button
                      onClick={() => {
                        if (confirm(`Delete ${p.fullName}? This cannot be undone.`)) {
                          onDelete(p.id);
                        }
                      }}
                      title="Delete patient"
                      aria-label={`Delete ${p.fullName}`}
                      className="inline-flex items-center rounded-lg border border-red-200 bg-white p-1.5 text-red-600 transition-colors hover:bg-red-50"
                    >
                      <Trash size={13} />
                    </button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

function Dash() {
  return <span className="text-slate-300">&mdash;</span>;
}

function UsersIcon() {
  return (
    <svg
      width="24"
      height="24"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2" />
      <circle cx="9" cy="7" r="4" />
      <path d="M23 21v-2a4 4 0 0 0-3-3.87" />
      <path d="M16 3.13a4 4 0 0 1 0 7.75" />
    </svg>
  );
}

function formatSex(sex?: string): string {
  if (sex === 'M') return 'Male';
  if (sex === 'F') return 'Female';
  if (sex === 'O') return 'Other';
  return '\u2014';
}

/** UUIDs are long; show the first segment for scanning in a dense table. */
function shortId(id: string): string {
  return id.length > 8 ? `${id.slice(0, 8)}...` : id;
}

function formatDate(ts?: number): string {
  if (!ts) return '\u2014';
  // `consentTimestamp` arrives as ISO string or epoch millis depending on
  // Drizzle's timestamp mode; accept both rather than rendering "Invalid Date".
  const parsed = typeof ts === 'number' && ts < 1e12 ? ts * 1000 : ts;
  const date = new Date(parsed);
  return Number.isNaN(date.getTime()) ? '\u2014' : date.toLocaleDateString();
}