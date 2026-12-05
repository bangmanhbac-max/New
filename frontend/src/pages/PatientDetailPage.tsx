import { type FC, useState } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  ArrowLeft,
  PencilSimple,
  Trash,
  Fingerprint,
  Warning,
  FileText,
  Plus,
  Eye,
} from '@phosphor-icons/react';
import { api } from '@/lib/api';
import { PatientForm } from '@/components/Patient/PatientForm';
import {
  MedicalRecordSheet,
  type MedicalRecordItem,
  type PatientDetailRecord,
} from '@/components/Patient/MedicalRecordSheet';
import { MedicalRecordModal } from '@/components/Patient/MedicalRecordModal';

const INSURANCE_LABEL: Record<string, string> = {
  bhyt: '1. BHYT',
  fee: '2. Thu phí',
  free: '3. Miễn',
  other: '4. Khác',
};

export const PatientDetailPage: FC = () => {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [editing, setEditing] = useState(false);
  const [viewingRecord, setViewingRecord] = useState<MedicalRecordItem | null>(null);
  const [editingRecord, setEditingRecord] = useState<MedicalRecordItem | null>(null);
  const [creatingRecord, setCreatingRecord] = useState(false);

  const { data: patient, isLoading } = useQuery({
    queryKey: ['patient', id],
    queryFn: async () => {
      const res = await api.get(`/patients/${id}`);
      return res.data;
    },
    enabled: !!id,
  });

  const deleteMutation = useMutation({
    mutationFn: async () => {
      await api.delete(`/patients/${id}`);
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['patients'] });
      queryClient.invalidateQueries({ queryKey: ['dashboard-patients'] });
      navigate('/patients');
    },
  });

  if (isLoading) return <LoadingSkeleton />;
  if (!patient) return <NotFound />;

  if (editing) {
    return (
      <div className="mx-auto max-w-2xl space-y-5">
        <button
          onClick={() => setEditing(false)}
          className="inline-flex items-center gap-1.5 rounded-lg px-2 py-1.5 text-sm font-medium text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-700"
        >
          <ArrowLeft size={16} />
          Back to record
        </button>
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <h1 className="mb-4 text-lg font-semibold text-slate-900">
            Edit {patient.fullName}
          </h1>
          <PatientForm
            patient={patient}
            onSuccess={() => {
              setEditing(false);
              queryClient.invalidateQueries({ queryKey: ['patient', id] });
              queryClient.invalidateQueries({ queryKey: ['dashboard-patients'] });
            }}
            onCancel={() => setEditing(false)}
          />
        </div>
      </div>
    );
  }

  const embeddings: Array<Record<string, unknown>> =
    (patient.embeddings as Array<Record<string, unknown>>) ?? [];
  const medicalRecords: MedicalRecordItem[] =
    (patient.medicalRecords as MedicalRecordItem[]) ?? [];

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <button
        onClick={() => navigate('/patients')}
        className="inline-flex items-center gap-1.5 rounded-lg px-2 py-1.5 text-sm font-medium text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-700"
      >
        <ArrowLeft size={16} />
        All patients
      </button>

      {/* Section 1: Patient Administrative Profile (Phần I - MS: 01/BV-01) */}
      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-100 p-6">
          <div className="min-w-0">
            <h1 className="truncate text-xl font-semibold tracking-tight text-slate-900">
              {patient.fullName}
            </h1>
            <p className="mt-1 font-mono text-xs text-slate-400">Mã YT: {patient.id}</p>
          </div>
          <div className="flex gap-2">
            <button
              onClick={() => setEditing(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-600 transition-colors hover:bg-slate-50 hover:text-slate-900"
            >
              <PencilSimple size={14} />
              Edit Profile
            </button>
            <button
              onClick={() => {
                if (confirm('Delete this patient record? This cannot be undone.')) {
                  deleteMutation.mutate();
                }
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-red-200 bg-white px-3 py-2 text-sm font-medium text-red-600 transition-colors hover:bg-red-50"
            >
              <Trash size={14} />
              Delete
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-x-8 gap-y-4 p-6 sm:grid-cols-3">
          <Field label="Ngày sinh / DOB" value={formatDob(patient.dob)} />
          <Field
            label="Giới tính / Sex"
            value={
              patient.sex === 'M'
                ? 'Nam (Male)'
                : patient.sex === 'F'
                  ? 'Nữ (Female)'
                  : 'Khác (Other)'
            }
          />
          <Field label="Nhóm máu / Blood Type" value={patient.bloodType ?? null} />
          <Field label="Điện thoại / Phone" value={patient.phone ?? null} />
          <Field label="Nghề nghiệp" value={patient.occupation ?? null} />
          <Field label="Dân tộc / Quốc tịch" value={[patient.ethnicity, patient.nationality].filter(Boolean).join(' · ') || null} />
          <div className="sm:col-span-2">
            <Field label="Địa chỉ" value={patient.address ?? null} />
          </div>
          <Field label="Nơi làm việc" value={patient.workplace ?? null} />
          <Field
            label="Đối tượng"
            value={
              patient.insuranceCategory
                ? (INSURANCE_LABEL[patient.insuranceCategory] ?? patient.insuranceCategory)
                : null
            }
          />
          <Field label="Số thẻ BHYT" value={patient.insuranceNumber ?? null} />
          <Field label="BHYT giá trị đến" value={patient.insuranceExpiry ?? null} />
          <div className="sm:col-span-2">
            <Field label="Người nhà cần báo tin" value={patient.emergencyContact ?? null} />
          </div>
          <Field label="SĐT người nhà" value={patient.emergencyPhone ?? null} />
        </div>

        {/* Section 2: Medical Records List (1 Patient -> N Medical Records) */}
        <div className="border-t border-slate-100 p-6">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <FileText size={18} className="text-teal-600" weight="fill" />
              <h2 className="text-sm font-semibold text-slate-900">
                Lịch sử Khám &amp; Bệnh án (MS: 01/BV-01)
              </h2>
              <span className="rounded-full bg-teal-50 px-2.5 py-0.5 text-xs font-semibold text-teal-700">
                {medicalRecords.length}
              </span>
            </div>
            <button
              type="button"
              onClick={() => setCreatingRecord(true)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-teal-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm transition-colors hover:bg-teal-700"
            >
              <Plus size={14} weight="bold" />
              Lập Bệnh án mới
            </button>
          </div>

          {medicalRecords.length === 0 ? (
            <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50/70 p-6 text-center">
              <p className="text-sm font-medium text-slate-700">
                Chưa có bệnh án nào cho bệnh nhân này
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Mỗi lần bệnh nhân đến khám một bệnh khác nhau, bấm &ldquo;Lập Bệnh án mới&rdquo; để tạo một hồ sơ riêng.
              </p>
            </div>
          ) : (
            <ul className="divide-y divide-slate-100 overflow-hidden rounded-xl border border-slate-200">
              {medicalRecords.map((rec, idx) => (
                <li
                  key={rec.id}
                  className="flex flex-wrap items-center justify-between gap-4 px-4 py-3.5 hover:bg-slate-50"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="rounded bg-slate-100 px-2 py-0.5 text-xs font-semibold text-slate-700">
                        Lần #{medicalRecords.length - idx}
                      </span>
                      <span className="text-sm font-semibold text-slate-900">
                        {rec.diagnosis}
                      </span>
                      <span
                        className={[
                          'rounded-full px-2 py-0.5 text-[11px] font-medium',
                          rec.status === 'active'
                            ? 'bg-amber-50 text-amber-700'
                            : 'bg-emerald-50 text-emerald-700',
                        ].join(' ')}
                      >
                        {rec.status === 'active' ? 'Đang điều trị' : 'Đã ra viện'}
                      </span>
                    </div>
                    <div className="mt-1 text-xs text-slate-500">
                      {rec.recordType} &middot; {rec.department || 'Khoa Nội'} &middot; Vào viện:{' '}
                      {new Date(rec.admittedAt).toLocaleString('vi-VN')} &middot; Bác sĩ:{' '}
                      {rec.createdByStaffName || '—'}
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setViewingRecord(rec)}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-teal-200 bg-teal-50/70 px-3 py-1.5 text-xs font-semibold text-teal-800 hover:bg-teal-100"
                    >
                      <Eye size={14} />
                      Xem mẫu 01/BV-01
                    </button>
                    <button
                      type="button"
                      onClick={() => setEditingRecord(rec)}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
                    >
                      <PencilSimple size={13} />
                      Sửa
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>

        {/* Section 3: Biometric Face Embeddings */}
        <div className="border-t border-slate-100 p-6">
          <div className="mb-4 flex items-center gap-2">
            <Fingerprint size={16} className="text-slate-400" />
            <h2 className="text-sm font-semibold text-slate-900">Face Embeddings</h2>
            <span className="rounded-full bg-slate-100 px-2 py-0.5 text-xs font-medium text-slate-500">
              {embeddings.length}
            </span>
          </div>

          {embeddings.length === 0 ? (
            <div className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4">
              <Warning size={18} className="mt-0.5 shrink-0 text-amber-600" />
              <div>
                <p className="text-sm font-medium text-amber-900">
                  No face embeddings recorded
                </p>
                <p className="mt-0.5 text-sm text-amber-800">
                  This patient cannot be recognized by the Scan client until face
                  data is captured.
                </p>
              </div>
            </div>
          ) : (
            <ul className="divide-y divide-slate-100 overflow-hidden rounded-xl border border-slate-200">
              {embeddings.map((item, idx) => (
                <li
                  key={String(item.id ?? idx)}
                  className="flex items-center justify-between gap-4 px-4 py-3"
                >
                  <span className="flex items-center gap-2.5 text-sm text-slate-700">
                    <span className="flex size-7 items-center justify-center rounded-lg bg-teal-50 text-xs font-semibold text-teal-700">
                      {idx + 1}
                    </span>
                    Capture #{String(item.id).slice(0, 8)}
                  </span>
                  <span className="text-xs text-slate-400">
                    Quality{' '}
                    <span className="font-medium text-slate-600 tabular-nums">
                      {((item.captureQuality as number) ?? 0).toFixed(2)}
                    </span>{' '}
                    &middot; {formatDate(item.createdAt as number)}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      {/* View MS 01/BV-01 Printable Medical Record Sheet */}
      {viewingRecord && (
        <MedicalRecordSheet
          patient={patient as PatientDetailRecord}
          record={viewingRecord}
          onEdit={() => {
            setEditingRecord(viewingRecord);
            setViewingRecord(null);
          }}
          onClose={() => setViewingRecord(null)}
        />
      )}

      {/* Create / Edit Medical Record Modal */}
      {(creatingRecord || editingRecord) && (
        <MedicalRecordModal
          patientId={patient.id as string}
          patientName={patient.fullName as string}
          record={editingRecord}
          onSuccess={() => {
            setCreatingRecord(false);
            setEditingRecord(null);
            queryClient.invalidateQueries({ queryKey: ['patient', id] });
          }}
          onClose={() => {
            setCreatingRecord(false);
            setEditingRecord(null);
          }}
        />
      )}
    </div>
  );
};

function Field({ label, value }: { label: string; value: string | null }) {
  return (
    <div>
      <div className="mb-1 text-xs font-medium uppercase tracking-wide text-slate-400">
        {label}
      </div>
      <div className="text-sm text-slate-900">
        {value ?? <span className="text-slate-300">&mdash;</span>}
      </div>
    </div>
  );
}

function LoadingSkeleton() {
  return (
    <div className="mx-auto max-w-3xl space-y-5">
      <div className="h-8 w-32 animate-pulse rounded-lg bg-slate-200" />
      <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        {[...Array(4)].map((_, i) => (
          <div
            key={i}
            className="h-4 animate-pulse rounded bg-slate-100"
            style={{ width: `${55 + i * 12}%` }}
          />
        ))}
      </div>
    </div>
  );
}

function NotFound() {
  return (
    <div className="mx-auto max-w-3xl rounded-xl border border-slate-200 bg-white px-6 py-16 text-center shadow-sm">
      <p className="text-sm text-slate-500">Patient not found.</p>
    </div>
  );
}

function formatDob(dob?: string): string | null {
  if (!dob) return null;
  const date = new Date(dob);
  return Number.isNaN(date.getTime()) ? dob : date.toLocaleDateString();
}

/** Accepts ISO strings and epoch seconds/millis; renders an em dash otherwise. */
function formatDate(ts?: number | string): string {
  if (ts === undefined || ts === null || ts === '') return '\u2014';
  const numeric = typeof ts === 'string' ? Number(ts) : ts;
  const date =
    Number.isFinite(numeric) && typeof ts !== 'string'
      ? new Date(numeric < 1e12 ? numeric * 1000 : numeric)
      : new Date(ts as string);
  return Number.isNaN(date.getTime()) ? '\u2014' : date.toLocaleDateString();
}
