import { type FC, useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { CheckCircle, X } from '@phosphor-icons/react';
import { api } from '@/lib/api';
import { useAuth } from '@/context/AuthContext';
import { Select } from '@/components/Common/Select';
import type { MedicalRecordItem } from './MedicalRecordSheet';

interface MedicalRecordModalProps {
  patientId: string;
  patientName: string;
  record?: MedicalRecordItem | null;
  onSuccess: () => void;
  onClose: () => void;
}

export const MedicalRecordModal: FC<MedicalRecordModalProps> = ({
  patientId,
  patientName,
  record,
  onSuccess,
  onClose,
}) => {
  const { staff } = useAuth();
  const isEditing = Boolean(record);

  const [recordType, setRecordType] = useState(record?.recordType ?? 'Bệnh án Nội khoa');
  const [hospitalName, setHospitalName] = useState(record?.hospitalName ?? 'Bệnh viện Đa khoa EMR');
  const [department, setDepartment] = useState(
    record?.department ?? staff?.department ?? 'Khoa Nội Tổng Hợp',
  );
  const [bedNumber, setBedNumber] = useState(record?.bedNumber ?? '');
  const [admittedAt, setAdmittedAt] = useState(
    record?.admittedAt ?? new Date().toISOString().slice(0, 16),
  );
  const [directEntry, setDirectEntry] = useState<'emergency' | 'kkb' | 'ward'>(
    record?.directEntry ?? 'kkb',
  );
  const [referralSource, setReferralSource] = useState<'medical_agency' | 'self' | 'other'>(
    record?.referralSource ?? 'self',
  );
  const [visitNumber, setVisitNumber] = useState(String(record?.visitNumberForDisease ?? 1));
  const [chiefComplaint, setChiefComplaint] = useState(record?.chiefComplaint ?? '');
  const [diagnosis, setDiagnosis] = useState(record?.diagnosis ?? '');
  const [comorbidities, setComorbidities] = useState(record?.comorbidities ?? '');
  const [treatmentPlan, setTreatmentPlan] = useState(record?.treatmentPlan ?? '');
  const [clinicalNotes, setClinicalNotes] = useState(record?.clinicalNotes ?? '');
  const [dischargedAt, setDischargedAt] = useState(record?.dischargedAt ?? '');
  const [dischargeStatus, setDischargeStatus] = useState<string>(record?.dischargeStatus ?? '');
  const [totalDays, setTotalDays] = useState(
    record?.totalTreatmentDays !== undefined && record?.totalTreatmentDays !== null
      ? String(record.totalTreatmentDays)
      : '',
  );
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const saveMutation = useMutation({
    mutationFn: async () => {
      const payload: Record<string, unknown> = {
        recordType,
        hospitalName: hospitalName || undefined,
        department: department || undefined,
        bedNumber: bedNumber || undefined,
        admittedAt,
        directEntry,
        referralSource,
        visitNumberForDisease: Number(visitNumber) || 1,
        admittedDepartment: department || undefined,
        chiefComplaint: chiefComplaint || undefined,
        diagnosis,
        comorbidities: comorbidities || undefined,
        treatmentPlan: treatmentPlan || undefined,
        clinicalNotes: clinicalNotes || undefined,
        dischargedAt: dischargedAt || undefined,
        dischargeStatus: dischargeStatus || undefined,
        totalTreatmentDays: totalDays ? Number(totalDays) : undefined,
        status: dischargedAt ? 'discharged' : 'active',
      };

      if (isEditing && record) {
        await api.put(`/records/${record.id}`, payload);
      } else {
        await api.post(`/patients/${patientId}/records`, payload);
      }
    },
    onSuccess: () => {
      onSuccess();
    },
    onError: (err: unknown) => {
      const msg =
        (err as { response?: { data?: { message?: string } } })?.response?.data?.message ??
        'Không thể lưu bệnh án.';
      setErrorMsg(msg);
    },
  });

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!diagnosis.trim()) {
      setErrorMsg('Vui lòng nhập chẩn đoán bệnh chính.');
      return;
    }
    setErrorMsg(null);
    saveMutation.mutate();
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-slate-900/50 p-4 backdrop-blur-sm"
    >
      <div className="my-6 w-full max-w-2xl rounded-2xl bg-white shadow-xl">
        <div className="flex items-center justify-between border-b border-slate-100 px-6 py-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              {isEditing ? 'Cập nhật Bệnh án' : 'Lập Bệnh án mới (MS: 01/BV-01)'}
            </h2>
            <p className="text-xs text-slate-500">Bệnh nhân: {patientName}</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Đóng"
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
          >
            <X size={18} />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4 p-6">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="mr-type" className="mb-1 block text-xs font-medium text-slate-700">
                Loại bệnh án
              </label>
              <Select
                id="mr-type"
                placeholder="Chọn loại..."
                value={recordType}
                options={[
                  { value: 'Bệnh án Nội khoa', label: 'Bệnh án Nội khoa' },
                  { value: 'Bệnh án Ngoại khoa', label: 'Bệnh án Ngoại khoa' },
                  { value: 'Phiếu khám ngoại trú', label: 'Phiếu khám ngoại trú' },
                  { value: 'Bệnh án Cấp cứu', label: 'Bệnh án Cấp cứu' },
                ]}
                onChange={setRecordType}
              />
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-slate-700">
                Bệnh viện
              </label>
              <input
                type="text"
                value={hospitalName}
                onChange={(e) => setHospitalName(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-slate-700">
                Khoa điều trị
              </label>
              <input
                type="text"
                value={department}
                onChange={(e) => setDepartment(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-slate-700">
                Giường số
              </label>
              <input
                type="text"
                value={bedNumber}
                onChange={(e) => setBedNumber(e.target.value)}
                placeholder="VD: G04"
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 space-y-3">
            <div className="text-xs font-semibold uppercase tracking-wide text-slate-700">
              II. Quản lý người bệnh
            </div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">
                  12. Thời gian vào viện
                </label>
                <input
                  type="datetime-local"
                  value={admittedAt.slice(0, 16)}
                  onChange={(e) => setAdmittedAt(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
                />
              </div>

              <div>
                <label htmlFor="mr-entry" className="mb-1 block text-xs font-medium text-slate-700">
                  13. Trực tiếp vào
                </label>
                <Select
                  id="mr-entry"
                  placeholder="Chọn..."
                  value={directEntry}
                  options={[
                    { value: 'kkb', label: '2. Khoa Khám bệnh (KKB)' },
                    { value: 'emergency', label: '1. Cấp cứu' },
                    { value: 'ward', label: '3. Khoa điều trị' },
                  ]}
                  onChange={(v) => setDirectEntry(v as 'emergency' | 'kkb' | 'ward')}
                />
              </div>

              <div>
                <label htmlFor="mr-ref" className="mb-1 block text-xs font-medium text-slate-700">
                  14. Nơi giới thiệu
                </label>
                <Select
                  id="mr-ref"
                  placeholder="Chọn..."
                  value={referralSource}
                  options={[
                    { value: 'self', label: '2. Tự đến' },
                    { value: 'medical_agency', label: '1. Cơ quan y tế' },
                    { value: 'other', label: '3. Khác' },
                  ]}
                  onChange={(v) => setReferralSource(v as 'medical_agency' | 'self' | 'other')}
                />
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">
                  Vào viện do bệnh này lần thứ
                </label>
                <input
                  type="number"
                  min={1}
                  value={visitNumber}
                  onChange={(e) => setVisitNumber(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
                />
              </div>
            </div>
          </div>

          <div className="space-y-3">
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-700">
                Chẩn đoán bệnh chính <span className="text-red-500">*</span>
              </label>
              <input
                type="text"
                value={diagnosis}
                onChange={(e) => setDiagnosis(e.target.value)}
                placeholder="VD: Viêm phổi cộng đồng / Viêm dạ dày cấp..."
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">
                  Lý do vào viện
                </label>
                <input
                  type="text"
                  value={chiefComplaint}
                  onChange={(e) => setChiefComplaint(e.target.value)}
                  placeholder="VD: Sốt cao, ho đờm 3 ngày"
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">
                  Bệnh kèm theo
                </label>
                <input
                  type="text"
                  value={comorbidities}
                  onChange={(e) => setComorbidities(e.target.value)}
                  placeholder="VD: Tăng huyết áp"
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                />
              </div>
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-slate-700">
                Phương pháp / Phác đồ điều trị
              </label>
              <textarea
                rows={2}
                value={treatmentPlan}
                onChange={(e) => setTreatmentPlan(e.target.value)}
                placeholder="Kháng sinh, bù dịch, theo dõi chỉ số sinh tồn..."
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-slate-700">
                Ghi chú lâm sàng
              </label>
              <textarea
                rows={2}
                value={clinicalNotes}
                onChange={(e) => setClinicalNotes(e.target.value)}
                placeholder="Ghi chú thêm của bác sĩ điều trị..."
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>
          </div>

          {isEditing && (
            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 space-y-3">
              <div className="text-xs font-semibold uppercase tracking-wide text-slate-700">
                18–19. Tình trạng ra viện (nếu đã kết thúc đợt điều trị)
              </div>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-700">
                    Ngày ra viện
                  </label>
                  <input
                    type="datetime-local"
                    value={dischargedAt.slice(0, 16)}
                    onChange={(e) => setDischargedAt(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs"
                  />
                </div>
                <div>
                  <label htmlFor="mr-dis" className="mb-1 block text-xs font-medium text-slate-700">
                    Hình thức
                  </label>
                  <Select
                    id="mr-dis"
                    placeholder="Chưa ra viện"
                    value={dischargeStatus}
                    options={[
                      { value: 'discharged', label: '1. Ra viện' },
                      { value: 'requested', label: '2. Xin về' },
                      { value: 'absconded', label: '3. Bỏ về' },
                      { value: 'referred_home', label: '4. Đưa về' },
                    ]}
                    onChange={setDischargeStatus}
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-700">
                    Tổng số ngày ĐTr
                  </label>
                  <input
                    type="number"
                    min={1}
                    value={totalDays}
                    onChange={(e) => setTotalDays(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
                  />
                </div>
              </div>
            </div>
          )}

          {errorMsg && (
            <p className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">
              {errorMsg}
            </p>
          )}

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-600 hover:bg-slate-50"
            >
              Hủy
            </button>
            <button
              type="submit"
              disabled={saveMutation.isPending}
              className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-5 py-2 text-sm font-semibold text-white hover:bg-teal-700 disabled:opacity-50"
            >
              <CheckCircle size={16} weight="fill" />
              {saveMutation.isPending ? 'Đang lưu...' : isEditing ? 'Cập nhật' : 'Lưu Bệnh án'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
