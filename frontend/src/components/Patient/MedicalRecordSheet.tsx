import { type FC } from 'react';
import { PencilSimple, Printer, X } from '@phosphor-icons/react';

export interface PatientDetailRecord {
  id: string;
  fullName: string;
  dob: string;
  phone?: string | null;
  sex: 'M' | 'F' | 'O';
  bloodType?: string | null;
  occupation?: string | null;
  ethnicity?: string | null;
  nationality?: string | null;
  address?: string | null;
  workplace?: string | null;
  insuranceCategory?: 'bhyt' | 'fee' | 'free' | 'other' | null;
  insuranceExpiry?: string | null;
  insuranceNumber?: string | null;
  emergencyContact?: string | null;
  emergencyPhone?: string | null;
}

export interface MedicalRecordItem {
  id: string;
  patientId: string;
  createdByStaffId?: string | null;
  createdByStaffName?: string | null;
  recordType: string;
  healthAuthority?: string | null;
  hospitalName?: string | null;
  department?: string | null;
  bedNumber?: string | null;
  archiveNumber?: string | null;
  medicalCode?: string | null;
  admittedAt: string;
  directEntry?: 'emergency' | 'kkb' | 'ward' | null;
  referralSource?: 'medical_agency' | 'self' | 'other' | null;
  visitNumberForDisease?: number | null;
  admittedDepartment?: string | null;
  admittedDeptAt?: string | null;
  deptDays?: number | null;
  deptTransfers?: string | null;
  hospitalTransferType?: 'upper' | 'lower' | 'specialist' | null;
  hospitalTransferDest?: string | null;
  dischargedAt?: string | null;
  dischargeStatus?: 'discharged' | 'requested' | 'absconded' | 'referred_home' | null;
  totalTreatmentDays?: number | null;
  chiefComplaint?: string | null;
  diagnosis: string;
  comorbidities?: string | null;
  treatmentPlan?: string | null;
  clinicalNotes?: string | null;
  status: 'active' | 'discharged';
  createdAt?: string | number;
}

interface MedicalRecordSheetProps {
  patient: PatientDetailRecord;
  record: MedicalRecordItem;
  onEdit: () => void;
  onClose: () => void;
}

function calcAge(dob?: string): string {
  if (!dob) return '—';
  const birth = new Date(dob);
  if (Number.isNaN(birth.getTime())) return '—';
  const now = new Date();
  let age = now.getFullYear() - birth.getFullYear();
  const m = now.getMonth() - birth.getMonth();
  if (m < 0 || (m === 0 && now.getDate() < birth.getDate())) age -= 1;
  return age >= 0 && age < 130 ? String(age) : '—';
}

function formatDateText(raw?: string | null): string {
  if (!raw) return '..../..../........';
  const d = new Date(raw);
  if (Number.isNaN(d.getTime())) return raw;
  return d.toLocaleString('vi-VN');
}

function CheckBox({ checked, label }: { checked: boolean; label: string }) {
  return (
    <span className="inline-flex items-center gap-1 mr-3">
      <span>{label}</span>
      <span className="inline-flex size-4 items-center justify-center border border-slate-800 text-[11px] font-bold leading-none">
        {checked ? 'X' : ''}
      </span>
    </span>
  );
}

export const MedicalRecordSheet: FC<MedicalRecordSheetProps> = ({
  patient,
  record,
  onEdit,
  onClose,
}) => {
  return (
    <div
      role="dialog"
      aria-modal="true"
      className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-slate-900/60 p-4 backdrop-blur-sm"
    >
      <div className="my-4 w-full max-w-4xl rounded-xl bg-white shadow-2xl">
        {/* Toolbar (hidden when printing) */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-6 py-3.5 print:hidden">
          <div className="text-sm font-semibold text-slate-800">
            Xem Bệnh án theo mẫu Bộ Y tế (MS: 01/BV-01)
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onEdit}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <PencilSimple size={14} />
              Cập nhật bệnh án
            </button>
            <button
              type="button"
              onClick={() => window.print()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-teal-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-teal-700"
            >
              <Printer size={14} />
              In bệnh án
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Đóng"
              className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
            >
              <X size={18} />
            </button>
          </div>
        </div>

        {/* Printable MS: 01/BV-01 Sheet */}
        <div className="p-6 text-[13px] leading-relaxed text-slate-900 sm:p-8 font-serif">
          {/* Header */}
          <div className="grid grid-cols-1 gap-4 border-b border-slate-300 pb-4 sm:grid-cols-12">
            <div className="sm:col-span-4 space-y-0.5 text-xs">
              <div>
                Sở Y tế: <span className="font-semibold">{record.healthAuthority || '........................'}</span>
              </div>
              <div>
                Bệnh viện: <span className="font-semibold">{record.hospitalName || 'Bệnh viện Đa khoa EMR'}</span>
              </div>
              <div>
                Khoa: <span className="font-semibold">{record.department || '..........'}</span>{' '}
                Giường: <span className="font-semibold">{record.bedNumber || '......'}</span>
              </div>
            </div>

            <div className="sm:col-span-4 text-center">
              <h2 className="text-lg font-bold uppercase tracking-wide">
                {record.recordType || 'BỆNH ÁN NỘI KHOA'}
              </h2>
              <div className="mt-1 text-[11px] italic text-slate-600">
                (Xác thực lập bởi: {record.createdByStaffName || 'Bác sĩ trực'})
              </div>
            </div>

            <div className="sm:col-span-4 space-y-0.5 text-xs sm:text-right">
              <div className="font-semibold">MS: 01/BV-01</div>
              <div>
                Số lưu trữ: <span className="font-mono font-semibold">{record.archiveNumber || record.id.slice(0, 8).toUpperCase()}</span>
              </div>
              <div>
                Mã YT: <span className="font-mono font-semibold">{record.medicalCode || patient.id.slice(0, 10).toUpperCase()}</span>
              </div>
            </div>
          </div>

          {/* Section I: Hành chính */}
          <div className="mt-4">
            <h3 className="mb-2 font-sans text-sm font-bold uppercase text-slate-900">
              I. HÀNH CHÍNH:
            </h3>
            <div className="grid grid-cols-1 gap-x-6 gap-y-1.5 sm:grid-cols-12">
              <div className="sm:col-span-7">
                1. Họ và tên <em>(In hoa)</em>:{' '}
                <span className="font-bold uppercase">{patient.fullName}</span>
              </div>
              <div className="sm:col-span-5">
                2. Sinh ngày: <span className="font-semibold">{patient.dob}</span> &nbsp;|&nbsp; Tuổi:{' '}
                <span className="inline-block border border-slate-800 px-1.5 font-semibold">
                  {calcAge(patient.dob)}
                </span>
              </div>

              <div className="sm:col-span-6">
                3. Giới:{' '}
                <CheckBox checked={patient.sex === 'M'} label="1. Nam" />
                <CheckBox checked={patient.sex === 'F'} label="2. Nữ" />
                {patient.sex === 'O' && <CheckBox checked label="Khác" />}
              </div>
              <div className="sm:col-span-6">
                4. Nghề nghiệp: <span className="font-semibold">{patient.occupation || '........................'}</span>
              </div>

              <div className="sm:col-span-6">
                5. Dân tộc: <span className="font-semibold">{patient.ethnicity || '............'}</span>
              </div>
              <div className="sm:col-span-6">
                6. Ngoại kiều / Quốc tịch: <span className="font-semibold">{patient.nationality || 'Việt Nam'}</span>
              </div>

              <div className="sm:col-span-12">
                7. Địa chỉ: <span className="font-semibold">{patient.address || '..................................................................................'}</span>
              </div>

              <div className="sm:col-span-6">
                8. Nơi làm việc: <span className="font-semibold">{patient.workplace || '........................'}</span>
              </div>
              <div className="sm:col-span-6">
                9. Đối tượng:{' '}
                <CheckBox checked={patient.insuranceCategory === 'bhyt'} label="1.BHYT" />
                <CheckBox checked={patient.insuranceCategory === 'fee'} label="2.Thu phí" />
                <CheckBox checked={patient.insuranceCategory === 'free'} label="3.Miễn" />
                <CheckBox checked={patient.insuranceCategory === 'other'} label="4.Khác" />
              </div>

              <div className="sm:col-span-6">
                10. BHYT giá trị đến ngày:{' '}
                <span className="font-semibold">{patient.insuranceExpiry || '..../..../........'}</span>
              </div>
              <div className="sm:col-span-6">
                Số thẻ BHYT:{' '}
                <span className="inline-block border border-slate-800 px-2 font-mono text-xs font-semibold">
                  {patient.insuranceNumber || '—'}
                </span>
              </div>

              <div className="sm:col-span-8">
                11. Họ tên, địa chỉ người nhà khi cần báo tin:{' '}
                <span className="font-semibold">{patient.emergencyContact || '........................................'}</span>
              </div>
              <div className="sm:col-span-4">
                Điện thoại số: <span className="font-semibold">{patient.emergencyPhone || patient.phone || '............'}</span>
              </div>
            </div>
          </div>

          {/* Section II: Quản lý người bệnh */}
          <div className="mt-5">
            <h3 className="mb-2 font-sans text-sm font-bold uppercase text-slate-900">
              II. QUẢN LÝ NGƯỜI BỆNH
            </h3>
            <div className="grid grid-cols-1 border border-slate-800 sm:grid-cols-2">
              {/* Left column: 12, 13, 15, 16 */}
              <div className="border-b border-slate-800 p-2.5 sm:border-b-0 sm:border-r space-y-2">
                <div>
                  12. Vào viện: <span className="font-semibold">{formatDateText(record.admittedAt)}</span>
                </div>
                <div>
                  13. Trực tiếp vào:{' '}
                  <CheckBox checked={record.directEntry === 'emergency'} label="1.Cấp cứu" />
                  <CheckBox checked={record.directEntry === 'kkb'} label="2.KKB" />
                  <CheckBox checked={record.directEntry === 'ward'} label="3.Khoa ĐTr" />
                </div>
                <div className="border-t border-slate-300 pt-2">
                  <div>
                    15. Vào khoa: <span className="font-semibold">{record.admittedDepartment || record.department || '..........'}</span>{' '}
                    &nbsp; Số ngày ĐTr:{' '}
                    <span className="inline-block border border-slate-800 px-1.5 font-semibold">
                      {record.deptDays ?? '—'}
                    </span>
                  </div>
                  <div className="text-xs text-slate-600">
                    Lúc: {formatDateText(record.admittedDeptAt)}
                  </div>
                </div>
                <div className="border-t border-slate-300 pt-2">
                  16. Chuyển khoa:{' '}
                  <span className="font-semibold">{record.deptTransfers || 'Không'}</span>
                </div>
              </div>

              {/* Right column: 14, 17, 18, 19 */}
              <div className="p-2.5 space-y-2">
                <div>
                  14. Nơi giới thiệu:{' '}
                  <CheckBox checked={record.referralSource === 'medical_agency'} label="1.Cơ quan y tế" />
                  <CheckBox checked={record.referralSource === 'self'} label="2.Tự đến" />
                  <CheckBox checked={record.referralSource === 'other'} label="3.Khác" />
                  <div className="mt-1">
                    - Vào viện do bệnh này lần thứ:{' '}
                    <span className="inline-block border border-slate-800 px-1.5 font-semibold">
                      {record.visitNumberForDisease ?? 1}
                    </span>
                  </div>
                </div>
                <div className="border-t border-slate-300 pt-2">
                  17. Chuyển viện:{' '}
                  <CheckBox checked={record.hospitalTransferType === 'upper'} label="1.Tuyến trên" />
                  <CheckBox checked={record.hospitalTransferType === 'lower'} label="2.Tuyến dưới" />
                  <CheckBox checked={record.hospitalTransferType === 'specialist'} label="3.CK" />
                  <div>
                    - Chuyển đến: <span className="font-semibold">{record.hospitalTransferDest || '............'}</span>
                  </div>
                </div>
                <div className="border-t border-slate-300 pt-2">
                  <div>
                    18. Ra viện: <span className="font-semibold">{record.dischargedAt ? formatDateText(record.dischargedAt) : 'Chưa ra viện'}</span>
                  </div>
                  <div className="mt-1">
                    <CheckBox checked={record.dischargeStatus === 'discharged'} label="1.Ra viện" />
                    <CheckBox checked={record.dischargeStatus === 'requested'} label="2.Xin về" />
                    <CheckBox checked={record.dischargeStatus === 'absconded'} label="3.Bỏ về" />
                    <CheckBox checked={record.dischargeStatus === 'referred_home'} label="4.Đưa về" />
                  </div>
                  <div className="mt-1.5">
                    19. Tổng số ngày điều trị:{' '}
                    <span className="inline-block border border-slate-800 px-2 font-semibold">
                      {record.totalTreatmentDays ?? '—'}
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Section III: Chẩn đoán & Điều trị */}
          <div className="mt-5">
            <h3 className="mb-2 font-sans text-sm font-bold uppercase text-slate-900">
              III. THÔNG TIN CHẨN ĐOÁN &amp; ĐIỀU TRỊ
            </h3>
            <div className="space-y-2 border border-slate-800 p-3">
              <div>
                <span className="font-semibold">Lý do vào viện:</span>{' '}
                {record.chiefComplaint || '—'}
              </div>
              <div>
                <span className="font-semibold">Chẩn đoán bệnh chính:</span>{' '}
                <span className="font-bold text-slate-950">{record.diagnosis}</span>
              </div>
              <div>
                <span className="font-semibold">Bệnh kèm theo:</span>{' '}
                {record.comorbidities || 'Không'}
              </div>
              <div>
                <span className="font-semibold">Phương pháp / Phác đồ điều trị:</span>{' '}
                {record.treatmentPlan || '—'}
              </div>
              <div>
                <span className="font-semibold">Ghi chú lâm sàng:</span>{' '}
                {record.clinicalNotes || '—'}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
