import { type FC, useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { api } from '@/lib/api';
import { patientSchema, type PatientFormData } from '@/lib/schemas';
import { Select } from '@/components/Common/Select';
import { DatePicker } from '@/components/Common/DatePicker';

const SEX_OPTIONS = [
  { value: 'M', label: 'Nam (Male)' },
  { value: 'F', label: 'Nữ (Female)' },
  { value: 'O', label: 'Khác (Other)' },
];

const INSURANCE_OPTIONS = [
  { value: 'bhyt', label: '1. BHYT' },
  { value: 'fee', label: '2. Thu phí' },
  { value: 'free', label: '3. Miễn' },
  { value: 'other', label: '4. Khác' },
];

interface PatientFormProps {
  patient?: Record<string, unknown>;
  onSuccess: (data: Record<string, unknown>) => void;
  onCancel?: () => void;
  isWizard?: boolean;
  /**
   * Pre-fills the form when there is no `patient` to edit. Used by the
   * registration wizard so that going Back from a later step restores the
   * demographics already collected instead of showing an empty form.
   */
  initialValues?: Record<string, unknown>;
}

export const PatientForm: FC<PatientFormProps> = ({
  patient,
  onSuccess,
  onCancel,
  isWizard,
  initialValues,
}) => {
  const [form, setForm] = useState<Partial<PatientFormData>>(() =>
    seedForm(patient, initialValues),
  );
  const [errors, setErrors] = useState<Partial<Record<keyof PatientFormData, string>>>({});

  const createMutation = useMutation({
    mutationFn: async (data: Record<string, unknown>) => {
      const res = await api.post('/patients', data);
      return res.data;
    },
  });

  const updateMutation = useMutation({
    mutationFn: async (data: Record<string, unknown>) => {
      const res = await api.put(`/patients/${patient?.id}`, data);
      return res.data;
    },
  });

  const validate = (): boolean => {
    const targetForm = patient ? { ...form, consent: true } : form;
    const result = patientSchema.safeParse(targetForm);
    if (!result.success) {
      const e: Partial<Record<keyof PatientFormData, string>> = {};
      for (const issue of result.error.issues) {
        const key = issue.path[0] as keyof PatientFormData;
        e[key] = issue.message;
      }
      setErrors(e);
      return false;
    }
    setErrors({});
    return true;
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!validate()) return;
    if (patient) {
      updateMutation.mutate(form as Record<string, unknown>, { onSuccess });
    } else {
      if (!isWizard) {
        createMutation.mutate(form as Record<string, unknown>, { onSuccess });
      } else {
        onSuccess(form as Record<string, unknown>);
      }
    }
  };

  const field = (
    key: keyof PatientFormData,
    label: string,
    type = 'text',
    placeholder = '',
    required = false,
  ) => {
    const invalid = !!errors[key];
    return (
      <div>
        <label
          htmlFor={key}
          className="mb-1.5 block text-[0.8125rem] font-medium text-slate-700"
        >
          {label}
          {required && <span className="ml-0.5 text-red-500">*</span>}
        </label>
        {type === 'select' ? (
          <Select
            id={key}
            placeholder="Select..."
            value={(form[key] as string) ?? ''}
            options={key === 'insuranceCategory' ? INSURANCE_OPTIONS : SEX_OPTIONS}
            invalid={invalid}
            onChange={(value) => setForm((f) => ({ ...f, [key]: value }))}
          />
        ) : type === 'date' ? (
          <DatePicker
            id={key}
            placeholder="Select date..."
            value={(form[key] as string) ?? ''}
            invalid={invalid}
            onChange={(value) => setForm((f) => ({ ...f, [key]: value }))}
          />
        ) : (
          <input
            id={key}
            type={type}
            placeholder={placeholder}
            value={(form[key] as string) ?? ''}
            onChange={(e) => setForm((f) => ({ ...f, [key]: e.target.value }))}
            className={inputClass(invalid)}
          />
        )}
        {errors[key] && (
          <p className="mt-1 text-xs font-medium text-red-600">{errors[key]}</p>
        )}
      </div>
    );
  };

  const isPending = createMutation.isPending || updateMutation.isPending;

  return (
    <form onSubmit={handleSubmit} className="flex flex-col gap-4">
      {field('fullName', 'Full Name', 'text', 'Nguyen Van A', true)}
      {field('dob', 'Date of Birth', 'date', '', true)}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {field('sex', 'Giới tính / Sex', 'select', '', true)}
        {field('bloodType', 'Nhóm máu / Blood Type', 'text', 'O+, A-...')}
      </div>
      {field('phone', 'Số điện thoại / Phone', 'tel', '09...')}

      <details className="rounded-xl border border-slate-200 bg-slate-50/70 p-4" open={Boolean(patient)}>
        <summary className="cursor-pointer text-sm font-semibold text-slate-800">
          I. Thông tin Hành chính bổ sung (Mẫu MS: 01/BV-01)
        </summary>
        <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
          {field('occupation', '4. Nghề nghiệp', 'text', 'Kỹ sư, Sinh viên...')}
          {field('ethnicity', '5. Dân tộc', 'text', 'Kinh')}
          {field('nationality', '6. Ngoại kiều / Quốc tịch', 'text', 'Việt Nam')}
          {field('workplace', '8. Nơi làm việc', 'text', 'Cơ quan / Trường học')}
          <div className="sm:col-span-2">
            {field('address', '7. Địa chỉ (Số nhà, Phường/Xã, Quận/Huyện, Tỉnh/TP)', 'text', 'Số ..., Phường ..., Quận ..., Hà Nội')}
          </div>
          {field('insuranceCategory', '9. Đối tượng', 'select', '')}
          {field('insuranceNumber', '10. Số thẻ BHYT', 'text', 'DN 4 01 ...')}
          {field('insuranceExpiry', 'BHYT giá trị đến ngày', 'date', '')}
          {field('emergencyPhone', 'SĐT người nhà báo tin', 'tel', '09...')}
          <div className="sm:col-span-2">
            {field('emergencyContact', '11. Họ tên, địa chỉ người nhà khi cần báo tin', 'text', 'Họ tên & địa chỉ người thân')}
          </div>
        </div>
      </details>

      {!patient && (
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
          <label className="flex cursor-pointer items-start gap-3">
            <input
              type="checkbox"
              checked={form.consent ?? false}
              onChange={(e) => setForm((f) => ({ ...f, consent: e.target.checked }))}
              className="mt-0.5 size-4 shrink-0 accent-teal-600"
            />
            <span className="text-sm leading-relaxed text-slate-600">
              I confirm that the patient has given informed consent for their
              facial data to be captured and stored for identification purposes.
              Their data will be handled in accordance with applicable data
              protection regulations.
            </span>
          </label>
          {errors.consent && (
            <p className="mt-2 text-xs font-medium text-red-600">{errors.consent}</p>
          )}
        </div>
      )}

      <div className="flex gap-2 pt-1">
        <button
          type="submit"
          disabled={isPending}
          className="inline-flex flex-1 items-center justify-center rounded-lg bg-teal-600 px-5 py-2.5 text-sm font-medium text-white shadow-sm transition-colors hover:bg-teal-700 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {isPending
            ? 'Saving...'
            : patient
              ? 'Save Changes'
              : isWizard
                ? 'Continue'
                : 'Register Patient'}
        </button>
        {onCancel && (
          <button
            type="button"
            onClick={onCancel}
            className="inline-flex items-center justify-center rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm font-medium text-slate-600 transition-colors hover:bg-slate-50"
          >
            Cancel
          </button>
        )}
      </div>
    </form>
  );
};

/**
 * Builds the form state from an edited patient, or — in the registration
 * wizard — from the demographics already collected on an earlier step.
 *
 * `patient` wins over `initialValues`: an edit form is always seeded from the
 * record on the server. Consent is never restored; it must be given
 * deliberately at the point of submitting the patient.
 */
function seedForm(
  patient?: Record<string, unknown>,
  initialValues?: Record<string, unknown>,
): Partial<PatientFormData> {
  const source = patient ?? initialValues;
  if (!source) {
    return {
      fullName: '',
      dob: '',
      phone: '',
      bloodType: '',
      occupation: '',
      ethnicity: 'Kinh',
      nationality: 'Việt Nam',
      address: '',
      workplace: '',
      insuranceCategory: 'bhyt',
      insuranceExpiry: '',
      insuranceNumber: '',
      emergencyContact: '',
      emergencyPhone: '',
      consent: false,
    };
  }
  return {
    fullName: (source.fullName as string) ?? '',
    dob: (source.dob as string) ?? '',
    phone: (source.phone as string) ?? '',
    sex: (source.sex as 'M' | 'F' | 'O') ?? undefined,
    bloodType: (source.bloodType as string) ?? '',
    occupation: (source.occupation as string) ?? '',
    ethnicity: (source.ethnicity as string) ?? '',
    nationality: (source.nationality as string) ?? '',
    address: (source.address as string) ?? '',
    workplace: (source.workplace as string) ?? '',
    insuranceCategory:
      (source.insuranceCategory as 'bhyt' | 'fee' | 'free' | 'other') ?? undefined,
    insuranceExpiry: (source.insuranceExpiry as string) ?? '',
    insuranceNumber: (source.insuranceNumber as string) ?? '',
    emergencyContact: (source.emergencyContact as string) ?? '',
    emergencyPhone: (source.emergencyPhone as string) ?? '',
    consent: false,
  };
}

function inputClass(invalid: boolean): string {
  return [
    'w-full rounded-lg border bg-white px-3 py-2.5 text-sm text-slate-900',
    'placeholder:text-slate-400 transition-colors',
    'focus:outline-none focus:ring-2',
    invalid
      ? 'border-red-300 focus:border-red-500 focus:ring-red-500/20'
      : 'border-slate-300 focus:border-teal-500 focus:ring-teal-500/20',
  ].join(' ');
}