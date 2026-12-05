import { z } from 'zod';

export const loginSchema = z.object({
  username: z.string().min(1, 'Username is required'),
  password: z.string().min(1, 'Password is required'),
});

export type LoginFormData = z.infer<typeof loginSchema>;

export const patientSchema = z.object({
  fullName: z.string().min(1, 'Full name is required').max(100),
  dob: z.string().min(1, 'Date of birth is required'),
  phone: z.string().optional(),
  sex: z.enum(['M', 'F', 'O'], {
    errorMap: () => ({ message: 'Sex is required' }),
  }),
  bloodType: z.string().optional(),
  occupation: z.string().optional(),
  ethnicity: z.string().optional(),
  nationality: z.string().optional(),
  address: z.string().optional(),
  workplace: z.string().optional(),
  insuranceCategory: z.enum(['bhyt', 'fee', 'free', 'other']).optional(),
  insuranceExpiry: z.string().optional(),
  insuranceNumber: z.string().optional(),
  emergencyContact: z.string().optional(),
  emergencyPhone: z.string().optional(),
  consent: z.boolean().refine((v) => v === true, {
    message: 'Patient consent is required',
  }),
});

export type PatientFormData = z.infer<typeof patientSchema>;

export const staffSchema = z.object({
  username: z.string().min(3, 'Username must be at least 3 characters').max(50),
  password: z.string().min(6, 'Password must be at least 6 characters'),
  role: z.enum(['admin', 'staff']),
});

export type StaffFormData = z.infer<typeof staffSchema>;

export const crossVerifySchema = z.object({
  patientId: z.string().min(1),
  secondaryId: z.string().min(1, 'Secondary ID is required'),
});

export type CrossVerifyData = z.infer<typeof crossVerifySchema>;

export const configSchema = z.object({
  recognitionThreshold: z.number().min(0).max(1),
  livenessEnabled: z.boolean(),
  multiFrameCapture: z.boolean(),
});

export type ConfigFormData = z.infer<typeof configSchema>;
