import { sqliteTable, text, integer, blob, real, index } from 'drizzle-orm/sqlite-core';
import { relations } from 'drizzle-orm';

// ═══════════════════════════════════════════════════════════════════════════════
// BIOMETRIC STAFF AUTHENTICATION + PATIENT EMR DOMAIN — Tables
//
// Authorized medical staff (doctor / nurse / admin) must authenticate via
// face recognition + passive liveness before accessing protected EMR records.
// ═══════════════════════════════════════════════════════════════════════════════

// ─── Staff (Authorized EMR Operators) ─────────────────────────────────────────
export const staff = sqliteTable(
  'staff',
  {
    id: text('id').primaryKey(), // UUID
    fullName: text('full_name').notNull(),
    role: text('role', { enum: ['doctor', 'nurse', 'admin'] }).notNull(),
    department: text('department').notNull(),
    licenseNumber: text('license_number'),
    status: text('status', { enum: ['active', 'suspended'] })
      .default('active')
      .notNull(),
    createdAt: integer('created_at', { mode: 'timestamp_ms' }).$defaultFn(
      () => new Date()
    ),
    updatedAt: integer('updated_at', { mode: 'timestamp_ms' }).$defaultFn(
      () => new Date()
    ),
  },
  (table) => ({
    statusIdx: index('staff_status_idx').on(table.status),
    roleIdx: index('staff_role_idx').on(table.role),
  })
);

export const staffRelations = relations(staff, ({ many }) => ({
  embeddings: many(staffEmbeddings),
}));

// ─── Staff Face Embeddings ────────────────────────────────────────────────────
//
// `embedding_vector` holds the raw 2048 bytes of a 512-d float32 vector.
export const staffEmbeddings = sqliteTable(
  'staff_embeddings',
  {
    id: text('id').primaryKey(),
    staffId: text('staff_id')
      .notNull()
      .references(() => staff.id, { onDelete: 'cascade' }),
    embeddingVector: blob('embedding_vector', { mode: 'buffer' }).notNull(),
    captureQuality: real('capture_quality').default(0.0),
    createdAt: integer('created_at', { mode: 'timestamp_ms' }).$defaultFn(
      () => new Date()
    ),
  },
  (table) => ({
    staffIdIdx: index('staff_embeddings_staff_id_idx').on(table.staffId),
  })
);

export const staffEmbeddingsRelations = relations(
  staffEmbeddings,
  ({ one }) => ({
    staff: one(staff, {
      fields: [staffEmbeddings.staffId],
      references: [staff.id],
    }),
  })
);

// ─── Biometric Access Audit Logs ──────────────────────────────────────────────
export const auditLogs = sqliteTable(
  'audit_logs',
  {
    id: text('id').primaryKey(),
    staffId: text('staff_id'),
    staffName: text('staff_name'),
    action: text('action').notNull(), // e.g. 'staff_login', 'staff_bootstrap', 'staff_enroll', 'patient_scan'
    outcome: text('outcome', { enum: ['granted', 'denied'] }).notNull(),
    detail: text('detail'),
    createdAt: integer('created_at', { mode: 'timestamp_ms' }).$defaultFn(
      () => new Date()
    ),
  },
  (table) => ({
    createdAtIdx: index('audit_logs_created_at_idx').on(table.createdAt),
  })
);

// ─── Patients (Hành chính cố định + Danh tính sinh trắc học) ──────────────────
export const patients = sqliteTable(
  'patients',
  {
    id: text('id').primaryKey(), // provided by caller (UUID)
    fullName: text('full_name').notNull(),
    dob: text('dob').notNull(),
    phone: text('phone'),
    sex: text('sex', { enum: ['M', 'F', 'O'] }).notNull(),
    bloodType: text('blood_type'),
    // Extended Vietnamese EMR Administrative Fields (Phần I - MS: 01/BV-01)
    occupation: text('occupation'),
    ethnicity: text('ethnicity'),
    nationality: text('nationality'),
    address: text('address'),
    workplace: text('workplace'),
    insuranceCategory: text('insurance_category', {
      enum: ['bhyt', 'fee', 'free', 'other'],
    }),
    insuranceExpiry: text('insurance_expiry'),
    insuranceNumber: text('insurance_number'),
    emergencyContact: text('emergency_contact'),
    emergencyPhone: text('emergency_phone'),
    consentTimestamp: integer('consent_timestamp', {
      mode: 'timestamp_ms',
    }).notNull(),
    status: text('status', { enum: ['active', 'deleted'] })
      .default('active')
      .notNull(),
    createdAt: integer('created_at', { mode: 'timestamp_ms' }).$defaultFn(
      () => new Date()
    ),
    updatedAt: integer('updated_at', { mode: 'timestamp_ms' }).$defaultFn(
      () => new Date()
    ),
  },
  (table) => ({
    statusIdx: index('patients_status_idx').on(table.status),
    nameIdx: index('patients_full_name_idx').on(table.fullName),
  })
);

export const patientsRelations = relations(patients, ({ many }) => ({
  embeddings: many(faceEmbeddings),
  medicalRecords: many(medicalRecords),
}));

// ─── Medical Records (1 Bệnh nhân -> N Bệnh án / Lần khám - MS: 01/BV-01) ────
export const medicalRecords = sqliteTable(
  'medical_records',
  {
    id: text('id').primaryKey(),
    patientId: text('patient_id')
      .notNull()
      .references(() => patients.id, { onDelete: 'cascade' }),
    createdByStaffId: text('created_by_staff_id'),
    createdByStaffName: text('created_by_staff_name'),
    // Header metadata
    recordType: text('record_type').default('Bệnh án Nội khoa').notNull(),
    healthAuthority: text('health_authority'),
    hospitalName: text('hospital_name'),
    department: text('department'),
    bedNumber: text('bed_number'),
    archiveNumber: text('archive_number'),
    medicalCode: text('medical_code'),
    // Phần II: Quản lý người bệnh (12..19)
    admittedAt: text('admitted_at').notNull(),
    directEntry: text('direct_entry', {
      enum: ['emergency', 'kkb', 'ward'],
    }).default('kkb'),
    referralSource: text('referral_source', {
      enum: ['medical_agency', 'self', 'other'],
    }).default('self'),
    visitNumberForDisease: integer('visit_number_for_disease').default(1),
    admittedDepartment: text('admitted_department'),
    admittedDeptAt: text('admitted_dept_at'),
    deptDays: integer('dept_days'),
    deptTransfers: text('dept_transfers'),
    hospitalTransferType: text('hospital_transfer_type', {
      enum: ['upper', 'lower', 'specialist'],
    }),
    hospitalTransferDest: text('hospital_transfer_dest'),
    dischargedAt: text('discharged_at'),
    dischargeStatus: text('discharge_status', {
      enum: ['discharged', 'requested', 'absconded', 'referred_home'],
    }),
    totalTreatmentDays: integer('total_treatment_days'),
    // Phần III: Lâm sàng & Chẩn đoán
    chiefComplaint: text('chief_complaint'),
    diagnosis: text('diagnosis').notNull(),
    comorbidities: text('comorbidities'),
    treatmentPlan: text('treatment_plan'),
    clinicalNotes: text('clinical_notes'),
    status: text('status', { enum: ['active', 'discharged'] })
      .default('active')
      .notNull(),
    createdAt: integer('created_at', { mode: 'timestamp_ms' }).$defaultFn(
      () => new Date()
    ),
    updatedAt: integer('updated_at', { mode: 'timestamp_ms' }).$defaultFn(
      () => new Date()
    ),
  },
  (table) => ({
    patientIdIdx: index('medical_records_patient_id_idx').on(table.patientId),
    createdAtIdx: index('medical_records_created_at_idx').on(table.createdAt),
  })
);

export const medicalRecordsRelations = relations(medicalRecords, ({ one }) => ({
  patient: one(patients, {
    fields: [medicalRecords.patientId],
    references: [patients.id],
  }),
}));

// ─── Face Embeddings ─────────────────────────────────────────────────────────
//
// `embedding_vector` holds the raw 2048 bytes of a 512-d float32 vector.
// The blob is stored as-is: there is no application-layer encryption.
export const faceEmbeddings = sqliteTable(
  'face_embeddings',
  {
    id: text('id').primaryKey(), // provided by caller (UUID)
    patientId: text('patient_id')
      .notNull()
      .references(() => patients.id, { onDelete: 'cascade' }),
    embeddingVector: blob('embedding_vector', { mode: 'buffer' }).notNull(), // raw Float32Array bytes
    captureQuality: real('capture_quality').default(0.0),
    createdAt: integer('created_at', { mode: 'timestamp_ms' }).$defaultFn(
      () => new Date()
    ),
  },
  (table) => ({
    patientIdIdx: index('embeddings_patient_id_idx').on(table.patientId),
  })
);

export const faceEmbeddingsRelations = relations(
  faceEmbeddings,
  ({ one }) => ({
    patient: one(patients, {
      fields: [faceEmbeddings.patientId],
      references: [patients.id],
    }),
  })
);

// ─── Config ──────────────────────────────────────────────────────────────────
export const config = sqliteTable('config', {
  key: text('key').primaryKey(),
  value: text('value').notNull(),
  updatedAt: integer('updated_at', { mode: 'timestamp_ms' }).$defaultFn(
    () => new Date()
  ),
});

// ═══════════════════════════════════════════════════════════════════════════════
// Type Exports
// ═══════════════════════════════════════════════════════════════════════════════

export type Staff = typeof staff.$inferSelect;
export type NewStaff = typeof staff.$inferInsert;
export type StaffEmbedding = typeof staffEmbeddings.$inferSelect;
export type NewStaffEmbedding = typeof staffEmbeddings.$inferInsert;
export type AuditLog = typeof auditLogs.$inferSelect;
export type NewAuditLog = typeof auditLogs.$inferInsert;
export type Patient = typeof patients.$inferSelect;
export type NewPatient = typeof patients.$inferInsert;
export type MedicalRecord = typeof medicalRecords.$inferSelect;
export type NewMedicalRecord = typeof medicalRecords.$inferInsert;
export type FaceEmbedding = typeof faceEmbeddings.$inferSelect;
export type NewFaceEmbedding = typeof faceEmbeddings.$inferInsert;
export type Config = typeof config.$inferSelect;
export type NewConfig = typeof config.$inferInsert;