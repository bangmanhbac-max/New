import { drizzle } from 'drizzle-orm/bun-sqlite';
import { Database } from 'bun:sqlite';
import * as schema from './schema';
import { dirname, isAbsolute, resolve } from 'path';
import { fileURLToPath } from 'url';

/**
 * Resolve the SQLite path.
 *
 * `DATABASE_URL` comes from the repository-root `.env`, which bun loads no
 * matter which directory the process was launched from. A relative
 * `sqlite://./db/emr.db` would therefore resolve against the *cwd* and break
 * when the server is started from the repo root instead of `backend/`.
 *
 * Relative paths are anchored to the `backend/` package root — two levels up
 * from this file (`src/db/index.ts`) — so `./db/emr.db` always means
 * `backend/db/emr.db` no matter the working directory. Absolute paths are
 * used verbatim.
 */
const backendRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');

const configured = process.env.DATABASE_URL?.replace('sqlite://', '') ?? './db/emr.db';
const dbPath = isAbsolute(configured)
  ? configured
  : resolve(backendRoot, configured);

const sqlite = new Database(dbPath);

// Ensure biometric staff auth & audit tables exist even on an existing
// database file that hasn't run `db:migrate:run` yet.
sqlite.exec(`
  PRAGMA foreign_keys = ON;
  CREATE TABLE IF NOT EXISTS staff (
    id TEXT PRIMARY KEY NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('doctor', 'nurse', 'admin')),
    department TEXT NOT NULL,
    license_number TEXT,
    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active', 'suspended')),
    created_at INTEGER,
    updated_at INTEGER
  );
  CREATE INDEX IF NOT EXISTS staff_status_idx ON staff (status);
  CREATE INDEX IF NOT EXISTS staff_role_idx ON staff (role);
  CREATE TABLE IF NOT EXISTS staff_embeddings (
    id TEXT PRIMARY KEY NOT NULL,
    staff_id TEXT NOT NULL REFERENCES staff(id) ON DELETE CASCADE,
    embedding_vector BLOB NOT NULL,
    capture_quality REAL DEFAULT 0.0,
    created_at INTEGER
  );
  CREATE INDEX IF NOT EXISTS staff_embeddings_staff_id_idx ON staff_embeddings (staff_id);
  CREATE TABLE IF NOT EXISTS audit_logs (
    id TEXT PRIMARY KEY NOT NULL,
    staff_id TEXT,
    staff_name TEXT,
    action TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK(outcome IN ('granted', 'denied')),
    detail TEXT,
    created_at INTEGER
  );
  CREATE INDEX IF NOT EXISTS audit_logs_created_at_idx ON audit_logs (created_at);
  CREATE TABLE IF NOT EXISTS medical_records (
    id TEXT PRIMARY KEY NOT NULL,
    patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    created_by_staff_id TEXT,
    created_by_staff_name TEXT,
    record_type TEXT NOT NULL DEFAULT 'Bệnh án Nội khoa',
    health_authority TEXT,
    hospital_name TEXT,
    department TEXT,
    bed_number TEXT,
    archive_number TEXT,
    medical_code TEXT,
    admitted_at TEXT NOT NULL,
    direct_entry TEXT DEFAULT 'kkb',
    referral_source TEXT DEFAULT 'self',
    visit_number_for_disease INTEGER DEFAULT 1,
    admitted_department TEXT,
    admitted_dept_at TEXT,
    dept_days INTEGER,
    dept_transfers TEXT,
    hospital_transfer_type TEXT,
    hospital_transfer_dest TEXT,
    discharged_at TEXT,
    discharge_status TEXT,
    total_treatment_days INTEGER,
    chief_complaint TEXT,
    diagnosis TEXT NOT NULL,
    comorbidities TEXT,
    treatment_plan TEXT,
    clinical_notes TEXT,
    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active', 'discharged')),
    created_at INTEGER,
    updated_at INTEGER
  );
  CREATE INDEX IF NOT EXISTS medical_records_patient_id_idx ON medical_records (patient_id);
  CREATE INDEX IF NOT EXISTS medical_records_created_at_idx ON medical_records (created_at);
`);

// Safely add new MS 01/BV-01 administrative columns to existing `patients` table
const existingPatientCols = new Set(
  (sqlite.query('PRAGMA table_info(patients)').all() as Array<{ name: string }>).map(
    (col) => col.name,
  ),
);
const extraPatientColumns: Array<[string, string]> = [
  ['occupation', 'TEXT'],
  ['ethnicity', 'TEXT'],
  ['nationality', 'TEXT'],
  ['address', 'TEXT'],
  ['workplace', 'TEXT'],
  ['insurance_category', 'TEXT'],
  ['insurance_expiry', 'TEXT'],
  ['insurance_number', 'TEXT'],
  ['emergency_contact', 'TEXT'],
  ['emergency_phone', 'TEXT'],
];
for (const [colName, colType] of extraPatientColumns) {
  if (!existingPatientCols.has(colName)) {
    sqlite.exec(`ALTER TABLE patients ADD COLUMN ${colName} ${colType};`);
  }
}

export const db = drizzle(sqlite, { schema });

export { schema };
export type AppDatabase = typeof db;
