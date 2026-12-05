import { Elysia, t } from 'elysia';
import { eq, and, desc } from 'drizzle-orm';
import { db } from '../db';
import { patients, medicalRecords } from '../db/schema';
import { requireStaffAuth } from '../plugins/auth-guard.plugin';
import { recordAuditLog } from '../services/auth.service';

const recordBodySchema = t.Object({
  recordType: t.Optional(t.String()),
  healthAuthority: t.Optional(t.String()),
  hospitalName: t.Optional(t.String()),
  department: t.Optional(t.String()),
  bedNumber: t.Optional(t.String()),
  archiveNumber: t.Optional(t.String()),
  medicalCode: t.Optional(t.String()),
  admittedAt: t.Optional(t.String()),
  directEntry: t.Optional(
    t.Union([t.Literal('emergency'), t.Literal('kkb'), t.Literal('ward')]),
  ),
  referralSource: t.Optional(
    t.Union([t.Literal('medical_agency'), t.Literal('self'), t.Literal('other')]),
  ),
  visitNumberForDisease: t.Optional(t.Number()),
  admittedDepartment: t.Optional(t.String()),
  admittedDeptAt: t.Optional(t.String()),
  deptDays: t.Optional(t.Number()),
  deptTransfers: t.Optional(t.String()),
  hospitalTransferType: t.Optional(
    t.Union([t.Literal('upper'), t.Literal('lower'), t.Literal('specialist')]),
  ),
  hospitalTransferDest: t.Optional(t.String()),
  dischargedAt: t.Optional(t.String()),
  dischargeStatus: t.Optional(
    t.Union([
      t.Literal('discharged'),
      t.Literal('requested'),
      t.Literal('absconded'),
      t.Literal('referred_home'),
    ]),
  ),
  totalTreatmentDays: t.Optional(t.Number()),
  chiefComplaint: t.Optional(t.String()),
  diagnosis: t.String({ minLength: 1 }),
  comorbidities: t.Optional(t.String()),
  treatmentPlan: t.Optional(t.String()),
  clinicalNotes: t.Optional(t.String()),
  status: t.Optional(t.Union([t.Literal('active'), t.Literal('discharged')])),
});

const recordUpdateSchema = t.Object({
  recordType: t.Optional(t.String()),
  healthAuthority: t.Optional(t.String()),
  hospitalName: t.Optional(t.String()),
  department: t.Optional(t.String()),
  bedNumber: t.Optional(t.String()),
  archiveNumber: t.Optional(t.String()),
  medicalCode: t.Optional(t.String()),
  admittedAt: t.Optional(t.String()),
  directEntry: t.Optional(
    t.Union([t.Literal('emergency'), t.Literal('kkb'), t.Literal('ward')]),
  ),
  referralSource: t.Optional(
    t.Union([t.Literal('medical_agency'), t.Literal('self'), t.Literal('other')]),
  ),
  visitNumberForDisease: t.Optional(t.Number()),
  admittedDepartment: t.Optional(t.String()),
  admittedDeptAt: t.Optional(t.String()),
  deptDays: t.Optional(t.Number()),
  deptTransfers: t.Optional(t.String()),
  hospitalTransferType: t.Optional(
    t.Union([t.Literal('upper'), t.Literal('lower'), t.Literal('specialist'), t.Null()]),
  ),
  hospitalTransferDest: t.Optional(t.String()),
  dischargedAt: t.Optional(t.String()),
  dischargeStatus: t.Optional(
    t.Union([
      t.Literal('discharged'),
      t.Literal('requested'),
      t.Literal('absconded'),
      t.Literal('referred_home'),
      t.Null(),
    ]),
  ),
  totalTreatmentDays: t.Optional(t.Number()),
  chiefComplaint: t.Optional(t.String()),
  diagnosis: t.Optional(t.String()),
  comorbidities: t.Optional(t.String()),
  treatmentPlan: t.Optional(t.String()),
  clinicalNotes: t.Optional(t.String()),
  status: t.Optional(t.Union([t.Literal('active'), t.Literal('discharged')])),
});

export const medicalRecordsRoutes = new Elysia({
  name: 'medical-records-routes',
  prefix: '/api',
})
  .onBeforeHandle(async ({ request, set }) => {
    const auth = await requireStaffAuth(request);
    if (!auth.ok) {
      set.status = 401;
      return { error: 'Unauthorized', code: auth.code, message: auth.message };
    }
  })

  // GET /api/patients/:id/records — list all medical records for a patient
  .get(
    '/patients/:id/records',
    async ({ params: { id }, status }) => {
      const patient = await db.query.patients.findFirst({
        where: and(eq(patients.id, id), eq(patients.status, 'active')),
      });
      if (!patient) {
        return status(404, { error: 'Patient not found', code: 'NOT_FOUND' });
      }

      const records = await db.query.medicalRecords.findMany({
        where: eq(medicalRecords.patientId, id),
        orderBy: [desc(medicalRecords.createdAt)],
      });

      return status(200, { data: records });
    },
    { params: t.Object({ id: t.String() }) },
  )

  // POST /api/patients/:id/records — create a new medical record / visit
  .post(
    '/patients/:id/records',
    async ({ request, params: { id: patientId }, body, status }) => {
      const auth = await requireStaffAuth(request);
      if (!auth.ok) {
        return status(401, { error: 'Unauthorized', code: auth.code, message: auth.message });
      }

      const patient = await db.query.patients.findFirst({
        where: and(eq(patients.id, patientId), eq(patients.status, 'active')),
      });
      if (!patient) {
        return status(404, { error: 'Patient not found', code: 'NOT_FOUND' });
      }

      const payload = body as typeof recordBodySchema.static;
      const now = new Date();
      const id = crypto.randomUUID();
      const admittedAt = payload.admittedAt?.trim() || now.toISOString();

      const [created] = await db
        .insert(medicalRecords)
        .values({
          id,
          patientId,
          createdByStaffId: auth.session.sub,
          createdByStaffName: auth.session.fullName,
          recordType: payload.recordType?.trim() || 'Bệnh án Nội khoa',
          healthAuthority: payload.healthAuthority?.trim() || null,
          hospitalName: payload.hospitalName?.trim() || null,
          department: payload.department?.trim() || auth.session.department,
          bedNumber: payload.bedNumber?.trim() || null,
          archiveNumber: payload.archiveNumber?.trim() || null,
          medicalCode: payload.medicalCode?.trim() || null,
          admittedAt,
          directEntry: payload.directEntry ?? 'kkb',
          referralSource: payload.referralSource ?? 'self',
          visitNumberForDisease: payload.visitNumberForDisease ?? 1,
          admittedDepartment: payload.admittedDepartment?.trim() || payload.department?.trim() || auth.session.department,
          admittedDeptAt: payload.admittedDeptAt?.trim() || admittedAt,
          deptDays: payload.deptDays ?? null,
          deptTransfers: payload.deptTransfers?.trim() || null,
          hospitalTransferType: payload.hospitalTransferType ?? null,
          hospitalTransferDest: payload.hospitalTransferDest?.trim() || null,
          dischargedAt: payload.dischargedAt?.trim() || null,
          dischargeStatus: payload.dischargeStatus ?? null,
          totalTreatmentDays: payload.totalTreatmentDays ?? null,
          chiefComplaint: payload.chiefComplaint?.trim() || null,
          diagnosis: payload.diagnosis.trim(),
          comorbidities: payload.comorbidities?.trim() || null,
          treatmentPlan: payload.treatmentPlan?.trim() || null,
          clinicalNotes: payload.clinicalNotes?.trim() || null,
          status: payload.dischargedAt ? 'discharged' : (payload.status ?? 'active'),
          createdAt: now,
          updatedAt: now,
        })
        .returning();

      await recordAuditLog({
        staffId: auth.session.sub,
        staffName: auth.session.fullName,
        action: 'medical_record_create',
        outcome: 'granted',
        detail: `Created ${created!.recordType} for ${patient.fullName}: ${created!.diagnosis}`,
      });

      return status(201, { data: created });
    },
    {
      params: t.Object({ id: t.String() }),
      body: recordBodySchema,
    },
  )

  // GET /api/records/:id — single medical record with patient demographics
  .get(
    '/records/:id',
    async ({ params: { id }, status }) => {
      const record = await db.query.medicalRecords.findFirst({
        where: eq(medicalRecords.id, id),
        with: { patient: true },
      });
      if (!record) {
        return status(404, { error: 'Medical record not found', code: 'NOT_FOUND' });
      }
      return status(200, { data: record });
    },
    { params: t.Object({ id: t.String() }) },
  )

  // PUT /api/records/:id — update a medical record
  .put(
    '/records/:id',
    async ({ request, params: { id }, body, status }) => {
      const auth = await requireStaffAuth(request);
      const existing = await db.query.medicalRecords.findFirst({
        where: eq(medicalRecords.id, id),
      });
      if (!existing) {
        return status(404, { error: 'Medical record not found', code: 'NOT_FOUND' });
      }

      const p = body as typeof recordUpdateSchema.static;
      const updates: Partial<typeof medicalRecords.$inferInsert> = {
        updatedAt: new Date(),
      };

      if (p.recordType !== undefined) updates.recordType = p.recordType;
      if (p.healthAuthority !== undefined) updates.healthAuthority = p.healthAuthority || null;
      if (p.hospitalName !== undefined) updates.hospitalName = p.hospitalName || null;
      if (p.department !== undefined) updates.department = p.department || null;
      if (p.bedNumber !== undefined) updates.bedNumber = p.bedNumber || null;
      if (p.archiveNumber !== undefined) updates.archiveNumber = p.archiveNumber || null;
      if (p.medicalCode !== undefined) updates.medicalCode = p.medicalCode || null;
      if (p.admittedAt !== undefined) updates.admittedAt = p.admittedAt;
      if (p.directEntry !== undefined) updates.directEntry = p.directEntry;
      if (p.referralSource !== undefined) updates.referralSource = p.referralSource;
      if (p.visitNumberForDisease !== undefined) updates.visitNumberForDisease = p.visitNumberForDisease;
      if (p.admittedDepartment !== undefined) updates.admittedDepartment = p.admittedDepartment || null;
      if (p.admittedDeptAt !== undefined) updates.admittedDeptAt = p.admittedDeptAt || null;
      if (p.deptDays !== undefined) updates.deptDays = p.deptDays;
      if (p.deptTransfers !== undefined) updates.deptTransfers = p.deptTransfers || null;
      if (p.hospitalTransferType !== undefined) updates.hospitalTransferType = p.hospitalTransferType;
      if (p.hospitalTransferDest !== undefined) updates.hospitalTransferDest = p.hospitalTransferDest || null;
      if (p.dischargedAt !== undefined) updates.dischargedAt = p.dischargedAt || null;
      if (p.dischargeStatus !== undefined) updates.dischargeStatus = p.dischargeStatus;
      if (p.totalTreatmentDays !== undefined) updates.totalTreatmentDays = p.totalTreatmentDays;
      if (p.chiefComplaint !== undefined) updates.chiefComplaint = p.chiefComplaint || null;
      if (p.diagnosis !== undefined) updates.diagnosis = p.diagnosis;
      if (p.comorbidities !== undefined) updates.comorbidities = p.comorbidities || null;
      if (p.treatmentPlan !== undefined) updates.treatmentPlan = p.treatmentPlan || null;
      if (p.clinicalNotes !== undefined) updates.clinicalNotes = p.clinicalNotes || null;
      if (p.status !== undefined) updates.status = p.status;

      const [updated] = await db
        .update(medicalRecords)
        .set(updates)
        .where(eq(medicalRecords.id, id))
        .returning();

      if (auth.ok) {
        await recordAuditLog({
          staffId: auth.session.sub,
          staffName: auth.session.fullName,
          action: 'medical_record_update',
          outcome: 'granted',
          detail: `Updated record ${id.slice(0, 8)} (${updated?.diagnosis ?? ''})`,
        });
      }

      return status(200, { data: updated });
    },
    {
      params: t.Object({ id: t.String() }),
      body: recordUpdateSchema,
    },
  )

  // DELETE /api/records/:id — remove a medical record
  .delete(
    '/records/:id',
    async ({ params: { id }, status }) => {
      const existing = await db.query.medicalRecords.findFirst({
        where: eq(medicalRecords.id, id),
      });
      if (!existing) {
        return status(404, { error: 'Medical record not found', code: 'NOT_FOUND' });
      }
      await db.delete(medicalRecords).where(eq(medicalRecords.id, id));
      return status(200, { id, message: 'Medical record deleted' });
    },
    { params: t.Object({ id: t.String() }) },
  );
