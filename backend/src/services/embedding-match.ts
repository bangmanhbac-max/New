/**
 * embedding-match.ts
 * -----------------
 * Pure functions for face-embedding cosine-distance matching with dual-threshold
 * decision logic. Consumed by both:
 *   - staff /api/recognize   (recognition.routes.ts)
 *   - patient /api/patient/checkin  (patient.routes.ts)
 *
 * Threshold values come from the `config` table (defaults below).
 *
 * Storage note: `embedding_vector` holds the raw 2048-byte float32 vector.
 * There is no application-layer encryption, so the stored buffer is compared
 * directly.
 */

// ─── Threshold types ────────────────────────────────────────────────────────────

export interface Thresholds {
  t_match: number;   // GREEN iff d1 <= t_match
  t_reject: number; // GRAY  iff every candidate d > t_reject
  margin: number;    // GREEN requires (d2 - d1) >= margin
}

// ─── cosineDistance ─────────────────────────────────────────────────────────────

/**
 * Compute cosine distance between two Float32 embedding vectors stored as Buffer.
 * Identical to the implementation previously in recognition.routes.ts.
 */
export function cosineDistance(a: Buffer, b: Buffer): number {
  if (a.length !== b.length) {
    throw new Error(`Vector length mismatch: ${a.length} vs ${b.length}`);
  }
  let dotProduct = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 4) {
    const aVal = a.readFloatLE(i);
    const bVal = b.readFloatLE(i);
    dotProduct += aVal * bVal;
    normA += aVal * aVal;
    normB += bVal * bVal;
  }
  return 1 - dotProduct / (Math.sqrt(normA) * Math.sqrt(normB) + 1e-8);
}

// ─── decide ────────────────────────────────────────────────────────────────────

/**
 * Dual-threshold decision rule (spec §4 Layer 3):
 *
 *   GREEN  iff  d1 <= t_match  AND  d2 !== null  AND  (d2 - d1) >= margin
 *   GRAY   iff  every candidate d > t_reject  (reported as 'gray')
 *   RED    otherwise  (ambiguous band, or quality/liveness failure)
 *
 * @param d1         Distance to the best candidate (null if no candidates)
 * @param d2         Distance to the second-best candidate (null if only one)
 * @param thresholds Threshold values from the config table
 */
export function decide(
  d1: number | null,
  d2: number | null,
  thresholds: Thresholds,
): 'green' | 'red' | 'gray' {
  if (d1 === null) {
    // No candidates at all
    return 'gray';
  }

  const { t_match, t_reject, margin } = thresholds;

  // Rule: every candidate d > t_reject → GRAY
  if (d1 > t_reject) {
    return 'gray';
  }

  // Rule: d1 <= t_match AND d2 !== null AND (d2 - d1) >= margin → GREEN
  if (d1 <= t_match && d2 !== null && d2 - d1 >= margin) {
    return 'green';
  }

  // Everything else is RED (ambiguous band or margin not met)
  return 'red';
}

// ─── matchOne ───────────────────────────────────────────────────────────────────

export interface EmbeddingCandidate {
  id: string;
  patientId: string;
  patient: { id: string; fullName: string; status: string } | null;
  embeddingVector: Buffer | Uint8Array;
}

export interface MatchResult {
  bestMatch: EmbeddingCandidate | null;
  bestDistance: number | null;
  secondBestDistance: number | null;
}

/**
 * Find the best and second-best matching embedding for a given input vector.
 * Only considers embeddings whose patient is active.
 */
export function matchOne(
  inputVector: Buffer,
  allEmbeddings: EmbeddingCandidate[],
): MatchResult {
  let bestDistance: number | null = null;
  let secondBestDistance: number | null = null;
  let bestMatch: EmbeddingCandidate | null = null;

  for (const embedding of allEmbeddings) {
    if (!embedding.patient || embedding.patient.status !== 'active') {
      continue;
    }
    try {
      // Stored vectors are plaintext float32 bytes, so the buffer is compared
      // directly. One bad row (e.g. a truncated blob) cannot break recognition:
      // a length mismatch throws and is skipped by the catch below.
      const stored = Buffer.isBuffer(embedding.embeddingVector)
        ? embedding.embeddingVector
        : Buffer.from(embedding.embeddingVector);
      const distance = cosineDistance(inputVector, stored);
   
      // Track best + second-best
      if (bestDistance === null || distance < bestDistance) {
        secondBestDistance = bestDistance;
        bestDistance = distance;
        bestMatch = embedding;
      } else if (secondBestDistance === null || distance < secondBestDistance) {
        secondBestDistance = distance;
      }
    } catch {
      // skip length mismatch
    }
  }

  return { bestMatch, bestDistance, secondBestDistance };
}

export const EMBEDDING_BYTES = 2048;

const BASE64_RE = /^[A-Za-z0-9+/]+={0,2}$/;

/**
 * Strictly decode a base64-encoded 512-d Float32 embedding vector.
 * Returns null if the string is not valid base64 or does not decode cleanly.
 */
export function decodeEmbeddingVector(base64: string): Buffer | null {
  if (typeof base64 !== 'string' || base64.length === 0) return null;
  const clean = base64.replace(/^data:application\/octet-stream;base64,/, '');
  if (clean.length % 4 !== 0 || !BASE64_RE.test(clean)) return null;
  return Buffer.from(clean, 'base64');
}

// ─── Staff Identity-Grouped Matching ────────────────────────────────────────────

export interface StaffProfileSummary {
  id: string;
  fullName: string;
  role: 'doctor' | 'nurse' | 'admin';
  department: string;
  status: string;
}

export interface StaffEmbeddingCandidate {
  id: string;
  staffId: string;
  staff: StaffProfileSummary | null;
  embeddingVector: Buffer | Uint8Array;
}

export interface StaffMatchResult {
  bestStaff: StaffProfileSummary | null;
  bestDistance: number | null;
  secondBestDistance: number | null;
  activeStaffCount: number;
}

/**
 * Group embeddings by `staffId` and take each active staff member's minimum
 * cosine distance across all their enrolled face angles.
 *
 * Grouping by identity avoids the multi-angle trap where two frames of the
 * same person become both `d1` and `d2`, artificially collapsing `(d2 - d1)`.
 */
export function matchStaff(
  inputVector: Buffer,
  allEmbeddings: StaffEmbeddingCandidate[],
): StaffMatchResult {
  const bestByStaff = new Map<
    string,
    { staff: StaffProfileSummary; minDistance: number }
  >();

  for (const embedding of allEmbeddings) {
    if (!embedding.staff || embedding.staff.status !== 'active') {
      continue;
    }
    try {
      const stored = Buffer.isBuffer(embedding.embeddingVector)
        ? embedding.embeddingVector
        : Buffer.from(embedding.embeddingVector);
      const distance = cosineDistance(inputVector, stored);
      const prev = bestByStaff.get(embedding.staffId);
      if (!prev || distance < prev.minDistance) {
        bestByStaff.set(embedding.staffId, {
          staff: embedding.staff,
          minDistance: distance,
        });
      }
    } catch {
      // skip length mismatch
    }
  }

  const ranked = Array.from(bestByStaff.values()).sort(
    (a, b) => a.minDistance - b.minDistance,
  );

  if (ranked.length === 0) {
    return {
      bestStaff: null,
      bestDistance: null,
      secondBestDistance: null,
      activeStaffCount: 0,
    };
  }

  return {
    bestStaff: ranked[0]!.staff,
    bestDistance: ranked[0]!.minDistance,
    secondBestDistance: ranked.length > 1 ? ranked[1]!.minDistance : null,
    activeStaffCount: ranked.length,
  };
}

/**
 * Dual-threshold decision rule adapted for staff biometric authentication.
 *
 * When 2+ distinct active staff members are enrolled, requires both
 * `d1 <= t_match` AND `(d2 - d1) >= margin`. When only 1 active staff member
 * is enrolled (e.g. solo-practitioner or course demo), `d2` does not exist so
 * `d1 <= t_match` is sufficient.
 */
export function decideStaff(
  d1: number | null,
  d2: number | null,
  thresholds: Thresholds,
  activeStaffCount: number,
): 'green' | 'red' | 'gray' {
  if (d1 === null) return 'gray';
  if (d1 > thresholds.t_reject) return 'gray';

  if (activeStaffCount <= 1) {
    return d1 <= thresholds.t_match ? 'green' : 'red';
  }

  if (d1 <= thresholds.t_match && d2 !== null && d2 - d1 >= thresholds.margin) {
    return 'green';
  }

  return 'red';
}

// ─── loadThresholds ─────────────────────────────────────────────────────────────

const DEFAULT_THRESHOLDS: Thresholds = {
  t_match: 0.35,
  t_reject: 0.50,
  margin: 0.10,
};

/**
 * Full recognition configuration exposed to the kiosk / Streamlit clients.
 * The three dual-threshold keys come from `DEFAULT_THRESHOLDS`; the remaining
 * keys are the capture-quality / liveness parameters shared with the
 * Python client.
 */
export interface RecognitionConfig {
  t_match: number;
  t_reject: number;
  margin: number;
  min_sharpness: number;
  max_yaw_deg: number;
  min_face_px: number;
  max_face_px: number;
  frame_window: number;
  fas_live_threshold: number;
  fas_vote_frames: number;
}

export const DEFAULT_RECOGNITION_CONFIG: RecognitionConfig = {
  t_match: DEFAULT_THRESHOLDS.t_match,
  t_reject: DEFAULT_THRESHOLDS.t_reject,
  margin: DEFAULT_THRESHOLDS.margin,
  min_sharpness: 100,
  max_yaw_deg: 25,
  min_face_px: 80,
  max_face_px: 420,
  frame_window: 5,
  fas_live_threshold: 0.5,
  fas_vote_frames: 5,
};

/**
 * Parse a config value as a finite number, falling back to the default.
 */
function parseConfigNumber(raw: string | undefined, fallback: number): number {
  if (raw === undefined) return fallback;
  const parsed = parseFloat(raw);
  return Number.isFinite(parsed) ? parsed : fallback;
}

/**
 * Load the public recognition configuration from the `config` table.
 * Missing rows and non-numeric values fall back to the defaults above.
 */
export async function loadRecognitionConfig(): Promise<RecognitionConfig> {
  try {
    // Dynamically import the db instance so this module can be imported
    // by routes without creating a circular dependency on the db singleton.
    const { db } = await import('../db/index.js');
    const rows = await db.query.config.findMany();
    const map = new Map(rows.map((r) => [r.key, r.value]));

    const defaults = DEFAULT_RECOGNITION_CONFIG;
    return {
      t_match: parseConfigNumber(map.get('t_match'), defaults.t_match),
      t_reject: parseConfigNumber(map.get('t_reject'), defaults.t_reject),
      margin: parseConfigNumber(map.get('margin'), defaults.margin),
      min_sharpness: parseConfigNumber(map.get('min_sharpness'), defaults.min_sharpness),
      max_yaw_deg: parseConfigNumber(map.get('max_yaw_deg'), defaults.max_yaw_deg),
      min_face_px: parseConfigNumber(map.get('min_face_px'), defaults.min_face_px),
      max_face_px: parseConfigNumber(map.get('max_face_px'), defaults.max_face_px),
      frame_window: parseConfigNumber(map.get('frame_window'), defaults.frame_window),
      fas_live_threshold: parseConfigNumber(map.get('fas_live_threshold'), defaults.fas_live_threshold),
      fas_vote_frames: parseConfigNumber(map.get('fas_vote_frames'), defaults.fas_vote_frames),
    };
  } catch {
    return { ...DEFAULT_RECOGNITION_CONFIG };
  }
}

/**
 * Load dual-threshold values from the `config` table.
 * Falls back to spec defaults if no rows are present.
 *
 * Config keys: `t_match`, `t_reject`, `margin`
 */
export async function loadThresholds(): Promise<Thresholds> {
  try {
    // Dynamically import the db instance so this module can be imported
    // by routes without creating a circular dependency on the db singleton.
    const { db } = await import('../db/index.js');
    const rows = await db.query.config.findMany();
    const map = new Map(rows.map((r) => [r.key, r.value]));

    return {
      t_match:  map.has('t_match')  ? parseFloat(map.get('t_match')!)  : DEFAULT_THRESHOLDS.t_match,
      t_reject: map.has('t_reject') ? parseFloat(map.get('t_reject')!) : DEFAULT_THRESHOLDS.t_reject,
      margin:   map.has('margin')   ? parseFloat(map.get('margin')!)   : DEFAULT_THRESHOLDS.margin,
    };
  } catch {
    return DEFAULT_THRESHOLDS;
  }
}
