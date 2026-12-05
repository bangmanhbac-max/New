import { type FC, useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { useMutation } from '@tanstack/react-query';
import {
  CheckCircle,
  VideoCamera,
  Trash,
  ArrowLeft,
  Warning,
} from '@phosphor-icons/react';
import { PatientForm } from '@/components/Patient/PatientForm';
import { api } from '@/lib/api';

type Step = 'demographics' | 'face-capture' | 'review';

/** Capture angle label. The API contract uses front/left/right. */
type CaptureAngle = 'front' | 'left' | 'right' | null;

/** One captured frame — kept individually so the per-frame quality and the
 *  "3 angles" requirement survive all the way into `face_embeddings`. */
interface CapturedFrame {
  /** base64 of the 2048-byte (512 × float32) embedding buffer. */
  vector: string;
  /** Per-frame capture quality, 0..1. 0.0 when the capture client does not
   *  report one. */
  quality: number;
  /** Best-effort angle label. */
  angle: CaptureAngle;
}

/**
 * Best-effort angle for a frame, derived from its position in the capture
 * sequence.
 *
 * The Streamlit capture flow (`streamlit_app/capture.py`) walks the operator
 * through a fixed sequence of poses — straight, left, right, up, down — and
 * posts every frame as `{ type: 'emr:face-captured', embedding }`. That
 * message currently carries no angle and no quality field, so the label below
 * is inferred from the frame order. When the capture client does send an
 * `angle` / `quality`, those values are used instead.
 */
const CAPTURE_SEQUENCE_ANGLES: CaptureAngle[] = [
  'front',
  'left',
  'right',
  'front',
  'right',
];

/** Frames are 2048 bytes — 512 float32 values. */
const EMBEDDING_BYTES = 2048;

const MIN_FRAMES = 3;
const MAX_FRAMES = 5;

function decodeBase64Bytes(base64: string): Uint8Array | null {
  try {
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return bytes;
  } catch {
    return null;
  }
}

const STEPS = [
  { key: 'demographics', label: 'Demographics' },
  { key: 'face-capture', label: 'Face Capture' },
  { key: 'review', label: 'Review' },
] as const;

/** Scanner origin, injected from the root `.env` via `vite.config.ts`. */
const STREAMLIT_ORIGIN = new URL(__STREAMLIT_URL__).origin;

export const RegisterPatientPage: FC = () => {
  const navigate = useNavigate();
  const [step, setStep] = useState<Step>('demographics');
  const [formData, setFormData] = useState<Record<string, unknown>>({});
  const [frames, setFrames] = useState<CapturedFrame[]>([]);
  const [relaySid, setRelaySid] = useState<string | null>(null);

  const submitMutation = useMutation({
    mutationFn: async (payload: Record<string, unknown>) => {
      const res = await api.post('/patients', payload);
      return res.data;
    },
    onSuccess: (data) => {
      navigate(`/patients/${data.id}`);
    },
  });

  const handleDemographicsSubmit = (data: Record<string, unknown>) => {
    setFormData(data);
    setStep('face-capture');
  };

  const openScanner = () => {
    const sid = relaySid ?? crypto.randomUUID();
    setRelaySid(sid);
    window.open(
      `${__STREAMLIT_URL__}/?mode=capture&sid=${encodeURIComponent(sid)}`,
      'emr-scanner',
      'width=900,height=700',
    );
  };

  useEffect(() => {
    if (!relaySid) return;
    let active = true;
    const timer = window.setInterval(() => {
      void (async () => {
        try {
          const res = await api.get<{ frames: string[] }>(`/auth/relay/${relaySid}`);
          if (!active || !Array.isArray(res.data.frames)) return;
          setFrames((prev) => {
            const next = [...prev];
            for (const vector of res.data.frames) {
              if (next.length >= MAX_FRAMES) break;
              if (!next.some((item) => item.vector === vector)) {
                const angle = CAPTURE_SEQUENCE_ANGLES[next.length] ?? 'front';
                next.push({ vector, quality: 0.0, angle });
              }
            }
            return next;
          });
        } catch {
          // ignore transient poll errors
        }
      })();
    }, 800);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [relaySid]);

  // Listen for postMessage from the Streamlit capture tab
  useEffect(() => {
    function handleMessage(event: MessageEvent) {
      // Origin guard matches the configured Streamlit URL; a mismatch here
      // silently drops every captured frame.
      if (event.origin !== STREAMLIT_ORIGIN) return;
      const data = event.data as {
        type?: string;
        embedding?: string;
        angle?: string;
        quality?: number;
        captureQuality?: number;
      };
      if (data?.type === 'emr:face-captured' && typeof data.embedding === 'string') {
        const vector = data.embedding;
        const bytes = decodeBase64Bytes(vector);
        // Reject anything that is not a 512-d float32 buffer.
        if (!bytes || bytes.length !== EMBEDDING_BYTES) return;

        setFrames((prev) => {
          if (prev.length >= MAX_FRAMES) return prev;
          const index = prev.length;
          // The capture client may report the angle itself; otherwise fall
          // back to the position in the documented capture sequence.
          const reported = data.angle?.trim().toLowerCase();
          const angle: CaptureAngle =
            reported === 'straight' || reported === 'front'
              ? 'front'
              : reported === 'left'
                ? 'left'
                : reported === 'right'
                  ? 'right'
                  : (CAPTURE_SEQUENCE_ANGLES[index] ?? 'front');
          const reportedQuality = data.quality ?? data.captureQuality;
          const quality =
            typeof reportedQuality === 'number' && Number.isFinite(reportedQuality)
              ? reportedQuality
              : 0.0;

          return [...prev, { vector, quality, angle }];
        });
      }
    }
    window.addEventListener('message', handleMessage);
    return () => window.removeEventListener('message', handleMessage);
  }, []);

  const handleReviewSubmit = async () => {
    if (frames.length === 0) return;

    // FR-03 — every captured frame is stored as its own `face_embeddings`
    // row with its own `capture_quality`. The client-side average is
    // deliberately NOT sent: the average is a linear combination of vectors
    // that are already stored, it is not an observation of the face, and it
    // would let one bad frame drag the whole enrolment towards a vector that
    // matches nobody. Sending the per-frame rows keeps the match pool richer
    // and keeps each frame's quality signal intact.
    await submitMutation.mutateAsync({
      ...formData,
      consentTimestamp: new Date().toISOString(),
      embeddings: frames.map((frame) => ({
        vector: frame.vector,
        quality: frame.quality,
        angle: frame.angle ?? undefined,
      })),
    });
  };

  const currentIndex = STEPS.findIndex((s) => s.key === step);

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
          Register Patient
        </h1>
        <p className="mt-1 text-sm text-slate-500">
          New patient enrollment with face data capture
        </p>
      </div>

      {/* Step indicator */}
      <ol className="flex flex-wrap items-center gap-x-2 gap-y-3">
        {STEPS.map((s, i) => {
          const done = i < currentIndex;
          const active = i === currentIndex;
          return (
            <li key={s.key} className="flex items-center gap-2">
              <span
                className={[
                  'flex size-7 items-center justify-center rounded-full text-xs font-semibold transition-colors',
                  active || done
                    ? 'bg-teal-600 text-white'
                    : 'bg-slate-200 text-slate-500',
                ].join(' ')}
              >
                {done ? <CheckCircle size={14} weight="fill" /> : i + 1}
              </span>
              <span
                className={[
                  'text-sm transition-colors',
                  active ? 'font-medium text-slate-900' : 'text-slate-400',
                ].join(' ')}
              >
                {s.label}
              </span>
              {i < STEPS.length - 1 && (
                <span aria-hidden="true" className="ml-2 text-slate-300">
                  /
                </span>
              )}
            </li>
          );
        })}
      </ol>

      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        {step === 'demographics' && (
          <PatientForm
            onSuccess={handleDemographicsSubmit}
            initialValues={formData}
            isWizard
          />
        )}

        {step === 'face-capture' && (
          <div>
            <h2 className="text-base font-semibold text-slate-900">Face Capture</h2>
            <p className="mt-1 text-sm leading-relaxed text-slate-500">
              Click &ldquo;Open Scanner&rdquo; to capture a face frame. The scanner
              opens in a new tab. Repeat for {MIN_FRAMES}&ndash;{MAX_FRAMES} frames from
              different angles.
            </p>

            <div className="mt-5 rounded-xl border border-slate-200 bg-slate-50 p-5">
              <div className="flex items-baseline gap-2">
                <span className="text-3xl font-bold tracking-tight tabular-nums text-teal-600">
                  {frames.length}
                </span>
                <span className="text-lg font-medium text-slate-400">
                  / {MAX_FRAMES}
                </span>
              </div>
              <div className="mt-1 text-sm text-slate-500">
                frames captured
                {frames.length < MIN_FRAMES && (
                  <span className="ml-1.5 font-medium text-amber-600">
                    ({MIN_FRAMES - frames.length} more required)
                  </span>
                )}
              </div>

              {frames.length > 0 && (
                <ul className="mt-4 flex flex-wrap gap-2">
                  {frames.map((frame, i) => (
                    <li
                      key={i}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-50 px-2.5 py-1.5 text-xs font-medium text-emerald-700"
                    >
                      <CheckCircle size={12} weight="fill" />
                      Frame {i + 1}
                      {frame.angle ? ` · ${frame.angle}` : ''}
                      {frame.quality > 0 && (
                        <span className="text-emerald-600/70 tabular-nums">
                          {frame.quality.toFixed(2)}
                        </span>
                      )}
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="mt-4 flex flex-wrap gap-2">
              <button
                onClick={openScanner}
                disabled={frames.length >= MAX_FRAMES}
                className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-5 py-2.5 text-sm font-medium text-white shadow-sm transition-colors hover:bg-teal-700 disabled:cursor-not-allowed disabled:opacity-60"
              >
                <VideoCamera size={16} weight="fill" />
                Open Scanner
              </button>
              {frames.length > 0 && (
                <button
                  onClick={() => setFrames([])}
                  className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm font-medium text-slate-600 transition-colors hover:bg-slate-50"
                >
                  <Trash size={15} />
                  Clear all
                </button>
              )}
            </div>

            <div className="mt-6 flex flex-wrap gap-2 border-t border-slate-100 pt-5">
              <button
                onClick={() => setStep('review')}
                disabled={frames.length < MIN_FRAMES}
                className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-5 py-2.5 text-sm font-medium text-white shadow-sm transition-colors hover:bg-teal-700 disabled:cursor-not-allowed disabled:opacity-60"
              >
                Next: Review
                <ArrowLeft size={15} className="rotate-180" />
              </button>
              <button
                onClick={() => setStep('demographics')}
                className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm font-medium text-slate-600 transition-colors hover:bg-slate-50"
              >
                <ArrowLeft size={15} />
                Back
              </button>
            </div>
          </div>
        )}

        {step === 'review' && (
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Review &amp; Submit
            </h2>
            <p className="mt-1 text-sm text-slate-500">
              Confirm patient details before registering.
            </p>

            <dl className="mt-5 grid grid-cols-1 gap-x-8 gap-y-4 sm:grid-cols-2">
              <ReviewField label="Full Name" value={formData.fullName as string} />
              <ReviewField label="Date of Birth" value={formData.dob as string} />
              <ReviewField
                label="Sex"
                value={
                  formData.sex === 'M'
                    ? 'Male'
                    : formData.sex === 'F'
                      ? 'Female'
                      : (formData.sex as string)
                }
              />
              <ReviewField
                label="Blood Type"
                value={(formData.bloodType as string) || null}
              />
              <ReviewField label="Phone" value={(formData.phone as string) || null} />
            </dl>

            <div className="mt-5 rounded-xl border border-slate-200 bg-slate-50 p-4">
              <div className="text-xs font-medium uppercase tracking-wide text-slate-400">
                Face Embeddings
              </div>
              <div className="mt-1 text-sm font-medium text-slate-900">
                {frames.length} frame{frames.length !== 1 ? 's' : ''} captured
              </div>
              <div className="mt-0.5 text-xs text-slate-500">
                Each frame is stored as a separate embedding with its own capture
                quality.
              </div>
            </div>

            <div className="mt-6 flex flex-wrap gap-2 border-t border-slate-100 pt-5">
              <button
                onClick={handleReviewSubmit}
                disabled={submitMutation.isPending}
                className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-5 py-2.5 text-sm font-medium text-white shadow-sm transition-colors hover:bg-teal-700 disabled:cursor-not-allowed disabled:opacity-60"
              >
                <CheckCircle size={16} weight="fill" />
                {submitMutation.isPending ? 'Registering...' : 'Register Patient'}
              </button>
              <button
                onClick={() => setStep('face-capture')}
                className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm font-medium text-slate-600 transition-colors hover:bg-slate-50"
              >
                <ArrowLeft size={15} />
                Back
              </button>
            </div>

            {submitMutation.isError && (
              <p className="mt-4 flex items-start gap-2 rounded-lg bg-red-50 px-4 py-3 text-sm font-medium text-red-700">
                <Warning size={16} className="mt-0.5 shrink-0" />
                {submitMutation.error instanceof Error
                  ? submitMutation.error.message
                  : 'Registration failed'}
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

function ReviewField({ label, value }: { label: string; value: string | null }) {
  return (
    <div>
      <dt className="text-xs font-medium uppercase tracking-wide text-slate-400">
        {label}
      </dt>
      <dd className="mt-0.5 text-sm text-slate-900">
        {value ?? <span className="text-slate-300">&mdash;</span>}
      </dd>
    </div>
  );
}