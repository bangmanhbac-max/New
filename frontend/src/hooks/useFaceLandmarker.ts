/**
 * useFaceLandmarker — singleton FaceLandmarker hook
 *
 * Loads MediaPipe Face Landmarker lazily on first use.
 * The singleton instance is shared across all callers; `.close()` is
 * deferred to `beforeunload` so the model stays cached if components
 * remount or the user navigates between pages.
 *
 * @module hooks/useFaceLandmarker
 */

import * as React from 'react';
import {
  FaceLandmarker,
  FaceLandmarkerOptions,
  FaceLandmarkerResult as MpFaceLandmarkerResult,
  FilesetResolver,
} from '@mediapipe/tasks-vision';

// ---------------------------------------------------------------------------
// Module-level singleton
// ---------------------------------------------------------------------------

/** Canonical source for the MediaPipe Face Landmarker model. */
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

/** Canonical source for the MediaPipe WASM bundle. */
const WASM_BASE = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22/wasm';

/**
 * Single shared promise that resolves to the one FaceLandmarker instance for
 * the entire lifetime of the page.  Never rejected — errors are surfaced via
 * the `error` field of the returned hook value.
 */
let landmarkerPromise: Promise<FaceLandmarker> | null = null;

/** Resolved singleton instance — the actual detector, not a promise. */
let landmarkerInstance: FaceLandmarker | null = null;

/** Guard so the beforeunload listener is registered exactly once. */
let cleanupListenerAttached = false;

/**
 * Lazily initialises the singleton FaceLandmarker.
 * Safe to call multiple times — returns the same promise every time.
 */
async function getLandmarker(): Promise<FaceLandmarker> {
  if (landmarkerPromise) return landmarkerPromise;

  landmarkerPromise = (async () => {
    try {
      const fileset = await FilesetResolver.forVisionTasks(WASM_BASE);

      const options: FaceLandmarkerOptions = {
        baseOptions: {
          modelAssetPath: MODEL_URL,
          delegate: 'CPU',
        },
        runningMode: 'VIDEO',
        // facialTransformationMatrixes is required by the align step
        outputFaceBlendshapes: false,
        outputFacialTransformationMatrixes: true,
      };

      const lm = await FaceLandmarker.createFromOptions(fileset, options);
      landmarkerInstance = lm;

      if (!cleanupListenerAttached && typeof window !== 'undefined') {
        window.addEventListener('beforeunload', () => {
          landmarkerInstance?.close();
        });
        cleanupListenerAttached = true;
      }

      return lm;
    } catch (err) {
      // Allow retry on next call
      landmarkerPromise = null;
      throw err;
    }
  })();

  return landmarkerPromise;
}

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

export interface NormalizedLandmark {
  x: number;
  y: number;
  z: number;
  visibility: number;
}

export interface FaceLandmarkerResult {
  /**
   * Number of faces detected in this frame.
   * `1` means exactly one face (the happy path).
   * `2|3|4` means multiple faces were found; callers must decide how to
   * handle that (e.g. prompt the user to step back).
   */
  faces: 1 | 2 | 3 | 4;
  /** 478 `NormalizedLandmark` points for the first detected face. */
  landmarks: NormalizedLandmark[];
  /** Flat 4×4 facial transformation matrix as 16 numbers (row-major). */
  matrix: number[];
}

export interface UseFaceLandmarker {
  /** `true` once the model has been loaded and is ready to detect. */
  ready: boolean;
  /** Any error that occurred while loading the WASM / model. */
  error: Error | null;
  /**
   * Synchronous detection on a live video frame.
   *
   * @param video       A `<video>` element whose stream is already playing.
   * @param timestampMs The current `performance.now()` value at call time.
   *                     This is what `requestAnimationFrame` passes to its
   *                     callback and is used internally for temporal reasoning.
   * @returns `null` when no face is visible; otherwise a result object.
   */
  detect(
    video: HTMLVideoElement,
    timestampMs: number,
  ): FaceLandmarkerResult | null;
}

// ---------------------------------------------------------------------------
// Hook
// ---------------------------------------------------------------------------

/**
 * Returns a handle to the singleton FaceLandmarker.
 *
 * Usage:
 * ```ts
 * const { ready, error, detect } = useFaceLandmarker();
 *
 * useEffect(() => {
 *   if (!ready || !videoRef.current) return;
 *
 *   let rafId: number;
 *   const loop = (ts: number) => {
 *     const r = detect(videoRef.current, ts);
 *     if (r) console.log('landmarks:', r.landmarks.length);
 *     rafId = requestAnimationFrame(loop);
 *   };
 *   rafId = requestAnimationFrame(loop);
 *   return () => cancelAnimationFrame(rafId);
 * }, [ready, detect]);
 * ```
 */
export function useFaceLandmarker(): UseFaceLandmarker {
  const [ready, setReady] = React.useState(false);
  const [error, setError] = React.useState<Error | null>(null);

  React.useEffect(() => {
    let cancelled = false;

    getLandmarker()
      .then(() => {
        if (!cancelled) setReady(true);
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          const e = err instanceof Error ? err : new Error(String(err));
          setError(e);
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  const detect = React.useCallback(
    (video: HTMLVideoElement, timestampMs: number): FaceLandmarkerResult | null => {
      if (!landmarkerInstance) return null;

      const result: MpFaceLandmarkerResult = landmarkerInstance.detectForVideo(video, timestampMs);

      if (result.faceLandmarks.length === 0) return null;

      const firstFace = result.faceLandmarks[0];

      // MediaPipe returns Nx4 matrices; our consumer only needs row-major 16 numbers
      const rawMatrix: number[] =
        result.facialTransformationMatrixes?.[0]?.data ?? new Array(16).fill(0);

      // Cap face count at 4 — MediaPipe's upper bound
      const faceCount = Math.min(result.faceLandmarks.length, 4) as 1 | 2 | 3 | 4;

      return {
        faces: faceCount,
        landmarks: firstFace,
        matrix: rawMatrix,
      };
    },
    [],
  );

  return { ready, error, detect };
}

// ---------------------------------------------------------------------------
