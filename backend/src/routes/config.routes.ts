import { Elysia } from 'elysia';
import { t } from 'elysia';
import { db } from '../db';
import { config } from '../db/schema';
import { loadRecognitionConfig } from '../services/embedding-match';
import { requireStaffAuth } from '../plugins/auth-guard.plugin';

/**
 * Config routes — read/write system configuration.
 * `GET /api/config/recognition` stays public so the Streamlit CV pipeline can
 * read thresholds before staff login; reading/mutating all config requires staff auth.
 */

export const configRoutes = new Elysia({ name: 'config-routes', prefix: '/api/config' })

  // GET /api/config/recognition — PUBLIC read-only recognition thresholds.
  // The Streamlit client must be able to read the capture + matching
  // parameters. Exposes ONLY the non-sensitive thresholds below — no other
  // config key is ever returned by this route.
  .get('/recognition', async ({ status }) => {
    const data = await loadRecognitionConfig();

    return status(200, {
      data: {
        t_match: data.t_match,
        t_reject: data.t_reject,
        margin: data.margin,
        min_sharpness: data.min_sharpness,
        max_yaw_deg: data.max_yaw_deg,
        min_face_px: data.min_face_px,
        max_face_px: data.max_face_px,
        frame_window: data.frame_window,
        fas_live_threshold: data.fas_live_threshold,
        fas_vote_frames: data.fas_vote_frames,
      },
    });
  })

  // GET /api/config — get all config entries (protected)
  .get(
    '/',
    async ({ request, status }) => {
      const auth = await requireStaffAuth(request);
      if (!auth.ok) {
        return status(401, { error: 'Unauthorized', code: auth.code, message: auth.message });
      }
      const allConfig = await db.query.config.findMany();

      return status(200, {
        data: allConfig.map((c) => ({
          key: c.key,
          value: c.value,
          updatedAt: c.updatedAt,
        })),
      });
    }
  )

  // PUT /api/config — upsert a config key (protected)
  .put(
    '/',
    async ({ request, body, status }) => {
      const auth = await requireStaffAuth(request);
      if (!auth.ok) {
        return status(401, { error: 'Unauthorized', code: auth.code, message: auth.message });
      }
      const { key, value } = body as { key: string; value: string };

      if (!key || value === undefined) {
        return status(422, {
          error: 'Validation Error', code: 'VALIDATION_ERROR',
          details: { message: 'key and value are required' },
        });
      }

      const now = new Date();

      await db.insert(config).values({
        key,
        value,
        updatedAt: now,
      }).onConflictDoUpdate({
        target: config.key,
        set: { value, updatedAt: now },
      });

      return status(200, { key, value, message: 'Config updated successfully' });
    },
    {
      body: t.Object({
        key: t.String(),
        value: t.String(),
      }),
    }
  );