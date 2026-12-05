import { Elysia } from 'elysia';
import { cors } from '@elysiajs/cors';
import { securityHeadersPlugin } from './plugins/security-headers.plugin';
import { errorHandlerPlugin } from './plugins/error-handler.plugin';
import { patientsRoutes } from './routes/patients.routes';
import { embeddingsRoutes } from './routes/embeddings.routes';
import { recognitionRoutes } from './routes/recognition.routes';
import { configRoutes } from './routes/config.routes';
import { staffScanRoutes } from './routes/staff_scan.routes';
import { authRoutes } from './routes/auth.routes';
import { medicalRecordsRoutes } from './routes/medical_records.routes';

/**
 * Face Data Management + Biometric Staff Authentication Backend
 * Elysia JS + Drizzle ORM + SQLite
 *
 * Authorized medical staff must authenticate via face recognition + passive
 * liveness (POST /api/auth/staff-login) before accessing EMR patient records.
 */

const app = new Elysia()
  // ── Global plugins ──────────────────────────────────────────────────────────
  .use(securityHeadersPlugin)
  .use(errorHandlerPlugin)
  .use(
    cors({
      origin: (request) => {
        const allowedOrigins = (process.env.LAN_ORIGINS ?? 'http://localhost:5173')
          .split(',')
          .map((o) => o.trim());
        // Allow requests with no origin (mobile apps, curl)
        const origin = request.headers.get('origin');
        if (!origin) return true;
        return allowedOrigins.includes(origin);
      },
      credentials: true,
      allowedHeaders: ['Content-Type', 'Authorization'],
      methods: ['GET', 'POST', 'PUT', 'DELETE', 'OPTIONS'],
    })
  )
  // ── API Routes ──────────────────────────────────────────────────────────────
  .use(authRoutes)
  .use(patientsRoutes)
  .use(medicalRecordsRoutes)
  .use(embeddingsRoutes)
  .use(recognitionRoutes)
  .use(configRoutes)
  .use(staffScanRoutes)
  // ── Health check ────────────────────────────────────────────────────────────
  .get('/health', () => ({ status: 'ok', timestamp: new Date().toISOString() }))
  // ── Start server ────────────────────────────────────────────────────────────
  .listen(process.env.PORT ? parseInt(process.env.PORT) : 3001, ({ hostname, port }) => {
    console.log(`[EMR Backend] Server running at http://${hostname}:${port}`);
    console.log(`[EMR Backend] API routes mounted at /api`);
  });

// `app` is consumed by `.listen()` for its side-effects; reference it once
// to silence no-unused-vars and keep the value alive for any future callers
// (e.g. test harness imports).
void app;