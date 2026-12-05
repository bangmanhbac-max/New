import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import path from 'path';

/**
 * The root `.env` is the single source of truth for service URLs across the
 * whole stack (backend, frontend, Streamlit). Vite only auto-loads a `.env`
 * sitting next to the project root, so the monorepo-root file is read
 * explicitly here with `loadEnv` and the derived values are handed to
 * `define` / the dev proxy.
 */
export default defineConfig(({ mode }) => {
  // mode 0 => also read `.env`; the remaining args are the `.env.<mode>` files.
  const env = loadEnv(mode, path.resolve(__dirname, '..'), '');

  const backendPort = env.BACKEND_PORT || '3001';
  const backendUrl = env.BACKEND_URL || `http://localhost:${backendPort}`;

  return {
    plugins: [react(), tailwindcss()],
    resolve: {
      alias: {
        '@': path.resolve(__dirname, './src'),
      },
    },
    optimizeDeps: {
      exclude: ['onnxruntime-web'],
    },
    // Injected into the bundle so the Streamlit popup URL follows .env too.
    define: {
      __STREAMLIT_URL__: JSON.stringify(
        `http://localhost:${env.STREAMLIT_PORT || '8501'}`
      ),
    },
    server: {
      headers: {
        // Allow cross-origin popups (Streamlit on :8501) to keep `window.opener`
        // so `postMessage` works between :5173 and :8501.
        'Cross-Origin-Opener-Policy': 'same-origin-allow-popups',
      },
      port: Number(env.FRONTEND_PORT) || 5173,
      proxy: {
        '/api': {
          target: backendUrl,
          changeOrigin: true,
          ws: true,
        },
      },
    },
  };
});