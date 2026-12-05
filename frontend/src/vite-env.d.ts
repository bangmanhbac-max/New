/**
 * Vite-injected globals.
 *
 * `__STREAMLIT_URL__` is substituted at build time by `vite.config.ts` from
 * the root `.env` (`STREAMLIT_PORT`), so the scanner popup follows the same
 * configuration as the backend and the Streamlit client.
 */
declare const __STREAMLIT_URL__: string;