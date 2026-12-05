import { Elysia } from 'elysia';

/**
 * Security headers plugin.
 * Sets HTTP security headers and removes server identity disclosure.
 */
export const securityHeadersPlugin = new Elysia({ name: 'security-headers' })
  .onBeforeHandle(({ set }) => {
    // Remove X-Powered-By header to not disclose server technology
    delete (set as Record<string, unknown>)['X-Powered-By'];
  })
  .onAfterHandle(({ set, path }) => {
    // Only apply to API routes (skip static assets, etc.)
    if (path.startsWith('/api') || path === '/') {
      set.headers['X-Content-Type-Options'] = 'nosniff';
      set.headers['X-Frame-Options'] = 'DENY';
      set.headers['Strict-Transport-Security'] =
        'max-age=31536000; includeSubDomains';
      set.headers['Referrer-Policy'] = 'no-referrer';
    }
  });
