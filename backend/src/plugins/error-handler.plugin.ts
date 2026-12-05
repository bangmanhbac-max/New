import { Elysia } from 'elysia';

/**
 * Global error handler plugin.
 * Handles common Elysia error codes with structured responses.
 *
 * Note: 'UNAUTHORIZED' and 'FORBIDDEN' are NOT Elysia built-in codes —
 * those are thrown by Better Auth or our own guards. Route handlers
 * return those responses directly with `error(401, ...)` / `error(403, ...)`.
 */
export const errorHandlerPlugin = new Elysia({ name: 'error-handler' })
  .onError(({ error, code, set }) => {
    // Log the error for debugging
    console.error(`[error] ${code ?? 'UNKNOWN'}:`, error);

    // Elysia's built-in error codes only
    switch (code) {
      case 'VALIDATION': {
        set.status = 422;
        return {
          error: 'Validation Error',
          code: 'VALIDATION_ERROR',
          details: error,
        };
      }

      case 'NOT_FOUND': {
        set.status = 404;
        return {
          error: 'Resource Not Found',
          code: 'NOT_FOUND',
          details: null,
        };
      }

      case 'PARSE': {
        set.status = 400;
        return {
          error: 'Invalid request body',
          code: 'PARSE_ERROR',
          details: null,
        };
      }

      case 'INTERNAL_SERVER_ERROR':
      default: {
        set.status = 500;
        return {
          error: 'Internal Server Error',
          code: 'INTERNAL_SERVER_ERROR',
          details:
            process.env.NODE_ENV === 'development' ? String(error) : null,
        };
      }
    }
  });
