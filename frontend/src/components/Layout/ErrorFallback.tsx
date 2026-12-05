import { type FC, type ReactNode } from 'react';
import { ErrorBoundary as RErrorBoundary } from 'react-error-boundary';

interface ErrorFallbackProps {
  children?: ReactNode;
  onReset?: () => void;
}

export const ErrorFallback: FC<ErrorFallbackProps> = ({ onReset, children }) => {
  return (
    <RErrorBoundary
      onReset={onReset}
      fallbackRender={({ resetErrorBoundary }) => (
        <div
          style={{
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            minHeight: '60vh',
            padding: '2rem',
            textAlign: 'center',
          }}
        >
          <svg
            width="48"
            height="48"
            viewBox="0 0 24 24"
            fill="none"
            stroke="#dc2626"
            strokeWidth="1.5"
            strokeLinecap="round"
            strokeLinejoin="round"
            style={{ marginBottom: '1.5rem' }}
          >
            <path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3" />
            <path d="M12 9v4" />
            <path d="M12 17h.01" />
          </svg>
          <h2 style={{ fontSize: '1.125rem', fontWeight: 600, marginBottom: '0.5rem', color: '#0f172a' }}>
            Page failed to load
          </h2>
          <p style={{ color: '#64748b', marginBottom: '1.5rem', maxWidth: '360px', fontSize: '0.875rem' }}>
            This page encountered an error. Try refreshing.
          </p>
          <button
            onClick={onReset ?? resetErrorBoundary}
            style={{
              padding: '0.625rem 1.25rem',
              backgroundColor: '#0d9488',
              color: '#ffffff',
              border: 'none',
              borderRadius: '6px',
              fontSize: '0.875rem',
              fontWeight: 500,
              cursor: 'pointer',
            }}
          >
            Try again
          </button>
        </div>
      )}
    >
      {children}
    </RErrorBoundary>
  );
};