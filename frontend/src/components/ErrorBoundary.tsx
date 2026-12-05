import { type FC, type ReactNode } from 'react';
import { ErrorBoundary as RErrorBoundary } from 'react-error-boundary';

interface ErrorBoundaryProps {
  children: ReactNode;
  fallback?: ReactNode;
}

export const ErrorBoundary: FC<ErrorBoundaryProps> = ({ children, fallback }) => {
  return (
    <RErrorBoundary
      fallback={
        fallback ?? <FallbackError resetErrorBoundary={() => window.location.reload()} />
      }
    >
      {children}
    </RErrorBoundary>
  );
};

function FallbackError({ resetErrorBoundary }: { resetErrorBoundary: () => void }) {
  return (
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
        Something went wrong
      </h2>
      <p style={{ color: '#64748b', marginBottom: '1.5rem', maxWidth: '360px', fontSize: '0.875rem' }}>
        An unexpected error occurred. Your progress has been saved.
      </p>
      <button
        onClick={resetErrorBoundary}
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
        Reload page
      </button>
    </div>
  );
}
