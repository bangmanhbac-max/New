import { type FC } from 'react';

interface LoadingSpinnerProps {
  size?: 'sm' | 'md' | 'lg';
  label?: string;
}

export const LoadingSpinner: FC<LoadingSpinnerProps> = ({ size = 'md', label }) => {
  const sizes = { sm: 16, md: 24, lg: 40 };
  const px = sizes[size];

  return (
    <div
      role="status"
      aria-label={label ?? 'Loading'}
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        justifyContent: 'center',
      }}
    >
      <div
        style={{
          width: px,
          height: px,
          border: '2px solid #e2e8f0',
          borderTopColor: '#0d9488',
          borderRadius: '50%',
          animation: 'spin 0.7s linear infinite',
        }}
      />
      <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>
      {label && (
        <span style={{ marginLeft: '0.5rem', fontSize: '0.875rem', color: '#64748b' }}>
          {label}
        </span>
      )}
    </div>
  );
};
