import { type FC } from 'react';

interface StatusBadgeProps {
  status: string | null;
  size?: 'sm' | 'md';
}

const STATUS_CONFIG: Record<string, { label: string; className: string; dot: string }> = {
  green: {
    label: 'Matched',
    className: 'bg-emerald-50 text-emerald-700 ring-emerald-600/20',
    dot: 'bg-emerald-500',
  },
  red: {
    label: 'Failed',
    className: 'bg-red-50 text-red-700 ring-red-600/20',
    dot: 'bg-red-500',
  },
  gray: {
    label: 'Uncertain',
    className: 'bg-slate-100 text-slate-600 ring-slate-500/20',
    dot: 'bg-slate-400',
  },
};

export const StatusBadge: FC<StatusBadgeProps> = ({ status, size = 'md' }) => {
  const config = STATUS_CONFIG[status ?? ''] ?? STATUS_CONFIG.gray;
  const sizing = size === 'sm' ? 'px-2 py-0.5 text-[0.6875rem]' : 'px-2.5 py-1 text-xs';

  return (
    <span
      className={[
        'inline-flex items-center gap-1.5 rounded-full font-medium ring-1 ring-inset',
        sizing,
        config.className,
      ].join(' ')}
    >
      <span className={['size-1.5 rounded-full', config.dot].join(' ')} />
      {config.label}
    </span>
  );
};