import { type FC } from 'react';

interface DataTableProps {
  columns: Array<{
    key: string;
    header: string;
    render?: (value: unknown, row?: Record<string, unknown>) => React.ReactNode;
  }>;
  data: Record<string, unknown>[];
  isLoading: boolean;
  emptyMessage?: string;
}

export const DataTable: FC<DataTableProps> = ({ columns, data, isLoading, emptyMessage = 'No data' }) => {
  if (isLoading) {
    return (
      <div style={{ padding: '3rem 2rem', textAlign: 'center' }}>
        <p style={{ color: '#94a3b8', fontSize: '0.875rem' }}>Loading...</p>
      </div>
    );
  }

  if (data.length === 0) {
    return (
      <div style={{ padding: '3rem 2rem', textAlign: 'center' }}>
        <p style={{ color: '#94a3b8', fontSize: '0.875rem' }}>{emptyMessage}</p>
      </div>
    );
  }

  return (
    <div style={{ overflowX: 'auto' }}>
      <table style={{ width: '100%', borderCollapse: 'collapse' }}>
        <thead>
          <tr style={{ backgroundColor: '#f8fafc', borderBottom: '1px solid #e2e8f0' }}>
            {columns.map((col) => (
              <th
                key={col.key}
                style={{
                  padding: '0.625rem 1rem',
                  textAlign: 'left',
                  fontSize: '0.75rem',
                  fontWeight: 600,
                  color: '#64748b',
                  textTransform: 'uppercase',
                  letterSpacing: '0.04em',
                  whiteSpace: 'nowrap',
                }}
              >
                {col.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.map((row, rowIdx) => (
            <tr
              key={row.id as string ?? rowIdx}
              style={{ borderBottom: rowIdx < data.length - 1 ? '1px solid #f1f5f9' : 'none' }}
            >
              {columns.map((col) => (
                <td
                  key={col.key}
                  style={{
                    padding: '0.75rem 1rem',
                    fontSize: '0.875rem',
                    color: '#0f172a',
                    verticalAlign: 'middle',
                  }}
                >
                  {col.render
                    ? col.render(row[col.key], row)
                    : (row[col.key] as React.ReactNode)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};
