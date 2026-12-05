import { type FC, type ReactNode } from 'react';
import { Outlet } from 'react-router-dom';
import { Sidebar } from './Sidebar';
import { ErrorFallback } from './ErrorFallback';

interface AppShellProps {
  children?: ReactNode;
}

export const AppShell: FC<AppShellProps> = () => {
  return (
    <div className="flex min-h-dvh bg-slate-50">
      <Sidebar />
      <div className="flex min-w-0 flex-1 flex-col">
        <main className="flex-1">
          <div className="px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
            <ErrorFallback>
              <Outlet />
            </ErrorFallback>
          </div>
        </main>
      </div>
    </div>
  );
};