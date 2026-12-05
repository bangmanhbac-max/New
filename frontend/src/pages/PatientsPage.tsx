import { type FC, useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  MagnifyingGlass,
  Plus,
  CaretLeft,
  CaretRight,
  X,
  Users,
} from '@phosphor-icons/react';
import { PatientTable } from '@/components/Patient/PatientTable';
import { PatientForm } from '@/components/Patient/PatientForm';
import { api } from '@/lib/api';

interface Patient {
  id: string;
  fullName: string;
  dob?: string;
  sex?: string;
  bloodType?: string;
  phone?: string;
  consentTimestamp?: number;
  status?: string;
}

export const PatientsPage: FC = () => {
  const queryClient = useQueryClient();
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(1);
  const [showCreate, setShowCreate] = useState(false);
  const pageSize = 20;

  const { data, isLoading } = useQuery({
    queryKey: ['patients', page, search],
    queryFn: async () => {
      const res = await api.get<{
        data: Patient[];
        pagination: { page: number; limit: number; offset: number };
      }>('/patients', {
        params: { page, limit: pageSize, search: search || undefined },
      });
      return {
        items: res.data.data ?? [],
        limit: res.data.pagination?.limit ?? pageSize,
      };
    },
  });

  const items = data?.items ?? [];

  // The backend returns `{ data, pagination }` with no `total` count, so
  // "is there a next page" is derived from a full page being returned.
  const hasNextPage = items.length >= (data?.limit ?? pageSize);

  const deleteMutation = useMutation({
    mutationFn: async (id: string) => {
      await api.delete(`/patients/${id}`);
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['patients'] });
      queryClient.invalidateQueries({ queryKey: ['dashboard-patients'] });
    },
  });

  return (
    <div className="mx-auto max-w-6xl space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Patients
          </h1>
          <p className="mt-1 text-sm text-slate-500">
            {isLoading
              ? 'Loading records...'
              : search
                ? `${items.length} result${items.length === 1 ? '' : 's'} for "${search}"`
                : 'Manage patient records and their stored face data'}
          </p>
        </div>
        <button
          onClick={() => setShowCreate(true)}
          className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-4 py-2.5 text-sm font-medium text-white shadow-sm transition-colors hover:bg-teal-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-teal-600"
        >
          <Plus size={16} weight="bold" />
          Register Patient
        </button>
      </div>

      <div className="relative">
        <MagnifyingGlass
          size={16}
          className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 text-slate-400"
        />
        <input
          type="search"
          placeholder="Search by name..."
          value={search}
          onChange={(e) => {
            setSearch(e.target.value);
            setPage(1);
          }}
          className="w-full max-w-sm rounded-lg border border-slate-300 bg-white py-2.5 pl-10 pr-4 text-sm text-slate-900 placeholder:text-slate-400 focus:border-teal-500 focus:outline-none focus:ring-2 focus:ring-teal-500/20"
        />
      </div>

      <PatientTable
        patients={items}
        isLoading={isLoading}
        onDelete={(id) => deleteMutation.mutate(id)}
      />

      {!isLoading && items.length > 0 && (
        <div className="flex items-center justify-between pt-1">
          <span className="text-sm text-slate-500">
            Page {page} &middot; showing {items.length} record
            {items.length === 1 ? '' : 's'}
          </span>
          <div className="flex items-center gap-2">
            <button
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              disabled={page <= 1}
              aria-label="Previous page"
              className="inline-flex size-9 items-center justify-center rounded-lg border border-slate-300 bg-white text-slate-600 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <CaretLeft size={14} />
            </button>
            <button
              onClick={() => setPage((p) => p + 1)}
              disabled={!hasNextPage}
              aria-label="Next page"
              className="inline-flex size-9 items-center justify-center rounded-lg border border-slate-300 bg-white text-slate-600 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <CaretRight size={14} />
            </button>
          </div>
        </div>
      )}

      {showCreate && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Register patient"
          className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-slate-900/50 p-4 backdrop-blur-sm sm:items-center"
          onClick={(e) => {
            if (e.target === e.currentTarget) setShowCreate(false);
          }}
        >
          <div className="my-8 w-full max-w-lg rounded-2xl bg-white shadow-xl">
            <div className="flex items-center justify-between border-b border-slate-100 px-6 py-4">
              <div className="flex items-center gap-3">
                <span className="flex size-9 items-center justify-center rounded-lg bg-teal-50 text-teal-600">
                  <Users size={18} weight="fill" />
                </span>
                <h2 className="text-base font-semibold text-slate-900">
                  Register Patient
                </h2>
              </div>
              <button
                onClick={() => setShowCreate(false)}
                aria-label="Close dialog"
                className="rounded-lg p-1.5 text-slate-400 transition-colors hover:bg-slate-100 hover:text-slate-600"
              >
                <X size={18} />
              </button>
            </div>
            <div className="px-6 py-5">
              <PatientForm
                onSuccess={() => {
                  setShowCreate(false);
                  queryClient.invalidateQueries({ queryKey: ['patients'] });
                  queryClient.invalidateQueries({ queryKey: ['dashboard-patients'] });
                }}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
};