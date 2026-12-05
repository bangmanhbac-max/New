import { type FC, useId, useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { CheckCircle, X } from '@phosphor-icons/react';
import { api } from '@/lib/api';

interface RecognitionConfigMap {
  t_match: number;
  t_reject: number;
  margin: number;
  min_sharpness: number;
  max_yaw_deg: number;
  min_face_px: number;
  max_face_px: number;
  frame_window: number;
  fas_live_threshold: number;
  fas_vote_frames: number;
}

const SETTING_DEFINITIONS: Array<{
  key: keyof RecognitionConfigMap;
  label: string;
  description: string;
}> = [
  {
    key: 't_match',
    label: 'Match Threshold (t_match)',
    description: 'Maximum cosine distance for a GREEN biometric match (default 0.35)',
  },
  {
    key: 't_reject',
    label: 'Reject Threshold (t_reject)',
    description: 'Distance above which a face is treated as unknown GRAY (default 0.50)',
  },
  {
    key: 'margin',
    label: 'Disambiguation Margin',
    description: 'Minimum gap (d2 - d1) between 1st and 2nd candidate for GREEN (default 0.10)',
  },
  {
    key: 'fas_live_threshold',
    label: 'Anti-Spoof Live Threshold (MiniFASNet)',
    description: 'Minimum p_live probability required to pass passive liveness (default 0.50)',
  },
  {
    key: 'fas_vote_frames',
    label: 'Liveness Vote Window',
    description: 'Number of consecutive frames used for passive liveness voting (default 5)',
  },
  {
    key: 'min_sharpness',
    label: 'Minimum Sharpness (Laplacian)',
    description: 'Minimum Laplacian variance to accept a frame into embedding (default 100)',
  },
  {
    key: 'max_yaw_deg',
    label: 'Max Head Yaw (degrees)',
    description: 'Maximum allowed head rotation angle from frontal (default 25)',
  },
  {
    key: 'frame_window',
    label: 'Multi-Frame Aggregation Window',
    description: 'Frames averaged before recognition API call (default 5)',
  },
];

export const SettingsPage: FC = () => {
  const queryClient = useQueryClient();

  const { data: config, isLoading } = useQuery({
    queryKey: ['recognition-config'],
    queryFn: async () => {
      const res = await api.get<{ data: RecognitionConfigMap }>('/config/recognition');
      return res.data.data;
    },
  });

  const updateMutation = useMutation({
    mutationFn: async (payload: { key: string; value: string }) => {
      const res = await api.put('/config', payload);
      return res.data;
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['recognition-config'] });
    },
  });

  const handleSave = (key: string, value: string) => {
    updateMutation.mutate({ key, value: value.trim() });
  };

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
          System Settings
        </h1>
        <p className="mt-1 text-sm text-slate-500">
          Configure dual-threshold recognition, quality gate, and MiniFASNet anti-spoofing parameters
        </p>
      </div>

      {isLoading ? (
        <div className="space-y-3">
          {[...Array(5)].map((_, i) => (
            <div
              key={i}
              className="h-24 animate-pulse rounded-xl border border-slate-200 bg-white"
            />
          ))}
        </div>
      ) : (
        <div className="space-y-3">
          {SETTING_DEFINITIONS.map((def) => (
            <SettingRow
              key={def.key}
              label={def.label}
              description={def.description}
              value={String(config?.[def.key] ?? '')}
              onSave={(v) => handleSave(def.key, v)}
            />
          ))}
        </div>
      )}

      {updateMutation.isSuccess && (
        <p className="inline-flex items-center gap-2 rounded-lg bg-emerald-50 px-4 py-2.5 text-sm font-medium text-emerald-700">
          <CheckCircle size={16} weight="fill" />
          Settings saved and applied to pipeline.
        </p>
      )}
      {updateMutation.isError && (
        <p className="rounded-lg bg-red-50 px-4 py-2.5 text-sm font-medium text-red-700">
          Failed to save settings.
        </p>
      )}
    </div>
  );
};

function SettingRow({
  label,
  description,
  value,
  onSave,
}: {
  label: string;
  description: string;
  value: string;
  onSave: (value: string) => void;
}) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(value);
  const inputId = useId();

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <label htmlFor={inputId} className="text-sm font-medium text-slate-900">
            {label}
          </label>
          <div className="mt-0.5 text-sm text-slate-500">{description}</div>
        </div>
        {!editing ? (
          <div className="flex shrink-0 items-center gap-3">
            <span className="rounded-md bg-slate-100 px-2.5 py-1 font-mono text-xs font-semibold text-slate-700 tabular-nums">
              {value}
            </span>
            <button
              onClick={() => {
                setDraft(value);
                setEditing(true);
              }}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-600 transition-colors hover:bg-slate-50 hover:text-slate-900"
            >
              Edit
            </button>
          </div>
        ) : (
          <div className="flex shrink-0 gap-2">
            <input
              id={inputId}
              type="number"
              step="any"
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              aria-label={label}
              className="w-28 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm text-slate-700 focus:border-teal-500 focus:outline-none focus:ring-2 focus:ring-teal-500/20"
            />
            <button
              onClick={() => {
                onSave(draft);
                setEditing(false);
              }}
              className="rounded-lg bg-teal-600 px-3 py-1.5 text-sm font-medium text-white transition-colors hover:bg-teal-700"
            >
              Save
            </button>
            <button
              onClick={() => setEditing(false)}
              aria-label="Cancel edit"
              className="rounded-lg border border-slate-300 bg-white p-1.5 text-slate-500 transition-colors hover:bg-slate-50"
            >
              <X size={15} />
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
