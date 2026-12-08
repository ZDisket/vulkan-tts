import type {
  StatusResponse,
  SynthesizeRequest,
  TakeItem,
  ScriptLineInput,
  ScriptResponse,
} from './types';

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers || {}),
    },
  });
  const text = await res.text();
  let data: any = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    throw new Error(text || `HTTP ${res.status}`);
  }
  if (!res.ok || data?.ok === false) {
    throw new Error(data?.error || `Request failed (${res.status})`);
  }
  return data as T;
}

export const api = {
  getStatus: () => apiJson<StatusResponse>('/api/status'),

  selectModel: (model_id: string, device?: 'auto' | 'gpu' | 'cpu') =>
    apiJson<{ ok: boolean }>('/api/model/select', {
      method: 'POST',
      body: JSON.stringify(device ? { model_id, device } : { model_id }),
    }),

  startDownload: (model_id: string) =>
    apiJson<{ ok: boolean }>('/api/download/start', {
      method: 'POST',
      body: JSON.stringify({ model_id }),
    }),

  cancelDownload: () =>
    apiJson<{ ok: boolean }>('/api/download/cancel', { method: 'POST', body: '{}' }),

  setDevice: (device: 'auto' | 'gpu' | 'cpu') =>
    apiJson<{ ok: boolean }>('/api/worker/config', {
      method: 'POST',
      body: JSON.stringify({ device }),
    }),

  synthesize: (req: SynthesizeRequest) =>
    apiJson<{ ok: boolean; takes: TakeItem[] }>('/api/synthesize', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  synthesizeScript: (
    lines: ScriptLineInput[],
    gap_ms: number,
    temperature: number,
    style_strength: number,
  ) =>
    apiJson<ScriptResponse>('/api/script/synthesize', {
      method: 'POST',
      body: JSON.stringify({ lines, gap_ms, temperature, style_strength }),
    }),

  getHistory: () => apiJson<{ ok: boolean; items: TakeItem[] }>('/api/history'),

  deleteHistory: (id: string) =>
    apiJson<{ ok: boolean }>(`/api/history/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),

  openOutputs: () => apiJson<{ ok: boolean }>('/api/open-outputs', { method: 'POST', body: '{}' }),

  saveAs: (filename: string, suggestedName: string) =>
    apiJson<{ ok: boolean; saved_path?: string; cancelled?: boolean }>('/api/save-as', {
      method: 'POST',
      body: JSON.stringify({ filename, suggested_name: suggestedName }),
    }),
};
