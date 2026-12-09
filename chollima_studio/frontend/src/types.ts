export interface Speaker {
  id: number;
  name: string;
}

export interface HardwareInfo {
  probed: boolean;
  has_gpu: boolean;
  discrete_gpu: boolean;
  vram_bytes: number;
  vram_gib: number;
  gpu_name: string;
  recommended_model_id: string;
  recommendation_reason: string;
}

export interface ModelInfo {
  id: 'chollima2-fp16' | 'chollima2-int8' | 'chollima-fp16' | 'moss-int8' | 'moss-fp16';
  family: 'chollima' | 'moss';
  name: string;
  precision: 'fp16' | 'int8';
  precision_label: string;
  legacy: boolean;
  recommended: boolean;
  hf_repo: string;
  ready: boolean;
  missing_bytes: number;
  total_bytes: number;
  gpu_rtf: number;
  cpu_rtf: number;
  vram_gib: number;
  gpu_ram_gib: number;
  cpu_ram_gib: number;
  vocoder: string;
}

export interface DownloadState {
  active: boolean;
  done: boolean;
  cancelled: boolean;
  model_id: string;
  error: string;
  current_file: string;
  file_index: number;
  file_count: number;
  file_bytes: number;
  file_total: number;
  total_bytes: number;
  total_expected: number;
  speed_mbps: number;
}

export interface WorkerState {
  ready: boolean;
  starting: boolean;
  model_id: string;
  model_name: string;
  family: string;
  device: string;
  device_mode: 'auto' | 'gpu' | 'cpu';
  weights: string;
  vocoder: string;
  sample_rate: number;
  tensor_cores: boolean;
  error: string;
}

export interface StatusResponse {
  active_model_id: string;
  active_ready: boolean;
  any_ready: boolean;
  outputs_dir: string;
  hardware?: HardwareInfo;
  models: ModelInfo[];
  download: DownloadState;
  worker: WorkerState;
  speakers: Speaker[];
  emotions: string[];
  platform: string;
}

export interface TakeItem {
  id: string;
  filename: string;
  audio_url: string;
  model_id?: string;
  model_name?: string;
  text: string;
  speaker_id: number;
  speaker: string;
  emotion_id: number;
  emotion: string;
  energy: number;
  style_strength: number;
  temperature: number;
  seed: number;
  frames: number;
  duration: number;
  gen_sec: number;
  dec_sec: number;
  rtf: number;
  sample_rate: number;
  created_at: number;
}

export interface SynthesizeRequest {
  text: string;
  speaker_id: number;
  emotion_id: number;
  energy: number;
  style_strength: number;
  temperature: number;
  top_p: number;
  top_k: number;
  repetition_penalty: number;
  subtalker_temperature: number;
  subtalker_top_p: number;
  subtalker_top_k: number;
  max_frames: number;
  seed: number;
  takes: number;
}

export interface ScriptLineInput {
  id: string;
  text: string;
  speaker_id: number;
  emotion_id: number;
  energy: number;
  seed: number;
}

export interface ScriptLineResult {
  index: number;
  speaker: string;
  emotion: string;
  text: string;
  audio_url: string;
  filename: string;
  duration: number;
  seed: number;
  rtf: number;
}

export interface ScriptResponse {
  ok: boolean;
  combined_url: string;
  combined_filename: string;
  total_duration: number;
  lines: ScriptLineResult[];
  error?: string;
}
