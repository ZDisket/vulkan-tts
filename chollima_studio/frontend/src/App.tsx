import React, { useEffect, useMemo, useRef, useState, useCallback } from 'react';
import {
  Play,
  Pause,
  Sparkles,
  Download,
  FolderOpen,
  Sun,
  Moon,
  SlidersHorizontal,
  ChevronDown,
  ChevronUp,
  Search,
  Trash2,
  Plus,
  Cpu,
  Zap,
  RotateCcw,
  Waves,
  Activity,
  History as HistoryIcon,
  MessageSquareText,
  Mic2,
  CheckCircle2,
  AlertCircle,
  Loader2,
  Save,
  X,
  Repeat,
  Volume2,
  Layers,
  HardDrive,
  Gauge,
} from 'lucide-react';
import { api } from './api';
import appIconUrl from './app_icon.png';
import {
  analyzeAudioBuffer,
  drawSpectrogram,
  drawWaveform,
  type AnalyzedAudio,
} from './audioViz';
import type {
  StatusResponse,
  ModelInfo,
  TakeItem,
  ScriptLineInput,
  ScriptResponse,
} from './types';

const EMOTION_COLORS: Record<string, string> = {
  Neutral: '#475569',
  Happy: '#0d9488',
  Sad: '#3b82f6',
  Angry: '#e11d48',
  Annoyed: '#c026d3',
  Fearful: '#7c3aed',
  Surprised: '#2563eb',
  Calm: '#0284c7',
  Disgusted: '#65a30d',
  Whispering: '#6366f1',
  Nonverbal: '#0891b2',
  Shouting: '#ea580c',
};

const QUICK_SPEAKERS = [31, 43, 41, 39, 9, 5, 19, 11];

function fmtBytes(b: number): string {
  if (b >= 1024 ** 3) return `${(b / 1024 ** 3).toFixed(2)} GiB`;
  if (b >= 1024 ** 2) return `${(b / 1024 ** 2).toFixed(1)} MiB`;
  if (b >= 1024) return `${(b / 1024).toFixed(0)} KiB`;
  return `${b} B`;
}

function fmtTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00.0';
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${m}:${s < 10 ? '0' : ''}${s.toFixed(1)}`;
}

// ============================================================================
// Reusable 48 kHz Waveform + Matplotlib Magma Spectrogram Player
// ============================================================================
function AudioPlayerCard({
  audioUrl,
  filename,
  title,
  subtitle,
  accent,
  dark,
  autoPlay,
  playTrigger,
  onSaveAs,
}: {
  audioUrl: string;
  filename: string;
  title: string;
  subtitle: string;
  accent: string;
  dark: boolean;
  autoPlay?: boolean;
  playTrigger?: number;
  onSaveAs: (filename: string, suggested: string) => void;
}) {
  const [vizMode, setVizMode] = useState<'spectrogram' | 'waveform'>('spectrogram');
  const [analyzed, setAnalyzed] = useState<AnalyzedAudio | null>(null);
  const [playing, setPlaying] = useState(false);
  const [loop, setLoop] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rafRef = useRef<number>(0);
  const pendingAutoPlayRef = useRef(false);

  useEffect(() => {
    if (!autoPlay) return;
    pendingAutoPlayRef.current = true;
    const a = audioRef.current;
    if (!a) return;
    a.currentTime = 0;
    const p = a.play();
    if (p) {
      p.then(() => {
        pendingAutoPlayRef.current = false;
      }).catch(() => {});
    }
  }, [audioUrl, playTrigger, autoPlay]);

  useEffect(() => {
    let cancelled = false;
    setAnalyzed(null);
    setPlaying(false);
    setCurrentTime(0);

    (async () => {
      try {
        const resp = await fetch(audioUrl);
        const arr = await resp.arrayBuffer();
        const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
        const ctx = new AudioCtx({ sampleRate: 48000 });
        const buf = await ctx.decodeAudioData(arr);
        await ctx.close();
        if (!cancelled) {
          const info = analyzeAudioBuffer(buf);
          setAnalyzed(info);
          setDuration(info.duration);
        }
      } catch (e) {
        console.error('Audio decode error:', e);
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [audioUrl]);

  const redraw = useCallback(
    (cur: number, dur: number) => {
      const c = canvasRef.current;
      if (!c || !analyzed) return;
      const prog = dur > 0 ? Math.max(0, Math.min(1, cur / dur)) : 0;
      if (vizMode === 'spectrogram') {
        drawSpectrogram(c, analyzed, prog, dark, accent);
      } else {
        drawWaveform(c, analyzed, prog, dark, accent);
      }
    },
    [analyzed, vizMode, dark, accent],
  );

  useEffect(() => {
    redraw(currentTime, duration);
  }, [redraw, currentTime, duration]);

  useEffect(() => {
    if (!playing) {
      cancelAnimationFrame(rafRef.current);
      return;
    }
    const tick = () => {
      const a = audioRef.current;
      if (a) {
        setCurrentTime(a.currentTime);
        redraw(a.currentTime, a.duration || duration);
      }
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafRef.current);
  }, [playing, redraw, duration]);

  const togglePlay = () => {
    const a = audioRef.current;
    if (!a) return;
    if (a.paused) a.play().catch(() => {});
    else a.pause();
  };

  const handleScrub = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const a = audioRef.current;
    const c = canvasRef.current;
    if (!a || !c || !duration) return;
    const rect = c.getBoundingClientRect();
    const padLeftFrac = vizMode === 'spectrogram' ? 52 / c.width : 14 / c.width;
    const padRightFrac = vizMode === 'spectrogram' ? 12 / c.width : 14 / c.width;
    const relX = (e.clientX - rect.left) / rect.width;
    const frac = Math.max(0, Math.min(1, (relX - padLeftFrac) / (1 - padLeftFrac - padRightFrac)));
    a.currentTime = frac * duration;
    setCurrentTime(a.currentTime);
    redraw(a.currentTime, duration);
  };

  return (
    <div
      className={`rounded-2xl border p-4 transition-colors ${
        dark ? 'bg-slate-900/80 border-slate-800' : 'bg-white border-slate-200/90 shadow-sm'
      }`}
    >
      <audio
        ref={audioRef}
        src={audioUrl}
        loop={loop}
        onCanPlay={(e) => {
          if (pendingAutoPlayRef.current && autoPlay) {
            pendingAutoPlayRef.current = false;
            e.currentTarget.play().catch(() => {});
          }
        }}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => {
          setPlaying(false);
          setCurrentTime(0);
        }}
        onLoadedMetadata={(e) => {
          const d = e.currentTarget.duration;
          if (Number.isFinite(d) && d > 0) setDuration(d);
        }}
      />

      <div className="flex items-center justify-between gap-3 mb-3">
        <div className="flex items-center gap-3 min-w-0">
          <button
            onClick={togglePlay}
            className="w-10 h-10 rounded-xl flex items-center justify-center text-white shadow-sm shrink-0 cursor-pointer transition-transform active:scale-95"
            style={{ backgroundColor: accent }}
            title="Play / Pause"
          >
            {playing ? <Pause className="w-5 h-5" /> : <Play className="w-5 h-5 ml-0.5" />}
          </button>
          <div className="min-w-0">
            <div className="font-semibold text-sm truncate">{title}</div>
            <div className={`text-xs truncate ${dark ? 'text-slate-400' : 'text-slate-500'}`}>
              {subtitle}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <span
            className={`font-mono text-xs px-2 py-1 rounded-lg ${
              dark ? 'bg-slate-800 text-slate-300' : 'bg-slate-100 text-slate-600'
            }`}
          >
            {fmtTime(currentTime)} / {fmtTime(duration)}
          </span>

          <button
            onClick={() => setLoop((v) => !v)}
            className={`p-2 rounded-lg border text-xs cursor-pointer transition-colors ${
              loop
                ? 'bg-indigo-600 text-white border-indigo-600'
                : dark
                  ? 'border-slate-700 text-slate-400 hover:text-slate-200'
                  : 'border-slate-200 text-slate-500 hover:text-slate-800'
            }`}
            title="Loop playback"
          >
            <Repeat className="w-3.5 h-3.5" />
          </button>

          <div
            className={`flex rounded-lg border p-0.5 ${
              dark ? 'border-slate-700 bg-slate-800/80' : 'border-slate-200 bg-slate-100'
            }`}
          >
            <button
              onClick={() => setVizMode('spectrogram')}
              className={`px-2 py-1 rounded-md text-xs font-medium flex items-center gap-1 cursor-pointer transition-colors ${
                vizMode === 'spectrogram'
                  ? dark
                    ? 'bg-slate-700 text-white'
                    : 'bg-white text-slate-900 shadow-xs'
                  : dark
                    ? 'text-slate-400'
                    : 'text-slate-500'
              }`}
              title="48 kHz Magma Spectrogram"
            >
              <Activity className="w-3.5 h-3.5" />
              <span>Spec</span>
            </button>
            <button
              onClick={() => setVizMode('waveform')}
              className={`px-2 py-1 rounded-md text-xs font-medium flex items-center gap-1 cursor-pointer transition-colors ${
                vizMode === 'waveform'
                  ? dark
                    ? 'bg-slate-700 text-white'
                    : 'bg-white text-slate-900 shadow-xs'
                  : dark
                    ? 'text-slate-400'
                    : 'text-slate-500'
              }`}
              title="Waveform"
            >
              <Waves className="w-3.5 h-3.5" />
              <span>Wave</span>
            </button>
          </div>

          <button
            onClick={() => onSaveAs(filename, filename)}
            className={`px-2.5 py-1.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 cursor-pointer transition-colors ${
              dark
                ? 'border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700'
                : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100'
            }`}
            title="Save WAV file"
          >
            <Save className="w-3.5 h-3.5" />
            <span>Save WAV</span>
          </button>
        </div>
      </div>

      <div
        className={`rounded-xl overflow-hidden border relative ${
          dark ? 'border-slate-800 bg-black' : 'border-slate-200 bg-black'
        }`}
      >
        <canvas
          ref={canvasRef}
          width={920}
          height={176}
          onClick={handleScrub}
          className="w-full h-44 block cursor-pointer"
        />
        {!analyzed && (
          <div className="absolute inset-0 flex items-center justify-center text-xs text-slate-400 gap-2">
            <Loader2 className="w-4 h-4 animate-spin" />
            Analyzing 48 kHz audio…
          </div>
        )}
      </div>
    </div>
  );
}

// ============================================================================
// Model Picker & Downloader Screen (Chollima 2 + VRAM Recommendation + Legacy)
// ============================================================================
function ModelManagerView({
  status,
  dark,
  onSelectModel,
  onDownloadModel,
  onCancelDownload,
}: {
  status: StatusResponse;
  dark: boolean;
  onSelectModel: (id: string) => void;
  onDownloadModel: (id: string) => void;
  onCancelDownload: () => void;
}) {
  const [mossPrec, setMossPrec] = useState<'int8' | 'fp16'>(
    status.active_model_id === 'moss-fp16' ? 'fp16' : 'int8',
  );

  const chollima2Fp16 = status.models.find((m) => m.id === 'chollima2-fp16');
  const chollima2Int8 = status.models.find((m) => m.id === 'chollima2-int8');
  const chollimaLegacy = status.models.find((m) => m.id === 'chollima-fp16');
  const mossInt8 = status.models.find((m) => m.id === 'moss-int8');
  const mossFp16 = status.models.find((m) => m.id === 'moss-fp16');
  const mossActive = mossPrec === 'fp16' ? mossFp16 : mossInt8;

  const hw = status.hardware;
  const dl = status.download;

  const recommendedModel = status.models.find((m) => m.recommended);

  const renderCard = (
    model: ModelInfo | undefined,
    title: string,
    tagline: string,
    badge: string,
    accentClass: string,
    precToggle?: React.ReactNode,
  ) => {
    if (!model) return null;
    const isDownloadingThis = dl.active && dl.model_id === model.id;
    const isLoaded = status.worker.ready && status.worker.model_id === model.id;
    const isStarting = status.worker.starting && status.worker.model_id === model.id;
    const isRecommended = model.recommended;
    const pct =
      isDownloadingThis && dl.total_expected > 0
        ? Math.min(100, (dl.total_bytes / dl.total_expected) * 100)
        : 0;

    return (
      <div
        className={`rounded-3xl border p-6 flex flex-col justify-between transition-all ${
          isLoaded
            ? dark
              ? 'bg-slate-900 border-teal-500/60 ring-2 ring-teal-500/20'
              : 'bg-white border-teal-500/60 ring-2 ring-teal-500/20 shadow-md'
            : isRecommended
              ? dark
                ? 'bg-slate-900 border-indigo-500/50 ring-1 ring-indigo-500/25'
                : 'bg-white border-indigo-400/70 ring-1 ring-indigo-500/20 shadow-md'
              : model.legacy
                ? dark
                  ? 'bg-slate-900/60 border-slate-800/80'
                  : 'bg-white/80 border-slate-200/80 shadow-xs'
                : dark
                  ? 'bg-slate-900/90 border-slate-800'
                  : 'bg-white border-slate-200 shadow-sm'
        }`}
      >
        <div>
          {/* Top badge & precision selector */}
          <div className="flex items-center justify-between gap-2 mb-3 flex-wrap">
            <div className="flex items-center gap-1.5 flex-wrap">
              <span
                className={`font-mono text-[11px] font-bold px-2.5 py-1 rounded-lg ${accentClass}`}
              >
                {badge}
              </span>
              {isRecommended && (
                <span
                  className={`font-mono text-[11px] font-bold px-2.5 py-1 rounded-lg flex items-center gap-1 ${
                    dark
                      ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                      : 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                  }`}
                >
                  <Sparkles className="w-3 h-3" />
                  RECOMMENDED
                </span>
              )}
            </div>
            {precToggle || (
              <span
                className={`font-mono text-[11px] font-bold px-2.5 py-1 rounded-lg ${
                  dark ? 'bg-slate-800 text-slate-300' : 'bg-slate-100 text-slate-600'
                }`}
              >
                {model.precision_label.toUpperCase()}
              </span>
            )}
          </div>

          <h2 className="text-xl font-extrabold tracking-tight mb-1">{title}</h2>
          <p className={`text-xs mb-4 ${dark ? 'text-slate-400' : 'text-slate-500'}`}>
            {tagline}
          </p>

          {/* Exact Repo Performance & Memory Benchmarks (Shown BEFORE Downloading) */}
          <div className="grid grid-cols-2 gap-2.5 mb-4">
            <div
              className={`rounded-2xl border p-3 ${
                dark ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200/80'
              }`}
            >
              <div className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-500 mb-1">
                <Gauge className="w-3.5 h-3.5 text-teal-500" />
                Speed (NVIDIA GPU)
              </div>
              <div className="font-mono text-2xl font-extrabold text-teal-600 dark:text-teal-400">
                {model.gpu_rtf.toFixed(2)}×{' '}
                <span className="text-xs font-semibold text-slate-400">RT</span>
              </div>
              <div className="font-mono text-[11px] text-slate-400 mt-0.5">
                Native CPU: {model.cpu_rtf.toFixed(2)}× RT
              </div>
            </div>

            <div
              className={`rounded-2xl border p-3 ${
                dark ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200/80'
              }`}
            >
              <div className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-500 mb-1">
                <HardDrive className="w-3.5 h-3.5 text-indigo-500" />
                Peak VRAM
              </div>
              <div className="font-mono text-2xl font-extrabold text-indigo-600 dark:text-indigo-400">
                {model.vram_gib.toFixed(2)}{' '}
                <span className="text-xs font-semibold text-slate-400">GiB</span>
              </div>
              <div className="font-mono text-[11px] text-slate-400 mt-0.5">
                RAM: +{model.gpu_ram_gib.toFixed(2)}G GPU · {model.cpu_ram_gib.toFixed(2)}G CPU
              </div>
            </div>
          </div>

          <div
            className={`flex items-center justify-between text-xs px-3 py-2 rounded-xl mb-4 font-mono ${
              dark ? 'bg-slate-950/70 text-slate-400' : 'bg-slate-50 text-slate-500'
            }`}
          >
            <span className="truncate">HF: {model.hf_repo}</span>
            <span className="font-bold shrink-0 ml-2">
              {model.ready ? 'Downloaded' : fmtBytes(model.missing_bytes || model.total_bytes)}
            </span>
          </div>
        </div>

        {/* Download Progress or Action Button */}
        <div>
          {isDownloadingThis ? (
            <div className="space-y-2.5">
              <div className="flex items-center justify-between text-[11px] font-mono">
                <span className="font-semibold truncate">
                  [{dl.file_index + 1}/{dl.file_count}] {dl.current_file}
                </span>
                <span className="text-slate-400 shrink-0 ml-2">
                  {dl.speed_mbps.toFixed(1)} MB/s
                </span>
              </div>
              <div
                className={`h-2.5 rounded-full overflow-hidden ${
                  dark ? 'bg-slate-800' : 'bg-slate-100'
                }`}
              >
                <div
                  className="h-full rounded-full bg-gradient-to-r from-indigo-600 to-teal-500 transition-all duration-300"
                  style={{ width: `${pct.toFixed(1)}%` }}
                />
              </div>
              <div className="flex items-center justify-between text-xs">
                <span className="font-mono text-teal-600 dark:text-teal-400 font-semibold">
                  {pct.toFixed(1)}% · {fmtBytes(dl.total_bytes)} / {fmtBytes(dl.total_expected)}
                </span>
                <button
                  onClick={onCancelDownload}
                  className={`px-2.5 py-1 rounded-lg border text-xs font-semibold cursor-pointer ${
                    dark
                      ? 'border-slate-700 text-slate-300 hover:bg-slate-800'
                      : 'border-slate-200 text-slate-600 hover:bg-slate-100'
                  }`}
                >
                  Pause
                </button>
              </div>
            </div>
          ) : isLoaded ? (
            <div className="w-full py-3 rounded-2xl bg-teal-500/15 text-teal-700 dark:text-teal-300 border border-teal-500/30 font-bold text-sm flex items-center justify-center gap-2">
              <CheckCircle2 className="w-4 h-4" />
              Active & Loaded ({model.precision_label})
            </div>
          ) : isStarting ? (
            <div className="w-full py-3 rounded-2xl bg-indigo-500/15 text-indigo-600 dark:text-indigo-300 font-bold text-sm flex items-center justify-center gap-2">
              <Loader2 className="w-4 h-4 animate-spin" />
              Loading into memory…
            </div>
          ) : model.ready ? (
            <button
              onClick={() => onSelectModel(model.id)}
              disabled={dl.active}
              className="w-full py-3 rounded-2xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white font-bold text-sm shadow-sm flex items-center justify-center gap-2 cursor-pointer transition-all active:scale-[0.99]"
            >
              <Zap className="w-4 h-4" />
              Switch to {model.name} ({model.precision_label})
            </button>
          ) : (
            <button
              onClick={() => onDownloadModel(model.id)}
              disabled={dl.active}
              className={`w-full py-3 rounded-2xl font-bold text-sm flex items-center justify-center gap-2 cursor-pointer transition-all active:scale-[0.99] disabled:opacity-45 ${
                model.legacy
                  ? dark
                    ? 'bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700'
                    : 'bg-slate-100 hover:bg-slate-200 text-slate-800 border border-slate-200'
                  : 'bg-gradient-to-r from-indigo-600 to-teal-600 hover:from-indigo-500 hover:to-teal-500 text-white shadow-md shadow-indigo-600/15'
              }`}
            >
              <Download className="w-4 h-4" />
              Download {model.name} {model.precision_label} ({fmtBytes(model.missing_bytes || model.total_bytes)})
            </button>
          )}
        </div>
      </div>
    );
  };

  return (
    <main className="flex-1 max-w-5xl w-full mx-auto px-5 py-8 space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-extrabold tracking-tight">Choose Your Voice Model</h1>
          <p className={`text-sm mt-1 ${dark ? 'text-slate-400' : 'text-slate-500'}`}>
            Compare speed and VRAM before downloading. Weights stream directly from Hugging Face into local <span className="font-mono">assets/</span> (resumable).
          </p>
        </div>
        <span className="font-mono text-xs text-slate-400">All models decode at 48 kHz (iSTFTNet3)</span>
      </div>

      {/* Auto-Detected GPU / VRAM Recommendation Banner */}
      {hw && (
        <div
          className={`rounded-2xl border px-4 py-3.5 flex flex-wrap items-center justify-between gap-3 ${
            dark
              ? 'bg-indigo-950/35 border-indigo-500/30 text-slate-200'
              : 'bg-indigo-50/70 border-indigo-200 text-slate-800'
          }`}
        >
          <div className="flex items-start gap-3">
            <div
              className={`p-2 rounded-xl shrink-0 ${
                dark ? 'bg-indigo-500/20 text-indigo-300' : 'bg-indigo-100 text-indigo-700'
              }`}
            >
              <Cpu className="w-4 h-4" />
            </div>
            <div>
              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-xs font-extrabold tracking-tight">
                  {hw.has_gpu
                    ? `Detected GPU: ${hw.gpu_name || 'Vulkan GPU'} (${hw.vram_gib.toFixed(1)} GiB VRAM)`
                    : 'No dedicated Vulkan GPU detected · Native SIMD CPU mode'}
                </span>
                {recommendedModel && (
                  <span
                    className={`font-mono text-[11px] font-bold px-2 py-0.5 rounded-md ${
                      dark ? 'bg-teal-500/20 text-teal-300' : 'bg-teal-100 text-teal-800'
                    }`}
                  >
                    Recommended: {recommendedModel.name} · {recommendedModel.precision_label}
                  </span>
                )}
              </div>
              <p className={`text-xs mt-1 ${dark ? 'text-slate-400' : 'text-slate-600'}`}>
                {hw.recommendation_reason}
              </p>
            </div>
          </div>
        </div>
      )}

      {dl.error && !dl.active && (
        <div className="flex items-center gap-2 text-xs text-rose-600 bg-rose-50 dark:bg-rose-950/50 dark:text-rose-300 border border-rose-200 dark:border-rose-900 rounded-xl px-4 py-3">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{dl.error}</span>
        </div>
      )}

      {/* Primary Section: Chollima 2 (1.7B) */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <h2 className="text-sm font-extrabold uppercase tracking-wider text-indigo-600 dark:text-indigo-400">
              Chollima 2 (1.7B)
            </h2>
            <span
              className={`font-mono text-[11px] px-2 py-0.5 rounded-md font-bold ${
                dark ? 'bg-teal-500/15 text-teal-300' : 'bg-teal-50 text-teal-700'
              }`}
            >
              LATEST
            </span>
          </div>
          <span className="text-xs text-slate-400">44 voices · 11 emotions + continuous energy</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {renderCard(
            chollima2Fp16,
            'Chollima 2 · Full FP16',
            'Unquantized 1.7B Talker + FP16 Code Predictor. Maximum fidelity and dynamic range for 8 GiB+ GPUs.',
            '1.7B · FULL FP16',
            dark ? 'bg-indigo-500/15 text-indigo-300' : 'bg-indigo-50 text-indigo-700',
          )}

          {renderCard(
            chollima2Int8,
            'Chollima 2 · Mixed-B',
            'INT8 28-layer Talker + full FP16 Code Predictor, embeddings & conditioning. Near-lossless quality in 2.15 GiB VRAM.',
            '1.7B · MIXED-B QUANT',
            dark ? 'bg-teal-500/15 text-teal-300' : 'bg-teal-50 text-teal-700',
          )}
        </div>
      </section>

      {/* Legacy Models Section */}
      <section className="space-y-3 pt-2">
        <div className="flex items-center justify-between border-t pt-5 border-slate-200/80 dark:border-slate-800">
          <div className="flex items-center gap-2">
            <h2 className="text-sm font-extrabold uppercase tracking-wider text-slate-500">
              Legacy Models
            </h2>
            <span
              className={`font-mono text-[11px] px-2 py-0.5 rounded-md font-bold ${
                dark ? 'bg-slate-800 text-slate-400' : 'bg-slate-100 text-slate-500'
              }`}
            >
              PREVIOUS GEN
            </span>
          </div>
          <span className="text-xs text-slate-400">Still downloadable &amp; fully supported</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {renderCard(
            chollimaLegacy,
            'Chollima (0.6B)',
            'First-gen Qwen3-TTS 0.6B · 44 voices · 11 emotions · ultra-lean 1.56 GiB VRAM footprint.',
            'LEGACY · 0.6B',
            dark ? 'bg-slate-800 text-slate-300' : 'bg-slate-100 text-slate-600',
          )}

          {renderCard(
            mossActive,
            'MOSS-TTS-PNY',
            'Legacy global+local transformer · 44 voices · 12 emotions (incl. Calm) + continuous energy.',
            'LEGACY · MOSS',
            dark ? 'bg-slate-800 text-slate-300' : 'bg-slate-100 text-slate-600',
            <div
              className={`flex rounded-lg border p-0.5 ${
                dark ? 'border-slate-700 bg-slate-950' : 'border-slate-200 bg-slate-100'
              }`}
            >
              {(['int8', 'fp16'] as const).map((p) => (
                <button
                  key={p}
                  onClick={() => setMossPrec(p)}
                  className={`px-2.5 py-1 rounded-md font-mono text-[11px] font-bold cursor-pointer transition-colors ${
                    mossPrec === p
                      ? 'bg-indigo-600 text-white shadow-xs'
                      : dark
                        ? 'text-slate-400 hover:text-slate-200'
                        : 'text-slate-500 hover:text-slate-900'
                  }`}
                >
                  {p.toUpperCase()}
                </button>
              ))}
            </div>,
          )}
        </div>
      </section>
    </main>
  );
}

// ============================================================================
// Main Studio Application
// ============================================================================
export default function App() {
  const [dark, setDark] = useState(false);
  const [tab, setTab] = useState<'studio' | 'script' | 'history' | 'models'>('studio');
  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [toast, setToast] = useState<{ kind: 'info' | 'error'; msg: string } | null>(null);

  // Studio controls
  const [text, setText] = useState(
    'Shh... keep your voice down. Nobody else knows about this secret wing of the library.',
  );
  const [speakerId, setSpeakerId] = useState(31);
  const [speakerSearch, setSpeakerSearch] = useState('');
  const [emotionId, setEmotionId] = useState(8);
  const [energy, setEnergy] = useState(0.25);
  const [takesCount, setTakesCount] = useState<1 | 3 | 5>(1);
  const [showAdvanced, setShowAdvanced] = useState(false);

  // Sampling params
  const [temperature, setTemperature] = useState(0.9);
  const [styleStrength, setStyleStrength] = useState(1.0);
  const [topP, setTopP] = useState(1.0);
  const [topK, setTopK] = useState(50);
  const [repPenalty, setRepPenalty] = useState(1.05);
  const [subTemp, setSubTemp] = useState(0.9);
  const [subTopP, setSubTopP] = useState(1.0);
  const [subTopK, setSubTopK] = useState(50);
  const [maxFrames, setMaxFrames] = useState(400);
  const [seed, setSeed] = useState(-1);

  // Generation results
  const [generating, setGenerating] = useState(false);
  const [takes, setTakes] = useState<TakeItem[]>([]);
  const [selectedTakeIdx, setSelectedTakeIdx] = useState(0);
  const [autoPlay, setAutoPlay] = useState(true);
  const [playTrigger, setPlayTrigger] = useState(0);

  // History
  const [history, setHistory] = useState<TakeItem[]>([]);
  const [historySearch, setHistorySearch] = useState('');
  const [historyPlaying, setHistoryPlaying] = useState<TakeItem | null>(null);

  // Dialogue script mode
  const [scriptLines, setScriptLines] = useState<ScriptLineInput[]>([
    {
      id: 'l1',
      speaker_id: 31,
      emotion_id: 8,
      energy: 0.22,
      seed: -1,
      text: 'Shh... keep your voice down. Nobody else knows about this secret wing of the library.',
    },
    {
      id: 'l2',
      speaker_id: 41,
      emotion_id: 10,
      energy: 0.96,
      seed: -1,
      text: 'Move it, maggots! Push that cart up the hill before sunset, or you are all doing laps!',
    },
    {
      id: 'l3',
      speaker_id: 39,
      emotion_id: 10,
      energy: 0.95,
      seed: -1,
      text: "Yeah, that's right! I took out three of you before lunch, and I didn't even break a sweat, pal!",
    },
  ]);
  const [scriptGapMs, setScriptGapMs] = useState(450);
  const [scriptBusy, setScriptBusy] = useState(false);
  const [scriptResult, setScriptResult] = useState<ScriptResponse | null>(null);

  const showToast = useCallback((msg: string, kind: 'info' | 'error' = 'info') => {
    setToast({ msg, kind });
    setTimeout(() => setToast((cur) => (cur?.msg === msg ? null : cur)), 3800);
  }, []);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
  }, [dark]);

  // Set browser/WebView2 favicon to crimmyhorse icon
  useEffect(() => {
    let link = document.querySelector<HTMLLinkElement>("link[rel='icon']");
    if (!link) {
      link = document.createElement('link');
      link.rel = 'icon';
      link.type = 'image/png';
      document.head.appendChild(link);
    }
    link.href = appIconUrl;
  }, []);

  // Poll /api/status
  useEffect(() => {
    let alive = true;
    let timer: any;
    const poll = async () => {
      try {
        const s = await api.getStatus();
        if (alive) setStatus(s);
        const fast = s.download.active || s.worker.starting;
        timer = setTimeout(poll, fast ? 350 : 2200);
      } catch {
        timer = setTimeout(poll, 2000);
      }
    };
    poll();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, []);

  const refreshHistory = useCallback(async () => {
    try {
      const h = await api.getHistory();
      setHistory(h.items || []);
    } catch {}
  }, []);

  useEffect(() => {
    refreshHistory();
  }, [refreshHistory]);

  const speakers = status?.speakers || [];
  const emotions = status?.emotions || [
    'Neutral', 'Happy', 'Sad', 'Angry', 'Annoyed',
    'Fearful', 'Surprised', 'Disgusted', 'Whispering', 'Nonverbal', 'Shouting',
  ];

  // Clamp emotionId & speakerId cleanly when switching between Chollima (44 spk, 11 emo) & MOSS (43 spk, 12 emo)
  useEffect(() => {
    if (emotionId >= emotions.length) setEmotionId(0);
  }, [emotions.length, emotionId]);

  useEffect(() => {
    if (speakers.length > 0 && !speakers.some((s) => s.id === speakerId)) {
      setSpeakerId(speakers.some((s) => s.id === 31) ? 31 : speakers[0].id);
    }
  }, [speakers, speakerId]);

  const activeEmotionName = emotions[emotionId] || 'Neutral';
  const activeAccent = EMOTION_COLORS[activeEmotionName] || '#4f46e5';

  const filteredSpeakers = useMemo(() => {
    const q = speakerSearch.trim().toLowerCase();
    if (!q) return speakers;
    return speakers.filter(
      (s) => s.name.toLowerCase().includes(q) || String(s.id).includes(q),
    );
  }, [speakers, speakerSearch]);

  const activeSpeakerName =
    speakers.find((s) => s.id === speakerId)?.name || `Speaker #${speakerId}`;

  const handleSelectModel = async (modelId: string) => {
    try {
      await api.selectModel(modelId);
      const m = status?.models.find((x) => x.id === modelId);
      if (m?.ready) {
        showToast(`Loading ${m.name} (${m.precision.toUpperCase()})…`);
        setTab('studio');
      } else {
        setTab('models');
      }
    } catch (e: any) {
      showToast(e?.message || 'Failed to switch model', 'error');
    }
  };

  const handleDownloadModel = async (modelId: string) => {
    try {
      await api.startDownload(modelId);
      showToast('Starting Hugging Face download…');
    } catch (e: any) {
      showToast(e?.message || 'Download failed to start', 'error');
    }
  };

  const handleGenerate = async () => {
    if (generating) return;
    const trimmed = text.trim();
    if (!trimmed) {
      showToast('Enter some text first.', 'error');
      return;
    }
    if (!status?.active_ready) {
      setTab('models');
      showToast('Please download a model first.', 'error');
      return;
    }
    setGenerating(true);
    try {
      const res = await api.synthesize({
        text: trimmed,
        speaker_id: speakerId,
        emotion_id: emotionId,
        energy,
        style_strength: styleStrength,
        temperature,
        top_p: topP,
        top_k: topK,
        repetition_penalty: repPenalty,
        subtalker_temperature: subTemp,
        subtalker_top_p: subTopP,
        subtalker_top_k: subTopK,
        max_frames: maxFrames,
        seed,
        takes: takesCount,
      });
      setTakes(res.takes);
      setSelectedTakeIdx(0);
      setPlayTrigger((n) => n + 1);
      refreshHistory();
    } catch (err: any) {
      showToast(err?.message || 'Synthesis failed', 'error');
    } finally {
      setGenerating(false);
    }
  };

  const generateRef = useRef<() => void>(() => {});
  generateRef.current = handleGenerate;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (tab !== 'studio') return;
      if (e.shiftKey && e.key === 'Enter') {
        e.preventDefault();
        generateRef.current();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [tab]);

  const handleScriptGenerate = async () => {
    const valid = scriptLines.filter((l) => l.text.trim().length > 0);
    if (!valid.length) {
      showToast('Add at least one script line.', 'error');
      return;
    }
    setScriptBusy(true);
    try {
      const res = await api.synthesizeScript(valid, scriptGapMs, temperature, styleStrength);
      setScriptResult(res);
      setPlayTrigger((n) => n + 1);
      refreshHistory();
      showToast(`Rendered ${res.lines.length} lines (${res.total_duration.toFixed(1)}s)`);
    } catch (err: any) {
      showToast(err?.message || 'Script synthesis failed', 'error');
    } finally {
      setScriptBusy(false);
    }
  };

  const handleSaveAs = async (filename: string, suggested: string) => {
    try {
      const res = await api.saveAs(filename, suggested);
      if (res.cancelled) return;
      if (res.saved_path) {
        showToast(`Saved to ${res.saved_path}`);
      } else {
        const a = document.createElement('a');
        a.href = `/api/audio/${encodeURIComponent(filename)}?download=1`;
        a.download = suggested;
        a.click();
      }
    } catch {
      const a = document.createElement('a');
      a.href = `/api/audio/${encodeURIComponent(filename)}?download=1`;
      a.download = suggested;
      a.click();
    }
  };

  const handleDeviceSwitch = async (dev: 'auto' | 'gpu' | 'cpu') => {
    try {
      await api.setDevice(dev);
      showToast(`Switching engine to ${dev.toUpperCase()}…`);
    } catch (err: any) {
      showToast(err?.message || 'Failed to switch device', 'error');
    }
  };

  const loadTakeIntoStudio = (item: TakeItem) => {
    setText(item.text);
    setSpeakerId(item.speaker_id);
    setEmotionId(item.emotion_id);
    setEnergy(item.energy);
    setTemperature(item.temperature || 0.9);
    setSeed(item.seed);
    setTab('studio');
    showToast(`Loaded settings (seed ${item.seed})`);
  };

  const currentTake = takes[selectedTakeIdx] || null;
  const filteredHistory = useMemo(() => {
    const q = historySearch.trim().toLowerCase();
    if (!q) return history;
    return history.filter(
      (h) =>
        h.text.toLowerCase().includes(q) ||
        h.speaker.toLowerCase().includes(q) ||
        h.emotion.toLowerCase().includes(q) ||
        (h.model_name || '').toLowerCase().includes(q),
    );
  }, [history, historySearch]);

  const showModelsScreen = status !== null && (!status.active_ready || tab === 'models');

  return (
    <div
      className={`min-h-screen flex flex-col transition-colors ${
        dark ? 'bg-slate-950 text-slate-100' : 'bg-slate-50 text-slate-900'
      }`}
    >
      {/* ================================================================== */}
      {/* TOP BAR                                                            */}
      {/* ================================================================== */}
      <header
        className={`sticky top-0 z-30 border-b backdrop-blur-md px-5 h-14 flex items-center justify-between gap-3 ${
          dark ? 'bg-slate-900/90 border-slate-800' : 'bg-white/90 border-slate-200/80'
        }`}
      >
        <div className="flex items-center gap-3">
          <img
            src={appIconUrl}
            alt="Chollima Studio"
            className="w-8 h-8 rounded-lg shadow-sm object-cover shrink-0"
          />
          <div className="flex items-center gap-2">
            <span className="font-extrabold tracking-tight text-base">Chollima Studio</span>
            {status && (
              <select
                value={status.active_model_id}
                onChange={(e) => handleSelectModel(e.target.value)}
                className={`font-mono text-[11px] font-bold px-2 py-1 rounded-lg border outline-none cursor-pointer ${
                  dark
                    ? 'bg-slate-800 border-slate-700 text-teal-300'
                    : 'bg-teal-50 border-teal-200 text-teal-800'
                }`}
                title="Active model profile"
              >
                <optgroup label="Chollima 2 (1.7B)">
                  {status.models.filter((m) => !m.legacy).map((m) => (
                    <option key={m.id} value={m.id} className="text-slate-900">
                      {m.name} · {m.precision_label}{m.recommended ? ' ★' : ''} {m.ready ? '✓' : `(${fmtBytes(m.total_bytes)})`}
                    </option>
                  ))}
                </optgroup>
                <optgroup label="Legacy Models">
                  {status.models.filter((m) => m.legacy).map((m) => (
                    <option key={m.id} value={m.id} className="text-slate-900">
                      {m.name} · {m.precision_label} [Legacy] {m.ready ? '✓' : `(${fmtBytes(m.total_bytes)})`}
                    </option>
                  ))}
                </optgroup>
              </select>
            )}
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav
          className={`flex items-center p-1 rounded-xl border ${
            dark ? 'bg-slate-950 border-slate-800' : 'bg-slate-100/90 border-slate-200/70'
          }`}
        >
          {(
            [
              ['studio', 'Studio', Mic2],
              ['script', 'Script', MessageSquareText],
              ['history', `History${history.length ? ` (${history.length})` : ''}`, HistoryIcon],
              ['models', 'Models', Layers],
            ] as const
          ).map(([id, label, Icon]) => {
            const active = showModelsScreen ? id === 'models' : tab === id;
            return (
              <button
                key={id}
                onClick={() => setTab(id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 cursor-pointer transition-all ${
                  active
                    ? dark
                      ? 'bg-slate-800 text-white shadow-xs'
                      : 'bg-white text-slate-900 shadow-xs'
                    : dark
                      ? 'text-slate-400 hover:text-slate-200'
                      : 'text-slate-500 hover:text-slate-800'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {label}
              </button>
            );
          })}
        </nav>

        {/* Right Controls */}
        <div className="flex items-center gap-2">
          <div
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded-xl border text-xs ${
              dark ? 'bg-slate-900 border-slate-800' : 'bg-slate-50 border-slate-200'
            }`}
          >
            <span
              className={`w-2 h-2 rounded-full ${
                status?.worker.ready
                  ? 'bg-teal-500'
                  : status?.worker.starting || status?.download.active
                    ? 'bg-amber-400 animate-pulse'
                    : 'bg-slate-400'
              }`}
            />
            <select
              value={status?.worker.device_mode || 'auto'}
              onChange={(e) => handleDeviceSwitch(e.target.value as 'auto' | 'gpu' | 'cpu')}
              disabled={!status?.active_ready}
              className={`bg-transparent font-medium outline-none cursor-pointer ${
                dark ? 'text-slate-200' : 'text-slate-700'
              }`}
              title="Compute device (Vulkan GPU or Native SIMD CPU)"
            >
              <option value="auto" className="text-slate-900">Auto (GPU / CPU)</option>
              <option value="gpu" className="text-slate-900">Vulkan GPU</option>
              <option value="cpu" className="text-slate-900">Native CPU</option>
            </select>
          </div>

          <button
            onClick={() => api.openOutputs().catch(() => {})}
            className={`p-2 rounded-xl border cursor-pointer transition-colors ${
              dark
                ? 'border-slate-800 text-slate-400 hover:text-white hover:bg-slate-800'
                : 'border-slate-200 text-slate-500 hover:text-slate-900 hover:bg-slate-100'
            }`}
            title="Open outputs folder"
          >
            <FolderOpen className="w-4 h-4" />
          </button>

          <button
            onClick={() => setDark((d) => !d)}
            className={`p-2 rounded-xl border cursor-pointer transition-colors ${
              dark
                ? 'border-slate-800 text-slate-400 hover:text-white hover:bg-slate-800'
                : 'border-slate-200 text-slate-500 hover:text-slate-900 hover:bg-slate-100'
            }`}
            title="Toggle light / dark theme"
          >
            {dark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
          </button>
        </div>
      </header>

      {/* ================================================================== */}
      {/* MODELS & RUNTIME DOWNLOAD VIEW                                     */}
      {/* ================================================================== */}
      {showModelsScreen && status && (
        <ModelManagerView
          status={status}
          dark={dark}
          onSelectModel={handleSelectModel}
          onDownloadModel={handleDownloadModel}
          onCancelDownload={() => api.cancelDownload().catch(() => {})}
        />
      )}

      {/* ================================================================== */}
      {/* TAB 1: STUDIO WORKSPACE                                            */}
      {/* ================================================================== */}
      {!showModelsScreen && status?.active_ready && tab === 'studio' && (
        <main className="flex-1 max-w-7xl w-full mx-auto px-5 py-5 grid grid-cols-12 gap-5">
          {/* LEFT PANEL */}
          <aside className="col-span-12 lg:col-span-4 space-y-4">
            {/* Speaker Card */}
            <div
              className={`rounded-2xl border p-4 ${
                dark ? 'bg-slate-900/80 border-slate-800' : 'bg-white border-slate-200/90 shadow-sm'
              }`}
            >
              <div className="flex items-center justify-between mb-2.5">
                <label className="text-xs font-bold uppercase tracking-wider text-slate-500">
                  Voice
                </label>
                <span className="font-mono text-xs text-indigo-600 dark:text-indigo-400 font-semibold">
                  {activeSpeakerName}
                </span>
              </div>

              <div className="relative mb-2.5">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={speakerSearch}
                  onChange={(e) => setSpeakerSearch(e.target.value)}
                  placeholder={`Filter ${speakers.length} voices…`}
                  className={`w-full pl-8 pr-3 py-1.5 rounded-xl border text-xs outline-none focus:ring-2 focus:ring-indigo-500/30 ${
                    dark
                      ? 'bg-slate-950 border-slate-800 text-slate-100 placeholder-slate-500'
                      : 'bg-slate-50 border-slate-200 text-slate-900 placeholder-slate-400'
                  }`}
                />
              </div>

              {!speakerSearch && (
                <div className="flex flex-wrap gap-1.5 mb-2.5">
                  {QUICK_SPEAKERS.map((sid) => {
                    const sp = speakers.find((s) => s.id === sid);
                    if (!sp) return null;
                    const active = sid === speakerId;
                    return (
                      <button
                        key={sid}
                        onClick={() => setSpeakerId(sid)}
                        className={`px-2.5 py-1 rounded-lg text-xs font-semibold border cursor-pointer transition-all ${
                          active
                            ? 'bg-indigo-600 text-white border-indigo-600 shadow-xs'
                            : dark
                              ? 'bg-slate-950 border-slate-800 text-slate-300 hover:border-slate-700'
                              : 'bg-slate-50 border-slate-200 text-slate-600 hover:border-slate-300'
                        }`}
                      >
                        {sp.name}
                      </button>
                    );
                  })}
                </div>
              )}

              <select
                value={speakerId}
                onChange={(e) => setSpeakerId(Number(e.target.value))}
                size={speakerSearch ? Math.min(6, Math.max(2, filteredSpeakers.length)) : 1}
                className={`w-full px-3 py-2 rounded-xl border text-xs font-medium outline-none cursor-pointer ${
                  dark
                    ? 'bg-slate-950 border-slate-800 text-slate-100'
                    : 'bg-slate-50 border-slate-200 text-slate-800'
                }`}
              >
                {filteredSpeakers.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.name} (#{s.id})
                  </option>
                ))}
              </select>
            </div>

            {/* Emotion & Energy */}
            <div
              className={`rounded-2xl border p-4 space-y-4 ${
                dark ? 'bg-slate-900/80 border-slate-800' : 'bg-white border-slate-200/90 shadow-sm'
              }`}
            >
              <div>
                <div className="flex items-center justify-between mb-2.5">
                  <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
                    Emotion
                  </span>
                  <span
                    className="text-xs font-bold px-2 py-0.5 rounded-md"
                    style={{ color: activeAccent, backgroundColor: `${activeAccent}18` }}
                  >
                    {activeEmotionName}
                  </span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {emotions.map((em, idx) => {
                    const active = idx === emotionId;
                    const col = EMOTION_COLORS[em] || '#4f46e5';
                    return (
                      <button
                        key={em}
                        onClick={() => setEmotionId(idx)}
                        className={`px-2.5 py-1.5 rounded-xl text-xs font-semibold border cursor-pointer transition-all ${
                          active
                            ? 'text-white shadow-sm'
                            : dark
                              ? 'bg-slate-950 border-slate-800 text-slate-400 hover:text-slate-200'
                              : 'bg-slate-50 border-slate-200 text-slate-600 hover:text-slate-900'
                        }`}
                        style={active ? { backgroundColor: col, borderColor: col } : undefined}
                      >
                        {em}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div>
                <div className="flex items-baseline justify-between mb-1.5">
                  <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
                    Energy
                  </span>
                  <span className="font-mono text-lg font-extrabold" style={{ color: activeAccent }}>
                    {energy.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.01}
                  value={energy}
                  onChange={(e) => setEnergy(parseFloat(e.target.value))}
                  className="w-full studio-slider"
                  style={{
                    background: `linear-gradient(90deg, ${activeAccent} ${energy * 100}%, ${
                      dark ? '#1e293b' : '#e2e8f0'
                    } ${energy * 100}%)`,
                  }}
                />
              </div>
            </div>

            {/* Sampling & Seed */}
            <div
              className={`rounded-2xl border overflow-hidden ${
                dark ? 'bg-slate-900/80 border-slate-800' : 'bg-white border-slate-200/90 shadow-sm'
              }`}
            >
              <button
                onClick={() => setShowAdvanced((v) => !v)}
                className="w-full px-4 py-3 flex items-center justify-between text-xs font-bold uppercase tracking-wider text-slate-500 cursor-pointer"
              >
                <span className="flex items-center gap-2">
                  <SlidersHorizontal className="w-3.5 h-3.5" />
                  Sampling & Seed
                </span>
                <span className="flex items-center gap-2 font-mono font-normal normal-case">
                  T={temperature.toFixed(2)}
                  {showAdvanced ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                </span>
              </button>

              {showAdvanced && (
                <div
                  className={`px-4 pb-4 pt-2 border-t space-y-3 text-xs ${
                    dark ? 'border-slate-800' : 'border-slate-100'
                  }`}
                >
                  <div className="grid grid-cols-2 gap-3">
                    <label className="space-y-1">
                      <span className="flex justify-between text-slate-500">
                        <span>Temperature</span>
                        <span className="font-mono font-semibold">{temperature.toFixed(2)}</span>
                      </span>
                      <input
                        type="range"
                        min={0.1}
                        max={1.4}
                        step={0.05}
                        value={temperature}
                        onChange={(e) => setTemperature(parseFloat(e.target.value))}
                        className="w-full accent-indigo-600"
                      />
                    </label>

                    <label className="space-y-1">
                      <span className="flex justify-between text-slate-500">
                        <span>Style Strength</span>
                        <span className="font-mono font-semibold">{styleStrength.toFixed(2)}</span>
                      </span>
                      <input
                        type="range"
                        min={0}
                        max={2}
                        step={0.05}
                        value={styleStrength}
                        onChange={(e) => setStyleStrength(parseFloat(e.target.value))}
                        className="w-full accent-indigo-600"
                      />
                    </label>

                    <label className="space-y-1">
                      <span className="flex justify-between text-slate-500">
                        <span>Top-P</span>
                        <span className="font-mono font-semibold">{topP.toFixed(2)}</span>
                      </span>
                      <input
                        type="range"
                        min={0.1}
                        max={1.0}
                        step={0.02}
                        value={topP}
                        onChange={(e) => setTopP(parseFloat(e.target.value))}
                        className="w-full accent-indigo-600"
                      />
                    </label>

                    <label className="space-y-1">
                      <span className="flex justify-between text-slate-500">
                        <span>Rep. Penalty</span>
                        <span className="font-mono font-semibold">{repPenalty.toFixed(2)}</span>
                      </span>
                      <input
                        type="range"
                        min={1.0}
                        max={1.3}
                        step={0.01}
                        value={repPenalty}
                        onChange={(e) => setRepPenalty(parseFloat(e.target.value))}
                        className="w-full accent-indigo-600"
                      />
                    </label>
                  </div>

                  <div className="grid grid-cols-3 gap-2 pt-1">
                    <label className="space-y-1">
                      <span className="text-slate-500 block">Top-K</span>
                      <input
                        type="number"
                        value={topK}
                        onChange={(e) => setTopK(Number(e.target.value))}
                        className={`w-full px-2 py-1 rounded-lg border font-mono ${
                          dark ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'
                        }`}
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-slate-500 block">Max Frames</span>
                      <input
                        type="number"
                        value={maxFrames}
                        onChange={(e) => setMaxFrames(Number(e.target.value))}
                        className={`w-full px-2 py-1 rounded-lg border font-mono ${
                          dark ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'
                        }`}
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-slate-500 block">Seed (-1=rnd)</span>
                      <input
                        type="number"
                        value={seed}
                        onChange={(e) => setSeed(Number(e.target.value))}
                        className={`w-full px-2 py-1 rounded-lg border font-mono ${
                          dark ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'
                        }`}
                      />
                    </label>
                  </div>
                </div>
              )}
            </div>
          </aside>

          {/* RIGHT PANEL */}
          <section className="col-span-12 lg:col-span-8 space-y-4">
            <div
              className={`rounded-2xl border p-4 ${
                dark ? 'bg-slate-900/80 border-slate-800' : 'bg-white border-slate-200/90 shadow-sm'
              }`}
            >
              <textarea
                rows={4}
                value={text}
                onChange={(e) => setText(e.target.value)}
                onKeyDown={(e) => {
                  if ((e.shiftKey || e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                    e.preventDefault();
                    e.stopPropagation();
                    handleGenerate();
                  }
                }}
                placeholder="Type what you want synthesized… (Shift+Enter to generate)"
                className={`w-full resize-none bg-transparent text-base font-medium leading-relaxed outline-none placeholder-slate-400 ${
                  dark ? 'text-slate-100' : 'text-slate-900'
                }`}
              />

              <div
                className={`flex flex-wrap items-center justify-between gap-3 pt-3 mt-2 border-t ${
                  dark ? 'border-slate-800' : 'border-slate-100'
                }`}
              >
                <div className="flex items-center gap-2">
                  <span className="text-xs font-medium text-slate-500">Takes:</span>
                  {([1, 3, 5] as const).map((n) => (
                    <button
                      key={n}
                      onClick={() => setTakesCount(n)}
                      className={`px-2.5 py-1 rounded-lg text-xs font-bold border cursor-pointer transition-colors ${
                        takesCount === n
                          ? 'bg-indigo-600 text-white border-indigo-600'
                          : dark
                            ? 'border-slate-800 bg-slate-950 text-slate-400 hover:text-white'
                            : 'border-slate-200 bg-slate-50 text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {n}×
                    </button>
                  ))}

                  <button
                    onClick={() => setAutoPlay((v) => !v)}
                    className={`px-2.5 py-1 rounded-lg text-xs font-semibold border flex items-center gap-1 cursor-pointer transition-colors ml-1 ${
                      autoPlay
                        ? dark
                          ? 'border-teal-600/60 bg-teal-500/15 text-teal-300'
                          : 'border-teal-500/40 bg-teal-50 text-teal-700'
                        : dark
                          ? 'border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200'
                          : 'border-slate-200 bg-slate-50 text-slate-500 hover:text-slate-800'
                    }`}
                    title="Autoplay audio immediately after generation"
                  >
                    <Volume2 className="w-3.5 h-3.5" />
                    Autoplay
                  </button>

                  {status?.worker.ready && (
                    <span
                      className={`hidden xl:inline-flex items-center gap-1 text-[11px] font-mono px-2 py-1 rounded-lg ml-1 ${
                        dark ? 'bg-slate-800 text-slate-400' : 'bg-slate-100 text-slate-500'
                      }`}
                    >
                      {status.worker.device_mode === 'cpu' ? (
                        <Cpu className="w-3 h-3" />
                      ) : (
                        <Zap className="w-3 h-3 text-teal-500" />
                      )}
                      {status.worker.device}
                    </span>
                  )}
                </div>

                <button
                  onClick={handleGenerate}
                  disabled={generating || !status?.worker.ready}
                  className="px-5 py-2.5 rounded-xl bg-gradient-to-r from-indigo-600 to-teal-600 hover:from-indigo-500 hover:to-teal-500 disabled:opacity-50 text-white font-bold text-sm shadow-md shadow-indigo-600/20 flex items-center gap-2 cursor-pointer transition-all active:scale-[0.98]"
                >
                  {generating ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      Synthesizing{takesCount > 1 ? ` (${takesCount} takes)` : ''}…
                    </>
                  ) : !status?.worker.ready ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      Loading {status.worker.model_name}…
                    </>
                  ) : (
                    <>
                      <Sparkles className="w-4 h-4" />
                      Generate{takesCount > 1 ? ` ${takesCount} Takes` : ''}
                    </>
                  )}
                </button>
              </div>
            </div>

            {status?.worker.error && (
              <div className="flex items-center gap-2 text-xs text-rose-600 bg-rose-50 dark:bg-rose-950/50 dark:text-rose-300 border border-rose-200 dark:border-rose-900 rounded-xl px-4 py-3">
                <AlertCircle className="w-4 h-4 shrink-0" />
                <span>{status.worker.error}</span>
              </div>
            )}

            {takes.length > 1 && (
              <div className="grid grid-cols-3 sm:grid-cols-5 gap-2">
                {takes.map((tk, idx) => {
                  const active = idx === selectedTakeIdx;
                  return (
                    <button
                      key={tk.id}
                      onClick={() => {
                        setSelectedTakeIdx(idx);
                        setPlayTrigger((n) => n + 1);
                      }}
                      className={`p-2.5 rounded-xl border text-left cursor-pointer transition-all ${
                        active
                          ? 'border-indigo-500 bg-indigo-500/10 ring-2 ring-indigo-500/25'
                          : dark
                            ? 'bg-slate-900 border-slate-800 hover:border-slate-700'
                            : 'bg-white border-slate-200 hover:border-slate-300'
                      }`}
                    >
                      <div className="flex items-center justify-between mb-1">
                        <span className="text-xs font-extrabold">Take {idx + 1}</span>
                        <span className="font-mono text-[11px] text-teal-600 dark:text-teal-400 font-semibold">
                          {tk.duration.toFixed(2)}s
                        </span>
                      </div>
                      <div className="flex items-center justify-between font-mono text-[10px] text-slate-400">
                        <span>{tk.rtf.toFixed(1)}× RT</span>
                        <span className="truncate ml-1">#{String(tk.seed).slice(-6)}</span>
                      </div>
                    </button>
                  );
                })}
              </div>
            )}

            {currentTake ? (
              <AudioPlayerCard
                audioUrl={currentTake.audio_url}
                filename={currentTake.filename}
                title={`${currentTake.speaker} · ${currentTake.emotion} (E=${currentTake.energy.toFixed(2)})`}
                subtitle={`${currentTake.model_name ? `${currentTake.model_name} · ` : ''}${currentTake.duration.toFixed(2)}s · ${currentTake.rtf.toFixed(1)}× realtime · seed ${currentTake.seed} · 48 kHz`}
                accent={EMOTION_COLORS[currentTake.emotion] || '#4f46e5'}
                dark={dark}
                autoPlay={autoPlay}
                playTrigger={playTrigger}
                onSaveAs={handleSaveAs}
              />
            ) : (
              <div
                className={`rounded-2xl border border-dashed p-12 text-center ${
                  dark ? 'border-slate-800 text-slate-500' : 'border-slate-300 text-slate-400'
                }`}
              >
                <Activity className="w-8 h-8 mx-auto mb-2 opacity-50" />
                <div className="text-sm font-semibold">Ready for 48 kHz synthesis</div>
                <div className="text-xs mt-1">
                  Pick a voice, emotion, and energy level, then press Generate (or Shift+Enter).
                </div>
              </div>
            )}
          </section>
        </main>
      )}

      {/* ================================================================== */}
      {/* TAB 2: DIALOGUE SCRIPT MODE                                        */}
      {/* ================================================================== */}
      {!showModelsScreen && status?.active_ready && tab === 'script' && (
        <main className="flex-1 max-w-5xl w-full mx-auto px-5 py-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-lg font-extrabold tracking-tight">Dialogue Script</h2>
              <p className={`text-xs ${dark ? 'text-slate-400' : 'text-slate-500'}`}>
                Batch-synthesize multi-speaker lines with {status.worker.model_name} and export a stitched 48 kHz master WAV.
              </p>
            </div>
            <div className="flex items-center gap-2.5">
              <label className="flex items-center gap-1.5 text-xs">
                <span className="text-slate-500">Gap (ms)</span>
                <input
                  type="number"
                  step={50}
                  min={0}
                  max={3000}
                  value={scriptGapMs}
                  onChange={(e) => setScriptGapMs(Number(e.target.value))}
                  className={`w-20 px-2 py-1.5 rounded-lg border font-mono text-xs ${
                    dark ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'
                  }`}
                />
              </label>

              <button
                onClick={() =>
                  setScriptLines((ls) => [
                    ...ls,
                    {
                      id: `l_${Date.now()}`,
                      speaker_id: speakerId,
                      emotion_id: 0,
                      energy: 0.72,
                      seed: -1,
                      text: '',
                    },
                  ])
                }
                className={`px-3 py-2 rounded-xl border text-xs font-semibold flex items-center gap-1.5 cursor-pointer ${
                  dark
                    ? 'border-slate-800 bg-slate-900 hover:bg-slate-800'
                    : 'border-slate-200 bg-white hover:bg-slate-50'
                }`}
              >
                <Plus className="w-3.5 h-3.5" />
                Add Line
              </button>

              <button
                onClick={handleScriptGenerate}
                disabled={scriptBusy || !status?.worker.ready}
                className="px-4 py-2 rounded-xl bg-gradient-to-r from-indigo-600 to-teal-600 text-white text-xs font-bold flex items-center gap-1.5 shadow-sm cursor-pointer disabled:opacity-50"
              >
                {scriptBusy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
                Render Dialogue
              </button>
            </div>
          </div>

          <div className="space-y-2.5">
            {scriptLines.map((line, i) => (
              <div
                key={line.id}
                className={`rounded-2xl border p-3.5 flex flex-col sm:flex-row gap-3 items-start sm:items-center ${
                  dark ? 'bg-slate-900/80 border-slate-800' : 'bg-white border-slate-200 shadow-xs'
                }`}
              >
                <span className="font-mono text-xs font-bold text-slate-400 w-5">{i + 1}</span>
                <select
                  value={line.speaker_id}
                  onChange={(e) =>
                    setScriptLines((ls) =>
                      ls.map((x) => (x.id === line.id ? { ...x, speaker_id: Number(e.target.value) } : x)),
                    )
                  }
                  className={`px-2.5 py-1.5 rounded-lg border text-xs font-semibold ${
                    dark ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'
                  }`}
                >
                  {speakers.map((s) => (
                    <option key={s.id} value={s.id}>{s.name}</option>
                  ))}
                </select>

                <select
                  value={Math.min(line.emotion_id, emotions.length - 1)}
                  onChange={(e) =>
                    setScriptLines((ls) =>
                      ls.map((x) => (x.id === line.id ? { ...x, emotion_id: Number(e.target.value) } : x)),
                    )
                  }
                  className={`px-2.5 py-1.5 rounded-lg border text-xs font-semibold ${
                    dark ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'
                  }`}
                >
                  {emotions.map((em, idx) => (
                    <option key={em} value={idx}>{em}</option>
                  ))}
                </select>

                <input
                  type="number"
                  min={0}
                  max={1}
                  step={0.05}
                  value={line.energy}
                  onChange={(e) =>
                    setScriptLines((ls) =>
                      ls.map((x) => (x.id === line.id ? { ...x, energy: parseFloat(e.target.value) || 0 } : x)),
                    )
                  }
                  title="Energy (0..1)"
                  className={`w-16 px-2 py-1.5 rounded-lg border font-mono text-xs ${
                    dark ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'
                  }`}
                />

                <input
                  type="text"
                  value={line.text}
                  onChange={(e) =>
                    setScriptLines((ls) =>
                      ls.map((x) => (x.id === line.id ? { ...x, text: e.target.value } : x)),
                    )
                  }
                  placeholder="Dialogue line…"
                  className={`flex-1 w-full px-3 py-1.5 rounded-lg border text-sm outline-none ${
                    dark ? 'bg-slate-950 border-slate-800' : 'bg-slate-50 border-slate-200'
                  }`}
                />

                <button
                  onClick={() => setScriptLines((ls) => ls.filter((x) => x.id !== line.id))}
                  className="p-1.5 text-slate-400 hover:text-rose-500 cursor-pointer"
                  title="Remove line"
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              </div>
            ))}
          </div>

          {scriptResult && (
            <AudioPlayerCard
              audioUrl={scriptResult.combined_url}
              filename={scriptResult.combined_filename}
              title={`Master Dialogue (${scriptResult.lines.length} lines)`}
              subtitle={`${scriptResult.total_duration.toFixed(2)}s · 48 kHz iSTFTNet3`}
              accent="#0d9488"
              dark={dark}
              autoPlay={autoPlay}
              playTrigger={playTrigger}
              onSaveAs={handleSaveAs}
            />
          )}
        </main>
      )}

      {/* ================================================================== */}
      {/* TAB 3: HISTORY LIBRARY                                             */}
      {/* ================================================================== */}
      {!showModelsScreen && status?.active_ready && tab === 'history' && (
        <main className="flex-1 max-w-5xl w-full mx-auto px-5 py-5 space-y-4">
          <div className="flex items-center justify-between gap-3">
            <h2 className="text-lg font-extrabold tracking-tight">Generation History</h2>
            <div className="relative w-64">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={historySearch}
                onChange={(e) => setHistorySearch(e.target.value)}
                placeholder="Search text, voice, model…"
                className={`w-full pl-8 pr-3 py-1.5 rounded-xl border text-xs outline-none ${
                  dark ? 'bg-slate-900 border-slate-800' : 'bg-white border-slate-200'
                }`}
              />
            </div>
          </div>

          {historyPlaying && (
            <AudioPlayerCard
              audioUrl={historyPlaying.audio_url}
              filename={historyPlaying.filename}
              title={`${historyPlaying.speaker} · ${historyPlaying.emotion} (E=${historyPlaying.energy.toFixed(2)})`}
              subtitle={`${historyPlaying.model_name ? `${historyPlaying.model_name} · ` : ''}${historyPlaying.duration.toFixed(2)}s · ${historyPlaying.rtf.toFixed(1)}× RT · seed ${historyPlaying.seed}`}
              accent={EMOTION_COLORS[historyPlaying.emotion] || '#4f46e5'}
              dark={dark}
              autoPlay={true}
              playTrigger={playTrigger}
              onSaveAs={handleSaveAs}
            />
          )}

          <div className="space-y-2">
            {filteredHistory.length === 0 ? (
              <div className="text-center py-12 text-sm text-slate-400">No clips generated yet.</div>
            ) : (
              filteredHistory.map((item) => {
                const col = EMOTION_COLORS[item.emotion] || '#4f46e5';
                return (
                  <div
                    key={item.id}
                    className={`rounded-2xl border px-4 py-3 flex items-center justify-between gap-3 ${
                      dark ? 'bg-slate-900/80 border-slate-800' : 'bg-white border-slate-200/90'
                    }`}
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2 mb-1">
                        <span className="font-bold text-xs">{item.speaker}</span>
                        <span
                          className="text-[11px] font-bold px-2 py-0.5 rounded-md"
                          style={{ color: col, backgroundColor: `${col}18` }}
                        >
                          {item.emotion}
                        </span>
                        {item.model_name && (
                          <span
                            className={`font-mono text-[10px] font-semibold px-1.5 py-0.5 rounded ${
                              dark ? 'bg-slate-800 text-slate-300' : 'bg-slate-100 text-slate-600'
                            }`}
                          >
                            {item.model_name}
                          </span>
                        )}
                        <span className="font-mono text-[11px] text-slate-400">
                          E={item.energy.toFixed(2)} · {item.duration.toFixed(2)}s · {item.rtf.toFixed(1)}× RT · seed {item.seed}
                        </span>
                      </div>
                      <div className={`text-sm truncate ${dark ? 'text-slate-300' : 'text-slate-700'}`}>
                        “{item.text}”
                      </div>
                    </div>

                    <div className="flex items-center gap-1.5 shrink-0">
                      <button
                        onClick={() => {
                          setHistoryPlaying(item);
                          setPlayTrigger((n) => n + 1);
                        }}
                        className="p-2 rounded-lg bg-indigo-600 text-white cursor-pointer hover:bg-indigo-500"
                        title="Play & inspect spectrogram"
                      >
                        <Play className="w-3.5 h-3.5" />
                      </button>
                      <button
                        onClick={() => loadTakeIntoStudio(item)}
                        className={`p-2 rounded-lg border cursor-pointer ${
                          dark ? 'border-slate-700 text-slate-300' : 'border-slate-200 text-slate-600'
                        }`}
                        title="Reload settings into Studio"
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                      </button>
                      <button
                        onClick={() => handleSaveAs(item.filename, item.filename)}
                        className={`p-2 rounded-lg border cursor-pointer ${
                          dark ? 'border-slate-700 text-slate-300' : 'border-slate-200 text-slate-600'
                        }`}
                        title="Save WAV"
                      >
                        <Save className="w-3.5 h-3.5" />
                      </button>
                      <button
                        onClick={async () => {
                          await api.deleteHistory(item.id).catch(() => {});
                          refreshHistory();
                        }}
                        className="p-2 rounded-lg text-slate-400 hover:text-rose-500 cursor-pointer"
                        title="Delete"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </main>
      )}

      {/* Toast */}
      {toast && (
        <div
          className={`fixed bottom-5 right-5 z-50 px-4 py-2.5 rounded-xl shadow-lg border text-xs font-semibold flex items-center gap-2 ${
            toast.kind === 'error'
              ? 'bg-rose-600 text-white border-rose-500'
              : dark
                ? 'bg-slate-800 text-white border-slate-700'
                : 'bg-slate-900 text-white border-slate-800'
          }`}
        >
          {toast.kind === 'error' ? (
            <AlertCircle className="w-4 h-4" />
          ) : (
            <CheckCircle2 className="w-4 h-4 text-teal-400" />
          )}
          <span>{toast.msg}</span>
          <button onClick={() => setToast(null)} className="ml-1 opacity-70 hover:opacity-100">
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}
    </div>
  );
}
