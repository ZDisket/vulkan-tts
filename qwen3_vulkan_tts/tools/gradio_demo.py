#!/usr/bin/env python3
"""Studio-grade Gradio web demo backed by the persistent Vulkan Chollima 1.7B (Qwen3-TTS-12Hz-1.7B) runner."""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import random
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Optional

import gradio as gr
import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

DEFAULT_BIN = Path("/workspace/ttsmodel/qwen3_vulkan_tts/build/release/qwen3-tts")
DEFAULT_ASSETS = Path("/workspace/ttsmodel/qwen3_vulkan_tts/assets_1p7b_ep2")
APP_ICON_PATH = Path("/workspace/ttsmodel/chollima_studio/src/app_icon_256.png")

EMOTIONS = [
    "Neutral",
    "Happy",
    "Sad",
    "Angry",
    "Annoyed",
    "Fearful",
    "Surprised",
    "Disgusted",
    "Whispering",
    "Nonverbal",
    "Shouting",
]

QUICK_SPEAKER_IDS = [31, 43, 41, 39, 9, 5, 19, 11]

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

:root {
    --studio-indigo: #4f46e5;
    --studio-teal: #0d9488;
    --studio-ink: #0f172a;
    --studio-muted: #64748b;
    --studio-border: rgba(148, 163, 184, 0.24);
}

.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto !important;
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* Hero Banner */
.chollima-hero {
    position: relative;
    overflow: hidden;
    border-radius: 22px;
    padding: 22px 26px;
    margin-bottom: 14px;
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 54%, #115e59 100%);
    color: #f8fafc;
    border: 1px solid rgba(255, 255, 255, 0.12);
    box-shadow: 0 18px 40px -22px rgba(15, 23, 42, 0.55);
}
.chollima-hero::after {
    content: "";
    position: absolute;
    inset: 0;
    background: radial-gradient(circle at 88% 18%, rgba(45, 212, 191, 0.22), transparent 46%),
                radial-gradient(circle at 12% 90%, rgba(129, 140, 248, 0.22), transparent 48%);
    pointer-events: none;
}
.chollima-hero-inner {
    position: relative;
    z-index: 1;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
    flex-wrap: wrap;
}
.chollima-brand {
    display: flex;
    align-items: center;
    gap: 16px;
}
.chollima-avatar {
    width: 56px;
    height: 56px;
    border-radius: 15px;
    object-fit: cover;
    border: 2px solid rgba(255, 255, 255, 0.28);
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.32);
    flex-shrink: 0;
}
.chollima-title {
    margin: 0;
    font-size: 1.55rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #ffffff;
    line-height: 1.15;
}
.chollima-sub {
    margin: 4px 0 0 0;
    font-size: 0.88rem;
    color: rgba(226, 232, 240, 0.86);
    font-weight: 500;
}
.chollima-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.chollima-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 6px 11px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.16);
    color: #e2e8f0;
    backdrop-filter: blur(8px);
}
.chollima-pill.accent {
    background: rgba(20, 184, 166, 0.22);
    border-color: rgba(94, 234, 212, 0.42);
    color: #ccfbf1;
}

/* Studio Panels */
.studio-card {
    border-radius: 18px !important;
    border: 1px solid var(--studio-border) !important;
    padding: 16px !important;
    box-shadow: 0 6px 24px -16px rgba(15, 23, 42, 0.25) !important;
}

/* Quick Voice Chips */
.quick-chip-row {
    gap: 6px !important;
    flex-wrap: wrap !important;
}
.quick-chip {
    min-width: unset !important;
    flex: 0 0 auto !important;
    border-radius: 10px !important;
    padding: 5px 11px !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
}

/* Generate Button */
#generate-btn {
    border-radius: 14px !important;
    padding: 13px 20px !important;
    font-weight: 700 !important;
    font-size: 0.98rem !important;
    letter-spacing: 0.01em !important;
    background: linear-gradient(135deg, #4f46e5 0%, #6366f1 48%, #0d9488 100%) !important;
    border: none !important;
    box-shadow: 0 10px 24px -10px rgba(79, 70, 229, 0.65) !important;
    transition: transform 0.12s ease, filter 0.15s ease !important;
}
#generate-btn:hover {
    filter: brightness(1.06) !important;
    transform: translateY(-1px) !important;
}
#generate-btn:active {
    transform: translateY(0px) !important;
}

/* Telemetry Strip */
.metrics-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin-top: 6px;
}
@media (max-width: 720px) {
    .metrics-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
.metric-box {
    border-radius: 13px;
    padding: 10px 12px;
    background: rgba(148, 163, 184, 0.10);
    border: 1px solid rgba(148, 163, 184, 0.22);
}
.metric-label {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    opacity: 0.68;
    margin-bottom: 3px;
}
.metric-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.02rem;
    font-weight: 700;
}
.metric-val.highlight {
    color: #0d9488;
}
.metric-foot {
    margin-top: 9px;
    font-size: 0.80rem;
    opacity: 0.78;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
}
.metric-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 7px;
    background: rgba(79, 70, 229, 0.14);
}
.section-eyebrow {
    font-size: 0.72rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    opacity: 0.62;
    margin: 0 0 6px 2px;
}
"""

SHIFT_ENTER_JS = """
() => {
    window.addEventListener('keydown', (e) => {
        if (e.shiftKey && e.key === 'Enter') {
            const btn = document.getElementById('generate-btn');
            if (btn && !btn.disabled) {
                e.preventDefault();
                btn.click();
            }
        }
    });
}
"""


def _load_icon_data_uri() -> str:
    if APP_ICON_PATH.exists():
        raw = base64.b64encode(APP_ICON_PATH.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{raw}"
    return ""


def load_speakers(assets_dir: Path) -> list[tuple[str, int]]:
    csv_files = sorted(assets_dir.glob("speaker_id_map*.csv"))
    speakers: list[tuple[str, int]] = []
    if csv_files:
        with csv_files[0].open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                sid = int(row["speaker_id"])
                disp = (row.get("display_name") or row.get("name") or str(sid)).strip()
                speakers.append((f"{disp} ({sid})", sid))
        speakers.sort(key=lambda x: x[1])
    else:
        for i in range(44):
            speakers.append((f"Speaker {i} ({i})", i))
    return speakers


def render_magma_spectrogram(audio: np.ndarray, sr: int) -> Image.Image:
    """Render a crisp matplotlib magma spectrogram up to Nyquist (0-24 kHz @ 48 kHz)."""
    wav = np.asarray(audio, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if wav.size < 256:
        wav = np.pad(wav, (0, 256 - wav.size))

    n_fft = 1024 if sr >= 32000 else 512
    hop = n_fft // 4
    win = np.hanning(n_fft).astype(np.float32)

    if wav.size < n_fft:
        wav = np.pad(wav, (0, n_fft - wav.size))
    num_frames = 1 + (wav.size - n_fft) // hop
    strides = (wav.strides[0] * hop, wav.strides[0])
    frames = np.lib.stride_tricks.as_strided(wav, shape=(num_frames, n_fft), strides=strides)
    spec = np.abs(np.fft.rfft(frames * win[None, :], axis=1))
    db = 20.0 * np.log10(np.maximum(spec, 1e-6))
    peak = float(np.max(db)) if db.size else 0.0
    vmin = peak - 80.0
    vmax = peak

    duration = wav.size / float(sr)
    nyquist_khz = (sr / 2.0) / 1000.0

    fig, ax = plt.subplots(figsize=(7.6, 2.55), dpi=160)
    fig.patch.set_facecolor("#090b12")
    ax.set_facecolor("#090b12")
    ax.imshow(
        db.T,
        origin="lower",
        aspect="auto",
        extent=[0.0, duration, 0.0, nyquist_khz],
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
        interpolation="bilinear",
    )
    ax.set_xlabel("Time (s)", color="#cbd5e1", fontsize=8.5, fontweight="semibold")
    ax.set_ylabel("Freq (kHz)", color="#cbd5e1", fontsize=8.5, fontweight="semibold")
    ax.set_title(
        f"Full-Band Spectrogram · 0–{nyquist_khz:.0f} kHz (magma)",
        color="#f1f5f9",
        fontsize=9.5,
        fontweight="bold",
        loc="left",
        pad=7,
    )
    ax.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#1e293b")
    fig.tight_layout(pad=0.6)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def render_telemetry_html(
    res: Optional[dict] = None,
    sr: int = 48000,
    weights: str = "int8",
    vocoder: str = "istftnet3",
    tensor_cores: bool = True,
) -> str:
    if res is None:
        return """
        <div class="metrics-grid">
            <div class="metric-box"><div class="metric-label">Speed</div><div class="metric-val highlight">—</div></div>
            <div class="metric-box"><div class="metric-label">Duration</div><div class="metric-val">—</div></div>
            <div class="metric-box"><div class="metric-label">Talker / Decode</div><div class="metric-val">—</div></div>
            <div class="metric-box"><div class="metric-label">Seed</div><div class="metric-val">—</div></div>
        </div>
        <div class="metric-foot">
            <span>Ready to synthesize · Press <b>Shift + Enter</b> or click <b>Generate Speech</b>.</span>
        </div>
        """

    spk = html.escape(str(res.get("speaker", "Speaker")))
    emo = html.escape(str(res.get("emotion", "Neutral")))
    voc_name = html.escape(str(res.get("vocoder", vocoder)))
    tc_label = "Tensor Cores ON" if tensor_cores else "Vulkan Compute"
    weights_badge = "Mixed-B (INT8 Talker / FP16 CP)" if weights == "int8" else weights.upper()
    return f"""
    <div class="metrics-grid">
        <div class="metric-box">
            <div class="metric-label">Speed</div>
            <div class="metric-val highlight">{res['rtf']:.2f}× RT</div>
        </div>
        <div class="metric-box">
            <div class="metric-label">Audio</div>
            <div class="metric-val">{res['audio_sec']:.2f}s · {sr // 1000} kHz</div>
        </div>
        <div class="metric-box">
            <div class="metric-label">Talker / Decode</div>
            <div class="metric-val">{res['gen_sec'] * 1000:.0f} / {res['dec_sec'] * 1000:.0f} ms</div>
        </div>
        <div class="metric-box">
            <div class="metric-label">Seed</div>
            <div class="metric-val">{res['seed']}</div>
        </div>
    </div>
    <div class="metric-foot">
        <span class="metric-tag">{spk} (#{res['speaker_id']})</span>
        <span class="metric-tag">{emo} · E={res['energy']:.2f}</span>
        <span class="metric-tag">{weights_badge} · {voc_name}</span>
        <span class="metric-tag">Vulkan GPU · {tc_label}</span>
        <span>{res['frames']} frames</span>
    </div>
    """


class PersistentVulkanTTS:
    """Thread-safe persistent Vulkan worker using qwen3-tts --serve-jsonl."""

    def __init__(self, binary: Path, assets: Path, weights: str = "int8", vocoder: str = "istftnet3"):
        self.binary = Path(binary)
        self.assets = Path(assets)
        self.weights = weights
        self.vocoder = vocoder
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self.info: dict = {}
        self._start_locked(weights, vocoder)

    def _stop_locked(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin:
                self._proc.stdin.write(json.dumps({"command": "quit"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=5)
        except Exception:
            try:
                self._proc.kill()
                self._proc.wait(timeout=3)
            except Exception:
                pass
        self._proc = None

    def _start_locked(self, weights: str, vocoder: str) -> None:
        self._stop_locked()
        self.weights = weights
        self.vocoder = vocoder
        cmd = [
            str(self.binary),
            "--assets", str(self.assets),
            "--weights", weights,
            "--vocoder", vocoder,
            "--serve-jsonl",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Vulkan worker failed to start: {err}")
        self.info = json.loads(ready_line)
        if not self.info.get("ready"):
            raise RuntimeError(f"Unexpected worker banner: {self.info}")
        print(f"[VulkanWorker] Ready ({weights}, {vocoder})", flush=True)

    def synthesize(self, payload: dict, weights: str, vocoder: str) -> dict:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None or weights != self.weights or vocoder != self.vocoder:
                self._start_locked(weights, vocoder)
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
            resp_line = self._proc.stdout.readline()
            if not resp_line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                self._start_locked(weights, vocoder)
                raise RuntimeError(f"Vulkan worker restarted after unexpected EOF: {err}")
            resp = json.loads(resp_line)
            if not resp.get("ok"):
                raise RuntimeError(resp.get("error", "Unknown synthesis error"))
            return resp


def build_app(worker: PersistentVulkanTTS, speakers: list[tuple[str, int]]) -> gr.Blocks:
    label_to_id = {label: sid for label, sid in speakers}
    id_to_label = {sid: label for label, sid in speakers}
    speaker_labels = [label for label, _ in speakers]
    default_speaker = id_to_label.get(31, speaker_labels[0])

    tmp_dir = Path(tempfile.mkdtemp(prefix="qwen3_vulkan_gradio_"))
    icon_uri = _load_icon_data_uri()
    tc_badge = "Tensor Cores ON" if worker.info.get("tensor_cores") else "Vulkan Compute"

    avatar_html = (
        f'<img src="{icon_uri}" class="chollima-avatar" alt="Chollima" />'
        if icon_uri
        else ""
    )
    hero_html = f"""
    <div class="chollima-hero">
      <div class="chollima-hero-inner">
        <div class="chollima-brand">
          {avatar_html}
          <div>
            <h1 class="chollima-title">Chollima Studio Web</h1>
            <p class="chollima-sub">Qwen3-TTS-12Hz-0.6B + 48 kHz iSTFTNet3 Vocoder · Zero-Python C++20 Vulkan Runtime</p>
          </div>
        </div>
        <div class="chollima-pills">
          <span class="chollima-pill accent">48 kHz Full-Band</span>
          <span class="chollima-pill">44 Voices · 11 Emotions</span>
          <span class="chollima-pill">Vulkan GPU · {tc_badge}</span>
          <span class="chollima-pill">Temp 0.90 Default</span>
        </div>
      </div>
    </div>
    """

    def run_tts(
        text: str,
        speaker_label: str,
        emotion: str,
        energy: float,
        style_strength: float,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        sub_temp: float,
        sub_top_p: float,
        sub_top_k: int,
        max_frames: int,
        seed: int,
    ):
        cleaned = (text or "").strip()
        if not cleaned:
            raise gr.Error("Please enter some text to synthesize.")
        speaker_id = label_to_id[speaker_label]
        actual_seed = random.randint(1, 2**31 - 1) if int(seed) < 0 else int(seed)
        out_wav = tmp_dir / f"gen_{speaker_id}_{actual_seed}_{random.randint(0, 999999)}.wav"
        payload = {
            "text": cleaned,
            "speaker_id": speaker_id,
            "emotion": emotion,
            "energy": float(energy),
            "style_strength": float(style_strength),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "repetition_penalty": float(repetition_penalty),
            "subtalker_temperature": float(sub_temp),
            "subtalker_top_p": float(sub_top_p),
            "subtalker_top_k": int(sub_top_k),
            "max_frames": int(max_frames),
            "seed": actual_seed,
            "output": str(out_wav),
        }
        res = worker.synthesize(payload, weights="int8", vocoder="istftnet3")
        audio_data, sr = sf.read(str(out_wav), dtype="float32")
        try:
            out_wav.unlink(missing_ok=True)
        except Exception:
            pass
        spec_img = render_magma_spectrogram(audio_data, sr)
        metrics_html = render_telemetry_html(
            res=res,
            sr=sr,
            weights="int8",
            vocoder="istftnet3",
            tensor_cores=bool(worker.info.get("tensor_cores")),
        )
        return (sr, audio_data), spec_img, metrics_html

    def reset_sampling():
        return 0.90, 1.0, 50, 1.05, 0.90, 1.0, 50, 400, -1

    with gr.Blocks(title="Chollima 2 — 48 kHz Vulkan TTS") as demo:
        with gr.Row(equal_height=False):
            with gr.Column(scale=7, elem_classes=["studio-card"]):
                gr.HTML('<div class="section-eyebrow">Script & Delivery</div>')
                text_in = gr.Textbox(
                    label="Utterance",
                    lines=4,
                    value="Every single book in the library is finally back in alphabetical order!",
                    placeholder="Type what you want the character to say... (Shift + Enter to generate)",
                )

                gr.HTML('<div class="section-eyebrow" style="margin-top: 8px;">Voice Casting (44 Speakers)</div>')
                speaker_in = gr.Dropdown(
                    choices=speaker_labels,
                    value=default_speaker,
                    label="Speaker",
                    filterable=True,
                )
                with gr.Row(elem_classes=["quick-chip-row"]):
                    for sid in QUICK_SPEAKER_IDS:
                        if sid in id_to_label:
                            lbl = id_to_label[sid]
                            short_name = lbl.rsplit(" (", 1)[0]
                            chip_btn = gr.Button(short_name, size="sm", elem_classes=["quick-chip"])
                            chip_btn.click(fn=lambda target=lbl: target, inputs=[], outputs=[speaker_in])

                gr.HTML('<div class="section-eyebrow" style="margin-top: 8px;">Emotion & Energy Conditioning</div>')
                emotion_in = gr.Radio(
                    choices=EMOTIONS,
                    value="Happy",
                    label="Emotion (11 styles)",
                )
                with gr.Row():
                    energy_in = gr.Slider(
                        0.0, 1.0, value=0.80, step=0.01,
                        label="Energy (0 = whisper/calm, 1 = intense)",
                    )
                    strength_in = gr.Slider(
                        0.0, 2.0, value=1.0, step=0.05,
                        label="Style Strength",
                    )

                with gr.Accordion("Sampling & Generation Parameters (Default Temp: 0.90)", open=False):
                    with gr.Row():
                        temp_in = gr.Slider(0.0, 1.5, value=0.90, step=0.05, label="Talker Temperature (0 = greedy)")
                        top_p_in = gr.Slider(0.1, 1.0, value=1.0, step=0.01, label="Talker Top-P")
                        top_k_in = gr.Slider(0, 200, value=50, step=1, label="Talker Top-K")
                        rep_in = gr.Slider(1.0, 1.5, value=1.05, step=0.01, label="Repetition Penalty")
                    with gr.Row():
                        sub_temp_in = gr.Slider(0.0, 1.5, value=0.90, step=0.05, label="Subtalker Temperature")
                        sub_top_p_in = gr.Slider(0.1, 1.0, value=1.0, step=0.01, label="Subtalker Top-P")
                        sub_top_k_in = gr.Slider(0, 200, value=50, step=1, label="Subtalker Top-K")
                    with gr.Row():
                        max_frames_in = gr.Slider(32, 1024, value=400, step=16, label="Max Frames (12.5 Hz)")
                        seed_in = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")
                        reset_btn = gr.Button("Reset Defaults", size="sm")

                synth_btn = gr.Button(
                    "Generate Speech  ·  Shift + Enter",
                    variant="primary",
                    elem_id="generate-btn",
                )

            with gr.Column(scale=5, elem_classes=["studio-card"]):
                gr.HTML('<div class="section-eyebrow">Studio Monitor · 48 kHz Output</div>')
                audio_out = gr.Audio(
                    label="Generated Audio",
                    type="numpy",
                    autoplay=True,
                )
                spec_out = gr.Image(
                    label="Full-Band Spectrogram (matplotlib magma)",
                    type="pil",
                    interactive=False,
                    height=230,
                )
                status_out = gr.HTML(render_telemetry_html())

        def pick_label(sid: int) -> str:
            return id_to_label.get(sid, speaker_labels[0])

        gr.Examples(
            label="Curated Performance Presets",
            examples=[
                ["Shh... keep your voice down. Nobody else knows about this secret wing of the library.", pick_label(31), "Whispering", 0.22, 1.0],
                ["Every single book in the library is finally back in alphabetical order!", pick_label(31), "Happy", 0.88, 1.0],
                ["Move it, maggots! That control point is not going to capture itself!", pick_label(41), "Shouting", 0.98, 1.0],
                ["Yeah, that's right! I took out three of you before lunch, and I didn't even break a sweat, pal!", pick_label(39), "Shouting", 0.95, 1.0],
                ["Alert. Mission begins in ten seconds. Do not disappoint me.", pick_label(43), "Neutral", 0.72, 1.0],
                ["You imbecile! You just gave away our entire position!", pick_label(42), "Angry", 0.85, 1.0],
                ["Oh dear... all my finest silk gowns have been completely ruined.", pick_label(19), "Sad", 0.42, 1.0],
                ["Um, excuse me, could we maybe speak a little more quietly?", pick_label(11), "Whispering", 0.22, 1.0],
                ["Wait a second, are we throwing a surprise party right now?!", pick_label(17), "Surprised", 0.95, 1.0],
                ["Oh, how terribly predictable. Can't we have just a tiny bit of chaos?", pick_label(10), "Annoyed", 0.65, 1.0],
            ],
            inputs=[text_in, speaker_in, emotion_in, energy_in, strength_in],
        )

        reset_btn.click(
            fn=reset_sampling,
            inputs=[],
            outputs=[
                temp_in, top_p_in, top_k_in, rep_in,
                sub_temp_in, sub_top_p_in, sub_top_k_in,
                max_frames_in, seed_in,
            ],
        )

        synth_btn.click(
            fn=run_tts,
            inputs=[
                text_in, speaker_in, emotion_in, energy_in, strength_in,
                temp_in, top_p_in, top_k_in, rep_in,
                sub_temp_in, sub_top_p_in, sub_top_k_in,
                max_frames_in, seed_in,
            ],
            outputs=[audio_out, spec_out, status_out],
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=40007)
    parser.add_argument("--no-share", action="store_true", help="Disable Gradio public tunnel")
    args = parser.parse_args()

    speakers = load_speakers(args.assets)
    worker = PersistentVulkanTTS(args.binary, args.assets, weights="int8", vocoder="istftnet3")
    demo = build_app(worker, speakers)
    demo.queue(default_concurrency_limit=1)

    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.indigo,
        secondary_hue=gr.themes.colors.teal,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_lg,
        font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
    )

    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=not args.no_share,
        show_error=True,
        theme=theme,
        css=CUSTOM_CSS,
        js=SHIFT_ENTER_JS,
        favicon_path=str(APP_ICON_PATH) if APP_ICON_PATH.exists() else None,
    )


if __name__ == "__main__":
    main()
