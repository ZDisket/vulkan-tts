#!/usr/bin/env python3
"""Gradio web demo backed by the persistent Vulkan Qwen3-TTS-12Hz-0.6B (Epoch 3) runner."""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Optional

import gradio as gr
import soundfile as sf

DEFAULT_BIN = Path("/workspace/ttsmodel/qwen3_vulkan_tts/build/release/qwen3-tts")
DEFAULT_ASSETS = Path("/workspace/ttsmodel/qwen3_vulkan_tts/assets_pny_ep3")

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


class PersistentVulkanTTS:
    """Thread-safe persistent Vulkan worker using qwen3-tts --serve-jsonl."""

    def __init__(self, binary: Path, assets: Path, weights: str = "fp16", vocoder: str = "istftnet3"):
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
        print(f"[VulkanWorker] Ready ({weights}, {vocoder}): {self.info}", flush=True)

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
    speaker_labels = [label for label, _ in speakers]
    default_speaker = next((lbl for lbl, sid in speakers if sid == 31), speaker_labels[0])

    tmp_dir = Path(tempfile.mkdtemp(prefix="qwen3_vulkan_gradio_"))

    def run_tts(
        text: str,
        speaker_label: str,
        emotion: str,
        energy: float,
        style_strength: float,
        weights: str,
        vocoder: str,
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
        res = worker.synthesize(payload, weights=weights, vocoder=vocoder)
        audio_data, sr = sf.read(str(out_wav), dtype="float32")
        try:
            out_wav.unlink(missing_ok=True)
        except Exception:
            pass
        dev_name = worker.info.get("device", "Vulkan")
        tc = "on" if worker.info.get("tensor_cores") else "off"
        voc_name = res.get("vocoder", worker.info.get("vocoder", vocoder))
        status = (
            f"**{res['speaker']}** (id {res['speaker_id']}) · **{res['emotion']}** · "
            f"energy `{res['energy']:.2f}` · seed `{res['seed']}`  \n"
            f"`{res['frames']}` frames (**{res['audio_sec']:.2f}s** @ `{sr // 1000} kHz`) in "
            f"`{res['gen_sec']:.3f}s` talker + `{res['dec_sec']:.3f}s` decode = "
            f"**{res['rtf']:.2f}x realtime** · `{weights.upper()}` · `{voc_name}` · {dev_name} (tensor cores: {tc})"
        )
        return (sr, audio_data), status

    with gr.Blocks(title="Chollima — Qwen3-TTS + iSTFTNet3 48 kHz (Vulkan)") as demo:
        gr.Markdown(
            "# Chollima (Qwen3-TTS-12Hz-0.6B + iSTFTNet3 48 kHz) — Vulkan Runtime Demo\n"
            "44 speakers (MLP + TF2 + Announcer) · 11 emotions + continuous energy · "
            "48 kHz iSTFTNet3 vocoder on Vulkan GPU (`VK_KHR_cooperative_matrix`)"
        )
        with gr.Row():
            with gr.Column(scale=3):
                text_in = gr.Textbox(
                    label="Text",
                    lines=3,
                    value="Every single book in the library is finally back in alphabetical order!",
                    placeholder="Type what you want the character to say...",
                )
                with gr.Row():
                    speaker_in = gr.Dropdown(
                        choices=speaker_labels,
                        value=default_speaker,
                        label="Speaker (44 voices)",
                    )
                    emotion_in = gr.Dropdown(
                        choices=EMOTIONS,
                        value="Happy",
                        label="Emotion (11 styles)",
                    )
                with gr.Row():
                    energy_in = gr.Slider(0.0, 1.0, value=0.80, step=0.01, label="Energy (0 = quiet, 1 = intense)")
                    strength_in = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="Style Strength")
                    weights_in = gr.Radio(["fp16", "int8"], value=worker.weights, label="Vulkan Precision")
                    vocoder_in = gr.Radio(["istftnet3", "bigvgan"], value=worker.vocoder, label="Vocoder (48kHz / 24kHz)")

                with gr.Accordion("Sampling & Generation Parameters", open=False):
                    with gr.Row():
                        temp_in = gr.Slider(0.0, 1.5, value=0.80, step=0.05, label="Talker Temperature (0 = greedy)")
                        top_p_in = gr.Slider(0.1, 1.0, value=0.92, step=0.01, label="Talker Top-P")
                        top_k_in = gr.Slider(0, 200, value=50, step=1, label="Talker Top-K")
                        rep_in = gr.Slider(1.0, 1.5, value=1.05, step=0.01, label="Repetition Penalty")
                    with gr.Row():
                        sub_temp_in = gr.Slider(0.0, 1.5, value=0.80, step=0.05, label="Subtalker Temperature")
                        sub_top_p_in = gr.Slider(0.1, 1.0, value=0.92, step=0.01, label="Subtalker Top-P")
                        sub_top_k_in = gr.Slider(0, 200, value=50, step=1, label="Subtalker Top-K")
                    with gr.Row():
                        max_frames_in = gr.Slider(32, 1024, value=320, step=16, label="Max Frames (12.5 Hz)")
                        seed_in = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")

                synth_btn = gr.Button("Generate Speech", variant="primary")

            with gr.Column(scale=2):
                audio_out = gr.Audio(label="Generated Audio (48 kHz iSTFTNet3 / 24 kHz BigVGAN)", type="numpy", autoplay=True)
                status_out = gr.Markdown("Ready.")

        def pick_label(sid: int) -> str:
            return next(lbl for lbl, i in speakers if i == sid)

        gr.Examples(
            label="Quick Presets",
            examples=[
                ["Every single book in the library is finally back in alphabetical order!", pick_label(31), "Happy", 0.88, 1.0],
                ["Move it, maggots! That control point is not going to capture itself!", pick_label(41), "Shouting", 0.98, 1.0],
                ["Um, excuse me, could we maybe speak a little more quietly?", pick_label(11), "Whispering", 0.22, 1.0],
                ["Alert. Mission begins in ten seconds. Do not disappoint me.", pick_label(43), "Neutral", 0.72, 1.0],
                ["You imbecile! You just gave away our entire position!", pick_label(42), "Angry", 0.85, 1.0],
                ["Oh dear... all my finest silk gowns have been completely ruined.", pick_label(19), "Sad", 0.42, 1.0],
                ["Wait a second, are we throwing a surprise party right now?!", pick_label(17), "Surprised", 0.95, 1.0],
                ["Oh, how terribly predictable. Can't we have just a tiny bit of chaos?", pick_label(10), "Annoyed", 0.65, 1.0],
            ],
            inputs=[text_in, speaker_in, emotion_in, energy_in, strength_in],
        )

        synth_btn.click(
            fn=run_tts,
            inputs=[
                text_in, speaker_in, emotion_in, energy_in, strength_in, weights_in, vocoder_in,
                temp_in, top_p_in, top_k_in, rep_in,
                sub_temp_in, sub_top_p_in, sub_top_k_in,
                max_frames_in, seed_in,
            ],
            outputs=[audio_out, status_out],
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--weights", choices=["fp16", "int8"], default="fp16")
    parser.add_argument("--vocoder", choices=["istftnet3", "bigvgan"], default="istftnet3")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=40007)
    parser.add_argument("--no-share", action="store_true", help="Disable Gradio public tunnel")
    args = parser.parse_args()

    speakers = load_speakers(args.assets)
    worker = PersistentVulkanTTS(args.binary, args.assets, weights=args.weights, vocoder=args.vocoder)
    demo = build_app(worker, speakers)
    demo.queue(default_concurrency_limit=1)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=not args.no_share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
