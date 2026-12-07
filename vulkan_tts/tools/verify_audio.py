#!/usr/bin/env python3
"""Verify emitted speech with a mel plot first and local Whisper transcription second."""

from __future__ import annotations

import argparse
import json
import math
import os
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft


DEFAULT_WHISPER = Path(
    "/workspace/hf/hub/models--openai--whisper-large-v3-turbo/snapshots/"
    "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
)


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Audio is empty or non-finite: {path}")
    return audio.mean(axis=1), rate


def write_report(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path, flush=True)


def audio_stats(audio: np.ndarray, rate: int) -> dict:
    peak = float(np.abs(audio).max())
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    hop = max(1, rate // 100)
    padded = np.pad(audio, (0, -len(audio) % hop))
    window_rms = np.sqrt(np.mean(np.square(padded.reshape(-1, hop), dtype=np.float64), axis=1))
    active = np.flatnonzero(window_rms > max(1e-8, window_rms.max() * 0.01))
    return {
        "duration_seconds": len(audio) / rate,
        "sample_rate_hz": rate,
        "peak": peak,
        "rms_dbfs": 20 * math.log10(max(rms, 1e-12)),
        "samples_at_full_scale": int(np.count_nonzero(np.abs(audio) >= 32767.0 / 32768.0)),
        "active_windows": int(active.size),
        "active_span_seconds": (float(active[0] * hop / rate), min(len(audio), (active[-1] + 1) * hop) / rate)
        if active.size else None,
    }


def log_mel(audio: np.ndarray, rate: int, max_hz: float, bins: int = 80):
    window = min(2048, len(audio))
    overlap = max(0, window - max(1, round(rate * 0.01)))
    hz, time, coefficients = stft(audio, fs=rate, nperseg=window, noverlap=overlap)
    # HTK mel spacing, with triangular filters evaluated directly on FFT bins.
    mel_min, mel_max = 2595 * np.log10(1 + np.asarray([40, max_hz]) / 700)
    edges = 700 * (10 ** (np.linspace(mel_min, mel_max, bins + 2) / 2595) - 1)
    lower = (hz - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    upper = (edges[2:, None] - hz) / (edges[2:] - edges[1:-1])[:, None]
    filters = np.maximum(0, np.minimum(lower, upper))
    power = filters @ np.abs(coefficients) ** 2
    return time, 10 * np.log10(np.maximum(power, 1e-12)), edges[1:-1]


def render_mel(wav: Path, reference: Path | None, dest: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    paths = [wav] + ([reference] if reference else [])
    tracks = [read_audio(path) for path in paths]
    max_hz = min(16000, min(rate / 2 for _, rate in tracks))
    spectrograms = [log_mel(audio, rate, max_hz) for audio, rate in tracks]
    top = float(max(power.max() for _, power, _ in spectrograms))
    fig, axes = plt.subplots(2, len(tracks), squeeze=False, figsize=(7 * len(tracks), 5.8),
                            gridspec_kw={"height_ratios": [1, 3]}, layout="constrained")
    for column, ((audio, rate), (time, mel_db, hz)) in enumerate(zip(tracks, spectrograms)):
        title = "Output" if column == 0 else "Reference"
        upper, lower = axes[:, column]
        upper.plot(np.arange(len(audio)) / rate, audio, color="#245887", linewidth=0.65)
        upper.set(title=f"{title} · {paths[column].name}", ylabel="Amplitude", ylim=(-1.05, 1.05))
        upper.set_xlim(0, len(audio) / rate)
        upper.grid(alpha=0.2)
        image = lower.pcolormesh(time, np.arange(len(hz)), mel_db, cmap="magma", shading="auto",
                                vmin=top - 70, vmax=top, rasterized=True)
        ticks_hz = [100, 250, 500, 1000, 2000, 4000, 8000, 12000, 16000]
        ticks_hz = [h for h in ticks_hz if hz[0] <= h <= hz[-1]]
        lower.set_yticks(np.interp(ticks_hz, hz, np.arange(len(hz))), [f"{h:g}" for h in ticks_hz])
        lower.set(xlabel="Time (s)", ylabel="Mel frequency (Hz)", xlim=(0, len(audio) / rate))
    fig.colorbar(image, ax=axes[1, :].tolist(), label="Mel energy (dB)")
    plot = dest / f"{wav.stem}.mel.png"
    fig.savefig(plot, dpi=160)
    plt.close(fig)
    print(plot, flush=True)
    write_report(dest / f"{wav.stem}.mel.json", {
        "output": str(wav),
        "output_audio": audio_stats(*tracks[0]),
        "reference": str(reference) if reference else None,
        "reference_audio": audio_stats(*tracks[1]) if reference else None,
        "plot": str(plot),
        "display_db_range": [top - 70, top],
    })


# Whisper commonly standardizes these spellings in the included English prompts.
ALIASES = {"catalogue": "catalog", "sandvich": "sandwich", "alright": "all right"}
CONTRACTIONS = {"can't": "can not", "won't": "will not", "shan't": "shall not", "let's": "let us"}
CONTRACTION_ENDINGS = {"n't": "not", "'re": "are", "'ve": "have", "'ll": "will", "'m": "am"}
COMMON_IS_CONTRACTIONS = {"it's": "it is", "that's": "that is", "what's": "what is", "here's": "here is"}


def words(text: str, aliases: dict[str, str] | None = None) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "'").replace("‘", "'")
    normalized = "".join(c if c == "'" or unicodedata.category(c)[0] in "LMN" else " " for c in normalized)
    tokens = [word.strip("'") for word in normalized.split() if word.strip("'")]
    if aliases is None:
        return tokens
    result = []
    for token in tokens:
        expansion = aliases.get(token, CONTRACTIONS.get(token, COMMON_IS_CONTRACTIONS.get(token)))
        if expansion is not None:
            result.extend(expansion.split())
            continue
        for suffix, full in CONTRACTION_ENDINGS.items():
            if token.endswith(suffix) and len(token) > len(suffix):
                result.extend((token[:-len(suffix)], full))
                break
        else:
            result.append(token)
    return result


def word_errors(expected: list[str], actual: list[str]) -> dict:
    # Store only one edit-distance row at a time along with its error counts.
    previous = [(0, 0, i) for i in range(len(actual) + 1)]
    for row, left in enumerate(expected, 1):
        current = [(0, row, 0)]
        for column, right in enumerate(actual, 1):
            s, d, i = previous[column - 1]
            substitute = (s + (left != right), d, i)
            s, d, i = previous[column]
            delete = (s, d + 1, i)
            s, d, i = current[-1]
            insert = (s, d, i + 1)
            current.append(min((substitute, delete, insert), key=sum))
        previous = current
    substitutions, deletions, insertions = previous[-1]
    return {"word_error_rate": sum(previous[-1]) / len(expected) if expected else None,
            "reference_words": len(expected), "substitutions": substitutions,
            "deletions": deletions, "insertions": insertions}


def normalized_transcript(prompt: str, transcript: str, aliases: dict[str, str]) -> dict:
    expected = words(prompt, aliases)
    actual = words(transcript, aliases)
    return {
        "transcript": transcript,
        "literal": word_errors(words(prompt), words(transcript)),
        "noise_normalized": word_errors(expected, actual),
        "normalized_prompt": " ".join(expected),
        "normalized_transcript": " ".join(actual),
    }


def run_asr(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    model_path = args.whisper_model.resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"Local Whisper checkpoint not found: {model_path}")
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_path, torch_dtype=dtype, local_files_only=True)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    transcribe = pipeline("automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
                          feature_extractor=processor.feature_extractor, device=device,
                          torch_dtype=dtype)
    generate_kwargs = {"task": "transcribe"}
    if args.language != "auto":
        generate_kwargs["language"] = args.language

    aliases = dict(ALIASES)
    for pair in args.alias:
        key, separator, value = pair.partition("=")
        key, value = words(key), words(value)
        if not separator or len(key) != 1 or not value:
            raise ValueError("--alias takes a single word and its replacement, e.g. colour=color")
        aliases[key[0]] = " ".join(value)

    def assess(path: Path) -> dict:
        audio, rate = read_audio(path)
        divisor = math.gcd(rate, 16000)
        if rate != 16000:
            audio = resample_poly(audio, 16000 // divisor, rate // divisor).astype(np.float32)
        decoded = transcribe({"raw": audio, "sampling_rate": 16000}, generate_kwargs=generate_kwargs,
                             return_timestamps=len(audio) > processor.feature_extractor.n_samples)
        return {"path": str(path), **normalized_transcript(args.text, decoded["text"].strip(), aliases)}

    output = assess(args.wav)
    reference = assess(args.reference) if args.reference else None
    print(f"Output transcript: {output['transcript']}")
    if reference:
        print(f"Reference transcript: {reference['transcript']}")
    write_report(args.output_dir / f"{args.wav.stem}.asr.json", {
        "prompt": args.text, "whisper_model": str(model_path), "device": device,
        "word_aliases": aliases, "output": output, "reference": reference,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    mel = commands.add_parser("mel", help="Render a mel spectrogram for visual inspection")
    asr = commands.add_parser("asr", help="Transcribe speech after reviewing the mel plot")
    default_dest = Path(__file__).resolve().parents[1] / "build/proof"
    for command in (mel, asr):
        command.add_argument("wav", type=Path)
        command.add_argument("--reference", type=Path, help="Reference WAV with the same prompt")
        command.add_argument("--output-dir", type=Path, default=default_dest)
    asr.add_argument("--text", required=True, help="Expected spoken transcript")
    asr.add_argument("--whisper-model", type=Path, default=Path(os.environ.get("WHISPER_MODEL_DIR", DEFAULT_WHISPER)))
    asr.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    asr.add_argument("--language", default="en", help="Whisper language code or auto")
    asr.add_argument("--alias", action="append", default=[], help="Additional known ASR variant (word=replacement)")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "mel":
        render_mel(args.wav, args.reference, args.output_dir)
    else:
        run_asr(args)


if __name__ == "__main__":
    main()
