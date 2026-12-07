#!/usr/bin/env python3
"""Encode all 44-speaker clips into Qwen3 12Hz 16-codebook tokens + text tokens + stratified train/val split."""

import importlib.machinery
import json
import math
import random
import sys
import time
import types
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

# Lightweight torchaudio stub so qwen_tts imports without torchaudio wheel
for name in ("torchaudio", "torchaudio.compliance", "torchaudio.compliance.kaldi"):
    if name not in sys.modules:
        m = types.ModuleType(name)
        m.__spec__ = importlib.machinery.ModuleSpec(name, None)
        sys.modules[name] = m

from qwen_tts import Qwen3TTSTokenizer
from transformers import AutoTokenizer

ROOT = Path("/workspace/ttsmodel")
BASE_MODEL_DIR = ROOT / "qwen3_tts_base_hf"
DATA_DIR = ROOT / "qwen3_sft/data"


def load_audio_24k(path: str) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != 24000:
        g = math.gcd(24000, sr)
        wav = resample_poly(wav, 24000 // g, sr // g).astype(np.float32)
    return wav


def main():
    t0 = time.time()
    records = [json.loads(line) for line in open(DATA_DIR / "manifest_labeled.jsonl")]
    n = len(records)
    print(f"Loaded {n} labeled records from manifest_labeled.jsonl", flush=True)

    # Load Qwen3 text tokenizer
    text_tok = AutoTokenizer.from_pretrained(str(BASE_MODEL_DIR))
    # Load Qwen3 12Hz speech tokenizer (full encoder+decoder) on CUDA
    speech_tok = Qwen3TTSTokenizer.from_pretrained(
        str(BASE_MODEL_DIR / "speech_tokenizer"),
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )
    speech_tok.model.eval()
    target_sr = int(speech_tok.feature_extractor.sampling_rate)
    assert target_sr == 24000, f"Unexpected speech tokenizer sr={target_sr}"
    print(f"Loaded Qwen3-12Hz speech tokenizer on CUDA in {time.time() - t0:.1f}s", flush=True)

    # Length-sorted dynamic batching
    order = sorted(range(n), key=lambda i: records[i]["duration"])
    batches = []
    cur = []
    cur_max = 0.0
    for idx in order:
        d = records[idx]["duration"]
        nm = max(cur_max, d)
        if cur and (len(cur) >= 32 or (len(cur) + 1) * nm > 140.0):
            batches.append(cur)
            cur = [idx]
            cur_max = d
        else:
            cur.append(idx)
            cur_max = nm
    if cur:
        batches.append(cur)

    print(f"Encoding {n} clips across {len(batches)} length-sorted batches...", flush=True)
    pool = ThreadPoolExecutor(max_workers=8)
    codes_by_idx = [None] * n
    t_enc = time.time()
    done = 0

    next_fut = pool.submit(lambda idxs: [load_audio_24k(records[i]["audio_path"]) for i in idxs], batches[0])
    for bi, batch_idxs in enumerate(batches):
        wavs = next_fut.result()
        if bi + 1 < len(batches):
            next_fut = pool.submit(lambda idxs: [load_audio_24k(records[i]["audio_path"]) for i in idxs], batches[bi + 1])

        inputs = speech_tok.feature_extractor(
            raw_audio=wavs,
            sampling_rate=24000,
            return_tensors="pt",
        )
        input_values = inputs["input_values"].squeeze(1).to("cuda", dtype=torch.bfloat16, non_blocking=True)
        padding_mask = inputs["padding_mask"].squeeze(1).to("cuda", non_blocking=True)

        with torch.inference_mode():
            enc = speech_tok.model.encode(input_values, padding_mask, return_dict=True)
            for idx, c in zip(batch_idxs, enc.audio_codes):
                arr = c.detach().cpu().numpy().astype(np.uint16)
                assert arr.ndim == 2 and arr.shape[1] == 16, f"Bad code shape {arr.shape}"
                codes_by_idx[idx] = arr

        done += len(batch_idxs)
        if (bi + 1) % 150 == 0 or bi + 1 == len(batches):
            el = time.time() - t_enc
            print(f"  [{done}/{n}] {bi+1}/{len(batches)} batches | {done/max(el,1e-6):.0f} clips/s | {el:.1f}s", flush=True)

    pool.shutdown()

    # Stratified train/val split: per speaker, ~2% val (min 2, max 20 clips/speaker), fixed seed 42
    rng = random.Random(42)
    by_spk = defaultdict(list)
    for i, r in enumerate(records):
        by_spk[r["speaker_id"]].append(i)
    val_set = set()
    for sid, idxs in sorted(by_spk.items()):
        idxs_copy = list(idxs)
        rng.shuffle(idxs_copy)
        n_val = max(2, min(20, int(round(len(idxs_copy) * 0.02))))
        val_set.update(idxs_copy[:n_val])

    # Pack all audio codes into one contiguous uint16 array [total_frames, 16]
    total_frames = sum(int(c.shape[0]) for c in codes_by_idx)
    flat_codes = np.empty((total_frames, 16), dtype=np.uint16)
    offset = 0

    train_count = 0
    val_count = 0
    frame_counts = []
    text_lens = []

    with open(DATA_DIR / "manifest_prepared.jsonl", "w") as f:
        for i, r in enumerate(records):
            arr = codes_by_idx[i]
            nf = int(arr.shape[0])
            flat_codes[offset : offset + nf] = arr
            text_ids = text_tok.encode(r["text"], add_special_tokens=False)
            split = "val" if i in val_set else "train"
            if split == "val":
                val_count += 1
            else:
                train_count += 1
            frame_counts.append(nf)
            text_lens.append(len(text_ids))

            row = dict(r)
            row["idx"] = i
            row["split"] = split
            row["code_offset"] = offset
            row["num_frames"] = nf
            row["text_token_ids"] = text_ids
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            offset += nf

    np.save(DATA_DIR / "audio_codes_flat.npy", flat_codes)

    # Save a round-trip sanity WAV from 1 MLP + 1 TF2 + 1 Announcer clip
    sample_idxs = [
        next(i for i, r in enumerate(records) if r["speaker_id"] == 31 and r["duration"] > 2.5),  # Twilight
        next(i for i, r in enumerate(records) if r["speaker_id"] == 41 and r["duration"] > 2.0),  # Soldier
        next(i for i, r in enumerate(records) if r["speaker_id"] == 43 and r["duration"] > 2.0),  # Announcer
    ]
    sanity_dir = DATA_DIR / "roundtrip_sanity"
    sanity_dir.mkdir(exist_ok=True)
    with torch.inference_mode():
        for si in sample_idxs:
            r = records[si]
            wavs, sr = speech_tok.decode([{"audio_codes": torch.from_numpy(codes_by_idx[si].astype(np.int64)).to("cuda")}])
            out_wav = sanity_dir / f"spk{r['speaker_id']}_{r['speaker_name'].replace(' ', '_')}_{r['emotion_name']}.wav"
            sf.write(str(out_wav), wavs[0], sr)

    emo_stats = json.loads((DATA_DIR / "emotion_energy_stats.json").read_text())
    summary = {
        **emo_stats,
        "train_clips": train_count,
        "val_clips": val_count,
        "total_audio_hours": round(sum(r["duration"] for r in records) / 3600.0, 3),
        "total_12hz_frames": int(total_frames),
        "avg_frames": round(float(np.mean(frame_counts)), 2),
        "max_frames": int(np.max(frame_counts)),
        "min_frames": int(np.min(frame_counts)),
        "avg_text_tokens": round(float(np.mean(text_lens)), 2),
        "max_text_tokens": int(np.max(text_lens)),
        "code_range": [int(flat_codes.min()), int(flat_codes.max())],
    }
    (DATA_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"DONE tokenizing in {time.time() - t0:.1f}s!")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("emotion_names",)}, indent=2))


if __name__ == "__main__":
    main()
