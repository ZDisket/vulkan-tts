#!/usr/bin/env python3
"""Build clean 44-speaker manifest (33 MLP + 11 TF2 incl. Announcer) for Qwen3-TTS SFT."""

import csv
import json
import os
import re
from collections import Counter
from pathlib import Path

import soundfile as sf

ROOT = Path("/workspace/ttsmodel")
EXTRACTED = ROOT / "dataset/extracted"
OUT_DIR = ROOT / "qwen3_sft/data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EMOTION_NAMES = [
    "Neutral",     # 0
    "Happy",       # 1
    "Sad",         # 2
    "Angry",       # 3
    "Annoyed",     # 4
    "Fearful",     # 5
    "Surprised",   # 6
    "Disgusted",   # 7
    "Whispering",  # 8
    "Nonverbal",   # 9
    "Shouting",    # 10
]

EXACT_MLP_MOOD_TO_ID = {
    "neutral": 0,
    "happy": 1,
    "sad": 2,
    "angry": 3,
    "annoyed": 4,
    "fear": 5,
    "fearful": 5,
    "surprised": 6,
    "disgust": 7,
    "disgusted": 7,
    "whispering": 8,
    "nonverbal": 9,
    "shouting": 10,
}


def map_mlp_mood(mood_raw: str):
    """Map unambiguous MLP dataset mood tags to 11-class ID; None -> fallback emotion classifier."""
    m = " ".join(mood_raw.strip().lower().split())
    if not m:
        return None
    tokens = m.split()
    if "whispering" in tokens:
        return 8
    if "shouting" in tokens:
        return 10
    if m in EXACT_MLP_MOOD_TO_ID:
        return EXACT_MLP_MOOD_TO_ID[m]
    return None


def clean_text(text: str) -> str:
    text = text.replace("\ufeff", "").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def index_dir_ci(directory: Path) -> dict[str, Path]:
    mapping = {}
    for p in directory.iterdir():
        if p.is_file():
            mapping[p.name.lower()] = p
    return mapping


def main():
    # Load MOSS 43 speakers and append TF2 Announcer as speaker_id 43
    speakers = []
    with open(ROOT / "model/moss_tts_torchopt_runner_bundle/speaker_id_map.csv") as f:
        for row in csv.DictReader(f):
            speakers.append({
                "speaker_id": int(row["speaker_id"]),
                "name": row["name"],
                "display_name": row["display_name"],
            })
    speakers.append({
        "speaker_id": 43,
        "name": "announcer",
        "display_name": "Announcer",
    })

    mlp_name_to_id = {s["name"]: s["speaker_id"] for s in speakers if s["speaker_id"] <= 32}

    records = []
    skipped = Counter()
    mood_mapped_counts = Counter()
    mood_fallback_counts = Counter()

    # 1. MLP (speakers 0..32)
    pat = re.compile(r"^(\d{2}_\d{2}_\d{2})_([^_]+)_([^_]*)_([^_]*)_(.*)\.flac$", re.IGNORECASE)
    mlp_root = EXTRACTED / "mlp"
    for flac_path in sorted(mlp_root.rglob("*.flac")):
        mo = pat.match(flac_path.name)
        if not mo:
            skipped["mlp_bad_name"] += 1
            continue
        ts, spk, mood_raw, noise, text_fallback = mo.groups()
        if spk not in mlp_name_to_id:
            skipped["mlp_unknown_spk"] += 1
            continue
        if "noisy" in noise.strip().lower():
            skipped["mlp_noisy"] += 1
            continue
        txt_path = flac_path.with_suffix(".txt")
        if txt_path.is_file():
            text = clean_text(txt_path.read_text(encoding="utf-8", errors="replace"))
        else:
            text = clean_text(text_fallback)
        if not text:
            skipped["mlp_empty_text"] += 1
            continue
        try:
            info = sf.info(str(flac_path))
            dur = float(info.duration)
            sr = int(info.samplerate)
        except Exception:
            skipped["mlp_corrupt_audio"] += 1
            continue
        if dur < 0.15 or dur > 45.0:
            skipped["mlp_bad_duration"] += 1
            continue
        ds_emo = map_mlp_mood(mood_raw)
        if ds_emo is not None:
            mood_mapped_counts[EMOTION_NAMES[ds_emo]] += 1
        else:
            mood_fallback_counts[mood_raw.strip() or "<empty>"] += 1
        records.append({
            "utt_id": f"mlp_{len(records):06d}",
            "source": "mlp",
            "speaker_id": mlp_name_to_id[spk],
            "speaker_name": spk,
            "audio_path": str(flac_path),
            "text": text,
            "duration": round(dur, 4),
            "sample_rate": sr,
            "dataset_mood_raw": mood_raw.strip(),
            "dataset_emotion_id": ds_emo,
        })

    # 2. TF2 Most (demo, engineer, heavy, medic, merasmus, pauling, scout, sniper, spy)
    tf2_most_specs = [
        (33, "demo", "demoman", "demo_dataset.txt"),
        (34, "engineer", "engineer", "engineer_dataset.txt"),
        (35, "heavy", "heavy", "heavy_dataset.txt"),
        (36, "medic", "medic", "medic_dataset.txt"),
        (37, "merasmus", "merasmus", "merasmus_dataset.txt"),
        (38, "pauling", "pauling", "pauling_dataset.txt"),
        (39, "scout", "scout", "scout_dataset.txt"),
        (40, "sniper", "sniper", "sniper_dataset.txt"),
        (42, "spy", "spy", "spy_dataset.txt"),
    ]
    tf2_most_root = EXTRACTED / "tf2_most"
    for sid, spk_name, folder_name, txt_file in tf2_most_specs:
        audio_map = index_dir_ci(tf2_most_root / folder_name)
        seen_paths = set()
        for line in (tf2_most_root / txt_file).read_text(encoding="utf-8", errors="replace").splitlines():
            if "|" not in line:
                continue
            rel, raw_text = line.split("|", 1)
            fname = os.path.basename(rel.strip()).lower()
            wav_path = audio_map.get(fname)
            if wav_path is None:
                skipped[f"tf2_{spk_name}_missing"] += 1
                continue
            if wav_path in seen_paths:
                skipped[f"tf2_{spk_name}_dup"] += 1
                continue
            seen_paths.add(wav_path)
            text = clean_text(raw_text)
            if not text:
                skipped[f"tf2_{spk_name}_empty"] += 1
                continue
            try:
                info = sf.info(str(wav_path))
                dur = float(info.duration)
                sr = int(info.samplerate)
            except Exception:
                skipped[f"tf2_{spk_name}_corrupt"] += 1
                continue
            if dur < 0.15 or dur > 45.0:
                skipped[f"tf2_{spk_name}_bad_dur"] += 1
                continue
            records.append({
                "utt_id": f"tf2_{spk_name}_{len(records):06d}",
                "source": "tf2",
                "speaker_id": sid,
                "speaker_name": spk_name,
                "audio_path": str(wav_path),
                "text": text,
                "duration": round(dur, 4),
                "sample_rate": sr,
                "dataset_mood_raw": "",
                "dataset_emotion_id": None,
            })

    # 3. TF2 Soldier (speaker_id 41)
    sol_root = EXTRACTED / "tf2_soldier"
    sol_map = index_dir_ci(sol_root / "wavs")
    seen_sol = set()
    for split_file in ("train.txt", "val.txt"):
        for line in (sol_root / split_file).read_text(encoding="utf-8", errors="replace").splitlines():
            if "|" not in line:
                continue
            rel, raw_text = line.split("|", 1)
            fname = os.path.basename(rel.strip()).lower()
            wav_path = sol_map.get(fname)
            if wav_path is None:
                skipped["tf2_soldier_missing"] += 1
                continue
            if wav_path in seen_sol:
                continue
            seen_sol.add(wav_path)
            text = clean_text(raw_text)
            if not text:
                skipped["tf2_soldier_empty"] += 1
                continue
            try:
                info = sf.info(str(wav_path))
                dur = float(info.duration)
                sr = int(info.samplerate)
            except Exception:
                skipped["tf2_soldier_corrupt"] += 1
                continue
            if dur < 0.15 or dur > 45.0:
                skipped["tf2_soldier_bad_dur"] += 1
                continue
            records.append({
                "utt_id": f"tf2_soldier_{len(records):06d}",
                "source": "tf2",
                "speaker_id": 41,
                "speaker_name": "soldier",
                "audio_path": str(wav_path),
                "text": text,
                "duration": round(dur, 4),
                "sample_rate": sr,
                "dataset_mood_raw": "",
                "dataset_emotion_id": None,
            })

    # 4. TF2 Announcer (speaker_id 43)
    ann_root = EXTRACTED / "tf2_announcer"
    ann_map = index_dir_ci(ann_root / "resources")
    seen_ann = set()
    for line in (ann_root / "tf2_announcer_dataset.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        if "|" not in line:
            continue
        rel, raw_text = line.split("|", 1)
        fname = os.path.basename(rel.strip()).lower()
        wav_path = ann_map.get(fname)
        if wav_path is None:
            skipped["tf2_announcer_missing"] += 1
            continue
        if wav_path in seen_ann:
            continue
        seen_ann.add(wav_path)
        text = clean_text(raw_text)
        if not text:
            skipped["tf2_announcer_empty"] += 1
            continue
        try:
            info = sf.info(str(wav_path))
            dur = float(info.duration)
            sr = int(info.samplerate)
        except Exception:
            skipped["tf2_announcer_corrupt"] += 1
            continue
        if dur < 0.15 or dur > 45.0:
            skipped["tf2_announcer_bad_dur"] += 1
            continue
        records.append({
            "utt_id": f"tf2_announcer_{len(records):06d}",
            "source": "tf2",
            "speaker_id": 43,
            "speaker_name": "announcer",
            "audio_path": str(wav_path),
            "text": text,
            "duration": round(dur, 4),
            "sample_rate": sr,
            "dataset_mood_raw": "",
            "dataset_emotion_id": None,
        })

    # Write manifest & 44-speaker CSV
    spk_counts = Counter(r["speaker_id"] for r in records)
    spk_hours = Counter()
    for r in records:
        spk_hours[r["speaker_id"]] += r["duration"] / 3600.0

    with open(OUT_DIR / "speaker_id_map_44.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["speaker_id", "name", "display_name", "label", "utterance_count", "hours"])
        for s in speakers:
            sid = s["speaker_id"]
            w.writerow([sid, s["name"], s["display_name"], f"{s['display_name']} ({sid})",
                        spk_counts[sid], f"{spk_hours[sid]:.4f}"])

    with open(OUT_DIR / "manifest_raw.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    total_hours = sum(r["duration"] for r in records) / 3600.0
    ds_labeled = sum(1 for r in records if r["dataset_emotion_id"] is not None)
    print(f"Total clips: {len(records)} | Total hours: {total_hours:.2f} h | Speakers: {len(spk_counts)}")
    print(f"  MLP clips: {sum(1 for r in records if r['source']=='mlp')} | TF2 clips: {sum(1 for r in records if r['source']=='tf2')} (Announcer: {spk_counts[43]})")
    print(f"  Dataset-labeled emotions: {ds_labeled} | Classifier-predicted emotions: {len(records) - ds_labeled}")
    print("  Dataset-mapped emotion counts:", mood_mapped_counts.most_common())
    print("  Top unmapped MLP moods (-> classifier):", mood_fallback_counts.most_common(12))
    print("  Skipped:", dict(skipped))


if __name__ == "__main__":
    main()
