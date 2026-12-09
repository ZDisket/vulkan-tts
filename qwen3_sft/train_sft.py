#!/usr/bin/env python3
"""10-epoch BF16 SFT trainer for MOSS-conditioned Qwen3-TTS-12Hz-0.6B-Base with W&B logging."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import wandb
from safetensors.torch import save_file
from transformers import AutoTokenizer

from modeling_qwen3_conditioned import ConditionedQwen3TTS

ROOT = Path("/workspace/ttsmodel")
DATA_DIR = ROOT / "qwen3_sft/data"
BASE_MODEL_DIR = ROOT / "qwen3_tts_base_hf"
OUT_ROOT = ROOT / "qwen3_sft/runs"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_length_bucketed_batches(rows: list[dict], batch_size: int, rng: random.Random, shuffle: bool = True, max_batch_tokens: int = 1600):
    """Group clips of similar total length with a token cap so rare 40s clips never OOM."""
    n = len(rows)
    idxs = list(range(n))
    if shuffle:
        idxs.sort(key=lambda i: (len(rows[i]["text_token_ids"]) + rows[i]["num_frames"]) + rng.uniform(-8.0, 8.0))
    else:
        idxs.sort(key=lambda i: len(rows[i]["text_token_ids"]) + rows[i]["num_frames"])
    batches = []
    cur = []
    cur_max = 0
    for idx in idxs:
        seq_len = 11 + len(rows[idx]["text_token_ids"]) + rows[idx]["num_frames"]
        new_max = max(cur_max, seq_len)
        if cur and (len(cur) >= batch_size or (len(cur) + 1) * new_max > max_batch_tokens):
            batches.append(cur)
            cur = [idx]
            cur_max = seq_len
        else:
            cur.append(idx)
            cur_max = new_max
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def save_checkpoint(model: ConditionedQwen3TTS, save_dir: Path, meta: dict, base_model_dir: Path):
    save_dir.mkdir(parents=True, exist_ok=True)
    # Save inference + conditioning weights (and aux heads for resume) in safetensors
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(save_dir / "model.safetensors"))
    (save_dir / "conditioning_config.json").write_text(json.dumps(meta, indent=2))
    # Copy tokenizer & config files once so checkpoint dir is self-contained
    for fname in ("config.json", "generation_config.json", "merges.txt", "vocab.json", "tokenizer_config.json", "preprocessor_config.json"):
        src = base_model_dir / fname
        dst = save_dir / fname
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)
    spk_csv = DATA_DIR / "speaker_id_map_44.csv"
    if spk_csv.is_file() and not (save_dir / "speaker_id_map_44.csv").exists():
        shutil.copy2(spk_csv, save_dir / "speaker_id_map_44.csv")


@torch.no_grad()
def run_validation(model: ConditionedQwen3TTS, val_rows: list[dict], flat_codes: np.ndarray, batch_size: int, aux_weight: float, max_batch_tokens: int = 1600):
    model.eval()
    rng = random.Random(0)
    batches = make_length_bucketed_batches(val_rows, batch_size, rng, shuffle=False, max_batch_tokens=max_batch_tokens)
    totals = {k: 0.0 for k in ("loss", "talker_loss", "subtalker_loss", "aux_loss", "aux_emotion_loss", "aux_energy_loss", "aux_prompt_acc", "aux_audio_acc")}
    count = 0
    for b_idxs in batches:
        bsz = len(b_idxs)
        spk = torch.tensor([val_rows[i]["speaker_id"] for i in b_idxs], device="cuda", dtype=torch.long)
        sty = torch.tensor([[val_rows[i]["emotion_id"], val_rows[i]["energy"]] for i in b_idxs], device="cuda", dtype=torch.float32)
        txts = [val_rows[i]["text_token_ids"] for i in b_idxs]
        codes = [
            torch.from_numpy(flat_codes[val_rows[i]["code_offset"] : val_rows[i]["code_offset"] + val_rows[i]["num_frames"]].astype(np.int64)).to("cuda", non_blocking=True)
            for i in b_idxs
        ]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_sft(spk, sty, txts, codes, aux_weight=aux_weight)
        for k in totals:
            totals[k] += float(out[k].item()) * bsz
        count += bsz
    model.train()
    return {k: v / max(count, 1) for k, v in totals.items()}


def generate_eval_samples(
    model: ConditionedQwen3TTS,
    text_tok,
    speech_tok,
    out_dir: Path,
    epoch: int,
    step: int,
    use_wandb: bool,
):
    model.eval()
    sample_specs = [
        ("twilight_happy", 31, 1, 0.82, "Every single book in the library is finally back in alphabetical order!"),
        ("soldier_shouting", 41, 10, 0.92, "Move it, maggots! That control point is not going to capture itself!"),
        ("announcer_neutral", 43, 0, 0.65, "Alert! Mission begins in ten seconds. Do not disappoint me."),
        ("fluttershy_whispering", 11, 8, 0.35, "Um, excuse me, could we maybe speak a little more quietly?"),
    ]
    sample_dir = out_dir / "eval_samples" / f"epoch_{epoch:02d}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    wb_audio = {}
    for tag, spk_id, emo_id, energy, text in sample_specs:
        t_ids = text_tok.encode(text, add_special_tokens=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            codes = model.generate_codes(
                t_ids, spk_id, emo_id, energy,
                max_new_tokens=200, temperature=0.9, top_p=1.0, top_k=50,
                subtalker_temperature=0.9, subtalker_top_p=1.0, subtalker_top_k=50,
            )
        if codes.shape[0] > 0:
            wavs, sr = speech_tok.decode([{"audio_codes": codes.to("cuda")}])
            wav_path = sample_dir / f"{tag}.wav"
            sf.write(str(wav_path), wavs[0], sr)
            if use_wandb:
                wb_audio[f"samples/{tag}"] = wandb.Audio(str(wav_path), sample_rate=sr, caption=f"ep{epoch} | {text}")
    if use_wandb and wb_audio:
        wandb.log(wb_audio, step=step)
    model.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model-dir", type=Path, default=BASE_MODEL_DIR)
    ap.add_argument("--base-model-name", default="Qwen/Qwen3-TTS-12Hz-0.6B-Base")
    ap.add_argument("--run-name", default="qwen3-0p6b-base-pny-44spk-11emo-10ep")
    ap.add_argument("--wandb-project", default="Qwen3-TTS-PNY")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-batch-tokens", type=int, default=1600)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--base-lr", type=float, default=2e-5)
    ap.add_argument("--fresh-lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--attention-dropout", type=float, default=0.1)
    ap.add_argument("--style-emotion-dropout", type=float, default=0.1)
    ap.add_argument("--aux-weight", type=float, default=2.0)
    ap.add_argument("--aux-warmup-steps", type=int, default=1000)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--log-steps", type=int, default=25)
    ap.add_argument("--max-steps", type=int, default=0, help="Optional cap for smoke testing")
    ap.add_argument("--skip-eval-audio", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_seed(args.seed)

    summary = json.loads((DATA_DIR / "dataset_summary.json").read_text())
    all_rows = [json.loads(l) for l in open(DATA_DIR / "manifest_prepared.jsonl")]
    train_rows = [r for r in all_rows if r["split"] == "train"]
    val_rows = [r for r in all_rows if r["split"] == "val"]
    flat_codes = np.load(DATA_DIR / "audio_codes_flat.npy", mmap_mode="r")

    out_dir = OUT_ROOT / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Train clips: {len(train_rows)} | Val clips: {len(val_rows)} | Output: {out_dir}", flush=True)

    model = ConditionedQwen3TTS(
        base_model_dir=args.base_model_dir,
        num_speakers=summary["num_speakers"],
        num_emotions=summary["num_emotions"],
        emotion_class_weights=summary["emotion_class_weights"],
        energy_mean=summary["energy_mean"],
        energy_std=summary["energy_std"],
        dropout=args.dropout,
        attention_dropout=args.attention_dropout,
        style_emotion_dropout_prob=args.style_emotion_dropout,
    ).to("cuda")
    model.grad_checkpointing = bool(args.grad_checkpointing)

    param_groups = model.parameter_groups(args.base_lr, args.fresh_lr, args.weight_decay)
    base_params = sum(p.numel() for g in param_groups if g["name"].startswith("base") for p in g["params"])
    fresh_params = sum(p.numel() for g in param_groups if g["name"].startswith("fresh") for p in g["params"])
    print(f"Trainable params: base={base_params/1e6:.2f}M (lr={args.base_lr}) | fresh={fresh_params/1e6:.2f}M (lr={args.fresh_lr})", flush=True)

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8, fused=True)

    sample_batches = make_length_bucketed_batches(train_rows, args.batch_size, random.Random(args.seed), shuffle=False, max_batch_tokens=args.max_batch_tokens)
    micro_per_epoch = len(sample_batches)
    steps_per_epoch = math.ceil(micro_per_epoch / args.grad_accum)
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs

    def lr_scale(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps))
        prog = min(max(prog, 0.0), 1.0)
        return args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=[lr_scale] * len(param_groups))

    # Load text tokenizer & 12Hz decoder for epoch audio sample previews
    text_tok = AutoTokenizer.from_pretrained(str(args.base_model_dir))
    speech_tok = None
    if not args.skip_eval_audio:
        from qwen_tts import Qwen3TTSTokenizer
        speech_tok = Qwen3TTSTokenizer.from_pretrained(
            str(args.base_model_dir / "speech_tokenizer"),
            device_map="cuda:0",
            dtype=torch.bfloat16,
        )
        speech_tok.model.eval()

    meta = {
        "base_model": args.base_model_name,
        "num_speakers": summary["num_speakers"],
        "num_emotions": summary["num_emotions"],
        "emotion_names": summary["emotion_names"],
        "energy_mean": summary["energy_mean"],
        "energy_std": summary["energy_std"],
        "emotion_class_weights": summary["emotion_class_weights"],
        "dropout": args.dropout,
        "attention_dropout": args.attention_dropout,
        "style_emotion_dropout": args.style_emotion_dropout,
        "base_lr": args.base_lr,
        "fresh_lr": args.fresh_lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "max_batch_tokens": args.max_batch_tokens,
        "grad_checkpointing": bool(args.grad_checkpointing),
        "non_streaming_mode": True,
        "speaker_adaln_alternating": True,
    }
    (out_dir / "train_config.json").write_text(json.dumps(meta, indent=2))

    use_wandb = not args.no_wandb
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            config={**meta, "train_clips": len(train_rows), "val_clips": len(val_rows), "total_steps": total_steps},
        )
        print(f"W&B run URL: {wandb.run.url}", flush=True)

    global_step = 0
    best_val_tts = float("inf")
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        rng = random.Random(args.seed + epoch * 1009)
        batches = make_length_bucketed_batches(train_rows, args.batch_size, rng, shuffle=True, max_batch_tokens=args.max_batch_tokens)

        optimizer.zero_grad(set_to_none=True)
        win = {k: 0.0 for k in ("loss", "talker_loss", "subtalker_loss", "aux_loss", "aux_emotion_loss", "aux_energy_loss", "aux_prompt_acc", "aux_audio_acc")}
        win_steps = 0
        t_win = time.time()

        for bi, b_idxs in enumerate(batches):
            aux_w = args.aux_weight * min(1.0, float(global_step + 1) / float(max(1, args.aux_warmup_steps)))

            spk = torch.tensor([train_rows[i]["speaker_id"] for i in b_idxs], device="cuda", dtype=torch.long)
            sty = torch.tensor([[train_rows[i]["emotion_id"], train_rows[i]["energy"]] for i in b_idxs], device="cuda", dtype=torch.float32)
            txts = [train_rows[i]["text_token_ids"] for i in b_idxs]
            codes = [
                torch.from_numpy(flat_codes[train_rows[i]["code_offset"] : train_rows[i]["code_offset"] + train_rows[i]["num_frames"]].astype(np.int64)).to("cuda", non_blocking=True)
                for i in b_idxs
            ]

            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_sft(spk, sty, txts, codes, aux_weight=aux_w)
                loss = out["loss"] / args.grad_accum

            loss.backward()

            for k in win:
                win[k] += float(out[k].item())
            win_steps += 1

            is_step = ((bi + 1) % args.grad_accum == 0) or (bi + 1 == len(batches))
            if is_step:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % args.log_steps == 0 or global_step == 1 or (args.max_steps and global_step >= args.max_steps):
                    dt = max(time.time() - t_win, 1e-6)
                    avg = {k: v / max(win_steps, 1) for k, v in win.items()}
                    base_lr_cur = optimizer.param_groups[0]["lr"]
                    fresh_lr_cur = next(g["lr"] for g in optimizer.param_groups if g["name"].startswith("fresh"))
                    ips = (win_steps * args.batch_size) / dt
                    print(
                        f"ep {epoch}/{args.epochs} step {global_step}/{total_steps} | "
                        f"loss={avg['loss']:.3f} talk={avg['talker_loss']:.3f} cp={avg['subtalker_loss']:.3f} "
                        f"aux={avg['aux_loss']:.3f} (emo={avg['aux_emotion_loss']:.3f} en={avg['aux_energy_loss']:.3f} "
                        f"acc_a={avg['aux_audio_acc']:.2f}) | gn={grad_norm:.2f} lr={base_lr_cur:.2e}/{fresh_lr_cur:.2e} | {ips:.1f} clips/s",
                        flush=True,
                    )
                    if use_wandb:
                        wandb.log({
                            "train/loss": avg["loss"],
                            "train/talker_loss": avg["talker_loss"],
                            "train/subtalker_loss": avg["subtalker_loss"],
                            "train/aux_loss": avg["aux_loss"],
                            "train/aux_emotion_loss": avg["aux_emotion_loss"],
                            "train/aux_energy_loss": avg["aux_energy_loss"],
                            "train/aux_prompt_acc": avg["aux_prompt_acc"],
                            "train/aux_audio_acc": avg["aux_audio_acc"],
                            "train/aux_weight": aux_w,
                            "train/grad_norm": grad_norm,
                            "train/lr_base": base_lr_cur,
                            "train/lr_fresh": fresh_lr_cur,
                            "train/clips_per_sec": ips,
                            "train/epoch": epoch - 1 + (bi + 1) / len(batches),
                        }, step=global_step)
                    win = {k: 0.0 for k in win}
                    win_steps = 0
                    t_win = time.time()

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break

        # End-of-epoch validation
        val = run_validation(model, val_rows, flat_codes, args.batch_size, aux_weight=args.aux_weight, max_batch_tokens=args.max_batch_tokens)
        val_tts = val["talker_loss"] + val["subtalker_loss"]
        elapsed_min = (time.time() - t_start) / 60.0
        print(
            f"=== EPOCH {epoch}/{args.epochs} VAL ({elapsed_min:.1f} min) === "
            f"val_tts={val_tts:.4f} (talk={val['talker_loss']:.4f} cp={val['subtalker_loss']:.4f}) "
            f"aux={val['aux_loss']:.4f} (emo_acc_p={val['aux_prompt_acc']:.3f} emo_acc_a={val['aux_audio_acc']:.3f})",
            flush=True,
        )
        if use_wandb:
            wandb.log({
                "val/loss": val["loss"],
                "val/tts_loss": val_tts,
                "val/talker_loss": val["talker_loss"],
                "val/subtalker_loss": val["subtalker_loss"],
                "val/aux_loss": val["aux_loss"],
                "val/aux_emotion_loss": val["aux_emotion_loss"],
                "val/aux_energy_loss": val["aux_energy_loss"],
                "val/aux_prompt_acc": val["aux_prompt_acc"],
                "val/aux_audio_acc": val["aux_audio_acc"],
                "val/epoch": epoch,
            }, step=global_step)

        if args.max_steps == 0:
            # Save latest checkpoint (overwrite checkpoint-latest) and best checkpoint
            save_checkpoint(model, out_dir / "checkpoint-latest", {**meta, "epoch": epoch, "step": global_step, "val": val}, args.base_model_dir)
            if val_tts < best_val_tts:
                best_val_tts = val_tts
                save_checkpoint(model, out_dir / "checkpoint-best", {**meta, "epoch": epoch, "step": global_step, "val": val}, args.base_model_dir)
                print(f"  -> New best val_tts={best_val_tts:.4f} saved to {out_dir / 'checkpoint-best'}", flush=True)

            # Generate & log eval audio samples every epoch
            if speech_tok is not None:
                generate_eval_samples(model, text_tok, speech_tok, out_dir, epoch, global_step, use_wandb)
        else:
            break

    if use_wandb:
        wandb.finish()
    print(f"Training complete! Total time: {(time.time() - t_start)/60.0:.1f} min | Best val_tts={best_val_tts:.4f}", flush=True)


if __name__ == "__main__":
    main()
