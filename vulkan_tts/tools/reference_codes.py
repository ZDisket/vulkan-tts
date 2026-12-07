#!/usr/bin/env python3
"""Capture the bundled PyTorch generator's codec tokens for a parity check."""

import argparse
import sys
import types
from pathlib import Path

import torch
from transformers import AutoModel

WORKSPACE = Path(__file__).resolve().parents[2]
MODEL = WORKSPACE / "model"
sys.path[:0] = [str(MODEL), str(MODEL / "moss_tts_torchopt_runner_bundle")]
# The processor imports torchaudio for reference-waveform input. This check processes text only.
sys.modules.setdefault("torchaudio", types.ModuleType("torchaudio"))
from portable_tts_runtime import build_processor_without_audio_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True)
    parser.add_argument("--speaker", type=int, default=31)
    parser.add_argument("--emotion", type=int, default=0)
    parser.add_argument("--energy", type=float, default=0.5)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--codebooks", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    checkpoint = MODEL / "moss_tts_local_clipper_checkpoint"
    processor = build_processor_without_audio_model(checkpoint)
    model = AutoModel.from_pretrained(
        checkpoint, trust_remote_code=True, torch_dtype=torch.float16, attn_implementation="sdpa"
    ).eval().cuda()
    batch = processor([[processor.build_user_message(text=args.text, language="en")]], mode="generation")
    with torch.inference_mode():
        outputs = model.generate(
            input_ids=batch["input_ids"].cuda(),
            attention_mask=batch["attention_mask"].cuda(),
            speaker_ids=torch.tensor([args.speaker], device="cuda"),
            style_features=torch.tensor([[args.emotion, args.energy]], device="cuda"),
            max_new_tokens=args.frames, n_vq_for_inference=args.codebooks, cache_implementation="dynamic",
            text_temperature=0.0, audio_temperature=args.temperature, audio_top_p=args.top_p,
            audio_repetition_penalty=1.0,
        )
    [(offset, codes)] = outputs
    if offset != 0:
        raise RuntimeError(f"Unexpected prompt audio offset {offset}")
    rows = codes.cpu().tolist()
    valid_rows = [row[: args.codebooks + 1] for row in rows if row[0] != 151653 and any(code != 1024 for code in row[1:])]
    args.output.write_text("".join("\t".join(map(str, row)) + "\n" for row in valid_rows), encoding="ascii")
    print(f"Wrote {len(valid_rows)} reference frames to {args.output}")


if __name__ == "__main__":
    main()
