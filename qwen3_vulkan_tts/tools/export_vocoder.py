#!/usr/bin/env python3
"""Export a trained iSTFTNet3 PyTorch checkpoint (G_*.pth) into Vulkan runtime assets (vocoder.bin + vocoder.tsv)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from export_qwen3 import write_tensors


def export_istftnet3_vocoder(checkpoint_path: Path, config_path: Path, out_dir: Path) -> None:
    istftnet2_dir = Path(__file__).resolve().parents[2] / "istftnet2"
    if str(istftnet2_dir) not in sys.path:
        sys.path.insert(0, str(istftnet2_dir))
    import utils as istft_utils
    from train import build_generator

    with config_path.open("r", encoding="utf-8") as f:
        hps = istft_utils.HParams(**json.load(f))

    net_g = build_generator(hps).eval()
    ckpt = torch.load(str(checkpoint_path), map_location="cpu")
    state = ckpt.get("model", ckpt)
    net_g.load_state_dict(state)

    normalized = net_g.state_dict()

    def iter_tensors():
        # Root buffers (istft_window)
        for key, value in net_g.named_buffers(recurse=False):
            yield "vocoder." + key, value.detach().float().contiguous(), "f32"

        for name, module in net_g.named_modules():
            if not name:
                continue
            prefix = "vocoder." + name + "."
            kind = type(module).__name__
            convolution = kind in ("Conv1d", "Conv2d", "ConvTranspose1d", "ConvTranspose2d")
            for key, value in module.named_parameters(recurse=False):
                if key == "weight_g":
                    continue
                if (name + "." + key).endswith(".weight_v"):
                    value = torch._weight_norm(value, normalized[name + ".weight_g"], 0)
                    key = "weight"
                if key == "weight" and convolution:
                    if kind.startswith("ConvTranspose"):
                        value = value.transpose(0, 1)
                    if value.ndim == 3:
                        value = value.unsqueeze(-1)
                    value = value.permute(0, 2, 3, 1)
                yield prefix + key, value.detach().float().contiguous(), "f32"
            for key, value in module.named_buffers(recurse=False):
                yield prefix + key, value.detach().float().contiguous(), "f32"

    out_dir.mkdir(parents=True, exist_ok=True)
    write_tensors(out_dir / "vocoder", iter_tensors())
    print(f"Exported iSTFTNet3 vocoder from {checkpoint_path} -> {out_dir / 'vocoder.bin'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/workspace/ttsmodel/logs/istftnet2_qwen3_upsample50hz_r1/G_237500.pth"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("/workspace/ttsmodel/istftnet2/configs/istftnet2_48k_qwen3_upsample50hz_r1.json"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/workspace/ttsmodel/qwen3_vulkan_tts/assets_pny_ep3"),
    )
    args = parser.parse_args()
    with torch.inference_mode():
        export_istftnet3_vocoder(args.checkpoint, args.config, args.out_dir)


if __name__ == "__main__":
    main()
