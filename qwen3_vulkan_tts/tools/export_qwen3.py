#!/usr/bin/env python3
"""Export stock Qwen3-TTS-12Hz-0.6B-CustomVoice into standalone Vulkan runtime assets."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import struct
import unicodedata
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from safetensors import safe_open

TENSOR_HEADER = "MOSS_TENSORS_V1"
TOKENIZER_HEADER = b"MOSSBPE1"


def _align(file, multiple: int) -> int:
    padding = -file.tell() % multiple
    if padding:
        file.write(bytes(padding))
    return file.tell()


def _write_array(file, tensor: torch.Tensor, numpy_dtype: str) -> None:
    raw = tensor.numpy().astype(numpy_dtype, copy=False)
    file.write(memoryview(raw).cast("B"))


def _write_quantized(file, tensor: torch.Tensor):
    scale_parts = []
    for chunk in tensor.split(2048):
        values = chunk.to(torch.float32)
        scales = values.abs().amax(dim=1) / 127.0
        scales = torch.where(scales == 0.0, 1.0, scales)
        quantized = torch.round(values / scales[:, None]).clamp_(-127, 127).to(torch.int8)
        _write_array(file, quantized, "i1")
        scale_parts.append(scales)
    return scale_parts


def write_tensors(
    base: Path,
    tensors: Iterable[tuple[str, torch.Tensor, str]],
) -> None:
    """Write MOSS_TENSORS_V1 (.bin + .tsv) with explicit per-tensor target dtype ('f16', 'f32', 'i8')."""
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    data_path = Path(f"{base}.bin")
    index_path = Path(f"{base}.tsv")
    data_temp = data_path.with_name(f"{data_path.name}.tmp-{os.getpid()}")
    index_temp = index_path.with_name(f"{index_path.name}.tmp-{os.getpid()}")
    seen = set()
    try:
        with data_temp.open("wb") as data, index_temp.open("w", encoding="utf-8", newline="\n") as index:
            index.write(TENSOR_HEADER + "\n")
            for name, tensor, stored_dtype in tensors:
                if name in seen:
                    raise ValueError(f"Duplicate tensor {name}")
                seen.add(name)
                tensor = tensor.detach().cpu().contiguous()
                shape = tuple(tensor.shape)
                offset = _align(data, 64)
                scale_offset = "-"
                if stored_dtype == "i8":
                    assert len(shape) == 2
                    size = tensor.numel()
                    scale_parts = _write_quantized(data, tensor)
                    scale_offset = str(_align(data, 64))
                    for scales in scale_parts:
                        _write_array(data, scales, "<f4")
                elif stored_dtype == "f16":
                    size = tensor.numel() * 2
                    for chunk in tensor.flatten().split(2**22):
                        _write_array(data, chunk.to(torch.float16), "<f2")
                elif stored_dtype == "f32":
                    size = tensor.numel() * 4
                    for chunk in tensor.flatten().split(2**22):
                        _write_array(data, chunk.to(torch.float32), "<f4")
                else:
                    raise ValueError(f"Unsupported dtype {stored_dtype}")
                row = (name, stored_dtype, offset, size, scale_offset, *shape)
                index.write("\t".join(map(str, row)) + "\n")
        data_temp.replace(data_path)
        index_temp.replace(index_path)
    finally:
        data_temp.unlink(missing_ok=True)
        index_temp.unlink(missing_ok=True)
    mb = data_path.stat().st_size / (1024 * 1024)
    print(f"Exported {len(seen)} tensors to {data_path} ({mb:.1f} MiB)", flush=True)


def _byte_symbols():
    preserved = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = 256
    for byte in range(256):
        if byte in preserved:
            yield chr(byte)
        else:
            yield chr(extra)
            extra += 1


def _unicode_tables():
    from tokenizers import Regex, normalizers
    from tokenizers.pre_tokenizers import Split

    classes = [
        (kind, Split(Regex(pattern), "removed", invert=True))
        for kind, pattern in enumerate((r"\p{L}+", r"\p{N}+", r"\s+"), start=1)
    ]
    ranges = []
    for base, limit in ((0, 0xD800), (0xE000, 0x110000)):
        scalars = "".join(map(chr, range(base, limit)))
        for kind, splitter in classes:
            ranges.extend(
                (base + start, base + end - 1, kind)
                for _, (start, end) in splitter.pre_tokenize_str(scalars)
            )
    ranges.sort()

    nfd = normalizers.NFD().normalize_str
    nfc = normalizers.NFC().normalize_str
    lowest_combining_class = "\u0334"
    highest_combining_class = "\u0345"
    combining = []
    decompositions = []
    compositions = []
    for codepoint in range(0x110000):
        char = chr(codepoint)
        combining_class = unicodedata.combining(char)
        if combining_class and (
            nfd(char + lowest_combining_class) == lowest_combining_class + char
            or nfd(highest_combining_class + char) == char + highest_combining_class
        ):
            combining.append((codepoint, combining_class))
        decomp = unicodedata.decomposition(char)
        if decomp and not decomp.startswith("<") and nfd(char) != char:
            parts = tuple(int(part, 16) for part in decomp.split())
            decompositions.append((codepoint, *parts))
            if len(parts) == 2 and nfc("".join(map(chr, parts))) == char:
                compositions.append((*parts, codepoint))
    return ranges, combining, decompositions, compositions


def _write_u32(file, *values):
    file.write(struct.pack(f"<{len(values)}I", *values))


def _write_string(file, value: str):
    data = value.encode("utf-8")
    _write_u32(file, len(data))
    file.write(data)


def export_tokenizer(hf_dir: Path, output_dir: Path) -> None:
    vocab = json.loads((hf_dir / "vocab.json").read_text(encoding="utf-8"))
    merges_lines = (hf_dir / "merges.txt").read_text(encoding="utf-8").splitlines()
    merges = []
    for line in merges_lines:
        if not line or line.startswith("#"):
            continue
        a, b = line.split(" ")
        merges.append((vocab[a], vocab[b], vocab[a + b]))

    tok_cfg = json.loads((hf_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    added_decoder = tok_cfg.get("added_tokens_decoder", {})
    added = []
    for id_str, info in sorted(added_decoder.items(), key=lambda x: int(x[0])):
        added.append((int(id_str), info["content"]))

    csv_candidates = sorted(hf_dir.glob("speaker_id_map*.csv"))
    if csv_candidates:
        speakers = []
        with csv_candidates[0].open("r", encoding="utf-8", newline="") as cf:
            reader = csv.DictReader(cf)
            for row in reader:
                sid = int(row["speaker_id"])
                name = (row.get("display_name") or row.get("name") or str(sid)).strip()
                speakers.append((sid, name))
        speakers.sort(key=lambda x: x[0])
    else:
        cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
        spk_map = cfg["talker_config"].get("spk_id") or {}
        speakers = sorted(((int(sid), name) for name, sid in spk_map.items()), key=lambda x: x[1])

    byte_ids = [vocab[symbol] for symbol in _byte_symbols()]
    ranges, combining, decompositions, compositions = _unicode_tables()

    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "tokenizer.bin"
    temporary = output.with_name(f"{output.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("wb") as file:
            file.write(TOKENIZER_HEADER)
            _write_u32(file, *byte_ids)
            for entries in (merges, ranges, combining, decompositions, compositions):
                _write_u32(file, len(entries))
                for entry in entries:
                    if entries is decompositions:
                        _write_u32(file, entry[0], len(entry) - 1, *entry[1:])
                    else:
                        _write_u32(file, *entry)
            _write_u32(file, len(added))
            for tid, content in added:
                _write_u32(file, tid)
                _write_string(file, content)
            _write_u32(file, len(speakers))
            for spk_id, name in speakers:
                _write_u32(file, spk_id)
                _write_string(file, name)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Exported tokenizer ({len(merges)} merges, {len(added)} added, {len(speakers)} speakers) to {output}", flush=True)


def iter_talker_tensors(hf_dir: Path, quantize: bool):
    path = hf_dir / "model.safetensors"
    with safe_open(str(path), framework="pt") as f:
        max_abs = 0.0
        skipped = 0
        for name in sorted(f.keys()):
            # Skip training-only auxiliary style classification/regression heads
            if name.startswith("style_label_emotion_head.") or name.startswith("style_label_energy_head."):
                skipped += 1
                continue
            t = f.get_tensor(name)
            t_f32 = t.to(torch.float32)
            m = float(t_f32.abs().max())
            if m > max_abs:
                max_abs = m
            # Keep tiny conditioning tables & EmotionConditioner MLPs in full F32 for exact host evaluation
            if name == "speaker_embed.weight" or name.startswith("emotion_conditioner."):
                yield name, t_f32, "f32"
            elif t.ndim == 2 and name.endswith(".weight"):
                # Mixed-B INT8: quantize only the large 28-layer Talker transformer weights;
                # keep the 5-layer Code Predictor, embeddings, LM heads, AdaLN, and text proj in FP16.
                if quantize and name.startswith("talker.model.layers."):
                    yield name, t_f32, "i8"
                else:
                    yield name, t_f32, "f16"
            else:
                yield name, t_f32, "f32"
        print(f"  talker max |weight| = {max_abs:.4f} (skipped {skipped} aux tensors)", flush=True)


def iter_decoder_tensors(speech_tokenizer_dir: Path):
    path = speech_tokenizer_dir / "model.safetensors"
    with safe_open(str(path), framework="pt") as f:
        keys = set(f.keys())

        # 1. Precomputed RVQ codebook tables: [2048, 512] F32 (host-only lookup)
        proj_first = f.get_tensor("decoder.quantizer.rvq_first.output_proj.weight").float()[:, :, 0]  # [512, 256]
        proj_rest = f.get_tensor("decoder.quantizer.rvq_rest.output_proj.weight").float()[:, :, 0]   # [512, 256]

        cu0 = f.get_tensor("decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage").float().clamp(min=1e-5)
        es0 = f.get_tensor("decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum").float()
        emb0 = (es0 / cu0[:, None]) @ proj_first.T  # [2048, 512]
        yield "decoder.rvq.table.0", emb0, "f32"

        for q in range(15):
            cu = f.get_tensor(f"decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.cluster_usage").float().clamp(min=1e-5)
            es = f.get_tensor(f"decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.embedding_sum").float()
            emb = (es / cu[:, None]) @ proj_rest.T  # [2048, 512]
            yield f"decoder.rvq.table.{q + 1}", emb, "f32"

        # 2. Pre-conv: [1024, 512, 3] -> [1024, 3, 512]
        w = f.get_tensor("decoder.pre_conv.conv.weight").float().permute(0, 2, 1).contiguous()
        b = f.get_tensor("decoder.pre_conv.conv.bias").float()
        yield "decoder.pre_conv.weight", w, "f32"
        yield "decoder.pre_conv.bias", b, "f32"

        # 3. Pre-transformer (8 layers, hidden=512, intermediate=1024)
        yield "decoder.pre_transformer.input_proj.weight", f.get_tensor("decoder.pre_transformer.input_proj.weight").float(), "f32"
        yield "decoder.pre_transformer.input_proj.bias", f.get_tensor("decoder.pre_transformer.input_proj.bias").float(), "f32"
        yield "decoder.pre_transformer.norm.weight", f.get_tensor("decoder.pre_transformer.norm.weight").float(), "f32"
        yield "decoder.pre_transformer.output_proj.weight", f.get_tensor("decoder.pre_transformer.output_proj.weight").float(), "f32"
        yield "decoder.pre_transformer.output_proj.bias", f.get_tensor("decoder.pre_transformer.output_proj.bias").float(), "f32"
        for i in range(8):
            pfx = f"decoder.pre_transformer.layers.{i}"
            for sub in (
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ):
                yield f"{pfx}.{sub}", f.get_tensor(f"{pfx}.{sub}").float(), "f16"
            for sub in (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn_layer_scale.scale",
                "mlp_layer_scale.scale",
            ):
                yield f"{pfx}.{sub}", f.get_tensor(f"{pfx}.{sub}").float(), "f32"

        # 4. Upsample stages (2x each, ConvTranspose1d k=2,s=2 + ConvNeXt block)
        for i in range(2):
            # ConvTranspose1d: [in_c, out_c, k=2] -> [out_c, k=2, in_c]
            tw = f.get_tensor(f"decoder.upsample.{i}.0.conv.weight").float().permute(1, 2, 0).contiguous()
            tb = f.get_tensor(f"decoder.upsample.{i}.0.conv.bias").float()
            yield f"decoder.upsample.{i}.trans.weight", tw, "f32"
            yield f"decoder.upsample.{i}.trans.bias", tb, "f32"
            # ConvNeXt depthwise [1024, 1, 7] -> [1024, 7]
            dw = f.get_tensor(f"decoder.upsample.{i}.1.dwconv.conv.weight").float()[:, 0, :].contiguous()
            db = f.get_tensor(f"decoder.upsample.{i}.1.dwconv.conv.bias").float()
            yield f"decoder.upsample.{i}.cn.dw.weight", dw, "f32"
            yield f"decoder.upsample.{i}.cn.dw.bias", db, "f32"
            yield f"decoder.upsample.{i}.cn.norm.weight", f.get_tensor(f"decoder.upsample.{i}.1.norm.weight").float(), "f32"
            yield f"decoder.upsample.{i}.cn.norm.bias", f.get_tensor(f"decoder.upsample.{i}.1.norm.bias").float(), "f32"
            yield f"decoder.upsample.{i}.cn.pw1.weight", f.get_tensor(f"decoder.upsample.{i}.1.pwconv1.weight").float(), "f32"
            yield f"decoder.upsample.{i}.cn.pw1.bias", f.get_tensor(f"decoder.upsample.{i}.1.pwconv1.bias").float(), "f32"
            yield f"decoder.upsample.{i}.cn.pw2.weight", f.get_tensor(f"decoder.upsample.{i}.1.pwconv2.weight").float(), "f32"
            yield f"decoder.upsample.{i}.cn.pw2.bias", f.get_tensor(f"decoder.upsample.{i}.1.pwconv2.bias").float(), "f32"
            yield f"decoder.upsample.{i}.cn.gamma", f.get_tensor(f"decoder.upsample.{i}.1.gamma").float(), "f32"

        # 5. BigVGAN Decoder blocks
        def emit_snake(src_pfx: str, dst_pfx: str):
            a = torch.exp(f.get_tensor(f"{src_pfx}.alpha").float())
            b_inv = 1.0 / (torch.exp(f.get_tensor(f"{src_pfx}.beta").float()) + 1e-9)
            yield f"{dst_pfx}.alpha_exp", a, "f32"
            yield f"{dst_pfx}.inv_beta", b_inv, "f32"

        # decoder.0: Causal Conv1d [1536, 1024, 7] -> [1536, 7, 1024]
        yield "decoder.conv_in.weight", f.get_tensor("decoder.decoder.0.conv.weight").float().permute(0, 2, 1).contiguous(), "f32"
        yield "decoder.conv_in.bias", f.get_tensor("decoder.decoder.0.conv.bias").float(), "f32"

        # decoder.1..4: Upsample blocks (rates 8, 5, 4, 3)
        for bi in range(4):
            src = f"decoder.decoder.{bi + 1}.block"
            dst = f"decoder.stage.{bi}"
            yield from emit_snake(f"{src}.0", f"{dst}.snake")
            # ConvTranspose1d [in_c, out_c, 2*s] -> [out_c, 2*s, in_c]
            tw = f.get_tensor(f"{src}.1.conv.weight").float().permute(1, 2, 0).contiguous()
            tb = f.get_tensor(f"{src}.1.conv.bias").float()
            yield f"{dst}.up.weight", tw, "f32"
            yield f"{dst}.up.bias", tb, "f32"
            for ri in range(3):
                rsrc = f"{src}.{ri + 2}"
                rdst = f"{dst}.res.{ri}"
                yield from emit_snake(f"{rsrc}.act1", f"{rdst}.act1")
                yield f"{rdst}.conv1.weight", f.get_tensor(f"{rsrc}.conv1.conv.weight").float().permute(0, 2, 1).contiguous(), "f32"
                yield f"{rdst}.conv1.bias", f.get_tensor(f"{rsrc}.conv1.conv.bias").float(), "f32"
                yield from emit_snake(f"{rsrc}.act2", f"{rdst}.act2")
                # conv2 is k=1: [c, c, 1] -> [c, c]
                yield f"{rdst}.conv2.weight", f.get_tensor(f"{rsrc}.conv2.conv.weight").float()[:, :, 0].contiguous(), "f32"
                yield f"{rdst}.conv2.bias", f.get_tensor(f"{rsrc}.conv2.conv.bias").float(), "f32"

        # decoder.5: final SnakeBeta(96)
        yield from emit_snake("decoder.decoder.5", "decoder.snake_out")
        # decoder.6: final Causal Conv1d [1, 96, 7] -> [1, 7, 96]
        yield "decoder.conv_out.weight", f.get_tensor("decoder.decoder.6.conv.weight").float().permute(0, 2, 1).contiguous(), "f32"
        yield "decoder.conv_out.bias", f.get_tensor("decoder.decoder.6.conv.bias").float(), "f32"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-dir", type=Path, default=Path("/workspace/ttsmodel/qwen3_tts_hf"))
    parser.add_argument("--speech-tokenizer-dir", type=Path, default=None,
                        help="Optional path to speech_tokenizer directory (defaults to --hf-dir/speech_tokenizer)")
    parser.add_argument("--out-dir", type=Path, default=Path("/workspace/ttsmodel/qwen3_vulkan_tts/assets"))
    parser.add_argument("--skip-decoder", action="store_true")
    parser.add_argument("--skip-int8", action="store_true")
    args = parser.parse_args()

    export_tokenizer(args.hf_dir, args.out_dir)
    write_tensors(args.out_dir / "qwen3-f16", iter_talker_tensors(args.hf_dir, quantize=False))
    if not args.skip_int8:
        write_tensors(args.out_dir / "qwen3-int8", iter_talker_tensors(args.hf_dir, quantize=True))
    if not args.skip_decoder:
        st_dir = args.speech_tokenizer_dir or (args.hf_dir / "speech_tokenizer")
        write_tensors(args.out_dir / "decoder", iter_decoder_tensors(st_dir))

    # Copy conditioning metadata if present (e.g. finetuned checkpoints)
    for fname in ("conditioning_config.json",):
        src = args.hf_dir / fname
        if src.exists():
            shutil.copy2(src, args.out_dir / fname)
    for csv_path in sorted(args.hf_dir.glob("speaker_id_map*.csv")):
        shutil.copy2(csv_path, args.out_dir / csv_path.name)


if __name__ == "__main__":
    main()
