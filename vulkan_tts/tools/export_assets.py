#!/usr/bin/env python3
"""Prepare this MOSS checkpoint for the standalone C++ runtime."""

from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import unicodedata
from pathlib import Path
from typing import Iterable


TENSOR_HEADER = "MOSS_TENSORS_V1"
TOKENIZER_HEADER = b"MOSSBPE1"
BPE_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def shard_tensors(checkpoint: Path) -> Iterable[tuple[str, object]]:
    import torch

    index = json.loads((checkpoint / "pytorch_model.bin.index.json").read_text(encoding="utf-8"))
    names_by_shard = {}
    for name, shard in index["weight_map"].items():
        # Custom generation uses embedding_list and never reads the frozen Qwen table.
        # Style auxiliaries are evaluated by the training forward path only.
        if name == "model.language_model.embed_tokens.weight" or name.startswith(("style_aux_", "style_label_")):
            continue
        names_by_shard.setdefault(shard, []).append(name)
    for shard, names in names_by_shard.items():
        state = torch.load(checkpoint / shard, map_location="cpu", mmap=True, weights_only=True)
        for name in names:
            yield name, state[name]
        del state


def _align(file, multiple):
    padding = -file.tell() % multiple
    file.write(bytes(padding))
    return file.tell()


def _write_array(file, tensor, numpy_dtype):
    raw = tensor.numpy().astype(numpy_dtype, copy=False)
    file.write(memoryview(raw).cast("B"))


def _write_quantized(file, tensor, torch):
    # A chunk bounds temporary FP32 memory for the 155K-row language matrices.
    scale_parts = []
    for chunk in tensor.split(2048):
        values = chunk.to(torch.float32)
        scales = values.abs().amax(dim=1) / 127.0
        scales = torch.where(scales == 0.0, 1.0, scales)
        quantized = torch.round(values / scales[:, None]).clamp_(-127, 127).to(torch.int8)
        _write_array(file, quantized, "i1")
        scale_parts.append(scales)
    return scale_parts


def write_tensors(base: Path, tensors: Iterable[tuple[str, object]], quantize: bool = False,
                  dtype: str | None = "f16") -> None:
    """Write a flat tensor bundle. dtype=None preserves individual FP16/FP32 tensors."""
    import torch

    if dtype not in ("f16", "f32", None):
        raise ValueError(f"Unsupported output dtype {dtype}")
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
            for name, tensor in tensors:
                if not name or any(c in name for c in "\t\r\n") or name in seen:
                    raise ValueError(f"Invalid or duplicate tensor name: {name!r}")
                seen.add(name)
                tensor = tensor.detach().cpu().contiguous()
                shape = tuple(tensor.shape)
                offset = _align(data, 64)
                scale_offset = "-"
                if quantize and len(shape) == 2 and all(shape) and name.endswith(".weight"):
                    stored_dtype = "i8"
                    size = tensor.numel()
                    scale_parts = _write_quantized(data, tensor, torch)
                    scale_offset = str(_align(data, 64))
                    for scales in scale_parts:
                        _write_array(data, scales, "<f4")
                else:
                    stored_dtype = dtype or ("f32" if tensor.dtype == torch.float32 else "f16")
                    target_dtype = torch.float32 if stored_dtype == "f32" else torch.float16
                    size = tensor.numel() * (4 if stored_dtype == "f32" else 2)
                    if size:
                        # Limit live allocations even when the source is a memory-mapped shard.
                        for chunk in tensor.flatten().split(2 ** 22):
                            _write_array(data, chunk.to(target_dtype), "<f4" if stored_dtype == "f32" else "<f2")
                row = (name, stored_dtype, offset, size, scale_offset, *shape)
                index.write("\t".join(map(str, row)) + "\n")
        data_temp.replace(data_path)
        index_temp.replace(index_path)
    finally:
        data_temp.unlink(missing_ok=True)
        index_temp.unlink(missing_ok=True)
    print(f"Exported {len(seen)} tensors to {data_path} and {index_path}", flush=True)


def _byte_symbols():
    # GPT-2/Qwen reversible mapping from raw bytes to Unicode BPE symbols.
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

    # Query Tokenizers at export time because its regex and normalization tables
    # can use different Unicode versions from Python, and from each other.
    classes = [(kind, Split(Regex(pattern), "removed", invert=True))
               for kind, pattern in enumerate((r"\p{L}+", r"\p{N}+", r"\s+"), start=1)]
    ranges = []
    for base, limit in ((0, 0xD800), (0xE000, 0x110000)):
        scalars = "".join(map(chr, range(base, limit)))
        for kind, splitter in classes:
            ranges.extend((base + start, base + end - 1, kind)
                          for _, (start, end) in splitter.pre_tokenize_str(scalars))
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
        # A newer combining mark unknown to NFD acts as a starter. The two
        # endpoints detect a real combining class via canonical mark reordering.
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


def _write_string(file, value):
    data = value.encode("utf-8")
    _write_u32(file, len(data))
    file.write(data)


def export_tokenizer(checkpoint: Path, speakers_path: Path, output_dir: Path) -> None:
    tokenizer = json.loads((checkpoint / "tokenizer.json").read_text(encoding="utf-8"))
    pretokenizers = tokenizer["pre_tokenizer"]["pretokenizers"]
    if tokenizer["normalizer"] != {"type": "NFC"} or len(pretokenizers) != 2:
        raise ValueError("Checkpoint tokenizer needs NFC and the bundled Qwen pretokenizer")
    if pretokenizers[0] != {
        "type": "Split", "pattern": {"Regex": BPE_SPLIT}, "behavior": "Isolated", "invert": False
    } or pretokenizers[1] != {
        "type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False
    }:
        raise ValueError("Checkpoint uses an unsupported pretokenizer")
    if tokenizer["model"]["type"] != "BPE":
        raise ValueError("Checkpoint does not use byte BPE")
    vocab = tokenizer["model"]["vocab"]
    byte_ids = [vocab[symbol] for symbol in _byte_symbols()]
    merges = [(vocab[a], vocab[b], vocab[a + b]) for a, b in tokenizer["model"]["merges"]]
    added = tokenizer["added_tokens"]
    if any(any(token[flag] for flag in ("single_word", "lstrip", "rstrip", "normalized")) for token in added):
        raise ValueError("Checkpoint uses unsupported added-token matching options")
    with speakers_path.open(encoding="utf-8", newline="") as file:
        speakers = [(int(row["speaker_id"]), row["display_name"]) for row in csv.DictReader(file)]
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
            for token in added:
                _write_u32(file, token["id"])
                _write_string(file, token["content"])
            _write_u32(file, len(speakers))
            for speaker_id, name in speakers:
                _write_u32(file, speaker_id)
                _write_string(file, name)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Exported tokenizer with {len(merges)} merges and {len(speakers)} speakers to {output}", flush=True)


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    bundle = project.parent / "model"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=bundle / "moss_tts_local_clipper_checkpoint")
    parser.add_argument("--speakers", type=Path, default=bundle / "moss_tts_torchopt_runner_bundle/speaker_id_map.csv")
    parser.add_argument("--output-dir", type=Path, default=project / "assets")
    parser.add_argument("--precision", choices=("f16", "int8", "both", "tokenizer"), default="both")
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()

    export_tokenizer(args.checkpoint, args.speakers, args.output_dir)
    if args.precision != "tokenizer":
        import torch

        if args.threads < 1:
            parser.error("--threads must be positive")
        torch.set_num_threads(args.threads)
        for precision in ("f16", "int8"):
            if args.precision in (precision, "both"):
                write_tensors(args.output_dir / f"tts-{precision}", shard_tensors(args.checkpoint),
                              quantize=precision == "int8")


if __name__ == "__main__":
    main()
