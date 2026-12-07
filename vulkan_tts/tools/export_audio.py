#!/usr/bin/env python3
"""Prepare the retained MOSS codec prefix and iSTFTNet from the local checkpoints."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F

from export_assets import write_tensors


def codec_tensors(codec_path: Path):
    index = json.loads((codec_path / 'model.safetensors.index.json').read_text())['weight_map']
    for shard in sorted(set(index.values())):
        with safe_open(codec_path / shard, framework='pt', device='cpu') as weights:
            names = weights.keys()
            for name in names:
                if name.startswith(('decoder.0.', 'decoder.2.', 'decoder.4.')):
                    yield name, weights.get_tensor(name).to(torch.float16)
                if not name.startswith('quantizer.') or not name.endswith('original1'):
                    continue
                prefix = name.rsplit('.parametrizations.', 1)[0]
                if not (prefix == 'quantizer.output_proj' or prefix.endswith('.out_proj')):
                    continue
                # Weight normalization uses quantizer parameters already converted to FP16.
                weight = torch._weight_norm(
                    weights.get_tensor(name).half(),
                    weights.get_tensor(name[:-1] + '0').half(),
                    0,
                )
                bias = weights.get_tensor(prefix + '.bias').half()
                if prefix == 'quantizer.output_proj':
                    yield prefix + '.weight', weight.squeeze(-1)
                    yield prefix + '.bias', bias
                    continue
                codebook = weights.get_tensor(prefix.rsplit('.', 1)[0] + '.codebook.weight').half()
                projected = F.conv1d(codebook.T.unsqueeze(0), weight, bias)[0].T.contiguous()
                yield prefix.rsplit('.', 1)[0] + '.projected', projected


def vocoder_tensors(vocoder_path: Path):
    model = torch.jit.load(str(vocoder_path), map_location='cpu').eval()
    weight_norm_suffix = '.weight_v'
    normalized = model.state_dict()
    for name, module in model.named_modules():
        if not name:
            continue
        prefix = 'vocoder.' if name == 'decoder' else 'vocoder.' + name.removeprefix('decoder.') + '.'
        kind = module.original_name
        convolution = kind in ('Conv1d', 'Conv2d', 'ConvTranspose1d', 'ConvTranspose2d')
        for key, value in module.named_parameters(recurse=False):
            if key == 'weight_g':
                continue
            if (name + '.' + key).endswith(weight_norm_suffix):
                value = torch._weight_norm(value, normalized[name + '.weight_g'], 0)
                key = 'weight'
            if key == 'weight' and convolution:
                if kind.startswith('ConvTranspose'):
                    value = value.transpose(0, 1)
                if value.ndim == 3:
                    value = value.unsqueeze(-1)
                value = value.permute(0, 2, 3, 1)
            yield prefix + key, value.detach().float().contiguous()
        for key, value in module.named_buffers(recurse=False):
            yield prefix + key, value.detach().float().contiguous()


def export_reference(model_path: Path, args):
    from transformers import AutoModel, configuration_utils

    if not hasattr(configuration_utils, 'PreTrainedConfig'):
        configuration_utils.PreTrainedConfig = configuration_utils.PretrainedConfig

    sys.path.insert(0, str(model_path / 'moss_tts_torchopt_runner_bundle'))
    from decoder4_features_torch import Decoder4FeatureExtractor

    codes_path, output_prefix = map(Path, args.reference)
    saved = torch.load(codes_path, map_location='cpu', weights_only=True)
    trim, generated = saved[0]
    if trim != 0:
        raise ValueError('Reference export expects text-only generation with no audio prompt')
    codes = generated[:, 1:]
    indices = torch.nonzero((generated[:, 0] != 151653) & ~(codes == 1024).all(dim=1)).flatten()
    if indices.numel() != indices[-1] - indices[0] + 1:
        raise ValueError('Reference export expects a single contiguous block of audio codes')
    codes = codes[indices][:args.max_frames, :args.codebooks].contiguous()
    if not torch.all((codes >= 0) & (codes < 1024)):
        raise ValueError('Saved frames have invalid audio codes')
    device = torch.device(args.reference_device)
    tokenizer = AutoModel.from_pretrained(
        model_path / 'moss_audio_tokenizer', trust_remote_code=True, local_files_only=True
    ).to(device=device, dtype=torch.float16).eval()
    extractor = Decoder4FeatureExtractor(tokenizer, num_quantizers=args.codebooks).to(device).eval()
    del tokenizer
    decoder = torch.jit.load(
        str(model_path / 'istftnet2_decoder4_50hz/istftnet2_decoder_cuda.ts'), map_location=device
    ).eval()
    lengths = torch.tensor([codes.shape[0]], device=device)
    features, actual_lengths = extractor(codes.T.unsqueeze(1).to(device), lengths)
    assert actual_lengths.item() == codes.shape[0] * 4
    audio = decoder(features.float())[0, 0, :actual_lengths.item() * 960]
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    codes.numpy().astype('<i4').tofile(str(output_prefix) + '.codes')
    features[0].T.float().cpu().numpy().astype('<f4').tofile(str(output_prefix) + '.features')
    audio.float().cpu().numpy().astype('<f4').tofile(str(output_prefix) + '.pcm')
    print(f'Reference: {codes.shape[0]} code frames, {actual_lengths.item()} feature frames, {audio.numel()} waveform samples')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path(__file__).resolve().parents[2] / 'model')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'assets')
    parser.add_argument('--reference', nargs=2, metavar=('SAVED_CODES', 'OUTPUT_PREFIX'))
    parser.add_argument('--reference-device', default='cuda')
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--codebooks', type=int, choices=range(1, 33), default=32)
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    with torch.inference_mode():
        if args.reference:
            export_reference(args.model, args)
            return
        args.output.mkdir(parents=True, exist_ok=True)
        write_tensors(args.output / 'codec', codec_tensors(args.model / 'moss_audio_tokenizer'), dtype=None)
        vocoder = args.model / 'istftnet2_decoder4_50hz/istftnet2_decoder_cuda.ts'
        write_tensors(args.output / 'vocoder', vocoder_tensors(vocoder), dtype=None)


if __name__ == '__main__':
    main()
