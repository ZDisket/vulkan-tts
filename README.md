# vulkan-tts

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![HF Chollima 2 Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Chollima--2-teal)](https://huggingface.co/ZDisket/Chollima-2)
[![HF Chollima Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Chollima-yellow)](https://huggingface.co/ZDisket/Chollima)
[![HF MOSS-TTS Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-moss--tts--pny--vulkan-yellow)](https://huggingface.co/ZDisket/moss-tts-pny-vulkan)

Standalone C++20 Vulkan 1.3 GPU & native SIMD CPU (AVX-512 / AVX2+FMA+F16C / scalar) inference runtimes for expressive multi-speaker neural Text-to-Speech models, with Full FP16, Mixed-B INT8/FP16, and per-row INT8 quantization, zero Python runtime dependencies, and Linux + Windows x64 builds.

## Pretrained Models (Hugging Face)

Ready-to-run Vulkan/CPU weight packs are hosted on Hugging Face:

- **Chollima 2 (Qwen3-TTS-12Hz-1.7B + iSTFTNet3 48 kHz vocoder, Full FP16 & Mixed-B, 44 speakers, 11 emotions + energy):** https://huggingface.co/ZDisket/Chollima-2
- **Chollima *(Legacy 0.6B)* (Qwen3-TTS-12Hz-0.6B + iSTFTNet3 48 kHz vocoder):** https://huggingface.co/ZDisket/Chollima
- **MOSS-TTS *(Legacy)* (PNY, 48 kHz iSTFTNet vocoder):** https://huggingface.co/ZDisket/moss-tts-pny-vulkan

## Repositories & Components

| Directory | Model | Pretrained Vulkan Weights (Hugging Face) |
| --- | --- | --- |
| [`chollima_studio/`](chollima_studio/) | **Chollima Studio GUI** (Windows WebView2 & Linux desktop app, auto Vulkan VRAM detection & recommendation, Chollima 2 Full FP16 / Mixed-B + Legacy Chollima 0.6B & MOSS-TTS, runtime HF downloader, `magma` spectrogram, multi-take & dialogue script modes) | [`ZDisket/Chollima-2`](https://huggingface.co/ZDisket/Chollima-2) |
| [`qwen3_vulkan_tts/`](qwen3_vulkan_tts/) | **Chollima 2 (1.7B) & Chollima (0.6B)** (auto-detecting Qwen3-TTS 12Hz Talker + 16-codebook Code Predictor, 44 speakers, 11 emotions + continuous energy via AdaRMSNorm, 48 kHz iSTFTNet3 / 24 kHz BigVGAN decoder) | [`ZDisket/Chollima-2`](https://huggingface.co/ZDisket/Chollima-2) / [`ZDisket/Chollima`](https://huggingface.co/ZDisket/Chollima) |
| [`vulkan_tts/`](vulkan_tts/) | **MOSS-TTS** *(Legacy)* (global + local transformer, MOSS audio codec prefix, 48 kHz iSTFTNet vocoder) | [`ZDisket/moss-tts-pny-vulkan`](https://huggingface.co/ZDisket/moss-tts-pny-vulkan) |
| [`qwen3_sft/`](qwen3_sft/) | Conditioned Qwen3-TTS 0.6B & 1.7B SFT & data preparation scripts (AdaRMSNorm + `EmotionConditioner`) | — |

## Performance & Memory Benchmarks (48 kHz iSTFTNet3)

All benchmarks below measure steady-state end-to-end synthesis (Talker + Code Predictor / Local Transformer + 48 kHz **iSTFTNet3** vocoder) on a matched utterance across **NVIDIA GPU** (Vulkan 1.3 + cooperative matrix) and **Native SIMD CPU** (AVX-512, zero Vulkan initialization).

| Model | Device | Precision | Speed (`× RT`) | Peak VRAM | Peak System RAM |
| --- | --- | :---: | :---: | :---: | :---: |
| **Chollima 2** *(Qwen3-TTS 1.7B)* | NVIDIA GPU | **Mixed-B** *(INT8 Talker · FP16 CP)* | **`10.16×`** | **`2.15 GiB`** | `1.06 GiB` |
| **Chollima 2** *(Qwen3-TTS 1.7B)* | NVIDIA GPU | **Full FP16** | **`8.62×`** | `3.45 GiB` | `1.06 GiB` |
| **Chollima 2** *(Qwen3-TTS 1.7B)* | Native CPU (AVX-512) | **Mixed-B** | **`1.41×`** | — | `2.79 GiB` |
| **Chollima 2** *(Qwen3-TTS 1.7B)* | Native CPU (AVX-512) | **Full FP16** | **`1.12×`** | — | `4.11 GiB` |
| **Chollima** *(Legacy 0.6B)* | NVIDIA GPU | FP16 | **`11.95×`** | `1.56 GiB` | `0.66 GiB` |
| **Chollima** *(Legacy 0.6B)* | NVIDIA GPU | INT8 | **`19.18×`** | **`1.03 GiB`** | `0.57 GiB` |
| **Chollima** *(Legacy 0.6B)* | Native CPU (AVX-512) | FP16 | **`1.71×`** | — | `2.01 GiB` |
| **Chollima** *(Legacy 0.6B)* | Native CPU (AVX-512) | INT8 | **`2.44×`** | — | **`1.41 GiB`** |
| **MOSS-TTS** *(Legacy)* | NVIDIA GPU | FP16 | **`2.94×`** | `6.28 GiB` | `0.94 GiB` |
| **MOSS-TTS** *(Legacy)* | NVIDIA GPU | INT8 | **`4.58×`** | `4.05 GiB` | `0.66 GiB` |
| **MOSS-TTS** *(Legacy)* | Native CPU (AVX-512) | FP16 | **`0.35×`** | — | `7.32 GiB` |
| **MOSS-TTS** *(Legacy)* | Native CPU (AVX-512) | INT8 | **`0.56×`** | — | `4.70 GiB` |

![End-to-End TTS Performance (x Realtime)](docs/benchmark_speed.png)

![Peak Memory Footprint (VRAM & System RAM)](docs/benchmark_memory.png)

## Key Features

- **Cross-vendor Vulkan 1.3 compute backend**: Custom GLSL compute shaders (compiled to SPIR-V at build time) supporting NVIDIA, AMD, Intel, and software Vulkan (`lavapipe`).
- **Native SIMD CPU backend (`--device cpu`)**: Direct AVX-512 / AVX2+FMA+F16C / scalar C++20 kernels with zero Vulkan initialization overhead.
- **Full FP16 & Mixed-B INT8 weights (`--weights fp16|int8`)**: Mixed-B quantizes only the large 28-layer Talker transformer weights to symmetric per-row INT8 while keeping the 5-layer Code Predictor, embeddings, LM heads, `small_to_mtp_projection`, and AdaLN conditioning in FP16 for near-lossless acoustic fidelity at `2.15 GiB` VRAM.
- **Interactive & JSON-lines server modes**: Persistent weight residency across utterances with per-utterance speaker, emotion, energy, style strength, seed, and sampling controls.
- **Linux & Windows x64**: Native Linux builds and static MinGW-w64 cross-compilation presets (`cmake --preset windows-x64`).

## Quick Start

### Prerequisites (Ubuntu / Debian)

```sh
sudo apt install g++ cmake ninja-build libvulkan-dev glslang-tools
# Optional: SPIR-V validation and software Vulkan
sudo apt install spirv-tools mesa-vulkan-drivers
```

### Build & Run Chollima Studio GUI (`chollima_studio`)

Prebuilt **Windows x64** and **Linux x64** bundles are available on the [Releases page](https://github.com/ZDisket/vulkan-tts/releases) (automatically detects GPU VRAM, recommends Full FP16 or Mixed-B, and downloads weights from Hugging Face on first run). To build from source:

```sh
cd chollima_studio
cmake -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux --target ChollimaStudio -j
./build/linux/ChollimaStudio
```

See [`chollima_studio/README.md`](chollima_studio/README.md) for Windows x64 cross-compilation and frontend customization instructions.

### Build & Run Chollima 2 / Qwen3-TTS CLI (`qwen3_vulkan_tts`)

```sh
cd qwen3_vulkan_tts
cmake --preset release
cmake --build --preset release

# Download Chollima 2 weights (Full FP16 + Mixed-B + 48 kHz iSTFTNet3)
hf download ZDisket/Chollima-2 --local-dir assets

# Run on GPU (Vulkan) or native SIMD CPU (--device cpu)
build/release/qwen3-tts \
  --assets assets \
  --device gpu \
  --weights int8 \
  --speaker-id 31 \
  --emotion Happy \
  --energy 0.85 \
  --text "Every single book is back on the shelves!" \
  --output speech.wav
```

See [`qwen3_vulkan_tts/README.md`](qwen3_vulkan_tts/README.md) for all flags, interactive console commands, JSONL server mode, and Gradio demo.

### Build & Run MOSS-TTS (`vulkan_tts`)

```sh
cd vulkan_tts
cmake --preset release
cmake --build --preset release
ctest --preset release

# Download weights from https://huggingface.co/ZDisket/moss-tts-pny-vulkan
hf download ZDisket/moss-tts-pny-vulkan --local-dir assets

build/release/moss-tts \
  --assets assets \
  --device gpu \
  --weights fp16 \
  --speaker-id 31 \
  --style-emotion-id 1 \
  --style-energy 0.7 \
  --text "The library is open." \
  --output speech.wav
```

See [`vulkan_tts/README.md`](vulkan_tts/README.md) for full details, tests, and asset export scripts.

## License

MIT License — see [`LICENSE`](LICENSE).
