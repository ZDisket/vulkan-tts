# vulkan-tts

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![HF Chollima Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Chollima-yellow)](https://huggingface.co/ZDisket/Chollima)
[![HF MOSS-TTS Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-moss--tts--pny--vulkan-yellow)](https://huggingface.co/ZDisket/moss-tts-pny-vulkan)

Standalone C++20 Vulkan 1.3 GPU & native SIMD CPU (AVX-512 / AVX2+FMA+F16C / scalar) inference runtimes for expressive multi-speaker neural Text-to-Speech models, with FP16 and symmetric per-row INT8 quantization, zero Python runtime dependencies, and Linux + Windows x64 builds.

## Pretrained Models (Hugging Face)

Ready-to-run Vulkan/CPU weight packs (FP16 + INT8) are hosted on Hugging Face:

- **Chollima (Qwen3-TTS-12Hz-0.6B + iSTFTNet3 48 kHz vocoder, 44 speakers, 11 emotions + energy):** https://huggingface.co/ZDisket/Chollima
- **MOSS-TTS (PNY, 48 kHz iSTFTNet vocoder):** https://huggingface.co/ZDisket/moss-tts-pny-vulkan

## Repositories & Components

| Directory | Model | Pretrained Vulkan Weights (Hugging Face) |
| --- | --- | --- |
| [`chollima_studio/`](chollima_studio/) | **Chollima Studio GUI** (Windows WebView2 & Linux desktop app, in-process FP16 + 48 kHz iSTFTNet3, runtime HF downloader, `magma` spectrogram, multi-take & dialogue script modes) | [`ZDisket/Chollima`](https://huggingface.co/ZDisket/Chollima) |
| [`qwen3_vulkan_tts/`](qwen3_vulkan_tts/) | **Qwen3-TTS-12Hz-0.6B** (44 speakers, 11 emotions + continuous energy via MOSS-style AdaRMSNorm, 48 kHz iSTFTNet3 / 24 kHz BigVGAN decoder) | [`ZDisket/Chollima`](https://huggingface.co/ZDisket/Chollima) |
| [`vulkan_tts/`](vulkan_tts/) | **MOSS-TTS** (global + local transformer, MOSS audio codec prefix, 48 kHz iSTFTNet vocoder) | [`ZDisket/moss-tts-pny-vulkan`](https://huggingface.co/ZDisket/moss-tts-pny-vulkan) |
| [`qwen3_sft/`](qwen3_sft/) | Conditioned Qwen3-TTS SFT & data preparation scripts (AdaRMSNorm + `EmotionConditioner`) | — |

## Performance & Memory Benchmarks (48 kHz iSTFTNet3)

All benchmarks below measure steady-state end-to-end synthesis (Talker + Code Predictor / Local Transformer + 48 kHz **iSTFTNet3** vocoder) on a matched utterance across **NVIDIA GPU** (Vulkan 1.3 + cooperative matrix) and **Native SIMD CPU** (AVX-512, zero Vulkan initialization).

![End-to-End TTS Performance (x Realtime)](docs/benchmark_speed.png)

![Peak Memory Footprint (VRAM & System RAM)](docs/benchmark_memory.png)

| Model | Device | Precision | Speed (`× RT`) | Decode (`48 kHz iSTFTNet3`) | Peak VRAM | Peak System RAM |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Chollima** *(Qwen3-TTS 0.6B)* | NVIDIA GPU | FP16 | **`11.93×`** | `10.9 ms/s` (`92× RT`) | `1.52 GiB` | `0.66 GiB` |
| **Chollima** *(Qwen3-TTS 0.6B)* | NVIDIA GPU | INT8 | **`19.12×`** | `10.5 ms/s` (`95× RT`) | **`1.00 GiB`** | `0.57 GiB` |
| **Chollima** *(Qwen3-TTS 0.6B)* | Native CPU (AVX-512) | FP16 | **`1.67×`** | `179 ms/s` (`5.6× RT`) | — | `2.04 GiB` |
| **Chollima** *(Qwen3-TTS 0.6B)* | Native CPU (AVX-512) | INT8 | **`2.35×`** | `176 ms/s` (`5.7× RT`) | — | **`1.42 GiB`** |
| **MOSS-TTS** | NVIDIA GPU | FP16 | **`2.94×`** | `22.4 ms/s` (`45× RT`) | `6.28 GiB` | `0.94 GiB` |
| **MOSS-TTS** | NVIDIA GPU | INT8 | **`4.59×`** | `22.2 ms/s` (`45× RT`) | `4.05 GiB` | `0.66 GiB` |
| **MOSS-TTS** | Native CPU (AVX-512) | FP16 | **`0.36×`** | `199 ms/s` (`5.0× RT`) | — | `7.32 GiB` |
| **MOSS-TTS** | Native CPU (AVX-512) | INT8 | **`0.56×`** | `201 ms/s` (`5.0× RT`) | — | `4.70 GiB` |

## Key Features

- **Cross-vendor Vulkan 1.3 compute backend**: Custom GLSL compute shaders (compiled to SPIR-V at build time) supporting NVIDIA, AMD, Intel, and software Vulkan (`lavapipe`).
- **Native SIMD CPU backend (`--device cpu`)**: Direct AVX-512 / AVX2+FMA+F16C / scalar C++20 kernels with zero Vulkan initialization overhead.
- **FP16 & INT8 weights (`--weights fp16|int8`)**: Fast little-endian binary packs (`*.bin` + `*.tsv`) with symmetric per-row INT8 quantization.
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

Prebuilt **Windows x64** and **Linux x64** bundles are available on the [Releases page](https://github.com/ZDisket/vulkan-tts/releases) (weights download automatically from Hugging Face on first run). To build from source:

```sh
cd chollima_studio
cmake -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux --target ChollimaStudio -j
./build/linux/ChollimaStudio
```

See [`chollima_studio/README.md`](chollima_studio/README.md) for Windows x64 cross-compilation and frontend customization instructions.

### Build & Run Qwen3-TTS (`qwen3_vulkan_tts`)

```sh
cd qwen3_vulkan_tts
cmake --preset release
cmake --build --preset release

# Download weights from https://huggingface.co/ZDisket/Chollima
hf download ZDisket/Chollima --local-dir assets

# Run on GPU (Vulkan) or native SIMD CPU (--device cpu)
build/release/qwen3-tts \
  --assets assets \
  --device gpu \
  --weights int8 \
  --speaker-id 31 \
  --emotion Happy \
  --energy 0.75 \
  --text "The library is open, and every single book is right where it belongs." \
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
