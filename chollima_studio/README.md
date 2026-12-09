# Chollima Studio (Windows & Linux Desktop GUI)

Standalone C++20 desktop studio for **Chollima 2 (1.7B Full FP16 & Mixed-B)** plus legacy **Chollima (0.6B FP16)** and **MOSS-TTS-PNY (INT8 / FP16)** with **48 kHz iSTFTNet3** vocoding. Loads isolated in-process engine libraries (`chollima_engine` and `moss_engine`, statically linking `qwen3-core` and `moss-core` with zero subprocesses, zero Python, and zero Rust), probes Vulkan GPU VRAM on startup to recommend the best variant for your hardware, and downloads weights directly from Hugging Face on first run.

## Supported Models

| Model | Tier | Precision | NVIDIA GPU (`× RT`) | Native CPU (`× RT`) | Peak VRAM | Peak RAM (GPU / CPU) | Download Size |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chollima 2** *(1.7B)* | **Latest** | **Full FP16** | `8.62×` | `1.12×` | `3.45 GiB` | `1.06 GiB` / `4.11 GiB` | `4.53 GiB` (`ZDisket/Chollima-2`) |
| **Chollima 2** *(1.7B)* | **Latest** | **Mixed-B** *(INT8 Talker · FP16 CP)* | `10.16×` | `1.41×` | `2.15 GiB` | `1.06 GiB` / `2.79 GiB` | `3.22 GiB` (`ZDisket/Chollima-2`) |
| **Chollima** *(0.6B)* | Legacy | FP16 | `11.95×` | `1.71×` | `1.56 GiB` | `0.66 GiB` / `2.01 GiB` | `2.32 GiB` (`ZDisket/Chollima`) |
| **MOSS-TTS-PNY** | Legacy | INT8 | `4.58×` | `0.56×` | `4.05 GiB` | `0.66 GiB` / `4.70 GiB` | `4.42 GiB` (`ZDisket/moss-tts-pny-vulkan`) |
| **MOSS-TTS-PNY** | Legacy | FP16 | `2.94×` | `0.35×` | `6.28 GiB` | `0.94 GiB` / `7.32 GiB` | `7.19 GiB` (`ZDisket/moss-tts-pny-vulkan`) |

## Features

- **Automatic Vulkan VRAM Detection & Recommendation** — probes your GPU and VRAM on startup and recommends **Chollima 2 · Full FP16** on 8 GiB+ GPUs or **Chollima 2 · Mixed-B** on 4–6 GiB GPUs and CPU-only systems.
- **Model Comparison & Runtime Hugging Face Downloader** — compare speed (`× RT`) and VRAM before downloading; resumable downloads with live MB/s progress (native WinHTTP on Windows, async `curl` on Linux). Legacy models (**Chollima 0.6B** & **MOSS-TTS-PNY**) remain available in the Legacy section.
- **Live In-Process Model Switching** — cleanly releases VRAM when switching between Chollima 2 (Full FP16 / Mixed-B), legacy Chollima 0.6B, and MOSS-TTS-PNY, or between Vulkan GPU and Native SIMD CPU.
- **Expressive Studio** — 44 searchable voices, 11–12 emotions + continuous energy (`0.00–1.00`), collapsible sampling & seed controls, `1× / 3× / 5×` Multi-Take Strip, `Shift+Enter` quick generate, and **Autoplay**.
- **Interactive 48 kHz Player** — matplotlib `magma` `0–24 kHz` mel spectrogram, waveform toggle, scrubbing, loop, and native WAV export.
- **Dialogue Script & History** — multi-speaker stitched 48 kHz master WAVs and searchable clip archive with one-click settings reload.

## Build (Linux)

```sh
cd chollima_studio
cmake -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux --target ChollimaStudio -j
./build/linux/ChollimaStudio
```

## Cross-Compile (Windows x64 via MinGW-w64)

```sh
cd chollima_studio
cmake -B build/windows-x64 -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=../qwen3_vulkan_tts/cmake/mingw-x64.cmake \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/windows-x64 --target ChollimaStudio -j
```
