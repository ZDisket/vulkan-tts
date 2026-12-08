# Chollima Studio (Windows & Linux Desktop GUI)

Standalone C++20 desktop studio for **Chollima FP16 + iSTFTNet3 48 kHz** inference. Links `qwen3-core` statically in-process (zero subprocesses, zero Python, zero Rust) and downloads the open weights directly from [`ZDisket/Chollima`](https://huggingface.co/ZDisket/Chollima) on first run.

## Features

- **In-process FP16 + 48 kHz iSTFTNet3 engine** — directly owns `moss::Tokenizer`, `moss::TensorStore`, `moss::Gpu`, `moss::Qwen3Talker`/`CpuQwen3Talker`, and `moss::Qwen3Decoder`/`CpuQwen3Decoder`.
- **Runtime Hugging Face weight downloader** — resumable downloads with live progress and MB/s speed (native WinHTTP on Windows, async `curl` on Linux).
- **44 voices, 11 emotions, continuous energy (`0.00–1.00`)** + collapsible sampling & seed controls.
- **`1× / 3× / 5×` Multi-Take auditioning** with `Shift+Enter` quick generate and **Autoplay**.
- **Interactive 48 kHz player** with matplotlib `magma` `0–24 kHz` mel spectrogram, waveform view, scrubbing, loop, and WAV export.
- **Dialogue Script mode** — batch multi-speaker synthesis stitched in-RAM to a single 48 kHz master WAV.
- **Searchable History** — reload exact settings & seed into Studio, replay, or save WAV.
- **Cross-platform UI** — native Win32 + Microsoft Edge WebView2 window on Windows; automatic browser launch (`xdg-open`) or `--headless` loopback server on Linux.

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

*(CMake automatically downloads the official Microsoft WebView2 SDK header + `WebView2Loader.dll` when cross-compiling for Windows.)*

## Editing the Frontend UI (Optional)

Pre-built UI assets are already embedded in `src/embedded_ui.hpp`, so Node.js is only required if you modify `frontend/`:

```sh
cd chollima_studio/frontend
npm install
npm run build
python3 ../scripts/embed_ui.py
```
