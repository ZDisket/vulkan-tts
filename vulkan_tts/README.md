# MOSS-TTS Vulkan

A C++20 runtime for the bundled MOSS-TTS-PNY Gemini epoch 3 checkpoint. The
console turns text into mono 48 kHz PCM WAV. It runs the global and local
transformers, the MOSS audio codec prefix, and the iSTFTNet vocoder with Vulkan
compute. The host handles tokenization, sampling, and inverse STFT overlap-add.

The executable uses the operating system's Vulkan loader and a Vulkan 1.3
driver. Hardware mode selects a GPU driver. CPU mode selects a Vulkan software
driver such as Mesa lavapipe. Both load the same assets and shader bundle.
The runtime selects kernels using the device type, subgroup size, matrix shape,
and reported limits. Large audio clips use bounded tiles when their intermediate
activations exceed the resident path's memory budget.
[Vulkan device model](https://registry.khronos.org/vulkan/specs/latest/html/vkspec.html#devices)

## Build

Install a C++20 compiler, CMake, Ninja, Vulkan 1.3 development headers and
loader, and glslang. On Ubuntu these are provided by `g++`, `cmake`,
`ninja-build`, `libvulkan-dev`, and `glslang-tools`. Add
`mesa-vulkan-drivers` for CPU Vulkan. The build also uses `spirv-val` when
installed. SPIR-V compilation happens at build time.

Run the build from this directory.

```sh
cmake --preset release
cmake --build --preset release
ctest --preset release
```

On Linux, the optional asset-backed frontend regression uses deterministic
audio codes and skips devices that lack the guarded frontend's required
capabilities.

```sh
cmake --preset release -DMOSS_AUDIO_FRONTEND_TEST_ASSETS="$PWD/assets"
cmake --build --preset release
ctest --preset release -R vulkan-audio-frontend
```

To check a recorded stream, pass a raw frame-major int32 codes file after
the shader and asset directories to `moss-audio-frontend-test`.

## Model assets

Pretrained Vulkan/CPU weight packs (FP16 + INT8, codec, and 48 kHz vocoder) are
hosted on Hugging Face at
[`ZDisket/moss-tts-pny-vulkan`](https://huggingface.co/ZDisket/moss-tts-pny-vulkan):

```sh
hf download ZDisket/moss-tts-pny-vulkan --local-dir assets
```

To regenerate the native packs offline from a local checkpoint, use the
checkpoint's Python environment:

```sh
../.venv/bin/python tools/export_assets.py
../.venv/bin/python tools/export_audio.py
```

Choose only one precision during conversion with `--precision f16` or
`--precision int8` on `export_assets.py`. The packs use little-endian tensor
data and a text index. INT8 uses symmetric per-row quantization for transformer
matrices. The codec and vocoder assets are shared between both modes. Inference
loads the converted packs directly from the native console.

## Run

```sh
build/release/moss-tts --list-devices
build/release/moss-tts --list-speakers
build/release/moss-tts --device gpu --weights fp16 \
  --text "The library is open." --speaker-id 31 \
  --style-emotion-id 1 --style-energy 0.7 --audio-temperature 0.8 \
  --audio-top-p 0.92 --output speech.wav
```

Use `--device cpu` for software Vulkan and `--weights int8` for the quantized
transformer. On compatible x86 CPUs using llvmpipe, the runtime can run
batched prompt projections in native C++ over coherent Vulkan memory. It
checks the first result for each weight type, matrix shape and batch size
against the active Vulkan shader before selecting native arithmetic. GPU
projections use Vulkan.

The console accepts language, speaker, emotion, energy, seed,
temperature, top-p, top-k, repetition penalty, codec codebook count, and frame
limit controls. Run `--help` for the exact option names. The available emotion
IDs are 0 Neutral, 1 Happy, 2 Sad, 3 Angry, 4 Annoyed, 5 Fearful, 6 Surprised,
7 Calm, 8 Disgusted, 9 Whispering, 10 Nonverbal, and 11 Shouting.
The waveform path accepts up to 1,500 generated frames per request, which
corresponds to 120 seconds of audio.

Launch with no `--text` to open the interactive console. Type an utterance or a
command such as `:set speaker-id 35`, `:set style-emotion-id 3`,
`:set output heavy.wav`, `:show`, or `:quit`. The default output is
`moss.wav`. The process reuses uploaded weights across utterances.

To time steady-state inference, pass `--warmup 1 --repeat 3`. Each reported run
shows generation time, decode time, and the expansion relative to realtime.
A CPU software driver typically takes substantially longer.

For a matched performance comparison, fix the text, seed, speaker, style,
codebook count, and weight mode. Save the codec tokens with `--dump-codes`
and compare those and the WAV on the same device. Compare warm runs separately
from the first synthesis, which includes weight uploads and pipeline creation.
On supported NVIDIA GPUs, a first prompt of at least 512 tokens can compile
required shaders during the weight upload when the device and host report
sufficient memory. Fresh shader compilation on the RTX 6000 Ada used about
33 MiB of extra peak host memory during startup.
The optimization order records measurements for the RTX 6000 Ada and Linux
llvmpipe, together with the prompts and baseline artifacts.
See [OPTIMIZE_ORDER.md](../OPTIMIZE_ORDER.md).

## Windows x64

Install a MinGW-w64 x86-64 toolchain on the Linux build machine. The cross-build
uses the Vulkan headers and generates an import library for the Windows Vulkan
loader. The Windows machine needs a Vulkan 1.3 loader and an appropriate ICD.

```sh
cmake --preset windows-x64
cmake --build --preset windows-x64
cmake --install build/windows-x64 --prefix build/windows-package
```

Copy the package's `bin/` folder plus the `assets/` directory to the destination
machine. Launch `moss-tts.exe` with `--assets` pointing to that directory.
The `shaders/` directory belongs beside the executable.

## Verify speech

The verification tools are separate from the native application. Generate a
mel plot and inspect it before transcribing the same waveform with Whisper.

```sh
../.venv/bin/python tools/verify_audio.py mel speech.wav
../.venv/bin/python tools/verify_audio.py asr speech.wav \
  --text "The library is open." --whisper-model /path/to/local/whisper
```

The ASR report includes literal and normalized word error rates. The
normalization accommodates spelling variants such as `catalogue` versus
`catalog`, plus aliases explicitly passed with `--alias`. The optional
`--reference` compares another WAV for the same utterance. Syntheses drawn under
different numeric precision or sampling implementations can vary.
