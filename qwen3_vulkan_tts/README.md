# Qwen3-TTS Vulkan & Native CPU Runtime

Standalone C++20 runtime for conditioned **Chollima 2 (Qwen3-TTS-12Hz-1.7B)** and **Chollima (Qwen3-TTS-12Hz-0.6B)** (auto-detecting `1024`/`2048` Talker hidden width and `small_to_mtp_projection` + 16-codebook Code Predictor + **48 kHz iSTFTNet3** / 24 kHz BigVGAN 12Hz decoder), supporting both **Vulkan 1.3 GPU compute** and a **native SIMD CPU backend** (AVX-512 / AVX2+FMA+F16C / scalar, no Vulkan driver required in `--device cpu` mode).

Pretrained Vulkan/CPU weights for the 44-speaker, 11-emotion PNY checkpoints are available on Hugging Face:
- **Chollima 2 (1.7B, Full FP16 + Mixed-B):** [`ZDisket/Chollima-2`](https://huggingface.co/ZDisket/Chollima-2)
- **Chollima (0.6B, Legacy):** [`ZDisket/Chollima`](https://huggingface.co/ZDisket/Chollima)

## Build

Install a C++20 compiler, CMake (>= 3.24), Ninja, Vulkan 1.3 headers/loader, and `glslangValidator` (`glslang-tools`). `spirv-val` (`spirv-tools`) is used automatically when present.

```sh
cmake --preset release
cmake --build --preset release
```

### Windows x64 Cross-Build (MinGW-w64)

```sh
cmake --preset windows-x64
cmake --build --preset windows-x64
cmake --install build/windows-x64 --prefix build/windows-package
```

Place the `shaders/` directory alongside `qwen3-tts.exe` and point `--assets` to your downloaded weights folder.

## Model Assets

Download pre-exported weights directly:

```sh
hf download ZDisket/Chollima --local-dir assets
```

Or export from a local Hugging Face / SFT checkpoint (and optional trained 48 kHz iSTFTNet3 vocoder):

```sh
python tools/export_qwen3.py --hf-dir /path/to/checkpoint --out-dir assets
python tools/export_vocoder.py --checkpoint /path/to/G_step.pth --config /path/to/config.json --out-dir assets
```

## Run

```sh
# Inspect available devices, speakers, and emotions
build/release/qwen3-tts --assets assets --list-devices
build/release/qwen3-tts --assets assets --list-speakers
build/release/qwen3-tts --assets assets --list-emotions

# Synthesize on GPU (FP16 or INT8)
build/release/qwen3-tts --assets assets \
  --device gpu --weights int8 \
  --speaker "Twilight Sparkle" --emotion Happy --energy 0.75 \
  --text "The library is open." \
  --output speech.wav

# Synthesize on native SIMD CPU (zero Vulkan initialization)
build/release/qwen3-tts --assets assets \
  --device cpu --weights int8 \
  --speaker-id 31 --emotion Neutral --energy 0.7 \
  --text "The library is open." \
  --output speech_cpu.wav
```

### Modes
- **Single-shot CLI**: Pass `--text "..." --output out.wav`.
- **Interactive console**: Launch without `--text` to keep weights resident and switch parameters (`:set speaker-id 35`, `:set emotion Angry`, `:set energy 0.9`, `:set output out.wav`, `:show`, `:quit`).
- **JSONL worker**: Pass `--serve-jsonl` for persistent line-delimited JSON synthesis requests (used by `tools/gradio_demo.py`).

### Conditioning & Sampling Controls
- `--device auto|gpu|cpu|cpu-vulkan` (`auto` picks a hardware Vulkan GPU when present, otherwise native CPU)
- `--vocoder auto|istftnet3|bigvgan` (`auto` uses 48 kHz iSTFTNet3 when `vocoder.bin` + `vocoder.tsv` exist in `--assets`, else 24 kHz BigVGAN)
- `--weights fp16|int8`
- `--speaker NAME|ID` / `--speaker-id ID`
- `--emotion NAME|ID` / `--style-emotion-id ID` (`0` Neutral, `1` Happy, `2` Sad, `3` Angry, `4` Annoyed, `5` Fearful, `6` Surprised, `7` Disgusted, `8` Whispering, `9` Nonverbal, `10` Shouting)
- `--energy [0,1]` / `--style-energy [0,1]` and `--style-strength N`
- `--temperature`, `--top-p`, `--top-k`, `--repetition-penalty`, `--subtalker-temperature`, `--subtalker-top-p`, `--subtalker-top-k`, `--max-new-tokens`, `--seed`
- `--warmup N --repeat N` for steady-state benchmarking
- `--dump-codes FILE`, `--decode-codes FILE`, `--codes-only`

## License

MIT License — see [`../LICENSE`](../LICENSE).
