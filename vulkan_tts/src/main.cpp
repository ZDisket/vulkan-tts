#include "assets.hpp"
#include "audio.hpp"
#include "cpu_audio.hpp"
#include "cpu_ops.hpp"
#include "cpu_transformer.hpp"
#include "gpu.hpp"
#include "pcm16.hpp"
#include "transformer.hpp"

#include <algorithm>
#include <array>
#include <cfenv>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr std::array<std::string_view, 12> emotions{
    "Neutral", "Happy", "Sad", "Angry", "Annoyed", "Fearful", "Surprised",
    "Calm", "Disgusted", "Whispering", "Nonverbal", "Shouting",
};

enum class RuntimeDevice { Auto, Gpu, NativeCpu, CpuVulkan };

struct Options {
    moss::GenerationOptions generation;
    RuntimeDevice device = RuntimeDevice::Auto;
    fs::path assets;
    fs::path shaders;
    fs::path output = "moss.wav";
    fs::path dump_codes;
    std::optional<std::string> text;
    std::string language = "en";
    std::string weights = "fp16";
    bool help = false;
    bool list_speakers = false;
    bool list_devices = false;
    bool codes_only = false;
    std::uint32_t repeat = 1;
    std::uint32_t warmup = 0;
};

void usage() {
    std::cout <<
        "MOSS-TTS Vulkan\n"
        "  moss-tts --text \"Hello there.\" --output speech.wav\n"
        "  moss-tts                         Start the interactive console\n"
        "  moss-tts --list-devices | --list-speakers\n\n"
        "  --assets DIR                     Mapped model assets\n"
        "  --shaders DIR                    Precompiled SPIR-V shaders\n"
        "  --device auto|gpu|cpu|cpu-vulkan Native SIMD CPU or Vulkan GPU/CPU\n"
        "  --weights fp16|int8\n"
        "  --speaker-id ID --style-emotion-id ID --style-energy [0,1]\n"
        "  --language CODE\n"
        "  --audio-temperature N --audio-top-p P --audio-top-k K\n"
        "  --audio-repetition-penalty N\n"
        "  --text-temperature N --text-top-p P --text-top-k K\n"
        "  --n-vq-for-inference [1,32] --max-new-tokens N --seed N\n"
        "  --warmup N --repeat N\n"
        "  --dump-codes FILE --codes-only    Output generated codec tokens as TSV\n";
}

template <typename T>
T parse_number(std::string_view value, std::string_view name) {
    T parsed{};
    const auto* end = value.data() + value.size();
    const auto conversion = std::from_chars(value.data(), end, parsed);
    if (conversion.ec != std::errc{} || conversion.ptr != end) {
        throw std::invalid_argument("Invalid value for " + std::string(name) + ": " + std::string(value));
    }
    return parsed;
}

fs::path utf8_path(std::string_view value) {
    const auto* first = reinterpret_cast<const char8_t*>(value.data());
    return fs::path(std::u8string_view(first, value.size()));
}

bool set_synthesis_option(Options& o, std::string_view flag, std::string_view value) {
    if (flag == "speaker-id") {
        o.generation.speaker = parse_number<std::uint32_t>(value, flag);
    } else if (flag == "style-emotion-id") {
        o.generation.emotion = parse_number<std::uint32_t>(value, flag);
    } else if (flag == "style-energy") {
        o.generation.energy = parse_number<float>(value, flag);
    } else if (flag == "language") {
        o.language = value;
    } else if (flag == "audio-temperature") {
        o.generation.audio.temperature = parse_number<float>(value, flag);
    } else if (flag == "audio-top-p") {
        o.generation.audio.top_p = parse_number<float>(value, flag);
    } else if (flag == "audio-top-k") {
        o.generation.audio.top_k = parse_number<std::uint32_t>(value, flag);
    } else if (flag == "audio-repetition-penalty") {
        o.generation.audio.repetition_penalty = parse_number<float>(value, flag);
    } else if (flag == "text-temperature") {
        o.generation.text.temperature = parse_number<float>(value, flag);
    } else if (flag == "text-top-p") {
        o.generation.text.top_p = parse_number<float>(value, flag);
    } else if (flag == "text-top-k") {
        o.generation.text.top_k = parse_number<std::uint32_t>(value, flag);
    } else if (flag == "n-vq-for-inference") {
        o.generation.codebooks = parse_number<std::uint32_t>(value, flag);
    } else if (flag == "max-new-tokens") {
        o.generation.max_frames = parse_number<std::uint32_t>(value, flag);
    } else if (flag == "seed") {
        o.generation.seed = parse_number<std::uint64_t>(value, flag);
    } else if (flag == "output") {
        o.output = utf8_path(value);
    } else {
        return false;
    }
    return true;
}

fs::path executable_path(const std::string& invocation) {
#ifdef _WIN32
    std::wstring path(32768, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (length && length < path.size()) {
        path.resize(length);
        return path;
    }
#elif defined(__linux__)
    std::error_code error;
    auto path = fs::read_symlink("/proc/self/exe", error);
    if (!error) {
        return path;
    }
#endif
    return fs::absolute(utf8_path(invocation));
}

Options parse(std::span<const std::string> arguments) {
    Options o;
    const auto exe_dir = executable_path(arguments.front()).parent_path();
    o.assets = fs::exists(exe_dir / "assets" / "tokenizer.bin") ? exe_dir / "assets"
              : fs::exists(exe_dir.parent_path() / "assets" / "tokenizer.bin") ? exe_dir.parent_path() / "assets"
              : fs::path("assets");
    o.shaders = exe_dir / "shaders";
    for (std::size_t i = 1; i < arguments.size(); ++i) {
        const std::string_view flag = arguments[i];
        if (flag == "--help" || flag == "-h") {
            o.help = true;
        } else if (flag == "--list-speakers") {
            o.list_speakers = true;
        } else if (flag == "--list-devices") {
            o.list_devices = true;
        } else if (flag == "--codes-only") {
            o.codes_only = true;
        } else {
            if (!flag.starts_with("--") || i + 1 == arguments.size()) {
                throw std::invalid_argument("Expected an option and value near " + std::string(flag));
            }
            const std::string_view value = arguments[++i];
            if (flag == "--text") {
                o.text = value;
            } else if (flag == "--assets") {
                o.assets = utf8_path(value);
            } else if (flag == "--shaders") {
                o.shaders = utf8_path(value);
            } else if (flag == "--dump-codes") {
                o.dump_codes = utf8_path(value);
            } else if (flag == "--device") {
                if (value == "auto") {
                    o.device = RuntimeDevice::Auto;
                } else if (value == "gpu") {
                    o.device = RuntimeDevice::Gpu;
                } else if (value == "cpu") {
                    o.device = RuntimeDevice::NativeCpu;
                } else if (value == "cpu-vulkan") {
                    o.device = RuntimeDevice::CpuVulkan;
                } else {
                    throw std::invalid_argument("Device must be auto, gpu, cpu, or cpu-vulkan");
                }
            } else if (flag == "--weights") {
                if (value != "fp16" && value != "int8") {
                    throw std::invalid_argument("Weights must be fp16 or int8");
                }
                o.weights = value;
            } else if (flag == "--repeat") {
                o.repeat = parse_number<std::uint32_t>(value, flag);
            } else if (flag == "--warmup") {
                o.warmup = parse_number<std::uint32_t>(value, flag);
            } else if (!set_synthesis_option(o, flag.substr(2), value)) {
                throw std::invalid_argument("Unknown option " + std::string(flag));
            }
        }
    }
    if (o.repeat == 0 || o.warmup > std::numeric_limits<std::uint32_t>::max() - o.repeat) {
        throw std::invalid_argument("Invalid repeat or warmup count");
    }
    return o;
}

void put_le(std::ostream& out, std::uint32_t number, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i) {
        out.put(static_cast<char>((number >> (i * 8)) & 0xff));
    }
}

void save_wave(const fs::path& path, std::span<const float> audio) {
    if (audio.empty() || audio.size() > (std::numeric_limits<std::uint32_t>::max() - 36) / 2) {
        throw std::runtime_error("Invalid PCM sample count");
    }
    const auto length = static_cast<std::uint32_t>(audio.size() * 2);
    const auto rate = moss::AudioDecoder::sample_rate;
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write("RIFF", 4);
    put_le(out, length + 36, 4);
    out.write("WAVEfmt ", 8);
    put_le(out, 16, 4);
    put_le(out, 1, 2);
    put_le(out, 1, 2);
    put_le(out, rate, 4);
    put_le(out, rate * 2, 4);
    put_le(out, 2, 2);
    put_le(out, 16, 2);
    out.write("data", 4);
    put_le(out, length, 4);
    const bool nearest = std::fegetround() == FE_TONEAREST;
    std::array<std::uint16_t, 4096> pcm;
    while (!audio.empty()) {
        const auto samples = audio.first(std::min(audio.size(), pcm.size()));
        moss::encode_pcm16le(samples, pcm, nearest);
        out.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(2 * samples.size()));
        audio = audio.subspan(samples.size());
    }
    out.close();
}

void save_codes(const fs::path& path, const moss::GeneratedCodes& result) {
    std::ofstream out(path);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (std::size_t frame = 0; frame < result.frames(); ++frame) {
        out << result.controls[frame];
        for (std::size_t i = 0; i < result.codebooks; ++i) {
            out << '\t' << result.codes[frame * result.codebooks + i];
        }
        out << '\n';
    }
}

void list_speakers(const moss::Tokenizer& tokenizer) {
    for (const auto& speaker : tokenizer.speakers()) {
        std::cout << std::setw(2) << speaker.id << "  " << speaker.name << '\n';
    }
}

void list_emotions() {
    for (std::size_t i = 0; i < emotions.size(); ++i) {
        std::cout << std::setw(2) << i << "  " << emotions[i] << '\n';
    }
}

bool use_native_cpu(RuntimeDevice device) {
    if (device == RuntimeDevice::NativeCpu) return std::getenv("MOSS_CPU_VULKAN") == nullptr;
    if (device == RuntimeDevice::CpuVulkan || device == RuntimeDevice::Gpu) return false;
    // Auto: prefer hardware Vulkan GPU when available, otherwise Native SIMD CPU.
    try {
        const auto devices = moss::Gpu::devices();
        for (const auto& d : devices) {
            if (d.hardware_gpu) return false;
        }
    } catch (...) {
    }
    return true;
}

class Session {
public:
    Session(const Options& options, const moss::Tokenizer& tokenizer)
        : tokenizer_(tokenizer),
          weights_(options.assets / (options.weights == "fp16" ? "tts-f16" : "tts-int8")),
          native_cpu_(use_native_cpu(options.device)) {
        if (native_cpu_) {
            cpu_transformer_ = std::make_unique<moss::CpuTransformer>(weights_);
            if (!options.codes_only) {
                cpu_audio_ = std::make_unique<moss::CpuAudioDecoder>(options.assets);
            }
            std::cout << "CPU engine: Native SIMD (" << moss::cpu::isa_name(moss::cpu::detected_isa())
                      << ", " << moss::cpu::shared_pool().size() << " threads) | transformer weights: "
                      << options.weights << '\n';
        } else {
            const auto pref = options.device == RuntimeDevice::CpuVulkan ? moss::DevicePreference::Cpu
                            : options.device == RuntimeDevice::Gpu ? moss::DevicePreference::Gpu
                                                                   : moss::DevicePreference::Auto;
            gpu_ = std::make_unique<moss::Gpu>(options.shaders, pref);
            transformer_ = std::make_unique<moss::Transformer>(weights_, *gpu_);
            if (!options.codes_only) {
                audio_ = std::make_unique<moss::AudioDecoder>(options.assets, *gpu_);
            }
            std::cout << "Vulkan device: " << gpu_->device_name() << " | transformer weights: " << options.weights
                      << " | tensor-cores: " << (gpu_->supports_coop_mat_f16() ? "on" : "off") << '\n';
        }
    }

    void synthesize(const Options& options, std::string_view text) {
        const bool has_audio = native_cpu_ ? static_cast<bool>(cpu_audio_) : static_cast<bool>(audio_);
        if (has_audio && options.generation.max_frames > moss::AudioDecoder::max_code_frames) {
            throw std::invalid_argument("Waveform synthesis supports up to 1500 generated frames per request");
        }
        const auto prompt = tokenizer_.prompt(text, options.language);
        moss::FrameNotification notification;
        if (!native_cpu_ && audio_ && options.weights == "int8" && options.generation.max_frames >= 8 &&
            gpu_->supports_packed_matrix_tiles()) {
            notification = {moss::AudioDecoder::projection_warmup_frames, [this] { audio_->prewarm_codec_projection(); }};
        }
        for (std::uint32_t i = 0; i < options.repeat + options.warmup; ++i) {
            const auto start = Clock::now();
            const bool released_transformer = std::exchange(release_decoder_weights_, false);
            if (!native_cpu_ && released_transformer) gpu_->retain_resident(weights_.payload(), 0);
            auto result = native_cpu_
                              ? cpu_transformer_->generate(prompt, options.generation)
                              : transformer_->generate(prompt, options.generation, notification);
            const auto generated = Clock::now();
            if (result.frames() == 0) {
                throw std::runtime_error("Model ended without producing audio");
            }
            std::vector<float> waveform;
            if (has_audio) {
                if (native_cpu_) {
                    waveform = cpu_audio_->decode(result.codes, result.frames(), result.codebooks);
                } else {
                    const bool single_render = options.text && !options.warmup && options.repeat == 1;
                    waveform = decode_waveform(result, single_render, released_transformer);
                }
            }
            const auto decoded = Clock::now();
            const double audio_sec = has_audio ? static_cast<double>(waveform.size()) / moss::AudioDecoder::sample_rate
                                               : result.frames() * static_cast<double>(moss::AudioDecoder::samples_per_code_frame) /
                                                     moss::AudioDecoder::sample_rate;
            const double gen_sec = std::chrono::duration<double>(generated - start).count();
            const double dec_sec = std::chrono::duration<double>(decoded - generated).count();
            std::cout << (i < options.warmup ? "Warmup" : "Run") << ' ' << i + 1
                      << ": " << result.frames() << " frames, " << std::fixed << std::setprecision(3)
                      << gen_sec << " s generation, " << dec_sec << " s decode, "
                      << audio_sec / (gen_sec + dec_sec) << "x realtime"
                      << (result.ended ? "\n" : " (frame limit reached)\n");
            if (i + 1 == options.repeat + options.warmup) {
                if (has_audio) {
                    save_wave(options.output, waveform);
                    std::cout << "Wrote " << options.output << '\n';
                }
                if (!options.dump_codes.empty() || options.codes_only) {
                    const auto codes_path = options.dump_codes.empty() ? fs::path("moss-codes.tsv") : options.dump_codes;
                    save_codes(codes_path, result);
                    std::cout << "Wrote " << codes_path << '\n';
                }
            }
        }
    }

private:
    std::vector<float> decode_waveform(const moss::GeneratedCodes& result, bool single_render,
                                       bool released_transformer) {
        const auto decode = [&] { return audio_->decode(result.codes, result.frames(), result.codebooks); };
        if (gpu_->is_cpu()) return decode();
        if (single_render) {
            // One-shot CLI runs never invoke the transformer or codec again. Release
            // transformer weights before codec and codec weights before vocoder.
            transformer_.reset();
            gpu_->clear_resident();
            return audio_->decode(result.codes, result.frames(), result.codebooks, true);
        }
        // Complete GPU decode used up to 2 GiB beyond the live transformer allocations.
        constexpr std::size_t decoder_reserve = std::size_t{2} << 30;
        const bool under_pressure = released_transformer &&
                                    gpu_->device_local_headroom() < decoder_reserve;
        if (!under_pressure) {
            try {
                return decode();
            } catch (const moss::GpuOutOfMemory&) {
                if (gpu_->device_local_headroom() >= decoder_reserve) throw;
            }
        } else if (released_transformer && !single_render) {
            // A previous request encountered memory pressure. Keep the transformer weights that still fit.
            release_decoder_weights_ = true;
            if (!gpu_->retain_resident(weights_.payload(), decoder_reserve)) return decode();
            try {
                return decode();
            } catch (const moss::GpuResourceUnavailable&) {
                // Retry with the entire cache available if the reserve did not cover the real allocation.
            } catch (const moss::GpuAllocationLimit&) {
                // Releasing the remaining allocations also restores available allocation slots.
            }
        }
        gpu_->clear_resident();
        release_decoder_weights_ = !single_render;
        return decode();
    }

    const moss::Tokenizer& tokenizer_;
    moss::TensorStore weights_;
    bool native_cpu_ = false;
    std::unique_ptr<moss::Gpu> gpu_;
    std::unique_ptr<moss::Transformer> transformer_;
    std::unique_ptr<moss::AudioDecoder> audio_;
    std::unique_ptr<moss::CpuTransformer> cpu_transformer_;
    std::unique_ptr<moss::CpuAudioDecoder> cpu_audio_;
    bool release_decoder_weights_ = false;
};

void validate_interactive_options(const Options& options, std::size_t speaker_count) {
    const auto& g = options.generation;
    const auto check_sampling = [](const moss::Sampling& s, std::string_view kind) {
        if (!std::isfinite(s.temperature) || s.temperature < 0.0f ||
            !std::isfinite(s.top_p) || s.top_p <= 0.0f || s.top_p > 1.0f ||
            !std::isfinite(s.repetition_penalty) || s.repetition_penalty <= 0.0f) {
            throw std::invalid_argument(std::string("Invalid ") + std::string(kind) +
                                        " sampling: temperature >= 0, top-p in (0, 1], repetition-penalty > 0");
        }
    };
    if (g.speaker >= speaker_count) {
        throw std::invalid_argument("speaker-id must be in [0, " + std::to_string(speaker_count - 1) + "]");
    }
    if (g.emotion >= emotions.size()) {
        throw std::invalid_argument("style-emotion-id must be in [0, " + std::to_string(emotions.size() - 1) + "]");
    }
    if (!std::isfinite(g.energy) || g.energy < 0.0f || g.energy > 1.0f) {
        throw std::invalid_argument("style-energy must be in [0, 1]");
    }
    if (g.codebooks < 1 || g.codebooks > 32) {
        throw std::invalid_argument("n-vq-for-inference must be in [1, 32]");
    }
    if (g.max_frames == 0 || (!options.codes_only && g.max_frames > moss::AudioDecoder::max_code_frames)) {
        throw std::invalid_argument("max-new-tokens must be in [1, " +
                                    std::to_string(moss::AudioDecoder::max_code_frames) + "]");
    }
    check_sampling(g.audio, "audio");
    check_sampling(g.text, "text");
}

std::string_view trim_ascii(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

void interactive(Session& session, Options options, const moss::Tokenizer& tokenizer) {
    std::cout << "Enter text to speak. Commands: :show, :set OPTION VALUE, :speakers, :emotions, :help, :quit\n";
    const std::size_t speaker_count = tokenizer.speakers().size();
    for (std::string line;;) {
        std::cout << "tts> " << std::flush;
        if (!std::getline(std::cin, line)) {
            return;
        }
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const std::string_view trimmed = trim_ascii(line);
        if (trimmed == ":quit" || trimmed == ":q") {
            return;
        }
        try {
            if (trimmed == ":speakers") {
                list_speakers(tokenizer);
            } else if (trimmed == ":emotions") {
                list_emotions();
            } else if (trimmed == ":help") {
                usage();
            } else if (trimmed == ":show") {
                const auto& g = options.generation;
                std::cout << "Speaker " << g.speaker << " | emotion " << g.emotion << " | energy "
                          << g.energy << " | audio temp=" << g.audio.temperature << " top-p="
                          << g.audio.top_p << " top-k=" << g.audio.top_k << " rep="
                          << g.audio.repetition_penalty << " | text temp=" << g.text.temperature
                          << " | max-frames " << g.max_frames << " | seed " << g.seed
                          << " | language " << options.language << " | " << g.codebooks
                          << " codebooks | output " << options.output << '\n';
            } else if (trimmed.starts_with(":set ")) {
                const std::string_view rest = trim_ascii(trimmed.substr(5));
                const auto next = rest.find_first_of(" \t");
                if (next == std::string_view::npos) {
                    std::cout << "Use :set OPTION VALUE with a synthesis option shown by :help. Omit --.\n";
                } else {
                    const std::string_view flag = rest.substr(0, next);
                    const std::string_view value = trim_ascii(rest.substr(next + 1));
                    Options candidate = options;
                    if (value.empty() || !set_synthesis_option(candidate, flag, value)) {
                        std::cout << "Use :set OPTION VALUE with a synthesis option shown by :help. Omit --.\n";
                    } else {
                        validate_interactive_options(candidate, speaker_count);
                        options = std::move(candidate);
                    }
                }
            } else if (!trimmed.empty()) {
                session.synthesize(options, trimmed);
            }
        } catch (const std::exception& error) {
            std::cerr << "Error: " << error.what() << '\n';
        }
    }
}

int run(std::span<const std::string> args) {
    try {
        auto options = parse(args);
        if (options.help) {
            usage();
            return 0;
        }
        if (options.list_devices) {
            std::cout << "CPU  Native SIMD CPU (" << moss::cpu::isa_name(moss::cpu::detected_isa())
                      << ", " << moss::cpu::shared_pool().size() << " threads)\n";
            for (const auto& device : moss::Gpu::devices()) {
                std::cout << (device.cpu ? "CPU" : device.hardware_gpu ? "GPU" : "Other") << "  "
                          << device.name << '\n';
            }
            return 0;
        }
        const moss::Tokenizer tokenizer(options.assets);
        if (options.list_speakers) {
            list_speakers(tokenizer);
            return 0;
        }
        Session session(options, tokenizer);
        if (options.text.has_value()) {
            session.synthesize(options, *options.text);
        } else {
            interactive(session, std::move(options), tokenizer);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}

}  // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    SetConsoleCP(CP_UTF8);
    SetConsoleOutputCP(CP_UTF8);
    std::vector<std::string> args;
    for (int i = 0; i < argc; ++i) {
        const int size = WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, nullptr, 0, nullptr, nullptr);
        if (size <= 0) {
            std::cerr << "Error: Invalid Unicode command line\n";
            return 1;
        }
        std::string argument(static_cast<std::size_t>(size), '\0');
        WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, argument.data(), size, nullptr, nullptr);
        argument.pop_back();
        args.push_back(std::move(argument));
    }
    return run(args);
}
#else
int main(int argc, char** argv) {
    return run(std::vector<std::string>(argv, argv + argc));
}
#endif
