#include "assets.hpp"
#include "cpu_ops.hpp"
#include "gpu.hpp"
#include "pcm16.hpp"
#include "qwen3_cpu_decoder.hpp"
#include "qwen3_cpu_talker.hpp"
#include "qwen3_decoder.hpp"
#include "qwen3_talker.hpp"

#include <algorithm>
#include <array>
#include <cfenv>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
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

enum class RuntimeDevice { Auto, Gpu, NativeCpu, CpuVulkan };

struct Options {
    moss::Qwen3GenerationOptions generation;
    RuntimeDevice device = RuntimeDevice::Auto;
    moss::Qwen3VocoderMode vocoder = moss::Qwen3VocoderMode::Auto;
    fs::path assets;
    fs::path shaders;
    fs::path output = "qwen3.wav";
    fs::path dump_codes;
    fs::path decode_codes;
    std::optional<std::string> text;
    std::string weights = "fp16";
    bool help = false;
    bool list_speakers = false;
    bool list_emotions = false;
    bool list_devices = false;
    bool codes_only = false;
    bool serve_jsonl = false;
    std::uint32_t repeat = 1;
    std::uint32_t warmup = 0;
};

void usage() {
    std::cout <<
        "Qwen3-TTS-12Hz-0.6B Vulkan / Native CPU Runtime\n"
        "  qwen3-tts --text \"Hello there.\" --output speech.wav\n"
        "  qwen3-tts                         Start the persistent interactive console\n"
        "  qwen3-tts --serve-jsonl           Persistent JSON-lines synthesis worker\n"
        "  qwen3-tts --list-devices | --list-speakers | --list-emotions\n\n"
        "  --assets DIR                      Exported assets directory\n"
        "  --shaders DIR                     Precompiled SPIR-V shaders\n"
        "  --device auto|gpu|cpu|cpu-vulkan  Compute backend (cpu = native SIMD CPU)\n"
        "  --vocoder auto|istftnet3|bigvgan  Vocoder backend (auto uses 48kHz iSTFTNet3 if present)\n"
        "  --weights fp16|int8               Talker & Code Predictor weight precision\n"
        "  --speaker NAME|ID                 Speaker name or ID\n"
        "  --speaker-id ID                   Numeric speaker ID\n"
        "  --emotion NAME|ID                 Emotion name or ID (0..10 for conditioned models)\n"
        "  --style-emotion-id ID             Alias for --emotion\n"
        "  --energy [0,1]                    Continuous style energy (default: 0.734)\n"
        "  --style-energy [0,1]              Alias for --energy\n"
        "  --style-strength N                Emotion/style multiplier (default: 1.0)\n"
        "  --language NAME                   Language (default: english)\n"
        "  --temperature N --top-p P --top-k K --repetition-penalty N\n"
        "  --subtalker-temperature N --subtalker-top-p P --subtalker-top-k K\n"
        "  --max-new-tokens N --seed N --warmup N --repeat N\n"
        "  --dump-codes FILE --decode-codes FILE --codes-only\n";
}

bool should_use_native_cpu(RuntimeDevice device) {
    if (device == RuntimeDevice::NativeCpu) return true;
    if (device == RuntimeDevice::Gpu || device == RuntimeDevice::CpuVulkan) return false;
    try {
        for (const auto& d : moss::Gpu::devices()) {
            if (d.hardware_gpu) return false;
        }
    } catch (...) {
        return true;
    }
    return true;
}

moss::DevicePreference to_vulkan_device(RuntimeDevice device) {
    if (device == RuntimeDevice::Gpu) return moss::DevicePreference::Gpu;
    if (device == RuntimeDevice::CpuVulkan) return moss::DevicePreference::Cpu;
    return moss::DevicePreference::Auto;
}

std::string native_cpu_label() {
    std::ostringstream oss;
    oss << "Native CPU (" << moss::cpu::isa_name(moss::cpu::detected_isa()) << ", "
        << moss::cpu::shared_pool().size() << " threads)";
    return oss.str();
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
    if (!error) return path;
#endif
    return fs::absolute(utf8_path(invocation));
}

bool set_option(Options& o, std::string_view flag, std::string_view value) {
    if (flag == "speaker") {
        o.generation.speaker = value;
        o.generation.speaker_id.reset();
    } else if (flag == "speaker-id") {
        o.generation.speaker_id = parse_number<std::uint32_t>(value, flag);
        o.generation.speaker.clear();
    } else if (flag == "emotion" || flag == "style-emotion-id") {
        o.generation.emotion_id = moss::Qwen3Talker::emotion_id(value);
    } else if (flag == "energy" || flag == "style-energy") {
        o.generation.energy = parse_number<float>(value, flag);
    } else if (flag == "style-strength") {
        o.generation.style_strength = parse_number<float>(value, flag);
    } else if (flag == "language") {
        o.generation.language = value;
    } else if (flag == "temperature") {
        o.generation.talker.temperature = parse_number<float>(value, flag);
    } else if (flag == "top-p") {
        o.generation.talker.top_p = parse_number<float>(value, flag);
    } else if (flag == "top-k") {
        o.generation.talker.top_k = parse_number<std::uint32_t>(value, flag);
    } else if (flag == "repetition-penalty") {
        o.generation.talker.repetition_penalty = parse_number<float>(value, flag);
    } else if (flag == "subtalker-temperature") {
        o.generation.subtalker.temperature = parse_number<float>(value, flag);
    } else if (flag == "subtalker-top-p") {
        o.generation.subtalker.top_p = parse_number<float>(value, flag);
    } else if (flag == "subtalker-top-k") {
        o.generation.subtalker.top_k = parse_number<std::uint32_t>(value, flag);
    } else if (flag == "max-new-tokens" || flag == "max-frames") {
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

Options parse(std::span<const std::string> args) {
    Options o;
    const auto exe_dir = executable_path(args.front()).parent_path();
    o.assets = fs::exists(exe_dir / "assets" / "tokenizer.bin") ? exe_dir / "assets"
              : fs::exists(exe_dir.parent_path() / "assets" / "tokenizer.bin") ? exe_dir.parent_path() / "assets"
              : fs::path("assets");
    o.shaders = exe_dir / "shaders";
    for (std::size_t i = 1; i < args.size(); ++i) {
        const std::string_view flag = args[i];
        if (flag == "--help" || flag == "-h") {
            o.help = true;
        } else if (flag == "--list-speakers") {
            o.list_speakers = true;
        } else if (flag == "--list-emotions") {
            o.list_emotions = true;
        } else if (flag == "--list-devices") {
            o.list_devices = true;
        } else if (flag == "--codes-only") {
            o.codes_only = true;
        } else if (flag == "--serve-jsonl") {
            o.serve_jsonl = true;
        } else {
            if (!flag.starts_with("--") || i + 1 == args.size()) {
                throw std::invalid_argument("Expected option and value near " + std::string(flag));
            }
            const std::string_view value = args[++i];
            if (flag == "--text") {
                o.text = value;
            } else if (flag == "--assets") {
                o.assets = utf8_path(value);
            } else if (flag == "--shaders") {
                o.shaders = utf8_path(value);
            } else if (flag == "--dump-codes") {
                o.dump_codes = utf8_path(value);
            } else if (flag == "--decode-codes") {
                o.decode_codes = utf8_path(value);
            } else if (flag == "--device") {
                if (value == "auto") o.device = RuntimeDevice::Auto;
                else if (value == "gpu") o.device = RuntimeDevice::Gpu;
                else if (value == "cpu") o.device = RuntimeDevice::NativeCpu;
                else if (value == "cpu-vulkan") o.device = RuntimeDevice::CpuVulkan;
                else throw std::invalid_argument("Device must be auto, gpu, cpu, or cpu-vulkan");
            } else if (flag == "--vocoder") {
                if (value == "auto") o.vocoder = moss::Qwen3VocoderMode::Auto;
                else if (value == "istftnet3" || value == "istftnet2" || value == "istft") o.vocoder = moss::Qwen3VocoderMode::IstftNet3;
                else if (value == "bigvgan") o.vocoder = moss::Qwen3VocoderMode::BigVgan;
                else throw std::invalid_argument("Vocoder must be auto, istftnet3, or bigvgan");
            } else if (flag == "--weights") {
                if (value != "fp16" && value != "int8") throw std::invalid_argument("Weights must be fp16 or int8");
                o.weights = value;
            } else if (flag == "--repeat") {
                o.repeat = parse_number<std::uint32_t>(value, flag);
            } else if (flag == "--warmup") {
                o.warmup = parse_number<std::uint32_t>(value, flag);
            } else if (!set_option(o, flag.substr(2), value)) {
                throw std::invalid_argument("Unknown option " + std::string(flag));
            }
        }
    }
    return o;
}

void put_le(std::ostream& out, std::uint32_t number, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i) out.put(static_cast<char>((number >> (i * 8)) & 0xff));
}

void save_wave(const fs::path& path, std::span<const float> audio, std::uint32_t rate) {
    const auto length = static_cast<std::uint32_t>(audio.size() * 2);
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
}

void save_codes(const fs::path& path, const moss::Qwen3Codes& result) {
    std::ofstream out(path);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (std::size_t f = 0; f < result.frames(); ++f) {
        for (std::size_t q = 0; q < moss::Qwen3Codes::codebooks; ++q) {
            if (q) out << '\t';
            out << result.codes[f * moss::Qwen3Codes::codebooks + q];
        }
        out << '\n';
    }
}

moss::Qwen3Codes load_codes(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open codes file " + path.string());
    moss::Qwen3Codes out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::int32_t v = 0;
        std::size_t cnt = 0;
        while (iss >> v) {
            out.codes.push_back(v);
            ++cnt;
        }
        if (cnt != moss::Qwen3Codes::codebooks) {
            throw std::runtime_error("Expected 16 codebooks per row in " + path.string());
        }
    }
    return out;
}

std::string_view trim_ascii(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

struct SynthStats {
    std::size_t frames = 0;
    double audio_sec = 0.0;
    double gen_sec = 0.0;
    double dec_sec = 0.0;
    bool ended = false;
};

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    out.push_back('"');
    return out;
}

void append_utf8_cp(std::string& out, std::uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
        out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
}

std::vector<std::pair<std::string, std::string>> parse_flat_json_object(std::string_view line) {
    std::size_t i = 0;
    const auto skip_ws = [&] {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r' || line[i] == '\n')) ++i;
    };
    const auto parse_string = [&]() -> std::string {
        if (i >= line.size() || line[i] != '"') throw std::invalid_argument("Expected JSON string");
        ++i;
        std::string out;
        while (i < line.size()) {
            const char c = line[i++];
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (i >= line.size()) throw std::invalid_argument("Unterminated JSON escape");
            const char e = line[i++];
            switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                if (i + 4 > line.size()) throw std::invalid_argument("Invalid \\u escape");
                std::uint32_t cp = 0;
                const auto r = std::from_chars(line.data() + i, line.data() + i + 4, cp, 16);
                if (r.ec != std::errc{} || r.ptr != line.data() + i + 4) {
                    throw std::invalid_argument("Invalid hex in \\u escape");
                }
                i += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= line.size() && line[i] == '\\' && line[i + 1] == 'u') {
                    std::uint32_t low = 0;
                    const auto r2 = std::from_chars(line.data() + i + 2, line.data() + i + 6, low, 16);
                    if (r2.ec == std::errc{} && r2.ptr == line.data() + i + 6 && low >= 0xDC00 && low <= 0xDFFF) {
                        i += 6;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                    }
                }
                append_utf8_cp(out, cp);
                break;
            }
            default: throw std::invalid_argument("Unsupported JSON escape");
            }
        }
        throw std::invalid_argument("Unterminated JSON string");
    };

    skip_ws();
    if (i >= line.size() || line[i] != '{') throw std::invalid_argument("Expected JSON object");
    ++i;
    std::vector<std::pair<std::string, std::string>> fields;
    skip_ws();
    if (i < line.size() && line[i] == '}') return fields;
    while (i < line.size()) {
        skip_ws();
        std::string key = parse_string();
        skip_ws();
        if (i >= line.size() || line[i] != ':') throw std::invalid_argument("Expected ':' in JSON object");
        ++i;
        skip_ws();
        std::string val;
        if (i < line.size() && line[i] == '"') {
            val = parse_string();
        } else {
            const std::size_t start = i;
            while (i < line.size() && line[i] != ',' && line[i] != '}' &&
                   line[i] != ' ' && line[i] != '\t' && line[i] != '\r' && line[i] != '\n') {
                ++i;
            }
            val = std::string(line.substr(start, i - start));
        }
        fields.emplace_back(std::move(key), std::move(val));
        skip_ws();
        if (i < line.size() && line[i] == ',') {
            ++i;
            continue;
        }
        if (i < line.size() && line[i] == '}') {
            ++i;
            break;
        }
        throw std::invalid_argument("Malformed JSON object");
    }
    return fields;
}

class Session {
public:
    Session(const Options& options, const moss::Tokenizer& tokenizer)
        : tokenizer_(tokenizer),
          weights_(options.assets / (options.weights == "fp16" ? "qwen3-f16" : "qwen3-int8")),
          native_cpu_(should_use_native_cpu(options.device)) {
        const std::string_view model_label =
            weights_.at("talker.model.codec_embedding.weight").shape.at(1) >= 2048u
                ? "Qwen3-TTS-12Hz-1.7B"
                : "Qwen3-TTS-12Hz-0.6B";
        if (native_cpu_) {
            cpu_talker_ = std::make_unique<moss::CpuQwen3Talker>(weights_, tokenizer.speakers());
            if (!options.codes_only) {
                cpu_decoder_ = std::make_unique<moss::CpuQwen3Decoder>(options.assets, options.vocoder);
            }
            if (!options.serve_jsonl) {
                std::cout << "CPU device: " << device_name()
                          << " | model: " << model_label
                          << (is_conditioned() ? " (conditioned)" : "")
                          << " | weights: " << options.weights
                          << " | vocoder: " << vocoder_name() << '\n';
            }
        } else {
            gpu_.emplace(options.shaders, to_vulkan_device(options.device));
            gpu_talker_ = std::make_unique<moss::Qwen3Talker>(weights_, *gpu_, tokenizer.speakers());
            if (!options.codes_only) {
                gpu_decoder_ = std::make_unique<moss::Qwen3Decoder>(options.assets, *gpu_, options.vocoder);
            }
            if (!options.serve_jsonl) {
                std::cout << "Vulkan device: " << gpu_->device_name()
                          << " | model: " << model_label
                          << (is_conditioned() ? " (conditioned)" : "")
                          << " | weights: " << options.weights
                          << " | vocoder: " << vocoder_name()
                          << " | tensor-cores: " << (gpu_->supports_coop_mat_f16() ? "on" : "off") << '\n';
            }
        }
    }

    std::uint32_t sample_rate() const noexcept {
        if (cpu_decoder_) return cpu_decoder_->sample_rate();
        if (gpu_decoder_) return gpu_decoder_->sample_rate();
        return 24000u;
    }
    std::uint32_t samples_per_frame() const noexcept {
        if (cpu_decoder_) return cpu_decoder_->samples_per_frame();
        if (gpu_decoder_) return gpu_decoder_->samples_per_frame();
        return 1920u;
    }
    std::string_view vocoder_name() const noexcept {
        if (cpu_decoder_) return cpu_decoder_->vocoder_name();
        if (gpu_decoder_) return gpu_decoder_->vocoder_name();
        return "none";
    }

    std::string device_name() const {
        return native_cpu_ ? native_cpu_label() : gpu_->device_name();
    }
    bool tensor_cores() const {
        return !native_cpu_ && gpu_->supports_coop_mat_f16();
    }
    bool is_conditioned() const noexcept {
        return native_cpu_ ? cpu_talker_->is_conditioned() : gpu_talker_->is_conditioned();
    }
    std::uint32_t num_speakers() const noexcept {
        return native_cpu_ ? cpu_talker_->num_speakers() : gpu_talker_->num_speakers();
    }
    std::uint32_t num_emotions() const noexcept {
        return native_cpu_ ? cpu_talker_->num_emotions() : gpu_talker_->num_emotions();
    }
    std::uint32_t resolve_speaker_id(std::string_view name) const {
        return native_cpu_ ? cpu_talker_->resolve_speaker_id(name) : gpu_talker_->resolve_speaker_id(name);
    }
    std::string speaker_name(std::uint32_t id) const {
        return native_cpu_ ? cpu_talker_->speaker_name(id) : gpu_talker_->speaker_name(id);
    }

    SynthStats synthesize(const Options& options, std::string_view text, bool quiet = false) {
        const auto text_tokens = tokenizer_.encode(text);
        const bool single_render = options.text && !options.warmup && options.repeat == 1 && !options.serve_jsonl;
        SynthStats stats{};
        for (std::uint32_t i = 0; i < options.warmup + options.repeat; ++i) {
            const auto t0 = Clock::now();
            const auto result = native_cpu_
                ? cpu_talker_->generate(text_tokens, options.generation)
                : gpu_talker_->generate(text_tokens, options.generation);
            const auto t1 = Clock::now();
            if (result.frames() == 0) throw std::runtime_error("Model ended without producing audio");

            std::vector<float> wav;
            if (native_cpu_) {
                if (cpu_decoder_) {
                    wav = cpu_decoder_->decode(result.codes, result.frames());
                }
            } else if (gpu_decoder_) {
                if (single_render && !gpu_->is_cpu()) {
                    gpu_talker_->release_device_state();
                    gpu_talker_.reset();
                    gpu_->clear_resident();
                }
                wav = gpu_decoder_->decode(result.codes, result.frames());
            }
            const auto t2 = Clock::now();
            const double audio_sec = static_cast<double>(result.frames() * samples_per_frame()) /
                                     static_cast<double>(sample_rate());
            const double gen_sec = std::chrono::duration<double>(t1 - t0).count();
            const double dec_sec = std::chrono::duration<double>(t2 - t1).count();
            stats = SynthStats{result.frames(), audio_sec, gen_sec, dec_sec, result.ended};
            if (!quiet) {
                std::cout << (i < options.warmup ? "Warmup" : "Run") << ' ' << (i + 1)
                          << ": " << result.frames() << " frames (" << std::fixed << std::setprecision(2) << audio_sec << " s), "
                          << std::setprecision(3) << gen_sec << " s generation, " << dec_sec << " s decode, "
                          << audio_sec / (gen_sec + dec_sec) << "x realtime"
                          << (result.ended ? "\n" : " (frame limit reached)\n");
            }
            if (i + 1 == options.warmup + options.repeat) {
                if (cpu_decoder_ || gpu_decoder_) {
                    save_wave(options.output, wav, sample_rate());
                    if (!quiet) std::cout << "Wrote " << options.output << '\n';
                }
                if (!options.dump_codes.empty() || options.codes_only) {
                    const auto path = options.dump_codes.empty() ? fs::path("qwen3-codes.tsv") : options.dump_codes;
                    save_codes(path, result);
                    if (!quiet) std::cout << "Wrote " << path << '\n';
                }
            }
        }
        return stats;
    }

private:
    const moss::Tokenizer& tokenizer_;
    moss::TensorStore weights_;
    bool native_cpu_ = false;
    std::optional<moss::Gpu> gpu_;
    std::unique_ptr<moss::Qwen3Talker> gpu_talker_;
    std::unique_ptr<moss::CpuQwen3Talker> cpu_talker_;
    std::unique_ptr<moss::Qwen3Decoder> gpu_decoder_;
    std::unique_ptr<moss::CpuQwen3Decoder> cpu_decoder_;
};

void print_speakers(const moss::Tokenizer* tokenizer, const Session* session) {
    if (tokenizer && !tokenizer->speakers().empty()) {
        for (const auto& s : tokenizer->speakers()) {
            std::cout << s.id << "\t" << s.name << '\n';
        }
        return;
    }
    if (session && session->is_conditioned()) {
        for (std::uint32_t i = 0; i < session->num_speakers(); ++i) {
            std::cout << i << "\t" << session->speaker_name(i) << '\n';
        }
        return;
    }
    for (auto s : moss::Qwen3Talker::supported_speakers()) {
        std::cout << s << " (id " << moss::Qwen3Talker::speaker_id(s) << ")\n";
    }
}

void print_emotions() {
    const auto emos = moss::Qwen3Talker::supported_emotions();
    for (std::size_t i = 0; i < emos.size(); ++i) {
        std::cout << i << "\t" << emos[i] << '\n';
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
            std::cout << "CPU  " << native_cpu_label() << '\n';
            try {
                for (const auto& d : moss::Gpu::devices()) {
                    std::cout << (d.cpu ? "VulkanCPU" : d.hardware_gpu ? "GPU" : "Other") << "  " << d.name << '\n';
                }
            } catch (...) {
            }
            return 0;
        }
        if (options.list_emotions) {
            print_emotions();
            return 0;
        }
        if (options.list_speakers) {
            if (fs::exists(options.assets / "tokenizer.bin")) {
                const moss::Tokenizer tok(options.assets);
                print_speakers(&tok, nullptr);
            } else {
                print_speakers(nullptr, nullptr);
            }
            return 0;
        }
        if (!options.decode_codes.empty()) {
            const auto codes = load_codes(options.decode_codes);
            std::vector<float> wav;
            std::uint32_t out_rate = 24000u;
            if (should_use_native_cpu(options.device)) {
                moss::CpuQwen3Decoder dec(options.assets, options.vocoder);
                out_rate = dec.sample_rate();
                std::cout << "CPU device: " << native_cpu_label()
                          << " | vocoder: " << dec.vocoder_name() << '\n';
                for (std::uint32_t i = 0; i < options.warmup + options.repeat; ++i) {
                    const auto t0 = Clock::now();
                    wav = dec.decode(codes.codes, codes.frames());
                    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
                    const double audio_sec = static_cast<double>(codes.frames() * dec.samples_per_frame()) /
                                             static_cast<double>(dec.sample_rate());
                    std::cout << (i < options.warmup ? "Warmup" : "Run") << ' ' << (i + 1)
                              << ": Decoded " << codes.frames() << " frames (" << std::fixed << std::setprecision(2)
                              << audio_sec << " s) in " << std::setprecision(3) << sec << " s ("
                              << std::setprecision(1) << (audio_sec / sec) << "x RT)\n";
                }
            } else {
                moss::Gpu gpu(options.shaders, to_vulkan_device(options.device));
                moss::Qwen3Decoder dec(options.assets, gpu, options.vocoder);
                out_rate = dec.sample_rate();
                std::cout << "Vulkan device: " << gpu.device_name()
                          << " | vocoder: " << dec.vocoder_name()
                          << " | tensor-cores: " << (gpu.supports_coop_mat_f16() ? "on" : "off") << '\n';
                for (std::uint32_t i = 0; i < options.warmup + options.repeat; ++i) {
                    const auto t0 = Clock::now();
                    wav = dec.decode(codes.codes, codes.frames());
                    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
                    const double audio_sec = static_cast<double>(codes.frames() * dec.samples_per_frame()) /
                                             static_cast<double>(dec.sample_rate());
                    std::cout << (i < options.warmup ? "Warmup" : "Run") << ' ' << (i + 1)
                              << ": Decoded " << codes.frames() << " frames (" << std::fixed << std::setprecision(2)
                              << audio_sec << " s) in " << std::setprecision(3) << sec << " s ("
                              << std::setprecision(1) << (audio_sec / sec) << "x RT)\n";
                }
            }
            save_wave(options.output, wav, out_rate);
            std::cout << "Wrote " << options.output << '\n';
            return 0;
        }
        const moss::Tokenizer tokenizer(options.assets);
        Session session(options, tokenizer);
        if (options.generation.speaker.empty() && !options.generation.speaker_id.has_value()) {
            if (session.is_conditioned()) {
                options.generation.speaker_id = 0u;
            } else {
                options.generation.speaker = "ryan";
            }
        }
        if (options.serve_jsonl) {
            std::cout << "{\"ready\":true,\"device\":" << json_escape(session.device_name())
                      << ",\"conditioned\":" << (session.is_conditioned() ? "true" : "false")
                      << ",\"weights\":" << json_escape(options.weights)
                      << ",\"vocoder\":" << json_escape(session.vocoder_name())
                      << ",\"sample_rate\":" << session.sample_rate()
                      << ",\"tensor_cores\":" << (session.tensor_cores() ? "true" : "false")
                      << ",\"num_speakers\":" << session.num_speakers()
                      << ",\"num_emotions\":" << session.num_emotions()
                      << "}\n" << std::flush;
            for (std::string line; std::getline(std::cin, line);) {
                const auto trimmed = trim_ascii(line);
                if (trimmed.empty()) continue;
                try {
                    const auto fields = parse_flat_json_object(trimmed);
                    Options req = options;
                    req.text.reset();
                    req.dump_codes.clear();
                    req.warmup = 0;
                    req.repeat = 1;
                    bool quit = false;
                    std::string text;
                    for (const auto& [k, v] : fields) {
                        if (k == "command" && (v == "quit" || v == "exit")) {
                            quit = true;
                        } else if (k == "text") {
                            text = v;
                        } else if (k == "speaker") {
                            set_option(req, "speaker", v);
                        } else if (k == "speaker_id") {
                            set_option(req, "speaker-id", v);
                        } else if (k == "emotion" || k == "emotion_id") {
                            set_option(req, "emotion", v);
                        } else if (k == "energy") {
                            set_option(req, "energy", v);
                        } else if (k == "style_strength") {
                            set_option(req, "style-strength", v);
                        } else if (k == "language") {
                            set_option(req, "language", v);
                        } else if (k == "temperature") {
                            set_option(req, "temperature", v);
                        } else if (k == "top_p") {
                            set_option(req, "top-p", v);
                        } else if (k == "top_k") {
                            set_option(req, "top-k", v);
                        } else if (k == "repetition_penalty") {
                            set_option(req, "repetition-penalty", v);
                        } else if (k == "subtalker_temperature") {
                            set_option(req, "subtalker-temperature", v);
                        } else if (k == "subtalker_top_p") {
                            set_option(req, "subtalker-top-p", v);
                        } else if (k == "subtalker_top_k") {
                            set_option(req, "subtalker-top-k", v);
                        } else if (k == "max_frames" || k == "max_new_tokens") {
                            set_option(req, "max-new-tokens", v);
                        } else if (k == "seed") {
                            set_option(req, "seed", v);
                        } else if (k == "output") {
                            set_option(req, "output", v);
                        } else if (k == "dump_codes") {
                            req.dump_codes = utf8_path(v);
                        }
                    }
                    if (quit) {
                        std::cout << "{\"ok\":true,\"quit\":true}\n" << std::flush;
                        break;
                    }
                    if (text.empty()) {
                        throw std::invalid_argument("Missing non-empty 'text' field");
                    }
                    const std::uint32_t spk_id = req.generation.speaker_id.has_value()
                                                     ? *req.generation.speaker_id
                                                     : session.resolve_speaker_id(req.generation.speaker);
                    const auto emos = moss::Qwen3Talker::supported_emotions();
                    const std::string_view emo_name =
                        req.generation.emotion_id < emos.size() ? emos[req.generation.emotion_id] : "Unknown";
                    const auto stats = session.synthesize(req, text, true);
                    const double total_sec = std::max(stats.gen_sec + stats.dec_sec, 1e-9);
                    std::ostringstream oss;
                    oss << std::fixed << std::setprecision(4)
                        << "{\"ok\":true,\"output\":" << json_escape(req.output.string())
                        << ",\"frames\":" << stats.frames
                        << ",\"audio_sec\":" << stats.audio_sec
                        << ",\"gen_sec\":" << stats.gen_sec
                        << ",\"dec_sec\":" << stats.dec_sec
                        << ",\"rtf\":" << (stats.audio_sec / total_sec)
                        << ",\"ended\":" << (stats.ended ? "true" : "false")
                        << ",\"speaker_id\":" << spk_id
                        << ",\"speaker\":" << json_escape(session.speaker_name(spk_id))
                        << ",\"emotion_id\":" << req.generation.emotion_id
                        << ",\"emotion\":" << json_escape(emo_name)
                        << ",\"energy\":" << req.generation.energy
                        << ",\"seed\":" << req.generation.seed
                        << ",\"vocoder\":" << json_escape(session.vocoder_name())
                        << ",\"sample_rate\":" << session.sample_rate()
                        << "}\n";
                    std::cout << oss.str() << std::flush;
                } catch (const std::exception& err) {
                    std::cout << "{\"ok\":false,\"error\":" << json_escape(err.what()) << "}\n" << std::flush;
                }
            }
            return 0;
        }
        if (options.text.has_value()) {
            session.synthesize(options, *options.text);
        } else {
            std::cout << "Enter text to speak. Commands: :show, :set OPTION VALUE, :speakers, :emotions, :help, :quit\n";
            for (std::string line;;) {
                std::cout << "qwen3> " << std::flush;
                if (!std::getline(std::cin, line)) break;
                const auto trimmed = trim_ascii(line);
                if (trimmed == ":quit" || trimmed == ":q") break;
                try {
                    if (trimmed == ":help") {
                        usage();
                    } else if (trimmed == ":speakers") {
                        print_speakers(&tokenizer, &session);
                    } else if (trimmed == ":emotions") {
                        print_emotions();
                    } else if (trimmed == ":show") {
                        const auto& g = options.generation;
                        const std::uint32_t spk_id = g.speaker_id.has_value()
                                                         ? *g.speaker_id
                                                         : session.resolve_speaker_id(g.speaker);
                        const auto emos = moss::Qwen3Talker::supported_emotions();
                        const std::string_view emo_name = g.emotion_id < emos.size() ? emos[g.emotion_id] : "Unknown";
                        std::cout << "Speaker " << session.speaker_name(spk_id) << " (id " << spk_id << ")"
                                  << " | emotion " << emo_name << " (id " << g.emotion_id << ")"
                                  << " | energy=" << g.energy << " strength=" << g.style_strength
                                  << " | language " << g.language
                                  << " | temp=" << g.talker.temperature << " top-p=" << g.talker.top_p
                                  << " top-k=" << g.talker.top_k << " rep=" << g.talker.repetition_penalty
                                  << " | sub-temp=" << g.subtalker.temperature
                                  << " | max-frames " << g.max_frames << " | seed " << g.seed
                                  << " | output " << options.output << '\n';
                    } else if (trimmed.starts_with(":set ")) {
                        const auto rest = trim_ascii(trimmed.substr(5));
                        const auto sp = rest.find_first_of(" \t");
                        if (sp == std::string_view::npos) {
                            std::cout << "Use :set OPTION VALUE\n";
                        } else {
                            Options cand = options;
                            const auto flag = rest.substr(0, sp);
                            const auto val = trim_ascii(rest.substr(sp + 1));
                            if (val.empty() || !set_option(cand, flag, val)) {
                                std::cout << "Unknown option: " << flag << '\n';
                            } else {
                                if (cand.generation.speaker_id.has_value()) {
                                    if (session.is_conditioned() &&
                                        *cand.generation.speaker_id >= session.num_speakers()) {
                                        throw std::invalid_argument("Speaker ID out of range");
                                    }
                                } else {
                                    (void)session.resolve_speaker_id(cand.generation.speaker);
                                }
                                (void)moss::Qwen3Talker::language_id(cand.generation.language, cand.generation.speaker);
                                options = std::move(cand);
                            }
                        }
                    } else if (!trimmed.empty()) {
                        session.synthesize(options, trimmed);
                    }
                } catch (const std::exception& err) {
                    std::cerr << "Error: " << err.what() << '\n';
                }
            }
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
        if (size <= 0) return 1;
        std::string arg(static_cast<std::size_t>(size), '\0');
        WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, arg.data(), size, nullptr, nullptr);
        arg.pop_back();
        args.push_back(std::move(arg));
    }
    return run(args);
}
#else
int main(int argc, char** argv) {
    return run(std::vector<std::string>(argv, argv + argc));
}
#endif
