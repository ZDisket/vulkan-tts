#include "engine.hpp"

#include "cpu_ops.hpp"
#include "pcm16.hpp"

#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace studio {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

const std::vector<std::pair<std::uint32_t, std::string>>& default_speakers_list() {
    static const std::vector<std::pair<std::uint32_t, std::string>> kSpeakers = {
        {0, "Apple Bloom"}, {1, "Applejack"}, {2, "Autumn Blaze"}, {3, "Big Mac"},
        {4, "Cadance"}, {5, "Celestia"}, {6, "Cheerilee"}, {7, "Chrysalis"},
        {8, "Cozy Glow"}, {9, "Diamond Tiara"}, {10, "Discord"}, {11, "Fluttershy"},
        {12, "Goldie Delicious"}, {13, "Granny Smith"}, {14, "Luna"}, {15, "Maud"},
        {16, "Mrs. Cake"}, {17, "Pinkie"}, {18, "Rainbow"}, {19, "Rarity"},
        {20, "Scootaloo"}, {21, "Shining Armor"}, {22, "Spike"}, {23, "Spitfire"},
        {24, "Starlight"}, {25, "Sunburst"}, {26, "Sunset Shimmer"}, {27, "Sweetie Belle"},
        {28, "Thorax"}, {29, "Tirek"}, {30, "Trixie"}, {31, "Twilight"},
        {32, "Zecora"}, {33, "Demo"}, {34, "Engineer"}, {35, "Heavy"},
        {36, "Medic"}, {37, "Merasmus"}, {38, "Pauling"}, {39, "Scout"},
        {40, "Sniper"}, {41, "Soldier"}, {42, "Spy"}, {43, "Announcer"},
    };
    return kSpeakers;
}

std::string native_cpu_label() {
    std::ostringstream oss;
    oss << "Native CPU (" << moss::cpu::isa_name(moss::cpu::detected_isa()) << ", "
        << moss::cpu::shared_pool().size() << " threads)";
    return oss.str();
}

bool has_hardware_gpu() {
    try {
        for (const auto& d : moss::Gpu::devices()) {
            if (d.hardware_gpu) return true;
        }
    } catch (...) {
        return false;
    }
    return false;
}

void put_le(std::ostream& out, std::uint32_t number, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i) {
        out.put(static_cast<char>((number >> (i * 8)) & 0xffu));
    }
}

}  // namespace

ChollimaEngine::ChollimaEngine(fs::path assets_dir, fs::path shaders_dir)
    : assets_dir_(std::move(assets_dir)), shaders_dir_(std::move(shaders_dir)) {}

ChollimaEngine::~ChollimaEngine() {
    shutdown();
}

void ChollimaEngine::shutdown() {
    load_gen_.fetch_add(1);
    if (loader_thread_.joinable()) {
        loader_thread_.join();
    }
    std::lock_guard<std::mutex> lock(synth_mu_);
    gpu_decoder_.reset();
    gpu_talker_.reset();
    gpu_.reset();
    cpu_decoder_.reset();
    cpu_talker_.reset();
    weights_.reset();
    tokenizer_.reset();
    {
        std::lock_guard<std::mutex> sl(status_mu_);
        status_.ready = false;
        status_.starting = false;
    }
}

void ChollimaEngine::start_async(const std::string& device_mode) {
    const auto gen = load_gen_.fetch_add(1) + 1;
    if (loader_thread_.joinable()) {
        loader_thread_.join();
    }
    {
        std::lock_guard<std::mutex> sl(status_mu_);
        status_.ready = false;
        status_.starting = true;
        status_.device_mode = device_mode;
        status_.error.clear();
    }
    loader_thread_ = std::thread([this, device_mode, gen]() {
        load_internal(device_mode, gen);
    });
}

void ChollimaEngine::load_internal(std::string device_mode, std::uint64_t gen_id) {
    std::lock_guard<std::mutex> lock(synth_mu_);
    if (load_gen_.load() != gen_id) return;

    // Release previous in-process models cleanly before loading new device backend
    gpu_decoder_.reset();
    gpu_talker_.reset();
    gpu_.reset();
    cpu_decoder_.reset();
    cpu_talker_.reset();
    weights_.reset();
    tokenizer_.reset();

    try {
        auto tok = std::make_unique<moss::Tokenizer>(assets_dir_);
        auto store = std::make_unique<moss::TensorStore>(assets_dir_ / "qwen3-f16");

        bool use_cpu = (device_mode == "cpu");
        if (device_mode == "auto") {
            use_cpu = !has_hardware_gpu();
        }

        auto load_cpu = [&]() {
            native_cpu_ = true;
            cpu_talker_ = std::make_unique<moss::CpuQwen3Talker>(*store, tok->speakers());
            cpu_decoder_ = std::make_unique<moss::CpuQwen3Decoder>(assets_dir_, moss::Qwen3VocoderMode::IstftNet3);
        };

        if (use_cpu) {
            load_cpu();
        } else {
            try {
                native_cpu_ = false;
                gpu_.emplace(shaders_dir_, moss::DevicePreference::Gpu);
                gpu_talker_ = std::make_unique<moss::Qwen3Talker>(*store, *gpu_, tok->speakers());
                gpu_decoder_ = std::make_unique<moss::Qwen3Decoder>(assets_dir_, *gpu_, moss::Qwen3VocoderMode::IstftNet3);
            } catch (const std::exception& gpu_err) {
                if (device_mode == "gpu") {
                    throw;
                }
                // Automatic graceful fallback to Native SIMD CPU when Vulkan GPU is unavailable
                gpu_decoder_.reset();
                gpu_talker_.reset();
                gpu_.reset();
                load_cpu();
                (void)gpu_err;
            }
        }

        tokenizer_ = std::move(tok);
        weights_ = std::move(store);

        EngineStatus st;
        st.ready = true;
        st.starting = false;
        st.device_mode = device_mode;
        st.weights = "fp16";
        st.device = native_cpu_ ? native_cpu_label() : gpu_->device_name();
        st.tensor_cores = !native_cpu_ && gpu_->supports_coop_mat_f16();
        st.vocoder = std::string(native_cpu_ ? cpu_decoder_->vocoder_name() : gpu_decoder_->vocoder_name());
        st.sample_rate = native_cpu_ ? cpu_decoder_->sample_rate() : gpu_decoder_->sample_rate();

        std::lock_guard<std::mutex> sl(status_mu_);
        status_ = std::move(st);
    } catch (const std::exception& e) {
        gpu_decoder_.reset();
        gpu_talker_.reset();
        gpu_.reset();
        cpu_decoder_.reset();
        cpu_talker_.reset();
        weights_.reset();
        tokenizer_.reset();

        std::lock_guard<std::mutex> sl(status_mu_);
        status_.ready = false;
        status_.starting = false;
        status_.error = e.what();
    }
}

EngineStatus ChollimaEngine::status() const {
    std::lock_guard<std::mutex> sl(status_mu_);
    return status_;
}

std::vector<std::pair<std::uint32_t, std::string>> ChollimaEngine::speakers() const {
    // Try loading directly from speaker_id_map_44.csv if present, else built-in Chollima 44-speaker table
    const auto csv_path = assets_dir_ / "speaker_id_map_44.csv";
    if (fs::exists(csv_path)) {
        std::ifstream in(csv_path);
        std::string line;
        std::vector<std::pair<std::uint32_t, std::string>> out;
        bool header = true;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (header) { header = false; continue; }
            std::vector<std::string> cols;
            std::stringstream ss(line);
            std::string col;
            while (std::getline(ss, col, ',')) cols.push_back(col);
            if (cols.size() >= 3) {
                try {
                    auto sid = static_cast<std::uint32_t>(std::stoul(cols[0]));
                    std::string disp = !cols[2].empty() ? cols[2] : cols[1];
                    out.emplace_back(sid, std::move(disp));
                } catch (...) {}
            }
        }
        if (!out.empty()) {
            std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            return out;
        }
    }
    return default_speakers_list();
}

std::vector<std::string> ChollimaEngine::emotions() const {
    std::vector<std::string> out;
    for (auto sv : moss::Qwen3Talker::supported_emotions()) {
        out.emplace_back(sv);
    }
    return out;
}

SynthOutput ChollimaEngine::synthesize(const SynthParams& p) {
    std::lock_guard<std::mutex> lock(synth_mu_);
    if (!tokenizer_ || (!gpu_talker_ && !cpu_talker_)) {
        throw std::runtime_error("Chollima FP16 engine is not loaded yet");
    }

    moss::Qwen3GenerationOptions opt;
    opt.speaker_id = p.speaker_id;
    opt.emotion_id = p.emotion_id;
    opt.energy = std::clamp(p.energy, 0.0f, 1.0f);
    opt.style_strength = std::clamp(p.style_strength, 0.0f, 3.0f);
    opt.max_frames = std::clamp(p.max_frames, 16u, 1500u);
    opt.seed = p.seed;
    opt.talker = moss::Sampling{p.temperature, p.top_p, p.top_k, p.repetition_penalty};
    opt.subtalker = moss::Sampling{p.subtalker_temperature, p.subtalker_top_p, p.subtalker_top_k, 1.0f};

    const auto tokens = tokenizer_->encode(p.text);
    const auto t0 = Clock::now();
    const auto result = native_cpu_
        ? cpu_talker_->generate(tokens, opt)
        : gpu_talker_->generate(tokens, opt);
    const auto t1 = Clock::now();
    if (result.frames() == 0) {
        throw std::runtime_error("Model ended without producing audio frames");
    }

    std::vector<float> wav = native_cpu_
        ? cpu_decoder_->decode(result.codes, result.frames())
        : gpu_decoder_->decode(result.codes, result.frames());
    const auto t2 = Clock::now();

    const std::uint32_t sr = native_cpu_ ? cpu_decoder_->sample_rate() : gpu_decoder_->sample_rate();
    const std::uint32_t spf = native_cpu_ ? cpu_decoder_->samples_per_frame() : gpu_decoder_->samples_per_frame();
    const double audio_sec = static_cast<double>(result.frames() * spf) / static_cast<double>(sr);
    const double gen_sec = std::chrono::duration<double>(t1 - t0).count();
    const double dec_sec = std::chrono::duration<double>(t2 - t1).count();

    SynthOutput out;
    out.pcm = std::move(wav);
    out.sample_rate = sr;
    out.frames = result.frames();
    out.duration = audio_sec;
    out.gen_sec = gen_sec;
    out.dec_sec = dec_sec;
    out.rtf = audio_sec / std::max(1e-6, gen_sec + dec_sec);
    out.ended = result.ended;
    out.speaker_name = native_cpu_ ? cpu_talker_->speaker_name(p.speaker_id) : gpu_talker_->speaker_name(p.speaker_id);
    const auto emos = moss::Qwen3Talker::supported_emotions();
    out.emotion_name = (p.emotion_id < emos.size()) ? std::string(emos[p.emotion_id]) : "Neutral";
    return out;
}

void ChollimaEngine::save_wav_pcm16(const fs::path& path,
                                    const std::vector<float>& pcm,
                                    std::uint32_t sample_rate) {
    const auto length = static_cast<std::uint32_t>(pcm.size() * 2);
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write("RIFF", 4);
    put_le(out, length + 36, 4);
    out.write("WAVEfmt ", 8);
    put_le(out, 16, 4);
    put_le(out, 1, 2);
    put_le(out, 1, 2);
    put_le(out, sample_rate, 4);
    put_le(out, sample_rate * 2, 4);
    put_le(out, 2, 2);
    put_le(out, 16, 2);
    out.write("data", 4);
    put_le(out, length, 4);

    const bool nearest = std::fegetround() == FE_TONEAREST;
    std::array<std::uint16_t, 4096> buf;
    std::span<const float> rem(pcm.data(), pcm.size());
    while (!rem.empty()) {
        const auto chunk = rem.first(std::min(rem.size(), buf.size()));
        moss::encode_pcm16le(chunk, buf, nearest);
        out.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(2 * chunk.size()));
        rem = rem.subspan(chunk.size());
    }
}

}  // namespace studio
