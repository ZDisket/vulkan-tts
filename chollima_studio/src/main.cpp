#include "downloader.hpp"
#include "embedded_ui.hpp"
#include "engine.hpp"
#include "http_server.hpp"
#include "json.hpp"
#include "webview_win.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

namespace {

namespace fs = std::filesystem;
using studio::HttpRequest;
using studio::HttpResponse;
using studio::Json;

std::atomic<bool> g_stop_signal{false};

void on_signal(int) {
    g_stop_signal.store(true);
}

fs::path get_exe_dir(const char* argv0) {
#ifdef _WIN32
    std::wstring buf(32768, L'\0');
    DWORD len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (len > 0 && len < buf.size()) {
        buf.resize(len);
        return fs::path(buf).parent_path();
    }
#elif defined(__linux__)
    std::error_code ec;
    auto p = fs::read_symlink("/proc/self/exe", ec);
    if (!ec) return p.parent_path();
#endif
    return fs::absolute(fs::path(argv0 ? argv0 : ".")).parent_path();
}

std::string url_decode(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            int h1 = hex(s[i + 1]), h2 = hex(s[i + 2]);
            if (h1 >= 0 && h2 >= 0) {
                out.push_back(static_cast<char>((h1 << 4) | h2));
                i += 2;
                continue;
            }
        }
        out.push_back(s[i] == '+' ? ' ' : s[i]);
    }
    return out;
}

bool is_safe_filename(const std::string& name) {
    if (name.empty() || name.size() > 180) return false;
    for (char c : name) {
        if (c == '/' || c == '\\' || c == ':' || c == '\0') return false;
    }
    return name != "." && name != ".." && name.find("..") == std::string::npos;
}

std::int64_t unix_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::uint64_t random_seed() {
    thread_local std::mt19937_64 rng(std::random_device{}());
    return static_cast<std::uint64_t>(rng() & 0x7fffffffULL);
}

class HistoryStore {
public:
    explicit HistoryStore(fs::path outputs_dir)
        : outputs_dir_(std::move(outputs_dir)), file_(outputs_dir_ / "history.jsonl") {
        load();
    }

    void add(const Json& item) {
        std::lock_guard<std::mutex> lock(mu_);
        items_.insert(items_.begin(), item);
        if (items_.size() > 250) items_.resize(250);
        save_locked();
    }

    Json list_json() const {
        std::lock_guard<std::mutex> lock(mu_);
        Json arr = Json::array();
        for (const auto& it : items_) arr.push_back(it);
        return arr;
    }

    bool remove(const std::string& id) {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto it = items_.begin(); it != items_.end(); ++it) {
            if (const auto* idv = it->get("id"); idv && idv->as_string() == id) {
                if (const auto* fn = it->get("filename"); fn && is_safe_filename(fn->as_string())) {
                    std::error_code ec;
                    fs::remove(outputs_dir_ / fn->as_string(), ec);
                }
                items_.erase(it);
                save_locked();
                return true;
            }
        }
        return false;
    }

private:
    void load() {
        std::error_code ec;
        fs::create_directories(outputs_dir_, ec);
        if (!fs::exists(file_, ec)) return;
        std::ifstream in(file_);
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            try {
                auto obj = Json::parse(line);
                if (obj.is_object()) items_.push_back(std::move(obj));
            } catch (...) {}
        }
    }

    void save_locked() const {
        std::error_code ec;
        fs::create_directories(outputs_dir_, ec);
        std::ofstream out(file_, std::ios::trunc);
        for (const auto& it : items_) {
            out << it.dump() << '\n';
        }
    }

    fs::path outputs_dir_;
    fs::path file_;
    mutable std::mutex mu_;
    std::vector<Json> items_;
};

int run_app(const std::vector<std::string>& args) {
    const fs::path exe_dir = get_exe_dir(args.empty() ? nullptr : args[0].c_str());
    fs::path assets_dir = exe_dir / "assets";
    fs::path shaders_dir = exe_dir / "shaders";
    fs::path outputs_dir = exe_dir / "outputs";
    std::uint16_t preferred_port = 0;
    bool headless = false;

    for (std::size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--assets" && i + 1 < args.size()) {
            assets_dir = fs::path(args[++i]);
        } else if (args[i] == "--shaders" && i + 1 < args.size()) {
            shaders_dir = fs::path(args[++i]);
        } else if (args[i] == "--outputs" && i + 1 < args.size()) {
            outputs_dir = fs::path(args[++i]);
        } else if (args[i] == "--port" && i + 1 < args.size()) {
            preferred_port = static_cast<std::uint16_t>(std::stoul(args[++i]));
        } else if (args[i] == "--headless") {
            headless = true;
        }
    }

    std::error_code ec;
    fs::create_directories(outputs_dir, ec);

    studio::ModelDownloader downloader(assets_dir);
    studio::ChollimaEngine engine(assets_dir, shaders_dir);
    HistoryStore history(outputs_dir);

    // If Chollima FP16 assets are already present, load the in-process engine immediately
    if (downloader.assets_ready()) {
        engine.start_async("auto");
    }

    studio::LoopbackHttpServer server;
    const bool ok = server.start(preferred_port, [&](const HttpRequest& req) -> HttpResponse {
        HttpResponse resp;
        if (req.method == "OPTIONS") {
            resp.status = 204;
            resp.content_type = "text/plain";
            return resp;
        }

        // Serve embedded single-file React Studio UI
        if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
            resp.content_type = "text/html; charset=utf-8";
            resp.body = std::string(studio::embedded_index_html());
            return resp;
        }

        // GET /api/status
        if (req.method == "GET" && req.path == "/api/status") {
            const auto dl = downloader.progress();
            const auto ws = engine.status();
            Json out = Json::object();
            out["assets_ready"] = downloader.assets_ready();
            out["assets_dir"] = assets_dir.string();
            out["outputs_dir"] = outputs_dir.string();
            out["missing_count"] = static_cast<std::uint64_t>(downloader.missing_count());
            out["missing_bytes"] = downloader.missing_bytes();
            out["total_expected"] = studio::ModelDownloader::total_manifest_bytes();
#ifdef _WIN32
            out["platform"] = "windows";
#else
            out["platform"] = "linux";
#endif

            Json jdl = Json::object();
            jdl["active"] = dl.active;
            jdl["done"] = dl.done;
            jdl["cancelled"] = dl.cancelled;
            jdl["error"] = dl.error;
            jdl["current_file"] = dl.current_file;
            jdl["file_index"] = static_cast<std::uint64_t>(dl.file_index);
            jdl["file_count"] = static_cast<std::uint64_t>(dl.file_count);
            jdl["file_bytes"] = dl.file_bytes;
            jdl["file_total"] = dl.file_total;
            jdl["total_bytes"] = dl.total_bytes;
            jdl["total_expected"] = dl.total_expected;
            jdl["speed_mbps"] = dl.speed_mbps;
            out["download"] = std::move(jdl);

            Json jw = Json::object();
            jw["ready"] = ws.ready;
            jw["starting"] = ws.starting;
            jw["device"] = ws.device;
            jw["device_mode"] = ws.device_mode;
            jw["weights"] = ws.weights;
            jw["vocoder"] = ws.vocoder;
            jw["sample_rate"] = ws.sample_rate;
            jw["tensor_cores"] = ws.tensor_cores;
            jw["error"] = ws.error;
            out["worker"] = std::move(jw);

            Json spks = Json::array();
            for (const auto& [id, name] : engine.speakers()) {
                Json sp = Json::object();
                sp["id"] = id;
                sp["name"] = name;
                spks.push_back(std::move(sp));
            }
            out["speakers"] = std::move(spks);

            Json emos = Json::array();
            for (const auto& e : engine.emotions()) emos.push_back(e);
            out["emotions"] = std::move(emos);

            resp.body = out.dump();
            return resp;
        }

        // POST /api/download/start
        if (req.method == "POST" && req.path == "/api/download/start") {
            downloader.start([&engine]() {
                engine.start_async("auto");
            });
            Json out = Json::object();
            out["ok"] = true;
            resp.body = out.dump();
            return resp;
        }

        // POST /api/download/cancel
        if (req.method == "POST" && req.path == "/api/download/cancel") {
            downloader.cancel();
            Json out = Json::object();
            out["ok"] = true;
            resp.body = out.dump();
            return resp;
        }

        // POST /api/worker/config
        if (req.method == "POST" && req.path == "/api/worker/config") {
            auto body = Json::parse(req.body);
            std::string dev = body.get("device") ? body.get("device")->as_string("auto") : "auto";
            if (dev != "auto" && dev != "gpu" && dev != "cpu") dev = "auto";
            if (downloader.assets_ready()) {
                engine.start_async(dev);
            }
            Json out = Json::object();
            out["ok"] = true;
            resp.body = out.dump();
            return resp;
        }

        // POST /api/synthesize (1, 3, or 5 takes in-process!)
        if (req.method == "POST" && req.path == "/api/synthesize") {
            auto body = Json::parse(req.body);
            studio::SynthParams base;
            base.text = body.get("text") ? body.get("text")->as_string() : "";
            if (base.text.empty()) {
                resp.status = 400;
                resp.body = "{\"ok\":false,\"error\":\"Text is empty\"}";
                return resp;
            }
            if (auto* v = body.get("speaker_id")) base.speaker_id = static_cast<std::uint32_t>(v->as_int(31));
            if (auto* v = body.get("emotion_id")) base.emotion_id = static_cast<std::uint32_t>(v->as_int(0));
            if (auto* v = body.get("energy")) base.energy = static_cast<float>(v->as_double(0.734));
            if (auto* v = body.get("style_strength")) base.style_strength = static_cast<float>(v->as_double(1.0));
            if (auto* v = body.get("temperature")) base.temperature = static_cast<float>(v->as_double(0.9));
            if (auto* v = body.get("top_p")) base.top_p = static_cast<float>(v->as_double(1.0));
            if (auto* v = body.get("top_k")) base.top_k = static_cast<std::uint32_t>(v->as_int(50));
            if (auto* v = body.get("repetition_penalty")) base.repetition_penalty = static_cast<float>(v->as_double(1.05));
            if (auto* v = body.get("subtalker_temperature")) base.subtalker_temperature = static_cast<float>(v->as_double(0.9));
            if (auto* v = body.get("subtalker_top_p")) base.subtalker_top_p = static_cast<float>(v->as_double(1.0));
            if (auto* v = body.get("subtalker_top_k")) base.subtalker_top_k = static_cast<std::uint32_t>(v->as_int(50));
            if (auto* v = body.get("max_frames")) base.max_frames = static_cast<std::uint32_t>(v->as_int(400));

            const std::int64_t req_seed = body.get("seed") ? body.get("seed")->as_int(-1) : -1;
            const int n_takes = std::clamp<int>(body.get("takes") ? static_cast<int>(body.get("takes")->as_int(1)) : 1, 1, 5);

            Json takes_arr = Json::array();
            for (int t = 0; t < n_takes; ++t) {
                studio::SynthParams p = base;
                if (req_seed < 0) {
                    p.seed = random_seed();
                } else {
                    p.seed = static_cast<std::uint64_t>(req_seed) + static_cast<std::uint64_t>(t);
                }

                auto synth = engine.synthesize(p);
                const auto ts = unix_now_ms();
                const std::string id = "clip_" + std::to_string(ts) + "_" + std::to_string(p.seed);
                const std::string filename = id + ".wav";
                studio::ChollimaEngine::save_wav_pcm16(outputs_dir / filename, synth.pcm, synth.sample_rate);

                Json item = Json::object();
                item["id"] = id;
                item["filename"] = filename;
                item["audio_url"] = "/api/audio/" + filename;
                item["text"] = p.text;
                item["speaker_id"] = p.speaker_id;
                item["speaker"] = synth.speaker_name;
                item["emotion_id"] = p.emotion_id;
                item["emotion"] = synth.emotion_name;
                item["energy"] = static_cast<double>(p.energy);
                item["style_strength"] = static_cast<double>(p.style_strength);
                item["temperature"] = static_cast<double>(p.temperature);
                item["seed"] = p.seed;
                item["frames"] = static_cast<std::uint64_t>(synth.frames);
                item["duration"] = synth.duration;
                item["gen_sec"] = synth.gen_sec;
                item["dec_sec"] = synth.dec_sec;
                item["rtf"] = synth.rtf;
                item["sample_rate"] = synth.sample_rate;
                item["created_at"] = ts;

                history.add(item);
                takes_arr.push_back(std::move(item));
            }

            Json out = Json::object();
            out["ok"] = true;
            out["takes"] = std::move(takes_arr);
            resp.body = out.dump();
            return resp;
        }

        // POST /api/script/synthesize (multi-speaker in-RAM float PCM stitching!)
        if (req.method == "POST" && req.path == "/api/script/synthesize") {
            auto body = Json::parse(req.body);
            const auto* jlines = body.get("lines");
            if (!jlines || !jlines->is_array() || jlines->as_array().empty()) {
                resp.status = 400;
                resp.body = "{\"ok\":false,\"error\":\"No script lines provided\"}";
                return resp;
            }
            const int gap_ms = std::clamp<int>(body.get("gap_ms") ? static_cast<int>(body.get("gap_ms")->as_int(450)) : 450, 0, 5000);
            const float temp = body.get("temperature") ? static_cast<float>(body.get("temperature")->as_double(0.9)) : 0.9f;
            const float strength = body.get("style_strength") ? static_cast<float>(body.get("style_strength")->as_double(1.0)) : 1.0f;

            std::vector<float> combined_pcm;
            std::uint32_t out_sr = 48000;
            Json lines_out = Json::array();
            const auto batch_ts = unix_now_ms();

            std::size_t idx = 0;
            for (const auto& jl : jlines->as_array()) {
                std::string ltext = jl.get("text") ? jl.get("text")->as_string() : "";
                if (ltext.empty()) continue;

                studio::SynthParams p;
                p.text = ltext;
                if (auto* v = jl.get("speaker_id")) p.speaker_id = static_cast<std::uint32_t>(v->as_int(31));
                if (auto* v = jl.get("emotion_id")) p.emotion_id = static_cast<std::uint32_t>(v->as_int(0));
                if (auto* v = jl.get("energy")) p.energy = static_cast<float>(v->as_double(0.734));
                p.temperature = temp;
                p.style_strength = strength;
                const std::int64_t lseed = jl.get("seed") ? jl.get("seed")->as_int(-1) : -1;
                p.seed = (lseed < 0) ? random_seed() : static_cast<std::uint64_t>(lseed);

                auto synth = engine.synthesize(p);
                out_sr = synth.sample_rate;

                const std::string line_fn = "script_" + std::to_string(batch_ts) + "_line" + std::to_string(idx + 1) + ".wav";
                studio::ChollimaEngine::save_wav_pcm16(outputs_dir / line_fn, synth.pcm, out_sr);

                if (!combined_pcm.empty() && gap_ms > 0) {
                    const std::size_t gap_samples = (static_cast<std::size_t>(out_sr) * static_cast<std::size_t>(gap_ms)) / 1000u;
                    combined_pcm.insert(combined_pcm.end(), gap_samples, 0.0f);
                }
                combined_pcm.insert(combined_pcm.end(), synth.pcm.begin(), synth.pcm.end());

                Json lr = Json::object();
                lr["index"] = static_cast<std::uint64_t>(idx);
                lr["speaker"] = synth.speaker_name;
                lr["emotion"] = synth.emotion_name;
                lr["text"] = p.text;
                lr["filename"] = line_fn;
                lr["audio_url"] = "/api/audio/" + line_fn;
                lr["duration"] = synth.duration;
                lr["seed"] = p.seed;
                lr["rtf"] = synth.rtf;
                lines_out.push_back(std::move(lr));
                ++idx;
            }

            const std::string master_fn = "dialogue_" + std::to_string(batch_ts) + ".wav";
            studio::ChollimaEngine::save_wav_pcm16(outputs_dir / master_fn, combined_pcm, out_sr);
            const double total_dur = static_cast<double>(combined_pcm.size()) / static_cast<double>(out_sr);

            Json out = Json::object();
            out["ok"] = true;
            out["combined_filename"] = master_fn;
            out["combined_url"] = "/api/audio/" + master_fn;
            out["total_duration"] = total_dur;
            out["lines"] = std::move(lines_out);
            resp.body = out.dump();
            return resp;
        }

        // GET /api/audio/<filename>
        if (req.method == "GET" && req.path.rfind("/api/audio/", 0) == 0) {
            std::string fname = url_decode(req.path.substr(11));
            if (!is_safe_filename(fname)) {
                resp.status = 400;
                resp.body = "{\"ok\":false,\"error\":\"Invalid filename\"}";
                return resp;
            }
            resp.content_type = "audio/wav";
            resp.file_path = outputs_dir / fname;
            if (req.query.find("download=1") != std::string::npos) {
                resp.extra_headers["Content-Disposition"] = "attachment; filename=\"" + fname + "\"";
            }
            return resp;
        }

        // GET /api/history
        if (req.method == "GET" && req.path == "/api/history") {
            Json out = Json::object();
            out["ok"] = true;
            out["items"] = history.list_json();
            resp.body = out.dump();
            return resp;
        }

        // DELETE /api/history/<id>
        if (req.method == "DELETE" && req.path.rfind("/api/history/", 0) == 0) {
            std::string id = url_decode(req.path.substr(13));
            history.remove(id);
            Json out = Json::object();
            out["ok"] = true;
            resp.body = out.dump();
            return resp;
        }

        // POST /api/open-outputs
        if (req.method == "POST" && req.path == "/api/open-outputs") {
            studio::native_open_folder(outputs_dir);
            resp.body = "{\"ok\":true}";
            return resp;
        }

        // POST /api/save-as
        if (req.method == "POST" && req.path == "/api/save-as") {
            auto body = Json::parse(req.body);
            std::string fname = body.get("filename") ? body.get("filename")->as_string() : "";
            std::string suggested = body.get("suggested_name") ? body.get("suggested_name")->as_string(fname) : fname;
            if (!is_safe_filename(fname) || !fs::exists(outputs_dir / fname)) {
                resp.status = 404;
                resp.body = "{\"ok\":false,\"error\":\"Audio file not found\"}";
                return resp;
            }
            auto dest = studio::native_save_wav_dialog(suggested);
            Json out = Json::object();
            out["ok"] = true;
            if (dest) {
                std::error_code cec;
                fs::copy_file(outputs_dir / fname, *dest, fs::copy_options::overwrite_existing, cec);
                if (cec) {
                    resp.status = 500;
                    resp.body = "{\"ok\":false,\"error\":\"Failed to copy file\"}";
                    return resp;
                }
                out["saved_path"] = dest->string();
            } else {
#ifdef _WIN32
                out["cancelled"] = true;
#endif
            }
            resp.body = out.dump();
            return resp;
        }

        resp.status = 404;
        resp.body = "{\"ok\":false,\"error\":\"Not found\"}";
        return resp;
    });

    if (!ok) {
        std::cerr << "Failed to bind loopback HTTP server\n";
        return 1;
    }

    const std::string url = "http://127.0.0.1:" + std::to_string(server.port()) + "/";
    if (!headless && studio::run_native_webview(url, "Chollima Studio — 48 kHz FP16", exe_dir)) {
        // Native Windows WebView2 window closed cleanly
    } else {
        std::cout << "Chollima Studio running at " << url << " (Press Ctrl+C to stop)" << std::endl;
        if (!headless) {
            studio::native_open_browser(url);
        }
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        while (!g_stop_signal.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
        }
    }

    server.stop();
    downloader.cancel();
    engine.shutdown();
    return 0;
}

}  // namespace

#ifdef _WIN32
int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    int argc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &argc);
    std::vector<std::string> args;
    if (wargv) {
        for (int i = 0; i < argc; ++i) {
            int len = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            std::string s(len > 0 ? static_cast<std::size_t>(len - 1) : 0, '\0');
            if (len > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), len, nullptr, nullptr);
            args.push_back(std::move(s));
        }
        LocalFree(wargv);
    }
    return run_app(args);
}
#else
int main(int argc, char** argv) {
    std::vector<std::string> args(argv, argv + argc);
    return run_app(args);
}
#endif
