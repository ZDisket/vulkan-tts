#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace studio {

struct Json {
    using Array = std::vector<Json>;
    using Object = std::map<std::string, Json>;
    using Storage = std::variant<std::nullptr_t, bool, double, std::string, Array, Object>;

    Storage data{nullptr};

    Json() = default;
    Json(std::nullptr_t) : data(nullptr) {}
    Json(bool v) : data(v) {}
    Json(int v) : data(static_cast<double>(v)) {}
    Json(unsigned v) : data(static_cast<double>(v)) {}
    Json(std::int64_t v) : data(static_cast<double>(v)) {}
    Json(std::uint64_t v) : data(static_cast<double>(v)) {}
    Json(double v) : data(v) {}
    Json(const char* s) : data(std::string(s ? s : "")) {}
    Json(std::string s) : data(std::move(s)) {}
    Json(std::string_view s) : data(std::string(s)) {}
    Json(Array a) : data(std::move(a)) {}
    Json(Object o) : data(std::move(o)) {}

    static Json object() { return Json(Object{}); }
    static Json array() { return Json(Array{}); }

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }
    bool is_number() const { return std::holds_alternative<double>(data); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_array() const { return std::holds_alternative<Array>(data); }
    bool is_object() const { return std::holds_alternative<Object>(data); }

    bool as_bool(bool def = false) const {
        return is_bool() ? std::get<bool>(data) : def;
    }
    double as_double(double def = 0.0) const {
        return is_number() ? std::get<double>(data) : def;
    }
    std::int64_t as_int(std::int64_t def = 0) const {
        return is_number() ? static_cast<std::int64_t>(std::llround(std::get<double>(data))) : def;
    }
    std::string as_string(std::string_view def = "") const {
        return is_string() ? std::get<std::string>(data) : std::string(def);
    }
    const Array& as_array() const {
        static const Array empty;
        return is_array() ? std::get<Array>(data) : empty;
    }
    Array& as_array_mut() { return std::get<Array>(data); }
    const Object& as_object() const {
        static const Object empty;
        return is_object() ? std::get<Object>(data) : empty;
    }
    Object& as_object_mut() { return std::get<Object>(data); }

    const Json* get(const std::string& key) const {
        if (!is_object()) return nullptr;
        const auto& o = std::get<Object>(data);
        auto it = o.find(key);
        return it == o.end() ? nullptr : &it->second;
    }

    Json& operator[](const std::string& key) {
        if (!is_object()) data = Object{};
        return std::get<Object>(data)[key];
    }

    void push_back(Json v) {
        if (!is_array()) data = Array{};
        std::get<Array>(data).push_back(std::move(v));
    }

    static void append_escaped(std::string& out, std::string_view s) {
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
    }

    void dump_to(std::string& out) const {
        if (is_null()) {
            out += "null";
        } else if (is_bool()) {
            out += std::get<bool>(data) ? "true" : "false";
        } else if (is_number()) {
            double v = std::get<double>(data);
            if (!std::isfinite(v)) {
                out += "0";
            } else if (std::floor(v) == v && std::abs(v) < 9e15) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v));
                out += buf;
            } else {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.6g", v);
                out += buf;
            }
        } else if (is_string()) {
            append_escaped(out, std::get<std::string>(data));
        } else if (is_array()) {
            out.push_back('[');
            const auto& arr = std::get<Array>(data);
            for (std::size_t i = 0; i < arr.size(); ++i) {
                if (i) out.push_back(',');
                arr[i].dump_to(out);
            }
            out.push_back(']');
        } else if (is_object()) {
            out.push_back('{');
            const auto& obj = std::get<Object>(data);
            bool first = true;
            for (const auto& [k, v] : obj) {
                if (!first) out.push_back(',');
                first = false;
                append_escaped(out, k);
                out.push_back(':');
                v.dump_to(out);
            }
            out.push_back('}');
        }
    }

    std::string dump() const {
        std::string out;
        out.reserve(256);
        dump_to(out);
        return out;
    }

    static Json parse(std::string_view input) {
        std::size_t i = 0;
        const auto skip = [&] {
            while (i < input.size() && (input[i] == ' ' || input[i] == '\t' || input[i] == '\r' || input[i] == '\n')) ++i;
        };
        const auto append_cp = [](std::string& out, std::uint32_t cp) {
            if (cp < 0x80) out.push_back(static_cast<char>(cp));
            else if (cp < 0x800) {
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
        };
        const auto parse_str = [&]() -> std::string {
            if (i >= input.size() || input[i] != '"') throw std::runtime_error("Expected string");
            ++i;
            std::string s;
            while (i < input.size()) {
                char c = input[i++];
                if (c == '"') return s;
                if (c != '\\') { s.push_back(c); continue; }
                if (i >= input.size()) throw std::runtime_error("Bad escape");
                char e = input[i++];
                switch (e) {
                    case '"': s.push_back('"'); break;
                    case '\\': s.push_back('\\'); break;
                    case '/': s.push_back('/'); break;
                    case 'b': s.push_back('\b'); break;
                    case 'f': s.push_back('\f'); break;
                    case 'n': s.push_back('\n'); break;
                    case 'r': s.push_back('\r'); break;
                    case 't': s.push_back('\t'); break;
                    case 'u': {
                        if (i + 4 > input.size()) throw std::runtime_error("Bad \\u");
                        std::uint32_t cp = 0;
                        auto r = std::from_chars(input.data() + i, input.data() + i + 4, cp, 16);
                        if (r.ec != std::errc{}) throw std::runtime_error("Bad \\u hex");
                        i += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= input.size() && input[i] == '\\' && input[i + 1] == 'u') {
                            std::uint32_t low = 0;
                            auto r2 = std::from_chars(input.data() + i + 2, input.data() + i + 6, low, 16);
                            if (r2.ec == std::errc{} && low >= 0xDC00 && low <= 0xDFFF) {
                                i += 6;
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                            }
                        }
                        append_cp(s, cp);
                        break;
                    }
                    default: throw std::runtime_error("Unsupported escape");
                }
            }
            throw std::runtime_error("Unterminated string");
        };

        auto parse_val = [&](auto& self) -> Json {
            skip();
            if (i >= input.size()) throw std::runtime_error("Unexpected EOF");
            char c = input[i];
            if (c == '"') return Json(parse_str());
            if (c == '{') {
                ++i;
                Json obj = Json::object();
                skip();
                if (i < input.size() && input[i] == '}') { ++i; return obj; }
                while (i < input.size()) {
                    skip();
                    std::string k = parse_str();
                    skip();
                    if (i >= input.size() || input[i] != ':') throw std::runtime_error("Expected ':'");
                    ++i;
                    obj[k] = self(self);
                    skip();
                    if (i < input.size() && input[i] == ',') { ++i; continue; }
                    if (i < input.size() && input[i] == '}') { ++i; return obj; }
                    throw std::runtime_error("Malformed object");
                }
                throw std::runtime_error("Unterminated object");
            }
            if (c == '[') {
                ++i;
                Json arr = Json::array();
                skip();
                if (i < input.size() && input[i] == ']') { ++i; return arr; }
                while (i < input.size()) {
                    arr.push_back(self(self));
                    skip();
                    if (i < input.size() && input[i] == ',') { ++i; continue; }
                    if (i < input.size() && input[i] == ']') { ++i; return arr; }
                    throw std::runtime_error("Malformed array");
                }
                throw std::runtime_error("Unterminated array");
            }
            if (input.substr(i, 4) == "true") { i += 4; return Json(true); }
            if (input.substr(i, 5) == "false") { i += 5; return Json(false); }
            if (input.substr(i, 4) == "null") { i += 4; return Json(nullptr); }
            std::size_t start = i;
            if (input[i] == '-') ++i;
            while (i < input.size() && ((input[i] >= '0' && input[i] <= '9') || input[i] == '.' || input[i] == 'e' || input[i] == 'E' || input[i] == '+' || input[i] == '-')) ++i;
            std::string num(input.substr(start, i - start));
            return Json(std::stod(num));
        };

        return parse_val(parse_val);
    }
};

}  // namespace studio
