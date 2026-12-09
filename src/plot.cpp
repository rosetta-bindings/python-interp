#include <pyw/plot.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace pyw {

namespace {

constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

// ---- colors ---------------------------------------------------------------------------

struct RGBA {
    double r = 0, g = 0, b = 0, a = 1;
};

const char* const kCycle[] = {"#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                              "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"};

RGBA hex(const std::string& h) {
    auto nib = [&](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        throw std::invalid_argument("invalid hex color '" + h + "'");
    };
    std::string s = h.substr(1);
    if (s.size() == 3 || s.size() == 4) {
        std::string e;
        for (char c : s) e += std::string(2, c);
        s = e;
    }
    if (s.size() != 6 && s.size() != 8) throw std::invalid_argument("invalid hex color '" + h + "'");
    auto byte = [&](std::size_t i) { return (nib(s[i]) * 16 + nib(s[i + 1])) / 255.0; };
    return {byte(0), byte(2), byte(4), s.size() == 8 ? byte(6) : 1.0};
}

const std::map<std::string, std::string>& named_colors() {
    static const std::map<std::string, std::string> m = {
        {"b", "#0000ff"}, {"g", "#008000"}, {"r", "#ff0000"}, {"c", "#00bfbf"}, {"m", "#bf00bf"},
        {"y", "#bfbf00"}, {"k", "#000000"}, {"w", "#ffffff"},
        {"blue", "#0000ff"}, {"green", "#008000"}, {"red", "#ff0000"}, {"cyan", "#00ffff"},
        {"magenta", "#ff00ff"}, {"yellow", "#ffff00"}, {"black", "#000000"}, {"white", "#ffffff"},
        {"gray", "#808080"}, {"grey", "#808080"}, {"orange", "#ffa500"}, {"purple", "#800080"},
        {"brown", "#a52a2a"}, {"pink", "#ffc0cb"}, {"olive", "#808000"}, {"navy", "#000080"},
        {"teal", "#008080"}, {"lime", "#00ff00"}, {"maroon", "#800000"}, {"gold", "#ffd700"},
        {"silver", "#c0c0c0"}, {"indigo", "#4b0082"}, {"violet", "#ee82ee"}, {"crimson", "#dc143c"},
        {"coral", "#ff7f50"}, {"salmon", "#fa8072"}, {"tomato", "#ff6347"}, {"orchid", "#da70d6"},
        {"turquoise", "#40e0d0"}, {"skyblue", "#87ceeb"}, {"steelblue", "#4682b4"},
        {"royalblue", "#4169e1"}, {"darkblue", "#00008b"}, {"darkgreen", "#006400"},
        {"darkred", "#8b0000"}, {"darkorange", "#ff8c00"}, {"lightblue", "#add8e6"},
        {"lightgreen", "#90ee90"}, {"lightgray", "#d3d3d3"}, {"lightgrey", "#d3d3d3"},
        {"darkgray", "#a9a9a9"}, {"darkgrey", "#a9a9a9"}, {"forestgreen", "#228b22"},
        {"seagreen", "#2e8b57"}, {"firebrick", "#b22222"}, {"chocolate", "#d2691e"},
        {"tan", "#d2b48c"}, {"beige", "#f5f5dc"}, {"khaki", "#f0e68c"}, {"plum", "#dda0dd"},
        {"slategray", "#708090"}, {"dodgerblue", "#1e90ff"}, {"deepskyblue", "#00bfff"},
        {"limegreen", "#32cd32"}, {"hotpink", "#ff69b4"}, {"sienna", "#a0522d"},
        {"tab:blue", "#1f77b4"}, {"tab:orange", "#ff7f0e"}, {"tab:green", "#2ca02c"},
        {"tab:red", "#d62728"}, {"tab:purple", "#9467bd"}, {"tab:brown", "#8c564b"},
        {"tab:pink", "#e377c2"}, {"tab:gray", "#7f7f7f"}, {"tab:grey", "#7f7f7f"},
        {"tab:olive", "#bcbd22"}, {"tab:cyan", "#17becf"}, {"none", "#00000000"}};
    return m;
}

RGBA parse_color(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    if (s.empty()) throw std::invalid_argument("empty color");
    if (s[0] == '#') return hex(s);
    if (s.size() >= 2 && s[0] == 'c' && std::isdigit(static_cast<unsigned char>(s[1])))
        return hex(kCycle[std::stoi(s.substr(1)) % 10]);
    auto& m = named_colors();
    if (auto it = m.find(s); it != m.end()) return hex(it->second);
    char* end = nullptr;
    const double g = std::strtod(s.c_str(), &end);
    if (end && *end == 0 && g >= 0 && g <= 1) return {g, g, g, 1};
    throw std::invalid_argument("invalid color '" + s + "'");
}

std::string css(const RGBA& c) {
    char b[16];
    auto q = [](double v) { return static_cast<int>(std::lround(std::clamp(v, 0.0, 1.0) * 255)); };
    std::snprintf(b, sizeof b, "#%02x%02x%02x", q(c.r), q(c.g), q(c.b));
    return b;
}

// ---- colormaps -------------------------------------------------------------------------

const std::map<std::string, std::vector<std::string>>& colormaps() {
    static const std::map<std::string, std::vector<std::string>> m = {
        {"viridis", {"#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"}},
        {"plasma", {"#0d0887", "#46039f", "#7201a8", "#9c179e", "#bd3786", "#d8576b", "#ed7953", "#fb9f3a", "#fdca26", "#f0f921"}},
        {"inferno", {"#000004", "#1b0c41", "#4a0c6b", "#781c6d", "#a52c60", "#cf4446", "#ed6925", "#fb9b06", "#f7d13d", "#fcffa4"}},
        {"magma", {"#000004", "#180f3d", "#440f76", "#721f81", "#9e2f7f", "#cd4071", "#f1605d", "#fd9668", "#feca8d", "#fcfdbf"}},
        {"cividis", {"#00224e", "#123570", "#3b496c", "#575d6d", "#707173", "#8a8678", "#a59c74", "#c3b369", "#e1cc55", "#fee838"}},
        {"gray", {"#000000", "#ffffff"}},
        {"grey", {"#000000", "#ffffff"}},
        {"hot", {"#0b0000", "#4c0000", "#8e0000", "#d00000", "#ff1300", "#ff5500", "#ff9700", "#ffd800", "#ffff36", "#ffffff"}},
        {"jet", {"#00007f", "#0000ff", "#007fff", "#00ffff", "#7fff7f", "#ffff00", "#ff7f00", "#ff0000", "#7f0000"}},
        {"coolwarm", {"#3b4cc0", "#6282ea", "#8db0fe", "#b8d0f9", "#dddcdc", "#f5c4ac", "#f49a7b", "#de604d", "#b40426"}},
        {"rdbu", {"#67001f", "#b2182b", "#d6604d", "#f4a582", "#fddbc7", "#f7f7f7", "#d1e5f0", "#92c5de", "#4393c3", "#2166ac", "#053061"}},
        {"blues", {"#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"}},
        {"greens", {"#f7fcf5", "#e5f5e0", "#c7e9c0", "#a1d99b", "#74c476", "#41ab5d", "#238b45", "#006d2c", "#00441b"}},
        {"reds", {"#fff5f0", "#fee0d2", "#fcbba1", "#fc9272", "#fb6a4a", "#ef3b2c", "#cb181d", "#a50f15", "#67000d"}},
        {"terrain", {"#333399", "#0099ff", "#00cc66", "#99e599", "#fffe99", "#ccbe7c", "#99785b", "#cbbcb9", "#ffffff"}},
    };
    return m;
}

struct Colormap {
    std::vector<RGBA> stops;
    explicit Colormap(std::string name) {
        if (name.empty()) name = "viridis";
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
        bool rev = name.size() > 2 && name.substr(name.size() - 2) == "_r";
        if (rev) name.resize(name.size() - 2);
        auto it = colormaps().find(name);
        if (it == colormaps().end()) throw std::invalid_argument("unknown colormap '" + name + "'");
        for (const auto& h : it->second) stops.push_back(hex(h));
        if (rev) std::reverse(stops.begin(), stops.end());
    }
    RGBA operator()(double t) const {
        if (std::isnan(t)) return {0, 0, 0, 0};
        t = std::clamp(t, 0.0, 1.0) * static_cast<double>(stops.size() - 1);
        const std::size_t i = std::min(static_cast<std::size_t>(t), stops.size() - 2);
        const double f = t - static_cast<double>(i);
        const RGBA &a = stops[i], &b = stops[i + 1];
        return {a.r + (b.r - a.r) * f, a.g + (b.g - a.g) * f, a.b + (b.b - a.b) * f, 1};
    }
};

// ---- PNG (uncompressed deflate) for images ------------------------------------------------

std::uint32_t crc32(const unsigned char* d, std::size_t n, std::uint32_t c = 0xffffffffu) {
    static std::array<std::uint32_t, 256> t = [] {
        std::array<std::uint32_t, 256> r{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t v = i;
            for (int k = 0; k < 8; ++k) v = v & 1 ? 0xedb88320u ^ (v >> 1) : v >> 1;
            r[i] = v;
        }
        return r;
    }();
    for (std::size_t i = 0; i < n; ++i) c = t[(c ^ d[i]) & 0xff] ^ (c >> 8);
    return c;
}

std::string base64(const std::string& in) {
    static const char* tab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    std::size_t i = 0;
    for (; i + 2 < in.size(); i += 3) {
        const unsigned v = (static_cast<unsigned char>(in[i]) << 16) | (static_cast<unsigned char>(in[i + 1]) << 8) |
                           static_cast<unsigned char>(in[i + 2]);
        out += tab[v >> 18];
        out += tab[(v >> 12) & 63];
        out += tab[(v >> 6) & 63];
        out += tab[v & 63];
    }
    if (i < in.size()) {
        unsigned v = static_cast<unsigned char>(in[i]) << 16;
        if (i + 1 < in.size()) v |= static_cast<unsigned char>(in[i + 1]) << 8;
        out += tab[v >> 18];
        out += tab[(v >> 12) & 63];
        out += i + 1 < in.size() ? tab[(v >> 6) & 63] : '=';
        out += '=';
    }
    return out;
}

/// RGBA pixels (row-major, top row first) -> base64 PNG.
std::string png_base64(const std::vector<unsigned char>& rgba, std::size_t w, std::size_t h) {
    std::string raw;
    for (std::size_t y = 0; y < h; ++y) {
        raw += '\0';
        raw.append(reinterpret_cast<const char*>(&rgba[y * w * 4]), w * 4);
    }
    std::string z = "\x78\x01";
    std::uint32_t a = 1, b = 0;
    for (unsigned char c : raw) {
        a = (a + c) % 65521;
        b = (b + a) % 65521;
    }
    for (std::size_t off = 0; off < raw.size() || off == 0; off += 65535) {
        const std::size_t len = std::min<std::size_t>(65535, raw.size() - off);
        const bool last = off + len >= raw.size();
        z += static_cast<char>(last ? 1 : 0);
        z += static_cast<char>(len & 0xff);
        z += static_cast<char>(len >> 8);
        z += static_cast<char>(~len & 0xff);
        z += static_cast<char>((~len >> 8) & 0xff);
        z.append(raw, off, len);
        if (last) break;
    }
    const std::uint32_t adler = (b << 16) | a;
    for (int s = 24; s >= 0; s -= 8) z += static_cast<char>((adler >> s) & 0xff);

    auto be32 = [](std::uint32_t v) {
        std::string s(4, '\0');
        for (int i = 0; i < 4; ++i) s[static_cast<std::size_t>(i)] = static_cast<char>((v >> (24 - 8 * i)) & 0xff);
        return s;
    };
    auto chunk = [&](const char* type, const std::string& data) {
        std::string c = type + data;
        const std::uint32_t crc = crc32(reinterpret_cast<const unsigned char*>(c.data()), c.size()) ^ 0xffffffffu;
        return be32(static_cast<std::uint32_t>(data.size())) + c + be32(crc);
    };
    std::string ihdr = be32(static_cast<std::uint32_t>(w)) + be32(static_cast<std::uint32_t>(h));
    ihdr += std::string("\x08\x06\x00\x00\x00", 5);
    std::string png = std::string("\x89PNG\r\n\x1a\n", 8) + chunk("IHDR", ihdr) + chunk("IDAT", z) + chunk("IEND", "");
    return base64(png);
}

// ---- formatting ---------------------------------------------------------------------------

std::string num(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2f", v);
    std::string s(b);
    while (s.back() == '0') s.pop_back();
    if (s.back() == '.') s.pop_back();
    return s == "-0" ? "0" : s;
}

std::string esc(const std::string& s) {
    std::string r;
    for (char c : s) {
        switch (c) {
        case '&': r += "&amp;"; break;
        case '<': r += "&lt;"; break;
        case '>': r += "&gt;"; break;
        case '"': r += "&quot;"; break;
        default: r += c;
        }
    }
    return r;
}

/// Renders a small subset of mathtext: $...$ is dropped, x^2 / x_i become super/subscripts,
/// and \alpha-style names become Greek letters.
std::string mathtext(const std::string& s) {
    static const std::map<std::string, std::string> greek = {
        {"alpha", "α"}, {"beta", "β"}, {"gamma", "γ"}, {"delta", "δ"}, {"epsilon", "ε"}, {"zeta", "ζ"},
        {"eta", "η"}, {"theta", "θ"}, {"lambda", "λ"}, {"mu", "μ"}, {"nu", "ν"}, {"xi", "ξ"}, {"pi", "π"},
        {"rho", "ρ"}, {"sigma", "σ"}, {"tau", "τ"}, {"phi", "φ"}, {"chi", "χ"}, {"psi", "ψ"}, {"omega", "ω"},
        {"Gamma", "Γ"}, {"Delta", "Δ"}, {"Theta", "Θ"}, {"Lambda", "Λ"}, {"Pi", "Π"}, {"Sigma", "Σ"},
        {"Phi", "Φ"}, {"Psi", "Ψ"}, {"Omega", "Ω"}, {"infty", "∞"}, {"pm", "±"}, {"times", "×"},
        {"cdot", "·"}, {"leq", "≤"}, {"geq", "≥"}, {"neq", "≠"}, {"approx", "≈"}, {"degree", "°"},
        {"circ", "°"}, {"sqrt", "√"}, {"partial", "∂"}, {"nabla", "∇"}, {"int", "∫"}, {"sum", "∑"}};
    std::string out;
    bool math = false;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '$') {
            math = !math;
            continue;
        }
        if (math && c == '\\') {
            std::size_t j = i + 1;
            while (j < s.size() && std::isalpha(static_cast<unsigned char>(s[j]))) ++j;
            const std::string name = s.substr(i + 1, j - i - 1);
            if (auto it = greek.find(name); it != greek.end()) out += it->second;
            else out += esc(name);
            i = j - 1;
            continue;
        }
        if (math && (c == '^' || c == '_') && i + 1 < s.size()) {
            std::string arg;
            std::size_t j = i + 1;
            if (s[j] == '{') {
                const std::size_t e = s.find('}', j);
                arg = s.substr(j + 1, (e == std::string::npos ? s.size() : e) - j - 1);
                j = e == std::string::npos ? s.size() - 1 : e;
            } else {
                arg = s.substr(j, 1);
            }
            out += std::string("<tspan font-size=\"70%\" baseline-shift=\"") + (c == '^' ? "super" : "sub") + "\">" +
                   mathtext("$" + arg + "$") + "</tspan>";
            i = j;
            continue;
        }
        if (math && (c == '{' || c == '}')) continue;
        out += esc(std::string(1, c));
    }
    return out;
}

double text_width(const std::string& s, double size) {
    std::size_t n = 0;
    bool math = false;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '$') { math = !math; continue; }
        if (math && (c == '{' || c == '}' || c == '^' || c == '_')) continue;
        if ((c & 0xc0) != 0x80) ++n; // count UTF-8 code points
    }
    return 0.58 * size * static_cast<double>(n);
}

std::string tick_label(double v, double step) {
    if (v == 0) return "0";
    const double av = std::fabs(v);
    char b[48];
    if (av >= 1e6 || av < 1e-4) {
        std::snprintf(b, sizeof b, "%.3g", v);
        return b;
    }
    int dec = 0;
    if (step > 0 && step < 1) {
        dec = static_cast<int>(std::ceil(-std::log10(step) - 1e-9));
        // 0.25-style steps need one more digit
        const double scaled = step * std::pow(10.0, dec);
        if (std::fabs(scaled - std::round(scaled)) > 1e-6) ++dec;
    }
    std::snprintf(b, sizeof b, "%.*f", std::min(dec, 10), v);
    std::string s(b);
    return s == "-0" ? "0" : s;
}

/// "Nice" tick positions covering [lo, hi].
std::vector<double> nice_ticks(double lo, double hi, int target, double* step_out) {
    if (!(hi > lo)) {
        if (step_out) *step_out = 1;
        return {lo};
    }
    const double raw = (hi - lo) / std::max(target, 2);
    const double mag = std::pow(10.0, std::floor(std::log10(raw)));
    double step = mag;
    for (double m : {1.0, 2.0, 2.5, 5.0, 10.0})
        if (m * mag >= raw) {
            step = m * mag;
            break;
        }
    std::vector<double> t;
    const double start = std::ceil(lo / step - 1e-9) * step;
    for (double v = start; v <= hi + step * 1e-9; v += step) t.push_back(std::fabs(v) < step * 1e-9 ? 0.0 : v);
    if (step_out) *step_out = step;
    return t;
}

// ---- markers & line styles --------------------------------------------------------------------

bool is_marker(char c) { return std::string("o.,sv^<>*+xXDdph|_8P1234").find(c) != std::string::npos; }

std::string dasharray(const std::string& ls, double lw) {
    auto scale = [&](std::initializer_list<double> v) {
        std::string s;
        for (double x : v) s += (s.empty() ? "" : ",") + num(x * lw);
        return s;
    };
    if (ls == "--" || ls == "dashed") return scale({3.7, 1.6});
    if (ls == "-." || ls == "dashdot") return scale({6.4, 1.6, 1, 1.6});
    if (ls == ":" || ls == "dotted") return scale({1, 1.65});
    return "";
}

bool no_line(const std::string& ls) { return ls == "none" || ls == "None" || ls == " " || ls == "''"; }

/// SVG element drawing one marker of size s (points, already in px) at (x, y).
std::string marker_svg(const std::string& m, double x, double y, double s, const std::string& attrs) {
    const double r = s / 2;
    std::ostringstream o;
    auto poly = [&](std::initializer_list<std::pair<double, double>> pts) {
        o << "<polygon points=\"";
        for (auto [px, py] : pts) o << num(x + px * r) << "," << num(y + py * r) << " ";
        o << "\" " << attrs << "/>";
    };
    if (m == "o" || m == "8") o << "<circle cx=\"" << num(x) << "\" cy=\"" << num(y) << "\" r=\"" << num(r) << "\" " << attrs << "/>";
    else if (m == ".") o << "<circle cx=\"" << num(x) << "\" cy=\"" << num(y) << "\" r=\"" << num(r * 0.5) << "\" " << attrs << "/>";
    else if (m == ",") o << "<rect x=\"" << num(x - 0.5) << "\" y=\"" << num(y - 0.5) << "\" width=\"1\" height=\"1\" " << attrs << "/>";
    else if (m == "s") poly({{-1, -1}, {1, -1}, {1, 1}, {-1, 1}});
    else if (m == "^") poly({{0, -1}, {1, 1}, {-1, 1}});
    else if (m == "v") poly({{0, 1}, {1, -1}, {-1, -1}});
    else if (m == "<") poly({{-1, 0}, {1, -1}, {1, 1}});
    else if (m == ">") poly({{1, 0}, {-1, -1}, {-1, 1}});
    else if (m == "D") poly({{0, -1}, {1, 0}, {0, 1}, {-1, 0}});
    else if (m == "d") poly({{0, -1}, {0.6, 0}, {0, 1}, {-0.6, 0}});
    else if (m == "p") poly({{0, -1}, {0.95, -0.31}, {0.59, 0.81}, {-0.59, 0.81}, {-0.95, -0.31}});
    else if (m == "h") poly({{0, -1}, {0.87, -0.5}, {0.87, 0.5}, {0, 1}, {-0.87, 0.5}, {-0.87, -0.5}});
    else if (m == "*")
        poly({{0, -1}, {0.22, -0.31}, {0.95, -0.31}, {0.36, 0.12}, {0.59, 0.81}, {0, 0.38}, {-0.59, 0.81},
              {-0.36, 0.12}, {-0.95, -0.31}, {-0.22, -0.31}});
    else if (m == "P" || m == "X") poly({{-0.35, -1}, {0.35, -1}, {0.35, -0.35}, {1, -0.35}, {1, 0.35}, {0.35, 0.35},
                                         {0.35, 1}, {-0.35, 1}, {-0.35, 0.35}, {-1, 0.35}, {-1, -0.35}, {-0.35, -0.35}});
    else {
        // stroked markers: + x | _
        std::string path;
        if (m == "+") path = "M" + num(x - r) + " " + num(y) + "H" + num(x + r) + "M" + num(x) + " " + num(y - r) + "V" + num(y + r);
        else if (m == "x") path = "M" + num(x - r) + " " + num(y - r) + "L" + num(x + r) + " " + num(y + r) + "M" + num(x - r) + " " + num(y + r) + "L" + num(x + r) + " " + num(y - r);
        else if (m == "|") path = "M" + num(x) + " " + num(y - r) + "V" + num(y + r);
        else if (m == "_") path = "M" + num(x - r) + " " + num(y) + "H" + num(x + r);
        else path = "M" + num(x - r) + " " + num(y) + "H" + num(x + r) + "M" + num(x) + " " + num(y - r) + "V" + num(y + r);
        o << "<path d=\"" << path << "\" " << attrs << "/>";
    }
    return o.str();
}

bool stroked_marker(const std::string& m) { return m == "+" || m == "x" || m == "|" || m == "_" || m == "1" || m == "2" || m == "3" || m == "4"; }

} // namespace

// ---- artists ---------------------------------------------------------------------------------

namespace detail {

struct Artist {
    enum Kind { Line, Scatter, Bars, Fill, HLine, VLine, Image, Text, Wedges, Contour, ErrorBars } kind;
    std::vector<double> x, y, y2, sizes, values, xerr;
    std::vector<std::string> colors, labels, texts;
    RGBA color, edge{0, 0, 0, 0};
    std::string label, linestyle = "-", marker, cmap, ha, va, origin, histtype;
    double linewidth = 1.5, markersize = 6, alpha = 1, width = 0.8, fontsize = 10, capsize = 0;
    double vmin = NaN, vmax = NaN, startangle = 0;
    std::size_t rows = 0, cols = 0, levels = 0;
    std::vector<double> extent;
    std::vector<double> level_values, linewidths; // contour: explicit levels; contour lines: widths
    bool horizontal = false, has_edge = false, filled = true;
};

struct AxesImpl {
    int nrows = 1, ncols = 1, index = 1;
    std::vector<Artist> artists;
    std::size_t cycle = 0;
    std::string title, xlabel, ylabel, legend_loc, aspect = "auto";
    bool legend = false, grid = false, axis_on = true, colorbar = false;
    std::string colorbar_label;
    double xlo = NaN, xhi = NaN, ylo = NaN, yhi = NaN;
    bool xlog = false, ylog = false;
    std::vector<double> xticks, yticks;
    std::vector<std::string> xticklabels, yticklabels;
    bool xticks_set = false, yticks_set = false;

    RGBA next_color() { return hex(kCycle[cycle++ % 10]); }
};

} // namespace detail

using detail::Artist;
using detail::AxesImpl;

namespace {

double tx(double v, bool log) { return log ? (v > 0 ? std::log10(v) : NaN) : v; }

struct Limits {
    double xlo, xhi, ylo, yhi;
};

Limits compute_limits(const AxesImpl& a) {
    double xlo = INFINITY, xhi = -INFINITY, ylo = INFINITY, yhi = -INFINITY;
    bool sticky_y0 = false, sticky_x0 = false, tight = false;
    auto addx = [&](double v) {
        v = tx(v, a.xlog);
        if (std::isfinite(v)) { xlo = std::min(xlo, v); xhi = std::max(xhi, v); }
    };
    auto addy = [&](double v) {
        v = tx(v, a.ylog);
        if (std::isfinite(v)) { ylo = std::min(ylo, v); yhi = std::max(yhi, v); }
    };
    for (const auto& ar : a.artists) {
        switch (ar.kind) {
        case Artist::Line:
        case Artist::Scatter:
            for (double v : ar.x) addx(v);
            for (double v : ar.y) addy(v);
            break;
        case Artist::ErrorBars:
            for (std::size_t i = 0; i < ar.x.size(); ++i) {
                const double ye = ar.values.empty() ? 0 : ar.values[ar.values.size() == 1 ? 0 : i];
                const double xe = ar.xerr.empty() ? 0 : ar.xerr[ar.xerr.size() == 1 ? 0 : i];
                addx(ar.x[i] - xe); addx(ar.x[i] + xe);
                addy(ar.y[i] - ye); addy(ar.y[i] + ye);
            }
            break;
        case Artist::Fill:
            for (double v : ar.x) addx(v);
            for (double v : ar.y) addy(v);
            for (double v : ar.y2) addy(v);
            break;
        case Artist::Bars:
            for (std::size_t i = 0; i < ar.x.size(); ++i) {
                const double b = ar.y2.empty() ? 0 : ar.y2[ar.y2.size() == 1 ? 0 : i];
                if (ar.horizontal) {
                    addy(ar.x[i] - ar.width / 2); addy(ar.x[i] + ar.width / 2);
                    addx(b); addx(b + ar.y[i]);
                    sticky_x0 = true;
                } else {
                    addx(ar.x[i] - ar.width / 2); addx(ar.x[i] + ar.width / 2);
                    addy(b); addy(b + ar.y[i]);
                    sticky_y0 = true;
                }
            }
            break;
        case Artist::Image:
            addx(ar.extent[0]); addx(ar.extent[1]); addy(ar.extent[2]); addy(ar.extent[3]);
            tight = true;
            break;
        case Artist::Contour:
            for (double v : ar.x) addx(v);
            for (double v : ar.y) addy(v);
            tight = true;
            break;
        case Artist::Wedges:
            addx(-1.25); addx(1.25); addy(-1.25); addy(1.25);
            tight = true;
            break;
        case Artist::Text:
            addx(ar.x[0]); addy(ar.y[0]);
            break;
        case Artist::HLine:
            addy(ar.y[0]);
            break;
        case Artist::VLine:
            addx(ar.x[0]);
            break;
        }
    }
    if (!std::isfinite(xlo)) { xlo = a.xlog ? 0 : -0.05; xhi = a.xlog ? 1 : 1.05; }
    if (!std::isfinite(ylo)) { ylo = a.ylog ? 0 : -0.05; yhi = a.ylog ? 1 : 1.05; }
    auto pad = [&](double& lo, double& hi, bool sticky0) {
        if (hi == lo) {
            const double d = lo == 0 ? 0.5 : std::fabs(lo) * 0.05;
            lo -= d; hi += d;
            return;
        }
        if (tight) return;
        const double m = (hi - lo) * 0.05;
        const bool lo0 = sticky0 && lo == 0, hi0 = sticky0 && hi == 0;
        if (!lo0) lo -= m;
        if (!hi0) hi += m;
    };
    pad(xlo, xhi, sticky_x0);
    pad(ylo, yhi, sticky_y0);
    Limits l{xlo, xhi, ylo, yhi};
    // origin="upper" images run their y axis downwards (row 0 on top), like matplotlib
    for (const auto& ar : a.artists)
        if (ar.kind == Artist::Image && ar.extent[2] > ar.extent[3]) std::swap(l.ylo, l.yhi);
    if (!std::isnan(a.xlo)) l.xlo = tx(a.xlo, a.xlog);
    if (!std::isnan(a.xhi)) l.xhi = tx(a.xhi, a.xlog);
    if (!std::isnan(a.ylo)) l.ylo = tx(a.ylo, a.ylog);
    if (!std::isnan(a.yhi)) l.yhi = tx(a.yhi, a.ylog);
    return l;
}

/// Marching-squares-free filled contours: each grid cell is split in two triangles and
/// every triangle is clipped against each level band (exact polygon bands).
void contour_band_polys(const Artist& ar, const std::vector<double>& lv,
                        std::vector<std::vector<std::vector<std::pair<double, double>>>>& bands) {
    bands.assign(lv.size() - 1, {});
    auto clip = [](std::vector<std::array<double, 3>> poly, double lo, double hi) {
        auto cut = [](const std::vector<std::array<double, 3>>& in, double t, bool keep_above) {
            std::vector<std::array<double, 3>> out;
            for (std::size_t i = 0; i < in.size(); ++i) {
                const auto& p = in[i];
                const auto& q = in[(i + 1) % in.size()];
                const bool pin = keep_above ? p[2] >= t : p[2] <= t;
                const bool qin = keep_above ? q[2] >= t : q[2] <= t;
                if (pin) out.push_back(p);
                if (pin != qin) {
                    const double f = (t - p[2]) / (q[2] - p[2]);
                    out.push_back({p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1]), t});
                }
            }
            return out;
        };
        poly = cut(poly, lo, true);
        if (poly.size() >= 3) poly = cut(poly, hi, false);
        return poly;
    };
    for (std::size_t i = 0; i + 1 < ar.rows; ++i)
        for (std::size_t j = 0; j + 1 < ar.cols; ++j) {
            auto P = [&](std::size_t r, std::size_t c) {
                return std::array<double, 3>{ar.x[c], ar.y[r], ar.values[r * ar.cols + c]};
            };
            const std::array<std::array<std::array<double, 3>, 3>, 2> tris = {
                {{P(i, j), P(i, j + 1), P(i + 1, j + 1)}, {P(i, j), P(i + 1, j + 1), P(i + 1, j)}}};
            for (const auto& t : tris) {
                if (std::isnan(t[0][2]) || std::isnan(t[1][2]) || std::isnan(t[2][2])) continue;
                const double zmin = std::min({t[0][2], t[1][2], t[2][2]}), zmax = std::max({t[0][2], t[1][2], t[2][2]});
                for (std::size_t b = 0; b + 1 < lv.size(); ++b) {
                    if (zmax < lv[b] || zmin > lv[b + 1]) continue;
                    auto poly = clip({t[0], t[1], t[2]}, lv[b], lv[b + 1]);
                    if (poly.size() < 3) continue;
                    std::vector<std::pair<double, double>> pts;
                    for (auto& p : poly) pts.emplace_back(p[0], p[1]);
                    bands[b].push_back(std::move(pts));
                }
            }
        }
}

std::vector<double> contour_levels(const Artist& ar) {
    if (!ar.level_values.empty()) {
        auto lv = ar.level_values;
        std::sort(lv.begin(), lv.end());
        return lv;
    }
    double lo = INFINITY, hi = -INFINITY;
    for (double v : ar.values)
        if (std::isfinite(v)) { lo = std::min(lo, v); hi = std::max(hi, v); }
    double step = 1;
    auto t = nice_ticks(lo, hi, static_cast<int>(ar.levels), &step);
    std::vector<double> lv;
    double s = std::floor(lo / step) * step;
    while (s < hi + step * 1e-9) { lv.push_back(s); s += step; }
    lv.push_back(s);
    if (lv.size() < 2) lv = {lo, hi};
    return lv;
}

/// The levels contour lines are drawn at: those strictly inside the data range (matplotlib's
/// rule), or the data minimum alone when none is.
std::vector<double> contour_line_levels(const Artist& ar) {
    double lo = INFINITY, hi = -INFINITY;
    for (double v : ar.values)
        if (std::isfinite(v)) { lo = std::min(lo, v); hi = std::max(hi, v); }
    std::vector<double> out;
    for (double l : contour_levels(ar))
        if (l > lo && l < hi) out.push_back(l);
    if (out.empty() && std::isfinite(lo)) out.push_back(lo);
    return out;
}

/// Iso-lines of one level over the triangles contour_band_polys uses (so they follow the
/// filled bands' edges exactly), joined into polylines through the grid edges they cross.
std::vector<std::vector<std::pair<double, double>>> contour_lines(const Artist& ar, double level) {
    struct Seg {
        std::uint64_t key[2];
        std::pair<double, double> p[2];
        bool used = false;
    };
    std::vector<Seg> segs;
    const std::size_t cols = ar.cols;
    auto point = [&](std::uint64_t v) { return std::pair<double, double>{ar.x[v % cols], ar.y[v / cols]}; };
    for (std::size_t i = 0; i + 1 < ar.rows; ++i)
        for (std::size_t j = 0; j + 1 < cols; ++j) {
            const std::array<std::uint64_t, 4> v = {i * cols + j, i * cols + j + 1, (i + 1) * cols + j + 1, (i + 1) * cols + j};
            for (const auto& t : {std::array<int, 3>{0, 1, 2}, std::array<int, 3>{0, 2, 3}}) {
                Seg s;
                int n = 0;
                bool missing = false;
                for (int e = 0; e < 3 && !missing; ++e) {
                    const std::uint64_t a = v[t[e]], b = v[t[(e + 1) % 3]];
                    const double za = ar.values[a], zb = ar.values[b];
                    if (std::isnan(za) || std::isnan(zb)) { missing = true; break; }
                    if ((za >= level) == (zb >= level)) continue;
                    if (n < 2) {
                        const double f = (level - za) / (zb - za);
                        const auto pa = point(a), pb = point(b);
                        s.key[n] = (std::min(a, b) << 32) | std::max(a, b);
                        s.p[n] = {pa.first + f * (pb.first - pa.first), pa.second + f * (pb.second - pa.second)};
                    }
                    ++n;
                }
                if (!missing && n == 2) segs.push_back(s);
            }
        }
    std::unordered_multimap<std::uint64_t, std::size_t> at;
    for (std::size_t k = 0; k < segs.size(); ++k) {
        at.emplace(segs[k].key[0], k);
        at.emplace(segs[k].key[1], k);
    }
    auto unused_at = [&](std::uint64_t key) -> long {
        auto [lo, hi] = at.equal_range(key);
        for (auto it = lo; it != hi; ++it)
            if (!segs[it->second].used) return static_cast<long>(it->second);
        return -1;
    };
    std::vector<std::vector<std::pair<double, double>>> lines;
    for (auto& s : segs) {
        if (s.used) continue;
        s.used = true;
        std::deque<std::pair<double, double>> pts = {s.p[0], s.p[1]};
        for (int dir = 0; dir < 2; ++dir) { // forward from the second end, then back from the first
            std::uint64_t key = s.key[dir == 0 ? 1 : 0];
            for (long n; (n = unused_at(key)) >= 0;) {
                Seg& t = segs[static_cast<std::size_t>(n)];
                t.used = true;
                const int far = t.key[0] == key ? 1 : 0;
                if (dir == 0) pts.push_back(t.p[far]); else pts.push_front(t.p[far]);
                key = t.key[far];
            }
        }
        lines.emplace_back(pts.begin(), pts.end());
    }
    return lines;
}

/// Color-mapped artist providing the colorbar (cmap, vmin, vmax).
const Artist* mappable(const AxesImpl& a) {
    for (auto it = a.artists.rbegin(); it != a.artists.rend(); ++it)
        if (it->kind == Artist::Image || it->kind == Artist::Contour || (it->kind == Artist::Scatter && !it->values.empty()))
            return &*it;
    return nullptr;
}

void mapped_range(const Artist& ar, double& lo, double& hi) {
    lo = ar.vmin;
    hi = ar.vmax;
    if (ar.kind == Artist::Contour) {
        auto lv = ar.filled ? contour_levels(ar) : contour_line_levels(ar);
        lo = lv.front();
        hi = lv.back();
        if (!(hi > lo)) hi = lo + 1;
        return;
    }
    if (std::isnan(lo) || std::isnan(hi)) {
        double mn = INFINITY, mx = -INFINITY;
        for (double v : ar.values)
            if (std::isfinite(v)) { mn = std::min(mn, v); mx = std::max(mx, v); }
        if (std::isnan(lo)) lo = mn;
        if (std::isnan(hi)) hi = mx;
    }
    if (!(hi > lo)) hi = lo + 1;
}

} // namespace

// ---- Axes ---------------------------------------------------------------------------------------

Axes::Axes(int nrows, int ncols, int index) : impl_(std::make_shared<AxesImpl>()) {
    if (nrows < 1 || ncols < 1 || index < 1 || index > nrows * ncols)
        throw std::invalid_argument("subplot: index " + std::to_string(index) + " out of range for a " +
                                    std::to_string(nrows) + "x" + std::to_string(ncols) + " grid");
    impl_->nrows = nrows;
    impl_->ncols = ncols;
    impl_->index = index;
}

void Axes::plot(const std::vector<double>& x, const std::vector<double>& y, const std::string& fmt,
                const std::string& color, const std::string& label, double linewidth, const std::string& linestyle,
                const std::string& marker, double markersize, double alpha) {
    if (x.size() != y.size())
        throw std::invalid_argument("x and y must have same first dimension, but have shapes (" +
                                    std::to_string(x.size()) + ",) and (" + std::to_string(y.size()) + ",)");
    Artist a;
    a.kind = Artist::Line;
    a.x = x;
    a.y = y;
    // parse fmt: [color][marker][line] in any order
    std::string fcolor, fmarker, fline;
    for (std::size_t i = 0; i < fmt.size();) {
        if (fmt.compare(i, 2, "--") == 0 || fmt.compare(i, 2, "-.") == 0) { fline = fmt.substr(i, 2); i += 2; }
        else if (fmt[i] == '-' || fmt[i] == ':') { fline = fmt.substr(i, 1); ++i; }
        else if (fmt[i] == 'C' && i + 1 < fmt.size() && std::isdigit(static_cast<unsigned char>(fmt[i + 1]))) { fcolor = fmt.substr(i, 2); i += 2; }
        else if (std::string("bgrcmykw").find(fmt[i]) != std::string::npos) { fcolor = fmt.substr(i, 1); ++i; }
        else if (is_marker(fmt[i])) { fmarker = fmt.substr(i, 1); ++i; }
        else throw std::invalid_argument("unrecognized character '" + fmt.substr(i, 1) + "' in format string '" + fmt + "'");
    }
    const std::string c = !color.empty() ? color : fcolor;
    a.color = c.empty() ? impl_->next_color() : parse_color(c);
    a.marker = !marker.empty() ? marker : fmarker;
    a.linestyle = !linestyle.empty() ? linestyle : !fline.empty() ? fline : (!fmarker.empty() ? "none" : "-");
    if (!std::isnan(linewidth)) a.linewidth = linewidth;
    if (!std::isnan(markersize)) a.markersize = markersize;
    if (!std::isnan(alpha)) a.alpha = alpha;
    a.label = label;
    impl_->artists.push_back(std::move(a));
}

void Axes::scatter(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& sizes,
                   const std::vector<std::string>& colors, const std::vector<double>& values, const std::string& cmap,
                   double vmin, double vmax, const std::string& marker, const std::string& label, double alpha,
                   const std::string& edgecolor) {
    if (x.size() != y.size()) throw std::invalid_argument("scatter: x and y must be the same size");
    if (!values.empty() && values.size() != x.size()) throw std::invalid_argument("scatter: c must have one value per point");
    Artist a;
    a.kind = Artist::Scatter;
    a.x = x;
    a.y = y;
    a.sizes = sizes;
    a.values = values;
    a.cmap = cmap;
    a.vmin = vmin;
    a.vmax = vmax;
    a.marker = marker.empty() ? "o" : marker;
    a.label = label;
    if (!std::isnan(alpha)) a.alpha = alpha;
    if (!edgecolor.empty()) { a.edge = parse_color(edgecolor); a.has_edge = true; }
    if (values.empty()) {
        if (colors.empty()) a.color = impl_->next_color();
        else if (colors.size() == 1) a.color = parse_color(colors[0]);
        else {
            a.colors = colors;
            a.color = parse_color(colors[0]);
        }
    }
    if (!values.empty()) Colormap{cmap}; // validate early
    impl_->artists.push_back(std::move(a));
}

void Axes::bar(const std::vector<double>& x, const std::vector<double>& height, double width,
               const std::vector<double>& bottom, const std::vector<std::string>& colors, const std::string& label,
               const std::string& edgecolor, double alpha, bool horizontal) {
    if (x.size() != height.size()) throw std::invalid_argument("bar: x and height must be the same size");
    Artist a;
    a.kind = Artist::Bars;
    a.x = x;
    a.y = height;
    a.y2 = bottom;
    a.width = std::isnan(width) ? 0.8 : width;
    a.horizontal = horizontal;
    if (colors.empty()) a.color = impl_->next_color();
    else {
        a.color = parse_color(colors[0]);
        if (colors.size() > 1) a.colors = colors;
    }
    if (!edgecolor.empty()) { a.edge = parse_color(edgecolor); a.has_edge = true; }
    if (!std::isnan(alpha)) a.alpha = alpha;
    a.label = label;
    impl_->artists.push_back(std::move(a));
}

std::vector<double> Axes::hist(const std::vector<double>& data, std::size_t bins, double lo, double hi, bool density,
                               const std::string& color, const std::string& label, double alpha,
                               const std::string& edgecolor, const std::string& histtype) {
    if (bins == 0) throw std::invalid_argument("hist: bins must be positive");
    double mn = INFINITY, mx = -INFINITY;
    for (double v : data)
        if (std::isfinite(v)) { mn = std::min(mn, v); mx = std::max(mx, v); }
    if (!std::isfinite(mn)) { mn = 0; mx = 1; }
    if (std::isnan(lo)) lo = mn;
    if (std::isnan(hi)) hi = mx;
    if (hi == lo) { lo -= 0.5; hi += 0.5; }
    const double w = (hi - lo) / static_cast<double>(bins);
    std::vector<double> counts(bins, 0.0);
    std::size_t total = 0;
    for (double v : data) {
        if (!std::isfinite(v) || v < lo || v > hi) continue;
        std::size_t b = static_cast<std::size_t>((v - lo) / w);
        counts[std::min(b, bins - 1)] += 1;
        ++total;
    }
    if (density && total > 0)
        for (auto& c : counts) c /= static_cast<double>(total) * w;
    std::vector<double> centers(bins);
    for (std::size_t i = 0; i < bins; ++i) centers[i] = lo + (static_cast<double>(i) + 0.5) * w;
    if (histtype == "step") {
        std::vector<double> xs, ys;
        xs.push_back(lo);
        ys.push_back(0);
        for (std::size_t i = 0; i < bins; ++i) {
            xs.push_back(lo + static_cast<double>(i) * w);
            ys.push_back(counts[i]);
            xs.push_back(lo + static_cast<double>(i + 1) * w);
            ys.push_back(counts[i]);
        }
        xs.push_back(hi);
        ys.push_back(0);
        plot(xs, ys, "", color, label, NaN, "-", "", NaN, alpha);
    } else {
        bar(centers, counts, w, {}, color.empty() ? std::vector<std::string>{} : std::vector<std::string>{color}, label,
            edgecolor, alpha, false);
    }
    return counts;
}

void Axes::fill_between(const std::vector<double>& x, const std::vector<double>& y1, const std::vector<double>& y2,
                        const std::string& color, double alpha, const std::string& label) {
    if (x.size() != y1.size() || (y2.size() != x.size() && y2.size() != 1))
        throw std::invalid_argument("fill_between: x, y1 and y2 must be the same size");
    Artist a;
    a.kind = Artist::Fill;
    a.x = x;
    a.y = y1;
    a.y2 = y2.size() == 1 ? std::vector<double>(x.size(), y2[0]) : y2;
    a.color = color.empty() ? impl_->next_color() : parse_color(color);
    a.alpha = std::isnan(alpha) ? 1.0 : alpha;
    a.label = label;
    impl_->artists.push_back(std::move(a));
}

void Axes::errorbar(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& yerr,
                    const std::vector<double>& xerr, const std::string& fmt, const std::string& color,
                    const std::string& label, double capsize) {
    plot(x, y, fmt, color, label, NaN, "", "", NaN, NaN);
    Artist e;
    e.kind = Artist::ErrorBars;
    e.x = x;
    e.y = y;
    e.values = yerr;
    e.xerr = xerr;
    e.color = impl_->artists.back().color;
    e.capsize = std::isnan(capsize) ? 0 : capsize;
    e.linewidth = impl_->artists.back().linewidth;
    impl_->artists.push_back(std::move(e));
}

void Axes::axhline(double y, const std::string& color, const std::string& linestyle, double linewidth) {
    Artist a;
    a.kind = Artist::HLine;
    a.y = {y};
    a.color = color.empty() ? impl_->next_color() : parse_color(color);
    a.linestyle = linestyle.empty() ? "-" : linestyle;
    if (!std::isnan(linewidth)) a.linewidth = linewidth;
    impl_->artists.push_back(std::move(a));
}

void Axes::axvline(double x, const std::string& color, const std::string& linestyle, double linewidth) {
    Artist a;
    a.kind = Artist::VLine;
    a.x = {x};
    a.color = color.empty() ? impl_->next_color() : parse_color(color);
    a.linestyle = linestyle.empty() ? "-" : linestyle;
    if (!std::isnan(linewidth)) a.linewidth = linewidth;
    impl_->artists.push_back(std::move(a));
}

void Axes::imshow(const std::vector<double>& data, std::size_t rows, std::size_t cols, const std::string& cmap,
                  double vmin, double vmax, const std::vector<double>& extent, const std::string& origin,
                  const std::string& aspect) {
    if (rows * cols != data.size()) throw std::invalid_argument("imshow: data size does not match rows x cols");
    Artist a;
    a.kind = Artist::Image;
    a.values = data;
    a.rows = rows;
    a.cols = cols;
    a.cmap = cmap;
    Colormap{cmap};
    a.vmin = vmin;
    a.vmax = vmax;
    a.origin = origin.empty() ? "upper" : origin;
    if (extent.size() == 4) a.extent = extent;
    else if (a.origin == "lower")
        a.extent = {-0.5, static_cast<double>(cols) - 0.5, -0.5, static_cast<double>(rows) - 0.5};
    else
        a.extent = {-0.5, static_cast<double>(cols) - 0.5, static_cast<double>(rows) - 0.5, -0.5};
    impl_->aspect = aspect.empty() ? "equal" : aspect;
    impl_->artists.push_back(std::move(a));
}

void Axes::contourf(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& z,
                    std::size_t levels, const std::string& cmap) {
    if (x.size() * y.size() != z.size()) throw std::invalid_argument("contourf: z must have len(y) rows of len(x) values");
    if (x.size() < 2 || y.size() < 2) throw std::invalid_argument("contourf: needs at least a 2 x 2 grid");
    Artist a;
    a.kind = Artist::Contour;
    a.x = x;
    a.y = y;
    a.values = z;
    a.rows = y.size();
    a.cols = x.size();
    a.levels = levels == 0 ? 7 : levels;
    a.cmap = cmap;
    Colormap{cmap};
    impl_->artists.push_back(std::move(a));
}

void Axes::contour(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& z,
                   const std::vector<double>& levels, std::size_t nlevels, const std::string& cmap,
                   const std::vector<std::string>& colors, const std::vector<double>& linewidths,
                   const std::string& linestyle) {
    if (x.size() * y.size() != z.size()) throw std::invalid_argument("contour: z must have len(y) rows of len(x) values");
    if (x.size() < 2 || y.size() < 2) throw std::invalid_argument("contour: needs at least a 2 x 2 grid");
    Artist a;
    a.kind = Artist::Contour;
    a.filled = false;
    a.x = x;
    a.y = y;
    a.values = z;
    a.rows = y.size();
    a.cols = x.size();
    a.levels = nlevels == 0 ? 7 : nlevels;
    a.level_values = levels;
    a.cmap = cmap;
    a.colors = colors;
    a.linewidths = linewidths;
    a.linestyle = linestyle;
    Colormap{cmap};
    for (const auto& c : colors) parse_color(c);
    impl_->artists.push_back(std::move(a));
}

void Axes::pie(const std::vector<double>& values, const std::vector<std::string>& labels,
               const std::vector<std::string>& colors, const std::vector<std::string>& pct_labels, double startangle) {
    Artist a;
    a.kind = Artist::Wedges;
    a.values = values;
    a.labels = labels;
    a.texts = pct_labels;
    for (std::size_t i = 0; i < values.size(); ++i)
        a.colors.push_back(i < colors.size() ? colors[i] : css(impl_->next_color()));
    a.startangle = std::isnan(startangle) ? 0 : startangle;
    impl_->aspect = "equal";
    impl_->axis_on = false;
    impl_->artists.push_back(std::move(a));
}

void Axes::text(double x, double y, const std::string& s, const std::string& color, double fontsize,
                const std::string& ha, const std::string& va) {
    Artist a;
    a.kind = Artist::Text;
    a.x = {x};
    a.y = {y};
    a.label = s;
    a.color = color.empty() ? RGBA{0, 0, 0, 1} : parse_color(color);
    a.fontsize = std::isnan(fontsize) ? 10 : fontsize;
    a.ha = ha.empty() ? "left" : ha;
    a.va = va.empty() ? "baseline" : va;
    impl_->artists.push_back(std::move(a));
}

void Axes::colorbar(const std::string& label) {
    if (!mappable(*impl_))
        throw std::runtime_error("No mappable was found to use for colorbar creation (use imshow, contourf or scatter with c=)");
    impl_->colorbar = true;
    impl_->colorbar_label = label;
}

void Axes::set_title(const std::string& t) { impl_->title = t; }
void Axes::set_xlabel(const std::string& l) { impl_->xlabel = l; }
void Axes::set_ylabel(const std::string& l) { impl_->ylabel = l; }
void Axes::set_xlim(double lo, double hi) { impl_->xlo = lo; impl_->xhi = hi; }
void Axes::set_ylim(double lo, double hi) { impl_->ylo = lo; impl_->yhi = hi; }

std::vector<double> Axes::get_xlim() const {
    auto l = compute_limits(*impl_);
    return impl_->xlog ? std::vector<double>{std::pow(10, l.xlo), std::pow(10, l.xhi)} : std::vector<double>{l.xlo, l.xhi};
}
std::vector<double> Axes::get_ylim() const {
    auto l = compute_limits(*impl_);
    return impl_->ylog ? std::vector<double>{std::pow(10, l.ylo), std::pow(10, l.yhi)} : std::vector<double>{l.ylo, l.yhi};
}

void Axes::set_xscale(const std::string& s) {
    if (s != "linear" && s != "log") throw std::invalid_argument("unsupported scale '" + s + "' (use 'linear' or 'log')");
    impl_->xlog = s == "log";
}
void Axes::set_yscale(const std::string& s) {
    if (s != "linear" && s != "log") throw std::invalid_argument("unsupported scale '" + s + "' (use 'linear' or 'log')");
    impl_->ylog = s == "log";
}
void Axes::set_xticks(const std::vector<double>& t, const std::vector<std::string>& l) {
    impl_->xticks = t;
    impl_->xticklabels = l;
    impl_->xticks_set = true;
}
void Axes::set_yticks(const std::vector<double>& t, const std::vector<std::string>& l) {
    impl_->yticks = t;
    impl_->yticklabels = l;
    impl_->yticks_set = true;
}
void Axes::grid(bool v) { impl_->grid = v; }
void Axes::legend(const std::string& loc) {
    impl_->legend = true;
    impl_->legend_loc = loc.empty() ? "best" : loc;
}
void Axes::set_aspect(const std::string& a) {
    if (a != "equal" && a != "auto") throw std::invalid_argument("aspect must be 'equal' or 'auto'");
    impl_->aspect = a;
}
void Axes::set_axis_on(bool on) { impl_->axis_on = on; }
void Axes::cla() {
    const int r = impl_->nrows, c = impl_->ncols, i = impl_->index;
    *impl_ = AxesImpl{};
    impl_->nrows = r;
    impl_->ncols = c;
    impl_->index = i;
}
std::size_t Axes::num_artists() const { return impl_->artists.size(); }
std::vector<int> Axes::grid_cell() const { return {impl_->nrows, impl_->ncols, impl_->index}; }

// ---- rendering -----------------------------------------------------------------------------------

std::string Axes::render_svg(double X, double Y, double W, double H, double dpi, int id) const {
    const AxesImpl& a = *impl_;
    const double pt = dpi / 72.0;    // pixels per point
    const double fs = 10 * pt;       // default font size (px)
    std::ostringstream o;

    // colorbar takes room on the right
    double cbx = 0, cbw = 0;
    if (a.colorbar) {
        cbw = std::max(10.0, W * 0.05);
        cbx = X + W - cbw - fs * 4;
        W -= cbw + fs * 5.5;
    }

    Limits L = compute_limits(a);
    if (a.aspect == "equal" && L.xhi > L.xlo && L.yhi != L.ylo) {
        const double dx = L.xhi - L.xlo, dy = std::fabs(L.yhi - L.ylo);
        const double s = std::min(W / dx, H / dy);
        const double nw = dx * s, nh = dy * s;
        X += (W - nw) / 2;
        Y += (H - nh) / 2;
        if (a.colorbar) cbx -= (W - nw) / 2;
        W = nw;
        H = nh;
    }
    auto px = [&](double v) { return X + (tx(v, a.xlog) - L.xlo) / (L.xhi - L.xlo) * W; };
    auto py = [&](double v) { return Y + H - (tx(v, a.ylog) - L.ylo) / (L.yhi - L.ylo) * H; };
    const std::string clip = "clip" + std::to_string(id);

    o << "<defs><clipPath id=\"" << clip << "\"><rect x=\"" << num(X) << "\" y=\"" << num(Y) << "\" width=\"" << num(W)
      << "\" height=\"" << num(H) << "\"/></clipPath></defs>\n";
    if (a.axis_on) o << "<rect x=\"" << num(X) << "\" y=\"" << num(Y) << "\" width=\"" << num(W) << "\" height=\"" << num(H) << "\" fill=\"#ffffff\"/>\n";

    // ticks
    auto make_ticks = [&](bool xaxis, std::vector<double>& pos, std::vector<std::string>& labels) {
        const bool log = xaxis ? a.xlog : a.ylog;
        const bool set = xaxis ? a.xticks_set : a.yticks_set;
        const double lo = xaxis ? L.xlo : L.ylo, hi = xaxis ? L.xhi : L.yhi;
        if (set) {
            pos = xaxis ? a.xticks : a.yticks;
            labels = xaxis ? a.xticklabels : a.yticklabels;
            if (labels.size() != pos.size()) {
                labels.clear();
                double step = pos.size() > 1 ? std::fabs(pos[1] - pos[0]) : 1;
                for (double p : pos) labels.push_back(tick_label(p, step));
            }
            return;
        }
        if (log) {
            for (double e = std::ceil(std::min(lo, hi) - 1e-9); e <= std::max(lo, hi) + 1e-9; e += 1) {
                pos.push_back(std::pow(10.0, e));
                const int ie = static_cast<int>(e);
                labels.push_back(ie == 0 ? "1" : ie == 1 ? "10" : "$10^{" + std::to_string(ie) + "}$");
            }
            return;
        }
        double step = 1;
        const double len = xaxis ? W : H;
        const int target = std::clamp(static_cast<int>(len / (xaxis ? 75.0 : 50.0)), 3, 9);
        pos = nice_ticks(std::min(lo, hi), std::max(lo, hi), target, &step);
        for (double p : pos) labels.push_back(tick_label(p, step));
    };
    std::vector<double> xt, yt;
    std::vector<std::string> xl, yl;
    make_ticks(true, xt, xl);
    make_ticks(false, yt, yl);
    auto inside_x = [&](double v) { const double p = px(v); return p >= X - 0.5 && p <= X + W + 0.5; };
    auto inside_y = [&](double v) { const double p = py(v); return p >= Y - 0.5 && p <= Y + H + 0.5; };

    if (a.grid && a.axis_on) {
        o << "<g stroke=\"#b0b0b0\" stroke-width=\"" << num(0.8 * pt) << "\" stroke-opacity=\"0.6\">";
        for (double t : xt)
            if (inside_x(t)) o << "<line x1=\"" << num(px(t)) << "\" y1=\"" << num(Y) << "\" x2=\"" << num(px(t)) << "\" y2=\"" << num(Y + H) << "\"/>";
        for (double t : yt)
            if (inside_y(t)) o << "<line x1=\"" << num(X) << "\" y1=\"" << num(py(t)) << "\" x2=\"" << num(X + W) << "\" y2=\"" << num(py(t)) << "\"/>";
        o << "</g>\n";
    }

    // artists
    o << "<g clip-path=\"url(#" << clip << ")\">\n";
    for (const auto& ar : a.artists) {
        const std::string col = css(ar.color);
        const double op = ar.alpha * ar.color.a;
        switch (ar.kind) {
        case Artist::Line: {
            if (!no_line(ar.linestyle) && ar.x.size() > 1) {
                std::string d;
                bool pen = false;
                for (std::size_t i = 0; i < ar.x.size(); ++i) {
                    const double xx = px(ar.x[i]), yy = py(ar.y[i]);
                    if (!std::isfinite(xx) || !std::isfinite(yy)) { pen = false; continue; }
                    d += (pen ? "L" : "M") + num(xx) + " " + num(yy);
                    pen = true;
                }
                const std::string da = dasharray(ar.linestyle, ar.linewidth * pt);
                o << "<path d=\"" << d << "\" fill=\"none\" stroke=\"" << col << "\" stroke-width=\"" << num(ar.linewidth * pt)
                  << "\" stroke-linejoin=\"round\" stroke-linecap=\"" << (da.empty() ? "square" : "butt") << "\"";
                if (!da.empty()) o << " stroke-dasharray=\"" << da << "\"";
                if (op < 1) o << " stroke-opacity=\"" << num(op) << "\"";
                o << "/>\n";
            }
            if (!ar.marker.empty() && ar.marker != "None" && ar.marker != "none") {
                const bool st = stroked_marker(ar.marker);
                std::string attrs = st ? "fill=\"none\" stroke=\"" + col + "\" stroke-width=\"" + num(pt) + "\""
                                       : "fill=\"" + col + "\" stroke=\"" + col + "\" stroke-width=\"" + num(0.5 * pt) + "\"";
                if (op < 1) attrs += " opacity=\"" + num(op) + "\"";
                for (std::size_t i = 0; i < ar.x.size(); ++i) {
                    const double xx = px(ar.x[i]), yy = py(ar.y[i]);
                    if (std::isfinite(xx) && std::isfinite(yy)) o << marker_svg(ar.marker, xx, yy, ar.markersize * pt, attrs);
                }
                o << "\n";
            }
            break;
        }
        case Artist::Scatter: {
            double lo = 0, hi = 1;
            if (!ar.values.empty()) mapped_range(ar, lo, hi);
            Colormap cm(ar.cmap.empty() ? "viridis" : ar.cmap);
            const bool st = stroked_marker(ar.marker);
            for (std::size_t i = 0; i < ar.x.size(); ++i) {
                const double xx = px(ar.x[i]), yy = py(ar.y[i]);
                if (!std::isfinite(xx) || !std::isfinite(yy)) continue;
                const double s = ar.sizes.empty() ? 36 : ar.sizes[ar.sizes.size() == 1 ? 0 : i % ar.sizes.size()];
                RGBA c = ar.color;
                if (!ar.values.empty()) c = cm((ar.values[i] - lo) / (hi - lo));
                else if (!ar.colors.empty()) c = parse_color(ar.colors[i % ar.colors.size()]);
                std::string attrs = st ? "fill=\"none\" stroke=\"" + css(c) + "\" stroke-width=\"" + num(pt) + "\""
                                       : "fill=\"" + css(c) + "\"";
                if (!st && ar.has_edge) attrs += " stroke=\"" + css(ar.edge) + "\" stroke-width=\"" + num(0.6 * pt) + "\"";
                if (ar.alpha * c.a < 1) attrs += " opacity=\"" + num(ar.alpha * c.a) + "\"";
                o << marker_svg(ar.marker, xx, yy, std::sqrt(std::max(s, 0.0)) * pt, attrs);
            }
            o << "\n";
            break;
        }
        case Artist::Bars: {
            for (std::size_t i = 0; i < ar.x.size(); ++i) {
                const double b = ar.y2.empty() ? 0 : ar.y2[ar.y2.size() == 1 ? 0 : i];
                double x0, x1, y0, y1;
                if (ar.horizontal) {
                    x0 = px(b); x1 = px(b + ar.y[i]);
                    y0 = py(ar.x[i] + ar.width / 2); y1 = py(ar.x[i] - ar.width / 2);
                } else {
                    x0 = px(ar.x[i] - ar.width / 2); x1 = px(ar.x[i] + ar.width / 2);
                    y0 = py(b + ar.y[i]); y1 = py(b);
                }
                if (!std::isfinite(x0 + x1 + y0 + y1)) continue;
                const RGBA c = ar.colors.empty() ? ar.color : parse_color(ar.colors[i % ar.colors.size()]);
                o << "<rect x=\"" << num(std::min(x0, x1)) << "\" y=\"" << num(std::min(y0, y1)) << "\" width=\"" << num(std::fabs(x1 - x0))
                  << "\" height=\"" << num(std::fabs(y1 - y0)) << "\" fill=\"" << css(c) << "\"";
                if (ar.alpha * c.a < 1) o << " fill-opacity=\"" << num(ar.alpha * c.a) << "\"";
                if (ar.has_edge) o << " stroke=\"" << css(ar.edge) << "\" stroke-width=\"" << num(0.8 * pt) << "\"";
                o << "/>";
            }
            o << "\n";
            break;
        }
        case Artist::Fill: {
            std::string d;
            for (std::size_t i = 0; i < ar.x.size(); ++i) d += (i ? "L" : "M") + num(px(ar.x[i])) + " " + num(py(ar.y[i]));
            for (std::size_t i = ar.x.size(); i-- > 0;) d += "L" + num(px(ar.x[i])) + " " + num(py(ar.y2[i]));
            o << "<path d=\"" << d << "Z\" fill=\"" << col << "\" fill-opacity=\"" << num(op) << "\"/>\n";
            break;
        }
        case Artist::ErrorBars: {
            o << "<g stroke=\"" << col << "\" stroke-width=\"" << num(ar.linewidth * pt) << "\">";
            const double cap = ar.capsize * pt / 2;
            for (std::size_t i = 0; i < ar.x.size(); ++i) {
                if (!ar.values.empty()) {
                    const double e = ar.values[ar.values.size() == 1 ? 0 : i];
                    const double xx = px(ar.x[i]), ya = py(ar.y[i] - e), yb = py(ar.y[i] + e);
                    o << "<line x1=\"" << num(xx) << "\" y1=\"" << num(ya) << "\" x2=\"" << num(xx) << "\" y2=\"" << num(yb) << "\"/>";
                    if (cap > 0)
                        for (double yy : {ya, yb})
                            o << "<line x1=\"" << num(xx - cap) << "\" y1=\"" << num(yy) << "\" x2=\"" << num(xx + cap) << "\" y2=\"" << num(yy) << "\"/>";
                }
                if (!ar.xerr.empty()) {
                    const double e = ar.xerr[ar.xerr.size() == 1 ? 0 : i];
                    const double yy = py(ar.y[i]), xa = px(ar.x[i] - e), xb = px(ar.x[i] + e);
                    o << "<line x1=\"" << num(xa) << "\" y1=\"" << num(yy) << "\" x2=\"" << num(xb) << "\" y2=\"" << num(yy) << "\"/>";
                    if (cap > 0)
                        for (double xx : {xa, xb})
                            o << "<line x1=\"" << num(xx) << "\" y1=\"" << num(yy - cap) << "\" x2=\"" << num(xx) << "\" y2=\"" << num(yy + cap) << "\"/>";
                }
            }
            o << "</g>\n";
            break;
        }
        case Artist::HLine:
        case Artist::VLine: {
            const bool h = ar.kind == Artist::HLine;
            const double v = h ? py(ar.y[0]) : px(ar.x[0]);
            const std::string da = dasharray(ar.linestyle, ar.linewidth * pt);
            o << "<line x1=\"" << num(h ? X : v) << "\" y1=\"" << num(h ? v : Y) << "\" x2=\"" << num(h ? X + W : v) << "\" y2=\""
              << num(h ? v : Y + H) << "\" stroke=\"" << col << "\" stroke-width=\"" << num(ar.linewidth * pt) << "\"";
            if (!da.empty()) o << " stroke-dasharray=\"" << da << "\"";
            o << "/>\n";
            break;
        }
        case Artist::Image: {
            double lo, hi;
            mapped_range(ar, lo, hi);
            Colormap cm(ar.cmap.empty() ? "viridis" : ar.cmap);
            std::vector<unsigned char> px_(ar.rows * ar.cols * 4);
            for (std::size_t r = 0; r < ar.rows; ++r)
                for (std::size_t c = 0; c < ar.cols; ++c) {
                    // first data row is drawn at the top for origin=upper, at the bottom for lower
                    const std::size_t src = (ar.origin == "lower" ? ar.rows - 1 - r : r) * ar.cols + c;
                    const RGBA k = cm((ar.values[src] - lo) / (hi - lo));
                    unsigned char* p = &px_[(r * ar.cols + c) * 4];
                    p[0] = static_cast<unsigned char>(std::lround(k.r * 255));
                    p[1] = static_cast<unsigned char>(std::lround(k.g * 255));
                    p[2] = static_cast<unsigned char>(std::lround(k.b * 255));
                    p[3] = static_cast<unsigned char>(std::lround(k.a * 255));
                }
            const double x0 = px(ar.extent[0]), x1 = px(ar.extent[1]);
            const double ya = py(ar.extent[2]), yb = py(ar.extent[3]);
            o << "<image x=\"" << num(std::min(x0, x1)) << "\" y=\"" << num(std::min(ya, yb)) << "\" width=\"" << num(std::fabs(x1 - x0))
              << "\" height=\"" << num(std::fabs(yb - ya)) << "\" preserveAspectRatio=\"none\" style=\"image-rendering:pixelated\""
              << " href=\"data:image/png;base64," << png_base64(px_, ar.cols, ar.rows) << "\"/>\n";
            break;
        }
        case Artist::Contour: {
            if (!ar.filled) {
                const auto lv = contour_line_levels(ar);
                Colormap cm(ar.cmap.empty() ? "viridis" : ar.cmap);
                const bool mono = !ar.colors.empty() &&
                                  std::all_of(ar.colors.begin(), ar.colors.end(), [&](const std::string& c) { return c == ar.colors[0]; });
                for (std::size_t k = 0; k < lv.size(); ++k) {
                    std::string d;
                    for (const auto& line : contour_lines(ar, lv[k]))
                        for (std::size_t i = 0; i < line.size(); ++i) d += (i ? "L" : "M") + num(px(line[i].first)) + " " + num(py(line[i].second));
                    if (d.empty()) continue;
                    const double t = lv.size() > 1 ? (lv[k] - lv.front()) / (lv.back() - lv.front()) : 0;
                    const RGBA c = ar.colors.empty() ? cm(t) : parse_color(ar.colors[k % ar.colors.size()]);
                    const double lw = (ar.linewidths.empty() ? 1.5 : ar.linewidths[k % ar.linewidths.size()]) * pt;
                    const std::string da = dasharray(ar.linestyle.empty() && mono && lv[k] < 0 ? "--" : ar.linestyle, lw);
                    o << "<path d=\"" << d << "\" fill=\"none\" stroke=\"" << css(c) << "\" stroke-width=\"" << num(lw)
                      << "\" stroke-linejoin=\"round\"";
                    if (!da.empty()) o << " stroke-dasharray=\"" << da << "\"";
                    if (c.a < 1) o << " stroke-opacity=\"" << num(c.a) << "\"";
                    o << "/>\n";
                }
                break;
            }
            auto lv = contour_levels(ar);
            std::vector<std::vector<std::vector<std::pair<double, double>>>> bands;
            contour_band_polys(ar, lv, bands);
            Colormap cm(ar.cmap.empty() ? "viridis" : ar.cmap);
            for (std::size_t b = 0; b < bands.size(); ++b) {
                if (bands[b].empty()) continue;
                const std::string c = css(cm(bands.size() > 1 ? static_cast<double>(b) / static_cast<double>(bands.size() - 1) : 0.5));
                std::string d;
                for (const auto& poly : bands[b]) {
                    for (std::size_t i = 0; i < poly.size(); ++i) d += (i ? "L" : "M") + num(px(poly[i].first)) + " " + num(py(poly[i].second));
                    d += "Z";
                }
                o << "<path d=\"" << d << "\" fill=\"" << c << "\" stroke=\"" << c << "\" stroke-width=\"0.5\"/>\n";
            }
            break;
        }
        case Artist::Wedges: {
            double total = 0;
            for (double v : ar.values) total += v;
            double ang = ar.startangle * M_PI / 180;
            const double cx = px(0), cy = py(0), rr = std::fabs(px(1) - px(0));
            for (std::size_t i = 0; i < ar.values.size(); ++i) {
                const double sweep = total > 0 ? ar.values[i] / total * 2 * M_PI : 0;
                const double a1 = ang + sweep;
                const double sx = cx + rr * std::cos(ang), sy = cy - rr * std::sin(ang);
                const double ex = cx + rr * std::cos(a1), ey = cy - rr * std::sin(a1);
                if (sweep >= 2 * M_PI - 1e-9)
                    o << "<circle cx=\"" << num(cx) << "\" cy=\"" << num(cy) << "\" r=\"" << num(rr) << "\" fill=\"" << css(parse_color(ar.colors[i])) << "\"/>";
                else
                    o << "<path d=\"M" << num(cx) << " " << num(cy) << "L" << num(sx) << " " << num(sy) << "A" << num(rr) << " " << num(rr)
                      << " 0 " << (sweep > M_PI ? 1 : 0) << " 0 " << num(ex) << " " << num(ey) << "Z\" fill=\"" << css(parse_color(ar.colors[i]))
                      << "\" stroke=\"#ffffff\" stroke-width=\"" << num(0.5 * pt) << "\"/>";
                const double mid = ang + sweep / 2;
                if (i < ar.labels.size() && !ar.labels[i].empty()) {
                    const double lx = cx + 1.1 * rr * std::cos(mid), ly = cy - 1.1 * rr * std::sin(mid);
                    o << "<text x=\"" << num(lx) << "\" y=\"" << num(ly) << "\" font-size=\"" << num(fs) << "\" dominant-baseline=\"middle\" text-anchor=\""
                      << (std::cos(mid) >= 0 ? "start" : "end") << "\">" << mathtext(ar.labels[i]) << "</text>";
                }
                if (i < ar.texts.size() && !ar.texts[i].empty()) {
                    const double lx = cx + 0.6 * rr * std::cos(mid), ly = cy - 0.6 * rr * std::sin(mid);
                    o << "<text x=\"" << num(lx) << "\" y=\"" << num(ly) << "\" font-size=\"" << num(fs)
                      << "\" dominant-baseline=\"middle\" text-anchor=\"middle\">" << esc(ar.texts[i]) << "</text>";
                }
                ang = a1;
            }
            o << "\n";
            break;
        }
        case Artist::Text:
            break; // drawn unclipped below
        }
    }
    o << "</g>\n";

    for (const auto& ar : a.artists) {
        if (ar.kind != Artist::Text) continue;
        const char* anchor = ar.ha == "center" ? "middle" : ar.ha == "right" ? "end" : "start";
        const char* base = ar.va == "center" ? "middle" : ar.va == "top" ? "hanging" : ar.va == "bottom" ? "text-after-edge" : "auto";
        o << "<text x=\"" << num(px(ar.x[0])) << "\" y=\"" << num(py(ar.y[0])) << "\" font-size=\"" << num(ar.fontsize * pt) << "\" fill=\""
          << css(ar.color) << "\" text-anchor=\"" << anchor << "\" dominant-baseline=\"" << base << "\">" << mathtext(ar.label) << "</text>\n";
    }

    // frame, ticks, labels
    if (a.axis_on) {
        const double tl = 3.5 * pt;
        o << "<g stroke=\"#000000\" stroke-width=\"" << num(0.8 * pt) << "\">";
        for (double t : xt)
            if (inside_x(t)) o << "<line x1=\"" << num(px(t)) << "\" y1=\"" << num(Y + H) << "\" x2=\"" << num(px(t)) << "\" y2=\"" << num(Y + H + tl) << "\"/>";
        for (double t : yt)
            if (inside_y(t)) o << "<line x1=\"" << num(X - tl) << "\" y1=\"" << num(py(t)) << "\" x2=\"" << num(X) << "\" y2=\"" << num(py(t)) << "\"/>";
        o << "</g>\n<g font-size=\"" << num(fs) << "\" fill=\"#000000\">";
        double ytick_w = 0;
        for (std::size_t i = 0; i < xt.size(); ++i)
            if (inside_x(xt[i]))
                o << "<text x=\"" << num(px(xt[i])) << "\" y=\"" << num(Y + H + tl + 3.5 * pt) << "\" text-anchor=\"middle\" dominant-baseline=\"hanging\">"
                  << mathtext(xl[i]) << "</text>";
        for (std::size_t i = 0; i < yt.size(); ++i)
            if (inside_y(yt[i])) {
                ytick_w = std::max(ytick_w, text_width(yl[i], fs));
                o << "<text x=\"" << num(X - tl - 3.5 * pt) << "\" y=\"" << num(py(yt[i])) << "\" text-anchor=\"end\" dominant-baseline=\"middle\">"
                  << mathtext(yl[i]) << "</text>";
            }
        o << "</g>\n";
        o << "<rect x=\"" << num(X) << "\" y=\"" << num(Y) << "\" width=\"" << num(W) << "\" height=\"" << num(H)
          << "\" fill=\"none\" stroke=\"#000000\" stroke-width=\"" << num(0.8 * pt) << "\"/>\n";
        if (!a.xlabel.empty())
            o << "<text x=\"" << num(X + W / 2) << "\" y=\"" << num(Y + H + tl + 3.5 * pt + fs * 1.3) << "\" font-size=\"" << num(fs)
              << "\" text-anchor=\"middle\" dominant-baseline=\"hanging\">" << mathtext(a.xlabel) << "</text>\n";
        if (!a.ylabel.empty()) {
            const double lx = X - tl - 3.5 * pt - ytick_w - fs * 0.8;
            o << "<text x=\"" << num(lx) << "\" y=\"" << num(Y + H / 2) << "\" font-size=\"" << num(fs) << "\" text-anchor=\"middle\" transform=\"rotate(-90 "
              << num(lx) << " " << num(Y + H / 2) << ")\">" << mathtext(a.ylabel) << "</text>\n";
        }
    }
    if (!a.title.empty())
        o << "<text x=\"" << num(X + W / 2) << "\" y=\"" << num(Y - 6 * pt) << "\" font-size=\"" << num(12 * pt)
          << "\" text-anchor=\"middle\">" << mathtext(a.title) << "</text>\n";

    // legend
    if (a.legend) {
        std::vector<const Artist*> entries;
        for (const auto& ar : a.artists)
            if (!ar.label.empty() && ar.label[0] != '_' && ar.kind != Artist::Text && ar.kind != Artist::Wedges) entries.push_back(&ar);
        if (!entries.empty()) {
            const double row = fs * 1.4, handle = 20 * pt, padb = 0.5 * fs;
            double tw = 0;
            for (auto* e : entries) tw = std::max(tw, text_width(e->label, fs));
            const double lw = padb * 2 + handle + 0.8 * fs + tw, lh = padb * 2 + row * static_cast<double>(entries.size()) - (row - fs);
            const double m = 0.5 * fs;
            auto place = [&](const std::string& loc) {
                double lx = X + W - lw - m, ly = Y + m;
                if (loc.find("left") != std::string::npos) lx = X + m;
                if (loc.find("lower") != std::string::npos) ly = Y + H - lh - m;
                if (loc == "center" || loc == "upper center" || loc == "lower center") lx = X + (W - lw) / 2;
                if (loc == "center" || loc == "center left" || loc == "center right" || loc == "right") ly = Y + (H - lh) / 2;
                return std::pair<double, double>{lx, ly};
            };
            std::string loc = a.legend_loc;
            if (loc == "best") {
                std::size_t best = std::numeric_limits<std::size_t>::max();
                for (const char* cand : {"upper right", "upper left", "lower left", "lower right", "center right", "center left", "upper center", "lower center"}) {
                    auto [lx, ly] = place(cand);
                    std::size_t hits = 0;
                    for (const auto& ar : a.artists) {
                        if (ar.kind != Artist::Line && ar.kind != Artist::Scatter && ar.kind != Artist::Bars && ar.kind != Artist::Fill) continue;
                        for (std::size_t i = 0; i < ar.x.size(); ++i) {
                            double xx, yy;
                            if (ar.kind == Artist::Bars && ar.horizontal) { xx = px(ar.y[i]); yy = py(ar.x[i]); }
                            else { xx = px(ar.x[i]); yy = py(ar.y[i]); }
                            if (xx >= lx && xx <= lx + lw && yy >= ly && yy <= ly + lh) ++hits;
                            if (ar.kind == Artist::Bars && !ar.horizontal && xx >= lx && xx <= lx + lw && ly + lh >= yy) ++hits;
                        }
                        // line segments crossing the box count too
                        if (ar.kind == Artist::Line)
                            for (std::size_t i = 0; i + 1 < ar.x.size(); ++i)
                                for (int k = 1; k < 4; ++k) {
                                    const double f = k / 4.0;
                                    const double xx = px(ar.x[i]) * (1 - f) + px(ar.x[i + 1]) * f, yy = py(ar.y[i]) * (1 - f) + py(ar.y[i + 1]) * f;
                                    if (xx >= lx && xx <= lx + lw && yy >= ly && yy <= ly + lh) ++hits;
                                }
                    }
                    if (hits < best) { best = hits; loc = cand; }
                    if (hits == 0) break;
                }
            }
            auto [lx, ly] = place(loc);
            o << "<g><rect x=\"" << num(lx) << "\" y=\"" << num(ly) << "\" width=\"" << num(lw) << "\" height=\"" << num(lh)
              << "\" rx=\"" << num(0.2 * fs) << "\" fill=\"#ffffff\" fill-opacity=\"0.8\" stroke=\"#cccccc\" stroke-width=\"" << num(0.8 * pt) << "\"/>";
            for (std::size_t i = 0; i < entries.size(); ++i) {
                const Artist& e = *entries[i];
                const double cy = ly + padb + fs / 2 + row * static_cast<double>(i), hx = lx + padb;
                const std::string col = css(e.color);
                if (e.kind == Artist::Line || e.kind == Artist::HLine || e.kind == Artist::VLine) {
                    if (!no_line(e.linestyle)) {
                        const std::string da = dasharray(e.linestyle, e.linewidth * pt);
                        o << "<line x1=\"" << num(hx) << "\" y1=\"" << num(cy) << "\" x2=\"" << num(hx + handle) << "\" y2=\"" << num(cy) << "\" stroke=\""
                          << col << "\" stroke-width=\"" << num(e.linewidth * pt) << "\"" << (da.empty() ? "" : " stroke-dasharray=\"" + da + "\"") << "/>";
                    }
                    if (!e.marker.empty() && e.marker != "none" && e.marker != "None")
                        o << marker_svg(e.marker, hx + handle / 2, cy, e.markersize * pt,
                                        stroked_marker(e.marker) ? "fill=\"none\" stroke=\"" + col + "\"" : "fill=\"" + col + "\"");
                } else if (e.kind == Artist::Scatter) {
                    RGBA c = e.color;
                    if (!e.values.empty()) c = Colormap(e.cmap.empty() ? "viridis" : e.cmap)(0.5);
                    o << marker_svg(e.marker, hx + handle / 2, cy, 6 * pt, "fill=\"" + css(c) + "\"");
                } else {
                    o << "<rect x=\"" << num(hx) << "\" y=\"" << num(cy - fs * 0.35) << "\" width=\"" << num(handle) << "\" height=\"" << num(fs * 0.7)
                      << "\" fill=\"" << col << "\"" << (e.alpha < 1 ? " fill-opacity=\"" + num(e.alpha) + "\"" : "") << "/>";
                }
                o << "<text x=\"" << num(hx + handle + 0.8 * fs) << "\" y=\"" << num(cy) << "\" font-size=\"" << num(fs)
                  << "\" dominant-baseline=\"middle\">" << mathtext(e.label) << "</text>";
            }
            o << "</g>\n";
        }
    }

    // colorbar
    if (a.colorbar) {
        const Artist* m = mappable(a);
        double lo, hi;
        mapped_range(*m, lo, hi);
        Colormap cm(m->cmap.empty() ? "viridis" : m->cmap);
        std::vector<unsigned char> px_(256 * 4);
        for (int i = 0; i < 256; ++i) {
            const RGBA k = cm(1.0 - i / 255.0);
            px_[static_cast<std::size_t>(i) * 4 + 0] = static_cast<unsigned char>(std::lround(k.r * 255));
            px_[static_cast<std::size_t>(i) * 4 + 1] = static_cast<unsigned char>(std::lround(k.g * 255));
            px_[static_cast<std::size_t>(i) * 4 + 2] = static_cast<unsigned char>(std::lround(k.b * 255));
            px_[static_cast<std::size_t>(i) * 4 + 3] = 255;
        }
        const double cbh = H, cby = Y;
        cbx = X + W + fs * 1.5;
        o << "<image x=\"" << num(cbx) << "\" y=\"" << num(cby) << "\" width=\"" << num(cbw) << "\" height=\"" << num(cbh)
          << "\" preserveAspectRatio=\"none\" href=\"data:image/png;base64," << png_base64(px_, 1, 256) << "\"/>";
        o << "<rect x=\"" << num(cbx) << "\" y=\"" << num(cby) << "\" width=\"" << num(cbw) << "\" height=\"" << num(cbh)
          << "\" fill=\"none\" stroke=\"#000000\" stroke-width=\"" << num(0.8 * pt) << "\"/>";
        double step = 1;
        auto ticks = nice_ticks(lo, hi, 6, &step);
        double maxw = 0;
        for (double t : ticks) {
            const double yy = cby + cbh - (t - lo) / (hi - lo) * cbh;
            const std::string lbl = tick_label(t, step);
            maxw = std::max(maxw, text_width(lbl, fs));
            o << "<line x1=\"" << num(cbx + cbw) << "\" y1=\"" << num(yy) << "\" x2=\"" << num(cbx + cbw + 3.5 * pt) << "\" y2=\"" << num(yy)
              << "\" stroke=\"#000000\" stroke-width=\"" << num(0.8 * pt) << "\"/><text x=\"" << num(cbx + cbw + 7 * pt) << "\" y=\"" << num(yy)
              << "\" font-size=\"" << num(fs) << "\" dominant-baseline=\"middle\">" << lbl << "</text>";
        }
        if (!a.colorbar_label.empty()) {
            const double lx = cbx + cbw + 7 * pt + maxw + fs;
            o << "<text x=\"" << num(lx) << "\" y=\"" << num(cby + cbh / 2) << "\" font-size=\"" << num(fs) << "\" text-anchor=\"middle\" transform=\"rotate(-90 "
              << num(lx) << " " << num(cby + cbh / 2) << ")\">" << mathtext(a.colorbar_label) << "</text>";
        }
        o << "\n";
    }
    return o.str();
}

// ---- Figure --------------------------------------------------------------------------------------

Figure::Figure(double width, double height, double dpi)
    : width_(std::isnan(width) ? 6.4 : width), height_(std::isnan(height) ? 4.8 : height), dpi_(std::isnan(dpi) ? 100 : dpi) {
    if (width_ <= 0 || height_ <= 0 || dpi_ <= 0) throw std::invalid_argument("figure size and dpi must be positive");
}

std::shared_ptr<Axes> Figure::add_subplot(int nrows, int ncols, int index) {
    for (const auto& ax : axes_)
        if (ax->grid_cell() == std::vector<int>{nrows, ncols, index}) return ax;
    axes_.push_back(std::make_shared<Axes>(nrows, ncols, index));
    return axes_.back();
}

std::size_t Figure::num_axes() const { return axes_.size(); }

std::shared_ptr<Axes> Figure::axes_at(std::size_t i) const {
    if (i >= axes_.size()) throw std::out_of_range("figure has " + std::to_string(axes_.size()) + " axes");
    return axes_[i];
}

void Figure::suptitle(const std::string& t) { suptitle_ = t; }
void Figure::set_size_inches(double w, double h) {
    if (w <= 0 || h <= 0) throw std::invalid_argument("figure size must be positive");
    width_ = w;
    height_ = h;
}
void Figure::tight_layout() { tight_ = true; }
void Figure::clear() {
    axes_.clear();
    suptitle_.clear();
}

std::string Figure::to_svg() const {
    const double W = width_ * dpi_, H = height_ * dpi_, fs = 10 * dpi_ / 72;
    std::ostringstream o;
    o << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << num(W) << "\" height=\"" << num(H) << "\" viewBox=\"0 0 " << num(W) << " " << num(H)
      << "\" font-family=\"DejaVu Sans, Bitstream Vera Sans, Helvetica, Arial, sans-serif\">\n";
    o << "<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n";
    double top_extra = 0;
    if (!suptitle_.empty()) {
        o << "<text x=\"" << num(W / 2) << "\" y=\"" << num(fs * 1.9) << "\" font-size=\"" << num(fs * 1.2)
          << "\" text-anchor=\"middle\">" << mathtext(suptitle_) << "</text>\n";
        top_extra = fs * 2.2;
    }
    int id = 0;
    for (const auto& ax : axes_) {
        const auto cell = ax->grid_cell();
        const int nr = cell[0], nc = cell[1], idx = cell[2] - 1;
        const int r = idx / nc, c = idx % nc;
        double left, right, bottom, top, wsp, hsp;
        if (tight_) {
            // pixel margins sized for tick labels, axis labels and titles
            left = 4.8 * fs; right = 1.2 * fs; bottom = 3.6 * fs; top = 2.4 * fs + top_extra;
            wsp = 6.0 * fs; hsp = 5.6 * fs;
        } else {
            left = 0.125 * W; right = 0.1 * W; bottom = 0.11 * H; top = 0.12 * H + top_extra * 0.5;
            const double cw0 = (W - left - right) / (nc + 0.2 * (nc - 1));
            const double ch0 = (H - top - bottom) / (nr + 0.2 * (nr - 1));
            wsp = 0.2 * cw0; hsp = 0.2 * ch0;
        }
        const double cw = (W - left - right - wsp * (nc - 1)) / nc;
        const double ch = (H - top - bottom - hsp * (nr - 1)) / nr;
        const double x = left + c * (cw + wsp), y = top + r * (ch + hsp);
        o << ax->render_svg(x, y, cw, ch, dpi_, id++);
    }
    o << "</svg>\n";
    return o.str();
}

void Figure::savefig(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open '" + path + "' for writing");
    f << to_svg();
}

} // namespace pyw
