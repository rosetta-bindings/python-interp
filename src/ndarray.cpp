#include <pyw/ndarray.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace pyw {

namespace {

enum Kind { F64 = 0, I64 = 1, BOOL = 2 };

int kind_of(const std::string& dtype) {
    if (dtype == "float64" || dtype == "float" || dtype == "f8" || dtype == "float32")
        return F64;
    if (dtype == "int64" || dtype == "int" || dtype == "i8" || dtype == "int32")
        return I64;
    if (dtype == "bool")
        return BOOL;
    throw std::invalid_argument("unsupported dtype '" + dtype + "'");
}

const char* kind_name(int k) { return k == I64 ? "int64" : k == BOOL ? "bool" : "float64"; }

std::size_t product(const std::vector<std::size_t>& s) {
    std::size_t n = 1;
    for (auto d : s) n *= d;
    return n;
}

std::string shape_str(const std::vector<std::size_t>& s) {
    std::string r = "(";
    for (std::size_t i = 0; i < s.size(); ++i) {
        r += std::to_string(s[i]);
        if (s.size() == 1 || i + 1 < s.size()) r += ",";
        if (i + 1 < s.size()) r += " ";
    }
    return r + ")";
}

std::vector<std::size_t> strides_of(const std::vector<std::size_t>& s) {
    std::vector<std::size_t> st(s.size(), 1);
    for (std::size_t i = s.size(); i-- > 1;) st[i - 1] = st[i] * s[i];
    return st;
}

std::size_t norm_axis(long axis, std::size_t ndim) {
    long a = axis < 0 ? axis + static_cast<long>(ndim) : axis;
    if (a < 0 || a >= static_cast<long>(ndim))
        throw std::out_of_range("axis " + std::to_string(axis) + " is out of bounds for array of dimension " +
                                std::to_string(ndim));
    return static_cast<std::size_t>(a);
}

double py_mod(double a, double b) {
    double r = std::fmod(a, b);
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}

/// Calls f(flat_out, flat_in_a, flat_in_b) over the broadcast of two shapes.
template <class F>
void broadcast_loop(const std::vector<std::size_t>& out, const std::vector<std::size_t>& sa,
                    const std::vector<std::size_t>& sb, F f) {
    const std::size_t nd = out.size();
    std::vector<std::size_t> ea(nd, 1), eb(nd, 1);
    std::copy(sa.begin(), sa.end(), ea.begin() + (nd - sa.size()));
    std::copy(sb.begin(), sb.end(), eb.begin() + (nd - sb.size()));
    auto ra = strides_of(ea), rb = strides_of(eb);
    for (std::size_t i = 0; i < nd; ++i) {
        if (ea[i] == 1) ra[i] = 0;
        if (eb[i] == 1) rb[i] = 0;
    }
    const std::size_t n = product(out);
    std::vector<std::size_t> idx(nd, 0);
    std::size_t ia = 0, ib = 0;
    for (std::size_t k = 0; k < n; ++k) {
        f(k, ia, ib);
        for (std::size_t d = nd; d-- > 0;) {
            ++idx[d];
            ia += ra[d];
            ib += rb[d];
            if (idx[d] < out[d]) break;
            ia -= ra[d] * idx[d];
            ib -= rb[d] * idx[d];
            idx[d] = 0;
        }
    }
}

long range_count(long start, long stop, long step) {
    if (step == 0) throw std::invalid_argument("slice step cannot be zero");
    if (step > 0) return stop > start ? (stop - start + step - 1) / step : 0;
    return start > stop ? (start - stop - step - 1) / (-step) : 0;
}

// ---- number formatting (numpy-like) -----------------------------------------------

std::string trim_float(double v, bool sci) {
    char buf[64];
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    if (sci) {
        std::snprintf(buf, sizeof buf, "%.8e", v);
        std::string s(buf);
        auto e = s.find('e');
        std::string mant = s.substr(0, e), ex = s.substr(e);
        while (!mant.empty() && mant.back() == '0') mant.pop_back();
        // exponent: e+05 -> e+05 (numpy keeps two digits)
        return mant + ex;
    }
    std::snprintf(buf, sizeof buf, "%.8f", v);
    std::string s(buf);
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (s == "-0.") s = "-0.";
    return s;
}

struct Formatter {
    int kind;
    bool sci = false;
    int sci_prec = 0;
    std::size_t int_w = 0, frac_w = 0, width = 0;

    Formatter(const std::vector<double>& v, int k) : kind(k) {
        if (kind == F64) {
            // numpy's rule: scientific when max >= 1e8, or min < 1e-4, or max / min > 1e3
            double mx = 0, mn = std::numeric_limits<double>::infinity();
            for (double x : v)
                if (std::isfinite(x) && x != 0) {
                    mx = std::max(mx, std::fabs(x));
                    mn = std::min(mn, std::fabs(x));
                }
            if (mx > 0) sci = mx >= 1e8 || mn < 1e-4 || mx / mn > 1e3;
            if (sci)
                for (double x : v) {
                    if (!std::isfinite(x)) continue;
                    std::string m = trim_float(x, true);
                    m = m.substr(0, m.find('e'));
                    const auto p = m.find('.');
                    sci_prec = std::max(sci_prec, static_cast<int>(m.size() - p - 1));
                }
        }
        for (double x : v) {
            std::string s = raw(x);
            if (kind == F64 && !sci && std::isfinite(x)) {
                auto p = s.find('.');
                int_w = std::max(int_w, p);
                frac_w = std::max(frac_w, s.size() - p - 1);
            } else {
                width = std::max(width, s.size());
            }
        }
        if (kind == F64 && !sci) width = std::max(width, int_w + 1 + frac_w);
    }

    std::string raw(double x) const {
        if (kind == BOOL) return x != 0 ? "True" : "False";
        if (kind == I64) {
            char b[32];
            std::snprintf(b, sizeof b, "%lld", static_cast<long long>(x));
            return b;
        }
        if (sci && std::isfinite(x)) {
            char b[64];
            std::snprintf(b, sizeof b, "%.*e", sci_prec, x);
            std::string s(b);
            if (sci_prec == 0) s.insert(s.find('e'), ".");
            return s;
        }
        return trim_float(x, sci);
    }

    std::string operator()(double x) const {
        std::string s = raw(x);
        if (kind == F64 && !sci && std::isfinite(x)) {
            auto p = s.find('.');
            std::string left = std::string(int_w - p, ' ') + s;
            return left + std::string(frac_w - (s.size() - p - 1), ' ');
        }
        return std::string(width > s.size() ? width - s.size() : 0, ' ') + s;
    }
};

std::string rstrip(std::string s) {
    while (!s.empty() && s.back() == ' ') s.pop_back();
    return s;
}

/// Port of numpy's _formatArray: nested brackets, hanging indents and wrapping at the line width.
struct ArrayPrinter {
    const std::vector<double>& data;
    const std::vector<std::size_t>& shape;
    std::vector<std::size_t> strides;
    const Formatter& fmt;
    std::string sep;
    bool summarize;
    static constexpr std::size_t edge = 3;

    void extend(std::string& s, std::string& line, const std::string& word, long width,
                const std::string& hanging) const {
        bool wrap = static_cast<long>(line.size() + word.size()) > width;
        if (line.size() <= hanging.size()) wrap = false;
        if (wrap) {
            s += rstrip(line) + "\n";
            line = hanging;
        }
        line += word;
    }

    std::string rec(std::size_t dim, std::size_t offset, const std::string& hanging, long width) const {
        if (dim == shape.size()) return fmt(data[offset]);
        const std::string next_hanging = hanging + " ";
        const long next_width = width - 1;
        const std::size_t n = shape[dim];
        const bool show_summary = summarize && 2 * edge < n;
        const std::size_t leading = show_summary ? edge : 0, trailing = show_summary ? edge : n;
        auto child = [&](std::size_t i) { return rec(dim + 1, offset + i * strides[dim], next_hanging, next_width); };
        std::string s;
        if (shape.size() - dim == 1) {
            const long elem_width = width - static_cast<long>(std::max<std::size_t>(rstrip(sep).size(), 1));
            std::string line = hanging;
            for (std::size_t i = 0; i < leading; ++i) {
                extend(s, line, child(i), elem_width, hanging);
                line += sep;
            }
            if (show_summary) {
                extend(s, line, "...", elem_width, hanging);
                line += sep;
            }
            for (std::size_t i = trailing; i > 1; --i) {
                extend(s, line, child(n - i), elem_width, hanging);
                line += sep;
            }
            extend(s, line, child(n - 1), elem_width, hanging);
            s += line;
        } else {
            const std::string line_sep = rstrip(sep) + std::string(shape.size() - dim - 1, '\n');
            for (std::size_t i = 0; i < leading; ++i) s += hanging + child(i) + line_sep;
            if (show_summary) s += hanging + "..." + line_sep;
            for (std::size_t i = trailing; i > 1; --i) s += hanging + child(n - i) + line_sep;
            s += hanging + child(n - 1);
        }
        return "[" + s.substr(hanging.size()) + "]";
    }
};

/// numpy's array2string: prefix is "array(" for repr, suffix the text closing the line.
std::string format_array(const NDArray& a, const std::string& sep, const std::string& prefix,
                         const std::string& suffix) {
    const auto shape = a.shape();
    const auto data = a.data();
    if (shape.empty()) return Formatter(data, kind_of(a.dtype())).raw(data[0]);
    if (a.size() == 0) return "[]";
    const bool summarize = a.size() > 1000;
    const Formatter fmt(data, kind_of(a.dtype()));
    ArrayPrinter p{data, shape, strides_of(shape), fmt, sep, summarize};
    return p.rec(0, 0, " " + std::string(prefix.size(), ' '), 75 - static_cast<long>(suffix.size()));
}

} // namespace

// ---- construction ----------------------------------------------------------------------

NDArray::NDArray() : shape_{0} {}

NDArray::NDArray(const std::vector<std::size_t>& shape, double fill)
    : shape_(shape), data_(product(shape), fill) {}

NDArray::NDArray(const std::vector<double>& data, const std::vector<std::size_t>& shape,
                 const std::string& dtype)
    : shape_(shape), data_(data), kind_(kind_of(dtype)) {
    if (product(shape) != data.size())
        throw std::invalid_argument("cannot reshape array of size " + std::to_string(data.size()) +
                                    " into shape " + shape_str(shape));
    if (kind_ == I64)
        for (auto& v : data_) v = std::trunc(v);
    if (kind_ == BOOL)
        for (auto& v : data_) v = v != 0 ? 1.0 : 0.0;
}

std::vector<std::size_t> NDArray::shape() const { return shape_; }
std::size_t NDArray::ndim() const { return shape_.size(); }
std::size_t NDArray::size() const { return data_.size(); }
std::string NDArray::dtype() const { return kind_name(kind_); }
std::vector<double> NDArray::data() const { return data_; }

NDArray NDArray::astype(const std::string& dtype) const { return NDArray(data_, shape_, dtype); }

std::string NDArray::to_string() const { return format_array(*this, " ", "", ""); }

std::string NDArray::repr() const {
    const std::string suffix = size() == 0 && kind_ != F64 ? ", dtype=" + dtype() + ")" : ")";
    return "array(" + format_array(*this, ", ", "array(", suffix) + suffix;
}

// ---- element access -------------------------------------------------------------------

double NDArray::item(long i) const {
    long n = static_cast<long>(data_.size());
    long j = i < 0 ? i + n : i;
    if (j < 0 || j >= n) throw std::out_of_range("index " + std::to_string(i) + " is out of bounds for size " +
                                                 std::to_string(n));
    return data_[static_cast<std::size_t>(j)];
}

void NDArray::set_item(long i, double value) {
    long n = static_cast<long>(data_.size());
    long j = i < 0 ? i + n : i;
    if (j < 0 || j >= n) throw std::out_of_range("index " + std::to_string(i) + " is out of bounds for size " +
                                                 std::to_string(n));
    data_[static_cast<std::size_t>(j)] =
        kind_ == I64 ? std::trunc(value) : kind_ == BOOL ? (value != 0 ? 1.0 : 0.0) : value;
}

// ---- shape manipulation -----------------------------------------------------------------

NDArray NDArray::reshape(const std::vector<long>& shape) const {
    std::vector<std::size_t> s;
    long infer = -1;
    std::size_t known = 1;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] == -1) {
            if (infer >= 0) throw std::invalid_argument("can only specify one unknown dimension");
            infer = static_cast<long>(i);
            s.push_back(1);
        } else {
            if (shape[i] < 0) throw std::invalid_argument("negative dimensions not allowed");
            s.push_back(static_cast<std::size_t>(shape[i]));
            known *= s.back();
        }
    }
    if (infer >= 0) {
        if (known == 0 || data_.size() % known != 0)
            throw std::invalid_argument("cannot reshape array of size " + std::to_string(size()) + " into shape " +
                                        shape_str(s));
        s[static_cast<std::size_t>(infer)] = data_.size() / known;
    }
    NDArray r(data_, s, dtype());
    return r;
}

NDArray NDArray::permute(const std::vector<std::size_t>& axes) const {
    const std::size_t nd = ndim();
    if (axes.size() != nd) throw std::invalid_argument("axes don't match array");
    std::vector<std::size_t> ns(nd);
    const auto st = strides_of(shape_);
    std::vector<std::size_t> pst(nd);
    for (std::size_t i = 0; i < nd; ++i) {
        if (axes[i] >= nd) throw std::invalid_argument("axis out of range in permute");
        ns[i] = shape_[axes[i]];
        pst[i] = st[axes[i]];
    }
    NDArray r(ns, 0.0);
    r.kind_ = kind_;
    std::vector<std::size_t> idx(nd, 0);
    std::size_t src = 0;
    for (std::size_t k = 0; k < r.data_.size(); ++k) {
        r.data_[k] = data_[src];
        for (std::size_t d = nd; d-- > 0;) {
            ++idx[d];
            src += pst[d];
            if (idx[d] < ns[d]) break;
            src -= pst[d] * idx[d];
            idx[d] = 0;
        }
    }
    return r;
}

NDArray NDArray::transpose() const {
    std::vector<std::size_t> axes(ndim());
    for (std::size_t i = 0; i < axes.size(); ++i) axes[i] = axes.size() - 1 - i;
    return permute(axes);
}

NDArray NDArray::flatten() const { return NDArray(data_, {data_.size()}, dtype()); }
NDArray NDArray::copy() const { return *this; }

NDArray NDArray::broadcast_to(const std::vector<std::size_t>& shape) const {
    if (broadcast_shapes(shape_, shape) != shape)
        throw std::invalid_argument("operands could not be broadcast from shape " + shape_str(shape_) + " to " +
                                    shape_str(shape));
    NDArray r(shape, 0.0);
    r.kind_ = kind_;
    broadcast_loop(shape, shape_, shape, [&](std::size_t k, std::size_t ia, std::size_t) { r.data_[k] = data_[ia]; });
    return r;
}

NDArray NDArray::expand_dims(long axis) const {
    auto s = shape_;
    std::size_t a = norm_axis(axis, s.size() + 1);
    s.insert(s.begin() + static_cast<long>(a), 1);
    NDArray r = *this;
    r.shape_ = s;
    return r;
}

NDArray NDArray::squeeze() const {
    std::vector<std::size_t> s;
    for (auto d : shape_)
        if (d != 1) s.push_back(d);
    NDArray r = *this;
    r.shape_ = s;
    return r;
}

// ---- indexing ------------------------------------------------------------------------

namespace {
struct Selection {
    std::vector<long> start, step, count;
    std::vector<std::size_t> kept;
};

Selection make_selection(const std::vector<std::size_t>& shape, const std::vector<long>& starts,
                         const std::vector<long>& stops, const std::vector<long>& steps,
                         const std::vector<int>& drop) {
    const std::size_t nd = shape.size();
    if (starts.size() > nd) throw std::out_of_range("too many indices for array");
    Selection s;
    for (std::size_t i = 0; i < nd; ++i) {
        if (i < starts.size()) {
            long c = range_count(starts[i], stops[i], steps[i]);
            if (c > 0) {
                long last = starts[i] + (c - 1) * steps[i];
                if (starts[i] < 0 || starts[i] >= static_cast<long>(shape[i]) || last < 0 ||
                    last >= static_cast<long>(shape[i]))
                    throw std::out_of_range("index out of bounds for axis " + std::to_string(i) + " with size " +
                                            std::to_string(shape[i]));
            }
            s.start.push_back(starts[i]);
            s.step.push_back(steps[i]);
            s.count.push_back(c);
            if (!(i < drop.size() && drop[i])) s.kept.push_back(static_cast<std::size_t>(c));
        } else {
            s.start.push_back(0);
            s.step.push_back(1);
            s.count.push_back(static_cast<long>(shape[i]));
            s.kept.push_back(shape[i]);
        }
    }
    return s;
}

template <class F>
void walk_selection(const std::vector<std::size_t>& shape, const Selection& s, F f) {
    const std::size_t nd = shape.size();
    const auto st = strides_of(shape);
    std::size_t total = 1;
    for (auto c : s.count) total *= static_cast<std::size_t>(c);
    if (total == 0) return;
    std::vector<long> idx(nd, 0);
    for (std::size_t k = 0; k < total; ++k) {
        std::size_t off = 0;
        for (std::size_t d = 0; d < nd; ++d)
            off += static_cast<std::size_t>(s.start[d] + idx[d] * s.step[d]) * st[d];
        f(k, off);
        for (std::size_t d = nd; d-- > 0;) {
            if (++idx[d] < s.count[d]) break;
            idx[d] = 0;
        }
    }
}
} // namespace

NDArray NDArray::select(const std::vector<long>& starts, const std::vector<long>& stops,
                        const std::vector<long>& steps, const std::vector<int>& drop) const {
    Selection s = make_selection(shape_, starts, stops, steps, drop);
    NDArray r(s.kept, 0.0);
    r.kind_ = kind_;
    walk_selection(shape_, s, [&](std::size_t k, std::size_t off) { r.data_[k] = data_[off]; });
    return r;
}

void NDArray::assign(const std::vector<long>& starts, const std::vector<long>& stops,
                     const std::vector<long>& steps, const std::vector<int>& drop, const NDArray& value) {
    Selection s = make_selection(shape_, starts, stops, steps, drop);
    NDArray v = value.broadcast_to(s.kept);
    NDArray conv(v.data_, v.shape_, dtype());
    walk_selection(shape_, s, [&](std::size_t k, std::size_t off) { data_[off] = conv.data_[k]; });
}

NDArray NDArray::compress(const NDArray& mask) const {
    if (mask.size() != size())
        throw std::invalid_argument("boolean index did not match indexed array: size " + std::to_string(size()) +
                                    " but mask size is " + std::to_string(mask.size()));
    std::vector<double> out;
    for (std::size_t i = 0; i < data_.size(); ++i)
        if (mask.data_[i] != 0) out.push_back(data_[i]);
    const std::size_t n = out.size();
    return NDArray(out, {n}, dtype());
}

void NDArray::put_mask(const NDArray& mask, const NDArray& value) {
    if (mask.size() != size()) throw std::invalid_argument("boolean mask size does not match array size");
    std::size_t j = 0;
    for (std::size_t i = 0; i < data_.size(); ++i) {
        if (mask.data_[i] == 0) continue;
        double v;
        if (value.size() == 1) v = value.data_[0];
        else if (j < value.size()) v = value.data_[j++];
        else throw std::invalid_argument("not enough values for boolean mask assignment");
        data_[i] = kind_ == I64 ? std::trunc(v) : kind_ == BOOL ? (v != 0) : v;
    }
}

NDArray NDArray::take(const std::vector<long>& indices, long axis) const {
    const std::size_t a = norm_axis(axis, ndim());
    auto ns = shape_;
    ns[a] = indices.size();
    NDArray r(ns, 0.0);
    r.kind_ = kind_;
    std::size_t outer = 1, inner = 1;
    for (std::size_t i = 0; i < a; ++i) outer *= shape_[i];
    for (std::size_t i = a + 1; i < ndim(); ++i) inner *= shape_[i];
    const long n = static_cast<long>(shape_[a]);
    std::size_t k = 0;
    for (std::size_t o = 0; o < outer; ++o)
        for (long ix : indices) {
            long j = ix < 0 ? ix + n : ix;
            if (j < 0 || j >= n)
                throw std::out_of_range("index " + std::to_string(ix) + " is out of bounds for axis " +
                                        std::to_string(a) + " with size " + std::to_string(n));
            const std::size_t base = (o * shape_[a] + static_cast<std::size_t>(j)) * inner;
            for (std::size_t in = 0; in < inner; ++in) r.data_[k++] = data_[base + in];
        }
    return r;
}

// ---- element-wise ----------------------------------------------------------------------

namespace {
template <class F>
NDArray binary(const NDArray& a, const NDArray& b, int kind, F f) {
    const auto sa = a.shape(), sb = b.shape();
    const auto s = broadcast_shapes(sa, sb);
    const auto da = a.data(), db = b.data();
    std::vector<double> out(product(s));
    broadcast_loop(s, sa, sb, [&](std::size_t k, std::size_t ia, std::size_t ib) { out[k] = f(da[ia], db[ib]); });
    return NDArray(out, s, kind_name(kind));
}

int arith_kind(const NDArray& a, const NDArray& b) {
    auto ka = kind_of(a.dtype()), kb = kind_of(b.dtype());
    if (ka == F64 || kb == F64) return F64;
    return I64; // int/bool arithmetic promotes to int
}
} // namespace

NDArray NDArray::add(const NDArray& o) const {
    return binary(*this, o, arith_kind(*this, o), [](double x, double y) { return x + y; });
}
NDArray NDArray::sub(const NDArray& o) const {
    return binary(*this, o, arith_kind(*this, o), [](double x, double y) { return x - y; });
}
NDArray NDArray::mul(const NDArray& o) const {
    return binary(*this, o, arith_kind(*this, o), [](double x, double y) { return x * y; });
}
NDArray NDArray::div(const NDArray& o) const {
    return binary(*this, o, F64, [](double x, double y) { return x / y; });
}
NDArray NDArray::floordiv(const NDArray& o) const {
    return binary(*this, o, arith_kind(*this, o), [](double x, double y) { return std::floor(x / y); });
}
NDArray NDArray::mod(const NDArray& o) const {
    return binary(*this, o, arith_kind(*this, o), py_mod);
}
NDArray NDArray::pow(const NDArray& o) const {
    return binary(*this, o, arith_kind(*this, o), [](double x, double y) { return std::pow(x, y); });
}
NDArray NDArray::minimum(const NDArray& o) const {
    return binary(*this, o, arith_kind(*this, o),
                  [](double x, double y) { return std::isnan(x) || std::isnan(y) ? NAN : std::min(x, y); });
}
NDArray NDArray::maximum(const NDArray& o) const {
    return binary(*this, o, arith_kind(*this, o),
                  [](double x, double y) { return std::isnan(x) || std::isnan(y) ? NAN : std::max(x, y); });
}
NDArray NDArray::arctan2(const NDArray& o) const {
    return binary(*this, o, F64, [](double x, double y) { return std::atan2(x, y); });
}
NDArray NDArray::hypot(const NDArray& o) const {
    return binary(*this, o, F64, [](double x, double y) { return std::hypot(x, y); });
}

NDArray NDArray::lt(const NDArray& o) const { return binary(*this, o, BOOL, [](double x, double y) { return double(x < y); }); }
NDArray NDArray::le(const NDArray& o) const { return binary(*this, o, BOOL, [](double x, double y) { return double(x <= y); }); }
NDArray NDArray::gt(const NDArray& o) const { return binary(*this, o, BOOL, [](double x, double y) { return double(x > y); }); }
NDArray NDArray::ge(const NDArray& o) const { return binary(*this, o, BOOL, [](double x, double y) { return double(x >= y); }); }
NDArray NDArray::eq(const NDArray& o) const { return binary(*this, o, BOOL, [](double x, double y) { return double(x == y); }); }
NDArray NDArray::ne(const NDArray& o) const { return binary(*this, o, BOOL, [](double x, double y) { return double(x != y); }); }
NDArray NDArray::logical_and(const NDArray& o) const {
    return binary(*this, o, BOOL, [](double x, double y) { return double(x != 0 && y != 0); });
}
NDArray NDArray::logical_or(const NDArray& o) const {
    return binary(*this, o, BOOL, [](double x, double y) { return double(x != 0 || y != 0); });
}
NDArray NDArray::logical_xor(const NDArray& o) const {
    return binary(*this, o, BOOL, [](double x, double y) { return double((x != 0) != (y != 0)); });
}
NDArray NDArray::logical_not() const {
    NDArray r(data_, shape_, "bool");
    for (auto& v : r.data_) v = v == 0 ? 1.0 : 0.0;
    return r;
}
NDArray NDArray::isclose(const NDArray& o, double rtol, double atol) const {
    return binary(*this, o, BOOL,
                  [=](double x, double y) { return double(x == y || std::fabs(x - y) <= atol + rtol * std::fabs(y)); });
}

NDArray NDArray::apply(const std::string& name) const {
    using Fn = double (*)(double);
    static const std::vector<std::pair<std::string, Fn>> table = {
        {"negative", [](double x) { return -x; }},
        {"abs", [](double x) { return std::fabs(x); }},
        {"sqrt", [](double x) { return std::sqrt(x); }},
        {"square", [](double x) { return x * x; }},
        {"exp", [](double x) { return std::exp(x); }},
        {"expm1", [](double x) { return std::expm1(x); }},
        {"log", [](double x) { return std::log(x); }},
        {"log1p", [](double x) { return std::log1p(x); }},
        {"log2", [](double x) { return std::log2(x); }},
        {"log10", [](double x) { return std::log10(x); }},
        {"sin", [](double x) { return std::sin(x); }},
        {"cos", [](double x) { return std::cos(x); }},
        {"tan", [](double x) { return std::tan(x); }},
        {"arcsin", [](double x) { return std::asin(x); }},
        {"arccos", [](double x) { return std::acos(x); }},
        {"arctan", [](double x) { return std::atan(x); }},
        {"sinh", [](double x) { return std::sinh(x); }},
        {"cosh", [](double x) { return std::cosh(x); }},
        {"tanh", [](double x) { return std::tanh(x); }},
        {"arcsinh", [](double x) { return std::asinh(x); }},
        {"arccosh", [](double x) { return std::acosh(x); }},
        {"arctanh", [](double x) { return std::atanh(x); }},
        {"floor", [](double x) { return std::floor(x); }},
        {"ceil", [](double x) { return std::ceil(x); }},
        {"trunc", [](double x) { return std::trunc(x); }},
        {"rint", [](double x) { return std::nearbyint(x); }},
        {"sign", [](double x) { return x > 0 ? 1.0 : x < 0 ? -1.0 : x; }},
        {"isnan", [](double x) { return double(std::isnan(x)); }},
        {"isinf", [](double x) { return double(std::isinf(x)); }},
        {"isfinite", [](double x) { return double(std::isfinite(x)); }},
        {"deg2rad", [](double x) { return x * M_PI / 180.0; }},
        {"rad2deg", [](double x) { return x * 180.0 / M_PI; }},
        {"reciprocal", [](double x) { return 1.0 / x; }},
    };
    for (const auto& [n, f] : table) {
        if (n != name) continue;
        int k = F64;
        if (name == "isnan" || name == "isinf" || name == "isfinite") k = BOOL;
        else if ((name == "negative" || name == "abs" || name == "square" || name == "sign") && kind_ != F64) k = I64;
        else if ((name == "floor" || name == "ceil" || name == "trunc" || name == "rint") && kind_ == I64) k = I64;
        std::vector<double> out(data_.size());
        std::transform(data_.begin(), data_.end(), out.begin(), f);
        return NDArray(out, shape_, kind_name(k));
    }
    throw std::invalid_argument("unknown ufunc '" + name + "'");
}

NDArray NDArray::round(int decimals) const {
    const double s = std::pow(10.0, decimals);
    NDArray r = *this;
    for (auto& v : r.data_) v = std::nearbyint(v * s) / s;
    return r;
}

NDArray NDArray::clip(double lo, double hi) const {
    NDArray r = *this;
    for (auto& v : r.data_) v = std::min(std::max(v, lo), hi);
    return r;
}

// ---- reductions --------------------------------------------------------------------------

namespace {
double lane_reduce(const std::string& op, std::vector<double>& v, int ddof) {
    const double n = static_cast<double>(v.size());
    auto need = [&] {
        if (v.empty()) throw std::invalid_argument("zero-size array to reduction operation " + op + " which has no identity");
    };
    if (op == "sum") return std::accumulate(v.begin(), v.end(), 0.0);
    if (op == "prod") return std::accumulate(v.begin(), v.end(), 1.0, std::multiplies<>());
    if (op == "mean") return v.empty() ? NAN : std::accumulate(v.begin(), v.end(), 0.0) / n;
    if (op == "var" || op == "std") {
        if (v.empty()) return NAN;
        double m = std::accumulate(v.begin(), v.end(), 0.0) / n, s = 0;
        for (double x : v) s += (x - m) * (x - m);
        double var = s / (n - ddof);
        return op == "var" ? var : std::sqrt(var);
    }
    if (op == "min" || op == "max" || op == "ptp") {
        need();
        for (double x : v)
            if (std::isnan(x)) return NAN;
        auto [lo, hi] = std::minmax_element(v.begin(), v.end());
        return op == "min" ? *lo : op == "max" ? *hi : *hi - *lo;
    }
    if (op == "argmin" || op == "argmax") {
        need();
        auto it = op == "argmin" ? std::min_element(v.begin(), v.end()) : std::max_element(v.begin(), v.end());
        return static_cast<double>(it - v.begin());
    }
    if (op == "any") return double(std::any_of(v.begin(), v.end(), [](double x) { return x != 0; }));
    if (op == "all") return double(std::all_of(v.begin(), v.end(), [](double x) { return x != 0; }));
    if (op == "median") {
        if (v.empty()) return NAN;
        std::sort(v.begin(), v.end());
        const std::size_t m = v.size() / 2;
        return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
    }
    throw std::invalid_argument("unknown reduction '" + op + "'");
}

/// Calls f(lane values, output lane index) for every 1-D lane along an axis.
template <class F>
void for_lanes(const std::vector<std::size_t>& shape, const std::vector<double>& data, std::size_t axis, F f) {
    std::size_t outer = 1, inner = 1;
    for (std::size_t i = 0; i < axis; ++i) outer *= shape[i];
    for (std::size_t i = axis + 1; i < shape.size(); ++i) inner *= shape[i];
    const std::size_t n = shape[axis];
    std::vector<double> lane(n);
    for (std::size_t o = 0; o < outer; ++o)
        for (std::size_t in = 0; in < inner; ++in) {
            for (std::size_t j = 0; j < n; ++j) lane[j] = data[(o * n + j) * inner + in];
            f(lane, o, in, inner);
        }
}
} // namespace

double NDArray::sum() const { auto v = data_; return lane_reduce("sum", v, 0); }
double NDArray::prod() const { auto v = data_; return lane_reduce("prod", v, 0); }
double NDArray::mean() const { auto v = data_; return lane_reduce("mean", v, 0); }
double NDArray::var(int ddof) const { auto v = data_; return lane_reduce("var", v, ddof); }
double NDArray::stddev(int ddof) const { auto v = data_; return lane_reduce("std", v, ddof); }
double NDArray::min() const { auto v = data_; return lane_reduce("min", v, 0); }
double NDArray::max() const { auto v = data_; return lane_reduce("max", v, 0); }
long NDArray::argmin() const { auto v = data_; return static_cast<long>(lane_reduce("argmin", v, 0)); }
long NDArray::argmax() const { auto v = data_; return static_cast<long>(lane_reduce("argmax", v, 0)); }
bool NDArray::any() const { auto v = data_; return lane_reduce("any", v, 0) != 0; }
bool NDArray::all() const { auto v = data_; return lane_reduce("all", v, 0) != 0; }
double NDArray::median() const { auto v = data_; return lane_reduce("median", v, 0); }

NDArray NDArray::reduce(const std::string& op, long axis, int ddof) const {
    const std::size_t a = norm_axis(axis, ndim());
    auto ns = shape_;
    ns.erase(ns.begin() + static_cast<long>(a));
    std::vector<double> out(product(ns));
    for_lanes(shape_, data_, a, [&](std::vector<double>& lane, std::size_t o, std::size_t in, std::size_t inner) {
        out[o * inner + in] = lane_reduce(op, lane, ddof);
    });
    int k = F64;
    if (op == "argmin" || op == "argmax") k = I64;
    else if (op == "any" || op == "all") k = BOOL;
    else if ((op == "sum" || op == "prod" || op == "min" || op == "max" || op == "ptp") && kind_ != F64) k = I64;
    return NDArray(out, ns, kind_name(k));
}

namespace {
NDArray running(const NDArray& in, long axis, bool flat, bool product_op) {
    NDArray a = flat ? in.flatten() : in;
    const auto shape = a.shape();
    const std::size_t ax = norm_axis(flat ? 0 : axis, shape.size());
    auto data = a.data();
    std::vector<double> out(data.size());
    for_lanes(shape, data, ax, [&](std::vector<double>& lane, std::size_t o, std::size_t in, std::size_t inner) {
        double acc = product_op ? 1.0 : 0.0;
        for (std::size_t j = 0; j < lane.size(); ++j) {
            acc = product_op ? acc * lane[j] : acc + lane[j];
            out[(o * lane.size() + j) * inner + in] = acc;
        }
    });
    std::string dt = a.dtype() == "float64" ? "float64" : "int64";
    return NDArray(out, shape, dt);
}
} // namespace

NDArray NDArray::cumsum(long axis, bool flatten) const { return running(*this, axis, flatten, false); }
NDArray NDArray::cumprod(long axis, bool flatten) const { return running(*this, axis, flatten, true); }

NDArray NDArray::diff(int n, long axis) const {
    NDArray cur = *this;
    for (int it = 0; it < n; ++it) {
        const std::size_t a = norm_axis(axis, cur.ndim());
        auto ns = cur.shape_;
        if (ns[a] == 0) break;
        ns[a] -= 1;
        std::vector<double> out(product(ns));
        for_lanes(cur.shape_, cur.data_, a, [&](std::vector<double>& lane, std::size_t o, std::size_t in, std::size_t inner) {
            for (std::size_t j = 0; j + 1 < lane.size(); ++j) out[(o * (lane.size() - 1) + j) * inner + in] = lane[j + 1] - lane[j];
        });
        cur = NDArray(out, ns, cur.kind_ == F64 ? "float64" : "int64");
    }
    return cur;
}

NDArray NDArray::sort(long axis) const {
    const std::size_t a = norm_axis(axis, ndim());
    NDArray r = *this;
    for_lanes(shape_, data_, a, [&](std::vector<double>& lane, std::size_t o, std::size_t in, std::size_t inner) {
        std::sort(lane.begin(), lane.end(), [](double x, double y) { return x < y || (!std::isnan(x) && std::isnan(y)); });
        for (std::size_t j = 0; j < lane.size(); ++j) r.data_[(o * lane.size() + j) * inner + in] = lane[j];
    });
    return r;
}

NDArray NDArray::argsort(long axis) const {
    const std::size_t a = norm_axis(axis, ndim());
    NDArray r(shape_, 0.0);
    r.kind_ = I64;
    for_lanes(shape_, data_, a, [&](std::vector<double>& lane, std::size_t o, std::size_t in, std::size_t inner) {
        std::vector<std::size_t> ix(lane.size());
        std::iota(ix.begin(), ix.end(), 0);
        std::stable_sort(ix.begin(), ix.end(), [&](std::size_t i, std::size_t j) { return lane[i] < lane[j]; });
        for (std::size_t j = 0; j < ix.size(); ++j) r.data_[(o * lane.size() + j) * inner + in] = double(ix[j]);
    });
    return r;
}

// ---- linear algebra ---------------------------------------------------------------------

NDArray NDArray::dot(const NDArray& o) const {
    const int k = arith_kind(*this, o);
    if (ndim() == 0 || o.ndim() == 0) return mul(o);
    if (ndim() == 1 && o.ndim() == 1) {
        if (size() != o.size()) throw std::invalid_argument("shapes " + shape_str(shape_) + " and " + shape_str(o.shape_) + " not aligned");
        double s = 0;
        for (std::size_t i = 0; i < size(); ++i) s += data_[i] * o.data_[i];
        return NDArray({s}, {}, kind_name(k));
    }
    // promote 1-D operands to matrices, then drop the added axis
    const bool lvec = ndim() == 1, rvec = o.ndim() == 1;
    if (ndim() > 2 || o.ndim() > 2) throw std::invalid_argument("dot supports arrays of at most 2 dimensions");
    const std::size_t m = lvec ? 1 : shape_[0], kk = lvec ? shape_[0] : shape_[1];
    const std::size_t k2 = o.shape_[0], n = rvec ? 1 : o.shape_[1];
    if (kk != k2) throw std::invalid_argument("shapes " + shape_str(shape_) + " and " + shape_str(o.shape_) + " not aligned");
    std::vector<double> out(m * n, 0.0);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t p = 0; p < kk; ++p) {
            const double aip = data_[i * kk + p];
            for (std::size_t j = 0; j < n; ++j) out[i * n + j] += aip * o.data_[p * n + j];
        }
    std::vector<std::size_t> s;
    if (!lvec) s.push_back(m);
    if (!rvec) s.push_back(n);
    return NDArray(out, s, kind_name(k));
}

double NDArray::trace() const { return diagonal().sum(); }

NDArray NDArray::diagonal() const {
    if (ndim() != 2) throw std::invalid_argument("diagonal requires a 2-D array");
    const std::size_t n = std::min(shape_[0], shape_[1]);
    std::vector<double> d(n);
    for (std::size_t i = 0; i < n; ++i) d[i] = data_[i * shape_[1] + i];
    return NDArray(d, {n}, dtype());
}

// ---- free functions ---------------------------------------------------------------------

std::vector<std::size_t> broadcast_shapes(const std::vector<std::size_t>& a, const std::vector<std::size_t>& b) {
    const std::size_t nd = std::max(a.size(), b.size());
    std::vector<std::size_t> r(nd);
    for (std::size_t i = 0; i < nd; ++i) {
        std::size_t da = i < nd - a.size() ? 1 : a[i - (nd - a.size())];
        std::size_t db = i < nd - b.size() ? 1 : b[i - (nd - b.size())];
        if (da != db && da != 1 && db != 1)
            throw std::invalid_argument("operands could not be broadcast together with shapes " + shape_str(a) + " " +
                                        shape_str(b));
        r[i] = da == 1 ? db : da;
    }
    return r;
}

NDArray zeros(const std::vector<std::size_t>& shape) { return NDArray(shape, 0.0); }
NDArray ones(const std::vector<std::size_t>& shape) { return NDArray(shape, 1.0); }
NDArray full(const std::vector<std::size_t>& shape, double value, const std::string& dtype) {
    return NDArray(std::vector<double>(product(shape), value), shape, dtype);
}

NDArray arange(double start, double stop, double step, const std::string& dtype) {
    if (step == 0) throw std::invalid_argument("arange: step cannot be zero");
    const double n = std::ceil((stop - start) / step);
    const std::size_t count = n > 0 ? static_cast<std::size_t>(n) : 0;
    std::vector<double> d(count);
    for (std::size_t i = 0; i < count; ++i) d[i] = start + static_cast<double>(i) * step;
    return NDArray(d, {count}, dtype);
}

NDArray linspace(double start, double stop, std::size_t num, bool endpoint) {
    std::vector<double> d(num);
    const double div = endpoint ? static_cast<double>(num) - 1 : static_cast<double>(num);
    const double step = div > 0 ? (stop - start) / div : 0;
    for (std::size_t i = 0; i < num; ++i) d[i] = start + static_cast<double>(i) * step;
    if (endpoint && num > 1) d[num - 1] = stop;
    return NDArray(d, {num}, "float64");
}

NDArray logspace(double start, double stop, std::size_t num, double base) {
    auto l = linspace(start, stop, num, true).data();
    for (auto& v : l) v = std::pow(base, v);
    return NDArray(l, {num}, "float64");
}

NDArray eye(std::size_t n, std::size_t m, long k) {
    std::vector<double> d(n * m, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        long j = static_cast<long>(i) + k;
        if (j >= 0 && j < static_cast<long>(m)) d[i * m + static_cast<std::size_t>(j)] = 1.0;
    }
    return NDArray(d, {n, m}, "float64");
}

NDArray concatenate(const std::vector<NDArray>& arrays, long axis) {
    if (arrays.empty()) throw std::invalid_argument("need at least one array to concatenate");
    const auto s0 = arrays[0].shape();
    const std::size_t a = norm_axis(axis, s0.size());
    auto ns = s0;
    ns[a] = 0;
    int k = BOOL;
    for (const auto& arr : arrays) {
        auto s = arr.shape();
        if (s.size() != s0.size()) throw std::invalid_argument("all arrays must have the same number of dimensions");
        for (std::size_t i = 0; i < s.size(); ++i)
            if (i != a && s[i] != s0[i]) throw std::invalid_argument("concatenate: dimensions must match except on the join axis");
        ns[a] += s[a];
        k = std::min(k, kind_of(arr.dtype()));
    }
    std::size_t outer = 1, inner = 1;
    for (std::size_t i = 0; i < a; ++i) outer *= s0[i];
    for (std::size_t i = a + 1; i < s0.size(); ++i) inner *= s0[i];
    std::vector<double> out;
    out.reserve(product(ns));
    for (std::size_t o = 0; o < outer; ++o)
        for (const auto& arr : arrays) {
            const auto d = arr.data();
            const std::size_t chunk = arr.shape()[a] * inner;
            out.insert(out.end(), d.begin() + static_cast<long>(o * chunk), d.begin() + static_cast<long>((o + 1) * chunk));
        }
    return NDArray(out, ns, kind_name(k));
}

NDArray stack(const std::vector<NDArray>& arrays, long axis) {
    if (arrays.empty()) throw std::invalid_argument("need at least one array to stack");
    std::vector<NDArray> ex;
    for (const auto& a : arrays) {
        if (a.shape() != arrays[0].shape()) throw std::invalid_argument("all input arrays must have the same shape");
        ex.push_back(a.expand_dims(axis));
    }
    return concatenate(ex, axis < 0 ? axis : axis);
}

std::vector<NDArray> meshgrid(const NDArray& x, const NDArray& y) {
    const std::size_t nx = x.size(), ny = y.size();
    const auto dx = x.data(), dy = y.data();
    std::vector<double> X(nx * ny), Y(nx * ny);
    for (std::size_t i = 0; i < ny; ++i)
        for (std::size_t j = 0; j < nx; ++j) {
            X[i * nx + j] = dx[j];
            Y[i * nx + j] = dy[i];
        }
    return {NDArray(X, {ny, nx}, x.dtype()), NDArray(Y, {ny, nx}, y.dtype())};
}

NDArray where(const NDArray& cond, const NDArray& x, const NDArray& y) {
    const auto s = broadcast_shapes(broadcast_shapes(cond.shape(), x.shape()), y.shape());
    const auto c = cond.broadcast_to(s).data(), a = x.broadcast_to(s).data(), b = y.broadcast_to(s).data();
    std::vector<double> out(c.size());
    for (std::size_t i = 0; i < c.size(); ++i) out[i] = c[i] != 0 ? a[i] : b[i];
    const int k = std::min(kind_of(x.dtype()), kind_of(y.dtype()));
    return NDArray(out, s, kind_name(k));
}

NDArray interp(const NDArray& x, const NDArray& xp, const NDArray& fp) {
    const auto X = x.data(), XP = xp.data(), FP = fp.data();
    if (XP.size() != FP.size() || XP.empty()) throw std::invalid_argument("interp: xp and fp must have the same non-zero length");
    std::vector<double> out(X.size());
    for (std::size_t i = 0; i < X.size(); ++i) {
        const double v = X[i];
        if (v <= XP.front()) out[i] = FP.front();
        else if (v >= XP.back()) out[i] = FP.back();
        else {
            auto it = std::upper_bound(XP.begin(), XP.end(), v);
            const std::size_t j = static_cast<std::size_t>(it - XP.begin());
            const double t = (v - XP[j - 1]) / (XP[j] - XP[j - 1]);
            out[i] = FP[j - 1] + t * (FP[j] - FP[j - 1]);
        }
    }
    return NDArray(out, x.shape(), "float64");
}

NDArray histogram_counts(const NDArray& data, std::size_t bins, double lo, double hi) {
    if (bins == 0) throw std::invalid_argument("histogram: bins must be positive");
    std::vector<double> c(bins, 0.0);
    const double w = (hi - lo) / static_cast<double>(bins);
    for (double v : data.data()) {
        if (std::isnan(v) || v < lo || v > hi) continue;
        std::size_t b = w > 0 ? static_cast<std::size_t>((v - lo) / w) : 0;
        if (b >= bins) b = bins - 1;
        c[b] += 1;
    }
    return NDArray(c, {bins}, "int64");
}

NDArray solve(const NDArray& a, const NDArray& b) {
    const auto sa = a.shape();
    if (sa.size() != 2 || sa[0] != sa[1]) throw std::invalid_argument("solve: a must be square");
    const std::size_t n = sa[0];
    const bool vec = b.ndim() == 1;
    if (b.shape()[0] != n) throw std::invalid_argument("solve: incompatible dimensions");
    const std::size_t m = vec ? 1 : b.shape()[1];
    auto A = a.data();
    auto B = b.data();
    for (std::size_t c = 0; c < n; ++c) {
        std::size_t p = c;
        for (std::size_t r = c + 1; r < n; ++r)
            if (std::fabs(A[r * n + c]) > std::fabs(A[p * n + c])) p = r;
        if (std::fabs(A[p * n + c]) < 1e-300) throw std::runtime_error("Singular matrix");
        if (p != c) {
            for (std::size_t j = 0; j < n; ++j) std::swap(A[c * n + j], A[p * n + j]);
            for (std::size_t j = 0; j < m; ++j) std::swap(B[c * m + j], B[p * m + j]);
        }
        for (std::size_t r = c + 1; r < n; ++r) {
            const double f = A[r * n + c] / A[c * n + c];
            if (f == 0) continue;
            for (std::size_t j = c; j < n; ++j) A[r * n + j] -= f * A[c * n + j];
            for (std::size_t j = 0; j < m; ++j) B[r * m + j] -= f * B[c * m + j];
        }
    }
    for (std::size_t c = n; c-- > 0;)
        for (std::size_t j = 0; j < m; ++j) {
            double s = B[c * m + j];
            for (std::size_t k = c + 1; k < n; ++k) s -= A[c * n + k] * B[k * m + j];
            B[c * m + j] = s / A[c * n + c];
        }
    return NDArray(B, b.shape(), "float64");
}

NDArray inv(const NDArray& a) {
    const auto s = a.shape();
    if (s.size() != 2 || s[0] != s[1]) throw std::invalid_argument("inv: a must be square");
    return solve(a, eye(s[0], s[0], 0));
}

double det(const NDArray& a) {
    const auto s = a.shape();
    if (s.size() != 2 || s[0] != s[1]) throw std::invalid_argument("det: a must be square");
    const std::size_t n = s[0];
    auto A = a.data();
    double d = 1;
    for (std::size_t c = 0; c < n; ++c) {
        std::size_t p = c;
        for (std::size_t r = c + 1; r < n; ++r)
            if (std::fabs(A[r * n + c]) > std::fabs(A[p * n + c])) p = r;
        if (A[p * n + c] == 0) return 0.0;
        if (p != c) {
            for (std::size_t j = 0; j < n; ++j) std::swap(A[c * n + j], A[p * n + j]);
            d = -d;
        }
        d *= A[c * n + c];
        for (std::size_t r = c + 1; r < n; ++r) {
            const double f = A[r * n + c] / A[c * n + c];
            for (std::size_t j = c; j < n; ++j) A[r * n + j] -= f * A[c * n + j];
        }
    }
    return d;
}

double norm(const NDArray& a) {
    double s = 0;
    for (double v : a.data()) s += v * v;
    return std::sqrt(s);
}

NDArray eigvalsh(const NDArray& a) {
    const auto s = a.shape();
    if (s.size() != 2 || s[0] != s[1]) throw std::invalid_argument("eigvalsh: a must be square");
    const std::size_t n = s[0];
    auto A = a.data();
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = i + 1; j < n; ++j) off += A[i * n + j] * A[i * n + j];
        if (off < 1e-22) break;
        for (std::size_t p = 0; p < n; ++p)
            for (std::size_t q = p + 1; q < n; ++q) {
                const double apq = A[p * n + q];
                if (std::fabs(apq) < 1e-300) continue;
                const double theta = (A[q * n + q] - A[p * n + p]) / (2 * apq);
                const double t = (theta >= 0 ? 1 : -1) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
                const double c = 1 / std::sqrt(t * t + 1), sn = t * c;
                for (std::size_t k = 0; k < n; ++k) {
                    const double akp = A[k * n + p], akq = A[k * n + q];
                    A[k * n + p] = c * akp - sn * akq;
                    A[k * n + q] = sn * akp + c * akq;
                }
                for (std::size_t k = 0; k < n; ++k) {
                    const double apk = A[p * n + k], aqk = A[q * n + k];
                    A[p * n + k] = c * apk - sn * aqk;
                    A[q * n + k] = sn * apk + c * aqk;
                }
            }
    }
    std::vector<double> ev(n);
    for (std::size_t i = 0; i < n; ++i) ev[i] = A[i * n + i];
    std::sort(ev.begin(), ev.end());
    return NDArray(ev, {n}, "float64");
}

NDArray outer(const NDArray& a, const NDArray& b) {
    const auto x = a.data(), y = b.data();
    std::vector<double> out(x.size() * y.size());
    for (std::size_t i = 0; i < x.size(); ++i)
        for (std::size_t j = 0; j < y.size(); ++j) out[i * y.size() + j] = x[i] * y[j];
    return NDArray(out, {x.size(), y.size()}, kind_name(arith_kind(a, b)));
}

NDArray polyfit(const NDArray& x, const NDArray& y, std::size_t deg) {
    const auto X = x.data(), Y = y.data();
    if (X.size() != Y.size()) throw std::invalid_argument("polyfit: x and y must have the same length");
    const std::size_t m = deg + 1;
    // normal equations on a Vandermonde basis (highest power first)
    std::vector<double> AtA(m * m, 0.0), Aty(m, 0.0);
    for (std::size_t i = 0; i < X.size(); ++i) {
        std::vector<double> row(m);
        for (std::size_t j = 0; j < m; ++j) row[j] = std::pow(X[i], static_cast<double>(deg - j));
        for (std::size_t r = 0; r < m; ++r) {
            Aty[r] += row[r] * Y[i];
            for (std::size_t c = 0; c < m; ++c) AtA[r * m + c] += row[r] * row[c];
        }
    }
    return solve(NDArray(AtA, {m, m}, "float64"), NDArray(Aty, {m}, "float64"));
}

NDArray polyval(const NDArray& coeffs, const NDArray& x) {
    const auto c = coeffs.data();
    auto X = x.data();
    for (auto& v : X) {
        double acc = 0;
        for (double ci : c) acc = acc * v + ci;
        v = acc;
    }
    return NDArray(X, x.shape(), "float64");
}

NDArray unique(const NDArray& a) {
    auto d = a.data();
    std::sort(d.begin(), d.end());
    d.erase(std::unique(d.begin(), d.end()), d.end());
    const std::size_t n = d.size();
    return NDArray(d, {n}, a.dtype());
}

NDArray convolve(const NDArray& a, const NDArray& v) {
    const auto x = a.data(), y = v.data();
    if (x.empty() || y.empty()) throw std::invalid_argument("convolve: inputs cannot be empty");
    std::vector<double> out(x.size() + y.size() - 1, 0.0);
    for (std::size_t i = 0; i < x.size(); ++i)
        for (std::size_t j = 0; j < y.size(); ++j) out[i + j] += x[i] * y[j];
    const std::size_t n = out.size();
    return NDArray(out, {n}, kind_name(arith_kind(a, v)));
}

double trapezoid(const NDArray& y, const NDArray& x) {
    const auto Y = y.data(), X = x.data();
    if (X.size() != Y.size()) throw std::invalid_argument("trapezoid: x and y must have the same length");
    double s = 0;
    for (std::size_t i = 1; i < Y.size(); ++i) s += 0.5 * (Y[i] + Y[i - 1]) * (X[i] - X[i - 1]);
    return s;
}

// ---- random --------------------------------------------------------------------------------

Random::Random(std::uint64_t seed) : engine_(seed) {}
void Random::seed(std::uint64_t seed) { engine_.seed(seed); }

NDArray Random::rand(const std::vector<std::size_t>& shape) { return uniform(0.0, 1.0, shape); }

NDArray Random::randn(const std::vector<std::size_t>& shape) { return normal(0.0, 1.0, shape); }

NDArray Random::uniform(double lo, double hi, const std::vector<std::size_t>& shape) {
    std::uniform_real_distribution<double> d(lo, hi);
    std::vector<double> v(product(shape));
    for (auto& x : v) x = d(engine_);
    return NDArray(v, shape, "float64");
}

NDArray Random::normal(double loc, double scale, const std::vector<std::size_t>& shape) {
    std::normal_distribution<double> d(loc, scale);
    std::vector<double> v(product(shape));
    for (auto& x : v) x = d(engine_);
    return NDArray(v, shape, "float64");
}

NDArray Random::integers(long lo, long hi, const std::vector<std::size_t>& shape) {
    if (hi <= lo) throw std::invalid_argument("integers: high must be greater than low");
    std::uniform_int_distribution<long> d(lo, hi - 1);
    std::vector<double> v(product(shape));
    for (auto& x : v) x = static_cast<double>(d(engine_));
    return NDArray(v, shape, "int64");
}

NDArray Random::exponential(double scale, const std::vector<std::size_t>& shape) {
    std::exponential_distribution<double> d(1.0 / scale);
    std::vector<double> v(product(shape));
    for (auto& x : v) x = d(engine_);
    return NDArray(v, shape, "float64");
}

NDArray Random::poisson(double lam, const std::vector<std::size_t>& shape) {
    std::poisson_distribution<long> d(lam);
    std::vector<double> v(product(shape));
    for (auto& x : v) x = static_cast<double>(d(engine_));
    return NDArray(v, shape, "int64");
}

NDArray Random::permutation(std::size_t n) {
    std::vector<double> v(n);
    std::iota(v.begin(), v.end(), 0.0);
    std::shuffle(v.begin(), v.end(), engine_);
    return NDArray(v, {n}, "int64");
}

NDArray Random::choice(const NDArray& a, std::size_t n, bool replace) {
    auto src = a.data();
    std::vector<double> out(n);
    if (replace) {
        if (src.empty()) throw std::invalid_argument("choice: a cannot be empty");
        std::uniform_int_distribution<std::size_t> d(0, src.size() - 1);
        for (auto& x : out) x = src[d(engine_)];
    } else {
        if (n > src.size()) throw std::invalid_argument("choice: cannot take a larger sample than population without replacement");
        std::shuffle(src.begin(), src.end(), engine_);
        std::copy(src.begin(), src.begin() + static_cast<long>(n), out.begin());
    }
    return NDArray(out, {n}, a.dtype());
}

} // namespace pyw
