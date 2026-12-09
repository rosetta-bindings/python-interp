#pragma once
// pyw — the C++ core behind the mini `numpy` shipped with the wasm interpreter.
//
// One n-dimensional, contiguous, row-major array of doubles. Integer and
// boolean arrays share the double storage and differ only by their dtype tag,
// which drives printing, masking and the dtype of results.
//
// Indexing in the scripting layer is decomposed into the primitives below:
// basic (int / slice) indexing -> select() / assign(), boolean masks ->
// compress() / put_mask(), integer arrays -> take().

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace pyw {

/**
 * @brief N-dimensional array of float64 / int64 / bool values (contiguous, row-major).
 */
class NDArray {
public:
    /// Empty 1-D array (shape (0,)).
    NDArray();
    /**
     * @brief Array of the given shape filled with one value.
     * @param shape dimensions, outermost first
     * @param fill value of every element
     */
    NDArray(const std::vector<std::size_t>& shape, double fill);
    /**
     * @brief Array over row-major data.
     * @param data flat values; its size must be the product of shape
     * @param shape dimensions, outermost first
     * @param dtype "float64", "int64" or "bool"
     */
    NDArray(const std::vector<double>& data, const std::vector<std::size_t>& shape,
            const std::string& dtype);

    // ---- description ------------------------------------------------------
    /// Dimensions, outermost first.
    std::vector<std::size_t> shape() const;
    /// Number of dimensions.
    std::size_t ndim() const;
    /// Total number of elements.
    std::size_t size() const;
    /// Element type: "float64", "int64" or "bool".
    std::string dtype() const;
    /// Flat copy of the values in row-major order.
    std::vector<double> data() const;
    /// Copy converted to another dtype ("float64", "int64" — truncation — or "bool").
    NDArray astype(const std::string& dtype) const;
    /// numpy-style str(): `[1. 2. 3.]`.
    std::string to_string() const;
    /// numpy-style repr(): `array([1., 2., 3.])`.
    std::string repr() const;

    // ---- element access ---------------------------------------------------
    /// Value at a flat (row-major) index; negative counts from the end.
    double item(long flat_index) const;
    /// Sets the value at a flat index; negative counts from the end.
    void set_item(long flat_index, double value);

    // ---- shape manipulation -------------------------------------------------
    /// Same data, new shape; one dimension may be -1 (inferred).
    NDArray reshape(const std::vector<long>& shape) const;
    /// Reverses the axes (matrix transpose for 2-D).
    NDArray transpose() const;
    /// Permutes the axes: result axis i is input axis axes[i].
    NDArray permute(const std::vector<std::size_t>& axes) const;
    /// 1-D copy.
    NDArray flatten() const;
    /// Deep copy.
    NDArray copy() const;
    /// Copy broadcast to a larger shape (numpy broadcasting rules).
    NDArray broadcast_to(const std::vector<std::size_t>& shape) const;
    /// Inserts a length-1 axis at position axis.
    NDArray expand_dims(long axis) const;
    /// Removes every length-1 axis.
    NDArray squeeze() const;

    // ---- indexing primitives ------------------------------------------------
    /**
     * @brief Basic indexing: one (start, stop, step) range per axis.
     * @param starts resolved start of each axis (as slice.indices gives)
     * @param stops resolved stop of each axis
     * @param steps non-zero step of each axis
     * @param drop axes indexed by an integer, removed from the result (1 = drop)
     */
    NDArray select(const std::vector<long>& starts, const std::vector<long>& stops,
                   const std::vector<long>& steps, const std::vector<int>& drop) const;
    /// Writes value (broadcast to the selection) into the range select() would read.
    void assign(const std::vector<long>& starts, const std::vector<long>& stops,
                const std::vector<long>& steps, const std::vector<int>& drop,
                const NDArray& value);
    /// Elements where mask is true, as a 1-D array (mask has this array's size).
    NDArray compress(const NDArray& mask) const;
    /// Writes value where mask is true: one value, or one per true element.
    void put_mask(const NDArray& mask, const NDArray& value);
    /// Sub-arrays at integer positions along an axis (fancy indexing).
    NDArray take(const std::vector<long>& indices, long axis) const;

    // ---- element-wise arithmetic (broadcasting) ---------------------------------
    NDArray add(const NDArray& other) const;
    NDArray sub(const NDArray& other) const;
    NDArray mul(const NDArray& other) const;
    /// True division (always float64).
    NDArray div(const NDArray& other) const;
    NDArray floordiv(const NDArray& other) const;
    /// Python-style modulo (sign of the divisor).
    NDArray mod(const NDArray& other) const;
    NDArray pow(const NDArray& other) const;
    NDArray minimum(const NDArray& other) const;
    NDArray maximum(const NDArray& other) const;
    NDArray arctan2(const NDArray& other) const;
    NDArray hypot(const NDArray& other) const;

    // ---- comparisons and logic (bool results) ---------------------------------
    NDArray lt(const NDArray& other) const;
    NDArray le(const NDArray& other) const;
    NDArray gt(const NDArray& other) const;
    NDArray ge(const NDArray& other) const;
    NDArray eq(const NDArray& other) const;
    NDArray ne(const NDArray& other) const;
    NDArray logical_and(const NDArray& other) const;
    NDArray logical_or(const NDArray& other) const;
    NDArray logical_xor(const NDArray& other) const;
    NDArray logical_not() const;
    /// Element-wise closeness: |a - b| <= atol + rtol * |b|.
    NDArray isclose(const NDArray& other, double rtol, double atol) const;

    // ---- unary functions --------------------------------------------------------
    /**
     * @brief Applies a named element-wise function.
     * @param name one of negative, abs, sqrt, square, exp, expm1, log, log1p, log2,
     *        log10, sin, cos, tan, arcsin, arccos, arctan, sinh, cosh, tanh,
     *        arcsinh, arccosh, arctanh, floor, ceil, trunc, rint, sign, isnan,
     *        isinf, isfinite, deg2rad, rad2deg, reciprocal
     */
    NDArray apply(const std::string& name) const;
    /// Rounds to a number of decimals (half to even, like numpy).
    NDArray round(int decimals) const;
    /// Limits every value to [lo, hi].
    NDArray clip(double lo, double hi) const;

    // ---- reductions over the whole array -------------------------------------
    double sum() const;
    double prod() const;
    double mean() const;
    /// Variance with ddof delta degrees of freedom.
    double var(int ddof) const;
    /// Standard deviation with ddof delta degrees of freedom.
    double stddev(int ddof) const;
    double min() const;
    double max() const;
    /// Flat index of the minimum.
    long argmin() const;
    /// Flat index of the maximum.
    long argmax() const;
    bool any() const;
    bool all() const;
    /// Median of all values.
    double median() const;

    // ---- reductions along one axis ---------------------------------------------
    /**
     * @brief Reduces one axis, which is removed from the result.
     * @param op sum, prod, mean, var, std, min, max, argmin, argmax, any, all, median, ptp
     * @param axis the axis to reduce; negative counts from the end
     * @param ddof delta degrees of freedom of var / std
     */
    NDArray reduce(const std::string& op, long axis, int ddof) const;
    /// Running sum along an axis; flattened first when flatten is true.
    NDArray cumsum(long axis, bool flatten) const;
    /// Running product along an axis; flattened first when flatten is true.
    NDArray cumprod(long axis, bool flatten) const;
    /// n-th discrete difference along an axis.
    NDArray diff(int n, long axis) const;
    /// Sorted copy along an axis.
    NDArray sort(long axis) const;
    /// Indices that sort the array along an axis (stable).
    NDArray argsort(long axis) const;

    // ---- linear algebra -----------------------------------------------------------
    /// numpy.dot: inner product (1-D), matrix-vector or matrix-matrix product.
    NDArray dot(const NDArray& other) const;
    /// Sum of the main diagonal of a 2-D array.
    double trace() const;
    /// Main diagonal of a 2-D array.
    NDArray diagonal() const;

private:
    std::vector<std::size_t> shape_;
    std::vector<double> data_;
    int kind_ = 0; // 0 float64, 1 int64, 2 bool
};

// ---- creation ----------------------------------------------------------------------
/// Array of zeros (float64).
NDArray zeros(const std::vector<std::size_t>& shape);
/// Array of ones (float64).
NDArray ones(const std::vector<std::size_t>& shape);
/// Array filled with one value of a dtype.
NDArray full(const std::vector<std::size_t>& shape, double value, const std::string& dtype);
/**
 * @brief Evenly spaced values in [start, stop).
 * @param dtype "int64" when every argument is integral, else "float64"
 */
NDArray arange(double start, double stop, double step, const std::string& dtype);
/// num evenly spaced samples over [start, stop] (stop excluded unless endpoint).
NDArray linspace(double start, double stop, std::size_t num, bool endpoint);
/// num samples evenly spaced on a log scale, base**start .. base**stop.
NDArray logspace(double start, double stop, std::size_t num, double base);
/// n x m matrix with ones on the k-th diagonal.
NDArray eye(std::size_t n, std::size_t m, long k);
/// Joins arrays along an existing axis.
NDArray concatenate(const std::vector<NDArray>& arrays, long axis);
/// Joins arrays along a new axis.
NDArray stack(const std::vector<NDArray>& arrays, long axis);
/// Coordinate matrices ('xy' indexing) from two 1-D coordinate vectors.
std::vector<NDArray> meshgrid(const NDArray& x, const NDArray& y);
/// x where cond is true, else y (broadcasting the three).
NDArray where(const NDArray& cond, const NDArray& x, const NDArray& y);
/// Shape resulting from broadcasting two shapes; throws when incompatible.
std::vector<std::size_t> broadcast_shapes(const std::vector<std::size_t>& a,
                                          const std::vector<std::size_t>& b);

// ---- numerical helpers -----------------------------------------------------------------
/// One-dimensional linear interpolation of (xp, fp) at x (xp increasing).
NDArray interp(const NDArray& x, const NDArray& xp, const NDArray& fp);
/// Counts of data in bins equal-width bins spanning [lo, hi].
NDArray histogram_counts(const NDArray& data, std::size_t bins, double lo, double hi);
/// Least-squares polynomial coefficients, highest degree first.
NDArray polyfit(const NDArray& x, const NDArray& y, std::size_t deg);
/// Evaluates a polynomial (coefficients highest degree first) at x.
NDArray polyval(const NDArray& coeffs, const NDArray& x);
/// Sorted unique values of the flattened array.
NDArray unique(const NDArray& a);
/// Discrete linear convolution of two 1-D arrays ('full' mode).
NDArray convolve(const NDArray& a, const NDArray& v);
/// Trapezoidal integral of y over x.
double trapezoid(const NDArray& y, const NDArray& x);

// ---- linear algebra ----------------------------------------------------------------------
/// Solves a x = b for a square a (b is 1-D or 2-D).
NDArray solve(const NDArray& a, const NDArray& b);
/// Inverse of a square matrix.
NDArray inv(const NDArray& a);
/// Determinant of a square matrix.
double det(const NDArray& a);
/// Frobenius norm (2-norm of a vector).
double norm(const NDArray& a);
/// Eigenvalues of a symmetric matrix, ascending (Jacobi rotations).
NDArray eigvalsh(const NDArray& a);
/// Outer product of two vectors.
NDArray outer(const NDArray& a, const NDArray& b);

/**
 * @brief Pseudo-random generator (64-bit Mersenne Twister) behind numpy.random.
 */
class Random {
public:
    /// Generator seeded with seed.
    explicit Random(std::uint64_t seed);
    /// Re-seeds the generator.
    void seed(std::uint64_t seed);
    /// Uniform samples in [0, 1).
    NDArray rand(const std::vector<std::size_t>& shape);
    /// Standard normal samples.
    NDArray randn(const std::vector<std::size_t>& shape);
    /// Uniform samples in [lo, hi).
    NDArray uniform(double lo, double hi, const std::vector<std::size_t>& shape);
    /// Normal samples of mean loc and standard deviation scale.
    NDArray normal(double loc, double scale, const std::vector<std::size_t>& shape);
    /// Integers uniform in [lo, hi).
    NDArray integers(long lo, long hi, const std::vector<std::size_t>& shape);
    /// Exponential samples of the given scale (1 / rate).
    NDArray exponential(double scale, const std::vector<std::size_t>& shape);
    /// Poisson samples of mean lam.
    NDArray poisson(double lam, const std::vector<std::size_t>& shape);
    /// Random permutation of 0 .. n-1.
    NDArray permutation(std::size_t n);
    /// Samples of a 1-D array, with or without replacement.
    NDArray choice(const NDArray& a, std::size_t n, bool replace);

private:
    std::mt19937_64 engine_;
};

} // namespace pyw
