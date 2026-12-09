#pragma once
// pyw — the C++ core behind the mini `matplotlib` shipped with the wasm interpreter.
//
// A Figure holds a grid of Axes; each Axes records artists (lines, markers,
// bars, filled areas, images, wedges, text) and the whole figure renders to a
// standalone SVG document. Styling arguments take matplotlib's spellings:
// colors ("C0", "r", "tab:blue", "#1f77b4", "0.5"), line styles ("-", "--",
// "-.", ":"), markers ("o", "s", "^", "x", "+", "*", "D", ".") and colormaps
// ("viridis", "plasma", "inferno", "magma", "cividis", "gray", "hot", "jet",
// "coolwarm", "RdBu", "Blues", "Greens", "Reds", each with a "_r" variant).
// An empty string or a NaN number always means "the default".

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace pyw {

namespace detail {
struct AxesImpl;
}

/**
 * @brief One plotting area of a Figure: data artists, axis scales, ticks, labels and legend.
 */
class Axes {
public:
    /// Axes occupying cell index (1-based, row-major) of an nrows x ncols grid.
    Axes(int nrows, int ncols, int index);

    // ---- artists ---------------------------------------------------------------
    /**
     * @brief Line and/or markers through (x, y).
     * @param fmt matplotlib format string such as "r--o" (may be empty)
     * @param color overrides the color of fmt; empty picks the next cycle color
     * @param label legend entry; empty or starting with "_" is not listed
     * @param linewidth line width in points (NaN: 1.5)
     * @param linestyle overrides the line style of fmt ("-", "--", "-.", ":", "none")
     * @param marker overrides the marker of fmt
     * @param markersize marker size in points (NaN: 6)
     * @param alpha opacity in [0, 1] (NaN: 1)
     */
    void plot(const std::vector<double>& x, const std::vector<double>& y, const std::string& fmt,
              const std::string& color, const std::string& label, double linewidth,
              const std::string& linestyle, const std::string& marker, double markersize, double alpha);
    /**
     * @brief Markers at (x, y), sized and colored per point.
     * @param sizes marker areas in points^2: one per point, one for all, or empty (36)
     * @param colors one color per point, one for all, or empty (next cycle color)
     * @param values when not empty, one scalar per point mapped through cmap
     * @param cmap colormap of values
     * @param vmin lower end of the color scale (NaN: min of values)
     * @param vmax upper end of the color scale (NaN: max of values)
     * @param edgecolor marker outline color (empty: none)
     */
    void scatter(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& sizes,
                 const std::vector<std::string>& colors, const std::vector<double>& values,
                 const std::string& cmap, double vmin, double vmax, const std::string& marker,
                 const std::string& label, double alpha, const std::string& edgecolor);
    /**
     * @brief Bars centred at x (or y, when horizontal).
     * @param height bar lengths
     * @param width bar thickness in data units
     * @param bottom bar bases: one per bar, one for all, or empty (0)
     * @param colors one color per bar, one for all, or empty (next cycle color)
     */
    void bar(const std::vector<double>& x, const std::vector<double>& height, double width,
             const std::vector<double>& bottom, const std::vector<std::string>& colors, const std::string& label,
             const std::string& edgecolor, double alpha, bool horizontal);
    /**
     * @brief Histogram of data drawn as adjacent bars; returns the bin counts (or densities).
     * @param bins number of equal-width bins
     * @param lo lower edge of the first bin (NaN: min of data)
     * @param hi upper edge of the last bin (NaN: max of data)
     * @param density normalise so that the area sums to 1
     * @param histtype "bar" or "step"
     */
    std::vector<double> hist(const std::vector<double>& data, std::size_t bins, double lo, double hi,
                             bool density, const std::string& color, const std::string& label, double alpha,
                             const std::string& edgecolor, const std::string& histtype);
    /// Area between y1 and y2 over x.
    void fill_between(const std::vector<double>& x, const std::vector<double>& y1, const std::vector<double>& y2,
                      const std::string& color, double alpha, const std::string& label);
    /// Points with vertical error bars (yerr) and horizontal ones (xerr); either may be empty.
    void errorbar(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& yerr,
                  const std::vector<double>& xerr, const std::string& fmt, const std::string& color,
                  const std::string& label, double capsize);
    /// Horizontal line across the whole axes at data height y.
    void axhline(double y, const std::string& color, const std::string& linestyle, double linewidth);
    /// Vertical line across the whole axes at data position x.
    void axvline(double x, const std::string& color, const std::string& linestyle, double linewidth);
    /**
     * @brief Image of a rows x cols scalar grid mapped through a colormap.
     * @param data row-major values, first row at the top unless origin is "lower"
     * @param extent [left, right, bottom, top] in data units; empty: pixel centres at integers
     * @param origin "upper" or "lower"
     * @param aspect "equal" (square pixels) or "auto"
     */
    void imshow(const std::vector<double>& data, std::size_t rows, std::size_t cols, const std::string& cmap,
                double vmin, double vmax, const std::vector<double>& extent, const std::string& origin,
                const std::string& aspect);
    /**
     * @brief Filled contours of a rows x cols grid sampled at (x, y) coordinates.
     * @param x one coordinate per column
     * @param y one coordinate per row
     * @param levels number of color bands
     */
    void contourf(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& z,
                  std::size_t levels, const std::string& cmap);
    /**
     * @brief Contour lines of a rows x cols grid sampled at (x, y) coordinates.
     *
     * Only the levels strictly inside the data range are drawn, as in matplotlib.
     * @param x one coordinate per column
     * @param y one coordinate per row
     * @param levels the values to draw lines at; empty: about `nlevels` nicely rounded values
     * @param nlevels number of levels to aim for when `levels` is empty
     * @param cmap colormap coloring the lines by level when `colors` is empty
     * @param colors line colors, cycled over the levels; empty: from `cmap`
     * @param linewidths line widths in points, cycled over the levels; empty: 1.5
     * @param linestyle "-", "--", "-." or ":"; empty: solid, but dashed for the negative
     *        levels when every line has the same color
     */
    void contour(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& z,
                 const std::vector<double>& levels, std::size_t nlevels, const std::string& cmap,
                 const std::vector<std::string>& colors, const std::vector<double>& linewidths,
                 const std::string& linestyle);
    /**
     * @brief Pie chart.
     * @param pct_labels text drawn inside each wedge (empty: none)
     * @param startangle angle of the first wedge's start, degrees counter-clockwise from +x
     */
    void pie(const std::vector<double>& values, const std::vector<std::string>& labels,
             const std::vector<std::string>& colors, const std::vector<std::string>& pct_labels, double startangle);
    /**
     * @brief Text at data coordinates.
     * @param ha horizontal alignment: "left", "center" or "right"
     * @param va vertical alignment: "baseline", "bottom", "center" or "top"
     */
    void text(double x, double y, const std::string& s, const std::string& color, double fontsize,
              const std::string& ha, const std::string& va);
    /// Colorbar for the last color-mapped artist (image, scatter values, contourf, contour).
    void colorbar(const std::string& label);

    // ---- decoration --------------------------------------------------------------
    void set_title(const std::string& title);
    void set_xlabel(const std::string& label);
    void set_ylabel(const std::string& label);
    /// Fixes the x range; NaN keeps that end automatic.
    void set_xlim(double lo, double hi);
    /// Fixes the y range; NaN keeps that end automatic.
    void set_ylim(double lo, double hi);
    /// Current x range [lo, hi] (autoscaled when not fixed).
    std::vector<double> get_xlim() const;
    /// Current y range [lo, hi] (autoscaled when not fixed).
    std::vector<double> get_ylim() const;
    /// "linear" or "log".
    void set_xscale(const std::string& scale);
    /// "linear" or "log".
    void set_yscale(const std::string& scale);
    /// Tick positions and, optionally, their labels (empty: formatted positions).
    void set_xticks(const std::vector<double>& ticks, const std::vector<std::string>& labels);
    /// Tick positions and, optionally, their labels (empty: formatted positions).
    void set_yticks(const std::vector<double>& ticks, const std::vector<std::string>& labels);
    /// Shows or hides the grid lines.
    void grid(bool visible);
    /**
     * @brief Shows the legend of labelled artists.
     * @param loc "best", "upper right", "upper left", "lower left", "lower right",
     *        "center", "upper center", "lower center", "center left", "center right"
     */
    void legend(const std::string& loc);
    /// "equal" (one data unit is as long on both axes) or "auto".
    void set_aspect(const std::string& aspect);
    /// Shows or hides the frame, ticks and labels.
    void set_axis_on(bool on);
    /// Removes every artist and decoration.
    void cla();
    /// Number of artists drawn so far.
    std::size_t num_artists() const;

    // ---- rendering (used by Figure) ----------------------------------------------------
    /// Grid cell as {nrows, ncols, index}.
    std::vector<int> grid_cell() const;
    /// SVG fragment drawing this axes inside the pixel box (x, y, w, h); id makes clip ids unique.
    std::string render_svg(double x, double y, double w, double h, double dpi, int id) const;

private:
    std::shared_ptr<detail::AxesImpl> impl_;
};

/**
 * @brief A figure: a grid of Axes rendered to SVG.
 */
class Figure {
public:
    /**
     * @brief Empty figure.
     * @param width width in inches (matplotlib default 6.4)
     * @param height height in inches (matplotlib default 4.8)
     * @param dpi pixels per inch (matplotlib default 100)
     */
    Figure(double width, double height, double dpi);
    /// Adds (or returns the existing) axes at cell index (1-based) of an nrows x ncols grid.
    std::shared_ptr<Axes> add_subplot(int nrows, int ncols, int index);
    /// Number of axes.
    std::size_t num_axes() const;
    /// Axes number i in creation order.
    std::shared_ptr<Axes> axes_at(std::size_t i) const;
    /// Title above every subplot.
    void suptitle(const std::string& title);
    /// Resizes the figure (inches).
    void set_size_inches(double width, double height);
    /// Tighter margins computed from the titles and labels present.
    void tight_layout();
    /// Removes every axes.
    void clear();
    /// Standalone SVG document of the figure.
    std::string to_svg() const;
    /// Writes to_svg() to a file.
    void savefig(const std::string& path) const;

private:
    double width_, height_, dpi_;
    bool tight_ = false;
    std::string suptitle_;
    std::vector<std::shared_ptr<Axes>> axes_;
};

} // namespace pyw
