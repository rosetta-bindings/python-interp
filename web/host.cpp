// pyw web host — embeds CPython (statically linked, wasm32-emscripten) and exposes
// an Interpreter to JavaScript.
//
// Built-in extension modules registered before Py_Initialize:
//   _pyw      the C++ numpy / matplotlib core; its pybind11 source is generated
//             by rosetta (bindings/python-wasm/), never written by hand, and it
//             registers itself (bindings/python-wasm/inittab.cpp, linked in with it)
//   _pywhost  this file: stdout / stderr / figure bridge to the page
//
// JavaScript side (see app.js):
//   const py = new Module.Interpreter();
//   Module.onOutput = (stream, text) => ...;   // 1 = stdout, 2 = stderr
//   Module.onFigure = (svg) => ...;
//   py.run("print(1 + 1)");                    // 0 on success, 1 on error

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <emscripten.h>
#include <emscripten/bind.h>

#include <string>

namespace {

EM_JS(void, js_output, (int stream, const char* text), {
    const s = UTF8ToString(text);
    if (Module.onOutput) Module.onOutput(stream, s);
    else (stream === 2 ? console.error : console.log)(s);
});

EM_JS(void, js_figure, (const char* svg), {
    if (Module.onFigure) Module.onFigure(UTF8ToString(svg));
});

PyObject* host_write(PyObject*, PyObject* args) {
    int stream = 1;
    const char* text = nullptr;
    if (!PyArg_ParseTuple(args, "is", &stream, &text)) return nullptr;
    js_output(stream, text);
    Py_RETURN_NONE;
}

PyObject* host_display_svg(PyObject*, PyObject* args) {
    const char* svg = nullptr;
    if (!PyArg_ParseTuple(args, "s", &svg)) return nullptr;
    js_figure(svg);
    Py_RETURN_NONE;
}

PyMethodDef host_methods[] = {
    {"write", host_write, METH_VARARGS, "write(stream, text): send text to the page (1 stdout, 2 stderr)."},
    {"display_svg", host_display_svg, METH_VARARGS, "display_svg(svg): show an SVG figure in the page."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef host_module = {PyModuleDef_HEAD_INIT, "_pywhost", "pyw web host bridge.", -1, host_methods,
                           nullptr, nullptr, nullptr, nullptr};

PyObject* PyInit__pywhost() { return PyModule_Create(&host_module); }

// Runs once after Py_Initialize: stream redirection and the cell runner.
constexpr const char* kBootstrap = R"PY(
import sys, ast, _pywhost

class _HostStream:
    encoding = "utf-8"
    errors = "replace"
    def __init__(self, fd):
        self.fd = fd
    def write(self, s):
        if s:
            _pywhost.write(self.fd, s)
        return len(s)
    def flush(self):
        pass
    def isatty(self):
        return False
    def writable(self):
        return True

sys.stdout = _HostStream(1)
sys.stderr = _HostStream(2)
if "/lib/pyw" not in sys.path:
    sys.path.insert(0, "/lib/pyw")
if "/home/pyw" not in sys.path:
    sys.path.insert(0, "/home/pyw")

def _pyw_show_figures():
    plt = sys.modules.get("matplotlib.pyplot")
    if plt is not None and plt.get_fignums():
        plt.show()

def _pyw_run(src, ns):
    """Runs a cell like a notebook: a trailing expression's value is displayed."""
    try:
        tree = ast.parse(src, "<cell>", "exec")
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
        exec(compile(tree, "<cell>", "exec"), ns)
        if last is not None:
            value = eval(compile(last, "<cell>", "eval"), ns)
            if value is not None:
                ns["_"] = value
                if hasattr(value, "_repr_svg_"):
                    _pywhost.display_svg(value._repr_svg_())
                else:
                    print(repr(value))
        _pyw_show_figures()
        return 0
    except SystemExit as exc:
        if exc.code not in (None, 0):
            print(f"SystemExit: {exc.code}", file=sys.stderr)
        return 0 if exc.code in (None, 0) else 1
    except BaseException as exc:
        import traceback
        tb = exc.__traceback__
        while tb is not None and tb.tb_frame.f_code.co_filename != "<cell>":
            tb = tb.tb_next
        traceback.print_exception(type(exc), exc, tb)
        try:
            _pyw_show_figures()
        except Exception:
            pass
        return 1
)PY";

bool g_initialized = false;
PyObject* g_main_dict = nullptr; // borrowed from __main__

void initialize() {
    if (g_initialized) return;
    PyImport_AppendInittab("_pywhost", PyInit__pywhost);

    PyConfig config;
    PyConfig_InitIsolatedConfig(&config);
    config.write_bytecode = 0;
    config.site_import = 0;
    config.install_signal_handlers = 0;
    PyStatus status = PyConfig_SetString(&config, &config.home, L"/");
    if (!PyStatus_Exception(status)) status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status)) {
        js_output(2, "pyw: Python initialization failed: ");
        js_output(2, status.err_msg ? status.err_msg : "unknown error");
        js_output(2, "\n");
        return;
    }
    PyObject* main_module = PyImport_AddModule("__main__");
    g_main_dict = PyModule_GetDict(main_module);
    PyObject* r = PyRun_String(kBootstrap, Py_file_input, g_main_dict, g_main_dict);
    if (!r) PyErr_Print();
    Py_XDECREF(r);
    g_initialized = true;
}

} // namespace

/**
 * @brief The embedded CPython interpreter, shared by every instance (one per page).
 */
class Interpreter {
public:
    Interpreter() { initialize(); }

    /// Runs a cell; a trailing expression's value is printed (figures are displayed). 0 on success.
    int run(const std::string& code) {
        if (!g_initialized) return 1;
        PyObject* runner = PyDict_GetItemString(g_main_dict, "_pyw_run"); // borrowed
        PyObject* ns = PyDict_GetItemString(g_main_dict, "_pyw_ns");     // borrowed
        if (!ns) {
            ns = PyDict_New();
            PyDict_SetItemString(ns, "__name__", PyUnicode_FromString("__main__"));
            PyDict_SetItemString(ns, "__builtins__", PyEval_GetBuiltins());
            PyDict_SetItemString(g_main_dict, "_pyw_ns", ns);
            Py_DECREF(ns);
        }
        PyObject* src = PyUnicode_FromStringAndSize(code.data(), static_cast<Py_ssize_t>(code.size()));
        if (!src) {
            PyErr_Print();
            return 1;
        }
        PyObject* rc = PyObject_CallFunctionObjArgs(runner, src, ns, nullptr);
        Py_DECREF(src);
        if (!rc) {
            PyErr_Print();
            return 1;
        }
        const long v = PyLong_AsLong(rc);
        Py_DECREF(rc);
        return static_cast<int>(v);
    }

    /// Forgets every variable defined by previous cells and closes the figures.
    void reset() {
        if (!g_initialized) return;
        PyDict_DelItemString(g_main_dict, "_pyw_ns");
        PyErr_Clear();
        run("import sys\nif 'matplotlib.pyplot' in sys.modules: sys.modules['matplotlib.pyplot'].close('all')");
        PyDict_DelItemString(g_main_dict, "_pyw_ns");
        PyErr_Clear();
    }

    /// Python version string, e.g. "3.14.10 (...)".
    std::string version() const { return Py_GetVersion(); }
};

EMSCRIPTEN_BINDINGS(pyw_host) {
    emscripten::class_<Interpreter>("Interpreter")
        .constructor<>()
        .function("run", &Interpreter::run)
        .function("reset", &Interpreter::reset)
        .function("version", &Interpreter::version);
}

// CPython's emscripten link line exports _main; the page drives the interpreter instead.
int main() { return 0; }
