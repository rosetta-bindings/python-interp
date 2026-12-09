# pyw — CPython + the C++ numpy / matplotlib core, linked into one WebAssembly module.
#
#   emcmake cmake -S web -B build-wasm [-DCPYTHON_DIR=/path/to/cpython]
#   cmake --build build-wasm
#
# Everything CPython-related — fetching and cross-building CPython, reading its link
# flags from its Makefile, staging the standard library, pybind11 — comes from the
# rosetta "python-wasm" target (bindings/python-wasm/, `extern/rosetta/bin/rosetta_gen
# --build manifest.json`). It also builds the _pyw binding (auto_pybind.cpp plus the
# manifest's user_sources, src/*.cpp) and registers it as a built-in module. This file
# only adds what is pyw's own: the host, the Python side of numpy / matplotlib, the page.
cmake_minimum_required(VERSION 3.20)
project(pyw_web C CXX)

if(NOT EMSCRIPTEN)
    message(FATAL_ERROR "Configure with emcmake: emcmake cmake -S web -B build-wasm")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

get_filename_component(PYW_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

# pyw keeps its CPython checkout (and its wasm build) in third_party/, not in the build tree.
set(CPYTHON_DIR "${PYW_ROOT}/third_party/cpython" CACHE PATH "CPython checkout (fetched here when missing)")

set(PYW_BINDING "${PYW_ROOT}/bindings/python-wasm")
if(NOT EXISTS "${PYW_BINDING}/CMakeLists.txt")
    message(FATAL_ERROR "${PYW_BINDING} is missing: run extern/rosetta/bin/rosetta_gen --build manifest.json")
endif()
add_subdirectory("${PYW_BINDING}" python-wasm) # target _pyw, function rosetta_python_wasm()

file(GLOB_RECURSE PYW_PY_FILES CONFIGURE_DEPENDS "${PYW_ROOT}/python/*.py")

add_executable(pyw host.cpp)
target_link_libraries(pyw PRIVATE _pyw)
target_link_options(pyw PRIVATE -lembind)
rosetta_python_wasm(pyw
    EXPORT_NAME createPyw
    RUNTIME_METHODS FS HEAP8
    PRELOAD "${PYW_ROOT}/python@/lib/pyw")
set_target_properties(pyw PROPERTIES LINK_DEPENDS "${PYW_PY_FILES}")

# The page next to the module.
foreach(f index.html app.js worker.js examples.js highlight.js workspace.js style.css)
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/${f}" "${CMAKE_CURRENT_BINARY_DIR}/${f}" COPYONLY)
endforeach()
configure_file("${PYW_ROOT}/docs/Logodefverttypo1.webp" "${CMAKE_CURRENT_BINARY_DIR}/lookup-logo.webp" COPYONLY)
