# -------------------------------------------------------------------
# Bootstrap only: fetches rosetta into extern/ and builds the
# rosetta_gen tool (-> extern/rosetta/bin/rosetta_gen). The bindings
# and the wasm interpreter are NOT built here — see README.md.
#
#   cmake -B build && cmake --build build --parallel
# -------------------------------------------------------------------
cmake_minimum_required(VERSION 3.28)
project(pyw-rosetta VERSION 0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS on)

include(FetchContent)

# An existing checkout (or a symlink to a local working copy) is left untouched.
if(NOT EXISTS ${CMAKE_SOURCE_DIR}/extern/rosetta/include/rosetta/generate.h)
    message(STATUS "Fetching Rosetta library...")
    FetchContent_Declare(
        rosetta
        GIT_REPOSITORY https://github.com/rosetta-bindings/rosetta.git
        GIT_TAG        main
        GIT_SHALLOW    TRUE
        SOURCE_DIR ${CMAKE_SOURCE_DIR}/extern/rosetta
        BINARY_DIR ${CMAKE_BINARY_DIR}/extern/rosetta-build
    )
    FetchContent_Populate(rosetta)
endif()

message(STATUS "Building rosetta_gen tool...")
add_subdirectory(
    ${CMAKE_SOURCE_DIR}/extern/rosetta/tools/rosetta_gen
    ${CMAKE_BINARY_DIR}/extern/rosetta_gen-build
)
