cmake_minimum_required(VERSION 3.25 FATAL_ERROR)

project(octrees VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_COLOR_MAKEFILE ON)
set(VERBOSE_BUILD ON)
set(CMAKE_CXX_STANDARD 20)
set(DEFAULT_BUILD_TYPE "Release")

set(CMAKE_CUDA_ARCHITECTURES 80 86 90)

set(PCA_SFC_KIND "hilbert" CACHE STRING
    "Space filling curve kind used by cornerstone: hilbert or morton")
set_property(CACHE PCA_SFC_KIND PROPERTY STRINGS hilbert morton)
string(TOLOWER "${PCA_SFC_KIND}" _pca_sfc_kind_lower)
if(_pca_sfc_kind_lower STREQUAL "morton")
    add_compile_definitions(CSTONE_USE_MORTON)
    message(STATUS "PCA SFC kind: Morton (Z-order)")
elseif(_pca_sfc_kind_lower STREQUAL "hilbert")
    message(STATUS "PCA SFC kind: Hilbert (default)")
else()
    message(FATAL_ERROR
        "PCA_SFC_KIND must be 'hilbert' or 'morton', got: ${PCA_SFC_KIND}")
endif()

find_package(HDF5 REQUIRED COMPONENTS C CXX)

add_subdirectory(src)
add_subdirectory(test)
