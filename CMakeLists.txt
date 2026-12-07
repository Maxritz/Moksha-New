cmake_minimum_required(VERSION 3.20)
project(moksha LANGUAGES CXX VERSION 0.1.0)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(Threads REQUIRED)

# Both PAL translation units are guarded by their platform macro, so compiling
# the full source list is safe on Linux and Windows alike.
file(GLOB_RECURSE MOKSHA_SRC CONFIGURE_DEPENDS src/*.cpp)

add_library(moksha STATIC ${MOKSHA_SRC})
target_include_directories(moksha PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(moksha PUBLIC Threads::Threads)

# Internal headers are shared with the in-tree tools and tests only; external
# consumers of the library see include/ (the C ABI) alone.
add_library(moksha_internal INTERFACE)
target_include_directories(moksha_internal INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(moksha PRIVATE moksha_internal)

if(MSVC)
  target_compile_options(moksha PRIVATE /W4 /permissive- /utf-8)
  # x86_avx2.cpp is written with 256-bit intrinsics but no per-function ISA
  # attribute (MSVC has none), so the unit itself needs the ISA enabled.
  set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/x86_avx2.cpp
                              PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  target_compile_options(moksha PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

# MinGW/clang Windows links libc++/libunwind/winpthread dynamically by default,
# which would need those DLLs beside every executable. Link them inside instead.
if(MINGW)
  add_link_options(-static)
endif()

add_executable(moksha_cli tools/moksha_cli.cpp)
target_link_libraries(moksha_cli PRIVATE moksha moksha_internal)

add_executable(moksha_bench tools/moksha_bench.cpp)
target_link_libraries(moksha_bench PRIVATE moksha moksha_internal)

enable_testing()
foreach(t test_gguf test_tokenizer test_dequant test_gateA test_gateB test_loop test_evict test_kvcompress
          test_batch test_kquant)
  add_executable(${t} tests/${t}.cpp)
  target_include_directories(${t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_link_libraries(${t} PRIVATE moksha moksha_internal)
  add_test(NAME ${t} COMMAND ${t})
endforeach()
