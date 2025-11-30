cmake_minimum_required(VERSION 3.20)
project(VectorVault CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compiler flags
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native -O3 -Wall -Wextra -Wpedantic")
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -O0 -fsanitize=address,undefined")
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -DNDEBUG")
elseif(MSVC)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W4 /O2")
endif()

# -march=native will automatically enable SIMD (NEON on ARM, AVX2 on x86)

# Include directories
include_directories(${CMAKE_SOURCE_DIR}/src)

# Print build info
message(STATUS "========================================")
message(STATUS "VectorVault Build Configuration")
message(STATUS "========================================")
message(STATUS "CMake version: ${CMAKE_VERSION}")
message(STATUS "C++ compiler: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "C++ standard: C++${CMAKE_CXX_STANDARD}")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "Compiler flags: ${CMAKE_CXX_FLAGS}")
message(STATUS "========================================")

# Find nlohmann-json
find_package(nlohmann_json 3.10.0 QUIET)
if(nlohmann_json_FOUND)
    message(STATUS "Found nlohmann_json")
else()
    message(STATUS "nlohmann_json not found - server will not be built")
endif()

# Core library (header-only for now)
add_library(vector_vault INTERFACE)
target_include_directories(vector_vault INTERFACE ${CMAKE_SOURCE_DIR}/src)

# HNSW implementation (has .cpp file)
add_library(vector_vault_impl STATIC
    src/core/hnsw_index.cpp
)
target_link_libraries(vector_vault_impl PUBLIC vector_vault)

# Server library and executable
if(nlohmann_json_FOUND)
    add_library(vector_vault_server STATIC
        src/server/protocol.cpp
        src/server/server.cpp
    )
    target_link_libraries(vector_vault_server PUBLIC vector_vault_impl nlohmann_json::nlohmann_json)
    
    add_executable(server src/server_main.cpp)
    target_link_libraries(server vector_vault_server pthread)
endif()

# Demo executable
add_executable(demo src/demo.cpp)
target_link_libraries(demo vector_vault_impl pthread)

# Enable testing
enable_testing()

# Find GTest
find_package(GTest QUIET)
if(GTest_FOUND)
    message(STATUS "GTest found - building tests")
    add_subdirectory(tests)
else()
    message(WARNING "GTest not found - skipping tests. Install with: sudo apt-get install libgtest-dev")
endif()

# Find Google Benchmark (optional)
find_package(benchmark QUIET)
if(benchmark_FOUND)
    message(STATUS "Google Benchmark found - building benchmarks")
else()
    message(STATUS "Google Benchmark not found - skipping benchmarks")
endif()
