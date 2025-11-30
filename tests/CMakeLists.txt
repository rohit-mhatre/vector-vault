# Find GTest
find_package(GTest REQUIRED)
include_directories(${GTEST_INCLUDE_DIRS})

# Test executables
add_executable(test_distance test_distance.cpp)
target_link_libraries(test_distance vector_vault GTest::GTest GTest::Main pthread)

add_executable(test_hnsw test_hnsw.cpp)
target_link_libraries(test_hnsw vector_vault_impl GTest::GTest GTest::Main pthread)

add_executable(test_hnsw_search test_hnsw_search.cpp)
target_link_libraries(test_hnsw_search vector_vault_impl GTest::GTest GTest::Main pthread)

add_executable(test_concurrency test_concurrency.cpp)
target_link_libraries(test_concurrency vector_vault_impl GTest::GTest GTest::Main pthread)

# Register tests with CTest
add_test(NAME DistanceTests COMMAND test_distance)
add_test(NAME HNSWTests COMMAND test_hnsw)
add_test(NAME HNSWSearchTests COMMAND test_hnsw_search)
add_test(NAME ConcurrencyTests COMMAND test_concurrency)

# If Google Benchmark is found, add benchmarks
if(benchmark_FOUND)
    add_executable(benchmark_distance benchmark_distance.cpp)
    target_link_libraries(benchmark_distance vector_vault benchmark::benchmark pthread)
endif()
