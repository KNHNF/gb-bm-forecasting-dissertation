cmake_minimum_required(VERSION 3.20)

project(cpp_bmrs_benchmark LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(bmrs_benchmark_contract_tests tests/aggregation_contract_tests.cpp)

enable_testing()
add_test(NAME bmrs_benchmark_contract_tests COMMAND bmrs_benchmark_contract_tests)
