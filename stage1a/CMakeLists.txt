cmake_minimum_required(VERSION 3.16)
project(leo_infer CXX)

set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)

add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../llama.cpp llama.cpp)

add_executable(leo_infer leo_infer.cpp)
target_link_libraries(leo_infer PRIVATE llama)
target_compile_features(leo_infer PRIVATE cxx_std_17)
