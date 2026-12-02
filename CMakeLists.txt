cmake_minimum_required(VERSION 3.10)

project(VLADImageSearch)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED)

# Core library: dataset, features, vocabulary, encoders, retrieval, verification
add_library(vlad_core
  src/HolidaysDataset.cpp
  src/FeatureExtractor.cpp
  src/Codebook.cpp
  src/Encoders.cpp
  src/Retrieval.cpp
  src/GeometricVerifier.cpp
)
target_include_directories(vlad_core PUBLIC ${CMAKE_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
target_link_libraries(vlad_core PUBLIC ${OpenCV_LIBS})

# Main program: extract / vocab / evaluate / search
add_executable(vlad_search apps/vlad_search.cpp)
target_link_libraries(vlad_search PRIVATE vlad_core)

# First SIFT test on the sample image
add_executable(sift_demo src/main.cpp)
target_include_directories(sift_demo PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(sift_demo PRIVATE ${OpenCV_LIBS})

# Geometric verification tests
add_executable(verify_pair apps/verify_pair.cpp)
target_link_libraries(verify_pair PRIVATE vlad_core)

add_executable(eval_verifier apps/eval_verifier.cpp)
target_link_libraries(eval_verifier PRIVATE vlad_core)
