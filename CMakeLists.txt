cmake_minimum_required(VERSION 3.24)

project(sparseQ VERSION 0.1.0 LANGUAGES CXX)

option(SPARSEQ_ENABLE_CUDA "Build the Jetson CUDA backends" ON)
option(SPARSEQ_BUILD_TESTS "Build correctness and integration tests" ON)
option(SPARSEQ_BUILD_BENCHMARKS "Build microbenchmarks" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

string(TOUPPER "${CMAKE_BUILD_TYPE}" SPARSEQ_BUILD_TYPE_UPPER)
set(SPARSEQ_CXX_CONFIG_FLAGS_VARIABLE
    "CMAKE_CXX_FLAGS_${SPARSEQ_BUILD_TYPE_UPPER}")
file(GLOB_RECURSE SPARSEQ_CORE_FINGERPRINT_FILES CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/include/sparseq/*.hpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/src/core/*.cpp")
list(APPEND SPARSEQ_CORE_FINGERPRINT_FILES
     "${CMAKE_CURRENT_SOURCE_DIR}/apps/sparseq_run.cpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/micro/cpu_gate_bench.cpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/scripts/calibrate_auto.py"
     "${CMAKE_CURRENT_SOURCE_DIR}/scripts/summarize_results.py"
     "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt")
list(SORT SPARSEQ_CORE_FINGERPRINT_FILES)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             ${SPARSEQ_CORE_FINGERPRINT_FILES})
set(SPARSEQ_CORE_SOURCE_DIGESTS "")
foreach(SPARSEQ_SOURCE_FILE IN LISTS SPARSEQ_CORE_FINGERPRINT_FILES)
  file(SHA256 "${SPARSEQ_SOURCE_FILE}" SPARSEQ_SOURCE_SHA256)
  file(RELATIVE_PATH SPARSEQ_SOURCE_RELATIVE
       "${CMAKE_CURRENT_SOURCE_DIR}" "${SPARSEQ_SOURCE_FILE}")
  string(APPEND SPARSEQ_CORE_SOURCE_DIGESTS
         "${SPARSEQ_SOURCE_RELATIVE}=${SPARSEQ_SOURCE_SHA256}|")
endforeach()
set(SPARSEQ_CXX_BUILD_INPUT
    "compiler=${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}|"
    "compiler_path=${CMAKE_CXX_COMPILER}|generator=${CMAKE_GENERATOR}|"
    "system=${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}|"
    "build_type=${CMAKE_BUILD_TYPE}|cxx_flags=${CMAKE_CXX_FLAGS}|"
    "config_flags=${${SPARSEQ_CXX_CONFIG_FLAGS_VARIABLE}}|"
    "standard=20|target_flags=-Wall,-Wextra,-Wpedantic,-Wconversion,-Wshadow,-Werror|"
    "sources=${SPARSEQ_CORE_SOURCE_DIGESTS}")
string(SHA256 SPARSEQ_CORE_BUILD_FINGERPRINT
       "${SPARSEQ_CXX_BUILD_INPUT}")

find_package(PkgConfig REQUIRED)
pkg_check_modules(JSONC REQUIRED IMPORTED_TARGET json-c)
find_package(Threads REQUIRED)

execute_process(
  COMMAND git rev-parse --short=12 HEAD
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  OUTPUT_VARIABLE SPARSEQ_GIT_SHA
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET
)
if(NOT SPARSEQ_GIT_SHA)
  set(SPARSEQ_GIT_SHA "unknown")
endif()

add_library(sparseq_core
  src/core/types.cpp
  src/core/circuit_io.cpp
  src/core/workloads.cpp
  src/core/dense_backend.cpp
  src/core/block_sparse_backend.cpp
  src/core/auto_backend.cpp
  src/core/strategy_estimator.cpp
)
add_library(sparseq::core ALIAS sparseq_core)
target_include_directories(sparseq_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(sparseq_core PUBLIC Threads::Threads PRIVATE PkgConfig::JSONC)
target_compile_options(sparseq_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow;-Werror>
)
target_compile_definitions(sparseq_core PUBLIC
  SPARSEQ_VERSION="${PROJECT_VERSION}"
  SPARSEQ_GIT_SHA="${SPARSEQ_GIT_SHA}"
  SPARSEQ_CORE_BUILD_FINGERPRINT="${SPARSEQ_CORE_BUILD_FINGERPRINT}"
)

set(SPARSEQ_HAS_CUDA OFF)
if(SPARSEQ_ENABLE_CUDA)
  # Set this before CUDA language detection. After enable_language(), CMake has
  # already populated a toolkit default (sm_75 on CUDA 13/SBSA), which is not
  # the native Jetson Thor architecture.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING
        "CUDA architectures (native by default)" FORCE)
  endif()
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
    add_library(sparseq_cuda
      src/cuda/cuda_backend.cu
      src/cuda/cuda_sorted_sparse_inverse.cu
      src/cuda/cuda_auto_backend.cpp
    )
    add_library(sparseq::cuda ALIAS sparseq_cuda)
    target_include_directories(sparseq_cuda PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:include>
    )
    target_link_libraries(sparseq_cuda PUBLIC sparseq_core CUDA::cudart)
    target_compile_options(sparseq_cuda PRIVATE
      # nvcc 13 emits GCC line markers which trigger host -Wpedantic. Keep all
      # actionable host warnings fatal while retaining pedantic on pure C++.
      $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;--expt-relaxed-constexpr;-Xcompiler=-Wall,-Wextra,-Werror>
      $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow;-Werror>
    )
    string(REPLACE ";" "," SPARSEQ_CUDA_ARCHITECTURES_STRING
           "${CMAKE_CUDA_ARCHITECTURES}")
    set(SPARSEQ_CUDA_CONFIG_FLAGS_VARIABLE
        "CMAKE_CUDA_FLAGS_${SPARSEQ_BUILD_TYPE_UPPER}")
    file(GLOB SPARSEQ_CUDA_FINGERPRINT_FILES CONFIGURE_DEPENDS
         "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/*")
    list(APPEND SPARSEQ_CUDA_FINGERPRINT_FILES
         "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/micro/cuda_gate_bench.cpp"
         "${CMAKE_CURRENT_SOURCE_DIR}/scripts/calibrate_auto.py"
         "${CMAKE_CURRENT_SOURCE_DIR}/scripts/summarize_results.py"
         "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt")
    list(SORT SPARSEQ_CUDA_FINGERPRINT_FILES)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                 ${SPARSEQ_CUDA_FINGERPRINT_FILES})
    set(SPARSEQ_CUDA_SOURCE_DIGESTS "")
    foreach(SPARSEQ_SOURCE_FILE IN LISTS SPARSEQ_CUDA_FINGERPRINT_FILES)
      file(SHA256 "${SPARSEQ_SOURCE_FILE}" SPARSEQ_SOURCE_SHA256)
      file(RELATIVE_PATH SPARSEQ_SOURCE_RELATIVE
           "${CMAKE_CURRENT_SOURCE_DIR}" "${SPARSEQ_SOURCE_FILE}")
      string(APPEND SPARSEQ_CUDA_SOURCE_DIGESTS
             "${SPARSEQ_SOURCE_RELATIVE}=${SPARSEQ_SOURCE_SHA256}|")
    endforeach()
    set(SPARSEQ_CUDA_BUILD_INPUT
        "${SPARSEQ_CXX_BUILD_INPUT}|cuda_compiler=${CMAKE_CUDA_COMPILER_ID}-"
        "${CMAKE_CUDA_COMPILER_VERSION}|cuda_path=${CMAKE_CUDA_COMPILER}|"
        "cuda_flags=${CMAKE_CUDA_FLAGS}|"
        "cuda_config_flags=${${SPARSEQ_CUDA_CONFIG_FLAGS_VARIABLE}}|"
        "cuda_arch=${SPARSEQ_CUDA_ARCHITECTURES_STRING}|"
        "cuda_target_flags=-lineinfo,--expt-relaxed-constexpr,-Xcompiler=-Wall,-Wextra,-Werror|"
        "sources=${SPARSEQ_CUDA_SOURCE_DIGESTS}")
    string(SHA256 SPARSEQ_CUDA_BUILD_FINGERPRINT
           "${SPARSEQ_CUDA_BUILD_INPUT}")
    target_compile_definitions(sparseq_cuda PUBLIC
      SPARSEQ_HAS_CUDA=1
      SPARSEQ_CUDA_ARCHITECTURES="${SPARSEQ_CUDA_ARCHITECTURES_STRING}"
      SPARSEQ_CUDA_BUILD_FINGERPRINT="${SPARSEQ_CUDA_BUILD_FINGERPRINT}"
    )
    set(SPARSEQ_HAS_CUDA ON)
  else()
    message(WARNING "CUDA compiler not found; building CPU-only sparseQ")
  endif()
endif()

add_executable(sparseq-run apps/sparseq_run.cpp)
target_link_libraries(sparseq-run PRIVATE sparseq_core PkgConfig::JSONC)
if(SPARSEQ_HAS_CUDA)
  target_link_libraries(sparseq-run PRIVATE sparseq_cuda)
endif()
target_compile_options(sparseq-run PRIVATE
  -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
)

if(SPARSEQ_BUILD_TESTS)
  enable_testing()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)

  function(sparseq_add_test target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE sparseq_core)
    target_compile_options(${target} PRIVATE
      -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
    )
    add_test(NAME ${target} COMMAND ${target})
  endfunction()

  sparseq_add_test(test_dense_backend tests/unit/test_dense_backend.cpp)
  sparseq_add_test(test_auto_backend tests/unit/test_auto_backend.cpp)
  sparseq_add_test(test_strategy_estimator
                   tests/unit/test_strategy_estimator.cpp)
  sparseq_add_test(test_block_sparse tests/differential/test_block_sparse.cpp)
  sparseq_add_test(test_randomized_differential
                   tests/differential/test_randomized_differential.cpp)
  sparseq_add_test(test_circuit_io tests/unit/test_circuit_io.cpp)
  add_test(
    NAME test_results_scripts
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_results_scripts.py
  )
  set_tests_properties(test_results_scripts PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_gate_algebra_summary
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_gate_algebra_summary.py
  )
  set_tests_properties(test_gate_algebra_summary PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_evidence_contract
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_evidence_contract.py
  )
  set_tests_properties(test_evidence_contract PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_jetson_telemetry
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_jetson_telemetry.py
  )
  set_tests_properties(test_jetson_telemetry PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_zero_estimator_sequence_summary
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_zero_estimator_sequence_summary.py
  )
  set_tests_properties(test_zero_estimator_sequence_summary PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  if(SPARSEQ_BUILD_BENCHMARKS)
    add_test(
      NAME test_cli_evidence
      COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
              ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_cli_evidence.py
              $<TARGET_FILE:sparseq-run> $<TARGET_FILE:cpu_gate_bench>
              ${CMAKE_CURRENT_SOURCE_DIR}
    )
  endif()
  add_test(NAME test_secret_scan
           COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/audit/scan_secrets.sh)

  if(SPARSEQ_HAS_CUDA)
    add_executable(test_cuda_backend tests/integration/test_cuda_backend.cpp)
    target_link_libraries(test_cuda_backend PRIVATE sparseq_cuda sparseq_core)
    target_compile_options(test_cuda_backend PRIVATE
      -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
    )
    add_test(NAME test_cuda_backend COMMAND test_cuda_backend)

    add_executable(test_cuda_auto_backend
      tests/integration/test_cuda_auto_backend.cpp)
    target_link_libraries(test_cuda_auto_backend PRIVATE sparseq_cuda sparseq_core)
    target_compile_options(test_cuda_auto_backend PRIVATE
      -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
    )
    add_test(NAME test_cuda_auto_backend COMMAND test_cuda_auto_backend)

    add_executable(test_cuda_sorted_sparse_inverse
      tests/integration/test_cuda_sorted_sparse_inverse.cpp)
    target_link_libraries(test_cuda_sorted_sparse_inverse
      PRIVATE sparseq_cuda sparseq_core CUDA::cudart)
    target_compile_options(test_cuda_sorted_sparse_inverse PRIVATE
      -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
    )
    add_test(NAME test_cuda_sorted_sparse_inverse
             COMMAND test_cuda_sorted_sparse_inverse)
  endif()
endif()

if(SPARSEQ_BUILD_BENCHMARKS)
  add_executable(cpu_gate_bench benchmarks/micro/cpu_gate_bench.cpp)
  target_link_libraries(cpu_gate_bench PRIVATE sparseq_core)
  target_compile_options(cpu_gate_bench PRIVATE
    -O3 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
  )

  if(SPARSEQ_HAS_CUDA)
    add_executable(cuda_gate_bench benchmarks/micro/cuda_gate_bench.cpp)
    target_link_libraries(cuda_gate_bench PRIVATE sparseq_cuda sparseq_core CUDA::cudart)
    target_compile_options(cuda_gate_bench PRIVATE
      -O3 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
    )
    if(SPARSEQ_BUILD_TESTS)
      add_test(
        NAME test_cuda_gate_bench_fixed_prestate
        COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_cuda_gate_bench.py
                $<TARGET_FILE:cuda_gate_bench>
      )
    endif()
  endif()
endif()

install(TARGETS sparseq_core sparseq-run)
install(DIRECTORY include/ DESTINATION include)
