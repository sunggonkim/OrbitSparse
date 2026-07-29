cmake_minimum_required(VERSION 3.24)

project(sparseQ VERSION 0.1.0 LANGUAGES CXX)

option(SPARSEQ_ENABLE_CUDA "Build the Jetson CUDA backends" ON)
option(SPARSEQ_ENABLE_CUQUANTUM
       "Build the optional NVIDIA cuStateVec dense backend" OFF)
option(SPARSEQ_BUILD_TESTS "Build correctness and integration tests" ON)
option(SPARSEQ_BUILD_BENCHMARKS "Build microbenchmarks" ON)
set(CUSTATEVEC_ROOT "" CACHE PATH
    "Root of a cuQuantum installation containing include/custatevec.h")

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
     "${CMAKE_CURRENT_SOURCE_DIR}/apps/orbitscale_run.cpp"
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
if(SPARSEQ_BUILD_BENCHMARKS)
  find_package(MPI COMPONENTS CXX QUIET)
endif()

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
  src/core/accuracy.cpp
  src/core/approximation_policy.cpp
  src/core/block_geometry_planner.cpp
  src/core/budgeted_block_sparse_backend.cpp
  src/core/certified_ownership.cpp
  src/core/circuit_io.cpp
  src/core/exact_orbit_executor.cpp
  src/core/gate_epoch.cpp
  src/core/gate_scheduler.cpp
  src/core/layout_planner.cpp
  src/core/orbit_evidence.cpp
  src/core/orbit_policy.cpp
  src/core/orbitscale_adaptive_backend.cpp
  src/core/workloads.cpp
  src/core/dense_backend.cpp
  src/core/block_sparse_backend.cpp
  src/core/auto_backend.cpp
  src/core/strategy_estimator.cpp
  src/core/virtual_rank_backend.cpp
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
set(SPARSEQ_HAS_CUQUANTUM OFF)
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
      src/cuda/cuda_budgeted_block_sparse_backend.cu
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

    if(SPARSEQ_ENABLE_CUQUANTUM)
      set(CUSTATEVEC_RESOLVED_ROOT "${CUSTATEVEC_ROOT}")
      if(NOT CUSTATEVEC_RESOLVED_ROOT AND DEFINED ENV{CUSTATEVEC_ROOT})
        set(CUSTATEVEC_RESOLVED_ROOT "$ENV{CUSTATEVEC_ROOT}")
      endif()
      if(NOT CUSTATEVEC_RESOLVED_ROOT AND DEFINED ENV{CUQUANTUM_ROOT})
        set(CUSTATEVEC_RESOLVED_ROOT "$ENV{CUQUANTUM_ROOT}")
      endif()
      if(NOT CUSTATEVEC_RESOLVED_ROOT)
        message(FATAL_ERROR
          "SPARSEQ_ENABLE_CUQUANTUM=ON requires CUSTATEVEC_ROOT "
          "(or the CUSTATEVEC_ROOT/CUQUANTUM_ROOT environment variable)")
      endif()

      find_path(CUSTATEVEC_INCLUDE_DIR
        NAMES custatevec.h
        HINTS "${CUSTATEVEC_RESOLVED_ROOT}"
        PATH_SUFFIXES include
        NO_CACHE
        NO_DEFAULT_PATH
      )
      find_library(CUSTATEVEC_LIBRARY
        NAMES custatevec
        HINTS "${CUSTATEVEC_RESOLVED_ROOT}"
        PATH_SUFFIXES lib lib64
        NO_CACHE
        NO_DEFAULT_PATH
      )
      if(NOT CUSTATEVEC_INCLUDE_DIR OR NOT CUSTATEVEC_LIBRARY)
        message(FATAL_ERROR
          "Could not find custatevec.h and libcustatevec under "
          "CUSTATEVEC_ROOT='${CUSTATEVEC_RESOLVED_ROOT}'")
      endif()

      if(NOT TARGET cuQuantum::cuStateVec)
        add_library(cuQuantum::cuStateVec SHARED IMPORTED GLOBAL)
        set_target_properties(cuQuantum::cuStateVec PROPERTIES
          IMPORTED_LOCATION "${CUSTATEVEC_LIBRARY}"
          INTERFACE_INCLUDE_DIRECTORIES "${CUSTATEVEC_INCLUDE_DIR}"
        )
      endif()

      add_library(sparseq_custatevec
        src/backends/custatevec_backend.cpp
        src/backends/cuda_custatevec_auto_backend.cpp
        src/backends/cuda_custatevec_portfolio_backend.cpp
      )
      add_library(sparseq::custatevec ALIAS sparseq_custatevec)
      target_include_directories(sparseq_custatevec PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
      )
      target_link_libraries(sparseq_custatevec PUBLIC
        sparseq_core
        sparseq_cuda
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
        cuQuantum::cuStateVec
      )
      target_compile_options(sparseq_custatevec PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
      )
      file(SHA256 "${CUSTATEVEC_INCLUDE_DIR}/custatevec.h"
           SPARSEQ_CUSTATEVEC_HEADER_SHA256)
      file(SHA256 "${CUSTATEVEC_LIBRARY}"
           SPARSEQ_CUSTATEVEC_LIBRARY_SHA256)
      file(SHA256
           "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/custatevec_backend.cpp"
           SPARSEQ_CUSTATEVEC_BACKEND_SHA256)
      file(SHA256
           "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/cuda_custatevec_auto_backend.cpp"
           SPARSEQ_CUSTATEVEC_AUTO_BACKEND_SHA256)
      file(SHA256
           "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/cuda_custatevec_portfolio_backend.cpp"
           SPARSEQ_CUSTATEVEC_PORTFOLIO_BACKEND_SHA256)
      set(SPARSEQ_CUQUANTUM_BUILD_INPUT
        "compiler=${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}|"
        "header=${SPARSEQ_CUSTATEVEC_HEADER_SHA256}|"
        "library=${SPARSEQ_CUSTATEVEC_LIBRARY_SHA256}|"
        "backend=${SPARSEQ_CUSTATEVEC_BACKEND_SHA256}|"
        "auto_backend=${SPARSEQ_CUSTATEVEC_AUTO_BACKEND_SHA256}|"
        "portfolio_backend=${SPARSEQ_CUSTATEVEC_PORTFOLIO_BACKEND_SHA256}|"
        "flags=-Wall,-Wextra,-Wpedantic,-Wconversion,-Wshadow,-Werror")
      string(SHA256 SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT
             "${SPARSEQ_CUQUANTUM_BUILD_INPUT}")
      target_compile_definitions(sparseq_custatevec PUBLIC
        SPARSEQ_HAS_CUQUANTUM=1
        SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT="${SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT}"
      )
      get_filename_component(CUSTATEVEC_LIBRARY_DIR
        "${CUSTATEVEC_LIBRARY}" DIRECTORY)
      set_target_properties(sparseq_custatevec PROPERTIES
        BUILD_RPATH "${CUSTATEVEC_LIBRARY_DIR}"
      )
      set(SPARSEQ_HAS_CUQUANTUM ON)
      message(STATUS
        "cuStateVec backend enabled: ${CUSTATEVEC_LIBRARY}")
    endif()
  else()
    message(WARNING "CUDA compiler not found; building CPU-only sparseQ")
  endif()
endif()
if(SPARSEQ_ENABLE_CUQUANTUM AND NOT SPARSEQ_HAS_CUDA)
  message(FATAL_ERROR
    "SPARSEQ_ENABLE_CUQUANTUM=ON requires a working CUDA compiler/toolkit")
endif()

add_executable(sparseq-run apps/sparseq_run.cpp)
target_link_libraries(sparseq-run PRIVATE sparseq_core PkgConfig::JSONC)
if(SPARSEQ_HAS_CUDA)
  target_link_libraries(sparseq-run PRIVATE sparseq_cuda)
endif()
if(SPARSEQ_HAS_CUQUANTUM)
  target_link_libraries(sparseq-run PRIVATE sparseq_custatevec)
endif()
target_compile_options(sparseq-run PRIVATE
  -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
)

add_executable(orbitscale-run apps/orbitscale_run.cpp)
target_link_libraries(orbitscale-run PRIVATE sparseq_core)
target_compile_options(orbitscale-run PRIVATE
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
  sparseq_add_test(test_accuracy_contract
                   tests/unit/test_accuracy_contract.cpp)
  sparseq_add_test(test_approximation_policy
                   tests/unit/test_approximation_policy.cpp)
  sparseq_add_test(test_block_geometry_planner
                   tests/unit/test_block_geometry_planner.cpp)
  sparseq_add_test(test_budgeted_block_sparse_backend
                   tests/differential/test_budgeted_block_sparse_backend.cpp)
  sparseq_add_test(test_gate_scheduler
                   tests/unit/test_gate_scheduler.cpp)
  sparseq_add_test(test_gate_epoch tests/unit/test_gate_epoch.cpp)
  sparseq_add_test(test_certified_ownership
                   tests/unit/test_certified_ownership.cpp)
  sparseq_add_test(test_exact_orbit_executor
                   tests/unit/test_exact_orbit_executor.cpp)
  sparseq_add_test(test_layout_planner tests/unit/test_layout_planner.cpp)
  sparseq_add_test(test_orbit_policy tests/unit/test_orbit_policy.cpp)
  sparseq_add_test(test_orbit_evidence tests/unit/test_orbit_evidence.cpp)
  sparseq_add_test(test_orbitscale_adaptive_backend
                   tests/integration/test_orbitscale_adaptive_backend.cpp)
  sparseq_add_test(test_auto_backend tests/unit/test_auto_backend.cpp)
  sparseq_add_test(test_strategy_estimator
                   tests/unit/test_strategy_estimator.cpp)
  sparseq_add_test(test_block_sparse tests/differential/test_block_sparse.cpp)
  sparseq_add_test(test_randomized_differential
                   tests/differential/test_randomized_differential.cpp)
  sparseq_add_test(test_gate_semantic_exactness
                   tests/differential/test_gate_semantic_exactness.cpp)
  sparseq_add_test(test_virtual_rank_backend
                   tests/differential/test_virtual_rank_backend.cpp)
  sparseq_add_test(test_circuit_io tests/unit/test_circuit_io.cpp)
  add_test(
    NAME test_orbitscale_cli
    COMMAND ${CMAKE_COMMAND} -E env
            ORBITSCALE_RUN_BINARY=$<TARGET_FILE:orbitscale-run>
            PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/integration/test_orbitscale_cli.py
  )
  set_tests_properties(test_orbitscale_cli PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_qasm2_converter
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_qasm2_converter.py
  )
  set_tests_properties(test_qasm2_converter PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_orbitscale_circuit_coverage
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_orbitscale_circuit_coverage.py
  )
  set_tests_properties(test_orbitscale_circuit_coverage PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_orbitscale_campaign
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_orbitscale_campaign.py
  )
  set_tests_properties(test_orbitscale_campaign PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_orbitscale_robustness
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_orbitscale_robustness.py
  )
  set_tests_properties(test_orbitscale_robustness PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_orbitscale_coefficient_boundary
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_orbitscale_coefficient_boundary.py
  )
  set_tests_properties(test_orbitscale_coefficient_boundary PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_orbitscale_mpi_transport_scripts
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_orbitscale_mpi_transport.py
  )
  set_tests_properties(test_orbitscale_mpi_transport_scripts PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_orbitscale_statistics
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_orbitscale_statistics.py
  )
  set_tests_properties(test_orbitscale_statistics PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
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
    NAME test_auto_portfolio_builder
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_auto_portfolio_builder.py
  )
  set_tests_properties(test_auto_portfolio_builder PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_block_geometry_study
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_block_geometry_study.py
  )
  set_tests_properties(test_block_geometry_study PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_fidelity_frontier
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_fidelity_frontier.py
  )
  set_tests_properties(test_fidelity_frontier PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_natural_fidelity_frontier
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_natural_fidelity_frontier.py
  )
  set_tests_properties(test_natural_fidelity_frontier PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_fidelity_frontier_summary_v3
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_fidelity_frontier_summary_v3.py
  )
  set_tests_properties(test_fidelity_frontier_summary_v3 PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_fidelity_frontier_tex_v3
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_fidelity_frontier_tex_v3.py
  )
  set_tests_properties(test_fidelity_frontier_tex_v3 PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_support_only_ab
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_support_only_ab.py
  )
  set_tests_properties(test_support_only_ab PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_scheme_isolation
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_scheme_isolation.py
  )
  set_tests_properties(test_scheme_isolation PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_c5_reordering_ablation
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_c5_reordering_ablation.py
  )
  set_tests_properties(test_c5_reordering_ablation PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_profile_cuda_gate
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_profile_cuda_gate.py
  )
  set_tests_properties(test_profile_cuda_gate PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_cuda_profile_pair_summary
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_cuda_profile_pair_summary.py
  )
  set_tests_properties(test_cuda_profile_pair_summary PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_intro_teaser_generator
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_intro_teaser_generator.py
  )
  set_tests_properties(test_intro_teaser_generator PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_c8_exact_tex_generator
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_c8_exact_tex_generator.py
  )
  set_tests_properties(test_c8_exact_tex_generator PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_sorted_inverse_ab
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_sorted_inverse_ab.py
  )
  set_tests_properties(test_sorted_inverse_ab PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_direct_publication_ab
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_direct_publication_ab.py
  )
  set_tests_properties(test_direct_publication_ab PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_direct_publication_profile_pair_summary
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_direct_publication_profile_pair_summary.py
  )
  set_tests_properties(
    test_direct_publication_profile_pair_summary PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_direct_publication_tex_generator
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_direct_publication_tex_generator.py
  )
  set_tests_properties(test_direct_publication_tex_generator PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_paper_a_density_evidence
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_paper_a_density_evidence.py
  )
  set_tests_properties(test_paper_a_density_evidence PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_projection_controller_ab
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_projection_controller_ab.py
  )
  set_tests_properties(test_projection_controller_ab PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_projection_controller_tex_generator
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_projection_controller_tex_generator.py
  )
  set_tests_properties(test_projection_controller_tex_generator PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_exact_qubit_scaling
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_exact_qubit_scaling.py
  )
  set_tests_properties(test_exact_qubit_scaling PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_diagonal_support_ab
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_diagonal_support_ab.py
  )
  set_tests_properties(test_diagonal_support_ab PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_diagonal_support_ab_v3
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_diagonal_support_ab_v3.py
  )
  set_tests_properties(test_diagonal_support_ab_v3 PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_diagonal_support_ab_v4
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_diagonal_support_ab_v4.py
  )
  set_tests_properties(test_diagonal_support_ab_v4 PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_run_diagonal_support_ab
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_run_diagonal_support_ab.py
  )
  set_tests_properties(test_run_diagonal_support_ab PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  add_test(
    NAME test_run_diagonal_support_ab_v4
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_run_diagonal_support_ab_v4.py
  )
  set_tests_properties(test_run_diagonal_support_ab_v4 PROPERTIES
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
    NAME test_jetson_auto_policy_campaign
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_jetson_auto_policy_campaign.py
  )
  set_tests_properties(test_jetson_auto_policy_campaign PROPERTIES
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
  add_test(
    NAME test_orbitscale_paper_tex_generator
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_orbitscale_paper_tex_generator.py
  )
  set_tests_properties(test_orbitscale_paper_tex_generator PROPERTIES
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
  add_test(
    NAME test_secret_scan_regressions
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_secret_scan.py
            ${CMAKE_CURRENT_SOURCE_DIR}/scripts/audit/scan_secrets.sh
  )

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

    add_executable(test_cuda_budgeted_block_sparse_backend
      tests/differential/test_cuda_budgeted_block_sparse_backend.cpp)
    target_link_libraries(test_cuda_budgeted_block_sparse_backend
      PRIVATE sparseq_cuda sparseq_core CUDA::cudart)
    if(SPARSEQ_HAS_CUQUANTUM)
      target_link_libraries(test_cuda_budgeted_block_sparse_backend
        PRIVATE sparseq_custatevec)
    endif()
    target_compile_options(test_cuda_budgeted_block_sparse_backend PRIVATE
      -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
    )
    add_test(NAME test_cuda_budgeted_block_sparse_backend
             COMMAND test_cuda_budgeted_block_sparse_backend)
  endif()

  if(SPARSEQ_HAS_CUQUANTUM)
    add_executable(test_custatevec_backend
      tests/integration/test_custatevec_backend.cpp)
    target_link_libraries(test_custatevec_backend PRIVATE
      sparseq_custatevec sparseq_cuda sparseq_core)
    target_compile_options(test_custatevec_backend PRIVATE
      -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
    )
    add_test(NAME test_custatevec_backend COMMAND test_custatevec_backend)

    add_executable(test_cuda_custatevec_auto_backend
      tests/integration/test_cuda_custatevec_auto_backend.cpp)
    target_link_libraries(test_cuda_custatevec_auto_backend PRIVATE
      sparseq_custatevec sparseq_cuda sparseq_core)
    target_compile_options(test_cuda_custatevec_auto_backend PRIVATE
      -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
    )
    add_test(NAME test_cuda_custatevec_auto_backend
             COMMAND test_cuda_custatevec_auto_backend)

    add_executable(test_cuda_custatevec_portfolio_backend
      tests/integration/test_cuda_custatevec_portfolio_backend.cpp)
    target_link_libraries(test_cuda_custatevec_portfolio_backend PRIVATE
      sparseq_custatevec sparseq_cuda sparseq_core)
    target_compile_options(test_cuda_custatevec_portfolio_backend PRIVATE
      -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
    )
    add_test(NAME test_cuda_custatevec_portfolio_backend
             COMMAND test_cuda_custatevec_portfolio_backend)
  endif()
endif()

if(SPARSEQ_BUILD_BENCHMARKS)
  set(SPARSEQ_ORBITSCALE_MECHANISM_BENCH_SOURCE
      "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/micro/orbitscale_mechanism_bench.cpp")
  set_property(
    DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${SPARSEQ_ORBITSCALE_MECHANISM_BENCH_SOURCE}"
  )
  file(SHA256 "${SPARSEQ_ORBITSCALE_MECHANISM_BENCH_SOURCE}"
       SPARSEQ_ORBITSCALE_MECHANISM_BENCH_SOURCE_SHA256)
  set(SPARSEQ_ORBITSCALE_MECHANISM_BENCH_BUILD_INPUT
      "source=${SPARSEQ_ORBITSCALE_MECHANISM_BENCH_SOURCE_SHA256}|"
      "core=${SPARSEQ_CORE_BUILD_FINGERPRINT}|"
      "compiler=${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}|"
      "flags=-O3,-Wall,-Wextra,-Wpedantic,-Wconversion,-Wshadow,-Werror")
  string(SHA256 SPARSEQ_ORBITSCALE_MECHANISM_BENCH_BUILD_FINGERPRINT
         "${SPARSEQ_ORBITSCALE_MECHANISM_BENCH_BUILD_INPUT}")
  add_executable(orbitscale_mechanism_bench
    "${SPARSEQ_ORBITSCALE_MECHANISM_BENCH_SOURCE}"
  )
  target_link_libraries(orbitscale_mechanism_bench PRIVATE sparseq_core)
  target_compile_options(orbitscale_mechanism_bench PRIVATE
    -O3 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
  )
  target_compile_definitions(orbitscale_mechanism_bench PRIVATE
    SPARSEQ_ORBITSCALE_MECHANISM_BENCH_BUILD_FINGERPRINT="${SPARSEQ_ORBITSCALE_MECHANISM_BENCH_BUILD_FINGERPRINT}"
  )
  if(SPARSEQ_BUILD_TESTS)
    add_test(
      NAME test_orbitscale_mechanism_bench
      COMMAND ${CMAKE_COMMAND} -E env
              ORBITSCALE_MECHANISM_BENCH_BINARY=$<TARGET_FILE:orbitscale_mechanism_bench>
              PYTHONDONTWRITEBYTECODE=1
              ${Python3_EXECUTABLE} -m unittest -v
              tests/integration/test_orbitscale_mechanism_bench.py
    )
    set_tests_properties(test_orbitscale_mechanism_bench PROPERTIES
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
      TIMEOUT 180
    )
  endif()

  if(MPI_CXX_FOUND)
    set(SPARSEQ_MPI_TRANSPORT_BENCH_SOURCE
        "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/micro/orbitscale_mpi_transport_bench.cpp")
    set_property(
      DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
      "${SPARSEQ_MPI_TRANSPORT_BENCH_SOURCE}"
    )
    file(SHA256 "${SPARSEQ_MPI_TRANSPORT_BENCH_SOURCE}"
         SPARSEQ_MPI_TRANSPORT_BENCH_SOURCE_SHA256)
    set(SPARSEQ_MPI_TRANSPORT_BENCH_BUILD_INPUT
        "source=${SPARSEQ_MPI_TRANSPORT_BENCH_SOURCE_SHA256}|"
        "mpi=${MPI_CXX_VERSION}|compiler=${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}|"
        "flags=-O3,-Wall,-Wextra,-Wpedantic,-Wconversion,-Wshadow,-Werror|"
        "scope=single-host-host-buffer-not-end-to-end")
    string(SHA256 SPARSEQ_MPI_TRANSPORT_BENCH_BUILD_FINGERPRINT
           "${SPARSEQ_MPI_TRANSPORT_BENCH_BUILD_INPUT}")
    add_executable(orbitscale_mpi_transport_bench
      "${SPARSEQ_MPI_TRANSPORT_BENCH_SOURCE}"
    )
    target_link_libraries(orbitscale_mpi_transport_bench PRIVATE
      MPI::MPI_CXX
    )
    target_compile_options(orbitscale_mpi_transport_bench PRIVATE
      -O3 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
    )
    target_compile_definitions(orbitscale_mpi_transport_bench PRIVATE
      OMPI_SKIP_MPICXX=1
      SPARSEQ_GIT_SHA="${SPARSEQ_GIT_SHA}"
      SPARSEQ_MPI_TRANSPORT_BENCH_BUILD_FINGERPRINT="${SPARSEQ_MPI_TRANSPORT_BENCH_BUILD_FINGERPRINT}"
    )
    if(SPARSEQ_BUILD_TESTS)
      add_test(
        NAME test_orbitscale_mpi_transport_bench
        COMMAND ${CMAKE_COMMAND} -E env
                ORBITSCALE_MPI_TRANSPORT_BENCH_BINARY=$<TARGET_FILE:orbitscale_mpi_transport_bench>
                SPARSEQ_MPIEXEC=${MPIEXEC_EXECUTABLE}
                SPARSEQ_MPIEXEC_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}
                PYTHONDONTWRITEBYTECODE=1
                ${Python3_EXECUTABLE} -m unittest -v
                tests/integration/test_orbitscale_mpi_transport_bench.py
      )
      set_tests_properties(test_orbitscale_mpi_transport_bench PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        PROCESSORS 2
        TIMEOUT 60
      )
    endif()
  else()
    message(STATUS
      "MPI CXX unavailable: skipping orbitscale_mpi_transport_bench")
  endif()

  add_executable(cpu_gate_bench benchmarks/micro/cpu_gate_bench.cpp)
  target_link_libraries(cpu_gate_bench PRIVATE sparseq_core)
  target_compile_options(cpu_gate_bench PRIVATE
    -O3 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
  )

  if(SPARSEQ_HAS_CUDA)
    add_executable(cuda_gate_bench benchmarks/micro/cuda_gate_bench.cpp)
    target_link_libraries(cuda_gate_bench PRIVATE sparseq_cuda sparseq_core CUDA::cudart)
    if(SPARSEQ_HAS_CUQUANTUM)
      target_link_libraries(cuda_gate_bench PRIVATE sparseq_custatevec)
    endif()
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
                $<BOOL:${SPARSEQ_HAS_CUQUANTUM}>
      )
      if(SPARSEQ_HAS_CUQUANTUM)
        add_test(
          NAME test_cli_custatevec_auto
          COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
                  ${Python3_EXECUTABLE}
                  ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_cli_custatevec_auto.py
                  $<TARGET_FILE:sparseq-run>
                  $<TARGET_FILE:cuda_gate_bench>
                  ${CMAKE_CURRENT_SOURCE_DIR}
        )
      endif()
    endif()
  endif()

  if(SPARSEQ_HAS_CUQUANTUM)
    set(SPARSEQ_CONVERSION_BENCH_SOURCE
        "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/micro/cuda_custatevec_conversion_bench.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                 "${SPARSEQ_CONVERSION_BENCH_SOURCE}")
    file(SHA256 "${SPARSEQ_CONVERSION_BENCH_SOURCE}"
         SPARSEQ_CONVERSION_BENCH_SOURCE_SHA256)
    set(SPARSEQ_CONVERSION_BENCH_BUILD_INPUT
        "source=${SPARSEQ_CONVERSION_BENCH_SOURCE_SHA256}|"
        "cuda=${SPARSEQ_CUDA_BUILD_FINGERPRINT}|"
        "cuquantum=${SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT}|"
        "flags=-O3,-Wall,-Wextra,-Wpedantic,-Wconversion,-Wshadow,-Werror")
    string(SHA256 SPARSEQ_CONVERSION_BENCH_BUILD_FINGERPRINT
      "${SPARSEQ_CONVERSION_BENCH_BUILD_INPUT}")
    add_executable(cuda_custatevec_conversion_bench
      "${SPARSEQ_CONVERSION_BENCH_SOURCE}")
    target_link_libraries(cuda_custatevec_conversion_bench PRIVATE
      sparseq_custatevec sparseq_cuda sparseq_core CUDA::cudart)
    target_compile_options(cuda_custatevec_conversion_bench PRIVATE
      -O3 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
    )
    target_compile_definitions(cuda_custatevec_conversion_bench PRIVATE
      SPARSEQ_CONVERSION_BENCH_BUILD_FINGERPRINT="${SPARSEQ_CONVERSION_BENCH_BUILD_FINGERPRINT}"
    )
    if(SPARSEQ_BUILD_TESTS)
      add_test(
        NAME test_cuda_custatevec_conversion_bench
        COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_cuda_custatevec_conversion_bench.py
                $<TARGET_FILE:cuda_custatevec_conversion_bench>
      )
      set_tests_properties(test_cuda_custatevec_conversion_bench
        PROPERTIES SKIP_RETURN_CODE 77)
    endif()
  endif()
endif()

install(TARGETS sparseq_core sparseq-run)
if(SPARSEQ_HAS_CUQUANTUM)
  install(TARGETS sparseq_custatevec)
endif()
install(DIRECTORY include/ DESTINATION include)
