cmake_minimum_required(VERSION 3.24)

project(OrbitSparse VERSION 0.2.0 LANGUAGES CXX)

option(ORBITSPARSE_ENABLE_CUDA "Build CUDA backends" ON)
option(ORBITSPARSE_ENABLE_MPI "Build the Perlmutter MPI prototype" OFF)
option(ORBITSPARSE_ENABLE_CUSTATEVEC_EX "Build cuStateVec Ex probes" OFF)
option(ORBITSPARSE_BUILD_TESTS "Build compact correctness tests" ON)
set(CUSTATEVEC_ROOT "" CACHE PATH
    "cuQuantum root containing include/custatevec.h and lib/libcustatevec.so")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(JSONC REQUIRED IMPORTED_TARGET json-c)
find_package(Threads REQUIRED)

execute_process(
  COMMAND git rev-parse --short=12 HEAD
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  OUTPUT_VARIABLE ORBITSPARSE_GIT_SHA
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET)
if(NOT ORBITSPARSE_GIT_SHA)
  set(ORBITSPARSE_GIT_SHA unknown)
endif()

add_library(orbitsparse_core
  src/core/types.cpp
  src/core/accuracy.cpp
  src/core/approximation_policy.cpp
  src/core/block_geometry_planner.cpp
  src/core/budgeted_block_sparse_backend.cpp
  src/core/circuit_io.cpp
  src/core/gate_scheduler.cpp
  src/core/layout_planner.cpp
  src/core/workloads.cpp
  src/core/dense_backend.cpp
  src/core/block_sparse_backend.cpp
  src/core/auto_backend.cpp
  src/core/strategy_estimator.cpp
  src/distributed_epoch.cpp
  src/sharded_support_directory.cpp
  src/orbit_router.cpp
  src/distributed_transaction.cpp)
add_library(sparseq_core ALIAS orbitsparse_core)
target_include_directories(orbitsparse_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(orbitsparse_core
  PUBLIC Threads::Threads
  PRIVATE PkgConfig::JSONC)
target_compile_options(orbitsparse_core PRIVATE
  -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
target_compile_definitions(orbitsparse_core PUBLIC
  SPARSEQ_VERSION="${PROJECT_VERSION}"
  SPARSEQ_GIT_SHA="${ORBITSPARSE_GIT_SHA}"
  SPARSEQ_CORE_BUILD_FINGERPRINT="research-prototype")

set(ORBITSPARSE_HAS_CUDA OFF)
if(ORBITSPARSE_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING
        "CUDA architectures" FORCE)
  endif()
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "ORBITSPARSE_ENABLE_CUDA=ON but CUDA was not found")
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  find_package(CUDAToolkit REQUIRED)

  add_library(orbitsparse_cuda
    src/cuda/cuda_backend.cu
    src/cuda/cuda_budgeted_block_sparse_backend.cu
    src/cuda/cuda_sorted_sparse_inverse.cu
    src/cuda/cuda_auto_backend.cpp)
  add_library(sparseq_cuda ALIAS orbitsparse_cuda)
  target_include_directories(orbitsparse_cuda PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
  target_link_libraries(orbitsparse_cuda
    PUBLIC orbitsparse_core CUDA::cudart)
  target_compile_options(orbitsparse_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;--expt-relaxed-constexpr;-Xcompiler=-Wall,-Wextra,-Werror>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow;-Werror>)
  target_compile_definitions(orbitsparse_cuda PUBLIC
    SPARSEQ_HAS_CUDA=1
    SPARSEQ_CUDA_BUILD_FINGERPRINT="research-prototype")
  set(ORBITSPARSE_HAS_CUDA ON)
endif()

set(ORBITSPARSE_HAS_MPI OFF)
if(ORBITSPARSE_ENABLE_MPI)
  if(NOT ORBITSPARSE_HAS_CUDA)
    message(FATAL_ERROR "ORBITSPARSE_ENABLE_MPI requires CUDA")
  endif()
  find_package(MPI REQUIRED COMPONENTS CXX)
  find_library(ORBITSPARSE_FABRIC_LIBRARY NAMES fabric
    HINTS /opt/cray/libfabric/1.22.0/lib64 $ENV{CRAY_LD_LIBRARY_PATH})
  find_library(ORBITSPARSE_GTL_CUDA_LIBRARY NAMES mpi_gtl_cuda
    HINTS /opt/cray/pe/mpich/9.0.1/gtl/lib $ENV{CRAY_LD_LIBRARY_PATH})
  find_path(ORBITSPARSE_MPI_INCLUDE_DIR NAMES mpi.h
    HINTS ${MPI_CXX_INCLUDE_DIRS} ${MPI_CXX_COMPILER_INCLUDE_DIRS}
    PATHS /opt/cray/pe/mpich/9.0.1/ofi/gnu/12.3/include
    NO_DEFAULT_PATH)
  if(NOT ORBITSPARSE_FABRIC_LIBRARY OR
     NOT ORBITSPARSE_GTL_CUDA_LIBRARY OR
     NOT ORBITSPARSE_MPI_INCLUDE_DIR)
    message(FATAL_ERROR "Perlmutter Cray MPICH CUDA dependencies are incomplete")
  endif()
  target_link_libraries(orbitsparse_core PUBLIC "${ORBITSPARSE_FABRIC_LIBRARY}")
  set(ORBITSPARSE_HAS_MPI ON)
endif()

function(orbitsparse_mpi_target target source)
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE
    orbitsparse_core CUDA::cudart MPI::MPI_CXX
    "${ORBITSPARSE_FABRIC_LIBRARY}" "${ORBITSPARSE_GTL_CUDA_LIBRARY}")
  target_include_directories(${target} PRIVATE "${ORBITSPARSE_MPI_INCLUDE_DIR}")
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;--expt-relaxed-constexpr;-Xcompiler=-Wall,-Wextra,-Werror>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow;-Werror>)
  target_compile_definitions(${target} PRIVATE SPARSEQ_HAS_MPI=1)
endfunction()

if(ORBITSPARSE_HAS_MPI)
  orbitsparse_mpi_target(orbitsparse-mpi-sharded-mvp
    apps/orbitsparse_mpi_sharded_mvp.cu)
  target_compile_definitions(orbitsparse-mpi-sharded-mvp PRIVATE
    SPARSEQ_PHYSICAL_SHARD_MVP=1)

  orbitsparse_mpi_target(orbitsparse-mpi-dense-baseline
    apps/orbitsparse_mpi_dense_baseline.cpp)
  target_link_libraries(orbitsparse-mpi-dense-baseline PRIVATE orbitsparse_cuda)
endif()

if(ORBITSPARSE_ENABLE_CUSTATEVEC_EX)
  if(NOT ORBITSPARSE_HAS_MPI)
    message(FATAL_ERROR "cuStateVec Ex requires ORBITSPARSE_ENABLE_MPI=ON")
  endif()
  set(_custatevec_root "${CUSTATEVEC_ROOT}")
  if(NOT _custatevec_root AND DEFINED ENV{CUSTATEVEC_ROOT})
    set(_custatevec_root "$ENV{CUSTATEVEC_ROOT}")
  endif()
  if(NOT _custatevec_root AND DEFINED ENV{CUQUANTUM_ROOT})
    set(_custatevec_root "$ENV{CUQUANTUM_ROOT}")
  endif()
  find_path(CUSTATEVEC_INCLUDE_DIR NAMES custatevec.h custatevecEx.h
    HINTS "${_custatevec_root}" PATH_SUFFIXES include
    NO_DEFAULT_PATH)
  find_library(CUSTATEVEC_LIBRARY NAMES custatevec
    HINTS "${_custatevec_root}" PATH_SUFFIXES lib lib64
    NO_DEFAULT_PATH)
  if(NOT CUSTATEVEC_LIBRARY)
    foreach(candidate IN ITEMS
        "${_custatevec_root}/lib/libcustatevec.so.1"
        "${_custatevec_root}/lib64/libcustatevec.so.1")
      if(EXISTS "${candidate}")
        set(CUSTATEVEC_LIBRARY "${candidate}")
        break()
      endif()
    endforeach()
  endif()
  if(NOT CUSTATEVEC_INCLUDE_DIR OR NOT CUSTATEVEC_LIBRARY)
    message(FATAL_ERROR "cuStateVec Ex headers/library were not found")
  endif()
  add_library(cuQuantum::cuStateVec SHARED IMPORTED GLOBAL)
  set_target_properties(cuQuantum::cuStateVec PROPERTIES
    IMPORTED_LOCATION "${CUSTATEVEC_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${CUSTATEVEC_INCLUDE_DIR}")

  foreach(target IN ITEMS
      orbitsparse-custatevec-ex-probe
      orbitsparse-custatevec-ex-common-ir)
    if(target STREQUAL "orbitsparse-custatevec-ex-probe")
      set(source apps/orbitsparse_custatevec_ex_probe.cpp)
    else()
      set(source apps/orbitsparse_custatevec_ex_common_ir.cpp)
    endif()
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE
      orbitsparse_core CUDA::cudart CUDA::cublas CUDA::cublasLt
      MPI::MPI_CXX cuQuantum::cuStateVec
      "${ORBITSPARSE_FABRIC_LIBRARY}" "${ORBITSPARSE_GTL_CUDA_LIBRARY}")
    target_include_directories(${target} PRIVATE "${ORBITSPARSE_MPI_INCLUDE_DIR}")
    target_compile_options(${target} PRIVATE
      -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
  endforeach()
endif()

if(ORBITSPARSE_BUILD_TESTS)
  enable_testing()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)

  function(orbitsparse_core_test target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE orbitsparse_core)
    target_compile_options(${target} PRIVATE
      -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
    add_test(NAME ${target} COMMAND ${target})
  endfunction()

  orbitsparse_core_test(test_dense_backend tests/unit/test_dense_backend.cpp)
  orbitsparse_core_test(test_accuracy_contract tests/unit/test_accuracy_contract.cpp)
  orbitsparse_core_test(test_approximation_policy tests/unit/test_approximation_policy.cpp)
  orbitsparse_core_test(test_block_geometry_planner tests/unit/test_block_geometry_planner.cpp)
  orbitsparse_core_test(test_gate_scheduler tests/unit/test_gate_scheduler.cpp)
  orbitsparse_core_test(test_layout_planner tests/unit/test_layout_planner.cpp)
  orbitsparse_core_test(test_auto_backend tests/unit/test_auto_backend.cpp)
  orbitsparse_core_test(test_strategy_estimator tests/unit/test_strategy_estimator.cpp)
  orbitsparse_core_test(test_circuit_io tests/unit/test_circuit_io.cpp)
  orbitsparse_core_test(test_distributed_ownership tests/unit/test_distributed_ownership.cpp)
  orbitsparse_core_test(test_distributed_protocol tests/unit/test_distributed_protocol.cpp)
  orbitsparse_core_test(test_backend_controller tests/unit/test_backend_controller.cpp)
  orbitsparse_core_test(test_block_sparse tests/differential/test_block_sparse.cpp)
  orbitsparse_core_test(test_budgeted_block_sparse_backend
    tests/differential/test_budgeted_block_sparse_backend.cpp)
  orbitsparse_core_test(test_randomized_differential
    tests/differential/test_randomized_differential.cpp)

  add_test(NAME test_research_matrix_summary
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
            ${Python3_EXECUTABLE} -m unittest -v
            tests/unit/test_research_matrix_summary.py)
  set_tests_properties(test_research_matrix_summary PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  add_test(NAME test_secret_scan
    COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/scripts/audit/scan_secrets.sh")
endif()

install(TARGETS orbitsparse_core)
if(ORBITSPARSE_HAS_MPI)
  install(TARGETS
    orbitsparse-mpi-sharded-mvp
    orbitsparse-mpi-dense-baseline)
  if(ORBITSPARSE_ENABLE_CUSTATEVEC_EX)
    install(TARGETS
      orbitsparse-custatevec-ex-probe
      orbitsparse-custatevec-ex-common-ir)
  endif()
endif()
install(DIRECTORY include/ DESTINATION include)
