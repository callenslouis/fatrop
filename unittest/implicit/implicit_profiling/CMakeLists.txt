# Profiling of the implicit recursion (AugSystemSolver<ImplicitOcpType>). Separate CMake project:
#   fatrop_base / fatrop_base_prof : snapshot of src/ and include/ at the start of this work (baseline/, not in git,
#                                    recreate with: git archive 9fbec2a src include | tar -x -C baseline)
#   fatrop_cur  / fatrop_cur_prof  : the working tree
# *_prof: compiled with -DPROFILE, which enables the fine-grained section timers of the solver.
# Same Release flags as the main project.
cmake_minimum_required(VERSION 3.14)
project(fatrop_implicit_profiling LANGUAGES CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
set(CMAKE_C_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-O3 -march=native -DNDEBUG -g")

set(FATROP_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
set(BASE_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/baseline)
find_package(blasfeo REQUIRED)

set(FATROP_SRC_LIST
    linear_algebra/lu_factorization.cpp linear_algebra/vector.cpp
    ocp/aug_system_solver.cpp ocp/dims.cpp ocp/jacobian.cpp ocp/hessian.cpp ocp/ip_alg_builder.cpp
    ocp/ip_algorithm.cpp ocp/ip_convergence_check.cpp ocp/ip_convergence_check_resto.cpp ocp/ip_data.cpp
    ocp/ip_eq_mult_initializer.cpp ocp/ip_initializer.cpp ocp/ip_initializer_resto.cpp ocp/ip_iterate.cpp
    ocp/ip_iteration_output.cpp ocp/ip_iteration_output_resto.cpp ocp/ip_linesearch.cpp ocp/ip_nlp_orig.cpp
    ocp/ip_nlp_resto.cpp ocp/ip_resto_phase_min_cl1.cpp ocp/ip_search_dir.cpp ocp/nlp_ocp.cpp
    ocp/pd_system_orig.cpp ocp/pd_system_resto.cpp ocp/pd_solver_orig.cpp ocp/pd_solver_resto.cpp
    ocp/problem_info.cpp ip_algorithm/ip_filter.cpp ip_algorithm/ip_mu_update.cpp ip_algorithm/ip_utils.cpp)

# sources added by this work (only in the working tree)
set(FATROP_SRC_NEW linear_algebra/lu_cp_kernel.cpp linear_algebra/trsm_rlnn.cpp linear_algebra/trsm_runu.cpp)

function(add_fatrop_variant name root profile)
  set(srcs ${FATROP_SRC_LIST})
  if(NOT root STREQUAL BASE_ROOT AND NOT root STREQUAL "${BASE_ROOT}")
    list(APPEND srcs ${FATROP_SRC_NEW})
  endif()
  list(TRANSFORM srcs PREPEND ${root}/src/)
  set_source_files_properties(${FATROP_ROOT}/src/linear_algebra/lu_cp_kernel.cpp ${FATROP_ROOT}/src/linear_algebra/trsm_rlnn.cpp
                              ${FATROP_ROOT}/src/linear_algebra/trsm_runu.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  add_library(${name} STATIC ${srcs})
  # the repository include/ comes second: only for generated headers missing in the snapshot (version.hpp)
  target_include_directories(${name} PUBLIC ${root}/include ${FATROP_ROOT}/include)
  target_link_libraries(${name} PUBLIC blasfeo)
  if(profile)
    target_compile_definitions(${name} PUBLIC PROFILE)
  endif()
  add_executable(implicit_profile_${name} implicit_profile.cpp)
  target_link_libraries(implicit_profile_${name} ${name})
  if(profile AND NOT root STREQUAL "${BASE_ROOT}")
    target_compile_definitions(implicit_profile_${name} PRIVATE PROFILE_STRUCTURED)
  endif()
endfunction()

add_fatrop_variant(fatrop_base ${BASE_ROOT} OFF)
add_fatrop_variant(fatrop_base_prof ${BASE_ROOT} ON)
add_fatrop_variant(fatrop_cur ${FATROP_ROOT} OFF)
add_fatrop_variant(fatrop_cur_prof ${FATROP_ROOT} ON)

# equivalence test: kernel of the working tree (lu_cp_kernel.cpp) vs the original fatrop_lu_fact_transposed (baseline)
add_executable(lu_kernel_test lu_kernel_test.cpp ${FATROP_ROOT}/src/linear_algebra/lu_cp_kernel.cpp)
target_link_libraries(lu_kernel_test fatrop_base)

# equivalence test: fatrop_dtrsm_rlnn (trsm_rlnn.cpp) vs blasfeo_dtrsm_rlnn
add_executable(trsm_rlnn_test trsm_rlnn_test.cpp ${FATROP_ROOT}/src/linear_algebra/trsm_rlnn.cpp)
target_link_libraries(trsm_rlnn_test fatrop_base)

# all four solvers end to end: bench_svd (unittest/implicit/claude_investigation, with solution dumps) built against the
# baseline and the working tree
find_package(Eigen3 REQUIRED)
foreach(V base cur)
  add_executable(bench_svd_${V} ${CMAKE_CURRENT_SOURCE_DIR}/../claude_investigation/bench_svd.cpp)
  target_include_directories(bench_svd_${V} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../claude_investigation)
  target_link_libraries(bench_svd_${V} fatrop_${V} Eigen3::Eigen)
endforeach()

# equivalence test: fatrop_dtrsm_runu (trsm_runu.cpp) vs blasfeo_dtrsm_runu
add_executable(trsm_runu_test trsm_runu_test.cpp ${FATROP_ROOT}/src/linear_algebra/trsm_runu.cpp)
target_link_libraries(trsm_runu_test fatrop_base)


# the benchmark itself (unittest/implicit/general_implicit_benchmark_standalone.cpp) against the working-tree library
find_package(GTest QUIET)
add_executable(benchmark_cur ${CMAKE_CURRENT_SOURCE_DIR}/../general_implicit_benchmark_standalone.cpp)
target_link_libraries(benchmark_cur fatrop_cur)
if(GTest_FOUND)
  target_link_libraries(benchmark_cur GTest::gtest)
endif()
