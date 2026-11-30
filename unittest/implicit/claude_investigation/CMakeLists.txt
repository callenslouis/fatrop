# Standalone build for the claude investigation (does not touch build/ or build_docker/).
# Builds its own static copy of libfatrop from the (unmodified) sources with the same Release flags as the
# main project (-O3 -march=native -DNDEBUG) and links the BLASFEO installed in the container.
cmake_minimum_required(VERSION 3.14)
project(fatrop_claude_investigation LANGUAGES CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
set(CMAKE_C_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")

set(FATROP_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
find_package(blasfeo REQUIRED)
find_package(Eigen3 REQUIRED)

set(FATROP_SRC
    linear_algebra/lu_factorization.cpp linear_algebra/vector.cpp
    ocp/aug_system_solver.cpp ocp/dims.cpp ocp/jacobian.cpp ocp/hessian.cpp ocp/ip_alg_builder.cpp
    ocp/ip_algorithm.cpp ocp/ip_convergence_check.cpp ocp/ip_convergence_check_resto.cpp ocp/ip_data.cpp
    ocp/ip_eq_mult_initializer.cpp ocp/ip_initializer.cpp ocp/ip_initializer_resto.cpp ocp/ip_iterate.cpp
    ocp/ip_iteration_output.cpp ocp/ip_iteration_output_resto.cpp ocp/ip_linesearch.cpp ocp/ip_nlp_orig.cpp
    ocp/ip_nlp_resto.cpp ocp/ip_resto_phase_min_cl1.cpp ocp/ip_search_dir.cpp ocp/nlp_ocp.cpp
    ocp/pd_system_orig.cpp ocp/pd_system_resto.cpp ocp/pd_solver_orig.cpp ocp/pd_solver_resto.cpp
    ocp/problem_info.cpp ip_algorithm/ip_filter.cpp ip_algorithm/ip_mu_update.cpp ip_algorithm/ip_utils.cpp)
list(TRANSFORM FATROP_SRC PREPEND ${FATROP_ROOT}/src/)
add_library(fatrop_ci STATIC ${FATROP_SRC})
target_include_directories(fatrop_ci PUBLIC ${FATROP_ROOT}/include)
target_link_libraries(fatrop_ci PUBLIC blasfeo)

# Question 1: benchmark copy with SVD sampling of D
add_executable(bench_svd bench_svd.cpp)
target_link_libraries(bench_svd fatrop_ci Eigen3::Eigen)

# Question 1: singular values of i.i.d. uniform matrices
add_executable(cond_uniform cond_uniform.cpp)
target_link_libraries(cond_uniform Eigen3::Eigen)

# Question 2: sparse LU microbenchmark
add_executable(sparse_lu_micro sparse_lu_micro.cpp)
target_include_directories(sparse_lu_micro PRIVATE /usr/include/suitesparse /usr/include/superlu /usr/include/mumps_seq)
target_link_libraries(sparse_lu_micro fatrop_ci Eigen3::Eigen
    umfpack klu amd colamd btf suitesparseconfig superlu
    dmumps_seq mumps_common_seq mpiseq_seq pord_seq blas)

# Q2 follow-up: faster replacements for the complete-pivoting LU kernel
add_executable(lu_pivot_micro lu_pivot_micro.cpp)
target_link_libraries(lu_pivot_micro fatrop_ci Eigen3::Eigen)

# ---------------------------------------------------------------- cp_opt kernel (follow-up)
# lu_cpopt.cpp without automatic FMA contraction: it places std::fma exactly where the original blasfeo_dgead fuses
set_source_files_properties(cpopt/lu_cpopt.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
# equivalence test + kernel timings: original kernel from the unmodified fatrop_ci vs cp_opt
add_executable(lu_cpopt_test cpopt/lu_cpopt_test.cpp cpopt/lu_cpopt.cpp)
target_include_directories(lu_cpopt_test PRIVATE cpopt)
target_link_libraries(lu_cpopt_test fatrop_ci)

# patched library: the generated copy of lu_factorization.cpp has its two dense kernels renamed and routed to cp_opt;
# every other source file is the unmodified original
file(READ ${FATROP_ROOT}/src/linear_algebra/lu_factorization.cpp LU_SRC)
string(REPLACE "void fatrop_lu_fact_transposed(" "void fatrop_lu_fact_transposed_original(" LU_SRC "${LU_SRC}")
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/lu_factorization_cpopt.cpp
     "// GENERATED from src/linear_algebra/lu_factorization.cpp by claude_investigation/CMakeLists.txt\n${LU_SRC}\n#include \"cpopt_dispatch.inc\"\n")
# generated copy of aug_system_solver.cpp: runtime dispatch (ci_blocked_opt, default true) to the optimized blocked LU and
# Pr applications of the accelerated solver in cpopt/blocked_lu_opt.cpp; original bodies kept verbatim
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/cpopt/gen_patched_solver.py
                        ${FATROP_ROOT}/src/ocp/aug_system_solver.cpp ${CMAKE_CURRENT_BINARY_DIR}/aug_system_solver_cpopt.cpp
                RESULT_VARIABLE GEN_RES)
if(NOT GEN_RES EQUAL 0)
  message(FATAL_ERROR "gen_patched_solver.py failed")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${FATROP_ROOT}/src/ocp/aug_system_solver.cpp cpopt/gen_patched_solver.py)
set(FATROP_SRC_CPOPT ${FATROP_SRC})
list(FILTER FATROP_SRC_CPOPT EXCLUDE REGEX "linear_algebra/lu_factorization\\.cpp$")
list(FILTER FATROP_SRC_CPOPT EXCLUDE REGEX "ocp/aug_system_solver\\.cpp$")
set_source_files_properties(cpopt/blocked_lu_opt.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
add_library(fatrop_ci_cpopt STATIC ${FATROP_SRC_CPOPT} ${CMAKE_CURRENT_BINARY_DIR}/lu_factorization_cpopt.cpp
            ${CMAKE_CURRENT_BINARY_DIR}/aug_system_solver_cpopt.cpp cpopt/lu_cpopt.cpp cpopt/blocked_lu_opt.cpp)
target_include_directories(fatrop_ci_cpopt PUBLIC ${FATROP_ROOT}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpopt)
target_link_libraries(fatrop_ci_cpopt PUBLIC blasfeo)

# benchmark copies: bench_svd (paired seeds, return flags, solution dump) against the patched library
add_executable(bench_svd_cpopt bench_svd.cpp)
target_link_libraries(bench_svd_cpopt fatrop_ci_cpopt Eigen3::Eigen)

# the unmodified original benchmark source, built twice (base library / patched library)
find_package(GTest QUIET)
foreach(V base cpopt)
  add_executable(benchmark_orig_${V} ${FATROP_ROOT}/unittest/implicit/general_implicit_benchmark_standalone.cpp)
  if(V STREQUAL "base")
    target_link_libraries(benchmark_orig_${V} fatrop_ci)
  else()
    target_link_libraries(benchmark_orig_${V} fatrop_ci_cpopt)
  endif()
  if(GTest_FOUND)
    target_link_libraries(benchmark_orig_${V} GTest::gtest)
  endif()
endforeach()

# bench_svd_alt: same source, compiled with -DCI_LU_SWITCH against the patched library; alternates the original and the
# cp_opt kernel between repetitions of the same problem (removes slow drift of the clock, e.g. on battery)
add_executable(bench_svd_alt bench_svd.cpp)
target_compile_definitions(bench_svd_alt PRIVATE CI_LU_SWITCH)
target_link_libraries(bench_svd_alt fatrop_ci_cpopt Eigen3::Eigen)

# ---------------------------------------------------------------- accelerated solver: blocked-LU overhead (follow-up)
add_executable(blocked_lu_bench cpopt/blocked_lu_bench.cpp)
target_include_directories(blocked_lu_bench PRIVATE cpopt)
target_link_libraries(blocked_lu_bench fatrop_ci_cpopt)
add_executable(lu_cpopt_prof cpopt/lu_cpopt_prof.cpp cpopt/lu_cpopt.cpp)
target_compile_definitions(lu_cpopt_prof PRIVATE CI_CPOPT_PROFILE)
target_include_directories(lu_cpopt_prof PRIVATE cpopt)
target_link_libraries(lu_cpopt_prof fatrop_ci)
add_executable(plrank_stale_test cpopt/plrank_stale_test.cpp)
target_link_libraries(plrank_stale_test fatrop_ci_cpopt)
