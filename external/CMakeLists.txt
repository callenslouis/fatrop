include(FetchContent)

option(WITH_BUILD_BLASFEO "Build BLASFEO from source" OFF)
if(WITH_BUILD_BLASFEO)
    FetchContent_Declare(
        blasfeo
        GIT_REPOSITORY https://github.com/giaf/blasfeo.git
        # Pinned: newer BLASFEO changed the signatures of blasfeo_drowpe/drowpei/dcolpe/dcolpei, which breaks the
        # build. fb39d77 is also the build whose rounding the optimized LU and trsm kernels reproduce bit for bit
        # (see the BLASFEO note in the Dockerfile).
        GIT_TAG fb39d77a8c2d87805d38d41635a1402b5bcb9e18
    )
    FetchContent_MakeAvailable(blasfeo)
endif()
