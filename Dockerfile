# FROM ubuntu:22.04

# ENV DEBIAN_FRONTEND=noninteractive

# RUN apt-get update && apt-get install -y \
#     build-essential cmake git python3 python3-dev python3-pip \
#     liblapack-dev gfortran wget pkg-config swig \
#     python3-tk \
#     && rm -rf /var/lib/apt/lists/*

# # Make python3 the default python
# RUN ln -s /usr/bin/python3 /usr/bin/python

# # Build and install BLASFEO
# RUN git clone https://github.com/giaf/blasfeo.git && \
#     mkdir blasfeo/build && cd blasfeo/build && \
#     cmake .. \
#     -DTARGET=X64_AUTOMATIC \
#     -DCMAKE_INSTALL_PREFIX=/usr/local \
#     -DCMAKE_BUILD_TYPE=Release && \
#     make -j$(nproc) && make install

# # Build and install FATROP
# RUN git clone https://github.com/meco-group/fatrop.git && \
#     mkdir fatrop/build && cd fatrop/build && \
#     cmake .. \
#     -DCMAKE_INSTALL_PREFIX=/usr/local \
#     -DCMAKE_BUILD_TYPE=Release \
#     -DBUILD_TESTS=OFF && \
#     make -j$(nproc) && make install

# # # # Build and install CasADi
# RUN git clone https://github.com/casadi/casadi.git && \
#     mkdir casadi/build && cd casadi/build && \
#     cmake .. \
#     -DWITH_IPOPT=ON -DWITH_BUILD_IPOPT=ON \
#     -DWITH_FATROP=ON\
#     -DWITH_BUILD_MUMPS=ON -DWITH_BUILD_METIS=ON \
#     -DWITH_PYTHON=ON -DWITH_PYTHON3=ON \
#     -DPYTHON_PREFIX=$(python -c 'from distutils.sysconfig import get_python_lib; print(get_python_lib())') \
#     -DCMAKE_INSTALL_PREFIX=/usr/local \
#     -DCMAKE_BUILD_TYPE=Release 
# RUN cd casadi/build && make -j$(nproc) && make install

# RUN pip install matplotlib numpy scipy


FROM ubuntu:24.04

RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    wget \
    curl \
    patch \
    perl \
    python3 \
    python3-pip \
    python3-dev \
    gfortran \
    libblas-dev \
    liblapack-dev \
    coinor-libipopt-dev \
    libgtest-dev \
    libgmock-dev \
    libmetis-dev \
    pybind11-dev \
    && rm -rf /var/lib/apt/lists/*

# Dependencies of unittest/implicit/claude_investigation (separate CMake project, see its REPORT.md):
# Eigen (benchmark copies, dense reference solutions), sparse LU codes for the Q2 microbenchmark (SuiteSparse
# UMFPACK/KLU, SuperLU, sequential MUMPS) and numpy for the analysis scripts; valgrind (callgrind) for the profiling in
# unittest/implicit/implicit_profiling.
RUN apt-get update && apt-get install -y \
    libeigen3-dev \
    libsuitesparse-dev \
    libsuperlu-dev \
    libmumps-seq-dev \
    python3-numpy \
    valgrind \
    && rm -rf /var/lib/apt/lists/*

RUN cmake --version

# Build and install BLASFEO
# NOTE: the cp_opt kernel and the optimized blocked LU in unittest/implicit/claude_investigation/cpopt reproduce the
# rounding of this BLASFEO build bit for bit (measured with cpopt/gead_probe.cpp and cpopt/trsm_probe.cpp on commit
# fb39d77a8c2d87805d38d41635a1402b5bcb9e18, TARGET=X64_AUTOMATIC). With another commit or target, rerun those probes.
# Pinned to that commit: newer BLASFEO also changed the signatures of blasfeo_drowpe/drowpei/dcolpe/dcolpei, which
# breaks the Fatrop build.
ARG BLASFEO_COMMIT=fb39d77a8c2d87805d38d41635a1402b5bcb9e18
RUN git clone https://github.com/giaf/blasfeo.git && \
    git -C blasfeo checkout ${BLASFEO_COMMIT} && \
    mkdir blasfeo/build && cd blasfeo/build && \
    cmake .. \
    -DTARGET=X64_AUTOMATIC \
    -DCMAKE_INSTALL_PREFIX=/usr/local \
    -DCMAKE_BUILD_TYPE=Release && \
    make -j$(nproc) && make install

# # Build and install FATROP
# RUN mkdir fatrop/build && cd fatrop/build && \
#     cmake .. \
#     -DCMAKE_INSTALL_PREFIX=/usr/local \
#     -DCMAKE_BUILD_TYPE=Release \
#     -DBUILD_TESTS=OFF && \
#     make -j$(nproc) && make install

# RUN git clone https://github.com/casadi/casadi.git && \
#     mkdir casadi/build && cd casadi/build && \
#     cmake .. \
#     -DWITH_IPOPT=ON -DWITH_BUILD_IPOPT=ON \
#     # -DWITH_FATROP=ON\
#     -DWITH_BUILD_MUMPS=ON -DWITH_BUILD_METIS=ON \
#     -DWITH_PYTHON=ON -DWITH_PYTHON3=ON \
#     -DPYTHON_PREFIX=$(python -c 'from distutils.sysconfig import get_python_lib; print(get_python_lib())') \
#     -DCMAKE_INSTALL_PREFIX=/usr/local \
#     -DCMAKE_BUILD_TYPE=Release 
# RUN cd casadi/build && make -j$(nproc) && make install
