# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
#
# The bound image for examples/multigrid (#96): gcc:14 plus hypre, built where it runs (python
# examples/multigrid/evaluator.py prepare-bound), the only step with network access. Three hypre
# builds, so the bound is the fastest of them:
#   - Debian's libhypre-dev (2.32, OpenMPI, no OpenMP), /usr/include/hypre;
#   - hypre from source with MPI (OpenMPI from Debian), -O3 -march=native, /opt/hypre-mpi;
#   - hypre from source without MPI, with OpenMP, -O3 -march=native, /opt/hypre-omp.
# Explicit CFLAGS replace configure's own, so -fopenmp must be in them for the OpenMP build.
# The source tarball comes in the build context (hypre-$HYPRE_VERSION.tar.gz, checked against its
# sha256 by the evaluator before the build).
FROM gcc:14
ARG HYPRE_VERSION=3.2.1
RUN apt-get update \
 && apt-get install -y --no-install-recommends libopenmpi-dev openmpi-bin libhypre-dev \
 && rm -rf /var/lib/apt/lists/*
COPY hypre-${HYPRE_VERSION}.tar.gz /tmp/
RUN cd /tmp && tar xzf hypre-${HYPRE_VERSION}.tar.gz && cd hypre-${HYPRE_VERSION}/src \
 && ./configure --prefix=/opt/hypre-mpi --with-MPI CC=mpicc CFLAGS="-O3 -march=native" --disable-fortran \
 && make -j16 install \
 && make distclean \
 && ./configure --prefix=/opt/hypre-omp --without-MPI --with-openmp CC=gcc CFLAGS="-O3 -march=native -fopenmp" \
      LDFLAGS=-fopenmp --disable-fortran \
 && make -j16 install \
 && nm /opt/hypre-omp/lib/libHYPRE.a | grep -q GOMP_parallel \
 && cd / && rm -rf /tmp/hypre-*
