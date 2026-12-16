#!/bin/sh
# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
#
# The hypre half of the bound (examples/multigrid, #96), run by run.sh in the bound image after the
# harness has timed the bar: hypre_bound.c built against each hypre in the image and run on the
# same instances, cores and tolerance. One JSON line per (build, configuration); a build that fails
# prints {"hypre": true, "label": ..., "error": ...}.
#
#   sh /w/hypre_bound.sh SEED_BASE
#
# MULTIGRID_HYPRE_CONFIGS: configurations (see hypre_bound.c), or "sweep" for all of them.
# MULTIGRID_HYPRE_BUILDS: any of omp src-mpi debian-mpi.
# MULTIGRID_HYPRE_ROUNDS: instances per configuration (default 5, the evaluator's timed instances).
set -u
seed="${1:-0}"
CONFIGS="${MULTIGRID_HYPRE_CONFIGS:-sweep}"
BUILDS="${MULTIGRID_HYPRE_BUILDS:-omp src-mpi debian-mpi}"
T="${MULTIGRID_HYPRE_TIMEOUT:-1500}"
export HB_ROUNDS="${MULTIGRID_HYPRE_ROUNDS:-5}"
CFLAGS="-O3 -march=native"
cd /tmp || exit 1
export HOME=/tmp
# OpenMPI inside a container with no network and no ptrace: shared memory between ranks, loopback
# for the launcher, no single-copy (CMA) transfers. mpirun's --bind-to core fails for 16 ranks
# here (prterun aborts with SIGPIPE), so each rank pins itself to one core (hypre_bound.c). The
# ranks run without OMP_PROC_BIND and OMP_PLACES, which would bind every rank to the first core.
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm OMPI_MCA_btl_sm_single_copy_mechanism=none \
       OMPI_MCA_oob_tcp_if_include=lo PRTE_MCA_oob_tcp_if_include=lo OMPI_MCA_mpi_yield_when_idle=0

err() { printf '{"hypre": true, "label": "%s", "error": "%s"}\n' "$1" "$(tail -c 400 "$2" | tr '"\n\\' "' /")"; }

gcc $CFLAGS -fopenmp -ffp-contract=off -c /w/problem.c -o hb_problem.o 2> hb_problem.err || { err all hb_problem.err; exit 0; }
for b in $BUILDS; do
    case $b in
        omp)
            gcc $CFLAGS -fopenmp -I/opt/hypre-omp/include /w/hypre_bound.c hb_problem.o -L/opt/hypre-omp/lib -lHYPRE -lm \
                -o hb_omp 2> hb_omp.err || { err omp hb_omp.err; continue; }
            OMP_NUM_THREADS=16 timeout -k 5 "$T" ./hb_omp "$seed" omp $CONFIGS 2> hb_omp.run || err omp hb_omp.run ;;
        src-mpi|debian-mpi)
            if [ "$b" = src-mpi ]; then inc=/opt/hypre-mpi/include lib=/opt/hypre-mpi/lib; else inc=/usr/include/hypre lib=/usr/lib/x86_64-linux-gnu; fi
            mpicc $CFLAGS -fopenmp -DUSE_MPI -I"$inc" /w/hypre_bound.c hb_problem.o -L"$lib" -lHYPRE -lm -o "hb_$b" \
                2> "hb_$b.err" || { err "$b" "hb_$b.err"; continue; }
            env -u OMP_PROC_BIND -u OMP_PLACES OMP_NUM_THREADS=1 timeout -k 5 "$T" mpirun -np 16 --bind-to none "./hb_$b" "$seed" "$b" $CONFIGS \
                2> "hb_$b.run" || err "$b" "hb_$b.run" ;;
        *) printf '{"hypre": true, "label": "%s", "error": "unknown build"}\n' "$b" ;;
    esac
done
