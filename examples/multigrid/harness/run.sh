#!/bin/sh
# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
#
# Runs inside the container (examples/multigrid, #96), with /w the read-only evaluation directory:
#
#   sh /w/run.sh eval SEED_BASE     build the candidate with the harness and score it
#   sh /w/run.sh bound SEED_BASE    time the bar and the work unit, then hypre on the same instances
#                                   (the bound image only: hypre_bound.sh needs hypre and MPI)
#
# Prints the harness's JSON line, or "OEB_FAIL <reason>" (the candidate's fault: compile error,
# a forbidden symbol, a crash, a timeout) followed by the tail of the relevant log.
set -u
CFLAGS="-O3 -march=native -fopenmp"
RUN_TIMEOUT="${MULTIGRID_RUN_TIMEOUT:-180}"
cd /tmp || exit 1

fail() {
    echo "OEB_FAIL $1"
    [ -n "${2:-}" ] && [ -s "$2" ] && tail -c 1500 "$2"
    exit 0
}

# The harness and the bar first: a failure here is the evaluator's, so no OEB_FAIL line.
for f in harness bar; do
    gcc $CFLAGS -c "/w/$f.c" -o "$f.o" 2> "$f.err" || { echo "OEB_EVALUATOR $f.c failed to compile"; tail -c 800 "$f.err"; exit 0; }
done
gcc $CFLAGS -ffp-contract=off -c /w/problem.c -o problem.o 2> problem.err || { echo "OEB_EVALUATOR problem.c failed to compile"; tail -c 800 problem.err; exit 0; }

timeout -k 5 60 gcc $CFLAGS -include /w/proto.h -c /w/candidate.c -o cand.o 2> cand.err || fail "compile failed" cand.err

# The candidate's object may define one global symbol, solve (helpers must be static), call only
# the OpenMP runtime, memory and math functions, and add no startup or exit code.
defs=$(nm -g --defined-only cand.o | awk '{print $3}' | sort -u | tr '\n' ' ')
[ "$defs" = "solve " ] || fail "the candidate must define solve and no other global symbol (make helpers static); it defines: $defs"
allowed='GOMP_[A-Za-z0-9_]+|omp_(get|set|in|init|destroy|test|unset)_[a-z_]+|mem(cpy|set|move|cmp)|malloc|calloc|realloc|free|aligned_alloc|posix_memalign|(sqrt|cbrt|fabs|floor|ceil|trunc|round|fmin|fmax|fma|exp|exp2|log|log2|pow|sin|cos)f?|_GLOBAL_OFFSET_TABLE_'
undef=$(nm -u cand.o | awk '{print $NF}' | grep -vxE "$allowed" | sort -u | tr '\n' ' ')
timer=$(nm -u cand.o | awk '{print $NF}' | grep -xE 'omp_get_wtime|omp_get_wtick' | tr '\n' ' ')
[ -z "$undef$timer" ] || fail "the candidate calls functions outside OpenMP, memory and math: $undef$timer"
if readelf -SW cand.o | grep -qE '\.(init_array|fini_array|preinit_array|ctors|dtors)'; then
    fail "the candidate adds startup or exit code (constructor, destructor or .init_array)"
fi

gcc $CFLAGS harness.o bar.o problem.o cand.o -o harness -lm 2> link.err || fail "link failed" link.err

timeout -k 5 "$RUN_TIMEOUT" ./harness "$@" > out.json 2> run.err
rc=$?
if grep -q '^{' out.json; then
    grep '^{' out.json | tail -n 1
    [ "$1" = bound ] && sh /w/hypre_bound.sh "${2:-0}"
    exit 0
fi
case $rc in
    124|137) [ $rc -eq 124 ] && fail "timed out after ${RUN_TIMEOUT} s" run.err
             fail "killed (signal 9: out of memory, or the timeout's kill)" run.err ;;
    139) fail "crashed (segmentation fault)" run.err ;;
    *) fail "the harness exited with code $rc and no result" run.err ;;
esac
