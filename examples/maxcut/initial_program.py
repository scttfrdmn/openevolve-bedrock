# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Max-cut heuristic (#153): one greedy pass. Each vertex, in order, goes to the side that cuts
more weight to its already-placed neighbours."""


def solve(n, edges, seed):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    side = [-1] * n
    for v in range(n):
        gain0 = sum(w for u, w in adj[v] if side[u] == 1)   # weight cut if v goes to side 0
        gain1 = sum(w for u, w in adj[v] if side[u] == 0)
        side[v] = 0 if gain0 >= gain1 else 1
    return side
