#!/usr/bin/env python3
"""Exact 0/1 knapsack solver (make.fun Knapsack Blitz).

Reads the only file in /input (<id>.in) and writes /output/<id>.out.
Input: T, then per case "N W" and N lines "weight value".
Output: T lines, max total value per case.

Per case the cheapest exact method is chosen by estimated cost:
  - trivial: total usable weight <= W
  - capacity DP  O(n * W)
  - value DP     O(n * V)   (min weight per value)
  - meet-in-the-middle for n <= 30
"""
import os
import sys
from bisect import bisect_right


def solve_capacity(items, W):
    # exact-weight semantics: dp[c] = max value with total weight exactly c
    NEG = -10 ** 18
    dp = [NEG] * (W + 1)
    dp[0] = 0
    cur = 0
    for w, v in items:
        hi = cur + w
        if hi > W:
            hi = W
        if hi >= w:
            seg = dp[w:hi + 1]
            src = dp[:hi + 1 - w]
            dp[w:hi + 1] = [a if a >= b + v else b + v for a, b in zip(seg, src)]
        cur += w
    return max(dp)


def solve_value(items, W, V):
    INF = W + 1
    dp = [INF] * (V + 1)
    dp[0] = 0
    cur = 0
    for w, v in items:
        hi = cur + v
        if hi > V:
            hi = V
        if hi >= v:
            seg = dp[v:hi + 1]
            src = dp[:hi + 1 - v]
            dp[v:hi + 1] = [a if a <= b + w else b + w for a, b in zip(seg, src)]
        cur += v
    best = 0
    for val in range(V + 1):
        if dp[val] <= W:
            best = val
    return best


def enumerate_half(items, W):
    pairs = [(0, 0)]
    for w, v in items:
        pairs += [(pw + w, pv + v) for pw, pv in pairs if pw + w <= W]
    return pairs


def solve_mitm(items, W):
    n = len(items)
    half = n // 2
    left = enumerate_half(items[:half], W)
    right = enumerate_half(items[half:], W)
    right.sort()
    rw = []
    rv = []
    best_v = -1
    for w, v in right:
        if v > best_v:
            rw.append(w)
            rv.append(v)
            best_v = v
    ans = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        tot = v + rv[i]
        if tot > ans:
            ans = tot
    return ans


def solve_case(items, W):
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    if not usable:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(usable)
    cap_cost = n * W
    val_cost = n * total_v
    mitm_cost = (1 << ((n + 1) // 2)) if n <= 34 else None
    if mitm_cost is not None and mitm_cost <= cap_cost and mitm_cost <= val_cost:
        return solve_mitm(usable, W)
    if cap_cost <= val_cost:
        usable.sort()
        return solve_capacity(usable, W)
    usable.sort(key=lambda x: x[1])
    return solve_value(usable, W, total_v)


def main():
    in_dir = os.environ.get("KNAP_INPUT") or ("/input" if os.path.isdir("/input") else "input")
    out_dir = os.environ.get("KNAP_OUTPUT") or ("/output" if os.path.isdir("/input") else "output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    it = iter(map(int, data.split()))
    t = next(it, 0)
    out = []
    for _ in range(t):
        n = next(it)
        W = next(it)
        items = [(next(it), next(it)) for _ in range(n)]
        out.append(str(solve_case(items, W)))
    os.makedirs(out_dir, exist_ok=True)
    stem = name[:-3]
    with open(os.path.join(out_dir, stem + ".out"), "w") as fh:
        fh.write("\n".join(out) + ("\n" if out else ""))


if __name__ == "__main__":
    main()
