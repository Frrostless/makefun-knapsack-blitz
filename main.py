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


def _dc_group(A, pref, cnt, maximize):
    """B[t] = opt_{j in [t-cnt, t]} A[j] + pref[t-j]; pref concave/convex
    makes the arg-opt monotone, so divide & conquer gives O(m log m)."""
    m = len(A)
    B = [0] * m

    def solve(lo, hi, olo, ohi):
        if lo > hi:
            return
        mid = (lo + hi) // 2
        jlo = mid - cnt
        if jlo < olo:
            jlo = olo
        jhi = mid if mid < ohi else ohi
        best = None
        bj = jlo
        if maximize:
            for j in range(jlo, jhi + 1):
                val = A[j] + pref[mid - j]
                if best is None or val > best:
                    best = val
                    bj = j
        else:
            for j in range(jlo, jhi + 1):
                val = A[j] + pref[mid - j]
                if best is None or val < best:
                    best = val
                    bj = j
        B[mid] = best
        solve(lo, mid - 1, olo, bj)
        solve(mid + 1, hi, bj, ohi)

    solve(0, m - 1, 0, m - 1)
    return B


def _grouped_dp(items, size, by_weight, maximize, sentinel):
    """Grouped DP: items sharing the DP-axis key are applied in one
    D&C transition using prefix sums of the best partners."""
    groups = {}
    for w, v in items:
        key, other = (w, v) if by_weight else (v, w)
        if key in groups:
            groups[key].append(other)
        else:
            groups[key] = [other]
    dp = [sentinel] * (size + 1)
    dp[0] = 0
    for key, others in groups.items():
        others.sort(reverse=maximize)
        cnt = size // key
        if cnt > len(others):
            cnt = len(others)
        pref = [0] * (cnt + 1)
        s = 0
        for i in range(cnt):
            s += others[i]
            pref[i + 1] = s
        ndp = dp[:]
        for r in range(key):
            A = dp[r::key]
            if len(A) > 1:
                B = _dc_group(A, pref, cnt, maximize)
                ndp[r::key] = B
        dp = ndp
    return dp


def solve_capacity_grouped(items, W):
    dp = _grouped_dp(items, W, True, True, -10 ** 18)
    return max(dp)


def solve_value_grouped(items, W, V):
    dp = _grouped_dp(items, V, False, False, W + 1)
    best = 0
    for val in range(V + 1):
        if dp[val] <= W:
            best = val
    return best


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
    # grouped variants cost ~ distinct_keys * axis * log(axis); the
    # constant below is a rough per-element factor vs the plain DP.
    distinct_w = len({w for w, _ in usable})
    distinct_v = len({v for _, v in usable})
    cap_plain = n * W
    cap_grouped = distinct_w * W * 24
    val_plain = n * total_v
    val_grouped = distinct_v * total_v * 24
    cap_cost = cap_plain if cap_plain < cap_grouped else cap_grouped
    val_cost = val_plain if val_plain < val_grouped else val_grouped
    mitm_cost = (1 << ((n + 1) // 2)) * 8 if n <= 34 else None
    if mitm_cost is not None and mitm_cost <= cap_cost and mitm_cost <= val_cost:
        return solve_mitm(usable, W)
    if cap_cost <= val_cost:
        if cap_grouped < cap_plain:
            return solve_capacity_grouped(usable, W)
        usable.sort()
        return solve_capacity(usable, W)
    if val_grouped < val_plain:
        return solve_value_grouped(usable, W, total_v)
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
