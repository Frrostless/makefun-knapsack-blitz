# 0/1 knapsack, exact solver. Dantzig BnB preprocessing, then cost-model routing:
# DFS branch-and-bound, SWAR packed DP (capacity/value), grouped D&C value-DP, or MITM.
import os
from _bisect import bisect_right
from itertools import accumulate
from operator import truediv

def swar_cap(ws, vs, W):
    L = sum(vs).bit_length() + 1
    ALL = (1 << (L * (W + 1))) - 1
    ONES = ALL // ((1 << L) - 1)
    HM = ONES << (L - 1)
    g = L - 1
    X = 0
    keep = {}
    for w, v in zip(ws, vs):
        e = keep.get(w)
        if e is None:
            s = L * w
            e = (s, ALL ^ ((1 << s) - 1))
            keep[w] = e
        sh = ((X << e[0]) + v * ONES) & e[1]
        mask = ((X | HM) - sh) & HM
        full = (mask >> g << L) - (mask >> g)
        X = sh ^ ((X ^ sh) & full)
    return (X >> (L * W)) & ((1 << L) - 1)

def swar_val(ws, vs, W):
    V = sum(vs)
    L = sum(ws).bit_length() + 2
    ALL = (1 << (L * (V + 1))) - 1
    ONES = ALL // ((1 << L) - 1)
    HM = ONES << (L - 1)
    g = L - 1
    X = (1 << (L - 2)) * ONES
    X &= ~((1 << L) - 1)
    keep = {}
    for w, v in zip(ws, vs):
        e = keep.get(v)
        if e is None:
            s = L * v
            e = (s, ALL ^ ((1 << s) - 1))
            keep[v] = e
        sh = ((X << e[0]) + w * ONES) & e[1] | (X & ~e[1])
        mask = ((sh | HM) - X) & HM
        full = (mask >> g << L) - (mask >> g)
        X = sh ^ ((X ^ sh) & full)
    t = ((W * ONES) | HM) - X
    t &= HM
    return (t.bit_length() - 1) // L if t else 0

def valdp_dc(groups, V, W):
    INF = 10 ** 30
    dp = [INF] * (V + 1)
    dp[0] = 0
    curV = 0
    for v, lst in groups.items():
        lst.sort()
        pref = [0] + list(accumulate(lst))
        c = len(lst)
        newV = curV + v * c
        ndp = [INF] * (newV + 1)
        for r in range(v):
            if r > newV:
                break
            jmax = (newV - r) // v
            imax = (curV - r) // v if r <= curV else -1
            stack = [(0, jmax, 0, jmax)]
            while stack:
                jl, jr, il, ir = stack.pop()
                if jl > jr:
                    continue
                jm = (jl + jr) // 2
                lo = jm - c
                if lo < il:
                    lo = il
                if lo < 0:
                    lo = 0
                hi = jm
                if hi > ir:
                    hi = ir
                if hi > imax:
                    hi = imax
                best = INF
                bi = lo
                for i in range(lo, hi + 1):
                    val = dp[r + i * v] + pref[jm - i]
                    if val < best:
                        best = val
                        bi = i
                ndp[r + jm * v] = best
                stack.append((jl, jm - 1, il, bi))
                stack.append((jm + 1, jr, bi, ir))
        dp = ndp
        curV = newV
    for x in range(V, -1, -1):
        if dp[x] <= W:
            return x
    return 0

def mitm(cws, cvs, cap0):
    from functools import partial
    m = len(cws)
    half = m // 2
    SH = sum(cvs).bit_length()
    if SH < 40:
        SH = 40
    MASK = (1 << SH) - 1
    def enum(ws_, vs_):
        codes = [0]
        for w, v in zip(ws_, vs_):
            d = (w << SH) | v
            idx = bisect_right(codes, ((cap0 - w) << SH) | MASK)
            shifted = [c + d for c in codes[:idx]]
            merged = []
            app = merged.append
            i = j = 0
            nc = len(codes)
            ns = len(shifted)
            bv = -1
            while i < nc or j < ns:
                if j >= ns or (i < nc and codes[i] <= shifted[j]):
                    c = codes[i]
                    i += 1
                else:
                    c = shifted[j]
                    j += 1
                vv = c & MASK
                if vv > bv:
                    app(c)
                    bv = vv
            codes = merged
        return codes
    left = enum(cws[:half], cvs[:half])
    right = enum(cws[half:], cvs[half:])
    if len(left) > len(right):
        left, right = right, left
    rw = [c >> SH for c in right]
    rv = [c & MASK for c in right]
    idx = list(map(partial(bisect_right, rw), [cap0 - (c >> SH) for c in left]))
    return max((c & MASK) + rv[i - 1] for c, i in zip(left, idx))

def prune_dict(ws, vs, W):
    groups = {}
    get = groups.get
    for w, v in zip(ws, vs):
        lst = get(w)
        if lst is None:
            groups[w] = [v]
        else:
            lst.append(v)
    ow = []
    ov = []
    for w, lst in groups.items():
        lim = W // w
        if len(lst) > lim:
            lst.sort(reverse=True)
            del lst[lim:]
        ow += [w] * len(lst)
        ov += lst
    return ow, ov

def dfs(cws, cvs, cap0, fiv, best, budget):
    m = len(cws)
    cpw = list(accumulate(cws, initial=0))
    cpv = list(accumulate(cvs, initial=0))
    br = bisect_right
    stack = [(0, cap0, fiv)]
    pop = stack.pop
    push = stack.append
    nodes = 0
    last = m - 1
    while stack:
        idx, cap, val = pop()
        nodes += 1
        if nodes > budget:
            return None
        if idx >= last:
            if idx == last and cws[idx] <= cap:
                val += cvs[idx]
            if val > best:
                best = val
            continue
        base = cpw[idx]
        k = br(cpw, base + cap, idx + 1, m + 1) - 1
        whole = cpv[k] - cpv[idx]
        if val + whole > best:
            best = val + whole
        if k >= m:
            continue
        wk = cws[k]
        remk = cap - (cpw[k] - base)
        if (val + whole) * wk + remk * cvs[k] < (best + 1) * wk:
            continue
        push((idx + 1, cap, val))
        wi = cws[idx]
        if wi <= cap:
            push((idx + 1, cap - wi, val + cvs[idx]))
    return best

def solve(ws, vs, W):
    if sum(ws) <= W:
        return sum(vs)
    n0 = len(ws)
    if n0 > 300 and W <= 8192 and n0 * 8 > W:
        buckets = [[] for _ in range(W + 1)]
        for w, v in zip(ws, vs):
            if w <= W and v > 0:
                buckets[w].append(v)
        ws = []
        vs = []
        tw = 0
        tv = 0
        for w in range(1, W + 1):
            lst = buckets[w]
            if not lst:
                continue
            lim = W // w
            if len(lst) > lim:
                lst.sort(reverse=True)
                del lst[lim:]
            ws += [w] * len(lst)
            vs += lst
            tw += w * len(lst)
            tv += sum(lst)
        n = len(ws)
        if n == 0:
            return 0
        if tw <= W:
            return tv
        if n == 1:
            return vs[0]
    else:
        ws2 = []
        vs2 = []
        aw = ws2.append
        av = vs2.append
        tw = 0
        tv = 0
        for w, v in zip(ws, vs):
            if w <= W and v > 0:
                aw(w)
                av(v)
                tw += w
                tv += v
        ws = ws2
        vs = vs2
        n = len(ws)
        if n == 0:
            return 0
        if tw <= W:
            return tv
        if n == 1:
            return vs[0]
        if n <= 24 and W <= 4096 and n * W * (tv.bit_length() + 1) <= 9000:
            return swar_cap(ws, vs, W)
        if n > 600 and W <= 200000 and n > 2 * W:
            ws, vs = prune_dict(ws, vs, W)
            n = len(ws)
            tw = sum(ws)
            tv = sum(vs)
            if tw <= W:
                return tv
            if n == 1:
                return vs[0]
    keys = list(map(truediv, vs, ws))
    order = sorted(range(n), key=keys.__getitem__, reverse=True)
    ws = [ws[i] for i in order]
    vs = [vs[i] for i in order]
    sk = [keys[i] for i in order]
    if not all(a >= b * 1.000000001 for a, b in zip(sk, sk[1:])):
        i = 1
        while i < n:
            if vs[i - 1] * ws[i] < vs[i] * ws[i - 1]:
                ws[i - 1], ws[i] = ws[i], ws[i - 1]
                vs[i - 1], vs[i] = vs[i], vs[i - 1]
                if i > 1:
                    i -= 1
            else:
                i += 1
    pw = list(accumulate(ws, initial=0))
    pv = list(accumulate(vs, initial=0))
    b = bisect_right(pw, W, 1, n + 1) - 1
    wb = ws[b]
    vb = vs[b]
    capb = W - pw[b]
    cap = capb
    val = pv[b]
    best = val
    single = 0
    capA = W - wb
    valA = vb
    for i in range(b):
        wi = ws[i]
        if wi <= capA:
            capA -= wi
            valA += vs[i]
    capB = W - pw[b - 1] - wb
    valB = pv[b - 1] + vb
    for i in range(b + 1, n):
        wi = ws[i]
        vi = vs[i]
        if wi <= capb and vi > single:
            single = vi
        if wi <= cap:
            cap -= wi
            val += vi
        if wi <= capA:
            capA -= wi
            valA += vi
        if wi <= capB:
            capB -= wi
            valB += vi
    if val > best:
        best = val
    if valA > best:
        best = valA
    if capB >= 0 and valB > best:
        best = valB
    if pv[b] + single > best:
        best = pv[b] + single
    mv = max(vs)
    if mv > best:
        best = mv
    znum = pv[b] * wb + capb * vb
    bw_ = (best + 1) * wb
    if znum < bw_:
        return best
    cws = []
    cvs = []
    fiw = 0
    fiv = 0
    for i in range(b):
        wi = ws[i]
        vi = vs[i]
        if znum - (vi * wb - vb * wi) < bw_:
            fiw += wi
            fiv += vi
        else:
            cws.append(wi)
            cvs.append(vi)
    cws.append(wb)
    cvs.append(vb)
    for i in range(b + 1, n):
        wi = ws[i]
        vi = vs[i]
        if znum - (vb * wi - vi * wb) >= bw_:
            cws.append(wi)
            cvs.append(vi)
    if fiv > best:
        best = fiv
    cap0 = W - fiw
    if fiw:
        pairs = [(w, v) for w, v in zip(cws, cvs) if w <= cap0]
        if not pairs:
            return best
        cws = [w for w, v in pairs]
        cvs = [v for w, v in pairs]
    m = len(cws)
    core_tw = sum(cws)
    core_tv = sum(cvs)
    weff = cap0 if cap0 < core_tw else core_tw
    cap_est = m * (weff + 1) * (core_tv.bit_length() + 1) * 0.00067
    val_est = m * (core_tv + 1) * (core_tw.bit_length() + 2) * 0.0007
    groups = None
    dc_est = None
    if core_tv <= 2000000:
        groups = {}
        get = groups.get
        for w, v in zip(cws, cvs):
            lst = get(v)
            if lst is None:
                groups[v] = [w]
            else:
                lst.append(w)
        if len(groups) <= 32 and sum(groups) <= 4096:
            dc_est = len(groups) * core_tv * max(1, core_tv.bit_length()) * 0.09
            if dc_est < val_est:
                val_est = dc_est
    mitm_est = (1 << (m // 2)) * 1.2 if m <= 42 else float("inf")
    dp_est = cap_est
    if val_est < dp_est:
        dp_est = val_est
    if mitm_est < dp_est:
        dp_est = mitm_est
    mitm_route = mitm_est <= cap_est and mitm_est <= val_est
    if not (m >= 55 and dp_est <= 25000) and not (mitm_route and m >= 26 and fiw == 0 and m == n):
        budget = int(dp_est * 0.5 / 0.6)
        if budget < 1500:
            budget = 1500
        elif budget > 150000:
            budget = 150000
        if mitm_est <= cap_est and mitm_est <= val_est and m >= 24 and budget > 1500:
            budget = 1500
        r = dfs(cws, cvs, cap0, fiv, best, budget)
        if r is not None:
            return r
    if mitm_est <= cap_est and mitm_est <= val_est:
        res = mitm(cws, cvs, cap0)
    elif cap_est <= val_est:
        res = swar_cap(cws, cvs, weff)
    elif dc_est is not None and dc_est <= val_est:
        res = valdp_dc(groups, core_tv, cap0)
    else:
        res = swar_val(cws, cvs, cap0)
    tot = fiv + res
    return tot if tot > best else best

def main():
    in_dir = os.environ.get("KNAP_INPUT") or "/input"
    out_dir = os.environ.get("KNAP_OUTPUT") or "/output"
    name = None
    for f in os.listdir(in_dir):
        if f.endswith(".in"):
            name = f
            break
    fd = os.open(os.path.join(in_dir, name), os.O_RDONLY)
    chunks = []
    while True:
        chunk = os.read(fd, 1 << 20)
        if not chunk:
            break
        chunks.append(chunk)
    os.close(fd)
    data = b"".join(chunks)
    nums = None
    if len(data) >= 200000:
        try:
            import json
            nums = json.loads(b"[" + data.replace(b"\n", b",").replace(b" ", b",").rstrip(b",") + b"]")
        except Exception:
            nums = None
    if nums is None:
        nums = list(map(int, data.split()))
    out = []
    app = out.append
    pos = 1
    for _ in range(nums[0] if nums else 0):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        if n == 0 or W == 0:
            app(0)
            pos += 2 * n
            continue
        if n <= 6:
            pairs = [(0, 0)]
            for i in range(n):
                w = nums[pos + 2 * i]
                v = nums[pos + 2 * i + 1]
                if v > 0 and w <= W:
                    pairs += [(pw + w, pv + v) for pw, pv in pairs if pw + w <= W]
            app(max(v for w, v in pairs))
            pos += 2 * n
            continue
        app(solve(nums[pos:pos + 2 * n:2], nums[pos + 1:pos + 2 * n:2], W))
        pos += 2 * n
    os.makedirs(out_dir, exist_ok=True)
    fd = os.open(os.path.join(out_dir, name[:-3] + ".out"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(fd, ("\n".join(map(str, out)) + ("\n" if out else "")).encode())
    os.close(fd)
    os._exit(0)

main()
