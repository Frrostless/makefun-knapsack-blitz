import os

def _sort_eff(items):
    items.sort(key=lambda x: -x[1] / x[0])
    i = 1
    n = len(items)
    while i < n:
        w1, v1 = items[i - 1]
        w2, v2 = items[i]
        if v1 * w2 < v2 * w1:
            items[i - 1] = (w2, v2)
            items[i] = (w1, v1)
            if i > 1:
                i -= 1
        else:
            i += 1
    return items

def _bnb(items, W, budget):
    from _bisect import bisect_right
    items = _sort_eff(items)
    n = len(items)
    ws = [w for w, v in items]
    vs = [v for w, v in items]
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    for i in range(n):
        pw[i + 1] = pw[i] + ws[i]
        pv[i + 1] = pv[i] + vs[i]
    # greedy incumbent
    best = 0
    cap = W
    val = 0
    for i in range(n):
        if ws[i] <= cap:
            cap -= ws[i]
            val += vs[i]
    best = val
    mv = max(vs)
    if mv > best:
        best = mv
    # break item and LP bound numerator
    b = bisect_right(pw, W, 1, n + 1) - 1
    if b >= n:
        return pv[n]
    wb = ws[b]
    vb = vs[b]
    rem = W - pw[b]
    znum = pv[b] * wb + rem * vb  # z_LP * wb
    if znum <= best * wb:
        return best
    # reduced-cost fixing
    fixed_in_w = 0
    fixed_in_v = 0
    core = []
    bw = best * wb
    for i in range(n):
        if i < b:
            # taken in LP: rc*wb = vs[i]*wb - vb*ws[i]
            if znum - (vs[i] * wb - vb * ws[i]) <= bw:
                fixed_in_w += ws[i]
                fixed_in_v += vs[i]
                continue
        elif i > b:
            if znum - (vb * ws[i] - vs[i] * wb) <= bw:
                continue
        core.append((ws[i], vs[i]))
    if fixed_in_v > best:
        best = fixed_in_v
    cap0 = W - fixed_in_w
    # core is already efficiency-sorted
    m = len(core)
    if m == 0:
        return best
    cws = [w for w, v in core]
    cvs = [v for w, v in core]
    cpw = [0] * (m + 1)
    cpv = [0] * (m + 1)
    for i in range(m):
        cpw[i + 1] = cpw[i] + cws[i]
        cpv[i + 1] = cpv[i] + cvs[i]
    nodes = 0
    stack = [(0, cap0, fixed_in_v)]
    while stack:
        idx, cap, val = stack.pop()
        nodes += 1
        if nodes > budget:
            return None
        if idx >= m:
            if val > best:
                best = val
            continue
        base = cpw[idx]
        k = bisect_right(cpw, base + cap, idx + 1, m + 1) - 1
        whole = cpv[k] - cpv[idx]
        if k >= m:
            tot = val + whole
            if tot > best:
                best = tot
            continue
        remk = cap - (cpw[k] - base)
        if (val + whole) * cws[k] + remk * cvs[k] <= best * cws[k]:
            continue
        stack.append((idx + 1, cap, val))
        wi = cws[idx]
        if wi <= cap:
            stack.append((idx + 1, cap - wi, val + cvs[idx]))
    return best

def _swar_cap(items, W):
    sumV = 0
    for w, v in items:
        sumV += v
    L = 32 if sumV < (1 << 31) else 64
    ALL = (1 << (L * (W + 1))) - 1
    ONES = ALL // ((1 << L) - 1)
    HMASK = ONES << (L - 1)
    X = 0
    keep = {}
    for w, v in items:
        km = keep.get(w)
        if km is None:
            km = ALL ^ ((1 << (L * w)) - 1)
            keep[w] = km
        sh = ((X << (L * w)) + v * ONES) & km
        mask = ((X | HMASK) - sh) & HMASK
        full = (mask >> (L - 1) << L) - (mask >> (L - 1))
        X = sh ^ ((X ^ sh) & full)
    return (X >> (L * W)) & ((1 << L) - 1)

def _swar_val(items, W, V):
    L = 64
    ALL = (1 << (L * (V + 1))) - 1
    ONES = ALL // ((1 << L) - 1)
    HMASK = ONES << (L - 1)
    INF = 1 << 57
    X = INF * ONES
    X = X & ~((1 << L) - 1)  # lane0 = 0
    keep = {}
    for w, v in items:
        km = keep.get(v)
        if km is None:
            km = ALL ^ ((1 << (L * v)) - 1)
            keep[v] = km
        sh = ((X << (L * v)) + w * ONES) & km | (X & ~km & ALL)
        # min(X, sh): mask where X <= sh
        mask = ((sh | HMASK) - X) & HMASK
        full = (mask >> (L - 1) << L) - (mask >> (L - 1))
        X = sh ^ ((X ^ sh) & full)
    # find highest lane with value <= W
    t = ((W * ONES) | HMASK) - X
    t &= HMASK
    if t == 0:
        return 0
    return (t.bit_length() - 1) // L

def _mitm(items, W):
    from _bisect import bisect_right
    n = len(items)
    half = n // 2
    def enum(part):
        pairs = [(0, 0)]
        for w, v in part:
            pairs += [(pw + w, pv + v) for pw, pv in pairs if pw + w <= W]
            if len(pairs) > 4096:
                pairs.sort()
                pruned = []
                bv = -1
                for pw, pv in pairs:
                    if pv > bv:
                        pruned.append((pw, pv))
                        bv = pv
                pairs = pruned
        return pairs
    left = enum(items[:half])
    right = enum(items[half:])
    right.sort()
    rw = []
    rv = []
    bv = -1
    for w, v in right:
        if v > bv:
            rw.append(w)
            rv.append(v)
            bv = v
    ans = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        tot = v + rv[i]
        if tot > ans:
            ans = tot
    return ans

def _prune_by_weight(items, W):
    # keep at most W//w items of each weight (most valuable)
    groups = {}
    for w, v in items:
        if w in groups:
            groups[w].append(v)
        else:
            groups[w] = [v]
    out = []
    for w, vs in groups.items():
        lim = W // w
        if len(vs) > lim:
            vs.sort(reverse=True)
            vs = vs[:lim]
        out.extend((w, v) for v in vs)
    return out

def solve_case(items, W):
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    if not usable:
        return 0
    tw = 0
    tv = 0
    for w, v in usable:
        tw += w
        tv += v
    if tw <= W:
        return tv
    n = len(usable)
    if n == 1:
        return usable[0][1]
    Weff = W if W < tw else tw
    if n > 400:
        usable = _prune_by_weight(usable, W)
        n = len(usable)
    # BnB first; budget scaled so a failed BnB wastes little vs DP cost
    cap_cells = n * (Weff + 1)
    budget = cap_cells // 100
    if budget < 8000:
        budget = 8000
    elif budget > 60000:
        budget = 60000
    r = _bnb(list(usable), W, budget)
    if r is not None:
        return r
    # fallback choice
    cap_cost = n * (Weff + 1)
    val_cost = n * (tv + 1)
    if n <= 36:
        return _mitm(usable, W)
    if cap_cost <= val_cost:
        return _swar_cap(usable, Weff)
    return _swar_val(usable, W, tv)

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
    nums = list(map(int, data.split()))
    out = []
    pos = 1
    t = nums[0] if nums else 0
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        items = [(nums[pos + 2 * i], nums[pos + 2 * i + 1]) for i in range(n)]
        pos += 2 * n
        out.append(str(solve_case(items, W)))
    os.makedirs(out_dir, exist_ok=True)
    fd = os.open(os.path.join(out_dir, name[:-3] + ".out"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(fd, ("\n".join(out) + ("\n" if out else "")).encode())
    os.close(fd)
    os._exit(0)

if __name__ == "__main__":
    main()
