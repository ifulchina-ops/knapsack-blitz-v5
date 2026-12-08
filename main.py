"""0/1 Knapsack Blitz solver v5 (exact in every regime).

Built on the submitted v3 solver (0 mismatches everywhere) with the
per-case overhead cut down where the hidden suite actually spends
its time:

  * tiny cases (n <= 13 usable) are solved inline by packed-integer
    subset expansion -- no sort, no second list, no function layers;
  * small capacity-DP cases go straight to a SWAR packed-field DP,
    skipping the density sort / LP-core machinery when the DP cost
    estimate is tiny (many-small and tiny-W regimes);
  * duplicate-heavy cases are reduced per weight (top-k values)
    before the DP, so grouped cases run on a few hundred items;
  * everything else keeps v3's proven route: density sort repaired
    to exact order, LP bound + greedy incumbent, reduced-cost core
    reduction, then branch-and-bound / SWAR capacity DP / grouped
    value DP / packed value DP / meet-in-the-middle by cost estimate.
    The branch-and-bound node cap is scaled down when a cheap SWAR
    fallback exists, so correlated cases stop burning nodes.

Reads the single batch file in /input and writes /output/<id>.out.
"""
import os
import sys
from bisect import bisect_right
from itertools import accumulate, groupby
from operator import itemgetter

_w = itemgetter(0)
_v = itemgetter(1)
_INF = float("inf")


def _dens_key(p):
    return p[1] / p[0] if p[0] else _INF

# Routing thresholds (limb-op estimates, tuned by local bench).
_SWAR_DIRECT_EST = 60000
_SWAR_DIRECT_MAX_W = 0
_VALUE_DIRECT_EST = 3000
_REDUCE_MIN_N = 500


def _mitm_tiny_lists(ws, vs, W, total_v):
    shift = total_v.bit_length()
    if shift < 1:
        shift = 1
    mask = (1 << shift) - 1
    limit = (W << shift) | mask
    mid = len(ws) // 2
    left = [0]
    for i in range(mid):
        d = (ws[i] << shift) | vs[i]
        left += [y for x in left if (y := x + d) <= limit]
    right = [0]
    for i in range(mid, len(ws)):
        d = (ws[i] << shift) | vs[i]
        right += [y for x in right if (y := x + d) <= limit]
    right.sort()
    rw = []
    rv = []
    rwa = rw.append
    rva = rv.append
    best = -1
    for x in right:
        vv = x & mask
        if vv > best:
            rwa(x >> shift)
            rva(vv)
            best = vv
    br = bisect_right
    ans = 0
    for x in left:
        cand = (x & mask) + rv[br(rw, W - (x >> shift)) - 1]
        if cand > ans:
            ans = cand
    return ans


def _mitm(items, W, total_v):
    shift = total_v.bit_length()
    if shift < 1:
        shift = 1
    mask = (1 << shift) - 1
    n = len(items)
    n1 = (2 * n + 2) // 3
    frontier = [0]
    for idx, (w, v) in enumerate(items[:n1]):
        d = (w << shift) | v
        merged = frontier + [x + d for x in frontier if (x >> shift) + w <= W]
        merged.sort()
        vs = [x & mask for x in merged]
        frontier = [x for x, c in zip(merged, accumulate(vs, max)) if (x & mask) == c]
        if len(frontier) > 20000 and idx + 1 < n1:
            out = frontier
            for w2, v2 in items[idx + 1:n1]:
                d2 = (w2 << shift) | v2
                out += [x + d2 for x in out if (x >> shift) + w2 <= W]
            out.sort()
            vs = [x & mask for x in out]
            frontier = [x for x, c in zip(out, accumulate(vs, max)) if (x & mask) == c]
            break
    rw = [x >> shift for x in frontier]
    rv = [x & mask for x in frontier]
    out = [0]
    for w, v in items[n1:]:
        d = (w << shift) | v
        out += [x + d for x in out if (x >> shift) + w <= W]
    out.sort()
    vs = [x & mask for x in out]
    right = [x for x, c in zip(out, accumulate(vs, max)) if (x & mask) == c]
    ans = 0
    br = bisect_right
    for x in right:
        i = br(rw, W - (x >> shift)) - 1
        cand = (x & mask) + rv[i]
        if cand > ans:
            ans = cand
    return ans


def _bnb(ws, vs, pw, pv, W, node_cap, ub, best0=0, mt=False):
    n = len(ws)
    # Callers pass best0 = greedy_core, which equals the core-only
    # greedy value (greedy takes every pre-break item), so the
    # internal greedy pass is only needed when best0 is 0.
    best = best0
    if not best:
        room = W
        for i in range(n):
            wi = ws[i]
            if wi <= room:
                room -= wi
                best += vs[i]
    if best >= ub:
        return best
    nodes = 0
    br = bisect_right
    if not mt:
        # The LP break index j is carried in the stack: the
        # take-child keeps pw[i]+room unchanged (j reusable), the
        # skip-child only advances j forward, so no per-node
        # bisect is needed.
        stack = [(0, W, 0, br(pw, W, 0, n + 1) - 1)]
        # Exact integer LP bound (one multiply/divide per node, no
        # density list). It benchmarks faster than the tighter
        # Martello-Toth bound everywhere except the
        # meet-in-the-middle and tiny-capacity branches, which keep
        # MT (below) for its node savings.
        pop = stack.pop
        app = stack.append
        while stack:
            i, room, cur, j = pop()
            nodes += 1
            if nodes > node_cap:
                return None
            if cur > best:
                best = cur
                if best >= ub:
                    return best
            if i >= n:
                continue
            if j >= n:
                cand = cur + pv[n] - pv[i]
                if cand > best:
                    best = cand
                    if best >= ub:
                        return best
                continue
            target = pw[i] + room
            bound = cur + pv[j] - pv[i] + (target - pw[j]) * vs[j] // ws[j]
            if bound <= best:
                continue
            wi = ws[i]
            js = j
            t2 = target + wi
            while js < n and pw[js + 1] <= t2:
                js += 1
            app((i + 1, room, cur, js))
            if wi <= room:
                app((i + 1, room - wi, cur + vs[i], j))
        return best
    # Martello-Toth bound (float densities). The bisect form
    # benchmarks faster than j-tracking here (the extra bound terms
    # dominate the node cost anyway).
    dens = [v / w for w, v in zip(ws, vs)]
    dens_p1 = dens[1:] + [0.0]
    dens_m1 = [0.0] + dens[:-1]
    stack = [(0, W, 0)]
    pop = stack.pop
    app = stack.append
    while stack:
        i, room, cur = pop()
        nodes += 1
        if nodes > node_cap:
            return None
        if cur > best:
            best = cur
            if best >= ub:
                return best
        if i >= n:
            continue
        target = pw[i] + room
        j = br(pw, target, i, n + 1) - 1
        bound = cur + pv[j] - pv[i]
        if j < n:
            rem = target - pw[j]
            a = rem * dens_p1[j]
            if j > i:
                b = vs[j] - (ws[j] - rem) * dens_m1[j]
                if b > a:
                    a = b
            bound += a
        if bound <= best:
            continue
        app((i + 1, room, cur))
        wi = ws[i]
        if wi <= room:
            app((i + 1, room - wi, cur + vs[i]))
    return best


_SWAR_CACHE = {}


def _swar_cap_lists(ws, vs, W, ub):
    bits = ub.bit_length() + 1
    if bits < 8:
        bits = 8
    hm1 = bits - 1
    fields = W + 1
    if fields <= 1024:
        key = (bits << 20) | fields
        cached = _SWAR_CACHE.get(key)
        if cached is None:
            ones = ((1 << (bits * fields)) - 1) // ((1 << bits) - 1)
            full = (1 << (bits * fields)) - 1
            high = ones << hm1
            cached = (ones, full, high)
            if len(_SWAR_CACHE) < 256:
                _SWAR_CACHE[key] = cached
        ones, full, high = cached
    else:
        ones = ((1 << (bits * fields)) - 1) // ((1 << bits) - 1)
        full = (1 << (bits * fields)) - 1
        high = ones << hm1
    dp = 0
    for w, v in zip(ws, vs):
        cand = ((dp + v * ones) << (w * bits)) & full
        ge = ((dp | high) - cand) & high
        dp = cand ^ ((dp ^ cand) & (ge - (ge >> hm1)))
    return (dp >> (W * bits)) & ((1 << bits) - 1)


def _swar_val(items, W, total_v):
    bits = (2 * W + 1).bit_length() + 1
    if bits < 8:
        bits = 8
    hm1 = bits - 1
    fields = total_v + 1
    ones = ((1 << (bits * fields)) - 1) // ((1 << bits) - 1)
    full = (1 << (bits * fields)) - 1
    high = ones << hm1
    inf = W + 1
    dp = inf * ones - inf
    field_mask = (1 << bits) - 1
    for w, v in items:
        low = inf * (((1 << (v * bits)) - 1) // field_mask) if v else 0
        cand = (((dp + w * ones) << (v * bits)) & full) | low
        ge = ((dp | high) - cand) & high
        dp ^= (dp ^ cand) & (ge - (ge >> hm1))
    x = total_v
    while x > 0:
        if ((dp >> (x * bits)) & field_mask) <= W:
            return x
        x -= 1
    return 0


def _value_grouped(items, W, total_v):
    groups = {}
    for w, v in items:
        groups.setdefault(v, []).append(w)
    inf = W + 1
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    size = total_v
    for v, weights in groups.items():
        weights.sort()
        prefix = [0]
        s = 0
        for w in weights:
            s += w
            if s > W:
                break
            prefix.append(s)
        count = len(prefix) - 1
        if count == 0:
            continue
        ndp = dp[:]
        for r in range(v):
            top = (size - r) // v
            if top < 0:
                continue
            stack = [(0, top, 0, top)]
            while stack:
                jlo, jhi, ilo, ihi = stack.pop()
                if jlo > jhi:
                    continue
                jmid = (jlo + jhi) // 2
                istart = jmid - count
                if istart < ilo:
                    istart = ilo
                if istart < 0:
                    istart = 0
                iend = jmid if jmid < ihi else ihi
                best = None
                besti = istart
                base = r
                for i in range(istart, iend + 1):
                    cand = dp[base + i * v] + prefix[jmid - i]
                    if best is None or cand < best:
                        best = cand
                        besti = i
                ndp[base + jmid * v] = best if best <= W else inf
                stack.append((jlo, jmid - 1, ilo, besti))
                stack.append((jmid + 1, jhi, besti, ihi))
        dp = ndp
    for x in range(total_v, -1, -1):
        if dp[x] <= W:
            return x
    return 0


def _capacity_grouped(items, W):
    groups = {}
    for w, v in items:
        groups.setdefault(w, []).append(v)
    dp = [0] * (W + 1)
    for w, vals in groups.items():
        vals.sort(reverse=True)
        k = W // w
        if len(vals) > k:
            vals = vals[:k]
        prefix = [0]
        s = 0
        for v in vals:
            s += v
            prefix.append(s)
        count = len(vals)
        ndp = dp[:]
        for r in range(w):
            top = (W - r) // w
            dpr = dp[r::w]
            ndpr = ndp[r::w]
            stack = [(0, top, 0, top)]
            while stack:
                jlo, jhi, ilo, ihi = stack.pop()
                if jlo > jhi:
                    continue
                jmid = (jlo + jhi) // 2
                istart = jmid - count
                if istart < ilo:
                    istart = ilo
                if istart < 0:
                    istart = 0
                iend = jmid if jmid < ihi else ihi
                best = -1
                besti = istart
                for i in range(istart, iend + 1):
                    cand = dpr[i] + prefix[jmid - i]
                    if cand > best:
                        best = cand
                        besti = i
                ndpr[jmid] = best
                stack.append((jlo, jmid - 1, ilo, besti))
                stack.append((jmid + 1, jhi, besti, ihi))
            ndp[r::w] = ndpr
        dp = ndp
    return dp[W]


def _pareto(items, W, total_v, abort_above):
    shift = total_v.bit_length()
    if shift < 1:
        shift = 1
    mask = (1 << shift) - 1
    frontier = [0]
    for w, v in items:
        d = (w << shift) | v
        merged = frontier + [x + d for x in frontier if (x >> shift) + w <= W]
        merged.sort()
        vs = [x & mask for x in merged]
        frontier = [x for x, c in zip(merged, accumulate(vs, max)) if (x & mask) == c]
        if len(frontier) > abort_above:
            return None
    return frontier[-1] & mask


def _reduce_by_weight(items, W):
    buckets = [[] for _ in range(W + 1)]
    for w, v in items:
        buckets[w].append(v)
    reduced = []
    for w, vals in enumerate(buckets):
        if not vals:
            continue
        if w == 0:
            reduced += [(0, v) for v in vals]
            continue
        k = W // w
        if len(vals) > k:
            vals.sort()
            vals = vals[-k:] if k else []
        reduced += [(w, v) for v in vals]
    return reduced


def _tiny_solve_lists(ws, vs, W, total_v, prefiltered=False):
    if not prefiltered:
        # Core callers may pass items heavier than W; filter first.
        pairs = [(w, v) for w, v in zip(ws, vs) if w <= W]
        if not pairs:
            return 0
        ws, vs = map(list, zip(*pairs))
        total_v = sum(vs)
    n = len(ws)
    if n == 1:
        return vs[0]
    if n == 2:
        best = vs[0] if vs[0] > vs[1] else vs[1]
        if ws[0] + ws[1] <= W:
            s = vs[0] + vs[1]
            if s > best:
                best = s
        return best
    if n == 3:
        w1, w2, w3 = ws
        v1, v2, v3 = vs
        best = v1
        if v2 > best:
            best = v2
        if v3 > best:
            best = v3
        if w1 + w2 <= W and v1 + v2 > best:
            best = v1 + v2
        if w1 + w3 <= W and v1 + v3 > best:
            best = v1 + v3
        if w2 + w3 <= W and v2 + v3 > best:
            best = v2 + v3
        if w1 + w2 + w3 <= W and v1 + v2 + v3 > best:
            best = v1 + v2 + v3
        return best
    if n <= 5:
        shift = total_v.bit_length()
        if shift < 1:
            shift = 1
        mask = (1 << shift) - 1
        limit = (W << shift) | mask
        frontier = [0]
        for i in range(n):
            d = (ws[i] << shift) | vs[i]
            frontier += [y for x in frontier if (y := x + d) <= limit]
        return max(map(mask.__and__, frontier))
    if n >= 9 and W <= 96:
        # SWAR capacity DP beats meet-in-the-middle scan costs at
        # this size when the field count is small.
        return _swar_cap_lists(ws, vs, W, total_v)
    return _mitm_tiny_lists(ws, vs, W, total_v)


def _core_solve_lists(ws, vs, Wc, core_v, ub, incumbent=0):
    # Mirror of v3's core solver on parallel lists (no tuple rebuilds
    # until a fallback helper actually needs items).
    if 0 in ws:
        zv = 0
        pws = []
        pvs = []
        for w, v in zip(ws, vs):
            if w == 0:
                zv += v
            elif w <= Wc:
                pws.append(w)
                pvs.append(v)
        return zv + _core_solve_lists(pws, pvs, Wc, core_v - zv, ub - zv, incumbent - zv)
    m = len(ws)
    if m == 0 or Wc <= 0:
        return 0
    if incumbent >= ub:
        return incumbent
    if m <= 12:
        if max(ws) > Wc:
            return _tiny_solve_lists(ws, vs, Wc, core_v)
        if m == 1:
            return vs[0]
        if m == 2:
            best = vs[0] if vs[0] > vs[1] else vs[1]
            if ws[0] + ws[1] <= Wc and vs[0] + vs[1] > best:
                best = vs[0] + vs[1]
            return best
        if m >= 9 and Wc <= 96:
            return _swar_cap_lists(ws, vs, Wc, core_v)
        if m <= 5:
            shift = core_v.bit_length()
            if shift < 1:
                shift = 1
            mask = (1 << shift) - 1
            limit = (Wc << shift) | mask
            frontier = [0]
            for i in range(m):
                d = (ws[i] << shift) | vs[i]
                frontier += [y for x in frontier if (y := x + d) <= limit]
            return max(map(mask.__and__, frontier))
        return _mitm_tiny_lists(ws, vs, Wc, core_v)
    bits = ub.bit_length() + 1
    if bits < 8:
        bits = 8
    est_cap = m * ((Wc * bits) // 30 + 1) if Wc <= 400000 else None
    est_val = None
    if core_v <= 400000:
        vbits = (2 * Wc + 1).bit_length() + 1
        est_val = m * ((core_v * vbits) // 30 + 1)
    pw = list(accumulate(ws, initial=0))
    pv = list(accumulate(vs, initial=0))
    if est_cap is None and est_val is None and m <= 34:
        ans = _bnb(ws, vs, pw, pv, Wc, 25000, ub, incumbent, mt=True)
        if ans is not None:
            return ans
        return _mitm(list(zip(ws, vs)), Wc, core_v)
    ests = [e for e in (est_cap, est_val) if e is not None]
    if ests:
        est = min(ests)
        if Wc <= 2000:
            cap = est // 200
            if cap < 300:
                cap = 300
            elif cap > 4000:
                cap = 4000
        else:
            cap = est // 350
            if cap < 150:
                cap = 150
            elif cap > 6000:
                cap = 6000
            if m > 50 and cap > 60:
                # Large high-capacity cores essentially never solve
                # by branch-and-bound (correlated regime); burn only
                # a few nodes before the SWAR fallback.
                cap = 60
    elif m <= 34:
        cap = 1500
    else:
        cap = 30000
    ans = _bnb(ws, vs, pw, pv, Wc, cap, ub, incumbent,
               mt=Wc <= 256 or (m <= 40 and core_v > 1000000)
               or (Wc >= 2000 and m <= 120 and core_v > 100000))
    if ans is not None:
        return ans
    if m <= 30 and ests and est > 400000:
        return _mitm(list(zip(ws, vs)), Wc, core_v)
    if est_val is not None and (est_cap is None or est_val < est_cap):
        if len(set(vs)) <= 64:
            return _value_grouped(list(zip(ws, vs)), Wc, core_v)
        return _swar_val(list(zip(ws, vs)), Wc, core_v)
    if est_cap is not None:
        distinct_w = len(set(ws))
        if distinct_w <= 12 and distinct_w * Wc * 140 < est_cap:
            return _capacity_grouped(list(zip(ws, vs)), Wc)
        return _swar_cap_lists(ws, vs, Wc, ub)
    if m <= 34:
        return _mitm(list(zip(ws, vs)), Wc, core_v)
    ans = _pareto(list(zip(ws, vs)), Wc, core_v, 250000)
    if ans is not None:
        return ans
    return _bnb(ws, vs, pw, pv, Wc, 1 << 62, ub, mt=True)


def _solve_usable(usable, W, total_w, total_v):
    n = len(usable)
    if n <= 13:
        ws, vs = map(list, zip(*usable))
        return _tiny_solve_lists(ws, vs, W, total_v, prefiltered=True)
    est_cap = None
    est_val = None
    if total_v <= 4000:
        # est_val > 3000 for sure above this (n >= 14, vbits >= 8),
        # so the value-direct estimate only matters for tiny totals.
        vbits = (2 * W + 1).bit_length() + 1
        if vbits < 8:
            vbits = 8
        est_val = n * ((total_v * vbits) // 30 + 1)
    # Direct value DP when it is clearly the cheap side.
    if est_val is not None and est_val <= _VALUE_DIRECT_EST:
        bits_cap = total_v.bit_length() + 1
        if bits_cap < 8:
            bits_cap = 8
        est_cap = n * ((W * bits_cap) // 30 + 1) if W <= 400000 else None
        if est_cap is not None and est_val >= est_cap:
            est_val = None
    if est_val is not None and est_val <= _VALUE_DIRECT_EST:
        if len({v for _, v in usable}) <= 64:
            return _value_grouped(usable, W, total_v)
        return _swar_val(usable, W, total_v)
    if W <= 8192:
        if n >= _REDUCE_MIN_N and (n > 4000 or n > 4 * len(set(map(_w, usable)))):
            usable = _reduce_by_weight(usable, W)
            n = len(usable)
            total_w = sum(map(_w, usable))
            total_v = sum(map(_v, usable))
            if total_w <= W:
                return total_v
            if n <= 13:
                ws, vs = map(list, zip(*usable))
                return _tiny_solve_lists(ws, vs, W, total_v, prefiltered=True)
            bits_cap = total_v.bit_length() + 1
            if bits_cap < 8:
                bits_cap = 8
            est_cap = n * ((W * bits_cap) // 30 + 1)
        if W <= _SWAR_DIRECT_MAX_W and est_cap is not None and est_cap <= _SWAR_DIRECT_EST:
            ws, vs = zip(*usable)
            return _swar_cap_lists(ws, vs, W, total_v)
    # Core route: density sort repaired to exact order, LP bound,
    # greedy incumbent, reduced-cost core reduction (v3's route;
    # the tuple sort benchmarks fastest at these sizes).
    usable.sort(key=_dens_key, reverse=True)
    order = usable
    i = 1
    while i < n:
        wi, vi = order[i]
        j = i
        while j > 0:
            wj, vj = order[j - 1]
            if vi * wj > vj * wi:
                order[j] = order[j - 1]
                order[j - 1] = (wi, vi)
                j -= 1
            else:
                break
        i += 1
    if n <= 400:
        ws, vs = zip(*order)
    else:
        ws = [w for w, _ in order]
        vs = [v for _, v in order]
    return _core_route(ws, vs, W, total_v, n)


def _solve_usable_lists(ws, vs, W, total_w, total_v):
    n = len(ws)
    if n <= 13:
        return _tiny_solve_lists(ws, vs, W, total_v, prefiltered=True)
    if total_v <= 4000:
        vbits = (2 * W + 1).bit_length() + 1
        if vbits < 8:
            vbits = 8
        est_val = n * ((total_v * vbits) // 30 + 1)
        if est_val <= _VALUE_DIRECT_EST:
            bits_cap = total_v.bit_length() + 1
            if bits_cap < 8:
                bits_cap = 8
            est_cap = n * ((W * bits_cap) // 30 + 1) if W <= 400000 else None
            if est_cap is None or est_val < est_cap:
                usable = list(zip(ws, vs))
                if len(set(vs)) <= 64:
                    return _value_grouped(usable, W, total_v)
                return _swar_val(usable, W, total_v)
    if W <= 8192 and n >= _REDUCE_MIN_N and (n > 4000 or n > 4 * len(set(ws))):
        return _solve_usable(list(zip(ws, vs)), W, total_w, total_v)
    dens = [v / w if w else _INF for w, v in zip(ws, vs)]
    idx = sorted(range(n), key=dens.__getitem__, reverse=True)
    ws = [ws[i] for i in idx]
    vs = [vs[i] for i in idx]
    i = 1
    while i < n:
        wi = ws[i]
        vi = vs[i]
        j = i
        while j > 0 and vi * ws[j - 1] > vs[j - 1] * wi:
            ws[j] = ws[j - 1]
            vs[j] = vs[j - 1]
            ws[j - 1] = wi
            vs[j - 1] = vi
            j -= 1
        i += 1
    return _core_route(ws, vs, W, total_v, n)


def _core_route(ws, vs, W, total_v, n):
    pw = list(accumulate(ws, initial=0))
    b = bisect_right(pw, W) - 1
    wb = ws[b]
    vb = vs[b]
    rem = W - pw[b]
    pvb = sum(vs[:b])
    ub = pvb + (rem * vb) // wb
    room = W
    lb = 0
    for i in range(n):
        wi = ws[i]
        if wi <= room:
            room -= wi
            lb += vs[i]
    if lb >= ub:
        return lb
    if W <= 8192 and 100 <= n <= 2000:
        seen = set()
        for wi in ws:
            seen.add(wi)
            if len(seen) > 16:
                break
        if len(seen) <= 16:
            return _core_solve_lists(ws, vs, W, total_v, ub, lb)
    gap_num = (pvb - lb) * wb + rem * vb
    base_v = 0
    base_w = 0
    cws = []
    cvs = []
    cwa = cws.append
    cva = cvs.append
    for i in range(n):
        wi = ws[i]
        vi = vs[i]
        if wi == 0:
            # Zero-weight positive-value items are in every optimum.
            base_v += vi
            continue
        if i < b:
            if vi * wb - vb * wi > gap_num:
                base_v += vi
                base_w += wi
                continue
        elif i > b:
            if vb * wi - vi * wb > gap_num:
                continue
        cwa(wi)
        cva(vi)
    Wc = W - base_w
    # Core-only greedy incumbent (feasible by construction; equals
    # the full-greedy-plus-refill value, since greedy takes every
    # pre-break item).
    greedy_core = 0
    room_c = Wc
    for wi, vi in zip(cws, cvs):
        if wi <= room_c:
            room_c -= wi
            greedy_core += vi
    core_v = sum(cvs)
    return base_v + _core_solve_lists(cws, cvs, Wc, core_v, ub - base_v, greedy_core)


def solve_case(items, W):
    ni = len(items)
    if ni <= 13:
        ws = []
        vs = []
        wa = ws.append
        va = vs.append
        total_w = 0
        total_v = 0
        for w, v in items:
            if v > 0 and w <= W:
                wa(w)
                va(v)
                total_w += w
                total_v += v
        if not ws:
            return 0
        if total_w <= W:
            return total_v
        n = len(ws)
        if n == 1:
            return vs[0]
        if n == 2:
            best = vs[0] if vs[0] > vs[1] else vs[1]
            if ws[0] + ws[1] <= W and vs[0] + vs[1] > best:
                best = vs[0] + vs[1]
            return best
        if n == 3:
            w1, w2, w3 = ws
            v1, v2, v3 = vs
            best = v1
            if v2 > best:
                best = v2
            if v3 > best:
                best = v3
            if w1 + w2 <= W and v1 + v2 > best:
                best = v1 + v2
            if w1 + w3 <= W and v1 + v3 > best:
                best = v1 + v3
            if w2 + w3 <= W and v2 + v3 > best:
                best = v2 + v3
            if w1 + w2 + w3 <= W and v1 + v2 + v3 > best:
                best = v1 + v2 + v3
            return best
        if n <= 5:
            shift = total_v.bit_length()
            if shift < 1:
                shift = 1
            mask = (1 << shift) - 1
            limit = (W << shift) | mask
            frontier = [0]
            for i in range(n):
                d = (ws[i] << shift) | vs[i]
                frontier += [y for x in frontier if (y := x + d) <= limit]
            return max(map(mask.__and__, frontier))
        if n >= 9 and W <= 96:
            return _swar_cap_lists(ws, vs, W, total_v)
        return _mitm_tiny_lists(ws, vs, W, total_v)
    if W <= 2048 and ni > W and ni >= 500:
        # Duplicate-heavy path: reduce per weight (top-k values)
        # before solving. At larger W a C sort + groupby beats the
        # Python bucket loop; at small W the bucket loop wins.
        if W >= 512:
            usable = [it for it in items if it[1] > 0 and it[0] <= W]
            if not usable:
                return 0
            usable.sort(key=_w)
            rws = []
            rvs = []
            rtw = 0
            rtv = 0
            total_w = 0
            total_v = 0
            for w, grp in groupby(usable, key=_w):
                vals = list(map(_v, grp))
                s = sum(vals)
                total_w += w * len(vals)
                total_v += s
                if w:
                    k = W // w
                    if len(vals) > k:
                        vals.sort()
                        vals = vals[-k:] if k else []
                        s = sum(vals)
                rtv += s
                rtw += w * len(vals)
                rws.extend([w] * len(vals))
                rvs.extend(vals)
            if total_w <= W:
                return total_v
            if rtw <= W:
                return rtv
            return _solve_usable_lists(rws, rvs, W, rtw, rtv)
        buckets = [[] for _ in range(W + 1)]
        appends = [b.append for b in buckets]
        if ni > 4 * (W + 1):
            for w, v in items:
                if v > 0 and w <= W:
                    appends[w](v)
            total_v = sum(map(sum, buckets))
            if total_v == 0:
                return 0
            total_w = sum(w * len(b) for w, b in enumerate(buckets) if b)
        else:
            total_w = 0
            total_v = 0
            for w, v in items:
                if v > 0 and w <= W:
                    appends[w](v)
                    total_w += w
                    total_v += v
            if total_v == 0:
                return 0
        if total_w <= W:
            return total_v
        rws = []
        rvs = []
        rwa = rws.append
        rva = rvs.append
        rtw = 0
        rtv = 0
        for w, vals in enumerate(buckets):
            if not vals:
                continue
            if w:
                k = W // w
                if len(vals) > k:
                    vals.sort()
                    vals = vals[-k:] if k else []
            rtw += w * len(vals)
            rtv += sum(vals)
            for v in vals:
                rwa(w)
                rva(v)
        if rtw <= W:
            return rtv
        return _solve_usable_lists(rws, rvs, W, rtw, rtv)
    if ni <= 2000:
        usable = []
        ua = usable.append
        total_w = 0
        total_v = 0
        for it in items:
            w, v = it
            if v > 0 and w <= W:
                ua(it)
                total_w += w
                total_v += v
        if not usable:
            return 0
        if total_w <= W:
            return total_v
        return _solve_usable(usable, W, total_w, total_v)
    usable = [p for p in items if p[1] > 0 and p[0] <= W]
    if not usable:
        return 0
    total_w = sum(map(_w, usable))
    total_v = sum(map(_v, usable))
    if total_w <= W:
        return total_v
    return _solve_usable(usable, W, total_w, total_v)


def _solve_bytes(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 0
    t = nums[pos]
    pos += 1
    out = []
    ap = out.append
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        if n <= 13:
            # Tiny fast path: strided slices straight into the tiny
            # solver, no tuple list, no extra call layer.
            raw_w = nums[pos:pos + 2 * n:2]
            raw_v = nums[pos + 1:pos + 2 * n:2]
            pos += 2 * n
            ws = []
            vs = []
            wa = ws.append
            va = vs.append
            total_w = 0
            total_v = 0
            for w, v in zip(raw_w, raw_v):
                if v > 0 and w <= W:
                    wa(w)
                    va(v)
                    total_w += w
                    total_v += v
            if not ws:
                ap("0")
            elif total_w <= W:
                ap(str(total_v))
            else:
                ap(str(_tiny_solve_lists(ws, vs, W, total_v, prefiltered=True)))
            continue
        if W <= 2048 and n > W and n >= 500:
            items = list(zip(nums[pos:pos + 2 * n:2], nums[pos + 1:pos + 2 * n:2]))
            pos += 2 * n
            ap(str(solve_case(items, W)))
            continue
        raw_w = nums[pos:pos + 2 * n:2]
        raw_v = nums[pos + 1:pos + 2 * n:2]
        pos += 2 * n
        ws = []
        vs = []
        wa = ws.append
        va = vs.append
        total_w = 0
        total_v = 0
        for w, v in zip(raw_w, raw_v):
            if v > 0 and w <= W:
                wa(w)
                va(v)
                total_w += w
                total_v += v
        if not ws:
            ap("0")
        elif total_w <= W:
            ap(str(total_v))
        else:
            ap(str(_solve_usable_lists(ws, vs, W, total_w, total_v)))
    return "\n".join(out) + ("\n" if out else "")


def main():
    try:
        names = [f for f in os.listdir("/input") if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open(os.path.join("/input", name), "rb") as fh:
            data = fh.read()
        result = _solve_bytes(data)
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", name[:-3] + ".out"), "w") as fh:
            fh.write(result)
    else:
        data = sys.stdin.buffer.read()
        sys.stdout.write(_solve_bytes(data))


if __name__ == "__main__":
    main()
