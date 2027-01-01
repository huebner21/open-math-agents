# Refit after Huebner #430752. Orientation split and 24-site prism after Francisco Perez #431117.
# Retain the odds denominators, including the two edges meeting the fixed endpoints.
# Revised for K. Huebner, 1 Jan 2027. See also Francisco Perez #430342.
# January 1, 2027, K. Huebner and OpenAI Codex. Refit the odd certificate
# using additional two-hub cuts. Reapply the even and slope tests of #430084.
# Historical attribution follows.
# Modified privately on 1 January 2027 for K. Huebner by OpenAI Codex.
# Signed slope, punctured shells, stronger current comparison. Original attribution below.
# SPDX-License-Identifier: Apache-2.0
# Modified by OpenAI Codex, 30 December 2026, from mikkolaaks0 #415705,
# b04e923d02f77e47bf5b0217913347f09a0273b7. New short_cap and short_step
# use a finite-torus comparison after the prism bound. Original tests retained.
# Changes by mikkolaaks0 with OpenAI Codex from chelindos-eng #415231,
# 49e5efd6d6af04ac081324491eb26a770a3f3e7c. New decorated-prism
# correlation estimate and restricted scalar optimization, section 4.
"""30 December 2026 update by Apkallu Works (chelindos-eng).
Extends K. Hübner #398130 (huebner21-7) by releasing all 8 third-layer corners
(+-1,+-1,+-1) across all 14 O_h x {+-1} extreme-ray orbits (verified to cover
all 256 corner patterns) and all 6 third-layer axial sites (+-3,0,0), while
retaining all 48 residual layer-3 edge-axial bonds exactly and refitting the
360 nonzero even multipliers (subset of the 372 multipliers from #398130) at
slope B0 = 19000000. Raises the certified lower bound from 0.2189100915113876
to 0.2189100916227677 (+1.114e-10). See README.md for proof and attribution.

Original #398130 notice:
28 December update by K. Hübner and OpenAI Codex. Adds the field correction
and an exterior shell comparison inspired by chelindos-eng #375770, keeping
every residual exterior field. Uses the 556 candidate masks of #332587 refitted.
Lower bound for the simple-cubic Ising model. See Lower.md for proof and scope.
Adapted from the preceding lower_shell.py. New in this version are simultaneous
paths through layer four, with and without shell identifications, refitted weights,
recomputed signed graph tables and individual removal tests.
Run with assertions enabled in Python 3.12 and NumPy 2. See LowerRefit.md for
the floating-point arithmetic requirements of the comparison graph contractions.
Adapted from K. Hübner's lower_overlap.py and cubic-ising-bounds b41e978.
Includes the preceding work of magnusbjorklof #324839, huebner21
#302393 and #302430, rongou #296213 and others credited in LowerRefit.md.
"""

if not __debug__:
    raise SystemExit("Assertions required")

import math, hashlib
from collections import Counter
import base64
import json
import lzma
import os
import sys
from collections import defaultdict
from functools import cache
from fractions import Fraction
from itertools import product, permutations


for var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[var] = "1"

import numpy as np

if not __debug__:
    raise RuntimeError("Run with assertions enabled")


def report(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)


def payload(text):
    # Only numerical tables are compressed.
    return lzma.decompress(base64.b85decode("".join(text.split())))


def check(condition):
    if not condition:
        raise ArithmeticError("certificate check failed")


def length(x):
    return sum(map(abs, x))


def diff(x, y):
    return tuple(i - j for i, j in zip(x, y))


def adjacent(x, y):
    return length(diff(x, y)) == 1


def bits(x):
    while x:
        yield (x & -x).bit_length() - 1
        x &= x - 1


def transform(a):
    """Unnormalised Walsh transform on the last dimension, in place."""
    n = 1
    while n < a.shape[-1]:
        blocks = a.reshape(-1, 2, n)
        x, y = blocks[:, 0], blocks[:, 1]
        delta = x - y
        x += y
        y[:] = delta
        n *= 2


def images(p):
    a=np.empty(1<<len(p),dtype=np.int64)
    a[0]=0
    for i, j in enumerate(p):
        a[1<<i:2<<i]=a[:1<<i] | (1 << j)
    return a


B = sorted((p for p in product(range(-2, 3), repeat=3) if length(p) <= 2), key=length)
C, S = B[:7], B[7:]
N = 1 << 18
T = np.arange(N)
UNIT = 1 << 40


def cubic_geometry():
    orbit = T.copy()
    group = []
    for perm in permutations(range(3)):
        for sign in product((-1, 1), repeat=3):
            g = [B.index(tuple(p[i] * s for i, s in zip(perm, sign))) for p in B]
            group.append(g)
            np.minimum(orbit, images([i - 7 for i in g[7:]]), out=orbit)
    return group, orbit


GROUP, ORBIT = cubic_geometry()


def congruent(a, b):
    def shape(points):
        base = min(points)
        return sorted(diff(p, base) for p in points)

    target = shape([B[i] for i in bits(b)])
    return any(shape([B[g[i]] for i in bits(a)]) == target for g in GROUP)


def core_table(num):
    """Walsh transform over core spins, for each representative shell assignment."""
    reps, ix = np.unique(ORBIT, return_inverse=True)
    core = 1 - 2 * (np.arange(128)[:, None] >> np.arange(7) & 1)
    shell = 1 - 2 * (reps[:, None] >> np.arange(18) & 1)
    links = np.array([[int(adjacent(y, x)) for x in C[1:]] for y in S])
    energy = (shell @ links) @ core[:, 1:].T + core[:, 0] * core[:, 1:].sum(1)
    powers = np.array([num**j * UNIT ** (36 - j) for j in range(37)], dtype=object)
    table = powers[(energy + 36) // 2]
    transform(table)
    # g takes a representative shell configuration to an actual one.
    # Apply its inverse to the core observable.
    which = np.full(N, -1, np.int64)
    inv = []
    for j, g in enumerate(GROUP):
        which[images([i - 7 for i in g[7:]])[reps]] = j
        inv.append(images([g.index(i) for i in range(7)]))
    check(which.min() >= 0)
    inv = np.array(inv)
    return reps, ix, which, inv, table


def local(num, terms, parity):
    """Orbit sums of the Walsh coefficients times 128 * N * (num * UNIT)**18.
    Each term is an integer times a spin product on B.
    """
    check(UNIT < num < 2 * UNIT)
    total = sum(abs(k) for _, k in terms)
    check(total < 2**62)
    reps, ix, which, inv, table = core_table(num)
    by_core = {}
    for m, w in terms:
        check(0 <= m < 1 << 25 and m.bit_count() % 2 == parity)
        by_core.setdefault(m & 127, []).append((m >> 7, w))
    values = np.zeros(N, dtype=object)
    for c, row in by_core.items():
        polynomial = np.zeros(N, dtype=np.int64)
        for mask, weight in row:
            sign = 1 - 2 * (np.bitwise_count(T & mask).astype(np.int64) & 1)
            polynomial += weight * sign
        values += polynomial * table[ix, inv[which, c]]
    transform(values)
    out = {}
    for a, v in zip(ORBIT.tolist(), values.tolist()):
        out[a] = out.get(a, 0) + v
    return out, total


from itertools import combinations


def fuse(op, Ps, child, elim):
    # combine two independent factors, averaging over common eliminated coords only
    def add(a, b, S=()):
        AA = op[a][0]
        BB = op[b][0]
        A = set(AA)
        B = set(BB)
        keep = (A | B) - set(S)
        assert set(S) <= (A & B)
        i = len(op)
        if S and len(A | B) >= 11 and A - B and B - A:
            head = sorted(A & B & keep)
            xx = [u for u in AA if u not in B]
            yy = [u for u in BB if u not in A]
            final = head + xx + yy
            ax = [AA.index(u) for u in head + xx + list(S)]
            bx = [BB.index(u) for u in head + yy + list(S)]
            v, w, m, n = map(lambda t: 1 << len(t), [head, S, xx, yy])
            sh = tuple([2] * len(final))

            def f(x, y):
                return np.matmul(
                    x.transpose(ax).reshape(v, m, w),
                    y.transpose(bx).reshape(v, n, w).swapaxes(1, 2),
                ).reshape(sh)
        else:
            if len(A) < len(B):
                a, b = b, a
                AA, BB = BB, AA
                A, B = B, A
            both = AA + [v for v in BB if v not in A]
            ax = tuple(2 if v in A else 1 for v in both)
            bx = tuple(2 if v in B else 1 for v in both)
            tx = tuple(BB.index(v) for v in both if v in B)
            final = [v for v in both if v not in S]
            k = tuple(both.index(v) for v in S)
            if S:

                def f(x, y):
                    return np.sum(x.reshape(ax) * y.transpose(tx).reshape(bx), axis=k)
            else:

                def f(x, y):
                    return x.reshape(ax) * y.transpose(tx).reshape(bx)

        op.append((final, Ps[a] | Ps[b], (a, b), f))
        Ps.append(Ps[a] | Ps[b])
        return i

    def reduce(a, S):
        A = op[a][0]
        axes = tuple(A.index(v) for v in S)
        i = len(op)
        op.append(
            ([v for v in A if v not in S], Ps[a], (a,), lambda x: x.sum(axis=axes))
        )
        Ps.append(Ps[a])
        return i

    ch = set(child)
    E = set(elim)
    while True:
        sets = {a: set(op[a][0]) for a in ch}
        unique = {
            i: [s for s in E & S if not any(s in sets[u] for u in ch - {i})]
            for i, S in sets.items()
        }
        for i, S in unique.items():
            if S:
                E.difference_update(S)
                k = reduce(i, S)
                ch.remove(i)
                ch.add(k)
                sets[k] = sets[i] - set(S)
                del sets[i]
        if len(ch) == 1:
            assert not E
            return next(iter(ch))
        if len(ch) == 2:
            a, b = ch
            return add(a, b, sorted(E))
        candidates = []
        for a, b in combinations(ch, 2):
            A = sets[a]
            B = sets[b]
            shared = (A & B & E) - set().union(*(sets[i] for i in ch - {a, b}))
            candidates.append((len((A | B) - shared), len(A | B), a, b, sorted(shared)))
        _, _, a, b, S = min(candidates)
        E.difference_update(S)
        k = add(a, b, S)
        ch -= {a, b}
        ch.add(k)


def fast(n, m, N, b, R, tape, signs):
    nodes = {
        i + len(b): (ix, [i] if i < n else [])
        for i, (U, V, Q, S, ix) in enumerate(tape)
    }
    # Merge unary elim into pair nodes.
    for i in list(nodes):
        C, T = nodes[i]
        if T and len(C) == 1 and C[0] in nodes and len(nodes[C[0]][1]) < 4:
            D, J = nodes.pop(C[0])
            nodes[i] = D, J + T
    assert len(b) + 18 + sum((1 << len(T)) - 1 for C, T in nodes.values()) <= 3600
    op = []
    ps = []
    for i, (a, c, s) in enumerate(b):
        assert s == 0
        A = sorted(t for t in (a, c) if t < m)
        mask = sum(1 << (t - m) for t in (a, c) if t >= m)
        init = 1 if i < 1499 else 0.5
        arr = tuple(
            np.array(
                [
                    R * init if ((j.bit_count() ^ s ^ h) & 1) == 0 else init
                    for j in range(1 << len(A))
                ]
            ).reshape((2,) * len(A))
            for h in range(2)
        )
        op.append((A, mask, (), arr))
        ps.append(mask)
    lookup = list(range(len(b))) + [None] * (n + 1)
    for i, (C, T) in nodes.items():
        lookup[i] = fuse(op, ps, [lookup[j] for j in C], T)
    root = len(op) - 1
    assert sorted(op[root][0]) == list(range(n, m))

    # Pull each summed spin to the first binary combination which has
    # every bond involving it. This can only shrink scopes.
    plan=op
    op=plan[:len(b)]
    ps=ps[:len(b)]
    normal={}
    dropped=[]
    def redo(i, need):
        AA,_,z,_=plan[i]
        if not z:
            drop=sorted(set(AA)-need)
            if not drop:
                return i
            dropped.extend(drop)
            ix=fuse(op,ps,[i],drop)
            normal[ix]=len(drop)
            return ix
        if len(z)==1:
            return redo(z[0],need)
        l,r=z
        A,B=set(plan[l][0]),set(plan[r][0])
        carry=A&B
        L=redo(l,(A&need)|carry)
        J=redo(r,(B&need)|carry)
        assert set(op[L][0])==((A&need)|carry)
        assert set(op[J][0])==((B&need)|carry)
        drop=sorted(carry-need)
        dropped.extend(drop)
        ix=fuse(op,ps,[L,J],drop[:4])
        normal[ix]=len(drop[:4])
        for a in range(4,len(drop),4):
            chunk=drop[a:a+4]
            ix=fuse(op,ps,[ix],chunk)
            normal[ix]=len(chunk)
        return ix
    root=redo(root,set(range(n,m)))
    assert sorted(dropped)==list(range(n))
    assert max(normal.values())<=4
    assert len(b)+18+sum((1<<k)-1 for k in normal.values())<=3600
    assert max(len(A) for A,P,z,f in op)<=24
    assert root==len(op)-1 and sorted(op[root][0])==list(range(n,m))

    # For each subproduct, identify the negative-edge bits it actually reads.
    differs = 0
    for s in signs:
        differs |= s ^ signs[0]
    dep = [1 << i for i in range(len(b))]
    for _, _, children, _ in op[len(b):]:
        d = 0
        for j in children:
            d |= dep[j]
        dep.append(d)
    assert dep[-1] == (1 << len(b)) - 1
    # With signs fixed, only the pins in the subtree matter. Cache selected subtrees
    # across the inner summation for all distinct assignments up to reversal.
    # A simultaneous spin reversal preserves every edge factor, irrespective
    # of signs, and just reverses each output axis. No extra arithmetic.
    # Planning scores only control storage and traversal. Each tensor
    # still uses exactly its original scalar factors and normalizations.
    cost=[0]*len(op)
    parent=[None]*len(op)
    for i,(A,P,z,f) in enumerate(op):
        if not z:
            continue
        for j in z:parent[j]=i
        U=len(set().union(*(op[j][0] for j in z)))
        sh=min(U-len(op[j][0]) for j in z)
        coeff=4 if len(z)==1 else 10 if sh==0 else 20 if sh==1 else 16 if sh<=3 else 3
        cost[i]=20480+coeff*(1<<U)
    blocks=[]
    for i in range(root):
        if not ps[i] or not cost[i]:continue
        if ps[parent[i]]==ps[i]:
            cost[parent[i]]+=cost[i]
        else:
            blocks.append(i)
    budget=1<<25
    memo={}
    for i in sorted(blocks,key=lambda i:-cost[i]/(1<<len(op[i][0]))):
        exp=len(op[i][0])+ps[i].bit_count()-1
        size=(1<<exp)*len({g & dep[i] for g in signs})
        if size<=budget and ps[i].bit_count()<N-m-1:
            memo[i]={}
            budget-=size
    pins=sorted(range(N-m),key=lambda p:sum(cost[i] for i in blocks if i not in memo and ps[i]&(1<<p)))
    weights = np.empty((len(signs), 1 << len(pins), 1 << (m - n)))
    ids = [op[root][0].index(i) for i in range(n, m)]
    # Cache only where a parent depends on additional pins or signs.
    # Otherwise its cached ancestor avoids the same work.
    more = set()
    varying = ((1 << (N - m)) - 1) ^ (1 << pins[-1])
    for i, (_, P, z, f) in enumerate(op):
        for j in z:
            if z and (((ps[j] ^ P) & varying) or ((dep[j] ^ dep[i]) & differs)):
                more.add(j)
    # Keep one assignment per distinct sign pattern on the subtree.
    saved = [{} for _ in op]
    # Scale intermediate averages exactly after last combination per node.
    norm = [0] * len(op)
    for i,k in normal.items():
        norm[i] = k

    def compute(i):
        _, P, z, f = op[i]
        sign = cur_sign & dep[i]
        key = cur & P
        if not z:
            return f[(key.bit_count() ^ bool(sign)) & 1]
        memory = memo.get(i)
        if memory is not None:
            canon = min(key, key ^ P)
            hit = memory.get((sign, canon))
            if hit is not None:
                return hit if key == canon else hit[(slice(None, None, -1),)*hit.ndim]
        elif i in more:
            hit = saved[i].get(sign)
            if hit is not None and hit[0] == key:
                return hit[1]
        v = f(*(compute(j) for j in z))
        if norm[i]:
            v *= 2.0 ** (-norm[i])
        if memory is not None:
            memory[sign, canon] = v if key == canon else v[(slice(None, None, -1),)*v.ndim]
        elif i in more:
            saved[i][sign] = (key, v)
        return v

    cur = 0
    for it in range(1 << (len(pins) - 1)):
        if it:
            cur ^= 1 << pins[(it & -it).bit_length() - 1]
        for g, cur_sign in enumerate(signs):
            weights[g, cur] = compute(root).transpose(ids).reshape(-1)
            weights[g, -cur - 1] = weights[g, cur, ::-1]
    saved.clear()
    memo.clear()
    return weights


def marginals(order, negatives, keep, pin, perm, omitted, R):
    order = [tuple(x) for x in order]
    n = len(order)
    assert 0 < keep < N and 0 < pin <= keep and keep & pin == pin
    assert n <= 1000 and sorted(perm) == list(range(n))
    assert all(
        len(x) == 3 and length(x) >= 2 and all(type(z) is int for z in x) for x in order
    )
    assert all(neg >= 0 and omitted >= 0 and neg & omitted == 0 for neg in negatives)
    signs = [0 for _ in negatives]
    bit = 0
    marks = [order.index(S[t]) for t in bits(keep)]
    pins = [order.index(S[t]) for t in bits(pin)]
    live = [i for i in marks if i not in pins][::-1]
    elim = [i for i in perm if i not in marks]
    rank = {v: i for i, v in enumerate(elim + live + pins)}
    end = len(elim)
    count = end + len(live)
    bonds, used = [], set()
    ratio = R / UNIT
    assert int(ratio * UNIT) == R and UNIT < R < 2 * UNIT and R**3 < 4 * UNIT**3
    for i, x in enumerate(order):
        for j, y in enumerate(order[:i]):
            if adjacent(x, y):
                if not omitted & 1:
                    key = tuple(sorted((x, y)))
                    assert key not in used
                    used.add(key)
                    a, b = sorted((rank[i], rank[j]))
                    for j0, neg in enumerate(negatives):
                        signs[j0] |= ((neg >> bit) & 1) << len(bonds)
                    bonds.append((a, b, 0))
                bit += 1
                omitted >>= 1
    assert omitted == 0 and all(neg >> bit == 0 for neg in negatives) and len(bonds) <= 2250
    q = [[] for _ in range(end + 1)]
    scopes = []
    for i, (a, b, _) in enumerate(bonds):
        q[min(a, end)].append(i)
        scopes.append({v for v in (a, b) if v < count})
    tape = []
    for i, ch in enumerate(q):
        U = set().union(*(scopes[v] for v in ch))
        assert len(U) <= 24
        tape.append((None, None, None, None, ch))
        if i < end:
            assert min(U) == i
            V = U - {i}
            q[min(V | {end})].append(len(scopes))
            scopes.append(V)
        else:
            assert sorted(U) == list(range(end, count))
    for raw in fast(end, count, n, bonds, ratio, tape, signs):
        yield moments(raw, marks, live, pins, keep)


def moments(raw, marks, live, pins, keep):
    weights = np.full(1 << len(marks), np.nan)
    dest = images([marks.index(x) for x in reversed(live)])
    offset = images([marks.index(x) for x in pins])
    weights[offset[:, None] + dest[None, :]] = raw
    assert np.isfinite(weights).all() and (weights > 0).all()
    transform(weights)
    return {
        int(i): math.floor(SCALE * (float(w) / float(weights[0])))
        for i, w in zip(images(list(bits(keep))), weights, strict=True)
        if int(i).bit_count() % 2 == 0
    }


def row_hash(items):
    data = "".join(f"{a} {b}\n" for a, b in sorted(items.items()))
    return hashlib.sha256(data.encode()).hexdigest()


def reflection(e, v):
    x, y, z = v
    if e == 0:
        return x, (-x, y, z)
    if e == 1:
        return x - y, (y, x, z)
    if e == 2:
        return 1 - 2 * x, (1 - x, y, z)
    if e == 3:
        return 1 - x, (2 - x, y, z)
    assert e == 4
    return 1 - x + y, (1 + y, x - 1, z)


def expand(entries):
    """Return additions to the full-lattice polynomial and raw shell penalty."""
    full, shell = Counter(), Counter()
    types = Counter()
    for e, a, s, w in entries:
        assert all(type(j) is int for j in (e, a, s, w))
        assert e in range(5) and w > 0
        sites = S if e < 2 else B
        assert 0 < a < (1 << len(sites)) and a.bit_count() % 2 == 1
        pairs = []
        for i, v in enumerate(sites):
            side, r = reflection(e, v)
            assert not (a >> i & 1) or side >= 0
            assert reflection(e, r) == (-side, v)
            if side > 0 and r in sites:
                pairs.append((1 << i) | (1 << sites.index(r)))
        assert len(pairs) == [5, 7, 6, 1, 3][e]
        assert 0 <= s < 1 << len(pairs)
        types[e] += 1
        for f in range(1 << len(pairs)):
            b = a
            for i, pair in enumerate(pairs):
                if (f >> i) & 1:
                    b ^= pair
            weight = -w if (f & s).bit_count() % 2 else w
            if e < 2:
                shell[int(ORBIT[b])] += weight
            else:
                full[b] -= weight
    report("reflection rows", sorted(types.items()))
    return [(b, w) for b, w in full.items() if w], shell


def accelerate():
    signs = np.where(np.bitwise_count(np.arange(N)) & 1, -1, 1)
    reps, ids = np.unique(ORBIT, return_inverse=True)
    assert np.max(np.bincount(ids)) <= 48
    pos = np.flatnonzero([int(a).bit_count() & 1 for a in reps])
    assert len(pos) == 3220

    @cache
    def subsets(q):
        x = np.zeros(1 << q.bit_count(), dtype=np.int32)
        for k, b in enumerate(bits(q)):
            x[1 << k : 2 << k] = x[: 1 << k] | (1 << b)
        return x[signs[x] > 0]

    def compare_rows(moment, keep, tests, penalty):
        assert moment[0] == SCALE and ERROR < 1 << 29
        assert len(moment) == 1 << (keep.bit_count() - 1)
        assert all(
            0 <= f < N
            and (keep & f) == f
            and f.bit_count() % 2 == 0
            and abs(w) <= 2**61
            for f, w in moment.items()
        )
        vals = np.zeros(N, dtype=np.int64)
        vals[list(moment)] = list(moment.values())
        total = np.zeros(len(reps), dtype=object)
        for a, q, v, w in tests:
            assert (
                0 < a < N
                and a.bit_count() % 2 == 1
                and 0 <= q < N
                and q & keep == q
                and v & q == v
                and w > 0
            )
            f = subsets(q)
            vals1 = signs[f & v] * vals[f] + (f != 0) * ERROR
            # At most 48 inputs contribute to each orbit. High and low limbs
            # have magnitude below 2^33, so either sum has size below 2^39.
            orbit = ids[a ^ f]
            hi = np.zeros(len(reps), dtype=np.int64)
            lo = np.zeros(len(reps), dtype=np.int64)
            np.add.at(hi, orbit, vals1 >> 30)
            np.add.at(lo, orbit, vals1 & ((1 << 30) - 1))
            total += w * ((hi.astype(object) << 30) + lo)
        for i in pos:
            penalty[int(reps[i])] += int(total[i])

    return compare_rows


SCALE = 2**60
ERROR = 2**21
Q = Fraction


def verify_lower(data, path_coefficients):
    P, M, equations, folds, systems = data
    assert sys.float_info.radix == 2 and sys.float_info.mant_dig == 53
    assert sys.float_info.rounds == 1 and np.finfo(np.float64).nmant == 52
    delta = Q(3600, 2**52 - 3600)
    assert 2 * delta / (1 - delta) + Q(1, 2**51) + Q(1, SCALE) < Q(ERROR, SCALE)
    U = UNIT
    assert M > 0 and U < P < 2 * U
    terms = [(1, -M)]
    for a, b, w in equations:
        assert (
            0 < a < 1 << 25
            and 0 < b < 1 << 25
            and congruent(a, b)
            and a.bit_count() % 2 == 1
        )
        terms.extend([(b, w), (a, -w)])
    extra, shell = expand(folds)
    poly, total = local(P, terms + extra, 1)
    den = 128 * N * (P * U) ** 18
    penalty = {a: 0 for a in poly if a.bit_count() % 2}
    assert len(penalty) == 3220
    for a, w in shell.items():
        penalty[a] += SCALE * w
    for i, k in path_coefficients.items():
        # Round upwards before subtracting the path penalty.
        penalty[i] += -((-k * SCALE) // Q0)
    compare = accelerate()
    # Group only graphs whose full input except for bond signs and comparison tests agrees.
    batches = {}
    for j, (order, neg, keep, pin, perm, skip, R, tests) in enumerate(systems):
        key = tuple(map(tuple, order)), keep, pin, tuple(perm), skip, R
        batches.setdefault(key, []).append((j, neg, tests))
    for (order, keep, pin, perm, skip, R), group in batches.items():
        negatives = [neg for _,neg,_ in group]
        results = marginals(order, negatives, keep, pin, perm, skip, R)
        for (j, neg, tests), moment in zip(group, results, strict=True):
            compare(moment, keep, tests, penalty)
            report("graph", j, "sites", len(order), "rows", len(tests), flush=True)
    res = {a: SCALE * poly[a] - den * v for a, v in penalty.items()}
    D = (
        sum(-v * a.bit_count() for a, v in res.items() if v < 0) + den * SCALE - 1
    ) // (den * SCALE)
    report("P", P, "M", M, "D", D, "residual", row_hash(res), flush=True)
    assert D == 0  # essential in the field argument
    t = Q(P - U, P + U)
    val = sum(t**j / j for j in range(1, 24, 2))
    ans = math.floor(val * 10**16)
    assert 10**15 < ans < 10**16 and Q(ans, 10**16) < val
    return "0." + str(ans)


def mirror(x, m):
    i, j, k = x
    return (j, i, k) if m else (-i, j, k)


def sign(x, m):
    return x[0] - m * x[1]


def distance(x, y):
    return sum(abs(a - b) for a, b in zip(x, y))


def geometry(m):
    from itertools import product

    reps = [j for j, x in enumerate(S) if sign(x, m) > 0]
    mates = [S.index(mirror(S[j], m)) for j in reps]
    assert len(reps) == (5, 7)[m]
    bridges = []
    for z in product(range(-3, 4), repeat=3):
        if sum(map(abs, z)) != 3 or sign(z, m) != 0:
            continue
        adj = [j for j, x in enumerate(S) if distance(x, z) == 1 and sign(x, m) >= 0]
        if len(adj) != 2:
            continue
        assert sum(j in reps for j in adj) == m
        flag = sum(1 << reps.index(j) for j in adj if j in reps)
        bridges.append((sum(1 << j for j in adj), flag))
    assert len(bridges) == (8, 4)[m]
    return reps, mates, bridges


# Only integer numerical data. No executable expressions.
WITNESS = """
{Wp48S^xk9=GL@E0stWa8~^|S5YJf5<^^c*09^nrj6&lffPM_u7&qu$xDjEy;J*eU`TIPTJ5HJ~pA1hS3$oq~+od2xHbeIl4P>ZrwrgmPyMacZaWcYDfHiC(
S~FbK*2edII-cGsC0u|B=&4aLIF0ZVqiSs2fP;R&XDaHQ9oMBd=5gH*?M#HecK`oX<pf-P+#J#bV4>6Gs|s>gMnYO5CP{QkwpnSlPx;2?uKt+~Gw*y#(=yAw
eR~=yox%JwMXa&*ReuWWwJw=<z%o@7)7Rx9fVxBpL*-Gtk{(cj$2=42TCQzIU2X7-d@gD#Q`45>@B|AF%s}lcf@CFL`#EbYy6FP6kXX8J*ujN7qjke?|6Llr
H?X8CKPm5fdc;oN{!M>frlHC$Mqnx>sTI-2V?)qQr^#@*Po0TCtf<dxk{V#8ZRkpmkiTHke(X5>S;Zndr1cjB6Kut<(6t2FICksDOl--u{>p}3vHT;?pjJ|a
3vr<T0x6RBbcTIGsgz;}oJW{6S`ge2WdH~Zt<P}*w_<&uCPH%M3RDWp^YmFX=LtP-iR-(&BL3M227o*kl4Z!)MPq|^#TH}a@xA8;>ggJXE}{UocEDk5GIA2(
)E?o`Y`_Hn;b=?-3L)BF<pk!?(l9iOqVWVB|B>_ql%_F(hszuAJE^?8r<>6+8?zpuBV2vrXPYg}LOaU}*Yy>qlJXh4{qHj^Wp9~HVQ0Q{2~H|WQZ^0mw-b23
xZnS7G(-?7xtRP-5+B69#B#dNw@;5g<xjrP+TS7t<$JpWmI2uAoxoPlZhl>LgA?w5R2pOqL_!LqCH(99G>v*DA6U0)LCoQRmBFg-<FP{ZiQl4lJ>7Eb#Bx)(
s~i8UhUIDLxx>w9=ShRm;ULeu2bZYVJn5B-j-$A00N-By{6-Zr*d<)DPyy3BJx@8_2kodHyus7=sk}lAh_zFkt$=~t{sY+|lVF@|7|w06#yUB3%{w5XIH^8{
p9A;z)kz^K*ceEpI-=a@BCOrcLD2GJ#HMY>)7bI=>jE`17uYQ>i@x}89CxdcX^uI|+ERK)3DTKM5I@Qe@37mSg0SmN`3-%dBPCSqwlEd_MJKucx7{%ueIM4%
fkO=`gX^d4a!-eDBH<SHU<&GLq_toX#`%QEQ`=NOFIk+S!}t%Ez*^VkW$wIyL@H-K^YXgwku~hJx^(R@gW7}pBTYc_fO+oxA2_lElvS3%_-Kpq*{xgQXaEuI
c;O+7PhY+kW#mPLj{85G!Bbz~bJvKt<sZIq2yAiqBazElHbbjDvwGrCHO)|T*Ixvzjw5apO8Qiw#9D~_flpzn=WQU&ocbCq$A_;SSzoX(u~Wz2^z@6~!B=yK
LzWSXqd3DHl@HbInss;>+siG}!PT_Z4x*UwoQdw%UQv8ukv)J|znqGAf~26@vs0-VupkPgl~ih3kG%ilgIH|2Dr5DopQH406wNMr$<D$FA<(R#u#N<!@NiB#
)f#VR*WK+9*pHYE!8l2uy|&GXeU)W?MaTw}IT9JhO2J8aodz!zcAU`l#?h_14z1&&4t(syBNi+^Q^`W}a;A>{9z+Ltfe09jZTJ2UU+@cYMzhCS>h!E4g^DV)
I(0oZD>A=G^@#6yNninWscuf?(#ZEvSrfO!DIcvSVF?vZ6!n{j1ofRBhb6FRdaW|gXS>3EY>uioL}vkcUL^N3{K;fMR+?hjh6Aso$u*?V<b!>=M0RUx-`3={
zc#8sW1|;~#^y~A?Vqg7Poq@226X2a`rXGHzV#CjCPf&{r#O}W;IkQg8|t1vrTxs(q?C^MhlqaA8yTH^Q%UxI2b{;O$k$(CXw#KV>-(mC(ufipHo0mho@bLH
UdNLo>~CP>?KzT1DT0tp&6w6$!K?JS=4WK!?qC0$w}<epL*ty7BLnTCvo8kxbn(umG-a-Sot#(YiW!(XicAAc)bQfQTicryF5)s@4>cmZu}3hJvYxaFzF@nX
`NV*yjhcEKp6aXm$fD`{A3lO-O3n_%b|f;Dd=}a!_$gJ^f&T!ErQze(s_9eH!{)h9U7$KI6qB4i9NQJyek;+XNU~r`-8xrBV^j?}VauJ6<T~6gp0geO(7^Rf
+I1^m2qBvLSM?M8^g5>ae~y&cLSR}jBo(M00D({V)?mo$Dq*X-FJ^F5ASj{Q={wRylT1tiLDq8G%GIsaJn}|HEP{Gp&nmY(%>m&T#9=Y?TSQlBg5H6_)lEZB
k;g*8K|8Ak1})dCrkG)9;ILr9XQXUwHHUGAni93b2;{Wl_q&hf98)gvHy%O5fa8q$B>r#*Xo|o!S-Rv;!|bGiO9w%cuDc1{AV7aa?%Z8#;i1pNr8i3PyuUa!
BF`&?!swEN9k;Ca+E3h`9n##5Ut?6+NS?j3-VR_OsW2F)(Kq#f6JKT2zDD|aP!57?=+IjwMWxcVnZsVqt)DfXhriWdJC{v(#Ms6((aChn%-*Nmf9suUT(U?n
Ez7BugR}z~2p!D@AJn`F9Tg#2aO4+9_cuiSmhHmNdte7xSjuV)e-{vbVz_)@T8TWEz>((f<y;(ffU=-i;bI?<NR4G|vE&7Y$iu1E54(F*KgQ?Bd-J3i=E=13
CA-$i?IH}@j&0GQYa;CsV)e(*Pr^D-zCsl3wY~Z&pGZZ_t#VGr8>#_jz*~y0VxocRu$4teoA@!^W4CEQi+emrwBwa^jIwUBSlhhIa_;@>6KhNzZ{eoNC}M&W
4GqXo5^(JGmH!Z31Cz7C?mSJ-a&amoD{qC>wrRCsthRljAEfg9FG=p5cs@n^RS?-tQK3((bt0;Q`~0n@bto}(v{yrP&v1Ntz4vm=Q#S{`&MWk$GBhk?msdVI
JRA5kG6oOr!`+qVFLE!w*58S$jkANE5AYV_@o-u)R@cAQU7pB}B=c)0&~D!W@jl&I*ujAoX&~oBH%!wtl&Xt6jaOV$oPR3$bKcGXd4<M%%$RF1l5S&n;}O?Z
IU?m#l-nvK@w_TPO#g^#*G?o}adYAuUGO_7;lenj#JblG??V7D9W)ODkqX)Fv?sdYp7^z;p<o|XwvM-`K}@6QXg~P{PJ2)L9NU{r$rnI-?75J_y$(mJQa)#J
U|eJlB3)&MD~t^^#fo}nLHFfXOkaxW=qf^73ihc)KAeyIK75r}`tCAEh5%I;!%&yWW-=8WBwMK+TF|=HY!T4&0U(Z8GM`q!*qHqrq{SNns}$M9Q=r^JvyFL;
7?qx`ejpEe+{R+Kk00&JGO7L+-h(hjOO4VcEAIrSd6(JVohBu~{-h7ZlI6BHgOmgvgV|-;^RW?_uVWN}0uJnk9k;OxS3hhCn#bYY(t4a*D01Fe$(K>A@1eya
e!Q?9A;<;$_NrWkUgO--S5w{z9*?aazrckdJ3ckt8A37Sf7MUbeP`rB;*3Ad{^4!U<4v_0jJ?vWATY|^>OSOE%0E2zR8h=2x%H3nuhEErO$d?6qqmmA2*O>|
_-&!8ASWJ-(`|V0qMDX%AbD6aT2o8MN8eDceYB)uhmWzuGYCNCE+FL4;Of-)l2iu+P1cL=Z`(s!6M$r(0SC~p>Jcts(3B%F67l#QQCh$gys`rcyq#rMKT{8@
I&8%J9Jmc^A_Z)jooy)wTLa1qfr+~2VM1_#lumtuqw+dKw!S_Rad>MNPjl#HpWUJV8#%5J(&cL+66rf4keMVF?0I7PL6quwlfXj_YiRu?z9W1?NOH!Eh_vU(
XNUw*)>4}p$axn;;(_|BktwSKJ{5QIVl?49cX2%ssBLhGN}gF1mXj9NjVeF-{F*NxH=N<}2D{9>aFIrxn>sZOxEALO9grD|?^*oyvNgGRoF))u4SE2m(~`8u
@cG%ntWQR3h{t#^<hl{aQ)NSkT{NbtKykUQ#deqfRj)0)MSoL-+q%@8YzxQvrRa^Gu-`g>m8eNYBfur1&kL$HS+l_22n{eJdd#<vmmsIxw3e^Ai>Tk^6w3bC
`r+(>m{+J+fn%2bB*hQcz>71=_!))KBEhP)#BBei5MS#2<6htL7EB~)6?41p#zIyhP=#%x_an(TC2{S01J^=>xwAi*oD`o*?2yHf4siREF&F&HRoDYKGLs)q
b<p20hz~CO&sKUc=!w$abC5C!qygsIh=kDdN_{nYT=o!KCwRY8<-Xi_o}`~~X8E-DzGFQV4>z~TQfO)}Mb5Wm0wU@M#>fu1caFIOd|_@HOu9e)d-be?SSmkN
Tsn)iqN2P~!b%-)r!u)0c%^1neFV@(ny-a_G4>7uX*BIJP0jaHQF35yPeZgqi<6%xg$Qa^ABecb#`5@j`P9N+_)v&!!^nTmLhkMc#cNsJqd;LV!sQ@_)82^+
y9mz{W)oV%x%K$D%OU#|cJXFdl%RL0FId1KD`8)olZ4MiZS(7|MDNwvuXed;!W$|5e3n9Np6P%tvcJp|&cI+n^YZd_xJ+*Wf+RkM?CYz+%PFiS9vx$hMv1Nn
-M`=`;uzV@OxTnDOA6cQT_w>r*i}ZMe+Aa<%{NJ^((UOnvUXN9jOS9I7kI<c2G+u1sMIh-3@mky%LFbMS{Vg~4NFgPk=Z76xJg7u`)m3hmt;S`?kvtNo_)Iv
+<PEhPXX{ijBhTRpxTO`@AOzh?3Ky`Z+<$$yh?39-DS`PHdo9Z%GoFvTBR?UNIRh9U|+E(6)6Y0>(<zhrxPglobFy0xdP>_&mtguRI5(@9^RMWb1vH6{x0$@
SfBXZM-g|&_gNVnVp8lU6Kv)Y)qr%!ihf&Y!U%=-O{e97O~-7O()?VHAD^^z(yJGpG35jcWzE^!8_mtPR945~JFU7SJ;LpTFr+`>LXX8evbm>n!NE?5XY-Ef
sC~yoA=o^uZ4U023g@Wh3ShZ*6hi1#3|gm&=!2S4N|Xxy>YN=byZY@>9AWPwMD+l#a)gSi<o~r15&$wDg<_L2=YdqpSKpXFbcH03<MNQI{+6d@{6GfQhvw)~
GF5zb_6@UEqA#=VaRb{kizIY%zN`wB%<YQsV9sp!nYY+*%|Pz|xsbw?5v5f#-nkTLtHnau9`#q113n^<!@`p6<T<oSZ~#wtRi25(ywZn`Dlwz5M0%E;4ab>c
gu9dH4J{$6oD)tAbq?u>W<{_1MP-H3VVL=dC<ZJ#qSXQpky%NaPENMyaV(W7Cw4m_Q^kF_rar=$NW^M7O8IP7XPL3^)X$6FGA?d_0*&BCs|&{YLcbHc0|-{y
)U@vC#GwLNjSq%FV)zkFKW*>k+UhuwU}vS220P14!9Npeoz0nT4J7xvq2Bz7`lotJjX;G?3NF^b2%fCva%)*D20qO{(YT1jk9ju0gasK?3`fj=Qb9q#rv)FS
wA_ut=lWzP3^HL#MjcRREAGdWHHeaHJ)cE1d@1E*2ka6SMc?hn_}JZ|?iyCIx>}jZAD4ScPK~VnCSO15fJddL^pJ?1rS4sjz;f_wGf$lozsUK8&y+8(htt5t
t8w<U7`@CPE8mVooHP8laXSarz<=HILVlWU5CHg`4m2jSk-Uh<71sD2O=G^ta~h`_wwts4s}d7|mxw9J2uS4g8HA^j*|DMb8lv-U(%I%a(iSt2J1hxI9^Ek&
Ytwt(r+!R`=m7I9@pqm^(-YGu)Z3>GsEt7KbUCGkK}rS^_%I+?Z$v|{ayXj+7a%_46y(f)YP|V77&WqTB*VaLof@)>w&huUxviGU*s2Zrp#YXa)Do1bJ%CF!
FQ%4r!=C~x_q5EtN)1J(>!WuqkacF0Xbt6>Py26;XAD>hWZ{bbVfl^bLfKA*3xW46S@gREnQ9&>g$W~Z7an~ud*rWKa2%QiFVP?K^}Qb^9c#8tZS%ddHy=s)
ZbY^|A$bo}GZRzF-ogT*+OAk3GJ&grwR>?HI7gxCu-U(I`<r&WSVAsI+FSRmC-1U&!kwtcjg|LUM_ni`SujB3Z{aG_M1h|XUS+D=L4eZqLR$x@S5JD`Bc&lP
M9|wQk~W)A3h{UjC`$)4pwlt+zcdsS2nQK&#FLTNe<1&QkC{=rI(;4)tnn?x>}exjNUP-VV{DzKp=_V+06aq^Q|j2ih-*Z1r1!2a`=Qn!@ub}k56V$(v~93b
67>~>`siy@@&vRYOzDWNwV=qT1kGc;Sg%>)4<x=w_s12q?XvK&i~Xqltuo^lgGDC*B<Sd2EeI%;sD5gm1_22V4%ZB(1({vdyY*`^>^RZg72f3_Pdaq5%%Ux=
!&|e1=ug?kV@H0u4j}{F+4=6++cF|m3C~kUU`5Y}Wd<J`juHtPV%KwpW?u3hmQpmq9nqDLi0m*7l&BUpfoi>6p?)smaIAARHEjvz=uo4*0=4l>dbQ0}%5U$6
FK4&G?YUQY0XQ7sxG}dn+3M&`tU;mTa;JIse}ZW#bY74iQy1=bRsYLflF#v<J@pNFDdOKAE?Of_mxiMa$sfmeu=6{TV7)}uR72D~dxI0e#O!PA?_@3_gfbr<
VSf`vZ#p}OUX#u;5Sj#b%$Wqa!UO-aH%=gx=Yq1g?z(ByFOzrQq^=@vN^l4IAYo&pEU8u}3l<bz7z>q?8Cy6^Z;<@|Lgg+t5U~e*Bd1D^A?_96!l#AToz_}i
_-N41;hlA-Fp^k@Dkpa?+|2y)_G4m`q_PeO3`OjVc*>Fq8Df6G5flT!MimhCqwTYV3o;y{WH;ML;ud>XQz>{};k!^p?mwMa$`ALp%+PUzOYU0-+wCm&SV!Y1
>8<bIRle}KEzRlZhG8QERU=8}gF>x^JMv^lNXsju3#V=4(aKjrHAb&cM@5kG76^_`oN*VaT*@uCt>OOwG`2@|_YFr?$Dq{0pCuP#(n%As#{W#MilfvEeP}bn
RyQVz!}w05aR{RT>B_=fA6o!umdLz+5hWsBEyf2$WRTBwgp>U$isDp5jS>m-*D0t;txV#>79ruWCb%_h-nxGq8duF$;xNT~m>?saQPCzdrqinY$fSOe>P7Sr
k)e1e#3CL$Ad$`t5K<qP8>y#izSjSPs)$wTJm)A&LX_BF<At#W;1?e2P(xwP&XE8u2g>`|+NCcE7;i08eSA4av=Z@%;GVbEH^ij<pUK*M=X5-P82q1OHS|7(
^6M+|SJN%evYY^@y=8WdTu_t(56!MVBrl}`jHUCjaWuf!peER;R)K4%my}sn-UFY4MiiyK_7s`IFr8ESswhMY3w%4!&I?^Rw=gu!r@MpmprPhDonzGF&;a)(
2Yj(#bigNDpCGJ<gVyp#SWyawsC4FJ_0C7=8xUKfS9%g}uT_HY%ISFXCwwi*lpSH1454MvG65HxysNB<itt1Rc8hqKlzD|jgETyoAfCq&4D0;?I@Ub)!F8BH
Ok|PQ^|wvP+!mz2T$FocRQMo9S8mB7>P0i>Q-xXGWX3@H2V)<o97tj(W5UiNM{<;|qZrTq)pa0?yW3QdDp>!u!7xIxm|1JRREb;L&985-tM`kUV)?5(;^ii=
Bido;nL*x;R`?C7%a;!0MWHiDU<fhzAYQ_ThbDNG$7z32JH8W-!(^MAPSc6Leykqfd8Q{+AmBUBRks;G-|O9dS6+Lzm8{hc05FWKjj`AOK!s%rI)>kYzMJ{^
CXbq|#u`@CwLN2zx%@^w$vQ(nk=>V|GsBrlU~x$iOR<tYV|NMp6c}M2<E~eLWB1F<TtBhfEUZKfI*+_at;c5{`n3`F;nNX-C|)PlO3*H_Yu%v826H8GA%Kr_
M$(e_05POgn?{|p&B$cM3NgZeh|kkL{`pUb{bitO=0uffh6?v2rDmxQ+^{rs#n4~s%ftF`fr{*TxxE=O@rOuSW04HBnllGmq`fiv&i32crZibx@RUm!cYE70
nA3FLY(XQ8*U`tQRuV%T=t~_fdBMr+_ITQ>w*|j9$dUjSa!&EqfgaL!B;mavf}y7+?4)wnYI9=LXjDBZz~OmQ;>G=Aw(00jUl=g|wC9eq9RC%lKQQG<eCNye
A^HzvWcMu3n58(6P32|CFkPw4=*g}pUxj=UY&G&1PMhyD>zs_-3kBTC8ZxUdA-bGWyHc6a0OG;Gn8{4D0|@Nb@MrzY9lR0Z5+M<j%0L|pE+Cr-7p1mt6(C{Z
VNPRKasvK+C?fMmu}Z7Fm4{%YfN7H24_+Rq9xfb6Wba=we?~$=sdbVL+<zKpr-gSW8=Jf4L>|b@K&WKKuDwP~5}6Ry8NCP1oE0a9Cjn(lpAFc1hTLWX+Z+*>
Nbnx_(S&zSf4s-|wnJsTF1NiPQoqGG?_P>_QK=LjY7X~Q6a9=bqaR;|oQ5A#Dj##iNc0{?@c77Tp2IbMT<z|xqMhT<C(r8D(ZUJhRc0$h`H;h~#d(o`%o%0d
BYUo*m0e`+giC5&V~p)JSCwX9I0%-$vymXY&EzPNdqy0P=>tBbQAKAnB;U#<ft~!m&!Fla8!4CH$>P8Y_JlGIgK2&#ZR{)F3>)~8d0+_Rpv{2JGm|TmSh_y}
%SfHMCCb;^x#;ppQv6WjKphFI<V2IJ^gk9jMxq%1_r+WNi_<00_Cj&U7?->WCUW42$$ysSK};1OF_e4fcA=->7z4cl6rK(-c90=|C~>zNAD${N2BmmNivb)*
`>1;{peL+(-w?&CKXRk-+@!Gs&6UcM*4u&PX;@kw!D<QYx|?wwjyw3__Hh%t)ccfq^1AE+*UBK>p%_{uMTXM<Ju){hTm+`k3q4xC7r?tgZ6XuxP=z=vFQfR>
7BTx`mFr+L?#-Ke8ZbOVkb<p1I<r`SWKX?EK<%drR1Fy`e0uvX5gWHC>EyGWcfPMcDGLF%OLAa8226&^(%Vpc;R-h@Z;8sg3P<m_)ZJ9#X0Anr4D&{12cl_V
3SFg4Lj|1)0r7P%g2Z4!@3UJqxNdv9$oHas2jy88n>K5nkgO)aQ*YR85t44I9NKy_*&E7R{nj~liW0g;p{{@jkP6=?D+HyXX*_8RZ}7Y%EOXVhc45e3hs1ao
9XgDU)TS2>N=Qi<G1~Lqnmi-%(7HPe{R?*>05|nRLcXRdK^pdQq^p7VKtt&S!;}Tm^R%Q6YyX<9o#pDRWk36%P>8)-F~=Y>&H;K~{dfPIjFomcO?x~*tw)75
*J`e|#MD%{lzDMVHMbVudX6z#a^K8QiLtu0+-GYa6lEC&-jBrI;+$_RixW!o4oZWn8sGI|l!RQ6m%e%H9G{@E#=Pxngy5JV_WZ}n$4|p3aAuv;-2UFh$W_Fl
2bIo<Yvy$1GVWvItyM%Q4T;#;OYYF*gv3GPtcKPKukpFovA)%$BW@-mVyZE<M@?gV#8{`=bQz_e`6ZX^B19>bThnY3aZ+X9y9qUqPIp6Bxt`$3ZxaZz6fZ&%
^Hxv@eJ=f{kZ8>3CdojN8XeSuIjbd8>Og&g$969Fxi$k#T`m4p4PFiSa4QPT!-AXdnp;1bmd57E02V+Vb*}-WE-H9z@hcx476t%=ok+UItsF!?v26jP;V~!j
`ktKqq<oc$*M6EK@mh6qt>dV@a{&3=PjZ7S)~7dAPeTS{l#evEaUSQ)#bF?XY^0R_ylU@=iiUI;MB%wy?l|QHJKZBE@pwzSv&F)$w#1TKZM{`<8f)U9=7m)!
pi6!2Y;@fLTHssCg_;nj9i@QHCi-pkvBqbg<yEjkj54Q}t$uIc*+Yl<xeij_X)&r7Q3XX)vdlWOX>z$|I@qy+VcItL9B9B(VoU-%4k{{gQ9t0|JdzVRql7wX
)SO8f<4u<1w{RRerxg|DO=(5+i=%M*2oyp8KOU5WkcI<YeotGN5SvBHt(4;x7V(D6i-KjYiFIT%|JhSgY*p|;Ho~@bXg7id?+o7BQT(B{BZeb>1ZKDcu}UYK
JZYW)COk>*)GWurYH*T%z05vzg)1Pv)(E}!2&$X7yP>=`ovl?GL5TL)5;eO%d_Z5;Exvm+A5p(q73!7N$R37v+$qKoS<|`@#D-Y@Z{hynqK3>m-_`K*fvtZ@
?F=jdC@@1)1;$t-0S%68SfTo*cSF<Gyl7gEQOhBNXVWuRmvu<+Xfu-(5V(8LzPA2*y?F1)Ts5yy;OKdN5pk+L)9>ASL_SzGn{r1`yMo7sbN#WIvcs)1J~)x`
VhqsQ=4xTx+l5_T;3W72ojv}-CeQk0m>{Pu&&1JGZB}@3;rm2;Hnd~@6^N$6CMHct09GM#3b2X_d70W}G8x$>5c#l%Nn-Ge#YSi^=ob5}xHz1ALPRjmDNWR2
)SAm|%arW1IQ9g;HuoEwDux$%Mym!F=EGHi1k&;!RVOEHrKJyk^pzMuBJdGSC+QAUva3uGm^P1glBhoik!`~^V4NxZs+8;NgVGnhp<g*yWH{|#CsM_i%Y)7H
K39He1?4!SI{H8u0H&b=to!AC=!~}?c=4$U=Q-piU;@Qh*P@iG0ENw2lk)tBDp}+)0TB;b4V)6V-(p5kl@iFzLW=~psT)_8wAQ@<UlV7-*z>G2eDrn2(D#`Z
dsM;_k>qxfv3JpMnEh&RyxX|jLnZh|>k{6_FE8DiUWbu59vvfi*sI4IoY;4a7H)fvIUa1e-F_af%f5HF<wXsodQr8id8nJ}%Y;tsGHK=XHa*OE58n*?Mu&r<
@$>DmHK}l7xn%a8u!ev^%7=m~<|1(j%`U&9u=kQ-F#a;-4DR7N1yDRf+wd=0Z<td7oyv+a4fHP3JV!7uA&=Ol)l*_f^Rd^fzzI?v16oGV*nMoc{u2y2#!#r~
7$Eo8GR=Yo?)@0<d9wt*H%c;_S0>o?n0i3AD(^dHlS&vWqx4IwKIG|wkdh^o0mug%(SL(5_3@%xY{K13!wMgr-s*UJ>(GrjIRQ=Zi@qu>HzE+A-_kAuc$|ZW
DH!7U(foKw6MdK?xc-riaFKvT5lg-cyR|z<X8wP>ueK_e-CJ+b7qxviq)Dk{GpM~nKdAOaf>e6omToM5sk9dV(rklZ;dhjOe<bO+EVoytudA%Rry-|-LW{Ka
sN6P;bJSb64iFfQe-N9n7g?eHg<l(c@EOOvZ)?4(8fP_)#1Ue0Y3!k6o{1pv0xgO<tYibxclt>kGpjWON`b9=Kq@Xmkytoh<Q7hGn|;d1KPp4sAlJ16UGr#g
D<flnvf^&{I3IBE`09fWy3IA&I|umn&Fk<M-Dxv`xY@86v$ogh{d5%-)~=MBnwuy`S8}Y7{rfW}kgPMuI|99+AJ11EXbbHxUwf?L5@Gy3WR{XXN;gAf*3nSl
>op#R7z5R9HdA5waN$Xkm0VF{SKv}eCs}1Cw{gN0ByX=-yA$}>#MWiQNvkv%sfD>nG1U0`Y%z@+7C_4M2B(`6br+>u?kD#1Z7WB+N&drTJ?c34bT+O|>@%r0
m#_pmh*#3#dLPAfM_ajJK&j@6E6o$?<qo2;Y$+b@j6ujOcj7(o-ackfEXXP@o<BR`K`MXR7;&Bmp=(Ly8ZrI&=>p{sEI$KvPK!jRfn@}%cz7Jsu52J1Q%i}N
hE-;7f*&8wGJH&@A9S?6o)*`eYuVQZbP;xmc)Z7m4Enx2nM*{sHtUvZb<>`~w)=5$R;%YaP3K9bDx*kCVxF?qUHJB;T2U39DSr?Kj)z?glfd|xb|Vn;_RLSb
$RMy>h}OOeLa|WfVELuha!a`J?CxH3P_AnZOyWt9^yxpZf}N82$w+VMi+y=@gXIRLe{I<LQ!Wcz@A@@H0*?LRMBTA0!<{`G$S}0rgu;+w@kd;(<BVrAE|<vW
(Bj-Fv^W+ui1nT4?aLE%Xe335o=`vp%cL~OMvT1$Ei<u_IWc{=Q84kiBJ6lhF&25x8(|VA8U_i7o56-(<)*%riHQSxS1-o7U0}Oi<rH$;(ukUt?vpy9sw?>w
LX)2(_EbM?!z7QprilYeH)*Xx8*GqN=;KM5Sq`Zv_HXmXfkxAS7O(uSof;c0$|!^-k&sPStyg+R0ICPp!cl7SM2S#M?guMhMex_yw_<iFkGRcB5lwJerJd^R
b)7{%Blw;mq6^ez{RVqok`Ek!?ox}|Cz-hDi|~eHN)V+&ngon)Qvql>3{U4kNA?%h*8LRDLipwqv4m`SMdm`?XmbAxL)vA}vYM?lE+y*Q)d8eRMFNuLZDRh`
DKANdS^-9pM$|pc`@`wH`OppOJ!{MVB3_BsvR&2+#Aad0y%our-)DM=w@a7FS^Hoiz-L+Q!B<=d*!8_lIr=ypAl`98)M|<7>NRK`Fgd^STA&LM?1MjxMraTp
B_WO_RbB(|0D0gE5W0z8276FIm<g}rSGIaX4%L*Vx0f0Lyj}kxg;Qcj<;meLxoc*Ty+d6c*#7y6(+O2qr+Y8UFZ5Bv7+oIPUs0~*Y&QWasrj$LupYcaPigCk
ln5$0-!B3#Ar|ci)0{FlFx(5>WlbnVq=SrQ*^gYBOi_pM#{ox~$9_bbe7Td<h66pDim}{LUx|=={(5xRB`Xhf^jWVb`0i5Geoo+Kny4+d9sEOW4)0YM4l_Sj
aTMT)l2LBC>8S?f%o@HatmQ$}fl8p9H}e0<2V%ZlwMnT0lF@4eCowq4o|N|*g8ueahI?#x0Jav%XZIzV1SFFwO7+B5Pt`Aez|)*KrJSJ2pDX6mE`AAvEEgG$
5E&Xw;&+=gnFv8V8wb;HM1til{Oh=tMfs`d{)h0Sw!yPC!&A>CcEOk@?OT|huUE4EnTpa4#Si#7r6}LnXT`{eaejn`=t3OT_-mW6U6?ag26*(e4A^6M;1Ayf
i?l4p(JhlUR;%g47O`}1H>dXi%V!QHe=ciCyK;*}=6#OrBJ+xaKAJ6t17-_<9a`g2((LHQFT^x#Zb5!lT8cXD0`~h6(2Z73u>onYoS^>73u`3U6?&9SRy`@J
(lcri+DJHBXa6-W@4m@$nc3C&<F@}`%=xE3f;3kOQtGu{O4+g;_XgyEJW_+fD=a%vzsB}ldmSlaKak3pk{bm<`p7H?UFMzoCbu>LRO@L+79mNlt^P4DcCwnh
q-N%E6M849xi;8|lGSue)V@xw;0FK^L1!xKUxn4fA3Eo8efp(|d9+JMeHU5}%OxF?K4|=BMY^#C_ve+@#?Ow3mT}gv1+_v!p!g;Q@}t{aKqz%{n3GAXt<yLC
AqX1eusQKp-c>QH+yh-LLzbL(y@|>uz4(Im76ygs*!ofH1KIKFId+&>qD`&27yy*frvkO{Vuqm;cvknQotCqNa~pqsycPR47L^<BnW@0-6*(yjqRN8t=}R=9
-J!DI4W~ZaFj1yG4TW92f4RJWo&{uuQVJO<NEt2``P<bqKO+fTj+N=N1**e%5#Cn9uT|!7qhCmp`aD}v1XqGjtH>n-#TrEI?1&O?MKSK=3$~XIX7+S(rC_lU
8ihdZs07(w(xXjN&~4V-v|<+?Fl19G_Md_b3}N#h;-nGpw7Q;_toQVMmkUq%!;~+sz+M@TFAnpnJc!u-&h%G36*5z1O&-~w7JmrlEk7!7Sf{U17vbKiiY^*Z
Xzy*<DBm>vWn8qc0AMaZOHNpjYwUWr_UICCYHn?^M~)XMd@r8<OYDO6?E0mJq+IbeKl&cZmk*K`r0Lp<DH<%K=sg$&orw$ICo?)O5-8Y1P4rJbxSuQE6C%oj
pmgYiSVG}(Vi~wil$<z{p%%<dewe7?!jewgN=gTe8x!SL0xFBikxn!%t|}U=(t1C^!mpsfV0}Ax1w_X}7AgJccTH;UMLPn;Sfj&?`#Kpwv2vjQ0rOmWl`8J(
A<GZaUGMET-t_f(5(<M9t?E&UgOO|Q>G%0gJEkx$5t%d@PYgeA%B9aA`FA12z=QTJ^^vzkI|d%H%^z%@e27U_E~9PPZvUACCO8eJPHuXk1vF~nt(;`8QyhS3
s^fAcH4V7;GuFhjrPo=cDU{jq_JL|<<Me;VL>jQ1yN^BS9QdsnJ640#A1;l4#lAg(WtXKkH}+pshiXOt!e<*15=(eAFlhJ3O60L4J#0?&8p3)NP^BaP8BBD7
1g)@X*m0d;B&<1X1#!22hachb5g3|sxfHP8U!1wtxP`bA@57^u4`IsaWe$P2B^-TiOW(y-OQ&l{o$8a&{&!pbhlN<#K*yee&^A5F$N*H;AMiOgf@$V&>r?+4
_+Uk)olvT9^#u*oR6|?a8w>IE{vz=S8y1@Ke)FFDf%b~8(){#tQnQ9y0Mde`0rz8Lg}bjoW9haQ0{C}*9%I!ZtNUp3oW9H3K-hU7O;v&YDaR@PH6^-HZA6G<
CLz*NxH)wYgt+Emd&0gevw$D@a53+9BDUbqPX7CyKNv5Y=!kT?<aAW&Hg$Y@)!g~R7DKCyE&XIK|FhsIxz=Rf54cIpIgOI_lW|I6R~Puim&(NTD{w-O>Vj6r
Q~Z6S^yvF-`L+$0;}>)F<i_H)8;>B9SXo6NO7)z2Xn2KH&Xm~7^WvGgk|uMiUsK#5qO^MT^I&$x4Mqz`buN0!ahbjXUELu5r5yDRA~yvjMF`nfGy^aT|GD1Q
BhRkU2XDsJ8X+}zF7=Wn^!*J*BOR^w(Wici=`Ngc`AS6M$oMdu(`Z%1(Er|Ha7T)opy=M4_4*3diGcrZGfd0l(mD}E`Ly7fQoF7g5NWsvGI$jfY#8S#`>cWx
N-tY{C1OrcU7Wky4Zhjdr9!^UU^z`?2LVe4f~W$}8tk;!vV)BN)i8u$pI*tf|BW^0XF?x|7O}S@LhS7hCc!Huep-P)j}$K3deNbvjs}_jQy!W;^iM~S$tm`R
-}Kl&x6^S#q1g8368<Z{^SimQvNlkHYD6E3cs4EoVspigs;XRr{b8JCZ<zMEo*@`@j~s(UF>oUm?60)%$7%aqt$rvvgZEm5@ntuY&I3w7iEz|IMNlrYo(8-O
cVrW}azS`|3r^kci)D`K=v$V*lf8pFnQVaqe)s#>rVd0J-u>mSk!!=pd=Jk9EnSp4Im&QCJ?m!1)lmlvK+e9{a-1JQS%mSNK5P|8?lM-bGS@C;;TAE~WkiOY
KAn_o+9H=875*1Bg0BwTzf1QTPas#}?M1O*3)28#*S5*^b-hur(;v!!$Iw3m5ETDL%l}IP1gVtIU*#e%q0z0eMMoIUSJ`z9QrO@=fntrZuM;-L$w<zPejHtO
8`UYcM4UC6hsT?`FHfsWw)$5+rHN00-a;0;|MrBPJUid>m)~k$?RTgk!R3M-4$c;Md3gEjgm3qofbr_kV}<-J=|`08kkDgU_I*G|{#9ZVbV>&lu1nPMC1v(S
M(_x6A;J7o5Lh#3?kMcfGl=cJ@6PpHj4Vvflt}g{lS4U;a43<~Bqh$`VSbb80&2Uqv3@D}8Uc-Fj&<r(&s2r9eGE~+$8qouXIKA3sg()XW3Pe5^Fc@qJvf#z
#S5)}-+rdb@49)YEEC>d+VtX4H;eAxh+gp1%NN**ai|&+RWUu8osw<Dz2%Ta++udv(R{Fs9qf5)ap#ZBv_!*Q9yP3x#43^cmdGzl^C&1g9#7-c_yJ?@q6-FE
6056cWDR-S^>cu4Q$J{Qzc}SyuQ)E)6cY^jm<^Z?osl)bsN$`bt4PxJD-{i<G!dh0q+8m%z)I?YgwzhBdi^nkYQ+k^!!Z}m-YODr4O2E-RoM@=<EZ57h&g5Y
_3HK5J762vIXQzPa2ihJvvoC75#YK-t30w>YHBgqMA<mS)Tl2-^DdIAtWNoOuS+rx{@yGec%wRZNftDao507M=q6WuTlhEnx~@1LhJUczisex@5w<)9fH9Y!
B#-5t&NrE&623}v-Ct`SeCh|d1J&@ZRXN!7JVUGqn&10ee|*E}UhPD2{OB$_RX1#}UCdntiXzE~h%2ofSUY~D3HUG8axTG!_<*q}!8(wREr?n9`Q-FGQ^D&Q
?J@IOZ|Q#bw8HI;OTle8EC&LH__;9M(Zqq3r_pSFl*>J;{YhtvwJ8lQt;PRp5_OYU%2hF8PiJPcnrEdh<pJ9&^Ur*k)Z~EKt5%ILfTfp?Ph0{U17{E(jzxsj
&O((yZ!YH1JoEZG+@i`JY5ZwTdW^R=4WsBq0eQ+<5$oDJ{Q$5h=qOiF$##*u$0usRC~S4V6N~>@rt?$%_Nz+fqGSy+F{!E|aj!^s`Kj`DMc3N<vl#}!3A02k
V}=AK|GTGEe_wq46g~6Dxg5=dZ$=WMn1BZKlXM$6RYZRYAIKG==}bOWX<A1eX_G#gG0Op?+LXs1paP)G_tQch@0s!@%;Yj{!vF-4dKT+np3RfCky#U20yq|3
3l8G>nWWzy3DEOqH%WyJV-+Dq3spSEsL%Tio)>+*-2Ko^!jN{n#E$D|KiF=w)CNa4gWyHj(-Yi|mxc?S%|wywrUsdwh&|udpwH6*{9PMZQGyWSkX45<<<(N(
_rW#S6gaksp9`f_v&+<3&k~(`_{|2v1_$u}+CDzOdoHjzfA?STU;VT#3BY@pVQYAgwgW~Pv8}xR=fgxYwg6Zo%-P|({>q(&|5ytNIqT_IYE%P@8Kx6Y_NR*N
U;TXjJyd-f^+WqnEu?D?eQstvx99mnV>km-HCkMHX2@3}m6-^z<*fX*Xn;+2FcBq(DwoU;5fAIl1RAuTA>iu?i>%qThL3W;2|{NU-^D!bv~}E^MsI4gi}m6a
&AHHmAT_`Oh%IQF1J8v7*#$v+ms7*+d#d7$(zMFGYn5Yzm*>JANyA>eBQ}!<G-Z4_hNpPLm{a9ZBE?Jm2@)UX1j0P$oAe{xw17koSbpmkM%4SC)g#LxO3@98
;pcSQnpg5XL2l;r$M%`1Wt0WB%5L$aAJH<8ZOLb_=4-}|+E6xLq9E99eADH4YVKg$bJGXsE+4SbB)#qC6OKP7p}T&Xb}`feW{z5A2ye-8S3;Pf!DoLOYJ|eI
{RTn!k{0U=Djl7ZGkyplMtgM->lCTa)J;8n_t}w!iWVS2ym$KE&z5yC#)NtEUNwWO&#@J)&>&1~J*0bS9WG4VlU<&6dp`ki+rTZA9m^jU8HSeD7<lq}96>{g
t;`eS`o$?DlRBybIfnMwYO*qMQnrx26AZfy+^Y=A8H)n8W>XNJ7YZCV1+Bw~wb{9rjqG?}7NqqMc&Tze4Jjx<R74MYh-O+Wo#~-Puuw#DO>~A8S-_KR;sBf5
?t1XDr_{)umEDDYu1eLR={fk$5PTPxZb(9H82r`ELfKZD5P5HcO8Eg6JYIrTzTIprG<=I3F#Ao5PP?eSjwcpZh>=4XRpr)R<U2Px2sJC)AmyVIK&E<zqscZW
@O5**a+{|ic5azCqW~Rf1a_VZz$q$l^M2{b{&~Zlh;vG?rgZdB!ZTGM*@w_B&5<22Lwg!z)GWoHhxXX3SKo}V@Jaz1_y%n$GLMNXnEGeX*8INjWi~1Hfm15V
NTH}tki=1w0r?=b8QPG8|I+R(&6eleONo?W#X^*$lm*2}l8Aeo$zr9Y+ZLdKiA%^lm96e7t-L4#$AF$vu!{H}fzQK2z>Jxq?7WA!KAptT2Imt%2&d6MS^@up
yE&FX_a`CeF9_fjJJSkQg)rLcCW;Ax<*XO2YAD8GWpnmxY2dcKad)$Hkl?CX`E>RKW*mHOFpIVl1OL2u6G7pG*JkpiNs8Gz%M;wEf3y;Q@5+6!!wG-1e^R$p
80^dtpvwxiA#TkqNZ6Bxnw+@tAskW*1Z_+h=Q_-oqm4_O^~BtwZ5gS1++Qb0ivI{WrTGpC+qIttKt=eQTyV5Gqn8b3M|=oK6a<uNvy9)WeG;1*b`Q8*x67kF
O*fR6!Hh4OUMcAo?h~J1o{}v5$KabLALd3AX)Hs<iHYqvMf|BkOHk<5wudJa0dZ25F;Jv;@0I5M><lxaex7`ZHB}(r8nAr;tuF3bK`qMwWcEl%A+Rd0!N~7m
1G*JR<T?0ant5&g2M4n_@t#++zQs5AV!6Fs5g`__AvA8aQZ7wP^m`C(3)Os3rfL63&H?0ZCCh6TYM&`gFb9~6gCyV3R3Egz7)F-3H}){~g;v|z&Mk(3yEC1U
QQ)f8Ht01Mcl5Upbe5R!AnVXT&AjVoZGhRAU@B_<GG}J>jDjr7Y<SiuQt{ABZHZRM;aTo4B`b#L-M^Zi^Y&8QjM(0Cn?fl&T@dtY)Nij#S|yedgeiD*Z?WF#
=z<Kdr9gt{jx$KoSN42RzK>w&@@m#359GUv!DVd#8)9xZN*VJu;l~{5e&Uf{%7j@Fl2M&TwJ#+Cl`g|y4_%a5Af731>tyVg67PybC<Gqp+UL*ie4r`rzDo>H
O{cor7m_co$#*)#E;GG$d+g-FhR&pw+@=OZqfTQVu8d}RU3$Jn7hfSIBc>ayf9|#rL{KTM5&@LJaOQp*zV3^T+l)}p)D@CzFW)U;;AVg=WoL`Q`xq5<V7&yB
bEvJo@P-{oJr-kqbi7$L<5UOhAvi8oM~Jssz1c$YsZNG*lxr*Xo?t>Su>gxjzyvu2VJpjr1V--54(BR=&M4!y=i@r*#@ia|a9C(`anMTR!#n3?M1AL7sfF3R
dkJR&OHSycso5F%-rIqhyhB?Q-@WC+vXcke9MuI3-Y`Y6a!4hHKJ$g~=BOUGZ6ryJcjVl5Kj|M|LfSNmM2;#H_2}-Db@!=*CJEqHRT;u%slq@JPD1n@Yf=XG
4(f3%gS;9#k|83?bqxR`#A%8P$RO6je)HbpK)cXhjs;Ha4T*OKc^n~#_LzoVW;NOK&v=A`Cr0!Vcx8|rdp*yKdW*(ACxnZ9n=t&>=LR^_JJSfYEz8ElYGwT(
rC^nkw46}bJ3|e;y6S_0&w0A);b1zD%{YJ_t>QFM@cU}rn|h;iq490?LAH(_Y|fF<ayz)Ol(}=T4mfi6JQ+=t;cb|bK8mM$0nj_P0DoIF`x968Z&N8C@|Hey
r55k)pIt$R+Y1*1JB`{3tkhE1rLdZp3dow~q+PFIZjjlwVwNplGdisA%-I`YLZ6?4k6)e2tFqe|M^RkD^`s;)OY2yjJMT-Be8XA)8UP(6n!nRfa56A8J9rnt
YQ@EeAT{(dP0X<OodSO{;ZUpYsuMT2TQ77ST;UuF#XXbOHFtOLc&|`!B2^i=bqrhlNyfkJKh>1@421`B!~|k<X+J;H*&NC~n^!_=oLcPjneNk+BckY6>S0tj
H66teB4%pzW>+r}>bx>_6p;FYS$%2-opo7Nd{D?ul&TF50fqXuiI{fw4gY6ng=eDNlYel3PNly&|FQ8z77g*<3Q;Dyu^gHP6b(>W4<KbxNZ*MK3dU*m``~z)
#6WF!?TYk4{ZKx(jfEmd+<S^=%i_&x`&<|Qj_L)J%98`7>9!yP64DeDFo3qbeRAKNeooj;NO867@)OH16*qjuZ5wDXh-~kEU(I;Emy<lK?~ZdtSX0xFf-Mnl
F`@1egUq%~SdF3G?0DWt2V+d^abdK<P^`x!6Vo&kJ?M7XA)nW$wN3A|(~nS3(a5;0O>wkMzew(@12(Z#&x{KD%Z8vUJ*zUS$L#Q}|2Lcn^LB}aT6X22gX?18
R#BVm)y0ll!4^-h{|2drVNF$83Yhz`#P1X`U0|Zs3q}{XL<E}OR)x@Pkw`HNpV=9E;-&zWWN~a&8%a7C8y_=$D2f0lX~l~Zb`8p-hX>gdte@CRT0!ym?t#mJ
e1adV(<6Q^u5iaLU?smiLC9-pDgm8)C_0U5r_2v?;a4$RLU3et-gUEmWiD$acn))9{2yEJ3x~~7FV@))-%ra><a6g(M5w=~;jeMC&_CP@=VDc$HPOvnW{P}+
L~bRWo?ufb7BdQ_miBGp$6ga-O&dyZiMn%x0hk^tS*R0*rx2_5MrZ?y=*{ahEj3Sc2|OUCfrz&QaYUlxRm!tL=Q;Qi@P}`!njy3z&DER=p%_33+4b~GI-&~N
hn+~f&o}$b$)!YIem1LI=`2It(PD>#Q}^cy(Kl#ECz+sox@Zh%F+twTo_Ggl*^^i*2+yFO(@523*44ubtw=QdUM>pEa<yg*J<|tX7u_vPyjZx@SoP+8Sk&=x
{!a&eC2U~AfvQ(TyMwP#^fz+rhbfiaDBH}~2852CoRy@bNw=m&RdloWMKfYmEMg{Z=v&0|b>6PkLRWjQd&JBk%@`3W4!>Yf`^|+VZqoi2yv#3%Sf}MH-!wYZ
`V~bw<BLPEez)E{QJRK>1o37?z|FQi%uZ*Gc%mk)xc^G8jq(n49GJ+A1}cA>JnRMFZnWN95#0S(Uj=WANhD+!V_2o21WGe`(zTc<*{~J~rVJ?ay}ShpQu>wX
swkq~4LZluf{Q8|)ESN<OEhlKT2^0nS*?OJgyY*2LmG5%My|fkwEPXt9^*aF*h_r*lBP#r9qJ<5#*@=p`m!rv_p_T%wgiQu_%bSsY64mpycX3B_$GEaeRKgh
XAokCJs%_DS$O3=dh`AxSMIM*e=MXn@5-09?Z@0}Snyd&?5Kx3Vw&!dv5eOJC;v-1@9w5INfLnF(gv6vnGgP28DAT}zdU4adfEcbXm^g%eEj;q`}AbXmRX*<
G<kD#aesFu%@$CK$PEfx%BovaNM{y76lKQI)F|%X9gO~GQl}?#&O0BnMDNA=YrOBTQ)LbQ=fg&{%Ksw;IugNGAp5|3?3*9Q6m1{0i;RMmIGjAn`dONuN59#%
#{Y5dkj2IVQ|GN$sp=d)d12GV@VnholtN$6-v<awi>$}fC<`RWh_LXvefsJkKty2B)7t<*)ipSqQuqK%l10u2rDuP$*TR6y)~dtS{e9Dq6K{6lApYUOzdZ3_
roI8egMU;xJTo1N03;ZrG3@<ZFw#kWBRFK#LUH7~TQ=7OaqKHq8_aqQbkvgipx^Jni`NV~x$ik^{z=LWrmH^tO~!MDsQ3V4TM8TZZn4C5?vu27((k1eyfw}&
xK_QkOE*$v7{zlow3qp37QG#y&$GOvm17p>EPIf_Mp+e+3eQ;Q@(n~L$ak2XmB10VEoG=OByFw$i9eIQfu?@k-x!e7Z|jImy?$O%=@<DzC0l(v0}@M-wrFR}
qxgg|MQaqqJ;KvEwQ)O%ExVl*Ila8bLZi`O;Q(Kyis&u7YB-+wX7t2}38)WyB3UmSVuT*42TqM*#}<oVDHzl%;FOh2L6;=R?&8pQ$6f)!4Si?FsOV|%@emFR
m&)olh)57|K0?6Puh2a2<UCC!7=BfL$@0B70FuuAW$SAQCwPkWOZOHqo^;-(Rw!9OZUOLq)p{b%p`Xsmy5>?>#F$;+U%As%g?vs2fgg^WhW~&h2nfdZz)4DP
3c}9ZXzlHg7vV4XiA$JS3#;ZGTs%FFW?%H+!Pw`a(xpD7ZPee~v@H*TFQg~b_3-tQm7m(ZQ~QUM%qr7>!|vPG+C2ce+yV%e&bE#rG6(l5Rz#ew3i2_X=1|4_
%ZQ(nW1yX3dm0AF<u~-sJS&w*GEPN_yaHL_&w>Xnn-QQAV%Pw)kmWmA<LSphVm9!~Lvp&MyZShH;sDn87X-8_caME#8L)FU&s?5kMBumQ1c=L339i_PoO*lJ
yT9O=?Do|AnrAm+MFh``_G?91k)J7wyqVs2Om%aUeJ0_Sx)q9K<^{bQYu6W})UQ1yE`)2jH`47n!yvQ+2qd5~go9m2qiLQh4RZ-E5vyZzb=>3XI&fcTTC<E!
XD+q-&P)!X5ZmwzbZG(^O+mkYMWhg?jGYBMv3lmdY}k>y($toRjE^mjyIKc6U@W&Xx-D1;8r~rk3J7?G-q3#>rf#Q+{=>}cbU8Bw@IdZ+Y{%6B3Ojvvi86%a
VmxqJC-*FH=nUnlwTWrCG3w`!2T5q}LqEAWlJ%Z2iU9Mg88B(n(AjM<M;xHUz6Y0}&Y<@353APWxj)C}b{wq2!72O?qrWS0uCrao%Bpn1oE_Qd5sy)3Ls6=1
SKhR$3r+gP$&?`*KI~kU_XS1RBez+lcjUi*Am<0Q@%DgNKKTKTNHR&K{CAb!`Hs-|?SPEa?dxMXDcwh|DK;h9Lk9g8>Xv1tWPFt1+)}{<&}V7a(3boNXx{tu
lr31-!q5e&GXd|O{s8rFB=#{=5Xy;fQ?b`c@$g~l*0VXpRg(gREu3N<o`BJU9=t`{#9D4p{g>|f&Uxsuf#0kt1+)`Q08q6Phu{v`@kPErLBIZi^02fC#JSWE
MPq`gZ29FD-W0PzSm+mg)y=hK#i7iU#nTP&<hbZ`M)C{zziyiJV?zg_Y^=eei>?lU*-^;t6geO`))bWqP{%cb3eB_G(EYROKH7>|GO0$#z$mC64hQ+E-1EBR
3e=lhNJ@wglu=h?GgQUPf-Z^W1?QQ}W7~wtA;wAC70$5)O1|8^mhf;C;BBd|3nnx#d776&%S1O^Wqg+=c^e%{J`kjbAuX@rJ9YIHG9zxfn#LqAhocE}2XGB`
npc;jLlmc^LH7tLnlR*EC7Jc#9)~Gs|BJHfQm=&Ov`w@AkN4*EiOs`8_%EfQka<8#D-yj>e4oKOZ1zt%<ETO}gRuGs<MR!My5Ql2ONvT~YX@$X)EloO<vS)R
-GU5A9_?P;P7P+Xc5geglH&CUo`uXq+OX3yiM>MSK%BxQm0wf(BP5BWdqn069X%@g3f~6=F#5hGWL=Mr0GLq)g3p5&Lt(9EYWh?lV`c%M1p4MbXWtDb$G6$r
_wUbLXs9dHXOeknS2ky|g9{wN4nAw_qc%{?DbTI(dCFYgS7U~Eun3Pxca!ym_pY+oQu^#le51Fo&>Du!lRo|32(K|s8CWgs{9-|AA0`v<c=0BKX=sT`XX3|U
=<)o}N)iKGyo7>c+8gTTFxJ2w;S!v?26x)jQFgN#TNDd}h{tvyvSLAsvL1VI=7PhDQ5ODiBF6ov>L+kqpU#LL28P1Pkut{httf2_yd5O1fn#wyB=e%L$uIqZ
kJ7_aoZZ4%n5PglffvQjZ584}ArNGU?O@bUf=f)bVcAGNJ^2ITR2ChBhslq9<ja23B~yb1P_`zX%gJUlqD5c3WH$G70NR=6qC?uWoM-MrKT#tdQ<uj6Xx1^l
3p)tL$M|pD`N&XRbiR&!Fjk6bxj|Ulb<17aBVC$ojukUP64NZ{KuE0}0G5@S&wcH?Tr$sP`&(f##zI;V7B{NJek61{8(^Odvy4$Wn`bxx-XH|BOOdI5&HkRb
XhMgD926UDRzkDWht<;(*r~T!rMrL4<@9^!R_k7{E|HoFx??5R_OU#A!V(%PRX#vLiTCMVvl;+<kQ@;L4~{4;_g8SL8+QTOM<CqD)MR@$Dtko69$X(&qHRYY
hM$HyCdA48YXWDXD#f%tVXpX++vy2&$ZjxXPFEWbY~=<A$XPEA5D7UX1mqX62kvEvFPAwaJM@~c(4KmigT_3&Rv)<|I>mBPEZU+JxUVwMInN(U@t`DHtCY3Q
bYvGPYitE%qj4c<Dz(%v!^10Nk1oY@MMb>yYvkB^&mN0E&UA;(sOF(w!}T}mN61GN?(7Ag>?|dx-x?saf~Eh=F6iJhXP+}5P0a14KRpz*V#J#mxY1Z^Mp<4^
1HG7`7KKJ*fTI-fQz#|YqdNIPj5%KQ(TT5bBkftTuqHwvg=g^ou+gmg@=Rxi2KR8PS9}hVoIiBQRvPA;jwVBv4dQ+JpjEUMfD)Og6-1@H(4dsN;H}+s-fpQg
wDi+-M$77U-{->S5IBfTGZu!dEZkLp!#z((QeN53&an`&xPH5|D&dvw`#jH6<U`svJ%&aq?zXVG4gv5m2c68_8p9fHrhdw`C?{X}W}d`zu2L<$_PsiPryV?u
9-5t4))C8l&s|(zz~v;m{%LZU`1QmENFGyE@zLIg12`XgNP@IX*&2*Pr9BH&l)`0}(T(U<++ghM5w*f8sce!BoD1W}DyirUNY%LXP+G(-vj$(CaL|*#*GH)G
Y;pjV037G*mi>ZnfU;B?kg~KT8^M-pG<drA4MZ;-W)y63BQCR+i~{2t0=;@4k|KeONm5@`bt3ses%(hs#c*;S*~Tq;5pUy6CNlI=VmST@S*FZ7vk@-(n8l5;
sNL)19#P2eW_*Ic?mHv26B{z|z}Q{%XLjc7nWX(FwK133<%p%JKHZ`ZkMklu59J2O!=NYULZWF6=3%@Q^-FPH6Haa=$+C*O^R=0IQ<m#_qc|fhSVaee?tWu1
L`PGx*t2!jWVx9249UoQGOsO)PDm$sY<N8)<4#ZT*4dMuc-Sd{qu11C56b2(^Di4dwZ3tJF9}du7voZ(tj^q87REWJ2QzrKqBhn!@g+dpoL?2>>%jR_i4g<f
9fDjd)X`>%*boi%oN@z8Rp;^5Qg7G&Mv-zeCYH`vlTEm;vYva!dcW{K`o8%RnuxLyKh2l%_E7rt9a4l;131!wb^O9UMgpa}s^@zyCWD!wd)$-D#!B-|6pK`}
%Lt9-!3<2H#yA0zReRa!_jnN)!N?N~|8BQ<Z4bJ9S*2G$RsrC3C<K^%|Ky!^!*EUp&6$^G#NRD>24ut=)%Lp*9#ki({N(hoY+WIWuLsQOljdyDN6y;f!e#P?
KC9V$(JQ6*w>B6ogkNMuiZ}1IxeiqqQL^Kd7%ernvLWi)lh@%c@cV7;b7gWPbZ|KVE?6*(I_75u#|ObukP1>6+V?yJi=%Esl<G3*5~%(TS%DbBf}&y5%vov9
?Ml60S6LAR<Fx}=9M9{ZxziVUo0F4va@j-2t~|}EehB@_#Zh~k5=UJKq->q3o%ww54TpEIC7(Sgiz2r~aBQZtm_D0^)C8%Bk<^qSSBsp<EPzoYHFIWbwKoSL
fPwGroBkg7%bmXi1%}TdpJ7p}+q!MVv#q$^Tz08{E@z1TFGxOLWmN!`#5G3NG2MM!thGibjq~o9wah1PCX+dxA2!R%4v+l6>%c6GjA4NGpGnVUp2gcN)R8Su
`C8AQ1#nPy2A%-1$Vc$sTbAJGRs}t0*a1E6KubHCdb4mXhSDmO;lOZK*<!H|2>jqOBp0W=ITaY;B%bJCJacidMJbJZhQKvam{TiP;mcXL3xqI_)r6D4m?uWN
NBCP5{tpn|_|DN7U+KCwjhbH>ZNhLVQ>)bbvD?_(#kk4Y16km%&+u6aPh<ESF+dzJMG=6%-gyaJ$AC*KpGmP5x2aQ-b}9h(i#d$}3*gN(_qIrgh$J$j$GOy^
$AR`8X+=1aTj6Jhf&daOeQ;sU)BH$)^j`nRMuc?KSd~)>GC{gCzDs>S`cj!<P8fel#07+QRON}2_MmvlP`>$?n6tndqENM}YpW|z5!Mqq-1rwsQf69XQoJCQ
u!{hn5%oMdWdjz2eRj*5v1KNZ#CQXlQlQmFHg4~I6aluG_J!(2Csp)^eYH+aV&dfJgBAS`f?hh?V`7LbMfU?KNf6LIAL6Y@6z492$c55cnBV|y1J`+<g$<(o
Fbns*hcq+}e&aAbai@Lc&+G`k&U>}2sV%lq3<9KS|4#+bYA0vRzB{LTUx%BBU%H)?l+10FkX1iaOkW=8sk=Dk7VkAWXubjqy!M7QVbZn5i1vud9RjI#mE&Ar
)N^G^@<fz+(YwUrPfUW@n8Zsw>;mt-!Ai6tGV#EhK8{}#zJ}xghdOpk<+PRb@Z$@%6XoElWkJRi@SqpIZ7V8tNtWM)DZR5@!)CZ`#T6)v{UV!B*PTnTxJ%gY
DqZ5vmxW6z&Y6tKDT_&<Br3ZbW_wC|6R{YCMzfu(mp=xOPSLA!gnWE%qS|CpNn8h(Fc@+@$W%!F`A>c{p}l(w{jUZVbZsR5H54>Z+P7wusnF>bx<xFq+WYy8
hg?ko{(Qg*iD$BSzLWDHhCp*4k;#Glsi)3ZV8K^j3hSb>G3GOH^@gRxC<wv~II%A<lw;_NAnMvkSr)mQK<3U^&BlkQGqAPVc=X;u=^FAfzYYbNo@t(uGkR@A
Pb>|8atIY7c!>>6`3QQCs@u6Fn>Jb(OXrPtfzt!4IpAp8Z6XnIKp>y5M6Z-ZtdX!31At;WDO$c;Gf#RmVeEjE=i)#(xaHieSmN+NLqaJ`=Nzbd4bLnR=N%f)
eoc*&a?M;@<awg1j8{Jq*rTMM*~@j*cIyq^@c0wJfPQMU>h)gTcru7o2Rj6(@WDCW@J92QxUPcO5*(Pmjtz@~o2=S@B+RT2t7x)SfRq!5LM|xSCKW+|@MRjr
4Gky<Y`G~P73rw}+(Hxnc9V+bXGt9jYSxO)E#Ly|DvC~QrY~=Cc3{`~jxVPUsY5krL;*fn7B6jH9<Fm6X<YlsYuLnStvA7ySsP7Gw^#mpqnk1W5j8cZIwsMi
%H8Yr@MNEDptVm#yw5$D322!o!-87-0xCe>Jva~r{&R_rN(+}q=K^toNbg7F$_r8&D*3GBpi!poYGEv=a3DJU`JNmW`iG>p5+;EaCwdU?!{Z`v{7jy?^)q01
t?)93sMzPanT@TJgh!dFL1>Nq?K7zB!r+#*_E?{<vX^|}dPc*bydu{>{95_uAYNg{Z>bkb9yh0U-#UwSiaPyR`M&0zqkkfO6)|&lwDQKU*FALKx6YWi(~%oG
B9VtVGW?rtYq0{<dB;Ts;#&gHLZ3i2ZHDh8nU`^|HCJ8t0Na=W%)QF31^wV2ia{}iEh}2I&i;G)l3?Y3eJ#JxknE={TxJo*hE}n|rA7nd0p4e}(%!J+#vkon
5%e8;H!&}-XgVO;Zsg8znP19uEiP>b-2^OO$}{5Y1Wt!uxLCFilsk0tWR2}-opZ)FG?*9x5~MhxSa+u495CI9b8@$a=-J<trtqrU+vmi><CJmLRT8XgG`7_R
<0*Hl=2N(j?aR|uFXm8_BouuR?S2mM#iGjU-YSg!{%<=akDDjqGA4F#09ad`2K3P`irM{Pn?_+Uq0NBeveH7`?`ABq#+fGstbSx0^@7+x^8hm6wi_T0XL_Mx
NHFvc1?KE=x)OP!YURcs4O^wBMGI`R%HZ|{Vu}L5#gW(SXu+`odao`<#=+DXkUJyqT`hIQ2$5Ejhb!idASxD_Z9j#t8Upr6yhMYSC(Te~7H#sC;Ix))YH!Zg
5SmV0B>=jyv~*6**CF<_uUJ-G8T!SvL6*-?1>chao|>0Dj^>AmmYEJbe<QSANO0Qig4l^>^84h0s4I6mGOlIm!qHUAQ7DPwD+thC+?4ae)p%eZ+y_%@pO@y5
^56+?{&!S%facFbG7VmThR3nr_l$Bm=)b=ijGBanA;-PoSaGkWWBg)RN>h{r=ZZT~mUK0HRAHR?sJ<g;ep`~#*T>UWKAP?V!k*0a%uS=N0%LS0+Mq7Oi(Q`c
AaB$vpMENDMUEsZD{8#!CQ@}BN`%Oe%2=M@J8I)GnjddkYPM&%TYDl1#o}0qE)xG(L2tZxFQIAxfd!x%9w%hiByBxU7y`{#C^#72uH=&P-O3n#FLxuSp`9xB
84Qx^W5{}TH}(1t75Uc-(0$^4;$X`!@Nl6zkXRE*^t)#Fv(_1FMdxtn&{Fiy`xmk5w2@CKc|PH=OiX7gmf8Z|+WT|MUiZdJEXjrAF`GIMb#-jG=%`P(6LBp0
tV4DWi7$#YC8#Z~5YgLwGcPi;BP@Rj>aw5bGqQ1vJ{cR56!1gph1qP`sqlv_jx~61L}!N7sXcZ_(1{Bc$ZD^8K<x}e`jLh3eg@!&o)Zi7r_a`$La-o9gUJpq
Bxp?~cga9b$!&|{#d~vS<ypV1TjZ}2@1EDV&~Fpb!Jj61@VbdZhwKktMNdRUM$iqXGpc@~Hp<<4V&VPX0{){V7m`@*DwY9LbHHe34{3gDSxEtNGsQKbO*&L}
tcJOEjC`C(51qAG_T3NXk4xaFj05CR2l7II^O_Q34Ucq|dQ|@7AI@z{tK*5ozxljv1TuMo%dQL+zRw;hb>~HM6-RPmUus=*8ll_NTGqHkOE>&;#=gv8W!Wa%
%a11tJy0lWSl74h@0kF%i>E<GjR9mnFoPsAO*cispbBz(5AYv8&5?;e?ahf)-);rs;N1dtQN-xNFoYzee%Q@gPE5IKVM<4Ls&-j7{+MIt5*kl{_jmneE&T)9
YwDj7?6^}p|GtjA^i*!e&cX^Z@aM^~h3TeG?6wP?cd9wHT>QGN%9*Cb@gUQ+Nq%$e<4vzU_KgO{Ie;maP7GtGgj?Mi;ofLK48RNxCF}Pe@7C2t#ureLpBfoD
`zDjvtq_!$^M#8LDU~C=vKbA<UYD$Y=PJoH!3t9!l2!P$qNRLYm$}NyPADVyj*vzT<YDxKC9pj(Pz=#hIH%@CjQfm}6UOJ4oTVYIq5-WHAmUdf0nS~`9q<lq
bW8=hV$ea@CP)4t0<Ix21DPz?;`OgFDT}D7N`!_0w~o7EC9}ZoLV!&*5bI6+@YrLLhjZuKw$7$I#}h&Hl1K~rSb(CZ%JIYU*(7?_C;mBUVGv~4mE$nvj&czy
Z_L5NIFgrm4D+-=bKhl^#7Yv|z7olwgAj=_Qmv@Y*h!QaWKHgo+8TYfE-!Nd36`_Jyv3S4V<dkQQBx6%<-uFK;=%neZ&?{t@P4nbuXhgn`Qk#*z}(bQC)FK4
Xmggf2vT*T3L#aHb17-*XT5*7USMF^o9A?{B_WQC69xdR>OGk!OfaJ#u2UyQ`jN(QRrjJ1^^K84O@%y5Aq9CvZi%Qx)Z_5F>5`yl7*~geD6l-D89L-I6Duh7
Bt1xynOB>!layyT@EJU`-qMMF>JkKjb3C8J72UKo`~(}wJIiT!kR`4xNgvo~fMxgQiR(N;;>+_?gd)4vF~dI1c$TZ{&h8S?meuL|S1=*{BHkk-@k>jhxUd}h
{g*x~zcOu#=O@??cutace1=qRL;QW0pWonG1k=#I8iq6$mc&z8C6N5U0AqeS(_#<I{Y|PPPOOOiqe53lp-^<Bg=TRcHQhm9z%&7xK~3Gm+nAs?ogL!B1B;&4
#D}e}t}ySUh;-o$J?76JW9E9HiKg^O#8n!of0{GOnmOrp7iS>@H3=kgc18EQam7F#Q^mp{<bDUbb>8-6!5_GhV&^HXF{3ar3hIU^o%;^ub&^-tqQC8;t@Tw;
0hu3cZKJ)X)T}8|7VAh%VR3Dmte5FHHZL9treS9u%wJKULrIVWoX<1z2Kf$Z8Es6~)_oEwC$)`(b83=&0+V`V!)fHPCN*Zt+Mys_t~@+yhqLR3OEI1RWX1lN
&>zpxRTH@p72+nvatJ|nP|H+{+A~?v0j=R9sc8s}tHZA?x7mg4f!XhRL&g_W3!TjYPEXoq^iFR!sYBBUXiZ3o($E8mp$NUEC~0b_)BcZ6VaiLw_?sz7oZ``b
*=i|fVq%QWkB&uTQ2zo;DqbJE#>l;LH(!8W{1ysL)e+CV(G5P$C(^-RV9YCNiy?hCR~dmSN$^jG_x2`u(I46`@1fMk1Jb>~cFMAR>r8uXBE;awU}N;|xMie_
{?lD838<`Z*OqGz0r4;JY{%J*jK;rK7Bc3$LYX!MG>LLdf_G`~tKwn(&|$4LZAw7VCH}`!oE+6x%Y@nx{mK>ed-29lqJx6>a$Z7Wx91&NjUI7tLN%eHr^(&d
a+uFi)3Zn`lTBz$sfO5*pa1sVRT~?1{_c`Z?EHHrMHSt|n87fP9T8__gwWIpWh4bflS7@=rIUL6a0|Va`D<ObMbHY#-E~U69HHu$V#Cy=9TgIT{dhL7a{>Bo
R_uUAU}K6u=Tp}_$^$%D#3@tdSXAzrjuX%6eGl$7@RD6AISJvGq2$;XmMO!&ncHZyvlz0@>NCoicva&Zj;k0~Ackv|>+@ZX4<QgtQcP16CvC}J(Pwny9|i+>
CiF%rtw`OK$&ydusGVkP2P-v1)VSiIQy#B&u{Lqh20aR=cXmU6GZpf4(v0ZAvxLTuz2xY?H^tTO8=K>(Sf0Zg!9eojkl9fU$q)kz)OsVO=SQlgamS3(voJAM
9K~{-qyjY|y(UAlVPTrG7xZ1zit0)!U$6osIhA5kj3Z$X*V&%!ns1P*O1|&rPp6q{HQeovdSYLR5;ub$B+pST)|ouCE!&hhHBwfuvsZJ9Cp27Q7(B@eepa#f
J&BT3@Adi?qT9VkPyf8g@NvigninBp+*;i#4)VrT8FRRtko~d{-=G;nEvbzBlZD7Q8^7j==ais-w}&-#TAXGdX$U}xvzqeBxHwGyg^$cic5mE8JK%I>V$CC;
1YV7PNJS7<i{Gc|r{>H4S^gW`^TbW*Jx&=dkft~`Z2Ncgy&<5~bH>$psLrq-WK%V7;_VrOpnMIq@RM-l9uj9HhKPm-F90?0{a;Y<`kcXy8~^21%B}AF4YEMy
t)<)E6;Nb)40D$D^{;lk=G~82`qRlU%O<)|OHp+mWBvZ1WYn8{l7Ni69nt?=nN6CF0N6YV`Z(tvKux8V?bb^sRaKX}rGZj}H<Wn+9Fc7>P3pUJy6Je{jX8}(
v}V*>URScMexQ`*<rY#+(GGB3Pxrqy+3Pq|EtB7N?5iR>^+FtNZ$s?1(en^wn?L30mxg!9HK1ju8t1J8l%usa^^Zq?p&tk9bF<BK)qm&NV`vH^p)=$2D9W-a
l80e<G{89<HzNsH(P+(^4%;Tam3xd4r!z|);ombD;Z{7Vl;^SuE5T=aFGi8!o}lX^5|%JIou{`rQg|abSg;ZjDwV8m&^}x?9+MyZZz*={$wu2z`a)u8|LfuY
CAaB!#@E^jWfeS)RKkXc1%=HBJ;@_`KzVq7QlH(m7^2@}>KR7rb{oI^k=$kuRyUt0?fK4lU)bcJB1l#f*Dznx0vrTZFlH_C2R!;4wdH+a?fDq^uTPgLbF5Zr
v*z@d)zd)z%vEd*Tg&u;5!W~&wEBPF4Q@(`0F=!}(Trie3ekEO#dod!atWFD8C+UdzT%fQD6R&UW3ixFo}K77xn_qE|FKL@U5d`pD0+A1tE~Iwj<(y^hYaAw
FV?fs;2Eo&^ib#fyzc|Cs^oo~H|}eZshRgC)UEUe+}Q%eT7ae`;mRNaICj48r(YG5FUPl{b_an)nI#Lb;QFw-H<=h{8`ql4U=RvaH1FOsu&3ds8H5oOmnMnf
<#EnF3Yp`5DgtpVm6*pj$xiDyYwNtk-0*YhD+a)jGwR!0sHI48TXbFtfn4H(oKna22=bTC(!1gBZ&ce-gS($En7_bcP7u(=jBjfF*G;aXVp06j5YaIbV&p+O
UL`b*yUkqf<zHSpXVsX?2SEIHK2*m^Pd_<ZV)4~U9H+T^^=Ei@Bo$LeD^K<K5;Td$nqn_BXiECe39;iQ`43PyK1{9o)r0?1ERz-E*AO|()C2*L8NPX|Ll;H(
em|Sk+?lpukb)<{8m_^V89v*4)Sf85m|6U*LGJXl1N!isuf*fUDdToneY}lH{X`9{3~roOI&`AQzVii^7U4IzfA!+7qtw25B!o__0sNx*z2O^~(lC-E%AqP?
qG4?-qI;nD6|7rFjU)(#FP;|0jObnBEgr<GVQc-N#(N>R=f{FD=WF6mN3{!Np9W6|b?=JaViFEP(HzwYSDLlgWsK9a%QdFk6Wg!86Tp^FIqPJcGocCY-%WN;
b%Z|epR0V~>Tpo`5b=LaD>Dt1TYj-Q&<u5$_@pMIo`%3Z9VkE&hwtGe2oB|ye#yISxt|jIz-1?NjI^L8EP+tg1>i1bD0VNUccViqkQj=FF)2)}^IZt{(?X&Y
6?(oPaS!xW?&Tsfk!^Us#Nk6h-DK%TQ#4m_KC=Y3EZ3VV{lTz(1`#aESd%-}(a<f`^swo8X$s#1MX+9nA`X;J((0RZcwl24V+>=*6eiwN2riNS^cwxZZWd)g
wq#>UkKHuASg0JIVD|x~U^-pO&I955Am!(#D19v^Dk}UsI(D8E`eYZ+9#0nh!xh{;`c#Idu~H%t2XAi-xrnpNHLJArd`@TmUUdyQVJTtD4QhTZmI1^rl@-pW
36Qc>VZM=vz?T9kl;Q(6YSLvk59UG0sz{SDM}Od_I!~kI*=#42`oH*c0QM}ArUXU`DOF(=Tng-tO__%TW6eEku!x0sY5hfaKY^aV48u^{|B$q0>>==20iMp-
yT}^WDQ6Osn0ehbR=U+9VdjX-_j{R>Ej(|=eQkAEArEn*XE_O5*in1zG6k*~IpWvt$?Ty)iWcd7pXrj`DZ`J0brjXKicSB_)*Qw@X)6<>FHzriK>~Wi+Jck*
>AUp>$Sp)Db?kDn%7v$Wx<Dv^DJgLzj+IW$c=I;Q1!gzyg8PoG5E|o5ujj`#gPG-04zua(8|RoJh&-lSTkf!Cn{Z$!IoaL-2QY}cFFYYw0l|38P8X8Jqx`_T
)#}5)mI~}IK9VjOoU(XRSj(9FtUWu!v!Pdbj&;`+#XhD*$|?OvOV?t~YriYC9XcFDzM^SYO%%@&%KbK5+U%DIQ`_A3B1!0AO#F}Juhd#7Bts!E9{MH;R2s{c
Y}bG!0F<qV>&97VEdOuIAGIz$WL8{FPF8;l4G30pn{%#en9JC$kb(}#U}-kod2M|faN=S@gdY9$=w9P|^UkLbTz?I4!N#kY^ed)!rg9@xVuk%qT?Yf+vHl;e
f%7OBcy-id`v_L3>F-?sK0~QY=WArvT}ST$vYB-RdRf=0;N~`2cX@ekTsdf3`nOcjz1HGy0C0P(R4nm1cjBt*f^6YtfBs&F2|Ipp_snrQWZZqz_Y1m{|MJ)a
cp!`$7vt&7=o)Z#IGTHdHsXZKFt7b$J|Cukryi(EjQ_tU3|v#Ji|GeCenO?&LNd(s;%JYO_6c6`sPU|Npr3G9616sUA|==tYF+U<oK^O!ETp~suif+j(h>8u
)TW>ys|L9fQtf1ZhT`(X(vBO8f2y3=@}!ugN3=2WVDPGpU>mujzqSC$+E*#tepvCri8bC$rA7b209&?{$i?ywlcUry2hgeIz<YmT-&u)oYZlL!LHVi})y*+d
!zKHir(xVEe2H*$Ua%QS?K~q)Lj))ZP=9xhOxN3hKIEkQpO~kB(gK#yTV3HUBla161a_~$z}ghPU5?UdpBfo<qkqM<Nu$?Mjyb08vni^qy9_DUAsb0J@vZC(
v;B{cmYJ1S+|Kvmox+J$PpRPv*7$38FXL##8vfz*i;YfAh+x*38>l!P;?^SZ{XohDDhT}hG3zar*qatZ7km}!<-0lIex<55ynRIeE%YI7lwFi@k|_NVp=8r=
_ZMy<kFX~YDI98*tbeW}7Tjp)ZtLSo>3G|=4fZ4|#W3{}OfKJ!?Fbx8sk>h|G-zC8&g8NGpu|O?w@9`-0-)}R^?Ch(%%ae-`ix6y=FMT0_s8A^_{G4SSa#$x
+F>&+qtxhgRhA$nR&$UH?d)n3rc5;PZ<5uh=9m<lhBCKleyh8W>Z}q<yoGTF2C=f=Hcub~Oz`6{#VPjNx(<Nmuv3Ut=uQ|iF3Af(P~z+cqpqBoGTX!>n;jIQ
A>kpyaJR9ex0g!hG`NbsARk^~$TIYA2+uPWO_P&ZQIL%E3>~%+5%zo^nbl7?#jHxlsy1(`S0Z-egVJgkl<b9;x0~!bzQ&k7x)1%4K<si=F*dt_ih3Mj<aQZL
odpb3KMYdGxmfu10u&Agr2J&$2;5Ts+$r-WcA$Dvp#D~bRd9R+<iQ&^c6@B#*1T1)^;zm@<JG-!DFf1ARM(k&kxEuSgb6A>6~5v05(86_d=r<9b2@Z8D~LYj
&By9wk?k>Bl18~(e4-H!6yA{D3U1<VehBMckH1;Vu{_t+G3Abdh8fM|SD{B{=`Y0Uu;GSv?1EAk=ukL`=w2b|(C(img$|PrA;Ne4tz69i?bl3yE@IH_ZfWKu
H5~5YuJR<AFaO^4sR==?x(+UIuAcoj`#)9p@q5Bhd03D56CXK2)!OtWDKZ*c94Oz&uW}32ah|3Qo?ks+)-ysdx_bFRFvSZ<dxz4tz=unNo9=qXFbhB==@+xB
<|vmyFT%yP*0s+s{+cw|{y#)hRjA!t*~snmi3xoA|8`{+UI|78#Od(9w?58!R#cu}kkgieTnPm#Cf*_6B{^&E5{;*+qr=~dD0gj;gy@oMXC@>0K*hP9BWH}>
JA8g3w=<WHp!bE`;b8h1(0EcfR67ob{%2l;?fk>Pn+bMl(v>J)+eDYUJM$(~n+eg?+kYqR1#SSTBS{mvFF<sS{Qk_*bDZe}PWEbqXynBD$-a++L4TOGoI!qS
8X#JlKp!lz@o_A629CiC1u$KL_4XB{jh1J_XK0#W9!_)6{;c}zwUp7emmw0A5sdslQie!^-+k#6*W?h3Qu~Oi8|WlLvU<8n^`J{W2XEOMFnkwaIc8X+m)I!z
%AYq~X?cm->&1J!5{_0CZ-PyXH3=uHMD|8Urhlk+Xvr6RbE|{E@uh8tQn|kXw!UVt$UGooo>Gat5CC}VCe+DZs+Us(qAu}1yj@X{ttSBRxE2ETIp1(1E^lAw
4&Z^6LG@NpvghbVENu}B8PWS7{)ejWeg>)9UP5hQ==b*=m3l}otw#GJK6ts`LznSRR(jG;HySiPBSkNi*dCTo-(49SPu;RgyP7Z6Ik<J%`cE!Ui7qXrSapj~
v@<zv6!k(dkEry+#s%~&XS!i<{Wd>n$ObST2P!ZG>ey6Q(n^S4uMsT+vi13kPQe-Hhjy>1&S_KY;&5{oJQC;ZP+yJ#l11B!H|*bAnHD2Zhv6xM*P8(qKqUrH
r%AV@4QNdXtNo8kzQW)?lA)t0-a7P{YGbR%2v0pzzSUi9c3~LXI>Ykpm6<q8$;tXG)*6cLKiFGnrKJ0^)9F_~oL$SRpk}2!Jg(SQM~$ow+LmRLb<k%Byt~Vg
w513fRCPDKAy-J_NQp8DEZjwR@X>D#I$<TnuitgXxKFlM5!RYkDLOdvFDNvAUed1kwQel_(Kg=KS2}B_al+wB+@K*<9}=HNu;lCTmLi2PcsvO_C=Kp)w4$`5
Z<4&DW!tiGFmpgt_3`X6upVAygCkz=c`MGo6pM9W4Eoh%dkkGnb#<n8GitANvrTh(vWLO-I;|<ffQM)JgQq?{{bUHX`rm>w<S0rJPe@e8Nh7$AzPyNKqsfFi
svA#J^U|bO!@T4(`|PH>X5aD~hH3*Usw;~~j-gnm#Be00Dz=BUpjNq!d-ZWNHD!QEIGdHu_NMEY?ela9j>jM5cwxX}hyVLhvfwsTFr`#XkWr)`B8bFmikAul
PWqCT>bW8Ef_(l4Rplxoli47WY)=8h9Xw?m+}^;Cvyg5Ou^~YWw0jbO-um$NZ8-ho$<{fl1y4d5*6(v-L*m)X&t(V8xn!vhY*O+T@AO))gHJ>zAGh@ka;*qO
q`w~s7ow5hocZRDWzt48;?qe}XXGS;AS>`<nKv9+AV8l`7a#Ba|M**OVkKO&)M7wCVU3dwdJGXGhwneGJ4X!2U3LgM@DQ`p_*DxdhGOrw98sgHc=4;v)j}}-
po5Ik9nbHa6ZK1oo7SpmUt>RzQ@Tr0%mkpZJWj17y6sgsgWK2srGp}XFL-9qCLBE*M++NhhV6D&nn_Z1l?$&7B0x5l6*{@JK~bq(A8JJYg|j<#GyeE<3oHKw
f3*UDVzgz73_~OR>ZOdujFAD-$`3uDPwzV0RfO12xu(f1-4VcJjF_=$*$<f!-fH3u*laebKP3`}(%9tmpSjA$!k6Ec+<?bJatM(^bg1n~F4s*gOC*)m!*CU>
8~#8z=WE6=G>U6b!~s+&dpl;Asy(|nQl4PSoUSC5B{k>B=Wgl1mPTcWV)n=TTLEc2%1>raz0QMKK+t}|^yf?s)AB{%<R|>~{-Qe3Wd%$SfSeD|3GUWA=7&Y`
%7s42y6{ICOwT_QWtM5^+G0nLm$y5>y==@k*z~i(oC^sfYh8*J96b}*sl-FT0XQU>d+cy2Q?2})yD$W)vQmF0y!MO0T-nm8B=5-bN=Q*7V>`hllA^D!=Q04)
pg&T<`|i3<Idgz_rGMQ;WJ!`X$!>YufrSMtf^qU6-iDx)V9BTV6#<PSr?w59-bImJO_GX`SU}bH9@J{_w6QeOp-ThWLci|&;wb$jUC$8Q)v<xLD!{Z~42;@(
V(Km1c0I^Wn>c0maPl%%${mTmQY=nmkAVr@4&t))AI-O_$K!JLRxRH##}>d=hfF%z1g>7`L<46;KVg!Uh}&o4*k{VG2l?;zJDt7Mw_~*b<CW67Ud~BYA%}^#
mogqXOc*#W&BO26MK|Fqaw`IchHVTxV0goW^clA&PCrBU?NA!oR=NN7tei0eU`PEH={5B8)5~(JhtP)UuUW+R9(^Gbj)^<#GU<)KC~dW^(CtKHnrKQPzIkl^
DwspFZ6~NA+eCiprAjxCRzTB1g@L*ijo&y%<|5KxT}ktDEO$oP)4tX0MJv=fbPe~0#3f7=6&!iK=|C0CTDUPbSpf-GNVuQxZwJ4i4FI#Hg#&sCr(?V8A!kLN
=R;^uSg6qP*)eixRW@Kloc!&?%<4CmzzWA$U*MPuICqo7;cvxb#vrQzrv@yvar)!~0*>ScmD&Y|9PKu0n+^;mla@$n6fI(<|8dSCo<1$EMgsE@EZzAoNEd4w
;uax32ZYK9ruc|`XayLi41r7BnE>x|q0RF+pgSvWmxJi<Bu+3xAuqwECGY}bCeD$6@k)tPuqCU)(m2SBD3FvRz;o_LMDReczMGjoprz+9Yb<@2gEeC(J5%il
J;*TlE<E8^;_tlIwRL<fq$0lzBN&eF7givSE%w@&Ap{qwS45ENdl&C>d2N8sxuX{zFh*#*5H|)*khip|RU~hlVYytN<~MgeBWTb<d2Bh^H@JS$dp`QzRtUD;
WN8gE0%n&Ufu2su`<1J}=`y^Nk`1Kdwk~gH98s(m*ZBg=r6o&Phbi)Nz~RvVFqZLKg;p}V8ftY*D61Ue0BBzjQDoKJa~${6%$gf<Gu5`(mo6Pvwks{;8z80i
k_6UB&xo@y9zNQKKL(B;YcG}AtWc2FMGo8`F7b4BBYhEMYOzYuuR2AwCf9}i`6$b@)(ZyZ(l~DP9NgM@UjAR0483SLKM}u#$-7)yTDux%YkVaG6}w>*{D7>9
xTb+X-tual6nyI!V8&(g#u2u*xa$S+v(5|@O@LMkTg(2Z;W;9<byQ#{>n<P#t~3d3yMo5ydBPoE7=Zh2cx`O@;WW`BvVyCv&v($7+^`5zU7gA!TLdLlH^W)4
tAM9zFz{Hf_8Zb9-A6`|QAO71dxR$}kJ9#P;NYcf-?ycWwbK}H9|an!dWCN%NlueUyK{S}f2HcTh(&jL6}4?@UQE?c9~6@b`N@IbLNhC7HVRo>#ImNXUaCi7
#W}Q=Ew)*%dLPp9Smb#iU2J7iUL0gAr*bGv>`qh8bEso<V$-A+5&|@)4G(<*&E2&Ut+LOCBqq9&Iv@!BQC6=GiPj{e6t4<}{w)CAr&6BFZ?!OL;0;nU$E8L1
h6uD%K4z=%!mCe-Z{+GMo7frkJ0uD*Rg67sr<{NnzhA$hRM$KCT?{qct-Hpf>^G{Iy2fGHO~8QwJWT-?xgh*_?UF2%@<7Ta*Zm?G%lNcix=YEG637)oZuPtN
$p%$Z@fwh|5`*bJ_)U{u>^gOmS0KtM%m$wE32i*FqMeE1TnfT<#&0@eoa~z$R_jKOXtj>ntGxv~Qkni*juTpoY8=NHP$au#I4qfsI!6RMn0F5r?_p`?asE{|
8=xOw8r$e}S6vdIN9Bcca$`Cr7X+&5e)v;cQhwG3ggU{{p+_W}`FnFTZu6r9@&C5l!$pKiks6Yod`t_zIhznt$!I`%&>osF8IOx~Y7g;t^NA}Q`;Gxynh^te
R_1(Fh&tC;si`ue&^ebBdBDETak4uL8#U0z$~~KN9omK;n|09*YSQ<%#0OY*U*QWxz>QA~Ng3Mb8i^9ei*D8POd3^p>)j-1sQ&?A)z#O@-S|`&jNM6OwVAm<
cbzB_9D_Rueu;lzicKVRL#xlg?Ilz$nBohTXMvX;a!aH~IGCIW)?ov<kWh0Uy1UE`Tn7YC;Yft>Q8ZwuJ0~lzWMZmj7c#w#XknJ2F<md(#xD&PXrn8q<NH!a
Mu$W`Tl)9bC<wkjv+dk$Vhp%d^B%#6Ai%g-{^1KkWlvw%jtQ(?MF4YD<W5?nOQsID^*5w_kRC%fc!pk+07)A}3AZM=gXa8pkk}c*=YYPzGs@n5V*AGY8zNL8
8s+@t>2<U<d%@2_W|=ZOZJ|!K?-3bg#!>(Vto&y;oedPJaaDL3@Xtw0*ipE(Xzt``(^z#7#;Pcj2C^ElFQ_V$ZN`1+An#<*DH#})XZ<A>DB)}o?ELno*4fnS
{ngOTlH^5#S`%OoSLPWVzjZPHNfH<(7WRQZI{GgZ#b-LSah<C*g=LBgzp<ds^xHCam6XE}&<}}wjbi;xf|zP<lrrk=fO0ZNwm^}KFs7ytmj%L3tp{n}7N3sk
=(0n5`i4aA1!Bk9;QpE{bf5zpxKl#!y>=ct={Os_%;x)-K9)dVlyr?{R^{gOOuJU~>(eX()?@~DZTyEnrxc8NCyA|6D5S@J9;2SS#)jm8GiC*a-KKd_RTog&
Qtpf1x9s4^qW{B0=f|!YvcqLkL?*nleqTN1&n<-(jpYN*ayvbChRbhve&}jHTmIiA@2OlFw~&2IWV4*E{J46yqOIFNq5_4(LFVT&B^h*2=75dTg^Z0b7t9tw
p|KgQR=T3uzN<Kd`>vn^;+NjzX8!&kG;M5nhFfyuAta3{EIFQ6?CJ!xX7SoH#E4Xu>HF`_=lhv@Jo1&gUn*hub5#{0UK|gt)$V%L5SIi*BX)^nm0WxJ8nNj`
6};1b0~TrBiYDh3?>ef9z#gou-Or#_v_*WI2BRk+OrwQZf6QpsBZpPO4qyFZYh=E|I2SIlV4!yo{tAn}OllG0+3&`)ibe#1HWF-F3N?NWo>}=Gno;$i15C%T
i{2{=?e)-X!Cgc}DzeQ7k0?HPc(3Aa+Hnh|!#z1dZxOU8#FY@%87oCY9`AY;9y=g@Be@`NflwXaesoB0UbA*mWV4e$7J~{mIsAat$o_WStC>xn6lNQcJE;2+
pJNjj0jOK!AmO!S0o}UfyO*DOWA0pDms5@I+qkR!mktkbZg;dC-qQVk8d0yQpEuWCe}%b&l%KQw9|Zy?VQ&xx_XimrMI`&m2e=vx%xtrqJPHwNcG?crR0s1u
5c@ukk7C(w5sGJ-i6fPtshwc|2i8j{wWhx6Xay$Y?1|y`4iaE|`r&k`<i|h<-o|}rQ>T)bY8XX)kh-Jwx<bm!BG{cC;H?QC@d%CrG`FLpK7-*Arxy9^-!h#H
^RpX#dW;Ncv<(c0D*l~x_mtR_HDem=zb;L1^ZGPD_E4=cs4P<o>x{uhVbCs0-@A|Lm)eBE!Rm8krusjn=mFCFoYO8HrWSc1w*Rcl`f|HIfNoH2DNWk#QFtQD
09Q^B9<3*45z=~%nf?-OCB)Rz=-w(IJuvV{CQoCZ!ETT`8frCAE)L+KCPP)*6MA_oQZpC`3hun(>x$ewn$=P3nxtdI&bF_hIDwFh&lMgl%;LpJ(8<2B%T8)w
+>`?T;z9?R%{^Gtnjlx`Yc11e(&G~hN-j(e9(YTq4=S+rWywLd5U2&tjp8JcLR>)*t@mTU-qleyN3DgB)7;hO292lij|Rs0Y;r8knOd2#m}#nSN8B<Cz{~x6
87f-PH#1%{2fCMkD`W)5x|&jEaAQ;Y$=F!O7aEUMX{C)Y3R|(2jz;t=R6<~ozSbIyjfUvid^is9dqepW6j6)AbX@6TCn{LbR6GAUFrsvAq>V-#>eH<~I5hY(
C+m7E`*1_B17nb!!xCApFN&%n<6pcKiSn!n#BpF76n0OX<bVkPI<Eh64F%>pWli?`yC{$utNOAsYLOFqp1G)5k@ba$$|*fWtB_dh!({FP1dV)^Z<Q<p@Nnm+
H^VNPZA>JBstcn$!C1GXUbiZPqba#k{Wlr;kYiYDrUbn*v%Eo5WZRi3l`!iETOIN#ldZB3h;OpP(Fh~61yKml{uzg{?CyulZ7swd(!6t|x-MCbz-wOncuV@x
n`g(^RWrSd%%*;91q0WJBlZ|tX{GzA-kZrV+;)p%mtJfKjap+f^*u3*%N$taoNbVhwuxu=F1J}^61$ss=Ts?`muNt|XwZUhZ_n*>=A&Lj6GLoLWH`G)3S86F
`tE~JP3MCX1<uaDW-0SOa%t$L#oie1r~!Ez<uozKU@bC*USN6s+zi=t2g;#D^!4UyqHGz~1YP-J`{%r^K1+T$PcIEAx%7Q7BtYFt1G*5yO$Fn#zn>_x>RWt}
lwN7f4viA>kkj<QB%Qe&F@J*THJ!-b>bFPc1tO=2brKtTE*;=n6!gAOjmUL+8nWW1?^HaB>rGqu?s>8TH}Yy97$4ce##Z6Qn^(jIbx=f8_c&yq97tA^J9?Es
B23M#jsv^wsgP27ra^$71!XNq0fdNg!Ry(J;ZB;5C+0^0bx2>-lcpymIcH0M8Iujy&gL~uQ)Usm2+Yp#@)s?r;NO|;Gm~U1FqOTF=$h725~i7|L<NNI+q6<C
ACA%}8BOU~J}_qC2*`#ZX!`D}lVwxuR(A#TKYgFnZhQ_N9<fmmE_=&r64m(qFJcS0`fM9qNSwevbG2nkHbid3C#R7qWJYyDI4m$~AIc1d@;}Eb8TT`J_Pn{c
WXHy|fDS}mNn#pDV<;RlDtVH{#h&UppAhqfB7&=&<zz8nwUBJrTV)hGdA*^t4re9*0#KYSG`MnAwK*)HX=lb#u`|>@8{E{$NMTDIR>P*tm)jlSgYO-~shxil
?@uP9y<WfY66Tib%1N6vM@cfk-IRkDpBa36ygA*d_C4qXhg1C%K468~)dEh!ZOq<j&F<Q-c!0QHDzXi?{LPjjmlm0muCsi$pE(l(1!a;FpoUDM?jl$ZCI8WM
&UCHSl0!#1)hE3?D9{}k^5xk;5q-1)>f0$^3mwmE|6;76G-9%#Wken@{+gw4&aO}sKe_3czKpRg6E%ME2H%oggwHhnt5i*4h%tE<%{nR`a8`4WYgiT*icY`s
?nuwMv7~Hbkb2G)a|4Ckm%(RR>{%s1!nVvyNIi|nJA<**yXwEgtfX9h4ztQA*mp?F7lO0?m)mvM{=Iw}4V9PYR6B;;vtXBtxJnJpDM=XH?Z5{B98-Z7%f7;D
R0+EMH593~aq^iAV#&R6dZv#|Rd&^$`9YRz9_7UfEQ$>Ga9Z@$I_~Ae=|K?kwtlKeQW?WF@eX0lS)<hniV>8D^DXb^7IC8g4OTZRtYQAcRYVX4qw|0qr<~Wh
hiqoL5Z|E;>;T?*m$}myIxxp*Ix5Mm7)QCPP99jzalfe;8Q3627ihRWDobB&ApaPy`$3|QnW<7QDzXcx&RjD+$~<*V+J@30CyoV2leR@3m!5&pA)sbp(0>wn
ama5`g2}JBGD329=Q<|IeCldQ29+=Di1l(1@k1pA!Jj|pv0e`LeX_;>tG}2?l{_dqd%a&kjj;?OWpTrcPF2m?yhpXE6rt+tq_FGxvSqKTYx^@$jCXj?oDCW^
UNIxqbM`+70Ovf8I7dfZZYlXVD7`_OtejrxY19e(h7gX2ne=%kBU_~NG??D>=a?WpDNX?`ZPSD^%-YzJZ%j-kG`hpl4i9HEUx`N>%o7D-`T4rQ(+9Mhpo4u9
(sJ{1Qs7YB*%-ct*i$-00HQ)y!6v&l+x)8S)D|6x)QOYdna~405~Vq#9gEbGhBVU^70{*tVAkhprLh)ueG*teg{bvO4NbJim#;bQhd3P(dM0VLZUw2BgVyN3
n=W;Bt9#i|fjTB)hvc5aIcu*92fMcYen$I%7lk|H!Xy{4DGb27yY;ueW$Sl^Lwe&KY%<^78jVqj4|>gLF%^4aHZmtTf$NNA>~NA6G!Op=Ct5=cSxV3J*Q%Tr
PeHcMR??9PxV(ku2-u()K^@joK!&0ZGKUBoWZ`J0AW8Tq{aY;_yK_`svou6JS(P4s7Ab)O+}{)&ZuNoqV;M^69L`;hjI1)b;xuj}a)N?naLs6nO1!E_vFA6_
P$jW)y154<fR?urqj}u(z2d{K(+=51a7Qp|5I5g@85pd#n<z$?LY!8ZZ)^I%_2FAm5E1``bm4#Z@d+t)FbL8Wp_hHK{I?gookBUP)n<E6ukLQ>FM09Y)I}T?
R?pau7@vonKg;kYb?i^%c(7L3;|Kb~Iz>ifA41a6@JF`gX#*uYcb(uygM&msd2=)=WJSha=p|T_SJ*hlC=I6NH}pl~Nl0azauYdJd|))3TlC<nJCDySezOcN
qRc@hCI^~XQX^tQ>YVw2IV>=eQai!@JZ{zWl~YZ|WE+8+l>ijyNA{2D0+&J0NXkXl1%Fs-{-HR1BM~(cO1Iji4v;TpH08zqTfImlyZ?vF7xQ^9n62pu$Sy)P
&5HmPM1D|`ZC6}~?3gJ>E&msPjhhEqilTQ`AINB|mC-ucl`@3E&BgV7dNv|s{{?e!bv{8qvAW{#O3P{hZdfOE-4nKF(L?{{zv~*68ZIH^Jk9tCn7@(#b^Pr^
(6~Q>Rt6S4Mc?HCW(EO$2mgRIl&q@Knd93?0c@so_%7!=q|&*HDe=gCcjr+;+FI8l_{%xgjn$;XDr&Z14TbE+6IsKxdTU^`xwdm>%r~0t&@QH^*fu=byo~R6
WA*C1fhWoO#bL!hRL@J;OLyiu6TRM}(I2z1?`S;jm*g=w_GNxVWbN9w@G%Y6hoFqcNYg4YvPXtl!TEid0q`{$E_|(FCeOlYKOZtogX03+SG>K-R?h8-%Xa!a
<!JQJ{}KJGeB3F|+QvKYUG9Y&l&gkMMAyPazmrs;CKKmXAJdtG^T3fanuAh3-Md+4eMWzUxg>Cvck(={i==ak=uG@#DXGsiG!vU;#7L`61Fp9yjYs_2tfn`t
ZUP_pT*ezn)C)udj(M{fqG^G9zu?R*RC;Ll;vNYzP65luH~~$sO9DYsc>|@1mfAOe{o8-o8XN9Fv4TB{3Yiq9V)J+|!(AMB#{A9}SWl(`tdogS2!>H6BSIZK
eK#Ji!m+zctnDi}tQJ)C<9sn}ty`6fD)|ZoA5l;RODB_d#xmXnTq;j3t$Q+s08<tJ(5u56i2AXbdk^C9`J-&<O%kb4lvFk891+<=a49{D=X_#R;dng31eKdT
dG*tnt+%pUL1Y%UodDxYfyMb_W`3Y2auf0#WfYjYV=hVbYSZrI_$r$nD57Wi3%pgSGu)M}mMCsfgd2K$C6ZR$#pG)46ITuST(QA%BarY-hADo)uV}|_rQieS
dr2UF>vlwfg9q3x8^!r4LLO&7u2m^TWG+5x>AXQA`s3E77R~fp<8^ftgAjoLYV-JG@XnZKj`<5q%F%R;b33Rrxr8GuXnVn0JI{i#tMsJCl)S}0uId}shZjLn
0wBO^MJ!ce?`px>=>#Xa&GjXRi?<2sZ7yYwyTzv?i2`~B6%;DDwr;JXNR8F(I7!NAVp=AJ$~;j=y~lytPIm?Y^d`iT9-hacDi3$SUr{<qK+;~0R_9vHD4@VE
1-xHm)+agIqBX5DnU4NYx-!|c|HsIXm3O&F2`fCL?{pM%ZN#?mzS&Uy*AbE*fZnZ-B5p<h{yXaDhB+4*D{y2r8^2jyxT3l=J7uPl)c4HA{<~-H1d(2VrXOpG
S2KmgXSq;;CH8GOoZzn~RG6}WT9rtw{P!)Cq6od9LMuskL(U7eo4?)m6$y1uFWI4@5{j=vaTQdmS>ZYUMiE`oDaaSnHPQ<*wM~~K?5v(A(JmZp_5EeNF!n6m
>}XUsUZl*H62<qEQ&wc0`zm7l4uclzM#7vRz|mw=5Gk;}s4mVTb?<P-RCMdVAR_7x?rNoJKN~00L$Kauml(xRkrw|`^rMjUI5#I{(l*y~jp|QX{k;>A-V~Eb
`OeN$`)W>qgvmXJLV5;-<Q#?L#gpRW*N;P4q(LGbGwIsOguPp|EVa0i4v$K@ZdLGh9wnE6)7xVosMGZb@>zU}-K6%V2sy#^cm*R|YV&bfKS~BMA^zSH;r*-L
sQrtZUzvikf)_}x9ia5F_sql#$mIqdJ(^x-#+m;=GymTozX>-8^qRL%5|7Q?-*s#PpwL~L?zrwL9F?uV-anL~cg!P|txif;w+|*>tO~W-u}-SJ{1(MD9XIt!
VusM5X_JCgMhz!;F5!j78*8wMAhO<WIEZSfifWt@!hxNw+g|79heMxUKyP;)zBr5g77lsehgIzV*#|(0Po*V_#_NvM<@5pocJ41!#Z3Uy{4vcS-f`nlkol<g
!?Cj6T+^q0Sp?(yLNJbUG<I1lk)=-xKqjZ{mn263@umGgYMHYQ?5d!NHnMEM{{nVs^ifvOy0ay1>$LwS^D2~ri#_P)rN?LI9;ILaaILPyu;U`Jr04?SMW1dc
GHw>@-sE{JYnGL6=(y&aiVAC#EzbT4YPMb}!y>VM$E{-vq~TQ8rwFc{ZHPd~H6++O)4dD?NLqAS28(i18*}AOi|@_3jy>;7S*5wfwf5T(nCI1$KyB7%q7vva
_^<jp&l-O6O&t!E0%giwQ00&KMe8KQL`Fh+vN$$<Zi{xVzdcu9mm<PU?3T!y7*oT=5_{`UXr5Bx6Pe0$wOI*@IB}_cw+M^%o1bC5gEzwkWuQo8UsOYL>Q=az
JV>DHHPcSXFAT(ZlpI**!w-3qA4>Z7B(OWLkGR#<3kqRlz&k<4wj2FP#_HD*_5+Zrto5)?D~l96O@f`K7TcHZ7R}V-jyZVpP-7cEz<}QC50fv&``vQJKui6g
{U6y?&j8skl<shXAl2%FQ|Ywg#P_fZwZ9WUc<@*(YnzS{3P1XTUX@x(R05X8OH-N7hI>AeUGk$QBU<@0DDXLOF{kvvFfB7kOgp0KCpzqSUk~#1njg{Z7w7Ti
BDO7>TFrGEN4yp|ZsC^;1@#!w<IJ&q)>lOY?Ptj++cLC}H^P0u!N}Zby=Ek<{l$Ec-47O}x{PhhlzP6D+bfhx89gP&u;NCM7*Fyqct^9VP|*62i?q}PNvt%B
r0oyUHitTMc@6g6P8B0tSE)79{_(EBz;3GB6C*w-`a!Or$9SV#F7cFXk`ExE&ik)#dEaq+GvPq(zwgTO8|wAhAS(Mz^xz~RlDO~C$Q%21Yx83L#i^&qc+sX+
1q2vQEz-TQ+R!0Pn0{Xqw-Hf{R3{fBVBjn*A=2Y1R9Evh986T<GOp0ie#@S!me1^3NXA|Xh%S57K~18$55uX@QuP&2HI{$=y&CEN@lZe<QifI2fq3JzU-z$h
X~uk#q(BM6Tphz^kGwa_3}?arv;rh?|C(f-3aGq|VQ8N0+vuHN6FL}%L%&^b;Debhj_A1>yTkFIt*OjoQzbJ{N$IF79$<ADmUG{<So@17)%H7B+Th@z_&qru
comW7CMG_j{;!pU6*TZj%BF?H1;qUw7RiqF5J5E1Cc;G!>e}PyA8~we?m%b$PP0A8+cTz;E@gQ>CzIMStf`-5{Ok=BGqYUt{;;3W+``{`s)e&9_IXEtH_K1+
cOaH;w8FQ?uTmGG_{v~^D*6H0L~@F01rX$>-wBHmGb{Q;6SAY0M<}4b0G#~#QFLMH{k22W2Xg323x2$A_;-4e4Z+Wnf#kia&1@I@0%FO-OV{a1F7}MZ)@(x-
sC(Qo^2An$gQR$Rq-etAQ5$|Td}~t1Bnkbc$@75MdQNuVgrPR>az~+Y>KJ24>3=Y-lOGrN_4RGcws2JY!Fl+}&Mry<D&L{*IQDb8pk!~tp6ZX4BBg|yz{<i*
esa>WMAxZkfpZ73Q`mA|fkjtnuyzfW?;Rw=L_4Ez3J1D1;N8MGl-udRF`X`{ZBpr)8!?i!Jd=n>ozKUT)#dM;?2fH42munfH+cVckhug5g1$p;*re^6)6N6-
@gf%Wez8WycGFp$IDcaT<WSsfZIZ|yQU1rkpv9gxM^>xOS@lN-bOF%TEn%Kndhy!-z9W@W(zH(n0eEg~yfNrbV=|o55V}C+^?=WWg~(DAB`y6rL9!@VlZO&H
)uQZdi-;@dZI5pB@v!<RNAC-6Z-?||;JtF?paCI9g5xEUTc}r-{wC_a<WEO;;_M2ULxhRzMvT-^o|#^MF>WHNgOedJ+D6oP#(mmy_r^Q;nP+#AhLN$+=G7cj
AJ4$1S-3~z{4@$NUrlQAYI6vsZs3BB&?LoT%0COrb&lY9a~fNAvd|8sztb$6Gxo0)hMevp{<sMSTGVM5h>j*>s4O6^@W%n3nhdO}3|f!Ict$*6AmlH-brQPI
Q>GeU*r>ew6};fA8_}r0mCmimHFI2Ct*3h_6Sy2a$1P!99=L^TiCJ(Ma?nB^!4P8zv+0m4dPg)Z<^ItLPSR5_MQO}~Nnkp0yAbVKS?^#=4Hzn#^Fi`=xwU=@
GqPJ@mKK))VrJ1C522p43mPiL!PSo$?EQUfN*S!u|HJ!)K%&$J3xOLy$c9L*zyTx;HK<R&kHI-k-q;st*sJ&w6G8;vIr4n$WGt|^<B09(odW9QHD&dUCgJgF
Ve1uM51S#NwR04I4?7c!&tnLoW?SNkRLFu#ijRTta~NETP3P)KtlfMD-siuTaF!*J9IO$$<dkx^4}NcvZJ3*5fy#V{)m$t2UlMy0MSx>_7csOUG|dGNa#Gq#
kiz_{z6&;j{t5cl8dOZhO!6#IM6uK-+>apV9|2dizhoGpi*lP2Tl<~*Iast{XUe;dIPvY6WK00KsC;uZf{ccaCZNf0D|s^J<Ct<c&!<43c;H7KASyBO%UaT{
Ktdew96lt(l1L$bRshWKb(uL`NbG*c31leywc3Tz_BmpnauG(F|M#F0+h`RFHZ38_el7~AiH2a*+PRjWyV`S~hZmZThT9+O<H9y-OJaRBdq)UeZf;FtMVuk&
G7|k81G)Qlx*DR}jas-;q~*mfGjfy65qt@+k4++@um@gf@6!NiJ~51aKjQNlazTIPD{Pjq_uTBf2}k+zl|V>cD<*q7j<Q@OE!GN4MAaMJn@qbgtv)7<DJjuw
zy*^IU8vbeDE*<GMSL~1EZe|fWO*N@(9dBYw_ATxAJ_1|B=6_sJFJf(dYNL(Ja^$~fM;=?onjGZ){^Bd4B!#o>oj>w<2*7v3A3uDt)^x8J&34)LNr6OOKanH
+LPt9)T+hyc>7!}qt1+!R`)j$Px+IFD0+NK4J<wfB`}-t34J;n$-q6KOPtRENEuK!v>h@F5%|qY5GM&#d79dRl;=p}(fMHi#nkzHQm#;C5IFq%feW{h;t9TT
@+G`m(iLfsFWHzUj!c9ma?{BpY{EP%?~!1T9K*mcTAlPWt0?aCD>CY!v)0icL)F30LZMOo<QQo3E^8#)#f!Fl2nHqMMvIf^$3=yTleTi`8pr-){Rs;MeM9tG
_tM1^mz`Hc`<YT<e0#J$%7=Eq!c;iF_YzGEaLmMT<DgPze1aZYyzOKKa}Ocwh}sLsa8(`3%x}hbbmkt4TUAJbS`sRwr<5g@0D(Y4qr!9wc-lf<pn#_v^>+0%
WpQz;{5$Y{>ZO!K0N)yueET(ihcdE_98iZ(-arJ_1!=CH>V(L}dq7*Bu_)J)I!|~}Mgy{yBRPLO1snsA|HGDr!^}(eB0+91LSC%e{huwSRz!`umVTcrd(e%f
Gl>=y!v<IZdlT?;_W(3|yml_QZa!RN>qP=GS}qXkB_S?XUM#}OnMnP6y^7ZcY0ip^HKLb%W<*ABtU<7EV2PQzKJQcrq>SFJx6;BYV+oVeda^u<=42teqd?3j
f0f4Xei!V=p}U#udy!ZdykDKo@eT0&ctK>xz2igWFz55f{u^{f^E-LBx_*^|VL=XRkjxa@8FJnDyj>TTdB;aF-^%Er{(JqQXO_f0+I|U`)USqJGjM5j<p1wq
`^4ifo$z~6tp(t?TllW&=lmD(+`x(w_PP~0gNHI(ZSdceh%$BOjM{ilg@#63A(m)j>vZ>}J8Rm>T&Bz$-qJ4I$RNfaRnq&(`(uZh!TFzfIa)Tniey$@6vY)g
yckCbz+L&5{Ks2yx^$XO!7|Wys%XeCeU9HDX1Eqh%n1Y*HN@D6C)nB|cKl6>-Zz>psX;L*{|-B&2me4Z*E!O{@w~Giz%G$PTn0<TiRMHH;2Wynke{%(a(>w=
w++eS2Ap%?g;BtB;OznM`_z7;1w)k?p?ed#&2*Af*a|H;LVc_l2siJCccW8JZ2eu~h#DQ4)ZH~Y7`RukirnIUA}uPfdWhzZQrR7$oPob-#rucvXnY;?w5{jt
M~u6zTIQP2F`7u4I*};yDi*{pEhrFY#P{&K>Y($@wR0pnZ13oLH23k{G$mgNS0wy}rzGc7<+L*uW|Qq{NicdwqLYF&7z>*7L@W(@GOq*QI0ovU*f@!B&2(^a
7-PJRi{cYnf{x8QJViMK*Sx|sN<bIR&-HAySdC$LOcyD2z<BRNNP)h$zaqMHO$V@%g^t%)t=pv5ZCK}YF`MPrB?05$gyaZ@SBR)pSaEKAZGz9f$A7FuJ~ULH
u?&YdSW*($)wL)M>;8&Z>~d1K#|!@LWvwY|J&<zrFl{}iS?Hy$911VN`lMA}y5XTfZ};J`?KJlEsB|%zsVC$%es9iiDP1gAxmq-qk`Oh(W-NIIJz|I;_%Lpf
&SJ*(ah(|fv_s3PKt1?3qAvNoj|$$#IRt5l`3Xr_Ehu>;5b?^&)o4cJSsZGYh3WJ7HD?iF-qYI{bg6Yz%QdXhbWt(sQC4{|pbWTM=Fpzb7jKjCofXZ#C{@e$
zIT3kb|26-HvV~e2d=rP2e<5LXz|bmq+cdnS>9?Uy+#sTts!7g!(W9DZ`P0Q$?tif?hn_mY!vt`K_&z5@c*vKWJIj3K~A^{e#?7~z~Mw#QG^GA5h;ZaVG%JO
%TC3|=3OSRB;zx*-Wv7C@6L(Uo@_}2pO9`omIHNVx|pub&$(#yjhcNd0bCXdL}i;Oy>e(S@P)%hBOR+6u%P|A1swG{?s28N)X$m^yC~Dl9gSgBN#YxclAAeI
Z)cGRO3X@oS?f-HSpB0d5l-5gowl+ky>EoF2XY5kWx|(lK6_V(42|a1TxXtU2mfb0^(-`C)*fx3J$qJ3y)8G#r9&22*Te(700RHE5rn#RGrT!)Mtp!t9HeI@
SdNm{K|%jItf2FL?wJQ13{5q45lGAHSWtbf{O~CRt2r*}#A3yKDKxA2Ue?mFe#J>)P#a6$-g)8mo0t0!V<M>w+;#4&u1t8{Arlt>tBZr$aRe^`H|2>J;)uCH
H$-Tz$k9zIj}X@@Nk(1qf}-1zP3@UxI<QUqqq$1KFt@AvS(M6=I-ggENzySfzjAHjO>kPgKm_vThp(txnuii{<cJusH0g-pf+nbT1YmrU<9hV<+LAwy{6|u%
_~_^4b(aZx-U%1XaWkrP2tWzAai5B502Eu0wPv)2l;;TOB6%WGavaoJ1v;V|17RBYWR5KZ<gI_k?xupFo@9`ltTov9h|RVcf|GYdC`%Qf$KI4$b$AaCdwIx6
lBj{&B>M18jBbj}Wz*3q+QRoQJ>MuoRNVA~C}hSNx_!sPrmsi03beRsUCFc%!1a2Nvr9!cDdCQFUPT#+#oGK&AbB*ZUwudf-DIBBfn^w`)CN1RN<bu=7d?ii
qQ{phZaa@gk|59%4~Wj+ggRrPQ}?QBZ{`MBd22R!Lx5(+u@D61j3{$%!b+W(S2UHf1hEsB(1OTwYPx&FFi29_kFeih2b)DFNVNSZeMe?>1i=bEjK`EcM5|}*
O6Y)ncs%0DAfqG%#3_BftWaYU==;sCWehnU1Dphzi<5H~&o$3o#6iV)E<uOZU_x`5(PH7B{UVA}N;j_3MlH?J)vxOW8%hQ2=xS&4U;8yILS?ZzsfV{Ke~I04
)s-;Oh5tgJ-^k$YXx!4j4Ht%I(QcQY5VZ59-@sG^C$NTW!KWK#`DKVIwl1S4Tzo~zvK*_wke9E#2*BV<=;?jZx`4bo1zWZk<i_=286pR3{@?bDYZ7-?6wqqG
MYuux|II-O#IxYo>@AB%%ZsJ`R{pqbq$2CgUc?56&pJS8W-W_feXwO;YOm25bzjgnT)R-=T0-RxkqVG^`>|*il+52>rQs4<#|ESB*+@1u>YV|p>L}3Pfz|WV
Yz?Q|Y(;M1g?+JUU{ZXYN=>UKQ{4fI<rtYV0Lw!<#v33b_pmgiQQ&@Cs}U|V!uRS8o;5RqRYOTvV=|D?xp{Y#v>V^vz<@Fc<bW<*AW_|TYi8@jh`CSi%%b7X
5CpF?t<#1gNSYWhQ@WdC$JBWGmiTu$1RHC|{W=^%O43Y0!YH)Y!|fvM6&V!64JF!T0sfn%HmIK`ztVOP7Nv0f<zRX9jr7n?CBE2;hGNaKA&&ZnM7|-G$3tTk
3F9i?27IgKT$VjavoW=oaVsFwG~l*vvWZr+>2uOWRRMiVuI0edBBnzry%K;<{?hpXn@VNNDeZkgewqGmIe#W#XBi5+S%PRt38R0jhsGdNHqss9$<CO$JIZvm
1lSAO;p=^sk{q#T+a#XL%R=1N2$*G}fuhryV{*ugu9xw&eS*kB*N}pI8FDgeGcEWlW)-zDvIjNae^2C4Ml^Ufz*%2(t!0B;$SPb9?!_l@wB3goh0?(bE@km-
?E+7mx^f*>jZk+-9_N8ZMS+YCIZ$OD!?NC+?Uj{SBP;OBWd2o@nOOcqZ65w+V92;iF4(NXLPhZ}EL$)z<AW@|QMa?CU=ys>8QBnsLz6F1>^&^gpvE+Nd5^IC
znbSdnEzfum@Ag(V63ve4d>Y-g5J?NBWZ3#Q2KJl;RXox?G-1ir;{r&adCqQ+T;d`3MV3sAXRv`P1le|?Ygia`7edV<pYsR%hT4cM5l*w7HOr&t&P0Gf=R=}
$c9ALEwxu4!RMe;Qzbp^uqx2N0j??X3@iwH>v`nh65Dn(k-&pcHim+uJbE9^UJ~P3%O!mYkKH=lRKb&^DJJ6DGvRm@b-WR9Js`+UKdoR?QTSncXxDO8#fQ3?
hBD#e4%lpI+0{%@g*o!=F369sxeu+sZ_jtK`J&}I(JRdauqlp+wM~}A-YG@!x0xXi?TkNN;k1zUU#m>i75%XMjih~dV>V%7?G{%ZQkZhZxIWFdcN0wd@dcN3
Ixs-XCRq#_D*zt1M~Zb5!Uj$LrI;f!Tyz+MV)kzMC%N`V3KVi$QLr6G)$D`ZHj|<S*@mVf>sEsP^O5;4CDrH{kzqdy-bhi*s3d|S7RU%29;{?eD!irXT?_G=
4xNjaTMLh`ATt)W`VEPHr%u*M;=3K%qS30`p)~6}Vn7oeu^qpH+#FVoIr~C9-b&lK$uCOz9Mag+k@}u(Umdwz#QKQ+lG&Oj=AeX(-Jqzz<}1svCxcs5v|wWP
e3qWEa%YhgCt?w!#oIvPm1dsfn-3Geutf%3q5&!3fY6AXixq>uaY-d5zE7@KG;WGYdZZa&o%*SXI@SR>6$mu-8U?PZ(t?%uH2ovas*ZDyLh{XT$Jo(3u-<a}
CplvIA8O>X{JWfcW(-zzCu`e5U-V?d5_qmp2lp`v;O8R?1$q(mtao0C4H_`q|2~rTtZjO*55Ank2vF1LysK?Cpz|yy><vT@R!<6yT2;@={~-SsiVX51<{(_R
Wj>huiZV0WN0<^+AuhBqCa`ZDa=1kQvOqd=)7&nu6(KJ>5+gI<uWO%nn3{bF0spb)H>t_zWaV9dOl2~=9G$|jZa%Y_K+-}j^OypQOqDgU7cqi_%={mrzv*0W
Af`j5u{X{vt!%$Wt&WWS>0S&5QQNgZ-AJECQiks*`c<3Z4hX=12g(){3xLq{3hDt|Lv$?l$go70rcAnGi&D4)b{F9P?nzZ$4{-IT88vS$itv!T)3!eT-(~Xy
6O^Jgr7X`o)yu1DB6wwYx&7aIt@oR(E8zbhX|%L*(-x)9yGsnSc_8)|0F)tSYb^Ix!_fMdr+g@00{S_JwoP_hg>um5<*u~>szTsFEF9-7G@G%$WK1ElnvQod
L7a`#jF1Wk8_E{lx7p^|jRcpKEGhDoKmFQJn4G6<-#yp6q#gvZi~>Q%a0m)k5Uq!-be~_B-)UX=f&uj?=(&Vix7$RdcL&P;3s!TxdW+j<gs;d>e*V4Lu-{WK
=bTx6611bna}3WZ{niVAqaJ;KEBpO_UL^O4yK#_+EK_;~08X+_=52V=>H7h{6#ymOhEFyRpR=WN%jD(z3s8-&ZH(qiMtZ_|Sfpp01g#YhL+HHnq$t`MtH9BV
^}?rIN*TU0I9+`K$wJW4^ES<Ekfjnb$rZkAR9m<zwjtDd(-I2PX(sLUn7JihLpqq=|35W_NyewDqF7<76tcm)N(jlDg{F_BaGXBrg<aP@_}ft!>;MIz)uYIH
i$?ZQEY715=t4nY1kEOkchOnw3w<Drmg~HCF+El|_l3yBhmKvY9GR@rC|&)~nlxr)Tu90<n*<J_bO@z2D5uhvJeoJINI27~M{7!MW^&56$w(s5)M@a>&#<#5
uu*`?7nLm%beGT#iQL2~J;ZXHbfF1M7VonBdj>@QXpu9l`GpGTcd3egB1W)rIv|OJG@bEOHlNe&k(4SMry#8sT70HzeKVu9gAG7KpLh}Qe3v&fL<xyPV7YWU
8*7!J{#lQxsP=Q^f%;elwuk}mvAfigyS&oKJ7*x!41993Qt3mwJg*a!0+v_Pk=eDSRyY8!9g3R4?u$729@8AuyX5VXF!WoNnsWbzbK6_-p7j9r&`R@OKDuP>
oo!@|#Q&Ze|DB&!V0h`?5VrkBa@T}h`aaoS<@mHycGf``2>VBV2`cCr&IpviWJSns^k82s=fO+jU7t;iwe0-XR1j-I#VH(5G?S7hov`|Fj~Q&SwSFcaR^aRK
HjojdnfWK_0Y)&1tfRizW9D}pQ5zaG#CAZ|Il5l7jwRmja}ukv{OR|-*llChq5gqfl26NK_njmdC%5|@s&R90m6{4gZE*0*R*wDq#U_95)2cR8WuK|UGd|~|
dVc0`zcntnTK{csEv+}<3s6@}isgmRuJV)u&#ro}IBL?@kdy&){ge8<iHr|!+PEAR5}r08QGGRQJ>%5?oQm{``L5NWBl248o^O0!5fBPY!dmmM-(WyQmZcly
kbf54nu)3Ot!z!1MI?sQwV|#m0+;9%c+)y`|Gs^fr`7%ZT~iDYv10NiC5gU>yO@6NbSBQ!Fd9VSr2SYfm%jZAST|G)5uE7(z<JL|a#QFJ_}U)NG~#zEKB<7}
WA9SQ?sRNxYL-&ai3zJE^Wl?Z*GnC$D_rGsv-1<faiMY@<Hy7NJz%WOTG@tY&K@=Q4|vw}Ev&NP9q_;BG&g}!l70Yt7+|1+x-SW9#pBJ{W{)S|W75Pvjk<w=
3+HXcp*@D9GJ}N@tk6BxliLPtxP?wjDWYPecB#@=UgqV?+(1HP>kfD8J&tRuk>zH$eu;Fq%d4i5EJ_Of7H|^*uRpZ)!duiz!5q2wuDvvo^Qmwthw$|4Zu1=t
cenvk^#~gEMg>kUSm}BtviK;GmaQRU$BAYiJA=;$#}UeTkUXsn-y4wm>nnvD-^I6yrJhq#0$iFbtBWz$3~Im1OdaE;UfAkKn$c;cQeWQ#^YCcY7YCpEP5*Op
VZv#7#nyXqD=D`?-Wz}}T)K;i5wH@@{X=C7a=7qoCWJ@GRs~(TejyfxH(5plO>|w4&6g+P$Dkk)maoSYdb(%oc9CXQ@}wgmD;jR||Mj%sT>>j_ZY+Q#M>yzk
aEvhtTz3=blk%-T{#W~Nb)f8ixm%{)cYP@+VCFQLV%WzY8sb33duCd~^ApQGb+8Amnk;3<|J9sm4$8G5ks<swOyHt3GT4U_`uaJCd-dBj<axv`%>Q2Kr9da~
FRW905gBlbyo1RHxwX3=30<ij7K*?6g&!kRkoP*38lNl$k+WRa28%*GYExo|@~Kj`x8}re01m>=bJMYVuyFDpO~V;xWT39BB1{R;<{_croUR4nF5jFJ);R+#
b)~AAS)r!}HOhnP`Ke&^O7^asZ``ks(hyENtd!E#@a5{3)ELO=CRr>3V@kw<JwSoE)UdUfz8ZwIAlEsi*LZ!zsEnCrY<kivYP`qoToLUwIvl$Nm5A{n#g~}+
w}Aw03A_Ce2R%g|moOb=iw}KQ0p0^&?e&`IOr`}XU5_ze-#0JEXsZ*c(jRZR<AEYh8dyB$(LcC_baTFgBivW;a<87HC!g0Y4!W@IfS8o}fDFVVhN*2?B&F~z
12nXa5d`;gj7`&!j`y3hUG2#S!AfU%|NfD=gU)>g>Eb2Dm}*Zt!QO<(wHgHb-~z!#8@SmXXZi7*w(KiiP>Qj?g<{+|3Qyw8a}&|_ZPP|1cF+}N$~lk?L$7%q
QQd<0n2u#DY(%7?RsV0SF5PF?U|kd_q{IgG(kBI1$f1qqot@mYLN_;1MWX^^Cmeho>Vtr&nsa$5`d_cjqA>Vle<$uF1+xi-UYS8bCIT<JBOzW}vK*48QmbG*
XWwW{F)7{besVx7hh1mN=7{9ANL;P+jr}Icj>P=-j%gWY>f276MNo-;)s{t<7b!$pyBt$iGtvu<&XdiVdx|X=+$C5Y08v%`mL+6487-Y(dmj!h4H|^1EXLou
tM1`@_*ItGXMGv?)Q>2y+7iFOI|c!&N1ndMe8CCEF8ORhkdvQ>Foj{(!|jF0n{{jS3Izk?LV@k~0W!4$k>;9E_@kSx<y@kg(>h#JH^)u&MBAI8{FmvEFR-&w
zYFS_M{#zY6RcBT*d6*eWZrp9%dkzESC0QlqLR5TbxqpKBV1w&;MCPyzS%SI8oBYMgWf8;Rk9gx>A9m5>4G1kFF^6Byl|Il#G|?BQx2>$nE0+kp>dvGLu|u>
O3%mb>szGfq|r%JhOY9?0N<X_=DSL8NbZkz4Oq&sDJhuemNOOfoFt<1c%U#t(SHf9Sdo6qM@Rr5K!3D{g?&EFdbsIj==f}I6ag46To-@I9vsyU_)EB;cBL3D
2S=y%upLk5olGT8AfNNj#$9WDQXUH0e*L7wlUIMgvsTxwBrcZg7Vl_43=HG2x%`Mbl)1V<b9NhLHC-*t!qFR>T@H(t23mSjwGU06WT&)iDekuW3xHVrbAYH(
&SJ9RVd4O&-x4pkPe>oU!CtC6*P~Hcpn_|VurfG)bPIMCH91spVs9!o>S%qKLTPoOpPw_KmD2wNtwRSW+Ce4^@7)MEdaAcD=EAlGW$5-y!jn%O&&w7$eDGYE
`C+V_%H>0!B6ev{L}Nm*K2*M3(IzX&MKP_hcS;W$S|hOd2ux)2upJ&kSiOxI(i!sa3b-eFgZ|Q=2nH!5qsxD&2)KAy$~Ivu0O!LIHd7h6*(eT6wEyU;=M@9s
P<eXM(2N92<kV>#uih@eJTt{=j<bGA&Qf7zj6)kEqP1+T<mX#6!`bbrZLVJxd=Nx^cdZ&qHE!{?9CG@<XJ;Z`uFfHhr>RlN-UZCk<BEG=$Htd^H6&(wT~hI>
yY||u%npan@4*tIS}orcFSCP@l066H)z@ThtTRqU+^4m@y!$bkjs6=y{LGuZI>Q>oi?E`>Q^X-GN1&SHl#b0oZQKkx$h4Sx-9U{dsGh9Gz9m4P*BJ6s@vRZ!
X8Okg@~7iPX>RJQ!~fM5@jIAN;&&;qW5H9%rO8Ki`L`PXfCzIyGvD^><fT_Yx$b@DX2-26VWq%<u3NC8eJucaC-2!}HhOy46{uM5M|yTd$|~KT*Ci+{%2aqF
H))ZqbNa90Z)9<^kwtCi`AF5N9Ae0_R#Xm5se90Ch(svr2%t(Bj%Ji@SCSo)OEY`}nP_TMj$-7KeH2%zSz>B<xHR*#gh-suxI0~wuXe#E;gVJY6qTZrC)N($
h<b)PLuC^GQ#sOa3@82_Dl%${02Z_|Ues@17Cyq6w#Z_LkQM~^?PFv~X~aJ;#ibV}m#CLCFS|lLk}lJ%8@8|QaY;BgD=6u@sj^O~iJRKVaGL2mUE!&c&M}n1
n*^HmG{VmUk({W8nmFD5#egU#h|P)=IoM`>%!x?YmrRG@SH%12_W7-NXV-a<X~IVkPll`idi=R*2Nv;o)jQ@dWhT*KOO_o4#I5+Y4>%&mA^(|eyu&Zkq5~Gw
(F)iyhL^b<wdDb+8NctB8fROn-_-CXO2Z#e-2(&de%10HdUX46s`==H!4rec_~3FPK5uJP2NlotCQ7OPOP?p~H42cc)#`i(WaA^m6TZiWuRXzOEDi<eBn3N>
gG+K%j@DzPEj!V|s19yhnmd&VSMWcpU3`jxns7$@AD^>%OK!1NN1lC@Ig{BlXSQdrCl7`ndZ;Cw5htxEYfmJJ3OI<CoL67k)MODxQOX6gDrCo2**Lq2Vr$tW
+v#o#l5j6lS?XafJjN#DzTdA6%>+rGPRg0=@%mY`M<sG@ubSm(H%MA^k^ga45CX^PHcsz`^MpzL$HeDo6c9I`Wq@t%hg2{OHCX+WaiK@`7^A_Ic%!=-96zbF
iM~FHd03E!yAzb?dc@6RWluCTncw;!ZsVkXm~a2RnH;x9&irBf`D^m-$e!g$GT{mt3zRaULB<$ImO`~w;uTkYoDj}J=QfjR@V~Q#e^9p$p*Cxd=I5ONnBF8~
u=q_U$)|r&d?HDY=MbI9VVNjX$5#-}v{-JTdqY=2=Zx(mZNvcC$9mTa7Bc@7=VXZ+{5Se=`G+-BBvF!6p_LTK+G{QNI|0-wf|**^S$R0lUSxEh@)!H~LHh<H
RXOvaoI@lTazBpm<5UR?&`)s_jTpV63+Ngc6uJ%^#b~Ni0E7VUtnyY6Kt6H#f8OC9h<nGF@Ro%25VQ=kWCX^jCNV&E#UM<hFV!dqm(Nkb0|EB%hxSmqj+|84
C1hDMX5Bza;3gj=GuzF1tEXTVJ(U%$Rvd*;6MvS{bnz(flnvLbYYDC39nlm82OA3Tp7bVfWDA#kY+)7&USp-A;n`(*|8=fS>Ki$_WJpy{YiYgT-5!$o;CNY>
#sCE@BZS2G1^v<Q=dB|ZMLqnMb<?u~DOenQS*U8b?5YrEE{3^#JRigr76P+TjL1U*YQi*Ek8&|Q{@yB=d2TcKpB)Kh_q@p;JE-|AxN}#+Uk1;u6mxV;?eeD`
^Q195h=@lB6*Y6mEQ?#;F-L)z=mPcemSc7mcVOfiGj1vT?f_$y2RhHzB?d7=|78d$(>;t6OY-;iI>RB{Gz&+TmdYoCg_Et?dC0eY5D&0I8iZ@#rg-n3h*zOs
c-{gPpuSa3v|cXjelPAzP?3GMtcE4F!&CZ&VF^&qPgfssC(7V}8FQV1PC17oVgqAV30GZhHqT+x(~>B~c$GvXu9DuYYnU0CQ-MhQLh0d4iXjnis`E${5(F7N
aBU67%C9RyPtwju<AM(o1Xor-xD?CWxK7%$=G{%MAHN8&i?Hk9`3Qin5e`vUIG1RMNC96w;)Vshhf%I!ZWU<)g1M*e#|J%{TAT0SeklF4!5#4A&DJuBp+qzW
-Q6RDy5NHNS_K9fp_6$XRo>xSsFh^O)b?`Hm7@dFvea9LHt$mLG}SGjo74}6rz@bZy{=REEr*UpS9De3@o378oGj2&6>uFKnQP77Dj}0A@M~=Jjxk|DUx8_g
XKkU_ZL{EH-Wt<6JLEv((vf1EJ!+*j9Mh)8AH^Z8L3)42s=m6$^*RQQ-<+o|G&HbtX2Uwk(uC>+^K5%>u69uFfjD|u%>`^q7--O2ofstysO%kG_nShI{5w7$
OF;SZ^U_jA`b?r}@{l2+88T>p-?DR?o+@o_AThRTg`@JeGxyuDt{Ohmd(ckG`U+DpI|<eT$rxZwV5H??szg&+ybDO4!j-lq$@LV;AMz1{vELHV>^3ggld^nc
Iv4Xu%eR^-lbVp=wsxMR9?6Owbh#(7icWl_oWG0XNEX@PC|ff(2Vu;$P&)=0t#>q*`9m&onJ3xQpmVH^0{@ig`uCGK%r(0~EmlT#^}rbB3Q`i()NUY{Zh3Hs
A6jiPnvK)l^`lmT^eRvyKu|k>XpXTj^_#qb^}i??vE$B&cwdyS{bRD4eASa7Lj-57b5K*Ht;c4P3WD*1SLYCoY)%zoP!0;2QDpBN2q8cM51^YGjo(5jM{?xY
J667aP=Os8s{V&oLmXUwrVL0Y>D0>w=?mX<s?tT3$=LV0o+e7<LV51ppW2-8dA))i9!n+Abbr4^ub3gdvfJb$znnUYh56^K{`&gMb*2skZ%XP5h*BD~Izf1h
hx$0zXiK}$V@V7Iex%c`PdFmQU*p6yg2D0jVB~rSP3pqJ=ltTyTlaifT+f=za#X$29@zOEy{SUmD7VO<Uj~jE<3%0M1awGC?5yo_ASA^<-Wx0(5dUgg^2Ee6
a9frfGzuZ9gbeH9Nx-x?ZeI4>nc1J|5{)PvdV#RO@jO10#O0p~%8#Ad<}Riz8L>24M`TaEMJs?gsV2x>yeA0QlA>i02bsnkjEaR{5}_k-YF~DAo0OFUw9`-l
GpgZOrvG>hXt_!XOHj<tk@XAwc&4%K!Y2GOX(HHPz>y&eX2v8<N2~7#SyV<YJb$wi(mRRf%77#p(x0rKUZ8515Yn+ILhnZvPiQRD?K|*CnO6i@6cyTK|HI2+
L@{xL!YiI9MQ3RCb;IclxLyF80sjJT`PMx^2a07N7+wIgT(I~7eioRWzUQU0$D)6fRl<^iGkv}1c~XoWwb_klFKuJt5%MnWcnW6L+B1{<V$kJupJ^;0*9@rz
m~1H{6wF^T^nM(VNJK)VbjC(=DwfjSbECf6@$6Z%l;ill#^#8vU~+??i;uU7H&Y$Ca5}HK^pZ4yn*8?I54Y01H28HC^adL~z)ket8W9<2*nhvzw`s$3?(_v>
kU${5hWfk1vn?;inYS$J>s`pJo`2TgFJexU-mM0L7x53Y3IxQ=&b9mIm_`#<Vi=a4LB^mm?~^Z3)%cWSyzus4ddFK%Z!y;l8gFO_*eG5^1}0%-NDh9X`xi1%
co5B3#sZ2n$Y_^ArV9gb-5zX3WoUZf3Y7rJo@K*VLJEP+G>{~Uj50a!o5Y{@WbCG1jM3Sdi?ca?@5#hy!pNmfaO`4#JNp^kX>Wv%ShT)e!!E;c*<AX4YMsdg
O#y&`#gqryMYF6Q-!6txNgvauCf7wJEo*))nSu?*#K>WT^?ZgQ54^j{MM+bSvG!Tcw0kmq*u=A9-aeO;O>sDJ^Ap{X#*N+rWP8ogk5UH{G5=u^QF`y|ES>wZ
<x+yoUn_vkf;Ilu*MRwh5yAQlV6v~Q4^-Mev7YBYdkqiO#P&r^JpbRcHXWmE7VB{nRw*}`hJH+@_k7|u!DUh9_jyowE-B+`o1B=NDb+@ltH2Myyo?WANr|_>
8eH3sR7pB>=shsyu>g)3w<x67Q?#=Ct=+jTav*7u1Mou8{GyNRyivkBr%~%}gPq%*M(2CjQDnw1)+70!>^ZC&M`|YZvkr2O@8M!ppu<z8C)UH6UVQMetCD;~
X_w?4HWi(bNZ2p>nd9<vdlR*PC)bWYp3;8QF9V614-xm=usED#tYbunnV0eB$3&`PDFD>c;t`Tl448BMF((gtOc9iJsnq>23y^@3TcUZN<+2DAK6!u=PaXAG
JW0c9cq*anJ02)EtJ&K_E{Yor(L=3KGhXA7AwaX3NIqLjPchPS+V~j?6{7(uI|gpr30cv;^Uc!L(gXlzmW39NpkkmZ0|m*Bp^*w?GI5xn$;3p0WJAr}Lb6<S
HCNd9+qD|RmO8yekjo<e9k~LjZ#+m@<4uM{nguhiVL6&1j7F543F|){1SV$W@ff%V=Y7ZWq;0>z+p<JV83yByfV4SaIYF8lB+&k}tgo@5Xk^8zdhWk%lF~;T
uZF&L*UYr`#gjg=vAS6a8H1#F=L-EN#R9hV`<Hhe0AqgYU7O%*zZ<<;+|XSq&itOBQ8NZr(O;_dE(Zbtx(|phenJ<p4wlro%ZR+!*(HD1cgsRg$c`ZJ$+(@B
CXj^qyr|wZ4(&H6v$<f%_dO{`Kpep@+m=mpXCEg@97+wV5?}UTNia23_%Aj)NFs3wPQ9MvdXkxjd6(9F`BF#0h)dvdllvAq_Esx1!fKMdd$N4M$U+eYqlnk@
1ww=b5Ob=IU@&qfM1qwIX_KnMlu|ZFyt)g7$s5%TDr+xDmxj6Y*JBklGqCHXeb?>p0Jdl5SX%TjaIF1>kD6)j^zuhqu;(Gi-U52^=qr5<KjP{%i7*D03GH>-
blNd_*jC$5nS@mat&#3S0yZEqpd3Rw&tt^u=m``L!Wff40PhS^*X%~pHlJ$9pFbPmgsvw-bUBh<j62*x!Ih#2+uS@!K^eB7h(78hOa}tp5s;&rMhgx|1>1|~
QJMUXiAUHig<%#a1_k>}Z$vX19Pz&VvaW+tS$q_J%(bDpo8vJb&x*KiN&VUctJ_NtboOM3WI!E#LJG`^caJMZdIx1r54n#n^Zy(z$PRtwCTB&^?!%Aa0*sC#
P(E@}ccL1uw(pO}cDJ-~2$@G{u@=_<J96B)upKEM5Y0y?QS}%WqC6BINU2+pPPVVQ2|$)&^p&D%62~WDoKl^$&-03NXU-SQ(t2>6plPQmd{0%tGcJq5pt7^|
U%ixGyM6a}1rCSnIis`cG{>a4h^D6GK*>AzT%q~n0H>XK92mxRjUp<mO>0H(-9C?oEi~u2_ni$9-ii1+s*p8q$RIoxwe?V5r1#)6FH4XHiOKbI`uj&kuAn8l
7MfmIYxx-P0NcAUXY6oGo){9!WU<pi*9IDBVZGJKu1cLeDp{t%aL1zq*SR1HRH==W9F!_w>g5916cXJ?1<*KN3r#bO2_=o0C4oee2bylqCBAoz)aKFY&&?|%
z}J%ScZM#zB_G%Y!wSJE5m;UX_P~E;#~;K@y+2AcBeqp~Ac6dN2x_YcvL^Cw{Pn=Qw^ik>GCBbj(P=&qjH|dC3y39W#+sqqBr&Hr7K5hg5hzub1Z%p8e)_Ej
jvmTwnl|_$=CIZ6W;YL=5pMmk_U?^_({md>DCuUvUOw9!-(-D*_EsH2CD5zb)50I;V%mUS%ZNixcqAu>4$gY)bCe3etNv1XA~e&?Fb)4j7UXApgwjp$lsJ|l
ZQa5sedRPZ3qV+?u1h|!e1XYica*va7jc@b2}_PV4<P^ALb()U`7V!e&dD)XJ&lZxgK*I;6i$F7v8^#;c3HO!b9g0WV*2NMGyE2)l1`RFRfU2mjZ&>pC)dd^
52k;BemHk5Y&OS!P~eJr!YNL&&&j_1hq$8-OWg7S<22~IO6TVIiT6P=2Y0(b%)T>-%=cD5jS=bR*b@=wQ7NUDe1sp*ka!3*!*Tv8lL5NaETeXDb}^&|@N(~&
%-UMK>`fo-5()9q2wkAq%s!qmceeL7+vhXNBCUyP$C2f3VB+5B?2hqe4`f{sRoi*pTRYgXBMq<wj=)++VrEqAeA1%w)$0CWYd;-!ef%$KL%)^UOw(JL*)h!5
Nxpx`j!nCeAe12VA^p=&=;`;py~x$B(ws+rMN=@p(+wNiOljTi&V_naoR#o=E9EEh`8AX>-x{_@ftB;3btnea7zR2<VAbkiZ%v)#Kxn8@ToVpF(5Qszt-@gX
Q4_mjEzBzyf0>;0?h+Pv#w8zj9Kp~seS~aR9nA$C4IF|QCM3HbcC3|8NF^A}i;awQFE?U5&S~-Ig{`L7`FJj%VOP}izyZUUi23JDpp)+2%a<b2daRfTl(JzK
Ce{=eZO;{z$eb=tf)r>J>6@T!S*N}L9O<T4H;<bWZpGvvBU7#=p`_x!BoLm*Ab~+em$!ETqX+-CSgKMBTeyk*S44+mZ1RQJs{k1LDgF)G43e@2A`0dKf$SZn
=_=d^;cm&zdOzKtQCCoj%@D%rm`CBfj-<ev-)L7kqH-enz@|fY(6BN;?6+~^ER5X@k_Lr%wGOzgDX2I(1Jc<C6J%e9<1ZZH{SH_IVb>=wiPTUwSga+J*G5KQ
;gjrV_G@ux1-l1e{kX;3p+2p;Amsrw(`8j{IdaV=2y~ie0(Nq>N#=ldD_)a)lWqO8!+?@+3a+y39Tr${4~4uT)y&e7$XAI|y3+Dz8=}d>2t3OX?eBB7AdJqJ
-Lc+Q-=*RiArLKeos%e_P;Kbc3(}F4TnE)-XxSV@Lfd@^HcrGf61c3TgiN5ofYz{+cgD;718D%#9l2qMuYz&p^jrnbkkmM$j}l~M?&}5i_CrMkhrlAB+#q}<
2X<*fnAyufJ5P-(cb$3+jWm30%Yb##NfhhIAKmK>LWj$!-0Df8YQmI9B@fwnJzGkFTXoNdHy>cl>IX<As4(5tB$JhQ3*H>c&6%SUgL$xSQjXL2S&i6@B(VZo
K)gu?i#rcuPg^=&sWM5gSqtoC24meu5({JKmJubbrT&gGx4%P+$b)RYqi*+KP^Z?J>T2}()37VT%+NJ$rX;Q@blTu(c#+4a_-D_%Vj25{D&1tuV*ktZYlUji
AJg_yCztgS^$^(#4OIBgZ+=5Kp-&{^9QlpZR82AZlPfbhrD|Fhoh{&F`nR{Qe4vQrGCxYMkIQxs{x4t;xL;~}6$bpcF{@H7&!Km-T=&Qun1tdi%Ziek@8+ch
lf+@4;ac9R-Dzc5UI3N|vk#f&ZkK%eJKxF@c7)Zs5&!$(Kr<ylsA!kFH=QGZ&mf0X?c){KLvn%p0`vvLPGJ&>%6Y3Jg)Ym4R<lde(|De6)ylU#3>o$C5?iYd
2cy+Uv6r6+X{3KKAl<HW;|^puwqRmM``!|`E+U9gn~aHZ7yioFi5KVJDwBbsM_8FR;I)pRgAF_G1&wu)1L=poTj#v8?bVkX3+s)|$3*0Bxi~Vv{z1{pWsREC
4_2a%BPF97>&Eenk~6=&l+%9MlchmDb<;k~m6(~(zpj@QMbo&`%?*N9CIKR%tMBrOIPXyh-!X1^UZtJi-ep-fGgFAL4=Kzf&#!H4oKC?pgMhd()4^aaRvjM!
cvdEqbG8P5X+!~?-zQWHOH#RO^5JES4cAJ-)@H^bvfmse-!V4BsipwZKlieV%x?ML|Gv${j0ud~KDUNEL*aHNjeVPt7O)&2L-+4X;7lJ>nJE*Nr7nl~yUqmt
O<a=lAh*HR^{I;q2_m63eJ_|N1}%C9;6@xjuu*c;wi?H@!jULJOpA&X1IRrumK9gDC9q&&49sK-b^+0Mp&Q^X<Pq?77GF%?r3%A`S2}$~3T?#RKWc3`)}=MK
{2fd}FQJ%;$j6nIzm-Ny&CDf8E4zRdq(7h}J^`23(aI1(EtrhZHvaXwVMwwF@DDWu1>lm(gZzcAnY+wr*rP{}boudHADnLtDMRj(aUTTv&-OqdkdM<%LpN;M
VJ=2wtTV4%H8+C3CB7m*><g7a8K||nvVKA`%4{xUr0n9vq6<g|Lcy$Nr*b3pM+JaC7F6Aqp0OXxrzmxzn9*%|vJuW_@JEA`!W6(g*9Z@#V3yT~M1Z_(e#gY=
hd)q`RuQ6s&(k#bg!X_ml6sC9rD^hFb!;@Ik{t)>U^ib8)P{6k{i2uFjUSyG`96=C$d6yuVNqr77k=qG53w=G1BcNIJG{@KkzN6$5xTiU)HX6P%&*`l+6KlX
kaPv^mY<p22oz02Sw0x7MG2Q?-Kc->9SH`4VJwHBvHGS(%y`WnC|b(AS-KFhXueQYiZf%LQ(aIfLCi6W4RpW0+kR2#%A^2$cfj)c`TWc0g|wA~SN`5OH35!7
nL{&G&tS1M>wtZd0H~2kJCR5!efn!JMg**EUVpM5R|L{06eCEEg}5LoCw$>#qM*!F2o8ue7m)gkF)M0m%&&Fqhw<+5?0$NAOl#cr7}T$rjl94EF;9dtl*NF_
wF1_)gQD}+9ooHM)n;t9_uhH7_Rn%hE7K9upbg**>915=`~XAvEqy~-S=dxsz7?;VF!xP;dZX0EY_e^3+P$Mg+%HYB##W18Je2?jU3R`_ZQ|WN-+u*`RB(Oa
HC;=Tl8CTlG3i1`uchA=@t(V8llWjWT>`JT?W&78wOuR-*i~$)lF5lQdPr9sA0u^@FCl22w2=|L$J?US&m>RPO#;|vk$8xqJ3kN8;k)e?VIT#HXng#TxNRIm
>nvld8^gM9w<mb^33alV-5rGvsS$B&E}eL6e@TTAw?pB|S1f((9unXHDBb(9!*?Dw-f<p}JMhmyHgFJW6%FhaM=h*W74d?Pyw0-nucRM2@ircQXaV8FI#Fdd
8;hR2GyBcIc`T{7lj-1QtJl`KRmDk2si~{Xo>c3LKwp-c{eGU>*1buPq%(Coo+J>_w$vp*)F0@Hh-Uha4IX&YiwRH8HIL~|jjU%ZWe?^%^kpt3?jd|yVwO7*
b=Jv%w4Re81$tw~=9L^s!?BNBr8k6oxm|T?I2l?9oWL1j%!0bj;}}SC%_nt7=vtLLrB*9^P`G@_TmvhvaT+6a;}4*zv2z&aW6FSDu>gAI3hqify{xpDB$R2U
QJvRC-sc8&)OSh6N8JLgqdiXU2f&Wx4_aBKAY}WN&4wk<*jPT4HhW|B?j^8k<wqy4sYjhYH=FTSUaSh$*_N>gt|GShI0tA*`jLq{!}<HBi}HFAw^on4x2Zho
Ja-woKC@nK85JkS7NeyMF5^p<xm=4V2Mt|)ca^Q)gVb&Sk`nwY{+;mD0MGG|j12jAu45XIWJP_ur-5Yrd6*qow=EjubpU3U3uPqHyX?IB1{$)%0TNPtlVxW7
R+M-@*P0<U@U%PW0}i-vmozopDyF*=eHrSrMr#1F*B~{Kp0HUFMsLSEa;I>y;3qT!;7{}*dW!(UkeOiek?xhGn)gW_J0^i`p~R&{LT^!1guOWvFW?P^X~Aj2
++GLWoCi{%UmjxL28A*vWlHGZ7zV4fMznQX1wkmx+EPGLh{U(ASGj=MS}FOcdK?~-l-YpH_)pyN{zbHJf-y)0Y~0>X2gaTEv=M|dAEl6=dUToO)XUg;#3K(1
KhA^BY5gy;`qyXfAD18Fd+E8f_X<w#@3n%2CZg7U(8tmM6(^zC5+1L5zi$yCg!PXE3AKV<uNqX?2%xL^0uAt|+vdjDC7dfVv%*wgqQ9auJkA>JF-Z>m4{DS>
fknGR;A#KVp}lYrT|4J3D~e|wd4_4&#QW-^y8NnAF>6Q2ADEyeSHKi`NrYlssE?`eeZ9Ees}=Q$2@9!&<{Zwk#|yW8WgRC^<p0&b*q1XqqpsH<y6aPkb4>=W
>Vs@-@1#n<8wgm!f+^4G>TERgUqhUYalQ-Yz|FKL`^fCeHeB+O+;DGklIaypLm;fTzlW(8`7Ik6-vES<f0_Es4rj%%cQH%*RGlW4#7$@#zs%DXLCW-0e0B|W
zEiSAPk53pWf+;U8ZU5|YM#@DB%GC!gB`sPctP{RFW61&U=>h>R^W^-=kyv^F%0YYBSDudf>h~ga^y3+i%1OY7{AOznD}ZvJmwEzivc@T=f`>&&sD-&V#}va
L+wir86Ge(T0&aAJlu5oOh*4h{!1m$V5xpBdF9rFlp7}33LecpOY9Rrz;s@VsR8IYOFE$(-H%6<)t_#SWT+KAm>S#Mf6&4i7E{!Ho!^4PYz~u7#{+Bi)vBO~
^BPK8xX~N`xP-3e*wVC}v0Au9E}TnO({F_eGcG|d)$~+s%k3UrAB0Gm%k@MiQM(d;U)&OcZ)LlISR_eu{m!SmG@dE8JX}&lAT2wb|DHN=E5%m?MAe1EEh(5j
{B;<H+4<Be>NxOWERy!E$tBcaUi}djABr+v<92-Bkqz^1@3-&EKW_s0+-U&zb6*ZOzJ-*sm;ivV0Z6+PB~e=cGdD~h;eON14K}dTDZ|m*X)=9~_O^<*TzZC^
l%#)f){m7}&}lblts7%g-LXi6P`E-0jJDegoY%(@13qqn3r_;*FR&m!f!L38hkK#Q?>QfyJu(o3T~YRK8fy62&?TeIyOoyowGm7x8FbI`1xl56Jj=rNEa8HJ
ES;mXK^e!%;)g^sAW92e)}%w&Ku2+97E7`<DjApJ{4HX9g=ls=(`c1HzIn@AKj-C$smxPs&)22|6vG)nzn%ekxP{UxK8(fdMYm1!MC=`akJqU>8A#`H0B}FH
lOm}lP9cpXFgESM;sX;Xa9Y485xX9ka-}fmgTm>M9xE=2zce`cI~R0v)}7Au&9|Q4Ji$S~%~bv3Y>ilQxV>dxv&SjGz{P>rFncW?z=lRWePcag%C$5*tZxr~
4U_2R0B>Wkwq`=+(o0(vq(>$3=|5X`C>w};*gDO7#}pvx-fe!v*T?xkXbZ~R`lC4xZ!%kRK!^xG)rnbyN#s%Rm|!Ctf-*Uo@-<ngVlTINoVXNs-?mcKB7Ib^
BHyoSD^TP%&b8_sUytaxv%d~Y)6ExqVtjgtoN6b>H|lNwA_)wiFiH;s{sVEv`jeRP(^lM6_ZybHHw{hw|8u`~J{f=}m(}ty$|J8@c1LnPhYt3Ps$Z&&YJ5@8
xS%Uw=aSq&_mjCTT*{ghbhrOg+EUerF16m=rT?I@Ahz+|RCW3QGB&IdYRJ(r*e8}2k}R%Bq+I=`?DS)*#Mrx1fKj3B{pAhFg>42hT6Wd9yeqB}fm}Sa4I!Us
f-XkY7Aj?v0H4VJq2~DOlF=js4CFiib%_piIQ^+xN{O=ME9=N2pz0x_CI&nf|KEvQvL5A3=|_7l$pt&23qD+!lU_dQ)cO0*Kj&Wd1H*<XQ)`K;1k=5Ol)|BF
C`NmoEvlQU(dsl|;3BTSmbfcW3cx0S<VLkwuvr3=^n66m1Dzd%DL6t6<1AZH6YG>~owe0&#Q>aKNjNOEPVRp^$<z^`ckQsw&O!4>0R-VAjsB7-YOWdvehlWe
^;G2W5bhX3^gd)8c5|X58(I!pf{~2G^9{3hc({);WzHr(Jn#&x>|<HY9Gr_;M@o`mO0MCjA<=Jr9V;-?_sy2Nb6YH_Z(GN@DJ<ec%s|AZpyyOxvi_e=Cj%uX
bDii0ptN!d^xlWBepQZ+JxN5ot33g(4cbDAE>Z4$OCQkSV*<lk0k!;qGimZjl3a%Lqd5&*W^g)c*>DGr$&zfj=3aHGkb5+7`q%G2`}0jN#F!)fYq;&OZMDAV
w#3I33SSl9%<&uxgCt(9*AF|>eYTx?r^`6)HeV#p+Y*?xgKF_L&(J*rO1nhkESdv;Z4Lf{3U4J^wG9O5riAgiUMw1D{PHcVa|ONxf(}t9NB>Pf{yO5pk^3OC
(@Z>L#ah9lcLe`z08eMI7vp|Ad)R++ha4DQ@bWORm!3r30N2Qs3|bn903_)xTkk>67fP~2kFj)-ya8S@DPQFZuT7aELfQY9;RnG7J-Lo;%BVZ^JF_S?5NFMk
{$slGf^@S(swHvx*88E<XUPPT*;e=9%_er8P>PPBNjADCm|GdE<OkeZbXSOP3Go8U7Y+DK@x$F(ks8F_7MsJ=MjbOW&YNwm)bZ5H#Wux9h3h@F)7LT@a}Vr8
x0m5){_Gpz#QeYK*)G80@WbN<);P1{>UdgrATB6!@j+k<8WAaGd>*;qRL^b*pQ)%D>|=a+eq*DZ{Ra(ZeY#3ffJfYIJs}`i(tf+uuU}S8`W7L3DiU$9IuAJN
40Vsk3CV0O&-o-^ZMTpO)%_zN;cI;F_YrkA5Sj!MJ=I*Xn=2#s5f4e$^jeDjn>({C`|^8H5<X}oj->Ja!k&GX;aza^q>tMw1?`5{K5->PL*+5{yT3|T_J3=N
v_`3WP7}9eZO#P)cSY&m2az38WQGq56g1NmH#Y@*1lOny5@E$NH*-#b6*`m4CC1SLW2(!%t?RHU>JbbZ##xj2)sjaglSf}_u!b%Sl_>DPWz!D`9V?a7f=IiB
n@}W6Wi=8pwOc!&b<v6LzE!ss;iPo03r|j2&1{zM*R5;l8*xyGB}$fIGE02KcbXo0%J5X*v|lx$v$EgIOai&hazY-lmA6k!wW!fj7a6IaFI=s~KnQyS6C&4y
IOatqVMvc#)4)K~Io?tqFPXm6-O`9Ww5yUeXLh+@r4mG;MMZWQA1Ip+-?(Op4UToMOp=A{k2}T!6-l^nJi!TOcHecC3tG4+%%*Hvkt}Wl;_0=}NifB0kq~q;
*Y2#~F>0bdHFA;oD+MUaW_DE0ey&;58EbZvq9=Yb!zR*G2>FKB0@OMOYg*n$Q;uO?x`glC%bEI4X=EW_*ItjKK`xu?Woz1j_0rZGAYy5?F1&t&Y8x1X(;Hkw
)t>GcHQ8!p2O70y0=RxjjG>3!7j?cN0m!7;w%2&wS)7%SL=*-HTT$3@-kp47gp2e6Rw!h<8v?|p0O`M{4P%NfEl{i~BWwu?Kl=ig-0Wq>IMcSF1>k^>aXMjV
3dtOaw1||M|K5UP7oaet6^X~BTP%K2DR+;Gb_rBdsgL=>Np&Xe9b1s-fkeK1RJPM5lrlQl9h&Red_fa`=5Kx$6mF$xe8#6bpzw|lqHdW<GBYxN)go=9d4p~a
oRcp0`bjQ-9{P<ggWJ|OyNeKNg>qhym;LmQMP<?7Y=Mc8D0Va=#H+qlQC^l9YU4Prumez(o%^0LHNeib4%2w$xJ<mY0n!?wTZDF$c&}FbHm(1^0hS|Fh)|Pc
fDnAB_-7hDp8bYdT+4`_0IpsE`fWd88;$A3Sd|mwsPNpHUx&SIMJt>OLQPVjgK0G5z%W3Flu`Nvml$gD!kOVrN&H)>Y##S_wp}2gmFxvKSo`@BCJ&=&6GVGm
*baS-<+LUya~;cxvMD3vkn99@?BHDF8+cz(kM{{}^!e8czp)B@fK#hpU|SECyPh6G!|^@Vmc6Kr^vK6BcIsvcBcYR)m~)mTZVq+3LP;q0arX=VspAyzCQYep
0rBc5jhj&Zf??ID+hwRlO=+n|Du+o|)YhFl5N~*gi$zR*EYw|$z|O}d#0L2nz82l$U~2$WAR5R)@9wJY0(5+o5so-Cz%umL6_z+dYp~CH&eSL@aO05#Nd>js
h5yqMLLOecsV()TTsdTV82905x?27Quc_B#q9>x|ygxFQa*7H(gLt6t%S!i{UN!sPk1^!&$I6J9udkrOFpMdD^HJ96GYff<h&v;iyb0iNl{IxQUZeqt3me7Q
KkqF+?w#4VLg|{D{FuB3Yrk9Ndg|F%B(h0^4LU0od8NhfANF1g;M2BU(mH(`UxT5?3QD*dT!Cjd;}-(aEhL6e+5=UDMo&6SsWB7^ZESHdsbO*%T>U|3adk_p
v!kCN;zko%z^0D0U7UxH#N+fGHbWV1+MM-s>=d*cY!(WJ-@!_N4smfV8C3xxtYjl(+;m22p@L4jOHL&t`6Wu;XpN5B@c8jtNWm#WCWN%3ct!zpl(`Y*`hhe@
JdR+4)5t|+dYvHA*5at!n0%HwWIFJIkx+hT^68~ncF_&<i*OIK%p1kVBmObqU1bjAx@g|9d7f#ChbPhDcPeDxyrizHAhHf$M|i&<7>W+;JdNs`Ow4hTV$b|h
8eitgOTk2zoF3d&l5Hp1fG-zzk^!sT{&msap9w8L%L8kY)9aMNkSx4ZmqR`$*ZV#ay-$RHLohoe4-7^Q$yGaGz=(==Pe%6p`Bf1S!Z|o2eYYvmFmAHawz5E%
7O=oPgvtnvO$uhyXT+P}8a=uNzUl@yic{T_2-|4e>A5o)@O8fk<7w_;a6kTGXp;?D8{I0{_y)8e{fWaDYoFXR2sDE<3v1SfE+ajkM;7_{V!z;k5#F*yDqTXh
)0_BUx6fR5W-gyPOz8`}(=znIfZI-X8cA^p4PLru;JT&XddAMv4}}|_1wm^YbSrqshJ%>+=p{}_TE|8FJf%pR3jCibM*RQp%6l(gnA=_TSS}ref8!a-;sHWz
P76cDDZ@Xkm1z_3c+k%(!Jy9bOLMERN+4pTdj*MoHjpY>uM+=G!lI7%f&_4jAC|YTP4Es~BgkUhyF5oj;pMKRj{&Kpm|a`^t*00>R}Jh?3AZWZ*a2V}Ap+Js
Wxx``#2SIXJ<CIC8tRQt-}3|hzp4?t;ub1#0&L|T4pWj4J|Ks7P6}n4YQ8w&luvUppr%@_>n&Jje{L1?RS>)VV=e;`SlHF^5{XqRU%Ycwe_V)y7b!w3w4ieM
cq-<olKq2ME=p$~G||_*pAGR-Iu6v*jX)r?b4SRgRGY%+vmVGS^Asy^8=5qNwW%JLSys}LE<=z8_Bt^!V~<gc8I5X?rI%{W)8!K`@$Ivgcola;n(JVo)6_ye
D8Gg}zu;c~N2cKsZ}>~Yz#SaSj*<|Pv)=eqZVp>c869d1gg*tWd;!HKSHcg`uVj^-pC=`y^LoU&=Hh9XPhl=>&ZKduBr+yzG&ka3&2B?6sH}b6)o}p8E}v9P
-wo&u;tUD?elV)zBRzVvV2Hf9vlU3#nT&-HNoCWx0at%8OuSj<J({PabW4*Gma?=Hif1Yl8`V)tXfF8SGtF*dm8Xb0MOQ*QkP8sgh&uoLlg^J*72T>gS}PjE
d3j-2v$*F4H^*D!1@0N1OOX8rFY9#hklSe@JmLT&)!}n`I%CyI@U+b)T2ZdFh_706>0rmu+!X@%7f`$cBN`mb*k*8!H1qEya2E~RMc|X=yp`xi3aT=ga%`V6
rqj-U_58Miaq5pN`SXs}VFSF+qts_<K?T)JXqpEX;+RSvD^Bskq*>m9Y>FDTDrBbOm-#wFSo7O2-9iI{vGoJez3o3lmiVRciT$`aVEZ+=UeK_vo!!m7*_133
PnEw7g?qcB9hWWuq3fUc@plO@OH@ZDwDNJ#C*7l-hX~lEOIbCzET^hVs}$Kiq|sNSIMs2AdLTOFY!^|hj5~^_+jsj0qF5h*RWIYc_sPa-F#3-Po_USvIR{y&
(OmK%0jW}?8=SFNdo17=7u@Ai2f1P4NDK8=x^T4?!o6cm{7oPeVmW1it_wr^qgZpK8v8iO;sp-}qJ~W6xyMPAPBpk6{MRpANHmCW3H1I=oL_}#3m3W}7*{}8
I%|FM5<8W0M6SG)Q_Kq<aBhQej7Kh<u(N5<dgrXplUE$J6-9q`<37<W`@cW5;aPDsS&+u}n|}LO_aXXnT1>1#>VU@&dpoh#^ZQqTcKz)-ZNvWm&cN!x^*H<W
iXm_`J)A|8_3AqCkEF(ohng@cyLa$7%7X$`PhxG9ppv`2=Y7>JzT=!5A$w_r?&MvRb_1_#euENoV%AeYMV(xXh{WV?xai6Igax;U1Km@6p!{s@NhJjN`P8}v
R<4mUekLx3;;ql#&W3rJK@&cI@mj~UW4Uu&Lia2y)|@Ckn47(83u~H0{f6rp24o!iLLb1<8%3F1siT5CXTU)re!~3#Dl&yegZMbIKx4&ny?cox1G=9HA915f
TX&F$1FyQk>Nb+A^CU_%8%Hl6q1bv8Jr1JwwAdj+rad<7sSR@6)WHqEpFOa}1nskI73Jx~4@TvvT_BLQU80l4#DWliI<LpKncl$z#o~clT#SUV5$pLOFmb$W
iQE5s*-|j1edMKKGD%IeXf1Re7C=3XS%yt=1q`J7%>tXUh=>`*%hpDonzx%RJ~bS<;BL!=r;}=!$B9qZhqCjv`~^_tGOoliVN`83Xlkx)x4t)Ty>(H~igbx5
BY0)LO{b$JW4rWS+(e%=upI`b(%dV~i77aNCG-+m9^EmyLxEeCS{ViMj|mEx+t%o96}2`8VE`xTT`oGL3@Gv-DC<F&A76I-3qRnZazM;<n8F(Un9hP6Tqnl8
&TkLL&6PBe!q2wWYDM{%X1=voOY-3Eh@w;ucvXGrRQX3qAuPj$1d&7w+!l)^4wK+}5<E5-T{*4Vp?EIsDBb&cYWQ7#Yh-&Q<30>5`j>lK$xTs_#tkAzJ1W%9
jKY<ZHF^E73;V-SKK6r-Mw2ov_?g!*eUkTbr>$i(rMw}A87?;VIZ!zNQ650UC|g!U_aF&}0KUW~Q@__v+jiypv*_nSq_YadCeUcjA$7wzWm>1HLpM?7VVhq^
5{PG23iK%U@^amX`mY;}q_W@E*_2|U82)X$16R?2^V@HN?gI_NX)kS}ijYGLZhnUU{=e7vrDA_q(W2PCw3sGzBqjCwUrtu|(rW^+<<hJblY$;#<!{V}ew0Vl
-TGUGV=w|gVas692Vk}F>sB<wClMG$foC9Y7A_OgxNWf9z}wv2xq85GJgkcs{j|uS)@qIeP5GtWUj8$3`$(~gJc)!KbF1q7IgQF8h_T}ki`YE-S<Ko;j=@=y
PCae#&+^bI2JOv3cout|4K(NEu>VSODMD%)eUg(eDa0B+>h7k<Q;#~BRxRq}NP=U+Wr)m4zYTi<O@&4}Fg2iG#27o`jh-dv2IL>X#>We3HaXGF309u7;k-vr
7JJxl`vm5;8wE4m&g>h>2nv`Gi&KpfnCFyx7$Axahdsk}?x4CiYWev>n_aJ+BJPHK>oPH<{OFcT;Wt(lnk!{A2$JM@6L7SVO?eb@V9Vjy>~ME7-IqmBn?EKM
Y{qVgce+lL=|e1gv)RwPVjyysR$j|m@>@h#!5)wj!n({Cf87J{wVOng33BRNEOaVw;sH2XW&z-)Y`{<8fv0)i2MuBUNA4`RwRGDsCisLhwT6d^{GHZcOB`P`
1i+^kasSZ#e4{aoY>yrY!6U9YKl;g+)df176@d`c3k*>(xz5TyQZ9z;786JJ;vI6ETC?WW13XVLIQJ&4FV^UTgyQN)diw{xBWeq_b3KxFf7a9f7x*y-(EdY<
fk*L(SaWi7Ms*^U*lmhrA7GyEgPlml8i|n&G>!g8ix^J|H>>L}X>ZqI00=Mlj$;2$FVm8zCxzgGWITwpm0dZ&DrZR(_1nu)zE3U*bh~w9g{_>cmPTD+Rn@*E
&>hK10RaPdwW9Yd2EdVvKP-ZNg$T89@3Y9!734!M#!79eShS%(6gk`EQ0uA}C;js`4R*F0T`K2QQaBj{Og|aRre+-Ypecvqik;<ynT4}D4o%zMst73I0e=1)
xvFWqM#T4-UO#`|z?srpAZqL5wP@sjjLI#^3$ZVn;j|l9vXlN4<sQ}<f#@0<V&fPWBv%PBM2)2;Fsu+D#RK%#l4-H$H{#27EF)HRRF#juBz2Mf%VI=@4DzCy
5qnpANf2l-Nap;<E?&-|4bE~IkeRO){tnU7ad7bt43Oyzb@##8fA^qxHe0KM*o>Dcg=38UN?wh;*K#6ZZ5hCp53O!}7rss$^6(qjD~49YrAQA(M>Vl1Vpu%-
o1Rcp^+i`z@@=TE*ra-ElkvVx`NUlm3e|~~=@vh_0RAO+qG#I6OU8vf4kOX>eI*b%7<#^w1F@DO+KbaCUVA9|Us%HM^35PYD-P-oE;##t0>Brc7PNk5(@~b2
A;(^yK>Wc(wuqAwx4vHWI|`*1t<_N$m(p!Dpb~XeIlA&D7FTiBnnY%>VWHVgG+1&TZt!l&FSrAIBA4TlH>d5$$^0f1w$s#KrJpMziP0a<GBoX&tN*Qw@R=yw
g{UNu>|;`EYGHK%usz!mIG2S?GzN%!{$pw(=?9^|Z}@kI>gZ`AB+WlOb0U$!RLOMru`dyALfi6Vao^)cz;HzF3-fZ4`cZi-PR5eBF9mQgb^hTK*0IkJ-sH&i
6g>d^SnwWql7<n3#(lS9W<!b@fi!qcG^*#Aubf+O-iI~{w1?lKRB~!oYLz$*CkdiQ%9$Bx3mqXzBPOBBQ=th4yapenb}ZPS=hoiMb*yK#apnWOC_ZOPlkg<B
T8(YWQHMuJRy|ukz5=oABkK{y4p7BbU%1+VKd(Z`R<}(}U!~3W1+qb4e;XO=aixf1WX+P`ghiIbCww(6cS6*W&sLZK^~2rjWA{mw0q!ypT1CKlzVx@Bz+nvs
DuqD5JqQD?2~6kM;AC?ZSHfxqEq?439Dy1yn40PHI9ECxRa#J~D!u7r2jhonFdZ&cFQjHLC-_Gerppw2tHU1Rj2bR8S>UT*w&gSfBcYrbnP6(tRj-8gS2e<1
Cex1vZRr-1Gs9yJ&TcHcmg+n=?F2xFqvgrhvHE=781TcEg%5VuC(Vc3Xavdw4So%Fhtv-dj{7Mbv)$D+)6Pi#xz+_M>Q%HU*V8^KRv1s`#%okvJFkCMNWjS6
AN|NUH~qAEyDTcip|j)P^e6<tmG=n!31OU0+hBq-tm@&wsb1;n&ED0|y$x_nWUxeIJgBOM$|mslkNE^Pjh2~rx23jTq*6o$Y_B^ZpJ{C(fJ=8j;L<~t6I&k?
Pc+IJtsac@b8DvdB<%@TM3}egZl=%~>P#f|Us|#Qc=Dz^<ZmBVN|afoKhyH%f|K35b)9o-Gj=g#(C8-5Dg#>nzPiw!U_$uAzjdkwQjA<tT)_+Ha1FFF8@Dj4
hzh0}^^*tB!S3V&B_(%+*!?{Cn(Z0aty2%A3lCvt9xsf)f?~?<*xF+q+#O20(FQ;uI;rvZABSF#TmtRMEvpz`51n>%yw~EV;%ERqcC75ZW$iaCPBka_iiqn*
We2@ex>2?-lgu;#LJHU+mQfl}RSehENb|U=cn1>AY6Ca(S}9o~4eeZn6lEOyF<)heR}DrE!$;Ta`+>9q#M_tVv&6%rwv>&H0yGB3ZL6?z!cxjZOos{ok<=K%
XY}6iwY_u=PmQ72!<tH6$xX|sZS`n)bvfxVjSo`6;LwN}aj8~$*&SNgV80TfJ9P6kw!%?JAVu-C=nXCFi^v&!BuI5FLe*}HD#tqZde~h7$QU@n!Wq-cwN#wW
KVB*7mRKnfu|hvIH`q?AgefnDaQ0UBMwOekh=k-QaBdEx(Zl18lm-_%ioyr)$!T%Y%A_il+eaf*gu8CClgpU9way{L#ZrrLIi}Ou;78(LIiTw;{<S7?YN-?9
f63b_>t%YVYt~b7waRRV6k28+{tHp#m-D0ua`f#Nk7UEflpWa6GMI+-u&IZPMPCf;G>PQFiYz_o8r_)A0@-Dh==?Jb#W0_%a<ZcgV~^_8#4|IZXw$kNmtO0*
C3B^uiPnwq%=FuANtIDoG6oU1k^XHU{5b5Fl-fBNS*YONE!e^CzHj8jmLGG1#^Kmyq8&~r0Hp9j-zLH>uDj_NUWF#P+6@dcnphn*=Jce4TEQ&Ord6nnP;4j>
9Z99;rFNIl=#Ltm!xKQ9;{39b1?<91O!5FnbIgjXJDnz!s(~e^`}2Wu@^^UnJ)9_@xH<9AL#rpmYkoNpX$_nR68<>Lk9)G3(8z~&zl6@$zv|tr3<&Tse-q!o
#|x3Hd>aRnD^NuystnjPv|&-{JBgna!l5xu(x9CCC_U-WSf7|ZGsX;!7hVGt7H{3q;BLAwBx%*ln=Q+@OP|*yivTUp(wyj}*F<{X5=BpJu};F&P6G4RXjm#J
GAmP^h1^);&#|_j(n%(TKt(q;xWgK#1`H^7l26CIJ;3>0Xt4X%Ax5F-3i|}d|L-8;%hAnlX$K4et0fa~BjWvluQtc5?+35{i%*buYCSdAp0et<8ds9d$v4wD
Xn=Fgkh6L1MjsnoIw-A_IRsC-FC7ts`A+JR%klO=*BfQ*5E>u}@a<)CX!o6|^bx$Qa@Xzc0u)t_nu3RN53IxOcvWYRT39G~kp}M}Yhqg?7yP+RXD77g91lWK
30Ad(6Z%r&6#yMwIU7h8%=nK{|9#7yZ`kIyZ?u9YW^1KK;1~*kYK|sNXB*Tu%6PA;_|j$0+R08*52XhT(be#}#6IAPYZLaJppZf<3r24spoIp71=DgHkT2x%
Yf11g*XHivO#0E->HF)+L2p7wQD0V8<py4JHdY9k(@o;$Vd|n>&RKL{v#N0Rd{A4{d6Nr=AY#)i*KbGYn|cXW(<db^eDU{hF;0!x-Kn*Y;16m6ChC7TihglY
O9&cNcO|+@?XT~SWn-&!<DNPnx0b9#DSOI5_9zF)L$Id+PNJ2JJ0o8_*U$$V97pjZj4u1_cTeJt1mHwF94&ncp^N?_YW|bJhhu>+Rx7gK{dzU)<1W)P7}Tj7
y4n@l$4SqsPhcR$JYwna44ZYn7Il^@bg~S?;vn?0VL+`#0ss*G1U&U?tEQ*qlQG9m#owzu+~3%l1Ng@WtDlhQmQywC*`J2hCeG9{N|emVKr*6Q391lXD~1w4
n*Ryj_A2S<VHrQjEYGPSYfX?YB9|_Zi;oXwZ*2&;F~>E#WqK3y)LIQR077^5Pm@qnZbQd7%Rqk@W}%1WCoaCE?6y}@KH>}y*n<zZxprBwHN6V%6sXD>#=sw#
7Z&M{{_B-qUjYks7Q&q1-zP&v{%m*D<~$M_La~_Fu|(HoQ72?3*bqGtt^?BxF9&|abK!wEuJa{HuM~f{K^)D9A8o&cG_~3IY3hDqA7Lduq5uy(?1o6dQn#wy
d&(au)4RS7k&t&nfZv`7CL}y+Qvka{p(5`IIx1JnOtF<|PmFu+yO0e22S+d4ub1PFaTPX%iVL<EieDPmQ@C*Y>ZPJ|OFi7lP<i5e&PFS+0bd7_#3>{jl;}kv
wa_di7VM{lG(~m^)=Q_+KL?%_htZVqVcE$d!k@-PmoJee&)HlIklv~Xv=D4pFE*2opPx6RBmU&cfO5j&wVX4O?lPdH)7XLM#XMHp`d!`@Bq^C}s<KGwrNbWP
>U)y*_|DXtUMR!->lL**4*RuHOZnXlCYQp><N19PHmK|=G&!$qkyof-#v-fq9jaPH*eM7(0w7KMw9Z?7)jX)|wI?$w8L~t$<;iv;_a|lq$*WUaHXJ54Ss2XY
vtI1!>VD-gB{`jCq#w?Q#|yi}uTgpn4B11Y^($fJf39eG#)B_(J1;b}Zal%YA9Got(&LcMiN4Ww*-HGm^Xx3bmtU+yob8Rjaz1a0NWa`n$aDIx1OhgY%mNjU
bS>frzqaVzR>Qjj$isI86P>Q-_a%60Fz%aYV32wq?COY~CkvW4AsLrl9eLHe5~psck}Jxs2$?D|y+&3t-;Nz$-t9_f45bNkl~15Ld8)qenq;AU%^ozBFoPvu
zck~mR$9{liA0!~yUuicFwY-6bv_cqGQ=iM#S(aKo)lrY{t>XjF6gV0-<QC$CZZ2B#e4}0THH<;42+{my#ursvbRu9@=}baltd+sNW38rRKgCBZQ(;GC-0Ji
^>t=1y0n_FxCb2F`G4_;vD7GJ&q3XV%@;ZBac2Ra%mebSIzG`5gk`WjiUT0e=bh-zHZ-_OXh}1U`J3xRb>q?iS0IKYuadC^^$q2MWjxG=*Z8VNflG0gAM82h
#1Tl_@UDmb5ZFFn)$LFty1K+qhHY>uoP0!26z7gtR~76+@#x}TL`GNe^=;o83$WnVswuR13L5KYSYSY;L-|o0?C#i~F@p*bpoedY=dzz677}}eJM7ow`lcq;
U;NV6SGWuZo>t41TJI!2;K<-!yq8j;f3Op3dz|lml#0d%Cm)z+!EKy~MuZR~KFZ%^TglP$Vzkj6E^YG-?qU_x*22jUY*Q2`1CtIBTpy0A|1DHbdQ*NIPsaQ%
-63Lh+$46LnyHNxlV;6Aw?=PzPzaAC|2-oaS3koBZ0_f!NqY#%%jHrLNDX%ZY~ItOlv*aqdr_<(IQDLBE2`m6a8s2Nj{NEi1F(~})Vt&Jj%o%O^BI_BJ^+?=
l?|HuFbC61CT}>?&+yb!EK@a6vU;=gB%bUJ5o37nv^_U2e3=_9_6XF)HQ5eUAS+C#tXmZ=ow9ZsffMqIN+LXXz?_^>iS~!S?(Dzc@kH+pA<bTQ%v-jdrXBvQ
-cb#?#6P!1y&&kInQ$9O{`uMF80MAtCdULPgH<_)VO<x0&@QIB2mU-W3)oRlQDPnArnP)En|fN;=Jy!k7yF!?E?AE=>QNXj@`QvAEJv){o6IY*!-;0Gx5eA$
0yotm@8A1+E^K{A0Q$y4pOG4g6&Hi0RLj9pv+{w^SjM;xN~zTfITd?UgV}eSu50H1vt{G8?V*GS+nM1-h-5<LM2#vkU3c&ER`>=GwlN&<9od|xdcRZuu6lw&
mfU#7+*eYgyWGyLrS2<UcMb`&+|DhcYrO~zrs5*JNV&~OjzOQ`Ae$SK91cj-kIWiKQe;X@<_AwWvvdx$#p=GP*u#s<QY{bD7asGmzy+{?O0^Ih>O+wzh$g^6
Ui6Tff?!RiGti(T0<MWf>C*vff_2RZln=Ppt!L>);F4=UrIP5+{6N^1dhnVNhjPib?2@yzGB1e&;d^v_nxqyZ$|wjuej>im(A33jyR;<y(*~-p?W$lYo(_pX
wywfPGCYfrNN?F4qgiF?=yt-MtX+sCn>g{o29T`|dVqPJEVqPmrCj}f#tXV4Bpg^>SFlG(5}571S{8D&RQIyD@bMLl?7>sk5(emLlE7WSiKnr{@B-ap7U_y^
pC}L;lE#b8pl*zdoNN-x6-@<~x%fgsIkriSb@oYb@+3#zNS$5cu4MMqt@&<u5GE8>upvm=>18VI*H8zd85=Hq-$O)lHjEk}+u<0_>e5+$V`OB>#tAF!ts2!d
!wT?6YjvXZW3*?hugEVxIV^e%L$9{%BftkUQn%bYpf;~fGDP`whsb#8MZa=A0%^M4{YflI<2isiI1+ZGaa`HLpk*hJUlEc5*gz1A3m0#-9bItKz6(w9<FfeS
%A8V<on!oW^zNN#claccE4Ht8rB*Qz?61mwnS)=QG~a4P|6pf^Tw?f6c4k6P`te4Hg75-^%kTepPA?oA$)4t(e8+kr!BCAC-WgH3hpoB8lzfb?|IMFY$CdGd
vZrCc=4lRt1ZgKP<cK(1mJh{VN;?(g6ueZt!Uu&-7P#82blJ=aKQmq*Hp$y+jIZPdj(~p8G9Dg=6%lRA4`l9K8a3Fl%dC!ye!zl8uc#<fcZ19${?AQQR$!hN
4ed?3N5lCo*~PyMJqgvlW*tFY2krG;1%&T&1^*Rogw3iG%b;{jH2uGTYK*<1-8E8pA5gSsSe?tQbCJ0Kk?-;OrGH=Z2hGv=X>$NjE>T*6P`zSgsz*Ua)EJ35
T8tbIOHq{)iN)IO`5A_5c3_B7FdIrTkZ7J9Pg272?wKNFc6LT*!*pKn_e}r%a-r(bW_hxtud-;>k4K5B&ueI;Y@114@k?F7?it?gv8w@ciegG3iGI`rao+ks
-LWVxv;PkPOg|bWH=eOCqy%O@pS17ytnt(aJ)fM%qvP!`J8uQpNOK5=))1WU=P|-!x%SIG`yO;1<0`FG!7XKOWC9M}*fNwRri$d>{O1cs^<X1r2ja7%Lr}JX
+&WP@uace{%Ca&`Nu^}9hr#8>MAwUXFtBeJ>d#4*<UW6=lcA{&%s9o`@+^t2j~1f`0xw6KCVQ{gZBcQ<jcnvww$jt_%PAvX<+hT}vF3hrH{(BuO9{;_Tq==9
D;t>OZlZBqw`q!Il>QU_!~s&N^zD`w_a(5_BFlra<2sV<ZkayDj2JUEdST9SNqfF+>Cs%N@w)~pjI^g-_E6I*brOjaItPOh^i*{~1u&}&=QJj`kc02M&Hi%q
XD;^cg_W^ndmMDn6LQwE^l+8%;70#O+VF1~@!)H%5YyLVeh#9Uh)B{)fItn8ky3jd9+&tj1?sn%!7lHmU_IdNxj)Q^Qq8q;KRW%qMk%nNhDu$YaKlZk-3RB0
fnZ*~h~o<bO(1JzYY8&|;Kd!fa^nNb44@Hxk*7Gs-Jf;u1i;2eyb;^7z)VBE0vLeiJdpM3wlytX2v%sEN=3Xs{kH`_N){<PTOU1Ron?(IsSa{bEA5De8^K7>
I4z2dg-=^$JZHsFlg^QBrO_x}6qFr~$9@?3(l5Em=~1sNFlUTf2S@+R6mr@6aE$9#KRX$`E#s3cU&aYRlM5D@WpeZv=IM&;mEev=dY!YoR{XqQzkR6NlOI7m
Vtg7Lap84X!^{{5b|0k0I{zGy0&Kr5?+)}I<S$izXHJ6cr`&_;&f~qv4^t*pU+en4^|lMf1cDjA-0b<H9o@{P3n*6dgqY7?`bidY*#+pu0c=h+bYXsFdgDgr
X-`^Nb((^s#0&()=XfOtt6m8?UHeROUC@2MQValqTf8EO0KN_Rf+K4AjhSHUM{CK1nn`6UVm55d$bFnaOr-#;*f4$`Jew6_E~w|uY1#bxK#7ZCbEtV-;T_R?
W2|UR_f5`VxX~M$?DPQEd+TVOTmnchhz5O9+nV;h@Z1~721PdMx=Zv;<;?XU+I!&V?PAtLE8cp4%P{4BNwd1=x_MSQ2!L(BSNYGhV71wPR_s#lKJCHgdDOCz
IecxN5}Dqu(scAfX|zqjucgN!cmvRjyHeR}dyG&UtzUy7Jsy<~Uo;g8N_@p|I`2QnCuEK*Op&7PWZZ{hgsOOACT{#xbDwPV`Xtx9F%k_|L{&rdf^1A50|VjZ
<KA0U`aFbeiDa6haPpGldIKtL8&+;TkfokdF>(J{_ocVIEpq%<lc>lv(r$9JLazf@R8or^9ONyct%UFR7pqKx1X9}<Mh<l0_B&DIl1dyJ1pr->Zho3jhlHph
jfS-KW+1d3#kd}Yn*rw7H(yC>Y*Itba+q<EHmIGPuEZ7Dz?MWfETW(5BP<X@P~$K%uY^os&O_pYmUNLYbdn-$7n|A0kdrv&E3k})AviNfSErz(LfO_UG$bCg
=4~KNW!r<UpFAE;nFmNC<hqKRK*YnDZ~<h)XXY~*ngAV8ifRVg&yf|CQB84qa3KX~c4jdOU$f0W*)FVhTB`v=^<aQ8Ku=F;I2wNEW*(+orC1iv=b5L(2s`>n
#IY9DJ31Lmh&D;?0_(~Og>6ixI-%uay(uSJt|Q~KzmP*yb_6Lmx^fow9^Q)<NA2kICw?08@>0>{;ZDPXan$S=pbF}YwL8bJXRP{><Mibc2=xyc>JhLF_5P-1
MXmv4O3_3tYQ5&6{GKKfv+>^lrzFYwGEK?+U_ph4W^2}B^Pof1HG$GHb%(Vg9W%gt_+qh4se+8Ns=9lGG%9Iq46-Vz_(gPJG!9ZH<r%uO>0qN`&5)m4voLDv
G7Vu0JJtJ<g4|e#^gu{xM0y-D0``@pm|%LoymK~Kj=gX0^nWZ*mr;@do$)5VXX&IlYL)^FZZN|erwoR8_{j>>Z>6!y4mtKA$BI6rZ|&=w0r0kUQ_54ZJIBTn
+^yerMnc3{!%vsf9}K2=+}G1QIncsnYpeZW?7-9>{|H}02(?FH4bA#A-nC^N8Bs(B;6E(@SwxL0nN!80L<{=tht!TxLDDg(PF{)IGIRF5jA!Q|eF7uWCVtSu
8ej6jTbHzK@ZAzYof`LmjUavR;ZaiAuH^uG*ryN>#k`afN7KNXriR<mu}e3GyONFzzR9$-M({N1ex&(Kx0disoL~?6H)~Q>JiP?dV?g1cZ~m=A1ovPB9KBQd
0~r{lK5$a6IUOi@fX$B4<ZI8Ww~lH~$*^ues{c#hg>K{`Ua1{G0ooh0swf$&S<<dAS9y3j2$nk8F&89oJgR=hih-raBU+iM8(!-00mi<KKQ_@Tg&9#l6*pW_
GlNJqF7CUj`c7!kfRC2*n-doPpGa|j)T}xQ0$g3AO=627>0J}7$%>V;&T9z7LAsUejDd=7@_sEc{X{2!M+W_Qb^@evzyI}C1yg>7@s&q`CKn&wir$Flpfb(U
{Ov+tdJ?uD*$`7PpI)i7_Zn`7b2M{)xNWQddxvIbJFQ-W>@Fq&5>dH+pv<WFv8Nkn?=^J54TgDLY;=BX)E!E$$>Ql}x+Yljt=QwJcSaa1*p>G#p>w2C_aEa(
W7`OI3(5#yqsD(+e=$QHMd?eutRRKJG?jJqILt^G#;kt50UgJaqiJ$J5z_>E5XUYmES8!RNG>qn@kWAUyp#VNzp~K(@O6b{Xw<?nI}G$7w2l*+<mfg9H~=$@
^&o;Fme6DXD(N`h+c`xDyC)#<_0q@djgeZmk0jid!v`>(NXydV@65Iz#G2O@eu%lN6P9z(HZ4TJ+oO-G>K;6KCFgbsA>&sEUEgxPfI6)CJ^;l!P+JUb>&4yy
0S?z_#)kHHqdJ~BZy-j_KRuz26e+oR#sKUv!uS%|t74Lqgi=}{V)q!eDb?aX?E)z9)A9h^9~8L0l&_=2C@}$TqTi+z!9CFv?61c08LX5Wkh{a18*q)GNL4AS
L6^7KQ}yO3-fkw1gUX(vMZwjK5SYV%_kv@<ok>wyCU*mp65kf_gTefmVYb+nLnm?k&a6y;^g5^G48j?GbSYaixFve<TfDF;J^*t^kbY(Mtk|wht0Vx+R&{ec
d(qPs1lvs}uE-Pi4i3V6rlZm(DOHii{d?*Q8vj@%0%Ki{wF(HS>6`6Zf_ZMhJN+uY&Po>fu;lUIKmTw(wZt#>Z1*{(Ghe|9e6ug>`i2;FYiAN7tq+-fn(;#c
b4XI;Oj;XDz|&;rD{#J51}x}G_-<VS#H#w`o)K;;+{T0{t^h26%tiLH?YO&D%bJq+j6$+$2hV;b&xUnnXiZS4(AKut2)0U{T2{^3(kL4sQu`v>E2Rui0zPF#
FH5Rv<z!E&>HnktRtqL;MEg|+QjWtGq$E{<$f9GK;lZ%H2zn(#K)wP&SYu@!<5#iwl>PG$w|l2Ai3gRW)&LO{QWXQ6fqQ!cz~b74-41JChybl*!%4!6r0iOP
FpwDQ4Ol{QkXqVZou|1H`)2`P$qqpzU|t&trS_5t=yZOsCQrs{Homh33;}8!M2_==*paFHYm*Czi=VjKLbcyzgIxynv130ZEz|$EQp0n+T%u4cqm^~#=$Jy5
;`McA`n{9mMlXl9U+==wt~-fn>D_^D`-W>7eNbz8-oi)9^G(YYiFs$YM8%0NOSF%VO=Ojfj7a9$i+Pi1V>`HwsD{vo*XTR*w=Hw$;)w;D{dF{vi&S^=M4?Od
fb?_GbM;+BH)sACs)oO@{^I)Gxmw7>m!S-8^Nu3$!3X9@UfKuNFeJMbDGzF)4w@yRy*1@U5EZ{Zl}8mnQP40ygJdcNwqFy?L;~Pn+m&Fom>FJ#htQq01m9+0
(Z1*Bx|u?YE0}%q;?b?uSzYTV##~hZSWNa|9pVH`oWn#0k1}yRr@UAHb@o^qQ`QIWgX-{ByYJo|HltQss&^;;AGHH9>g96MQ~zc?aX^FS!+^-&(5&N6L?ZpS
@vndgJRU-`BsAV$_9=9JJfXOdpJ5d0$%}3gc78>46~{xyh6dSQWHnjP;)_?sF!1FGrguG!0n*LA)!V@a-qMsZoqK<k{@y6err77s+dTtEZ6G71X5fqZH%3ML
S~x?Je{+6^IJ-eGcw&6wV0e+;2xawr=MX+oy)O*-RXhTr$WcSy<mmS`7^jI}blecT`JXy+!mI4WTEKOGZb8>{CMU~<EO}d%UKO$hNA$>G2uVi8aN5RS@#f2{
t0RYZxXBAYXMU+DiQLUGS=Ku|O)S`xXEd1wzC^j^U+qBIO^)EFqNa8}y*=efuj^9i(kHO-UbJ0giQtmIT+5J-A@_nKD3wDnckLrTczf?v#yRh(2T{$Bavgc3
@H8|P=E^0r6_KnZGFP$5i?u5u2V%aOY=X)gaOQ)W`rjTPwxWPPLRrAZMF&<d&Ed3e$T^(oar-~LFmO%aFKMC_nuaD$CS<MmX|rGR#?bJ$w(4G>NECF)@N&YB
{gSJpw^L3LyJ^snzPu-WB!)4E!9@BRxuJ4BWR|O$dCXm1M*ghm=+_Pl=B2uL0EQPVW1pZ*QRR1REYu>vYWZsQaLe9sF;=0%q)K?J{pZ$rxb|k9TF=t3@xUf`
&bz@8mB7Zap#)g0UPQN0mq^NIY8-(5sMsiCJVn1JiQuK${916McX>~lFjRaoIJHvpSv1IFcWSem9kSCh6{po7R>JWU5F+3w-MU`pHWw*){WUgL-bh__W}6%U
ZCWstueGu%aOX#^iqas^W<K%Yvpq!5DQvkL5CrNmxPA^WL@k*@>EEzdo4zRj$&qjQ>ad9DJD%S=QqQg+svEEWoHu0&0(b7$>LO~0s&g&myJ+)^+Vs2f-#~1Y
4z4>5P(Z*BFPuuX!NJa}hf~G@W2s-%F-$1sW_uCK=z_8gp35FtEbetnD1hOPGa{HP#IVPbQSF{KQH|VJG?E95qG~j6LfDk-e#7<0!-*&D2%7a`F%~(U$p1=H
p%ZO?H!Qul{$Twb^1I0VV~BZr=Q<hS0}<uJTOzNmt;vmqqZM<4e{?YN<~6w`YQ~S$=9#hlan3lLFpIunJ)YE@QShPmDLw_@*`<MKyfW<P$6cfc=Et7z$al;G
l{#WP3-#q%pqX9`lZ8UMEYMFgXM(?LL(21Q$rLdf^=<qAL||;`aVakxQb7_45-)(iJ8W{EgHJ(vO9l0<Eds`UD#3+73kbo5S|IY(gqpTk-2OOTK9KHzZZJNN
5dx1Tp+Cz?<a#(#62GuL2nrSp!vh}>&3Ay^)-&}J;nJqsU7OU$Jq0y2ir`Nph|m}!2N|7<z{3?>k`U%x20lT*36w&32PpJTrJ+)dzGPG_lz%in?3>=gI3(_R
jLIg!0~=$r3HC!JAf%ikj_heCE)naVEzdLS$AsVG|9<KWr$sE&MXvW8+u9A8iMYYk1!z!k2}n~`fNN*}ju%|`x&8-xyUzhXp&1}3^Vv9Tg8-5k{x!vTi8me}
(@0fiTYt@aD5h+Ovv5H}<i(86BCzP=`b!t5D#g!*8Qi{@M@i)c8g|u+`hUI8uSjhz{EB?6E*L*OA3=j0y|>|=UZJ9N<K(%&Kg-m8mcU^$Nq|qXnOYWo;>+@!
*FpB$7m|(ne;?e$7m4$ym%Bdqusn2!LF(^UcNohaWM&4W5#O%(<}3SEf9&ej$<m#Vk)!YKc1TyuaYvFYg7`x8V`G_~0GP`l(X3#o2*dIk-EraB|MqwFtMo__
td6?3rdc>J#t$qN^LQ|lxqo6?r<3nvwf%Jc+zb$3RQZmG0bBZvx`Dqtq}0x^8%5>fdDOeq_v|9?bytiVE2j+aRgXN{8&n<qxL$>hU7k9jn}Nc`3+p#Amc#aI
-(gTlN2YknqTE!>*t_`Ns(8;(4Xcm8V#p*$HpvxAZgo#d@qyYUW_zJ;_juu*rU>7*MkLE8NZhI<{Jx+}+JdCR3p|1*b&NX%9O8^ae(f9oGkY_LachI#`cPDs
MJX>AJeE52wDaol(01sy9>iu>na<SG3tqfs!dTPg=6P0iJVYYQb0ezs4sQa3E8ca2w`aN@S-~!g7VV_R;cD0pMwCZ&R7Ay5tryiZAd5DWSZ|z?I0L`0ZF3X)
5rPxwPz^5a_Wx5rT<*o%B#sO_BobSpOI)`|Z2!?Ez_e(7KIj>roC<5yC5MsJX8(Qigr8r6HJb4-*uL!Mvu3SP#5nJ_HUo?(m+$?+i}PMusrTIg>!UE~7zF|}
<;g@;HR5B=a_vS&AR%Z&rJ7SNEmOl<`3uy)7f?XNiXal3i6Vj-fVVsZNPAbmywr3ZD4d(IVZ{?<3zY%Njrdn$S?5dhpN=Vyg`s`{D<-qV9XY}Ku3zwIi{ONp
hgAYK=E@E8Zti?w8s1>&VPVWbngSXIcih#e6fBS7%WccTXU>22Pd5ber&h18E5Sf0+L0V)49%+|7bnD2x*3zL^ns%f_+BZ-r&FB*t$#9|<jRm&)WWVJC)&_b
#9=UBXy5%rZ<Ghr0$dE6YZc{oklm4hl%kxm=HJzDz@eR=i5<HP&{lcMmesgXcYc2Kr01^1Ix;6h@)7DBraB@$jU`=^Y`1?>OqO^13$baPf!Gx@LN3Ma(^N}+
^?9OY$Y-!8vTSAjqo;OTUGob*7-2n+JyJk%@|us#<i`=22PZ?TE3$GT7{<j9P!2!AxGE6Rc#*7CMtX$nf%e!M8lYwkHR`WM;vLXKHHDyz_97&41dc+tpm^NC
2o)K-2QIbF?+^-Zzb8EmB4ddE9(cNCweXmWF(gbQ9chNr>Dxlj6c}nOs>25Gm<PCLA8BU{%rbG+Gnkylkg#xeFxVp+%z!t(dOeqW|6+`1n!NcAEI9f0+IH9E
$;c27wT;+UZ@hmr!){2Q;}2f!wJNVZ=(w~a$x?07r$w{5GN}3teB`-@*F<UVLs%^TtKKa!L9qN`?kbXx2g1~3`~N7MqReCRp7$qjr3zskV9<*$=ps<KxlQiU
X@YF-A|d3CLQ|*zR1>kjOQwL_xpwLzv#osvv7_+~qJ>79GW8<yv|lq9LLU#9$i;vKr--Tt$eUnnT*LCTn#L-}oZDNvn$qpz0D1vUwoO#Iu#)2FF=EeWZz8Uh
nAAQ55oEdu92Nn6<L2y2k~=CHSebAta;Zpl^P;<tLg>PMR#X1WOjU(0O=dzown`YO0wD<1lwV;9!`HX|du^Ct{8|E*nVp<*1tifbWhqcGMdS<AZra%AIBbQP
(UjXGflp6*Y<Y$lj~gq3^+o2Cbh8RG@#b=LmBJM?D*+`v9U4yaPbUkA?(=WE48ejo7LwJD$^_zNcx~<*VvVDRp)M=5m_Z&g(c|!d-FJ&bJ>}y2Wdq4sj7QcC
cQKt0HLAWjh_=AW(A5RmO&`0wgZhT)kl*CGM||&&?RSV53q3ZTID{S6LnxD$jMZzM&5(G8u<i!ByebNg3GTw#;|h*R%P>obFN1>LVytVfo+=#;phKQGpAHH-
Qc<6_FAw@oF$^tfJuI8cB4YsWQgu^q8L+r;?u2A%42z+0GKMb9D;jhsdrTMaG>=Lk`IVZofF8)m7t_ksx!*<V<@v|wZML4Ub<7Y+BXjpw3j*`IX84|(E5t-a
*<P|8_`=7h9Ot&C&RXgUlA~TeQmso(^@m%Vig)=&!-g||u;<7i-+P7W7XgCR_x{QnI&tedlFuQt_3YZ1RKlU1_w@0olokICh#$!6WHnFqRFd^_a>PEt8yJcC
@Vu3S@A(ZVzt7~g{IgOg$m`M1mzQ!r;*9H<m7^?5N1-HR#yV0>k%<lN<v42fgjjnX=|7pq1WQbZHD`+T3MMV`O7R@3#kZump_dm4S^q|+<?i2QkDW5;B3c^`
|8p=qT>amK2w%2XQ>MhD_BYEI$nI3R>!5*Y?WOI_<7H(E-jpT~_c%o!EV|SLfbQu5R%g1L)iUC7eE)}#(T!(VHLQSCP~g@wX!eu(L9Boh#y)e6!2DMhw1KE{
kgXIFU0=Bx68CMvOIV5yflrLG*;%$7ucCpKM2b&SEBObwq2W==`i?dqNuOt`ZZBO4!;7o=+n!rZ1kFBjPI+E3Fz8V7>RCI9YzK(j=8k%#mBPlcn0sVx&an^V
cm?JIz>kaMjk^H_jBzDx!6FQwhJ9L^SG}pZj^@&3m#UMJIBm2Rq%;9CBwk6-8m48nc;xAyTArLW8f}N2mPPM57q4s$`Sayv&Kg|-FB@qJ&JKWpQI3miPS^d5
s(3m{7?PSRY#_Epu!5S~h}I*dM_fwkd=?_JUd@tr`4TJ4wL6rrCbieq8^FhTS<y)Yl*s?o2k>-CKHKmh70yIRp=~^hn}>p&-#h=Q<qO+Q{e(zy5a5Z?46&4Q
Y*e}nD{3Wl`F-Pp?MjA;4;IXxpren?J=ID6$SXTZOF5A(q=f{W#CJ#CEE&IiH|%$@$4>soSQG5>BZGYGHe1f%v(Rcrk^1C)(#o*O%VXVn)aFKxAD-}-?oU;f
fIuIJHo-H7G{1Dz<@aJQ2T9(xSLuS2+_VEPH5k`K3dVTk8qgbA;;)zfR+E4LG9xE2u>l4XEb%;8j)OQp!?QCY>F9bHJS2(pQn=g-3b_`oFiTB`K)$HXsCM)9
kw^!9F;oR4@nqP`$|iv|EQFVG_(yBB>xZox0z#jGp#nEEmHh!fP)?2FYc|Y4lMM^`d`M<RK6m>#5uXX!c(-~snNs6&YfObE*Z|c=ix~({Gj6cFxY{gn*SLc@
inL%Gn9!`E*0AeF^i3o7Y$chVPN%S&mgK`;Z(~-2D*fvVHqF_!V1a!sj+m}4@Lf2;`Ud104%+o8z+}sL8~0V9$_~4asZ^8Bgmjo>dy!=6GGo$5bd|j?v(@pV
Yd~cyaWXRj$ld0_F2^}&Edkr2Oo9ZyV~ytvK&r;F303WxvW$5}TmV<<v{Ih?LZh==V)B3zIzKao5PA)PzH(CB3Aw)LD!b5fi;_HBHxqN)+c>U+q{no@L-i{I
Bqc#LC_=>cl*2*orLpzNi7@1^)+z?Eyk0Bmpl1Tpp>1u681s|ieE>(<rGT=SjcA&VUg9^#85Zi*Tf{3MpV3d5oBh5i+`;OWT#Lf{Z;liRNhBet7=MtD-$y;_
5_dvU{jVy}lKSJ_#OMc_ovgNaFD@@Tntm>t3}A-|WC1o)qwY`Z1rBwRtkR$d6`6l#;$Cn97r`)A{$?e{usbVXHM>sGqqdKg3+X%={x`H^hb-`yV=K|D(;NaM
m&a|-c@C>|>PPd2j8*UcfvEXBn+jaNzpJ1M0W~;HO+V3p*mF*1{J{JHo)1GPIV}ShZl4h0^S!s0n5U(QvWoM>%L{WUJ1LmFXM$EW7oiYUE@n3+-k;>B`p(9P
9u1M(10<XVDKb8aXjV!3r7`ikyO$~WR2h#@y6o^pie+A?(ERW4OPd!o#=5w_@M8CkSR`QY>N+8Z8kOqU$qJGSz_ySw!E@t%a?U~PYM9@o#o)r>Wg3qzmFDd2
voRzFWFPM0O6fF72O|JM{Y-Jl+3fVP(j2a9-fR=x<`6SQDd_XS$;;7!U(1dvii3qfkMb^e=re1p;hyLD+?}Sfh@4=$5h>Qd3vd#G1!+5u&Z`A~u{bm$%tO2x
9+Iw?`VARnk&=KwRSdvpfdQG-W!t?{ocqxZi{RADH=_BacRUL3`N+WaWzx*qQG}#!6?{^gTpvxH{015JTi*!qOg=EYZGEy%Nr>Thg%omz8l_1Y#>up;>k@#1
dKyqQm$C+Jg2H7Y-$8lrTe6S$s+O4iuXCaudYl`*$IW8Q!DpPcqFW^)Z>89C7_1n23DPXFO*g;HrGGU$w)n%)j?};~!<{*SlNOq<sy>US(R6<BxhuiCIaY4d
^u*8-DzSnvoJ^cxYpLCF4lUHM`O_szfjaR(BruLZIR8U>mjr7ky#`a|7dlA&R4<zX%Sd{iA9VhVnJBn*_FXwLKDvmJLap$lKV*jD<-?=-4qJ(Vjw8FN!YiO=
*~9ZX+WsqJTRXuhWW$%cI)FjD8dyT0zGBv;E0ZIWmD?fm#Kz)R+bl`yT0j0KHwN_GAdN?DcL%}N7s)2I?3N@7a$^2FRkad*B1>30i0Mhm?+lsZsMWS`rsjiO
GgECts=HWS3#sIlzsWO^>9)ND;9He(uhmIMC8k2DOR$uJ+n<*1j>P_!XMC#XA@?u9CI33sjnbeNa%&xcDT!?+nNwYE$29^GFE0xM!E?fr;Y)$JAPCv2DV=(V
OQ^Lw_VL6F7%k3rC74l1#9I><2h`E$&B(04rqipJt%-c$?VBjfe^H8+lh407?TX7AheoES*?Hcyvm`oEFrZf$3Wf-B&vUFFa}{^<O$~c|7v14CZ>N$dbWoP9
Sa@+;TP({zK<k|=YmtC_U?{HdAilP9%<zEjr~E};69DaA2|I4EgDKn}=)Fsr&|9dv=XrL?+sI5dvAu2)qqN4t0Zg(MxH+BKW6EYx@8U?bv^D?;Jlg!^cD9S(
Zev2k3qiGiDn|jB5Aqtdf0JMg9BB34G~u8Zp0B8*>l01D=IvK)C|~mSVPyy&aQ5y@?%Q{*CNQtjw!zM|TUQc(c=vJgs-@_cPn>e8|4;(iOYKGaqJ#{tYBm(9
qk}`*<?9Br#@rRCxNP{>T)$<ryzWF}%_P+uAYG?70pA`!66^0$fYT(r25pHbNCVa$LdvX1#0THyCNCt=*+674DmB#Abbt#oYNbk7H(Yrd;j%KOYt6B}N33>G
WAr5<lB&_k)z`&%=7b5++gVpdsbXG<;rceImT2U(<>{HJ8(zM|{2o*>U2R?k?YB~&tj)Fq@+f1y=TDdmohtsnh>S8W<{#Y^3|GpQ0vRG<zTcJ~sR)I^ZV$`R
YQo>oXGXf!w(YgPd4dF(ZMPwULy=~e_Sy-**`;`x%SkMKQCl`WpO9?9<NBo~^K|DUT^_IUfI7?-^&7HjZOq;Qbrp>>C4e?oie56E6Uh(Uhu*xoZ@N&xCV5#M
cZgqBjFami--<?-?s?g#@$Rva<#;78JAg49&s`lE(5EoD6yRk-0rdStF!NdHUjsR|Whth1;pSk&7>CTd5paV<^+jYaxikSCnEcoz;OCDgv6KvxorsxeGoBWf
Ubn!QJ&R5+KcUtU@~SRY{HvajVcst&D;+eyu)zO1=`UhT=CA#zYUzYH=Xf}spOZdotc3I4ft+7#ZI#A=eDYY9w((1EM@y3~HYXw_Cg8FWm&{dqUu<P{3lrJ>
p`>Z|fLK=HE!UhQ!iXfF(Iub_WK@O9G&|_V?{L<-(gSFCi6yc_@^2j<nkCqahsUeqR~3RU;0S{dC5B_8^?168^z?T->uS=zj0USj^0a@vFN-Wcg*4)|dVF!>
h-uap%_Ylr3EChhPM_UAHJX|uvC*dLFe4jV2;KZzv<+Q82`x%@9*L3}Wz;yWrpUpdZcsP2$^wRTLloRD46BCbJ#fY-5RZs_G{hWpAfLJvrO)WWf&Ic;0dn6v
GCzLL()035SKT?%r%}E-b=y*eRT#+%(oEPys)~LF(WnpaVHK~~S_Za+t;Hf(|Bb2I?^jv67^^ZGCdDgMO>&HaM?ct`Ug0lMQ03>{LaLj`X|QO^0ZCK4fhAks
)xwiT)kx9`q@GCf3!+O$vD($d)YzUe($^Wzi7D1u*YGKcYgL5q@Ya)f+B50UjcSC8WBJ~l3tJRdkbC!ugsb%r_pZz$IsCE@^!FI%$FiIm02r}ruyI933cHlo
H|=K}*+nLGPDN4^+Vz5R!tH$BNuLK}_e7x7aA_3`&8CAmVo9L`Y_YXseeVXvvpUC|b6Tf_N`_0y!3*V3dt3cUT@clx4>WV($F+>s7oHKj^TrfcU3tl;E$UB+
uG;y>xiX8CF-`GmjGmPvi~Td56w?mgY~WEw$Vuu<HEzOYR*h(9K5bG2>pSoDO`Wc;o7g6{#ARYw%R*OPqpI|ADx({^-w~AGpAMsb0Uk3b(uf1d39irpU%OTR
B2wo+_OM?qJm`v-c4J<sxDS|R`9%+wz%fGlg1l>Zc}?ne6}rsofE$mi%K}9k7V$wVWOe}EAUV%if;@Hb-Bj0F^$CnRvi{Pgg!r<BwO9o!$^(c7(Xs;Cb2c!)
<QNL$?j0Fa5vtu5{sEIEPd9hxQ4Ph|E7Vsd=_&|SuNvOq$p1lW&%S`^FEm_WSEq|odnUd9ED87gIR2dg&m8I?Lv0P@Ko#=d9qOlfB%e5X&uMuuGS4#3t``TH
+aT1EL{v1U{O;o+FcqO$pT|3RVTUXBy4~3uu#hqa8=Su>mHOm<=A^ozF_c>mE}94%8l%)Z9D7f+=Mf+uVif*K?OvH{72YC?yFwug9c!+oC^C~&6gO-)VGIRG
Y+`z%^CkL_gu5Bv2Q6%h^q--Zyj2ZnCJcRQyJ?p1xmCB12rd7jlRpoEdH?_bl7!7-q7g{E00F9{1g63nI$b3UvBYQl0ssI200dcD"""

P, M, equations, folds, graphs, paths, numerators, single_paths, ring_rows, stripped_rows = json.loads(payload(WITNESS))


def integers(x):
    return type(x) is int or (type(x) is list and all(integers(i) for i in x))


assert integers([P, M, equations, folds, graphs, paths, numerators, single_paths, ring_rows, stripped_rows])
assert (len(equations), len(folds), len(graphs), len(paths)) == (
    115,
    540,
    27,
    1130,
)
assert all(UNIT < row[-2] < P for row in graphs)
assert all(g[-1] for g in graphs) and sum(len(g[-1]) for g in graphs) == 1284
assert 0 < M and UNIT < P < 2 * UNIT and len(numerators) == 2
U = UNIT
n = len(S)
t = Q(P - U, P + U)
geom = [geometry(i) for i in [0, 1]]
W = 2**36
Q0 = W**8
lo, hi = Q(3042, 65536), Q(3176, 65536)
assert lo <= t * t and hi <= t * (t + t**3) / (1 + t**4)
assert Q(numerators[0], W) == (lo + hi) / 2
assert 0 < Q(numerators[1], W) <= 2 * t * t / (1 + t * t)
# Four cardinal points, two alternatives each. Across each selection all comparison edges are distinct.
for choices in product([-1, 1], repeat=4):
    used = set()
    pairs = set()
    for d, eps in enumerate(choices):

        def rot(i, j):
            for _ in range(d):
                i, j = -j, i
            return (0, i, j)

        def walk(path):
            for i, j in zip(path, path[1:]):
                assert (
                    distance(i, j) == 1 and min(sum(map(abs, p)) for p in (i, j)) >= 2
                )
                edge = tuple(sorted([i, j]))
                assert edge not in used
                used.add(edge)

        for y in [-1, 1]:
            x, z, b1 = rot(2, 0), rot(2, y), rot(1, y)
            walk([x, z, b1])
            pairs.add((1 << S.index(x)) | (1 << S.index(b1)))
            if eps == y:
                walk([x, rot(3, 0), rot(3, y), z])
    assert pairs == {m for m, f in geom[0][2]} and len(used) == 28

out = Counter()
orbit = ORBIT
for m, mask, h, w in paths:
    assert (
        all(type(i) is int for i in (m, mask, h, w))
        and m in (0, 1)
        and w > 0
        and 0 < mask < 1 << n
        and mask.bit_count() % 2 == 1
    )
    reps, mates, bridges = geom[m]
    assert all(not (mask >> i & 1) for i in mates) and 0 <= h < 1 << len(reps)
    # Product in the XOR group ring, contracting the paths before the sign tests.
    arr = {mask: w * Q0}
    for bridge_mask, flag in bridges:
        if h & flag:
            continue
        add = Counter()
        for i, k in arr.items():
            assert k % W == 0
            add[i ^ bridge_mask] -= numerators[m] * (k // W)
        for i, k in add.items():
            arr[i] = arr.get(i, 0) + k
    for j, (u, p) in enumerate(zip(reps, mates)):
        a0 = (1 << u) | (1 << p)
        delta = {i ^ a0: k * (-1 if h >> j & 1 else 1) for i, k in arr.items()}
        for i, k in delta.items():
            arr[i] = arr.get(i, 0) + k
    for i, k in arr.items():
        out[int(orbit[i])] += k
report("Path rows", Counter(x[0] for x in paths), "orbits", len(out), flush=True)


# Each single path is checked in the punctured lattice before folding.
strength = Q(46428, 10**6)
assert strength <= t * t
for mask, pair_mask, w in single_paths:
    assert 0 < mask < 1 << n and mask.bit_count() % 2 == 1 and w > 0
    assert 0 < pair_mask < 1 << n and pair_mask.bit_count() == 2
    i, j = bits(pair_mask)
    assert any(
        length(z) == 3 and adjacent(S[i], z) and adjacent(S[j], z)
        for z in product(range(-3, 4), repeat=3)
    )
    out[int(orbit[mask])] += w * Q0
    out[int(orbit[mask ^ pair_mask])] -= (
        w * Q0 * strength.numerator // strength.denominator
    )
report("Single paths", len(single_paths))
def coordinate_ring():
    u, v = 1549, 1000
    ring = [
        [(0, i, j) for i in range(-d, d+1) for j in range(-d, d+1)
         if abs(i) + abs(j) == d]
        for d in (2, 3, 4)
    ]
    sites, inner, outer = ring
    indices = [S.index(z) for z in sites]
    assert indices == list(range(5, 13))
    neg = sum(1 << i for i,z in enumerate(sites) if 0 in z[1:])
    # Eliminating a vertex with d neighbours, p of which are negative.
    def terms(layer):
        ans = []
        for z in layer:
            mask = sum(1 << j for j,s in enumerate(inner) if adjacent(s,z))
            d = mask.bit_count()
            plus = [u**(d-p)*v**p for p in range(d+1)]
            ans.append((mask, [(a+b, a-b) for a,b in zip(plus, reversed(plus))]))
        return ans
    fixed = terms(sites)
    free = terms(outer)
    moments = [0]*256
    for s in range(1 << len(inner)):
        w = math.prod(table[(s & m).bit_count()][0] for m,table in free)
        vec = [w]
        for mask, table in fixed:
            a,b = table[(s & mask).bit_count()]
            vec = [a*t for t in vec] + [b*t for t in vec]
        for i,k in enumerate(vec):
            moments[i] += k
    assert moments[0] > 0
    assert all(not moments[i] for i in range(256) if i.bit_count()%2)
    return {i << 5: k*(-1)**((i & neg).bit_count()) for i,k in enumerate(moments) if k}

# The auxiliary zero-field graph lies in the coordinate plane x=0,
# so all of its bonds remain at strength K after conditioning.
assert 1549 * U < 1000 * P
ring_moments = coordinate_ring()
ring_sum = Counter()
reps, mates, _ = geom[0]
for mask, h, w in ring_rows:
    assert 0 < mask < 1 << n and mask.bit_count() % 2 == 1
    assert all(not (mask >> i & 1) for i in mates)
    assert 0 <= h < 1 << len(reps) and w > 0
    arr = {mask: w}
    for j, (u, p) in enumerate(zip(reps, mates)):
        a0 = (1 << u) | (1 << p)
        arr.update({i ^ a0: k * (-1 if h >> j & 1 else 1) for i, k in arr.items()})
    for i, k in arr.items():
        for f, m0 in ring_moments.items():
            ring_sum[int(orbit[i ^ f])] += k * m0
for i,k in ring_sum.items():
    # Upward rounding preserves an enclosure for the penalty.
    out[i] += -((-k * Q0) // ring_moments[0])
report("Ring rows", len(ring_rows))

AUX = json.loads(payload("""
{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;Pk{=|6Kqr=m<rFL)$*?wNoQ!SMmG~0lYA2h*>^9!PMMIhg0bdQKBkQL>#hf?nE*UUBI)!?xrsWKs)*3o+=Nq2<mz_
^c7PxOL|lF{}c&5A)^0r@!+2=a5{!mC|*OzN8mWT$tJz?5xj$`zoi1wJb#+sTEV@1#)zQU*Wmu&*Nxn(M_PhtnIKAYZGt*o=|s>!0jz>*8w?LB$wxq5^(oUo
wAmXO{%K#8n}d*46lfp3VuOZW7d$GcLt6w>87~tot;)2?C-*8j=PjP{JankGThli&=E6_?X6Mn=EdOqPlugU^4ZCLAr6K&5xg_uByrHF|XB&AtEI?1`FKM56
@r*6cE>uLLxRv1IPe2<1_&P!Vs)+V|K1Bm7U<-LJ7L8sX#GdEZxGPomW%FB}eyj2Vo)2eePvuu<2bW<i?fNTz77~VV;V}uiWoHxaI=8Z$TY|ZG-g>f^>*IoL
U0+nZBXd6xB%Gwos5yDBCF?-w?k7h@fk7irdGEst3WUmbKBq_2^0xSDPbtG$|FsFxu`4KezD><t?7k={jQ~OYo;KVew{utez0rujJ&tjMD5Oh;_V@ZWl+y9M
t3*t=ZngQuMU(N6-|EwJE@_e?#|~!%RL9%KYFaWtuiFOz;UoWDW553#^^MF4Di}wKsT{E(#8`B(==u2e{oj1$-e_{C0DmopMk`wm9R>O&&h^TBEYGnD8^pI!
ZY7=JdH(l6PkT9tJQ0#StG!4sClhM`)WBPLBnk|vhK4S7?{@q)KdLAiAI{CGl%(7bdx*oTZd{?zXA$K!Rc0-&#V=qy!Vieh{@A?%_6k`kIE-4@7}<Rcv2oj%
5W^?^M+wn!dS+oZPG6sr-dck>Y2B(q?+@!l+sXuhy+ab32&9#jY*nVQ&qR&x^^y5bBu7hrG*a`n)SL1KU4BHx@iR^7oBCt;NiiK|K089J_a^;nrny~DJlQPi
SHb5%W#E+P7gsFA$oSxzTZ1Y7_0iL1;2ds7vWA#Zx5K-O#Awl2#;ht%gqH7I{BzCVWlq-l$<D@olG{I)3-jqXvwowXrs}>+D$Q^<AZv&EHXj(rqwg*bh^;u?
i4m~{Vz?U>4ZUM_sE>^lMNPWu206cqW@x~*iUNqod}@D}0w7Hv4Xe%+b=F`SIGJ$_lmO?lk6yvbGIJ~6N9eaHLRRB0x?aS|!@u@x(wsi4@W$8I?#Po+Fi3d(
vc0EqtG!(*KU((;N&e4yy1HiaFJD4{isEu|ROTf6M=WDAec+IxN0@kij%@OG))@v%s&FpNefCUKU>cBD%SI3O1o%0ci6#Z#KYX@Vn$2C8F$Jwku>jtbX{bJY
rUkS8LrV+A5$*yuR}=hM{zq#P$jfC+U$wQ|Hu`me?@8DS8ces{o=r`JdpZ#TXdAJvQz9{p^f_Xieq6wsbk&Uj{Q}jDa?sc#4Vw459tm_y_=)xhyOwR)n>wE_
-e7~_D6Qu9nR%0ZLR>8v2i9Lak~PERZ(Mu8uT`61`_3e6Vz_~{^_K^OjQb}H{Df6e&0x1QzP~9@6qPPp(iVUKMi9`*gIGbn?Pn&4_p@0{KklK(1*X{>inz0d
tDLrf08<*q-qqV1ou1h=eL&;!rux(?7n53n_n+F)=*Et?DJ@pw=?7WxQ0pthkbo!{KBA4Zt-9sbGLXgrjdtjF&(URhBSc%aLC&pzlsQSUKlz6ZgxVsK5bL{b
nC|ys;4JzS>ly}j@}-Op%+s)#DfO#YM8vd8iaxJ?E0WA}(=jl)7ng})pl0YHHVprwZO=6G!mc-Xto&f)jUeoF=;Z?qE&qyxHaHq%;!>w%BBqxSXj&d<J3na!
=oCH{J>dryoT)G5kR?fXf<B=6pB=#0GSD2CujWCPY>YK*Qzva6z-!~Ph@5%TNb+6wS*~k(N`dSnI_s~u9B}N3Q^JOqc3ao$fv86@@72O;)1OA`+%Udwz@;&j
Z2i=Xy{y8Ijh#z$IW>T*MhRK7wsRdqM`@Iq`?Rt;igRVJAUfC7g&aAfZr5Otn6s7YX9yHr$Uk=@d)_}hy1Sv*f_MI}$HWGrVcls0^)#Z!SZMr%BScaACzjii
|I>iP(YtON{qhwGpqkwn&Pn_|lI!9Dwg=)Gm*0KpnMX_Uto>39NI`_Im8Uv;OC`!UUw2R~?)VQ=N9fl~$?EdCY!;VQzEQn68m*|pptrZe`YR*|Q5Nb-N(`eq
Fu)2DT61&>whoDJu<iuZIuhx!AUu<ol`Zy@G=jO>X=ofWy!Hcv<xs<6v5%G$L{B{+OQW-^VWe`M=|o?t*PFmQ{C138M%5v)!+4vf-6YZ9PsrN+n7w0o0s<^z
pv12_Mi26+>rcwwkU-)XCt(--k-fuPx*l&8>>hBsQz_vi<)Qi37D|^2%;Dt)e~sI~NnXUc%>{RmeKDq54v$b1s-Fqh70M){*|O9<I{LR4_j+3f_Q5_CiU_hd
a&9<4h8$F%jNphrRb#WRRjD+kvO?*uN<3Rp>umm67pewrrd<FCJkyz089p^zq()kzlWU3B0|-;Bp2rH;y;y@J9dmgV_+}`d<2+puX>;`i+W#M_)P{<yTV4(|
=W@>j>45%%P_$ljodP9cs#VJ%Aj<}6=I3iZ-Z0A@`x@k?L#;>)+vbG;$)P>pA)Vu0&g|}HkMsHAqW#4dN`<EAe)}OXs9!l_xon8;v8`K#c@tVIC7T~o`r}TE
<eGSbx*heu_3ei~?mXd)8nwEnENep+qal`ilD{_vC|Pl90`}G4jwrChS#-8}Uxu5^!acX?txKdv#9udpBg9Kwtq3eg<*Se#Ax6?<{xXeNQcR`O({(+WBJJPE
E6DwS(Ems|U%8wu6|m;*aU>LQDISL(ga&ri?A|I?rYkqAI-1B^HoOk1DI`3>Z7=oflX+33>If^n^^FnU?$p{U*gPFMZBS-g0btt>7Z6$<g_ySSf^bZdpyZ<A
!?u&v@u;J4k!U4o3sD|J&K@aSF7~>-JfOYLZ7G{#5OCR%AoJFvqgQzF8IxU0&y5n*hNH+_TM`+RD~xg-aA$&_oXCez_J(wt=6`eSy0sS<w}6(qxD5mgVHIi7
A&40sZ>>6%IMcofn_Tizo9s|YmSANvRwe9`xv)|iWTWxNP%v^qlZZpxU9hyMI4Ui-59k}ENZ5~+q9FIJNewClkN&$E^(}n1r;^UFmM}rS{T4YU=x{;PtQHqQ
2YsKmPBr_wAuh_CSlLwylfm%>QAppI(=UEGvy;LpeVz8wc$Rh`_EP{D()HF+O1jkM?RP3P9a#g5=^30HDrEs6)JF&uVs*su65wdIhnR)a<zBW>i_(6_%!ix7
IqsfC!2uB!#r(|s=Q<}@Kww;qt5?g1J+Qne_2=5y&qSIk_2<l8zEM?>b-j=;badBm41bir+^vZ&=)04*yLL@UeYEh!8|U`*=ybHlIZ_Zu_dvR7nTWQR9R=QP
9<7ks;*?#?_u;TJ%eQ_lKa+?q6x^XMSvX_XsU`+b7)Coa>)6@e05XwNI_W+o>JSXrofN4#7m2?u%4<Elqe@zD1jK6O*hCVxcOrNb3rC>zFAtd-hg!n#UC)=?
PTkcrzmqzk5Yb>8;T@_3qX%NJ(}qw|9N#rFsw7`$s%6@kh#;df<2o4!WPA$yKl{kmY`R7^&J%nuv5#<&MTVha<Rl5W<7zLkJ1JMFSwCEOeap%CS$Z#99z$M(
{A7-eLJpY{aPk}0zGotCbE(l}b7%!dsRfN2LDYo@GzCr?ezQ+j=A$1iT=amKGPX70f)8F>7_dt>;c1AtXdI`Y0Xrfv<$x~N13~-!D;x>*p(e*u$%`4_aec1e
nXyN*C>INJ3u5@UwdOlc6C%2^l%i2k#j_7iL$gP11+xwPP-`P>=2zc*Q#%FB-+hD+2m7I;W_p51a_m`p2cTNsX%tINh;{^C*`s3U0JqYAdC%-3R_ssrXV%Uj
p4gos?v&UUKP$7`C&Pr}-{7whvxLw*&KolkB-F#i$IX*h&tCK&49vMa(!=XrpD)PZx|{aBz)Az{p{kq<D=D~y4^;J+lqXT=Jf~5}NaeUqS08cev-cL+<)#Hn
?qxY2v7byod*HpC#+D2TCi~(xe{AQc#kWc_Hv~&=%Ly$yi4c8+L^BKmJUc^X%P{|RNm~8z0gki>_r&qK4I(MSf;Dalj531U@=WK|Ro3yT!4Ob;0^n6mo1zn-
M472i4Xq7*K3w*ouSw<My@QBgZ-@btQ!zQulcDj~g^2x7s|dX$8{3CmsCOe5CVk@3M)TWL9tHC+i1uW2f^KuuO9>%scEL`lD5M9pv9rT1UBq2ktN&^USMTCw
A5@p|k8l_wYSNE49sk(rvT!m~YI$lK(l4{H3x1_3@sTU#9;od0Z&S?QuP41BTZ1%gE&^}{WdmUwFv6$LpI}^XcgCTgRCerH^YQ3k*Dhi+2RWKLuT3TNl}+~5
U9sxb&97}YzneWDHHwgZAH%~k6D(U4u;zr1Y)2NK>7CDZiGl`5JFG~9s#q};q#a*gGDG^-l_5*U|Jp6I$Uar+pAA}c;0~1|i^(s*Hi6=-U-Gk!rZb>sTWLTy
$bN-ObFu597*fwDzu}arDEo_}$sAjUbh>;kKEs>*3o+Q(m0{~NT>MePK=q|Q(5yxvh?M93HkFSgs1mA`QVa{}4oiASY$zh_`{&QKfWIh_y_=_`Zyo-(I7obr
eiTS)KK<QONNnoiQiJ7Un$noc$@ERw0@_#l6EfM{TDQp(X4}jhsby-#18XJQmU9hpV~cig0Zzakmgn}RhzpjiyU0)1V43x7J_N*sF4ik?kHd>!C!{QOAvvQI
GA;^q-MN%;9h?B^M4~ulqRWW&Zm+U~^=xHa=p|I@qxrqNm6@M(CNd`nU`l~W&B3x}b)Z|LyUFVFi8^aM{f>f0Nn_lxQoX0Belduqbhg|PmzppT4Sp5y=lxhp
2SoSnAcjnJ<UPy@JT1(w)?F;TNi~Pdj~m%mt9Q#y{&9j@vZ&;XaD@2*^suxH&h}58mFoPEu+^Gzmw;?Ej1&BlGJVU6-o902t%TB4)GQWA6RfL+khy;j<|1V8
&+6!O19btWhesDrIOz!gW5mw}NO+~k=0sOJMLsa(s3Nh4{C8(mqrWVV<LH;*#Ux)vFc~S1>Vy^N&UJGP&mj2EK-=~bm(UgnF)kcjM?b4Unc^)`$c$DmzQXl~
^dYQ62&I$CY{WT07ARmva6861kE#PmIY}A8DVC}!`+M>9FK9EwfxD7TYM*5SSq26vI1YdSIX(`t=|iyHvP5_f<tmN5M!m5wi^A}UW(;d@=;f(UZ1_43T$rwg
IyNDO4!yHnHop3paHz_!3i38piLr3}S@0{lOt|d(_?2R6|Fv4<2GawEHck`ce`9v(=e1~`X@y8p@06u#pR!b|q4?h_dG3Ac7;?f(Kj~J0w7dYM6k{Td9*&sH
6&*y>Ef;@{y6^a1_jsj_JGK{Zg*x+s>=O4Ed0_ci*5az2y7BMJ5;sep;TN{(nBAEp4@m`m>?MJ-2-j~a$C8ATuk`DOwsC$ReLgaI#rXI=p@7(>Rf<K)a%mt$
is1Qe&}P+Sqpo!llqjc~nYtI;^0wEby08^QLY*OK47pnT>ZRcG8JgskQ%!Hkub{DihC|noK-P+e62Ep**2P5*F0c{3D0;Y_#R>oAxVrXqF2c{}8z{YQEk;Nd
P-=>v;OG}2?y-nSt2jrS05ruz?j*Ry?}#cvvUM`fs5=7m5=L~i(uXh#&ZAeQuhfaF{>89=(un<7*!FkPb`+(k{*7^TX2zp2^vWK^5S_Ssa&!5LGlSFgjBpCc
t+Air6*&L`SBYt8^$qf+%hw|2I(w{(wu`edAwLO7@_80QT^D`bg;{|NMH$#U0%3*XxLQEg3$|<*LMSZNZr=55;T|sekbk{#wKs@O^vZ#9(3^tIK>7m+M|`+c
O2=gLDz!v6(^-kK-dI+KggL`l@G~YJ&}Ve%R%FE8)FQUPEw>(3gPo9QE}<p_XRQChN$hOq6J3QVZUWaKS$z@)4IpjXlW$n^rq2}ii9DSia6hy|Nvqa{7@4dR
)T>_)S+^c2UDD#2bF%SS>7-^tm)F8a!#!0s6{3Sg69b4`T3&C%jd8~saQPH8e_mE&)&g2H3<TTA#clkO+7j*5^QHvDOU)-$h-m1e!2rz>bM^0oHX;`qRrDqU
2Lv21et<2?Y&ZJ9=Ge|WV-IwiMSb?{GT%j+K>!=0ET7mEX)KY12c6on7YM6oO%*H2<<=`cR;+k96GPH9u@~O7x(=_e>^5jTx}$-<)6B592YMt_bI?oOaRKBa
wJ5eHumq?hvcJnhf>F<T!&o0r1DWqO{T$~KIXRh4L{PoVpvlBo3srA?8sM~Jj3K^j3(Ou|zwS?yxk+DXsm@j&`eYARA5h9r>s{K~;U-7q|NXFUlU;(v=Shjj
I1jZLw6y6xZOs&I7oM_$4O^j@h*6nb+tOclF%`#R(6E8x7YkkeD=A+a__T9bTSC|M*IX%QNrOkA?m061sx}63P@tshX4AJYMMk0l6}l)PhGt+JwenH(OSVqK
LD9cW6eHgV&c>4UiqY9GusQk3fTllpK29>u;t>%<S<qq7Lf5zV!IlsEQ<|vr&sKD4Oc&fUm$PS7>ryJ6>MS!9%Xe*TFK^l(3WXItAsLieLt2m32|$i40p5=1
4?h8YKK_JqADxuS2~_t!h3+^;rY+>02N|6p70WP%;J7|$i=vasw4u@k0AokpPVogabzx>qxi6E`4dc${XxxU<ItmVW<!!|WfB|NSUv-enp)N|ifI+K-9Rph;
61y#~<&8WJ)y<p1uG)M9>8J-M?8Cqmf;Wa6FDYJv@9m6HW(sw*G*nuFzb-79YAdccXh_7;8qDFJk_c7oik>;!N?^R0$SFR9&-i(Nz_duFPNTPg*67Y<pd!$^
sD^BI$2-Ti^P>;dm`}M<1lDvD<;r!i;WtIZJZLT<E6?MRaq|{Yi2fty4H=Q`w`nFK9VRY?K~*K+q#hx`e;7L7V&Jo{&ay&%!iy|we_D|#21G**Qn~fQbH;=7
dMt|%^Oyen1tjI`95t?6Oa9=+Ud@^x&b9x&v40U#gkRg2=_a}0PEGQV1Tdn%5E1iy7}6QW*>N5cCX9u-{G#ZCXC45IM+tg;7Ey`{*ttS5j%IWBH#E=KZ2LDd
2S|{XXRQfAD7?O{C7yQ%>Ly>h&hcK9Eeib``KYzAZw)Ho5`Q)f4C#CQgj|nQ8+@-<!9`EVP>G54Dysv9K@A=+DFkE4zUa=smw;>QOSLCq&^GYT-EBqx!Ewg9
eZOM&OJlt4_P)I=UZ!vuoyhug(fV}sJ*tExsB5eeA7)(ipFFb@FU7l?k}nG5_A;J-`YZNN{ws7$UKu=j{dU;AOM#`h?m`zL`psmv!S(&db8$4bHDEP147_Ht
X%5C^KEjM2l|chL_DY4^x!=e;msK>dZFCeYMRjUyB_v%jffX7Lqwi@-#HotcpQ;`Q?vbGqT7+k$iVx-C&y&1OY_e+vVo77A?`F=(0Vdh=Q7og$fyHc=$`S2Q
-W{r@UB_!|hW5!Xi1hw(`?;ANNL`G?qdLHukhDdY>~9s8Vz+T3>CpBnVd+;j()m`pwxx>Z$u8nr(Pb=W$x>xDR^YjUs#!+^1Xwv0RDJcTPNiY(SB5G&F!K8q
eQQ{}^*TxO`F9%;qi@&r3`r*y<unbphpUBam;~sDvFeC&i7mkLgd}aeAHnh@#|u4oIe}6*r}D`<`w}~YZnssmkF4j(OmK?BqBUSCOiM7BZoLceipziHj$8%L
iBZuc&_Ikrqu)0N)L5tVMc7(CE?GKM;S#i<gSohaMJ0N5T0Q8+Vu2`J01>l7@){t@E%F3&T=NNxFTZtv7`%|k#Qx)sk$2LuFfCoh3Ru_fkTAGMe=W&aj(t0h
=j8CPD^#%n6-Dnat`<SslM*KkN$N{x^E@~}EackQ#f89hi{7Gv&EuMHurG!Vz|mP%;-?s=DCbrbA$N1&Xpq6erbp8Y5x_X~<pYTv?$u@91_4?0DL+9jnafz?
##T%$+Q^$2KSLaOVn3Ly=QisrW8mptcC~PkPhD-0sY`NPK}*=tQ#K`##?IH3>3Y-m?HzI{vdqfxIWwW(y#}$QDPx#NaYV67uo!P1xU_o28#^VQ8gqFqjJch}
2v}L*G(2rH$uR1VB|~@ff|~1ij|ZGOI8!?-cfz8Y<NqQs;Z+cM!&k%yS9h^ZBf2qR*V}*o;9uPSm^TfJcK_&eyT<{hs3d}h11Jwki6=5gj&DMp6fX0fF8^1d
we9HNF+m@|W=b3S_5ImFd@T3LUz=LXsi32K!R=gvL?1w(IgzA)+JGzYS?=GZmqDsEK1V*v54rCVDPfL~gj`pz6naH;E-;z(Q`A>LD%f5FGdYe=<u}F`Pm6_w
$p0VXu1OK5&J6_iiE^W!#LaY_>`h2GHy8?jyXGX4J+O83CV1)`q9I1kQNRZ14u^39j=9`&Q6uBsFM}d?crgtGLF7^W?FW^N=&BOA2SeZoQ{I+CBj=u05-nhc
O4vHsZh8_mb?v2Ut&E13z|<mdWm+|_j4qp44}22u=f(7z_^edBF|5jJVv$DC=W@+AvHZsGN9$0bFcJRQAtMYg^{h1DaMBgj{Z7B(Ifosg!^6U>NiABD=N0Zf
H3p*n(J*D6x^hNf3s9$xBeX4JT+s5PnKCQjd%ECDNW|mHO0FB=W-&Gr<|7@2j%Sa?9M*`V<D#++n-rs6Z;3&*r^dya0$S`0q2^r=?6!bUz1|zXh05D8jxcU*
bxR5=bRYlUg=v9;Q|rJD`f4;nY*(cLF{X|w<#GjV)8~^R>JinGR!dp=d(Y>h!6YAjrI25=#sJpSvxZWNuVTd2MAG5|atXZ#$}_3;mmv~B+^%<{%JVSa2Wyz8
v<>b0Jha)?<r9K`Da7GItzY-cc=|KQ)WJM(soWlTtzX7}V!?8U1c&Bi6zY_Rehgq>#Wox#Zyg)M|2KMjkg!G3(r({2X@I5Y)#xNtENX2E$B!DZzI64t+3#SP
SZ!VONnuA{TQV^Gt0P!nBi!V~$P%)C)UIcB-nTXz1?%Y594;|JdU1?gbIrcW(*#^*5Jp=<tR8N>%GUJO?tjHUU!}Ag(v$UTjh|_4{4Y1ki*-)Ltk5iRgTF?i
L1D`hK*wJe7xt|h+x~3%S~l8x&&?`#^`#XH*+^zq^Neev9!=`x%CHQ&{*TRHu1%gY30WZFzKrIFUR5h}Z!dlFT!y>7{abGEBjT{7Bx)s*Wui`J7vxE^sW6$x
5P?(PP&lod5;1aJwN>=~GkX0MbYZW_)8P%KH9^Y>O|SsOcZ%)AoB69=a|8gT+QP?To}a$RiH!;w2!x@I-4zgl5?*UwAR@YcNkG0x&5WZ9`DWji&mAaI<(^`v
;^GxLH*yXguNEFqeAmiQa?nSc$*JN7_*`TZDu7iqyT0ku%)8SqxHB(-xD06YZgfQ}Ph08LJ~cIZP^p&bxw6v;chKP7;uAoo_Qs6)q!<lESc&Rnh>=o>o_s3!
4ReDIh<a$VL1*^?*@24t5KC2rX20+(tJ_9kA#@R^V@u+FLxU>;P2L^uApp{v4=|VAU^pP}m@_5A-hjTHYoIeS_Lyl)nkL#1(tKGzaSfXa{OJBg^E=j{=oID#
R0SY<NU)B#&UmPV&TytZyed<@g?I)}_Pl$gtG8_iUr$GqCB4HavLedQ#s%xCvg5?uaedkHJb;J$*)C~ALQ}IjI5a)l32+%Mi>6D|+LpwQGQX1vQpScdo*dRF
RDocR?#81o-C%N94xtQMHLznl$ce4>l-nQ`6ckT`B#2N#L{YZp?*nn8q`ds!ek(~RLj#d$f&ue|8yf_Hf~61%dAleT<*YEnF%R$aI7Ks-ST_UMb3{jH1@9`b
K<Z)x1bdaZG=fC!KI(VKx@oValOruDMQpHwNX(7VUFu3*!=yYJ%*Zr45Dx&fU)ck6mT0Ah&3Om%e3pp}4E*za))GY-(Q+JsyT?b!xXZH6DQ$aMnhI*^>KE3L
1<%W<`XZsWt9Qd|$d9kmy9)jS9)d$FQ9XIBRkJHZt#-^F4Wqb$lBG!i9xs)8tD(pigH7_9i+An@et_!HZtLD#21o|7F%Ns|esK~XiGAFcbyFY#!+WM58l;u{
nT2cET3oizx^v*CV)uW+gvk%e!dN{lCI*uj5duv;$YoD~VPe)>)?M$R&<tB6o<VQv-R92%Chc~Jwj2*SzmXnf=DyA$$TIk}m9pf#@An%vIoP%DEe=46F>Y)E
Ry-|5j_0_%PKpSa;iXXDIj~~JotKivs0Rd%5odZ0G^bgRG~H}~czyMx^AytmKY3rqSYxj;8}MnHOx{qP9JKbc#J>;!Ka`?*=RCDuTyU3xc4xu^$3x$tU2kZ<
FKGs3#G%Y_WoS(yh1N_^*e2_yIxTQXE`bl+`FW9Tz(_PcA1}+;q0r8wehct44KtQCUnXTijT@`lZX|Nk2eSP|f}zxR@WW>!jl>%abz`FGnDsxo=nrgQ_JpGU
AHvcU149-0n^4DRMhnTn1TnHX%gAXR`H2J76l;N=u<h8UDO*biKc#eVk~g8GaH$hQ0<2y&=q67UqCJ@1g!QdQ8^HalV0$;g>pJ#6Bo|j_5|^i{t#yFG0C|$j
Zvs>G$8wW}1cQNy8%0C#EcW0g$o4@H(WcCUw?`gX`RpcFp)#R{PAV2qUKEI<lxm`V<2owhgDNRvK#Er#!^$xR87j+OOyrTPEs{zhMS3SD=5L})<hykmH4WpP
GLqqy9ji3WcxpJh@%M_bH>!~FG}_2pvKF`S+8b&u-y7=P#BAwUQ9+4;uhj*-W5aTEd2#pu-43T#kI(Zu=(r!rVBIO2Z&q5C-Cmh{{~hQ`U661{4sNeVI6v7#
*v{W3XAj^6LwpDBa_6olK5h6Kg&x|F1;2L{JYE#A%mSV7ovH%Yqp@qf1t;d=Wyn^HU=N!%`iT*FIce;w@J2|HlKo2wdAP8h;~>KeXX6`dJ2NJJRksz|_(zA%
*x#eqL^W;xi$vaCNN)SnM^0escXtqrF$G_2&?s=Eu&|LmxdZ1mzQY94n87Sg2rOS~4o$Tg6?!z9J>h#pu=5{koX}`X=TyO+!&5y)4%CNyo7c0u#UiZ$Y8{5V
{*Ik!4x9Yekmkvi?M|HJnw6eYP8xn_yqv#vc&y*rxKqB*TW%%{XGqff63glPA(c6avw@&Ra~Msljz(H1CljNKnOB$c{V{5;Q04!GAJ!&*6J_zmsdpq$xw5;D
q<pYry5{(Q0Qt{5;=#hgBuSEZ6?E)*dFYfqZ!jGM7s&kOBAT?~cIy>MoZ&qcCk_@H%*C!$vMZb2{ISb9fgGfX^F=R#&~VM7wZv(XA;AibV!DVob1sza535H!
GUi|?71(S`588opO1F7+Z4%(KCx_4SGSljE-b^6+LvFC^#0)(CPiA!znB>2Y#2ij%53Sgp)ucwa-dV;A{fD6lkD>!frc;{1!9IueHoHL^bMi<p&!(v^N9lcX
9S`njZg4Qz{87@7)is(3l!8Yn-p{AMfV^s^P{L0k2Pi(Y#4jPNkGSaD>uc7WjKArE0$B7NmsEUCR0|Gb^VSX53uwOhV=3t9MOGIYEK7)kXPlxZi-6lAm_z(m
cFwAspV^z^er*+E`Pbw>6*?ie`F?(?y(agPB>OiB+2$80Fr6U=OC8J3Wu*Jh#$ok!1@@Rvy+`an`v}7P$P851v%~G|PL;ATa^qtq@|mowReo)5_T9Ix^=#MQ
6S1M&cxEvB8e`4S#W_jt$`p^1+SKuts#&fp%6rbqgAmXl89?C9&i-kW+@??+fYiJ~kDUlS-s7L_K(~dYc9AEIX8zWE3+ft^c^D%_LoL~nVt)W&AMyf$K9Fr(
6fH@G9fX4ZyCqr3nmu~tBb7i{!?NS%L+;0S>To{fd605qpIiM7{kXfV{v+-?q_0ir3k)VzoLqnZhB;a;nCp~h2|tLuqHIz;m_PpQK=&5~m%ZJrxR*2KsFROP
q{_bZ`Oqu;nW0%dCL&8q1bx^M)QEIT?P&L$LE4#*+#Vw2GjKnpPd)8Pj?{aMxb*taOt(Eb0Ow58#sE54zhRkHpx(tD69=R+)g)L6)E(gXEp@%p+N`g6qoJG+
1y&ew@|;*K0g{{+%jcqpkvJlqaJW%u7~`ZY@JYZkO8QdPn&}No_0JXDP+a~A21b-U>~)M-;qE4T6vP*%*c`=3N^1~w8(PI8XVVAyp5XQcc3vn$#ria)TFb?z
X*;~yCL1(3(nks~vypxleA<*F(W}+ZL&8nA_1JGZeMb~aN=w5`XF6F}zSWA2u#4xexTTqW2OV(la=Ws8RC-)kukvt}Mn=9(86XPKWgU7mpvr0L(>qqouj`M>
*nV|)_010uyvz~JUUYuJ%Y4L;Xo${Wj*Bt5iMn5fK7?#*%{7Sm;ylx~s5zS^H)7@wSgTpYZh$$f@8rZJU}Cl)1GIstMMa-xc>`BKPzq1S$Esl~$ymyomz~&<
RgNd+N8nR=G9`7>igbXmX<YFumiBj+HCO)bl>vKc$9f*5!D4MIiNEQdDV`YeKti62MzX>h4^WbD<+YoC`|3NrqT|8#M7~x+12|30Y<6XnYs_OmOS$N=E>J!Q
cJhD$Yx6zWuRp5sf+B*yYeb_2Y8<AbUyx+V8i`QiP0S0!cDSiK17~>nIbo8AGZe?Bj<0+vfB&ZT>=NlEBy$!dIww%Ty#ZPDur9{h6e9rjEB!X2JX!ib3-7aC
De8C)fJ=xu?WmAQ`*A(}(tPwdErnP(iL&=IcZLCyZXMbF9XnnIBqFT7VeG^lQTt+(OeTqsKm)iTreFHxvtF*OS+>eSw6+TLb>^ldvz*dNeG$SZk=M2lP8%M7
Pzo|0Zq*wH9w|?1B;dvB?{ci~_`w;val~t{S8eup`>AP)am#xU#{zasQUHF&)v3X5O|5ybyA1`>%7HaR#FtK{-c;mHgF**eBZYIqcgj05U<12D=2)?5%tqBH
o8u8Icbkjl5&aG0_{GG!9`n6EK*k8f;npen)1wxk&1ic=2S;FB@Uq;8j8-dh)+bcF*{{s{|4!yJ$TX(ke>9IebU<AquoOYq34$$j@G%ssXR=7U7*eOudKVn6
rn(6s5b&ShP*6$OTh^W&?7k(?8k8gH&#I>MC0$`6)B&pP6vRviqR2Q3;;N0&F1y(eNyu7|v#*fPZDbE)Shll0JpaHd?*xN@*qW)lP}iRFsKrx?=n^j3Ch#ZB
0GiZyi=?{&c&a1W&yR__mtjzkS<~=k^r$z}@o+~Lcka4N1hx7@d0bMrV(}Yt=jL@LC3EqhS}-0EgaN;;yr7RF*#!dFTrfkhCVOv`b;&1@JvJ%H<*hRyQ%KbQ
`IdGi($ua%7CA4gml43jU`+n6J0Bhe=Ugu>Mby1a;Xh4|rOghpoe7Q$24mGaTwLXnbDnruXZTr+YhpYbUNv@NiJR7A<y@2y_hNU0itZ<%hhvn$eW$%J=GJIO
g#ofis&)c6R7TL=GgfejPTv226PohCiNaEX`ABcvdJam~(xyPbqVRexgF+Y|l`*XS@YL9;?j&nYP|<5>21f~79n$~i5_?5j744g+{T;H1@CD`Xz2O6(Risrh
Il6Anf-}aiEaqV&w$x0b$wH!SXq=QSbHS{Q%PnQ@1#Pu${;&Syc%7I_!Zag?X;1t)lj;ryA+*RfBue1!#{0A!YZl109Od&n+h@Fad!ZQ-3bMC=4)nzDuzP%I
;(BUMEB5|w00=<j_<3F@h+83mQvV#XHk1svIqqz8H>3a#={9oNO(m%12#pdEeM-_nfb>A#P9YKXVt-xX$KsTsL%m%iq5O*y-2nI<+Va%ba`f8V+}72BJ`jPc
oif8aCiA0r^CJhWMY#@9(O0KE?hmI*a6OHjBoPpmhMF_p8S_h4G_D^kQ_}%=n*Us&ws@%#d_7t`<eJV({Zfl%xXO2><jnl9kLbJN>xei1p{CG~{p45ylzIT-
;7P@W5LYedseu}WE&$+;^^A{r8E|&!byIv>`?PNH2#N~OD(b1edRmz%qK8;T_Ss^|S2m7k^38exT&$zkY&<~fg8YVD%h9xrYfBLzW~#l|=RCIOYifCmDdBR7
mF;Ww0nDJaabj$P1wbkc0xG`qIsqwCQmgb@>K1rp<%bEhRy&c=VzE&~hexg^L2H)%-SK$zuPv-4tdO0ISQ6MquS?SeO+=gewy@6g(mQGCx_*{DcoWh5X@S0&
ht##d{WTpEPQ})3Sw9viu`|7Ri@v+t@AMdgO@HO=3dKG6H_3}C<J61@9YAipPnx9EIN8ycvZg_gfiJsFoSE^#{Ov`*g6%OX?*|Jogcom3l+}rsg!l3)iZBjJ
n=^~%>y!w<fD)~1$-my@RyS(^WR@j8!O?&n-*y|ll0n^AXO;EXIWvNDvmL{)l}6&S-mQZoy!Mfdes>@RxhNf+hH{-NnCLA(mGEhx0>#}s+D7-;m8Bt|bBZ>(
D8=?zXt`nPJqjH<O}JrSY~^WCK$O5b1JaEv5{$Q6#}0ppPeJZm4CxJT$#*{_@MJp;C-PgqH*_K@!m7@?{-V1CPZF~S73`i_ewW9kU`C-0_-|ps#W|J>qyUS3
_ODgq5%(2Sz|c*8OP%t~7UQR=Ey!vZJ|$Yy8sbJzafq#ksHsl8F!zHkRhn8mUYfW%`*yQwso~h#+SI7$#ve{c-Bz6i5P9cA?JBwfJNz&QsJ_Hc9Fc^t`d|ah
MqJp2H1Ym_S0F#S0(?4-Z|5dkVnWwXK@C(!{l6dDz^8CR73{_poPayCi*e(p)?I-=%DVP517+wEE;bSINq__pRBd%I|KZIYA^9xXOQ@~yAyhD6J*-ShY6(Q9
c5BUm77rI|KoCrnr3L8sI9lM6x@b`5=fE)Ca(8Jx9;F2eB)^yccc7)>)nQ>lt%kLPr1ASNV#s^|ywzQ~=hlW$CzDG1y#N#ODllTQgC+HT<M~|ZD7-cNu0|tH
3H-@ev$+j|M~~bT&ip)-Ilo>3(~M@dEE{QIbuN%|Nz+fTet)-uOeF_e(Fr8*J=UZIb!L)Lsa3<!?QZu0(WI0X<pi{pW#&}EWwd4rRiRUwvj!h_9g8Z4r^VDW
wPUdio+-8mHxQf%d)sU)ZP`0?;EP)>j-~}OM0O;}$)yJ(<E(*#_}p1+I>zGPFy%kf5@#Z6aCS%9)b3|KuBvx8j-Tzkx$;Czr*ux!Jea`hXH<1Dv%XR=6<rk^
1OX3b(Ye5=WUEKGTiC*^xYy0)GGn64K}gvbjU(ZQXvVXr!W8%-NZEGYZxDQ!42q6|*2pu<(+mIy(wP*`e=%+hYMn3iE3BywyKs3Cii2U|O1!$x%Pl#YxYJG)
U~iuYI?C~b@`$eFqQ8jES_hVKM-K9s8JuZxrus)lx~~yD0di+4)lHYG)@(2wR{4YD-``*!`Q*p&uzd>rZGlcS9NpY6yD!OZVC9WVeXRE79a7IdO3|fu#K1)3
JO80s0Ckwb>g@8i{oGpx+`!vJakL{z;**kz+%e=aZx6r0RK#rv`EZ+kPs1ONjD5n}kk9d;;26@+A5(WToPb55UR!*yTU$48{Yq<mzCWABy;!ncWEg|hVipb(
vP1O7n5wy_O?u^_NQU+pscUHhK(#KJ1(@f8K~-Dp>Fw;)2m)jc9fQ+<vxy~?D!S5FNq-iCYLm=Jln)4O3Y7hbz6m#MH<3G?cjN4wQp=dEe-X=Sc??C`!}w}w
X5%uCiS{&0e{>S%f?;0>N*K?auGip~P_WVNOISh3^hKLJDaURs{s}0Em4DH8cLF^Py<&|ZgdM0pE4dpFqx9S^+yHoxhF$#6^P!XSZAXA&mu?Ffk^mG*dhc`e
1cgoMI<977C(tyBiSFQ(iL9~!YRbY0F&0ma5X_-yq*)HI&$j^*F8Vfg@LZ~&Rmc>&0{c`3`;bA~KKGZpxKFgc2Hdwl?Yx?@c<y%7p?rNco*2XoolDQe5SzKM
wWmKR;6896pxl*W&Rc)wCrBS~{4hh#D4;5S)!x7YV-Kj1<z^9_NHGlDIOthT3bW%*su!jhx}L_-xXjTZK4AbkyxSIzs*(NcI-5<Ev4835m|AcJnVwx^slSTV
`KvY8@Z0n;m>;Uw^G$fvpvi>!m2zS{V)h421C}delaEc%<B~1>9&GK;Qn;L6-v3KXSD(N&{08QmSMP6X&&F|W6@S1PxYzI<5<FE_Y*dv$z2kIZ*_vkzlGqwa
F0l_OoT4=v`^Pzz`UZ<XXJ47263)15pod3vRa=sB&xi>%PU$lJpYklWPXr^C{JmG(=rk}d+~?rY7oiOK-GU&C+7Gr?sa4xqBD**m3Gps0_Q7U#=A)5j+q;G^
)r7LYP@K+#Rtq3C`=1gRwZ$oIVsz%n=8hUd{<5`{{2^MAS`=7?-FR|*Wx?o`6*l9i_Ttk6X6Eu~*SLQ02H_8+LOWjT=>BTrd;mNKa}cY$=dUWQwAXU=zeY3X
67fut^jXyCd3-73c@Pvv-zit0#@hY%#)pUKhEZ1kZu&p7Z|@<sp5MeWNIw4mLBz!p@ORHr9G$COCGIZ$Ho-1R*KuzpOq&0uSyMbe>qefkH4Ht=!$lKuC3tAx
S8C>%4=qA>K5D*4+aUbXSvG6R2tOKufrr>!^1d0Xtx@DsibzPFRO|(@tY~AUSigUgvcT8wo-+rNC<I!$03;1>Y6Nw3v(8;(4ShH9#t~7<SfYB<6$2olEjEY~
Pa8o{BifxcVtd$V=0mG*{N|Oz2tk<=eRJGrOs{z0cz>Hq(dKwRHBLkpmT$4$+#fjK!=T3vS|!{RA@TZ^9H^9*C^Es0(E6&h8Ul~hE~*<Wjy;aGE{`n@E@6Y-
iY_VP(!mkm8Dipr-D~I_<-2IiOaHI)Tj(q%k#SYtlK!7#-^u#{>)<m8t79S{6{&u0lkWNBAO2?1M5ZA5=}dM@p<#VO!oV(#Xxc}!5kgMv`1`XWX%pgUJBF7H
$?$+nH<vGX6TA)~m0)6bj;IJ6<(Kwq*ck}2<kbt4C`IKtY<A!LgP(o}yXMzw?o0)sFPL_bKZ%$U>`KG*Jvls*<D;phi8U)vx=Sz0JC1<Oc&}aQbYQc$0m`s5
?gw0Q3CM$~7nCrEFnqAe%sX<MI}PbPTItoWQOC25C5-tRTJpPg^&k3^v5G(Lqm-xM5~^U)xz{;WqkBc$9BEd&?`hhM=|F+YIA~`{tNgRs+NHo!8HXOalODds
_)t>VQ-?jo1PZg8cN><%j9V=PI{uXA0V0TK$G%nTQ7S8}jZ-S@A8ZI9wEyFi1{dLSsepM)shqxRu)pQd=AsOrA2AlQPs_hu2N%8Hg0-RNA`L(LPh;700^gu`
4G{u`NZqO>@=EOuneN~<H+Pf$ber%*eKZ|I7yTX`>Lv%3wa`)(PVh#`000+RviXCz@04e%i{z`6Rw5^W;2Wa0IT1I~WV>FfGBsIj5#Jc!qJ3`ir?$Q5Sy!By
wfN9fIh;1rU96@6Ck;yD-%I%D6dEH8Vi<*598qW*g%wxO9uG{~phPw??q{!bS<Q3~mQl%Wv+`CEqm9&4s4WMa-e8^0>ALla`Dr53Ot@Pwu<+JA9~EeUWOrpM
-<t2fh|IuOMF4|EFcfq}RK916I(As#xsW%nPg|M;g8Od9i~KqSc>EI9lOg5{7s@LJRCs`r6K0->0#H;u#3KRA5)AiKF^6fsHm&Mfe*N`~n2`z}iHdQ`aI_e0
3UdhMA^V%uA_0KKz-YJ!SI>A}C2{PVCfuBrbpGresf8;j!P=3_hGPnYG+3D<nP0}AQ$z|k?AbtArao49Nbd*;vQi$oaMP$KyTJJ*&LKg$2&S`f=v-R;-cLfh
DHfoUhhI{t1%WG*-2gwx5U&q>E(S1CEueRFES@z(4<A$^g3_@6-xFOS9WfA09oc<^^7&-{V<)ic2=h?o^!*-bsB%J8kDPJZWTuV4e-@#<-i@;sXtWUap9v&A
+AGS#G1lOp4xa0u100)uEBe~MaRHOcs8m4&ox!==e~Z7NEcV>aE4I}|_`BRtEGvoF<u(VvbNWaYJGxoMN6csqwI0>l=x(UShLI6-a?garj|ZWd<cHa<!3D6N
yk(8T5U}25GSqIwpOXT4O$Sh7p6DuHn#y+d=JdL6Xx&gMO?uxs$p0L(Z`bJl>L=ow{rIcsSE|#xp4a6f*MiV~ht+p`up0E6UH7n|y*k?A({ci*7QdYfETGuV
z5*+SLrDJc-Zk$9u<gQ<zlhluIkloMnrr3`8zC76S%6QGV3HXW6I>A{El`KBMpdIqb6E6Ee*5TA5o3YcP%d1sp(JG^veZFi*COZh))kiHiKspQ2eHX6`{ibh
jqKU+_|lst;91T2G*OqOp%z<Zz!4KJ0Lungn9(eLPaUSyA=c2%Q=WsdF~Im3Co}l=y>Nh%dU~(uxWn1bMvKfE%eTc8Bj)D)MUhj*ODpcWZQf9#-)yuzv&E`9
fcpa{C0tKp|FW;{qYl0YxUs9StJHc(_rwX)!Ig!&<>|q-+mji&RrGiCLpCoCS|CkBJqhghqU)T6i2iSd$xaz1F~mb~ryzR^4x<8$Z>pQh;pgUDyL(nU{E{9B
Eye%Ol}~5%T2Si<)bM|A2bh1Hn=gl>iLfXoW&atEepOn-31*SQ$93odrNU68<l26eV3H%v`*btAcr}iH<6L7yVj(XHF6bMjOd2zDoGwEmYv02io^tuGK_)k)
qV>52hWS&$pVK{!+-PU-@e9*v9@;+=f!eGB$)+gNW_cXXE#b_YA&TM1xcx+0X#@P>w`&F8Ka1N^r{*GlSZ_sXhZ|)nctpXiG^U7Do>X((KkvjYb_=gM%;CKQ
D1%IFw@~mgRi9>p%=n~jtTzyq#3C>+29Q^TSqmWXr~InQn=D=zBQkqViQrG>Gof?7hy9{b`aGyRFKoAbevgwDl_RkvlsT=OLE%<$!<&7vIZw##Wuf{2AUA~L
LQrlz8GzGl9c@Q+BhT|Y@^qjZ=WaJ;-L3llv6N1ZdQaU%U~F`Lpm0&u6&9iF^KkmQYeeT92PtsEK1wkbN;u0sHrl>r@WZ{urpc+bmp2wlpe1>-E}BmG|4AWB
lZBGN?KRgJn?ky_Ao^BUBb_BvQtZmSz?(LLc1TiqJ!h4C3ZpkUKhV7FI-Xa>P%p_l=h2j2Ml53qgY+l-`l<7SBjnHJ^8Q8FO)zian87|ca0i-bqPup~yYhya
ba_jIjB^U`{=WKj(auhDq7<@ea_=F7<cr}9krtowXw;7KQ)DT+K`s^7*?q>S!R%_UbqPlPoPBGA`nMdvIR>aP$R!uwkA+T=SW%TnFe=mSrHkq{5G4TNZ%#pp
3Hp301pn!-nP*c5E80zt53%daBS|>tU-e?Zv5!tnmyp@6xl61$G}+8`=F2mPi~(b$NYBXnq$nn<(-uoiK&QZs1NY<`YAZVDb5+)<8G|@{{?kueq!%1B10#|)
*YZIT2vnWKAs&`gfA;plW&r8~P2~-G=U8&}^You+xulcGZ%#AkK@sbAJ3cA%Jikpdb!di!>D6W=%Ik3h^x?=t(3j~*eML`h-QR)GWFCRFZ1r1_?`K{{T)@{q
+!M7Xt2%yp>;7wK4nzaIRO%UeHpE9SruFAm{Lw>Gtv;!L>kaSgA>4h!YdkF-7iJ1snEu};4_Xj>qVveXfC&ND=$$}vZR`}9b1AuZIl*-N9YT09#kb)*9Vj^J
LD2ApcE;u$tVWsH-VPa6*2u{2#y2g~)Y!LnrXl|Nbz5%dx;ul2a^^0z0b{Q@djQDh-j6GB-g$o<+X66X0erB4WZ^Dl&FCp}`skf7Ys;B6g#QN2=5mJDX+7#x
I2gBpk`Vx#+#x92RIQKC5XOPVs!w}x8%{F_<^`B5ti^!psQrh0rAadz$399{&g(CCz53J0pD1e%l$_lPdG?6w9_<0HC+l1D-*=w3xMy#(FI!Q%3w){%`nI6Z
_Qq3v@r>}KoM+GA;CHeIdywJA&gIJqpPmCD)4#>VUcCFt^6OqcVC)I=57?id>ty?puz$}DR&SvV4^D`Di@%`&Hyh-C)HDz-#-P2=59L$oNo{P>H$YswL;ZAB
rYEo3#0%K*Bv%r2$kY5AnaAukG~Z-AVHUdH1sSFmu3Pz}y+*)AxZpjL?yO0Yp9cF;2fLeYV}#-fE<iI|?usH#XBdq{H5r3>Jhg16<{hiBIi??sFu0f8j|x1X
cbo@=zeI>14zu!?4?Kzr91Pw0Z4-`Xe;mCpHuROmhKlpar!9DmS(0cVzU32(e*zSznwe@nNcsr*`c&V|4{L9xr~Owvr$~BlI9AXll*+;E?)6#`Oe(D7W8<U9
2KvFPK>ms02$;pIA)!&3poXS)Jxt*gb1l=f<@Zx8ItQ+6mUBp%w4STQ){1%4XJs9YZ=HTzKt-RTFm1$Uf4TU5&UsG@vJMh;)K(36L1(W+K5|)-@T!QtT>XX0
Ii>b<bRwTYeNIAQg+Rk>b5TOK9jf%;X<)R1+NZsx?@TC&$<^Y0ju%7R0EB*Y+1pgUd9vhzXKTOe&c+WRycz6PnJ583k+ok=HNss%cz%NT#6636H~%bDs5Wvd
gw}o+bCrBvzTZCo5ec1}F{V3>H6qY4W`^q|bFWDOxfzEGIWi^xSDyClCWi{F99@EZ?k2`ezZbUYncg|L)9zOe2@wbq>Bc~q{1kA4gA$Yy@Zik$Z;GFRnY=m*
@LC4EFwdgq{<|CJLN_>f4g~Y~@9F|BgsmdxDtxGJ;iZN7n<f63OEfP07~Ks>XM$B6@bj)>@p$6VJ}60Mj@$h|1%M>qy)NbQ*ySw5#^&$OYW`{h&*&EqK)q6;
CZ}o#@sxhtn=G%?WLJV$E0E&{tu*~V&_0^iw6%U@AyB<`BvzYVvjRuU?S&4diEd%)57aFEL=?u*H0hB@5`WkG?B~ZxHxV@mL?nq;X<2|rZW2UmRLn5G-*{(L
D)G%O*kz+y-F8BZZhg`b1|n}bE;V0bskOtYsMweWu4+tW!RnuC`nMm|E9wu3Mz;)HR-am5@7Lbq3*a%4Uy`>y7%rybopGyp5}@6jY%V%Mt3{~9RdmW>6_P<H
OhJFwgdc@Ok6(5%&m5^cwzqwDNJ5;Q>c;U(jm+s1XT0H<#96s#R|hfv@3i6eDDB^YT_I+u!*5_`*1$h)ajF@I@~6_`Tlg&e>D~RLd|tuZ1J)$qaJc}mrPz!C
{r2g?A!g2@wdHPy!(Lj94mA-bf@Z&flNh?yDl!JS8xQ)p1Hz*62+!AOOM~@Zyu`@RH!k{W7@epNzJ`kC31cC!S%YMRppROC__@XC^FZwyvBt%~)%dv*zzzyh
(ZMW_#+)KL4_jr^I2)|u>^^u&qvG%CN~GHzVxTFZN>r;ofQuf;Lf?OcqJJ&OBgLegQN*uh#NQtoF_@<cG#vC)jL*QIciA8M@&yp;Z`8+9+a~mC8cfTwQMk5%
d4mcav8*z?*9#8)rj|fMQ}K+v?B8TSJ{1;xmv#wUeW96<$H|M-$KHAWL1$1jba<h0)G?7W|KjE!j*BocT}GiGe#y#;BakL{i3t2hN~1ILSn*ztO@;7*deo0W
C9PICZ+f92viQuZ@}Z{8=J7mS<_6Ii8Z=wx+FsT+T{$G-X5k(2?2Ws?3*$ZJcDk0ECi>XOAaF(mldy0y;iHlj67eoUDub0w;5G|X4?3Odkz+r*ZXa>LlAC|>
#Fqn{V}ScW%fxBLeIOuzzwn;&Reim8Bkn+MMU*3l?XEHcClyNyEO!fD*QzNP_sy&-1|&!aClNKDiNnFdLh4#|Dr=;=c!&~jq*Q{?P(Qy|u(Q99pP_V2j6Uv&
XuZ<37T;~Cz~0BhW+<`(lwh*6@+(3;s`nZpg!2C+Wsi-z4+#Tf)`#i<Wv+TLLonPVa30iWH;F6ve@Gk2aZfVt__Bhy21V*`t)?FjFx$+bv)r2R%wi9<omW)5
7Ye3U={R~e>^s9|&><U~=@?_vI1_A?J9ijA6WDP}rHyi_AAyYwhCc2bBP5?BdsXSSuU`~H8#|6-J|{@sZnXOYw4ba}sjrZg=B9<ICeq76bE1C`YTP{>O<WVg
Bgu5|pnwJkK$h%OOrZQ+%3?xrYHiWT+_CI<ikfP0zZd>v$qm2Py!nYFnv(AOCg0)(9?mHyz#$AVnTFBLbm{LTchLC{lqT(QjWO>s8*5V`zFPx@xLN~}Zijc?
Z=muQnlP_*^p3#g^z2jp&@7`kg3Bx|-;@qqYP{-YfU8{mUZCy=jBH|k;W<Mf>{`EpMKeawtR}L-T?yl^adf8cEbfyBfTjdnP)h}|xdgd3%2P>=Pj{A9k=D_*
oFw^By%;cO1So4#KHJtJ9`ujGOCXmhMDFagVun=^DYDz#vgXRhh*a#4HD^G0)0s-`dNZ!{X=Ab{8Wcc#2KY8<+LbXay7RVY<4h8sWgKKic_|D=h1t4DHy6tV
r~eVeMQu|G^iC4jg}ei+NW`%$nn}MhF$0lnYXn8FOgU;|E{#0X0GQ?~U3!}#^qTi!Sq_F?HV9wJY%NV>3|$^b5tDQL?j}#Y;?yaIG;OX8NI8|s*Xx?N>S2i4
X7JZg&$#I%LpwzaOOOn4DD02caVAeu44r){YHA{`AFMbtGA#17=OuVKL#Dqi`3tVMHCa%3=+q(tpdXz5G3#YB39umQd^>-b3r4H|LpTdWetM&(oKpEq6`tb%
-UQi&g{uO!b=#FxA+?#o!LU~7B305?m*g6pAO=-YsSzNQ_#+b_1_VhdKqOkYfrh|n9R=jn+HP}?`9!w{?I`*!yaiSIrM(@-3`gHX=pJt$YFuyYu^2W>iyjJX
*jm%p;mW(jgYC5YlPKk)yh%rb(>I0H&`mKAExc*$&Re6s+=?=?5bH5#&2oNU*ROBU@F$^TyIyXDnmpHd>W`I<c#ZseV>pIDE*cOPdasRZ2YFp#Hg-PQQZLB*
{jB1vR$%eu(_x<;!!FmRIkBwD>5~Y2rj4YAjgA|iS9P;^M8qI7#S#<FZvBxtKnwgx1O|#2zfDhvxP22`Tm4KQmvcI^@cz9nc3laH6;mZdMbUNeqQky;j%IJ)
sM^!W+eza9s*PbFcpCfzCMPiDYPfPB2r#atlP0(QSE+N3+*AEl+FldmdwL=|r_-xrV|}I%;fSKKOeji2D0u9sJGG993|6B%p!;ebXxkBzAI>?={*7O+blp{6
;wzoHM0qM{U&PCotP>#jT&2_dQALC?T+fD+HJbjQwq6BICqlGW`{{teHp#mTV#Hv395D%@U(eZM1Col1ZblHlL^#%^Y|vgO6p09L6)A~}UrYzarF|Zw8;byu
fx<WldvcD%`wu^ezY>L?@<r86x}2{%-G#&ykLNPw-~5VS68Uh<>2GLN^;?_P8E8rmZme5u!HkLbU?P|!Vzinuj1v4V&Bm){o(}gbCZvo19HyJO+9xSNG#7r3
#J~<zT7t@Kfqo_co=$JK?6g>f&r@!4wXmbe8`9>NPH*If(!wu8va_`zs!H`qMIF!}ElT<-JF6z;&QH|Tv}SVBGYYnu$+<Qr&eGa3H{}iY%f<Mt8iuyiW*#i<
WiVLqWlT&K!K*`u9wacokV#hRfMQm({wckBlt~MGHNK$ox#SQYz+3y~<4O#c=}-z)v0xD7`BP@40GzN*NI$n!;a`Dfd5REanfB|ztLqy-1W~r1$!VlM#;v<_
6B^J+>UCesoeqyvt%E+duXQMa{%?57NVJr;G0%i?T!d2=sY;va_#Wx{PCxw;5OtNj<I1Ri)l|va&vCBZH?T2q4+Z2{_c}ucjb+PVDC@(JGJAvYWq`G7cH_f-
3C#2Hd$Cu_N{n7jfE{#wG>)h4{&4JBPhAdGMD|xG_xKow?2~KZrd$K$@uWM-&nl?-=s3&KY28@|86a#3Fa<xG_Nvgxt{i3>A1$%(xn|0Obti)D4vhG&X(6O|
qDF_3uhqo$Ip@E_KHrWs9P}#8Umu))YGO>*Gi}(?rQl|>d_y>|Io((Z$n0>a0LKWD&3Vg#UCNBl*%M~tHm@0s8zwKyiz()u>p79lU9Q46UrL@!QXOPK%N`eY
jsdBXjCtoSK|^nbz7@3D04oIF;kzc6C^HB(_llgMw&2ruh}17)n6*Be6g_`vPIG5`(>;3vGv>c_`a>OxhskzQ!I$K+!SrVt1S<W;<8QI-8crN`c~{T0T-;1E
cw^*K`W(8cBJVX}9!ghNjGp2rXh;3>^?;pKWC+vfpb4g6F@fWpupi6ss}m&2W+Fm(S=WYu$2dqqXOAx`<+M&AkN#nq5>}`5GGjl*i5K7}7T&7Wp-Y@cR(#K?
R;I!5j#JDxrWEp_>hPU68Q`q26)M(Jb;hIel6PBaDyS{nB)-rC52^c+{ph|AJNEGA(U<@pwf|3)nnDBDr~Gu?Clv+sP&m7&`JOOJ&O_U5h`JA}^F0l}ckt4m
1qkRNnk0=-IPfyLEB~#O;Kiz*vXRX6XP?{?1J+x4&Cb{4TqbjkkpV#RgAN*w7>C^-rl;`d_W0L0T-mtHM0ks)y_$i#)6p!;|9{VZ=uq}yInpIT+xbm)nCCZq
$?AyV;|OBO%2=i)5D&5$jZL-x=cz)Ac|_pj>n6U4W`rg0b#fAZ>>$A={B$40;}+Lr5r3}`cf1FNJk0hW$TRuwL9f-LDKGzfZP8vE$~lda!~>_NA!YQ1Ym_3S
sW7gq26W4jkOw5j*r|=TP3jjzNOeC~xcvjY6NR?zon1<u_b@lQ>}BXd<ToJihh$VTZ=>r5$W;?@|F~M*U!Mpp<}_Z|y?R3Naf}q2NE%ysZf?C$!pGNNX%6Vo
H0Euhm{HNocb$EkRRpAbJ)gG>93y3LejE$}G>k?Vy}RGMlB4zEZ{e}p=yTw$&zPOVrb5k`G=m*Ng~pB^ONz%aexic)gjykt*WQ7~2R?>i86AH;olTi?ak^E%
<oxNMgV4DCuhjqAr761>H-Qm^{xYIOXL`wfF^+f0@c7ggk4#&>lVitZYWl<a0fAjj-iGAlYgx?o5NJ7${n}c@tY$pGZ&yiTkxv8f%hMY%ny=)gRMHqmBx+bb
xw5Nr6atchGrD_fVj@c}LwZ=?KL}gWLyD&6H~{Y-aAl5d+()sTB?ZJ3g;A)u4BBlU)?3Za`Ls%v91QadxTP~$Ua3Yt-5I<yLoI3SFO?XKVZ>f+$vtm)1)DS7
|04ciufC3#b58+~e!jkmzRC}PG)3>CcA8x1fDytZSH2&GJkZi#%x!L+yyTn0DDV2pB*FD?GxOS&WF`=FHXhiL9jR?wS@#Ti8Y$~G+68sciqE}imX?`-`@vvP
rg(yZtZqpj7f$5;uaDD5r|8X?bL`C?s$ymcf<GolThM4Dk%*HdKbuOo@ghLTc1J=;`9&#E_ltPgO?1fBNe_yDdlNUH{GD~kJO^=1hQEim$nI?@5stlul^I9{
KtR#$KojhzAvskFr%^f#4b{O}&VlY$`j`)g5ZZH?zYNMck1l+{^YFS!%zd6Grj8ufq3p7`fsWLb`b~ndD(=e4V21cw2xJf$XCTS7X%-t*hlvzYW1_PG{B!WR
KO~f$>|d$@e6<Wcfb-7HLd=*P3!jW{E`;sEr0R5CeCua`s0v;c1wXwS*`<I%hv-P<Fc~T;bY<NtxNjdr#1^`(gT=jL^x&X}`eg=jC|b`mitG^0ltHH|n9GY8
hOb;yXynizKNI_15);bF7|o3K<{D3<%zgMqmkrztIgFMGAdl2k{j0H|VA}0Nq_7c8`nEwGpPsDR4K={7UvK^7?cp4H6uoB^d*jrF!i|uhvtZz!cfE)SeX_yI
M0Bdtfwed=DiF)knW5RV><`2={ow&6tKL6{Z0+Wjm@n$=eu3b*H~v+v$?Eib2}WaKV!I-?vzMK5nVQ~#?^3WhU|s<~b%8E{@81#mH3S{MjZ$oN4C8o;g%`HK
SU|()0uJlp6X1`PJ;j|%R|c6jDnBvmWTT(=m%Xs)Q3>G{5Z`i)Z37U59eQJe)R3r8gniyL9+@!V<RpZae>@F$De~;4Nqb0w#2FGLsV$^2oF=-XU>ZatP|ZwI
0w4U_22C^~0~!<T<F5hAgYV}srks17+#x7s^E}5%u5EIr*lELuil{r|V@)+SN5-%)C>1t$okmMS8Ee)V@%*2&=}yy*CBMXEneF%<O^qLM<CD{Jd(eU>E;_}#
V*OEArAX+t0aMK|YS^C6(agGH8zEd>PrApf#Zd))^u@yluWbuXsx45pC9;x9Ep&*zG;CKfDY^nxPZ(BO6bz+$AYn*s;8<>}q=He#=ZNup=p|A@Vg6NPPA5E3
NtBTtxG)98z@q>$$6L3l@?X{^uD7HB1|ciV)!=#!ok(O?oTp|ctiHQIj1=g$0~hUWg{;R}<1)!VI_pV92msS=HN8bdL(RG+Dv#^datmLVFmxvNpq60%g!5S!
)x=hr3`2_Z4|>3hE9zW)2~8ffYc^F`G;k4m7sb^yP1mZ@8C0o|QG4tW<|8ytVwDz^&sZhiIA3Z&e0kR>m10F`kM<ws(VEJ=Dxiep6Sf<A^AcdjTCRK_<(mW8
@wTwL{pl7Ljdxjhx(0z{iB>xrUVZffq1oS(KY?carH8U*2x&PZ6UZBqi<&Bejox@_lg>llaYD9N(Va)^)4jiarEhRfJ~MGTPI!V(zc;vL-Y%ato$$C|fXLBO
pOHw5x=DbvfC(oD9KW>&p74@iLys+CWD|bw>bJS%q@FDyHUgd(s-p?8xWuy)QkDP@3C4Vz!ve%zd~TeAtXF%4e87wGeEvIM%>mV1lup|-S;wB)cNVkX6638r
;6I5!UL8LXY%2tQ>UzcbV1x!8YF)nW?D{AUNB!7a#Z^5UV)Nc-4(@qBj!PRkkJEdWeY1V#Tw~%yxBi-zz%MIr@E>Hf>ZK?MW_;~D_rg~HcWt|xuK*KZ3)^F9
XAT>#BUHLs$cH`VIhr|eLI7(`AB+Tofxv>Sa+^Uh3@5TIXC2SFs_FejdU2**%m7li^9XXiu7!^^8e-9clo7Xq8Dk1ULs2fFc=d~uzayaT6HGjMFWN)@)R03z
X$@9_6^~U~=CYkOD1SQ;m9l-<hB@2&wf5pzQjWQy@ay}wwKFrq#y>D9p<n+0hUdrQ9yOnjjdaR`+4u^;@Z60$Q%U9$cCiv$%arnGt4QmT?}-JEhT!%6+ZKjC
zfLs)u!rtFArOkMd^Aj1iRm1lwTh|HB<psO%M5Qt5}{J!MT%c^tHqhSA$<vtC=1H1Zio12<$~mTTsxJ?Akw2{AFS!|4P@+Q^mvH)K}a&TrW<i7AX^Uws%RSU
<NtTI-SOUfXocT-Oyvec988!br#(?kp&MM@*YrAt6i+0~lzWsDvcr1*xD$fF%c2%9tv`V6YehDpPhk?2V!1Opji+KED`~1z3KEp!>acye#T5h-8`Mm^Yk^ZF
x)3QQLwGn~`K$wlmFtuEc4{mJRC^H6pe_<?lFkPRXL%&8^~t_q(Paevm`E-qy%E%i;EaQu3bXNzE$WTd35thc-S_JQ{I0@Cl$^Uah;zY7dbSi#s#uzNB{>uE
QQ0^s(e`;!=ib@1H?f4~q<G$pYt@T`_Ra*(221a52n><|G`4RlEmmS_6^lg_B27v|!7)_x<_F5gcsCo*;VbNKhe#I1zgZR(f6pdGQ5piQUCxAnGc{#R8<$n)
ypFynB+voA57^Z><k;~w`mX$KmMU0#ii1h)_I>yL^_tkXy1=h0@l3wUcLG<z93kUPIDVgkal%BJbnY#d)Lv%UT0a`&Zp$!<75#Bj-P~iW<SVvtldbegJ4*(V
PZ^aZA2DPnSg-QM))@<jDvB337;5zDWM78%*fF7lrj`8hJp$R|&#xG`+sKZm$MYSU$J34iMd%O1d0OoRywT>UoM_fKsb?r%(p>GkyvfOeGV!ms*-^8$iB6)E
%@xbFx-gqSL~6Gzzp7e_{|X+#@%{pJBGT*CX~X6t)o1FWaqu_DB$ZVumefY=3hQVuIOTz})aK`VUY5kuofeeee8N3`af|PkUGd?qF~@jMA4RH@n>aTT8`&2*
JgTrs^+d%D<f_Gr19;EZ*{wPQD7he;u<$dzn7+RE=2Dh=qT3y+a7ONpRhAx{kWf|DjNS%$%L7wY0}6DJ8<FP@c+&*yt5@ziQqlH3Venqc^~IbmP=0Q@SptiV
{MeO0eEZe&@6Sx5XZ%OYAq;oI&Q_%@{95jrJW||<jfrNM1#c<H-C}1SpK4%!nzBt}71qWA-QVa*9WezxD*9)@uso)6fATN%eAIQzk|C@cnHuZU8hq8)Aq4~J
zLAUfR5y071mOz;(Xobj(;XDS1M0I9+&XEVs?1bdUtGkY#mWNuV{y{jh3cANiObpMi<oEeFqwLghmoFd5n!#F-C>b8%OOQPP}G=ca||HuAA^A7UlPjQsw*1>
#=e+xeO^fjiBZRB$}kSI@h|_Zy41|kBA<kDj@RLzQ}u?8#Ta~|))-Bk5e7|1jc#B|$_!RuLJ0b>@tuxTHn#Y{IAAuOyNQF^soYA+89fucJjcNqbh~9e57n_o
xaR09dG%x~py>&UY)5GdRn{nL)nQ;TaDs*5a)o3B0+l{c0na$f#6wPr_)sTqHq2<w>;9LCx`6TKFw}xUpfrYN%P6l3>g8&2+wg3b`W4t{u0#JqYt_?jBZ3H}
UKD$$ky+hM;|EN{@lSLQQ(SaE6vuB}o3+NniLsseu}272;h5TK?cW(IjZ7~x&*?KDTGEyJ9QE2nmSy;A{J5D2S;SvqK#9QC_sV&+)Ool)H@e%Qm8gt{CnHJ(
Y5N}l&0SH2I!k<!0^HD!`l&BBf-vPNn2l3ZB|~4Y4}ht>b@DB0Cx{wddj1maRc=KwMW#`71_C41F&p88=Fjr>ze_GUqRue33iY0O3a5I7>Gl?DoFH%SvhhCq
&--o~ozC>p`F{*8VHR2*zUR1~ZilGDJyK3ZT~6BHpsa{H==X=wt1^f#fJ+kkT=s^VWan>^aL+u_EhiFe^Y9DtH!v1%`S%rS#w{bFRw>tGQpz*V#LLFQ%9T*{
tCWD=ECraZzj09(C0K(X#EpzJl@2X?4)kx&RSkj<Ie1GNK<UJr<8=Dy*QHD4wTk(ebeAe|WLt0b#RmHuSdij`0~GGhXv6!b6m|T3Ne#T-Ld4qBsR>|m_e-F=
Ts-g*{g6uQvR-*5fCxtl?BROV!OQ-{K^f<C<Me4gNil?q3OM^blvr<o7$T9hq~A`nw5Eh!wqh>f#LP^a#WD`6DgjYt^or}d<xZ4)u`h@o+%*bF(5_{Nfnc1E
TLspSnkgK3Y=w6al7)LX+?01?r>WWSWmsF5DMv#z7`_o=KkS*1s}lK!#Xa!l6`ikc@z{$N-?l&MH>{@R_2x0MY|R$joSFSKfFDQQ;I=91Hn$qhi>lot=?B)O
<%VkqX&Ya;cqJR4<!u_2p8@5q`3Z1<0a}p+)7$}sxDJ)HzsXqGqCes5u4D|MRE5zAa!|z4-;TzIeZ^B{f6tL9<`%J04rx$wSzS@>z6-0~@(Ps|4L`auiE(vF
Hl17RCm3b9k84In($b=(hBz78gxbHsvy6R;?JaalL#b4G$+lpv!`SA_dPKk3hLm{A-`0Me%iB^a{+Higmq|K_HFqDG338yFjZpoDc6G6A>0_@MT=!d+W7xmv
Z^flCJH~q9SCq7}W-a<47@yA>u=lS>zRxGt28#-!wK#e#rKCi?a)%d)<oOFlyP<-UcaMb&$Oe@NF_3~99{tMYDNLhd)jjEU>m?427R5}~+3HR`Ik@oH%K^-_
4n+9E6S!2j(;8yWqu6^>k{pqsF)bm#n5uFEgYihq>w~hPPwSc;J_F$1?(9h|6@zZv`Gd3m-+QJ(m`BsigC<}uAzyxU3eA}poG*OELHoU|KAf5+N>t2c)G&Go
LL>WB$LwD`Tgv;mhmraf`VHv^!9xB4E^cxK&3AWB<Hzm7g}Z+GxL0=WZ5!vRvwY04bc^JmL<tReo^Gc~>5dPHM1qYG9l7BFBzj#OLtW({UEMU}K7y4OC;el-
+InI&J-OiO5)bK^;`xov`Wgpw-2rec6LXwe&Y$nqPDm-wtbq$vMDo_tg7nEy@$XH=aaR$^0ZJv=Uv=IyYIO>gsRk+)aVw*C+@!(|y9Vebo(W>n5#6>_BftOv
GiR^>zrdhN00En}0mbP9IOQG^vBYQl0ssI200dcD"""))
assert integers(AUX)

DSUM=np.zeros(N//2,dtype=object)

def stripped_penalty(rows):
    """Restore the stripped graphs with a field. Retain the exact first derivative."""
    global DSUM
    # Odd functions are determined by the half of assignments with bit 0 positive.
    half = np.arange(N // 2, dtype=np.int64)
    spins = 1 - 2 * (((half << 1)[:, None] >> np.arange(n)) & 1)
    total = np.zeros(len(half), dtype=object)
    by_key = defaultdict(list)
    for e, h, k, a, j, w in rows:
        assert e in (2, 3, 4) and 0 <= a < N and w > 0
        assert (a.bit_count() + k.bit_count()) % 2 == 1
        by_key[e, h, k].append((a, j, w))
    for e in (2, 3, 4):
        pairs, other = [], []
        for i, p in enumerate(B):
            side, q = reflection(e, p)
            if side > 0 and q in B:
                pairs.append((i, B.index(q)))
            if q not in B:
                assert side > 0
                other.append(i)
        arms = [i for i in other if i < 7]
        cs = [(i, j - 7) for i, j in pairs if i < 7 <= j]
        ss = [(i - 7, j - 7) for i, j in pairs if i >= 7]
        active = []
        all_edges = {(i, j) for i in range(7) for j in range(i + 1, len(B))
                     if adjacent(B[i], B[j])}
        assert len(all_edges) == 36
        for i, j in all_edges:
            x, y = [reflection(e, B[t])[1] for t in (i, j)]
            if x in B and y in B:
                assert tuple(sorted((B.index(x), B.index(y)))) in all_edges
            else:
                active.append((i, j))
        m = len(active)
        assert m == {2: 21, 3: 30, 4: 24}[e]
        if e == 2:
            assert not arms and len(cs) == 5 and not ss
            mates = dict(cs)
            assert all(i in mates and j >= 7 for i, j in active)
        else:
            assert len(cs) == 1 and cs[0][0] == 0
            assert all((i == 0 and j in arms) or (i in arms and j >= 7)
                       for i, j in active)
            assert all((0, i) in active for i in arms)
        for (typ, h, k), group in by_key.items():
            if typ != e:
                continue
            assert 0 <= h < 1 << len(cs) and 0 <= k < 1 << len(arms)
            negative = sum(1 << b for l, (_, b) in enumerate(cs) if h >> l & 1)
            assert sum(w for a, j, w in group) * (1 << len(ss)) < 1 << 62
            poly = np.zeros(len(half), dtype=np.int64)
            for a, j, w in group:
                assert 0 <= j < 1 << len(ss)
                assert all(not (a >> b & 1) for _, b in ss)
                w *= (-1) ** ((a & negative).bit_count())
                # Walsh coefficients of the observable times shell sign tests.
                for g in range(1 << len(ss)):
                    mask = a
                    for l, (u, b) in enumerate(ss):
                        if g >> l & 1:
                            mask ^= (1 << u) | (1 << b)
                    poly[mask >> 1] += w * (-1) ** ((g & j).bit_count())
            transform(poly)
            sc=sum(spins[:,b]*(-1)**(h>>i&1) for i,(_,b) in enumerate(cs))
            if e == 2:
                p = sum(spins[:, mates[i]] * spins[:, j - 7]
                        * (-1) ** (negative >> mates[i] & 1) for i, j in active)
                scale = (P + U)**(30 - m) << (m - len(arms))
                factors = np.array([scale*P**s * U**(m-s) for s in range(m + 1)],
                                   dtype=object)[(p + m) // 2]
                ds=factors*sc
            else:
                # The arm products only depend on the sum of neighbouring spins
                # at each arm and the prescribed centre. Tabulate those counts.
                scale = (P + U)**(30 - m) << (m - len(arms))
                factors=np.array([scale,scale],dtype=object)
                ds=np.array([-scale,scale],dtype=object)
                index=(sc.astype(np.int64)+1)//2
                for l, i in enumerate(arms):
                    nb = [j - 7 for t, j in active if t == i]
                    d = len(nb) + 1
                    index = (d+1)*index + (spins[:, nb].sum(axis=1) + sc + d)//2
                    f = np.array([P**s * U**(d-s) for s in range(d + 1)],dtype=object)
                    g = (-1)**(k>>l&1) * f[::-1]
                    ds=(ds[:,None]*(f+g)+factors[:,None]*(f-g)).ravel()
                    factors=(factors[:,None]*(f+g)).ravel()
                factors,ds=factors[index],ds[index]
            total += poly * factors
            DSUM += poly * ds
    transform(total)
    denominator = len(half) * (P + U)**30
    odd = T[np.bitwise_count(T) % 2 == 1]
    assert np.array_equal(odd >> 1, half)
    result = Counter()
    for b, value in zip(ORBIT[odd].tolist(), total.tolist()):
        result[b] += value
    for b, value in result.items():
        out[b] += -((-value * Q0) // denominator)
    report("Stripped reflections", Counter(row[0] for row in rows), "groups", len(by_key))

stripped_penalty(stripped_rows)

negative_rows = AUX[0]
assert integers(negative_rows)

def negative_penalty(rows):
    # Conditional mean bounds on the disagreement sector. See NegativeSector.md.
    scale = 1000**6
    penalty = Counter()
    for m in (0, 1):
        reps, mates, _ = geom[m]
        k = len(reps)
        degrees = []
        for j in reps:
            d = sum(sign(z, m) > 0 and length(z) >= 2 and adjacent(z, S[j])
                    for z in product(range(-3, 4), repeat=3))
            degrees.append(d)
        assert degrees == ([4, 4, 4, 4, 5] if m == 0 else [5, 3, 3, 4, 3, 3, 5])
        gamma = [{3: 1155, 4: 1062, 5: 1025}[d] for d in degrees]
        for c, d in zip(gamma, degrees):
            assert c * (P**(2*d) - U**(2*d)) <= 1000 * (P**(2*d) + U**(2*d))
        umasks = [sum(1<<j for i, j in enumerate(reps) if f>>i&1)
                  for f in range(1<<k)]
        dmasks = [umasks[f] | sum(1<<j for i, j in enumerate(mates) if f>>i&1)
                  for f in range(1<<k)]
        for typ, h, mask, v, w in rows:
            assert typ in (0,1)
            if typ != m:
                continue
            assert 0 <= h < 1<<k and v&h == v and w > 0
            assert 0 < mask < N and mask.bit_count()%2 == 1
            assert all(not (mask>>i&1) for i in mates)
            assert not (mask & umasks[h])
            for b in range(1<<k):
                if b&h != b or b.bit_count()%2:
                    continue
                z = w*(-1)**((v&b).bit_count()) * 1000**(6-b.bit_count())
                z *= math.prod(c for i, c in enumerate(gamma) if b>>i&1)
                for f, dm in enumerate(dmasks):
                    j = int(ORBIT[mask ^ umasks[b] ^ dm])
                    penalty[j] += z * (-1)**((f&h).bit_count())
    for i, k in penalty.items():
        out[i] += -((-k*Q0)//scale)
    report("Disagreement rows", Counter(r[0] for r in rows))

negative_penalty(negative_rows)


switch_rows = AUX[1]
assert integers(switch_rows)

def switch_penalty(rows):
    # Recoloring several reflected pairs with pinned disagreement spins.
    scale = 1000**7
    penalty = Counter()
    for m in (0, 1):
        reps, mates, _ = geom[m]
        k = len(reps)
        degrees = []
        for j in reps:
            d = sum(sign(z, m) > 0 and length(z) >= 2 and adjacent(z, S[j])
                    for z in product(range(-3, 4), repeat=3))
            degrees.append(d)
        assert degrees == ([4, 4, 4, 4, 5] if m == 0 else [5, 3, 3, 4, 3, 3, 5])
        gamma = [{3: 1155, 4: 1062, 5: 1025}[d] for d in degrees]
        lam = [{3: 550, 4: 336, 5: 221}[d] for d in degrees]
        fixed = [sum(sign(z, m) == 0 and length(z) >= 2 and adjacent(z, S[j])
                     for z in product(range(-3,4), repeat=3)) for j in reps]
        for c, a, d, b in zip(gamma, lam, degrees, fixed, strict=True):
            assert c * (P**(2*d) - U**(2*d)) <= 1000 * (P**(2*d) + U**(2*d))
            assert a * (P**(2*d) + U**(2*d)) * (2*P*U)**b <= 2000 * (P*U)**d * (P**2+U**2)**b
        umasks = [sum(1<<j for i, j in enumerate(reps) if f>>i&1)
                  for f in range(1<<k)]
        dmasks = [umasks[f] | sum(1<<j for i, j in enumerate(mates) if f>>i&1)
                  for f in range(1<<k)]
        for typ, h, mask, v, L, w in rows:
            assert typ in (0,1)
            if typ != m:
                continue
            assert 0 <= h < 1<<k and v&h == v and w > 0
            assert 0 < L < 1<<k and not (h&L)
            assert 0 < mask < N and mask.bit_count()%2 == 1
            assert all(not (mask>>i&1) for i in mates)
            assert not (mask & umasks[h|L])
            cc = [math.prod(1000 - a*(-1)**(f>>i&1)
                            for i,a in enumerate(lam) if L>>i&1)
                  for f in range(1<<k)]
            for b in range(1<<k):
                if b&h != b or b.bit_count()%2:
                    continue
                z = w*(-1)**((v&b).bit_count()) * 1000**(7-b.bit_count()-L.bit_count())
                z *= math.prod(c for i, c in enumerate(gamma) if b>>i&1)
                for f, dm in enumerate(dmasks):
                    j = int(ORBIT[mask ^ umasks[b] ^ dm])
                    penalty[j] += z * (-1)**((f&h).bit_count()) * cc[f]
    for i, k in penalty.items():
        out[i] += -((-k*Q0)//scale)
    report("Recolored rows", Counter(r[0] for r in rows), "sizes", Counter(r[-2].bit_count() for r in rows))

switch_penalty(switch_rows)



def shell_penalty(rows):
    # Rows (i,m,c,w) use enumerated hostile and compensating masks.
    family = [((2, 45),), ((2, 105),), ((12, 787),), ((12, 977),), ((12, 4033),), ((72, 19235),), ((72, 9011),), ((72, 11043),), ((72, 11173),), ((72, 9141),), ((72, 19365),), ((1152, 29478),), ((1152, 29484),), ((1152, 29496),), ((1152, 54066),), ((1152, 54060),), ((208, 13101),), ((1216, 29478),), ((1216, 29484),), ((1216, 54066),), ((1216, 54060),), ((208, 14123),), ((208, 54061),), ((208, 16163),), ((3264, 54066),), ((3264, 54060),), ((9224, 152497),), ((208, 55083),), ((208, 57123),), ((9224, 154533),), ((9224, 187175),), ((11266, 201713),), ((11266, 185133),), ((9224, 236391),), ((11266, 185329),), ((11266, 185209),), ((2, 45), (1024, 20752)), ((2, 45), (1024, 20752), (32768, 133760)), ((2, 45), (1024, 20752), (32768, 141824)), ((2, 45), (1024, 20752), (32768, 197248)), ((2, 45), (1024, 20752), (32768, 205312)), ((2, 45), (1024, 69904)), ((2, 45), (1024, 69904), (32768, 133760)), ((2, 45), (3072, 54032)), ((2, 45), (3072, 70416)), ((2, 45), (16384, 140544)), ((2, 45), (16384, 196928)), ((2, 45), (16384, 205056)), ((2, 45), (18432, 169808)), ((2, 45), (18432, 177936)), ((2, 45), (18432, 201552)), ((2, 45), (18432, 209680)), ((2, 45), (49152, 135104)), ((2, 45), (49152, 143104)), ((2, 45), (49152, 197568)), ((2, 45), (49152, 205568)), ((2, 45), (65536, 138240)), ((2, 45), (65536, 153600)), ((2, 45), (65536, 184320)), ((2, 105), (1024, 20752)), ((2, 105), (1024, 20752), (32768, 141824)), ((2, 105), (1024, 20752), (32768, 197248)), ((2, 105), (1024, 69892)), ((2, 105), (3072, 54032)), ((2, 105), (3072, 70416)), ((2, 105), (18432, 177936)), ((2, 105), (18432, 209680)), ((2, 105), (33792, 154500)), ((2, 105), (33792, 154512)), ((2, 105), (33792, 162576)), ((2, 105), (33792, 201604)), ((2, 105), (33792, 201616)), ((2, 105), (33792, 209680)), ((2, 105), (65536, 153600)), ((2, 105), (65536, 168960)), ((12, 787), (73728, 138464)), ((12, 787), (73728, 153760)), ((12, 787), (73728, 184352))]
    family.append(((0,1<<17),))
    num, den = (P-U)**2, (P+U)**2
    parity = np.array([j.bit_count() & 1 for j in range(N)])
    groups = {}
    for i, m, c, w in rows:
        check(0 <= i < len(family) and w > 0)
        groups.setdefault(i, {}).setdefault(c, []).append((m,w))
    total = np.zeros(N, dtype=object)
    for i, tests in groups.items():
        h, used, fixed, anchors = 0, 0, [0], []
        for v,p in family[i]:
            check(v >= 0 and p > 0 and not v & p and not used & (v|p) and v.bit_count()<=p.bit_count())
            h |= v
            used |= v|p
            a = p & (-p)
            anchors.append(a.bit_length()-1)
            for j in bits((v|p)^a):
                fixed += [x ^ (1<<j) ^ a for x in fixed]
        fixed = np.array(fixed)
        free = images(list(bits((N-1)^used)) + anchors[1:])
        free |= (1-parity[free]) << anchors[0]
        d = np.zeros(len(free),dtype=int)
        pairs, triples = 0, []
        for v in product(range(-3,4),repeat=3):
            if length(v) != 3:
                continue
            e = sum(1<<j for j,s in enumerate(S) if adjacent(s,v))
            if e & h:
                check((e & h).bit_count() == 1)
                check(all(not e & z or e & p for z,p in family[i]))
                continue
            def representative(j):
                if not (1<<j) & used:
                    return 1<<j
                return next(p & (-p) for z,p in family[i] if p & (1<<j))
            site = [representative(j) for j in bits(e)]
            def edge(j,k):
                return parity[(free & ~(1<<anchors[0])) & (site[j] ^ site[k])]
            if len(site) == 2:
                d += edge(0,1)
                pairs += 1
            if len(site) == 3:
                triples.append([edge(1,2),edge(0,2),edge(0,1)])
        n = len(triples)
        check(n+pairs <= 32)
        a = np.array([(den+3*num)**j * (den-num)**(n-j) for j in range(n+1)],dtype=object)
        b = np.array([(den+num)**j * (den-num)**(pairs-j) for j in range(pairs+1)],dtype=object)
        vals = np.zeros(len(free),dtype=object)
        for c, weights in tests.items():
            check(0 <= c < 3**n)
            assert sum(abs(z) for _,z in weights)<1<<62
            w = np.zeros(len(free),dtype=np.int64)
            for m, z in weights:
                check(0 <= m < len(w))
                w[m] += z
            transform(w)
            k = np.zeros(len(free),dtype=int)
            for t in triples:
                k += t[(c+1)%3] * t[(c+2)%3]
                c //= 3
            vals += w * a[k]
        vals *= b[d]
        transform(vals)
        check(all(z % len(free) == 0 for z in vals))
        vals = (vals // len(free)) * den**(32-pairs-n)
        r = fixed[:,None] ^ free[None,:]
        total[r] += (1-2*parity[fixed & h])[:,None] * vals
    odd = T[parity != 0]
    acc = np.zeros(N,dtype=object)
    np.add.at(acc,ORBIT[odd],total[odd])
    for j in np.unique(ORBIT[odd]):
        out[int(j)] += -((-acc[j] * Q0) // den**32)

shell_rows = AUX[2]
assert integers(shell_rows)
without_shell = out.copy()
shell_penalty(shell_rows)
report("shell",len(shell_rows),flush=True)

def bridge_penalty(rows):
    # Fourier expansion for single-bridge rows on the unpinned shell.
    if not rows:
        return
    a,b = (P-U)**2, (P+U)**2
    C = (b+a)*(b+3*a)
    r = [0,C,2*b*(b+3*a),(3*b+a)*(b+a)]
    ratios = r + [-r[3],-r[2],-r[1]]
    factor = np.array([b*b*C*C + a*a*x*y for x in ratios for y in ratios],dtype=object)
    m = np.arange(N//2)
    spin = np.array([1-2*(v.bit_count()%2) for v in range(N//2)],dtype=np.int16)
    sites = [v for v in product(range(-3,4),repeat=3) if length(v)==3]
    adj = [[spin[m & (1<<j)] for j,p in enumerate(S) if adjacent(v,p)] for v in sites]
    pairs = sum((e[0] != e[1]).astype(int) for e in adj if len(e)==2)
    base2 = np.array([(b+a)**k*(b-a)**(24-k) for k in range(25)],dtype=object)
    base3 = np.array([(b+3*a)**k*(b-a)**(8-k) for k in range(9)],dtype=object)
    total = np.zeros(len(m),dtype=object)
    combined=base3[:,None]*factor
    for typ,mask,code,i,j,s,w in rows:
        check(typ==79 and 0<=mask<len(m) and 0<=code<3**8 and w>0)
        check(0<=i<j<len(sites) and s in (-1,1))
        check(any(length(z)==4 and adjacent(z,sites[i]) and adjacent(z,sites[j])
                  for z in product(range(-4,5),repeat=3)))
        values = []
        triples = np.zeros(len(m),dtype=int)
        for e in adj:
            if len(e)==1:
                z = e[0]
            elif len(e)==2:
                z = e[1]-e[0]
            else:
                z = sum(e)-2*e[code%3]
                code //= 3
                triples += abs(z)==3
            values.append(z)
        idx = 7*(values[i]%7)+(s*values[j])%7
        total += (w*combined)[triples,idx]*spin[m & mask]
    total *= base2[pairs]
    transform(total)
    check(all(v%len(m)==0 for v in total))
    indices = ORBIT[m | (((1+spin.astype(int))//2)<<17)]
    acc = np.zeros(N,dtype=object)
    np.add.at(acc,indices,total//len(m))
    den = b**34*C*C
    for j in np.unique(indices):
        out[int(j)] += -((-acc[j] * Q0) // den)

bridge_rows = AUX[3]
assert integers(bridge_rows)
without_bridge = out.copy()
bridge_penalty(bridge_rows)
report("bridge",len(bridge_rows),flush=True)

def two_penalty(rows):
    # Fourier expansion for two bridges meeting at a third-layer star on the unpinned shell.
    if not rows:
        return
    a,b = (P-U)**2, (P+U)**2
    C = (b+a)*(b+3*a)
    r = [0,C,2*b*(b+3*a),(3*b+a)*(b+a)]
    ratios = r + [-r[3],-r[2],-r[1]]
    factor = np.array([b**3*C*C + a*a*b*x*(y+z) + a**3*y*z
                       for x in ratios for y in ratios for z in ratios],dtype=object)
    m = np.arange(N//2)
    spin = np.array([1-2*(v.bit_count()%2) for v in range(N//2)],dtype=np.int16)
    sites = [v for v in product(range(-3,4),repeat=3) if length(v)==3]
    adj = [[spin[m & (1<<j)] for j,p in enumerate(S) if adjacent(v,p)] for v in sites]
    pairs = sum((e[0] != e[1]).astype(int) for e in adj if len(e)==2)
    base2 = np.array([(b+a)**k*(b-a)**(24-k) for k in range(25)],dtype=object)
    base3 = np.array([(b+3*a)**k*(b-a)**(8-k) for k in range(9)],dtype=object)
    total = np.zeros(len(m),dtype=object)
    combined=base3[:,None]*factor
    hubs = [set(z for z in product(range(-4,5),repeat=3)
                if length(z)==4 and adjacent(z,v)) for v in sites]
    for typ,mask,code,i,j,k,s,r,w in rows:
        check(typ==80 and 0<=mask<len(m) and 0<=code<3**8 and w>0)
        check(0<=i<len(sites) and 0<=j<k<len(sites) and i not in (j,k))
        check(s in (-1,1) and r in (-1,1))
        check(any(v!=z for v in hubs[i]&hubs[j] for z in hubs[i]&hubs[k]))
        values = []
        triples = np.zeros(len(m),dtype=int)
        for e in adj:
            if len(e)==1:
                z = e[0]
            elif len(e)==2:
                z = e[1]-e[0]
            else:
                z = sum(e)-2*e[code%3]
                code //= 3
                triples += abs(z)==3
            values.append(z)
        idx = 49*(values[i]%7)+7*((s*values[j])%7)+(r*values[k])%7
        total += (w*combined)[triples,idx]*spin[m & mask]
    total *= base2[pairs]
    transform(total)
    check(all(v%len(m)==0 for v in total))
    indices = ORBIT[m | (((1+spin.astype(int))//2)<<17)]
    acc = np.zeros(N,dtype=object)
    np.add.at(acc,indices,total//len(m))
    den = b**35*C*C
    for j in np.unique(indices):
        out[int(j)] += -((-acc[j] * Q0) // den)

two_rows = AUX[4]
assert integers(two_rows)
without_two = out.copy()
two_penalty(two_rows)
report("two",len(two_rows),flush=True)

def pinned_penalty(rows):
    # Fused compensation tests with two paths meeting at a common star.
    family = [((2, 45),), ((2, 105),), ((12, 787),), ((12, 977),), ((12, 4033),), ((72, 19235),), ((72, 9011),), ((72, 11043),), ((72, 11173),), ((72, 9141),), ((72, 19365),), ((1152, 29478),), ((1152, 29484),), ((1152, 29496),), ((1152, 54066),), ((1152, 54060),), ((208, 13101),), ((1216, 29478),), ((1216, 29484),), ((1216, 54066),), ((1216, 54060),), ((208, 14123),), ((208, 54061),), ((208, 16163),), ((3264, 54066),), ((3264, 54060),), ((9224, 152497),), ((208, 55083),), ((208, 57123),), ((9224, 154533),), ((9224, 187175),), ((11266, 201713),), ((11266, 185133),), ((9224, 236391),), ((11266, 185329),), ((11266, 185209),), ((2, 45), (1024, 20752)), ((2, 45), (1024, 20752), (32768, 133760)), ((2, 45), (1024, 20752), (32768, 141824)), ((2, 45), (1024, 20752), (32768, 197248)), ((2, 45), (1024, 20752), (32768, 205312)), ((2, 45), (1024, 69904)), ((2, 45), (1024, 69904), (32768, 133760)), ((2, 45), (3072, 54032)), ((2, 45), (3072, 70416)), ((2, 45), (16384, 140544)), ((2, 45), (16384, 196928)), ((2, 45), (16384, 205056)), ((2, 45), (18432, 169808)), ((2, 45), (18432, 177936)), ((2, 45), (18432, 201552)), ((2, 45), (18432, 209680)), ((2, 45), (49152, 135104)), ((2, 45), (49152, 143104)), ((2, 45), (49152, 197568)), ((2, 45), (49152, 205568)), ((2, 45), (65536, 138240)), ((2, 45), (65536, 153600)), ((2, 45), (65536, 184320)), ((2, 105), (1024, 20752)), ((2, 105), (1024, 20752), (32768, 141824)), ((2, 105), (1024, 20752), (32768, 197248)), ((2, 105), (1024, 69892)), ((2, 105), (3072, 54032)), ((2, 105), (3072, 70416)), ((2, 105), (18432, 177936)), ((2, 105), (18432, 209680)), ((2, 105), (33792, 154500)), ((2, 105), (33792, 154512)), ((2, 105), (33792, 162576)), ((2, 105), (33792, 201604)), ((2, 105), (33792, 201616)), ((2, 105), (33792, 209680)), ((2, 105), (65536, 153600)), ((2, 105), (65536, 168960)), ((12, 787), (73728, 138464)), ((12, 787), (73728, 153760)), ((12, 787), (73728, 184352))]

    num, den = (P-U)**2, (P+U)**2
    parity = np.array([j.bit_count() & 1 for j in range(N)])
    groups = {}
    sites = [v for v in product(range(-3,4),repeat=3) if length(v)==3]
    hubs = [set(z for z in product(range(-4,5),repeat=3)
                if length(z)==4 and adjacent(z,v)) for v in sites]
    C = (den+num)*(den+3*num)
    r = [0,C,2*den*(den+3*num),(3*den+num)*(den+num)]
    ratios = r + [-r[3],-r[2],-r[1]]
    factor = np.array([den**3*C*C + num*num*den*x*(y+z) + num**3*y*z
                       for x in ratios for y in ratios for z in ratios],dtype=object)
    for typ, i, m, c, j, l, k, s, t, w in rows:
        check(typ==81 and 0 <= i < len(family) and w > 0)
        check(0<=j<len(sites) and 0<=l<k<len(sites) and j not in (l,k))
        check(s in (-1,1) and t in (-1,1))
        check(any(v!=z for v in hubs[j]&hubs[l] for z in hubs[j]&hubs[k]))
        groups.setdefault(i, {}).setdefault((c,j,l,k,s,t), []).append((m,w))
    total = np.zeros(N, dtype=object)
    for i, tests in groups.items():
        h, used, fixed, anchors = 0, 0, [0], []
        for v,p in family[i]:
            check(v >= 0 and p > 0 and not v & p and not used & (v|p) and v.bit_count()<=p.bit_count())
            h |= v
            used |= v|p
            a = p & (-p)
            anchors.append(a.bit_length()-1)
            for j in bits((v|p)^a):
                fixed += [x ^ (1<<j) ^ a for x in fixed]
        fixed = np.array(fixed)
        free = images(list(bits((N-1)^used)) + anchors[1:])
        free |= (1-parity[free]) << anchors[0]
        d = np.zeros(len(free),dtype=int)
        pairs, triples = 0, []
        stars = {}
        for v0,v in enumerate(sites):
            e = sum(1<<j for j,s in enumerate(S) if adjacent(s,v))
            if e & h:
                check((e & h).bit_count() == 1)
                check(all(not e & z or e & p for z,p in family[i]))
                continue
            def representative(j):
                if not (1<<j) & used:
                    return 1<<j
                return next(p & (-p) for z,p in family[i] if p & (1<<j))
            site = [representative(j) for j in bits(e)]
            stars[v0]=[1-2*parity[(free & ~(1<<anchors[0])) & a] for a in site]
            def edge(j,k):
                return parity[(free & ~(1<<anchors[0])) & (site[j] ^ site[k])]
            if len(site) == 2:
                d += edge(0,1)
                pairs += 1
            if len(site) == 3:
                triples.append([edge(1,2),edge(0,2),edge(0,1)])
        n = len(triples)
        check(n+pairs <= 32)
        a = np.array([(den+3*num)**j * (den-num)**(n-j) for j in range(n+1)],dtype=object)
        b = np.array([(den+num)**j * (den-num)**(pairs-j) for j in range(pairs+1)],dtype=object)
        vals = np.zeros(len(free),dtype=object)
        for (c,j,l,k0,s,t), weights in tests.items():
            check(0 <= c < 3**n)
            assert sum(abs(z) for _,z in weights)<1<<62
            w = np.zeros(len(free),dtype=np.int64)
            for m, z in weights:
                check(0 <= m < len(w))
                w[m] += z
            transform(w)
            k = np.zeros(len(free),dtype=int)
            code = c
            for triple in triples:
                k += triple[(c+1)%3] * triple[(c+2)%3]
                c //= 3
            z = []
            for v0, spins in stars.items():
                if len(spins)==1:
                    z.append((v0,spins[0]))
                elif len(spins)==2:
                    z.append((v0,spins[1]-spins[0]))
                else:
                    z.append((v0,sum(spins)-2*spins[code%3]))
                    code //= 3
            z=dict(z)
            check(j in z and l in z and k0 in z)
            key = 49*(z[j]%7)+7*((s*z[l])%7)+(t*z[k0])%7
            vals += w * (a[:,None]*factor)[k,key]
        vals *= b[d]
        transform(vals)
        check(all(z % len(free) == 0 for z in vals))
        vals = (vals // len(free)) * den**(32-pairs-n)
        r = fixed[:,None] ^ free[None,:]
        total[r] += (1-2*parity[fixed & h])[:,None] * vals
    odd = np.arange(N)[parity != 0]
    acc = np.zeros(N,dtype=object)
    np.add.at(acc,ORBIT[odd],total[odd])
    for j in np.unique(ORBIT[odd]):
        out[int(j)] += -((-acc[j] * Q0) // (den**35*C*C))

pinned_rows = AUX[5]
assert integers(pinned_rows)
without_pinned = out.copy()
pinned_penalty(pinned_rows)
report("pinned",len(pinned_rows),flush=True)

def complete_penalty(rows):
    # Project one shell block. Copy a full two-leg and three-leg fourth-layer pair.
    n3=[p for p in product(range(-3,4),repeat=3) if length(p)==3]
    adj=[[i for i,p in enumerate(S) if adjacent(p,q)] for q in n3]
    assert all(length(p)==2 for p in S)
    anchor=0
    hostile=1
    positive=[0,2,3,5]
    free=[i for i in range(18) if i not in positive+[hostile]]
    def bit(k):
        return 1<<free.index(k) if k in free else 0
    m=np.arange(1<<len(free))
    def assign(k):
        return 1-2*((m&bit(k))!=0).astype(int)
    a,d=P-U,P+U
    hubs=[(1,0,3),(1,1,2)]
    arms=[{i for i,q in enumerate(n3) if adjacent(q,z)} for z in hubs]
    assert all(length(z)==4 for z in hubs)
    assert arms==[{29,19},{29,21,31}]
    signs={10:4,11:4,26:6,27:15,30:10,29:15,21:11,31:15}
    tables=[]
    edges=5
    for j,E in enumerate(adj):
        if hostile in E:
            assert set(E)&set(positive) and all(j not in q for q in arms)
            continue
        neg=signs[j]if j in signs else (min(E) if len(E)==2 else None)
        assert neg in E or len(E)==1
        edges+=len(E)
        tables.append((j,[np.prod(np.array([d+a*w*assign(i)*(-1 if i==neg else 1)for i in E],dtype=object),axis=0)for w in (-1,1)]))
    total=0
    for pair in product((-1,1),repeat=2):
        numerator=1
        for j,(minus,plus) in tables:
            for h,e in zip(pair,arms,strict=True):
                if j in e:
                    minus=minus*(d-a*h)
                    plus=plus*(d+a*h)
            assert np.all((minus+plus)%2==0)
            numerator=numerator*((minus+plus)//2)
        total+=numerator
    assert min(total)>0 and max(total)<4*(d+a)**edges+1
    transform(total)
    # Anchor fixed positive. Choose the unique odd lift on the 18 physical spins.
    lift=sum((m>>j&1)<<i for j,i in enumerate(free))
    lift|=(1-(np.bitwise_count(m).astype(int)&1))<<anchor
    pro=[0]
    for j in positive[1:]+[hostile]:
        pro+=[q^(1<<anchor)^(1<<j)for q in pro]
    assert edges==73
    wt=np.zeros(len(m),dtype=object)
    for k,j,w in rows:
        assert k==82 and 0<=j<len(m) and w>0
        wt[j]+=w
    transform(wt)
    transform(total)
    total*=wt
    transform(total)
    assert all(z%len(m)==0 for z in total)
    total//=len(m)
    y=np.zeros(N,dtype=object)
    for q in pro:
        ids=lift^q
        assert np.all(np.bitwise_count(ids)%2==1)
        np.add.at(y,ORBIT[ids],total*(-1 if q&(1<<hostile) else 1))
    den=4*len(m)*d**edges
    for j in np.flatnonzero(y):
        out[int(j)]+=-((-int(y[j])*Q0)//den)

complete_rows = AUX[6]
assert integers(complete_rows)
without_complete = out.copy()
complete_penalty(complete_rows)
report("complete",len(complete_rows),flush=True)

def many_penalty(rows):
    # Full signed two-hub tests, retaining every uncancelled edge.
    family = [((2, 45),), ((2, 105),), ((12, 787),), ((12, 977),), ((12, 4033),), ((72, 19235),), ((72, 9011),), ((72, 11043),), ((72, 11173),), ((72, 9141),), ((72, 19365),), ((1152, 29478),), ((1152, 29484),), ((1152, 29496),), ((1152, 54066),), ((1152, 54060),), ((208, 13101),), ((1216, 29478),), ((1216, 29484),), ((1216, 54066),), ((1216, 54060),), ((208, 14123),), ((208, 54061),), ((208, 16163),), ((3264, 54066),), ((3264, 54060),), ((9224, 152497),), ((208, 55083),), ((208, 57123),), ((9224, 154533),), ((9224, 187175),), ((11266, 201713),), ((11266, 185133),), ((9224, 236391),), ((11266, 185329),), ((11266, 185209),), ((2, 45), (1024, 20752)), ((2, 45), (1024, 20752), (32768, 133760)), ((2, 45), (1024, 20752), (32768, 141824)), ((2, 45), (1024, 20752), (32768, 197248)), ((2, 45), (1024, 20752), (32768, 205312)), ((2, 45), (1024, 69904)), ((2, 45), (1024, 69904), (32768, 133760)), ((2, 45), (3072, 54032)), ((2, 45), (3072, 70416)), ((2, 45), (16384, 140544)), ((2, 45), (16384, 196928)), ((2, 45), (16384, 205056)), ((2, 45), (18432, 169808)), ((2, 45), (18432, 177936)), ((2, 45), (18432, 201552)), ((2, 45), (18432, 209680)), ((2, 45), (49152, 135104)), ((2, 45), (49152, 143104)), ((2, 45), (49152, 197568)), ((2, 45), (49152, 205568)), ((2, 45), (65536, 138240)), ((2, 45), (65536, 153600)), ((2, 45), (65536, 184320)), ((2, 105), (1024, 20752)), ((2, 105), (1024, 20752), (32768, 141824)), ((2, 105), (1024, 20752), (32768, 197248)), ((2, 105), (1024, 69892)), ((2, 105), (3072, 54032)), ((2, 105), (3072, 70416)), ((2, 105), (18432, 177936)), ((2, 105), (18432, 209680)), ((2, 105), (33792, 154500)), ((2, 105), (33792, 154512)), ((2, 105), (33792, 162576)), ((2, 105), (33792, 201604)), ((2, 105), (33792, 201616)), ((2, 105), (33792, 209680)), ((2, 105), (65536, 153600)), ((2, 105), (65536, 168960)), ((12, 787), (73728, 138464)), ((12, 787), (73728, 153760)), ((12, 787), (73728, 184352))]

    num, den = (P-U)**2, (P+U)**2
    parity = np.array([j.bit_count() & 1 for j in range(N)])
    groups = {}
    sites = [v for v in product(range(-3,4),repeat=3) if length(v)==3]
    hubs = [set(z for z in product(range(-4,5),repeat=3)
                if length(z)==4 and adjacent(z,v)) for v in sites]
    C = (den+num)*(den+3*num)
    r = [0,C,2*den*(den+3*num),(3*den+num)*(den+num)]
    ratios = r + [-r[3],-r[2],-r[1]]

    level4=[v for v in product(range(-4,5),repeat=3) if length(v)==4]
    adj=[[j for j,v in enumerate(sites) if adjacent(v,h)] for h in level4]
    for typ, i, m, c, z, y, signcode, w in rows:
        check(typ==83 and 0<=i<len(family) and w>0)
        check(0<=z<y<len(level4))
        L,R=adj[z],adj[y]
        check(min(len(L),len(R))>=2 and len(set(L)&set(R))==1)
        check(0<=signcode<1<<(len(L)+len(R)-2))
        groups.setdefault(i,{}).setdefault((c,z,y,signcode),[]).append((m,w))
    total=np.zeros(N,dtype=object)
    for i, tests in groups.items():
        h, used, fixed, anchors = 0, 0, [0], []
        for v,p in family[i]:
            check(v >= 0 and p > 0 and not v & p and not used & (v|p) and v.bit_count()<=p.bit_count())
            h |= v
            used |= v|p
            a = p & (-p)
            anchors.append(a.bit_length()-1)
            for j in bits((v|p)^a):
                fixed += [x ^ (1<<j) ^ a for x in fixed]
        fixed = np.array(fixed)
        free = images(list(bits((N-1)^used)) + anchors[1:])
        free |= (1-parity[free]) << anchors[0]
        d = np.zeros(len(free),dtype=int)
        pairs, triples = 0, []
        stars = {}
        for v0,v in enumerate(sites):
            e = sum(1<<j for j,s in enumerate(S) if adjacent(s,v))
            if e & h:
                check((e & h).bit_count() == 1)
                check(all(not e & z or e & p for z,p in family[i]))
                # Cancel the negative arm with one matching positive from its block.
                positive=next(p for v,p in family[i] if v&e)
                e ^= (e&h) | ((e&positive)&-(e&positive))
            def representative(j):
                if not (1<<j) & used:
                    return 1<<j
                return next(p & (-p) for z,p in family[i] if p & (1<<j))
            site = [representative(j) for j in bits(e)]
            stars[v0]=[1-2*parity[(free & ~(1<<anchors[0])) & a] for a in site]
            def edge(j,k):
                return parity[(free & ~(1<<anchors[0])) & (site[j] ^ site[k])]
            if len(site) == 2:
                d += edge(0,1)
                pairs += 1
            if len(site) == 3:
                triples.append([edge(1,2),edge(0,2),edge(0,1)])
        n = len(triples)
        check(n+pairs <= 32)
        a = np.array([(den+3*num)**j * (den-num)**(n-j) for j in range(n+1)],dtype=object)
        b = np.array([(den+num)**j * (den-num)**(pairs-j) for j in range(pairs+1)],dtype=object)
        vals = np.zeros(len(free),dtype=object)

        for (c,z,y,signcode),weights in tests.items():
            check(0<=c<3**n)
            assert sum(abs(z) for _,z in weights)<1<<62
            w=np.zeros(len(free),dtype=np.int64)
            for m,weight in weights:
                check(0<=m<len(w))
                w[m]+=weight
            transform(w)
            k=np.zeros(len(free),dtype=int)
            values={}
            touched=set(adj[z]+adj[y])
            # At most five affected stars. Replace spin-wise evaluation by
            # table lookup indexed by every possible sum at these stars.
            ids=np.arange(math.prod(len(stars[j])+1 for j in touched))
            idx=np.zeros(len(free),dtype=int)
            radix=1
            code=c
            for j,spins in stars.items():
                if len(spins)==3:
                    orientation=code%3
                    code//=3
                    e=triples[len([i0 for i0 in range(j) if len(stars[i0])==3])]
                    k+=e[(orientation+1)%3]*e[(orientation+2)%3]
                    v=sum(spins)-2*spins[orientation]
                elif len(spins)==2:v=spins[1]-spins[0]
                elif len(spins)==1:v=spins[0]
                else:v=np.zeros(len(free),dtype=int)
                if j in touched:
                    size=len(spins)
                    idx+=radix*((v+size)//2)
                    values[j]=np.array(ratios,dtype=object)[(2*((ids//radix)%(size+1))-size)%7]
                    radix*=size+1
            def legs(L,offset):
                q=[1]+[1-2*((signcode>>j)&1)for j in range(offset,offset+len(L)-1)]
                return [(set(),1)]+[({L[j],L[l]},q[j]*q[l]) for j in range(len(L))for l in range(j+1,len(L))]
            val=0
            for (p0,s0),(q0,s1) in product(legs(adj[z],0),legs(adj[y],len(adj[z])-1)):
                take=p0^q0
                rank=len(p0|q0)
                c0=s0*s1*num**rank*den**(4-rank)*C**(4-len(take))
                for j in take:c0=c0*values[j]
                val=val+c0
            vals += w*(a[:,None]*val)[k,idx]
        vals *= b[d]
        transform(vals)
        check(all(z % len(free) == 0 for z in vals))
        vals = (vals // len(free)) * den**(32-pairs-n)
        r = fixed[:,None] ^ free[None,:]
        total[r] += (1-2*parity[fixed & h])[:,None] * vals
    odd = np.arange(N)[parity != 0]
    acc = np.zeros(N,dtype=object)
    np.add.at(acc,ORBIT[odd],total[odd])
    for j in np.unique(ORBIT[odd]):
        out[int(j)] += -((-acc[j] * Q0) // (den**36*C**4))

many_rows = AUX[7]
assert integers(many_rows)
without_many = out.copy()
many_penalty(many_rows)
report("many",len(many_rows),flush=True)

direct = verify_lower([P, M, equations, folds, graphs], out)
report("Direct endpoint", direct, flush=True)


def even_table(slope,even):
    # Symmetrized conditional numerator and denominator for the even source.
    v=Counter()
    terms=[(1,-M)]
    for i,j,w in equations:terms.extend([(j,w),(i,-w)])
    for m,w in terms+expand(folds)[0]:
        for i in range(7):v[m^(1<<i)]-=w
    v[3]-=M*slope
    shell=Counter()
    for i,j,w in even:
        assert 0<i<1<<25 and i.bit_count()%2==0
        if j:
            assert 0<j<1<<25 and congruent(i,j)
            v[i]+=w
            v[j]-=w
        else:
            assert i<1<<18 and w>=0
            shell[i]+=w
    A=defaultdict(Counter)
    extra=np.zeros(len(REPS),dtype=object)
    for g in GROUP:
        for i,w in v.items():
            k=sum(1<<g[j] for j in bits(i))
            A[k%128][k>>7]+=w
        for i,w in shell.items():
            k=sum(1<<(g[j+7]-7) for j in bits(i))
            A[128][k]+=w
        q=images([i-7 for i in g[7:]])[REPS]
        extra+=DSUM[np.where(q&1,(N-1)^q,q)>>1]
    result=np.zeros(len(REPS),dtype=object)
    raw=128*(P*U)**18
    for c,poly in A.items():
        hi,lo=np.zeros((2,N),dtype=np.int64)
        limbs=[(i,*divmod(w,2**30)) for i,w in poly.items()]
        assert sum(abs(h) for i,h,l in limbs)<2**63 and sum(l for i,h,l in limbs)<2**63
        for i,h,l in limbs:hi[i],lo[i]=h,l
        transform(hi)
        transform(lo)
        z=(hi[REPS].astype(object)<<30)+lo[REPS].astype(object)
        result+=z*(ZCORE[:,c] if c<128 else raw)
    D0=(P+U)**30
    return result*D0+extra*raw,48*M*ZCORE[:,0]*D0

def prism_bound(P, U):
    """Free decorated prism with a central vertical bond. All entries positive."""
    r = Q(U,P)
    def pts(a): return list(product((0,1), repeat=a))
    def flip(x,y): return sum(a!=b for a,b in zip(x,y))
    def gate(n, additional):
        rows = pts(n)
        F = [[r**flip(x,y) * additional(x,y) for y in rows] for x in rows]
        m = max(map(max,F))
        assert all(F[k][k]*256>m for k in range(len(rows)))
        return np.array([[nearest(e/m) for e in row] for row in F])
    def nearest(x):
        f = float(x)
        assert Q(1,2**32) < x <= 1 and abs(Q(f)-x) <= x*Q(1,2**52)
        return f
    # Eight successive 3 by 2 shells on each flat face at alternating cuts.
    ph = pts(6)
    within = ((0,1),(1,2),(3,4),(4,5),(0,3),(1,4),(2,5))
    # Integer marginal, with a common spin-independent factor suppressed.
    assert 0 < U < P
    grid = [[U**flip(x,y)*P**(6-flip(x,y)) for y in ph] for x in ph]
    z = [1]*64
    for _ in range(8):
        d = [sum(x[i]!=x[j] for i,j in within) for x in ph]
        z1 = [w * U**q * P**(7-q) for w,q in zip(z,d)]
        z = [sum(a*b for a,b in zip(row,z1)) for row in grid]
    lookup = dict(zip(ph,z))
    wall = gate(3,lambda x,y:lookup[x+y])
    # At alternate cuts, pair the missing corner spins.
    def corner(x,y):
        return sum(r**((b!=c)+flip((b,b),x)+flip((c,c),y)) for b,c in pts(2))
    turn = gate(2,corner)
    single = gate(1,lambda x,y:1)
    sites = [(x,y) for x in range(-2,3) for y in range(-2,3) if (x,y)!=(2,-2)]
    n = len(sites)
    assert n==24
    ix = sites.index
    center = ix((0,0))
    panels = [tuple(ix((a,b)) for b in (-1,0,1)) for a in (-2,2)]
    panels += [tuple(ix((b,a)) for b in (-1,0,1)) for a in (-2,2)]
    corners = [(ix((2*x,y)),ix((x,2*y))) for x in (-1,1) for y in (-1,1) if (2*x,2*y) not in sites]
    pairs = [(i,ix(q)) for i,(x,y) in enumerate(sites) for q in ((x+1,y),(x,y+1)) if q in sites]
    assert len(pairs)==38 and len(corners)==1
    # Most significant bit corresponds to sites[0].
    lab = np.arange(1<<n,dtype=np.int32)
    def disag(i,j):
        return ((lab>>(n-1-i))^(lab>>(n-1-j)))&1
    w = np.array([nearest(r**j) for j in range(len(pairs)+1)])[sum(disag(i,j) for i,j in pairs)]
    t = Q(P-U,P+U)
    loose = (1-t*t)/(1+t*t)
    h = w * np.array([nearest(loose**j) for j in range(5)])[sum(disag(i,j) for i,j in corners)]
    def step(v, side, marked=False):
        groups,mat = (panels,wall) if side else (corners,turn)
        free=set(range(n)) - ({center} if marked else set())
        ops=[]
        for g in groups:
            assert set(g)<=free
            free.difference_update(g)
            ops.append((g,mat))
        ops += [((i,),single) for i in sorted(free)]
        # Reordering axes is exact. Use only short positive contractions.
        dims=list(range(n))
        for g,M in ops:
            order=list(g)+[i for i in dims if i not in g]
            ax=[dims.index(i) for i in order]
            h0=v.reshape((2,)*n).transpose(ax).reshape(len(M),-1)
            assert len(M)==2**len(g)<=8
            v=M@h0
            dims=order
        return v.reshape((2,)*n).transpose([dims.index(i) for i in range(n)]).ravel()
    assert h.min()>2.0**-300 and h.max()<2.0**300
    for j in range(14):
        h=w*step(h, j%2==0)
        assert h.min()>2.0**-300 and h.max()<2.0**300
    v=step(h,True,True)
    eq=(h*v).sum()
    ne=nearest(r)*(h*v[lab^(1<<(n-1-center))]).sum()
    assert eq>ne>0 and math.isfinite(eq+ne)
    e=Q(1,10**8)
    a,b=Q(float(eq))*(1-e),Q(float(ne))*(1+e)
    print("prism",eq,ne,float((a-b)/(a+b)),file=sys.stderr,flush=True)
    return (a-b)/(a+b)


REPS,IX=np.unique(np.minimum(ORBIT,ORBIT[::-1]),return_inverse=True)
assert len(REPS)==3236
_,ix,_,_,table=core_table(P)
ZCORE=table[ix[REPS]]
# SPDX-License-Identifier: Apache-2.0
"""Exact free deleted-core moments on two shells using the Walsh transform."""
import numpy as np
from itertools import product,combinations

def free3(P,U):
    shell=lambda n:[x for x in product(range(-n,n+1),repeat=3) if sum(map(abs,x))==n]
    S=shell(2)
    B=[sum(1<<i for i,x in enumerate(S) if sum(abs(j-k) for j,k in zip(x,y))==1) for y in shell(3)]
    T=np.arange(1<<18)
    a=np.zeros_like(T); b=a.copy()
    for x in B:
        count=np.bitwise_count(T&x)
        if x.bit_count()==2:a+=count!=1
        elif x.bit_count()==3:b+=(count==0)|(count==3)
        else: assert x.bit_count()==1
    r,s=(P+U)**2,(P-U)**2
    from math import gcd
    e=gcd(r,s)
    r,s=r//e,s//e
    A=np.array([(r+s)**j*(r-s)**(24-j) for j in range(25)],dtype=object)
    C=np.array([(r+3*s)**j*(r-s)**(8-j) for j in range(9)],dtype=object)
    F=A[a]*C[b]
    for j in range(18):
        w=F.reshape(-1,2,1<<j)
        m,n=w[:,0].copy(),w[:,1].copy()
        w[:,0]=m+n
        w[:,1]=m-n
    assert min(F)>=0 and max(F)==F[0]
    return F

slope,even=json.loads(payload("""{Wp48S^xk9=GL@E0stWa761SMbT8$j;2cd0fL#DBi$Wtwf-6`H;hI1PZ-a0djp}G6=zXe!ZgbG#J9)AyjVthJn9b=$4t|^RH3l5g%BiT%_umyR_j=9ssHb}!>u$-h$o)smYRR^1J#b#iyx``Re#M&JdYQ3fLnP+JFEr+9m57U3vh7IhMU>W0sP#YwcU!~i6{zST$1C{Fy?=-Q%|HOq(w?0Lp)-56G{kd9xkI!uvJn5F6y^h0-SrLZ=wve-YuelnHd{zXW(4LEr^37wA`^~Lm8){FF{{)=8qW*7BWoL3%B91WqS@B)ew3kx8hHe}tX5=Nd0!j@<l6zo`Ef03gC`N8wg7HCiNjjvvZ$nH!02Zs=sH?A!ESVlVLIp1IMY9b6GRSi#Ue3Z-HiqR5#kU6TRJZ^zVHq7{q>eJZ-F1HV(7aGo-tPHq);syH3cv>XdmhVLJ#CjLk^M*Qy=>|m5+<6^29_1U(hFk`nog|cM!%R-Lh{mK^2RafTq2)^GP#j)7s?1fzBh5yp1Jdqiot1ev(%4E0cym2g68W4H2bm{d?da10Q!RcrXPcgkNUT&me6=ymTDmjNifh;rH*Q2TEA4$o?Vny~X-wElEg+%79KT=ttGOrzz#iOPvWd+TolQ_v>hAjxGM39v83jB#jkuv$aLvw1N&_Zl)$OF_c{FbaCBDz71RHNBE?R^6~=Jlofz2uB@+)YzE>@xV+Z?yA{?APmuoNqcCj@XMyN@U>!+kAB*dH9*$E&uf}wlf83X{iGxvG0J_(+unc_dF7m<(*ZlPMmRFbq&Q(1+bEw3Z)j8fREhu3s%HuKR@3=9S2pE1bqtYqniw7j!%ZxLO!w0pDY%Vk*U<;0re63WG9_2mA@a{#V9XG<c#4&XYcwx_*H=oL(O*yacz%F<wO{%A0a?`wz9~Wssh)&n!<V|5s$eR4Ccv+f_#4dBB>eI!pfTT=fw?~dt<m1&{&xd`iUR1|cO0BFF3w3`jQTlir!BFiDW_g3QzvNnBSwAtvN|0WmMRBGc_|f!6J*w8?s^TM1AuTnLR)^B9j2UCiGy~XhH3g+Z!1fX?%viN9H_+gzab;mC>B;$)1dJ)f%rK*lf!qi0Dl|+=VnZE$TGj{YBU9jiN)y1Km9U0iPS*dzbJ|o<SP**yv~hF{ISFftltJB=z4l9MRxmf~vHySk{}pQ(+GAzle}3xa`QIGgt9m<zX(F2@)e+XDx~BOu>92S9ZBF9Whpa;mnJ<E|0Cg|hGB$C^PP}FiL^xXr`h0A{Ffs{YPSqo!xuC?GXSTVJ2(Zco?3Bq${jp3BS8%8k)`CdXX*_J39zYPHI4x*XN-+Pz6kROYdi&x?52A(CJQeRgr6K4hvIrw->yJ;xKP@D_p+}v_*1PgP^<c>cC-Nrk(%@s3y3QKPPPB)j{QUb7u#HZJ%=tQi%{B_MlyIU-F<Mq`BdZ?Qnt#oM8`$ykfTSabc-WfDt?$Q)ma@rQYiL#a9v1#h6CT`R!!j)n&D+;Ez;gPt@40!1wv6^@_~g!^*}l|S3AV*&R)_UY2e!tzVzbz~ib+bDz}@$6AY9)?dp8E)TxoaBJHXjiH-(HFwf~9Edt#bMMc2TOz6h2{BgWdZe7%SB^BLFD38kO>Y*)KFk3k~g&=*AU#di|O-sH#M=jN4;U7}g7Q7h|)vgla}SgRM=;(zn{|D%#fj(AF%vB<EmkI#To(_!_$d4<;dP~6Kg|COGX8&|eoYsEH&NbEMGZBMd7yA%iH!G_%Us^b-g?}(Qcc(2ZL1igb^p>IUkx%@!$=UYA5S&v1J4svVzt35Ihs^UF}V&tye(*kC=(n0|_{TLncFUFsBH8XITIZg6l-Dw7T$u5_0E6&O+U&MvjsU0Qj1lAa~Nv4fjGQ}M4n`Y5ESyH%e2m|pc1f@L?Su84t2&243GGy{Oa>=qG!RW&j|EOh&hbVVF=(uvTpt+)CjM`*zp&--nT(HWJ@CYbP#`Z$5Ywip38gCIs`xNzaqe^k8^uE>LU|%JD10!x+XAMR_dg+yCzZg<Hd!u!nF8$7WN-$)7_s$0BVro1yPG2pr+EIu5vCDlO!oiPFstws^j|EsA%K`ibEaZmpuBFf>afnU8^Js5N(vBw(Te$zMrwQI6hfTwy8E>7Xnt$+CCYhY=I1y|WtFa+V7=nky|3u;EX}jI2a143E)8P*eKua9uhS{i8b@}mF4ZB=#X~LamoltJzU;L?>%_tY<66{f*SABHWkU~RyBIZ<Z8D0UV#kbjiF$v%={zqKE6J)s+VqDIzIZdrZfOWLBm_2m5w5Y*Tj!=US`~zCi6(Vp@xarVCmBu5qvGT6-O+SmcA||TK_`C;ah2QqJQ;aZ2RNrvW-P;HV;~an?gy5ZeK0<JbML6pzzgNMn{~6)25Xz+RrT_gJz)h<XQtAWu2~8B?{IyUQ&x>JnWuu+!!s(_~y1!28A3U<ob&m&_ti)WcxIMC<5>%C*5s16NDo1o9f`Qb$C_xShvCr+kB?jfONX;ym=WfgWI9Y;wK3?7@TJvMsyqQAtq&j_JSai?+mho9zL0^25l;Hq?s$-~2rOC^j9@^s8XP2^~fRZt~XcjKU%*DVh*82kvJCZap6<*`#P5qedcMVfE#Wj63e@@4@P-+-JlFl2P^Q7QaSmpx>3p*uVz6K3kKl>{XS3cj73&&m;*Gcc~KJD&y@c&vRr|+!ymq1#WMj}j@ZQ@6hQMv2ZBUdKMx~pX_!JVW_!oU7l=kt>~%~0@7q7<4?)4^NajOnA*U{5shf?E|-72SQI0$ldhL!Z*{A+!6_aCn#?=GL3e>%D<J5&cW7n5u?u@y;2}t<Q4USx!g1p7wAYIndOXY5i)$F32l<5R$^2RMZIh3L^+yf;g%u!*UdD_Oq7nYL==k&(_#bumhBRtUU&|Ohk$H#^<ScsKSV1TIFO7p~&Kn(>NTYL?0cdRRbL$Ml{F#qM`F-Zmq!qIC#wdYiaL9HgOA-KAw_$ZKdgwES&?ZlFySU=c!^tC~R9SKfVLW=l8&?-d5qS#u~Mtdx1dK{&<?)hV^u5+~q}D)0*mt3UIl|RO)L-W%1?%U*dnhw^>5%uqnadBN-qsIAkQav>rllBtehgt9xyOSqFb!zK*-qs6Gj?!F7o1OnkN3fRhUYqq4+D8l2rEA6NNXp^~p|CP*m5*p|0KfE3i{2j}#Bb({h3BR33gHq?=ueSOL^qFCYfrMJ<C3HWsnbpk;Y6&$QTS{;>EZ5&MgIT=@`8k={@?406wpCX&-j0$>+vNz4FfX%>;Ky>|vrP&^T!x%G745|J^f3G@#YwA+<CWUs`XFFNo%sVsfJG6dKH6aDPXNjXhC^!ZpQy)>zZw?(9&f!$~b+b2Rgms|F^ZXuE*NKXE=?wNi!RNzxj6qytzYUFkU^P2~MkcDyXM8ewo~{0<elI3;v5Vq86R>lmdtG3LYE-2UPz<woJ&XRu%Ioo&oSaCjCOxo^gt9odl_`O>d9}ia-+Il#v?>IZzUMN{=CV{WHy}5i#1m~Dw~bcuE`r$uKM?y_LU)^4Lq_e-D=z(bHd!O}&i!@-zhgE{(E;JA3@V=4w1^(0P_iZwpyuzLgncL;a>TtN?~yRJKDnvY+n11XO!rZo#6j;*?X!CP;f}6M<%6SqMiARG{sDC!GmZ1q%5in3LG{xV$Iok=aFKG$c>~(Kg-0h`lM6iAuwiI$RPto7@0W6sk_L&qwey)-qz*n-UMWB=$BA87w4lrSu=>pe^w8kNiVw*t(Buv6l5N5joAcDm8RO>$BauM!ky}G*ZJ}Vf;e0hQ^nqXis~Oi(ekDXV00EpA&Nu)7YGm8TvBYQl0ssI200dcD"""))
assert len(even)==231 and slope==-12899002 and integers(even)
# Scale the slope so the coefficient M*slope retains its old size.
slope=slope*11039829634//M
num,den=even_table(slope,even)
assert min(den)>0
assert S==[x for x in product(range(-2,3),repeat=3) if length(x)==2]
Z3=free3(P,U)
units=sum(w*Z3[i] for i,j,w in even if not j)//Z3[0]
assert units>0
report('free3 subtraction',units)
num-=48*units*128*(P*U)**18*(P+U)**30
del Z3
q=10**5
shift=max(0,min(z.bit_length() for z in den)-78)
def rays(a):
    for i,x in enumerate(S):
        k=6-sum(adjacent(x,s) for s in C)
        assert k in (4,5)
        p=(q*P**k+U**k-1)//U**k
        b=a.reshape(-1,2,1<<i)
        u,v=b[:,0].copy(),b[:,1].copy()
        b[:,0]=p*u+q*v
        b[:,1]=p*v+q*u
    return a
lo=rays((den>>shift)[IX])
hi=rays((-((-num)>>shift))[IX])
assert min(lo)>0
H=max(-((-hi)//lo))
assert H>0 and max(hi-H*lo)<=0
report("H slope",H,slope,"rays",len(lo),"M",M,flush=True)
del hi,lo
gmin=Q(2985123,10000000)
assert P==1703503220000 and U==2**40 and gmin<prism_bound(P,int(U))
report('susceptibility ceiling',H+slope*gmin)
def adj(q,r):
    return (q+r)/(1+q*r)

def cell(t,T,l,r,typ=4,paths=3):
    tau=2*t/(1+t*t)
    assert 0 < t <= T <= l <= r <= Q(1,2)
    d=tau/(2*(1-tau*tau*(1+l)/4))
    H=r-d*(1-r)**2
    h=(H-t*l)/(1-t*l)
    L=1+d*(1-r)
    if typ>=1:
        f=adj(adj(adj(tau,tau**3),tau**3),tau**3)
        def pair(a,b):
            return a*b/(1-tau*tau*(1-a)*(1-b))
        def lift(a):return 2*pair(a,Q(1,2))
        for _ in range(3):
            a,b=lift((1-r)/2),lift((1-H)/2)
            fp=tau+(f-tau)*(2*pair(a,a)+pair(b,b))/3
            fn=tau+(adj(f,tau**3)-tau)*pair(a,b)
            loss=min(fp*(1-2*r+2*r*r-H*H),fn*(1-r)*(1-H))/2
            H=min(H,r-loss)
        L=max(L,1+loss/(1-l))
        if isinstance(t,Q):
            H=-Q((-H*10**13)//1,10**13)
            L=Q((L*10**13)//1,10**13)
        h=(H-t*l)/(1-t*l)
    if typ>=2:
        assert 1-2*T*r>0
        h=min(h,(H-2*t*l+T*T)/(1-2*T*r+t*t*H))
    j=2*h/(1+h)
    J=2*H/(1+H)
    assert 0 < h < H < r and 0 < j < J < 1
    w=T*T*h
    d4=1+6*w+3*w*w
    d5=1+10*w+15*w*w
    eta=(l-T)*(1-T*l)/(1-T*T)
    z=t*t*(1-T*T)**4
    m=4*(1-h)/d5**2
    k=int(m)
    assert 0<=k<4 and k*z<1
    C=eta*(1-T*T)**4/d4**2*(1+z)**k*(1+(m-k)*z)
    c=r/(1+r)
    b=l/(1+l)
    B=1+l+C*(1-j-c*(2-c))
    assert 0<C*c*c<B
    X=r
    if typ>=4:
        X=r-t*t*(2*l-t*t)
    delta=(C*j*l*(1-J)/(B+C*j)-C*c*c*X/(B-C*c*c))/(1-l)
    assert 0<delta<1
    F=(1-c)**2/(1-c*(2-c)*b)
    if typ>=3:
        F=max(F,(1-c)**2/(1-2*c*b+c*c*J*r/(1-H)))
    return (1-l)/(B/(1-delta)+C*L*F)


t=Q(P-U,P+U)
T=t+Q(2,10**7)
ceiling=H+slope*gmin
assert ceiling>0 and slope<0
typ=4
cap=int(ceiling*cell(t,T,gmin,gmin,typ))+2
for _ in range(1):
    stack=[(gmin,Q(1,2))]
    assert ceiling/3<cap
    n=0
    while stack:
        l,r=stack.pop()
        if ceiling*cell(t,T,l,r,typ)>cap:
            assert r-l>Q(1,10**11)
            m=(l+r)/2
            stack.extend([(l,m),(m,r)])
        else:n+=1
    assert 0<Q(1,6*cap)<T-t
    approx=sum(t**k/k for k in range(1,32,2))+Q(1,6*cap)
    digits=10**16*approx//1
    assert Q(digits,10**16)<approx
    report("stage",typ,"cap",cap,"cells",n,"endpoint",digits)
assert Q(digits,10**16)<approx
print(json.dumps({"interval":[f"0.{digits:016d}","0.2528"]}))
