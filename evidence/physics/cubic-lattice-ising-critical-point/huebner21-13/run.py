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
    # Hold the other multipliers fixed and remove selected comparison tests.
    # This diagnostic has no role in the bound.
    def rounded(z):
        return -((-z * SCALE) // Q0)
    for label, earlier in [('all new shell rows', without_shell), ('all joined rows', without_bridge), ('two-site rows', without_two), ('pinned two-site rows',without_pinned), ('five-bond and general two-site rows',without_complete), ('general two-site rows',without_many)]:
        smaller = {a: v+den*(rounded(path_coefficients[a])-rounded(earlier[a]))
                   for a,v in res.items()}
        deficit = sum(-v*a.bit_count() for a,v in smaller.items() if v<0)
        report('Removing',label, 'negative orbits',sum(v<0 for v in smaller.values()),
               'D',(deficit + den*SCALE - 1)//(den*SCALE),flush=True)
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
{Wp48S^xk9=GL@E0stWa8~^|S5YJf5<_Bo+|6Kqrj6&lffO=g#Lov9RwC+`yk|_3!VIiix$(JBMNx9T)*gFQ&<rq_NXID#W`UFdHRd@Rv(}085wre$W!{G+E
=WxRlB7iwEfsbVcP@7ECQ{VT!8eIeHvVi&|^rX5Nf96LR=KqYw%?4PXgBn?`geEo`8bNeIaJ*ZEt83=ah>xrS_i8UooMW~qL)*8g!V$#h*839KVQ&uu7MRqd
hLPO9&lDF6Hmg0~ox|CA;&wxb|23jtwF#4(hJ(zfdOF1a2_#0Xz(j)i_?CcEV^py~1cm~8j`csfzzcBbRI22mZYvcrE(<j2HgKZC@0%*=CSSK$Tw>B)IPeyo
An!z#bgo)9N3X67XTQ0G7tAXggI6m?gfhS+WRLRgb_hF@g#)xH%)Ci%AV(d@JK|WoM<<nu5s^*X**is(=)TBWSgL7f=?g||3k3L%zmTQNlcTlqyi7xc@AFJ?
B!YKjm)R9#Dihc4VTlPD|E#fiynUz($dHs(X7ds<sVhEcNNeJhp*W*lzP8;I)SIc5b{vaKV-VT9_1G&y@mEG0I@zYh+lZ9c01uVCEn=*jof7et9*cVIKu&uH
PRsq5wDM0i={5SRJ}5B2Z-yc^;bI@89&Z?nA(LpE5W$q-RSLcSB|aCh)oY@qft-hxorj)GsQLs16w@=P4&dl3{<?7+gov`K+y&zOG$oa_ZKVrQ@bCCF>bU1)
rho}DZgzg;xVTBsbOb=bT8+C|#?%P=CZ!g!Ts!u`)5bntDY-VY+&(=J2o0ZYWINSij1NsaYS{OpQTIe%)*7({)74_|>$3XM-G)6y3S|$iJOJ|Qi$2S80=F=1
gvDF=rEFb2>eemVmL@j7KUMirE*t~YjN7>H0-`-c#s`-JfJd0wh`57CF7S3m%Hp%@Mo!dm+34M1%o3?HJKYC3iGMnRQ#jPjfrC8JzVmHXjq_Q;c+aNhLg(rJ
lg!~Dz%W$|okgExa$K<)c4w`&Y6nhz(Qr47p*=n2h*SHFoQ}TukaYpVu@0)iDnNJi(hw<72r4#xA`y=bfL{Ef!M)wl>Kc5S*p$!}9PoOjJVA1O0COnB&K3t&
z#N{(4T9SCG9z{Gl8;WLXIBb2dvqQkJ6%qXbP7kMRgJyqyV3yQsbSK}2h3cXCY`-xjXbDH$@+92d8ATluhU0D^g7hBL!nz1hW2@q9(}@0#vFRgTm#+{YM5*l
UNa~r8CsqQcwP)Bg`NnSeEQ$F&6(2@wX#azLJYz+^)}n;$RR0a2V7WcMb7>6*QY8>FF&`^#2ncno)D*nMxGHMP@qKK+t+bznuNHE!2u5{^+>oILnZJh`vNk*
|A{|@cCnhr%v|a7Fsj~mJ{}#x1N}K1T6G}p_UHjIqnx#^ehpD**qvw{=pDU_c<~LII{dWRP_>%(Zcs7S=bPr7!KO*60PFVO|DS}ASnsC06<uN#KR1HTKqpjr
xfPOBL_mfpzppx!>}ws64TIRFJ1}Ot1DPn#QCz9Ftb}!xuFK0T;1TtAE_D+3c-*+6Si5Tzx}<%Q&*hd*oT$-0b|@ey)4Mf9OfMOPuxLwZkjgb{!Y7>{*R#n$
lOx8Fziaj^&P3qWYbSvqsR)$INP7XevX%o`KEa{36DSZDuJ0Z@rf4!JHfV}=H;#Jm>#p${70)23xAo%V%*az@%ksQO_AMPJ<a%%lfX9yL*r>I+Zi0;W6F)>O
re8R9F%cB-)|=M*`g5*m@TOH3O$Z#S%Xwc~Uao>8*xtv+uBU@&6F5+C%&MHOk5MPI_LhUTS*RZM26byw_JyZLGaSM+q)2Yg@RrIt&;Wqh$s^RB!NI}%)RIAM
OI@6miI)M~@jElr1Diz2)Su03#|Wa7T@s2LFgAIq1j#g+%dk{&TYl7>0{jSCen?&uc=vRfZz>uxSYQN>M^=fc_;RAnDV8L&-R<hoA{pSs>NN?$p+KZU@^Wew
t<YCOa$eDWkNG?w1B&n}^ByWIFI5|EqCv4U!2b7hEh@mA+Y00L8?XN;Vdc!jYo2Zs0*%@WX$tBCP)o76)*Y#AwP!~{9fScCSka6s_%EXd>$_u}c?Ryk8H142
c=&e-SP(-U*hkpmx*#^VF6QZ?VQsv4s>ZY`xsD`uZsIZbWL6)$2t2qcTrx#XQn_JlJZh?img>r13!X-v?~+llN*CNBA%%0P=9RK>@gR-scPWTKc~dJUdoB&e
33Bt$?fPD`wI1YFx^b&%>U~|D3V2nS<-$jR!o?wt_fuGtT;wR@5UohU)a}md&JbHJ(OytBuD+aBX=>dH#eT$RD&(v1hLGuWcQ$FjVnx}e(1m}B29H^4t77f2
1kHOK_1$i>{-K0hgB*HgUoXc)>llH2zH-90Q`#ccMp5(vTj}nnOvundlteuzSSdVX@C~aoU5+M*>e=9d8u2S9%@BSf6S)CYzjlyV+Z)jGAL;-QGThb&6}EM`
XbmYt<oM5wzrD)zc?}*#rz+&hwC_^Y%!Q08f4YJL#q&<6Wev6)5()aOB^-L+lT1WHCyKJ~ga|ugi3c%<mLnTcgzM@Z%HfbT3K9nv5{+p%w9AN_sV*Glix6<J
xEY2VrCYk=lnUvxt;Gax{`0UKY4NSZRISvOD9LNt`W{zs;|hkL11aj6Eg`^VX$;ffz|BRh;Pq5>k9P69+7)6?cUP{5K5RXa<3|C69U$1gEM-U(O%RlI$guIs
d^fuC2-OdvF<Mfq9S7rK!PRjYwK2r+ceR2Tx%5IC;scCQ!>o>Z^TECK*R+v`L1=_w%CNBSdzQSApqZ*46^!T6AxFFZ$tP0|aalG(Kq8+XDVU+9R^dh}{FeW}
h{h@CWs7rLpiCQFh@3IDW+O?Z2fwp_PE&?Qh^?*sKjekj*#K~39RqB{=t6O9#UBqa`l&w`h(Yf|^G74JM-7OX)_AtGMs(Clf_C^_4m6pQ5J)X_rZFfYr<K6r
kk2#i@8z5(ZX*8lSC<}py}9W~JZ);?(IC$^kkDVda;`GrZ)30JRY<`*9*3Ns;oxTeqG2vksj=}pQMcVta7;vCYPomq;|_`p2rs33N7x9m32K7+ExGHqKycxg
++Aqr$K{QD&?7-Mdg6V&(jiA=X+ovVad_>Q0K{{Fhl~8@G6uGZT)kgicJn7fhcpEiLrsVARyhvoeU)!IBzXYy-$h-FW#@FsA+|&2Mh`mTS_X@|wppoQZ{0W8
nC<Co%MR^~N5iFaASa_O3Yd~TUlI94=c|_~`Kd?I=MzDm&_5IP(x-*M@`rQ&F|xLemSyh((E6$iuZN*Gy8Jx1d!~Z9B_s{=;M9%b8>L;|LRh?y`#PUONoTX<
k9XF@P)MUJRh)bwu)v-T6iom&Tt$e`bgG0f-k?aR9&zA;F+Rz{p=!d=JVec*W1>AESXG4pr%t+rNiu99sJjTueLo=xq=Yw~&@gGi*u=t>QMfe+i)JlCqliqA
8=BVIygh2crcu^rQTC9B#VC!hZBVlvS<;Sb?mpMSu!T2lG#SegiW=qZm{whNND&>*8Y0fkCQ<X}4QpAnPskOvDN?M8aq7+KV#5`?wFlk}VvS@!92|Su4<1Jm
sN%+!ESO3N@>5uL$p1j?`o}Bj$yT>woo0sDX^$D#yw-4!)bm>0!gfjG8p308JoQe`2>XLli-vUb6_>S{uiY`@{TGUYJ?fhS1$j23h<vam&aq$hNldd+pK>>U
szAw+)$Kgee+my`2>=^8gL-mAj`poN{_s_;EUm>WQ^`%gw-9`vPI?5Om&G!;`dlO)N$5xg^hrliPmR>)a1Wh!O2lE-Y04fLnoq{(DC+jr%Go`D;i53$D&b59
R;?(UXtfa3zT~@kD{tb)4>$`JA!J+@<<T+MUx&?dmL}7xRj(8(ff#Uky_3Q4FJ*UYC-3smd)2cc%ePJ>=X;Q?rt(LtiXvyZ%9@m~pkjmF%7QSH`zUmEjUV@9
@o4x(0uj6)U&uor_HWF&`4q|^|AoActjS}CXAD;7p}wo~OlDqg)&(%=4Ed;?o0-qAIz`S|90Y0&*vU0@##1Y*uv@*!=ld*u(bac|gRzgE>%={#s^D<RMY}wU
MEko^M~1E*1@ivo8Ud^hx%Zrca&PX&?)NrcZvAkwE(bJ8se@SI>UTuueOGIacEAoe)a0Kr!F0f%)HwN(O*+eplT}eoT#+Q#wrM@eVnJ4U@o9A$YoCB*l4f{*
7kFf>{Tn|yw@9<ou&LcZal~mO%>WOk(WS6m10maBUApZ@3<=Cpo?Q7eYS4OQ;w+KIUtR18dy^McoRyaD7EE}c;@iL0)7k<kabC|3yaz&vCDs=rXxxA<JTVfC
zYw?DKPlO53{&*z7@qAPEQ>I<<*mF9WhjZhmBS-wurU&p#w*QJP|_6wYvgGxpr~(<{K-qECI{!C6#oDSh=)<QLR=Js{B(;oq1^6PIT*uJnkmBEB72M>$dz2Q
qM11WI(IiimGcM{yCBwK_VSM{J`YPx!pU`Kt{XU#Yfw<(X`~R&UYqE}zdMoPKMH}Z06&(pLQm)Jkt=K^A_pCCmRt7BJ&dRK0ffBAo59?7hQ;jFT~&<?#<zI@
Rnw0ChtqB+52f;-Rn^)Zc4nN(5!Sa*%aKq?(pY2L<ue`V+2-oX1gZhn#zBaBn1YbR#KqNPhPFjS8!#dsh=O!@Uc;}nYAohZn~JYH5)ACun?oqUPp{Dpr>!3)
G3(J^?vCIky*vvk8ljkhJ{GnZvEJI(Jy4OA!BBk5cHM_vV*->P3WAhg)XJ@MSw<DfA~J;8v2<H*aExht8y&o9V9nCniB{{tue1KzJrRw1)|6i6?R|DI)fOP9
tG*{K{(lF*yxMUH$y8xjrccCnhCN7SPp^%WpFp1K$oNrZKKU6fRpLTL5udtvgL;q^n@<4neuDp#PF~`#LKJpfaxq~r%?YyfHr;+DYI8I8$9mv%#zcduT@3)v
F9S$ExV5;NyB<3%14so(E&)rJPp@?bw$3G2D2St?nIn1!s1|@HV?Iv2(OJS{W7U9z@U2V)OV<c~aP5NQZRgzK?$0yt9k3@Kbq8T6rK7s$D7B;s0PggJ!0bSz
DW&6F0qe^c6~<WFVK5KHp;ked<Ji_=P!TGOZ5ohFQ}G0E{N)I0y@LD*tO)t+46bqBc*NIXYB7?Xl=u!2(FUc>rEfr_vJrYKk|~-srlXEON-qctgdWIJJf=-N
ei+#~)LNzuUV1+wBSblwEcKRq_UGWNRR_D3j+X3l(4+0w%irbB57Ia}GI_@in{!X5m%<kvby2P+qLbSS<dPy`y@JTi=WeoMvkXD@%r*{3pd;qSAKwmYzBDk#
n4`hs8IU9A;f}^Fpy1AJ@<NRiJxhBFRdtJOQYR4)-_+~vd5CO}%d>Kr#^J148H)Y>M@t|BT6lUT=L9$^@NeQ>3S6&}alRck6*GL|bPmT3uAlj~;)DA_s>E&W
R+X%UcSw|S0`(A-+XK%>g`4Nnn$0u!Sz$S#MZPllso9*;+eVJ`-EZASLDCk{cOY9*$eiQS^_u2st_dmeJn+?HD0?VjZkyLdwWs*%NyV^u!QCjiK{(%tjY?V1
ZBJ}IIsK~WRgpX2zm?2{*kfo_N6keuAXt2$>Uu#{WI^JUQ|XanVMd67bAtA}YYVMMDgYd4&_0yq+E<NjmcJTaHarNSk<%8!_F;{@CL&YCiG|ou?7QC|&bf^{
i`=QT*Uf*w0uM?@z@4o^Q=04RbIUM9JBP`^s0v0(O%)Cs|7elu&%Zde_sqcNP|x7<4TXlimA8CKE)8AdNww<W8A2BM{{(?q7h#$mHNTsBS(-_c&f#`flw`Bc
Hgyw77sS8;Au(5uExV});5ylT(`;ZlgHeAdC^?Hop8B?eE?z_vxlkt73^aRJ$pf<Nn!Doyy^0|4@PmL42$W^%3V#;WjPuovKi1G4<!dlFNyEv62?teXqfAcl
I)uHxTH#uxzV0sUmP?QSfE{g=5G=lc@EAKhs`j{n9h|X4kQ>oft|&ldKKeix1ioqbsHr!mw^Ab8kJ!WQ)hHaC#HNIK7#HDyv92HFzd6oAuu5qeM}roOKXf<t
?H2k9U_T3;n6K5oGV0uv#zQdQ-(>6zdT220Q((iI(>)j-viZ{a-`v<`g<ntiO!JmYIEq^vjhPh!USN`(`r{8#vpz%&P&s|gmF)`a`teOCaLQc7Zs;l@*_qia
2dHJ^%AXp3epq)h$iamkh>x^vs(mQ$-6h#+2Ory^kbe-`K>UUckBubBNQ?>;s}B_=hxs<UPug06Xrgay6bORk2PRUzE|o=AneV2xAhZsb$Q@E_={;9#JdTnW
71Vr}chW&8zFGjY5$ooZlhPDhxLhR~#ZM6gS(PnlpXl6Go$Gq-ui@>Ix!H5kcQI)c2KDkl%Do=RRfT=HeR|tNO2kKV8@<G$JgmM(Xx5VEIKlsS7r9EO@5d}A
YwPWVCZ@j@X6=q+N@+qGzp$~LIlopQ)iJ=YwSzW7N5)T2Xlz%6|AD7^HUsB<O*XUfN>h@n)Bv;HtpDuQ%ZQ{0mzz<sqx`#lX_XO(TU$zzYyPOwwrph*R~CNi
V%7y-zhS&uQz)tpxwSIVv^gbpocPB7O%AAwBfB^YmQJ1-$}{=fAwc_cvPk*_tVIGS=T_4}c|Y-PZSSnHD(i=3>}x^c?x<9G(j+dqjdKOQX&VK+)e2ruh`t52
`jJrZ;Ca+dy#SCOZ*x$O_lvIyHu-JFZHHmSG7^#?6U1oe$<f|MaNNq}t3fDUJcgUK<O&Tq({?=iI`9M_XOY=bSP<pm#=vQMROjg_1`gTHvQW;+t+3U*&<ET9
yPP`9F<TWh5?4?)>r$=ut=W_o<*CmvzD_`+WmU%a3ckCx>=&2M_3KZ?n<ZRBWizVW=bigs@Q;40@4FHp;YS%-Y);1Qmjo+1Q35kTJ7icnDqaROck(o20ec0H
I(oPG{50D=+w7E|Vh0I}F`*Wz+Bwb)PUv@C`Sd~@r}!?v=GmZUYQ}36UNQ?b;&K~7uNUNj2n2MVdf`53SwebRkK0&fN~9*fRkDO85)n64UAgE5EAaTudIL6P
S7|mru4DP8=-$M+c;Ui=qBlBfRLz^9APDQDI#)i-C}=k11V&4>o11nPoQqW-05*URHrZUH24d1D@nL;83mHs`hW|6ZFv-Rkc(p0J;-{lr+YkATH#<emmzZUl
Ut$!(TRflP*ZAeVoh)T-Ns^Ufl$OjpC5W3}WrT#mW}UDg_7>Hvba(^N1cnxVlrp5rj)4}f?zJ!$WhX!cBYd5+58>cr;9ZQWAk;B*Nm{*78iOH#n1M+9wj2Cd
m^iWm!9r5ea(R!nOi29Ms&esQr-ChH8vg_I1q4_$ekFq@*ZRVwI1;ieu=SB5YcEblB8DeMl1d~C*{c{{b}6RVV6fzgQJm!XPl0MA<@YK+>yZJ(A+P~+B<FPo
Q<$6A4p6F~<`p%GQ>sY8!0Z9yk%LIPlO*^13pKwAh!gTq7F}`-kSE7Y9uCX>6SBPXF~Bxj;O%2n`@Hw|L`bd+D}&dq3aC+?NG!)|42g<si4CP0o(Mq|iv-$d
scET$iCMp$td>y#e8rr8*y3_BuXJjsW}rxoAYOtG%_IHyqn>zs0p5TDodv9CS;@S*Z)CK#mA7*nlUGFObkW_}x5}3n>8<y_2JKZ0+sM|tb-!y=8X&J@s9~_L
YUk2&0VeVWl?9A1oCH>IK{=X{zJjEYF(E9QufQ`C0g=wCm4vDXjCYvO)C9?jF=E^g*1NUmLDj}1i7y5$7MnNw2p%R$p44PZLEeTc>c<{0ldGxx@he_!CkNtC
kGc}Tvv5T;hV>FiAW&#Z|GW5<?_GAV97p+jU;Ju5Uw#w^7D((0V9_B%tJ*ijb99yO#Gm5YpNCu{4)l}0%L05SFe#OSb?1%5x?*We4Kv*r95e%8`2FDSkg~Y#
5ax>k`Nv6!!^sDNPzxLsM2E8jHT6*T5Qc~XFPXc`8<etwLN|B%1<-{p;f4z;Z|r@9ZLZt}>=qUyU$tv2oNVU91ofdn0ET~O#Shkat{=EoX9`jOxm2x-DB+K>
;GOn+aoE#pXk7IpXp6XVp)i@$z8;Pm;z3W_!JNkDu|TU^IIag%_?W18luNuly#6!%-a01*K}-mc;~@qmMzVVdR6DR)07({cS^LKiFgr|~hC2e-jZ^s~L>3=s
#q!>+OHm~uU$QeJ3>|<78}s{qnRcHLT3m&D(_>O^SeH?>h{E-+HALswjl-u@oP@s%R35jIMT4WGUp&*wMK%(7WEjfIB;-*3I_eO9jr(CfC^z6wb#;h0SxDgk
ZYmMMk|-XM_;s-M>M!OM2y!0StS(4m-e}=X++sOVj$9T1ips_&CXuOO3@`s&$XpuSf?ew?e|{^^V>k3r;m2eQb~e6S`dVo|3radbJ?X@FwOCN<)o{qskb7Mi
bO6n-HG|&Zd|gvEcf1jHaPr9dqRGtv9P|<Gjl=8}oBJ@Wu9V@)$EQ!9@ZYajW=NN{Iyq3JT=O}?fKoVcYpt-1h4Mb=I6Ki+J{G`qh94bZoSnb8=98sJAp_(d
*K`w5qe{54yWx@950y_W;AiSTjAVYWa0L)eG&+80np*p^=c*^)hRzz8zog0z>&MDU@hoI15|zy!=-8<}MQ_RddiUo|1?$ci=C-%NOmhd}E2|kI_BAKn5EQnQ
z%PzO#|Z5*lz%z!RONY>5+&GO;#ay87y(J%i96d#X(tM{Da|a%ATgArLQ$c#57T5tibUkqERl>>LYpp}@e-t|7*}P?K&a+3+~X?NPjTexeN3FAfJnSvolx7k
{ZMGF{;3g_{D~OVNT4M{cCOhJ`=!W?i!oG&JlpS}i!mKl_kggx*|J<=O;3_9;b?l7>;hd)hG4ZJlLYS>5j_|mw5U5musx%jXGyN|suf7*Tm0?IgaI18=z08&
<Wb22mh8VeEB^3}P%%H#K*=GJmV+5bd6|(paBduDMZo#h3aB4AW6#T>E#>Hu07|n&e*|1-mzrFz)8b@-iV{5G6^nM;T)B)zp2{-l8DSo4>uoey;jrg3dE}FC
1KoJ;6zejbv;Hop*BSos0hG4@;mUHn6aH)VFe~=$_;J_-1^u*&Y$f~sqG$Y#+~L(Do7b6={?zIJ0x#|&hcvnaUt3Er+H(*;43d!%s}=NKaB4pkinZVNifg|N
iM*y@-e&7M%$Zq0Fl_>EA46GoNq&wOK7rg-<D>-zcHg;*Hc*#sotgbZz1u6uO0i~XO0Lf^Sn~qQ?LL7yJ1bR4%BQ2$hL4E9+bcO|#<yffP{ZhGrN4Rc##q=|
5X@v@^im3rIV6>y8g8UE$c=@BlKKRb3NS)#bqjh{K%!32K7(W3VFRR{+4I7R%|-8`1-2t>1Ir2BLCl_H%2t!pM#*z0`5r4hvh=|fby<`32gd5TDOC*BzlbUo
N@S$x53Mv!anK7AgF&pvyaHT1CASHE--HFlUkTS%X#R5@48~GI-kc@bj=2momv2!!%tGKhoy2ei{6?oT6@u~lOB3$;ha~V2A}!hGo`j&EyGE;Ttw~T8B;eUu
X-l=xezQ{`b#ZTyE{x}z-5Vcb^Dqqt(0Z+E6zQn%fu!vD_?m~~=^P8~KC)_4j3As3Wdax7NEd`>1C{4Mf6~7|Gr9d@hSj{3d>5T^;RXG6`gXw4(gX|ax&fUT
XfzMfcTp~I9N(%Y$9Z|g(g5%w8yDvJc^9=mDHa%gX5A2}5W|)cH@52tb#<4J*$H%M1;<T;Pj!IuA1>abRQ~xlNZQ6P=n{rSQh6WnjudrpuWRR{^gn)3R=w|4
#nsX_X8Y`}`P>)|*oL*iTaDWwkMoYA)jjO|9Rr!AX65$H%9?c-r~VwL>J7H&O{=)|dVcILK>Z-Q&2C^~ydN4Ws()EuLN6r;20LmGiCY33SK7~RnSGS_D&aWi
vmNVILe;26EoG+R@r8+};i^^W$oJZMnO<)0f8m{M6Kdcw#o2SVARm_|GVA#7k$e99Zxp02!v3d>CM=}P%`gm1b1$!<*mvO!JbWmBVdgQIek8l6ehp-+aD($?
-`x+PDG;Xw>FYKHVl)A0e7sh8PTP<a$%L{ry*d1~=lzZsr>mc)Ui~gU05IZBC??zOtW{D1Rkez>MO-Ul<6Pd*Hf6vueKw!f@x8z_G%@KY;jQ1$e>qb^^zaS6
j9#`aYl=}Ygro*>jFhk}(kge__Q}_(6);cRB`|`8;>;M>E55M+Ya37e@WLhm_g9;p5&U<zi{}Py!oGjg=v7gXSrx43Kv0@>8C6CQt<5b-eoDEyfvg{#2SvCX
#m?0SL+?go@wpQU&ua&pX_&)WC+Ynj@ySH|Zgs4efh+^!haeUZOD`?#%oq0X7`%QZ0j)B~bTGkboQ6u!sZ{)+VmIRdxLdv=S|UyXeA}Hg`pFzEW?`^a^^t(H
dsL|asGCM<Ib~dmiw~|9H)3nP3Qy!?@RV4|@hU=N2Q$PjzZnj;V_TXA;glXQO&o4W&fR+%qXyy1ArXVGNMH|}3p2h78Bc~_)g)8devs;n|KGUTGml{b8maQ!
F-}iL2I7x6QD&<dD;kl7V;&?pGLEsJ&K$B_+@T9f$&zOA;TzeS;`o>~W=J+ZC8;4aI^j~Ab0t!y&>!=0zuMqYEKka6nh*<B`t01jD8xs%o|3zq0vnOUpo2CG
ssg~t>$}ereEf*m6`95VC)e7e@6W}wJJv|8!YH(xTLlh~gEBPAfq*;{8#De3vll0W5WO&wS2oh$&!q69=BU5pq>2R7wNl#6W)yeex_N7O%#EKH-IyB{W#1q#
=82~CfSeeeTr_khh1u;=`opAKBJ_;2y!}NJ3Vt|<(tS?6TsXC=G1-55X^S`3hT+@kLEfojW@iNxNUSGomvhLGdxfH;l=wbi(R!`p19q%*>yT>3xCZka=N9=O
Yibm5E&|=rbQ}j<w0O(j*k6-j(z)X@QCA^u#5u{ui&+va#=|_#r3U=`o%d;t&(%Z+{fE)Tb-_aXi9^0hsBLDaBDEsseIb`S6=Fd|Qkn{8*_toggGqw<G2f(F
V|ed8bNuKvnl{E8H1+@x%4_74Ph3yPL|&L46(ITg^J>9jFmnO#F5SK|mi>}gn$%yR?X9v46ht9Q_v)E|%^wN}Gf^pBaO(OSKop0wRg=hv04chiv=qC*n5j>i
g75G)zkPnjUrpP<OM>>B1pC#n`fR+S2cYy!%W4QDQV{vO;I-Sy^|^r}c!*y8s&^LV4fg$zJjPDvm>}q52#`MxoI8fNy0C4<7C=>?)4g@lZ8|kW5tulANzkR2
!MB^Df&z#O=J2)o8_ZGNqJUh3DV1&E8n*v-35P1@-gC^yB!#AAXM0JPocJnd>-w|v`Q{1WDs3Rb^3zm3ph_tj1%j6E1F+yZgDem)U}e#C>{3l$Kx^QdoSvX^
HE`lK56|~TEKOTj-v!e8tAPq&^Kx>uw-a+}0@6S4QFv6K&~9{GFo7HDzXo%FZ<i5dT39{#j<cHLD73#L_2{Q7nncH)t?A|M+w+Js$78Tlix@OhKcmGWhEP#P
M_g!)d6A(jZ8HJtP~pRr2O4egi}+_Q1aeQO^NohShtmD`M==*+i`Q-R$>2&Sc6bGC5s+wlg)KxCT$4GnRS<(WJT3BL?tiQHnm~S6QO$h|sLxIB3JXIOgqM3Z
nT@b1EZ3-tx}q;o)U71gA%L+ZW74=o8gP1bz2_A6X&)!ILiyc|8o`=$p_@JA!l(0?aCb=dQIuG>c@He1A9a<frsG=yPdJooyG#JbzQg%qGU;$X(7#SI9H*=r
Eb2vFPThYx;y#<pzxqTY;ItXyp}k$K?|nW92?rimvHMERs0#>*xXxfSL<&g>XqsVb%haXePl6EQX>T`c8GtBkzg5X+{w1VnLg&g>Q-NY5>@zi&pw?gs2<tRP
3_cq0tm*hxJk!7QtK_X;*O`M<4=8|ju6(5H9>50Hc-lyj+}J!OHM^I8<bocIRb(qGC&|@yw0b?agc!fB?mbpSlA{ES7|9uOmzN31)$k`Q2AMIa-BFG#>+%vT
B2&`q-u#df-ByGt9RfBWlfDL_@7v^tqtV?nX%5dGb}1O0dxDn94UB>YW9=F|e?)fzECJS3E0X`-@1+dvK+0zzzuz;&kZwoW>BNtlslRLZ(YEedx5uO78dV+z
i75-V%(v}rx{LMQw#u<CP(4c}pF|_i&XGO4VAQ+3{6Ju55rW>lPyAmy0NQY_HevwfU)ZBZY*fqCw{UQ^lGNdYihGl_BBXRxz+F8&Y((mEjjA$EkCyOH%A0;?
+Qq?P<tD>bcJ7|~kz-;CEh?lv3|?{koM}pfx;o)|_KKX#`2mxagqHmwM_p)n0eqP|BQ8NE*j@$*hv;`-<=da?AzX?D$vf)~Y=^tE!4q^IPd#_kQkUQ+_(Ox;
v9Y_NXL42{dt72s!4go1i-U<aLW_IkCx@f;!iqgJgPyRXP1|_z1A?diU}E!F<mE<9+--S&dPcW2#AJ@ggNFYGE8pp@5`hC9?Vhpm(Y%w|RDnQ}G~^iIB1p);
K?*hf<cKD43H?u>fkMC+cBb6uE}?|0rGleFA1^4UDsXlV?352L#J$Jr=K3AJ%FNo+)U4dSmWW|Nk@g3zyuKiu9S#|oyIxM`(qT_DX0vH3*K>>yD5M}>kolt`
$mTA5oD85I3=GMk0bo5SfwNhd0nJ%8@fEG!eqq;t{Gm-AKXn0YC+&~l7(7{3_y)Rm9)k?SBKn-|p7vsLL!54%=g7a+OJN2U$bpBWx7rB|d+OQ*fr;%MZ(I6f
CL(!Ruz=!wY@*v;bKIau_x5(!#lH>PH@LS<^Cgx{&^X!0p6V27sK92-b5md1-j#?5-vu`d<~wV7+svl9W6X~W@BM6fRvs5PXS)QfNQW)7V8v>!hiEwH189%!
`BHC!U&7+fFHTqKfjHhek0Q3ThM8)JT_im}WD-U4Hd^B&OdGeoT>>{JxPk(Ui-Y%eELS=jO<3$ty|yR6$rVEkiaymfEsMa&j&qhgdZQjrc!xby_WCR3TrojY
_we6}@5+Qnag4+&OZ8kIsr3JI(B+#~rPA${{p1&WI4)qec~Vqz*3wbs@pJG9$0H@rRkh}pR_G?VqllEa=5SuZbKYRV$-HY4VVAc{l>^d6bP+5N!zi|1t?Wf8
h46(o?v#jvh@>H+hnuo_@l-W)Mo7nvw?au`h$Mc1+h?#{>aY7ea|E*9scjr++N1$3&|?$(Fw&3~RniK-Tl(*Fi5Md#@+B({)QU^mOF@iOvDvOm++$M)M}VQs
I0ZjX7^9hoxZi{D+p$zHeA?1l^!$C+DH{Hrd08+Mvr#YAKiYeh8j7RPdrB8;ry%dW&NId>%u;5On6zAd;TJFcpdO2fGO+#WGPJVu;!jU$Sm{R~wHc`x?*xv>
)Jf7ay_!A3o=8=)^*10mtt&G;uMCUB{PSDz$OQ4nBIE!pPcA=J>C?A0DQ?ET<o%N(?2Hd40uI7EeitzMh?m)a4P<LMqcwYxZIK+5vld91zc(88pWG|Z4=gnY
@97qtz4%W<fsb-;xFFOy1H?FE;w&DDxM|eiD`53w2j=V@Bbu-~R22S5*Qam@+x@1f1d;%fgY!t0O?v9>5ud279^i`!IpChEJCTAt-U-K(qkO6aAE9mt>7JHL
LS{38<tm@1h<*GIryOJ)C`@=;3%(sY)!BzBBmEvNFN_M0rl~MxWirx6pzz=}{otaS@=H<I?uJiu>=@6$Sm1goc(gj%&}S2EX>LQH^3CQ{_{>v_RYIw(FEOF5
XvvUfIHv%%B}ok&2XA-bVPo3&2iYri`*7Ryq0<k3NW9YsMNMyP!TxpS9yb9Td!-8mzz83NZf@h-dO4atW{pPLm<G%m<N#5kAM_i7-q16WAIQlE7Rf{1N6729
c}KS3wvyU?;({4)siIMV3OQhOlQ7)%dbK|RElSy^a2EI&Zn)UU5}|OnlFn&aC~4j^lsLaWP3viFrBpBA#VEvIPpHoSiG?F>6B@8w>!YiIVc)mcj+VC1otJzr
mem1=sI$OQlxTtHaerviNunTS1#Xwhk*X~*W8$w4{{q2!i!a+AN78ow9eWgR{C`)O#@NOJ`tB3_kIi0|NrgCmQq)TZQ-Cw_rFbJct->T0x_rZ=qPpMg{T>qt
oqSzD%vZeTD$T@O7AnhM3PXKD6ZYO52-<d8cc^)H+I?96p}ueLZ9r$ZugMZJ5@u4#Qbf^)>lxHlpH&$fc%}wvP*pLunTV{wE^I%h&1^tg@@x5tU>&J_M!eNN
uD^ZbNx!&Pll?|}igX1<hQBMP;`QoAKx;H}2g3WI3KRKFQ^zAD!I*_LA8Wh4HUA}6O=7R2-|~GN8Cb53ytJ>`Lmk3ntU9e7-o2N=H|^-QCvkT(27M3MTVeWZ
{G4&bfundubAsbM<2!V>gU>n%6q5ln_?P9wi$m1m#I4&5QWLW>u<8q*QfyR7(0&ucgVh7d9gequ<Fj^)QC%uVfJrkeZS*4GZ$SkH)N`x}uFdyoAMj-h;{W7E
0zvv)Z4&XQHP);gt>do)Evd%Ol!EW|(=xSYb^HIe7oBzfPXsK9bbahj7TirmSXo!^d<{JjkJ9YL$B<L>FWZ%p1F)xHo6kYFC{*TaH-M^kEfJ=La$;AHn!Lre
f4s2JVE*J@q=-8Dc5SO8s4gx1E3*&WL)N+VLPfF{fRg6i&!&;6l@hrHLBED&nU_09<3Mr*hj^UWb$Fr83%gx?Io)H(x29m9H0mGW3x<ke!56cO*rr&`-z&9)
9xv&ffudq=jpeR-dyIoSU-RA2%n%c|kg$^SFp3X%5n4oU4y}1=r8{{4hsF`t954d1H@Oemw7p*%9M~-{pWa7mOj%AgA7qnqB|`W-*&xggQ5K&_dKDC?W8IzQ
^}>*rl_QjBgAlD$(YqF(N$N>?`}G)(^B9>FOP7EN^L>*%eA8lL?!+xHcob+@bc!!@Aw-<D9S&%PJgbqU27<L#J(_)wl~r#i_vz6Sbr;x%Tg-@z?^cW@o4L!a
Z2XgI4goaV%7PL;>a$aqVkP15Vy;nsJIlvAwSm7kEw&V&>jdVe8_xR^J|~FzL0W=uV8Zce{Z9N`Aq}Y|cBt}H-T8#oD|f97=kj{we5a1j>nAO+b(KNxuoxZX
f5m1q!d<Gs6Llo)HVY2Kv0!xEZ(!x<CN$G8J9v139c)AxlRc4Yr$xsmBTS{GbFjR7F3Mu|aqNPN;HZB-Jy>O#<fz*7Qb|??_0pZ4#7eJ*sDpIwqKXOO;f$jF
71V?WFo{`#iS!&g*hK5c^NYGIBT?JKt36a~C+?_OFCfsIk0JMVLJ-Uqj`U6CjJnwQ5S&N<f?ci#g)N1Cb$NEzTwy7#TOuVy<PW}l<8i8!$u^JPV#Wv19<|$P
Y6Cm_^2v+^D|5VMer;{7H+Slw_de~WkX-_nJfim~y}>BH-RCq|IbR-2inw^nrNr2rp+%a~J#ktr@%Sa9Un<o?-+l5+IR5$c@>chnM3wfHaH_#?)47OzBx^QA
SlOyA=>7_Nhs_Kf%#L$Jh^=RNMzRDv>1bb!<LO>V%oQVwfs#X&o(3<t!bmfCU;mbGMI{oK(GhdLe}rtBsmUA3?X}*d$HUCE4iE!k)eChknvdCFS*M3tt6vVV
HEC6upu*Y%c(c3Ofnt*N`+kMyz6pUa><tCZ0C=_?DrAjh2}MSf`(#9K{Fo<xz_3=u<|nH)hRJ|l>H5|$O&-wPtOv_*vfyFA-!4f8Tm8TWu!i0liplQfj>1@f
u~qI>5IW5|0g$v1;Cqc(uCOrltdG3n4UIo3@>Chqc6^Pv|H+)RWxYhLu+83T0eu5ZO03a2#v=2xOZ$!6KPV$iK4%d9F$SqpX5#El2lbsruK!SmU{=E6G^aa1
V+r)|69zx?QdR`hvPnEGZR!t-ux=2;lXqj=fakzQSJ5J5FGn=^XiB$U3g4zK;^3>*zcrv08GI_Uh!w*c26tm1?b<AMiQYtcF=pA=4C_A8vsqJ6>leY^ZGzrH
zVfVGR!cAS3YcAbK6wL&u>9dp=#s<ItbBkWrk@#XN)Ewg+TT9AoW7d|ttpcu2^h2-pjq(WEDGMZez>pvE`H{tcj}n{e21gN3Qm#S$5qoS$633)T;_TwYZz)$
GF-fHRWMXA>j3;~=xXK{m=LgoXc)!H$#=zktueG^QxyB1`IaSr;W<D@YT~TMMke>P|4Kq6L}-r$@8_TyZuE#!wvTdUG(i>nr<~K!({@xInxbZ67~60-Ijot}
$u;FmHyqS^H+|{MvTD%lsP}#f(Nq4U3B55Wj(_zNS9)0f_oM|J=T1KmX)STk@G+BEq<*=dj;0NIts3Vdq^7NKdtaE5+(=z7$HYb|0ux<kF;n^?)>UUAN69E2
(L6s=sT3FYpeQe4qrL;&beBuG%}@v@OdyCwK)}GsM@`IzEUSMy2HDSEBF&uHX~PvZRR$ufJPQZ459H}ylygj_qLapJz$_8z62fVyc&H0hFksLOR(E+aFE2s(
=_APF2>Sb|;rO6=&XFfZOjTrH*Hk^n-HkRAimXY1+qhm~kvBlngm`ld@P4FeS~=JGU_`_NEddgccu;X=h0yMkbWDU%v)?-0XF=NRX94B+X-Qr6@)l84nkN$6
wvHbE)@sonpvFte^^4>joNH}f)4zpT*+tcc8$MuTAbQeRRKvFN#@0VS$MVU8r}c|q)-n}NpQB+yTFJTx(h**$*t~AMibvmU$6w!(fRj=wcqOTL)H7IFSL%HO
y1|BagW)ZAHTL!R0wuV5UH1gunP#K&;q*ShV~aD4-~j=>IPnjc$%<Ovxr|8&G?%cl2!@Z9Hqoe8Zo2{m*qHFMVfrC6+e)mIr{|j#`KeUcgr*tQJ%nel!M{?9
2QF3Uq09V$D>OmPQDBRj;T@^ugAX6k=g|__#b+GJXQ)^8THbRMHj#zVs?B@#eE>Q%FkGa!e9%Jpo2?YI1IYX&4K351&lflj0WP~<iN|vjFg*OK^LkUZ_NQ~h
`?ZJgflPHM533Xxoct{wTt3ApUp$I035y@%GcLst77&`Z1^opaG@Q<a8%ueooohvS6MS}|oU}@~hRM?!+yBg3X$35EODr;lu0s<+O!^@6QOMMLpB|c^DkvVP
Fb=`dIRvh~7>#J;>b$!e8VYPWz?=%H;>B)#q!6<sh6>;5RcQ(cQ@U-|23O)X4@bO+v^seFPf5^`sQ&BbKw>wOG}7!K;t%q14F0~dt(^_t=CY{E#b6s}I?$K1
fvv(!Ny%qSfKuXaaFyTX4lBcyrr+26DQ^bQf0L|~a7?pARHsy$^nwsx@u%a)_ei&f0BRUVv+`W#{t7MW*JXZxH}>U1?w>UVB9-=wYY9issfGFB`OJH$u1T)G
nQN$gH#J!6*3H=?l)Wy$c_7I!pL^jp!oV*%AzWB|%52|r?9V3D4W970WHo8YS-E3#i5xYC6n*b|{v8kRW9+#P8i+h0`jkJ=MdN(Gg`E?psz<MzM+F=GyR2WX
p@<Ejwc;+d@*Z?_*S!B@*OzkrNj8M)An5=n;sB=%8m#4Jw5Ns3Hc?vC0?R|Y*KDWK`Id<l7VqE1W)~eg8T)@k&G03)L_|oaee@d%`IENR2<86Z?=hEp-xKes
3CN+J2d*WeE{i^!6wmRGu3E|!4gi2Mh2Aho)Xz|-Rk-w+<3<?ilQfyVA>&|Tm<xL4jC(lKbC@9$;z($n8`B39Z11%@$81}<RH&vgjfmAukfFh<gSgw<ax5c*
oi?8uo69lUg($`LCZSn(WCahvav`Es*`a7jGrz$eX$%Zhw_xkFT66xV3q}NhV-&ZpVB}cRO}u_d<-}L!63@_#xWnqsR2BV5SlFEINP2hM){gOBCvwG!%wZ@V
6JzzHSbdf-0jFR~v9Vo4(X$yVjHRJF!GXf}Uj75$MYTGp2U`%R6r}xF%N#Pt@j@k%SpW!%y9%Q?i$iELkV~ZsTY#<j=yyu1k3za*C(sFfm$~DpEy_%**%a+}
6dn6N@<9hFFl0|?|H+;+O~+qbG$q^%Q;5`{Mm){;7t13C%yXATT3e%3N%H?@M}UZAgWx$;C8f_iemOT1GwzEhogCHag)P6pl;Fuo(uMIsWwAgk)%O+o1pwiD
Om=@CO|b5Ia-!6u6EY)ce-VijIWYDPGVf<5jEk#8gtp^)A>BJdAzb^vxK1JOX?(Q^XUvjM*nvOdl4i%<HqoAQl|HI8juh+qni!h${9<2Lk!D@zO3~?SXHPp6
j~y=G{+TntO7@-P!NR(WD?eo_$rz+S+$ft;7CBaJ#8%fFKTSM^-X?s;N<{S}za9X2pM$hP))0xPwu6Oo2smB)RUUB4JmA30dKWC(?9;D-pq8(`G1gfilsT40
94W>lZ}CJhc~@g97Qss@RyoXhnbOIaB{{2I)M89I<48}Dx_IX1##=d2ELD*DASrT{jOzeg;)45;&LnL~7d|6D+YcDOgV~EWv`Ly-+Hh$=ivQiD6xw_=>;xQ5
d0KfY-z!2^e$AdU6Z=X@TQlx6r3ca-#iI+rt5^W#Tvxf;Xc`WywojFTf|5IU09mB^O<mVqOI^GN<mwXY`T<DIEul*_>db&ye+CDTd@05PZUIhoB$t%nLb9QC
0OZ(+;z1@8D%B(NaiBrU(td^2i_OJ8uot+p#<k7)KceG7nYD-N=tU|30*N`v%xOWZz@eb+(RxFIs}QFWv6YN)yq_*vs*+TvsEQS;Y-h7p%!dk{@zpcdHGV5W
>lv<oiag>^GA?Lwqr7Ex4kdMT7?vuM!2H$OFbWtWwXf`3^BVV*7yVy~OKZDAfV&f(ZoBt7x)-VuoY-b8;%w3Yf)Do|bVh!+(o1Y2oUlZ8fL#Cv&%M3RTxxSX
awN@Q>hEou#O&No|C)XY51bq<R@3-y$DbfSTw{wKvoY7;ocr^fy*&&v-+>v1cy6Ais;BI7;DvnYG6x#rQv{)%EwOPz@ZOQ!dNuf}VeA*Y4<5&`Sz9FTdf9le
5ghgv<;3A5cDf8WABLQ;+-HRBb|QrF5xM+ehMnaXir)2Uo|b(&r$3xYlX4nd-yLwA&Au)7@m?j8XVDWrCS|G2Ju4PEVf5Q@zrkx(|NJ?DiX?`iY?Z#CpO1~%
B4A6Jc<1zx@zc7=%Fk+8<F_bbuicZARnINViU|s_A3l6VJF0DysN?<PK3(e2c?+ujN0$N8KJP$N{LX~czhIjc`?Cfe<9THhK4?Y^ixqzL+_p3~D7Z*OP!$v*
?L)A8KGu<Q!vz7CsxK5Q;8VezRPk565<vJTerR1N@@-{<O>^42>RGhy#bPL{hK&ktUZpY&t>BfW(5;mT%w>>P*`M78S#C~=X7|<L&xzrg@9L9ww~1?Rmq3VD
3uo_e=eIr65&$Ko%NJFsJ3&Fm_vZuqrK~0y*0F&AkNAS%lTt%D+o{RS`u+~Z+a+J=bVoiZm~SJ~aR1>IeTkMSZnfH1a$Daps{d=8EN}Nr$5n!}2ExsG4A}fx
W<!pHxO3{8mM+58Nf$qIDdV{8L!=_07eH+4lrqwD%a)%jOncTuv%)gRavO8WKeqR5!S08e3uv}gOe`0fOT1IM0$8HS*my^OvlB8LpMu$?ql57+Ff5i-REvk=
7A(B{N~1Yj+VqJ;wYK`GGE|xCq%tu<H3c5+HDc>vaTbFh{b=dL7tj27M6F?3;10o}_Uf$^Cahcx1{ZwaE!ZsprRM#(GN`=+CDd+3WPTDqfgyPbl;WzYof>L!
hRUu6>i%>oAaw5q3))~PrZ6zePee|vjuIe{QYCx88<(_7=NP&FLnTT%#5((tpa%B7YB3-h4C$!~Yii|rZ)}!{UyuP2!b*3U@Ix%NdDH|T-)S<U(cmIoW;P%}
4}rf_Cvs@z(32dsb+xQQo&h(iREs@QQYSj2NtU(VF;&kTP>so1e1(kt=SwuXLH3Xpso0I-C$hA+Dq-*kI|oaTJSEpsv3mw5rXSrFYrNO_RJ8yh0Pg~IfBu+C
oDjfr*aV~FqH6sV2a;)Dq!5Vgb1f+EAqCVEYj3Y>MMm9<V0pBC>E)-n2=mQlbDlvt@>uWXNb5D08Y4i_y3kBoiHmM`I@H3hOpn^nq@FuzuYgaOx!IY~<Eg@A
1qh*$WeJkdYepvL_X6y7W*=*DeyAM~9F}mCL*K^19+X!pLYSBxj-9*eho@UrOi6mWPtQ{m*DWz~GEBRMF+a2r#@*mFLaU1cM@a<0_1@jfi-+rP-To-wKy+ez
)l_PHehT9&u@IW(q&^`ELIRHAXa6CbS<xtTJaYpQIvt5nAW_p`8Cr3FDm`kY!PosdCb#~%DR}&4exWrF5M&%lPXBvUH!#HlQs-Q~>y~`IyX>akg2gbh5Wf7v
EkpAOQU2o=R-jcj&ephS?=ky6>QL-GM=l1lQRGbj+Qk`V!Cr!giS=AbLfHZ6t%l_eBB2=q*diXAdO84=ARK8&$4oDiQy-8SY8$=a-J^(itjA4Uy_8fURycv}
?Nd{O<Z%Y{sPzOrfpRVHqR7eArk@}UCf4~HO3Y(P_pA(_fmJBXkOmK35Aa*dO&4aAhWtNEtARtcMRvrr?>Eje9mu+ln`(b>_dVZ%NBBZV{pQeDx`7lK)cD8%
>{dD6^}Db#>+BJ;_EZII(T;b$knHitXIYYnD1h3ze4`h~)97t0z6EwVwB>U58wzwQxnRai30+jTZt8?rgUQtxBVYRAACfsMbA_fk<BUj+9JnuyBNaSZ^C*}%
fiziAjQ3PT!y=8+@dhu(NZ4XTBu?(fJc_acK^D?XUj6u^;^`p*<S^Uf2^gt-so6JLTjT#`N8bB`*aZ|ZulohVlF;6z6;7J-io}Eag%)>Tml9;>6fqg_%p{9P
!{A2p8B3>}N2AA*9>m_DND*d=o-tYkj6?k?*HKzrOsCBH$`CAbV!@9kv~!;941!@4BH%T+ylMcMlC9lgYL~Wfa3PwF@wJ-G)T@!1D<{aogGHVVLK@k^p*@#S
)Nk3RPwgiJGs47FJuXxEN4@zE!K88H(u_zz32>5GiF*HlW1k8$+Zt4Q1D<7^y<qyLi-sfzg}G#n&i$ZKhH*3FsZ@aM`{^f~fWo(9`kPhycgcWpV7y|m(jKp?
x(wbSDBDxQG);^};pOUe=04Ui+OVPa>hXsfuy$|Qsvd<~?5aOdO^4?p;TiAU?$<ulVsDw5x9s?aAr77eG#xh0y0HE7Hj4_gl(>jkC8Bh5BNwJfDwmCZZ+wir
r`by8NH(!(jXjAiAN3fG8?~W0MDM1v-E5h+rvx$~?AvCV1hpJS`hzbC&Sw-Z7Xi>!jgwS3fO$ydM2hgqh?fsWi$DxrsY?AlOjCXy#aUW#(oawP35cT9>xyrZ
KJfbOm$3BKeT(qo#a(~;2VG?&MsMqG;y-6pJ(H+r=x!o}@T@{ajgL3Mpas6VRQUd6f+1Vg5HxWO>xBg#Y;{C7nF4Jjw6ff;-QcECc=)TdR5F7%UPjd;^v^^{
D#7qGfoq|SKN1K}JENK#L%4$V_(<69*TDL;*N?2MyMm}{HTB8dds5=Wrm!I4?s%*8IPrKsxO6Gd1Ru9NErR$wrc_B^xm|9Kv!`2wgWdn#$)a304yfy*{Z`pq
ZKk@np+2iC+Dc>fvE?iVMGjarYxiE!Elz;(wTtpH?lIce%H#cCg|N^l{YzPIHU~f+{52E+R(QN6rvLP<ks`3(*MqV~D>Lz|J?6py_w15r@PERS>kUPwekoU?
I2n~~->H^DX)$Tt$zvdVj)8z=^9{+NR?9kb+`dzIH2HP+_=32wemNh5d7`G@OUKexlz(J?fQ$q%pcoy0F0%%AM415g0gK^23~nvWu3Qw+jcWS8P99i}+wO7e
aJWeEl<B`gyE@cHQ75;RiVA8OCylvg(HemdUv5wIcv9hqR4IF!Wikoj4-lCcM#s~5RIKHLgHVYye`2`b8tCTFZwSfGH<L=rC|8%^lnzJ_&(qDQrfXD5x>=cb
Gzo%gKT{ESuV*j@>Q~cxM%3h<b<@S9QuCLz<pu}@(8Z~d><ahD8CDz*)!$%HiR0lICC5Jc06=HECME^*ksNAT<o&|g`>1g8Y_|wllldG{Ty4}I1{gigpkxeQ
3{OxzWL(HWf~-YX*g$zHT#H~>!Tvq&#aFpieyk=(qK<;&Q3dPh4ueHpCOGckQko*BFJN-rUEO@MbNym^bJd`L)vCD^K>G}n^DwGsi&$nnx@bgn=0`nSzaClr
7r|Vj8rfzh?RWqyThk!n5{$3AojCr131FFYzZm<;q$IVJR60`Cas}F1n}lJ8b*PKH=#VHK7q=hq{=S#1u<0w6*`j#K!a+9g+u*=bXgJnFg;m71fW1R{pIL$i
H*kuQNhUTW=p(8U0>EF9CNNAaLL8-*Z(=L>Z{ZdWS`StXW9}gcI@unKnT)@Bt|$m~Nl{~ByI!cvL0%<^qLDY(_X%-95nhH}nu8j*&9RQNtXr;lVr<#kaa7s8
D6uswT8Hh+wgWd67R%wi#VU}uCX_8#^0|Df<7Q;QlA}9gIsni@uftpl+mVGGQ3sYpR$S%{8O$9LElMjGFX7coxW9Z3AV-PbRwtZ`1*F?VMFxVY>>32{2{;Ob
VOvH7xMJI}yAN5cv*=2zDPuriO;DjjJQ^;K1Gd)Khs3<ikzOf(+H<M-{7M5Fg3O3TZQ2Kpg*Af$0Fv#huU#zmi)fC5p>P)g4F@!QOONez0P8ol&p~LqgmZ1y
=yU>AQ#fM;sRVQFckPj5UX+pO#&s&yjw4}5tH9!b%(4h9F69YvkK|{uDft}zB`Eir1(fWy)G3taqUMWgQm4;yOR9j~mzZJ;W(xoZA-!+}(05Wy4S*}7gl{7f
*iSxX6DODAU-Y(z${8TF)lq&Lg2#uC<$gs9Vd+&zDcTJhX^h^B9wuz!tc6hSLpURc=Bd*RLOkh^RImQvi>gC|q)~>;xnBamk=iGS@bIY=zO##rvomIlB*$)l
(9)}y#)+RjP=mlUV&6iW*a6Pn8kGV>n$ZQeR)3}A@DrJ}{k6l*B>YnE#;3)jCDv)A(@_1p1?aMBtLXJ35t+?dj=kE2bX4dq(PN-`(hPMokqqVkp#P#72UdnU
D+gQ;p4?XbMWvqe>0q2KVi0ZI_1TSUIa;g-iPm`}&f4JLUo7kM6(*12T<rFo9>|&~B!tGWL>B>TDg9U&fWT7xJcUu#S1Uin<kDlXsn8-oN&(yWT_0AZnLUc1
#!SX+5dP?AZH~kuoZh74;`Zta%eG3xgn_l<dTj4;RQBVLrTBGlOjUUhhR_qOU3ohI3rgVJZId_+>J(}GP?RoDbnSzHs%WCFymFLUY3(+t#7)5W(YSvFUfSmo
Msj8|Q9Vm4bpnWZq35!?K|d&hKA1r$$Cs$~fgH;%?R_sO`6mqwHL*>apaOz`iom<HvG1Kq=%juVdUFX-(B-;askj2{MO(ML!d}<R$Cl!U#Kb(L|2hhxH$=K5
wFqL4Xf_Lxq*E?mR2y&~DS(<%I5~oTm?jG~i#eQ#3Oqy*s;2orP2&OGK66TPiHkmJ!=26OJA&eWuxX?nuqKZlf~7~~Uk^M9@UyOS%L_ODMm_^Ff@WPQJb2ih
kHls0QiTj*Z7KuCL>H2>J^%20myJPl$JB9NN4x)B^iubxqVYHUa@R+L%B*f!eUa15mI+y{{DkB?bc*ZGUjuu~J>iIMk)OSH&XpcqzHf6d5@?X{pJc#g=vJ6o
(N0)*6Mo^JP&6nw2GBh5kd><jaQPi_xkrO?36*38DvZ@AgIAt12Mrcx&g0m~g4(f_3K8?cb5sSCiNx>2%%S4b$NlzApQLnr#uOy*YgR@!SWYh*sFOOJYEJkD
RQmCc!8abeL2}xUXA2T~EDNyq{OP`i14(m+5`f>v>cCs~eOGaHrC_@&zsn~({f}eS&H^I#=+n>dX?bkqf7mTRmX45$3wo|(5m?h9q$cWU=a55Hn_lxdE)F0Q
dvsh}O(3i3Xg^pi%s8DQFbb|wlqp%HK(dLGED$ujC}TD6_w|_rW*h~{cRLz9)xQ3r=hu7dU;XAM2j_1sK1&tDP-OC)c9Seo@FT|hc{QF<m7hHAm1#}$YC1yn
rrz*1Jpd*lDv?mYuSx3@87V4tJV=_s>R{h3GC%KYrjpi$?Y&u=i(C?55vz2jKBRcKk3y51Z%9|c;L;sp(V=^QP=4ko;t0YRPx5jAa7}J-nVdSG^_q?t;D{i+
^R<{)vI`8~N`6xUq-_N;1y*MOtC&9dmnRbdC{Tn5>xbBgLzllc`5#suXX@aUgiUrY*RCZ!odd32#XRPyf}oFliuEWzltC&ZPyk0Q`>Odj!H2qWF_i$tM1TiK
vYoTE-vss!qr=b1K>jwkfl!#athgU&vT1qn%A0l~tiCt;l!T}z9t#z{b|mC;%bOBYpza03hCjNMdwv<a0%o1m0YYqqvKkD&5Z>fc)LwBFl?3l*b9X(1#pQuy
iEMw1r}PYOyG^(II{^DyF>|C?pedXahPgthChkR-@(9xpM*`lbUf#|1vxw#9cPeYjSNZq`iUO>nVAM>S#oZg_*>5QvM#5qJq>UO9M?>!4J@Mv8@fNM>Z4s&z
OpAN0`5%dTb}G6<_-IATcm{5~tm%D~pmF$JZxD=nhmG5opci4(h{T%A0kGk6pkjmJT-Hm?u>-_#Z&#P$BNZXqeR0xy(46t&%q^5{!ja?}`W@EUelk;UP>AI_
G6mpu>=2W#`6#6W=?iZ<H+}P`=u~61Wk7JUrq``VlEL%!ifH8uz-2&D5F7b{5&9=oIRVQ{Q<%OL&?n|ZBcA;$j0nc}<4v(EU#OHMrGPV>d8F~1xwPM?GN}-O
Rw0qgLm&cQz5hExeIm6PQNrfPtD^iWLb^hTTEeaOa`a;;M<e~JnIPnB-Ndl;ML9CP5BuWfF;rby0bIm2@ZpcTnB;Xxf(Q#$d+EaHGt)@=bC#?9jzA=tTK!PN
m6_h=8>8z;%8QkArzap>QChFMr$-W-%p&|`XU8%nAgzqkklG6>q?FQ#y&(zK&z^}|;k3LR&a?2u>C{u7_bm*2jEO;ULWp2lCqKhkf*tlf#vSU_4wy9-k2+*%
U3OqVI00}aS&PurEq#_WqK4O-By<lh=C1<T$EN4sPqk^J5mfiVJ%RWJ%g@mN=w#1i)ssf3K+T5y?Ixwzy0i)<<XTyFxYlFN+cBZRJ4$%WFa%fY%|LBiN36N?
=W~a$g8y>$Y|M@@xE4(lyrb!%E|+%#c<QV{3i<T>P^1zVjh=jr`wPc`isQX|bT9;x*k=%%i`HU7%B53EUn02K^Dcc8SVF2B0$c)Az!hGzk*u4msHGZ;CKAZs
+Q~A%sW<|}nB!+kvMj4QR}rl}g-<(t6VMXQ75#@(t<B=+Q}j*o-U6)$6`%j@=3Q&?zXVrsr^0(84<hEL{W!2;W*PK~$~B@&-eRuIJLXMXp>lp$!w?N(@l0J7
78L5rqzeu-)@r5T(+T3y&*+K8&EY`cWiAjw&U<r4Pw>0jtFZTFI)1&xHDRt7l+4rD<Q*5u{&%hMJ=rYX<{*>AikM>qM@7<5FhtS#Pi=qVja@rr904W<ys5TG
dIUh)7j;^T=mKS(DK=1UIp)%<NZG+{sOKLl7mM}f%?Y(Bt0pCqwDpt;QbJMmh+Inm4bP0E#qgmF{$;8EUrbGsj<!ei0`&l`_B3D|erUkRc~|EEr^SS?E3WX;
Zbwb&a<9JbC0$H!tMmg*`Od*9_^5&q;aYO<@vy9}iUAQhvLck6v&-yVsEV4toY6Xwq~xRjg6LkvJ-BwHnoB2UfagiHXIf;u3`5*pL}k#J0T0)dJ554M9-2Ww
Gz6?LLdQLfm-IAedrjMK#@lJX&{=ZfP2C=EEqHDhUURtD*Dbay`k$Uf>XI_dlF{nMM1@(EtEuS<T=;RwvbqneNXDHq{Lm-iW}^ZdmE#gs<A<r9u_Ay<+D$?U
ket0%MND7QGH@Y$kVR#$*|8Zn`zqrPg5B|x)@zTXygW7;3bonS?<;Oea{_T1-XdGW5{(>-7nxfb#91+vI>h1rgi%O+G#L!lD-Ot674negaa`7}S>VvI%l;cd
ML69KLNlAeq0E$vQP%eemN+9qUdt2|CXUgHw1r*@=1FSMJ%H@@#@EAaLl!8EB{#c?ZSr;O5*aoNac09%%vxQgHM_!*4%oZK5A>F8!hNK2B34G&Tx);dR4Z9|
+}%G3DWg3hgqWe*)m~Jd;*xnt#HOvekt_#Pa7hh%`oRECc{LwoXpuB4dh!dDBad>FKW{Nl%|(~;jfzFolee%EPg%Ks-$;xUrJ+bUV@Pfc-C?QXGRA<zc!CGc
m(}y%z6Kr7g!xt{%OXoer7f+C(#1jdOoc+wwjW&HZ=HAEksMDPM%#`eWNlT~-o+ffS9p399btkF8t9g;?SnBmuWCmmho%!(DKnm8z=6`wVAt()gP-4S>(HPh
1ZO$oN8n(bp}qd#xrx5a8MNnr;l&a?FjZZS6_Z_ap{>TG(jttLbl%n-i1C=lw*qPecQ!=_f<k%k$Miq0(&32zVyEnls8q`Q^UNTdeLiXBh6T)J323fdOJP7z
z(cjs8md_5+^#n%S9F>BJ7Fj<?vZ%XPIg#?Rx?fsG9H5vYP{=qX|kD%rWv)N_|#1|yB7{&2R<gVQQ&_M%8IYxOyN<<U%_&IR~ZpIirv%m0OlpveqKi&gKQ!&
1@#k2vQ1A_b|kk9XGO6yt6%hjOjxrBISTNDYl_e<?H%96F5~$p5iK_n#NeM6i9Td>U!0nHyA%HiMUDtqF?2fyQeDb%@kL-lXn~r24d3e~cfi1?m_ME}W)R@e
A{<WxLX@zc3JifkAm%_0*D5Xi7iw}ajNCfM_|1cXFp{$FQc&0*xaV&P&o0bACk}DqePFaTkm5;5`}C3R;xHC#X}TL-xmie!2W^L}EEi+|ionpOO}~_29UWbs
F8f5II8v%)9ltrUXlF?W$tY{-=|;P2`S=A*ff$On5>bAWNj-V-PNh#PgV5xR*0MY*dakIPsk7+^XtJ!q7I<$#&zKt1ok1k#<UZl3{g0!QVH$Lt)7wE5H@D$<
#@W-O&e=>(c3vJHirC=~^!$uJ%=UpJ84;}7;p)O=6o<RPAQ0U}&+RD)i9sO0e_S8$Xc2b5Q4Gbo>c4PHe2rr^{mqVmX%2c%9dA8?C5@n+@n)x!_wb4y%1SkF
Z$t;^EZK7~4P9oVH|PLlI5M(mQ=*3D`W}Kcr?{dNVps6N84JSr)Y<3?|Es$AOb}C-r^Xo8aV40Ul)mp{9CWvS5l(siowTYL@cX4VZI8yc{27!Rr-eGe%3E+2
VN%o<yG~T#JTV8}ifwld5dZ3aj~2d@Xc}<GfYkXIZ-QV<%J-(zds4yle&Z>yD98%y6wP%vu*2h&kw#w&{aD1o0kdM=#wVSdPD$3fGU#B;8mk4qc?T6CWg+OP
l8D&&TAWFLBD5I`(P1<*2}3c6mDfke{zY#JPJd6np?jx8m74v1TWwi&Rt`K}n9-Jm=|T$=uRsB9D4;fw0`2^&8Zh7vxR+`cBXxs){f7q<QN5cs7^ib)I6-7q
h{c@sy6wi?UVVsf%t0{$uC2p>Fok{xZNx$q@<PdO&-r)Y4y<>qw8ZJJ!SYii7JwFT3tashUI)QqAaE_ip1uP5yP}Z(^*X?!+MuNQi&g(bSK6)OYTU4FJgh;S
2!TJ$h^5QM^ilNLVHOoD1B=R{`?npRBPje~fyf0yjq{n&hUzmGjDCNq+vCEqKxU(a7T+~c1HMk#DziRot7~9GzaVKo|BxQRf@X>H@G7PIX>C7oqsVK|b#U&8
x{HorSBoq;w*!+WOtkH=f^VjCEUzK-yT52@Z1_utNW5JL3nKiQJQ-KBJBjc%^81DYb(+r_67quvE~hPlA}EW*D|!DTM1&g*qgO?h#6oQc>t4QsI2V$4hmY&v
k8xs$Z<hYf=GH2Mq8t{5c7C_bT`&`18*W$-6aoh35!8ELT2_c-lYj386w&KMMKbPm4EUUK^*A#MC2!3$^8#5v!2!&G%vq|S$%%vDpH7SQ6z1r!N~CbJtQ(2E
ea0k>FWMfPfLa%;drrlv2#|Q&4-HeRy$JMb<m1yLNl}h(9p~eRU7rW%`%C2g25M}SD##%zEs}zpTGRysi#p0FX4PH+%?YXgY?4ZT$mamfV{NmVGrOE)%6!I$
J*mUzp-(w_acy2(hp5Lez41_;%2vw?UMwGr9KS4Z$T}_y$}_w6e6^_=_U^_(;z#1Q4A@!HeTi$UgcaIU53=ol1=n@H@6ZcmgP0)_*BDf<8nW68@*Glik9JGz
Bc=Me^ZV%kauak+0rT)dmXX}g9kw~eRoiLOkV)Ub%sAy06Z;$nh3k4_n#}140?lj0<%hcV8qF8c%;x{}{ahw;E8_<|@qjq@`Py1ZCh$C*kcM4Qdu>l!<L;f(
`%JWK;%gxMmZ2j$GXK*9L-bN@e1)*Y&2QG@d#0_o?^t~^yr9yGNwG?(vh}Wn0t;23^1h`~#dybHXv(;Q=@So1Jr3>t4%0?mLo$TH{E^0Nc#~q<0_Z6YiE4uB
)>yHN5$Yp=T}oDoDnwNystMR6^S|>)uceN^`0p)%Hu$osY`DWj8p>y5MGdt5^})h_;ZH={??EtPOr7|Jq+NtU!|#ZG04vuvd&Kmt!@L?Zw)@l4KVu{IQ>TPI
WGQUqrm<=wD1~Y7TA%&Y*qlfrND@7}fc<5`QU#_kIbm)x@*kEUYdoo#G*o;?+F?dyI?m$C%Mi|1l^jNH`tC;@g9h+h)A-Ra%jXuxN#lXTGu^@<KmOh3W0>@Y
6S(pEKj+xJm4<r1TG`BpAht;4Mh$f9w!ZrP1nB_f>mV9vqjktYAheX4;zU1-sb0VR4HAO9Kzp{i@y|k<8hi#OJxleZ8j;>DEUQ8}9xcd3uzSTK&XzN6is-6y
c6;ea<lTROgn15YM`Kn=yw?AsAlSUG)nI~gZm7%&Ex%DqabQ*a{f_^}!k7j9T4z0+3F+et+o}g28$=+J_$4)NRvHZn-gk|NFyNxiGc=Y2iXNm1mS0<Uw{)I7
(d)lnqM`^#E35~kM_&k<GHw7RAR3ZC%yS*k%*WbXgm_2Rr`ig39Bwt_lfXfDb3(1<Du$$gzh5B8%2Nwit)L66?=Uw4-t{NmPbc8~ALR9F#=4_%`??6y+P<U~
pO4t&7iiBdfQ>mUImkLvrEL$oKg#ic2jANx{5e9#4o&;^IjGrN`uVtLns}<b8W`;voS!04LTxD2)o0MG@J_$G;9L+te%v!v)rFUdLt!@-ovXf=sD!msv4TnJ
;}Rc3?ay6K)_gNyIk4I^5&`g@cFd!y)!P-aY~qmF&K&Q7^F3$H_b`uJ3p5vMPlMtFI$a4CNMkttC}>=ofmp@q=5^03ho!qJqu#)3{Rg-z75Wo_<;(y;BfC@9
NHdpOT!OJk4O4D8R(AeRMr8Yz?nS4FK`CW$lwOR!XQFIXWVzn8Ia~7~iaWwAQIRC&#}|NYjfa9~BU<it*<M+BYKC<gQ5J597$W~?IrN#~ciV#2s9@&~310MM
Id_7k4)$^wt(m^`y{^+I(HQtWjwcZMwGmv#giME`l%xP#H+a)q@$<@^o^YXGTTkr$W031qjHGyQv)I}-#~{@0Prz3$T|tX=ZiurzMWDxMiH!M^T-4ryK}=ag
#Jng*YHLeES=JGlS(gBhGRIq#`e1mSt^@5f@rWY8UVz!a{w_R^nWs-EQeh}_v^{9bg4o8_l4krT3NB-Exewy;hnT2se8RLB?zBKRGI1!m(?dyfMB+!M+PLr2
HL)#nw>2E8B;gS%Q<B-a1@_;nUr<)vw8BuSQ`y_Z%y>Nv<a!{qi00CI-k23lO?8g#9lh8_VBFN;LiL=3+8v1k%F#A{FvlA8h{d4yl-yl8vdtiL^%x{TCUmLF
8VKlv2WmF&9re<*RMLX+>c3vU2=o3x<zE%3G^*C=`L;ElBI@i)5;DW>WU+~-xes_N8kL+;UB#7n1bdKPd-snxWdzqB=}X1%$MW0%tlVpjhkViA@zzk5+KqWY
Pl)6%?}p3iZqLfR7+UHJ8DFn*fn};hKKnyUm*VsoV069%inBv`4LjPl{{O8z_Q9zILlt-7oKS0vZ>jg^Tvo=Sl2$D3yR7dmR^oO_0qGI?0Ao6}75GQ@pyVy9
IgCp9M7I->WsY;`6udH_h3Q%D{#2k1(AQbm`p|-3C{BuhFt;>KczpPfwjQ7`_>qweA6;s8MO*Ub3FyVb<zDKcjniprJO(+P^-#YTK7EMwttvfG{1z0-hf>2E
9C2Io-t@^l1U4v}6b*A+(Y~t|fmOniQ|?H0=H-DapG>D?Z{QZ7hf%n;>t&xiOE3BNx*v1nn_uamZYRpt?6x3~l{GRw8ZfbF=h*k4i5~1<S1}UXMn$0K+By%_
^fEsw)sSwX4I6mR{Qv&E(gQpm_OhjU+?Kar<05&+K~Ay7s`Z9|B?~(NU3Re=BTDW2AFlTC4|1vLtyrTD`u*HVC5$^YVfUMRA-pHfo}F2999F1t@uNaOU3<U*
=15u=`T9cBYV7`RHp?!8@BH4^ibZkJqQ4fozJ&F3+-(6PypIqT=mv%iBU8fg7UToL1hmV_DeQ(GA<na&%*c+PXazLNIajqSt%R8myL`aTg2YfTfx*w71j|nG
cLLFq5AI30h?GR~MGLIq+uje$8>sp8=|!d^c-pK0bcW-5Qr9=&6wj!FIQy+isiCI9F3~p!Q37T~PF~1|W6nr{=$2}2l+gg6?QsZVVA#x07X|+dv75ZGz=%Zp
)m271gBnD2keaY&2Or;)kn}oi^1u@29RgQK{$r0l2ely-=6J4;5*I_$Sfc_AEBW&8_qOXSF$0Labvl@!gWK7T1N)!s4zekc?n?~6J%@aa_2UHham2N!30>Yt
t}b@tAWt%*wM`0#V}f`+7HoOe2G#%V4rXS8ML;L*$>)1=!#2h$T!D#(3TUAY;{LT;BiB4}>SmipN7|^98ztuPl99i9BdNc7v!&Y8p3gCp<>8vC*GFuJdd(b3
GNjaDNGnUIO?5?mtYG2%Us=s~nu{GuIae3X=Y8kdstr`yoD00T@c1s9tk}-XRu6Y$dCKT{qxun)Gbi=-2tVeN$9oKnGRYi};cf91x}}s2&~ieLso*=#RkaMM
;uKl;MvK>ce2muHZFnKNkoZ;p$lqNGga}d{dHk^oTQnA6f^aO3u3{dS{GRWuiJq^4vE!zlJBgMjRdF>k-A0lg$DMgrh9ew!$&<gKFsfOY>!D~01HKz++#rV{
Ydtdy4$ZI98X7~B>kV~%Z&%V_^!1iw<_dn7Df>Q*tnO*Tg(gc~{?M}zmPprU5fzFcINyIIOLJR`mJqg(&zFRlkw-xj0ruz&y(iLu?y3amI`WhMa?wGFm?gL4
yq%+(h4;PJMLwxlmw~eE*lyOuD;pV2T5BH12wMd%2g(VFEdzJz>bw;gS9NMA-TXb;I*r+2cFS^5P8a(Gch*aau#>hnAunMd@FP0%vLpU>V~+?6o-2t8(IUMa
Jg^R(^{i_uwe4h=Y!<j*Y-=u~rgkNNJ*qwuCrq|P2iZuOL*^!?G_?{vO5+Hu!e8o4mWcC+7syi$%uiotq_9N_oyVdNDOX-(zbiQpP0JlOb(9(JvMso<S5gAt
+emT<or4E@7&8Z2cF5-#g_4C-6cTe#1+&dtg%fnVQ3{$aSnB!5kZXwJ#WhVxC}?>lM#-LeUp6vo33%Xc*0BfWHHw=J^xj`(m4~PYKZm62Wd}KTFm5$+fl{_y
%PvUu-4^Yhd6o69iP(=|8huTI5KLFE%^%^pPL}XK{9X!Uxo(HSMQyPg+$kY3({HH=`VW=S(lYlO>MHx_Vm2-DfCTk&z(F)OZQlOh_7om@c{62(wT)Wqb(al^
(U}p2|1KHf=Q(Zc4&K3QX5W5%&sB`nB?1z1?7d{386R>8qFk}SgIJ&6OCw!C^ouZq&OS3Q$;n3C*woy-<04yiG1X1*r2ZJujW^bX5yNKhVP?MEv?KtK_Z6x|
ko(Xxpyfn~`LQVCnuG<py7_l+>RJVDz&z9%!MbbC`YHzX021L`HoqB~{02>md`Y8zIiV*5kDjpRCOSSFRG8Ms=5x%@;IdGTsfs>VbGOh0zRvJscW#Eo2R1Yh
IfkviiOOe=DOp+8l+4Bqub>}EuHC9|@MtKccS^iVhS*nt?7Kjrb02|~O83YE1J)q(L}iVckSlO6dIZQZbE`M4ESBJU1AzMFAEx3Fsk&flbGYg=Yo34I|0<;v
%c^bJe5S{HVXJ4)6cQJ**Y1KLmER~fq~Bp7$B_3=(J5+SY=zhYrp3=8W{ompbgO6H)jV1J)Xp&IE@uy_e2`F4?-`kt8QxbE;8+AMLoQ$G0UL<z_kpfxFpm7_
GZ!t=o^cnm$14O#<|Y>FEcWNG@<_E9Gac@Y9IuC2++QmBgSTGsbKL4N8dNzy>1>Y9S(O>mH<P{;bmM;G<7cuxn3yODERiaWqR}=!s2%1nBZD{Ntwt3CV|;@s
Fqt4%sDvyS7Z!HdxO?D_PI#8l`n!_Zhvw-Bv;`8gm)ct=>wE;)6>*{=OCj-~0PWlm&Aq?25+9H+>uxDfrRIys!NXj*b}f)5lG+SsAGQHiHUX^owg|g{;lgUO
FhJ^iW!^9YTJ6yArZW4udLYYJhg(Kt8$91Ls$8g0X%M#qPEK$t#BP~@^TZ3r{!PnPR=*1!N)%v)Hh(NA1P!vBpD6CGH};Cv6SG)LL*66MF^P4~BVR!kXD*Zw
r9;^GnR<y%j}`75yqmj~&9@OPJpEfRfjAz*94Q4f@fdN_QJ>VU6-Fb_4M_Agska9%Xh|vObIDc0)y&9gEc{!bI9N)1_R+rLUJy1wFv=8n_gWs;{7L?TgqXtD
k7B&u7eaF37WQl=@}|C1s2GuW=B-9(OQeRKWBMGG$c8Ouy*dv0TO&#oMGJdjiUOv%44WY$X?}z<+VU6H54y`_@en71dbRXo4U-B6k51{st3|C!Vg?c1i@`~I
&uKoG>fo;hf&XJDP|Xdk)oAD55EN>zul2~Wn$`nlREK#-pB$R;4Rj0EN&*v)bJI};?YY5ZvY%(3TG~9u{#`u#MqdFkpKWR{r0Tp10TVGdMcjw$6v{~GB>Myk
;0<nl8(6IL(n$m=Z9f@paBg12Sfi`4G5CMfLfBNG<*KER1yuuNwi5Q91jvcYMExd!g7$=}?U)**9v&qo#-A4s*hY~HSJw1-*!cs*f%|d!gqjCAt6D+Xh1oN%
;(7}{g1|DK{K_?U?)y_G8DR|u*ZrVTil??<?s&v~$&m3aR;!HNt4KN$YHONyIFjRjs!@?inD?J4`bKQ*vuB<bs>fz4m8%3Cey7=JNd?J{JaE_MY6%8Ko<??g
wvEwpXYSaNEB(-RB_ZrGF?A7#X5%xzpTpIY>ArV`9nxSvYR08c8D^>twv6lWPLq*P9M0<rO#g^3zm64(;6H50O<ADkRj>EUuF%r@;4WY1&e~4=D1y*A1KqO9
2D(Sv90h!>w=8P4DXvRr9Y}2lPQXk#HYVSf4TLuA#33374z~)5r~fGWuglY{GRtL3vR1D%)cQzth5|j*cc(5bDo*}GrygxM_{!G2gmqwoc<Htlo3aAmx~4hl
$iTpAr$cv6aPAcXw26Rs5YNQ};2bP_T#S?b)FjBo#v~%CMF}2{ix<UETES}<J1pmaw071XPIbVRbCswG!umLmTh4LBS4AVRRUaLlgMemLc+A<hWd7N;JWwO?
x&CL5e7eol5qU-`Akt>{VS511itwbKMO4zH{|$W;0=`?218J3E)_E7uSSlxJY*bTf(c>akvqde8N^%3{Q*q@C77c%y3_r(V)3n9Ws*rWDdS)%^*v_@_BT~I6
q7rJT^^hP9mco>JsjZ*YRu02+SWKZ?@ptWadZ6;|%KWp!U%RD+cobTz#L0@FN+5c4T8pp4V5y^fiM*g3k=VBET#5R4z?qlrGZtu#29?d^!<vs7I!%d@bKCog
+#teD)2cmv)nHPrt%aFA2`S9e+mn1P;hM)Mp^JR<cT6i2t&>cS;*lZnKct-CgNbVx#AyhIf_|(f$4WqqU{XK$JdGtwZ>EeyEe`X42T*-$n%Xq=6<`xqJ^vO0
Vr_$5*4;}xa-tcUN?y<*c8SQ@Z5E;<!LLm&XkCoxN-fkxJn?%AezS4rW4cX8W(|omvzN|qIckdQVtV5qu?{$fSrIOuJh#_`KjJl@S<uCkPnNK#FNn+!d=0h1
0nkTV@fXrrZXwN}his-T@K5$=Gn8$MHB(eNAZBrz;d5ewi^R2eKjvdi6u6rK4JoQQ{i?JbB)wzE+~W%W95(r1vFKFa^H-e-bWrJ)aig6&L@=PEZ)(Ct?u8}J
A4O}eKnns8M*lm!2ZN7-pCW>-CbOxa+6N&|ULJa)1k9xpzNOO=B$MZvR4fZ+T4{i8t%^x7T@HHa--7qvZIZdx&w<IGc|7aUjnMUV{h}o}6L!WxQFdDWg0M8b
S{L;D0n5lYpqPGo3GsH;F8GSQn(|6w=uzAnPbH*#E9!B=wdu+a*5-EB!0IA(hD;keoB`$tUOFc<J9y1b`;ku}dT&IOyMj0QQ6|5o&H0wOvkZSYH`C=eha^(Z
H0`ENZv{{cnJs}WxF#F&usE1i4}Q>u%E((<tND;NoG~MWQZ|1^E~I*n#kr*9tKE_thmLbmz?1rd3D3Qc$V8oS3pk)wTZ{@MXF>2sqendQy;D5Z8FliZKZ)~Q
j4*LWroUCWIv(<$)7M$6kE&3e_N^ATs`1{U7WW%n7l+4nN1N%^d?#)dYOBL@FkZ7S@Xv5L!K%H*>7rq1o~Kk%f$Z<=)S$8gYq02cQUnLxR@gqQCql1PdM_N(
oerOGwyLM^HDoeMD3jVBmXZl|RXjumT+4|;-y+60Ecec?kao$w8IG~M{(yKus2WDBO+}yC1kTUhx$2?EXb)<oxl2OY$w6H@O}0DXK4F@ksNFf=Tvn5Jq`|b@
)18v;{^kNxto!igHZ7-5;*o7tbI3Cwxkjr_>kr(%f?+;L075NwUVqzKcymVZA8V*|$GxSaHpEj6E>H2{aH%UE0Wya!JwT<XR5=lOpl8kX@*SQuzknFFuQX|8
VHdwMl`+cB;-0^gMghzOZ$+zi<)S{s<R=%ndtsoXDutPT{2d2nA|f|r<+0Gk2%TDoj{2^O!>89JQ7IVvjT=sY{!U&COJCJtIRF#cMgpWwH()~-50ui&TSNqw
A`t0d2Re`wer#=$9B!1KEB|$bN<YwTo3T##b9{q?B`qy}UcdFTd)<KN0+zavK+%ZHCXuhmwyyi31QkVBd}s;XqPZT64(4K}fD6|_GtEc9Y?38V896?UB*T6N
wG0l^EO(-0i5!A-Agdnp9h0K%NX_*-|C$MAiAam0%J0uU#?%zkP1{_#^IrfqIiP<!ykL+J<&mLO>I4LK7dAS!9;)+ZU$33uGT(En0_|{de|~W0{YXlQf;beL
50ppq?URa3V@M{hG>qv3|Fv?%1azp8NS_YCTlw9AX;4a?C9Iyv!1%}>(4h~_iDXo8%B^}Dd-;{}&cf=`^+A^~vlfmsO|NTwz)*H-0ennbHg0m$kTY!xLQ4hs
|Jk`cg4kCh+?NLQ<c{0G++jUv-U~u-jF<C!*Et+WZ;&laF>`0zjDnOH4)g&4I82^A`z5#^c+ZU#rsuQrBS_%;*<#85U~ME;mZoH+P}PHbsQQcac+Z_%a8`7?
fcixPbdPhopDTo&P1UhDbtFltP&eG3xiQaA4h1EnJqdAFv|ivlx4sC@(?lmR8w_j+a%4?BtZTUfAL27{{SEUI%1KMk?nv}Dx{cxaGhRH0`u9G8!CkqjVHs|v
mQPlubLOh}9!X*Ol~e{mKtbSfz~WhlQMP;s2`YCQ-L4?uY$=7k?-vJe1#9spA(fIJ!Fz=%^@*89*?=V`c+u3be;#7xR_#BjwxQsGm1!=ON?1HDe2{XZp(c@D
ZZP*4zyN5T99ggKImNbc1SqBH+45yCjSQqkY1Qam2zNruZQE9}S0a>@)29xgih4)3njHHnzlM81sf7q3IYI86MWtedfUrwQq>0Qvn96Uv!6Vq2hGYlsS+&%;
06jnx`t+J`Dgy11?v2B8^W8)xQt8+iUF~^aSl>-Yy8FzDs)RyU$4*y*69sDZ#yEJ&2&#(~&bu1bO5nTZK__jsQzhH@2#?>T@2$T1IgnJ)7Kfr41?qWXU4C^k
On6E$!!N;rMM-b+R^&e_Z{uK|by}Xu#edmFi-ov%+K6biHgo3-ct*-|RZ8{a{7=kI{-&K}fu(X%4=^R?U`OY!h#o#w&Tbg@^!GT+Tf%<G1s3w()LmrmHB@hQ
T6V&iira7HLka=bK6E$8N!gC6)48KB6n=}JF^%<0?H(7VNT(<|10qz25ej-xGGfX<CObXJmRKczVV3ERJWMmcl~;$^-kI9nQoM%Bqj_U8xY<$^FmANXt175Z
h7R-WQF6x}#*)fkek5q9(tiaY?AI#9CjJI3){9@tWZe(|_NYzlXxbjbw&7$B)UZM!i-y;8+#-PA$WR(xG~SWt>5r7<Tp0~)^3d;XBkvzcFFaU7ec5!5r*e)h
vv}3DPA#W$8b#H1wo!u{NYjQdN!<nGQ-p|g#s!7hZd*Cfyr5WTI}_+W^2O4AH)+aY=>NKK<ltUM(I|smI^AKV>cv!uRdO@S-R)T0fGQq}GgYw9^xwMnu5sz*
MXfP(Q6WTxV;!pVm>~w9h=h476|3rCG<9k_btH#I!8TZV^}L00RgZ%mq)~{PVuU4)OB<aK9_~XefTb1JuliO0E&oNNV_@M(IoQ&Kz4Xok<f-DXOlS1LkC*Vg
pO0bRn1P%7?HVKEi%B-pX>9*fk#dLPxT-O-#B->_!bX95W*z;QOOg-R9%2!4gnjO@RX4&Y;Vd>2JimU_l^G~M0|KTy^nre0IhcfUU~iUiD}PV2-canEJC618
Lz;HxhizDr(Arc@60h(p-owkkC%RK@@85jG|F^sVBu}qG(f1*j<rNiByLMR+dgSfhw4cF?loXZOTPE7MfUfY4M0pn_k8hn5(B`?w&YW8_siSF9Xe(-{_Ck9M
2jG90xp#ontcExLgI=@%GTzkoV#3~d0HFTq-i^qY>^fhl*~A2Zenb*Y3YG1Eq7vl3Wgi`Y&xSP+zp@vUJ%ATRLsJl+)ycbgh?FRiAhhg8FbRGg%-NOS^8f*V
+8Lnq*<xIXW7Q<XA^)<r*vD`G*po=t%E{P>ESr8E0nkdt`3UeRc{;hz)49cKvJ~9aQ#&uJ{j!bE^oqF&)e4wcO^{N8l^H-3U4Gyvm56K-aFFu$!7S(kxM6*#
wR)y{aO0jRj5G>noqKoU^C7ELfg_~QfzTVrGJ>xRv_Y|6bH5y!)P3{XjF{mfpUYzBe=lb>CyJ9TiF4I%h1idm^K90iBMinQ+#tN0Kk0cvm&1nj>Y^T*U-iAR
Zm7%ZOv8asV3<+dyreV&Cy4!nj4m%M>OK4%h5<u&F7l2zI_#qyo|Q53MX)~!la#nso4-LI)(%|U{<<n+t=BngHb?>1uP+#T2>hcd-Uorvg54I2W{({^1rt^Q
x1x2PKWg<iISG^gYS40ltyO3U3VnUM;*!f4RRq*bmplbj=WP^#{XY-s*teJKXmwP`?Ekzd6}pn0x1ce5xi=D~%^ru<^Uti185O^}MS<tknE!aRQxA|uJ@1J1
5jkUIvKMM0bLaIsz5PI85HHvb=HcnY^8nWPA?n=(2o%k&rXVY{#K5MW{^D>Do-RM=Y`MumX_ibhJ{QAfd5359b~q%es{qbP`0~NhQGsuvFb_Y_p$KjO1M<1?
nB+gT3SA1CT*jUEkC3o;uZV&I!uvdiU6{-Gr!Yt;&F$Saq>ZISG%65sW-n!uY0Fdg;MQivR+_|_RI90ieS~_)NA%t8`o<O_JqbPbDmc@OlpU2sy9g(-5R0(7
7gn&RxfrFHwhL>r*w+Px!H9lWgG-HNHHF+sQ~I@`oWie*oS<?o_1R+baY@NmYo=@Cy)q|CV{uo%R0H;JA@oJKR02(s7|;bBsNI<WaZ=k9f+jf|qrGkT2t6k|
(PxyaVDS4|%I%G%sXgIvO0g%F@ejOlzqtC(Iz-Pyo~p$JDKrZ;)i{>p@e9d$_lD2TM1{4l6K0W{P>h}y+SXet!RC{szi`VhAXDHA<|PSB##MoIi!EzhNr`MQ
{{jJHVB-2TQFbF6#3IKL^H)*;J>mso|JPkNyCtp@KqnI;V~`$wdVyqn9iju<A<S;EX4+PeM$pB48W3ue^z;hKLxy6W9B+o7`82EyOm9(aHrajSj!9qZl_SuS
MkMj`mIyERJ_xXWM0KJb<RjgyhPbi<OSY4i2ql6;^auzNG;hbJ9+?_-6Ls7RDu+(!jwgIa>`kwWnan;n&y6wh6Rvccj!IG=mU?x|g1DYdRe`z>qZfUy%?u<3
mf}r2)#=ZcIW+7H&Ec3F4*33)ovogqT!)+M?r#fUj|W)8J#@09Kjm|wQ)#Mxg|p=alq$UZhvAX+n?$gfLD{Q5%3b}6>Uh%NWqf~<HnCpMh8=UfE>YU}KNVVC
g-1s|GSEDZ?l&nndO<#syAP3IKmjUmB_*W<0y?8}?HevP>zzH?U@UMZ3NqDOQ6lH={CE|3XTx|26H##GgNds;+9Wcm1q(Sdq1LvvZvp<dGN`#y1hRbm36l&I
&WUnXTF4us(atV*-qFELzCiPQT~LNC?y+rTjD5N2Cr6YPy!~gePrR;Iv557`%h%X_t`V|z(xu&45LTKhpeyT%E>gvrS449P3@O(-d<WGa`B!8Kx&eW!S+oOx
LlTnE;Cvr)<v9O|LNR4<s$M6gdhRCk$x%$r?|x(TUA6Fx8`rfcS#i|I7Wg3oW0ZGk3WQ&OZJG!l`#aRGChsi2CKyU38{0ySwr}9fCEoWszyiMWsT%qxOHdYD
83Uujw@l}hzfWTD784;CR-qv%p7VQ|+Ql9)0}jW>o>e-!gM4+tR?LE)MfhBC@J$d*vmkey5zw@m)x>U?@!r!t&s9WPkcd)Z`!*SqR#ml}e8st_XtiFT+F`>?
a~nj1XCvzMd3<>gBaYm-tm{i{SN}>wZ07qV=%X~iJUf*?!Q}L63Zsv(cW7>R_<~f(!NmKQy%30PqmI^Nc%=X?u+SA#Yk@w~cIQDqySCRS);gV9XX_pa#NVsW
ZN}*waLtBR1XyqL&3tdIJo`fhTq$HY<pYFZs~OpX(onUIJ%E%wEKp6a*jzNXR*A4F70YzMY_(>af`ON32t6Dir+Rl-g*q=30X@m%MLI1mS1swAJxq0wCoHeo
)b`Gq;MyjNW;1`eOVE#tKris{lg}`}xhNjul&<my666OX)KY+w4I_t#!659u89bKG2gj3>a=h`$F3X74<?;`KtviAFBrSw@OljTUE$d0v&-+f6Nv1V#xi{mN
5SHus+FPB<inC1dkWn(yKW$Oe{c}j1G{w7$s1#wGlcJ}FDD7%uMWgET8-_NirRcMontHotr=tQ5@Xb#P9jn@4ZxTHrq!J)*96Das9E5U+G@t-Wv?HK*BgWKD
a_@fddE*GN2Fk#xaKKv0k38Cu<@y@AqFk4s=pkufiIO?QXuGHTn1gp_54-zj_vMPOgWo;6HafY+$QV4F218L#+X$go{AWF8>%K--6fj`TecC|S1LeYb_aq$H
ot(a}5JklDVR-v@G0ShG>$ybTIx2}{ACe?%b2R!j>v68M*y4)d>9g_k?2J-@oArO!tm_gXtOMCCf;NI|x4<w}^7DE`{HB1u?6$C{)ZIhr#P%5#%DvGl@N%Wa
909%MYno@+pvupiARdvNAb_J~mLr8NlUqs{R64wGX2vh`(gvJJyq9Ye0D~i+EM1|AS^YHWu6}7kP7A$5qfL*p(`}<PBRUj~a4gJTrymot<)B|`-3)-PUF-I2
y8637D(Y?vf{O^<<%soo19fv0EmySTD+tDDKOhQYI^NX?Zj<7VTN-@QN9NcRlqx_|nm`}dEj*)m_5w=}fG7IGwHZt6kvy(Q{3H=ym|^$?FEEl@WraTVxM##Y
g%i%4{m@Cg=>;$iiNE8dbod2eB;1!EEQd@b!gnXZB<<D;OTPe3Ye(X%dE>eH*^}qzTtRav&Ab>nrvI9kZ#!i9eKJy`wR?kvK>s=*AkEVP=xVc~ubQ^QED2~I
j?<FHlg42NdU-=;wtk?X=(_+Y*oqI9H#CIsLyHO8YrQcl$<rH3-T}uSF01dYsi=%<D`_s5L!ctKx(DVAyuChmt?~#ePiqzu1?oeV0Dv|7(K>$pxNpM2a|${c
03*(kkp&5jU$DpjB{p6tPj#Du9<rYND!Z5<!i$j<=E~d{&uZVGY4yTKv=zCodyhxfUZqN28|ak@(unBZf4Pc4>^#oZZh1Zs<VcvCnBv8+9l9*x)~(4L@;tF}
+^EwV9jv_iBu;v!g`W>F3?1Eg%~8@jBeZQS@~wQU3^qa6G<hYVIpG5lZh~x^XAuBE2Rha@;jl4g9@p8=fnfjY8^`b?rqH?Rj1P2XXrF3(7Vkv+#deGRAgrIl
YW$8Duxi9HOH~&g0_@g9MvX&i%2+E{Jd3u0kSxo)i8xDwnz&5&<Bn7{@uQtno7kj`!<8G4A7Zp?k2`S{TI6d5-%O5zskCMn4Mjbk#r}Jsd4jnQs`mtpal(VX
uAD>Unz}MF-u0BUVSc3pcH^IrUdb|lT>9S>@IUm-TXmlh)-ACnHQv2PrLi_Yk;g2Iz9OiKAp4jTj%NYu2c+l}4mSWVDVY|gTfi=y%qq<QC`K9cldebO7KdU!
h_G3Kb1vjGjfKLoWm*aVo{LiBUx+hl_*03B?nc5ULNxE@HX~zT$+KI~7}VH+eY#c?girO_TukQe79RsF1?G`}`1)!+uW(87wg9=`I(+d8Jn)TXUa0ER64YUa
M%fly0LV2xzeSh5P8>7atmUXGY4G3-HVbUx!<=+B;`mML2<8F|Lw~#g<W~F&ir<bhVlu_y11T7C+)n4I>3!m#9g|;vfR*-cHXVQjClr86Sf-L6NQ`|MonO_K
-TtLKruTCHyQM1o%Xi&XZ$>1*KRvxNWxn0N#hL%_#)W2ZZQsQ81Q)hp7cK4WJ>TAT3y<+X`AZBNZh<UasCCcr&d~m3DjPX)*NU^ss=pD4Fw%nBtdw<l+WsQ0
x8vAHlRh}~dBUv>&yL?!!YsYs6{o2vIfxlGo86vxVp#3;Xg?{SiXRgF2Zo&IKMgNZ0}D!YNBRN$g&tfsv84%a??68)9qYS50~I>NjvM5;R7p7S=$p<NZ1M+t
$lbD&+843s{fJMpt&Wi+q{U$>8d3Xjg!1bUuk3GEq{O;XZT7GeCU8tqU1|#A)|=uXnP=6Cj3!qpVdvC-`;>d$o~cp1DQ$o37hs|4k3~}k-LF_C8KDbhv3G>q
GBkv~K~g3OQR%K{i$r(@etR*Fd6#30GPHZ$rCRox;O+4)?5nxfrBojgzySL8hx*PuxV7Vsp<&gputp#1oVjeE21B*&REU7X(J65G<Lp?mY?ye6W-I7Fjz1MM
Ky*ZSpTTMbp~S2rNB#=X?5jbY8Z>IR{-8|M|EigYH9+XEOHaFbWwbtN>b5weFn*q6Q#hZgpxC#-YP$xK4<?NM`Ur&$kJ?m3VJ=HyazYWj9D*1-P3DjGEQ<Wx
pH*pzrLs?>Z3@-<)|M@h`b|B8K0(c+mS>8SAzXEqAktO9v-~U_3Kk6Vo*ES~ODJA2R!j_Pw<$6N8P4VjKt8@3DN6MD133Pxw9>#%rs(yOZ&Kg64IVn}R5gAg
l;%qBHa{*xNhqoQ_fhwPaV%N}rzSZ)bxSfLe^eRne=+Q4m_UFGVeNxH&ICbLxw5w_vK|8wuqo+|Rn1+NEbnn+sU%UxS#rKvqJ{KBpB2I8^QEXRA#d23`QR-;
Q#H-AR-tJR83xz|l0ND?l^gy3SF{yE!q&v5f)A@|tV!$e{V$ShgYf;P^q2>v9;ONLyYIFFLT%A_3(clmot!8Uvf=(Fm)B${j0E6_hAr=l_+jkoamCKKSYyj^
1i8BMX-G8^7;3QAJ2f^xm2ps<m<b0#OUV>foFS^bP5MWK3?dEB-JonPlPi$&rHtj%ap%-(E||R7Vz!I$!0{4M8QaFa-t@C(7k%xacFr#Px`#6FUkB>EmJsI0
_(e%$1xHC{-51{mSHD(_hcVhj>B+{PWHFMmE2{>LsP5kH0d+fy>$DGbJygL&=c#)eOOMwo+sDbl6W@;?C&*3JZa+!Wy?A1$+t>W?{_etFt#ew0EFP@2h;n@y
Woy;Am35<ODw3%ft@QE+-i=FQz(huFPXcwPj66^3ojhq%%G%}jtj3-!5h7{P9aae(aYE_7{sQnXWxdsS#BiM`91t#M<5vAZ3A1sYGObnD+1uySo$9l&1&ZR<
2^I?$WFbWKej+f3JOMtMy&km2vC3adg6jStBs1@s3{{61FZVH6e1t<SVNprNf#LV^8|p6y%yr>6{s>d*l^Q($%s8eWyO?^*EHin7%;}MRL%BM`>wH@6{z!iB
J`}>nU-~aruzwL;pW030WGzHseQ0$CNH<Y;%|ui6dsfGA1ku%>@7=JP9Yg+8FNBQ^yBD-2&e8ff7dC=r;29dGr>g2X>`my|7YR)thPt0w7?MU8sO(&gu>8?9
OyO`XnSn0EB%X;X#*fNBUYS4!fx$HW*u3p4ewS2%7||IM>@R$N#0m&A#nVHP_gMo5MP+4GdJV&b`!Q|+$krEz{r9hhQC22@0BO6kReI-eJ|Onw6E|qrCKG3E
EkUZyLXpSnn!hrU3qU<vWrjDb5uw-XH8FNrt9c3Y|LDbp!zniUl0zTdNzaf)-Q%Zuky>A>!ecJLLu@gd;SpAcQLzC6@Bw%7yItZIs1}pQe!Nci=Sy{3PW-G$
A?1ApecGls?f5O686E{!2=t5F##)r?m|63g-Oh6!vT167k=r#nn9}kZo{z_%Rv5U^QD<}l>FMoVMMt^0CG}3suq7GY+{?@(?gTc7USo@4YzZ(m*Jc!RK>F(<
YLuyXCM}z`g$@R9uWFe;v>8DZ<``>{J(}oPuRc8~tq6u)(Uz%{F(7C}muiyeBnbyG9II^mEi|mC0i_cJgUdHCeOSn^*7SI(Ot-KLe*%~D(1Qg|@#@`=q={s|
b59J3)?KJVn!<ig)H)g*Z^iF|+uK+A)WQR;Tpbukj3d3+61NAbX`7s|=v)405^wWs_pAAkjim|$iM9b#<p(M!v;H8jQGBnRG+t>=twQ)~pua7D(?_7~TK>!b
9PcT1RC$2RD$pyKq3pmVrPhcq-c}<3@zL?s!yAcd&=Xb>S!|TJr+dm>qm*zZ`Le91z%eJa?~i@shq~4l20_95wi0Ao08}~`MOMEQLNYqt$o(SrN?y+h|JYKs
j@NNiE7l~WBnTVYAJKgqUIxt5&mqY&0iIv?>Jg&6VrF)U6RY4CJHJh-sx(6jz|hIGRWo1Q2)|iJwBuHdz5A2t{QdvKa2!evx|=_!m%ZO8Kdt?_I|@eeG8xBb
)AwYBzg~{MWSx%J*OLk%M<K$q^p{;(e{vUdkz2qU^0&j&XC8@f!Oj%YEbAIaR6-wK)Cg+487r&=_)U}Hl4P!YvgKrgH&tTAiShzXe{_{85K^iSo|0MH3zSt?
%O!)2$sZ!r4@lQzu>HMe8SAYBPHayXohx1TC&UNs!&Q4XK~X4wa2Tt0s}9IkFEhl9ZIL0Bsk0q;Ek5uR`K5WnVoNxOBoE)*btA(b^HmOh%6nd4vCy(}%cz4C
5+znEQ&i>b2vQ@bjm@bw=@+=zX<Zo04@(Tf<NA+t+g_+K+1ssa$*2~a*D_Y7sCGlFiYz_AazXA=W|}pz&Uze%m^Rgervur_cI0LhY`<f3(cq(HzWFD_DXl$B
Uj5wTgxbFc)XnFb;OS556So#$a?i7a&#&|{9{<|vZmKW?MB|=vEU<Vcu1o@1Ih1B?<$mn9S>v<+=g0R786c{-Z_zJ`?`S{mm^WMO<ig^!OZv`gg6YPI^Q$;V
KHPaki1iR)qI@$B?q%w~ofk#g`^oIde%Is%a_CgFl%3fpv`K-aMYZfu?ISQV<fEcW+vHLctt*O5ar{EX3Mop6Qv^e`u#ye4NbDEX0DaZ<->Q5e1dYd6KM=er
0D1kNBO_2SgzN%)`;)|+7H3vbm!N9a1Z(J6)q@U#2COkL)@7s;IV9i(uwPMtf6zY@>5tQf>xf%}M~fRJ>||34@30$aOt#OY@}H&PkyNJ8)Y~;-Y$z4-d}L!%
gtD()L<%Mmvz<U!_xng0w<a-BjHtawFXy8`8W<jDKZ#kNhV=dh`?O8(N|*{6iMXkd#ZwQg0{f9|ww#{;<M8%F&jR}L*Q=`vSl8<L`J<F~ngDFomf5&ha^k_w
nZz7^e1DF+Q{YKbH}u~GXL3mQC9=cN4CUL0AODRj`GYTr@Cq_S?erSQ+2BnNLC@Q3QYWswW!BWKunhjQ7VT3U#q2%o@a;HZ<!>A<S%%Ku3x98L4(a(}32N|y
hFAGJ2f2puc8S<7jO+nJMI?NLOd4dJo6(#$1JC86it@v-V58C<i>Qw%bph4`Nu5QkUDy~vsJ3r$29lDJ+QUBN{?3`?a5*8Y9@%thMW(XLza<h>yo2r>KN*%v
2m~MXF}%clFC>-#yJ`<uDVN=nn1l1S35gBpXL}#8<#_aSV^LT$1Q?J$HyQ--c@-r@<-*<OB#sAN1=XID^BkjwDuYF0$MEQ9u^P@=uDwOCx^DL}x3a&fY`1hE
mfA&`$;E<Whlm{~2?|T#*d@$&DTy8UQ*1ZP8H81)$%f44joJy?IETmx`#R~w26$`u(1xOSZq&^~`8-JYZe&w~^r>xB#?=DEGoVu_9R>yUI?A!Wlv&HTxmS0i
D&1ggpgEKhtx3g|=C|bHjry(nL$d*9ZpYTUiKSC4&6*_>QPaGB6@BY(FE`pQ_#HzgymU!{B_|W3sN;0g@gSdn9Cc}wxwz0&<sa8<rsp|iq$cT{xi!5N@~?_^
^aHtzD8Yc%@0XaEES2EA-H8yG06l}IigS6*1^>AqqVgm(vS$Bo@0y$`*BwNH>C358Z;ir7)z(lf!}OxTJJ#v)mbJ!TU({31b6bH#JqB>xe0@n^CdR-BUgxA`
p^xwDJ^yEYG2Gd51}@8n<y3#T`fJErjwd#@E|juXdtP~e>ORJdA6w<t<E1wfE>mh7Lx+))m@#KON%A9_C;8(MS5p@M?ViL*hZ+-p{jy-snaru~iI@4K5o98{
ox@RYnGhn9&$lHionb;QGx6++Lux92Z<06d$0qi+_QQkq?&+v{ocgpcax|y7`O%Nhfb`x$$4B4M;0*%E!R8XMWI5R^Wt931$A=;1I3B%X{0kn-DCr04>@xWp
aSnJ+rOz5?VY8(@_B?gOfoo6>E%DoE$XT@*ZPCW9Y=DJHy$`*FTOU(a@b1xU5X2j~OpeU-V*VU3|9$Ln)8N}$${fB&KTP2Hcaf1!?&sqwc(rP1Q;_<}UX^3I
NaDh~nhr7@kOQ4UpRt)QS-jsh;(n)NKNEz_Cn(4k03V4tXjod;?@YS1npPPF{ly%;dSu|PDH1yrF6~la6lN~(^_?z@bcSF{h8teODcWp^b@?@EWZ0I_m8^4}
?C;m=LjSpmC*?6?lJ3`{liWdAxl<vm9adtv?J6?Bu>;+Wh9Fxw%ZYf?74L;WPWDlXSA`I4XO%`cMBNwn3&_?0%D+tK>LXWUvr5iOe#-shlGnP5kT_Ng2!mK;
y7G^aB<lzYQ7(|lFUavcbqEPeF!`<dzlJ!##~lB)%&Y7Zd|%g^W+ecpnN-R4=&4-n#7SLG7oG*QjgTFeI?n?gsV3)5R*rqp*F;x)<!%=ue@5oA%kUjpl_5PA
W{&Is1VubBUi2_yL1>v5+m%-DR1ymF1Ui`7YIFyoitm3Kp{Q*`BU@2%{N4y)X|i8AE)yL8kxEnFFhWfP;fS#bdlZvZ2M*+zRG{B#w`XY%V82*_wa$dSke=0i
v^IyKW4K=!v-RJ?8=4RdqA1R&$-7V^EFFJEK}l%a)kkPU>(ZxjyL?jgPr6tm9RS!usn{wSq7eYx$a%R!Ax9X7+#32MLNf8mg$?^~_{-T5VNYiB2rjE~5>$!H
7{Ex2-I<=s!1;?Ta|g82>A78&jmIm~X~m3TbfnUP54(*Yh!GBIPs5D6$bRuGlA@t*5Ph~0A3t!0WD5sX->5LjruVitKmsH)^x%Hw!grZ<ewPpxISHQ}{Oopl
Ubd$zp@YBOTCT#jB7M{QVdC@-3T2irdT1!;>eT4F-fR^x;S;L_1c;j@2?ov@cv53UBo_kQ7Utag_y*){Xh)#9vq)|!i9`9atpFLFz{exHM-1RmCFNmk3=D^X
y5y8dZOvCD!`@Rz9&*15b`Bt(-H^awlS`?hIq^bxpkGBDIpBH+r~MM`bOjVn^#OzbHoLXFZ&AKr4&tPQ-VYsrdKo`r+G{W~V8S>MK_z5a7n`A-P}|}kX!G!}
Uk<e8$=aZpF{RlI*v2m*X5j73v$Rk<OQSq*6s*%c8bY>+yuT06%36!zdt;cNjEth`h9&7kht|E$Sb{H8Kj4&_WsACWx<J&oJF9o~p?VGET_uH;E#S--+bIF1
ct(tPu~-NwZ^>Nf1)sy_;e~u8Lo-wMcN$R!gDrlqbgX36R|MpA0}M75|9Yyfq}&*6mkB_R@ewsyUax1d1k_GlQAbc_tuRCodyYO=*`D@$hblv#uod1-#8#iw
5G;3ynhv-0GV!-AHcWJRqxTN6_aIopV*WHKct*Oj#mjdf0vTk}iixVYo`b6wmr%_em^U!z7N*y=y|TK0J%BWt!!={2QZDdcsT=y3gYi4ucBsP~uDwPj-Cw2J
t0Q6b7!7JOYvjIlsprhOPSwajZo9Lv#I;v4T!o?sp0#2S*n72=grfbP@qWt)LMih@3cGkfuDm^qpVIe0AZv%q(^UO)ETl~+rt9THX`pd9|BWdP5Xvs_jYA&{
F4|)$RsWy{vS)frKeY{Asz&{iQJfZq)nZvQz+S>g3Oq}yX4hgQY#EHQ<17dKLO^b%;f>F4TdXwmW`R|+qYwup-sAC1UN1fJ?zs<cWd#56S>VwFNuENe9x9=s
H{js&)suDZ$%6_|0fayGvhA7D9NmTVy=%O5CTiR9n~)mf((YXJyR5)(Sp#5#XP@-mU3f^sFvlKO%wbQ~Mb0oSWkqzhg(0!_h160JPj$i6=l%hngGt!t)ArK0
GdFgkox@MYXUzEe;qyzjGmh|>nTYnG+g{T`?3HlW+50EUeK0-uP<B|6`5t%NL60GyK%9s}k$m+zIJ~-)#*lDQB1O19nh**gSdEFm4HCUtR1$ji%{&ULVi=oz
%jo@~?WuqRYi4)AElGVHMblp(EB)ht$MHh;F?(yla(=kg;S|?J;kJ4%dgT~nkZ&@Toc0OdIU0=h{_0%C?@)iCC^)-Lb}bllsQ3ukNWe!eNJ7iR{v+JL$WTY$
IZ^3zU=76&s%Bt?*hu>o<JYTR@n2mNl)_6tGpD(Z!|vYyRS{N>Sx&KQG>m#XRmAMk8%$5y<QyF7W-3PpwSay?g}(*lsw#4Q@?}+Uc`c1NED`nn6)UFn7~~!*
Fl6g6;%{9kqOify;JF(mupQGw$gc-v6%obBcP`i)ArS?&mz{oUPb&<Z{bqzm->xh?6+wK9tYo0^V>z3fTJvic?8KfMKig?UeWC2G1u8gQy=3aC=f817kMu^t
Eg$23m7-7W-J~29<?W6P!uEGkI$!`Nst@V%dAwEu=mWoy60De9Re~?tPw?Cwg{}7h_;((HPx{3Ye0o$1C^s+*P<dI5*ky5G89XH;tnTdMoF!z$jU3dV@fFFU
it82pZXN0$jLHKg9vm-63=9nctZd{K4JxkG$B}&N>+-^0zs1VCDjY%};jx)Ji7W3z8;m+fN_Wkvz`iVuD<H|y(x-EHD5OexNFxWY5OMNY@l=bb3Q-MRzK-56
#!}5%@Sf%1GxidGBNw@jEIFr~%kY9;1p4DSPf-0epPhjI<A>&;Q0O|Q*j*1CPs-@m-(CbDE3EU6bCXzBlE<w}Gy3^1JpN6dtK>);z6a!xis6baSl~jmy#WgH
hB=QnymNujk(u~aLmFM~UXI&^TEd(-70049KkNl|vx$W6y4-+vRyPf`7|-v2hXS_BaukNaM~@+02OZD(140c@ILjW2op}l?pL!8FkS2MP+&+Mv{odCO`)s__
;AxcKLNH}A_ow!!#ee=WF202|?B-~0*?rk&L${dG+|#P`aXb7!^HCOcD}Vqpczj2*-2{ff$H2|u`EoRssPuJ{IMh`!z3Z6URyG+CqWgIvH)Pf8@|5=IF6S_}
z-%h;k0bF>QkbNTcIo7JfcLEpZkyp-HpoMYVF9OA;sX=aB;!2WP$4fSGz>5?P9)KCasXsm4u^?o3td$2;=F|il)X|5NI@jVB^g2%LcgmccRDBQ`QDwaad4O`
u%Vz@peSnBeULwyu|q=gLuOEPx{98qRQi$taQ`jr?R#@X&M2Vt9NXfU9vU9i)C`gO@F<2ys{o2cs$m*ui++H#6psda-c%N1|4Kd}w?S@l!tyRa)<fz7XIO{z
?JSOTtbt`Tz>bbearL&mGBIwK%azw*@?l+2;{XQ(Xa`ATv<Wc=*E<r9<87@qhmTwdCez7h&SvzvXF_S*MBW#8np*Zbh>l!O;bFBI#4}Yt0bDEAf+H;s;2FkL
x@#qNbt!hp0JImVH&#pv5Yc__!d3~C#2wYCwp4f{;(TEBn1a}3AydS5Mg~HVjGBrkA49il`BTgtlNm8pFg5AS`kwW1T%!iqp&n^>h6cNO(3`GJNegFE?)e{A
gJq<~hg2+bocG(wEt1-^;M@ZF?b#FHqK1Ig4(-R~EZx~Hi^M2g%>H@bkPN!Ga|^i^$q50_SIXrQofRm&ap1h!TD(}=pO}&{1y@pmt8_{3;M>`8L1m%YVTOUo
Huy)Dfp_zFUOYJ1x0oY`{?66HcFtYZnpchb)!Y`!rzT6r&E+2#Msry14v@C4PqgKo@ghm*c8EV_-!W*WkvgiCU{p}~Sk<iuT#t7)`q!n%x40ajkD87!GCi}X
KIj*PspxP<b<?ALy6sKd{|<XT$)s|`NmagEySM|M73`MfFmVDR$E01s<ot|=FHkCs)D18=BaEs5j?6tkz);>xMp4q<V`4>ul7QwHtGW!l?BB|Zn2eF`Q<Hi_
K2kd2vQujv<x#{<QFd#S5Tj%I2w8UuS0Vd7l|Q}3>S6|RlcK%W;08l6j1mQ=;X;DP@1(UCxOK2WLueS2oU4BKv!*R+6N}`|Z70|mme~1~bUrqr0fNeqSopf8
fYg?x#Or%tD3zmy+We-Cw^B#yzwz`S$@kt7v%X_Sc9lM1bOXxJ0euHzp{F$90zmEhNp3dTg=3H>YJOc~(~g!Ss-!yV0$`3oK}T{>zosx6g3Q!n1B<S2gXdzU
7s=a%uh`A%k<iil7#>B8u!8XJz*Sg>)sUl^W+4BvDeP2W9K7r4;APbw8$3HIOXEI)DyL^39@*hyRaV%oW7)8#cgJjL6$dcxi9X42!XbC9!TRl0l-fnfp$qx}
H1QNG?xMA6bdLeC4bXM9Lyx(rUf_(xl+sCKtTl_=9;S`>y>o2~20oRc>}?!Whm%Z{gx^<3eZQ~gyopz**j&MYv5~p>89#0fsoLFFs}+JR&lc#V=Vi+{C<{Ub
a|v)Z`8tafa>>RLUFCRcsT!N?x=ROSEx|V5#!63gt@L4!m?-XOj6!W5KFHeReJ#)iIO+E8ejSG!5m+{fznvWtDjoLjoeYr7u{H%p@Pda(U3g<7xkXZXQ2I@X
%F<p#A50sGjdpKw`(H|C?GRv^o{`~UsNvTe<-P~ObGQ&v_<m10#Ns;Ei9oP49|cDQF52<FJLo1?2M1|#8ACPN`ub=R!d&ovy7cCQL9M$xh;URKK_;=3trX_S
eii*1QBc3g6)ZM<eL<}u(_t&_fglY?eQ&rJBR>?&pSeBH10XImmU&t4{S6*2+_^7eW{V>5jO_E-Xq3kPRryS`jH{@7RM==Ocrc`ffYo$yv!oR_gcA2-LKq5H
aG}Fp>ZAQ%(yXhgED2SNX$5Q1E9j&wbkeVLW*GsrIeX~CdqeQY(fbMJb;^DT0iMEoHx~o?6nA$X8m79R1z!2Jds6KP5=R9#`1mZL<2>SavvF%flTrDa33k;b
bhL<vWt<$p)I1JKkADm|4Hk32y+$i*HQpR2!kalfvnsl0^gS8ZCWhHTUjjQCW_QqgMnDHBHukmqRG`}LEtd#4sAlMSeX<nvKe1|Q>cl@hq~vZo6xvElT8gDc
>_CNNOUTO#wSKOemMM3oag_O&P~-!uix(*p?;vEqjZ+KKPO>hpDCTrku|hc*o-k-hg2R&)wlhO0ffmd-Vpy-aVUMPKu>Oy|I-&y*VBDhsj{eMcY^rHq0f?JN
86YWYzu95Uu`c`CJ;}T8oYjLW_=FC($cyeUm?Ug>so5Z+G>}{S6AcQZGl`9y#ohmAFD&sakbiQ((u+AfEXn3M#*bDjnKyjxg!v97m7j~VurAB*fC&m)Z){Qp
eR9D%GB))Fo;fyHW(^7;>m&<<h73o5sY*}|r3sG{LSYNlcWZn|pFnw}XiaZ^P5bC66H584`Qx2>Nt&zG`H=LU`9bO2x;T-{+u+93=X`HF{=Nxs-cJ&Ye~O}E
ycZ0J9Vjp6!nb_J6rO2e`n&}X8+7+aCCGvLB^tt7Cbht*a}Y61&rUp<R0dq=S5&ln^?8JNoWsAUDcJAjFe~w!_WWB|+l#$X5}ve($S?TnL+SvhXmA$gj4?NJ
ivQ0UtT%YCe2@KN$VX7s{!t}X49=0!jq^R9b`s?guQokFz!+m-q~is4&Z6DBSe?er!V$M=-M!ofJ565l8%muG;y~goVrLh$!ONE86A>JFJ|kat$_<s<OB+#@
h$WW8v1TpM!AiXdZVzV~t?t8dkM90El{cBX&Xw>$(X(ZUckjqKgqgsz5$VZG4%}&ES|&4+WBD;C1~XF+8X#=OwfaZK8v!aVzkgGR!b^~skn<5NTr;i=FWGCg
i#Wetxm&h^WVGQ%_5mC$J#j^>zL#Mh-IA0dL%w<UP6=@;?O`FG9XrM@NiXH1{_x8ekJdz%>Ts}k_M%*EsrH@q#tt|u!!lNDcFl`y`3ME~Sj}*i{J)DXABvGB
%`g*malq~hVokTg9^u-t1#Wp^SEY%VUcZNj<#+RcoU?>909eGzm8uQY4(X*2kO=-B<8l!C%>;jl2RFW189UtM6TPB2!~q$KbKG7}-trFiQhZg%tsXQJDbN62
>V==3bLNzVZfwTH^5y+=)>)7UU2hTGWMl+@#)D3S4qfsPvrUuObbWxr?;{8-g?kf<JS@h4YtWMzd9FSXN099>J-Ib)=b4DhLAQLx=6i#=tkK-9klt3b_`Bu0
mjs$TX)L2&8(=<y@DI?CI^r5@qC~w!TABj3Q}P9bFQW8I*vhC7Q+sNgaule};b-T>WEODl*fedpiFhb;AYhz+^I(N7%rFeS2Hs&nq+ngJU6_XVH7W>*a()nd
<zL4Q_TdRkB6eUY%`c}$fP{Jkp@srW<vjA$zb&HyW6l$d7?HS7Wkb5{X!R2-YXstPUlJMyt6iky?M=b%5%lFgFw25q6LX9H+XHiTCAiC@-S?J5emJ_*Q#+V3
&526F$*L#?3IlNb!8JQV&k`3v#bt<#K8A3Agd3VqC)SM$)t_iU6GOrR#Esf>Yh!s9|7O6Oe<NA)E>0guN=y<S*Fcb8=11bcZoI)eIrl^c61$lxq1Hd}Jp<)&
CH`hFr@k}m#Z?~27t$n|AQ>+(Sjl5eb_>n3;f2bjB9Jo2t_InNNy*(hrr}I?W@L<<U(W#`rG%$wwf|f9J$9$9M1Bq#Jq>N~WPI|<hR&1Q8T#D|9G3;o=2@-&
nmfwoa#R|;T9Mj5U2oHND`N0cWEjlW`)_M(flZ1S13l&EU96d9O;Us_pE~r081n^~SE24Z`macMSX5^V)Xbj@H$fBPW`(Uh{QAzEBu5w(wa*p{&t8N6+#wQc
{0!$2v*%5M!58lBFT4G$;6Nx9@^HO{%`X!I%~!v(x+7=9E_xUorjJU)z_&H`;#eme{T5_j{IEjAW&H&NrxK@^1yXnoo>*h!A^pZBHOJy-(9lQYX_$J#6)pLI
#}8=GzIM<d4jj=DWP8m>)LbLPStel5#OLY4;ZcKOUBKmaX=&vQ`vX6s)REPw8}UE@J>9v%R{0pG^ive}Kc8sAQZ9`fWszaLGY$!#x}T$zO`lZ5m(Oh4GpZ0?
dNDQLM(0Ht`GB!1F->E;c*HkubSBOaBPPkz?sV8glLVj&7wj4N-SGaU0`KNj(K-ZBac4CpzZlG0I0Fb=-$JhRlZQSe)2u)_t$`6<;vpy-6sv-JPqHF8iWq&{
%2vFNvAGI;Uf!|{0F&5=VC{?fsezXGJT(sR);G!AGb+6Eccxt7O43v$rgGxeDqN2X{XuHuE3rajhw&1(%+$kP-+_8TrJ1Vp9<z%XDg3^XEF!FBwZEnLP3N>X
6GGrVs1;@?YVoK#XPi#thgB*@0TBC4(2t{2<LD+0dI&L{CjHM(Q$16gg2lkMU8U>fTV^!{mFg)6y!i}K^)OBvHU8N+*};<OHZX_NbN@I<p5K5N3I)21zML{z
;jn|U;)xSbOW#K9zYna1K)<X0?I4?ZYLmQVyvgZXFk&Yq8gj&QJY-8SIGT?XMYh;qV0n5BCSzjMS=8)7eig5h*+=c-;VD-WvgUPh1W|Ad<B4By2+;|z%Jd?J
=%FCcyv9X~qB7Y<v!Zi=9$;%?R%iIPB&^s~!$y-VyfTXfg&Xncctdj@RWVI>o{7UisZQpS%+AR17kq(X=3|KW0pcG7GSC(3Vz$hHb@ngaO<k@P!?Lm8Rh-k<
Umjf3DOL9Q_d_%|A#LV!o2Vu}_WtWiH1cj5#pC#uKn=CxqTi~Cm5#91`%88LGhPTyFVf~>6@e!+lBE-@g0vDMTxT@biTl~9OtLwqyf<f^QiN@<AAysD(Avw^
jyu(~ybkPeqmWKaA@F_owg7pE*Qzp6>@BiZ!7M86fLYUp2E}?7WwsN;wR{a{MTuvlQ6Or%_^tO`w+>o@MQIpTce6A-jP?pEt!`47b{)aH$a%_-12@9V7BDnK
7(EKfw~a&s9F9MBxJE15+9a57N2Pe5!pbr;0U+4ynPzC`6-p^hn`nCaX#J_L)DA6&2$#W-Gx@-;T%C-f;GhrA1_b|s)=w1}DbsA(Ktm^RhPwrw8Q#|jh@S0v
5RX(xma;I1IyH2zvB}r9(>cr*zyc_BA7FP9Y5IgHF?dD^a0%&lNEPm<v8B9qMoNblYA8N)Qd)Hwg);4(S#~C5qu+`bG8@7jt>7`v&?7+x7bF*C)uBVwIpUm-
Z3%aibXjeJ;=-1(EL0&Y0Ug_L^ni3iHhV2x$PV5!A2EgE>}%EFUje#S&d)>RS^dER#rHT7qIn}s05t)Q$+uo3qDild#K@ub(9t*Paj&*YFAZC9+BolOKot=F
@nwd5fh3>4fAJ)%+k)%h9PBZrL%G*3UYn6qCf>;My$cGbg{;+;JIp6WG#dW!`^A**l<~T;unYr{?uERqd=y;SrP3tgw#$u2W@!#3vv&g7L3?z$9@p^`zD!o$
p}>8$$~ikb7*d(&d>uOXeg<pH9=bspcO0^F^sn?0TC`^mty{B5cP8`Zc~N*ZDgfwo?BP{qc__(R-tzkFp+C$Kxz!cfI=>s@7&2C$ovt)R0%G2aS*pzrrFns#
JkZkmNMy_q<4GxY@~sjOM)V*?<K!72t_d(KyBumyFESs%heIqU`i8LXLQ6r`sTe!?H?$Q2Prl2M;xMxK;5=cn06b3dTV5E7p4$m84cIqmJEJF>HyWt+)gPLo
A_xI_3@m3ETfUV{|8EQ-0Rl;?bKuOS^?JNzHO{eETfw#-N%qcD?+)%*#)Oo3NtKexTOc4Ug(rfUvA6zLbSW}4Z%z(Hm|GA)K;)@*p+UOkN^Vt9EpRP!s^vuc
I%V0@NnX1bQvraWSuR|eO?Xsc>f~f13HX-fwTOQXcy7sNvyoyGo#MUr>5oO=XNbx*a?D-y2`dsWcKP8e)}5)cvIVAL$__pu_DsmX+8FEn54+FRO!CH}bT=86
{+gI;l)1e?#~1*b&5eRwtPnO=EzK@L60jGf+TDSizneJV6$-)QCI&{fN5(plF_e}jG{B8m!7Zja$r-!yu?^9acm!rpUJV+hLJZw;)}8397dyacSO#0VNEZO<
S%fUlsyX!Ho06`=)T=zTDygu>S%ra{X|pgTZz;RFubwMX!Tbc@HNRLyKRZ4v__^8?MpD#{ooJZ(zvCUC!7^;~5SecyhDY`<ys2Bv^bDzt+&q5q1u2(8ckY=z
d8p(?BI<Im&7Ri7_RBY?S6Edk@&1)V)y%fY6T=GEC78HRTc3<4M?f}{cOIZacMcgnKAW2(Y&<*1tZc1D_Z1>?|C_+jP$#7@W0~H;p#-5d+{0A^46(js9$Ppb
;CSW2KGNGt!pZychGepEje?TG{UX8mqte5BpnVQ?b`3)zdT|o>5Fy<`GI4hk&$LQQzY}3gW;`E`%i{r_FQ6F!{v)^R|L~-=e%EAinJGR<Y7E879AN^dv*9u3
*wjAb8C8TFqbyRSKDG+)#1|w9z_Z>S){7uha3r1(po^h<R}w;j>mS7;H2MWCxvF8lRH=~^N+L#Z@z#U6j9?)QcB9Ef9@B8TV`nQFgBbgzZ-OPfK;U@Uf$F+X
S=U~xG&zP~!wT?eQB9|Sn!(bTYG3k`i8MKo`XX6dTu=eUUaRa2e4zDEQSY$z+^J%1fLpQj^x;oAGh@d=GC>xdc4HXLV1n-mvQW_DUqhk4TrzQ#`JF}#s3mi2
+d}60q2xN@l|3ov$Gw>%zXvigV>Am7@M8erWvQ!VAqR&OW#e=z#!tGOUG-glD`;JP53c>f5;<>29oRQDiEprJ0<aSsO!UOp%p_Hx)~2VMb{ohtID#5W*0#R2
=A>3q0L4{EJ@p(PZ<DifuoxC);qRDu0QQ}gO0Iqguy<7?<>0qp60L`$Bbt_LB+6~g6q;Z#n)2s5z#rMQF@@##zM0KwbZqK}4YJ(`H-5iJ!=~Hfaw?my*b#Py
BfD%q-F+<LEw`_$KNN8-qhEghthroB2lY#FBpvZzB++N7S17;Y6=d<mD^+e>3Q=nls^=Q2fi|8z1<)r`b}Gm^$rbQpvP-=QMiRSuA!^bBB?Z8N8vezd#Dc9k
xETt};O445id+UP5J-Ohh!A_dq{r8EI|*@bid5|Mf-rP+LF9wO<0WD9<RdK283V@fTZ8<d!`V*G5B~q(oEhx7>_jYk*BmT<rqzQUv;BjKtZILL5s9kR>A1(P
!hjg94Ga2RXq!nq6)X>kr8xKH?7$y8ur+k6ddt51HL9*MfP)*h*WpuGxtzhlKI`-v8j1Ed<7ytzljyWp0`ufl;`Yc}9I`v_HLYjZYioUMr769S$k6N2E>dJ_
loy_13`1;%#QE<7d7ZOTvkDRj+J`TM_v#J?K-ymTsXrZMUP&%F{t|9RrhPBNlEP(S=AfvXr;k%!CTi@Z*xRmSd>S@M=ZLes+U({d-JDsWveUn2Ho}T<=NWIL
zDS_0ubdNS2ra;r)2>g7yYC7?pYXDN^Q_jxtTfAlWZC6M&c~ihiE2NAe`lX1s{2dW#D>-9j^4|@0L6B$ymDuLB}%jGq9L*Hah_7qs+_kahcb?uDafCyQ0-<}
rlpN#de7@Mpnm1YuwlnN@ahEbxa)YU{<e&y=G~UMjCHIa@Gu<Yxe90|SBFFZKu$2~ajY=WG7tbddV|xzJ$FRI#n~*`wq+FB>4(}?IQX%o+Ma4P_zTl92#Jk<
8i(c&&tZ^a<|t!^grVp%U7MD+dler-+y4Q)qZEj;;zrJYUhu_@FSKWyBUywGTrAPJ65x26H^v!bE(wpmkE!j!)y(}iu=}EgP2DQwmmNtMFJ8iXdaX-!pPDi@
O+y7<mmUJXJ-3^Njro=0!29=txVGqItdBVpKkKR3y5Y3yWuOo3gRVB<AoXrLE<rGaPf1K9H1OhE#LbU6Y_V6&F$^~an8d%<gL5RxUq74_GJOpB>`FVIA)l_B
b}!Nzn5rVK90H#30_W`|o@AnZJHV!I1j$d8R#edF=(bM*p=`rl=jO`HvD|iMauMtW5Na_bc}hB-r17@~i5cK{i$w{Jx~rM8TP&r~(kVux74;s=K3P<1>MMdk
V<{KwUPdcLvrsx@xqoLr=6kslte1yZ7zF}lQhjsmS=yxd2=+?g=sa9LNTDYZpRkdR9ht`sSyTD6DM6>`7hx+jmo?=@e5_BME3W=_!h0rNOk7RNpp`Y0(beDS
30O(335DNN4qHz@?{FkaNGSzJgl0I`elq^DS8)K`cqUx5J{{Qq0h$h*jqlO8B+)%V(du@4^O3$KiVUPHD)V0YstJpjWlXAK6VmcyH`=>#5?^>*6uQ@HJ+Ad|
uaR=J;|O$QpzCz^94{qEROLLBK&!5->a))*@KgP-XC;sn;MVY_1~Z^7p+<WG+z~cPtsc}h6?O`b*krWsD<Y!%OX$1kP8Z|NBZ(c+-?JJ}{O*xgfW7#d5Pc}e
S*{Gd?B7@Q@PwiUO!fr7a8X@BnCaxwi%5_)VAwD&ivg>D?9BwB9PR_(s?)V|2><>DVqD}tXr212G}+(3Kq?94#f2AvLvI+hr(GZNqKT51@A+o-Y^yUOF4)-N
$sh;>uTqI1yTVsapP)3{YL@WX9dXR)a69FZO4M8P<xo8LfkeG_h7n-ep}6nvpa)etUPm=#wt@nMv_`?6hXpC{pwBcucAW{fe^UP%Beoj)eAH5XSr2i+(3Gxg
gmVA`m~?N)^<OA63BU})Sl%pjFqbnfPEofV(OP?M1Vfa5KR0(9oR$4373IiJrXGzIdXlyy<6t?6l=rXpL0EByF^705?P*Oty3knwX(M$`IB5tm8$j56hk=VM
LWEPio`XL$_Ev}OjQ;!>i9Q^zIeCJ#aYvU21gUbFou{*G6trB9h-s~XWP)a_m!I|#AD=OtMk<xmbXMsU+Zq@}I!)TM9x_MUZK%G*Oc>dUkaap%T9{Xt$3r=r
@Y~In`3kctj0MNDm|f+}*KWt7CN~nJQ_w}jfcUVY$dudn9`M$x8}a?<3uUOke{pTT$Fd{>72eo=mL3Bcw#N(rbT1$FhP<-pKt9)z)Px79Bq7vs0JcW7mr39S
*Gj&Q8A-#VZsxVM@YBBn3Cp5J<<zbJP6A>11I!eA#;S4>MRdd756luuqD#i)$-45NLo-`X+_!r-vHk#RngtO7s03d}_1k%25D8*ojlMC~&4mK1s%Dz5wnu;u
(*ZQ#7)3f-C2YAr7DN~d(L5KnmBh}-m|WZNN$q)0FlUnN_pUOPvbeh#m@^Fjr5&U^(oiBUoj&7coy@o7w9aG0rnA8G`-=Sw-<McMz(lg+XP#JKQQ^O?9iOiK
gcX4lW#MJ`f2~oH8*bX&#xG(Uj}sP(^3fpKVEq3S;Q*IfGrXbgOX(7an@+1VEgfd|9R$L$^T)texh=fhG>#7=x9gBx=ZNze<W3hH_CI;)u2pdmnq$5iiubDC
*9CMf%)4(v)>aW<Ln}_Pm<KU5jy*6tl%PSAWcYyxgU<eebhv(1z~!lIQZi`q$P2J*TV>vWR}O8}S(do&e+X^CI)l`E>#3n8W<1s&(oo^QodL8LX`B;^(_v?1
T53FqJDICB$-BgQ5t`%|IgfRb*tXFD6a?eR<4wEm5%=L<AUoMd6mmioanyi2UuCyunrsVG|4`SZ(Ix|)HB{GP*_hJ$fn^<AQ-MV$aye)cQ>hSgkkMOp+2v;a
`3UxD>I(R^d*a!HjZjC@wrFyw4X^|iQLIa!#E8v>XV`bEt1mH1I^ArdKS{JWYz!2&o|Kqk<P-zYJ3o-HszA|AchIP!O0P+)@VV`g9wkI;>)P41I~R)>8V{L=
adNNEnz?T(>qe84RaW21wJ0E<L{oqweAw4eyPgJHKx{C`GyaA7Unj2ajGD~o;@U+={xmSvZPlJtNn=C3PD&>NVxw@RVlck_;K4k^P(ZH^xb~bqroH~CpU=%C
Nyl!KMVy>o_+UNrb`F37VPcKr3ePlXg2zYg!dWs#h4$>4{`6pfieFq=4{v6)Vvi$2{7h*VY#(=w*nm?mwsDEwQM{^UdriH<SFw(4Xm!sw*t5XjH0b&Mr9|-Y
=8;5(#%w^({!)oAwUVe}DCNT9LpAr~DEqjrAc!%h*k3@aHt3Z`T3qNSd^-G!b!mVE3aQ{8!*(15or2Aex;b;t;F~z{Kttg}WYW45LVZ_z%yTw~V>9wTKJ~}k
ymKvUrbdN|?&B6^`}wo%^4asJM73@@%z~o1GWRQ>XnwR(h9rcH3?RACe}8dN7(@~vYODGmN-&25vDt2oQ5IYk>|{YwPkHNP8T1+x<(WngSaH1%VK!D{$;u&h
kH%`ht;pm_M6c!2LjIT&Fc$vR&YKn|a;8WCm$LfpJ<vUK%g!aNwLSjddV}(ePqNtDrQHp%m9d-J+Qii!y?R?OF<-#rC;da99VQDsI4qJD;MhOzwyuC9I1}bX
z7163cbuT~hI4LwYhf=Q2lwK1dc6~hknXVFiU3UHow~`+YmfGdst@o}fo|@eU}4H)x@>!_9}ERCkGw<#Xx{x;YE*VwEr9HSZ~7-_X4{dk1|DGBGHfrKqFI|i
)wL+3(=-I|9(q(iqw#k?ku0byGhOM=Ll+d3#NpxztHRzf@QSr)CNkD{UDq@Fl&_NfT-uj<?MZ(O-6+4hqRlDYY?L-RMg(XvOe+f%7xRl-S;)uN*o<dnW+1^S
0t0)Hr6F<HM@<A1*Pz?OlNE8@|13oZE5uMUy2<ZHU3KoRF{BFStAAgdTil=d(lrmf<?2+8oG4*)p%d93PnubQAn$hx=S9Vcy~<+<Zo2Zt%lvm#GghM^ifja=
Z5j)&qnP6yR5>L=r+5z2zFa(zVdG1RHq0K%5a6+Xz(qbw+Iw|f0ilYmO483Yqa5S+)oBPI+;t^QGyyZFVy$9ct~f(qK(o{_&REQi>{<O%iU|xl>24Yc^7cLI
9HHz~B)uSGcmUfahd5)W&(jjN$K%oTyV#NYwGz(jMiQj);AP5=>w!=4=oC{>ZSf4yp7&c=j~~|5smE(^6v<+yv5adnk0aDhyB$cwfJfcjv`y-kY;SJWlQm7R
zv-|8hd&U<<9=z~u*zGSXT`bUH=0i6Jg<gPC8Ud`%Bzkyf`Ra9=e&cNSx4RUM%Wn`@z<hb>5&fO`?Oj}Kwto(1a*7s5qKnoMgEMW59i7eR{tQzyxt&SUEZA6
KLQN)nEmWj$Vvc~JyzNh#K(|8{rfa3DO35vUw|05Ms}|2WBJ3aEWGvJYI>>|bZI`~1-1%fm!T$$y)IYhGyUeD5R(!ylbjYto_ioQ7XG2xf>nN)0-!Jus<Aaf
AiuWQAP#14D0NNsT;!#Zj<M4$nWnzb94D4?bXv?B=K$8a|Nmf!v8IOo?vb-7RGgmD&E5P6XJP8iRu5$FA9BmZ%2gAm2aa93w8^HF$L~u$)abo+vc^mtLupvU
aIkH2u0F~xx52%w_dRN%xd+<4!a6sAt+jvxn|O&pJ+Z@i26TMveOew`&has^U^4j=ZF(x8P$(kII7;NMXhQXXj8&xo=aciPR#%?ec;W^KeB5{KJb|a^r#+hF
zpw%s`(~H)wkRBE$QS5o4E><%ln66&L{9=U4muVaNet+Bw3i?5k4r#+YcJg6T>EiHpHQbdKPrn{jVSqnvL{J?cBw(xV99zfr3I%(qz`hOpNTDqS|&vjej$UQ
1=@MQ=`|~*4b!%_2L<^iw6mG(@?sLM>kuJk38|2*s<VrDvuMFYfNOK?*8oc)3TEW4df&3ztSCrkP%Aek{!eoL=n(c{%RzJFEf;xlq?-eYwx&P>Um|x#ehjj%
GOpZFScM+Gxhuq`n`~@7?>r5J))(RGr`3gMcXnw(!Wz?G6%UiA@ZnoU43Y8?_cqIv!Ij)XC_9QpUdxd@jXu~IYcVRDWUfmxim^<Ijv+W^1~p%a^$KDAZ_kCi
OA@Y@$N<4EsP|8?m?Tb(o*IhvY|$nI>@7~>o}7^;#$r(%^jiVAlIV8K<9_$gA8V2Q{pAw^`Q4Z4Ds?y#m2IjjM9Yi@-=+3*k%CfkZg(+kP3)@J_ZJ@U1PPNt
CqMj`;tFWPXNKuuQFTy@9<2J-=}Pe<J7ksp?x-*<oR+Kf4$t`aDz6h2US0o1Zr6qg7y@W6jZJN5l6L-0$G*IJEOX}^-xGQFRy)a)Cw3wEmQ2D0Rduh5WcC6s
x=_o$%nZ+uPT&mB*=$~gKS-~#L~Z%ti)2ot3S~zN>BY140BkLU-Ni(<gxV!>oe2S2+=y7j1Mz5R0&<!!$5Y1Y9B--OX8cVAw03yBp`sz*Y^*z~4aq>2EHO~x
K@G8C<DS&&Ri+o6+i+3=b};E-)tBA$M-`_=^z<<MX0?cgG@ZTcdJAlcSgt}F4Oa`%T*ujqtcRP6%obOB>7HzoJV1Rtbkw1CJcKK}^7!LB@t3neEikP;bH>67
<091L>E0Zz*&kapBf|j$p)*p*$rcBM3HNf(9fXHQX@AH}S}Hfcd^G&HodSiEJIwNpkw~-xO740u9N^y>4zYfEo64&@E%JkQh8J|{xce&Ink1<@*Xf1v+D2nf
i)ya=DHfZ=3+vhOVv69{Un)u}Sf_)uTBqqg=np8x9uW%!nU@F-Y}yBsI!l`L7yWYIFQ*2Lh5(btFW#k>WyO?R@ouN3?&k$su?{E7kLR)d`9=zUa7VgznddM$
>cnU`{KDmJm(Afiz)uk2#$$)7a{0r5XFXvWbaknlsao#(bBNYwWJqGQMCsn95}yl$?&H3|qy4&HGrIetix_OXv^KUI@{nMq`F$tYbK=5DI0oWC%d!w`6hWjK
uACA2`V_Y8VieX#hBK?gRP)FF18;goI&L}?w^_kY<6pHQb~{a5fHG~COzcFbvHJtQ=N?A9SJuH}oi<|3Chz*QhluTn-Bt7vM89_IEtLUMuJi(spd0ZTGLG?$
sOi&*ckF3uQ&Ls-ET674>OFW7k~J0`B4kMgV%Ar&%z(d^_{Q&Kd;Eo}l{o?|*9u|(pIP`^ffX$)lB==^U6!_-#&|`#K$I*nnd^fm(RnLNLB9LR>R`Hz*J$j0
XYVSpF3UN+uGlBwQml~cpu_O$F<sQ$N&0t}69DX>Rv6}4Z;%?wC$Ny$LjpT!DL0qua<KZNe$`d6WUCB$_?Wl8s=`sxu0UWTXNNka+1@@ix-NQA6`Au%N7y9!
Zh1&sS8XpurA<^+&R;N1;8hv7)szx-SH;TWt73dPdXWzwAzZ^<zUm5iyK+k6y>-zr_|TsVWNaS4qxe~yA$u}eF!cKk!7Fj2=c2i;aAXKwrGlH)5`FkO+%+p+
3Imm8gauiXN19o0a!9zt*}fq_)H1xtb$sesOT>}HLTHKAazOUt<oYJ|G=J>!S-BdiqXSFOs(a5$9yC}aYR?#te&y&rVg#pc^2qh`*&+!{Gw}UsRG;qnG|kCF
it0V3S`#uEc3bx|tGIzemakDU<j!KNlue=O4niXrCuG5H&@B;65i?ww?kAuYki>Od@bh`qefO*(0fQ(GP;E<U$+ExxuW%K59d7QrBt}_WPwfvW4$xTeZ8%$)
RV~B2v92lOSyfIVFDAH+iT9=lxj{m}7H?<{e1I5yLraerCmREK83E)aLeX_xj=6RGqL)asMkXGr6*G@6Ng|s=iLL?e|Ls@KM-CAHNc}3I!rbfkabWpRiM@h>
VgRSr4R=~@70onrr)E=~%t7t%AkR1I!#4Pj_zlV1jN6`VM{wMF^~5SpDCHu*Y)qMC$CE2*MDi;kGoldo|My%z-tLu9L;{p|3w%yLT+LOvm1%<;SA(m_6-JAb
Nz*u);0cIvyR|Gdx&p1n?er8`Ij{?d4OEB{Tzs;|U|BAl871)Af<RBVrbcM4aT<QxtCBPARE;pteR9g>9N~hEB8|N$tue!7Q%|O2+jHgDuICY|TU+g&2d}S3
G?{s~y$A)PWV(K@XtvV&>MEK*W>o9SNXvYNA6RBJZn{A%*J4(Tx~<Fyb6t-k<$K!wRxjc-^v8E<C|YSJ(dnO~h&#=z>p(Gl1CIPckfNFuMf8P5Qu(x!Z=F%A
!eOspCoBFbbl%d{{K6Ysc9JXywY$u>*R@b!3$Y1x@{GOAj5C{9NomA-;5QEKu2H$~BO{I#p=#-LtXotdqFz~L8W-HN1~Ixtn&*&C_E<FoHJd`7>$$n831!_)
hABN!S@(Z!ELiT0kIDYn6BpW>3)D%RJvE+YOGYl!^@`y%O=aqTw752g)deX7)+&la7XF-JuK~|=!ASX|C!6CDIfBfb5|6C*M}~aZM%?PKw5lW9>GIB}>9cC~
%`~O|^zWQdtzKpo))0`#)kWV?D(;*u?nM`FT%}hlGS^(8wOkF6J~cQfHcZoWEcLk?(}8=C#<}0wudB}IJ!s@K&?MET5nd`3wV6dwez#a1B!kEQL%_C9_Trsz
4k~u~H6X`v<f~)uW%cW%eD`!P&da0_cggkA)Ic`V_>m;v<o;d~i)2wRll9_;-yoi_zrNC8=8^p|V5K(hwvdRk)4PWi<yQ~`AftyIXvRX&-3093$qzQx4<EgN
!DB!J6S*V!A_NAqrNFP-qx)jE^BPIW%j}X0a`tjg4PqSd5fTpfAiyJvKH0rkyEp`%nE?m*zLvy75934O<w4Ry@^SwFuoE7JxDqy3BPa4SqsXEKO?~Mrkr~Tr
?{sipyfri}ec9bF4A|J~P*So)_-BU;2wW%@_QB$SwRwE4Ta!q;rD22pUiGx4C>1IfN{#tq*1^yWRB!CA&oa8@8VR7<3-w+FY=daK4w`COnuU@`2k8tKLpNJj
oagY-|GKM236!}}t6LXscH9XPfpNOlAXjfXr*{y@y-34~q&+7MZcDkphs=i~AlsypUAs3%Qd%3azjT*vZ!H~9;erg6_Xz1UJmf#=z>jKR{-NRvDRW^nS2<bB
u1J3}fS9i7RO)lMm2yKNH$CuuZ*6b(ZB$@Q)tCOvNDxTe1n%sd3$Qg&T*ncK4as(*H1UL;3IYum7#=#a)|f;&?A-yp;@!eQ)FHMKJ1A9QPjCp1=b~!!)@veJ
pR39luWB+rMkk(E?*6)P&)=0_A7);zCEB`}iJ{5d@iKN+-lc*1ml>1ye$&)*;-q>6qmj&4$ActGVX!M|?jbI(L4)5W+y_gpMav=LMgD(Cmds`OB-P|x1%{^s
pa~E*D^y5<406u|@3704RV^=@tBZtX7Vj82kN%b~vb=EmG}Me1PjM##7tWb<&Jf5OVTCWJp{h!q-u3c~pfrAdviZt(ua%WhwDYTdgdDK`l5GI<OUb(ei5+DK
hbfkoL$=gK6j67{y+-TsV&%p)CUNOX`TlrwvK7@TfSexT-q$|_=jy2?_eo45euv60DVx7>52%>pFH%pyT2QY?#FEu?Ne}9@IsHdmblB<~nq=6-APh0d@Zq>i
<oU?#CJF)M8o69SB!0NI5GQ`a<raj2*ArcXSo1KwEVfm}XflKV(yv^pfXw%^D3}M+Z=l#XL?Nj%z=8zj-o$Li`}e94`X|$Ai~d!<)B`ApP<>mM$V#%->x9rD
H9Nw;*y9?h_Ez(Ko$+$#UbXC;LHqszhwYn2H>ejKylF0YYoPg5@&8rZf_Ckd<_dC4xLs^>r4|%8BM71CjeR4B-QW&hu?~w;XG+DVmKDgz<BQsxtdscCAp3rW
Haf#}-v=SEOB&toX?NmxYz#2Bjhc3$LPI#mblC0Z=#?`l6}p!V*@{wYGr|Rh18a#Iv?8{`v&udc2;V25__}H14sTU2ukd>RZq8A=y<p)FP+mG_lsQd?zbn>8
kxVsaJ5-{<7O))Q!HaC;*iSZ2jcda%S6e-H1T4;`GcLye@e8lKh!-jU=^GEFq$f|g9ltyEi5dqE76w!?k}G)9&)kduuX6VPBN?o|VFRliNu48F@mf~8$l!2J
QghO<h?j8mZv2QoLLNl;pZ&Ew3Qy3ZzLfa`8hknY3Ci=17*GuFs#N=^@=P3Tfa{rPLaBLNPV^H1ukm_?cYs4Op7|L2Y?{it*lqG*k+G;<lB10DK9Jw?>Ky$N
iOQmaGCH{G>6rqR5d-r6t;>3+MZeycJ~$^EJ0S=?E>pJps|%tvO7Qp|dxV_#>;!Qk_Rdwr^ob#$(P=0t!TZU-swM1g?adkm$=c}CwKl}?xof9s89~JmBiS~T
5AhLp0JPlVLS%JRv&i~d(GAA~u6=!#@9xJAD193ghX*KzspbRcYz0U2Z;liT06YeP9=V}5Ri79DohBg{CNZDCyA(?011IKv4CEhX)&VLs<!C|ri+CObLtHy*
doTSZ=!*+>uxRO@R%u|n<1tTnV#DQHMZPARF5Sy%tX!Qt=tE3^a@K9V$0)~GGcI=NyiS}n%Qx`0vWyq=9y3D;Nn2+@!y?H`pZ5=a06W4h$yp6Q0x7)+&AyOL
UPa9XhPuugSQo7#($1wT4bwPx1j!#1a9<FFsMbJybiGAV>htyJO`~4e{SW_koOEEEUbxk(Iaw>^jB&W_jigRMo$#fp++U$xn!m4DW$;dx=@ymjNQM~o3^gaL
W99y)P8}y5oj92(2VZCNBYWi}u_x|e=;cp?Xc959Q__^U7bT;3zXy3U-RNW=;J_Uxa3#b=X~RE`SJd45h>OpVZx1Fv?Ku+Otv!h{Yd-TSpAv-am>;U4`lctt
5%@|G;{fR{$+T-@Y)i*KEXEnC7IoZSNuhFVIBZ}pJuYWsb=x66CAbxa6wAB?kj8^yh+C)dfFX6X9q`;7zBZJEq&znbt8M$U)pG}xN3#^BYflOBQ$$Bams|Mk
^k@uotxGKz&^?DnNzoy^M(;Ais#h)=MZy#OP4l{@m1v6Ng8M9N1(Z@j;#|S*4HSMsW`hGH%XDCP*+n$OVN9yas0_iIn)=PZZvGlY6iK^ucFy^9`q+!=&8?QC
>ck$)@x?|MRz(u{q^V47SZu^{d*VI8=tM8DJ`m+DNFE<Os^r&p3PVi@_*eo6WIUnfs3X1<B6O;-db6^3ibB<kJ&SVJC2w(~WukBv_<%Sh`o7jCLs%z=MJJKy
&zK<355s1H;Ehx+no^ZTaU&||x-QTGGv9Gbe`IZuJ<>4|*IrmK8^=^u#ZbrVbE+<UxD$=ol~tOu^#61<kG0D_ctv9?jY1dND>1@r%*l4iCG<-2bxc~88F&Pp
EWTyuy#|}*#p6ifX{*U(71}tH#5hV>f?tfo(3JpV;2}zK4S^qoK+b~KQBs~NjX}4IYMHZmY`Mvn=<3s?y{OM}<ucWV><VEBg7q}L|3#W2zNfcgT2d++h!vwV
)2al-#$7Oj*d)#gXHdw7EtiGt!w&n{efV@`2N3H$Llp~5;h@832T?1JDGW)DE=6|&>29s=+fQVJslS70@=SyOIvQ&?+iI3wrY)J$HBgr6xHqCy%K`LP%#=`3
0Z8Zsf%Bi*(vTPT`W&#>1Jx`z4Zch`cZ^7F7w(4k!lZM|L<xA|Wi38g=XM6ZLO5XE&oH}vuwW#TdIcSkGT}3_aGb<e{b{R-%O4ML7=NfL^z@*p*EdexuEG(k
_c9^Q9moDy&aCtF)n#sB-SS;_Ac;AJ5t%<skPKYcwkY))li;|)6%<p_D5Y)2*>4R}5x!8_x5*3~{1F7%Scs1p0!)9#W1eXf8OdljfGc@xT+t*-<YVfm98rRk
ZyZ6rCBK2qvp2-Jy-`y~EsEHwyBo@aPA>pncTs%Aliw>KM#fXeJ;k|m*J8E$V+G|CJ4ugDxx@OvzDdxXoh3?Dg9r2cV&bu@FS29@VeO#DaTMrca5_W+02QN&
dLX=C)DiYzv>=r{)i<cNb5sOS@~(Wn%>x?&>ov<Wx;~mGrOp;`({&ZmA4Igcz;b0Itgjdw4FM6|^%vQ=8>>via*ukG={b9^K7J0jXbXCM`#mmg{6P!32>Hx@
N5bDB&m~2jY8($o^rOW3UY}4AbrljyORbh&pX62)6X@0a!~~P0vT?{ZDF+!Ib~AO(je7(m$a^<?7hy~Dr$U2bxe`S~Iv}*fsz?XOfT(}~S-yurwn(HnmGJ*Z
p*@g`Uq`>y)$I(gF##UnTAG=j!t7zfMX!+4ocMwuim{u=)L^+dv^@xnJq)~U*g~jfkJ@xIFkHCij{?HyQPpDxZ}(KtC3BmT)V&&+uSKH>AqlH9EbHwfNX{YL
PPqg@w=Omt!-_lKJt0#aWwqS2d}(Z@OP&I6AJlrlCV0;(ES;p{4SgW=)KYvE<rGV<S`6SW0qnY<!db=+2-cTF;Oi4M=EN_PZ(hjfTewu51pFD}cd~ID2R)Ik
TiKlgf$pQ*ZIQ><e+L*%wA_f|e}*$2t^2Z%0S+ypC+BVamzCMiX_0%$HGMPZ<GQIVU*9(P^i=p0r85)nniqX_^$&F@#P##ICD#a<DI^9$-+ay+hw&$6#V;tH
kM0(e`#Ce#{>d^NkrF|vf0W;_1xQd3%^Xh$;Wm|P{Ags^>94pB?}!^{MSF!NsTPRhXTHh}7s9eY4&Xryqox6|CNRkX`6DLfSwosF-uHrk_aCMN245WRLqK?s
s)qX+aoX5ou9)Hrois}W+pOzRpS74iuam%MxRSkTmKXW<AqSBr(9)4@Q2_%Hf`ExqW#hXwLKM<u8OEo1SPSHR3MPF9xx^F&S`u&2?9c=wKV~_=-^(C4-P~L)
G7trqjTb^yO5+#@FNvc}HpTeg(^n?3m%-_OjqjyWqslO<V&wO>p>G#r=XW#OtLzKfn@m=4yfRa{gJPc@K8MFWtF&z|ErSf|6U-(Q_6nm-_9K>lT5&++Jr=<E
F-3d|0$B1TCid_nKWD7krQDXc{K9<rhr#J^Lqi~#gfj~mO2#QZrU46WAddnhx~^Wx!I#}xuzd{qi&7;!((r-G|LuM-%!DUD+$ab8X6)j$4e@}6gv*r2QJ&?D
EGU8#VI{Q!X?yDPB;Vd?cVet~Y?rZZ)O)f*n;<*|A(BYj=X)<-5(>POwBg_jTl65J7H~7LH!<P6uGk8(VS;x>%EkIzwVo#7ydfITd+0YY=yHs)OJg}+*_Rt5
d~@LE1IsS1c=w9~0AP}i#QC6bsk1-(N`i(a)f;dreTCkcn@fwr>rVKrndLE&oErCh=-#vO`K=_6grJwCGp@7BAQMCcDXCEe*VJz|s3w`Ls34Ak|2|cbdZj;S
#X64Z@jIpsR)}mdSU9(-5mTBrRCS}Cv`RCAi1}2Xzu2U585@CEU3e_8kx6E++g`pAe6F&=F;?2QB@!L!G!DbW|Iv4dO~F&*Ji|T36_*ZHdlFoM=s1A3XB4?|
t5MXc<H0&|aJl+z86@v<$?dAPz*Rlb&tH9C^&vsB2$0Jh6c?X^&Y`hCgbekezjBB*T%bo8{xyw1YLVOKR0_Ij#CYGvYRm4HZ4>rei=IO<NsiI>U3I7AoMB$h
aTj~jTm1a=1$@D!Er`~RYC=+7!TczpFD3O(qjEwy|C>+RN6bN&O@xY#<&FAcz!x7r026@<PZj-7KB*2KDJEurGh)E+5pYN=es*V?i1RRNaSklkgng${$E9cm
H;{7Uh0JXfwCVLz#9)<N^vH|_$?ZWA03#{1zdklRw*m1r3nW=e^v~Tl?iEAr>;?fM^>;6Hlz!eYT{tH{i4C+oGu*0#eg%^)Lq$#Y9}h{S9L-nx4=5I=VKl=p
ffM`H-XH+mDb=`IZQ2x_Vd!h34b-gtHF1gfj$v+dBBt5QLJJ54{4u~*UZA%Zn)BOJxVW%;6MwrVBH>juPz?q--KE>Z0_wUhGk5QbkAUwFz9+oxtOU!<oZP`>
@;I2wt`+nhDPxyIDuj=jc?Uo4eRLS{mIRSb_p|z>X!NbE>-i#5eBIA%vF=53IP0P|F381dKB_J(KW}h)l_22eW(Kxrk0`UW+;Q;M`7Ejy>A`fA?V)|ZUIARs
o>FK_%E#nihH}7y!Dw{o>N7dBM=P@La^-<<EFA%;wwi~1h-x+ekHt_$1-v|(gb_ZdzE$rEJX-hxcSGh%Cv^G%2YynOZ+|wC&XKjkE#Z;5OHb}eh<+)<Yv%7L
Lr+@1H5LTN?yH->Lbr!m@3m9MY`vRSyN$`p8_L*%eL1ZT9J)7${QI9(=kN6S424DTw>JoV9{XrveX;A(6}LL`5lBn8FpPP60Pn+F*vpSw6uz=w3cQ>QS=*7G
64cSQ!y?4{b6(*f;cIVXRQO^C7>trw7_PpX-3XuSd_^5~N)yUhBIn#qM-SXCjH(@MR8SgekXBqs(e)anZ6qWbehkfEW>~<0+4uXB+8vO6Bza*r<s<0qWn4yt
x`mGN>^b3`IEzM&e@fZz)~R_eRd)&;{}Sx}?q|oiHI!avV}7kis`uFMFMOShG9i(RjLyCdB>Q_4YZ^6I4Vc}^VokbO<+!dm*FRXuHQ1#0t<}K#75{%2or972
P$5fmfm9wQEMaR9Y4*rt)cR3{um_|;tp%5aAkp?iZo>A@E1q@BiUwB&58Y<Yt%*Gvsn+SZcfYI#x8x4u2ftJy>djPi2enqU@>Fm2L6F%UnOAhp|7gp?>H7X-
7`PR3?VBlarjUcu=sWQ2MVOkV%c?DLv4Zzuablt-cR>PDPo5RT+9vpZ&(i!sRnPT~+LL(f0BbK8t_!|Dzd>oDfLWcy079Q(g<<9jjPGh!6lNmrbo`cO@1^G-
G1JQOs<EISZR$8`CfcM;6^Dgby4JhPcw+4Ks?Q8#yI~$awWQFzL3HTRNemTV3vN<qX}Aro-{#~EtFq@JL#6AuiWFO8H?e}>ABhs&&?#kxB0x*IorLeVmJgeB
kEQy7M8ae~AamA&g}um<B5}vQ`}#tfP_nIkt|8~s@AI6VC|}=I6a7k@5ShD7Fz2j^CyrFVf71<;M;KuzUAcDpK{aCezQ-Mp|6Mm-X^j0D{>=UGU(FX2`JpLu
16^{nGS>QcT<Pp~qRaVxQC?IQ6k&hWTm5oLAR!_VL+Qk<sD)`Ly6$;4!!yLr0?WXEI=K3Xo<|5<l<Q}ib(l$<6PRhfF@6EI$=W{X6uj)$@n8XGpe>UR9sJ(V
x)WpXYOwhNxh3Mum}_C3oB`y#@R$Ckd)T2;bzjnh@RbV`OVIiRL{?VdEi=23LH-oIF(_Lv)k9o;V!oPMe^*GH?oRzQrixA*%Kz(X`$(F^{_wy~E_?jcj;m|0
Xky*5aWt_u;x#}un}%DSvyMu3uzo$I6n2lFS#2Da!mR=G_>Hxl6l8kb5W&=p1fKXBt`4Mbk!n$(ANYd9d71gLVYW}}_ig`A$v#Y5(hFFO*rU>ay&lg_=*Lsp
5MApP#979!$4Mjcc2nJT5flJ~Q1Nl#BX_V1Ov5V$h<z{&wafXHZ+<7H5$5(G8{%MYN?PoN7sIa?ZHlu8JsUF2n2>uBK&4$N=p<wP?nAllTnckK-t6C!FQuPE
x7nJ8@K2US>SA@xK%1NZ+0g-x#E}N8dqJE8Qr{yuzD_$xqN)rc)<7x_FB-!-Trv_UV$AeUZwio{9fb_aCA`Sz1rPf-Vz{V>-zM3C+&~o~2L=fb`5ROrt^RB5
rnT7tY{lZEwCxE`&jCHLmDS6+@WwKYLioLp!y^q_byQS9PT?dMH~_ftt(CgG9_(qgl>a`Xnajai|MP^v7ihbpp9D;|H2N3e&+?Wr)~jtq_ZWB`4QB>SZxEte
(2QU%X!CbISXo1un0FEO)@d<Dc;BoCq>z5vi!DI)pfwEhCKTPeLSgx5b5a|oRE~*7vkM7x*x+E|o|zm@yYVl=M<dh9F}|BSL_kezG@lzq&c@Cv{}4ZBA>A~l
oX>(^2&g0L@p!a$*#n$mtn9$O10ux69q9RFWrUh*bfN^P!TxOVNhj~r>h(zR_t!y$>t>r8@C?Dt5hbKF*0W2TzWL`Jd37xh0v!-YLxC{f36WLXB#%{aD_(+j
;+2;moJArM);B$ceCB^iC^bvGjHgZQqn(^M>+z&gLlWrfv;DBepm7JKh|N^n>G@+HnbUncElU`%RM}o66O94mX0o0*Qp!Toyl_!fBwwdYNH^z1FQYHBi(C3{
<It~%cvl0G$Y~@}#F|;!3m?%#myQV}D*i&nnF-wGTmO!G50`~89oB6{=%;-fG(3U)YsFe<r^v2VKb9`HQcCO&a-=N4=&O+TOnvKcXuN`#89_}K<sBbba^K~A
SB?FQ8iRo8yDBgLHMovntzhN`2W*cMIIT(F#j(817GLGr{fb(1I6}^%UxZRuBoWGAsQms~)zzJb-qcrlaEtByF(VNpr3HU&xR2uttf?$WqBlCqh83K+C<LS_
rTr+rLK3Z_wd@i1+^+$n{ATJO-CvGg9?PNk73Rd<_y;I=gAi_D-Jl5ijiU_u0n9|z0_$1Bgk9jHd94d?)6cPM=%YJjXQiv}-0o38fC5by>6O(U^?8W8qLHqO
mnJKUn!Ttfz%PdVc#IRfaI%KSo$}c3t1m!QR-1pYBaPvkjIEfQAL7@h$_N<1gUTtIDUH#w4{QoJx6p2XbO~%bS=V6nN+&}mgMs!?S<#Q4pxu=v-!PjlE@dpu
BmWMH!dzT38$0a@h_yG}AM(*)MUfZgjk2UACZqLBd<UlM<&*IEI*M=qC=e)pJ`Z3#xFeKJ85*#9_O9p-*Gu1k6>sXwn8q1nyK2?is5A&e_Miwc&G9kfLZiA2
oLnL4sq`I*N#nRu;$j*e-UC3m2f+wsV`5OuEr9E!DHPWIkLG`;4rjVoz5&Z7?Y_HG=-ls~e;Y3yeNV!ng6ySSnT8N9MZFa$`b_pMp|(F-`00cxlG@n#Llnj7
!Ogs#@HqmvoS9I!3;O=YKgQcQf2~dbR{Ba6qg&?}Zb_!22EX}%O6L#`4+dX7&Wq!KbE?_ad{5}a`y+>J?m^S}j|9!WTQu0dJwTX(>61(5>erbrl0#CeMPaJM
8s^q+MNgt;T<HX&lA41ETys(2d&Soxys)s^2_~jsa&JYz$B~G~uZeZlNV=XgV?yQFqSr~fhwL=QCjimfZb!}Tdpma}9Gh$!#2&7gAcOe8TrTQ0sgxpex%Hb5
iL1|&o$3il64QLd)%YVBwt6IP0ghifcf29psH7ljhKb_RS;dm#!`}!H7sDQSx)$evJfu~=Rq0GtxcCi$P#80ChFoOjmq`>0mrUy0g(!(Tbal2O0qZ`&j!n`&
KF0RPUz{!0EtKx?$zO;jfEsrZR*$o!JmWm3B3s-(TzM~Zp49+_CedwCFe{w4&UJ=Nu&hC2c{JnKBb>jk6Nx<fLDFaORjeQAaID!I{3}*+kFK6{23B;P(V2)y
f9*b_?mbeZOs8`<>Ntfr3=07l>3syWoLEGZ<KN=RP<{p6=pF5dG6-od^_s1+jj*gFd){kzp6Ca-%AweMpJvK59VnFIn{+1l>v7OHn3|ZkT1CRy)q<#;2crZB
>S2_ND(BB*$LVXOjpk6yiZb&$Gk^YXs7?JM?VuLaO*(vrD5Q@u@+1TseHO@bi50{K8t^W`xV<1@VG#w<P**b`(}|jx-JGRB@f02AiVeHe?dhYnr)+3|ryf^*
jtx9?ds$4C__tR%pFjIV?46c+8zbyZdZhD{4CJ|}jyW85@{nFLGNA~R2x~2#{%jaNG!-+HrpkYe+UM7fal%0-lXDburbIiC07gBn97?@!c&e$%c9xD%xMLDg
$@ooXiQXm$R%##LkgIv1Kgm+;6vM<9+K1s(BA7zchm}0+I;lbXNJNOm27}kBop`*38b6`yZpB%c?9Rd#fw5`eZ5F=6QSQ>&Z0!8cUjAYYv}zma5IjDu{YRD)
*#==y+t=l<p<YbDGtu4uyAryMRYP66k^qRX152n`vhkLULT-$@MXvQCB<LNkWTnsr@rGw$_X#vDs0ud;^p{rBR=olQYzn><_7qG!_QClN9-c=$xxjMWeG4+b
G0`(~X^C8%`d^I2Z70$;5-tFB88c=83$tN+Y{I7KUe_0vhv>V56<LE6meSTaEsj$LfTcPQy`=^j*F;;7<Xo54D+(R<DQDOv<X@CDsL@$f$5lzZ`Ac(J%LQcB
F{dHnrq@EKgg`2kBMP%oYl?7i9OzZ&slbJPZVzhLYs+ikDj_&fp$!r8Wf>^s=}cI+6O;(zb=>BRGxzL!*&CSfOCA3ljbxZn)@RLxFl%xqu<*AEZBD5Z1!dnh
9dtL@*(cLMqXp440SbvByC#(BmArJFof>FEsYOd&ze`!7ITJPjfLmHIUNb*%u*;j>3IS08aybEVYx`x2IwzNR53a4503J{>87%up5>7;4O?j8889qRPF4v1{
GL)@ZNdGG@=TaxL1GM3U=Q1a{0)m*O6*H4ea_+|{q?yu9u+}YM1^NkQY=@{zbsC$#n?Wca&oy}W(A1_=oYoAJBUp0xkf#E7u0N4g!1ldj$bSm2SDmSHZ&Z*J
WsPyCTbh%2bGt50@w?4aBiRiQklW$TQoDuvy9(Flk}u~WuV8p`mu_5*HJsSx+bl^@87G_smYOFm>d;QmVRs+IqqH9o%!$D%sh5*L7?DMw*~@f9czCfCCAiv3
GPYb}B0NGCBVP?7P@bpwdnjn7slfzo(N-jbxe$HPnXS9rchRha3_`DQ->b|vZE<v9e|uB$+rS#DQ!)-n_P!rLmtHu0i1MKfBm8i~?r^VBNd`-Rs%PcTcLRvf
Nw!#^1UhzSY`z7DG^pWeqaq}gAhB60C_L=}0tLxfP1OUcW`4^wLCA-uay?ck1EBQRG0ig$kAQ3g7#iw}-^jZ|CN1CX<DQ4f<n;~=cX8{VScL|8Hv7l(`9xSW
@D^KzJr+02y3S`71aZtWAmqC2g<PTC85XLeh(YI#q)?_8(X$x*oCL_N;gQ4oQ)Z5Dk(M|2DH}tU($t->QoS{kT^&@7T3|k?^_sqPIA!jPXg<I-R9Y`cSGL*a
zC*;G*WzjQ19H}-lg~@da@d9(D#`r*nO_l_#Xu7KaG!2{jdOXW^4t~2g)q#bIsDmfuA|e4BZYG+-uze^N1b9Yj7@dSuekkDA9f6w-HTC9#xi^U#cW2s?Hs-J
R3X8xFI5b03P+h7vLCtd=>KR5NfV-7xlyl5E-RFppOUu4tA*`<Bi{1P1TeK@9hGv!M8Pjv;YEE_?r=K6NNt}RSx<NOK5yM0M9WfsX}a80^S&;(%CGmcazjjq
I>JsT_xrXRlLb2#Kf+N7XzuEmeHT4c=7q4D`Gr_f5K4jm*paX9t3t=jyTCVQ^nbE?Saf$c(0-L|^ACn3H>|dSTu)HBwhHpGCU(p$o1rsrT{SRtg8j9_<<?_R
V#TwcCrnsN5RxHc6b8=}-IKCHFcsD;F*3#Mj_SB)#Z&3eN8=VokbCg-G>|i^S1AN4AAtSoY%wYo)(((~x*jd%#_IG!E5X$|1B@)|6R82#Q5_Jee36@~p|gvd
$x!HV2{U7mLJg6T3x7j&Nd)wGI8tgJ#D})J?f61W@S9z-9A*?>vA=UDbx~U-Ypf$)1DiY-q4X7v(3}jxQ1r&39}dOwOwXoTV{Gu*a4@_z5L|B{9ZpWZgrX5S
lbXoNp<sWwv+`cqL61Ivh8X}eS-|j;H7tr9cQHAw4jfnnd69HnZATE^#KhXsWB)OSN-XsZSMxK$-%m_@yX?nEVhG|}8i7)eLCIJ$w({{Tj*5kR2=N^+2&A%?
%Nx7O1u`coQ3sp<IJp`KBpvmQy{yv(nzC$kJ{!ruE-Zb1d30Z27E;9DnT7*l_DEhb5fxmgM|v=njJ<Mc|7(+Y<P9~u^9PJK;PD8jGoStrm1G27cWD$sMbnV$
qxP=soX(qgwVHj7)i^`2q9Y+?#C`+#9QK*Hyhbk!_<2z60F&FFA?fU#aed0w0=|B1w;f+XJC=xOUk?^F3+oH00VdHe<Wi1c^(rmHKHtRORAZUY*LINx(1@o#
#sf7cw4tFb$x<KHYTje{<FWJ!gp`T=U7_Gn)6-<L?ex~9uye6Ue?`V1ezGOp#qE|z5h^!6+wVX(rMh8}^6x^ptww<gf4k88DFi)8n&{aETiTM|MGN(odF9xt
WTx#oSN4~Uyasxsa7n7Ba;YfOu!U})h?wW*_od`s99&OC{1y95Kj@|4@h>xYALc$&!!@69H?j*X%Wg>p%TqmM;_T*;tG9MY!1&Za`y+`6>pfB8f#4H-9qN0!
1hqu@T%mg*u>lp(p$QEpU~YpRgBa5}IxY;jlIPRjFcunh4DSpD+?TAp%~c{{fo!?S<-q>|KLc6!cOW6&^DTP5r|vlj$EW(Jtw5BpeGktmiaE_M`^c2xPg@K!
WlwIGpuoUaCk&4jdJVqbpVapsnrRo!bFeLz7{d-1(4K&9iKZopakvk4!_yLTw7Ht(n}V=7{apLD5(`?X(P<5>eK=@Fo7anBecx|YY>8-l3-)wKin%3`85jDX
Rk`{P{8q@6R;b7}VfF@cG3r_rLWHf<1Ai%(rnuTI^^cj|qS+pb%ck07JagNN0#42_n8JNbN?!Qz>Io|Dk(75G5Il;P9KnQc<oq2IcN9vqT}yR!M>mZ<uBniM
Ajp(#BC|HhaCH$wgzCugq}kU)GC-at#4k~}5~9yGW}Lb-@{ip5^y{jR{WVLXftWNJcGv-Ok3HsprAQ4np~k-So#TvQA%`?};boyHdI*p*ku7E3nzeu8)iGAQ
6_}S0SeFR;%Pf3o6>3<88O^!>F=Uc*laK14k}6|8nx2JS?$X`TPvxU|GmiX+b10KB4a4DVi>C5#6TgSpc26+pjir|TveU6ZoRw`tgq@2pwv&gH#^%;8Ze3&k
^K(s_!lYPd*fnOke2LL1nD(zK-UpYz(y<tPapu<a*={}R;((*(mZH+Ga1hmubXV~-(yC?529)v_J66Krs@hPLqQ<f(8!QFE<eFq3AOL1IJXqe`=ZUJ!2*E0-
6pB^9Sr~xu{OEv;L~OATuGG;mO*SO)erHWG7J`ZkG_tRp%$y+GnwfddffWB3N7W?uy^I<<F%~A6Umq{d)DO6@IY}?-`V0tL8A|GP`MBVdjydOlz-Fy}=kZ5K
AjI|>A395W)|!}$ag~rcvVNwr#P@3+I@Qd-t1lt=Rjr94_mMuBCzU-qWisxltM?sS+g4oBZ5~=V_<(OM*!i0$**s7yc$f|4V{3ZNnMq65k0T2-ja>#!fz^!0
2#1mqOc7E^>)?VDlX_ou0ShoW;ekGC5~2)5x*KmTIFx}b8o=z&4WJ&_Uti<n_-@3^swWhn^4aez2eaNQxy406`bbrj!*Ksl)Q)YE__|is<OJ04&~fyCj*pOg
;`e{uqTC>?-goddz58x%ViN8-YaApfPg?4?PYtiGm5PK`#Dz~4P0@N%#|N<+6ysI6=O@0ex1Rj4thH|1HXF4Q^la(;)j7X3xbcvtT=!5v72h}drC1#*a#Z|E
ZA!3R>98zoCtIwU5Rrm2JQQ<+43hv7Mr^iyu-R%b7^An%v$WtR-dAr0E2hiI3wsncO1hbnv?+9ne|X{NFg{5A(UbjPIgk@bO-=NnU#@%sz|kKN2EK$o<)`o_
t%zsKWx4#3a6)<~j=1;UB-=`8HTTcd)VX-o*pb_D=)Pyxg!W%J1+%mE>OM>r0*%FyfvWQMRI5gtpry1kvUoeXGht#Gb(6Hz{rLxD?yRjcML%K5%@pzt2DuKx
AfDx67eKX-Mcs^RQD7(Y>C{fiWR(CgfDJ{6!RCgyL7JuT>V<ohlrlV3(FczPjtWE(@ty(q?0q?r5~UNM1>kq{TTMMu6{Z)qQke|R+xSAVy(9zGZ90A(x3TJX
W5aWSr;Yf0C3o7ItgJD)e-83<&{cgfi%-+7uanb!n!{`&75Nu&lo&g^qkTIl)UtKXL=v4?HLjurt^V&j={85xEV%v>xFRxa+wV=0PMDzWZ(qp58|F5QZ_cWC
(mDD%hZzGrK-FzyrV<j<6*J>lC>IqFSmNEh3pg!tb~0bU^uyC;Rt&fd%<bhezN1B@3faYx7491c@WvIl;~P#ESb}5G@-m(lg?(bPSdB_sA@GrY`u!ubsoz8F
6WnXMG*Oj~3UnA;n-^yN#E2{N4;^64b{0q#LcdQ+g@CG6m2&oim|L+~lwl12g5qJT&*dbjit1wREq@$}5zmW0@;V=Z0TQz-+g@DBJ-4+u<84Hu`wc@zm8Ue!
@9G<{)rNfo97j0?!&u^Rm`d01F6Shh9Iz1d)kvQO^YBXy3*{h!kl-1SSBpS)d%N~Bt3CX@F3<D%ku*`-nHkkzYJXJ7?_z_Qr2Wf61G!0-Z8Br?5%f$r5Wej%
ln?;6ucy!{<K!)=WM7t|6~2(n*m5`mgz5*$73Le;vr$AduDsRQ^NJp}plVamsO7iqjPKRSx7vA_9me=lEQag#q+pws&OaWnrX7bu`QK87hj3LC<UUM}-g`2t
aPQN~6Lkx`5kB;DUN)7an?G-?+2)nRp7jef7E{uLXrDAzbd_@m$@m5@S`R;`ReD}*ZsYn!F@>>zFIOYf4*(A(12pJSePO?aBLe%@o#-#^eQeK=s_jbFy~))&
pq7)Ly^Nv*zqqbFF+EI-6}+uL`No)Rys?ImwvHV?Sr6$ErC#!03XSALB9yzZqpc_FQWZVx`^Q)iz;RrUh*E1sHcu=@#^nW2MCg@-M;AkRgivT%p>Cd%(GCOP
)`B4Wi%!{A{2G!xid3L}AgHDWKoYQ&-);&742&O~qj%?;e)py>?PX7$Dg#_C<GM%1jFJ#{Eo@X<Vx+S7bK{Abxv6&9$w<AjXted$ReM~owZRWlu>H$Ks}YdL
Uf&+Q(lII=Ji|ebllhJ;)C#Bsma;5MqTYV(c$LfLy%$!WtsPXcx9X8|QRiIOte2Ay{=S}R{#7khp(8v@9{z)}7dx^G;9t1GF+>*QWMgJ8u8|R3yRncyz;xW{
KPyurk)M)-YC*mayH4$x#Ti=3Fs0KEVw~Vt{g;i?aTE2n)NV_4>CZg#9#`vmj7v87KUe4V`fN2c6D?KRHj_cu`{|1iz$1G`S~9MaO$mu$ZGKO}y1GmwCdgMK
LfgiyUwlJ7St?l09^oNHOsLDO38{gJ8mYHud0An^L*ON<fhaX{0Wztb1Jr>lg{AI@#l*<0+lCsPF5`-unk>LzsMh?)zo|KmLQOYfO-)|*HeBFFsw-&t?#Jq>
P}a~~8b3zZ?$w8?)CcGjsF^tSC_j}W95byQ^thERLRc~Dx<<J2dDYT@!-c|JssyiIW1X~BWlDkz`PWb4%Sv^-=<cIj?+<;&n&RAK&0WtxVV^<*i_^#^`Vjs)
Wh9GY15M`rF?G7r{VwiBE;PSGz6{b7+N}=xj19T4a9!IekXs!A4qEQy;;vl>V0V5NKilla8deQLZGPicQXBs0Rvj5X&aqqbtWu_S5hk&q&c4E6=0JWYDZxrK
9opcZx;ecdP)$b{k;;BibRB*>Die?ksfTg?$b997I}`HVW+bU;0ddo3o%&pxKLXhPdE3O~m5gSbsvgZI`5a21Vxyu~G6_q@=fup)w}5Y;IsWPC)PROsTG>1f
q8WtqMsvqVWy`W{V#TM{JRW2Mb{7~u%p)j~TxM_elcK1!a!SUVxkyW_rV+H}YKAqz4+mVm67@sPK+lt1GI*?J;g~9bOQZljC7Qf6YFdj?ydc^?Ehun8fBQS0
!w1%FEqATJVOMY0a!8#D=GsQJ!+s{v_fbWO3OCp}L+r5yY6XC5v!_-kly4>9QED>WX&;XwHsIFyi}p28uc6`~jKt7bnZD^N_8<i6B`<pK$^J#q_4@s^x|3=o
sl+$cmDKOuODo813q+DT8odm8uN?Q$kD<F{qFJzQ0JfGy1{`O$wLnk39BgpPQ$g<e4hs5y3ijx-v`n^p45N$P(qB(&i!0mpt%zW824-%Qe05>AFR#@P>=1qH
wvt;paY6LSJbh(G+C40}){Sh7HG=a%+5L>qe9FbXW%6t=2U;6baql+w9wB7iaZs><mV0EoG>!K4wen3ddr3WV;O243{I@Ma316b2mJArC@J&~@wQzl!m}-iL
h*x9MUHt(FL-1xGntI*2Vt8$-m~HiJ_j2<Yx4S%Owm$2yS%{F6)nRmkXS?%qh{Sd$STh`y`n;y^$4x7`Hh8+e=9*O_d6lIo9~~hv7V>bj6DF=PKqN-F+;ui3
kMBQ)^N#g(1AbY7#S40*@LUC;{NfhDiDF2UJir5p_jp}-I?GwDk?KaFHhDbhN*p?DEtxf>W)}P#$%*gh#JsQ>z>x1I2{pu1lnrxvb16M6>}7i4qmg@lsIII>
0cUAv#oP{w2?^dR4hE@20bnsg1#64Gnb~H#1ZnW4l!#WDLCwOnM^iR=IdMwU{)AI+ivw_*II8jLcn`lk2Tew^1@kK4TEnTyIN`l>cM|C8{#oJt@SF2fGo>}8
^+r}XY2uIkilLZ_(retS-1T@G=8;-ehN6S`+!3PJF%cKSQ7c+opz|$5f4#2L-R*speifzM*G8P|#oJGwvqz?E=C}0aip)~pg7!m$PV#)6Ihkn7&Idynme0kw
S<BX<&GW&ad3Dsa(%1~Sx~V)YmZLrYc>|mwSvNdxks;N~smD?q{)?g6KNd5@cxUs8a-fgQ#NSH+HcPxsJl;LE#z<e1Ty#nvS4pdG>cX3>FJU%WJc9~@F3a7n
r9(p-{p9N0h}b8cc_Vh#yhRI>xq_t*445YnL#3g&rzx$D4kXnHH-?v3_~8P9a#!JEy4ZR7-BzF%fA@15jb~$8VGT!c)U%IitDQrOs`Jagx)p%nT>n%)8;mD%
ivi#ChY<tWl@}5l+`wKmOjF0P16=u=X>b5rw<Fr=)Um7PB0PH_^u_D<sqQcQj^_vf;MU7OkIZF{I3L#}kY1K|w8{+b$ar8HxL?w>3>wvHW@R${z`a3cOWs%)
MX8OSv%DxiHS{!XXCq?I@BzS$J6K|I8ON#1v}1``l9~!05enzDk{vM#Dsf(dXp7_gp|OmXanx(#Utu}rh>rBRa7L33v8AUgjh1_NK2?oDTKC=FcGtoClQTC-
5?3Sf?s<tg4->N{J{;s{&-`*)7?$CTocC7}a6!<LbR`;LjFPs(hWdFC!uwfI^LN~xOIU{zjBzXS;cm<etZ&R_Z^7G0;meeYaZ0+PGQ1}gR8hW+A^CXuHI!xr
urb5Zk?ccEJh3hFm8Lf|FqNtU*jt7_Nfk0&7@cR^eb-NwlN(k>{L+_o@kp$x@QloExWAB3;R0C3Ekx?x(VeB$!do%}z@Z3}ELU@BjOX#lccmOAF<;(~;3MDK
tYXeWDeZhmUZ1p%%Zjo<zw=|dFSw#lt@n7sY&n2gOd;0*22faEU_CL{v2klOjUWhYM)FaUNRzOR;V5kMoy&|NgQS*b#n>mB*{zP4L#C^fM?g2-JJ?>R9dIw>
Uz<bYg;pj2LJMe@u`IO<U(VbMGjUEsLVVeJ+kAA&C$a|(Tf7OT4XB3BKdbp%X#eOfn^yUKOrvUFTLK2WLo;OBUfwNVT>bWwbR_bu`qIW~hA)(EbJ&BuhTn(<
jJSWR%mM$mjlLWXe>VMr_Jc(s&VxXHiiJ%7XumTg=#|=e9*NjV=;BpNVmb)jqa(AxU-%v|Gg~|($Ig>47k<YOh5Yd<m9YgOq%Zm;(+67>mKK1{51z91wB`72
a5rSJLR5`DSAD;1cWQz6Y9Am0gVV^#CVAl{@p{e+BRS8ck^6C5%q?T{hztz9OIwE)%p*1RY@42Nb^V=4m+gExAi7qgvXzGQ3^7bB2!-`?CmrWRoFU)Sn+*c!
Os3Bb<TmO=827fJ$0}bZ9>0~$vFN-E_AEkgLZIjs;dB1YUND%^AexZjpT`!ik>1C2E(@w~xS1us11Mzrn}AnOs6b3A7ed~v26|Kw?m5ai8@Wu+B@H8CP4zM`
gn@^;I#*M$+LpFHNK@DhZ<?tR_+^q2Sq~kZ(ZBLszlqWqvR3y)EL3()1{wIuSe@hd<nl)yW*RMSqeL;yH^MrDBTzf}d6+9f@M>Ss5fG}|L*b<OG6^3RDU6g<
TBu8GD_}(E%{MFPEQAEz^-|40lTk;^kjH2~+Le`;s<x=JN=DCkFQ?PDh@`7+ScuNdL0uF%H^7hTReA|5$j1?hOnX6Su$9Ob2;Jyi0Q4nz<2x)x=zWfc7b~L*
(I4&z{MrsGz87<;PQYSRjoM3~w2`h(BlbU%G=Ihc_tAj(wcHI`1BB5Smc%UKJ?x>zmKdK>V#+x=OjZ7Iy28XszHv`LCUV`vq#W;El#<0O{YLSe*U|jQv!Rp*
)JOZ|W~N{JM~^-u)#g@pOI|qnjxB%nFq1s-UF9>5le<rRPD+|`b9^rkE0Be%7~M|Q6Fr!h3#znR_K97YR8**kW(BxdkPKFW6<gt~3HbAL%9I9;p=$5xVoE%3
hL1RMk-GcmRYZxVd#g+YFd{Vb4|fP=#1WBbi~8F8x(V4~?+RLZytD$S`c`8m8YzNr^efmNeRoNlTLKqzO8Uz$;Z^YpS;hF{fDOxVpd>elLy_baDnH4yFh_P9
o0$8mCze0B*zKqqjw1y`SN#`Jut|}!;QzGbmS9#tJaT*AzM0=yVXKvV5-MUz*CviF9s>F_&1yyg*uCwH<rNqv`bdCSSQ$|gP9pV=8?jwx3s1RnhVE>?O6c56
0Ce|py|I=;5zeo6kes6IFp1x{5EwovE(nxCk6ue(<De8I)GBtZYXjiJcbvu}@xx0qAer`*G0(w!t~h48N$MTDA7HH^(RpOiJ>BE<q&r7}GFh#q9{{)#*a9e~
WdIhFj9yi35?Xz!>-r#vJAHL58`%9VGE@}-zxbVxW(*h;;GYkiX=N5!>0+dEaA!iO8XD@q&;(H*F>RughWO1(cZHVO%%<(aK|w8UmYh~uk%FOZLaaDxr_Y1w
;rmjAH9O_5zRn!MyNl(sktre^005NW_42C%-Z1Ac{2eGB03kp^{Ye}2ecgR`S=(7GHpKZVXQXGe5(DV7_B5nsWEf(Kua-rRI%hfheO_#;*(pAWW#3wQ_CdF7
IhGAaJy$U&`uJ>*kYUnu84#YbtdAh#{C`0{x2*MAD@!nh-B@pQc=gXAO)3t^m_vA_Gs=a2fO;Na(_>dVZ}v{6YhwC&;{T#GmI=|6(TuKyRx%pKX{U!o%%ZKJ
-jTyMvW#0W7ypFUV5BGt8ACboG$ZQ_S=*f^>4E8B*sH3#m3hDFqv3nbc<&i;rJ2PzjK)7yjX*!M-_d9LJPrvH6C#4xCal5N&$h~d<2%qyOW*54>%cspS{c8v
+tsR84bDY`>1Raw08p;spon4Nw&<h1VZDve_wCCwn2=GaOBBG|{aY;fg#cYx;cec^J!Cv+;u4}iEVcNvs_%432AK8nZ$Bis=?T%!?cydjMa!>qJAG3?Z)Ndm
f6(um-|+XVXLPY9k44kan=PuQ6L1R@U;2;;l^HOsflrP0rkAk+yUEEoW~o4U-LERY)stvlznj=VS$@aWIERwOU8qTC<-#U>$e6ZhLe(f@Pa#v$3t!svfzVOk
N{S@kmm|KbXl@cJs`DK5UilS!AEfgCk@4@knc0&~c9j%w5Ma_gjiW@E%Y1S{%?F<pD@3?FX-#hR`vvRCfoQ7#Gm^be_8f0$g)_fzWTR|5fY4xI;H57%*;k%K
RR7Bgm+UItyPlTgxXmviFXp{yGj_Cj;|QjThU71+yTsVtA3Novl@t}Y{Cn(HK;cb_v>l7aqzNBZ^5=lY@aR;w_vBCYp&A?@p8AogWa2=AvM=`3-x;05&@riU
>WD9QPxPa)ZDyZqP+9+(+vDlBM;I1j_1F=bI*J+D>|HBm?sXHy`NBmSl$OTlTeR$o2;%Q*ukr=?Fnw#Pty^SG6gApu0k*F#VIcYlFITosL$Xcwr4vxLWS)Iy
>W;Hqt5?W{3&BvcaR1{t?~=b@NMzYjV2ej!3IRLsveLJ0cPiZ%k89v5FBniu*&uNW%5j}|U#7;a6$Oh-)M>O|DPW@+(z=S{R<A~>x9BpNLU+`1)#VZZl?>)9
8EmP~^UDqDooY}1hyv-{GMYx|yUfe1%kh1LQ-H>32MdS>S(U-<9P%=F!mC#z6D4bPc5vPJ+Tp7*D-DTuuDC#ia6V@j6LrlANOr#=a+Tv}IC;otV-ma_<cdH?
$}65D9<b|eMBP4=t>|fUTmZfrIT09%XZ$a<!=dlJcgIQkZ-=jnM<iCB(|zuZ7DM{3naz~5)~Py)TvUm{2c}%{XEQGRJ=r`-et$hpKN<h&b}>!Fy6Z8a{z`rQ
jdr-bC`LUY0VLU3RVJ$D#(pyGFZKA%&7Sg9M4|$+JW3{HKUrMw)%uqqs1k5k=$63y9VE2Njuhp4@4|#UI&p^&EO(<KPch5<@SeIcXJ~=;T`u&d2PWoo^R)Qt
mEA^oRJV;$#lO=$JQLhMaZ73KQS}#A`_ki)Jmawl>XDD|n-n@r$?LmqNY<2Yg0|<(MTR9U%R@}Yd)%=~K*Lkq1t{K&LIG4FFo`yVxX3k@YR3f3Z7mIBgfAs!
AZN~!v?db5Rr?c>bjv1XsbaMQuN;godwtXy!&_ZQ;54;aAI|u*0*u*xCWhWU1TDtTCe6~Q6~m7JrUnU(+>&wPJi<rdkDCzPyoc7oVqJIhjfqjpO~v@H-8Lhj
IH=1r_B?v6fbOAX$)aoMmWu8BbO(H`EzBTmeW)EJ#aQk)d-IDp25oCkckpbt>R;J=e)D{z8g^*mV~6}!2<JEygEQ1n;&xia4OIiTEcunBh^qn)aq^Kapx4}w
<f4RP<GjfR$p3Zx1)?iwi_4lTq#LOG+cc9-l;<axB%?EP>aNT9GO-Nz*Fdpwp3s{6iIK#mlMvEa9L1SX<GAKIH!#E~DXEm_Mh`5YB&xvT$Zt>hxMY!1UYfA8
PC%lykQM&yBYfsPC%;)-C8w%5$G&~2e1<O%*_NwyH&qY?<S{D5^e{M(3>4R3$0=*j$A(RvTKXAL?6%Z=9l%doP^W@VPen)L9-0>T(?9Q{W-&nldAI>Ssz1n`
fpq7ugTFKQD$Q{M43r2|r;nPgD`5T8t;N?U1Zr8B={D?}(uCUrPeN*S;Yg7%^eQg;cU@x^=K~2jszUEI8HUbd^Ox_g?zVjR_gk*M#GdASsFl%Nvrf85kxiWc
$v2<Vx~ZC$!mcGN*u1JAquj64K1%aj1Vrymhw|^1)b8OXlF708y1{=sEafDCsTdw&Ty=njvYJ5?asr>yqUOr+=EKETil}csXrC&I&i>oNS3G9Rys%6e+BoVh
f5A;xEM)TxI(j9M7TowGNQHB!jBzgmtDAUnL?%wyEM47V1jWbpnGM1;S|@gGB}QPEjku}LTV#fF=cA>I+%wX<RDAGcYqGCd4lUsQbl?KY#7DzgYFjO-ZZC$x
(<%DKOBLr-T0n_)P(Hif>gY_WGUxpBaV+3ydGHw7q>^XgPm{@I3$qW*Ey~#5pK+<qDk*TA#TU?f@3NyT`fjl)IEt4XBOY=8`>4QJYEv<wB5JU<e-2W#{Q}=a
y4MABF9*I2#x$jcUo6o)`xd^T1}qLgCNDyK4tPj6p)V~T)bX$quA$Yw&#(r)M!Zv`;40;p){@3hHk){n;Scr{q75EN?S_A1izy#@t+Ac?Jj&l*gDrB|Vualh
VI5ZE?@K5<3N^Rz%4Qa|+mW<R##qR@&j+iBU`#qO;X#B+f|c%{h$r%l<DUq*O^%Eb^z*H#31{~4@VQIkG2cd+s!!%|(rChGLQ(6rq`&p1s>Z+K^eoK396(qA
E8kq=B4}6vrrxEAeZN=<B5kiAN%yS=M-KstX9Ml_PwURM<s@N;(vCiX{9Q0o;eAwxu3^AE!A(sCjvp&LS5;}W1**!-+;y-@-c8Rw3+QYQevovmd!sgn_*Jwx
3l5>rZ<-8=j0aiy(^p9`J&q9yx-K+7`>^XDT&AY}ve_h2*l6hr>^BWnnS&RBWZnDB(eeJ$VPqt25#cS|P~S|~D+WH5=(FT#grh<m<)l~cq&)-_)_23-vZnCp
&CY_=jl~lRk85LFK{#%mUhG3t3gBaM84cQ7T=EqddHk0K5Z--Gz?oef*{Rf&+X1QVnhyk5)2}<8#=99a7L0<ZHcFJ6r_6NKSMz50b@s^3WoEB|Co6wCiH838
CA??KW%uhmUhp<A#GiYYvl=vl@jxk5C^KBo#dtrTvf{5XcKZl*mX+Pw5GKuklt!7#aMCY_b!aS2JLI_pFzQaKqC6`H{1YSFp#@{V!bY25hEhgQT#Y4!0k?nY
Z>d0|Oj`_Nq(`L=ybWh$@6v4cxkh<}15&i0>~Guh*(Kp9xU|+*vJXf854|4X*{lO@z9|MNM%)sC(nRs0ltY4Sc}Yy=%gdgx+omlf%W+Ru8<J3mmgep3^Pb`j
n>aOh=Wq>QwZ$H8r{&bQqZkuF0s?L>`_bWVU6{X?dB42auH=ccxPL|@mrccpH1Ytq8H#@q!>2m8_*2Gbz>hYse~6oi=FV48PJlKX2HpiPTgykXdujYL;R0l{
%wv3$fKfQ=-P}Y<bD7f4h*9Nd0`wMEJGppyR@ewYtOZo2mpcdVV*RrQ4uS?YjPZUJhCdKZua&)pg^LQ&+FOG<1REJZfM0E~AAhi`n(W(hQ{VlTv)-SX?~2o|
e;3~p6?DE*^{XBw1KnFC2fy)Kee#uo+gYt)mQTEl#N|3$)oG?Q(=V>pQ&?B{edTMN<D#=wpuHzLjja3sp<TFqJkaty4uKGqxqH`~(neq9MBn#4n_e-?U{aqW
K6@=@kB9dz(kXg)5%f0>{}A243~e7*i51ZE^6{2}On=pO?WQdm>MbvCco~0Gr0OlZT&<zVE1~!Py`#9diQ=WBB#n5q>KvEtfo<HEv#cBu?^h@QpxWCHQrH$s
3q6YRo7*|i(kvG5k}AV%IO#LLFyK)&srd4UODb8Y7}6i_5bgzx>Y3+4eyf`~#MR71&lErQkgSK%StGL?2l0M#*lH<vFbZTy9IGomhnBWY%o8}Hhi<AZ?f6n9
Ev`bC>M!9Tp2kT307Mnqj~ts6ZMEHO_7&FB;bXBtlpT2#43>02g(XI%t~+W{p3n1_w-~SwBcXr7qxXFMuQ|*^>U0BpGI97C_o|9#c-A$wCNFX1(#GcO!NJqn
Xpr%%d8Ok>Qfk8NzK_J+gVu+dc+zTZQ{r{p&`3{$EeM0<d$B7RaGHaF&aC%#aGow#60a2q-}|sp9|CLh{zfTK!|6g)y0`)UMf7L4%STbg?ya1vIUnmE**_fc
K210%v(bvJSmG~_JCqpv4R_+fze>Q3CzG_#tNt*r93unZ5)vH(;Gm5vQ<@g3DB4#BftJV%JHs<?r9S`K8@JiiXX|C?+0JO?!D#9b`m%tSU=)PsZT-BK=Mh%~
RakYS0T$+8QRQP0n}ijjx<2d^3ki;nGV`o_tjYU@V=}tTxu0HG$bg{7ezD_5<edrZEXUoYjv&tZ_v$RRg7N?%${b|p)V4;qkJ3cLWCG@IeJv#rFzpU7pm@1L
?T}`}rU%d%Ma#lf4)WZ(|Luv6*A9VbTdu6$7LE-ul@|WCOme*@{=>ybIQJcW6DQtmF}8=gy@u)KXPK{-nQX{|lP16{%)(Sh7K8*py_QSJl6s+LjeGV}k4a^{
_D9FW*J59U6{RKI_8Z`22N<A1y|tr3En;Q9lA*HU#<WfrHqejT$$d{t%6pOSGu$zFWX9QC2S*F-jh5{Z)p_|oovV?oO=mSh22KiJNB4&9W0I+C%j3GDX{4dP
v+2gaH!Ax8NUXtj!YGyHj+qnE=GC0eD4^)Lh|wA&xo2iaV${ll$RuvsiuSDxq>ApiyP3%~{y0_-jLHu+_EBK*qN*qEs2nqzyP4o`gjygyAro94Wf-Ln7Ktp~
R$7cwg9_b!F8Ex$5imZEP$=p2U5X%cr2hsMoaZ~8WFk}^g4Qic1!8|zU|`ay-N;<#E~2b8ynH&BV@EfFmpwx&oz_5Hcf;@M8^~VgpRqb~$mL#==7NS`<SWoC
v-E!AJh-J5F5=-DaYw{I3JW+8w`o+__fR|7M7XmBbLVz_@lQGI2Hf5igT4!>=TW9HO5eAuTL^<PHIr$ingLvW401rPQA>PWU^NlLjV*UFBpfKN(GzXajM1c_
nV}niVzj@Ws*Joher}pyLYUktVeMG26&v)70>jA?Q8H^nluQTvGiuk=jFFQgE_ns%Hb*vltrqN9Il)(Tz4A`RW28OLQi>`##|AjDg$cQmw#x<_Y@mn(gBd6p
K6j)=$$4>V1D01gJz~T<`=ya=S!=uib)w_?eBG>t)>&?h9LA7uf{1L~J`{zec7)n&!(V2u2AG?sbvYvHIL}lHA;?hf(mPv9n!)D7Yx4A+{7Wx7w_#fU1w#_8
UCidftmbo7tmF5mjLU(DVU+ayKoz8*<w$})0Uw~}Z0(I?&Sgz;$yRfWu@vLrD9@#lxW%JTaH>?q|E>zFFRKN*fO61BUxkIbi#^fzd>PGZMNz_n1}^)7Ac|6R
R%)O@hddKAF@J}~+L!btJa0N28$oN1D@!>BA95rz!OS?;KJ5BB`Lf&t<`3k7$OE`%tSpy~*Dcl)1E9pF7412w3F6Y7<#MJzYRX_TD9DEl0Qmqqagqj>t1G;v
&!vYdZ<RlljXah{U5d7Kv;I;xM`Y}h6upj2U)>PW3<a>K69M=>lg2I-9JMBU`O$36hY(LafP)aM_#<8ntUDaaSu{>evVsFnEapPMxfyf0yThr;2Az5f_fXsL
oh@g^_l?^9CF0X%SnOGqu_4~tj~#nkB<AtXUK67JX7ktKz^b9*#!`m*8qc)<?C`WDgWO-8vl~WznMcUcE1DTJGOO<wy2|nZdv+s=3_@F17us>gj#l;GYGrFg
74L(v0mJ5lm3wmuff`L2+)7>{Z9@#xT>>pW#rWJX)pTk*PcEM9t`ZjR`M8_;Pk_B?0&-u8jk9}dqHNMEos@%MJ~rh=EXfrg{R5dfd^cWGA~iCFi!)WBPk5Fi
hF5bQKfpIBVbnFwG^0bh#Ydk2^A@HvYqhh>QA$%{^TZ^|XxPQBhH+UcnUwf&q{Q*PFX-_ti?Kvc&>m|YUHJ%2Zq2aYp#qra<C&6f=OMnO!20(89gO`290cNt
g(x7;t4{8$wBM5lKzXSRY`A)rixA(Gk6`I~v^$<E02-kBPS4}tY{j~sSEqV((*Hfy28@Js&{c=Ub&}FvTt6jS9;xJHder%_;Yp`<o=70aPwZNGSH3#iG~(-r
(#mmLPw{9aA<>gfSz|5`od{Yd9!5ZGGIlYqjq)_VMbk4gmDuuy4Zjk?y(-_ykrD8mwCEaSG7f(C*xDyIeXeyYhP#h#nU%^H6AAMg_aA=-o_594F7Sc(fk(JV
vseKO2G6difC(|A;=2)!Y(r_!>dp0ghIsH%%xugy-i01G##w2DpQ1-0rC9OTt?2NAa8wb(X76hlR8aB!{0FP&dFb}+vHoG1i5~KrO3k8Ajna#%HDeo}b|ior
4M*H(KR)!(tLX-4(t58;kE3DTkU12c<hRN5bnR>9+^bDOx9vi{MZ!;ZeSu!k3pk~QVVGY@&*gP&*D|Sj$xIStBj4t?uwHY@kn;9rSN6^1945OWhiWRa5D_Wc
pn#7x_d<pSY)CTvAi^D_Ht|T;Y+B%Lf!_R>F^%}Q!&$Mr3%C(yf3W*a^FiqK6zZOd8X;~+^{nHrVj_-KPTQU}1Xx}96WG>_PbRB7%ecqYv3x#*K2{qn(Xb9p
pXAG;QV*iv8SO8zv7B#^&-27M=6yjpu?VR*-|Ik*tMg#f+Y7j2W*~oj@sQjk57<A`cO)1;Ck7#S-;6Kj8)KK_yzfg0tnETx$urEd#4vTe;%kPap>G+|LQ88x
7R{c#FT9K2_YCu$(>7!BGqATdV}5|)0d(=6xB6WT^^vsVw7UX=%j@}soIh6FG<zk)vjo|6ZerHFRDa?dLdJXz7*pbk9Vzs`-G>@)Xww=)n<U+iNi23jpg)kn
>4qp0E9pjt-TY(x6N)bafCfUf88l*2uWX>Q_6Ppg_&}qUJ#|B4ND?9d9+-ZPP~S8WA#MMaPZhW%NvF-L-=K7jwxCp8^=7{TfSBoWnB^9k&w%ffqiMfyM4kB|
Ol{52D*P?HyuDQgf^iJHB9Z)Jt+SvR9$i6L;L$i=*3>>|A{v+oL8~a<;|3EGs9JLi0y;YwI0qH6(26K!ucicxl#=b9rsj23sjzbjcY(*73S5$Ye)aArF#0Q^
`1yK2vLnR(Q6acDSP}W`S}NvUp``*3OdZSinm^6Yh3zbzG86!o&YwFK`f=)6?IVCDg9+n<?=)wWrF&*aZNofX$XYi@@_&egCv36VDwohRGcrp7-YL|GdUcE6
zN~4<ql4ygz~-~fB(d1hmC4|k{O(0%7W?ax-Q=S3cTYvHGvsEeoZK@r6mkx&lhd5=&L_e`M&VhMuh7KRu8&W`Q1JhX`;MGLN!g6Jk_O;g7w)nE-_%AddO?aq
9+#pc?+G6@6f_LkHlu@N=tOXpCL(`%xK)=9Kl$-DboR`&*HABX!Y<MXtfVl_tqo69NuQB3r*Z(q!^P@~3jkeJt*<|-Z{8+_;2_HjB_o$juyHw|7Nk#K3FO=n
{4Uy1%viYdo{E($WV$BJWt7=inBywa##<E;d0i)t3eEfli%9Q=oNN`CHCS{f{{=Fk-!MR34gaPz*+3wLrdXkLuMj<+3EN<`gAZygXyk2Q>Ef{@YiR~P-AFD8
4i6c*2(#@0NN6&1lXWhvJ;lKtSN;91BgZ;B&?Nh;u}GFcaZ$`&&-w4#u>>5rvXWjS+_m)G%{2?zXzYeDi-+DRSV5DZ^Qn4-cPeu5UPQry&{<OieN2ORv@ye;
tlFmwjC*y>j9c}>8HDkbqQH3c9SMYxJ;*q>5RFRz%dNDzK<IYw@ANphS|eK0WJ>hV2^MHjy+~n&xiaG8p0@;=9o3!4c;rRcKxn(*NNs~91$CYHGL<cG$W|?<
auh^gJ#;i|rWQD;;ah7bz}o2a!fUMO1I&sQA*q68qyhsm%}xc(`Nglq;`UM)V0=uW-7y3m<{L;_=%qzLj}~t{;a35{8M@fwiU<g9RVb*#EV-B12Y6z$1htL(
`<Ij~(Zs&gzc^Rm0rgm?XQfW7R`DJhGvO99?omE$u1x`BQ{!QnGr^ZqTs73r@!o^=069GzD^R<+h{4}ATIfLH-sJ=PKrTe>bn}*Tm?*{NVmgg=WQT5dgNzpi
Skemqp#*r&4T3fBi{YZ6)eA`sT%l&Db9$PtFxI+DVTwg~MoXv5pZkWxsPKLoUDKw57+^%&H^J>PV9ygRzL4~VApE#}L2vKjdqrEw+swIG)AhIBzUZkt7pn(H
MSo?VC0|)DYE=1BKF*wFU)-u9<g$xG7WLX#ScTJ5fwK|rUOFTaTRoER0-qOWK|W=>t71GBV;V;l>1IX|SWAvXB#3JAzOxYwY-u|Dt1h8D8T(ISf&CIP?mj>H
KYjqXgG8=|4G(s3s;pu8(DY`(l9#=P*Kme1E+ncs92KPEV@b$yx;?mdwDeO>HstTx+ZK>&e!9XJltp*o^gCYd6OIcA-7`#2!$ttjpLh~A^r6mV?iAFGRYeQ8
a%kc$^4cHV<;>IM^JV&H(pbRs3ff`{3`ig8`j6sSa%|Z556g)vX!A)qRI!XfqIgK{(WfJhBR*R5G})92%Q|5Lw`P^RR}#t!)4uA%R(QS1N~GOBA%b~8c^*9&
xtyQLr{)m~n@(o8PIuD-RL>J)YQBdthe<!L8?cV3osd@i{}i9HA7p=96S0h|m!UJJWLOq1tnkMV?&I$6g!-%OYc^l2n0zT{3x7LatwhuaO4~RQ#a4Tk{-(qp
{(gIvO(pM@B~@D9k}DUN2g9quRs|X}%SU<DYD2lP*V={*GG+cpxm6RLKm1=YYus@@IOB8Puloapy@e<MQ3<=PBD>|Q`3X&|c%Lm*3xiANtF^1V+p&xd;`qr^
s%cTiq<<zDZATGqx7t5wZ_xi;<V3a<cwJj~g4|uMGnTKH^c{2(b4~uy5m=0>l<Ut;x<lf_r4<RkZ&DWJU?D@wK1|#-ntz)6MK(qU$keRbDKIOhxXqRFNGmfM
|E9}&8J-gTm#*l&K5(M9l-h4#M{GyM_V;2dM$O2Q3rY=BF7Cf~L?k{JDL`1IHhNyZK(2soRuG$tNy*2LBoav9wS|&Cel-`?($=7f2(MloyUIs$F=?Ha?xZ7-
v6d$R&`>2w;VY@Q>SqXLbmV~(w5c_>`UmLj_ceH&ZO|BZP4DRqG}PEqzrsXR*J`Eou$9<kp9ePDxh<EOSLon$%>|1Sw7wSTZfm;MqWle(Nmh0p%!-|ta0H6?
N+m0Qz-pVQUvi1wQ?QoWJs9!~4gKHNsbFg5xJM2}eO&izC|f4UBWUoJ+oDHX@?@MA)IG^`|B3pho^G^Yujg#=nC<*vvaK32iaY?aatGAyV=p+lVU_5fFFUmV
-Zi^8S+|ly`Xe_}PoH-v<EUIwnl#`dL%)XRi`}jd8_7>*IWMv4Z2oyG>eGV@Fn2bSn>Pg<Ly5cqtn_U|aQ1X)00H=;1h&B$)$u6xvBYQl0ssI200dcD"""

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
{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;NkRBa$Nu|=m<rFL)$*?wNoQ!SMmG!OxJ!O-wG?xtz~;fF(u9NA^136WQwyzr9~eVz*ZdduO1y?2m(iKscDb`c0A5^
;Ay#7a+M02?T#)Io2o_fP_+&UX&}PCe}Bx`En^4tqD0qyk}*-^HYX6gdDDQ_7Na6ynvNAvr(gC|wO|+yKflrSa8&f=f<ar?Mua@7E826VyL%kY<uS*uEI8ee
-fsI(05Zd6lm2;vOHXh>X}bW!oZ~Ba`*^H)+>2Hy*Y1T6Df8rJQaEJ23Yi@n*_Qc)vWRvA22cqsgQoAW;VM@xT&JqWj)dh<KgNQWIt@<EU-J%O6C#b@pW2~Y
%sL+CRp1yat?cFv6JNyUIUqA?KDehlm6msL>8GI9sVD9szD16}!C*Vy=>yPD<?5vg!aD=l(}~GL1SxO=&el(rdLj|V#egGefS~)#hKiPRrG7|vC2@pwI6D+T
QzPjq4ojyP&tsVCO;aiApO?G8-z)NC5WMyq@GW(h#H&<}JQW^pf=8C78urVHclWQ*L=Zd!WSRx0qBcY-qkVHswaRG-Jr#Y&?&z4di@a%Dax-6X%J#5IZ|zv=
8g5V5vu?r0a-P5y14f!0Kg~}#;rRqMdywF5ib<HhG#@Y+FVyFV*zO{rB+LQ3^?*J*@<{7QAKSGVFy9VrpMczRbTY6*>i1u(LMd?ni?ISsXv5|Z<41rN267^c
?wJ2<mwpYpEnX=zc|IOmZ47_z>tie$LpoqZ^^GUI^)JHzsQTV@wO3>lLnc0BTn-OAc36Q~^>qbvx#a*&XT@h~AWB(1a)`00WtmIMG$5Bm2>eP1e=a!~wsWE{
Hv<3Qr}@^(#}w$uMdEAR=kuGvf3hdqztWE%(xLwpN8zDjI5H%Y2=AHj1JJ8qraaR%8@(gI^`cbL(y%P!rbW|SS1vl~x5Q(?Q)`FwSd|(>lD()O7fnGI(3AsC
U>HqO_}w+RW96RIhhyg)k>={BU_!5yTmzPfIFMU?Pc*DWpyjT{!1~{iD&W4Um{XEqpqn~L3lDkAO`<q*F#X~r%gky~PL=nU<W*NCvwag|OCl+JbH(AWko6#k
(DrYb7>k)9`l+eq>E7FFB>kqU`RHiAqd}u(o9BsY6O(SyB{f?PbHo~>)>LMA^!-wP3|Xn<!F#7T%#IqhY=V;*31^AWsVLVbqUnIbs_l4(398IHlcmK+w;diN
806MrWr9vae@NadTf#5L>KJt+!SGJN*eqDSVl`#jn?sr;bcy@rRQ?vEYxI*-<ZcTckvQhHE4jdoulm08GZqPYjb0$$eq`6r+6p+VU*Oa(<|&4x;I9sdkoxLS
clxwpnJ*%Y@;nUlhK`G;tiM+WWg}TVjOVDV6-K_6JZm`B2~NcIy)F>*Pe%(DEG9qS$R;{7X%81PoK{cfD_iQ{bno~OPfFKSg%jeUn7-9J!GM-JqMaEPv%^8j
jR>a}*78L^aj(Rf_-0#kJXeal^gcHwg!!yny}^Gb`KG`ziI~(u2elMUS-q>gA?{F@0gY6)sCkcjBQnk!-Rwrr>QE5rMr!Xoy><|rH22|rB*D002yiMMIe1G3
&xzO+qHMsu_D|0XqAmg0>Rp`D`seGau2n+^Ge#m3f(0R|T+nwOX*KsuS)8BDXBaM*s_G*eqtJV<V(wlH%J(`8r<$J|-q;N>#IvGVt*r6%V`yPeY55(RvW8!z
5E)M8F)#K|<#6sf&6{&5)w=ziI>T*OW=@+&hQ8LS*<QB3tMO>SRn+7jk*=x$RKdH`f!<`(=LX1}NF<TFlVUiTH;-Nn;U^LX6AZ+ZYC9mHxko6BK4@<>1BSp;
ql`>@(6OvV!b9<XwtNSds=}~35SbH1ToPX_bz|+oHk^S4BZwcQ*n#tSAW0e|5V43(ME(Y6P)p4AWV7f-jTk;hgrx&P>{>?q&{I5N{umluUnnNqY6y$x*@;Gu
`z@D{q;izFTA0*wkRF%P7Kt!rAq(4Z)~-#E_mn9ZyJVGmG-?WH#)uF6TJOgOG6%keDIk#m<tvDUjf#K;EG4wy2@{kYRuN1PBLajp;qqLQOY@pW;A0~6EQnTq
(wHPH5&e%pHpvlz*@+&^OKS<C@IvyIhd`;Cy$auO3vxwW^B=-%Y)*HsYeGu}+`y-ovQIAg=WeYV4&zVtkcY3tktOc+p0kT1v+|ci&j3ay)K3(yOfNszB<-;)
A)HZ>J<?+>G6t1rXUEy&*oZIlc!H=qRHA-)HeYH<x#Ck>Q@l`V`KVD4H9}p7eM#F25*-g5v}O%4^V+Fl$1f)yUSVx@KXkQ%{TaQ4;$oB$2)Lp!bXVz0sX<vl
EMN3W=H}Xng8Os$$bx_p%A+J1#dl4CfoL5OcfqrVXH~qevM%`H%3UJ6fsOs|$+p;u`^2)3U_&z?%PE~*a_o*!wTEMf*n*s4<67p?IM)<oum|*2{mZkM;g;a0
OI&t2h>qM+7eZ$xWVnntD^w;DA)5ci>glza|Hmarm}esrfabF8ZS6D+@HlVn3!!;3#mMQ4J<D&fjc^cGN$x;{u`pa>#CzRlfiB&uo#CmX?MB_s#hwq0Y`uIT
(aE7y+35j)k*HT`-q#Q)<$|x%Ll@1Lh=5iuU|oTfb|Md)p#s<9t27d_#f#Yhl65TTu7>ck2Cjn(tm_DTPRe!psmHLPw?f>2XC$I=T@bthABpjqh*i=FVf31~
3?4XP?hivfw+1z7dYRQS<DmojrJg?Vp}xVsIz&m1q9@h-7AK8s0I8%Of;I>^79TsL{aObI31^Yq&^CQFCwAidAe7R9$>tjX%#S%N!)K>_kZU*%zz5d}ue7MR
He)|cp1Q!OauhBB7Tmi|E(K7t1jm?&-<HcGi(|(or$u&Xvqp!S5lDmh+`hGA=hrE}*gG0h54P>Tgh|%B1~+YpTSJ9OnQ*kkBrRGQON$M|(&3W}0w63l#w+h)
qpFJ^91jgM$mwiOn(Fl(Tmov=kd7&%^Y{5wk)_Vh;<v{*;=!c4BDMr)co{M~t#3GZ|Nl@eQTis3@R#HwnD_sYBa(}6@}PEm<8Oouu(8&*Gruppc!dJTW@STk
OV%2O?%NRryYx+nk8&yhy0rnUd|=;-?&JI$0t&P2NBL|^iS-GSJAsOC|B+#)U9(INrIHqD$an*ZGNRf1^5b+O$`=!wc~r)aMdVavQ5@}mk{kLl5l?DHLxX-=
7Or}WkSFAA7~kj|WL0Rc=peRik$oDU?hKF^64mFx^i#>Ni}?Vk6qBlCjaNF2u|F-rcb_r*EY&J?B)5nO`c41u(Xr@8?aQYZwx04BqS>~ZLh&w3Pn1b3gafn8
2z2GC*G&d}WlHnzwIVwmZ>tBr8A$^oxO|6<*NVx_R+C!%xt9xsh{$Fw<x{=1{H*;hNq+>YIi6$wgkE6{0%>$Bt<LVMxwy`DwPKtXb(#q(){Lz2<H6Gjh42Z)
0YIK`gcO*iQ#|v+c^3@AY|~xq<=(Mgxss?-gJ#Cmuhjlle*bq8^)>O3tJ<%SaXq7q<C9NB=m(BQ5J8REV*|^aocu@gB;*9y25QwbV_gN?_Gnk8Y)lq3%(NfM
tVFp=Ts7{m`&^|;z_Ugg2Tn2+57ziG>O-yjl|c57d{8p^++#v{mS=6>`Zh4RnA0o=-ak8;e3|~RbdEnZ`+fhO0lhC1_4Gc!kTEvBl*&08YAtn_4z?~c(6{k7
zs5sEra9%zceb+`5;w%>S#DX)=_%!5k%}ZLe;}m$o|mA>r+RB<?Dt!N$XGGoOl&8m>NS&jTwCr+O%#jTCMsO9g7-Bn6Z=_LhGn)3r~m!<us^75WVI;R>++pw
dyOw^y<M$`78}JiRtFzK5M?(ic!YJAI8Z*Jh4o~pu@Naxw*hK`APm)inX2%=g70FqfyOTE0DL23g||Rl?Qv!-UlD_+<NsCbE9VK&5wslTESVy_s{P+v@JLN&
{;ur(3C`6VvCVhaR6F^@Q@{as8xBdcg@^aXM|8oys69hQEDXdc{=G-7G@~hS;MEW2C*s{`vHb*8A~y_cpe>@$d>w~c7JPgf89Ai0j%Gt-HrMXVgX4}idlYDv
npMyv{JJ$^(B^RB%2Yxh8T%f5W;8fXJcrS?zAWP`iudYbVHrVk{I~Z`M&E|H5myQNPX-6Dg&r-HUb>;6KxF(eZHa|tLTVn9GOT)XeJ9ifA!I|}vv^}O*Bi?g
U^Ns+a3sib7~bjHsil^esqq5oLRa~|9=w<m_+m5ZQL7Jc4|YLGzr|H8Qe<dzVqQ&l$14z(gkZ3HmDvTD4VO8++=_9%m_9IO_L!qoI>rg9LS?SrEPN)@HL%0b
*KGor-~^PT)<cxCsv^U$49&-IxY?9ACemVJ+EJ9f78J}H<jXPLAWWThGxSQ<;EYO_r>X)0Gqzisw|>^Y8g_)M4@w~|35J0J+1&D&!k%5kT?FDrJu=x>%qrPE
|9bI38Ja5O^egWjp)C2|H<2!CfoRrX>96WlFwhh-=tJ<EW8>33E@qmb|EXtTRJ%#_)Qhkl$MiW~j>m_r^(bP*AeQfSnd+24NBzcu!oUA5Ul?E<*D5m?1?0cO
VpiMYe^S!#V9x@iXFItC8RN^(eQ3ji{#%chEIaKf|0LiWe`L7L?eF3*UB+3nVkUHoRV^B)^G}>G7XC)&;LZr#uazZY<w!@dnOWSUR_B2{LfnY1Zr%UJ>f&E{
YWUFm>ptnqV%q*Ss^~j*VlO3>+cQ8V!iY@WY!z36(-?U^m)u!P@%#(P^kd4YX|@`7i;tVimHN&Restt^%~`tT_Jc;D=g(uT>J&Ku@k5yIU*yWRHW|^RKqbHb
$h4;@&cSy0XkZ?XzgFl9;^9_Un!)a1djsEB4?`K@Z{u_+6YdNQqf}$OaQmQw)x`?Op3Jj1JSl=sX}n#T`5azAtcdbnqI3T2b-?2rX-rGX`rsQjeCOWz>C#s+
vRoeXMNIz^2S6VQ0wEhEnwjG3HmOZd6j5fd0l##%kq2qvif8(JwU==l7eQGd9!jR<#X5d$BL7<9R2>v$%cRH?Y9V<VO)-MzE~ghW#y*2pqbul%_B;G3U11iO
4BIW@Fb!&DECv&%K+h9uWSe}BGI%1}rI(xvkeSQ9O$~^)r7*}XN-FL70h+>KQ`lWht6Xfvxd1rb5*7i-x&ok~#1=sWpRl@tLpq7S4+np0dt32pS)(sxTzJ=G
R?+!l;D&(FtO(Qe(YVDN#REvn=rAY*taEVXfKNar;(Gvpiuw*s<%+>STY2{|1zW+xoh2#KJan(<qR#b=gM$v#c_`@G;-xR1K>k7_uqUEh_wme)RbORpz}}H2
MLuN4+rR2=fr^kq&ifd)ivPp}oc@V})#~3_-f@tKz!tNnOcjz+B<o2J88MT-)%rhj<P9kNimN(3(}~=qo1(G<B5sDtl~)|Bw96oQJHmKqnP-ZkbnWVz6#qY&
P_-B{S3`lV4y3h~{90tk%8KNN?Erg2aJO*{M;-b44}xB2$}UFTyqKFN{w!-RItgQY-=aW=a*Lpow`omjfMma`?ZwgAN|`G)t%b`9z!dA=y~KMs0b|_1OH($9
mA>n~bn6=DI(G}|0obD_=Q{ra(WT|S0P068pKyIC_!t8N!THh`QbCU=tApu?oe-u^J**TIa`(NKF*%=6eq~*DBXEe>qBbb<N1ZCDO!cKrhGbf<IfF-pC$Fr7
M5cTB8{~8=^1Z(*P4X^WTX#;dI-P5U_GE*_X-86q88&mWUcu=^r<6i4O@&k7LvV2<CU-CMoMaPvvabMpCL4^vZ#?;rHb2rx^*;E}vC#}Z_))I~Mq13DUo(1B
(O1bAwwSaOflw5Li}=7mTc76yjP}?Zy**I(laD~I*i0jGws`btJrmPh^X(-twR^)6V>Xyd0tLdXcJTO@RbI0tSk$)_9%X)ABfRxKKkN(`pp|g4g#`e*kAr7Y
E(x9bb25=PASEEwsA0g&Sfy&yX7|<y#UR7hOffVR<{yqa6A_hQ1A8|9LUWI~g!tteK;q(O-eL7@I2JxBo%$0Yk-S~;YU>5GqMvTV&>=XlIuD|x<+(C$Y;v5U
G)^A{r&E1Zk}@;AG2$#_R_esXYZ^}pvHgF%A7&q*72V4~eqUNt%aIc~)!SXJ(k0cx0t|#MjK7me09v@pwZQ(=Xul#}k?Rj2RF`ot>Oc2YMHW6SbBwjMYi%y1
nSMtx>h_}TSQbR#ZvyE~KJ$jYOkiPEaPU??izxgu#?WTNq`J$p2xttX#at}&>k(3cmy6z-vL*b6G><8FKDeg14n@IuoL#YtQ<H3V2n%BhidZpxWkL#Xx<uDj
!wPZ7h>eOIj1-RmDeS5uC3(1J8zy>DMKQew<vm}fcYldp7|r!em&C8aro|h8Jy!mwvjl5=xTw<^ooQY-OvOo|0Z=CYYNZ5+3sXytPjDOh?RcHSC<P!HOzk4@
Wxb2IToA5CtdeINiM<n<qu!IG?n^2l1U`$OVnU#@F+aV&lE_dy`C~#z{b8C+Lc!Sanp^GTh8}~Hk0KApCIu;HX%WRP(#?V~xZKu~^xVVIg5Wxal00y7r>JG=
{ae1SjnGS+&tD@wqGdN!CA67+BiMkHUNNXA!ck3nUI+vo#8+v@9M{kemi=6_@<6!R5rW1@7u<NvX&ZU_&~P}Z0DsbZN;lEfi4?A08wZ?x<&I>+>A`b)NHqYl
XT5yZy9D=y5d#{aD1?SrR?EJIfJwI9kPyVSckjq-5LO;ZZNE-S;UHqNx`iJ>WPuxUYPBH3^tBo5F2fTmUqa@@sl2L?D|EE44O!p3O`ZXJ7LlUIU~l2p_Cvbv
T@-9(-1-G-nD*Z^20OOa)qVz=q2&7PvTOmy^x_P6mqA9;n2+;fvr6k6Gg8RO916{G*Hw5<)$O$li`uAhDF`sa^;@zkgZ!0S8reedtVpVTtM-(yjV~@kUpgAw
*uGRJpuaeC1hFyx9*HP&H?&&GCZ)<67P$-Fc>LfZSm;5WolW}2o;%GA=Vl*We18nMlK#zOfs}=~5zQf$HMg%V?2*u^zo?Wcc?&yOL+QeXyI18BrAp}ep0xrm
(C&QWULx-zYCyd*lW)t?12LDHib~dC2o+`C-<-qz(7r_u!iRZ$WD2QFbV{029jR35C1n^5_%S|jK1@%I8r_1$(pG?`OUxr(^Jcx?qBy}|@VV!Vkm3^)F>Y<#
RJQgJB*L;@uk{&0htoIFu%WFDQ$A-5Z<A$pbR8B3Wf5tn7bW0@4Lg>ngszN6xx|5p`dw{`WaqpD@xM5U&k@MmeDhhoPUgZc;jc7PK6!L(28ubK@qnAC^!KYB
tVK^*LxJWQg>!_-#Xc_z=dNa*K<j6C9(Fvkg&Es3hKAP&PRjJyqOT}n`+GjgOj`?GwS5xzW^|?6Pr_hdkluM-lo6nH_Qaem7p8ssI=(M=i8C=(@<!tX*PKIU
U(DMo%IFPh>Aq*Nk40H^@%+{fOA0i3E^(DOMBhlDozq5dSRI>HRBZNKaG6D%*91cBR}5bEVMbQ7U;5A|tLY#7j}Sr7LhNf&p<eO!zd(z*+l{%MkzwhTO*zGm
p|648NWUd_@k%KZ^))1H#yWMLx;}z{6!W8<jJs{t*bnHuoK<wrhfq;jVxXuk4rwrcx4hBC&iG`}Ly&&Snf^10`e3`oSgF8CPK!L)gI-<#7WrJ0IEH#PCFF>k
VRc=IaIo93T4i5ihupqrc6|-zv)Y9z5!X1Am_;G>PX;1CAwyjORi07vA%Gq+H4N9&zg{Fe^<45+nSG~(oFo~BF9#;bYs0i~=)wwsZa60SylxXDxG9-c`P-(R
q)r{^!0R)=9BjHNMqaRDv7>?31ST1O-M%G>IWane4U{)gTJ)(H&D1e&>TYb8)8HnjnGlN3A)}sp3q7lEWbu^hHJ0WZQZB*^A%l`PqYYN5^ZWFzD=DvikNCo6
*x&S){7rYgo%<<O@^ptZ(kDjbcVh8B;5Bk6!$R$1y`?dYmiwzd`@cHV^yT1`eT!Ct6N(z$4p#q*KBfGBHuAcAsJWSfTyTLvmi8O2@H@M<q}gZ(6F>A{J}mTR
FVIEdJVx{pdK`{>XHD<J-us)(yS-a2R);QEMVbm&{%M`%R&nE{IoYRKJg8>J3Lyr-trWL1-M`kEPz&l}1g1jbC}-BVUy0!h7~qsMju11L;46<p`Np3B00UdD
L$p8b8+g|Y*RKJ%c;zuj9+j-Ru0f6KaNpsVNIU#Iom=F}M+b6?+Ec)rliMaBp1B)q!%+Kl0+OS_kj}C)GS0r0c0lZW;bfS8TB{cb0=Kd9jL_^#+*%U03IB_4
818o6dT{dY$6LhszQ+n}FjulFo5o4^TDzl>41LJ003btW-a)&W=@h`rTG$TVm^(-s<n@lbwEE)^)s~k-O=wMLb+8AsPg7->^G$#{#s!;7&*F;h|9;!9H{SrK
o0=KycvpbFfN<i$rH<CpNZzBg8HtLT6drnMYO^RlzHD<p&s_L~`o<0Y{ERN76g3W}bn*d3x$lJW=cEjKrRRv-_V$u;Ujg|_e;;jqPb~rNmng3mHl)9aJHes!
PfEb52;JS~1F_Xo7bKC6US-nA_{$R3t5STWz#|_iEM++44OZ%4Gk4PL#Q=p<^jJ}IzsEs*4&>w0mGtGyCM^;B(OQ~t#8}LuGF|gBJI|%i&T`3Ohrd+nNu(^_
CBZ6<gBz-BL(Z=4YbPsPXjj=7S9+#egPe0ixVT#fSd>a^Sf9!cmvGb2I!=WKg!rC?pVZ-Hq&8PwJm=|@JK&=XOtxisU3J2Td5^K0<m6<3-WF=Jz$v4FZAz9)
i!MIgnbIitkTu6x#u%e6FJ$6JiQhs7OS4I=m+$=E<cjkuV9dzZPv{e3FEb0U<9_|1y6f&9ne$z_pZtIFBWCY?q5%!Fw-d}qXtp@qTqlD-!%Y#YmH=A%;7LQ9
lW4=LZ-iG{(mVN`MZ|(&;P|zG`3~`I*dTI5)<;M*sGtsNu@wki<KJuv;-2mI_yckJ?jcX48ilN>x+X6ZZKeZJZ5~!C{D7l;dDEIc^QI^z=OY-JnX1lIg5;v<
FZ)f?&qdR-7JALTHrmipKEv_H0=3irbWS0{0?fFITrD_kyx3*0Dhr_fdyr;u>vEHe8lx)%<~WxlNUj8yLdHObZwNab6*dq`&3&rf_R>m(2<8z7i-Vs|l<W5q
@+6yzNT2BQm!gkR)i7LAUF9>yn=3Wo{T0+=85IR%Wywg)hZyOD5R}PL&fk)FNsr#-<3A~dn?C*xdCW9-lqyMezBPeTARYmaDCa6l*Bw=At+1N<=)gV6-ZPRU
89dMOjEal4V0{Z&$gAY1gCDO#s1&t_pTL95h8l`f{*u&P`L)72r>uNLjqA-A2flZ6n^D?ei7te6-W_3G1eb&ItT@HC_e?}br7iw~_YXe4*LFZm2)wLj6_r;v
7SLNS$Nxj{V;mS74<@K2ATx@*R%aMI@T&nTBTNTs{^li46#@V6X+Zx-z4K_J$9-|yF!B5JYtWRJ)@&aSY&0_fjhmAD3X}l*tRxVZ_qU-1s{7xZ1MdKYGCp^N
tf5`z>Dt7aE_{LR5`6iZNi+ca0Xj;x9mWV`>5}f9_Z7Q&3KucyPAN$KqmdbA4QfV0Uh5!N^)gze2^vsxQWtkC*-*jX@L?Yaaz1y^u7!xUGCJC;ttbk@r^$lf
`$A;!C5x7$%PIraP#fyGc9VtYv|?H1QWEPWmzuIU{|*}69`_M3c92&YGtzMblRjrv%81bwtn29M&{V80t6cUVoVF$&9B4*bYlzbOw?x3IMPftNdzc4hLzHYH
Og>E_6N8o*W5xD{R)EKI{Phc1rpILk%!KDJaPYDAp~9lTL?F`O^!}|0EONg|4^R=7YR<$81WKQ|+LK@lKch%FCMOpJ$zb-;tsw+{D%hW^2CW0crUL?j>|!F^
<NkEF84ePHcSRUA1Rte^g7NfHEJkOu(c30n=aMi?->Wbpz&)-MnWe5&hAqjqdun;RgNo`5<dC_dHyOU%7R4>%@eAOF?8G|z(tdUMkQw8!>*!nJ;Q*S8rP==B
oP{%~lou*4I+t&+0{(tM)4-8O+javd=5y)cxqJG-3*CYvcw9}-t<plygBjVvdngpl9G6lVpWt$W?PE11`%IWYmYC3cjDMeI1<AZUnXvG3Smk{o-RAOItqF|I
@Pvh0$lqeCPs3UgN`*n|y%N@tZz7Cs546d38@SnmER*Yh3U4df&6z=B)FrH_&fV;8Rwr`oQwzSR<PGqU0lkIoI!ho1JP?Rr+*~~is*b<g1&lfOGkwbQXagju
Dz+PSPj9qpS`TZV0Z!kAEU{1IouPl>E8TJ9X}B1&Ig^mZSUab+>H>yn_@mS9yam^mz$I%Q{VR7(Z*@q7h~&_oW6QW1<PATw#*xtKle1c>G(MoV+udvpPC`#J
nX%W{2`CG3!X{uZngUjC-R4o0OKHPQ{Mm)Pn0H4fYkgGvOjDW3p4+f&O$#0W<xFqWtesUmM&GBtYV|n(APLr<M4C2Gh5H{`__n<Y-py4#LCq|W|M4?3P`S{q
%d0StY5P5+`D=eSr_hPO<ye24>ctO#mNBR1n_$ocRnVA*Qw;TZdScKUxv&#1layFZ)2MM&NtN=G+pG!@`S2<BTUeck9*+v>sj2GNfP$~MWD_J_qZG`Us3b6R
%2$ZS6qU)A)7pzA0c5wC#&;^Av^)WS$6u1XONf*Bz`o>w6psq_z;a*oH69KoON#_Qc5g38JkqfR)}w1)tzjANrgIDb6KSQZUl2XJ`$F23F~&e_9DwG15Czh!
XhrgiK99jGJ(Qn1$_E}mOx)ctS$O}1L^K`XsFNyuGrZbhQ4IX0E&~Z;RtG91Q8{c(lD*p^^S;`LvpT_MaZ~Si3dXvG8l2nm<N?v07oztFt+6|_n|zXsFu+T#
75G~m4ykGF>+rcb$VioxF`p=yP+nBki17j$zGwgUo>hn8xI76*Z|9?A;e$0t`pOd{)W&=x+d{i{w^YQKDB4AY4=yGS#vC~E9AJJHr1GVYmn($7paQ(h+5_B~
ZY$AaSk80%_+Y5_gejDbt=ylau8!%!*EuDGAFWn}wJB!1;Cjm{^COObueU944KWqtKO_pcZuKjSiOt)v${E32GoE(v7+Mjbe(x^!vp6eF3Vx*NfY{M2O+G#E
5bwmf8YAoA7Mt~`7=^AHPo9u^dZN}sxKc)rLc+zyluVBe;SOV`;ehm>o2v4a;Vqyf88!QyU{6Kdhv}wsj8wg@w^ERDTCG59(aQDkP~5@)__Gh(;tC+l`04>W
4myA%?o3`F7ot~g3q1fvOwKNDj5+736`oP#%<=_j{i*;R{yhgG*McmIxk`nyPDrSf|EOeI*Y;ofGl3Cg4tCA7?iMiQc94~=I&y4!B4{6^woEvlX((r~R7x%g
^y*0lRbuRx;b!1;o>QT{<~iSTorO@i{`g2F8XU}8P8qJAhf$pPIk=5_0Dk$Z`}p)@l>FHzO0d;M0}(IoiBel|7aoZelYAarkahl~6DwLco4%r{ai!E`lcz&i
X{o!w>xXXWTAC$ynzbtH9&qPLr~`QQ0)W)R7Ov`;!L^38Pqfmh(Es@j-6tl;ywpZzG=$!D)A%zVN!_vV=JMY$U9gQZ(YX8wO8d?_J2@NPwTW#7oTT09&nnBe
V1*t=<+(A_N*Jckym)~6mom<cM`-J&lTSND^a3u<eslQw_oOab$Pwd2M9voxD6|&+(MqzCd^%(pd$wT8Q=H`2_%nBC&(HAFTNxG{1W|NT_@+XfbKW=|c?reo
(|(L9-ba(GMg&2>EEB^$_U<_xY2nc2M_8_&Fj-p1O(+<`lx_AJz1}?_dVY|lz03rU$Gd`68RSy6?J6RLWlb5dFkFN{rN(-m{pMb{;?POf5G5hMYrQ4T89Xx#
N*}1U`lf``EIDQr>kRXyeLn&@>bKAr>j3T$mB#lDR$*v7s4|*Z9mth7F*qx~<Mf~C2ySB`G2Fb+MWfNpnji2N7udv-gqQc+2Y4;BiXfj53JIcXAzWtH#SMj@
oqj`)og58ky?iWdyiP)pST&H&6q*>HzIe8G(I&qi`?)8_AQfgTC&OalyXZQhQXd`L7Cm+mJrc#=L)R?+uUR_?QuDl?;5RuvKKC7{rY#N<W()`{77UWOH}+WL
y8$_rfOtiqvA;AvC}}4Nn46{JMD?TLQRLM%jde)lEv>t?k^LWuzV^H?Y^lm$kBZM@bfSZVj0>uO#cjw!{|u464T{xq7%2P6?1GgeEB5&xk<+)<VTy+z2zdyd
2*4~aU^@&Xp|@iGw($_fT^7PJaqdA60fFGsb1zFUh99_<4{1P9oVbi5dcEWa!V`QoY02<cu%f&$uZgvk@1p>!Oe&aBcGBKY%(kAR;-AT-x@1-j33!Me=N`ee
^-p^;u(cI}GNFu&q|FNW^d2t@#B2TT#{QfHw#PZv6#oBCNFI=f7Q{^Dk7?dkYM0K^;CQX9a>OB%8l)9M&V`{}mu2P(=OUTMF>;<keO%hNP}rpUhj6}+1OBbu
nV5Pk<jm6w#yW?Wx;5|3%Pyp^TFm^%|Db8cDRwc<J*xKd1|lhhv%U;Yv|}jNzsdzj4K43y)erHkQk3R`y3EHt$~|IIZUzB)4rGt>%}<1pqoo*<e*I&A9KOA&
l#EFHkUkFM`?cEJe5(U;?jcY7ZIL-{6=Dvu36VSDtYSA9@S=9VlXV;ZhNY%(f3-ydnwRHhmShmc8}(O63fqtXe165IiDwK0=l-3*?lM=-9kRUi7LKbus+6c_
&6b$v#P0BNPf6r8SBac8Cx()GtUHs|lVgMvZGAX^*y5j7rSM;VAPAhQ`>|%rBTecUE)|l+sHp*in=}c89#AWMZD$vo)2JFdS-R`XhR+m5nOKAMpFGD)Q@_Ky
lsHAm8vE<6cme!iTN_waUSfumPniIL-~=#2%@_FnInJ3;^p^kgSmR?Z>l>1XE?7dm<{DA<nSWx*HU3{XzKK~=$@*3P8q?=`&nxlOTBP$}7Sn?meb;gzOeHjL
%>?`Yf^1td#q-H_cH@ngjy;1>NoELs=*qX8L>e@^Xu4}jvBc|XdT(JD`>b#=-HpfCsbzc47jHIE8)Uh${{{7B_$nC4f(9vLm~YQKI$7C7C(FJw2(8qMENMSm
F8+CN{D$*v(Lc9I(~Ng?=i-S4_YOxd=GI=mbMqLmb3Nr8i5a223FR8G(>*nNuXNW%turIQctpPaY#{`IWoY<&Z)y4~g{JNW9g|EORl^i<Lt@loM$`tq336rT
H+{0@S9<T8B7o~ze}kWitke!{Sq)w7GlVa~WPS)+Wm-II-XxM4d%DlS_yWg1J6ejN!sv6E3R+2_bxh+%+L68D?saEF@U`)LXwgIsRhqN}VJ2_j-k38UP4e5J
6T%7*yEzXN_aPT;=y=VQ*8HiM@d2-P=ADN)noTgtiQ#;a2Top{qw{HzQFxDDhn?#B?yW8-J#375WgtkvujF*+M5WVEALI>=jSbxsI7TTqP#*q37!w6kpcxew
M)rdB#=0u0H!+O=i3D;ZX;>fBOYv1x>9D@(p!Yiu(+r)B{sLbmG%jU)ujO4!T_^4wCsneR1IsdlE?rv8u~<)tCM5$9$N;7pl$XFgjk>P|c7Q4F06!2%&FSku
(c=(m(;M9E`irrmJcf=fKF2W@6KAPc`i6$uDv^7G(G(kd^}Rayh8l+1ea;0VNM!ms61%}ytJyQh{b#I^5Bi+BhymBuXk>)!)~+z?3w-lG3nEe1jM*cierC@_
J|*o$1CIDrl;B|YLGihp#SX}wEq{p(SMj|olslVYf{8zq>RTd{4acYBx0{kb_y&N}w@^+5<-#$w?)Au+vjq^MUFVZ*+`Qntd=(0C)uX3W_a&CR-!J>PufVj!
!B^=S6e?Y3L@C&~z_G|#Ex@_~?b2;i3gjD#**ORh!}=rd{AN`8LA1d4-GwW;y=d*EyVt{JL|3KUmB=yVEF~*?J8tgj;pTuf*CB=;xJrWfdCKWl#3*MR4Rp73
NW0<toX2w(A<X{v?EJ^zYK_@FEH-O27F?ZYKa$0NfpL^4mzRRD-K5}zL3{dyU-lfkbc+Az%UrF6sO%RdhP<$=$<Rt$WK+`q7|7EdgPVej;x`(0gq)?-2dy!D
X`M*Keo_E?4Y#s8&ZvdOf*5dRuRD>_=@JUDI)ev80zA32??m}8gy?^(F%pQ7Ukn(Bi-l>a$b2JhTi{3W)7{FeHX<^Wvudxve}?%<HX2j&*P#$C)=lW>5^t!X
^(PdTi#0hsnSDkdo7i0P4_qTPJ&vpMvJW0ldjwMdr8m*YXpU_Fo-aF27$NtSG6klUHB?(!vKOC6JQ!^0!Xx?Hr@rX95NvvvP@r*iyf}dtt}!ai>VR42#z*B0
K$8K@JAR;qt}(Sk$NsjRaZ#0+|8}E)bc*x0`pOJkF0Al5aaELN!K&FPOp+Vq1noqwZt2rmlXh89KVAaH*g4>NZia>_<qKE_o014#u^uRpAgrjt0_Ew@K{K+e
joN&~AmS$V*i0VQ6T$0I+V!3%#Nl20l<KNX%N81B*C<L1)cPhGNC>{2wh+aLHlv=T>ctyGh;^uLVd`=4hIQmyiIzbs*qY3-iTU55{V5rMZiMCHiSLbEj=<%t
AjDzoU%9ftjeW)(?3&kk{q=lfx37UP4pwvztga7j#0~T;M`-7zCtBW3dE8Sy=}++v@khSew97-3VisxKerwMNE%R1^VdXd5*ceJOo4J;!6?S$jno7ius-vft
))oeN^tcsEDbErz*hOTn=gE+yW2~A6*(8h;&T1Gwr+gMb=!Obj60`fSM6KK4X{$+cc;VRh$d48UBkRZniOu$(zG<<eM3Ln<V?!Hee1$D95C&c2{Qn+?NgyUb
9Q#%cBdGf8*`PD|a1AG@fk;sF?phDo<q*`meN9&gX?F0YlX$x|-S3c7Dsb5@Ea#p_%_KPb8Hp-_n=L2ee0P%N+gqd-?+BWq*7Hk8`)5DT-7<kffjs1KR4kMC
O@MkxC^uz}4pSq2pvNsEl(pA1@(hbcfhRJx17nQM#ll}n1b4sOho~@wp!_`j&9B%MP;|QSOo@P^tj+C-J6CwKf1s};AOx+j6mVnX9eb=05<ArW{tt2;dv~+u
O`Bo>DWP!d?D0dXg71zWO`sripcFT@?szo4!`1Xr`6aFtUZRp8RM?=<f{A?K1T`Am5pR&}93R0!WODc(;RkOXf8I(xHw>*QBUpDC@=z5QT@~G9_?sXlUWXCm
CQc^jqvZ?)DR^gro0;TC8<KUnbE-v0=*}Le&LM^Qv~}Ol8q@zzNB1upCVTM1i>o}D>dv0ITXgtJm0TeZ*AoE9F;fkFj-VZIGZaX}gx@`XsLW*CjPZsOoD1<)
9-hIZBkDR?#WDNDGkN4vT)?Pg&l3kqk1_d-p;Jl@#j4S0ySU)~l>T>J+w?ram^um<UIvJ-AiP?bj!$5GCkPtS5TrdVYz@W_6f^Ii^WQk~bJX(`(XJ6Gv{Xhk
a1Ac)HqUeBTX(E^s9t@QcQW_xG_=)21G?ueRYa<kl#+J!O(X_y=b7Wug7%2vmO2i`?2stSGc2~}mIIp(>p44V?y}BO{q%w|9kwH_D5b3rAIPm~x=`gzN6UXu
i@FO*AnC|CH^_Ad3)v|u#}mysB;R=1xzXZPdZMPLW?#U9M^U%RoSdmXu8eeD5~&MF8=*>{&(^>Xw#oQIn2D(l&<&(KG2~@yu<po?mEW{Z#E^fPS<v*@B7qXn
6dN?)erLoUj7l1do=9EW$*@jN5#IX{(5(ezW|~4&e91Yoe4YjqzNQ_Mjt(oh+v+s@+IK;0!x9fAYxLzM|KDfr&G(TaI3{{z8N5beP+Db$x5CFMF<GJ#&Osiq
s{!g?icWpkW|kmP$5Rb{1iC_rNOu_Y&0)Ig=fWN}_u;^vFkU}%za{#`kBT!L^s7&Dbc-$awqU@cy+3vCgiPFQ4$T*O(($PFkqY=;`fW&ZT`Z{A@PxMO+*rW)
bW}bSaFBzVNo*-#JQ0%eDN5+%o@mx>|Na%t$?(&}hOs~OrNS#xz<DLJ@`iy?Yc?Er0MdBau>``Sz5B8>8|<|2fu=O;v4_?ntEW1w{T0a5<ZkiSq}EmbLsAz%
ny{PQn6O9`SX;A9X?xF8t5IE+R)@(Hvly7L{A?E=68MWG2-(6evpUpfQ-yX!L0rM+ik@5g5Ck}{sVjR#)&p`S;lvt4j<fL&t6@~jtI|zVmE=2TGKfczEnwrF
IdU8}u|6euwk_2Q-dw6#BmU~NsXF6`AnQ^Jn>B5>n%_H}YUD1kN698P2ezq@_A~1IT<l&EeZ`ETNh$HR_3IyHb<MW{eD-V*UW(N{`Mg)Rd*A4U!o&LgWK-*s
?Siu-Pu8j(*H)V?_@==sbSkdHSY<dyS~%s)#~M%L;mL$Uzb|`f8mPR>JOQL^9O1(U2r+U3TeuG;@HwZV(jy>WIv6L92fp5386!E4HF^VH(1FX>fB(5cJ=`7v
rb@oatar&cbh+;Pp}$J>`GISJ4YR%?JTPp8u5-<Su^WRhK?D}e4Z38YL)^3`F*IJ29Cm-_PbuJP4=toZ;6bH?x($NxKS8yl`Jg5gh4ec*Rj*BAOKui7e4=em
DXuhE&K(>q7?0rYU1C#4F$)<Yl~h+lM>vkmyk4Wj{dO!-YGVCu^aS<UJuiAQHJ8lw2rk4m%(n~txK^)|!udk&>>$?93tq9+EyI3uXr3GG_Q;XicSOyJwo^8t
k7+XbbzqXzm+qanCCd_CSHvZL0B*A!|0M5Msm<g{Rso>gM7E%W0~okrh{<whGkiNR>T^pT8WP|u3v(V(myhTcU04eSm?j)D1<7{=DXIA_p6F23d=RFpS!@M+
;pK}a3|0=V{UKM+h)p=wnqL9Tmo+EXud72*ZFehrmNUKedS+d46fm{M09ZBLBwgWL)M#JMnn8^-*<p{*aft!bWG*1}07tOL`<hmD#xp(TFzZxcs5(?pb=HIT
pqXv1q&+G;$5gU=l8@o3O+=_aZ=oAC|4!!@HXrvbvqrH=b0m&aG)5isf7wzutlAOOgp3iLGlAQ`m$rHmuHy9SP6aMvj>Gg?l4Ep&D>hr9rrnJj-hU&r=A*4J
8#Vq=+14$_3gW`j76-oGwxFoUm}Sk$jPVB<vdh(GK`9gwI}W6f^+pg(s3ea!4oD4^(E}H1KE%d2G<*Pt7*<=Tz=3lz?_QPut0b@7Pr#RKLIyMuurox7OZmKA
aeP^(Pg(e$sK1AMlY|sZj3!NjLkKO!hi39*ACG^?bz8?kL3_5{`75>}WXzK_BO8qj4eR%uwZ5iqNSd9QH%}auh!bn7szJ)<wv<p6#E`i~-b;DEtm=#!Z$O*_
oHlQdg_cC)cZVP_f#}WN&g}$BDPiX&Yfu!|c<5)i6_Q_oA7<p=Un@~eN^Hf0>!e6JCa<*^5zhqc4s>D;ZkV)WvVn+~n7d8N4$9)OmhomdgQ!45jSCqqgE<KJ
(l=>|Z*TjXDQJ}cw<`cHIF7h+pn8DQ&lco-+J@$3lpaybsw6YR17<1^&!_stc4_8VDj@Zo)Kc29=`bs7J@*c~+9RUKdCvNaSLrHk1XUedmFJ>uWsjY$ACy34
7gwv)+v{KdT8D$uP&Xx#1dY`Qma~G)3Y*v{x`#MNZa{jU0uT}fFIPUPEGQef>D<^ige8q`8?`?yWJhc3ru4}n6ZpfXo2~VO6b?L+bzvH)=a|VDcM!!ty)`~X
cig5i!le#%^1_rEk)A8NDF%IS8`^G}uXN;+$TCjhFHvl%XlY3hmfYj=8=4*p*}zRg^E&anJ=19Eu14@J<G&f~Ff0LUCSQT3I55*h=B89ZS@rO7duL@*lmf$I
H|f9=gQk+_Pc6$~^{Q2vU-Vr_ZWdH6VwEg=6qY;;$5_~A&f%*|WyrxTft)uRNV_DowcVaoJU$2Sevdt+$V}PSvaZ6?okC!5M<asik2_fj&rod8@`Nsw4h-*l
f25rj`_cd0*S_A1P)eT6W}IRf`VT>Y_cPfvP{s5CaX6>o_%#odmS0&k4^_Cw+%{e@eaEwB`D36eXz|;kOg_3W92wED9b7NK0Gy7TaS)z$Hvw?kn_+|W2I?J3
uFiBikB-NFD{lH}b*umRM}q#FQgO2hjtZsg7C_Q*O_t6hmvRZX1zZN?O2L>gss%5;%YyS51N0~zA%FCHG=CDRf((}+%rj!-D*AD9IH{SPkXgF_RV8bw$i4v%
pzS<RliuP@l`I<Dq|E0$3tP2=ypC<0d}o02oaEtJiY!`TNhUf6QH1L3h%0ND^ih7u*{OM4@xchNnMvTayvC3|pWVW}mTh^Sg8QcKWXcnvT*mWCj!Tmf>lAOk
p9}bn^k?(MB0V3}WTx*1v{lN2tm?f;=GO&cCgK+C(AIrZvY}Fe!XqqyE}~>{^Atb0-<_5pBXwjKYb{(e>r3=%vv0nR;t%FPL7rDe1oP{d({p<-(WW*xO?>*R
cPkSTIOu#mRm+F8>nFo<K`HFvu7^ZIC&Q&ksU@!xyKuDh=8C^O<sGhflHb1cKz`uwvS{B%N}z;hjJ-2Bsy|IlJ?_6Jrbt4Ruh#BXMF^l}KCe9ofzJ{ty{gEd
OH@ZqGASvuVbSHnVNjNYXHhMKc+>;~VSM8uqI0Xj4Igz|v)?2^D;mJK9gwZJO#o6)$ztp|HeqhBP_Og0199yMs_J!6i+8oOgK`*OReT@8?umh@`7^v^Wi@*E
lcBUlM`Kg;DB948DbW2#L7eA=m=!~1E^BU}4G>-(Z%Y)Ms9yO6T=un(QiErJwUyY#6oL8>+`0D*I>I~cnxJ$oBEM96(#16I7t<nrD!E7@M5O0%a_xYzvgxmS
LF_x5H5(QS&*bbK8K4#8X1ffNI_AUy%{D6V!oAgUnp9bs=mV70%)VOaZYEOSTT)C*F|~IU>G%Z7%BQtZKgR2`$OCbN#w3hU@8mP4>~@2~=quK9IB`I{j@;b?
G~`eOsMJ;7H6QFs9@}^9tf0}-FVoWC?pOKohBK#K+z&j2yj<JjK2)zkoppLL;hJF8=}ft4Yi+!|ke-#2B2Jwh`S2}=w-j<$kUe|P9&jGR1nusDo&+2$?F5|$
O!!nJrdPFMptb^cg|GzCSVQy=wwex+fqx%SL*yqgjc`mU1R1N26;K&z#y>?ol*pS7<_WBfQ&*>=XsR(xnZIu?WVT#s5n@-RqC>H=2rZ)WBLxj#UM^kj$NkBt
2c@V{b$Mj#LQ|~@pLn_>lhdm5=U<^z7^p15AprxzWp1fSy`HA^X|Dp>-0J7?Y#0JzXItI~nWN~q;pq;qYia3v!BmRQ{yZTVV0P9=J7J%!j#37-4q>)@pSe!h
uIg^R>}NiazvL0>O1j>aB!><a7&3SSY%}T2%#a6_Z&U)}*(JzkJ@Dr@KK8>T06m!z9<RlG(9srL;Abtu>nd5D$ZU^9`^p>&x$+%7SsMUekdQLi1qjJNwl+$H
PVXA43H2F>)VzlrcR)|E@vaC|R8haB7R8mox%|Qf2V$`ppZB@idtld6m*91bkF-BThk~F+Y(@gtT<wj5u=h1zn`qf7h6e;12i(n^&nw1O1pJT543uR7+qS~O
A@7YdTY?yiX;$DR1U11cOde4ZO7xkqj${8G^h&A`Mh%(h`Zjha7h)U2F|uW-#rDxj=`&rxLOf@m<*yTDWkz`d^IBjj(lL8L@GFco1hpSZnyG|Q^bbtCE-sWD
yVJ;*@2P1f{N>2)5MoL~(i)_kk4k}X62cH&u}q2DuB0jm`K)kZ@1Jjpr|wig(!pupeJcSaBAPuK?M4%#3|7W5F0xl$6BcF7+va7|0Xna(l@H@d2)X4L*L4A{
i7vwx12BU<&Oj@506vEAmHJhM2TryYd?qEGId0JL0342tQ}lgq212cAM^eg+E;<>v$MJ=xwlF#MCP?Hl*PQe=mDEgnFChn|ELca6NEHeX_sQe2LpwhG`ZSDr
vH_9I^Z-^%{;K4P<XQUnHT+JMNC+SmgYL}1BF^$k`eWqE?r^Ms2Y6zb%Sx<PPrfA6%f(?AIHzJDx8@rEKM66TF!IuvAx~(}^}q-T#)t|&XSnBlH%D<D&qDWO
SwC0Io?;f(Z$Uc#fA4;vTuXs-pn<6jMZhmk18rfh<^K`Ot8pBaQBPpm#?kw+v%cpNJH2#AveUbHP&}T-NRO37TE=b4U5#8wyaMUaVu;%C8l}}933*Na0$kbk
T-jFwJhy2~Pnt`{Zb%8pM!mSV=U;hhuOZja7Ajs}omU9vqnLT<+&$S^ba$1zU~^0f25tL-=mZnyaL5PU3e2Mq$7>-*xXq89W5BpWAw{tm*;g9YL7&B-b2Jf#
qg;<5yK}qFvclsUapY0asg!QTUuoQwMfUx3+MP?~lT%OdA^bUZv<UNrMA};>?8kvMntM~P6`P-~W<)sK=F}t^<8P6rS64TqMaFX_#we+WX+GRT%1~@j85Rzw
Srx1|FTL)<lOGvVr&D_u>%fp2<wSLkKXI;<u_Q9$C^|d8^Fb%`6f<2qLiQBGd)|S8rk<V*2?gsmHF1x>vMuFR4)5kopL|*BD5!H>vY7A_i7L&2K=J&Robdnf
>D*Kx72AYx%1@4nnjY;Z^*5pgwE-6F+7_!0R2*jlIRonwT-UMFnd>EF!FEI}VisRMsol2<{>T;2qrb`^xufd_Li}><HO3`DUgT%?|3y(0$;S!@HBQs3D7jXQ
SD1Cs7Y&si=W@4-PB6}fSG=XyD(tjUgOAHf<3R3_-4(y1Y}2k_SR>#LgQ@sYSdu*sB2Vvm{8jppUwD>l%lrMU);3@;z#uahkTqoMwyrVd1<H%hOXTegkOex~
ytU}^`5|hVkq&DU{puEm`0jS#l`MJk!ETd?JDWyd^tZaJ9*K4WVskE~H`5N_0&~A~(!Y8#Q9>r-uthO9mx1>^oAzakE2pXFJdYlUF@9dw-P-}s+7k6Zv)R+`
ly>)I@@)gYy^n9qP;fKCSqq~~p!3VZ;a=xBBqH0IC13)v^7V$TshHpipBQxbv?JdhqXwh6*ob8KOIR>|-<*F)F$EtDUQdU|Gc35%a^U#1N@+yJ^S`Vi0S7=&
)^y(`Ro;v6YJ0c}wofc7Qj(arF^lq}W_Qv?%5$+!t{YBRo7ELw3?q#@gVt_k!Z(U6XMpw(DlbTuTMZUL$p<GOjb?TowjZUXb9+iVVLP2%QTD`85Ro0!caO<N
_;je`Z;?7?!lDD#`j=jFpOXQGX8KX_)FxT3mhOS24WHE!{GU$UmghCG41FkTjtyD|ll}Olpf&`P`kVVarj&%^deIP+%d4L~1VRX@G4^Jmw5vCH&o7jP8Msc&
HGbC9LsU2C0ttFoAy#-p%fWDhRUM+?=ZB6A-dSd*A@Q~rWQNa63Wb{r7sI^(*_@2fCwUg<hFjHnz-n%0T}~za>0n;>pUoLCy-@R>ez%v{<VaR?qZX(jc@ArM
xevw)IWuum({a@ru>d9v0G5nC{<sS}&jxD4A8p)Q!?7_&dSKWTL#OSug{mNqQ?GkKE$XR%AQWBdVXYt07i@+toBF&MqA@vwaRlP~$`Ze*rq(7jd7mSZIg~`e
d(dPKncr)QqF{15v5gw#?~@44R#-f6uF`Sy5vL%6MA#$jPx}}Z7R^NkvQ2EAGkt!<0QBIa(y+WEV-?NJ?iI%%UtE~H(sRR(=KA;71w>n1$3Txn3+oKB#AV>_
5gjoi7{Q$?K6c(d;4p8NsrPS4t$;z`;EOIWQM4WgF)jcn)TX);0X+_&lD6iv#L?(bZ7)f{jx}->n;0$aT<qGyF2Ol2QAS<3_~c0JqM)i1P(%y26)=wB{)I>l
5;)QN+JoWNRF9#hQHrB{+%=E56<najH>zCPb2p580jxsfyLpFcWodBE+2s60Ec<2%91uJ}=oZJ;og6HoNy8JH`O;R=0&;`zXWIZZLUVhw8cx^m1`#@M&{VIp
kpNF@9AMZrtP)w*57>Ij`pFaZRe3CrTjBK-6Iip*GDUw8<+_nJiLFCK0gN2t9q5jot$imOlQ+{%q?JX<0MqVX>W#)(JS@xBhs=R%RT6W4zuw3MS{4NI;AD$z
>ah7|AD2~zxJA8{zWjI;ePE`qzWO0^0?*5hO<&1VHG~+&(fo58S!xaW+vQ%(HB)=cF))x|9Ef{ut(Uy^9oyjYS#3e58NPvvcz{&ee6-Q94#8oo?8-<p;QnJs
^6#<kWzO&xD8UsdOWii<e=E3e#IjjAqJ{HK`y29*s?@qEV<Hu^CYbhOBcT|xjTg@Dz>tc`7Ndp<=^@Gc>F704SGy|)mr|_@U^vQBHz8zd#VRN>;s@Qe5<hH|
_ewn%b8J@G_BM$(2}0hL)cB_S&nN8@Qw3~B=1aq@w|RVvz5180QvCLwG%=gpKnA=aIpLNYBW;DF8@@1Pw{1>wRSjb$CaV~vG<7-5WLW_1$@Hd$;`U^Dc||49
OF5)Z$WN@0tNBs4|0q>l#X=m;ecfXfE<pOHf^9k+FduU<&0_Vn-tcb?smJk#B&sD>AbynYBHno|)qAx~_0*>k+3j%XZRH3r@ujoVK_V9yCW-AtREjT5`8_+g
i&Rx1o~!h!XK8}&s$aRTy<(Gsp`rzkOzg?55Hh0m(t#6(A$84#<gVyN3u$oi9qqdARg>kZ_7Z^+=Q_Z~`50_UqG$eDXaQhOs|EGB4Bd|Xu#Hh+J`9f9_jcMH
L&@**v^;l0%}@>$)}Zi9qm#^;w{(9dsZsc|@zJ0;S038MCW<9mp8MZWHZcDdV~ttN0pMD}E~#Xqc`<i4^5HNJ$amIK%Dm%8wa55KiPpu_wAfYYfao&%yloOz
@U}Dfv*Hxa-Ei@I+5)xhQkSgDwqVmn)}d_?_sd61H1&0C`j-~#L_!<>iNGNf)G<Tx>?aJy)#%%Mtb>Z4T2m%VLS%ahODm`4+s<&8PGXxv(TG&5>})#MzBt=e
7OdmLAQ%AYx-Sv3>lk)Q=L;t$#EDfN(6GCTvD6wd&kI@bp;X;XzX&&E#IJh6e4?a>38Wu%+VH*U>jJMTjhJlQ0$BdBly4>={u#XV*#B<>8sPP$EMhW=`Y(&5
m`iYmF?k|^bxb{qTO4I|L+qrW<Do5^kIY5H{mg$xohQrGkSfL%KO-l3Mqm#KT1-`Fbg!51TZk~uG7XoFsdqpRy_+qP#sr%YHv=+gclFp3-vUTp*pXAB&D-GN
sk#~0Cwpevt3y~NK-k!#l<Z#m<Tv}+mC=jrX}1#6Gq(u;B*E;Wd`?`z!{<a$5gT8#Y_#!*0vLP;7zk==am2W)j>?U*$moJ*=i7OJ&JhOJ7)1Vw9@~AAlf0Ve
ZR1(=Q&(-*u?enq+N!ZZnRBnVB>~(xFb*fSnBN8nNp3j_+V)fbVp9t_eKC@Bx+ho-l}mlYczuzRll^1>LM8EgnyD40B&rJ*UJNfunn>fetL!|fv2B>sN^ej_
Asl`j!;tNn;2;D6qlV;~`y7yKVL?hyRF+D$EVV|nuGE5czhs)FEQU8XIt$PKa%${eJ3>At`r6WkR19cvy<fom--B__ViXeFS$pLsWhlI@)Ge=+kfa%KH{gNz
hfIx17^a$^WK8aD+TyTQqlpb`sb!02(+oK#K{PyTVvY(A+$s274HG;RNJJ~tnL7>mf=t)Ul5O^v*Or{FUdfa(unc!f$eXh~l1&~mKNsXA2O>W}p$Ip)e{e*0
2CoDnT$hmfi@}R_dqh|vbJ^*j(Qhdp>s+s`ii&u9#a#C5Mi3+=7PxF<U*<2aPe}_>pK!-Kx?FSZn}z+@wyF=Kp6R=-hbS`P@5<Q+sE!B3b0WEh<W%QdVeQCK
ePo27We9fQHXH>U_Yg}i2p*ub@a3A#A2a4G!y?_y;ggBQ&CC-aO3lGzaj$+YzfG}BKcmJO&p7RT%*!yjd>yhSc1Lz_u1;+hu6Qk$Iu?a419^V@AxXf9Ym^5<
z^D+npq-vyEFVY+3=ZiRI5z2B2%;S315?+A{)<$ayM@=}H-v+A@QYsZM_t5XT~;FiIwqAu0xH`p5ZSNn7FX9%Fne4nt5|)*sx(4VYw~^qpE>FYKKf}i;6HjA
mxLQ6DFgrWHabaGT5}Bu0(C;`!8z&p$JW5#R@-$6J%mCYt?N0(v@iwqo&Br@qHt#+GzCan1wWRq_BHLOB15ChR*D{fwyksm&aqf(S|q7*`r*N}d{#?Q;8o@H
ET=jkkyg`uyb`x8n^7bNH2*4T)dSt4`p(u_IRh7i@~fT=YDo|R$FY1(4}f%yWg6lY<sIxg`MVN#sEm?!<t|rLkAop;PM9JR4z29B(TXw2sLJUDe1>uuYcVdy
H8z1h%UxYN1uja7W3R}{G^L~BMro2WLDQ`}dCD^MO4G7C9I}aG$eR_8hY}q4;LO(fGo<VFp{%QjiGuPgbV9J3*$n4WmV&}ahQK8o>(8N3B2^ix;Rx78TX3ak
+6)Jw<V@}igNr7N9_L7W+1ODO%n4v!w76PpqkK{Wa?rS_+-zGpo98hA(`>y{IGzD?b{3_Kqe(FA<KNq`CNiwPZQ;8jIYut7MP2=WnXd%&ln^A&Y_p3=b;CDZ
f^&L$tzF3u@e5)mvrY7M9Y>;wzaRE!pb{Y7pd4S5=alpY5J#IIXAct#ViIdQYBMz%EnDs}c}*x{JqPwsvLzc+w=?CRc>WU~vWi1vYZwP~@-X49cl<%uZSGDg
*_OZdL4kLZDBOp_Ei*0omkru9tNo}C*Ot^D_TEvd^hfrU2<LInNEJ9_Kmg;dS1>HO(@C>$aEgd7zShHpw=iyDl98p3={NepV)gkJDH~vXOshgDX$h}DkSNf)
*ad^fYfD%t!T;n?CPVF(`gn!$vXAjQ5MWAP4Z03F(<`OOL%=ItjJmUDV~jy?6=is(WAv~$%LA`H3&q2@G|uT}b9nmJ=s9%zq6&>Yg{~pk+72-OZZ+Q%IH<7U
^Y1>PCNM0S|2n7-B&8xW#@d-yXFS_Zswx7YKa+RK_ibXs_&Z(BDl4cM<+coPQJi@8csV1e|9-H(8cT$yQx@rw2=d3Qq`r(7XMwD$!UcKw?As$&fzgXZ`jhbE
rO3Jcj2Cci`HiU4S#(eWrN~)jcX>ggc%Bdn<yW4Cl{#Quy2ts+ZP2}t;8PA&6Ih1&t3h%2j&GKo^8`y9EQBN#H>eq}lw|#`2NaOA_<fuQ-1zRt4kjB?t{p-T
;GathF6sB7q#g?P0Ta-jO3Rq)tLk$PdY3JmpQ}hiX@MhG17e>><m#CSE{y0auq`bnP*06ietd$wZ&TX)y^*FTbI=a0-l;P~${!Og*2%~=1X?8+*$`Fle62Q`
?NCicggxkt8Ks^^^`oJKkc7h31V;@n8I=uprs-xamM*k@2!~asx`NxGxWXS*M2-dOE&|YXv9V7WtFid#9DH5G>PE8$Hpxd&c{Arn#ewR1a*Vn9VJx|t!hAk)
7x`O=@H4i9KN^DqePykFw4MYyJs1prpflJkN<^@ryb7Lo93+jggsoV(TCYhX0Ms<d#I}@;t<&X!SXe|7H+PXBjp;+6L-_tUt{!^*H%u=#eHf;>rpBjMF_$m{
FhMzm8lvd6GU~nb(%<WA$M~&GBdZ?o+J)9RHW7_e5Nq!f>8|bH%Rm3N<em`~1Vk75Ks?%Y&|?Ti)X`3C4%)MptLU{yJRJihEm!jOi`P{Gf<$V1ldG0gem;VV
!O$AhqTw^67ml(Q_%Hh&E>1_mokXGUhyUlUp{89i9jE_E#zV*MgF)LHlEkO9*4e`rQFs*kc75kv&^yFz0?5-O2;~V6dGle~vhoNR<}GVHnPH3_SM%TuOQ<0`
CAF=;6-Ke*Nobo14Agw#EQkX7$P#mN(}a){BWzI!)}V@CsE)V4@8^TAxXfXk=stZg&<&{3LO6;Zy?%V2jO`F-f>0=`Pv;*EL-7o2V!AN^wkJEbV7NLy3Ut#-
M}PHN;Hon#Z(|+W$bE1H#D<9(?tz5CAnX<CjI{_JAl0!r$Nu9GNQz?{(tf(vRL&n)W<VD85_i!>&uqomV5x%JBI!R{bh9^x7mLV-b=TdmM<Cw#n^<h&)6OHh
<C2_(LbNr5s=b4@&{@6aI^ic2HcLx)ofz&_l}%48iw$3+Y!HXf9jY6|BLvSkc2<M6&lEuAFJ{Q4TS}-cQ9QP<wM~mdpi&va$BpQ?B=Bv_2H*lePf00BK-Yuu
_NViz7<{NAKtM_Mv0NDpi0l_Vk0?NnQZ^?IV)$P;hZ9RLG6^`q(`Z^d;Yq+{nfoP}WzKMX>eexDRzlYxj%Wz*z`*@T^nXN6ibF`e8zTP2{9F^Ys*FnUX^G2?
06({30wpB?(ux6xW6s!&Jhw^y{DY|vV5@$x6BWQNwt!|Qr%$eiD`{~8+Wz@d7A!{orX2zcoj_}`SDzMsXBPwEzu|PBOuWkK4}FRU)7p5j0-jSjo&nZ~AwMVE
FthMDnQ<v8%O}HKSLkwm>6c%WqrDXqN$GRTw4-*li%i#vIYD}_1OWEkrG001yB0}la4us&9tIKi`~3XZLMZU>BX;%SlKlE+d+WKOXwZAb#ge22Sn^}oa+b<|
i2STJ3m%TpRYD|;<pI<zmv_5VyfA%M8RPxKry|zAmLyJG_u6Npy`f8GL~#+fg<Ig3fCb5ZsN)5oco@q62r`bkFfC$3x2EzMnf;Hds@%rotikT=eol*O*n~f8
F7Z(ewK`&~XHg7Y!QYgI%h^;2WxwYRch^yGhWcG3q7I^u%iW@<(gr@&bezzeF3_Aw0~M?cJLyI9I`sR|80jl5kTC0!%V#n!8o_PY*yYh8{;`=@!Xij_HQbAn
LFgzzkSyXNr0KH)(tk3vU`oH?m!65X!p)yt=KI}XKF_6zl5E^~Lgb-J60dzO6!OBP>w{=Q(|2XEtn`nd=3-f1KOC5?l|0Ff0bD70h~IWkL*oa$+|xBA8MdFZ
g{6JqeE?69E<e9Sl5zm7;xE1^=GlbOl^--aBdw)~L3l^lT34jhWc(SVJ^=$LL67XA7w$9+Js^eqpZi~JkwsS69S$HG{^klwbj{5pNV-XuxP;jUZrqF`B`_(?
%x7L1()+~?>kebJh#?Ziov153%iXvWN2AuqJ_JW31PEON$>r>9@o$lV*tZ4%F%rJ$-oUNetX;O;K*?5kF3|^2nn|ve3g6p`h#LeBXDiGQzUY=xD7J;n9eZy}
rZ(wIjwGiMDe%+y<$D11C73fUOZD@7JNoue{xSfofGvxX5SzdW$(gQWj3zEy!Bbv#hav>>X(9<}gAoR%DiH*V181RgqQ9_A#KlvK2VW176)_g9x72kj;s~T)
Dcdo!I){+P($iq$3TW_r71|X_IWNQ)qUGBmN!aP0Q|k{a(Kjog6->LQREyGSldk(^M08oKHJrrkW>T4=Iv3rUm@3(8^Zw`5#g+o2UHl)|O2Q#^M-Z2B;7i!6
%r^a}5Aw6-JUi5;g;OY(T!P(Z-vlmi!Y8x5X~xi*j}dC-n_L{2>=R<PEfciadB9l(2LXO)xi3KeZu)9_;TH*v2dxtl`^CTI{<`82|3lY;mt7Z1b_?s?_{wd=
Zk`BkL~L-Zi^EF)PtWp$Y)VNP$yHrx5((m=8r_Wfp`^B?F#-(l8$-1KJel;fa1iWQcWmlcD_~Ls@M}i(z``PZw|{jx5H+lT<9^e4AOHXW?IDkyp~wqV00EAt
0rkTJn&E|4vBYQl0ssI200dcD"""))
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
    # Five successive 3 by 2 shells on each flat face at alternating cuts.
    ph = pts(6)
    within = ((0,1),(1,2),(3,4),(4,5),(0,3),(1,4),(2,5))
    # Integer marginal, with a common spin-independent factor suppressed.
    assert 0 < U < P
    grid = [[U**flip(x,y)*P**(6-flip(x,y)) for y in ph] for x in ph]
    z = [1]*64
    for _ in range(5):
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
    sites = [(x,y) for x in range(-2,3) for y in range(-2,3) if abs(x)+abs(y)<4]
    n = len(sites)
    assert n==21
    ix = sites.index
    center = ix((0,0))
    panels = [tuple(ix((a,b)) for b in (-1,0,1)) for a in (-2,2)]
    panels += [tuple(ix((b,a)) for b in (-1,0,1)) for a in (-2,2)]
    corners = [(ix((2*x,y)),ix((x,2*y))) for x in (-1,1) for y in (-1,1)]
    pairs = [(i,ix(q)) for i,(x,y) in enumerate(sites) for q in ((x+1,y),(x,y+1)) if q in sites]
    assert len(pairs)==32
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
    for j in range(10):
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
gmin=Q(148873,500000)
assert P>=1703502150000 and U==2**40 and gmin<prism_bound(1703502150000,int(U))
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
        f=tau
        for _ in range(paths):
            f=adj(f,tau**3)
        f=tau+(f-tau)*(1-r)**2/4
        for _ in range(3):
            loss=f*min(1-2*r+2*r*r-H*H,(1-r)*(1-H))/2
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
T=t+Q(1,10**7)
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
