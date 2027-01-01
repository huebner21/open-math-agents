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
{Wp48S^xk9=GL@E0stWa761SMbT8$j=XTfc{#^hqj6&lffO=g!{AdTct^A_PCEV>9IA#hSTXqO4UK{a+h-dP?jK!n|vw+fRh!Ldk
W|!TpFS28up9<~rNLkkoT_gN#XzpG_$f@$g;RECG-UoXjob+^KT{W1nn4vsdZ3!d~xx`!eN;Hl3vYLj?2JIO>{I#v*+r{=MP=O@Q
7u=7So-5il&EpMHI;rhcv^Lmgc||hT|IUNP{{SbACt+FO_fZZBcbG@Z33vNu%;y)rCz@Mx(UdiQwhycRV#@y(bddhr#$`9{5~r5n
Vi&Abo<Qt5w(AdZWzlOjre@dDQl3t)qQ`m3J`9i|cQ&VJDL(cO!X`1Zoq=z3YA!O374R+Ma|%nTc=T3)SxQCPL$79+pR+LJOf0X1
yMkDDPa?f=j~KnttxuCMt=kcBLJ*E7+r`Euy&(}|(|*p_G!qltZp<kc@mtmPaLiCm;O&~KC$1i<TAJ<cgaZvbP<=mMJ((wS#(|5q
%ll2B_6WGnPfq!Ce|4hxSEFa*gtU3j!B%d^GmK%>)W^>UmQBcU6t~z~T~ZY*w+nQ-(yAKh3h~+H5DDyiZ@lCV4>+S+%G#T8cTvW1
Hh2NJ(9rhOp75NK`gvaP#H!eSJ+{AdN597q$-f&g8{eOcf<}TeNZH*y!mmY+=NWjeX~I~R@ODxA2CkNnFm9ZUAal03ghkZ<nz%+*
m;zVg5fl)2f*QI+X2H~RgPh76GT%VwhS9p7BONtGW%(0MoSzKS5y#OiLowqplz%7V#)l5n8*Of9o(gmzEO@wrjc%5K;&mkA0kapj
E+}@lxe`#wx@wd(-PM?)UCV!(;U+N2=IUORlwZOtuFlsFvH%Jxj?qVxf;SZ_Kv3ezJ!Uir<OzJ<)wkMjB|2~OHH-&q)Vxm%!Qg3f
jSqTvew1;kb$h~ZsY@6ui9Zmdd#ywT^7c_70*`c{KE4C|g|&v^L&o969-p0$`dk?_NpOyuH{?)$i|$T(Qq3hEMZ&SmOS+EcJ3Ssk
LiOo_sLPU?o`Po~Xd}~{8gj=WzO~YqI@u${wap~#u#AKV0*W!J+&YnjP8?SS^oagWZ(mqHOv@c9u^~)vcs3}yRt!B_16kQaKe2Ql
;!5t^X5hr^P=L61Jb`Ep2u)n(8LpEZ_;94ISo8Gue?fX~7mvcDe#lC0A%hRa*+&!~bk+q@o@CF)Vy?Dk^$`_Ce(ynloYTe4#8_;Z
<ye7(5DVQ_x8b8cTto9@Qj$OqqXZR!NE<V2rMUBCvcUXy2hG@NjbzSWcTZXRvT(3Ne#Pk(M$@E%;+US93Ze-iwL`wQr0{j0-r7r<
h?7adJ+%+7?&tZI1dQrrenR&~IQQqJ*d7tXdye=jJU{fPs=LSsVmF+6E(4lLt1KtVOsn}7+;;?`2I>07sf*c=mMTaSS(peu3^l|F
0-EOgi!l^axACS3%u7?_@}R9fgXjFH3Fa1hFV$WZ#_azad^VTObM?eQQF7)G1vDEOa=Cn|5*q2Kz&0tpRaL6wf;Za)b3m@^<~q1R
5STeOc)et8TaTo2qPxFnuJ~)SB4RzO;b;Z}^mHDz^Gy#EiyvO61Nnze4lDd`b)hW}8lPwNOch}=;5NTpvabIsSxZp)H9glDsp-H^
pIX!?<;)p|62@}wW#Kqx*yzzdg%2i;J}MD|LkQ<=HBzA%&sBU%12r@Q#HkmDgp@*+aTE;aPL5s-l!8380l%w~B}x#fo$<Fbj+w%6
&}m04ZDI`N+GaK%_+Mdb2hLmfC`8kSd2@ig5pwCTgCHPdo$x0)C=NE?eS^`a0UCxJa3&&<YJtDderrHjtzf$93Xqry-eqHq=owX=
j;7d{R~3r$0Ol<vir#auBG3s=J)s4zHCrzOPwmr!Fos^F;RgCfCBP`-P~z)xxb3t#{~W&11vcZ)ut*JqgC_r3NpB+tXvNJpPRIsM
I_^9k7pI4>u=K31WM#PsY%TR3R>!Tl^it-p!n-IfgVcm8Yrzs>MAw+i@u3q2j<@;YZ)dybZ#@9bx`heZdf!U`LlLyp8kO@M*A~t9
Jkrr7ZV+^^AuUB@<=F&i2h5IHD2E9Oh%0CjY~TLZlZvSd1p<FQe)*H7RxX!N)!A-4hR!kHr^mlP`IRQ{V7N}k#*6g4d0mSvr~MV1
_$MTl){UFQ63_<yxQ65S#1x3k0#!Fom=xi%0_5U)Owp$LwgEBi{zE4X!KZ0fBows5;=ZmJ#m`I%PME<69+nVoOm44`4&Mo_R-T7d
<no$kiNVX-zIWm|azp3~dar6hZjSyt03e`NhM~BfEy3C}tQPh4UV(OBR^ZLW{HGK&{g;-&9h=XmWjZBVbD6JfqkuPvv1Q2kMe_mE
N>Za&SUkJ6yUdbGZ_n%Fe$iDZ6+f_V(ll`iRmp#cEom%hIaGRZ92X*=TV?D;76Y%CB=^RS6>>!&IB8{S8zX+j5ES|djc5_y=nR=u
A4#R(RVS<(2{dgY36qwR3?7+e)0#FsQ5rP?7LFgWX|5b@tG9wpq7?cM5ojW&s|(iEvZRU~nu4C3jZiF9XabtGj9GS0*-nRJ=jN?>
ZZJ9<qXscXhIC{vJZto(SbUy(75OIxKg2-qRqe!59!qzRH<P`*>*uLqKA3x#DNsl-^2<+w7O#P?1i9(+27GU>^V_AiNqO1WsKtKO
iGUYaoST8zC@Nq}nfkDn1Uk{XcEIfsPrgf>K$`ln-9R9_tay>lfGe2{DUw}3#JB7-r{Zoy*8vVP@7!yBzOvtp!?Pint{A>RJrBtu
;hpZ#jmoj`7`@s47HR}$K8HR&q-iY@$BId*f{a=t9#QAm)hZIl!VMqi3Ex56oK3_?3iMFfzzR^21vKYf!|%k9mhY0OYFdDB&|`f@
B_~!>ECstGa|d2D;r}U(B&(7h;Yl2`g7Khc<(W4zkrR_dFd;J}%R-$0V%Etb_I5!F3IOk~AgpCo?XD2o#u%;V2f}Y#J{AC=`Dgt(
xZDsH1Thf17S81y#>}qF{K6s?zo6Al-`wR%lV?{LWH9V(f-hTYQAQIIN&{)-otEsivr$VT{<7r?PM~+d%A(mDi=_m`$?6S*t3%g*
=a%p0{aiS+3b_~Q%F|Ho?DdGGDdrApBPUOGKlhW{Z1Xz+V5k-ixDiXQ<(6s36fNqn?A|3xN&~C%hjC|Y)DkM*us|)sgCgl7><0BU
oKIm>jFrOSF~GSi8(Wa8@vIP+ip3<BgAe#+Z;XO`hh$u>dL1(DVgOUC%;LAS#pn@>1HF4dFpEP!k_5D^B&<cd{JqR8*(wT+Cm<P|
Tf*&0rpD|ZA1rA@C>Z<wR!sJA&>8ajGr<2ll@WYrY`)5faG_RyMu>M#c{2k{%0P~PP?}3nmh56WT?Ec^>axi1v?K<e)yv`rP)P)k
>FAcufPT=I`tbRNBi%3~2M?i#L;QNQx!`}9Geo+%4jlTZM}0_Ekkdzpbjc@a!o^6w<etxx?4~}*)DOhc&@cUV;nrb@%VP_<dSGYj
&aX#~^+5Yr89wqgEqJODJCvBTr^3M^yfYM>KlSbthc;#*r9JrW%xf`c&q~chmb#O#tSQ(c{=SOWem-m~D`y0-R}ISV!dqnomUIA3
CzX)+gSvTmrz?0tFFO~$pY4<Q`SF|?S>D^&%okVJNeX)p<+W&{@U_2_;Y@$7)Rus~KR=PR7pT^P?MbcCE7nbVPnZkFmToYqRRQuT
UvN}typj4k-hzWvUKptRk^@AZcfeb7#QDR9fDK(yXM(ik`vfGpP_UOKiU~TZXxj6&nx>)U{VPS=)w>I_bvF%jD~%6k<1Hrw$~BX5
|FmBD`}TO8$5_*aY{%!~XXtG$#WhqoiV>H&*}<4j_?IQgEfCyu!d&B$rzH#V2su#Qp`7!^jP75AvQs(ddSFXASgqh_D(=wvYoNQ>
YmKY!eY^zciUS&T>lS-Hb_-9i4jIzYU!eyWige8U3C&th5Rsnv_~;2dw~juTy*9q!dz4HG`!W-%DR#Om>Q*M5lVv{r-G1U$<uTk<
&6T&P3a<yUL@mU)o3o$Kq-ql5=htG%M|FrgAlRE%{Ad3qV(hJcWi2^_gqVVmBe{xwN}Qn@qnA|94F9({;KK5orz{{sx&A~cBe6F9
-R+2=9WUE=aT-Oi<%ZGna%tvP8>njzF;M=!)b^Zz-q}hhP00~Ij@%MINp4HtqbMM<;-#R;Qv)2s5L4Pu1u<@b30{|d<3;TNQJ5{B
XklLccRH2glCW7jTlJAP|3nz+U7V39bFt}(g<57{R-Rt~nV%s#sg5v>EdjZq%-u-JU9ug>ZWd^=!J$o=0^gQ`QdG$hofw_m{u;74
RDKPRf5}77(;&^MTr_ljja!4*W@(o8VZVe6+k^JLW~Qbn3a!j}u*KBZNJWukH5m($)0&i~DLYdd1gTg<a<{~nD9a@u>+JuWHu4<A
MikksHL>XxoL4jisNIM0V-nIY(p@UcR_%<M4~9lP|IDWs#+oe9|1r5Rz!Fuwn_N%DWyUj<+0r!>G8l+D)%d!Ywn`xFz~~N~G9AL9
rvVVen7+D`9>TsKhpYoyfu{&?5m2o~2Y@@hj#W5e!+5>s`!cnOC6H<<`%<_vyHy8f7hnOp#|-6h00jP%r{ba4ZG~rvdb)kXV=54<
f+y8ViN0NGn0)~7<q$u+lmB5b+ESHVML0};OXW{!k{2*8IhDMQWw5udZW8_v;(WTXAL{YOOZFHc){wM(rIdEBc$kG`HUv{|_FcjR
nIKV<z_r+d_P)tJW?k;M5PheAgj$7{AI5u(uvN=fO}a1{zDdk0ELM^>A<$VO<Zc0!s$Ew{W>C~=wJIfj8Sl0?s)SjAp$a}Qz`^DK
zR{HONTrQBJV>3em16W8^~7%Do3ef#P!ky?g^#;J8sW)~V;PS5szwh(_Vs5>^Tgm(1;gnAqP1NFQi_CJ>m4YP`r{7{1>3qO1UDa-
M|EiziXY^3?wIc`lO()>%>$$vYMXF;^_H8D+eit*@cQ*|?~ee;Hid({Nj<g&TbyrQIpaPBy=TfI0k-2g4$eEHd=OgqYAoeWh#mhG
!~Ra`^ig@>^6y`Jv&ukuBNqvk(++Y%0@IW6yQk;8=U;wba|bd@`=NdRcCPd|EO>`EB5V8wDnlSBCxq+r{p||Aw@^MmL6_Jr+hb4i
yJH}np)lSaH@39N#S=~yA6x)uYnLU>_tNZ$KG`rS;K^YkWY!4D2Fxn&i3eLq)lFwfGu3nDI`DQ_7e2P_xi;{!UB2K%*83FKVoElP
XUQr{FWNe8Q7s=E7oJLmjb#y1e*LPabi@0*3VaxK4lVd26C|{O85=iv4^vxuBIVzAhg8HxbUr--$K%nKNKBf+u3v4Ic@Q@Y++LC=
^l&=Vbk?ht>}yV7{?R~xB=%fD-$R41p%Fg!)yI-T_IU@|gSHi(+S5BtU$U7Lg!$`crmQR%p4zD^S~fv}Tw*LwtOET{TS*E*3Az}9
6FX|R#HpqSNSi=Q-$D6pLa6wWK_2_5z;h0qRR>zDZHnSyR!F5>h-9^JFb0aNZ16S1{wXV<S-yg}{oxkgG3EU|zSm4!(IYj&TM_Gm
YGrAZ`q#nR<}hVtK<KVvPK^SLDK`MN(p}b0XnUzFy<_y1&$NB`b}8Uui){!t4~WUF4MD{njFa=Y=N=JwAyTCDOKp6OI4K8y>BUXj
BX6kWVlFPlEHtz#rUu#1ezh$>OI5=={e)BjxPH9VN2fK1Szbl5DWOKJNq*ixnPotUo%f}S_XrLm^ZVr8d-kpvuc;0A{qNGx|9Tfj
rUvF$Qs6WB3<u#a(r~47S;pq3;Q)o$S<fR8j+{(omaInAyItN>zb)vMjFsfo_!-|y{K+Z+p5eEj0@J8I+7&*<IbUt0Q+$OGTf(D@
3dLH7btk0zoK&&4MQ+5})CH}yRI)k-*8jXRKiM^2;(PBtcF8d{U6=W}*ah;rUSq1n)b4Bef~Qw5wq9&Dh}d@7004SiiTx=4d!ZG+
p;d%kzpWLfh61ON^pwK$AScQEODesAKp*W!I)U-ZHA?l;>p{TGJlONu$<Ki?9ldPxaNvzL$(+J%zWc((cI6tnSNqy2*h*FCdZ%;w
m<e&ddsqP5_o-c@7x@Sgy87rbPqyD6HThphDw{__IE-=`4E;0^?=uVyiPdxw)wv2W7ap!dU4I)Ikq9{OZ%#QykU)!qJUp0)R|p$_
(k}Pjso^R8dvC@a)oXluXs)$xxHE)E*>hgZd07L1rY<Eg76RV`1q5SW_uG!t(4~a*7s|hR-02o^uqBm;iKXkrX?0q=W^Ax)ZxjD?
J%zF!>0}+@P!Qd`SDh6)MB0+A6lAbI3T^*X>3s}nFHUHU{oD4%n)tx(1P;M13ABTibn(1ulLXXpGDfp8w{AN1Bp*yI>JE**<$M}u
6>rvhh5SuRnh`8jOVo$X6w#FcWF%b4&0OmZ+!HJ&I+X+K$jPz~-*in;%&ey{Mmuz}7tdnhK>+jZ$I6m>onajs3WBKl5sFn_N&qX6
B%t>n?w#1A87&*eG6j1RSi4@KM_>vmLE=G)1p&xv^2{8{G1)C=pFi56@<i<T;N7tzXuo`yTNlFn8;4JCv<?QRBCgZXEKn)A^?Y(U
kd7`Z`VKpePm)aruBhT~xM^FDJcUnKC;!(u9@vshb}G@aY@hZBRssHoRXK1VFycM!JL-pgxp(jB@%g>Ha0d6B)mT892kUxAdJ*V9
5yUBSY@s26HS6WTz&y^XrV-6}rCtvaZPFAbE*BzmG}rNER2xjTWO4ad!Pz<HWmr`uZREbL3dk>lY5)AX=D#CGRb@C7F&c6*=%jv<
%Tti6<EoAqy5&Lh<9aOY2^XCgWXHB^3h}SIlUH}QMOEX52H#-u_C?<~!L8s}8Av%(dp<K(5j88dN}Mq7A{GyZJ?sLjZ73#1okoPW
hZ`YRNYQ$YYlZ-lV&=Ux?q5=x5bj0kIuQm_`f$-yIBM3<)X6QhefN4G_UM(=m`CKJhDweKzoM#wkgJ?6rFmi<v*7iDZtqPQNLO+H
<v94{L~S}}TQ7t~)pvyl;$CdSs083rgA(j|AV~f`=ijIp$h$sbtrvGkqZE!wBDMRF?LI0gEErPk?~eWcGCBRqe%oBDWWP&+W0L**
z6SNjat_If07iLaxr4K?u>`iE_XJ;Jf~igs+k*z`w<9%L#<o*1Zi=vD-NkWr=p_;#>pA!<nU##<_q^OssFm7@Qjnc&5RwcDe5B|S
vAa86Y}o6@4^<4x;?ZY9?UqaNW>4VRRO2{vTqhJc44Y!+jxwxD`e_;d-k;s>U+h~&8X;F(tBpYsCkv{+O+=6uJ~wie?U>W+OV@7?
JpkPcY!)D7=9p#cNBcR)l|B(M?=geT%iS_r_1FsWV`Ps(*Z~(;aRX`Yb9noJzT>-=Z5-15SLrD%wcZr%yQ))O_RvF^M|?8Rs1M{&
X28O1)A)FMqRi(9qx>KWo4Ab!?JDFmlIXkX5JmR?sNrAGGSp@qsL8J;qmn32$zv=@0dO`+d<R<Fu*My$NsR9Rmc7I<I~;+v4cxze
K(W5Ba?u@YfE8j6eVPzKSK0j<<88R<o70ZQURGt-lU*#D!xK2qIXb(L0!(3jQ|eq7`QF8HzCRbNND>_|_I3JFGbYN~p)7~KGup5|
{mZKQYmrZ=20yQgq(uB)gafvr;{J|u(H}Az{mrg8K$@^f`2`jfpV|Sw+uYEZVoLKM@F-jYNUe`Dn%XYs2Cabd5X-on;eKhy!1mZ2
NdB6MKo9iKbrms)htUKdRSbxJBDr1&8+;4y0Zn#l@W{qS4#?q6vp}y&x;Ji;Hg(vF7nc6w908uWd|MP;9D}?zjs5l7r}k+>N45W=
9xsu-+5&Y*nOND<dskB;qDe%C6bLGA8Sof%eRy-Awc$kuh}niu#>tvwoVU`68yE;>9<`UWt+5lf=u_@O<Qq63IzaKtCe77!N!V5=
>+&{M+Sck|XIXmtitRZW1~fY7A*{#7*yhX7jxYK0y$*DQv$VJ|PfJo?OrSzjS7#H5GKa*qYRy_+u(K9jKoQ-jj2&H^dG--1I+$bW
M%6t_gpvNi#u`><ZT$4Z!#RW#wsQ3de)yEWnIX`-T&g!a!;hf$3!u%9J0T;sB)Js0iU2d0bi6-q^Qdi-T(UrK>bM651IW_0*PtjP
MQS2eiUS_Ynm7TLFSiK&@dd5A<C&*Vh|3|R8`U}1#hLh*@b(9h$T(GbUwiq{FW(4`{B=@f^GF8dFzB(e%n`CD!PB$&nc9+#yzi5F
=HeM{G2WhCt?``U0lMVS{^C$eMQ3*&*+W`Z_o%!7WhIV3E^ObWG~^}ph7^FMQRBNz^WDjADosMf*3^n_u=l!Msr-%iV%PQ*H%f9H
uWlFJseaVNSF6g>8j3PiD4(7LPH_^(vA>r{{BX#0f2AvAPJ!MCRQ4y1ZBH4ia1=wBQYZYsT;}Mis_fY3#1W?9!gK;{VCIY+yA{gT
&gs8rlx+dH{)T`{eg{sI3l-k~f=4{w^R_qyCwCi0ud$iL>FiRvGku=<BpjId!^m0v(m|0cWq$$4A^Q^a1jf`&0#5rJWg@4*)3OuQ
8F$pjj)Q8oQ`nS_EX`J?4@~h;PJ8hZY<N7=x#&>B&xa}d+l(X6jfo~C+cf-9n942}yM)k{%jl)*@rOyPj4j^-Ms=TJ+>d$jKR#T~
Gc2jN;&(eq>N{WQEew=2ZLh)_3MgLHT<7pwwMt&zawJUoxLsM@@-4Yr6W*49iJDTUy}|$@r~lWfEs}1i6P(*B%21H{N1@Z8&+dM%
!!u4G7q$)@rdpX>&eu|Xs1TLaY8{D=P1AD9O#5a7VW#nwL<VXs)Dx6ey2P9cvJKA*9>4B8Ja)+gUZ=Ka?n-vxnw-~caNwu7az+Q|
sxCnQfrGA0+VxNh;zO`*zXo!Q=!q)kpy0{FSOKkebMyE7%(o)xWuCjMLxOfJxmw0BPZrF`F72=y$kO(Xdb9DloC8HqW+zngQIn^K
lLRpwE|_%E#ocL!(Pmmmu%G64zVVP#%cCKYgvt4cGAT7GuB{)LfB^fX7Wz-Y95y;wtO)u_8AG(@nWaT<sL>p5FLEZ}Mu#`%2QD@<
Xv!}eP~|$5j56itUr6Qgp9&+^&-sQ6-55Nr%XYPHGIBdbrAh9T%6BYhmfE8Lt)OuAwcImJH4cdMqEN_ygRuO|szqasvU#85!@y{r
oDJuW2DGurcW=kZ6#C(63d&7CGwL17Do?!jjCrnC^9P33JUk+CFVG*7>j~e$J0z$+L#6FM#8kQP-vNK6qogKttI9Wp`?wZ~4f}(}
@8KX;ADh=8K2QDjm&Z{EYSj@mOJD|D{SnaQLw2A4B@-WB14nv`-&xFLPg+zf5Iwwf-J||-ZB+n>2b4?avRWABs<_vF4qmQQO{<I{
rFt5^&V}&yE?9RCWS4Mv3$1D9lB<xr?{su?0!KvbMm0C+5_@>rx;SA3UOI>Awn1m_wFSY?S)ryKWhp4OD2V7_{M;8yPY}{44B>;$
+|4@qS0RMj@$7M}@=z6c3ud2+F8+Guyf}VJa@}{hOgKL_QE1fg|6<HM*DPL_{piX&Qfrw_J^sBt9upEI=E7Y=<exJc|1@(R@1Vyf
B1ACbU-)1Q_lz~<Kox(BfOOKY(&8#$Sx`%yTPWgxCfifL_>)PiS%sB8{gc*t5P+aOip(}JtJIuF$Nq@;k{Dr5+6*zctiol>1KyVg
v;IZXzHW2JnJsE`jzP{sp{NV_Rh?NWyBw<02$KL!5V*Y1m6u0=$^aHw&g$V{l_|UXeoEm2tFuJ%dIfG2uR5yc1AHPxamlk709WIB
?ZtY<V1bM%pCOas@iBKay7Ds_0bBddP^w&H_7@qB_@dW0S4X4`ATL-3+;b~C&=py56n?uPt*x5a2M+*pq%%x;6%tGnmcimOJwFMm
dfau0lHo^n(jEt%yQ=D`9RVk`mdbbmJ^i<Rv~E)L{ucBi2}vHnLhr?FP`XFH3feLC29t8^1VKB8*W5Ia=dk82o#)yKb{RaXHDqTo
$llDB1Tkgju1Zc_KlRqAlQ&m?DDMB3YmSbYF3`@i+`tz6B4OAZt)}O41^``T{Akb}vnT{D&F^S+I-Pa$OBbWc;u=k$6`+DF!^`I3
g~pOqE}JwFOSIzyZVP{Fqrzt^;JYpy!t+Af$YOad98NL(jJK5neR}xTJ0$OiFc`*X@qd2b%Yq-fRe;LcX%99wM!E+t(sHHRzV+QL
2T_=p1I_@CJs3SY3y0NrkjJC9^nDkZzd>CyU=H}xKnEjAe7cua0dRU4b!albYIIe=S6Bi!fxHJg`YU{!xc|TX&46JEhFGU<EbDj4
{BB;h3%aKHr`o2n7>Ii)Y|FQbp+V`WUNJLw@TJ0nsk`Tn&Uq$Aom@H3dHrkz2pgR$wOl!Y#^!qdyY@a>VNgjlu3bY_iU{_t+-A~a
Pfl2hTgvb|KZf6QO=stPPaE@FgaqLweF^)EO>y?P%-Q@%nrp{I=j)?Q29)tJbn(WG6W?;+U}FZQJs-q(*Uyre>nln73|=L7tVREk
Qj$k5bY(Y_Rb1>!WSbv>4z^91V(q$I=Q;Cu4Fy~4dfqMQRQbOBAxNJbR!M`lEe!tyyE^@^oX3srvRz%SLd@HtHIpa+T2=JoC^V)V
EHVv=OY!{VGCE4K;8oR&XE#Q(!_l;~!0wcxRAFFP(E7@~-<BSLYIWF!8^U_eZLLjATo}bvSnsD~y4TjNVD+AwXuHQ#iy-Jn!LE5J
F_JU^sUaM!M2@?uDH63Qe)l*b)0~LZr7IE?p4G0;`Os``2Co3$L!9uXBgZ9yw3_EB$Cg;-3fz3Bc3-WY<&WqUO2TyZdd4g&t-K<s
dlRIk(ps_}y9(0;z51{Yg9nSSPJ}5rl{;Mk#GoG)cN6`M3M-(`bI^V^%dhU0P`3#6$7h=(Foeobrv}@vi2ea4467w%ev#z^$%<_R
)zT-_UJl6h@Tq^Xmb)*Iv;~@kfTF>PF&dt&`>__yD(M}Zu$i+*x*L~ou$0uI7X`JTcE8PiC1yJlc%}30=>X#hJo6$>=o*1)n?{VE
N*uB31I9s5LOA_z*tWoqW8ZDdu>kmEU+&K3<h2Ou46fNMm-P<)XRFI?Ms$xETJvj&beY=;w)+@iAPgXmbdg%n8;(%D#F_P_Nzu7C
vO%O3(SHHHx?o}O0!2V|`RnZS{&Ww;PoMOKI^C!+vH;Z@h-m~Ec+Ssvx(E&w?CrhDX9vcnT&~WJWK_C%RkNDKgruv5MR8G8Jg2kq
vr75^<rUiy0n%_z6Q33$%NskM`|lr$)Ur}UHT=HAfa0wN*(a`N6G*0KMJS&xVtzHar<&N0Sm1@l5T?GBM>HG|zFfm+_h$f9pP-sF
fZ~Q#-Yy<Q!|m^mDNJCZpC3D-ctf;;ru>2O;j-^tgW!-Q&CgxY>e9ZV(#h~C735b`xb~Ec6Gi)Ac;5BkBUW)%09Jucr`Racq5ldd
6<_m5pIXYv`s7`Rv1qm4&nMbn%uZ$?3MhDk;RruZ!3VHe7t33gX7A(RS2h4Ta1R^EBr1@J+s+Iom(DqT@qx7x9ys*u5$p)3zFVom
J`te0wCYy4=59r0A^Ufgr+X90)~L`q`MBCzla}S^ui8;$<pV+M{xlKAar&vc@TjIE9<+>NEg=>_L&%$!f4SG`8lWS<g{5TRKa4;p
!<wg1x?MR>)5#^DE&jp<t*^&W8rGT>hjsCEU~~pIkX^!KVc@!<(~w+fLWnp#q5DZjIB&JzHZ>Pn?CSmT7;mVU`4knpJZy0@K~T}`
$Il88#`(Px&@AfFxxE1&CN=LM_{Z)$2NMtOP@bM^#9oZ3%l3nw(64(5dtcMA!!sGt!gu5^BiV?lQDj<LRR)BeReQ+E7=D;?R^S|*
)K-a2R>rm<tJt}|l+%9j0V}|!h`E+OKoYK%H0L2HfE#KOAiiW^1Mqy&h-``~gLWyi2nxtOo;rxB{9c<Cv8gZjiklaaiSfV3E3OBA
=lU-K?CHSFzNJF}=J;l;%N~BDH03_sZ+gow^|oBrfCLhKV|ApUVUin}<5<Er;HgjI9~(TSxybJ_)KUedG-tVoX2UG~)Bhm?a3}3c
_*iJ*TUUMvEz}Ma?2PncnF(F!k@}IXj|vWnODmxoO948S_AnvhNBq4>Q^{WG6Km0h4+z!&V;*&i>NyMD>Mj0@7zqi8vhZD9oMu$!
584mL%|w$y9U>hZ@slohc|u(GR5wK3p9a4BUSUvPNnVaF$Zlze-$@bwKuPmr{#fK>5yem+cL%cwfli>Io%r0rDpHmU)$#0^j+5h}
7O<ud-B$2;8^>GyUWj@rOCPAg6g~1az#%`^z6aUuKbC%?$U?L94mPiS2p`qf1uytWe^l=aav|0=VCEV^jRVt0tY8RhEj)Yp9?{ZJ
(NK9Ssw4{WFV&GOq7x?7HUiA1$a`WR$VwXCrP)YzKX`uce$8li*}}z4<_$YTS3g9mEF<uW7I^Ck4O&`5pRW{6Q3^689ic<irXvuw
6NT|J!#mF~PKZhMe7Zlk7+H+0iX-6^^qpgMt(d~`h(K>Ru{24Og424+QELS>>N-f8G;9N5Zndf-xXX=GR|u2HjsDg`ZAasnXTs!s
hd5(oW76xSw^3`>of;4m(MF47+$wg<RevbfhdcFN`7Tym8W$6G_L=j}2D(p(k7eaqz$j>6|6bYgha?+iwFLM9PNt1or-R-Us4(qS
Auam{$D10H(5fmIdH>1*HgJ^y$J50`96EqVy1ox!H30ix-4Lhnb6fw8>Z)jJJbJHE&O#uf0ba~0=n7kI%UN?hZ`{}5HJGt@w{mw%
NdS)dkdYjX-b1wns*74jvCt+yHexJMRmKSEgA<$@fj^8KXC7l{RmynbhuMH2W=WkH)~d5o!pUnxlt-_^`J>!CX>@9CLQS8Y=M<&#
S9}HxZZ#e$SK!IGsgxVX4mP@%!~awP3;U|4e*M`Xp}dIY>{<`-7ASP0mp`jMTavV$DQIG8>Q0h8M@mr?s(dhK)c)R-?`<B3`>##L
M5FvJ_%8VmN`Rm;@|dh0p2VyKy!vCkMNXOjEHrR+$zm`X$ap6RZf24h<tp;91CwXgfwdjh!gU<75)dPIs2uWh2b0z`=@&nB-FW2P
RV5~Z2FS6Af^0BP?smqV&@Aor1%_|vws0of1TgM(H;nS)(W(&in;3d3BKTn;(r;Bn>I_LtPtG_y{{%FK@>R-6nU*hUR*>%WqXEWn
e8VF3Mtiv-@ob9_fQs<nV(o3isk8X|)@JogaG_{)#!G*!hMCe4(%ylTd{3~!P@8+HjIrzyb8BP5&|-+^FCdZ-k)exDYTW9u-ixQQ
Pe-Ael)PKL`N*?=0xojE!@c%^c$9eOoT7B)Jwq$v;_8woDZqDCf2{>c2FxcMzEyu{&5r!eyDYE`CV3yp+q)wXlfw2`oeoH{$hF2{
Sjkm0dj~XB_dRw4d{3nH`oEsmaj3Jrc_3R~o(W2vpI-^?hCILi6POJ=9-FkrV+`)=Idm#IZy25&ksZB0XcTuu3C);kv_&Xo?-{~o
Qu1J_Y~wK}`kmMp^FG`5p3RU7TCc@I%3f~zUD>)8Ys93u=G(CkEt;^=Do58)axH?rgZGHUw?a#1sGf^lp9MVJ>gLSte|7F8Czm@R
v7r(0QP4Tf2SS|O4Pob0y)sfffX`HK!hnM~-nxJ@pw2qj?n2x3a(XJwPR_owiUUN;BDQ$>HaISm0x%e(oM7wUSV3LWkg9s^_W~j8
U{f8bt%xE<#Bg&Q5*<k@-|DZBEJ>Fn`6g5bG%W=--U3lyKXJLPF&G?~mn$LH1;idMb8?FbF$({&UGz%Fl^oI6N(NXnLl_TB2DahZ
RrrdMt>~j%azu$gqNKLQ*g^i1NWIPO!Qf+`xe7oCtiyY@+l?G8xDRmKNP)zZ358s$eG<652Y~D7e;z48d?A`8OoQ^(oC7H^_jD#w
Tl08e@56nP6<*l|^|A*j(d8Fv8(gQ-U<uj8E(xINn4frP{LS5}7DZYAGuK)R+GhR6tpvqaG^W{dO)V+a0I`<*D{66}Z1?gDH9q1I
%8WoQvC|aQ8R_VB;kZAN#1BVUGb`*R(gkBt99T~~^IEQGj|iJ`uBEB09e0cYwh)bwvPJ@Y6WMZ3V{aJafmQ*fvWFvX@V%Z9Yz_Dr
S$&!tOjDSb^~yrl8pwZ!2IS?zxTwPHxa3`#viSMgz#6&L7XWf)<85I(O#yZcZaBJ#mtM*dQNkhT*AL$JMj5LCUKOEzhCxUjsD6Bs
vhC#Psg-N>loFojMKhjWXgdrZlB<A%{^U`5bw(8*6VlaM`&-co?dG)@v@V;!*t^-+_t1Y`d6!3yEtpxJmdX&j%h-huzMaZp;MZ8C
)&aEU#MR+cf(lwO(4;%r1}JvH7X_?HzM>8uJHtTUGAy+1pRyo$0vg5(c53253CB8R?^|ta17lbFd?sGWTiJb^G4I0u3iYI$R9NSz
4-4}nQB;y9&k!mFCm$wlk4|A-GTuX3wGR3}E<}=z-uTKSUr7(^bQBPq`w4G?2<^oYc_r9`mk08iZhFW4zOm>U`#AGexT+d)17@Rq
m3Vz?NW_Q*!UwYj56PD;`^!{x`3^b~%levR+_a9~<V7MzYDS4QgVM|m92HcG<Op8-I|}W#t2_m-p=t0|>~IJb!6dkIH<vEP^T9w!
!8lL7;Ew?B_ZHj~5{-CN&ri9FC81t32_IK&I{TD6ytiPmBDA<YD_j_54?=~!_#$23eCfD?o{hSpncxz;47QkvAo&x%i_JqWmH~(?
uyX+9FxJDta9SQqi`VIg;!UXp?p~p$viy*VS5ShRe!tCw9fRUpFH`K?(weZAhsP+bD>?hWC}dX03K2S9B!t{5M%Ij%%*l&yt94D;
u~uGs5^<w-iRWUQz4RlhT+nhg&M~>C2W}va?v`KDd3H)yI&QIp^6^@Y5o(wTS@hX~NsI{$$2~f1i+uP{WPpIy<gl`UV4a*R^H7(6
0(<0T$~Sr(w<R6cD*^@4tjN!pAWPl)TqN1J*EfP?DwVshnX5cGw+@G4f}%_JawB3TKwz174tA5ohdxW)%G3GF-Z-Ip#eLnrKo}m_
rBdWExmi9(K1gM4VuUy6Ws+*N;j28<_^`X9bYzsk`h(gT1KZz)b=)0zx6m}@mbwDOkA#g>gBbA++(+6dpir-J+dW9gLhB!-pbPLT
ePQUYdj$ZqCD-AJJ(AV!iSSeJk`bYA#jom{<rNi78jYxX5!4-RJ8g+Hxleg4v71iK!DyA%u_5|C@Yx)u->pZev|?cb3~9>^+!>3N
@aDd5sf+15*7G!T#jpxjnJ*?oB8b1@NhGS1TyOK6Pk|WkhGf~;an(L6Svukwc&%eym2t&1k`?ZC=$mM>FR>1p;S>2_P6<%<8-CP-
)#OYW{eDFA-oAPo2{Ef_F|=ySJ1<q93iaD7mKFGx83`_baS*cCsXRR&)!=6;QKW$?kI7_#N%%oH4Gx_WYk0S*kHxHTrfo0yC0567
3d(xeIp2nurwET$Vz?90INUiGckx(cdk&I(uYZA?WZ^J0>a^sg^(N}L5n3FmvO|V}hgrtt?`k|>vzbro6yS9vZI^-nlPN}NHRPiv
1&XRJrZ3}_skdj{2zZREA31?N&Mcz-z<xt|PA#;J)5C;Jj|xN@gg6vS0HZ)SU>bzdV6+h@B$Ui!+3KcMYO49>jtmnyhMjP5YiR-X
OR%bZr)#DA(#1_>(`1AUjWy8%>bL6P?jjUqhl<NKl=szW7MDsphF9coRY7S*Z3K+8438>L)O0d4H-R2QNP!InGcBJamtPb&SZ+y~
v%Erk?Mell&mk$iH{c9qE&aRxOD2I6XV}7<{(_u_df(_R>~+L1FzV6Y!aA&t<Gq@L(VHf&I2E4g$CpLUIjQ)Ttm?%?ZaVaNDLRsE
&pqPiig3%)fZs~OuA`t4G=hIH3G7*bL->s1eD%9QI?T6jAW)YnfHcOTo;hop+1`?0V+UJ2U!gbFVOd~`6d^ofH%WFL>?+nQM$}9S
;-Rf9vVgqa%m>8bLfW_x(vdJbFS(9NYp1pIK|DAgetq?s`(Nyy9}{SXarzT)i&s7;`5Tilg@KXin7m<tYsJ!EHYb_cxx-{WH~)f)
&bn6D6?`5RA=+AD$B*#}??Z>Jl79GrCj*eK2p=CsaT>uTF91+$+<v;$Hll9;m#CdXVXk`sHM*l}Z|mJNf_UxBbl;Egt|uHc5S%J|
xGd;&5wGz||0T3OT0jo|qHaYGHY6VtJimpK#o*E~IE`v;WB>nZXgwz<=Eu;%NWD(T1Px*QtB`V|j{b9Igm93!Cw;%Q8et?wpP7+~
aRF(>^EmQCIVl0FkazRs{E5j=3{OpmtO2GF%^&`)77^a>UbK-aC`doQ#aI1u>U{vH+-N-l+i=)l@v_u|0S!UOp9#Tt^o*pz&G@BY
IS2xXg!e1jH~gcF>;HRio%DpeD;h0*-6_ksYJ<ge6!y})WY!oBFU)ybGuM|*w3T6THl+f!v)C}`Sgu**M-rvmpW!2~1(D;ageeti
!bsCce7=xFSYG$uF270lAVSu>sJgnLZQaBHMIbz>9M=J+gLi3s8r77RxQH9e>_$;lDnDJMou$rK!2hc6ETfg1iI;a+E3r&=C?>tA
>PJ|2z`N>YX>mED^q5?-<$OLE%L!g)n@lQ8kwmuX?ZKhrTF5aGt>~+feDDAVse%Sa?QJE9wsV8t2-66kUAcVwr|Rp^Nf#&VS)D^}
jE)rbg;somH4XTPWxfE1uQnIfj#p@A2C})8`LWi>MkgghcF_?tx>$ky75qlSd%L4VT59dci&oVqJ`v)c$v%kli_0<L@x46h7|@Rz
Y*vVO3vOyl!RXXPw2Il{IW(JuxK2@HxbAyB=&WSe^C6GFIHg%9(sBOa>~x~X$;20VA`LO*xX1&}K;$pG?ouF#DPSN2Q-oa_55LQq
?z5jCF(!5EQiCYG?0Uo3L%ibpIt?Qf5<zjjfE9>&E#L+4W>P{Ycw}G0?`vv5fY#qp-<Z-N%<iePZ?=5pdudRT_<Kzs?*c*h=rd*g
NfZK;J`({=i5fgBAc^=}-VidngOqD&HGUHvOdzWBDs}K1rVkQR`h(7&a}s(%wjL=JX}ZnB35_VK*)wh!0CT9fvuOpqr=Fi<@B`6A
M>yfMOa906lfQ=3sl?c)ly8kfH>8aE*s>f-w4oXPn@W^idDQ_=f;j+xbC%@2egC_qvoLSYV*t^ML_$%Y^xbA}M1~4cSRhvlXkun(
Rf2AUJ;;@DJQC+da>Ae3`~u%a5GY}IY>PP1JiaZLR$lz%MU>8ohN+{=x%ZINrf5Tj_7f97Pr+-7q5PH*25TB)xNd&)bSU#qp!@%t
oj;Z2*tJ$JXr&?^IHR-`G$({l>CG#Q!BcwV7nJjoC$7Kn&>V{r{aLt9GSuC{UoOg%DCZQ<_waWfSP1r=V1#dSN;*Qm0^O{orOc(*
mQ2I|!`}j1O0v=|?$ltKfJx;%7#Ux=USd;J8&_?;Qb>6&_)IIhf(9Ex@1GlDo4SD&^(NAnsSZX{=#@i|c)p!dql0AUk@5=7G=izy
SEZ*_cNSNd)b$*<{+slg`)a1jjw_#YA`4?k(Sm_FIb3Hdxfc1~C%?(CF=qU`r;0ln)#eDn)MNqKElCd%K`?8wa@2M`yfClE4>9{U
FqLS=XEN>OT-=jrNW@YzDX##xPICTuJ}w`M8@obB3hS6RrKm`ih>J3IaqKYgjng+zu<vRkLy8Drf`Ad+p3&O^{9m4Pnq1BC3hxa=
m#YeKzB2(r|AE+$fOj{1<?JU!MSyzn4GxVs7!ys2x#mAdnP-A)95~~@5a)(vMO#{!v!lH~UWdE~2$nEZJN`gv=Zpw>ts>E1DloI}
mqp?_r0y742efI-q8xTP_O9eGj;og>Si6uJt<|281eJAcV=o)82>pNkIyAk4i)AVlPB#Vhirshp0nc_T^PM5-3r(tbr|J~th?F;b
YmFILZGO3VW0>eM3E<h9kEQf-X4aE2i^B1z*O;jcTtOf0^~`?uWg2~punW{=+lWZ&I!l~TbF8(;SOY{z$RA8R94l1{cK<xvUika2
Hd=r)sgC$PPECIpnk*b(6;+5&Z#1U<ai&ZDF6|}LUf1d#-AK`Xj~*J9(tUL_xe96b02bVAnxixw)SGu?rpXcBfrTL-d%YTOB(@yD
i<HLyJ5HkU0FYD0tD8fiSp-<tqG^*=>VEvipwDd4K$e5mue&?r^!^(t%^0FMZF{XmhOG)X{_<b1ORQX(4te~<76n&pj*tao1S^vB
qu$y|WGP{NT5o{<>*gG;1doqsqv+{R!HXG_2zzpUV^^d@BF5%eL%^v%qaM*6J+CvrYA)jMvSC%znYwTgsNf!WY{Ed(mFpx}uQ_yW
kg>i>{{%f(zE+$gci5l{NQOnEPMYbxz8pnH7bfZI5h#tn7!6m@$22YnXoX+UF)czJ@-6!itj^@(@>qun%Ye^dFM7?eZ5r9YXAR6(
8b?oo%J=iv_DUpF2c63mcA43EtGM02<g32a+3l&E6A$FcdHxj%C0Ma9eBcx|-JmpS<5p7a{_aVUW4AIJeMTzFluqQhNimLA#enF{
zAAG+DW2V;PF`<^XVDib^0YV=DhKm0RER!)ou$}V7b?P0t*ml)yUXT!nsk={)B3}=t~XDaNQ;j_`7L1X{x1HIimq7t^nl8*Cm7px
qQO=&Z6%=JILZ81vE;2xyoR$BK1n^(8&G%w{(MsH{raK!mN~Gc859on*eN>Z|2@k_s~X+k)?B7;gr$ZboGc7tAXIG-a9T|S=x*iw
n#4(m^Ekp5?o3xQ5wCrmA#%#b)5KPi$G8SY?}w48;yQ=h{roD;__fcgra}tZ`2V6Um{&-|ur#NgMtn3lZW8x550w@5HKYrvZL0&w
wKq*;-Q)ItZ)EOfD&F&}G_;^78FT@8YOfMiH-B}@$?E%LP5?i#UtZ8KV}6v5koO&{-+QLYm4&T4`aaO7UaRLCJ)nAF3Qj9KIntK%
QBbYrjN1LQbvyK?Xb^O97m2*vr(DuP$IOCMI^vi+UO@OKxeVW>Tov;?<DZ^{fTsDdUdELjBMjsCk{>}K!?slc_@z>Hb%R@oT(-ol
7!CT+CS@{bV-ZBUA%bo)YEa;%z<5o9g-w<F!ayppW%*hTM`B%qD<0_PssF5>?2791S)R0``<^i@atE2rli>Q=D=P<bT?ue+PeUko
62I+;bsmp$-8END@Q_Wfl`5EeosG6g@VBH)ime&-=!rNM99J^*a?AmPX^9U)8Zrw08`-F^<y&>EnF@vZxyWhP6Xyw^vq7rhS$QQd
&r^T*6WG*3xkw-pT9GRvCeoxABC#;sM8Wq3InRKF-N%N=?p0VUz8?$Lj|3b*KzA$M;6#b_*&6<z>5hTwVuWFbCSR_LQOAWA{hrjG
3H%XjJ8TlO5stTB<@kClUoofO`Msxap^t<t{%kHYH(-i#X&_ah{OLl5m?^pK?^%M_fP1rCTrd|((g)$$ay8m@zNo15?$(_46Det|
l()YAin{U9>w<d#o<LdnpidS}lTqCM*`#+j(QVK_hCL~^&uyA%Jl)7V3X9i;v^a2nyC!OO4~V(>fVGh)j9IfKl0og5m2%KH-vn4+
=8M6o=o%+<C)_ho;!+i9efc#vNs7?RB(Sf39+I`C?!?JNVCzwqn-P;`XwMu8=mcD|=ZMh#-$3cInK6@*uJ3uUQ4&6d!E3X%M$wAU
`C#>{)!Od9-}EDrc8GGJD$IYBW$oySbV{bHtTkd;r~%Nbb(RVzLgotoS-nimVHrc?0xb1cT4UHn9W;mE=m&!e(R*>xl_N8}Aan^p
xCon<JQ8jG&;tzNLlnfnsul2Z(r{IQpYg*1+@a*C7wu;N0!T&Jq_thyf|>attX~~W3%Xj;{b!N2>jZEA-XP-aSr1}wPO!e9R$Kh~
6Rj1dYQfU(6gVDu5qGXX*B(x5c8cQPLX))((YovvC>(^yl2W>7F*;+Z`r^@|J_n#aN+CLzfJK?}F_ppYH!>X&8cL{5X+xI7mD)tu
$55KGQw@o7c$KS_>5`_5^T-^;e7J!0YIb>lxJ=0Ky@ymMKU6z8?%IPjA}Mp2+N;Ai|NNzuk;kLiC1JC{bvI>Mpp!D3=2YT`gi{@S
t4rNoAmsa4qGs{<9M7diHu(M0-|z2yUk7!_y(5Pg5~L;#q-BqssL={UGyx&^&^XIp6tuiwLWK?!ME#9j&J8_``<#F*doH9OTb>|Y
5)7F97lOpj4gF7Fh~YiIymRiMXO&cs%0ot7e43;#Ce8VA3`GoRXb2WUBwuCtaYTIB(OWY0gMv6yCgeW883<Mp&n8VQx@}xv*DS+m
+~*2a<}86bL3st=uJz`vkYhrcSw5)C!@>`2Nhr3tbgQq9-UWE3!#Y#kwM!q?#v*Ay18v&iLGp826r}&nd9(TQBlTh{zcS9AAIY94
+yU{401Wm)QxWAV<ZcaR4J@catQ|y0{Vk|OyJaadM@Nkm#8fJI=8TVcEUHoz-A|?)Afr<Q&nAG(7{lgKwCMFND`%{^Z(AK5D^8uk
9|$JX=5t^j<~pa)R9XfBT=b;FB;>9~_SAuGrS;QvJU|={DdTX);EaE9d`<y$n=P|Y#M5_LdjGPw(@KpazFxU7SlFl!Buz^~c1<}9
ki<R|`(t>LU{v%ERD>;}XZC&T0k4UQ`Qz%bX1w~7P91x<fhO85=Ln$__4BV|3c$U#?XxZ3R1qVjq$x>xWec;jonvf&KU&O@xa{HN
Oy}zdAyU|K#Kjm;?kfB1nV#lg<%yu=*6Yp9QW^CyYCpBT=aOTAK#y|vxxoj$${nLxjhl}th!hKPOacS{hrO&&-;tBizT&i%86hEK
3H`3FnbVE1!F6es>dLZ3f3dRPn9Xc3^BX|S_tL@bo+v#L8-Ib|TvolkPKzMW{e95Wgp$)_LsgVvg#kXgwOR2Ia5d@lg731>7I__m
s0Gx5oH1J#d>k~cO)$|SR=n!YM<pCOwOKKGH9d0VIhw~(=-V+N^#MgwWAI3g$2>@~H@X2ih9Zu%pu(>_@jl;@sFvh^-JHH(VyOwk
cghqk2>_OKOk?F$lApaI+m79E-(`URc+o+@=p^uA9U_gpResOv<6{Hsk~BGZ1h;raI#>GP#-e@D>09Zq>cn|NjAV?5BZEIwMzssd
Fb5puNyHz%4E#!wc0c^W5*@{BU|Zsli0lO~hGL%qaSf8j!-v3!4a(=JktS!zW^aeuP{L27@aetuc}F7GyhJ8<Lj_}R-6heovEnKL
q^DMjaI0ftDenZlzvoQo!KS`5hR_J+XU&D@u=8w0o|M45aRn|<q&V$f3L5i7_(EYAn4ZaM_z5gqZPJG5@g)vuV%NR1WAXIq*7?2W
2R7L#FXt8zf$REtIXbKwl*@`XO<{<Uk53i&18JWDAk;ip8e?jlmubBtX=wy7d-3J%vL;y_M!`EQ@~_+6MM{BxPm{`^3OKuD^zndH
zl3rb84O46xy_n7N!Qc?GEVejOxy^DgcAqOVoGM#tO8oXt>Ab&{E09Kf>?Kd@VG?eM1$#!H?hvDtec!(Vp@`A{F5GY3&<ij;Rt?w
_>jQjLqFvT7A)M=VIPT6m5LjNYj)HNCZ!Ei#7h8SE^r{NObob`QOF3~Cw@*Pn6*S7?<$g8jg=>-D)4-nCp)%V$=qlZQU*UK5z<tc
GgpQ>_r^B(8y7}gC)MH0-`D921o_W%b<>gZnlY@deCJV(bIC%{;mZjAGhuAdXg<w5u~%Nh9-osUq-lE^+Co<R`MDEf)%)>CZR|6C
3_p)=E9LxB^d9C6T!nR4&cq5pFtdb<#3@Ra?|7=>I>DO7%siHDp6`%HwkRI^%v!-)7M7R2vp0FY@}7iK1`#t@#ntPwkK-%xl$HR+
)_L6vS1K_|Rs<$*+<<G%wqeSHxU__EW2N>TO<4$`2j0|*(NpL#a8m%F-A`ezh+?o;)jB*xfJrLieiZ5lReMg?mFr}opq%OtAAIYp
Y}NwOy6k3bC?{<ni#jYd5?sC;rN7Y=yk$eQ3^EIa3zf6_`VoxQcVR_c$5Q(G@g~FktZ;R~8fqx?6}!0+XTq+RM}BJ!yKcEltu+Ue
Zm_Z@^v)&OjWL*Jt=Po_iQH#h>duN*M+s@05|NuM((=NcRBICX&b#ISGIcXUCc9Q}y%>T>*i5^KPmI?HwRH;cF>tKzo}CLmZUiNS
MyZ67_)t;dG#Jy?EQX>qtQiDE4sNYm>+sgKG=XX7YP(iRnt4y=a4UQ=YpP#1CW+k#-01v#ayuD7oZr$5Rh>_aVDjkbSMSw^`Y>g-
&dvEPxf^5cq<^lktA2H3*=20^3*5<-I^zmI#dQCM;OMVzeckDHeN<(1JoDQ=?~dHfiPVHb5jMUFESgqQ7GNTcByJ$zEkY_4KL?GY
AccAYj0Qp0Esg%<R-CFuE~bIVFm%NoCTz$aAq7}bt|t750h`1VZL4|O)Mp*NINYkO8)iVOsf<D92i{zP`IrqIbM?luXRQxV+(Yiu
Q+}Ptdj%wqQFJh<C%jQ>UYa0kX8fl?pE>ANwMRJAUH2_}rVtTE^DjJ9s~I{=H@A-hk-~(Oi0~|B<}%=`%Q?g(q02O>l%Y*zGE`N=
bcOQ*dRT|BH#BMjugTZ>yGeY;7}Ez;P9aYL)!?+y)h+oVSPo_!Ic|E3GAi?;88%W#AzcNRKa^MU36zMZPsgaD>oP3ddouT<Yx02L
5EYbdRXD0#2=!*5GLG_~#0n~G<4r1q>lrr>XQjc21Z0l9<4J4;{=3mt!Jp_>(Dbzhy|5SW?VdgffWeR>++m`)RD`=1bUK*$1eKSC
QXQu6lo(Q{oLbjVempVOu;2fgNh<itE-7Aav6sfavcwz>GPM;8WG0T3p{Fq7_6w?}K*4s!Zub+J!?lTZchfxqLLqy{jXf)lK3{Xq
D$tphR)N@`0N0(DF)1{TGi2ky3}LOi@uk<~XOe3TwhHueIjU2EfXQPvKE)gq2tAPN|CcL+;BQfdL7uczrccPW%e%$fS-p~i){g=?
qFWL!v9W8H#Kyvk8(-8*zA%#+ze0;$_uHDSmP*{KKz`q^K-Tc!4x#O>eGycZw(v?jBSxdw9Sh?6LPRA_q#h*I@Ixw7g8;|5N_%U8
S!{SnM??%TWmrY~!71=gEVeoDmW{N~7pE8w;%t#}))zk?8K{jze0tNeVYeid|J||iQ;qq?H&Dvnpbd)m8gJiOc&cGHU_N@HQCi8d
WOkbqH$*r)DJ7#fnlbj(Axo|~V`RzoJ&#tZXBGnnV^wQY?4eN>8_rAV6LO)SHDsmOH5A)~4huhE^fN3lxU0e)aRK4Ij0Z&ba8fLE
0cnKfo;wKFQICXKC;U<r{Lyg@k2{yT(EU80dF>;2wNNH8S;q>Rt1__(pX@1?ri=wM4|Uua6*Vf$&okemdCE9}bL}`EXrP~M0x0B?
XXZ|Fv1CCwqkg3S`0j+p^;3yLMf4P${eq0ry*{veB&Vjdz|w=SidSotOT57fTx&a)1=&%b5@+!<U0O|-=v0Vl{d>NO<%i<--_cWC
#Ia?(P9xVuc~~2*QS%S@%g@^!7WOywP2!XQ-Tq_mEK(0Sw2$#Dqvyxglm;G3*TeoG({39g`LOe&!az12sP#D|l*^vqh0Aztl2|8$
MDs11>Rz8P1S8(X-ob!>Q7ONj8Yp&<@+a}9$IiS=yKJwBd|y?etXO0jv?!9C+2#cF!?xuBh~}>gw7U5Uj`!0D_0JJ`7{hkHr2l`?
E7M>WwD7CUro81Q<CNH}^0vC5PLR))c=^=YDsg&varJHti-2Qv4&qJ95Y?6Fyz9GsfIsN4*tFxJ5J7Ux%*}qtDV6_HnXMK+V9Z9T
Cb&4|rBvVm2mja0Tf_OpszNMU=0wdkf;S&x9xh5FDE<^w&cbLDv1*6GC6s-bPSztoYkTC&9Qd~hqziQa%en1Pqy@|N{tzjbh?AA>
tWP(R9k9Y|$)rwhNXm`wb*4I|zn*x2rN@E@7~E05qaI`?)#fLQo}XEm_;c8T$F&C9ai-}~;iABaNC-68N-EiATswfbd+Ma>gGwQD
f!DZIh18k3gB|7CTnr0~<lU`VVK<JOg~Q>*)=V2Arpai+n-S5(xn_Jvns=fYLY|KmvLmSmCKUs}Kxq0;p&fp_J2l0b>BWIt24n)G
^dFH$O-Wmls7V*G3;9|aBBw!w_M-%QDYrlO_9LcaX?gUg-9qi9!<aG@8z3pqFG-)CdvStkWcYM#35PpA#8WH+m3e68mlT(aHCtIi
8!w*9gVvbiy>ze7ue2fWI-#r$p0yXm2?9+oMCZVM<jRV$_d#tVfV8Hptgg7PqsUa`Fotye6X6dS<jEA?MZJ3!8;4lD<3E0|Vs#E+
Xi3)(bxjp|?oh<!u;^J|yL^yXaK+Y-E6~lSvvq;&i;|0j4WI}$k>39UKBZ)}+8s_?S#q?9E$A^u-e9Dmcy^{4_*V}_5kDD{Ijjfe
df+8uqP?7r%y=|_d!ka_E@ou>cPAiB1)K1O4f5_q@t?I!N4gT6$8R^xc4c7_c7APBb!eK-8MGy{$G2u0$r5DFfOJfUe<#6Io`h*T
^uj->=fN_nUpsNlP|75Ytlo5|hp!d;o1aM^65F#0Fn^7A$^YT1wqdb9LAf`N@5wyn_(U7^xwea8{&f8;Yd$ZIi@4v~|I59~Nl_`J
Sv2h_i8c=@sN`F8GH!ruN@&=1T!2-KzFD8exk=^pi6mz*yu#9_N(S4cjvKXoyDU~5be$&(t>=R7gqlfxNwo4G8Gs=go%8o=L&np%
&dVYJ7q1xrcauwm`*wLf_y?V&d$pT#B{q4NkJ`hogzNUs9pb9-r}*K?JLeuefS@G*55Wk;wZK)so_^Lu`)raTQ!aDfn|&a$nb7F#
h5?9>85T*heI(x`reU@ynPx86e4&)2X#Njr@v)I=TIvD7!*~e^oKFx$ix9z;))IFZbdLd#XhL<{QUrz~Oa-EeKe+f+Gw?J>Jf{oL
`A);<A|2<{wQW7wwL_UCf##U6fhEHymlnO6^4@&~47i&A+l54;2-U_u(tjThp$4j6MG4CmAisuAvH2^G8!z8tmHar|`_`W(o{3m(
COA<I5)fvlXcB#s=&*I<w&Cu*I(M%I@0}o$h<xkmo%RmvttJz-6A|B3PkVKl766~-I?y_<3K50wMM_Pz&zd7hK8hi6xT9hwsUz^4
fFGK?7{%L>@2}@1<%g}Y8R)7nUAvo1=QWS<hrr<D_xhfx-Uc2>3u!CFM;x59gB1i+uT^QiC#bzU1|f}{^Kv3|+TLtFT?1vcN;U8m
PbeIhPk(x)-?;GFmm^f%lxz8D{2rjGoa66|7J}C0q)Eg1(^Q^u-ia5B4ttR((x89NmWLqD;qUqx^HeRpg%h_Qj3kjk%jZ5+Ra?rl
y=7ssiDVfQd;S*aZ`a4Pbk`ohHN(vEZ^FBn>VX+I)Bo?|`e3i|U>f|^0R|{&lau*We4s{E$Uf5NJ|=E!v|tSmmC-7O!2P^Od|L)j
2aL;=bs7g8fiE=rl-D>J=GUdPfnN%Y^;RVFn~FY9*1&8n=s<D8jkygBwQEm4;O@e<?K4R8nvjO!=oOfjfkz+U%MrguxRR+nr8NO@
(TLi?J!&qH7J(+X!If9X${I3G4u@T9y7r7<wsh3i60c(gM%MM*jqzMCR9x;yy!nv0NKnzEESYDWTWpZ4XY}<p!RnVtFOA?hh$}ux
a_)R*$7E^oSAGzNrET7?P;Setd3^7SH8TW?)UCUqF#;oQYZyT+#^Av_P&=`Uja8@1yQcD$sJ#>xpaYhNyiUxvZt}Wf<!X`$!#0d@
`54JVA~^^j5YnMtfSiv8_xh+3*5>aELH?g^F*giyo*93+nE&qkmpI90f>OW&@#GCpF~9p;*1lT3jFRHS=Ho_WQa4tKburQ3v1vgx
P6k&m80N-6tcd~-)r+mfhNEtg7s$_@^pyN{V%Vj3$yQ<h?;bc+4monbsKCL<#)#)UKe~zQz8XqtE243xIYHmjINeUybWvVQkfmIj
X<X5b2FTNn*?pU4DgK&0O&m5(MGoz!mJC-%0-|>#X^>rQs~ht85|oGqA8@+~CUE-F0O)}wKy9fCR!=Ry!dw86OcAk&gX`Wh24eRM
UWID7OXe>Pn?Y3s7D6-vfA^gbn}DU&?9H3Oij(BENPm|~UZQMGRfq|ws*9{IXj*}_+k*wItCo^6OXbc|Lsp6_iJ9+tJZa?ewK~J_
ax9rK#pDFHU`7|dP0nZn!y>lQg;0`32cP05dl9m1c{&4HT9K<sCX#PPp-oF1EqrMHJE*z^b%w-$hJU>dm|t0QkYFx;uwtc5Vx~}Y
@uqDADgj-LP|xtXthldg-+Yt6*4M#nXkMkj22oOoPC2#t6wiEM{TZtL;q=AY<c8pg?pHAI9N&N(hGaZhA%UL5Hto2K_Rr&^DM;%i
LSusw4?rcCm9SQfxa0KSymjED9x$y~I9WqnfI*B8_{z3}Wse<0G!oF>u)lf!`zNsupwG#ZE0C#q&PxTYCkIU{9NQSmt1`BuTex2Z
I!1|qJI^T(Xf!6eJ2Nq}xuMw^5T}MZH3lUC)5uQ~B*crvBFMU2FV!t&Z93lKFP&Di$vtMrfRIf*IB9l8$Jz7(6g7PD(SG2OG_@S7
(jS=h4H}hKX((go1L{sS7WNT86q?t>BD5INSHqe+5p0P0p89;A7%+lGyrXXso-23>9*C17+47n!Fde(SOW?hq+mR8uh?=J|cJAPd
LM7+3#!*--a@0B+iG9;=P)D79S0&f`?<l+ylo8_v;}oz?hVj#!cqzr3iUqr-m9uXAX<v1nw%9Cfy8AOw9|a@wk&0?vU1in6pjz%H
;%r(;jAi8%<q;G5-W`qYVcxsw^Jla5Z=s}8MRq5>QK+CQMnD0Ef=7v3hwYosm=(MEu$uxdOvd-TowPfXnwnT546@BaI#sn9TN@<j
Tf>gyx|KZ$VzC~}AF2>`w<boIFD_YQZ2F4vi-b!{0ad0vq(zz#zBA#eDhu+oD&7I}<X7*&#GeD|Rz^IvM(P1JpOb#x<#S*UXF};L
bT%M+c5|dhjLv_kmq!+iI~3v4@3wsw7w>lAE`s6eZ}aOVER-4S`qmk^2g#t4iDKe>Y1T9b&yQ#ZC^!A-eIY^3T9E7pDz&j!BE0N_
Oy?G@1aEIEiv;-r$`aY8e1W?DRjs9D7#V+1;B3`4^2v?43KNmXyXsZ6Zysddh0k`HVDO;#lD%RAtVFSomNUphCMfGWGMe<JEI5wz
mP2f=p-ret@+Cz^OO#<bqi{oE%=pTV!tU_!l%R#K23pPk_EMnvVN@O&p3!%yAq_eLrNQk$7d({m!h;(ra1u~**oqUogWHV7`I`5(
MAq>n@>RNP`b<YIPYt!O+!(#F2+_~s!n^2Mr%t9*=wBO^B#W#r^*maE+At==YBhq!&g%4+2K`gPC-SvpRP+R!yoN{Q_G1ji_-8@K
U#0l*<|cT;{@9BE>u*t*IaB~dv^QBNOFcsdT=5l&+n@B(m&CS;L8LIIR^SpsqM*2t4<V7GSK3>I-aAx+;#vqO+T~!@@nqXzJhyqT
^8n8LD>pEac;o*O8(Nd(G7e*Mqc6kqBKr*#1?tH+^2w|uMzmJ63ku0mrJxqMvANm49PNP-dAxbX-kWy1VFOpUx#`KNz6EjjO@!09
eyFQvE*8xN=ZJTSj0!qZaCNV<>a_=AM-AZ)mE#fkOWB?DmrMSv7=e}&*GsuNDoKURUj9+JF5Q8}@thBLLw?8(J1j)?G+uMk9V*Qe
F)J3|0&hQ_=8m6aR;UfxGUh|fekrHsSVkb&4FPa-=RZi^(biZap;0nVq>$!v#=Jwz$!gEP?$wD3Mci*M6~hYeqcYWi)O)>&REIH8
OsPhxoChw)29^(InIbVD%yY^RJ^>m=8fgkYS-_B9r9d^ygROF$&?X$pHq|iD`n;rUlChI>W<0`busk_xzLcCETx)2C9yN`xVRmNs
w7=gbSyIX^s{(CUcZ64t1K|vpKS`EpwZeYUA~Q9!5_o}82OP8o9G@Mh&wi+PJ7SfeiSPjjZg)l)HXPYK#&r4qT&X;pgz*O8C#d{n
HuEvIkx4BvACQlDM8SC~R(_lA{Qn-K_Kr;0uQ`_*QHut^w(|emXvA3`P_xjj6MFX!uj`@AIQw51=A;UQCbJ@_ok~c@q%d5QQWofZ
+`R5^Jv3HfP>hRc+yP`I$wO&Q!uLrhvutm4N>&{=FVk-fgw{N6|DWwWGz@E1+LQ;}4W)_*9a>xcUHU4_-r#bT#!y1MqfZbp=nhSf
tdi*tfsX$<p1OcsGA!J_&T2k3(@?(J<XvT{LCF(cGWMXy8>~qNi(~25X>)=s2OP?_j$3%SkxKNom~68fF;!)j4eU`dZSB@o6e$DH
hO2M|>3Dsyt}7M(H_q4Sgtx^fEj?Qp!vw<1t8f8F5UvC&^E&_7?#2GkfOekZ-VAh04+hpwPpOk~2t1$hRK#2O-EL1TDIw&niLMhe
0N5Ei-kt}I2@{a2oCytcutiV)5Pu5N@m!v9@+!~v9ub?2ZEz}Oihuhi!Z5b7;-ad(kiiJs+VXEZ3%;AG!!|6C_3Ok`Q*KAdgVGyx
{|J4qs5zQP51Ls!IstM~JoU!&YZdokU~Hh-zVirO(U1W&o$1_+_tLVfw8FI|H!V99hpQ`~4S}3X5~AL#?)zIhIeizyCWv;(0dSIC
5#isU-ffE&dfYBOCWO(=k#7}Y2880;RP?j(YQ5Q0;YazmUG~3W;;|(+F|o%TI9E$bsOLVDGRHDisN>EeG>;(2?FkjoCqoWgn^w>x
@I(swDTB(D8(*YH7S(x{EDwUX^`1f*$p7vgT*a|7=)OZlYZR2wg=xCo$nXN)dWLcmH38}^zS^3DY-vd~hqS^BWK_oG$J&->w!X~&
K&aJs8?Q4rK06>NrJ*S-hr#A6U@fK5p}v0a0SemH*_q?h?^R)CNgr?dZ|bndFRCyNAR25h79UhscdoOi2PG9YvULQr1<#B$g=4x(
S3xXr#WhmFGL5z#X4vbh%MTB07t#r<8V$c~6F8Ag@wBBlm>v+GOG}kJ)Pyqx^*p{%vPj=8c`Q^ZWTXc%1m!g5h5gCC17ukr22qEc
LepJg$RbflbYmO;I1@(OslrZ8@<QQpso9(H%$a;|!f~PCYHP_~Z=d`*eS{g(wewK+r^=q@anw+;QB)3@0Qz<@r1R8PdaIQT-H1H1
G``GOe%hydv*+u}=5}`}Qxz~>HxG0#UeW))?;4uK+nh6-hEi$B?1VZW=}Bk#7$2+L=b4IeJNVaeJ|MP+Qanebmw_{S<-B*CK;aS7
pdThmsC}nnrsz5YGX3LSv8yq@8><u7zL+U@^;Dq6;Xt=_5I}^b?-4qay<u=a74J}FQaOoSi#E(?m1<`Rx^J*W`%Qfn+EmB&9?{+(
ON+&$cv!jmp_PYh=$cAJZ8Fq`t#ftZT1O*%y}7M8y-18e-OId7`GScyZlHqOr~NCV?UOhSa4`4!OY)5?p3t|%SQoBO@{m_@AViy<
M2(EcIj^X!ulL0VYdUe@MY2!TRG7OL?WJhFUB%9$@Iz^}t<E4UiUrvgkl#Nt(=q{#{>k`g31Dr;z4ir{_)EEm(Tik(T#J;K#02BW
wY-J$f>z=>{uxIOXm(ZI8H7<Kit+7O%dGC+BP)!iabj6I>RoC|Rl(N_-Xu`JIbr9qojz4vDaWVdpT#sn?}acBB>as@*843-X?=#d
{hc^4fevzX!cf#o?(WS%K^rY7Y!lyiP`9ZfZvI!2v!PrOFW=0SbeUn)5N*6}D&xzTQH>Q*4|e!q&QjG+fmqm~3JP7;qKF4D@4eVT
HX53K@l6)6VNf64HEzb2jV?q}FPsHQ3a*Vl<B^$@A^K96GE*`nNu_n7n4yaMDO5x91H%K_0cG(<{|ntY=~P@h+nH`=l}lHOp|X$5
l3zAvd-yVwfzuKqZ61sa)UcGwYg!CEyW>ZBbHQ2O&LQb>B;@}F(?JwLvT-}FafK7RTRT=er1^`*%{w@2!4(_l6@(ophFPD!TkRCL
qS|c!cj5%*1qE>*sN+YjeZ9qwdx&dT9)J_H6py{1qAj9I<y${{N=b>rRW&sWf}aq|0-3Qgwc%x(ppxMQf^de->l>nzTc;oM{oY2l
Jf{2i*AA1@yxEknS2Jt`ZsjzNeHg-%T86M30ca4ad^c=YAjN=etNz~bGaGW%2B*DrV+Nl1+hlXo0=J$yQY0j(H9{^LTzH?1Yb$<6
biA&Z6_63DjW3tV1Y;Eo)gS!?)*t{qW0!b0kKR%qwQDBTu8=q~jCeN;U1ymd_l0CI7vlR{xo@<OIz;y4MG7K5horWdGl5TowBJiE
o*jf~PRG<`-v(vCy4IknQpomGolSbh*o@o3n=rH=m-hiYY}{L~0+P17(ttFJ_g`^33SrZwt`M_*CbHVR@>f*s{!6_vyzuesB(ODN
fDlm*tV~h>%wISeb7!qch5|4UA~^?nBwdx27^I~$;}@p*%b2T*PE2QsQ;YAW?fHXh3l}+zY(mllr%io?tMsf?MZ92(jx(k3RN9&5
#WFV+U4Ujy1-xfWY0J5V+mloyUGUfM*YCYqO))x&b7FVJx}~ltY((Aa3N=1I9AYR_-O(>gd$5hIV>;Xk+l9MBU+29ub-k}pXvgy{
=M5{Va*;=5Ts*`r0~Nk7B9iVGumwfjww%Z^e~u8BEp$aFO~Jv11u0&O00ArSs!x&o2a<_kKsv_SB=+A;dbhi?0v!;67%*;-1-#{J
Jq2!&e#!!`cEslz>T+!86|kJlryo=wR_M89F*Bi{8GHRmX9}7ozb3T|_zJs4hN2slP(GrTE~2i=-7;rGY6+jHx~hHz7ElDSET9jE
d8=>7qEt2bmIa3ScD^XmpWb*I3_-=_d<y?W&z~mieO^{Bf0Cqr`PlwH4$nNphF31x9A59qKyEn1%YT5va;%Jc1olF$G3??6$-as3
=_`4z<Z3&D3Q=^#u@b-o{$5?_s+C8hlGt#xw2IwQJkF?}8q&Km#oiGaARjWJkd17iZlNc2ayeOGN@YbQ9$cpa77%<Ev^)^Eh6REt
MBEj}@EOIOys;K)N-BWTNQXA{zouDAI2dT^cpiBNN^Ll1cKpD>8_{DPVDl!yrTAdvC@F=G7Vc4FQak24SU0s_S^~#nt>5y)FWV{;
^Du__^j7hfPs`x6E{6lt)q&hwfzGQ5wk_i2-7U>jx{#LV6{lXp4FMwR33bv&h>$`_%3ORBoEaAc1^3nX_Qx<fY?jMf)n@deGd+>?
6W}Fe%3+ynM}+((f2;CLsJ)&Pd7f`%88KA-B}@rM#}OE(lbp`|_vz4hfx&Obd=~h9dZF4!<CeJpe`apG(`Ji7TSwtD8s=soj`!0s
S1ozgdM%wnA-<zN$zq|Ms8RFEe_?-N*H_B<T$#+s#u>p*_jbiL{^|tbm)OB8aNqj$Q=ZV~l+eK<>c4+-B%edMpF0KUo#w$~;BybF
s}I)#0x+g&un~0Gw<L>W1XOQpu&aOj78Er;3Cx$c$}zS5gb?&%z@m9Ob2brSvU&|EZdKFj8;s6ek!_$_0JIW8&??D@i9_9@nAGqJ
PLvwWDw*4P%Je45>tCipaKuTGz$=F0vLZo5F3|e{ou=J3-|^Q4jhJgNR;Wn`@1hmiAYWK>qM&Ce*#?5XA+Ucmo2VIx1Fs*F=s+Wi
Z)L;D!?>AQlX0nq@k^?cT5B)zpev(oN6Ouy;aVhmpUQ(F=oa6ABV-)Od^(74qEJLLPh5@P;QE<duTfY{)U!hII=e3BgMi?c>?NR*
|2$(rVa>3sS`n87Roevrk-D8mkqKk`s|)EqYDb5S$1ewwgY5Y(?Q`|HIkFtxL$>8cbgRRK4cuB;dN&tM&4uBaa3s6La2kyx1KnpP
X;iJBi_?;^kzl}Bh`QnpIic^A*Y<WLNF{)kcfntT;p4ntB*8M%;nS3g!o|TI5~c5A4a0-0=*zh1$nUnGX_)!-OBUmm=I)5^wKzl0
1ls#{-cj0lqV<Ue?VgOIcKod*@GN$J3H>YHuV;TF@Y}TitdIVY`e!%KDf>m?Jm96y68jYwo`Ukfxj@VM(&3cFJ?IBKTa6E4r-)RR
rwB{Sx5j~gmP!m~Z)Va3s>B9TorfyTY&BAtodCcCqw<S$L3nS6cIcceme(q^Uegd?5(rW<t0v@@e&I+g5#@8)WhdN^UoP&3?(2k*
S_L@e$od^SQRvhw0l#Ycsoo4B5dymy6M7gF8&nm;7yo_t1T_uD>dzS@?N{QvV3ur@0jYQ`Bl3&dXCQBQ$@x<fM?v|q1+Q;u$^DH6
@s>!!e`Yk8n0QozK*U3<M>sQpPXpuxMWE8P`WYQSQJ0HfCBQfL7Y+=CHR%^U{`hNwBHpXf3R6qyZtS#I08pbw;D_igUR);}0*hMR
iFqbnWTiKoPNZ|EShtbUlTxeNr6$%&U?L>iXzthIS<8cIBwiTR_S2|=P2X(z4OLF{8_2`ZenDRK3h=PP&Ja!@7x8sv_d1Z^Or+w?
(zQ$3SSUFunQ%zFFnbvppj2EnZ%waTTw8>|AhzX9*EnHYEBE_a{2zOf+P5iwdOlHBbgh0)Uze~Bmxr(~k!*|7EW`~H$4yt3=|7~(
?aWRGofjqhQb%Cdq(?)f;ej4KIvYns=uEXNr#-wsCsJMTPBoa!O-gi`1e`%B#f3ZnESu*e@>s>Lx&iB9)=CRGA*o1y>2upEYR*M$
J^y_(@YW}TPsQQQk92yvRNCMHYkB)!!ma6uci)Wmr%CDAKo6eb3NMbE_p^hNrD7IA!Y2#=sL=ptu^-Tzt?;|rN_v|1oHClKS6EMX
CXs-a8`8PIr}J+Xw}&}cKUa{{;$+Xbk=N(+2ndqPzwoTmlGna$ECG<J3itM^HA;BhCHJ1Hx;OAu!Nv`#xguMdBEBJR<}v(s6EIRO
w8V3AOOqs1ki{AC_pSMn7aS<!3bm<svZM~r6i{D3+usljz74y})69T}XTMVNdJV=Cov3%mS?qW_s7%8IXt7W$QR{?7xx!+OE`6I#
_$sLYT<xGFPje!UTP-ca%n!%}t;@`m@{dF1@xA|8qgSI5M#6-HdJ4mM7b)OyC6)@O409_?<SipN66hyZ=G9z{us;2~=_|AQ$cv*E
yuMMhlt7F6iN<b?%l{N`Eildl#*p*m6O~@1utI}P1|7&?RXv&Es@^yH3Xms`5T3`-U&F;(B)b)*#XJrzz>{4oF-XUw%a`vRc-SWq
7=Cf_j)ObuhE+z*==2NE>VpiLW&LDqe>aM^i~4}nV?&i28BGuQ0phnxDxV}>I1#n0g+bmiZe83ZG0a8@X<A`<tuizhhd)zTVJ7xz
blk-X|F|1<44)Z++{s6Q;sz@A`4jB{J^w9lhsdy)>4OxRk1|<8&_QO+K6delSrgx^)ne(1!0UHBOnC7q7m`!sHK2FIvM0n;W0&A;
$u>goahF0U;`M2)ER+Tlco=fHSb*yf_=K5R>u>t%>xPg*CdUy*T^1NFW-AHcK??g!gzL0HI^>ZG1uSx}pa00N7Jf5m?(A+SrU@x{
j3~4Cx6?aotbF@aYW##npt&7nSpAxIDk>fLr40#%GQ9gC6sqA;+n28_$3_u*g2p3jaUdn}fNF9(N&k!BS32(=hWTu^5IvQxL*;ng
6$mVg;1X@|KtpvXgJ-%7omHHbh|Z~nKPI~v*#7bLn`XGHpzxwjBy6rDspX-jO$Y%G_iCr1C^>#vhb`zlSO*hmOR#ov!@llY<I+W?
Z_k757Ayy&xD|BHw8=mBLp&AG-tfmU`n)R>sG+6^`;G13Kp#2%1}-LMn%`5w&BiVVI9li5PJUu?n%76S&8Ki9|6u5GYC_eM5%sKi
X@ovx@806Ksn(I(Lmk??n%{z4c~Rb_1LF}|hK1f7mgZ7#1#qooTXqzKt2j{U`TM7p#VM@yq@_h<VC&Gk|5Jr=j{?TpD3z_8x8K0y
?GD`R_*0un3#lVO$LR$}uCw0YXZQlyiUrwJL9WK;Ie{ZYv@VnCc;K?#cqsy&vt=F3Y6^s!FTgXLcLZUUY$mo=^wJlCD-AI6!bl#)
p{S>4F)0#h*fk$jq-@lLtpei!`GOhDSIBBlfrR#$hz-M_(1h78<bXkX8WOiRHg#n-lJ6A0SPm_$CDMb)C^(ji1m(3tB{NEkTCSAk
rzvS|hCfrHF3|q#V^3*UmO!|Q_kd3zbvbAC^?vP(X0i8n<`g78^xnwg1<*_}3Y2sx=87D*GyVStKi%^TXYIuk8qwoL>G;ajlte>a
hNFp$@X?YMiJ7!nG!G7p7ZS!n$SUBA5}`~!tSO1WWHuE(;E2Q4$MC!`X~qdKyt}yEQje6W5^8tgCoWpT9uM5LK{LPbc?OLLtIIe3
h;$?IO&@r??M||#ow~W^l>;dqDHzud+Qo`&-Y$hyCRISz#%?;=nsqdxgm5p1%%QBWV+(vsBd6^o@tsKEfg>{t$FR7&6SJ&Zo$B{I
lT|VfnpwlmAqFXPu8BH44yW^lM_@`%hWcBKlvGX-N)L9HDDsQFIBC*jPy4oANtsvKrC`Xw9Gk?0t_7ITs@7?wG0GiK#zX`j1X@xZ
dA7AA+4dNlMmW3O3VW5tq$uk(`)a_3w+SWE@jXo~a`<F;hnkPGKQHG~QZyf*ou!=1^^FZQl|rxRi1pT|W^RsLGqYK&*q4aV>RGP=
=nhTLUNm)K?*S$qhfsP9)!7Lfnw~wmACudPn;cBP%wo;@lee5jv6A)F5}k<(vh0rU?aY}MEtRF@%J-+?B`L>pVhQrYe`D3CS!A#U
#3Z_ay0T_Uj1GlLod_auW6K0;(9fvWeb3zW?pLbfQ^VeEJ-(!CvKL7e;oV-Z%pOAha4atS(EKT%Zac>L1wz(ebH<Z=a1RGaf#(*Q
V#?3|iqMaVQR&x00zIMutbND6W-<<DDE*8yPlEb!W%pk0wK*M66hxl&>RAlyO#@eEkGB!p5WFfBCYn-Z9e1n1D7Dy5EbwZ_sNiFA
nq>wTjK>0;fo2srfUdFjXt&TX8C|f{s^0M<D_C@YW9I@WIrQkws(mqvmed=ueoMroEsmVqiA*e9hCOA)c8HvtPf~CsU^Od$sW0jo
CLJ9jsYZx>B5kG1!IW}tde~BbX+#@i)H3#k-bp6eZOp5W=Sbypr_rAyuBKimSIaD@gM{PtAuBFYmNs3n#hxro>sG`A(yR?3^HQFF
TLlkenu+$V)SecOp>RF?Cpl+U)%C{%B3I#q`9ay%PL`ec^S0@6S;>}&XDm*DT5(3?9cS}J`#J&3s~n`-zb4N8NJ7jghdZE>Qsn#T
FBS}Z=pb^GZ+im6#%e<X9lijhu}f`+`A+bD&N0F?mN@v~f;Fykz0_f1lH~vu=rh8fb_26QL5rtj0>!>anz}nqoSb>Nvbsxmj(W%x
*}f6w?EOVRxU0u)3+dZ(pvgq6@>>}E@ZcvW)<sbEYfUJbR%MX`kB(bc62f6BM~1FbF!BI?1rB@}2z>ZZ5bYmB%GlKYwP%2#2N$UO
+PCDo6XsHzc)@svmQCQSIHPqwTOl$`;Ogo_@_PEzlbU+H<kYK=NnjO+S!w(}iqfJ(CmQ~Ll13(?g~N88y1E*Va^Z-;1}@2dji~LX
Yt0%RHjEmm6>9yTqnF;blL4E>1<0Gg_C#XxlkPF8=5a_ywjHJsAo}Nr+B{uEdViPIiRGzxj+h{%vzsdhPLZJ#ZZz(72Lt~Rw<Xn6
4d~RFfGC=YQ8v~?5*2!&>hC<SZ2$!U0RU@PyrE}!;YUW0nR%Zt<VQ(dNf|GY$in*w#f!@<UyRn^0i5fSFlU-<phmu;4@G+Str&jA
bA0(u^*<5ioQQrO{$~8A#QX$dQ>@{~c>n4nu<Fl2hhC43_aPV_eNr*wVE^mNm90gr+Pe;YzCsZcsbHs+E>HKs@CIou_ds80fr4=;
$V|6VP<ilDJ@BQnZF%M8$9!Hlp>RCc;@L)(i`c{m(la5G7AZJc=^m#pnZLkE_90~(`8mE1N0h}64eVN34T<oDqYW!>WuFqH8EfL0
#P(7KY~Y6(<|lp!k3Gi9#<Vi0Nbiezu+g55{|YE;mPb(!`7|%uSm{m2ZJ3Be&Uh|sr2hQm3l|#s?VM6ma_@fj_QUKjdYhr}O}F<N
i;>T+&NFih@T0^eGLKN{wb6YxWs9t^JjY@|x*s@q>=iCK5p_dwGHo9YrzoN{;cfI^`W#`!ChvFDE=mD`T$M&tJNnil!L#K+YSBR3
X&`F&>l7+NcYgo$ta^(NlT6cYqdSL*j89NsYewY}-quYxedEv=oj9Y7Z6=l?)|TvkVRB{IAda!<cknZviUM!O&rS)hRp0<DuqrBM
=jNtyn$1;Z95r`iRLFQ2Rhs|3)%-}ko^piCclyM(e*|4A7Hc-#o0Pk|OT8wRvY~on&$`-K)ng+_oXKex(%kqRnTi%G08swE?tiy8
ipY|9y}OD(kt}iqueu}_cn{uMzp{)ZI&KO>`cpnmO-=-?aiw+eNYorj8jkk8ipk2~Sz6WmC?(eEX9-AHf9QEJWMj!9T{R^|+|10P
D}iwm(Sn8UUYxJo(%2CR1@b#bD5$3Cpua!UrP7g_AxrTRcnjBgS+|NpdutU;LV40qgd5hg5nwofC<w;<iEuCFc?ZK-HAi$Wh8Rj`
V{d}vm*|b7y}^?Yh;&9*+EG0h@us8UGNC5BZdLD^7n*cshB%c5RbFIBv}l5ZXv^n$iu(DbfBULR8YdN9FOBxAe=IP=;!v`^EqW9d
Syy&w85WtWQ~;rT#fy0rM*e&^3)7WE{qud@ByTZsF_2%KnES=&5JcW+m<5i>(ZHC9q@mz>0bs*Z>oEduojFHP8*C-TKt!RPOlhro
uhrlVfP*D`U0;s-+9;+`faWIpkai`y#!zS3vBKz~I&hU_5txDHwSg5A8xqGp-!8TWav{~BE3~REJl~Y=7!rL)wwm$Y)>S=ynw}b=
a-)ykK*jrom~U?vV86*-Hz6yT_HgPX@oC_Q{0}=D+Lefj#|DBTRN2q~v(HH5<hOQZo=Fs0tKtUHjjPLRSe;1`xqOyha>NbO;T5Ih
Zb4>x?XbQW00;25h1MQYUBsgXYI=o}WAB_ydmV_8edJPV&h9!dTFATX;q2g`bVBAI55k7N7<A;cen>w`{WLpm`eUKPEk2Wy{Bhv=
?r$O6o!`f9x}zv$5fQxQJN<XSmPUwOSd;t;Uj=nNsS3bcPp}J2CN}m<iTE7(mw*H%K=6~|qqayzFo7_!f3w*owSn983|RCyY^JGj
L8c=N7U|<CmqH7}Wh3B>Es8jz6j(!le<_Vkm%M=)eQ!P&*X(k9kbzYtMAfzEEw?Z>dQ0R)uyQByK-hP?xr||+OkF8oE5ZO5q^|$W
So)oWWJLnkJY3*lXa64QNd_(iB(psBH;AM35OhUrLnd}e*7D<?LpIX(1W%^;lG{i{maUvf2BkXpEowHdA^QiL#P9N%R>k8M;xd#p
;I_c0=N}Hyc@#gPAw8%B3ta_`-Qa-MsKLi-ca~clVi%Sg+OV@zF8;7eb-22B3+&a={^(4bV{K@AL$S*qfT86ejY>G4DyOBF5`1I~
qMzhk2)-KCflj1)a^{k=FcZ)O^K=@i=_Wz|TxIUd^IMm>iwDf-LhGEJ>SrV1^ty{tKB{*X*%oB&t_4h(E@h3~Un^z87SIjLhU%4y
(RK06*VLeYt{fwOi&4-WrIHHJ)Jjuy-r%w~^B#di*t+MAq6*(p=$10B)@MK{o5os*Yn*qvPlgluTOnT7x^<QVw+k>|ewTlCZiDm~
)zf7V<ckO5sSDctamDA4mWe1Nr&F9*WkQ5vacP*|5bI#y5FQP-p$Dvt_QfL@gttl~vPoJ97BEJnc7kH|$&5z66iroI%}$^$EAXk!
8Hlg1&5GCvB!il25{x22h~yNMEi<Dnk`ZN_f0-8~5var_6pJYO$=XjVIS|Y%_OS`<J;P1zPGqwZx~Q%?2qr!?%+U4=_@tuh9QWd_
?7NanO*pXX+!~L#sI=h=h56RNTbB1amPv5}z*!i5w}N3v!%>`vvWzSV2BI(1rb+x61YEDrVg4TMfr7>chFWxZ4Hok?))(r-g(ryt
(<Qs(A=L-n@==^o>q`MOt^~Y@H2j8`zm^k|JG{Tmp=V<11K|SVtjlNgcYK|2z1Ouuh5%-Szn0ej3=>|_o8`z?g8OA0qg<;(29p`d
gSJAanMU;Fdo#`goB3@o;>7IIqJpwit`D-MRb35WgOp`;0b}nud#5qS;oC3obQ%W`jH<OPUYfejsVvF`gXC&o4vmudSX!=kfpV?b
UFdX{u1MG$?jhBEKIjf<47?IC$Pa0QyT#JYa_rP$<qYetm*1(1#g<B9D|?sc{-|RlDVV?5U2SEwn3X`KOZ7fE^3>=(WiGSR>QtHc
$#9b%y=k|4wtIWGl{00Bg)V^`%-vchEc&O>HSOsMLpsk8S}KCqlvBGO5kHKz$B0-u+jyXoqG|7`si{(>ZZmAEMA@~WreTo(uDJ3E
?K1qhTk{SRI<iu?UOf7gjBt$d?2DV9JKX*)?+{TCc6M*qkS^yFvuz$fXDNNmNroQbus`E}WaTS3$kau0;SwpSoiPs$f!U{MbeSwl
sDKwL!KT^zQMTpOP2uv<U@D3v`va-;f0eJ9nd6uX_M8%RlN{<X&AdpI4!97|s=9VY!j&1+NhJawZ6!@y{_<$h1q^dIV8U%&i<<*Z
RPz`nO4?>Q`Ai-@?ehx%Q4m=q&1t43u|0gefgL&CTqTeM!LaaJ#jZ0d7q5tZZ(n7Vv{Rgw_$g0#&V0S?q=M{wjn^Q^1j@xyoLIkF
RpL+M&nOD#hq{n@H<a0|2ZPp4$zGnLzjw9)%VeK~0-H%SFOcK;MhX^2KQN&7O7O2Ti`OjuB;(Uh2);1705me%h!N@GYNI!gD~TG;
KwK-ydy?6tMpaQ2^#SjBjJqoHfPQ~<wjPmdeN!2M-lXl^1S%uCJyLUp@I2EU+jk?t<lOAyvCya_`QPy^J|U=r@3kjIh(fPX{|nEx
e_=)(p`g*t;XP8_=`Ko;!Yb^U^F_S5dIfQ9Ks|4wJpbk82bT<@LZ<+pPgp%X2|YtQfcR?9*k(^Q+hZ@2GDq+9MB`4}KGtqIXP`E;
Su_WlHr7r%qqKwz*gpeYOA|`y8`@`n`H6LfU8v^D-YPLe$^EB*a}<I&X|iJzD`;zauldo3NeZ7dl_1iaj}W_0G@^naBA5vnoV91~
9+Ti@i7$SVC`QuvK8F}`L+LiM{MMeswX$(C^K7y5bN{6fMH4c`>OH~{5&vja`GdBp90OZvyFj?A4R9V4UnFMz(R5%Wyc<k;!^UZo
5088<9K<LqU<73vj~NGb9lWp9c4Q=>i|*NT=|u0z%!{&_oGYRu6?z&ARq!Y0K%qY0qh3h3P!XxP9=b`WQvSz{vW)h-dni~EVV*ny
FrhR-+xe%y+01EpxpI1Wi78BTU)e2IFQ4&+0Bh0z$G`Ec``gF1$dL1ph9Pbp`kCj|eMUlC`~nt9db$q}VRiazR;ln#irq;1C!bbr
etfElyvX*OXJxuA5|fl(TQ83f$*FVd-y8L*VzjdbpetU>Gwlbo59i{a2S_AQ9&8@Z3_;1xRNuiwhVDq%`~iW0thTiOKo6OpmGAc3
cJ^LH1FwWn1yC6ckV1$Vg7nI2+zA?_zv4bL92+xVSCJxbW>U0*_$S}}t^E=O(S0Ty%D50QHpUiAA1%*LsBdah#uSnl$+MArm6b-q
rmJaOCYCmK)+Sz$vBKx(Su@es983C&>^Ga2&L{_Kvp3R&thG9lFj7W5V^^aCrT#qvGsPO{n&!)Q_&W37{0Om`@+-w)&U)>tYImjr
p)w%HLH65fCw(_Z_;EcR_I5H5z?!2eq8#+_vyurJSciA3e`D3@{8lId_4CArxa<6x8P&$I<WIvQ7f>gOlu>=}<OsQIgU44cK`{Xz
0;unx;}{No%wZ<4)1kikIQ)}lx7s=;ah>W(^}AC8+F}=6kq5wMp31b%M<4h`Q6lZ)mFv&W$q(k>mWsmpU0#L?MngD-0+MaDIan=8
OP-L78eu2!<<oVdw`Q*Qmsgg=qU-1o>6MfRq~}}C?^oTpe3y3m>kZPsB3TBE*A6mkY6J#%X&=V{n4>b7yLjO*?qIAr(T2f$J~1gs
Ahu>7QFovNeZ7Wf>q`z3pf-A&CZ4jtd{-jx(8#CO{ejB%QEnkQZ=16)CB*9nBkm*e;dwK}*&E8gOeY~tpC>joiBgI`(j{6Am6gHu
T(~TMfCu8>wt7#Q9_4$4vuzWSUQ~3^bDfm{;9@uMW^<jj<c(%@3x(%BK=kBGiYGXPZ8e&xCIgAb^`;Nx3gI!U-w0@*?Svjwh5}ut
cXwjQR;kC<bbPt2K7*hyTh_sMraOh<Em~wJmmLG?9fbdVIvaRJ9Ws27v2k`wHWJZ>TGs9?C@MW@MbEuapcb|pjIP0!=r@#r2xS}C
r+DvM6pL3*tl;$f4Sv|JaBD{3PhVDU`OmQ~%hi^<BnnV96g_Q94QV@eLi-3?)s?huoE5Yy0zpuDO%4-Uyf4RYmEKED1$UBrEscnS
V=>4Jy&+SQyTOJ@()7V9b=eK%<Vhvu-nf;!(TuZq7&KYP7yvsXh}SzA$Fbi;(;5$B$44yRv};Ij3IhecxixaJsVy7MyKY5Avwijv
wAVBOmZFecSg3#0X91yD`%=UAK0Cj&?^Oy3B=Rg$=bOCNTqozSVMRUdM1_5X7L)VdeJxe*<cS)9Nx6uC5*19u5oSV~w#~{xoc<@q
1Es|vTTqvD`D(?E*}yHlIYyI*kZHqk;-W|ytd{v82;K!2FtcFH^<zHrVNs0g55wv%jS6rv-vmJCUM+!=H4|fg?gd1_XxAZ?;tp&$
Y>d${RVCLCk32YrJ$Sy`xmEYcb^V@#ErUXz6%1GCKsj3^bwcI$1a-X8SDRb!Ph}Hs0MKQMGTCGScY*sZs~jg(B#E8}d^79+H|Y8}
v(gHc)RZ0%aJ5bQK|LS*F80>v8>3U#`@j;6sr|F8UA7~`EbOMCyHYA@dXH7zjn66j_1&02uv=NV1%WqKWS(lrB%&%T+n?zoi`3`J
xkw0Au#Qc<so|S)O#-=3Ywsw4ut32czG<0kJu$6Ed*Ys(g=Dd_M9kW90n!02!hF1z({q~0LIE*qz=RJ!|J(WJqJawMbx^EWs(dZU
0$&ZfX!p$9fyra_BNqZUXjm&xOtD%ZG@6d*kHFPg4lw%2=ANtLkmIZMQRBsTqcbOJt+*h^d}S(tgAc0%VCu3P7=1WFpagYO$lizt
;dtcwrInQ#vzRQdavuNX3Km&xW9;c33w^rAI*ZYofde8ik_HVtxh3)cXAc76*6jt(8gmodQaWAOC!SgX$W1~q0o^kJf{NtSau{_q
2%A;1xhEiOdesLyfYejn|IiFqb#o{+H$pYIh3nwG-aU3RX9QC;jhwGYH-jWA_@qTs$!Zu<KZ@ygwcz@vwBI2lfk_@sgG;rbQ15+!
vSyD_C7vs_Qu=X%(K}}5-Scra&eqX;^)rjL8oj48tBve+8G&tIthHP%eQ%6y6W|3f0>CATOm$fzfT3V;QAMs$uUY~zH}-bCA$DAc
E(A`h>O0ZrakYvAk~>&vO{x5o|0T~Usly1*7p1aqbr?+od?j=y1WyjzUXZD2lW&MU{2Eun1^4KF6?U@m5ZCy;CokIOsCX=3$p8MS
eJ!`vg7cm8%{>mAKFG)6Q^)mSuz%z;nPi{DVD*S8T>)4k8v+v3u(kKY{CXJB4lMz`B|ndr#H^Z%2oV=C21}Fd{$nMgs3>TZ@kE0k
y^{wMQ=>2E2i8(0VkduDyatu2bsS#AUwj)#B;l=m^`=YgxdBHlMbaS|&w^L5%T5SN9YftXuXOuTn)%|L=Xnq=Zt(={l4<!@6)k<$
;D%h#vjDFS731IOv7NjcU0=0H>B#GULwhO$vp=$X%Ai}fQ32x`tA9G1l762<^0-pgq7TKr&5WZx6;e5_y_d3W=uebvHi!c!{DZz2
p2eDWA1S4?4NOIyIhX!ya5mm9vhq16@We~JvXDF$oa#rR{IlvbL&9^&51}(OEM2DoWRRvVuSmIKz!{z$Oi*<Y`$30G81b%fC#(a6
cR>Bi;9k0M`uN3ssve9VM{qo&u)9M_z^pU`lOA<FP_XTfZUH~_7>Ll%sbNHv9?nwSl_Z=E=YHD>3kbqY;;=8zh?pc;dTkACY#*EN
E(9@v(?T^0#wmZ#(Jl6gj!eM%x)A~cN%PII0qo}e_ltlx{r5Wfif;GcK~fx3CZB;r&}pb-3RB19TyfRWANUk;GX{G*Ufp;kkl~!&
GiBaqbG{qjF>hm8e|mqZEoM_q<u9sb6ugDw|Hxhe!qz{~I(qoDkL@10Lh>+)ISC#uxvBdUDzNG&?ZLJXS?K)7SV$zqsAgZrd)VF|
MXb*T+ZdUCW!Ps)B?q6)MrLWwG_w-=)~{wU2FGpA61Q;&AA+RHxU3esb1)GwHC1LOpHVl+eSO_KA3N8cPWtDb8mf^>%HQ!NYo3Mr
%2KrxLs;e@#Z_TL@65Jv@{}(wJCH=SHTkDQjP@8}=+#`%WgXx03D9hq?*N8VIcnY9zY#gIm%dMmfBgaYa6Pj9RTC*OcDw@xbL<FH
yr=@;QvLn+e5yODhkzP{#Gj{4(<L_#6ZU2FG`!VW*q6HF;`$i9YJQG8O!K4_s|%VY=u%c47~4-fZ#{!)3zOBG*H15v^(Ynxybpl#
l?BR_PtXuF>*u!*9`bkVU7il<@cPF>kni>GBR9+4=3={^$vPp`r4tSfAy3FrX^o@P)eeUx>kYi*ZGygD?~(<U2N#`Bz6@(I6U)EW
XvQe9^!g){V`d&N&|fGs#b+)Q7?;Nn>LMRZhsc*5Ej&u}4MikXi94U32OUJmV44WqUY?!O9`xCPDofWmo%=&|-qRLXI&Ot;mF^u#
2`jI9vV}-Z+`1FV{mr^q;`ZZ;#c~^@N}*$|<!uqCqYkrhwhckUhuR^e#cDoa(9jn^wI3^o?P_5^8@`)#VW=cd>evLFac-83>pD$A
Bd~F1-Bl5qmwP7vuq?1iqV9QlgyO2OLFA-(Tkt091(ASlg{11^ft8*E(C^kZG03LG#gbfYWQ{+u&$1%lpHg<`(?#OfE3+kn%a>s(
d9}Njpc14dwviNHqX-oOTZS#{w*}H(4w8Be2ZZSXvm`vPLZo_&evr^)b~!t?!WY&E#>R?<x2IvDOj6-M;xJ|ON9&`w(rG{YUn5Yy
#kGiTRfC|(sJTiuAybT5P^HwQb+qPxTwF06laPvaIcXLlR^^m?cX%QOp+8916ZvxJGm-etFy*KDJQin>Ek7}ry!hpOYX|pc<pCFy
k9;blT6Tc0@rD%XbBQ(uzYZ}yhat{+H$!_ZLkvbVjVQNnZHBU}x;G{c$7y2Ir;^%NTcEdHanUQv2o1@?o_>yj(xpp%`jYsCPRxR#
wvWWS@#N?~Pv(nsXIc)<r|Q1sT<b1T0TGJ=Z1ZFb@&7AWw{%{En)Call!opH+M0=3t;Qy9N=^xcr4|6~0sjq>2<goKq|LKYqdLaY
BC&Irf)P3jt9#m8ftZw63Uf5SX4CCy@Rd<Zs))o}WXt*mSV~}yP38aFufA&)xu5USm`$k~l_=2ssn{m-2eW+C460_^5rT8F+T5qp
vEsi<60b@bqph1->`*xfN04B3lj$r$JR!Z;Y4#|E)zs2fd+#h}N^(B5awOto&PmY00BncLkymkR9D~z7JFDm#5P+99$%vg43pL!H
@1L;3*~BJFijUH`bc9z<KP^`K+52y*x7-_F8-sURA1O+|8ACY|Y#0v=4ny#yGAvojwY`0%G^gc%*Ryoshv9PLcN>17TsG9$DK&S>
Pf<jsUVMnU9Am2T%dny!k?_&I)CEoKIX^?VbO+rn?_YB<kQDvrifO<BNmc9l#=D!;O{lm!FJNN_pxvu0=D3r0_cjen>0>EsGgoC?
>e!mOmRr85r83?tt2c*3*z4HAu7&?K(SMU>B8!0J{_Mn2ZTF+Geg!S@vUg^gbA6K~?$len8%S7UziQy3jWSyJkj!lg8772duJGMF
T7icekV@P+?9*0_`59eSk;!mMS_EHX)?qBB3IN3nT)ZkzEbezQ<g3(NtFoQm(-c#(GY-=#8~WHb7Omof6N|(#;i}uOaW3in83H;W
cSl_K+*4$$oq;wu3bvB<JRDbEQn8RVKrfqwb5_xY6Wa#QgyZSVy7HV~>)e{@LQ-U@?`+rI&}D5;Ef{69i*NKRS^RRU7o~xfi$h9U
Hu80k7XU<xG@X`k3@4q8V0X@3NCm*%LyOGqhgh!%33ON~uR|XC3HGh|lR?3b{Lk2_6SvD@w*g5pblFujW99aP+lcPv@tkdFWQ2c2
uq=c1-jl&8USjIe0)WeaC$&Igat5lX6>~MC1Q8cdK%W0k9lj8~=X8!?eiw1-z@=TS3Xl=Iu%_jUjqkqb%*gvl>JDV>*pmZW0-WV3
JG!?v<x-wf%-s_hV1nkUp2H<Q83vSS5r%!QFCRd0Bq$iWm5d`=Yx0<^`>1DU*7Cv{iOxmDXbc%=IZxUj!X_9tCksGOA^4ubB8)Lm
8~<dQ>yS3Z0sP);WP2tvLpPVXl}O{(M9ap}A)d&l5TR3^r0ZfJ>}JvW!~SGWi?oovSapbj<P5Z-;iAW^yh^8b?a&aWx4&W*k>jS?
fVK`O)#0kC#r0cYKmTKWL=nYp<`Xn~t9_J~1Z*0Tg0{W)FMdwOGMDBoorJ2NMw)~m$P-(*tW5~02tl&v93(+=V{_SVG0BL*=e)I+
vw*Vh@M&({qEyVmeso*a|C;?KIzS4kQpeS=qi-p2BT)D<BDj7l$}`5x>_XqvqJ9strT5LFc6v_itIk@1($kp`dcq7|JTDikrFcUk
#JGi+havk<6mv^fkzaQ?v2q}Jhan`@)HD(g?P4y#i)fUk7Smw-aztA)|Eq~;NLmmi6Ih9lTAGJG>7HmZs|h$X&3Zi!PVXXdUsPGX
g~Y7GbPJ^Z-!gdWM!z&#87^RR!#HH#!TX&nZHzwzx(oH#VpqxpDE$iHgwe~*>%k`l@<27UTTfw1QZl%?p-ML;0TFR_vxSbYgpr@T
(jh_>u>5Psfq3xrtCK-s)5>N^qP0*H^=W#8adZf45S$gYmuXNBhp-#RRh?a<+&$A;k!qBg0lsCCGa~rZML6$Ha~)4E?hv8ZL>~Rk
NIJwV=#-E|tvAI6vNKOVahX4YA79koEpf$lVssfo?#2ew4RZhG$qky;y|OMm2z|!EaTKs+_Lo;9L&xDX2n;^lNT#x+!8({E`4CNJ
#KzE+<E~cII{VV(5(BjN={Mx+AtQM-g9z`R3^^w;u@k?l16F$1uvAXbcT)iLIaIr7p92Z<-Rh~fpR%?Ar_h+zRu&oW9ae&Xx&k&I
f?~Zn)r|TXAxtnnqd}TX(@&XdId?AFcvc0U%M9H=V3Sny*t%n34V~nmD4c;^)*Ug?6?=6p=xja4C2wZz7wiRfL2I~X4>gyr014|&
{;!x#iW^z|HkI5Hi3TZ8Sg<Yf_!#DwvC00|M0eEJ&KUNdJU-eAr%6$Bv8Rc(gzuY``W3tL4|~r`S2{6xfNlE`w0s36#oLg(h<8JJ
{9BJ8;C2laYxD9Wdiw6D^~^u{2uOI%6lM#2gJ;HKspqRdo3hgFVASJUdds}loma>7`tsGj=cU%s<bJOA6gYIrB++rgxmcqwt&s4`
UVdsTu`Q4PzZfgIToK|$%y6cxXiI9<C0VCF1*PD?Gc5GuZ@|H?Xc@{0PYvUb-BnPTYh%00F{F}9<jrilX+$Zl!JSLLMPH8A$b}zH
DIz2oiXbepreh7PG&2eHq|3g!2Gz%Fsb~j$W(&etYDF#Z8DuM{v7~Xz7lUZX1ka@R$ytn8b_X}GRNP+jtq5kRL%9BJsAVha;>T`{
_8_1T-qV}5No5Z)bibz`$IeS<BY}`gEWR<%J<H0M_}ZUfWg2rLs(va5H`7uq))cF%AoxzFI-C{nJT*sOTYBa3F-a^wFD@Ots)r_&
Ea@4Lcf|)Ja@^oo4pzYh^kcOoX7N3^At#p@85ks##J6pS+Kt{H-|Mk;*@msCY;nk?*KzL_PQK{n-EF5=cj8dDDCjDtl0Mw^0G>Nn
P);s?_c6~CB$G_$srI=-f0(}lTc3xV!A?O6s=9=X^lR&_(fN}U5SSqqg%}u;fG+VkT+4!h_DmSxC5e%*OMI0>7<qv#KbTSgq*A#j
*C$u9!%IRE4_2+rNC0m$(MMyep_XQn9CL{0bfx8N9UYZuD~!2A`wy#aYxWj?e1||d+Vx@^A0n0)2y~Y$j8)LdGonP0N~fZ+Xd7)H
y`EXLXw!6>zv{V2m7>_;VqK%XUPRO>1Uj1yU_cXh<QTcRn>n%(uXGDZS>ps2&}gI}m^lksO1+5j8Ke=BI>H7-2$x>CKew}+ot~X9
o3rPTL$I&gg_&$8)gv%fK90<+oLh07x(=zCT=`$C!nZvX$^#i{cO<EN4O%YXQH*wArCYV_`DY6&hWi3^H`8=*l$ByFD(Y9_wfuf+
mG5alPVJh%N??Tqo`Vcwi%6yIJ&8hTws!bNzU`&e#*uI<O6!oPg;0^m&%`I~RNWSbx3hB5g)(=7MeH{`y6jDml57&9srp6^)fXit
!Y6vpoGZQ%nq)sf-b6cA9Nv-7P#TGCyDEb5XGa|%m}@v>2*Q7DSj1e>11oR01U?a#6TDXqbR$|W02785lXFCL8Ya^IUINRBiEhvL
O8T)CNl^Xqo!IkTCT0?r8eSs{O}g>+O)H6(W;D~AAT%DYS}9xrK?+DcB@BM55qydBpYuQV;#~5fqn7f4Rk$E9HV@!ZC;7E_Q$nW5
&7U(1$8!eRPoT#L4UQ)@wKPYVg2#l%?1Ik{b><qtQ*af3+%#}2)Ci7L%Un<IRXH?2I7oZ>%deDEi({+`34AR~>HqQB0*XJO59lZC
Ga?`~{6K#I2A0QJ>-_XYU36-$fsS}(;Z=)j`uAPn_6f6PgGD*7MjkqBq(e)#wOUy~GFBvWkoDl*FP(O*&EtSvkLV#h=x%CR;6^a}
;<H{(GF7y^As5$XVh_i&ME6lLxSs4aoS6dXx09*U{|&d@vys_rY&m67#ndpU+c}>?S}ma@VyOFj&O<N^Nhs`fg9^bKzxZ(gXjU?r
x~Z)+>BI@oM~6Tyqm$KKvYz%FRvWHY3lm*+wvYSnvMLA-o5i2lVHFeq5e0SNm7=DW51ad?01Dxn*2A>W7r}-yy2B4P^OBjhis+gf
9VO(|3>BFtp++cJGax}|9DgemeL(_{C#c(Tsa3Z%K>w;55FDs?O3|%fR4W7Y^WnYan}4uKB{s7jO}o)8<WP`Rtm@?pPPqz)9<?Yv
eY<(IM``m8I~g00$9h`mGj@6-N3lJ!KeVM#N%+;8p(9(05DLTwCFC^3Evni^Cjfz9+CNHSNJCE~(ccg$?&iL}CN%NhBc2HAak9m>
atv=j)W~^U4z>JZ63{B3885*6s_9OF%$p8U+;2DSps3}PePf$La1wm#fpOgp4b|6DAH^;|!XcyhZ@dgR*Yu`0M-$x|qQzP|AeEGb
sj0fOrL2Ds0_9-o)r5@Xnc2*#CRC^PESmqUpH4lLzSVZC1Exh6uY)Z?Mz4u2M}_v5|6J}Da@G6{3E)<BS8`51t9>AsWuq;MK<RTH
pF#zEg!s&2g)lqt{$>Z0kS-3C6xZ*%R1H-uSPC-}!r~Q*&U_NEWAsP>U+k|2k$M{|4p#QyIzGpio(8X?9>iBdNsR54vK1vU;&pGd
ApD@rTPd|k^O@Tf8ENt?ULnVcy2z^YMfYgm<<$q;O<a?3vgW0}_Jp71><|17XI646rRCoZ41&*|gQcD?)iK#hIww%0(M;KsS51At
qfTO(IonN3+H12emZYA-#A#HpK+DQqx)i)^xIj6%<ZuB^QeihAKt4g=c~FgE$7PGzaf?Nw`F?1v=88ZMc#fBkIT0CB*<R_MGR)4R
lLu$g3udv)8F(09ybo;VaJ|VwiC(QY&0i`hq+7Ducy6fO4gHWk8ibg0w4L~(EJ}g1lIWTd3{m3%Njuy%ge_j6rwnS;@>UD2X%j>%
nyeN%0LG~Irq#d-RO5Ku3wRXh0O)rRRFVg+)fp`bmXAL|spK-k`<~2MkE)*UcK6bI5T95@YoV;0=wn|^fXtcL_@)(Q-((3SMhu{W
Gc&Tll>$g5RDn%wXG03<Jeo{Uh*l0a?hkQ%*zIWFOWqpT<y=u9>N|JAl0}4|;n9wx9e1api5WWjPQBT$QOhnbHrk04?POZuZZNGp
GG1pri5q&p`jBGRlfF|nheac4>;l*GwCyLRZ8!H}zL84<O2srIYKbinnwmpL9I@Y^XJ1PAmU{3#|KL=TlnFHJU3n>ywlL|wV%wXj
h-0|n^M*bR;duQ1_Zv!p=&?8JH>y!L1sI#;a5;CF;DOfJW47))%5z^5x2(`Uo)S;E4&J}qrM{$_X#y@lQm<3gt9@*c{1Jki9&MNW
S1<uc&VY)htd<@(*_kZE#|fBES%F3U%q{7>^}=I3#tmmoXq`_iGM}tdUttPdOk7|XtoYwfAHZ|Mjbm`Q9&}(YFzMOc_GmLgqmmz}
d7QyK(x+i+yyDun)NG}Mv0zo9wSRf4P&9Iz&1vjV%n+?5Wxnol9Dy|km1vwastpSb7otd9v}z{GzG`Tumd}@>p}WinmI3#+6%#Et
^Z@51Cv$!lDu@o$K*+qs*W4Zyf#2(=dRZQhCvR&zgIEKnRC@2IDzM2O4cZ7n`$Hb_PXAvwoJ9ZvUTunhI=x1DOYboWj6*AS><U4D
N+^%65=H1V-A5~JoFP*N3^#DGFA4jRcba0`I0AA>QBTYAgTH_5e8CR7<sl#33l+1wP;ZFHYi9>WKk^YylQ*;UFN$fbRr(we#lP#f
X9#clUTg4ErO8AoTE=mnd16v)gxIMF{=i8z(M{Yz=IFt)H#p43AK`P{e&pB!WrG5_cwvZQ4ADv{t^-YiC1a1^N-}Co2Y4>urr4eh
0M=RJ+UYOs;}Ao0X*jouVco^*f}57cr_pb`WTO=fVYL)0;L@&68#?o!BdFx2{_Mc{_M!hWf`H2B0j7A`Bj~gG0~-mzgO8Y2Xqgo!
uC@+<0Buhmfpj~NbRcv1V7On*Bk5O?yoPo0{XXpFycBM7{xwWJVG{XwJXu801P2<gmUYRit+@y0cg;q^F%aaylZX`J%@o3xPNf9x
GV9!6p;m64VUKwPiF?=BzR7Iku#EC46iCj-MP?i#Is=c%R=s}Tgwoe^xz7(Nb?90U(AnPEKkXansmWx3)}Kc@=P}uX@R8VEEw~(d
d%nLni8*}8tW@op=ivk_E9`gA7|x%lk?0KY^5AX>&;oo*{c~kC!113qmwq*VcNR|kz{#htwzDVsxfX5LU_)Wg;WLsDi07{@o#F<V
ktm2Wkjn_3(EQ~VDD<qyf%05e7FrL5#oB%6S$j%(+5oElf0fTeYc+uczI>-uN*zd7&N}8r*a8PC)I0R(c)M&x6*_vwMvHYpyLM~+
_c_n*v{aOC`}ONhI;(<*MDOaa?lP#^ranAA?Gwp_h~`->YS(sdp(0O|uV=MVPto<cZz#s%TyNxbB^M;d=var6X8MV)IU4JMjX0M>
w+w@oi_{FT;@=pQd%X(?RQ)_c2a2Hbmi+*#On*bSV-I1Vo}?^SuerVWZXBv;CPvJ#=D<7)UNS3D?c#X0ls+;#KfSwkf+7CPo?`X(
2V}`TnNQYb8$TIQvy}i>X3xmEQ8G2|X9pIkcaXRSt<mt_NWp_oZYC716OnUb0|N>N`{h*T(Cm^dP!xvl`&znMg7lz6@g8+cqvS-+
qP%52Rny~GGt+w3Et|&sjM21MS74#g1;(0KVi*tBBZJuFbe!aC%%;@CVU7ka$1a8ka_E<G%~YjIuy5>NEPPZe2$o=6^uQ1A)NuH{
p8To;25l|c`Um(Z<Mn`F&{%w=L;%?Z)MrDso>ip=haB&Ut-r=!|EZi*J46LESLmj`c_BK*!&>#zU*2}CaG`Mg&vrrSRU1Ywl4WgG
e2&aHk+>G;UC%6r##&gJFX_%mOWaD;Cg_w%{?_HFPFi^Go5hEqkHnR4{6lPEN+@7UEqUhG9#ash87o&BAA2(+@ttcFk#E=1#+p<9
es(VRfNrfB0m>*k`G)QQ!oSP3FVGatER$toe;xV~YL%Eb1_n~eV~7IL{Nk`o_tXTu-Ik>!pQl+X|1|7%7O}&l7j*vjUNg-(-l{02
Ps~`uV7<d4DHEgm?C3PLzqvVgQ9HLS8J&l4$6=nC!N5_U)QB|7cn|$e??p>X!k&mGpyj2k<J#aTtfcmKD&L(NTJ2UE+}3Sp=qUVr
D5qQ!d(?gL4GHKo=X0euPuizZ`--a7_)ee{MO#d5DVN6h(G?d>>lyUj{!Ds8X{j-<sT7(b@XUOfLaPCmEEofCs-MMkhzQy_eam+?
@a<1xdt{Xty9aJEJ4Xb99vHNf)?WkkPN9w`PA~4xg{`fIit{Kds&V$N38?5#h_OY`go)#o8+O3`T$;b5(`Wp#8EE~`(RsD!UwJqU
gZArmUJ#iKH=x8-#JQ%WkLDc%Z11N74*DDZXVpq>#LUd2g0cLma?s}9X3rw_)AGvpVlu^EXl1DR2QC~K{69JRMCXrALFT{s6D=97
b;_NNI0+-L!?nh(J^j4h85fT#?cY8|^ICHt0bDRZH4+11V=R9SZR87z;9el4>U@x}5zM`4wGm@b=e7!!(1JC-L@maHoC79R*id}E
<u1HfLh)5KiZfHhxnmx$PrV%_G;JIh)jf}@Uh=$Ksyr)Vs1R}|LbAJq1+Vst&TXIMN^OQ2)d9+bFm$=dNbX${95U9K;*!^!L%LP9
D)0K@{1HR?c%r|kL+JqmnLPd43@wy6Kng5uxK?PE@H$Lx-@7F$_it7~{9749HF1VPU>cxPaOnh%4tSTWIijV&C5G6crBImL4sX0v
TX{$Y3jJSiY9&&${6$u=DT3<fj5;JpIkKO^WRaLI7F~IM>&=7LEhf;Xv-WiN7^cb~VE0gum<bQslcbS^SRf{M*zN-Y*}yd|58%P8
xQT57*e<K_>_9}fqzSNEbyT+z{y-{jq{w}QuuFKPs{c=jug5!}dYf2(eF|!D;rzQvsMN`?T?6zF$FvkRRhW%F(p8^w3`09mO4w!e
ZkZ(^OvJ_*fyD87+wMVT7Sh~q_x>GOM|IF>R2Mc|y8vG@rReFzB?c$4tNu|L!H34<hu_c|Tyoe_IyNMEQV!r!?NLP<A^De*reQn0
FYBW<dEGYf<cq0pP%M2Wird15_o}i@3v{IY%@5}1)=)-l^_WsK-XJD(FFBNozWaexqC?IrG(vA1!c%zEZztM$^+^BvbF;H==Fh#;
bT|K-k0EF{`9xGj*&h&I?UKRXl_Iz>T!>XQift0L_xmic0opAHrElihAr@6`he6q#Z|((mL6}Sh!xgi$ZZ^$8h@Z%013OD#6Mmww
gD7{iJrrz5OO=&v?Boz*4IK%_5X{hF0T%HTj3Ml%j~!w@!dt2V^qV`UIg78j1XV+l6BIRb;1Ha8+6y8;1VajICr2kK1^>UM79TWc
DI2oz;g80YlExDAULND-TJHfUPq+L2{<4P}$U~~5aIu(toZ1ebNJ^WUgQdqy0qZIb!B-WW1YcijzZ(yUkF`4CZqq!P6m-G|Of2{J
^z~P^{eIrP6ig~8nc-=>qs(%XSGR4jL3WGr3dOCB@p@g<9)IJmh#$agIjGoxa~c^EBazKGkQfw$apf>kG-UTALKDHC!FYKF3tn)3
?A3=%Qieo1k;yr5_2&~AE~B*{Z?%epr}qbDSK<oh5F|a263Zqi5LFOTqYAg|`k9m>4xaFzfe+AwF@xNQb-utKqj_RbA_`OO;)l2&
>*@VzKT#rN*uE9CHRY;bEalt>0B%pKLAnhbrk#il@Z`-uc1FYY`_S-YloFgsP7&)=i5fdGGhPB9qED$E<<HfHmU5B^cpT(NNHY<X
(AZxAFA$b1Ys}>INP<=^Z+Sc>dQNjVLLI;tuW^l~&5CIsBWOE9hePdsJdJG80;GRkNF&XoIV7>3MfcBchfo8&;NMo`oysl6JrXSC
xKVL+VXO#&DeisnObs;wG0mK8z}Bapk{0%AGdo+Sm#~@+XKWZ*62gK>Q`>-f-mwX2UyPc4O+*Jg^ae5%>Jd;+U8;dkm;MXyF=9@+
ax%qr1gA>h!lK=UV~6JtRn-;jEk_9IMmWgK=02{oX(1L<I~uYWqp7{l*Kw(5u26sRjJK&Q;LDbLRi$eP7T0df4pB(|O@0-cm>KpJ
NGwi^U7ExB7d%mEmBrn6?rXFT#6jjgMH^*kdEkXqlvnIW>9?w0F$(tH+=j9g3y#Hk)0}Ui(f?1it91u6-)IeWl`@^PoI@`{^`La=
6g{Ghq1Tb}2iT1(>AVZ^x1{t4_8%OrSO3NA|I|eWE?KF%b?FIE;{o7<$>Bwm&o8e}<n;L~?3QFta_Xz&yn@r4TnXVW&~gh*-(1Vi
FYz~}2~ooqx2wL$!*~UH6U2j3Qez@~@ddME-K>Y`iJqJMteK;&c^*nbmXi!u7ae*(HXu67q@)r;szCqBPug|V{m>E<ACif6wG!J2
aS31pY{5wcC0ay`rLFLY_W$f#aP}tIWz`!h8CaF&Tj_Y77gctUW($cyN~SItHQk>q#2sWSvW<7gu*rNH4k_nhs0VSbu;L34`jm>W
-@*bB{yJ5oe$y=$`wOl1WA`zKIlSa-)T|jowHM?}8ve-nRB8WN#3ZZ~HPd5M6B+9{0hzN`a-u|>I;#Z09kzjXM{)0EUf`ufd?S<%
F>Nr&XH%*fx)%^u(MA++IwC0Yt8#+2@hJbkX=g5A11S?>VcXbC&9`>Ov%)`}&M^CAmdzn+z9{-A1eRPKbeR;$Exdt#cy02bWh;U?
jO1&{2!l0!V4+RU{_|b>sX&&kV(JW<G!Y*y>r$di!E@F5)7|x|FC<Y@4E#A5;L!FmR&SAlt#d8g8wzYcC$LN2Qa$c6l|?Zf?dnV<
q6U?@RM<Q2S`~7AQvYqcePJa@FHZ7o$0eF=S>y!X?j9%FnP(8kZ3htc7}7f>Iv1CPz(J8DaD7CI8NY?-5h&q4QFrl5KpAc`m*%n`
=Idsb)knJ~TXWOawwx{pX9dH$JP9IyhGFDdM5GtA9?IaBOiu9o+X#i2cS~V2e2LK6=}$znp@u2d4Zl}q)N~ekcd|GXX{!f@vEn=Y
i$U=XVK)XGkQ0R4%baR(s(R*8Tl<do;cS@-NbnyTXfM4K6m`bRluWG(zC>p|>di&7$R-p`Bje}a4h(xG%?!kSrePqc`cykF)~KGW
3oEtpz#(=0(P$t8!?X*{Gr?!mgWbdS#pv3IpvQv5ht?PTL|9T*m_lJ&WHae!bmH68qIsmu_hrmr<=F}$r8r2Z;^N<L)P{i@#~*-k
C1^M3ga!BwHagO5FM#sOX|8kAaCwG#N)X@30o+%4{BNU<#GSHH7PXkCkrn`dOHtcmLRtxGGoTnV`&SghCR^KY)=gv?e7LPKDW40b
JH;xU$iOlRJu~f00wNobn$CxPmkM>HL3<V|EU8RHuBH|Iq6{>Mk(iJ(Wg<@f+Vu*t&D@AQ@oIIxOGR;H$6UR{_zY^(-szC!SSTcr
aujz#qbmV3FgFM0ze{g;1FIFAohzgYAtx~eCf-QX^Ff1In%$_`SKBTU;9aF$28>48trx;(85EIU&QO2iE~cGesVHmL03l7IY{6;1
Ydx%8cy*W76Nqwtge*Bp4oepq=ULhETgnvaXi^*{5{)KJsN3b2%)!c(@Qd7-|7NTdJ!_<?(N-(z!&ud!iE)U@@fDCOM&Se~!ZDD{
;N$U)8aYZDW1;R_Udj$z83eIMv4;EXpM^boovq2)O%>m<+1@)w`9p{AwtNMISP_BRX-mC)f=E;McXV#*=+zAjWVs4mN=l#kXGnh(
91ZK{?Nv0VFdi?tjnY{58x1a@DPcMqvRwsb<bIfd6lN^)BTqixP2dIdCC%W~+8Xx`eR?|o)*G9Q%zvJLz13C#gcpMJIV&=g<2Tny
Y`VXyUGuSv(E%S<_C1t9EWw^25F8NI?|AQT+HKUkB4TzTgN@nw;Oof&b5MviM`6s~LNNy(q+v$FSNLD!0l&y#dFqoE19i0j=J;@N
!HooA&)CwC2!r?rS71CGL{pWB3Y3r*L^!cNw~;X{l>J{@st;@F%VDU(g%knk+k{VDA9})zp$X&VMd88tKUJ-4mvIa8HS7wiTI)yz
A)PIyV20P5^r7yBX(%NRKbbl<6<u_%=8}^R9b)G#7Qy$EOzU@^ef-~(wr$2APKTRNffb;?>?mKyHc;aL$adsFO@jE<iwjdmG?#1{
UmO1yDB_o1swd;uS)u!L)-gL9*O9red_?F5*6lM5S+8{KVqk|`7cX-k21auXHKUfIm99)zfsV&UkTrMar8RNEB@mHdLv+m%i*#fP
To*~VG(==eS=LArAI>wWro+_AA$ug`Xwi#T!Q2xS^kZVQPQTe3c)*%WGk%aqIf@^tBX8vZr4jEW3ZawTExCQ`V9V3BSam?VPE`7-
wn*E(s%x0GdH-c}fJ+_vm{F#kL<ya?AWxi%yoe<TwCWH5bqt0|v9o;2Bt|Xc`J=0}PBhCLC|mPlmYSSlLZs|lBCF0LYzt;u@NKUk
b=uwN!vL)Og&aty)jLc?;dn5Uq<qP1{%J!pAGW41TgTg<+uU<xCI}h8n-13sTXW!!kvVweA$|8Vj|%C^93sw||DsOyauA0CB=Ko3
3Zbe>NQTv`Wr5MCYcDwBC6(-t*7QXDDKfIr)tZNy+mw(O4J7$gw{+~vM%ag;J}@WYhn)0cXjP%oR1CSlza_=`$!{HhYOCR%{AM&R
#ej)w(iS$m1KgJDNwjsFnOg<asm0|^k)L-1yiHdVvPiwctew7vF!BOtBm&bq4aaP8Kviq5z?#xaoCL6ulX6Er;45M}v}>+h4<7tz
9GerSO^A9*8Vgu|2J|s@=K9)Uk-sfHcw%F(<v00q&v?czM%C=eK;{MsvV>iNwp?A(;(ol^T&6k(WRsMW4+a_noe4kFc(me0&v|ID
2`s={IYa`ZhCPHxPMKuJ&<GY5)^2w%*Kxtn;C80<3@};4YSh5&;D7#2K$+v6HW}GFWbyGyWgF#R=PhI}MI2wT+=?xdBF~IUU2^vk
=_+yHm5~P(EFBJ933ade)GsZ}s4)%ArcvP0pANctkJv9e3SPV$om$Yt9(gmcM}-2Te+$NMm!o5%?Vli;D_tno8IK}Q-0tPYXHKn>
c-3DCG?CY>spb|acR-nXZ04Q>W)avZ9LvojKTD;xu?NOI=-o5S@tSMXnwp3v1DPWRmnETmChS3+fFoe>au<q3pGhmoYop0Zt60nY
u&=&xkY?Uq=J-xt@Atd<(#oN=0V)yQ`^Tcuw;%^%Drz$hEZEH-C{S%y(TOPaqtl=ks;iJlr{~M2lVaOd%ZDX&oLK0Xp3VpYa@TXL
2j~=4Gtfq$!IdTHEZdNy%U$Z*wgM{Xis^`{upJ}DlEExPSA)gSOChEz>QjVuL7Yoi>ck#B4QuT>)0b^MopAQ{Otpv$qgt^WB6vK~
dIA2~6tR*<B`PJy2K6L)L%z*Kx{LtLhd}zN3i_=zxqT3BTD7H-sz5hvQS$?Vx77@eD0gd{mRn})kCTy`5B@a5n%==UQ^IV>%3nfC
&^69#?1I<aK0gZW9+<o+R-f#$O5)$^_3J2x=UDj1J*aIrm3!%R-IM{<YLtOh=Mwz2A9cSynKx}x{LN|{ZSS;A+?4FS{B^J1&RW&6
aT6Pk1lPR6xKR)&UFg;`_)9#&M}OJi7neW)xdkTp7>%;fLgt`@(l`#L_nljASM`hs*f+-XOe>})odcy+!6qb`(VYi<A*c^B-G?Q#
#Tg4a>BaiHRy=7F3o7yfrYi@W?14w}FT$d#j>PHxh}U$TXe}_6;$b*f1#jHI8%ohiNtK`*Hg^odU|DOdL<#e?PXf_G0c7XM-oqe6
5c??OidVwW`VGGq;R0>+?`@YzB{93wS8TCfc5j@qcSRXmFD6)LP+fRf`4$BBb+o`4Tf@MAa2mHgtP{@^Yah4Znv#5ajSPlxxc_r!
w#EN2E+R;uRR4p!K8X`!)*IJ5m2#IyS0D_yNR(DyClAif4(-7|B5-q;Co2f;Avj^q02^SC6)RwrahUc_uh=ZTwYBfMqS?j6Pta5>
ilQOV?u;@2vR$AAgUWuk0*lzYevmq%!!8>tNB^DY`1|9{FUc#PwxFg@TCTolkeUyI4Etl8+DrkPuCl)qtS?4!6>1aoL^E^8X(i{s
I%O<GUDr;%>whin9hctwuWwvra;t%W`28#OLBo>(L&s6dBYDe2qD3)@`=*vzJeqKedM)&OSpqgPd?4;}l>e+QJ6gvKh|}(k<$d(^
mK7o$6XL;A=uMTT#kd$T!Z5jaO16t8Th)3|Pe-q4_v-Nm**FUJ``{qQ@379%<EkR@USnKLUy=XYm5g*?1s=<Aqvvz(A@rTDuxN+F
Xxd#I{6T0_vCVQOUxt|?QrX1<Z~Ut-F^ma>+>m;!{s0R+ZXH8P*4b!zRorEbh}tg@mu82!g{L-)PbW+HzTo;AySml-97~+xJhY9l
uH=`wC0qy9DRf<)<iwUxuvG6epLT^4AOlpTkGs@=ZS73Mus`;F7cY6>hdS<^XfM%E&;#7j0+bP(Sorf+9^8KC`RR|{c-6WMn4Xeu
H-EM|m>ZF&9TqY$hh)BpxirdN|86z*;QHT%puKi*2DkG_dwVaTh=l*9k#^)tw@>}i2!NwyzSEuURIkMHFI7u^rutJCthprz2W;|}
B`Szt(-Lx*#)}?4UP1oDOYIw$f*_2p7P~q?BThzx(d3YiHvy!S(NlAEub@TpQk96cZ-H@P5I1qD`f!M%Hnn%ZHCK_T+KHbi3yst|
vv*oQ1Ag4JSkQ%oX%!^^bW%=|Tl8c`$gbH%X*H0YU|+}b2^0fP$I>vf2;2U&9(IAhEU$=MZmg<}3@-z#-9a_+kt7G@K*5A;IQ9Pe
4S8Rx^`87*=S%w`Y(w+vMV_r$%hfH}jUQF_h(1LTcPxxr|HN_`=D0vR1B$0rTV!;`m*TM8{OE!AQwA{#b4u>S#B*D?5Nkiv{4s%Y
R@y=F0*2@}z{~{kEKhCCkRU*P`_{avUB^n%%RgdKL}IMSZ4U*H<}9#Cwme8yEv&ZhNqtwDLt9jR%uh-ekZa#$TGp&5nXs8Q()yiY
O43CXd3PeJA5tv}A+<H$Ak%03@`x=H5F4ULQqKaRbV%;sMpTT`#tWv7ya)WCV9HQdXQlPc|LWLrVE!G4Xf%lG#is7TOF#A28d>;(
yjUzMgIIxWS{ApwY^n~98V-5Ks2AS#AB2yPsql-^0X9xZm!*zj^)$duxSo-^cp3#`^NdR5@%D6fwVXW#0O4WfV7)X8m~iw)p4N*>
2>Z{^#Td-4y|jd4JAJt>3$;2^J!=(pf1jeZnMocRpFHW(ovHYZyiTL;Q+aVw<w<<8z;2r?lzZbfXk9@s^@UC6VKNyMTCp8I|3>P0
^f|`kMA3iNb$w0xuY5gRG5*(Xtr)&HS`a)HiWkQCbY;PrvSir={8$f;C=ompLp7{!Y{`RrRzIIFv>Bu3C29OCq*#B%!&o>=bk(?t
^F(wxBK~5_G%jA2K}uWl5Tr$4Ev+<YoQJ#bXFJ>|I&oX;1T~r3oyPxYQmHMSyF>*|KMM4%Bb07@n}@&B(qiy&zGZu{z-~2WoYfH~
txgmreq1379@`{+_VtvjT^nnYdO-1&B`&tab6@Hne9Q1bWp)t@yjcv=*M_Wa0^tz&V4c|1SsPkc)og1qJ2!Wuv7qBy<mS1HHKAuX
<2kHWWAhm2A~*C&NXloW(%!qGWuSD9GwN;nlu(0|<xAH~x)+PB^I(%i2Sa$BRAyf!+O}{?STYEZg*=A8HjkvOsZh0nyOhY*>i0qq
ae#L5{)zccpHQnP!zpT-i_xT&>K=VXvO;lAG*Te5*{uf~v&tvybx(Li-~6qBj-IxQg+8m8P;GWKo%U8=2LetG8~SY>y6O6|;fcP!
>j~A}4#;J=g^^yh+;rAgl50Ci1iEXk@zB%7`CAsbgCI8&2cR{kCI0XE$sa8TT|I$pcVttxD5}OVd>XMbC_ZbfmZMp`>8XM<&)hOC
oc(5!!VWBtv~D}%739C3m#5<6Z{&6&(AWWx{JRr8;|B~Dj8}c)&|{c($}n@tO2zZvb^4H1+Bu#DhB_BgWSFo-T9Fg*qx|!nJwfsl
2W*pi_Xl2jECcVrsCsTDEuo#h-2(k@Ut_~02z;oSX&Ja#E?6W2p&b_amK^`mji8f&^0$o!wENETiESM_tnTrmXT7>`dC^)g5U~Bp
7HBc{oI6vocq})n!Z?{V4My140JJZ)TO#p#(?-5*(N8_9n#w3!!9&=KF|{SLSg$1P)a=?KXnj6D%m6(wGCkzOivqW8Om`=A9gh&^
+n1xXDy$%*hCOiB5~FuhrTW1M8^R7l;IfHzqpes4lroi~1B&mda%RotfS~M8XpFO%pweMfGr`>|Ef!?NxCG7$LCW)NhjHaPL*el;
!v__1j#4i2Hsug@a6VtSDpDt*QnCu-?=XxqAcdU3(5>N4i(*sks^49^?*iljT?L(tQeg48t)$?b9|Hldow_vIH+n>_VhvI*ogl`P
RkjE(!|o*4s1Uj&C%>@63IKtF(9f}e2J5KAthH6GX_A#4&>6X(<)d$iszHp}MW7UmzUg-_wsJcP@i4B6B6N*vS8=IM{Yl@C)AYeg
rr&*2qGjc?RFm8(0uJMG4x_7nc@tN*uT39Izu>MICSB8Nam;^tfr1|G2%jEhK{By%`AScC&nBF)Ti0E%L<<-*a41x6fo;Xr=3Ujb
;0QfbwF`BmSXsI#H{&={I)(*KBKoP&8=Tw3uSz32shjU<+KK&)u*P44F<~XELyOk()^Hk5Qlml*X8|d+(eJCDJJ+B1nRO%3@x0Se
j})IHy<L;DXU?`0TZzqaBcXF=T>Kbg?x|9s3Wk<xD{Ab#=!6kWf(9g53n$$S$Bc^(-oQah57A29r}%aL6;Jl)B07ykw3*lTa>EHv
r52i@NdFx#`Xo$inOBZ<IJxgH)!X;wZ*n~<ar;w{Y8huOz;Gqf;S58%gp1^LERQC?9gJqboU0wFV{g#lyRkA6JA#R7kW=sz?q9B>
r46z$91S<G(J5LetnA%XiY{<q<-xEhoa)@ocko^h;wp$nX4p)Hr$$W$@*9@Ra^?<z=v>PUIvgxvyYCH>1~}HsTYG$8MA1Eo&oo-<
1r<C&Ggv)*WL>QqW)u-iI8w-Iq<na0m;N{7p8}|*MZUYHjA~{actb@lJ%*Tn>@>(a$;)Vvz6)M2PuT>?L40ne4m<^-S6mCtcQnPx
Gv<n)Q4xL#zQVE12*~f@tYr+4Y(z+PKjbVw&Y&k%qWAJj6;$XnK6WF;x#V~OPbZ@-)S8@)L07d=Clk-m*K+l6Q!iTWu2@E}g!1RU
`K|Qzx)Fb1L;QVI0@JLOm?K{@fyOHNFl{1+i(hp=7sg-+<A9?<hQUNyW~Iqb%w4q~>jBpH>~d%a7Q1Yz${mIChZxUFkPf026VQph
*7DFEKXU@xt5;S!+sFA2uPl5KgE=J1!&lb!60UjOUzPx6&CjshXxL&B+uzEZ>%Byt<4o}8j*10PbfT=ID4)`*y?JmRc*UmO*50b=
+&#kyk3<Ah3MQ|#SNn1Rf5>wEq0>p84B`*bq<p|;Wi|W(Aiyz}9<-dw7Hbp8IoT7~VJi8JfKt7fsV32DS2OL_RD6ZcEP6FY*{S8?
!f8-)5Ei(|f?s^W#Mz3qb#q&yVZr>`wj`lngcg*7HyY%Nsp7n!%CC_$j8nuZGCAVrop1p{(;bhfvC)Ib&8A>}P=2d6HH&8q#P>N5
e-UATtB3Uz&+41=^~HDRljNbPv?xqa5hY}CG^<(zoiyYBJF&2`DtE3@OQxZVg8)qORyUd+5>l#GrO>W08eEwaO)LyC&XE~9C3z+}
<Fn_Apcdm<Wh#!Wt7sJSryv@yNlwXRD(@ue3~2k*2@1fXU*!a_y8wy@27GPc<cI@OTKHzw*|hR-#Y=?&%eR2K5pH>WY~n9#aUddi
65ky<Xn05%2~P+IAn0tZW6&-0EuaSZ@AR0?DlxBXhH~=lwp$(*?osv=L7!wB7f<mk{yf-a?<<qtKmT>51kMD;Qki?slAYCCz3$>B
5fWz9{RxlkU39y=Uz&2q(2Njt287)DbR<Fis2~5O@#dLCTUrN;M<nV}fdEiQ&EzcqU?(j`QOUz|eTM>p(PQY=Ixh%)In{W@{#J!1
^*e2iZw7cX04I8|=J)+)CspC82|}Al4#qHYt@R)Fnw`)V9?|@r>j;(+K8-4!sR_|e569;w@PZ3IcZKL5=BZnii9%SeZRwegi(Zqr
pYAJu!9%!1T*~{eaf2<gFk$Wgbk_-e_es}TP0hMm^p2$SVS!+MR6rmsbA3dG(2t|yx|PElsn(;SAo(MOM~-fdCIi%zLgs!BRK4`h
Kb;Eo@~D-+10v?~HP850su>^GCL-!D^iEFA5j8!^&}2xMWg>Bcb_%1s=WM|oE0*gw2~?~qlE!STUWv9QT4-jY7UW9CwyZjit)?ks
DF?TvO`C-A?#pO*Ncn+e3y0$XN%me(R|oNYFJ3?Jf&`i#-ZY4BKIyY*251DG0g_MfL(z=$;WBa8>%kw25<I;MI!uYnnvcjD$tl3O
uL+1_dDNa!EY1OlXZ99`frTsDMjj4Fb;bXN2=3@1lO*izKx;$g`vjH2lT}*PK+iN)dtJUxjfsNmb?v6p9}RD#W<6l0NN38dg-9me
zES%%dGMe^gwCjFL5-4<R$1ujdGhRQcp$kBo=<<<=q@_V0B%bXwpT~2fgtv8%r@qZlE)tBc;qte;V-n+YMDX}Sm}NF7ZtpidEu*@
J%X0^>f2l8;{n+bA0=@<IH(DDj7y)0#93!xF?mD(a6d<|M4Ja`?OF11DC|~f=v$WB8M3QD1ZI{ePd#8Ym5I5BF(J?ByguJWFU1#c
A>e2v54wQvIy3%pDC1c(K$*SUE}I0&Kx}>BTx*5||AR|DA+KDv6WE~j=~B2TzSR1Mwje=;<@*lXEYQ(=zkET$x4g&+ki5k+18?Ju
0YabG_>eH@mH%v{zzg?e*(NXO2q*tbDgMs(vG>XNy@EJ2H@bf}3GfaE;20AWF*anCwR1`2s|;{Q<$EHqT}bLiwCf{+$55%GrFcEr
Xw;?9n)7l4=GAklA+L)%73kc8=#TUJAVJg>-A$cPK%8q<h}>yQh376vm+zy!oK-P*<jt1JeBg%`j9N7o{1Z_b0S4>x4Q=8DJMNR%
_M^LH2@SJgE*u_f=v>;=eoX4&HnGc5gIHHkbTs@(?>CMpE1}=KI+?E!F-HqNl^VrYUH?wna{lHt&I3#U#VyPn$?IkJ^uIQRJUBh@
+)^vNf#IM<#otcsbJkqfT*iNbm^rlNAp|^+@kIMO*zs$?pv-HHA1g?k`9MdwK52UOwU>!b=7s+YF_s!r!2{mRjQ_s+2fCHrJ;k)-
w_31`|Gcs+{yJ7%FM;W-I4;YdnOx}?F6k|X9p;u9s0Ahd^U%YL3@&{4W23K@YBvOU=D{=3Qr6GzO{Zogx0%DjWxF06$|M-^3q;PZ
QTFStYb)Nn$zP_Ib~eFvMt+&&Fk}|akvz_`9g8k06r1JeayQDluOY+24h^TBvh+<=qL=E1MJkt@+sAQ4tR$uGV8qL$=Llb<jMOvd
s%*6m`TwZGIKLJG(Wtf4yLD!okhcq}k1qNysIl^dlY}Q1_bJoOh<fQVvvX0LhW}Tqp5Cbu-eTn!Fb<MZJ06BXHDa6aB=eC=JI(Z2
xS<LB&tea}W7ygh^_AOJlT1ufrv<Fp^XU)Jt5U1B$_B0Vaz2{`ri1@kapyY#CS%uGQytGe1}8nL(bVK8;-}2{1s^f38BPcQe9K%b
LUV^J%b&rDgrAz7QzM?+U*U%v&ae<(Cfx*8y>$Cv&sljvI4n~wXWQiGa34FlbUkGZd+isi1g1xQ_v`#@XzckABd|E{Sce30z3ZPq
-!|#|D95wK_7%AB{%cpitf4>`v6sI)qkz9Fix+1o)%wzt64xbPzC2e}krq0U5H4E{kEOoRysBczN(BI-CuuT3&kPpk>nf|QCaedf
Fezl)UB2h^=9Khkka+}b!MFH&mxA!NtcoPE1c0cPHst^f9QV#BLtd@q6g93=oSzLN@_i7YmbRkzpvFzh(4558AvpbA5@f&IpEB6a
y&i0_66wGs<<vMVwbnJ1i=JKSoDQhTem~rP-$#49sZb10PQ`sQZ-7a>q?({({0F`;2!*R_B)GdwNaJqlT+(zwpi%&(H?P&%8%SlU
JZ<SdJYh`j*IW8uFGsX9Up5J@7FO~hNHE3#X}VyamJCT+j0;W;BmmZ2hncR68DBn=hMxiN77i_5rbBNE5<T}M!2u4=(%k{oxyYHu
%Xj&E)byqL->!AH@d<IP5K7u5AfmUsHqcR^LO{oRvswmyjNfhb%iRA~A%NXG9L18E5d8>syedL@SGL%n7Xw{=%@2{}YjchGL$JgC
BHRvN$;9n?D**k6(nKl(hE7av%<1a+e)I(>_?!zu6#oGaHYw!WQS?&fB@?5<BgDb*M+z~;Pgv%E)9{oDj4XCO1(_VtiXqITO#gmy
f^;vJEws?0^RK4CjQerpXjd@)Y+jkB9a(1^hD0F@{nvNn*p=J*_S@&^N=MwgQHM5&g7Hxwr0AaOw+*BOIUO^9LdhayMOC+Y1c2De
PIDq7I>WUjzcCfb_X8ic!6Jf`jer9n{f5V^vfxjtLajb~`vV~80Ty>gGQP`HvNhr9<@oB!s1?fP7nnogfXLhNgk&mO9wj4oV)sZi
ft82;ix~i4zwouE<!Q3AC(lJke>wK<y6r~#&4+wFYH`2epBypiiq-j17uMxms|Vzg+?V8kM$E<**WdJZP4$8x*-nE1B^eW0t06gs
vH`6+Ie7E2x|&2&`0l;dvMJOFtqj2Qfaj#(K>k%avY^;p;6$R;v#uZd5FK^#VpIaQcN1b!@q>*IphR+a4L%KomO*4_nd<-J87vPp
S-oQcg6cmgp@X-o#$&Q~D}v91{8nkJ{}*YHowb&`)7FN^Pz1(2+nHW%nQb%cs!i9ExxOxoOWSS@pRVydm6=DNXxo|dep&S6UseQ}
qp)CL@YnL%o49mYOHWteB_zuW>2#<%evcQ=kG0F3pyyJ^a+48V+^ii9h+L^cO_}Ss`1F^JO9m-Toq!V!PO*Lt(-CC!qe<S!WJ+a`
rul6pl*e&lu;Y2hvRiq(-H&<{KE_x6FposToAnfye}DjyQ|2Mqs3g<o9K?aLxqg@V;gg0DN|$A7xIDHK7y>%F=U6<~7&d*KDD0<$
gz|B?1cDGTV0hYLE>b}o;cRUIY_|x3n)8wag7%o#a}(KcLG0%98$*vz2iSN}Xx<CYvqMRgvTA)xLE%%ugu-7kOPX|cok*+@epY%h
g4V<&aMA4p2K;D;GC-7<>A3&vc_3Es4>Az`S7KZ9I>-9PM*i%Q(omo={o^zO2@hqo?Dg*_LiSMRwus+cO)aRjir!@yq<p_Ma6mIh
GextN(`_*mj|ae)1$~F$%G$-`hZY6xfD58auZ-?j*VN)|WW!vPAAR?Z0&-|hD6@rTLSMBX&{Ex)c3G)+E$lS2Y5v>qZ5w(J=q`f#
X2vFknN_p<YHayQkX0$a1MievyZsIqDq_!xiXB~7v=lO351cQMJR8G*9_X`wUTeuqX`+Le_)A81MR^Dwn@|@F@K7958q<z>%{cI$
a~G-U*^A@FOfAZ8v27Z{gAWNxWze}x6(paib1Hb}yVIyfPIbS7F&0e3HP{!JF+@`7>?|y2MBPu5PS}Nf%H6<=hgu~P00MWXU37Ci
YKdeEa1L6sWTJ?tgNq#!)5QuTCg-6Sj5?KGa3K7ho`Z(ATxWa$NABu@{FoXXd7)+^fgZ{_W;2o1=zH%_L~mrLi%vx_y1BSkdbaX*
qstw6Uj#;oGvh4|B`>=ftJLezH$0kuMGWh4Bq8@MH&NUQoMYwS`IqZ_)VjMt^o|kjU!wBiL;J3n?ec#oiXjE!znF07PPVpo6^Vb2
I$9yIy-27=2>eUX<wRJ3s>g&)hOGA@_Y{$Sn0%8qv@=OP&2v2kW3xXSar64-q4yhAM6@x#Vb?=l8@h;y!{m{X3%F`j2sqX=Ye)sY
57$CJ_lTmwx?%^EMqykDMweXu`!Mi5Dr@sh2KmM2zYQ0)oYwI`aV!GTfUZUbiu)5o(mv<bg-H*d6q;_|<|=Q_tLYnC!C+D5jAXDH
q$H)9GiD~L{&ud#01CU~wI!l5?+Qi$*?v5t6@>2f=r`EL2D-Hn2N<062X`-NRQ1(0!dAJQI8at`sun6SJ`18G<(f>@(VEtkcVeK-
6&nKTd^}TbkRmyxgP~#*VCkNU>!ReD(Z&YoL(PB(r(A0CbCZDk&#p_`#d`K-`64##Q*atDjR<gDQ$ICtO|X49I^<#GJk@(##d3o*
pvHzGKt<%_X9cyLxyqt4{|(#0uQS(PTRsS8;#n}N*{11o8+Lru0rNkM&s=+57awvN_~|I1&2wnJKagLXWfbRQ0^v`IRqO&!Y61D{
jfP7xy@_=^k`f0d))PPYP;3=l9<h&|K?;#k6T0XbHa0;BK3-(uv+5yq0RI;~&%WAPtzFLWe8*TOu|w<?b#)O*o_XnlgN1`s7e8I`
dGRyEY4^ky9aOt`Agv8Gu?|to%$-6BCxf9vc1R^=Aky{^RSeV*FGvZ=>QowGUUdHS4asub?*21he1bzNqFRsb(X$Z}5TE^ohU66U
w4!5w39V}#qUNqU3TYV|)a}LB5YT4|Kahydy}*Oe1u%|j@7p+Y)h8LS@nwycgh$3b7(=X&Qx^-KA`shpvBBG4*GKPbNCo2B&#NN?
@eeudp<bN$mlC|TjR(W{^X{F-zT$F!bzZD@_N&}Q#3RzOXxJR@FBT#e0)eeAVqmW+;pepqDQ1oCWEX+iG}S$)^O9>N$a<@%mN0)m
n93{|tG)?$yz%2C4=|{&Aiz2UC_|F8TqaJ_Z9{)Si53PjwpSa6o*fYP#EDQVR*!)H;=a3IlGcGKNEn{b&J<BOuI$_$23kjsw4%(}
wQmV!Ln$U*RmxX(>L*0ZHpUOS5(*1gv{Oadh1RxQA(q5*uGKAbVhiV;-YM5|UUKb?P>p7OKWIGWL@P*CoD9l#vxq-FUh`w;dr-(u
EI^V^VAFv|_(pIu-eZwTxf6zW#1nSyXR^<TIvDPb_25NbOfMj7(l^80VgRpG8|)>;)P9LRz({;#6LGIzl<=0XORL8RH(#|WxM4=n
0fl$E|J0^SPToQkMUzfw24q5L${^P}IqQCs%xidyA7e-BvH5`i<MtCHZ8NFh=3=6cZf(dVbZD(RLg^D5L|zXJVE!99c@(9bW^;ng
5jtc$;Z-Jv4$X~vKGEm-%1s3ZMha?d%%5V|W2Oj5=90FM)@>rIe}|%ldx+x2pv$>#!-UJU&@xLFBTbO6d)MhM$mD!PnzuRCpPSb{
8q%^3>7T#7v8T{gx!BX+K`jkFzL+EHu?JQqCrOP47gX?rls*FcR3-M7CVWSFW2&|@_{`e|p(lw+-WoRpAh$``7BWiCY@K#Su55mF
$Rp&HN0`;j6X!rFd=_}kdtn@bfTN7;HpU>oD9{0LrvG699p3;}3#X<SCubCpA5MwUuVUM4`PZ-C^i_2^`MhmyDA1|pEzD+Mp1{t{
md#2_BV%7Su_jEn6U-$s+A6f~GJO-GBL+&iokTy=ps0u_6n&FVK>x{7drdp{)7D8!T2~X-IpS-<N^6gvxjSp^A7e69AMU9Sg)8wB
0(6BtO$D{@5j>SJXf!-kHn00F=8X7I`*6S&zpxl9O;D*3^`b`-Vz>!S-p6L)ZkisbCiUEs<Y2PP2QKQ0@yU{8QTVM&`)x{33Du^s
TZ(Pj8>FZQG^;6AIe$bow=8ojIcvHu(&FwwQxpba1G355QI#$5rB*5N&jyyAolFo}lS2cWxzSTx!A|aHFJknG$4?B!NF;_i2k4}@
BY?|FU_TlFQc3e?%bN$rw!`vl#NGkfw;&F*Bid{fY?}jt*Uyi(ihx9q$i2~$d|h{$JUdUHgt{E*WK2E4SoRa{S^X~GRgsqyNeqO=
A+P2#2l#p7e7n7AJQ_=_J(3@#u~*bEBF{FpzNlmsoFP+LVG~po0UUc6TCpLn^_BuX73LX$)+u=pBKOae=tye0{USoZ@d!YCfHpy!
l5#b8q3s2AY(;8u{-(+P)+wE18GKu^3@_EbK8eT>4Ry^ulCSY{THFxXmhK(?6j-+v%JU>RbD%CZ{tI9g&*TVyvF9DnONOe7myO}h
Er8<q*p2O6H_e{+P}~z^;lcefQJ`G2VKtwk&5j9ZUB4`Jf!5*BZeWKa*1$u3(ztx%UjEqFoV@-{)MG<(R!CoiVAsj<k3w|lBi9<_
Z^{<ZSBLJQJ%+s`|BTvx;I9D!KXaV_%ZMf{(9t_8HQez(e}2TW(iZ5nJn-A^$#1_0V?Ha;UXn6EGolaiXN`xAK=Hpv2EdxYO?FyD
0xm{e;dha0E2UXt!gp73(f<#DFJ0&%j5rb;e2z9mQ@(X_)&)3K1{eKDBJIRR9w>AC#gouWmO^QJ^;`H2JWtF~$ZP+DvSIx_d%%Lq
)T++6AB24oW^8{PaEh$aW3AC<_4{mL;U-1eUz78>hOIUy-jidP9?xQQ5Ez`>WT4`UVW&vnf4yG@HsqtVn<_dPGUgYXXfek>yLIh;
gi1|vF9cEPlgl|p+<Pt1YM!rMb|gpOyu_`&t2-(SQYm$+Ftw?VP#T74r+0?@!TXsn=UQ3~W!kaU^}mn|Y1&GLNc1{k8YatuPl-<T
+k$pEa|C3SXzLBA9v?`N^f*IdBiaVl`wmu7#-<u`Z43-Xf_dNez)-aQacx*Wo&CM4G~9Eozk-aOxl-?S2W2lqLnX)PlL$F$eU+>$
RTX$#Y^_an=s)5MS3nJ2-5Io3CdVh1MMZq87E`4);pcD74o`-mU@?~u+k@TL#6<68T&z8}O3I1Q#W@*1R}@4@h(mK^c~sz#*HS)v
o)hyzYzCfaEBdutkQz5g{9?BjxyGf;n`vhWM6m!O4aGc$xctqZhbh?3U}(NzfQH+bb~4EppLh|N1w{G_SP0mqf#J@FTjtFZVsvJ+
<m~#zviHU5-52@{SWMJNy_-I{p4nWQ`3(hggtbgLiOAuT;gg75+E}v)`V^K>J_-r3`Oz$<5#8EBG$1b5+aj-=8JRRCl9uK(cQZo}
Eof_HE3**q(_e0}9r7<X(*j0zR2R%Cb&r_YRly+g+!N1gOYvqZbT4Q2Ng`?=43!5WFvg&<WMA{smXdq#SC(TtX#*0z=|cMY;v<)W
3$SUPM{Z=CKP@hj89SiNV40FIh1bafQO{||9p*SY)!t4I7eiq>V>R@bh8vl5l#VKiNFGqN$?mQjXo;S>wnZxKt~#rV0}cf*FLnzD
LI19UL8^{j7vB%L9I$mV28HADo=2BrU0%hgm0GHuOzq~}5j7upgw2mbmo&koz7Z}-R%%;4x^6n`B0ikZJ6djak=tAFYn@=AtT<5s
E_4e6CB%d}^g_v_jsV|Y`k6;}d{EC(VFz=)sUVeL;%#}wCO+1Z#;kK^EmV+Aq?gRH5IG|?PM87W;_664Fs?pZkYxi7aoT#aXlDwm
d?zLNmH9zRc<YuDHufBZBmE!J+Lt*WxPSE-$!k<^#qlvtBJ{S9lYY}*m#RY;dIT#{1#F`Tl)oVLGjGOAP@hbf%})jrrLiQO+M<O3
wCj0?#YJX+BJZl9$mAFiWXiKcDydd(+Q_s7Q$Eg_RxMlE*0v0y8*BCq5+fY~_iipf7!tRl$a*ZwKC=DXZ2tWrDltkN=ChlgR;c+Z
17b<cG2#3mRv7tdWJ5c0mSiG!DmJLfc=wg8#}tnn8Y%EIA^Dzi4t&=>sl)|S3%tINeR(5FgQ|h2rjWCa7a>hViG^#)aEc*JZ+pU6
r}iT*l;V#o*JY16*aj;^&u^#mubxgP(>%iX-{)m*Wd(2Nf>e=((*t`VW$!Ra|M|%H0qweAm(*mY-e1p@_Bnsy`9D2Q){~+%Kz(Td
<^?;qQA-clcW6erEP0=O>yz!9CY?*)qx|cnA4Y8j6~WPpYT}$3?^pfkL!iR#9M*&iYB5(@PkxWcpPEC1Cm-O!xo5Tz`Lph}B6vhA
j*GyDkKbjKf40X9aM_>Y9PpxfeJH%56|@H)sTcFOX51^HfvZ=%Tt(L9U_>1#)+;pvdv{oo1)YhTA01FO7UW4~&qnLs-c<*&?nmM4
sR^ks2xHcpr<svr4{q*U{}{bR3qPN0eU(pje8FqGGG{GAmUf(DFRoV9$X)X+vbyLCYs|r9&!`a8ThqYr%v|f4V^lf6((biHjT!R1
s)i1j!kAY6O8o-utRjivW;x*c#fdVzvRnJ|MLE|I*^<%ez0Id9R7ns(_dQ)zTn(5VQkAQdf#)ui+&onp(nC6X$aGs5`2##1fU(&U
;~O~&6qcBX5bRv_HBli4@iOuQDRHp?#t4&cW>WuF%SuAISlo@~>W-Iw)?er@lrJdZw#a=fPKr$dX1ptwOoO#fb@I!O7>O8W1}f(L
g~vcZ@F}eW{s7~V2Z64dOpoPK3sIq4lbj$v#H2Xlc0JZD&DB+Gi1+W^Ew!UlVM~BFU0Ojl{M6}+EJ{%<#04Oxd(4$cU;dZ6UQZbm
RbT!KIs6+d;I@QC(K*o-ESGA3C!ki`67!vNH#56Zo9fkx;|y!E;gW{Q>Wfa+0{Fm(@{#LegJBpkNc};IU1cYa{05&=3MqImLu>CT
9i4?YRuS2Sdfg^<jPM%d-wj4M2-zK6zq*55J!2-b>}z=$;OTSU<Vu88M=<9^-uDiEk-13@{W{l(bV}_|m&tIwLSqM9l$m*h8=q9p
YD9M2(ep8(7`?_hQSN)p#@I}O9jB~n%Q!rhg=6J+woa8iNBaSY4D-{vOP=u!Hv7k?x^v~ZUlQq5BsTFqyr9J$CxtkLfRUT|R?H=b
Ntr~<2b(=HkEaX~P(2v@ZP<OLPX}=awxh5)+9tYxlG*5Mi!2utbn{kF_Z=W+L7)a$-omnW$#HAN4vc;Zw7wx6FUxNIJ2+-sfgZ>u
Z_`n?lDDZkV-(sx1mE`(b*7?!A~BO*L9*}U+d;LF1eoxHM>fas5XQzzJaiA@Zr#C7gguSnvwoM{NP5JO;8Yk?<6K|W?5qAPC1A3Y
KyrbO<KxN=i);Ai-gbc=W0wU}LV`U-N@3ruI(h|g&V7{afEHzx9o)g!$#Hx7Y&~t;<qx-NgM~2Z`?}-ws8W!6GxRA(DgC1f0ywl!
BRHmB@I%oy{b9WVl5esB*w^tek9Uc{Wuxeg%9GtDa1=hXJBSl*PmSa8xEwp}&5)HjDC2qd<XSbqVE`Ml@pwc3BLTw%`Q;lQcY;}@
c_JZ1MUWph`2*e3nEpYfZ7%6)VTlPSclmjC5oZdR8|WI~6?_Apv>G5mqa?1^%7|*gA_HZwRYoDHd^MIX489IF<GA^z`Q2BhzizN+
$8G^#I#`PJ>G0Q*6!-<%o$_<FVPG8wf3ad6Tz8#`X=9Yrp6ez;?H!+{1*M%ofkn|g(T!D=zan8T!5~Dtz)sh#6VdrAz|y@Ofjx1f
`$8`%Pyr|wY|7j%*0$g{rxxG+Mlk89MKa`NCwko!FLxZH0$r811Iaskc+KhuK~P$|f*LTdzSNKrdjTbnwzc2brMg~TmEuo-n+#LZ
8uOwxS(pr2ILCA8vkyM5turv#SdWyYzibQXN6T=yF2dx7*io2g26rf@#VNcUYWesWr+e$rhb`LgfW5uTG`R<Jo*v&TLS;Tw*DB)Z
-2Nj;MCu;e3=%ToCpaLgy5P`9{@T@RQbF0c!^#)yB@FVWZ$r<Yu=>+$l(el@d$xnKaS{j#44(}eh>rPD&{(ff>MO-E@637#Iu*WC
m%H0C6km8|@j=&VgxtK<2JTB(PdUyVdBnM(bcK4x`mm9@2!5&HfVT*rPhQlb0HYlHZwrx?>~zxi?qSn!aRhk;pP~x)7=<FU9mVID
bpk1h4KqE9wsueNJXl0`Br-pXty-~QN`6ZEV_iJK!NjkCUxgF#el09&&IOk7kS3+z=Sf3O&vrv0Mw)&j<dC)-URgf;BPc0IHYxd~
(wAG=tIO3H1CnT!*wU%h-a<846`BI~<xiWHDCHYIX^i@T)ZayZP%E>DE^&VEoFB5Vq>o_xS@acMmA-zkstEczxX%Y5UgE+*8?ih}
tp5RQpIot870Pfk->yIfaazXU^b&aDZJDRrpF3$Uz-i3`O)Y1LrX?MGfvt!g8tk)#1-Z;?x&)#&vn(`RkC{IBP(K<cGEmY0jmBpz
`J7x#+5(PdeqQ<sx(ejU6@n&g*(O>SK2zdsIp4t2Wmu7LMBt}`y1wA)Xoa48d%9ic#AO)JcqiRM+xReZ5nQ8$?!}6fH!4oI8AWRj
JOv+I!9JF0Pw{zjvRchdo=lI{ndvv=)~TZNv5dI3B3BKa-v)N;wfO)QO8BxRWWqZ@X*W}aLqcsxEb)AQj>voeG})1BaX+gtg&dK1
M_B=V*>60_CUG3+dt@n3&hBqq0F15lF&IbVxWOvdYahJy%Dd$Dqi()TlgE-FBbth^@1+93qCC`Yafx39(<(QR>|kthYC>|;^P?YP
79$>F&@8!|Ff0bmrG4=DZfN~B3bX%EsG<HS^?Be>S}|v3|0Ll32Q72Ldiy-hFvj8hJO1u-cwFW$e}RI%A*gcM`$GilAti&j8R_Zc
Z}3hF5P`R>80o{Iwv{<Xeopxn?*U}!DK2wuKUXXG+5h=?c!Q!>8k*QXCHql#w0FNMH|(dGNQ1*yr{-RcIUPKUr{kGTINGT7uidhY
mf((W%{nw1bA37Ed+aFqPq1c&w5nrCAM8Ifd>&|a9zDCEAhn3Jm4ueqpu4Y!&gXmqeV=%pqz$>gsqCPL4!g>OQhl60;cK5mKF|~d
9|Vc{w=w$xfx;DxK(!2tkBZ!Xwaxq~ukVJ8?QMQCh4@)Xo{f-wtJv9>%`cck&1O{pvzQ5y;(W?@R5nh7nF#4$%Fl>O_@$0RHHP>}
^Vlw1OHoNe61EkTWrfAU$f5LU5QeE^XF<7))N3^wV|UCus-NjjB$Y=8CD}8HF*H;I-p5OS=24<wX(i_?pYydfV)sAybcjO~43lrI
3J#g>F#fgTsyU*@12q$rrkPe(pk!^sJT!I!=REwEEOCodUCZ!c{?6MKoIji70;^_QGWZGt9Bibm5f^YTb|S5w1DD$M_Ba_;OU!IB
tPYL4alcP*fO6>)$zM^4bd}hWXF@?hCL`!<FR7%CxP&dqY1P49m1wJcz~akcYMTnb;Gc$8q)#W<cc4XBDYFF?5msWSFv47nkwWQQ
@x6ST-q1;(cCPw}vF>6Z&~c(r7HFtP+CBwop5v~1wF+GY9?<b+$B8-vb$ElTjt_Kw@zb9xIeu*phwy<x8xgw`wca!$uL9k`!4!F~
ecuo~a%=O-?fJM-hPNrcx}GfpxeoA5<{gEhz@iEfUt-}sZgVb>g`KgqDL^fH&={?2y!&9?3owxtHtw3&sES*0O9{*U(b>vOY2MW#
5G0L2gwxjfoQhD{<bDN>b4#1=j4(ah>fbuJyWj!>J3(6hR70#OA&)w2ytGM|Baq*$ZONRn0Fytf0!!P_&m0MFbV5c=J4x0L+?Rmv
8)0IExCQkpW|^6b%du;`xNxD!&POU#J0_pxG{F6S;al!TKMHrtb|5CF*Ssu*Iy$2VaZdieBO`lVP}1Va&_euE`3eRQoi8Or2BAA$
xHX`bXE<rpbmd*8C>0&!_qsdgw0y8HMvX>^6OJWp=<f5(In^1ocrpNf{^br?Oz9{;Uy21%z<9a<hp^jvZOmk?4F~y%O)kK2u3NO}
LuJ9O#s_`B88t^J_<N-^RiL=sL))PLMSfniN)X#Kzs&?OSbu!8bt24LkFr>=hGKz<Bj;5(g5lseWRzje=#4f#3OaWYelsTT#UG{c
NQ&4T6Z7eb`M<rZ{r=I+u-lZCi3N?(X8YP3fDoRXJ?dryzz884P2H&|zH6~kpg1wha4pz&pyFL{>bs$d5|ZBw0JU*a9*t2mY7Z!{
FzLTgy}Oq#@lC4FozkuE-j_m94X?D!#}S<I()7Tl0LC<!(C6A4*?4Upz**}_T1>?6FmiUkCHtwOt;>q^(hk0zXPxxfL41j$yU$*-
5<PE_mL|M#W4M(O^PZPqfuv(MmyjxOD3ub&ghMg7JqR_YPW%ma28s^%8Z=Oz(ph#Hi~(x#Ga|Zd@bx>}SEc|9TG}W>VL;~<P`2t7
KI}Xh19_V`7qH%#DQ})uH?(j>926|9qlN1a*}=PBnTEcgCYM}y%FlqUfZvV>)9K6@kA~st-=**}nEnmOIG%?+<p-c>?2|5=r4e6m
4$b7exCHc&@SbWq-8DQ!%UBHt^^f8Pk@Z~=BenDus>J+Jk2d<XMV}Sg)n&Iy__N)km<!GE=4?Wul@@&AXOgzm9~wXnA5|a08d6?_
BECiT2;2A9P#fTkk-($e4{*%Q`*rjVCxb@y{t6!yc5<W1aY>-I5Pg~?n&NE8-6fGXvD}8owhH76LLUaH7|`CFsQqehq&(nCFw7?c
f5rHAB)}I|uOVg}5XmjL0*|)VRmr!=>2V!6*0Qv%=sd%_;bCN%c3*gdpX2hXV(^`{Ud~6?i}Xdsdnb@jLU_PHj{tu;B`Lcuj%YWS
AG+PBg8AxZhh9q&s>|z^iW#Ds@F@DL2>mGd&0w>soRkSCfG2b<TK%0mA&Jr!Ux|)DrhmK4%BZn(xD-mnoqz_PPskO9kXoW%o{5Dg
*_7XR%eQ1X3n6%Gw+0W0j2UX+qEM_9Hy!7?21UnvZBu<FycyU&Cvj-YI96^WqHe7!AW!V)+l?5_XX>pNB_M*B8KXv{tDSTxpLHjV
NjPi)P^uLI0XQMBiu+n691rLvV?r7}X~rUJ=CI_aRX9M4_P2<8YZyebFOrLll{y)u`*MI=gFHr>SN~3fyj91<3WsX7PN28Qz)SOU
ElKhNa#X*a$q~&z4i*6LF!}t4X11e7(IHLSe?FGiePVlSm#P`bkR>eeGe7;oFeCX_FqMUrZUz`%=_uQ)=L47X)k%%XxWWuC<_eBg
TZluuYdRWU|Lp?y_YJDhF{MpnySQNb(URyAfHxU3@Mr(O%M1wjjp@yxf^03is;yL*{x9Hzd}2cU-!93o+}78E?2Z+SI*<s_4$U>h
EGpqL@Ni>AgDqX9SEaH;M?ElLw1aVnh^|}KI#7R4zPd~<^Y_A;nqeibABM=((-k7zZOqki>!x#tTFZ1>ZZuY6rGG-T*|JrE0b#D}
6+~4mkL>SdPnZX&Tr|`fr^Wd}jDpj;PW8T&Dkg!%1~%nRKtx+MHdnSf8zh6DF>*#VI3%IqXcZ}Q2`LCQy$O;;)@3iL39wxL1GcO;
`5RjS&38r({t_$CSxxFf0cS3r;!EX`HJC=WYs9VtXkBOtHy%S1{4^t^WYTL9F@d!FD<QQR-hx&WW*%dJfgP$?r_N3mN=32z!v43~
gthQ=e|pH=kos(UXu8}JnhKl-h6h{_xW5EIT88H7n0nFG0oefFLX3tIZ%{F9+zdr3ivTMhs!v;zE8j#fbAts^VLy_~S*jGmE%5vW
=JN`Oo~J5wW~9?{yn^;)_1)Fb3mpLvH$|3JkiNAeQzo~!5*lNcl5U2!F=W_r;XE7|B88^$Ai4h)RRjed+}yn(?7k4-a@DU1)9MpH
sc6}-;oQDD8xBe>1uKPu%s_N#FAQHZAIO2oE$I1V{hpRtNSuCnq=vk&{oqmPRBPpQ15)=b)FY+}zS6u$o^^mrg>{NcLZr*=fCZeO
k<E1#rt56;g8xri$SZIg-j+|yZv&0!M6Yy%&a^|w4OI-A>yY=u1@fzDnJ0(ws-e1;MgB=_R&C%IJp~Ys;S50fo+h9JIA7WJ=LfBM
yG2fpI=4^S5tQ`W`qfZnAMoVHL|IXajBl5j9~rw9&PA*zP>NVd_)QG_KzQQBH~=(J@|%?e_hsk$p{+z1?&`PW>aTc=Xomex5J6is
@@LR|9+6T(Wp+$RK6u?rcjOQ2WYoo@W7f;SF8<)B0?$h3(o+cIep#KvTI<@HYMZ%uh}VJ-R|qAI&%P6{-<<Bwf1x#Du!}nL5h=%l
;p@IAgn-()dTjDbyym^EK$@|E<f_O7l+l2nemU?_*}T*|_@I}^v>~w|%sYP9)A}hGVml2NC^i1cZtb606VNL)R38wN`t(zwl*ypG
1WQGRzf%vgVM4n2fnit{#vClNRA?Y(#{$gje_t@M2M5q4e3i0SgOWzG6L{K)d@MG8c@z@kM&_cb{!=+Bw0bKwsU{D1&h;3ma$)pn
jo+2}ihX*M>M7YnFqVfikK{t&6Ft@%S3W*u{IsB5fP#YP6nRahf!a-<O<s?l!cvqIj!FUXE{zS(i9y82RCG~6oo%Gx4)^UVJIJv`
#?a1b6_V7G-ca?dYW38W%%lniQ*mP)=3h#b<r3GCQw^gt*>6BO&Va1EkDXFQnveIpl8YwcN$HT}P3(T0U}7(DeCY!+2)ca`j*M4{
qh{jC_$O0A;%&}lsu(9cj#u&!8E81qao)t^w%s%u&xB!zm$eAh6N)3#nzEKJDxNTFf{5{@{$58*;aLnLDY9<-Cl^v%^OKjH5<nrJ
)l-=~a7@PUNIqQ=N7Vh1aNBy`OA)IccZGI<JUsiO_=k^7i+#Eg&Ok~vo{f6>)Ub(7#h4CW@TEJLt)TePxr}|izve&84g#Tu`Y4WL
VOiYd10u-!d6Wb5c#3|520>t!owA}7Kl@AJR1D?&48PIYr|M;R6@-QW#HLQz*n$R0(3FV)+CSUi+LXaJK24BKG-j}J;oWzDOqBg$
4Gu+@kYZ2tna69pWNl5DozYf*W9Wi2h@JU9gJz~bUJR=F7EYT*DGH`u<U{(hD0)qRU=KglacW-nN=bA>;4OTEBSamm$ar8YP=s6a
cDmSLX<aF(bxUXXP5Ka4WKLfGnMN+XDDglBLE<3kQ;_w%!`c-S&FFbzf5=dL{aD|0;BQ#Ly!Q2}$s7`+@mMC=L=#lcys3Fa%G*)g
NV~5f+rEFi1J=q7mKgi=bLtq|HEPymQ6}nwI{A+9414v8`=J8SJ3teIb~O7QKbE1BDdI?q=mJ1)O+BPWhu2vysq2Xd!Ia+c%0BOA
cp;VgCILy(k;c(p03`QDWLUOgOgM7b6Q;6}+Qpo=WQD-CjDwr|Kh=o~h^Ea_8cH1p)YC4cQ5oX*Ankm(<!c}FeT6I*D#<c&qqC@?
sdrLqR?mF6bU6L~4ZJS$e_K@8{s<AUBpknZ5YPe_53mofq;8Kpf8Fl4#2#Ae@mFrVvT8|5Nx~=7SwB9+#e@fJwnLKvpg|0cV{SCQ
qo;Pq2W>N4jI>DID~5SWE;{mD!$G>?GGVv^Ag;Q4lVVAVOKDQaIwHwF>8LEdqlT5rkA(gLfrkVQZSl0O51qXL&AT9VH^?hIg=JeL
_B&zxLvxovf*#e{ERSQCoCB@cUecFFWQC!UTu~d0!=^f~1*LH>`f+tT*4cxlZ#+d{!%pMQIko;r19=i+2a0Zc)*~-@CIuBPCWF`C
L;Q)l_LBaY$72-{1lzZwAW*IB+>oH>m6QZqW#q-bX>HxOys)OsS8d#{t*75-E_!L*-6m#*i7dT7Nmi)+9FuJk-!5>$<UU*^aoV^9
BOU0OIIZbz$BoUTxfc}RedNos?@mP@B0ec=gT73!`q9o;rb(APh~ok5qikO&`@w%xp1-Kb9f*5#oj(UjCZfk;+o)9xQd@eR2Ix29
MQl3BQSUePt!&aYu)ngxe9W)%8Lex_E1WBTLZ7Fvd%_17uv!24)Onhh182G=iAvr!U3yxpOtS!lMI!#cPrV}wiQcxortItp&33qe
c1nJ4Tv59{+Quqqe>T;b?q<vrnj-z7Ije6h@ui3CAnT7&qc*!k&Xv+$Cq#)y6-ZeuGQ(zC+h2b{2x$%_s4QmuUg~m=xjj$oUmboi
?F9I3_yR`Bi7(1xE=1UoY@1de<U90cud+n$1Qm{B;`*ZM*V+TWCsl(gD1_|IB1!|#3yiPPn@$x7?rWy(Q=+JrCqsX#SW|+_AmolM
33i_y&1nBPU>}F^xXm{iQZPC#!MUd=!PP{=^_N_$&9IrehHo*m-ll3X=T0lqLr5Mx=<avdTJ#LP8{&!{_YpLGh7weJrifLX!L{Ey
K7=)BFqlh<V;dXQ)0l)X+0K>W=78A}XueY5`9JHt$h;q)1EGioAMKCV){7e|<T2ujb^cuqjPdcV&i@8Ey}c{u8tS%yA?Q!GW{wqs
*0OOmjMMCqhNIM<@zS3p_8j4j_QRBJuUZ;_T&uo+Q0wane|$c}Oa-Bd{jMZ<-80cE5<W<a++6-E#YK2cs`Q^vGL!@|ggv#O%p7|)
-GJ6v91Qh#PGb`uNmq{K)6TLk*1hEYW18?qvD`OHG^cFa$TRK>*Hmu?GaML&kZ|#qn;m|rNVcU^vJiE$ajot(hcSM5beR)N>YAw~
pNh28p$Lct#;F`}S5TbT=9ZNiTxQ1$xHSbl%A+>(CST&dC;GAeb5ah(%<IZ_2jAxzUP&Y8Z7&K^rWU2Cr*-Zzm(XdJ(V1o{#|d9$
#&*DFc4ae7l(p)UoldD~1I%QQ!gqP{Gc34p(Fcn}dM&NOi1}f5ubPl)Pk?PG`h_#GQ)^ez*GbUngRRY-$Xc5|>RIZHQ-nr%?C7;t
54U#5WGxSf>XLjXH}#m|Kum0$@Op~3FA((g!)j!h+X3uGSnp%3M20;H0~6i!OhK4e^BMwZT^e7Er$n$(f*&|PC^m%=Fr_CVHroIx
h@>(OSt2KN^%TKNE#rN<y*$wnG>&tfo-s!%hL_wF!uayi(~5cgW?DP**BB?;Ufa>?s!yS|8Pv4q_2#j?tD_J5Jh9kdl@kR^8KcFO
URCl1Yes&$><r=Ida;t?zqEnco1n^U9Mktu<lxni1`upk{3QA;cEyjwt}AteXr9KdNF(OOi=pFiEaUT+(cJ64H_1Q6f!Y(qN_!=-
bw8?$kXm3AKfcwChU&(bLenlu&+a7i4vC~v^-nMmoQnf|+gY$DH_0s@*U3^h6UUbi_#E(v51;qfu)BY0DQ?}XD@$$ULTDu4Z>MeO
DI??cU0?o<G>j_mjoVd3ojL#pq~(1C#^*(u0_xGpBajlS{A#6Sgk2@Rr+$DMjWaqob!1;w@$#cQMk|0BaZt=<G5bpIbht2bmEIo!
%`bu?4AjwcY8%>Tp-Dwe`w=w9#b*pstry#x0yJ9Z=wr8)dB5lqYLlWSDF7+H2OEcWWOUkvT((P{<Zq>`c;u(f<8mCn`@8lZ%gRh*
c+FIaaEx;ja9SskM!1HXCOzXSpi%%*y_g9F^WEzg>wFU<DVKV!-z5b$jwd>+gTWKv7F=o+-#?!r9n-(i{al%T=1=PKIIRht=w}PF
{x!ax5%W$yHUSS*Xc?0T&*W`;dXLsvou?gH6}XC)jM2_sfNhPbKDNKKKZzb%3~iH=H!y0M62@M8d5J@@egU=ebdmOkpvmdt&mQz@
vbOj0k%x&|)s_7c6#BgKmLMnHC&Us{nsX*(JBd&xrGnL7rIi-VHf?jmqV@PIC6t=#quwOpJ#DyedjjA?a^rm?7mOJB38_N2LG%w4
A7DlD;TRi6H=z7Ah8Ykb%=?DZ_LN0P!%O}Vcsj}pC3@CI!+BfAfFmBfKyq(A@W}G+l~u1?(82IT+(l%ml~$j(Mv;3@U3>823MwWW
9b*P4;q4X7;F(WG&xSBuA@#>FAo#t7O}2oKs#fs`Rv?A23H<>pw-8$`V+I4E5z*YLg`BFktN?|bL>ONaUhi>4CWV_tZEANQp_}MN
(u-_U_dSed6YTxC3{f|}+8smc#Ax*-h0pGi+s>u2#^}kWInJ<@SEae9Q~GmrmK!s5MYAzqX-+rxtzIhC<z~)jGl!HlK_XSu7f(D;
e1Dv3qc+r4Q)nVF8kOR0KT4;*mzYS>f!x}7sZXf2Ua)%z47kmxRLr|3PM)1kkOUFjruf5`v$sR1Hcx0=srdg);UeST5yH`*7f=+y
hPMq1DK`3}yHIXYcL1M-i4iYx964RACv{*QE9dGiPpYoaKBr|ZJ?JkR;PL~#mQuCsT51=a(q@v4mBl5#7lYYYx;XFB_b-0wsrQ<}
FqWZ|G8eN}m~T0HbpiXjAV^k6>}7H7r(v3>LB4>UW}Af9^lV>@X1}1tf*S<JGpB2wQiKt83Jm;Q)L8$Dj-}V{`Uiw1Hr?Ruk~;A^
khP3i&ok<YuiefH{JjUqJyDUle!R+Fm)TYPiv^vo2p|=JG?pEU*Db^I98&9>s&@rk0f}NyUBao_BPi78tWtURV8jOl0(T~sky3VH
L}(|j@)?mi|9w+FGjNePskBi5@i0?gj-SaH-ix!obCg=D*e5XT)0e+4a16my{*H$aJ3ZWDk@ral(BwgFc`Xx-T?tuS%$WfXl1oX#
^BR={mKKLjeQ(G5et84kkNQmux{l*JdP$7SDno^7@9lt4sl*{;^8ugOBg3`F&7b8mAX;xa24#V=B^D6_?%Gu?%msYs0cAl==kv6L
RB0j=w$0@eb$F!H#EsmILzpnFR4ee*u4}>4^QJ9;Qv45AzpSS5f|;>a-k<H6%Htk@IcaUnJh$h<JZFy9rz0wF!C*q(N_eIBPO{M?
*|6(s=UCh3dh<s!sy$fd*>%K$m-*b(8EdKjzSQ8w7z@a!-wbEKzwY!mL_Ikc<C0v35*zvmiCpJ0G~hd&c(>A#5F!PX{?IO`B<%Z<
&C0E~y(4qxQ2G#6RVYq?a;PfzUEApS{t&k1(2$lFD%pQ_1AF3mtA#GIyMB-q@I@^6mehd-;dtQP(Do7y7>eO=COT3?#kl}Rbej%R
Q440QU;oaXwhC3{b)dVo75v?Xq4jmF=fw5$mae1R8gL8={(ZlC7mou-Q4&R;nF6wBlgiWq<67dr`8TRE08s9)TRr&Wg$ZHO@`-6g
?w7iRucl68H>2JE);?jFe>FBr)UO+H)UN3nK6VbO_N^2M>y#D8*q?RirsBr)ooN-vH*wnt=us&pT1Lh@*ppK4>%m8Gh`~w>b3eX9
GqGpC(A>mH?`z8Z`VAO31g<dW`VRBiFXV(ket>$uC<6e*EgMROF~eiIyc{1}uV%cEmD5OMgB{c~i#!^ua+6uq_`S-2%s7>&kC;1R
m)-r0I&fFBVLc9Mi5-y7&if362(Ihw$71zqJ9dzo3#AzBh_51x_<IlO`jc2!CrA3(!lHj{=DV;a-hL<pf&!r+UZIycaO?BZ=;|_=
;7CBvdHtb-%gNU=nmWDcvFJOY%jt!;TcYyr4#Ux?%A-;5&(E&pXJejq70ZdOS#*y&VpBa@bh}Z~-BS_!R-oI{d#ZI8{VT*3HcpH$
_KarGiGzEl**BUI!@lIwexF01Z(D~6YIZn}HrXmN9QxHJk?1%UI#T-Dvg*4tiP=L$!P?8`UtM=@LVEfw13PSFuQ}_c?cat3z_eP9
YnItKuKPdgb~ZXkaVW#{DQG7rP}DK|4fi50dVLX9JXE1b_pt_}Sa|XJ^XnYojTYNeA=^$qqo|*N7%d>o2jssYrqA-}nmNq%3;RJX
fC$Zk9dOCpsTR<q`m^i_DXO3DJ^Xc!)Rb&OeSO^opORN;>=hmg;B+CpSrVooxt|C}JG&%-%|l2Xq}dU{SC`2HX4w~n0fdf1kHCLa
G{GgH@ATLSdq(?bd=5!g3o`43IJWU*<JqGn96Gd2ceON@3%tS%DGUCN5*Dc)fP+k$>dWtNFg{UIKJGYXQI<guA#h@#1>^HN?BO&b
_YT4Ak&uz*8jl@$N!Z-`$t2oElQq&b)Tu?A9us!MdufYf9i6S~a@@LKN{W(p%216ySR;vbFCXmt{}HnoPZrsf)TFi-*`4$p{8rkL
0MZ0Uft0^p;ZaMcH^WtB1r_l8Lh%9@%L}zldlW;)v=c(A-kw<g;x}SGN=SsmSk43}l0}nwtS=N_G9EM~3DR!d+Jh+EkoT*uWc7|2
B_ec3H3Q8<EF&RCMHig0bKd!l4vhVQYp{!4ujg_8={v0ulSonYlY`RG7R-4{nC7WyCM!y388Q4-FNgssfUaWpJJLLYsmK^jcR_r@
mHrYj)AzC%;tsfqCC_RUAPr9oaS~t&STNFbQf!cIt#%n>h7x>C3G5OTl8K6!V|<bXoz&>HGMaC=_R=3pRo|lkjZX}FiIf2xFD7&`
3Ne&C1J8zZIuxw#e#g7!5Y?N+_Z6hndtT^u1Q-XhZXMrlb5hLG$c^OyD$6~L%{Zo0ocl0hGSLd9s^;h5Wx;aeXUC;pRA#?tjtP>)
UXd4=WM~i;-nw9}Km>}j03Qmg5#cecho!d+L5sX<B2@ZQif9t#sr&RCCsP+-sMThkeogxoQMY!eTyEA;Zs0DRe7n@Unrvu>aBT1Q
gDy*9mixm+MBTU!P4~sVBH$k7AXjFlW*Tlwh`H=9e`k&)V{=BHM81xR-GjjOnW-xc(BXxijbCgOGc+MGJ7qI$(Z@I50ew#$45h(q
+~OVV9vXJWAc;v`na6!SEpxHD$Zw&Q3(1}mnHCf9Ms=V|<2R4M^6LpWE(y;%u!#UJ5utCWaEnMm%5GN6>F@lWiw%XLgcF*z=lAPl
Jc0)Lww~I_{iMEv0p1rxGHYOAZ>w+PS#_!g5#B2$At)4LIK^BmKx07}`kjvcTk}4iz{T=S$fb<OzI)q=22hi40>nP-dxgY#Z2cy!
t1x6XUrNXTmuhPlEDymmWJ#x5G2pSQ+ccE+PO-5r1bH$eF+|h!HX5=?Lsoa54TPoxfk5B1a@4aUc5k6k0|919_%iz6YBc+>of=i+
YAU*bZ2Q0D>0qoxtv$omlJTb~&M2ysHn6&Co`yCbC@EJ9Km8L0x3WY@#df~X$_d-{e;p&}ss)@-DCx|>)yLEcZuc%eYU2ajM(k-K
?$9xrfd39`sI`E@dNXlVjUX7NG|;3n>z*AvO;!Z6U#UI5iCT3Yn=dbM^HLD(?~Fh!Si0KiaBGBRAc(CBgbZb#$V+`{-IZeuEgou1
J8UM&a`sU-Z+E{pL=gzWD9{q4^>=zc3ZA-+5XzE;luj0w6UFT&{q&8QnPkV9JQI&E+z*-t{f3{kk%YdeUx!0!C>?qi*{jveUgX}l
+Z@r@K=R7<G7L2INi%7ZmG5nLoZWWny=ctawqwcYr!i$btXMqT6{M+_b=j}$5+Zv`B2l!2oJFr~iS@A=(<`ar8u7Hcw<Q-khOD;-
ID(^}J;ruzgOT6L)DNM@KB@uEl9)JP832mG0|`=o;4l!K-{WODEid>a38c_=wAC;{Qv4vb9Q<UX`z2%EZ`C^hY?POQ=m$StGf^j0
ovIs5P5rTcb25KY=TRLWbe$a94h))%hFhJDJZuMs>uEO*Q$(fn#*h+8z$J+WjOrQP76rp#`3+|?>=bY|x0qrGul`rIYZSDbrMYH9
t}BbuoDMZ!Lali}chy72mjpq*=5O%(LF?QBT_(oQh4M*Ifa2O40Mvosb<Lg$Av+J;J@I0F4!kP_?QE?2im_)?(?VTF$zT-m;IFdL
b#@12DuukUtK8KE_t+*tA_dP1oi%(fo04xdgK)Z&wb=HPowr)k>zI2Fziwp%haJ`D6f<SjRMk?uy@=+J(2z-gsQ0QssS;);efV@&
_c;M_NkpP7l0>z<(8!4hlH%&~09O>7@$Db>8!$1j-*8~?(=5+TrjqJdhtn_ZP+{cA3qkyM(^tRacC+d^)j8j{?9DjLziAUJXfM=f
^jz30#n3|0qO$rx2)MT3D&W<N_}Jx^N&Kr6h$+)iO0rm}TA*aq2P<V<9WSovjMl3BCt^co9*uV&NdPBMUfctw2Rqj{_?}u>N94ty
3gRx%XCqcST*v1<=A>{6IOtix47RCM_V0;uTw8)ysMR-yE*Ex2%Xfo}45G~pu>99|*4jq-xFuE7Ux|89o!T_zv0omdfkjH8TVTVe
$+BreNJ7zj5XkQ`B}uf}CH%B<%!}a`-?@FC;j^l}N&$1;-)-7OlTZuofo~b_>F;*->E?Se*NrVt0^~9BC!5x70>=XNkjfPodcfst
mPBIPV<VwlC*LgJizzKg1+O|!=PN!g7*Sr&p&uzHVHV({U5s_D)EImbX#xHp8d{BT>e#tz3pzKs;Fh=xC)1$J)NX~#0?KT9stWW@
Y|InfQ$df5>4)=!_R2^)Pw7knAUKK>S{8`#8)Z~>qpj2ixqgMqu{P&$x%c29_E6<<Ro9hrH+jD^j3?&`=~5SS8W$Wyp`K4}B;qUa
Q1~7Eyy4dTyY_Vp5A?Y^9Pb=2N)L1j0V$^h<Y=6ygtH2PPje8Pt09W+!!c3A%DwQes)6B^yjX|vNF?Ifq2|3r1=|!+fcx9Q&&Ccd
k!TyT7@C{xr@j%F&@8lhgYEt}#sojsLM{Kh_UnCU*7O(0p+~L~#dJ}#3jV!u&J!%DZbnpIKe~npjy?S<w@LRHiX(v>=3K$==_XVT
srFZL<CO<v@t($6?=8<eJ~qFNjak#$Kh*f@PhgO9M&p+|cqgaI-y%;{AvpR2V_VR<4=GGCfxE9~M$;Rru%hk5x5XjLI1J3PH*<uj
7Ro4|vsU>vTf1uBA7c8>kX0}*Ti*L}X2rgWb3$EY$2iQBUJ22fCrzW?yDc1P>>aA2ZiSUh3t3rIbEAZwUlG$S2MgyDrW9wU4kxN%
>4$?2iDSvjo!0Yx3?na!bU8WfrOoN-5=QvBZ&C9}zGFw{(GX*zW6fEWn9L@=FKs=$T)7b0Psp<Zfd6Ff(oM%wgYRvpO4e=WTf;E+
ky9qF5g<1ag>gKWQYV2w1;~N|*!C5$x&@h;Ws!k};rNt0*dh^{uP>nTV%*}!Qf<qE-&YM8gI%4V(&rZeMcvA)H?opsVXs0z1Yy1z
Q7TVi4z?9{TE^Vvs<%d-Lo<5ki3(UWc}N%S^82Qpf0`Wxf}T=KHQBqw2SOZHfCI2-gol{PLm*L~;4m04#@!N*;j4pxv`V?`X`mQY
v%^f&j(ns1<{KU+^YJCBmh*Y4Mh>UNwLAvT_e`~gUX}@DC^c93`%NTYhZ<@m>hmGXVY3v_A@?EEY(*T*`^G@vr@Lo=7z#pR0yk7A
^gyH_M<*7vq6Ax*RuK$X;Ie=wsl`I2F7Rr5^&WC5BKzqzvDl#FXfO}LjY|?+J069m-*np#RleJnJ*HTl-cs9vzKW2D+vJ4&EdatY
QhLb-BJ$|wIzVEF#E!U1CuhwFhFJ;QJ+9)%8aEfO5|#v^*{g0nFlG=g__^}1_}3BDz1T~KOCTmz#82JD=TO%v->MR%TS~q$uz80r
?Um0#oh_BE7^C5N9~1?(p%gPA;1dmp7B?XmF(}|?cg{a_O6~l#nG44Q0r2f!x@vOhUEi0o7abZqQUXKBGvyW_$+-ker;pJUcj9Z8
kQD@WC9dXF3s=r&B&xsOL`n)xT6>E``o<*YaDg+4#4tEAAmzwV+J5F&)UbQswG5l+yET39&djcqpb)qh-1@Vn3R%;&6cf1>HwBR`
KKE*LJMLB%lpXHk;Fna{wI`N-ND&y*-XEKATgmYAGxNrn0RAh$!;cFVJ3%L!ZdQ^af1}rQ0Vg&bEFVL}@KBIhj8SOJHu>t2p~adb
5eKHJI+E!OSF9iJmk+%2IB~0y-L@7qA54^r@sSkv?9Rq(C~c!AvW*Sz|AqlPLxPXmoU@~{44;O~o(cl*ZipYq4@M_sx{3R=<ZR>6
pa#(2$E+`ip}&OwkOa(+7C95ie!#N>Q?aE&8Iz4y$x$cDy8sv1OQ)eCuO<I!+KhVVRw=GQ0`pim?p9l06<PfOaYNh85_a|B5M<H@
jLnjOhm5i2+#rzzwKndMet&4m_?%{fy-(Nz2<>x96@Y$SQIf6bYXX08AJLS^-&iM!-m!6n`Z__`MNBG&W2<qY#&MiChJDygND$vH
X$;#BXWVYx|2rjTIzjy$@65}30TuZ$f7QQQlTtzSdjp@f_K?iZ$A2mOe2)(kH~7Vp!ksrHsJZVsLr166<;zcW<@=~#I_xe-@2<ll
VhZLRE-oMjq~I7x)HWH+MOqIUWWJ^Fn6jfVry+}RpBF@15&Ew^`lAwV)@eI$1%Qp_!Oq$&re8sJt8y7GkZ$Ki`MC%XSBoP6slv$^
ZL(p-I~2?uWV}VCB8EAkVJw#xo5LVX+mw)OwuJp%N;HF)9@x-Sz~5vbC7><)e=q>|r4nY<kYQoF_In%w@WTFgi2XHJVJUJd-?2XT
;yb!fpm};EzDwV8!2x04>c!>4?m<ze0$jvJ4@OP_Ee@pR9UPKSECE*Jx5%dU6{MVMj8sw9%I_l8hFfb5PD1$PV;Jp)p`LB~N(!@*
nN<SjIuSa;!YaJW;F6s#+owPTK4bSauzi?*cWC_gW=CUxV<PPPIddxCz}{ga2wqfy9;&p*5uz&riGauv3qa{dmb8#59V)g!2$nkj
4J~S?-B?JTBqo>xx@7mV0w@pNr>h(jsB>F#3f{*h0Y0sp<o>KjneX7BbWKvE*0-sD&HPYXe+V|2?Nku%OC`3jjt|t=*vdNkEHC~6
x?;Py$IN(vkM@Y1<4Jwdu*s!1&pVDHhl@warx`3luzXTOB4=dJc~)82^VbVrK;RC5!_3WTJ=<!p?OrjV!Q;Zb^Kb4PYxRF#plt0h
gG@Ng;xB7xm@0@%fieTlyRYq-;FSM;cuLBOuR488{b#=D{J{pdz}&lU6-iLce!SgFbk8M^RV1>8vhGq;SJ;|sE!Ld2xkkp^^ple$
f7{26JinDue@UU5OzGg*6+Tt0H65}Hw`It!4*y&~_+|Az>z)tYtpul;(m>Ezy^BXgC-?xHeW*26xwZJYo4{Wu0>Xj+v}l)>GZ38|
juL^Qc*PqG#|nFCu+tvzhudUW=nh?WsNb*-limr+L<0_>ukmI569_k4(2rna;V*OU+@YflP#;i+!g%XZsyFd?e1{F=f?91%Tnnj6
&V7W-3(bQWq$!?%y)$MQyVgqqkfx^;hcE-01o6KPnw1^17IYqwWfMCYvC3-Z))qMM&dA5+!737YdxQ$q0>9rgQvTOJi03}eFx_hk
azxoOgPTgIw;rClLR!I^U~ibWLJQc_8Atf&DQE|P*x2`$26cW0dH0~Wjv<{PJ%=23ph5V<H%Ny~BUeVWrjqrbb=hc%4Q&Q<rFTC)
#=b>>wL|Q9k-fz*gXInh)NGN0Fu9|~NK|7pe7R-rCKflNf%$Cs@i@O4GJsim(bLclP0EF_Fo{5p?e0VOhc;G;85mgjUaDR=>?yy1
0Ho{QQHhHo1I$sPn2Tm)dlXMKLiI&4=G(|569mfp2_HWYtqn%Ev!~Wyi9U`n-3Z#%F&$9NnYu?YKK&?uJ8dxJC5i)bDvtR+iNM4;
YngZ_>9|Px+lzbkl4tX|;*=@+xc3L0F&vi5Em5%c)iZLf`NtlTo)!jAbc$oK0fyQA8XK!kvZl&ua|3w8u`eOl7Uhemj|Quh{`$lb
znh!a_*ZaPKIx6oX5fX+0J-~R6f;L8k!8@FLJOR4l3*v(<m%B2yOzTXD|Ix!{O<A52cdMvVc(GfR93Q*|Nc`K5tBol4KH>lx4ra|
{A%G}V@Y~C!OQ)y=PGn3Z*mZ$S+VUmp=je3)6`x5v|0aN5U)jazF}!T0qtcc>yeH`nJSy<J@(qIpEa6=Rb@|4;M6I9z~cl<cbQI{
6JZdRSWQR44YR34$*j^T7LsZS-ZDnDLuWF>(Bu<c&gyc}Wz60cE_!=d8St+#S*{`o_Po_Hs;ov@Ds^z^JcyOk_~X4#hn2isQ7(7P
QBaCFb!>n%1rQpM4R?Yrm?n}MXh*>J!eI#!8Qt-^j+wX=1d_4o#USBw^Jl&V>6UJ91wh9B>-%DbL3-5hlkuYu-O44F!T_%;;);nJ
@8a&iS;ZeMLr9&3MB1RO2FDcz8M7UPwc}4^;EMi?6Ajb|dnW_5eb6^3>mXTQm|!Ez((fSzJTuZW)F7+ZAC@y32dCw`#~WP(0x7eh
JwQnet|$B?RKCi<`P844`2I$hC(4lG7of@nB!!BlmI+zmVJ}Ge{n&elh9D1@I~(LzgeH!|&y-d;_?vf?m8QMB%TY7hle8;M_!ctc
)jT_i8oZ_|Mtjt&gVx@%ii<J@C9Q_V?-bB<T{H6Jy`cxzl=8OqU8#S13{t^%F|Z=*Vj%vy83qjIfbI|neFF*{Q1~vkXyW;}-yZnO
s3tb1$~ZNs@Y!xw)3Xxjl}Xb9Z<Dtjc8GVy$psfO=`hHKEFqO<IT~nN8|38<2K`lSJQ{j2_8nGq6|!xLq?=M7sTOgRre9!l>U?TD
iab7z$h2o-$CfLnutaXp9;^%2HnM$waL^RLDPMroL09~X>H<Q(nXRe;^0((N;kIa%UC<ZjHF>Dwx)<YJ*tWQ%DE4P13w?hcBmZse
5j6T33)*qb{(?w;m|Zuh_%hpg{75Oc9metF2IqWIwWf0GL9gD-IXL|5juvO{QO+1J&eGAf>0kbqWZsh*4FCoUXQ$wdBt@C@Zp_KL
4bER9Q?n0aZbnW*vSV&wGofUFh1qDya}^a8-Nt0FI*rld<cf`;4N)ex=1EzCQYBlh#=D}mLH0J;3a-+8NFp{;LD`P588LvYm3Vrr
YODap5iWMB`Di%CAAgQ7W8E(*!T>9MF{o<>D3~k+{sWn%&P&jJz888}``P(M2gQ=tYx|eHv$@;2@GJ5Gx3Z~D>K>U3Y&MV|%=<1=
E-xg=(SdnMJ%ji?nO&tC5U2$VVbd2LVd&ZB-B7D#9<d?tTcXpc3C><1bZ62IT%#gMog>ukgkNDp01+FNb))vQOhH^+2OF=BPy9bd
)I6`PYr{zWEgy?=s9yHgQxOy~s1z*w0ngmn_9J;b2T%I3hgbXQ+Lxzoy4^jw)W}H)t<sVC=5xI5^Pp|X(W!!p;iV-pRB$B%WC=@E
6wk$xFe0$Z;tcbynsbjZ5^w-rhW(bE_t_SPBWi0o>#JdmAcOYeL{4v&ILl>_^CY5OkzCkXb6Sd0B8ka&jG>J0(_H>b1<B6Qbsq`=
p|2L#A~DKN5B_i!{gi`z^4qT!k5v3C9QjeXwhQV-$}uRwCqe2&SDM1$`T2|-GWXgfvXAiuwbr$O0olu;MGCp#7j|alF_z;z_4+n`
!)?TFgvW9V1J%eE9)GJ_B53(%eFsHgQQI%bVHStEhzuPC0HA(>(;6e}QNuo_I<2{l>)0fCNZ5?;UanrB`Z0O8<sr29m@Tw0V5zYO
7|rL{@=TrW*qBisD8G5<c40;$NQ*;L&A;j!o8*+1D5DSQdq_e_;Nxl!da-I)VBKP0yV{K@Dyh$!27i4bcNB_VRS=6-ocp`Ta+iEX
$ADD`Xk;p~S!HUK0=OuQeu7R+9B`a_&ZbCr!DPXv3XFi&k%}!Ifg9=uN+xQ(b+z1V$WJC89s*pMyrGA^3o;W;Sv?<+;*gYtqRWBs
h<foMn>n*vj1f&ur`kCGbj{0YNHlPtn8sE1F395gAqFlPP=K}@x7f6?(|Ft0Kqjwv6BxGn^%uaH7uX6v|8PVUNX}@CR2yn!V)&g9
RLgMc3pDE&zoU?JUU9$?SlO<EQvb7|349XrGRJzypDaLKa_OM?D_}}#dRbeY7&I$mA<f^ZzH~pDe3sOnh$*s9w&jS7mlWbaq!<iZ
6%g}}d0Y4Wr4mda7?W#NKaD*-)$SkOEYMDCl=DONYrnyt3sAFjm^`JJ!bt4OY0Zzj*sjCFV*!WHzG)|`ELx;ma-?*IvZciVOf9Zm
9h}ea>(Vl7TLJrdA601$-=Xy#w52ZnE~Uk0N-$^!cv*`h$Eh12p?^~CGlCI9E?S8Z$a4%N6(gN_jC-3#IYJJv*OQ-H;aBB%J~4Be
RPIlo47-hiDyS|;2&6rob!LSc^99<pD4dak24Mgvea2VSi7>WlZXe0p<P+(XB_4Y0mhu``WSSyb%Q`UI!xs7;h*b(XI?o?FdQwkk
v~r_}Xfl^4IuAgil}ioCPHo?J1%dF1WIOeJ2ycp&1>@!!T~SH@S%tN!a2{qwd(&9^W!2{<^G)hS*7cKc*%LVNO2Ua)(pg(C_k|Rg
gYWG~nZ{$;ncOF#qC(ghs+yB$&i-e2LBXan(1p{PYX!W&fp|ScAl)$viCZhMECSQrxJxIO3m1g+M)n~u(|FXczW!A;^Oe|5BW$>;
vMdLqd7nn+e;qGc>tSD)h~*Kf^ZbsKUH3Yv*@!)Y)VixVNS$0~Xw`09$V5LkuslFz{^lE^&+ix$7}{p*e4$IrqOrg>9J)+)%gI7^
#8;=3o%iXkD$_|VaZ<w?Dm%V4M^(j#Pz7cE<IG^!>84py8=dm>D{G#ck^L6Kjb`pkZJwteead~ie012uchw^G-3b+?s-QMo``N_e
1LuL;m6y@>$!LsYjJd{YHUV1{EK5$&cBDbu3hq&aOQApiOdi2>GBUR5Jqb;8*$jErGOndw$0MNnUK9hyPyCz$1hgFhQhYiq-xaVd
O?Oo(JpQ{&Q8vbS|KGv<o|sn4RXDAKZ7r(IkPCFrRL&eb5#cwxFIW8?2<)PYeXjv=wktM&alUA04@!!}6Sx?}nP$IeSk{;SV-ST-
00chs5W1LsTW%h6N2!fxzR}wzC4PLRA}9PL;*h^tmD1D1L`P@QN^%$BhPOVg+&!m<+g0e3RcxBb)El*++#Efcutkrw#YqRG$;6=R
<M`Q&Pg>F6W-A7e_8ybWO%reOL@EX{a&`pv&`)T(o|0-j<@Fp|wuw6muR_9nV3gfxrnjOB6+mQ+Yv?}^O7Q&MH=GaX?E9((Eg{hK
hhvMTZ6gU0Py?Ui*%!980&@w)Cu6ahp6Y8%%kqAPY}6BI0R_t|t*<QWoRc+LI;rOpzyudKZwOMu!lL<#3*E?PP@72_^5!wV_(fL5
F}*=~Q`s%}BY24x>vIHxuB#_`qAZP6$?nS{TidyN%ylK?4P)EK6Tf3D_}J-jLdU#lD`htj(r!VGJ?)oaEe%o8vMxWOuTEzl#LpQO
Kh$3&a?BT_1oz$;P9lu32l?dSN#7ykVcq3y`rRaAD0{kyAPM7wDc2bNHj|uyPUdzNIs3=Xz=iF2FSM2Z=j#m@4nA?(Aryo-gS*BG
!Q%4Y&IPzzjxx%Q);WHPF$Pf`oWQNBz#x3fs*MS58YFIj=z#AZ$*ECIQaVo9#@S6nsV`k)<gVs6Yk-vQ&W*gu(AsT1RBb0uUT#%q
(4%*{19SWB4qZN<5ihA5!pl`z3p<5-Ns*@CY%vA?(A1FnKkSNF!g$iTmTN<-P`Q;6-e_#$Hds;lk<e%rrtrj<-f)iH_z??<dj+D7
%a7Wh;oKWjbxyx%c~vE<qm|;bBgQ{u;GLYf;ihmf>boGsVovh!y8d~L{nl)U3c(9XdR$7^YOvIayYz`iD7N=`b};p6-lk4dkBB~r
{_^xjgAA}SO^QEyGWfq6Bl$ju#wb&BtV9og!sD|m5rHXVEUwJ;$do|53eu)EE18Ubh$)qCpvSWn8ky7`L}c#Rv<if_*IQ_2g2Tj}
p}$X~<To;_Yha{Hh5^|T(n!Gk+>W}Dj}=?86mYqIEcS;<mS{#5^I4;RgC3O_V?64+z}EWTq;Pu*dO(5r4DGyfjsW?Fx_C>ie9=n2
QbKMS+%)?6HZgA+@F+O@n0v>Ur*z><1K(=qG6YHLMI#QRg35>i7Ad|bFy0y9OEZ*7JsQYtR`+$MoalnZ4jWr$9lJtnjyK1E%G=E8
hNvEAPaY11C(d}DcGHDJUg?N+{pF`7i)4ae?SEFxa+J8%c`HllC#W~}M`US%ncM$*=bx1}(n4-}<NfjiJ$@s4i|x?V5|HtJz{6x<
F7GaK*?pGUG-P9gwBEiHIv}{2JlQ?#;#D(b2LPN?4|<wb8tvZEtH@*|s}{G}`YK-YGyX1}{juSB(HHE`mIj4XJLDb&;e61hlUkno
GGI@XqyWZ|T%~GK1j#_KhX^>*yifC^2~*f4SGN|1J5xWKkgS=M^*tC@v>Jm{tjD-a8G3+Uk?Jsov=(W*@+Bf&nRbNb5hA=>+V^ci
kr@6%tW{{v0D!n|L!9=-ck0AP)L#P@pQK;pwxb?NN>b>{qKc(>4Q6*Vg9z|G3t$BokyM`^h8z3GHYwe+h-VCK2#6U~p%&SP96LuU
!`ZX!-+yzG=515W!`V}XD?b`7^CktLuO^W{oeVW!TWbK&3Ey%G^stf!*r{o|+3xpO_ngP#i!uqWWm=GZOpIYHU}USS6Xd#11lYv@
I-_t|6dhVJcLpdO21h*DW-`+H3ee~8KgMg*mq^7veiJvuXAF8p7rTiy=jwo#a8K@ODD5$&E#(2tveJ5Itstu+es#FtUolx+861V%
lm(T!oc=$fa1Z9{Pe(8QJ-k*`ampoZd@b<oY`XeXhP0vBwgs`wB|C+g&+SNQ0vUGMF^s9FSav?&3HAwUFvb}N`=;-!b89YGszD~|
0mOvgedfP(ISf|cEb<5M_=8CG4oZfHJ#Iky6wY+}*ov$k3D67qUAR`B>;M5&Zx16~UX^A=jCMGZ*tCG6#2IKermYh8L4b|!N<MVU
ftmhV5kpltJ-IN{iU1Se3@WBWY^p^AZb7&7$SO=f$R;$z>@Os4{UVcY?raEzZpRS^h6TKgr_&kqk%^?hwouXAVs-ppvYC7ukd*Lr
ly630RaCwWp!fwNlXOL4QPRH3_y<#?;|3!jZ$R$}S4Zp`#q_b*kCKF)_?YvC@aBW77XHgkq2I8I#33TkxxH%X9nv$;ia(51nW06{
4^A?@{k4|Z+ciD`hZ$&P3=zqAP|`t5rzkO1B_O5;Er#T%2@t-<3c;q^;@hYbwVfb3duDpRUl7wA(v>T#T4f}Y`;FyBThWbZoJy1a
>yXR<?S|+21A5k15?WZOI25xrM|k(bWgK;xTD13c+4Q+z7k3Ep4)HbLLN9j{K5e|O2T@|n9CWMWBm-@gY53zwIBX16>{4=%Mj#|4
vgGEHDlR?P#vG*P*-j*d7+KqFO=<m5Dux4_yEy0nV42s9vW{LF_aw4xV@|Ra#o6VkEjl0HG~QuhmAGA+1DJ{D1LewSY%l;P=)K2L
vbYdZ8nYNeQW*j?X%LS;5Wq;my=&R=m_1-0=r{fKhZ%d`t9#qHZVB3;)*T6qrdEv_G(ww&xJ7gZ;;aJ(WCzPns2x+~u_?F}ws$_?
+Hr}6V?)s*>NdT|51$~eH)G+R>`qxHK>tl`cyIVV5!Nbvfuc}g7F~VVFmEF76U7a6KBF|Nbdp>_Bx`%7YH+1*_-O~X#8yD6em`Ft
ugW;eb3mdQFouZ+M-Rqqts7pfg&<<Hj%fdwDz|5Dp8sGnrCC$!#X83iZ#JgA@*vpQ;NmYNDd$4Pe=!v_skV}_eKPTmX5q)LJ4NlG
odHwA9T;JFKHS$LFjyO`{wKMy<*{>zS?Y3gqg6ihr#9Ymit`ldn`so23HTWg$-jGIarSJRM<g>+v3m+bp5n2{fULP=H6f{7%`}dw
&TWN{57pDPALE&wBI{zHyeX9hqic+Z>4&Xex$*oAGAuS1Sk+>MqHGiB<0T@#Sjj=1bXIXc(_OgAzmZ-0RJ!_|P;|InQp0==-V?pn
CB)u%U`fdb=v9!P)U&c_pM>lS#bXg@6G;i}#;%vXnxoEaZ1cm%n1`YiZn(#?rd1G2I$*~X`YaJM3flq#qB4lTr^C26d#`mbWB>!!
&0lT?)2G{NG<&A<9lmMbE4g2rZX8tiT1?c4EZ;|}nxial3u3mh7H@B=*pZls__%p^jlAB(c%GiE;TwaV)oH?Hlplx5v<UGECUCQY
7ubR#46RCz*4rCH`mR|4`@O$W@*|g>og#70KN#`nmPJYl6$(bbM;Behkq@af<7Y`a?#r)pdnr2ovJoXG8iaPR@kG6Uye}wOKHv4K
b~v!{eMG!P|F-<ov0wx`0i_TB;<I6(fxOp`c?hPes4=zPODpp2e)(qM4@8|W)azy|@HA$bcr~z=V$I#X!!4sZBLLGg9W^!H+4H}G
I@tL+BR;_Pqy{oys{l3U_$ITND$pA|ka@G!>!1B)+6yjX2jV|@)zs8V`{CL>7@rMM*@|Ur-|MEX_%lgzdEC#iFeM{i|LkCNa;-SX
RF{m7sWAN_gm(z6A*^ro0Cu)z0`k{PaODi_K){tg0rdp?BKa?3xdmc>>uXHgxI^{d59~?bGkuPZg_@{M9sEH33!!jb*Yk6>MR`n4
s&)`9VW9qXj_>tC`+vF|I}0QM)cIy5bfX{`oA`ifw>p7o-$-zlWVScVfl4YN3rM-fmd%l@lK$`TsciG6Lx9N?fCO&Jt{G*Ln9w_{
j#pURsL{X;)oJiijOt;+sZ3C$j0Oa5bfchWIrF@Gs2>}+Kf(Y2;7>S|EwswP00E=01efC<aVvkrvBYQl0ssI200dcD"""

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
{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;JvCv#9aU_=m<rFL)$*?wNoQ!SMmG`B%QN?FaZEVq`1)~Vft}3X9mZLRVUi~<BC9YO_*=v
p&!iWLaLm^fI)sM%fv`R$XDEbEl{y7V1lR2G_4cv=1}zb^*y=b#BXiG3;WZsS@)caCa!pJ;T_7Ci`0aGq&MyhdDeqzQ%dR)C)v&f
818G4*70AdItHuK^A1rxKPLNp=U(}{$P!nVsCaHjR!&0p-KSCErZ`8!s8vFXpG3M&$E^5X-
n$2SHd`JKu<&<WT8%SC#(9;P66!Cxv5Lb*xns6jIt+W4I9eA3NIzWr$g&l9fR)5~l5G!{S_~hR83A9411~GmE1?yx3w-
>TrkiDM06D_SHAt8M!Hi@2wVOn@XY=UKISo$7bgHDtWi7g+YWEw~t<>VJPY}MuWcZtt1TUy{&ssXh7L5;B{Ze?%4TG|IpLE0RH{Z
&gy_u1pDdKrDmX~ADsID{%*C(_4GI!r~2A{6y$-
tHNJy~Ia6~@v|LK)BrnirGUu*H|7?q}AXNs+xO3__`rYY&QQkJ#;mO$=oO_|DC2NKh3P6agE;&ejuFUSCc#ia@nMf8duHCA5a1M^
@)^wTPMiqwV-bZ?jz!ROgplXN`|u@3siIwjLTfVb8%5n6E8o80~0u?MTx>4LEg__DXKTi_|mV6FCt9jwl@cWe(okk~ExAa7rPJ*2
6r&Vv6y_5$wD*$b8Ke>ijFUZ<w7@hngRo{P_*+aa=0(ZP|dh`b4qy+5Y7-
+a~TpHT~qBLH9@?Bb~&l;=*U8yF~+ayB5u5xdscC!d@IB704}#_B0kH^z1Is(6_WgyWJ0ea>aWzatuV2Z8{jJbP)uze@2yfdZ&4G
M0{STTHA}ieEbaM`c<(w6nM7&>I$xNBahVg5DwSl&Fj0LqnhJ@Dj?!B<_K-ekYv;_e3O+-
{gq6h?bXuC>inX$Aksi&2zW#l6*UFASyNz1AL7*3Hwu<nrb^_RLn96tTJw5`7TtYneG^_|Z$W>S=@XPJ2QY#Q)7Y??+<&VEZ8drP
hJ=FWi9r3gCfI%-=zcMa^MrP8GZ4rwGsP=AdnCN3-
T~z#p`N5*e8+8Or(ne~<YZ7{AmS#Ms&cijn5EtC<hz=)6j9?~Se_z465Aufx!&2FUm`}xDy^&c5TR_Y1K)^eaNMzh=sR&Jq9e5<$
Do`zM%1ZiyeX!sut&y@F>7gWnNa8fzE{H@^(r7QmtFnBGpyiAn0`kP7}CWSwLxHfUeODz#XGL&fQQ_`7$yzdwfv2#cIpM5>H{r&E
Z9hGwd!zVm?AUMuS_^7)BS!$E1)*RjKcc!>%qF_+gVP(#;$E$taYBtAy#iiy-
#06i!W+kLWqr2x4xL}M%+so{db^3F2BDB%^p4Gm{t|3E~z4~4a?XuUq6qup<usaz%hN~Gs6|)&$DqkqrplBk>bWs6$ulh-OQ7DHN
qhH_3B`HCY{1OyCBiOW4^sKN#36O&0Y0~9lcR2!Y`KDdiYi@d?eXrOA*2$#=&r|Pqs_(S2s5*D+Ua26X<8#0JmhtX8n$^QrqJXRc
b3#uwyNeakhT>5J?qpeTW0D!~8HQ{?Wv_d9kaI$O1`<ThiOfge%F^@^=K5Co{)<AJT@yTklwhxt;!3vaw3t1yeVI>qD=Y>v8MqQd
kuTHtBVg&~-o}^8(RwSK;d+vK}Jc@QL1Lb5cUnvPilaeh%3iR|qZ0QW9=W8k9J1g-9@ISH7T#;bTES_#AKh1Hyux-o_{@k>7k=$e
`mtLVq=V=4C5;MOebr%-<EP#?r;1*!{aAh$I(1n?KXL+h~ea7-zXaxIb6|9<x`f9!9%uOZLFe&Ft6ti${1X9Q@{-
r;hG~$?|O+03Np9OsQMMgoUs?W?4U}+8;*!D4{H3I=Sn{F`+_^qTHBdgWSkHuYWXg&(6X1Gv8~1da&g1fL4+ikoh*v4|6GjPa>|o
$Bv8rTnrnWC+b7Cf++q*toknYB%6gCLC}k|&u2Lz_+?;^F)h0D47M!=kyHZG+dzTAAZM?*rqom0sGuY*U2qXx)T&_v!<ff>?)J4^
dGH|ntph(ix_UhSDJOD=l;qZ5V$<}-GIQ4=>m3&f!-Iev;V^Iq-fxb6)F-
Es`3y+Vu+`)EL_lWjs`TzZkOnW&(3yKkYo1RtB})a~>5gksLG6GaJppjth3!dV3h*)!D{Ui~L{1C{6$k?TjXi}S1Jj>Y_0C`08kF
Ekew*P<5^5%0KxGbD>U=P*&(pIfh;GyApGPuR3R9vo(T?<T)GE49!FNWh^#-
eZ(;8?IZ^X`T&myo1U}kQIj5`%8kn17_to9J+qX>DupgqKNl3Xmi{gh(`lUNPr<=mC}GCk%kh$%Ke0CNKTx_iQ-
w^c`)*}#!xE<L;?PV1!w9iOrv^7G*=uldjzZs~w(GJ+@01E`cWTOEL%ti2Ab@_>U{u-
!xhW$aJ8l445~Ypr$ovM?mU%0w>|6>*6o^WYrm@E;PKtNMoBU&*?$Y2H@tiM3m9T?l2o00jOwn80+I3d`QS?g#`*$6|qTd$2U`L1
_j-arwG+OAA*XM3(UBc_zpskRk_<-a?Guh=a-
IK^Xmk&3Bd~L=Kg3jp5+r9`rOw9GG}*W6mH?Cj6wu2MQu%QLSeE`bDayP~ThAL@vsQr+WpLv~g#|h;l**tuPkyt?n!pKA?HKO!IH
dhsHYOi7#y2J#X2AwAa`Kp*QwSNhDB*`uH8a<8N3ud$nQ$TR5#0fJg6NkLr}c$pyzdYd%)DXZG{G-
PItsDebPC63ur79<%{%It1_qtO%;N=>Qh&Jmr?!1=D$=3>kaAPrn<$-
)#ZCtQw4n2aD#gm<H4|nCU5;g`0wy$@oaL4o+2114!cfvD3bW``HUj7zNGwQN5VlVXGRz^mzjm^lhr8ih>~B19=w2*8cN1GW^d=B
YQ-QaQAR%SmAJNpgdwE1d=sQu2cT{2f?fxYJ1efDGXkxjPz28O%=qX^-=2r;vd>lA{=EGC~H7rW@N|bGW66xwU-
Zp1pr<knr23UHoU{{WqP2V_7#mI`JAUOg`DfruA>F8V^RUp!ONhYer~9AibwfzcgZA3Cu+L#n#S)VB-oAj^1FoJ3FNK>PeYcRd}%
`c%X?xu7hL6X2Y5Tl>o4M|5Bnw5T^D}zdXT4twSIQW0bPzfE$2<;7WsG*W<A8)#64KM;I}q(!?ewsFjhHjYC-
A<m(20XDEz=`oIra!Dj4#?@A^ez)7|L=aN*r%1ppjbrfLe{nH)uOz+jXRlm$RBsLIxiKSEVWVo-S}|1+P6eK+!eXgl0pP-
U(Uprqy56%S}ATgi<58bi}zyN#9m4+K7X)r?dI8|mS+6jjV`-Y-
43V!EbBPzej)+5O0JY<1daz?7gQ@p>Z(ZC{eDOHkL19z2yO$BEFPGU{3rxbH{+fYYZk?GIpIC4gIkI$&VzK4xFa&HF{D_s9yH!Z8
!J<TTu<r8;!j6k=20QBQuion|Ax1T=i?J5G*GgrX~))>+|ofE+jbBzQ}@!CAHX)xSWg5&Aw@Upa9hD-<{$OH!AXYfXR~F{|+w-
;YgRHk@hq$P27Z+c=C22gqx4s~7U$s?|lOl%>|)am@&+^{2OPnj;)d8Z0ZNEl@NW@v%BInc3dmfu1#ichvbd{d<GbWK?^e(S%oqV
?cIv!?}k3b;~0E!`qC2Ctu8df2&;xaVxc1CP_ZBLy!QpH=R5`<@<{zQC0>1aIq)UET63GIe<RQ3c|P@8GDfHdDP}I_a>Y4b)iImM
;-S=W6DC~MWybBDnJuY<;1F|A_rtjMW|3tP4y>%r6Y^`lx&6O6(8>X2ePO1g~2VY+DmnTs5W&4JG>os6F5P8w4-
_5ZCMj)Yy~1Rx3+;v9`7BuP**T=JA%OH2@QumvkpZ+v9e`oV^ODiud2<R@?UrON~01jWBciGg$!Uc0Ezi^HgXrHT%RtfS-
|)pJxV~bkMo&zllP>8)O+`wEVKdMZD0#XZAJ~&6IDEylFlQO5T+|V4kU0FIhD-D4<L!SqssisqB?Dlxs}D3V+-w{HuMbbln0{X-
cTBblt_bxSu5G$4>_P77Z17{R*JoJDZ<mvkGonNvfXN)!1g#h(=(71!i|_B7rg=}z3KPE*P+$a@c{g^f@Z3}9{|TAK~oQ;hm)GTv
M=w?M)_gu!kL4A=1@FTK?aj<*=8MGlFvExO)OPp=05YDC%@Gc_~_UGrXew4V`|<gnv6?#632QUGr<Yc^b7rEG``dVZqydmp`G7=2
4Pd^6js2|juONhr?yvR=|$WTKiP$T3$vkFg{vNNbFvcF`zfn<@!Rc4aktg0mX;kPjwZD_kIyjBv;vFX*4-
A$2Mvn;HX`cLo;S__DviCm`NqXHjjfS$e{!ACb!B~!t`VHHJ@NPl46k3Mjc2b6_y?>8am)k8>Vj*BxWq`!IUp|+aW!rwVVqwPrZ1
)nEZ)^*+VBj47fUSiB@XpW2^bKfFRG=OW^pRn3ZIDBI*;jrcJqyO1mDef@y=e11qLkXhSC%07d|dY$!q())m0%*LGzbYOL0l`e?f
|%Z=|bT35QPf%gf4~+d_zfC#pT115bEuV5JJ1iIn1KHA48^QaEBC5;Fao>2Cc8s#5d}`CAbP7<=E^_4Q}T<v9+o=lg;At~o=v27u
ZWUSu~~$U6i;cML+bge-
|FW(w9r;Pt8xVSpN@SpW>{ajP=%0m6`E&snhgzN!)7Itp*kGPL1}uzs<R(V&ezePH$dO>|i$116%p3iGr}rc8>oX}IJuhDV_~U-
?8HIW_bnP2;~zjN4ydp&rEp93%W)8CuH~@mP|g7M&%37-
VeK3h(MG1Ni*l{^>*HqpI2CC!JU+s43#GPt75yj@ld%%;it8_=PP1Ig(!)gAB5n@;_KQ-
M4g}9z7ld<(~q;(Ef9$#@#zR)uwG_x5_m($XZ#eC5|{hEpGkG9PPZrXnRJp#AICqGs#G|jtFv*L@rrX?~WIjagiClQf>BZw9aAT8
^Q$b-Qv&7K@uDiXMK`kTRrcuP=$;6pHfX>Gq6WS`}~6;Os~5RvQmdA_g<&F;c}Z^6a`5lPMHrtv!wr=NYsOpjk7W5RKs-
7{oIgT$(%--M@|RjRUlU{m7244jnwy+kOC*)DJ1!u7ur$YDqw4ve?4oirK4ZmySf^+rwk=jR7j%cepftkypp33PjFLu9`7dgPw-
<#_YP(OKJ_jg(N=deIH!q-wB$b+!ai3T5h^EU49w$?*s62J6BP2&Lc6bTG6~s-
hbayA1yNeLVzpJ3ibuXI{5SYsyOkh}Pr_;L55tr_F7(_CHHM$YDBKth<hgWY)Y_f+@aYvu1ct-e(EIrO<GllqMR=wU`-
ECCvvR56CIG`^HaTsvEM)LZ_z}!R06+ocrGd(`MpDgQ7NZk$AIm9GbMRy-e<0tBg*58>Un-geTvujfEe(g)1X6K6*t+7L80vt(Ha
2>CpN_;%CQZXPL(M{hP#$F3o!2mJ>iqm^32*x-W!R;5t*7Yx`nWVk-
z7o|ArQu&b8a+2@gUFv)eH%~d9rr<IP{Y20veDJFij~XpXbBwciOzW%#c<*n7iM4(Q`b#!b&i+qHy<-k4-
p3u2#&f%8NAk(GF!$R?iBUjvgSck!_qweS>gL2|&EDql%dcUI|_#+YuG@+qi!Ytg=UM9;D5XxkV$lMerI=IOs^dMYtjP<}dL0cOY
m`?$b(0204p>%TPQt>z=)(4wg5=phZbA2p;25YyL3_M+b$sX1ez30!o#pEFjb;cwZ3T;-
}viFwi!GmW)K11A{fD{99qA#sRmnudh3Zqydbg!zV%WQ=^8FjIp`?#u0G$4HTxY><M1ONB_h$-
jOxg!}tO&AL(~50eOd@YE=T%hll%PiZsF+1q9(D0?YwgXH@XnbPvH}W0f(-L0|i<T2L;>97G<-4hjF}J4>q+o(<n=VUN-
x#&1#Qqj;se)!;;dwPza?kz)z0IhDKrfL@=gIyr>IspZo7)J;rA&oZ;4^5d|W*bf_l0JtI5!iWFg$|dQ4$A4m4p&mTFyggq8j1W7
}u^4{;3Fue^B?3ZhETNB<gc<vWkChE07Ln^3y|ZB#u>XB-9wM~~ImdgT{FyeTcHv7&BIxi+y^wlK9F5rA-cD^jyd{IG;iX+9kyHe
!!+|H<SeScotU2rj7?}**GB0#t#V=a^$9kKZ{;^UhSb{|897~l(<iD=7KQR!pSX{p2jSr~xgGmPQj-J0)aTc)9WHV6XRq5;pk-
Vjmq4cyvbSy*1|CPVoeKPNHS`FNbjbH#SzUCI-ueKY(t<{G`l$3iq<V5g+J`g7R>4p<JmAtl&@^ITT9kOVTJIUb9GDPAH+2wG2!r
%f^x_Qy<LBQjcWiYOt4qUF3Z$}-
Akul4yM3eobhaFM<oKH4Ig!;j4b#k@qh8VXqJA1oXSMSC};>yOYM_VV(<53uegn~AG&<RNeJ1FK@GJ1z5IzELeBa^I#U$jz%hin)
G(-
O}+x<FE5g~2$zEuD_GI~E=ADt0tRGrJ{9Jm)G=Mf%0TN`ef~)9HY6G7sQjh9Nv)ApvoHd$EmczQ5uytMp%V_Tk^cS)f?)MnQdaoj
lz9`mH#6-dXgA#aMmsS8Z^+wPERULUm5vE=&SH0JtqpS8F2o`8#b@#+*h#yp;7>zLNq!L8oD}R29dK-QeX=bgKbM<5;09lwjzKki
A>K$OfPLKjX)9wHQ)Q%EDmdrMWhOBsj3#`|0zTSae?ulRybqFmfz0&k=|<VrCIvc7FiEfccM^S(CrqSrx0q1bc?+fY#*b>pR*LOz
??Q2&3^X=bZDv+Iu4Re1f|Mtu*MAM2>wV^7D-|{#sZgYhxUM;8s$3lxFh(Hf2KLlIy7Q0Y@1EQ*czsyd&zl-;#+++pebZ^kf02H-
NUcVXC)+!sDa=Sr5+T%8b?XFB&z82w<gw2wmf2j}!Hd8It9qW?^ZMbm9D;_mw^KM1W2foj;&ZazxREo-EC|XZ6(;r;)%$FVW3}D_
2*}YBVGQr7W-
&?lx1jjc1(E#LofhkvX*Y+V$o95zl&Dv}H{)K*7aC4mzqiK7@lCs`*~wTWn$=Cx)SS2vyz0su&P0vw0Xd>0)mDq#rw9*8&63NVzT
AOFe$po9Bu0@y}oWHUi3J`$|w2EbN?DzI!`T|3i$3&!Bgvgg4m4V#FDMkI+&o!&`SAQ3W6H>d<|^`T~W)rrlum+<`(^-
INT#^2x@?H<zlr38d+nv_y%`yE?Hg=tAP%g-
qSt!s1sMXkvq_o=Zrxr(8bm<U4=mvJO_a@Bq{ei`S4X6aisc*s_1kxBlw+M5r+}ux??e+hKyQEdNRV=d6g+e-
`~EQ5lp!0v%5nugbbJ{1@jpg+v|o*<BaLp@iZH6umQVS@j0IiYp={0U$K(K#bTQ$FkI7da|4&>S(+u_W<A8=mLEOSq2-
XrQX6p)yD>?i1Dc$Irpf`wQE|+GJ3wrVB))ny&4LW?zFAOmTnw5g-|3bf>F#@>eRV^x_$MFRC<JZMre-
6U+Tp2Y}PqZOw&>?_bV_8OH7aGm53uHc`~(7^kt>%1XEgOKL)+r1i?RfmUtiwazMrhpbV*$`f6UNQvSR8d4juqUN1)}S#&49z^e*
MnD%;hFPP6V%3)M_^Dd_4**}iY7TPAuXMyv&Y%~a2Mj(CsbM#<-
v0^><2^eaEXLva5<uP{$45~SMaHE3{2iahap2jFKZB#M~LP=D4F7y<^nT3eEU}@llf>>0hLpE!Ob@F$U^&o)7z)<<nMvu3f?k=!2
{doSQtTiGt2Bhqoxk2(Aqb<a2t0k{xBUA0U754%FmC0R)Je^NQfu?(!Vyl1(90ik%X%>A=v%T21iuhbnT>6!7x853qK3bFbOT}RZ
wF-CiUV8kV#RFu!7edG0k4VB<9G}{ZjOszzv?1gGu-Yb539GX|u7>81`{E&<yeNiQgcrMakMZcOjx-5A-
99w(XB1A6a*^yq0nC0DbJRQ%`rm_n;87f@=tM7X(?e*$MHe$n-
kU|1nfq%YB!T<8!J;N~n)q9&>UY)2K@RjKJMq)Ih@CNn2@hG;9KS8X&XYinjx{M<8M82{ntWqrq5`+J*<tOPIh3Cgs*YMt62-
4?PhGaD>5GrPq3Pj0Ls(0C`1)n0lgz^!lE5+UzH%K1?(`#8_yzrp0%XNb@Je(8o`OKy*YbWP3|rt|Q*-co-
=n2YfKodUY<rmE`IR_H>Csfby-ouqpNtij#uaneZkdvXP2?2!uX0SWLuNFaI_h;fl)l3wZYdX@fzF@+rxL(77_v9<hk+-
vKt>$0J9J1fiN(5PY(T|}pa$83e%(KF8`$v~Qp++eE^Bd~us9@EIK^a|gkfP>OaLK}fqK;4lpI9Ht<a@(7SRhKoPn_jQ<__#0)bJ
PgCi`*zfC&6+fQBjPw86@S^{!NIfh0alK#f63`kcyJ*Mx}Q!Bb}+aZ3R_(TL46TrccUMtWkY29G$Qti+iP0__69(WeEk`>l*ON1`
KFQ=*c^W1g!@)SirAD}j_x*xSxoFk_Hc3QEpCMNg`?a!f9$LHkA9^OM$7m!Q|z@{zOy^lm&gmk3NG#F*zF2z{*xq{PdQ}RA*PZX+
zlS;w)+<gcsY`h8;KXd`GlQH&+1AaSyWAJVi&BBZF1yq!f6-
ff6Y!)B}^KUB?yhh3&x`bY#0GsL~*(tF0thLb_4+Q4D9tLzh(4!8~WvQ8?4dYV<aCpykewE?gT$Aq`pE;ez@)MNkSW{X}wLaIm)n
TFB*tJ>@%t5?F+R=N@y~(<Vk=>wlkLaqw$rDCyUu=gb`p}f%q{WzV@?a|zB=kEm`0b&zX94&|*l1&y?-
)U|POt29l#gV0siWbBC+_xeuKJSY{gL|McC8Q{l_MoRhK5nW`c3Y&Nch7t`)C>Y4ihnmtN5iLksQwP*f?{N_)|e}wrq1eIk*4i@H
ec^U!j3BbPzwVnaN&;H3e?r*K*r%eDkLlZ^WLflG1f?e2`iA;!z=Se<*tX*nh4-yymtXbNrhedU*vihhHc8&BlbE9DW&iTp7-
P3_1U+jMDwYs41=Yz6>KL{CpgEZE1ph_Wttea5W!a_ByA7KeHxnHX`+7-L{WZ^S(Fw_{#Pw5*iAjDrdSdHqCUhuyVBLg-ue|2qcz
RO}i&x4V!RkL2|m2td4@Xw936VJu908*d>ApdKqf$7RE@NsqAUK=Gto0P$F-
JVgk#ooPw+Qna936t30zDI%2S9(Jshp#*!nW*O}sEHi47hutcZWw=RijeZCc{@eZoG8}Dyj|5h0)px4I#!R3Go7+Y)?hZg&4$wqK
lbpm=p|E|@NIy6d4ykE}JI~AN;)%ZdzdYxgpNWBjYi=OG7%?JVeyb59tiWLOeVjQ<`aGk6aY2g%R26*?Bmq6LmYet8}N?HJNzPN5
<v3`Qz6`QYjDQ8)I!v+Fnz5{_fk=z1z3BJq2<ez{wWk^i)n*Fp=G3-
AyFaUhba9>$h<`Z%8D2M`~Q=zR=W|~Zei6WsTA;JW`9iEq?9N#nS)_D<Na*&1>1XJOO!n((Mc^Nyk2!!oDjvTouyLf_4ERa;-
J1_O!qkG3&CT>I-
&V*C!gTK+=!Ru`f%l4%uGbb;$R|=5u85_hvN&yj#fnL@${|I0@>`PG37q@0M$wKhGmI%YL_WoE3ozE|(Skv>QJqzN9BA=xricNRu
{J_xP8TYHrGh<$l=Y@N7WXj;)*o$|=6{j(<nFC50q4}bF5Tyr(8CX`Jw*#M_bIfe2>y|t0_0PA6P(xSW2Un%l%`Lfwb~S01GcpsV
b!|m0z6w7eDlDO==$%L9-TsPwqLEPNby8X-9XVdgigrkA)l>Ap=0;H*+zap38yvgFyBMLwc5ZpU$QdH99*}-xN$Yre*?@5vEw-
rubA}));D-q}=ZR==kf>SeSZ{o+hklf&WHyVOr?`|(0`MR-J%edN&~viThCW{oHj{Mv<?v}r{$UP(!z^H~fjGZ_-r-
AFDgss+5!Cw&3x~K(LH*iuHdEm2-PgvJ5sY=gReh=v@2~b|(5{YHfk1Wi*&}*f;J{*cfk_)LX<q*xH;e*sfQTX)NhW#R)hql-WG&
yR@0hScb{JJH{FObqXO|!CsO9+M?U{{};ANbjnAsC;A8CRuWN3*ESf|i|q++!T%LQDaDNi>6l8U#M8|T+>Rd$0Q7;bi}O<=ewPr`
<>*+KDQ>*9GN6w}3Wh?LMSZ}ip?A_f&8s2ZgVCL0S7KeJvWXi6U9@923e=kr{Gw$s?Jio(_zqLKOXh^>V$M@6u~L8&m>&b<14g-
6q1+LMKLH;`FiAkGA8^OM!qx&|Tv!4_w0-Q{n6UHQ^y59JsoHH0$|np<+-xRB#~Y-
MG4rp*7XP|U{{<Y`jMDY4=gG{N67UpYmp9Pa3r!KbM87-
lH|M6_3AF64qtxTN&DU0jmw+Jz^f!4m;ZfiBK!<^2wyPOSGCymCntfNWAvu7<Zb@L3E{Jw(BkNsHMZmnq%2w+KacLB5smhGN*5UT
G9~=)5SwRECX1&|HF2y8IL(4FI%J-(@b2f;yVU`CG-RiWs+vDn5g=wp(PBMxQDOaCE-u+$=ULH2Y-
t`_0u@AYN&uYdD}Clrce<^O7du3&lji@5wRlhQFYuMyv7yZe1ZFf3?J15=qDYJd9*>&-
DIZ>|u>1Rl!!Kfcl7GsPqn@&TDx=BpGrg!cwGy=0tNUFR56)Z6ni0=hb=xhF3zQ=N)G?6l@K6RRoCCsH*%m`hH45a0}if%nXbInf
mJ;KPoHS7s3WxRR!2VYqN56a6fBfNQ{Q1mY>sq+BOR|7BzCft>uZwVk(;=L~V4ktUzP5{!U&4BHJoKjzOuV0{Qv9sd$ec@qpeK43
`xb1Zf6cmo0IF?3euKf>_L`a4ap?B9VcNJQH9s*o%MGB^CDXo2d&-
p)!$AXbo%O+5fe~gg~M(L|4s!3_%)3N)%{Z6KoHhAr|3f7Sp#)OM4IEayF#F<(1prx}m6dSG*;1qIngcfoIe_-
G%Lk45pp?^?%IRSw4lOB1E=jY%%raKUYg)D7)#F2IjpD5pf6Cgmn!Z*adLzUfu2{*;RgfYj>fxBxQ0M?EwL?$*B=@ext=scnQFp;
=}6uin95v6^AT9qu;TpwV#|#1wypek`9#L)Wwa(x`45j9aLbOS%uvXk+9*?7GfIu13Yi;t5%qIZ0qn43Zd84^Yx!13Y`apeSVJI_
OBtoj1{~LOp8)05YEuu&*xG(mQr%&?=7pbn}tkZRvpp=KP2;55%|$>nXQF>rI2^VSzFIPp3*MoVY?2_*Eg?ttkD*z>Ooi<djz|DA
CjC3D<jQcE>Ny+?=u0=hP~I%*-(E&;l}HsF=?gE2~B*FCJo=PnegzLNRkh*8MqpMBY*6*DFN3(5H^-
T?BBS^$fh;))qjZnGIAx5y8`B&#0OT7m63<0O+4{&uDu#ycrn>S*B~B;!*e{BV5fJHk0=8|%e5=9%Wp(<1FBf)!E6K%&Qlz(&uzy
AU~HU#6Ekb709*P^6YVfpB1&#%1@vJr-
)()iyP7L(ifdyj%Ba#K#mT^(s|KK+fZ5i{)G<CZ^GSIjE!S&IPsHauHIk7%yutE63L5nepH7rK6eDGGTYzQZl&a1PLO;s*uHmNeq
l1r`1RN-9u(OUTYT8q8SB3wzoXFE){>8hJ?Y$2E8g9#T=jZ&}cLXmoO~W@APevMK0O>!;;6b?Ma^1lc)?%1CD-
08HkU{RuJLJ)rh8_|BQk@D2ueal3eK&X{;iY#X_r+<(Fd*58j<BH<l0GvGicnsy5edPQ#Z&wk-gqS0d<tFtC0F4aGEqVG6kSIE@3
)G?jE1-
%>hI8|^)>;^*P3c_`)6!u=m*zdUz;icK*`?eg!e7XzaJd;g*mjuo;^Z)X2mn5Qoh5NPhNpq&Y$SL&vy`!XG?hh(=N<Xdv=&TbOnK
(lSu(eK5}??o>KKwL3@Syv{%tnDv+)r)}Pe^x(QGqd#KFJQtyqEP-AnnUIPUoOAZ@|2nRW-
>GUrEf*Nl<GCjb=7Fdz*>obEzEzXPTd?H$g_s;=>ej<&@=pSH<hQ0@M{stBzG6p56JI@6ym3v35BRL^4XgsisN(^w^k{5{_xD}Sl
HwRMV2Ll?!3~Cy|)_cZ$@|C9voXpmc5Wo+!Co5@$Yfe+k*z&~gKu&cJK^4HyZWE3o3@gt=CA2bCoWhw$4=x{XoW}h@^3K8zhFdFt
?6$j0vXg6tuL_-PyI*!6J~MK}Cvt<3o{G4-lYREz=a;X=NsAzEQ^&BA2XxZA!;;;s<u^;JQ=mi71f+t<Qjo$E@aZc_FaAMgyY-Fw
c}a{2z>)oCl?m@-
dQj5!rolh>^vGe%Ztm#03`#S?g?+a(C0SVygUhB7XHG><@9pQ0^cZz!=)A`JPQof^7AE)m=lpdXb%0LHO%6Req0*68fQ(#{6KtX2
i%-
~K+Y0g^WnIz>mWVmSwgXX;S;c2ATHRK)N6ZN&8k*+Z7T$$03J3Qoqy{TG!~u7zi4|CZfc`g{hzPa#4+WE&m`%d(G3Q(2CtY(n`}(
!Es!+zNaR*$5ddw-XyC2_KQ?hB(Ed{_1FS6tzy)x2UJH_Ln;9-u89Q!$X4;jFM&N^IfSfo(I`(;-
Tmn5jl_3HJ;2=d$8uJaT?ReQIm3lEMr3&_1*@pj^NG&Y&U0KKF?$YG3ZIc#gK8@N3O{@mUXW)DC8bx-D}u*Pgi-
F%ns=w{GhF*%vRUf5Nt-BatQ)@y4jPDuRe?PKFh*9DIdxTjlFj5QAn`M@s!6ZuChC(M&)F89TobJX`T2bUdjsXqG^wObanKmOr(-
bc{*%AxM7S=KWBZx0&1QC(!pFx$UF7n>G-1l@Iw{MF5%sDx-
7aiA}zIBif9peWf5H?e^Kha9ndw@E6}0e^m}1MtSOAUqk|09Fn4(6xlgQu_WXg}OY~d|aHBrbS|3p)S=ajBE<_m_(0A!My$uo&{^
vYI5j*^)J((VV<j6>J5dkwDtyny05EN^`yGBsVmMtQ4=$nuhzORtEMCjp3O9npWLSGVp|(d8<XAjE%+1csPwa0C3nTXPEL<vSH<y
WEYe+b5ce}8+9YMkQcf>1&$3ptW_>k|`^M(jv)aim0L8WBh$zc7ZHtZA?tC^LyOz96SZ&$OFb508PTMYGFFm_&Ge0M`A$KV=pQ2V
{$cEzF!KG^DX4vGa;KI`cb9CMwqqWYNdU)LghRpTq?B8nbrBqQX2PPnp0Ea)4xuP6qMI!uES*HTof;EK7XJ<YGu(F&Aj=`679&%R
><vPKhxWC}fQX+2*We=b+C1kVavZ6r?<Kp|std}iTpfAGHU+-+t-bnr~<kuo}zSq?%nwCC}LTTZBHaub?-
Xtb!CdJF@0JBLY>nXGIqV^cEY_Q0o012tAEyT7Jbc#^v8s2c{eTbxQtB0X%YvDOcFmdwad2G4N^vyV5#(DD3y~RWf&>fHsddIg8i
5Mm8*m`%mEw|9sE5~p5uGQ3&E<z?V<EWAND^2q!bdH0;(uKZ1<|>v?P;37l>%MQS2<3qecfI?T&#Vnbm$)UF`Ha`YW`|H(_}N1c3
aF>;#4uw-%6tws(y8dXHf7Wo2ySouGOP9pdw9IQ^F)EoFAgow(QN?gk7Nd1d#Kh5ja&1M0<~>N9d#3xj@jHHTQPo6P-
jVlqjYOCtjPp*^;?5+SsSd0`){s?ZIC1a%O6*JKe`q9Wm{bdJD1_Av5e*5>x9Pnv`pk>+SzzZ!)wbPRg3U@)oT4mN1q)p`5B51y-
9r&k#PGhx;SK*s^tQ(`P!&O?_S+wJuCFikixBdhXWo(CuJJS(|Z2qwgdp0MYCFNwel2zR2Tz}1^h;<t59oI!hEMTV#(Eqww{#cxi
eb}_0dwHS1}xb=7c|_!0ehT9V2%vGfNV2o^ro;F0eM4jAU#utpVu95L|vdPPcOM1@9!hnti3RS(F`Zz#T=t`vP;u0KaG6zrC34I)
Hj;OIhd$qVXa>Qu|G|!_#YY`52GN7W)n*e%?dhao?c9_o(1xy<tz(XV?HWMTsPjkl{xE)kdn|3oV%pN0FirFL*OKdBM)C^zsgGLw
93(yKC_UR;QX44ygX|c2{JtN=$#e>Up;0VtfisEG%qH6?X-
s%EMamz=%d6gAQ*hk$=4g`g#ZKSwtHeUeAypNEELKxqbg==!*Q|`vno8-
qU*A?GmBjgkOT|&3>2{P;&nFR)JxZ*Ubpb_H~sNhIT>hL%5~>C@k9$HN!o@rmt?JWo>lG$B5Fq^noloB@^b^t1pArE{#zv{{1LZ`
HXA^9z}tcWj&_Sx?-V1ic3cykPvf9A2Tlm8kowrd0-
bm;jc(l*IibqdMPfr0Q`bLtC>3Op){VHF#QGmS88A<`i4e^{u=M}68$X6`GiYb-e<s9K&=n~#36At&%-
(J>CcLFHucO&5};|0W&!ar0TVgsEUr5c?FB1+f+k#a(wNI(oHbnuj5cfe?a)}H_;`%%^niy8%v{Sx2sjrFwSGT0K%*1|T{jWyD+Z
_EnC*t9|Gg6wFYM@PRte3j4`428g+s|6smDmIyMQL?XPjQ>$NL}hVKPx`N^ZSG%qaOfh^QfYkUG;_3hhf*QHT4m4X_51u&!rT`+4
q13-
3X?d*XENejD5*{B&&HffX_9V;(ZRbah&(Hp#gPWsDNu%6JyALE~%>mKm3oo<&Nc2sma*GY+04o5A}K9p_FQ;9>eoVjP1(hZbgu7V
SfD2%ib*L^Hp){x8?_mqmjb>~=F?m*Zv0)sL+a0dl_Z6i$ZvMy0cULWHiXDV*{gsgt)v;&;eQ9xiI)`XAcQ?CKKTrKk|K_0)KlAN
;ceMr#usEq>JO+<q+vx$|6JVVs2Y`<pl}Ov>^}HB|Q1_K1i2%zGIH<zY9pm>u3LX0pGN5_-
RY`FU=5ivX50LqkDDPqd~<OEgTJ2`v%LP7y<=q4)$kMH`4l+{GkGsI<l%kd4xL!D^y}&HhibTo%1Bt7-
Wpe}fuWq~i#LK#~xNb6=3_qTWGaFv$>CDd1?uoD-
>;)5No(J7oM)2d$ULdeg9Mcm#Okx*q4N9e~O=@Ccop^WV0EiZcPWS5sGDxP}(6`6S~l(bB;)Xii%JC58Ti9z~cq{?w~tLh(%y<xE
!&O)}tGb3LWO!bpC8TUmJ|@~1;}ZPCiMTu=oN6m$z3WPgT?8Mt&O7@`?nL*BG$0)%g{!Lf$m=WW*9{dF3bdAVIvD!9C1ygRrZ^gQ
>mS2t|ifts{m@jRys0tualw-DOK(5>aun)4&pk|xTiVyN`I6K?mwnvfd;xj_ng!;Mq(rnAps?XW%hPh0>p*w@2M__2|k6yGjWS<c
8!gLoF)gi7P5pxDBUyJ==-
3&@O>jEe<_H4Dgo{e^$0V)v<7yp$ToO$EjL$=&{AX7vywsaSgOCrM$|R5vKKX*Vw^iLCgcWYc&RW?1d>$ledD{<>eXW55IS<8(_j
xZFNZn(AO6xZQ2F&lbKg>~40Aeb&<Lm@y*EAv54^kwX(CjT=*US14^@$#&o8+dAhgcK`C-1B2i^NB1-
g>>;PGum=JO%+TTvB_RrEyz!HGp5JJvt}?xQARAvn^jK+~sFY{Zm$_M`zJxi|_T^HNk1Y(aLn=iFooowYQ$u=VY97KVFt%N_{zZ?
9e)kvIdNiXXM6g=%Maz_4$alXGiHkQnA3!R-zRrprg8&2B8&Ze7r*f!_0~uP!VE!J2#o1}}-LIA-Vc0=fO5(1MU&NI>f)@B*UuWw
S1b=vGS+|k)ji)-8bj2DaCQd&^hLi?78d`+y+014y`THu_h`sL%Xky`!#ra-
26Nys_{M||9cJ9a;O852ifdo%=d^Yw_)Xon7tX^nfNxj&At^3`-
MjIC>A&~_;AAkEwJ22&5d21j^9=E`0TtpdEr|*ejf@;2t=BN290rXooW$nok9c*6FBk!8XGg!-!A|;-
2tDmY=9|Fb_%z$wVCZEJ|53XS#kGwf{h8K7DZXlM-Td_`FE#gL)@di<*!nmr(LS61JQ4`Et-
;&DNksC5D5yB?uTu$tI7b_~_6z}Aq>)38Fv3Ti|irGin#<jqJvt5&vS`&Q@745kZP}42S-
RJ?!dG<mRC&z};xz`g6cSiT&lO(8>UIxnfFZf+C9QO0yx%PO)aua8t+VVcDHee}-
z)odhVq?c6&f6&O^_Eqbg`|wZ6rLL&jPP<u4eO^&+&=~BTqEFN-WrZIj!T%$JIGebd7fi2@vhgog_z(3;>W`1aju$GdVs-
V(Xn(!<Ljur-
<3D<k)au5V}7Ee=_%R^9nqClAG(Cv2_mR7h>D3|%aC;QGD;)3DHsW`8duj&o%fc6rRG3xFTdo($c|)Zm?P6F5uczC>6}E&)#43f=
6LT`g)-WbW@tOupe}ji2g)A%qVZRE^iL;=|8^%kN7=PF1Ov%lH))LIC+n@tsv}(b;PONBE9ecs2QR-
2cr#RqG4H5S80sA0;V9DF@;y{aR@eF%;orbvIyZT)M((Iu5Ri3k-%dmfz|}lAzMPrzq1{#lTm-
s4$qqn>S#7*US{;k=&s|E={zOzm-y&HA>4-AZ<X3u!nI=Aash&~jpI~^yC9T-
`4?%+gN_>W!8=O=0>PJ!__k$8)1nFqqb_8)?IEvBos-LhabpE^sT^TplIT|omKIaYMsegqY36nl+>1e>ZrEu2{u8GTOXkGqkSYh|
}M@Y-
m2e_rTjkJQYp%@nc#Ri*)>namOCpfU8Ylg`To;NOOwD(wb<E9a&)QvUAyPo=yw3zO+_^en$8{Y=}Xc1@8QANE<vA0#oDkfks*ki+
$%XH4A*LgI0gj_%=N9A6UJ6+b#-kxs!GW70SB~G1QLo>>xVZC$3e<-
!IWJC?J<gzRch)=Q|pJgn%`bioxGChz68gN1?+=t#2JmYBW{$bL^7b#bI>*-
4V#n8eA;zM1_8T>P1A5qgQE8GEFsK)l!^)~+QD=3Ho^pR5pJx3EUY<SsH5LZ~0E4+LNAp4$ZYsG%91-
N16c%2ySsS|tEr|8*BZ3%BcG;V<Bx`|kZq}PDS@p}^160;bx5X+|+6U<<9!+rSbgMDQHvp(NWO>C>9+-
C<#y|>J&%^+>0or}1Ly*SS+AfTk@SQYlt(m=x4qBFLvB})NAL05o&6KOZi!Z@iI(P=D+faL;P`2r9wPz%=-
<A%b~6}TC7+xCq{FPj|TcMciUvzD=xvZrKznUM)()|L-
BVLV|jnUSn4{W5uxkWwGY8I%;?!orpMuHmIg3_Kxo^1@c2S?WaOLz`&yq9T}ROM^)?R4C|M^E$6dHy6DZnW~7qu63+R5z4%nJ@iQ
*W*uGzleP>uK>O4AeFLnc&fF){d#(|cx_dJVB4dsiDWJVg3ne!jjEPj&KN<T}R$;=mf-Cn$44Dfr@dNdM3}H!1DiNJNa+OH&-
N;^9JrQn_PBtRQQsTx6&?Q<kuLQMI<=h?BYEqhkJZbI`^M&4MBKQEv8sJ^S;$XlZc#UXC@E&X;$oJCjWSkxtRpUsnKnL5Pba|IWi
O1}(_OdnSM<DbLS;h<O&#dyB(i)D9a=z=b?Pif}ax{Zaudm0g`;oO4_qB}_cofR(kBW>Ghb5zR^cO~@_%Y@sGeLsNJW~jsmP&*^f
YAur$ei|BW4kKMK0f%`Cfm&{_2ZMA2_?h*H1C+*>^JOWNtxYOb%ye|g3~z{#u$Y)@(X(stUjI}Rd#9qWGSZ-(7-
#jP91=Mx~ZJS3-FO#9v{o$TC<(bsv<A0ROdHGZCtVCORORtjb&#Os2koANCX1OXp}c^t%_!KJZPJ#=pSy7vXS<)#T>?7eI#aX-
F?`Xi|`P`&`KEQm5O&#NL$v_CT}fj_Z_jtJ)U99>JWKtoYt3o9>^w%B4#U?AP}{ddcct9*EP-FC`5MvA-
|(=joZ!6dIPXtltaDP8x#g-
Yy}`89Nzi5f~EH@7Wf}>=`6T*XC213@0}DiUlW|>h6fL)5f&KJ+qc@y9K5xf|F&LHu}YF+?Ig#MKg^_N-jmw8AAEZ-
O(~Z{>}FL~HHLvZy#n~C>X5v8jWI}Lf^+szIo{o%98?J}Q21xF=i_bqJ%5r0{FWIF?Eh#HljdNvXr0hy%SQv-
?D~`&CgLcm;XU!5=#hVkahfai{s@jBIuQEtELKKE27@cI{xM6cC^xsv+V>8ydrm-
I#b%fHn9_ER*HStU_B#Xu4Z;|P7kiYd08(au5s3oZbihHRw_P;7(JcLY>)Sj1uNXTNDffznVI|puSjLdCTzlsp&?wS(6s;Qhu$KC
;?&kClPIVTKF5WUjlbwm(fNni2buc)mq(e~I$&814s(w0RL$14aoknIJ%V9g*OchkSF&PoR2vME`=dy};O`_j<LA<M<b9+`!Z`}b
r`CLb`{2@0riD+rH(Lw)%e&=9Ll?0^z>~LyS`)re_nZml$Gl7h3<T-
#?_D&ujCc<8gG;eDl_o+$@cLiQ~^~Npq$u>O0i{@UiPnP!(fcXR!lTsK~B3@N`Y|UvkJYU?AWZE9Yb<x;ad|rgv^f~m{ya2SA$i;
qJupVqxjn5i7G_G`5({lRmI#bQco;JfF0rd5%$=5#afWqf*AHzBbLt!WAJbxc5)00}h2Rc2Sd;=|f)3fWr(LH0H?EW@~ii#xpVg$
Lg7^|=5>Zf23o$W91Q=d)CYeBO(5A-
zt$^nHH?ME}=q_|oC`k9@w=Vn(zj}CoZUBs7J;UHqijvTnuODXy(FEnEEFp|NQuq>;OQ+eNDqyOFC0kl-
x@Ft*KN(3S`DmtthQQS;VXbedMPF>bwQG8|NzW#+)d^gpLLS9Sl&0KFR>8Qv&wm6Xr4OiO%LCv(A26HXK@%`lCWafr1GOe!QI3qr
dUd8Cw3HSg%=SebHBE6Bn9DbCckM++#Q7e|2x2bQegV-zylU@P5f9S~%WITI{?1R1PLIhg718eV34?vr^UYI296ZeELE~c{3o49q
<p)&D<S7N;zE|2Ud?<;t6mCNty!b8eQk_IU9Z^FWb(*h`PcdCWWT&u_cdYq}64KfWAJlhHZ0y*>lqd0J7$%v^&T`AR<<|{2e2~Yv
kCbd_UI$kDys{Z>9PHl@2%fs>=s2@_9p!j0~fWqNeFoSP0PBN!UB=Z(NSS_70B-
@iTeBSWS>_4B_syb37qljU+3*S8S@Sb~p2U~^wCyZ)V?7^GUgCvhl!z&p`H^4h`tM*Wl>9H!9O~QZc$(<N(n*Ms<ll{h7svw-
p#uDp467_m1A;D6VEtClux=CdH8I$oSq_yVfUtJ%E=_h!iNo25Z1N?0;Vg@)ZFc95qLA9ln6}8hN_qChTP)u&3g*yft76H9pTClr
K?`AHB$ph<S3puf}7Bys}Jsu0p-A8g6Uk>fJW3|zLk>$dBwU}9C`#I4LpF+zaN(?-
%uuG6tzlY!M#z&z)VqpbBy`B%={P}>2v3sa3*XwPKXA-_~iJ3~%tR-69;N-
k^5{|@)=6yxUQ5dH@g^<g{^ai(qf#E@|C0+kx!snyfScup>EpGRU$8}O&CYz^NdJa6==kO=W!eZ0E8O3484vCS3`12;?$~W?#3)J
8A1Jo!@<K%tV|CXQU*XxfeYG{RWrwsL{oVeaI;~e6RQFKKGa6FSj?=1l<={X<lhlPPKhXoMT%Ko5KQ>)UrA6x-
ACnEiv?^d(OEh#$&bu94cPlmamzk^leTnEM19i0`SN<PH7=C14d$%q|dNd7M~LZzZzXCfo_;@~X^;65{Mh8j!QeT0UnOB<`^tO>q
}RH@I=92%@>mZxgXGse}|a=fcHPUj=Ev#hUB*@=7rU3I^<%hMQaM~Hx5Sh(h;6;J_AsrQBPLBBP+H3}r+NaTsgq!M-
{EyGHY?_@1BbGC!<@KQr#&V#bt?eA{K2s%Xly&)Tb@Fs+3DM_Lilo3D1B3M%>ANMuc#>SmiDis1{cYz-
%{p#gwuzO5PA0t{)+9~l7?^t7fstTjLN2&xOmO&3P4vn^0%UjZa5I>BaVsE^u!Oby$Z}KQQyn!2UQbKDRjJxG<*f`Y{p=X-
0LNT=UGRZqm&vKw8`yZZprCL8b(H>Bup#CNJ$yn+7-
$7qpnKt&{ORQh`1ivr!aoao9y}_EIHCEr@>UP?a&ej=^2}E5ydSv_TPG5w<+9tuAt1E&sjAN>kahOcN6$!i0-
R(tJ)rm>_wP`Ng{&;*9h?5WY1uDE?bg~+oZemV>(zuWCIT-h`qxG`@7pETmR`)2~`)=*PvX0NL!7{D*0^oz&07DZb{>=Z>bwr6m-
W@-
CaUI5qGPE=KC7K~$+}0h@Adp`o3pAKO_x%s$W9I6fKgQsq)RGACk6!Ao+YANIBaly5*Bk$6?^XB+_)*pdu!BhA0LVq8zAEreiCQ(
4!A56`C@T9@ijjL}r6<DgY=tt2(MP4ko`TJKJaLM57++=?XFlK;G}Bj@=5?oxnB5%o>Wjh|KvR8AYmHZM5+Ai!UskN;g|RnLHyV7
W@I;6VtKzVH3R(k3L^wk11i(=abf9Yr;ir1C4vUhe)27e`8xl@LX56$<UDWf<x6?~v`XCgqrCYR-
%gDq42bh7{w=V7#aJ>2NOtB<E>PH2c$kL1<Zh<w*Z`$|fm_H6*t1jTd#kwV~0!UvmE<_0^N_YCCq$|$LnLPjH@LGiTl@idCMnUm#
cA`H@>c?4%;_<WVB;~H)$d=?W?ETr4?$d#7?s}oUE1C#^Iy0Mk>Rsgnm&ib=1a|KPECYPL*%nnX=b*d*gL=Z~0I~|l59xs)$^}1R
0LR$IP|I&_69Z@B&yU)M`nrZT&Ypd-
{hHEF!eRAwC*I6>>8@rE+!{VH3@&3;nsCrEu_C_3HczzQZ=Hb3(k92b(Ye5lgT=A$jdb+_c#JhgL?OZvV+&ziqT+sHnCRsnY}sMH
b;Uop1nQO1KKV4E;Mq8%p`QtZp~rByl;}KDX*iM*ajNZLQK!|kG901L^J;V{@J!<t{i|pg-pPGJ0SA5#$h>>N8)kMyywlPe*=@<R
3P&KiSXDrg%#*R`eC>bc%5L*Cgh*KtVy$kzUbnU{n`_!rl$L+WvlAhP%m$+wYloC>Hr{rcb#M}~3yBV`BSt(b?($M_c<rP}t_pAG
J1jjGY@?+I<ASov3|3CMaYgT)p&e{7QYT=OB;V?;khy6NLq%DHc}c!`j!^82#d|PRG`>#%ahcN=3com)y#$~z*7h2hpc^@EW2uR4
ep4r7AvxG}p2*IlTCseg;k}#)TWd=+4L?Bu+By7!JSrMNW$@>3B(uR?&*fC*7jKNu`R*}!^y}-
d?dp)rHLzU#Xig&1ccv0mAf{G624Wn?Z%@1~<~4cG{D2JxH_w@9K8SRD_B4GIM_ZM{wyiZRzcKxZb%n(2-
66{r4uMvz6{sKRz3yM4U5s6u-;JyX`AEgJ%x8UGpZE?SBtFYQcoS`YsM~U1yrQ-
4W*&xmHWst*hQ1y%QN#i5rp~lJE)_5}J+z?HN*#Lp^2JpS+;d)2&Yb$j;o|-g_*MKExl;L-
m@)%nm)jw3`eC2L3<Ksle>8$a7_J2c@NXKRflGKro(y)DzKcvvMdarBt2-iBNczu${#?h|$^de1EilJ=F^<_0{$b5^f-
Bh~bfAV4@&MQ!iJq6urs)G<SNhSt048Z;YddANJ@0?g+sy#W>v7r3m#vFIZ6yu)qE_Zf0oBhNT#OemT&%_%P&}8Ioa5U>)=q+L1k
w%!X`lG$mW{^bQmKN%Za_h5Y<y!2zTdh_!1&3_`@B_)(u=A4)n1uP5Ckgl{2$f57>Q}&G;s*_O@n^uUrj}3Q8Ns&KhOl`xu)JC!n
QWN2ka@zQatGzm4I;Scy4G5CQBD}IwwgU$$&`@nN0JinpFy({y*uFtdXh-
q5;|od7$tyb9vDgv?l=^ahlZKN&gdde;<pYiaXX=kFqDfQ}1%J*r$~FsbAnCmt4{P0$s&i-
2hgr^Uoaetx@zuWE$ka{ckFSFa{C<oK>4VL*JqFsu}-$Ph@l9tq91pxoesnONLrd#KgrZGlvnrc3h`s$`F4joGDyFeEF-
&$wkk;6(KV_@t;ua!y*$KcQRA8qML8sFvWvptUK$WlT(p!zt3%=tN5P5CU0x7aIYQ9eh?f?akvk&9F1P`z|%B#;S(FkB+{7Am}f+
c_#Q7$-)YynDX<K;5v&01N<SfR2MJ&F1LwK<aTZX+r`#jU#+w%Q^dZM&8cWS&ILbo3#}6QC=JQDCH^R<i-
kQZf@G%z}s*VdLt_{F_UO)9blX3Lqes4I=3qH<iB_M{tSZeSAB0z;7n9~UP%TAUuakHnA;nF6gjV&xwH)1kbk<hWFQ^tA{s`91C@
d-)T8>yN`Qd%RX^ku1XQZ|7>1FJ!v+2REKV=PU9G8QdRN;G}8WIW`++N~79oHN`f(+5>V`Ibh~-
#8bFaG&_vF#wBqVKnN88wx!xL(_~kU*nPn`s&Jg8Q=Opa_f9M<@Z8da1h_KEfBZB$H$L6(>Fdo=!BVRr`m^E%x+xaZ52KvjB7tJQ
hNPT2d3Pjw_H*61+Lp<DEHrOWF+D{7y2O=$5q#E_u(_SuiAYu?x2V}0iYADbsnnncu1ve-
*4h_z@OKxGbh<K!VxgeX+WUyR$zEKcc5!cz|EboEoC;<&scXlPvm%~H{mZj>lSVpTxf>(TKu#qf^h6AHsMTtbPCo&{D;f=kg6Sr$
_g$kgK2mo7}oz3$OM@|tJ!leET)MC!r0>?YzlS$@Lm&&qb1Cnktrt0@ZhO$l7%<I&9gyEg42@xjy2Q;NCpV)33NqY3V@BpyAUiO=
k|MYihdYg;Y_XGC_nxPzVL=~tVtbL_byt9wmLmt?fK$Rk;o`{wvYYl1E(a0-_jP#?S4THf^s#$E3*2f+*BYTKk)s<AtC{bwez-
Hl3Dt1Z|t|V<`7vHGRX@)5LBv#lc(i5fuXulmh2^c=uH-icxq`a4P^QOm~+IADtQ5{kZD_IG7)!&4Vw{E+sFY<?@9Rh^*N~*U!SA
8G>yzLFyK#9Sb4_|odd*{q*sCu@Lg+!9L+-7Zy`EKfyN&D6g)37RbNK{NZvh`LvE2500H2O0jv80V#4revBYQl0ssI200dcD
"""))
assert integers(AUX)
EVEN=AUX[-1]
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
H=12477171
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
res=num-H*den
shift=max(0,max(abs(z).bit_length() for z in res)-120)
a=(-((-res)>>shift))[IX]
for i,x in enumerate(S):
    k=6-sum(adjacent(x,s) for s in C)
    assert k in (4,5)
    p=(q*P**k+U**k-1)//U**k
    b=a.reshape(-1,2,1<<i)
    u,v=b[:,0].copy(),b[:,1].copy()
    b[:,0]=p*u+q*v
    b[:,1]=p*v+q*u
report('all extreme rays',len(a),'residual',a.max(),flush=True)
assert len(a)==2**18 and a.max()<=0
gmin=Q(148873,500000)
assert P==1703502150000 and U==2**40 and gmin<prism_bound(int(P),int(U))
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
for typ,cap in [(0,4400623),(4,4385233)]:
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
assert digits==2189100948844670
print(json.dumps({"interval":[f"0.{digits:016d}","0.2528"]}))
