"""Upper-only cubic Ising certificate. SPDX-License-Identifier: Apache-2.0
Modified on 1 January 2027 for K. Huebner with OpenAI Codex.
Joint fit of the local test and translation identities following #430085.
Use the negative square and exact cross terms in the distance-two comparison.
Numerical refit of Gram seeds, plus the extended radial calculation building on Perez #429695.
Modified on 31 December 2026 for K. Huebner with OpenAI Codex.
New reflection at distance two and a layer-even projection in the small-momentum sectors.
Modified on 30 December 2026 for K. Huebner with OpenAI Codex.
Changes from Apkallu Works #415108 (b7e92b81): coupled vertical-pair
basis, secondary transverse trial, tangent bounds and inner full
increments, per-angular-index resolvents with common corrected moments.
The following attribution and summary describe the upstream version.
Modified on 30 December 2026 by Apkallu Works (chelindos-eng).
Adapted from K. Huebner (huebner21-8, PR #398135, 3dcb88d58977), which builds
on chelindos-eng (#375770), n8butcher-debug (#373701), K. Huebner (#302393),
7fff-zip (#294671), nikcron (#267373), and Z. Qiu (arXiv:2611.31872).
Changes: higher-precision Machin 1/pi lower bound; adaptive m=384 reciprocal
square-root series and [0.101021, 0.171572] high-eta domain; second-order
chord 1/(1-w) >= 1+w+w^2 in the low-eta axis integral; longitudinal minorant
extended across [0.82, 0.88], [0.88, 0.93], and [0.93, 1.00] with Jacobian
factor 1/(1-eta/4) >= 1+(1-v)^2/8 and per-index 10^-4 resolvents; refined
trial parameters (alpha, gamma, phi); 8 Newton proposal steps; rational
upper bound 0.22400718.
"""
def _u_print(*a, **kw):
    kw.setdefault('file', sys.stderr)
    print(*a, **kw)

import math, hashlib, time
started = time.monotonic()
from collections import Counter
import base64
import lzma
import os
import sys
from functools import cache
from fractions import Fraction
from itertools import product, permutations, combinations

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

if not __debug__:
    raise RuntimeError("Run with assertions enabled")


def report(*args, **kwargs):
    print(round(time.monotonic() - started, 2), *args, file=sys.stderr, **kwargs)


def payload(text):
    # Only numerical tables are compressed.
    return lzma.decompress(base64.b85decode("".join(text.split())))


import json
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction as F
from math import comb, factorial, lcm, isqrt, prod

def _fpow(r, e):
    if isinstance(e, np.ndarray):
        out = np.empty(e.shape, dtype=object)
        out.flat = [r ** int(x) for x in e.flat]
        return out
    return r ** int(e)

def _inv_pi_lo():
    def arctan_bounds(k, terms=48):
        lo = hi = F(0)
        for j in range(terms):
            t = F((-1)**j, (2*j+1)*k**(2*j+1))
            if j % 2 == 0:
                hi = lo + t
            else:
                lo = hi + t
        return (min(lo, hi), max(lo, hi))
    _, a5h = arctan_bounds(5, 48)
    a239l, _ = arctan_bounds(239, 16)
    pi_hi = 16 * a5h - 4 * a239l
    inv_pi = F(3183098861837906715377675, 10**25)
    assert inv_pi * pi_hi < 1
    return inv_pi

INV_PI = _inv_pi_lo()


def require(test, message):
    if not test:
        raise ArithmeticError(message)


class Poly:
    """Sparse integer polynomials in r,s,z in that order."""

    def __init__(self, value):
        if isinstance(value, int):
            value = {(0, 0, 0): value}
        self.t = {i: a for i, a in value.items() if a}

    def __add__(self, other):
        if isinstance(other, int):
            other = Poly(other)
        out = self.t.copy()
        for i, a in other.t.items():
            out[i] = out.get(i, 0) + a
        return Poly(out)

    __radd__ = __add__

    def __mul__(self, other):
        if isinstance(other, int):
            return Poly({i: other*a for i, a in self.t.items()})
        out = defaultdict(int)
        for (i, j, k), a in self.t.items():
            for (p, q, h), b in other.t.items():
                out[i+p, j+q, k+h] += a*b
        return Poly(out)

    __rmul__ = __mul__

    def __sub__(self, other):
        return self + other*(-1)

    def __rsub__(self, other):
        return other + self*(-1)

    def __pow__(self, n):
        out = Poly(1)
        for _ in range(n):
            out = out*self
        return out

    def quotient(self):
        """Exact division by s-r, canceling in descending powers of s."""
        out = defaultdict(int)
        for (i, j, k), a in self.t.items():
            for h in range(j):
                out[i+h, j-h-1, k] += a
        q = Poly(out)
        require(not (q*(s-r)-self).t, "nonzero remainder")
        return q

    def table(self):
        require(all(k % 2 == 0 for i, j, k in self.t), "transverse symmetry")
        a, b, c = [max(u) for u in zip(*self.t)]
        out = np.zeros((a+1, b+1, c//2+1), dtype=object)
        for (i, j, k), v in self.t.items():
            out[i, j, k//2] = v
        return out


r = Poly({(1, 0, 0): 1})
s = Poly({(0, 1, 0): 1})
z = Poly({(0, 0, 1): 1})


@cache
def transform_numerator(i):
    # Q(r)=r^i. Clear the denominators of the tangent-line test and
    # cancel the double root at s=r exactly.
    deriv = i*r**(i-1) if i else Poly(0)
    a = s*(1+s)*(1-r)*r**i - (1+r)*s*(1-s)*s**i
    b = (1-r*r)*deriv - 2*r**i
    p = (1-r*r)*(1+r)*a + r*(s-r)*(1-r*s)*(1+s)*b
    return p.quotient().quotient()


def chebyshev(x, d):
    # Entries are (4r)^j times T_j(x/(4r)).
    u = [Poly(1), x]
    for _ in range(2, d+1):
        u.append(2*x*u[-1] - (4*r)**2*u[-2])
    return u


def polynomial(coefficients, small):
    # Write t=6-r-1/r and w=z(4-t) or z(4+t).  The two arguments
    # of the Chebyshev polynomials are (t+w)/4 and (t-w)/4.
    d = max(j+k for i, j, k in coefficients)
    by_i = defaultdict(list)
    for (i,j,k), c in coefficients.items():
        require(c == coefficients.get((i,k,j), 0), "transverse symmetry")
        if c:
            by_i[i].append((j,k,c*4**(d-j-k)))

    # G[j] is the coefficient row of 4^j T_j(X/4).
    G = np.zeros((d+1,d+1), dtype=object)
    G[0,0] = 1
    if d:
        G[1,1] = 1
    for j in range(2,d+1):
        G[j,1:] = 2*G[j-1,:-1]
        G[j] -= 16*G[j-2]

    # K[j,h] = [v^h](1+v)^j(1-v)^(m-j), by (1-v)K_j=(1+v)K_(j-1).
    # Odd h cancel by transverse symmetry.
    change = []
    for m in range(d+1):
        K = np.zeros((m+1,m+1), dtype=object)
        K[0] = [(-1)**h*comb(m,h) for h in range(m+1)]
        for j in range(1,m+1):
            K[j,0] = 1
            for h in range(1,m+1):
                K[j,h] = K[j,h-1] + K[j-1,h] + K[j-1,h-1]
        change.append(K[:,::2].copy())

    # Multiply a symmetric Laurent polynomial by a+b*(r+1/r).
    # Only nonnegative powers are stored.
    def step(v, a, b):
        out = a*v
        if d:
            out[1:] += b*v[:-1]
            out[:-1] += b*v[1:]
            out[0] += b*v[1]
        return out

    # power[h//2][m-h,u] = [r^u] t^(m-h) (w/z)^h.
    powers = []
    start = np.zeros(d+1, dtype=object)
    start[0] = 1
    for h in range(0,d+1,2):
        if h:
            for _ in range(2):
                start = step(start,-2,1) if small else step(start,10,-1)
        table = np.empty((d-h+1,d+1), dtype=object)
        table[0] = start
        for j in range(1,d-h+1):
            table[j] = step(table[j-1],6,-1)
        powers.append(table)

    degree = max(i+j+k for i,j,k in coefficients)
    out = np.zeros((d+degree+5,max(by_i)+4,d//2+1), dtype=object)
    for i, terms in by_i.items():
        n = max(j+k for j,k,c in terms)
        P = np.zeros((n+1,n+1),dtype=object)
        for j,k,c in terms:
            P[j,k] = c
        g = G[:n+1,:n+1]
        P = g.T @ P @ g
        H = np.zeros((n+1,n//2+1),dtype=object)
        for m in range(n+1):
            H[m,:m//2+1] = P[:m+1,m::-1].diagonal() @ change[m]
        q = np.empty((2*n+1,n//2+1),dtype=object)
        for h in range(0,n+1,2):
            q[n:,h//2] = H[h:,h//2] @ powers[h//2][:n-h+1,:n+1]
        q[:n] = q[:n:-1]
        # Multiply by the sparse numerator, then cancel (s-r)^2 once
        # on the full array. Multiplication by r^d centers q at row d.
        for (u,v,_), a in (transform_numerator(i)*(s-r)**2).t.items():
            first = d-n+u
            out[first:first+len(q),v,:n//2+1] += a*q
    for _ in range(2):
        for j in range(out.shape[1]-1,0,-1):
            require(not np.any(out[-1,j] != 0), "quotient degree")
            out[1:,j-1] += out[:-1,j]
        require(not np.any(out[:,0] != 0), "quotient remainder")
        out = out[:,1:]
    h,k,l = np.max(np.nonzero(out), axis=1)
    return out[:h+1,:k+1,:l+1]


def packed_transform(x, action):
    """Pascal, transposed Pascal, or both midpoint children on columns."""
    n, cols = len(x) - 1, x.shape[1]
    assert n >= 0 and x.dtype == object and action in ('forward','transpose','halves')
    left = np.empty_like(x)
    if action == 'halves':
        right = np.empty_like(x)
    for start in range(0, cols, 96):
        sl = slice(start, start + 96)
        z = x[:, sl]
        bits = max(abs(z.min()), abs(z.max())).bit_length()
        bias = 1 << bits
        # Each field starts in [0, 2*bias). No line contains more
        # than n layers of pairwise additions, so carries stay inside.
        width = (bits + 1 + n + 7) // 8
        total = width * z.shape[1]
        fields = [int.from_bytes(b''.join((t + bias).to_bytes(width, 'little')
                      for t in row), 'little') for row in z]
        def unpack_row(value, multiplier, shift=0):
            raw = value.to_bytes(total, 'little')
            off = bias * multiplier
            return [(int.from_bytes(raw[i:i+width], 'little') - off) >> shift
                    for i in range(0, total, width)]
        if action == 'halves':
            # Keep exact midpoint numerators. Division and flooring
            # take place only after each endpoint has been extracted.
            for j in range(n+1):
                left[j,sl] = unpack_row(fields[0], 1 << j, j)
                right[n-j,sl] = unpack_row(fields[n-j], 1 << j, j)
                for k in range(n-j):
                    fields[k] += fields[k+1]
        elif action == 'forward':
            for j in range(1,n+1):
                for k in range(n,j-1,-1):
                    fields[k] += fields[k-1]
            for j in range(n+1):
                left[j,sl] = unpack_row(fields[j], 1 << j)
        else:
            for j in range(n,0,-1):
                for k in range(j-1,n):
                    fields[k] += fields[k+1]
            for j in range(n+1):
                left[j,sl] = unpack_row(fields[j], comb(n+1,j+1))
    return (left, right) if action == 'halves' else left


def bernstein_axis(p, axis, a=0, b=1, den=1):
    """Integer power to Bernstein conversion with Pascal additions."""
    q = np.moveaxis(p, axis, 0)
    n = len(q)-1
    common = lcm(*(comb(n, i) for i in range(n+1)))
    scale = np.array([common // comb(n, i) for i in range(n+1)], dtype=object)[:, None]
    x = q.reshape(n+1, -1)

    def convert(v):
        # Apply the lower Pascal matrix to the scaled power coefficients.
        v *= scale
        return packed_transform(v, 'forward')

    if (a, b, den) == (0, 1, 1):
        out = convert(x.copy())
    else:
        require(0 < a < b <= den, "Bernstein interval")
        used = np.any(x != 0, axis=0)
        v = x[:, used].copy()
        reverse = b == den
        if reverse:
            a, b = b, a
        if not reverse:
            v *= np.array([a**j * den**(n-j) for j in range(n+1)], dtype=object)[:, None]
        # Transposed Pascal matrix expands powers at 1.
        for j in range(n, 0, -1):
            v[j-1:-1] = v[j-1:-1] + v[j:]
        if not reverse:
            # Every contributing term in row i contains a**j with j >= i.
            v //= np.array([a**i for i in range(n+1)], dtype=object)[:, None]
        v *= np.array([(b-a)**i * (den**(n-i) if reverse else 1)
                       for i in range(n+1)], dtype=object)[:, None]
        out = np.zeros_like(x)
        out[:, used] = convert(v)[::-1] if reverse else convert(v)
    return np.moveaxis(out.reshape(q.shape), 0, axis)


def lower_r_table(q, a, b, den):
    # For exact integers w and a rational c, returning floor(c)*w + min(w,0)
    # gives a lower bound for c*w regardless of the signs.
    def lower(w, floor):
        return w*floor + np.minimum(w, 0)

    require(0 < a < b <= den, "Bernstein interval")
    n = len(q)-1
    common = lcm(*(comb(n, i) for i in range(n+1)))
    scale = np.array([common // comb(n,i) for i in range(n+1)],dtype=object)[:,None]
    bits = 900
    reverse = b == den
    if reverse:
        a, b = den, a
    else:
        first = np.array([(a**j << bits)//den**j for j in range(n+1)],
                         dtype=object)[:,None]
    second = np.array([((b-a)**j << bits)//a**j for j in range(n+1)],
                      dtype=object)[:,None]

    # The affine transform x=(a+(b-a)*t)/den is implemented as two
    # diagonal scalings interleaved with Pascal matrices. If the second
    # scaling is signed, its input is exact.
    x = q.reshape(n+1,-1)
    out = np.zeros_like(x)
    used = np.flatnonzero(np.any(x != 0,axis=0))
    for k in range(0,len(used),192):
        ix = used[k:k+192]
        v = x[:,ix]
        if not reverse:
            v = lower(v,first)
        v = packed_transform(v, 'transpose')
        v = lower(v,second)
        if not reverse:
            v >>= bits
        v *= scale
        v = packed_transform(v, 'forward')
        out[:,ix] = v[::-1] if reverse else v

    return out.reshape(q.shape)


def lower_table(q, a, b, den):
    out = lower_r_table(q,a,b,den)
    # The first projective transform on the r axis commutes with the two
    # positive unit transforms. Floor once before accumulating on s,z^2.
    out = project_lower(out,11 if b == den else 18,24,500)
    for j in range(0,len(out),4):
        chunk = out[j:j+4]
        chunk[:] = bernstein_axis(bernstein_axis(chunk,1),2)
    return out


def halves(p, axis):
    # Apply downward-rounded de Casteljau to batches of parallel lines.
    a = np.moveaxis(p, axis, 0)
    n = len(a)
    if p.dtype == object:
        left, right = packed_transform(a.reshape(n, -1), 'halves')
        return (np.moveaxis(left.reshape(a.shape), 0, axis),
                np.moveaxis(right.reshape(a.shape), 0, axis))
    a = a.reshape(n, -1)
    left = np.empty(a.shape, dtype=a.dtype)
    right = np.empty_like(left)
    batch = max(1, 84000 // n)
    for start in range(0, a.shape[1], batch):
        cols = slice(start, start+batch)
        x = a[:, cols].copy(order='C')
        y = np.empty_like(x)
        for j in range(n):
            left[j, cols] = x[0]
            right[-1-j, cols] = x[-1]
            y = y[:len(x)-1]
            np.add(x[1:], x[:-1], out=y)
            y >>= 1
            x, y = y, x
    shape = np.moveaxis(p, axis, 0).shape
    return (np.moveaxis(left.reshape(shape), 0, axis),
            np.moveaxis(right.reshape(shape), 0, axis))


def project_lower(p, c, d, bits):
    # Replace t by c*x/(d*(1-x)+c*x) on the first axis.
    # Multiply by the positive denominator to the first-axis degree.
    n = len(p) - 1
    scale = [c**i * d**(n-i) for i in range(n+1)]
    peak = max(max(abs(row.min()), abs(row.max())) * w
               for row, w in zip(p, scale))
    shift = max(0, peak.bit_length() - bits)
    out = np.empty(p.shape, dtype=object)
    for i, w in enumerate(scale):
        out[i] = (p[i]*w) >> shift
    return out


def splits(p, small):
    require(p.dtype == object and all(type(x) is int for x in p.flat),
            "expected integer Bernstein bounds")
    table = project_lower(p, 1, 1, 230)
    left, right = halves(table, 0)
    del table
    if small:
        part = project_lower(left, 27, 32, 180)
        del left
        low, high = halves(part, 2)
        del part
        mid, top = halves(high, 2)
        del high
        rows = [subdivide(child) for child in halves(top, 0)]
        del top
        rows.extend(subdivide(child) for child in halves(mid, 0))
        del mid
        r, s = subdivide(low)
        del low
        t, u = subdivide(right)
        return (r+t+sum(x for x, _ in rows),
                max(1+u, 2+s, 4+max(y for _, y in rows)))
    # On the lower r interval retain precision through a z^2 split on the right.
    a,b=subdivide(left)
    del left
    rows = [subdivide(child) for child in halves(right, 2)]
    return a+sum(x for x, _ in rows), max(1+b, 2+max(y for _,y in rows))


def line_depth(q, axis, bias, max_depth=3):
    bias = np.uint64(bias)
    a = np.moveaxis(q, axis, 0)
    if a[0].min() <= bias or a[-1].min() <= bias:
        return 0
    mask = a.min(axis=0) <= bias
    if not mask.any() or mask.sum()*5 > mask.size:
        return 0
    x = a[:, mask]
    for depth in range(1, max_depth+1):
        left, right = halves(x, 0)
        if left[-1].min() <= bias:
            return 0
        both = np.concatenate((left, right), axis=1)
        bad = both.min(axis=0) <= bias
        if not bad.any():
            return depth
        x = both[:, bad]
    return 0


def reduce_boxes(q, bias, preferred):
    # Replace one coordinate by a lower surface, using positive
    # Bernstein basis functions of sum one on the omitted axis.
    for omit in range(3):
        if omit == preferred:
            continue
        a = np.moveaxis(q, omit, 0)
        if a[:, ::a.shape[1]-1, ::a.shape[2]-1].min() <= bias:
            continue
        # Keep only slices that have a nonpositive coefficient.
        # Each block of at most 24 consecutive active slices is
        # bounded by its own two-dimensional coefficientwise minimum.
        lo = np.minimum.reduce(a, axis=(1,2))
        active = np.flatnonzero(lo <= bias)
        groups = [a[ix].min(axis=0) for ix in
                  (active[k:k+24] for k in range(0, len(active), 24))]
        assert groups
        stack = [(np.stack(groups, axis=-1), 0)]
        leaves = 0
        high = 0
        budget = 8
        while stack:
            p, level = stack.pop()
            active = p.min(axis=(0,1)) <= bias
            if not np.any(active):
                leaves += 1
                high = max(high, level)
                continue
            if not budget:
                break
            p = p[:, :, active]
            i = np.unravel_index(p.argmin(), p.shape)
            scores = []
            for j in (0,1):
                n = p.shape[j]-1
                k = int(i[j])
                if 0 < k < n:
                    low, up = list(i), list(i)
                    low[j] -= 1
                    up[j] += 1
                    d = int(p[tuple(low)]) + int(p[tuple(up)]) - 2*int(p[i])
                    scores.append((k*(n-k)*d,j))
            if not scores:
                break
            for child in halves(p, max(scores)[1]):
                stack.append((child,level+1))
            budget -= 1
        else:
            return leaves, high
    return 0, 0


def subdivide(p):
    # Balance the first-axis endpoint corners separately on both halves.
    n = len(p)-1
    a = min(p[0, ::max(1,p.shape[1]-1), ::max(1,p.shape[2]-1)].flat)
    b = min(p[-1, ::max(1,p.shape[1]-1), ::max(1,p.shape[2]-1)].flat)
    require(a > 0 and b > 0, "failed corner bound")
    c = min(range(22, 43), key=lambda k: abs(a*32**n - b*k**n))
    p = project_lower(p, c, 32, 62)
    # Each stored entry is in [0,2^63-1]. Midpoint sums fit in uint64.
    bias = 1 << 62
    q = np.empty(p.shape, dtype=np.uint64)
    for i, row in enumerate(p):
        q[i] = row + bias
    del p
    stack = [(q, 0)]
    count, depth = 0, 0
    while stack:
        q, level = stack.pop()
        index = tuple(map(int, np.unravel_index(q.argmin(), q.shape)))
        if int(q[index]) > bias:
            count += 1
            depth = max(depth, level)
            continue
        scores = []
        for j, k in enumerate(index):
            n = q.shape[j]-1
            if k in (0, n):
                continue
            left, right = list(index), list(index)
            left[j] -= 1
            right[j] += 1
            diff = int(q[tuple(left)]) + int(q[tuple(right)]) - 2*int(q[index])
            scores.append((k*(n-k)*diff, j))
        require(scores and level < 80, "failed polynomial bound")
        axis = max(scores)[1]
        k = line_depth(q, axis, bias)
        if k:
            count += 1 << k
            depth = max(depth, level+k)
            continue
        leaves, h = reduce_boxes(q, bias, axis)
        if leaves:
            count += leaves
            depth = max(depth, level+h)
            continue
        for child in halves(q, axis):
            stack.append((child, level+1))
    report("subtree", count, depth)
    return count, depth


def nonnegative(coefficients):
    den = 10**12
    lo = 5*den - isqrt(24*den**2) - 1
    mid = 3*den - isqrt(8*den**2)
    for small, a, b in [(False, lo, mid), (True, mid-1, den)]:
        q = polynomial(coefficients, small)
        assert q.shape == (259,128,65)
        report("built polynomial for", "low" if small else "high", "eta")
        if small:
            check_integral(q, coefficients)
            report("radial integral checked")
            check_longitudinal(q, coefficients)
        else:
            check_high(q, coefficients)
        report("starting Bernstein conversion")
        q = lower_table(q, a, b, den)
        report("checking positivity")
        boxes = splits(q, small)
        report("certified", boxes[0], "boxes to depth", boxes[1])
        _u_print("Positive Bernstein boxes and maximum depth", *boxes, flush=True)
        del q


# Lattice Green integrals. The two parts meet at GREEN_T=98.
GREEN_T = 98
M = 384
GREEN_B = 18
GRID = 10**17


def times(a, b):
    out = [0]*(len(a)+len(b)-1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    out[i+j] += x*y
    return out


@cache
def negative_exp(n):
    # Bounds for exp(-n) with integer n >= 1.
    m = 4*n + 160
    d = factorial(m)
    power = d
    total = d
    for j in range(1, m+1):
        power = (power*n)//j
        total += power
    require(2*n < m+1, "exponential tail")
    return Fraction(d, total + power), Fraction(d, total)


def pi32():
    def atan_bounds(q):
        a = sum(Fraction((-1)**i, (2*i+1)*q**(2*i+1)) for i in range(24))
        return a, a + Fraction(1, 49*q**49)
    a, b = atan_bounds(5)
    c, d = atan_bounds(239)
    lo, hi = 16*a-4*d, 16*b-4*c
    size = 10**28
    r = isqrt(int(lo**3 * size**2))
    t = isqrt(int(hi**3 * size**2))
    return Fraction(r, size), Fraction(t+1, size)


@cache
def series_terms(n):
    # Coefficient in units (t/2)^k/k!.
    return [comb(k, (k-n)//2) if k >= n and (k-n) % 2 == 0 else 0
            for k in range(M+1)]


@cache
def short_product(d):
    if len(d) == 1:
        return series_terms(d[0])
    x, y = short_product(d[:-1]), series_terms(d[-1])
    out = [0]*(len(x)+len(y)-1)
    for i, a in enumerate(x):
        if a:
            for j, b in enumerate(y):
                if b:
                    out[i+j] += a*b*comb(i+j, i)
    return out


@cache
def integration_data():
    m = 3*M
    den = factorial(m)
    value = term = den
    E = [den]
    for k in range(1, m+1):
        term = (term*(3*GREEN_T))//k
        value += term
        E.append(value)
    return den, E


def short_time(d):
    den, E = integration_data()
    a = b = 0
    table = short_product(d)
    for c, e in zip(table, E):
        a = 6*a+c
        b = 6*b+c*e
    u, v = negative_exp(3*GREEN_T)
    scale = 3 * 6**(len(table)-1)
    # I_n(t) <= exp(t) and its omitted series is bounded by the
    # tail of the ordinary exponential on [0,GREEN_T].
    require(2*GREEN_T < M+1, "series length")
    error = 6*GREEN_T*Fraction(GREEN_T**M, factorial(M))
    return (a-v*b/den)/scale, (a-u*b/den)/scale + error


@cache
def large_coeff(n):
    # T_n(1-u) from the Chebyshev recurrence.
    a, b = [1], [1, -1]
    for _ in range(n):
        c = times([2, -2], b)
        for i, w in enumerate(a):
            c[i] -= w
        a, b = b, c
    half = [Fraction(comb(2*j, j), 8**j) for j in range(GREEN_B)]
    poly = times(a, half)

    def moment(j):
        return Fraction(factorial(2*j), 4**j*factorial(j))
    v = [w * moment(j) for j, w in enumerate(poly)]
    # Uniform bound on the error in sqrt(2*pi*t) exp(-t) I_n(t).
    x = 2*moment(GREEN_B)/(2*GREEN_T)**GREEN_B
    y = 3*GREEN_T*negative_exp(GREEN_T)[1]
    z = 2*negative_exp(GREEN_T//2)[1] * sum(abs(w)*Fraction(2, GREEN_T)**j for j, w in enumerate(v))
    return v, x+y+z


def long_time(d):
    coeff = [1]
    norm, err = 1, 0
    for n in d:
        v, e = large_coeff(n)
        coeff = times(coeff, v)
        upper = sum(abs(w)/GREEN_T**j for j, w in enumerate(v))
        err = err*(upper+e) + norm*e
        norm *= upper
    u = sum(w/((2*j+1)*GREEN_T**j) for j, w in enumerate(coeff))
    lo, hi = pi32()
    require(u > err and 2*GREEN_T == 14**2, "large time integral")
    return (u-err)/(14*hi), (u+err)/(14*lo)


def green(d):
    a, b = short_time(tuple(sorted(d)))
    c, e = long_time(d)
    i = ((a+c)*GRID)//1
    j = -((-(b+e)*GRID)//1)
    require(0 < i < j <= i+3, "Green function enclosure")
    return i, j


# Finite spin calculations. Bits 0 to 6 refer to the central star.
SCALE = 10**12
CORE = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
        (-1, 0, 0), (0, -1, 0), (0, 0, -1)]
SHELL = [v for v in product(range(-2, 3), repeat=3) if sum(map(abs, v)) == 2]
SITES = CORE + SHELL


def select(x, indices):
    return sum(((x >> i) & 1) << j for j, i in enumerate(indices))


def place(x, indices):
    return sum(((x >> j) & 1) << i for j, i in enumerate(indices))


def parity(x, mask):
    return 1-2*((x & mask).bit_count() & 1)


def group():
    for order in permutations(range(3)):
        for signs in product([-1, 1], repeat=3):
            yield [SITES.index(tuple(x[j]*s for j, s in zip(order, signs)))
                   for x in SITES]


def front(diag):
    def height(v):
        x, y, z = v
        return x-y if diag else x

    def reflect(v):
        x, y, z = v
        return (y, x, z) if diag else (-x, y, z)

    require(set(map(reflect, CORE)) == set(CORE), "core symmetry")
    left = [i for i, v in enumerate(SHELL) if height(v) > 0]
    right = [SHELL.index(reflect(SHELL[i])) for i in left]
    fixed = [i for i, v in enumerate(SHELL) if not height(v)]
    require(sorted(left+right+fixed) == list(range(18)), "reflected shell")
    return left, right, fixed


def difference(i, j):
    return tuple(sorted((abs(a-b) for a, b in zip(SITES[i], SITES[j])), reverse=True))


@cache
def congruence(mask):
    pins = [v for i, v in enumerate(SITES) if mask >> i & 1]
    require(pins and mask < 1 << len(SITES), "congruence indices")
    patterns = []
    for axes in permutations(range(3)):
        for signs in product([-1, 1], repeat=3):
            t = [tuple(s*p[j] for s, j in zip(signs, axes)) for p in pins]
            lo = tuple(map(min, zip(*t)))
            patterns.append(sorted(tuple(p-q for p, q in zip(v, lo)) for v in t))
    return min(patterns)


def fourier():
    coeff = {(i, j, k): c for i, j, k, c in FREQUENCIES}
    require(len(coeff) == len(FREQUENCIES) and
            all(min(v) >= 0 for v in coeff), "frequency indices")
    nonnegative(coeff)
    net = defaultdict(int)
    for indices, w in coeff.items():
        net[tuple(sorted(indices, reverse=True))] += w
    den = sum(net.values())
    require(den > 0, "positive normalization")
    local = [0]*len(PAIRS)
    total = 0
    for d, w in sorted(net.items()):
        if not w:
            continue
        if d != (0, 0, 0):
            j = [difference(*v) for v in PAIRS].index(d)
            local[j] = w
        a, b = green(d)
        total += max(w*a, w*b)
    return Fraction(net[0, 0, 0], den), [Fraction(t, den) for t in local], Fraction(total, den*GRID)


def form():
    bound = Fraction(UPPER)
    ratio = Fraction(RATIO)
    require(bound > 0 and 1 < ratio <
            sum((2*bound)**j / factorial(j) for j in range(34)), "coupling")
    constant, coeff, integr = fourier()
    constant -= integr*(ratio**2+1)/(ratio**2-1)
    pairs = [(0, 1, integr)] + [(i, j, w) for (i, j), w in zip(PAIRS, coeff)]

    den = lcm(SCALE, constant.denominator, *(w.denominator for _, _, w in pairs))
    obj = defaultdict(int)
    obj[0] = int(den*constant)
    for i, j, w in pairs:
        require(0 <= i < j < len(SITES), "pair")
        obj[(1 << i) | (1 << j)] += int(den*w)
    for i, j, w in EQUALITIES:
        require(0 < i < 1 << 25 and 0 < j < 1 << 25 and congruence(i) == congruence(j)
                and i.bit_count() % 2 == 0, "equal correlations")
        obj[i] += w*(den//SCALE)
        obj[j] -= w*(den//SCALE)

    # Symmetrize before conditioning on a representative of each orbit.
    signed = defaultdict(int)
    for order in group():
        for mask, w in obj.items():
            signed[select(mask, order)] += w
    den *= 48
    rows = defaultdict(list)
    for mask, w in signed.items():
        rows[mask % 128].append((mask >> 7, w))
    return bound, ratio, den, rows


def core_transform(h, powers, neighborhoods):
    # For each of the six leaves of the star, count its positive shell neighbors.
    pos = [(h & mask).bit_count() for mask in neighborhoods]
    values = []
    for state in range(128):
        center = state & 1
        k = 0
        for i, z in enumerate(pos, 1):
            v = (state >> i) & 1
            k += (z if v else 5-z) + (v == center)
        values.append(powers[k])
    for i in range(7):
        bit = 1 << i
        for h in range(0, 128, 2*bit):
            for a in range(h, h+bit):
                b = a+bit
                values[a], values[b] = values[a]+values[b], values[a]-values[b]
    return values


UPPER = "0.22399618"
RATIO = "1565166737733966/1000000000000000"

# Integral bounds are computed before the local tables.
def _logbound(a,b):
    x=(b-a)/(b+a)
    assert 0<x<F(1,10)
    D=1<<1800
    num,den=x.numerator,x.denominator
    p,s=num,den
    K=501 if x>=F(1,500) else 211
    u=0
    for k in range(1,K,2):
        u+=(2*D*p)//(s*k)
        p*=num*num
        s*=den*den
    # floor error per term <1, odd-K tail at most 3x^K for 0<x<1/10.
    return u,u+K+1+3*D*p//s,D

def check_integral(q,co):
    global J0,J1,Dlo,Dhi,Jalt,YDlo,YDhi
    d=max(j+k for i,j,k in co)
    assert d==128 and q.shape==(259,128,65)
    den=sum(co.values())
    assert den==1833356545410
    m=384
    l=q.shape[2]-1
    norm=den*4**(d+l+m+3)
    w=np.array([[comb(2*(j+k),j+k)*4**(l+m+3-j-k) for j in range(l+1)] for k in range(m+4)],dtype=object)
    qsum=q.sum(axis=1)
    Aw=qsum@w.T
    A=Aw[:,:-2]
    # Integrate |z| exactly at the polynomial level, with INV_PI
    # scaling the entire nonnegative odd-moment contribution.
    odd=[F(2*4**h,(2*h+1)*comb(2*h,h))*INV_PI for h in range(l+m+4)]
    odd_den=lcm(*(c.denominator for c in odd))
    wodd=np.array([[int(odd[j+k]*odd_den)*4**(l+m+3) for j in range(l+1)] for k in range(m+4)],dtype=object)
    Aw2=Aw*odd_den+qsum@wodd.T
    assert sum(A[:,0])==4*norm
    scale=10**24
    def coeff(b,m_loc,inner):
        eta=(1-b)**2/(2*b)
        t=eta/(4-eta)
        assert 0<=t<=1
        # Degree-two lower Taylor series in d=b-v.  All three
        # coefficient recurrences operate in a nonnegative basis.
        s=4-eta
        e1=(1-b*b)/(2*b*b)
        e2=1/(2*b**3)
        t1=4*e1/s**2
        t2=4*e2/s**2+4*e1**2/s**3
        def times_t(a):
            p,q,r=a
            return [int(p*t),int(q*t+p*t1),int(r*t+q*t1+p*t2)]
        h=[(4*scale*(i+1))//(1+b)**(2+i) for i in range(3)]
        tab=np.zeros((m_loc+2,3),dtype=object)
        for j in range(m_loc+1):
            if not any(h):break
            u=times_t(h)
            for i in range(3):
                tab[j,i]+=h[i]+(u[i] if inner else u[i]//2)
                if not inner:tab[j+1,i]+=u[i]//2
            h=[(w*(2*j+1))//(2*j+2) for w in times_t(u)]
        return tab[:j+2]
    C=A-Aw[:,1:-1]
    alt=0
    d+=1
    r=len(A)+3-d
    M=lcm(*range(1,max(d,r)+1))
    def primitive(v):
        # Excluding the entry z^(-1) in the radial Laurent integral.
        a,b=v.numerator,v.denominator
        mm=M*b**r*a**d
        return np.array([a**(k+d)*b**(r-k)*(M//k) if k else 0 for k in range(-d,r+1)],dtype=object),mm
    grid=sorted(set(
        [171573,171575,171578]
        +list(range(171580,172001,10))
        +list(range(172050,174001,50))
        +list(range(174100,180001,100))
        +list(range(180500,200001,500))
        +list(range(200500,1000001,500))
    ))
    a=F(grid[0],10**6)
    assert (1-a)**2<4*a
    av,ad=primitive(a)
    out=gain=over=low=high=sm=lowY=highY=0
    for v in grid[1:]:
        b=F(v,10**6)
        bv,bd=primitive(b)
        m_loc=m if b<=F(185,1000) else (96 if b<=F(215,1000) else 24)
        coef=coeff(b,m_loc,a>=F(68,100))
        def weighted(Q,angular=coef):
            v0,v1,v2=(Q[:,:len(angular)]@angular).T
            x,y=b.numerator,b.denominator
            out=np.zeros(len(v0)+2,dtype=object)
            out[:-2]=v0*y*y+v1*x*y+v2*x*x
            out[1:-1]-=v1*y*y+2*v2*x*y
            out[2:]+=v2*y*y
            return out
        poly=np.array([0,*weighted(A),0],dtype=object)
        unit=scale*b.denominator**2

        ll,hh,tt=_logbound(a,b)
        num=int(poly@bv)*ad-int(poly@av)*bd
        lo=F(num,bd*ad)+F(int(poly[d])*(ll if poly[d]>=0 else hh),tt)
        j=lo*10**16//(norm*unit)
        out+=j
        hi=F(num,bd*ad)+F(int(poly[d])*(hh if poly[d]>=0 else ll),tt)
        over+=-((-hi*10**16)//(norm*unit))
        eta=(1-a)**2/(2*a)
        assert 0<eta<2

        if a>=F(68,100):
            assert 0<2-eta
            lbin=F(((2-eta)*10**6)//1,10**6)
            gain+=max(0,j)*2*lbin
            sm+=-((-hi*10**16)//(norm*unit))
            p=weighted(C)
            polyD=np.array([*p,0,0],dtype=object)-2*np.array([0,*p,0],dtype=object)+np.array([0,0,*p],dtype=object)
            numD=int(polyD@bv)*ad-int(polyD@av)*bd
            loD=F(numD,bd*ad)+F(int(polyD[d])*(ll if polyD[d]>=0 else hh),tt)
            hiD=F(numD,bd*ad)+F(int(polyD[d])*(hh if polyD[d]>=0 else ll),tt)
            low+=loD*10**16//(4*norm*unit)
            high+=-((-hiD*10**16)//(4*norm*unit))
            lowY+=(loD*lbin*10**16)//(4*norm*unit)
            highY+=-((-hiD*lbin*10**16)//(4*norm*unit))
        else:
            # y/P >= 1-|z| >= (1-z^2)/2. Reserve that credit for a
            # second trial at t=2. Integrate against the same measure.
            polya=np.array([0,*weighted(C),0],dtype=object)
            numa=int(polya@bv)*ad-int(polya@av)*bd
            loa=F(numa,bd*ad)+F(int(polya[d])*(ll if polya[d]>=0 else hh),tt)
            alt+=max(0,loa)*10**16//(2*norm*unit)
            # Second-order chord, decreasing in eta.
            c0=32*(2-eta)+8*eta+eta*eta
            c1=-8*eta-2*eta*eta
            c2=eta*eta
            com=lcm(c0.denominator,c1.denominator,c2.denominator)
            angular=np.zeros((len(coef)+2,3),dtype=object)
            for k,c in enumerate((c0,c1,c2)):
                angular[k:k+len(coef)]+=int(c*com)*coef
            polyB=np.array([0,*weighted(Aw2,angular),0],dtype=object)
            numB=int(polyB@bv)*ad-int(polyB@av)*bd
            loB=F(numB,bd*ad)+F(int(polyB[d])*(ll if polyB[d]>=0 else hh),tt)
            gain+=(max(0,loB)*10**16)//(32*com*norm*unit*odd_den)
        a,av,ad=b,bv,bd
    assert a==1
    ans=out*INV_PI/(32*10**16)
    J0=F(int(ans*10**14)-1,10**14)
    Jalt=F(10**14*alt*J0//over,10**14)
    _u_print('Alternate trial coefficient',Jalt)
    _u_print('Radial lower bound',int(ans*10**10),'units 1e-10, credit per axis loss >',J0,flush=True)
    assert ans>J0>0 and 0<Jalt<2*J0
    gain+=low
    gain*=INV_PI/(32*10**16)
    _u_print("Axis gain",int(gain*10**10),"units 1e-10",flush=True)

    upper_mass=over*INV_PI/(32*10**16)
    J1=F(int(10**14*gain*J0/upper_mass)-1,10**14)
    Dlo=F(10**16*low*J0//over,10**16)
    Dhi=F(-((-10**16*high*J0)//out),10**16)
    assert gain*J0>upper_mass*J1
    _u_print("Normalized radial moment exceeds",int(10**12*gain*J0/upper_mass),flush=True)
    _u_print("D range",10**15*low*J0//over,-((-10**15*high*J0)//out),flush=True)

    assert 0<out<=over and 0<low<=high
    _u_print("Small disk coefficient below",int(sm*4*J0*10**10//out)+1,"units 1e-10",flush=True)
    assert sm*4*J0<J1*out
    assert Dlo*over<=low*J0 and Dhi*out>=high*J0
    YDlo=F(10**15*lowY*J0//over,10**15)
    YDhi=F(-((-10**15*highY*J0)//out),10**15)
    assert YDlo>=F(246,125)*Dhi
    _u_print("D_Y range",YDlo,YDhi,flush=True)
    _u_print("J0 J1 Dlo Dhi",J0,J1,Dlo,Dhi,flush=True)



def check_high(q,co):
    d=max(j+k for i,j,k in co)
    assert d==128 and q.shape==(259,128,65)
    den=sum(co.values())
    assert den==1833356545410
    m=384
    l=q.shape[2]-1
    norm=den*4**(d+l+m+1)
    w=np.array([[comb(2*(j+k),j+k)*4**(l+m+1-j-k) for j in range(l+1)] for k in range(m+2)],dtype=object)
    A=q.sum(axis=1)@w.T

    scale=10**22
    def coeff(a,b,m_loc):
        eta=(1-a)**2/(2*a)
        t=(4-eta)/eta
        assert 0<=t<=1
        h=(4*scale)//(1+b)**2
        value=[0]*(m_loc+2)
        for j in range(m_loc+1):
            if h==0:
                break
            value[j]+=int(h*(F(1,2)+t))
            value[j+1]+=int(h*t*t/2)
            h=(h*t*t*(2*j+1))//(2*j+2)
        return np.array(value[:j+2],dtype=object)
    r=len(A)-1-d
    M=lcm(*range(1,max(d,r)+1))
    def primitive(v):
        # Excluding the entry z^(-1) in the radial Laurent integral.
        a,b=v.numerator,v.denominator
        mm=M*b**r*a**d
        return np.array([a**(k+d)*b**(r-k)*(M//k) if k else 0 for k in range(-d,r+1)],dtype=object),mm
    grid=sorted(set(
        list(range(101021,101100,10))
        +list(range(101100,160000,200))
        +list(range(160000,170000,50))
        +list(range(170000,171560,10))
        +[171560,171565,171570,171572]
    ))
    a=F(grid[0],10**6)
    assert (1-a)**2<8*a
    av,ad=primitive(a)
    out=0
    for v in grid[1:]:
        b=F(v,10**6)
        bv,bd=primitive(b)
        m_loc=m if a>=F(165,1000) else (96 if a>=F(145,1000) else 24)
        coef=coeff(a,b,m_loc)
        poly=A[:,:len(coef)]@coef
        ll,hh,tt=_logbound(a,b)
        num=int(poly@bv)*ad-int(poly@av)*bd
        lo=F(num,bd*ad)+F(int(poly[d])*(ll if poly[d]>=0 else hh),tt)
        out+=lo*10**16//(norm*scale)
        a,av,ad=b,bv,bd
    assert (1-a)**2>4*a
    ans=out*INV_PI/(32*10**16)
    _u_print('High eta lower bound',int(ans*10**10),'units 1e-10',flush=True)
    global Jhigh
    Jhigh=F(int(ans*10**14)-1,10**14)
    assert ans>Jhigh>0
    _u_print("Jhigh",Jhigh)

def sections(row,weights,a=0,b=1,d=1):
    if min(row.flat)>0:
        if d==1:yield row,weights
        else:
            h=10**8
            f=math.isqrt(h*h//d)
            w=np.arange(65,dtype=object)
            if a==0:yield row,weights*(129-2*w)*f//(130*h)
            elif b==d:yield row,weights*(1+2*w)*f//(130*h)
            else:yield row,weights*(1+2*w)*(129-2*w)//(65*66*d)
        return
    assert d<16
    A=np.empty_like(row);B=np.empty_like(row)
    for k in range(65):
        A[:,k]=row[:,0];B[:,64-k]=row[:,-1]
        row=(row[:,1:]+row[:,:-1])//2
    yield from sections(A,weights,2*a,a+b,2*d)
    yield from sections(B,weights,a+b,2*b,2*d)
def _longitudinal_slice(q,den_co,a_num,b_num,den_v,weights):
    a=F(a_num,den_v)
    b_end=F(b_num,den_v)
    m=lower_r_table(q,a_num,b_num,den_v)
    shift=max(0,max(abs(m.min()),abs(m.max())).bit_length()-290)
    m=project_lower(m,1,1,290)
    scale=4**128*den_co*(F(2)**(900-shift))*prod(
        lcm(*(comb(d,i) for i in range(d+1))) for d in (258,127,64))
    # Coefficients of (1+s)(1-a*s)^2 in degree 129.
    rhs=[]
    for j in range(130):
        z=F(j,129)
        zz=F(j*(j-1),129*128)
        zzz=F(j*(j-1)*(j-2),129*128*127)
        rhs.append(1+z-2*a*(z+zz)+a*a*(zz+zzz))
    common=lcm(*(x.denominator for x in rhs))
    C=np.array([int(x*common) for x in rhs],dtype=object)
    M=10**8
    A=np.array([M*(129-j)*(128-j) for j in range(130)],dtype=object)
    B=np.array([2*j*(129-j) for j in range(130)],dtype=object)
    D=np.array([2*j*(j-1) for j in range(130)],dtype=object)
    indexed=[]
    for lo in range(0,len(m),4):
        b=bernstein_axis(bernstein_axis(m[lo:lo+4],1),2)
        for i,r in enumerate(b,lo):
          for row,wgt in sections(r,weights):
            x=np.zeros((130,65),dtype=object)
            x[:128]+=row*A[:128,None]
            slope=np.zeros_like(x)
            slope[1:129]+=row*B[1:129,None]
            slope[2:]+=row*D[2:,None]
            rhs=C[:,None]*(M*129*128)*row[0]
            assert min(slope[1:].flat)>0
            # The maximum of the required ceilings is the negative of a minimum.
            t=np.maximum(1,-((x[1:]*common-rhs[1:])//(slope[1:]*common)).min(axis=0))
            assert np.all((x+slope*t)*common>=rhs)
            wk=row[0]*wgt
            if np.any(t>2*M):
                wk[t>2*M]=0
                if sum(wk)==0: continue
            indexed.append((i,F(int(sum(wk)))/(scale*4**64),
                            F(int(wk@(2*M-t)),M*int(sum(wk)))))
    K=64
    # Positive expansion around the right endpoint, in d=b_end-v.
    poly=[sum(F(comb(128+j-i,j-i)*(i+1))/(b_end**(j-i)*(1+b_end)**i)
              for i in range(j+1)) for j in range(K+1)]
    # Multiply by 1+(1-v)^2/8, bounded by 1/(1-eta/4).
    u0=1-b_end
    coef=[F(0)]*(K+3)
    for j,c in enumerate(poly):
        coef[j]+=c*(1+u0*u0/8)
        coef[j+1]+=c*u0/4
        coef[j+2]+=c/8
    width=b_end-a
    s0=s1=sy0=sy1=F(0)
    for i,w,l in indexed:
        g=[width**(j+1)*F(comb(258,i),(259+j)*comb(258+j,i)) for j in range(K+5)]
        p=w*INV_PI/(2*b_end**129*(1+b_end)**2)
        u=p*sum(c*(b_end*g[j]-g[j+1]) for j,c in enumerate(coef))
        v=p*sum(c*(u0*u0*g[j]+2*u0*g[j+1]+g[j+2]) for j,c in enumerate(coef))/2
        s0+=u; s1+=v; sy0+=u*l; sy1+=v*l
    report("Longitudinal interval",a,b_end,*(x*10**14//1 for x in [s0,s1,sy0,sy1]))
    return s0,s1,sy0,sy1

def check_longitudinal(q,co):
    global G0,G1,YG0,YG1
    den_co=sum(co.values())
    assert q.shape==(259,128,65) and den_co==1833356545410
    weights=np.array([comb(2*k,k)*comb(128-2*k,64-k) for k in range(65)],dtype=object)
    G0=G1=YG0=YG1=F(0)
    for a_num,b_num in [(93,100),(88,93),(82,88),(80,82),(78,80)]:
        s0,s1,sy0,sy1=_longitudinal_slice(q,den_co,a_num,b_num,100,weights)
        G0+=s0; G1+=s1; YG0+=sy0; YG1+=sy1
    _u_print('Longitudinal moments, floors in units of 1e-14',
          *(x*10**14//1 for x in [G0,G1,YG0,YG1]),flush=True)

# Geometry of the two neighbourhoods before integrating auxiliary sites.
CHAIN = 3


def verify_geometry():
    def adjacent(x,y):
        return sum(abs(a-b) for a,b in zip(x,y))==1
    def neighbours(x):
        return {tuple(a+(k==j)*s for k,a in enumerate(x)) for j,s in product(range(3),(-1,1))}
    def pair(a,b):
        return {(a,b,t) for t in (0,-1)}
    for disp in [(2,0),(1,1)]:
        A,B=pair(0,0),pair(*disp)
        NA=set.union(*map(neighbours,A))-A
        NB=set.union(*map(neighbours,B))-B
        C=NA&NB
        assert C==pair(1,0)|(set() if disp==(2,0) else pair(0,1))
        U,V=NA-C,NB-C
        assert (A|U).isdisjoint(B|V)
        assert not any(adjacent(x,y) for x,y in product(A|U,B|V))
        for D,Q in ((A,U),(B,V)):
            for p in Q:
                w=neighbours(p)
                assert len(w&D)==1
                if p[2] in (-1,0):
                    assert w&Q=={(*p[:2],-1-p[2])}
                else:assert not w&Q
                assert len(w-(D|Q))==4+int(p[2] not in (-1,0))
        assert all(sum(map(abs,p))<=2 for p in NA)
        _u_print("displacement",disp,"common",len(C),"free per side",len(U),"verified")


        # Integrate every exterior spin adjacent to one free q or tip only.
        T=A|U|B|V|C
        leaves=set.union(*[neighbours(p) for p in (U|V)])-T
        leaves={x for x in leaves if len(neighbours(x)&(U|V))==1}
        for side,other in ((U,V),(V,U)):
            for p in side:
                tips=neighbours(p)&leaves
                onplane=p[2] in (-1,0)
                assert len(tips)==(len(C)//2 if onplane else 1)
                for x in tips:
                    n=neighbours(x)
                    assert n&(U|V|A|B)=={p}
                    if onplane:
                        y=(*x[:2],-1-x[2])
                        assert n&leaves=={y}
                        assert neighbours(y)&(U|V)=={(*p[:2],-1-p[2])}
                    else: assert not n&leaves
        # Extend each extra spin away from the two layers. Verify
        # the exact induced adjacency of the new paths.
        chains = []
        for p in leaves:
            step = 1 if p[2] >= 0 else -1
            chains.append([(*p[:2], p[2]+step*i) for i in range(CHAIN+1)])
        extra = {v for chain in chains for v in chain[1:]}
        assert len(extra) == len(leaves)*CHAIN
        assert extra.isdisjoint(T|leaves)
        for chain in chains:
            for j in range(1, CHAIN+1):
                wanted = set(chain[j-1:j] + chain[j+1:j+2])
                assert neighbours(chain[j]) & (T|leaves|extra) == wanted
        # The entire left integrated set lies strictly to the left of the bisector.
        layer = lambda p: p[0] if disp==(2,0) else p[0]+p[1]
        assert all(layer(p)==1 for p in C)
        for D,Q,sign in ((A,U,-1),(B,V,1)):
            released = D|Q|{p for chain in chains if neighbours(chain[0])&Q for p in chain}
            assert all(sign*(layer(p)-1)>0 for p in released)
        _u_print('Additional spins and path sites', len(leaves), len(extra))

@lru_cache(None)
def envelope(r,b):
    # For b leaves per side use the extreme rows and all remaining fields.
    # Each row of the transform belongs to a vertical pair.
    p,g,q = ((0,0,0),(186905,185011,34585),(209668,205440,43080))[b]
    p,g,q = (F(x,10**6) for x in (p,g,q))
    C=np.array([[1,-g,-g,q],[-p,1,q,-p],[-p,q,1,-p],[q,-g,-g,1]],dtype=object)
    delta=(1+q)**2-4*p*g
    a=1-q*q+delta
    z=1-q*q-delta
    u=2*g*(1-q)
    v=2*p*(1-q)
    T=np.array([[a,u,u,z],[v,a,z,v],[v,z,a,v],[z,u,u,a]],dtype=object)
    inverse_scale=2*delta*(1-q)
    assert min(T.flat)>0 and inverse_scale>0
    assert np.array_equal(T@C,inverse_scale*np.eye(4,dtype=int))
    tip = F(85324, 10000)
    # A tip's extra spin has four exterior bonds and an attached chain.
    # A pair's extra spin has three exterior bonds and an attached chain.
    R = r**5
    for _ in range(CHAIN):
        R = r**4 * (r*R + 1) / (R + r)
    S = F(54516, 10000)
    assert S*r >= R and S > 1
    assert tip*(R+r) >= r**4*(r*R+1)
    pair=list(product((1,-1),repeat=2))
    def matches(x,y):return sum(i==j for i,j in zip(x,y))
    for a in pair:
        for leaves in product(pair,repeat=b):
            w=[]
            for q in pair:
                field=r**((4-b)*matches(a,q))
                for z in leaves:
                    field*=sum(S**matches(z,f)*r**(matches(f,q)+int(f[0]==f[1])) for f in pair)
                w.append(field)
            assert min(np.array(w,dtype=object)@C)>=0
    return T,C/inverse_scale,tip

def regressor(A,B,x,y,b):
    v,w,g,h=((-14483,-873,1336,124) if b==1 else (-10093,882,2080,422))
    return F(v*A*B+w*(A*x+B*y)+g*(A*y+B*x)+h*A*B*x*y,10**5)

def cross(r,phi,b):
    # The origin for this table is the marked position in layer tau.
    a=(r*r+1)/(r*r-1)
    j,k=(1,0) if b==1 else (0,1)
    pts=[(0,0,0),(-1,1,0),(-2,0,0),(-1,-1,0),(0,0,-1),
         (-1,0,-1),(-1,0,0),(j,k,-1),(j,k,0)]
    val=[]
    for mask in range(512):
        y,s,t,u,x,A,B,C,D=[1-2*((mask>>l)&1) for l in range(9)]
        L=0
        for bit in (1,-1):
            h=s+t+u+bit
            L+=bit*(-B)*phi[abs(h)//2]*r**((-B*h)//2-A*B)
        # L as accumulated is twice the first difference.
        val.append((a-x*y)*(L-regressor(A,B,x,y,b))*regressor(C,D,x,y,b))
    return pts,val


def bias_diag(n,x,y,w,v):
    if n==1:
        return F(-29952*x-34144*y-26113*w-22203*v-2182*w*x*y-330*v*x*y-2948*x*w*v-1737*y*w*v,10**6)
    edge=x*y+w*v
    code=4+int(x==w) if edge==0 else int(x!=w)+2*int(edge<0)
    return F((-50228,-39250,-47856,-39437,-37399,-51369)[code],10**6)

def project(n,x,y,w,v):
    if n==1:
        return F(-2039*(x*v-y*w)+6892*(x*w-y*v),10**6)
    return F(6063*(x-y+w-v)+191*((x-y)*w*v+(w-v)*x*y),10**6)

def extra(r,phi,n):
    a=(r*r+1)/(r*r-1)
    pts=[(1,0,0),(0,1,0),(-1,0,0),(0,-1,0),(1,0,-1),(0,1,-1),(0,0,-1),(0,0,0),(1,1,0)]
    val=[]
    for mask in range(512):
        y,v,t,u,x,w,A,B,D=[1-2*((mask>>l)&1) for l in range(9)]
        L=0
        for sig in product((1,-1),repeat=n):
            h=t+u+sum(sig)+(v if n==1 else 0)
            L+=prod(sig)*(-B)*phi[abs(h)//2]*r**((-B*h)//2-A*B)
        Q=regressor(A,B,x,y,2) if n==1 else 0
        om=(a-x*y)*(2*(a-w*v) if n==2 else 1)
        f=bias_diag(n,x,y,w,v)
        g=bias_diag(n,y,x,v,w)
        val.append(om*(L/(2**(n-1))-2*Q-A*f)*D*g)
    return pts,val

def image(n,r,phi,b,do=True):
    # b shared positions, including n differentiated ones.
    assert 1<=n<=b<=2
    a=(r*r+1)/(r*r-1)
    order=[(1,0),(0,1),(-1,0),(0,-1)]
    pts=[(x,y,-1) for x,y in order]+[(0,0,-2)]
    pts+=[(x,y,0) for x,y in order]+[(0,0,1)]
    @lru_cache(None)
    def cond(ha,hb,L,x,y,lam):
        first=0
        shift=0
        total=0
        for A,B in product((1,-1),repeat=2):
            Z=0
            for t in product((1,-1),repeat=n):
                h=L+sum(t)
                Z+=prod(t)*(-B)*phi[abs(h)//2]*r**((-B*h)//2)
            wt=r**((11+A*B+A*ha+B*hb)//2)
            first+=wt*Z*r**(-A*B)
            if n==1 and do: shift+=wt*regressor(A,B,x,y,b)
            if do and b==2: shift+=wt*lam*A
            total+=wt
        return first/(2**n),total,shift
    table=[]
    for mask in range(1024):
        x=[1-2*((mask>>i)&1) for i in range(10)]
        H=prod(2*(a-x[i]*x[i+5]) for i in range(n))
        num,den,shift=cond(sum(x[:5]),sum(x[5:]),sum(x[5+n:9]),x[0],x[5],bias_diag(n,x[0],x[5],x[1],x[6]) if b==2 else 0)
        l=r**sum(x[i]==x[i+5] for i in range(b,4))
        table.append((num*l,den*l,H/2,shift*l))
    t,d,h,sh=np.asarray(table).T
    # Real phases used in this argument are all nonnegative at distance two.
    # Average the differentiated numerator with its reflection in the layer.
    # The two lists have corresponding exclusive sites in the same order.
    reflected=np.array([((i&31)<<5)|(i>>5) for i in range(1024)])
    assert np.array_equal(d,d[reflected]) and np.array_equal(h,h[reflected])
    neg=np.array([F(0)]*1024,dtype=object)
    t=t-sh
    if b==2 and do:
        def pull(i):
            return project(n,*[1-2*((i>>j)&1) for j in (0,5,1,6)])
        f=np.array([pull(i) for i in range(1024)],dtype=object)
        assert np.array_equal(f,-f[reflected])
        neg=h*f*((t-t[reflected])/d-f)
    t=(t+t[reflected])/2
    T,Ti,tip=envelope(r,b)
    def act(a,inv=False):
        a=a.copy()
        for i in (4,9):
            u=tip
            v=a.reshape(-1,2,1<<i);y,z=v[:,0].copy(),v[:,1].copy()
            if inv:v[:,0],v[:,1]=(u*y-z)/(u*u-1),(u*z-y)/(u*u-1)
            else:v[:,0],v[:,1]=u*y+z,u*z+y
        for i in range(b,4):
            bits=np.array([0,1,32,33])<<i
            base=np.array([j for j in range(1024) if j & bits[-1]==0])
            ix=bits[:,None]+base
            a[ix]=(Ti if inv else T)@a[ix]
        return a
    G=act(t)
    Z=act(d)
    R=G**2/Z
    if isinstance(r,F):
        assert min(d)>0 and min(h)>0 and min(Z)>0
        # Find rational upper tables with bounded denominators. No trust
        # in the discovery algorithm is needed; verify the forward map.
        def up(x):
            return np.array([F(-(-u*2**80//1),2**80) for u in x],dtype=object)
        c=up(act(up(R),True)/d)
        assert np.all(act(d*c)*Z >= G**2)
    else:c=act(R,True)/d
    return tuple(pts),h*c,neg
# Local commutators and support corrections.

def correction(r):
    verify_geometry()
    alpha=F(5064873,10000000)
    gamma=F(1135486,10000000)
    phi=(F(1),F(9120439,10000000),F(7192776,10000000))
    a=(r*r+1)/(r*r-1)
    b=2*r/(r*r-1)
    dirs=[(1,0,0),(-1,0,0),(0,1,0),(0,-1,0)]
    O=(0,0,0);H=(0,0,1);N=(1,0,0);P=(1,0,1)
    def plus(i,d):return tuple(x+y for x,y in zip(i,d))
    def star(i):return [i]+[plus(i,d) for d in dirs]
    def X(n):
        return np.array([[1-2*((i>>j)&1) for j in range(n)] for i in range(1<<n)],dtype=object)
    def U(x,h,F):
        return x*np.array(F,dtype=object)[np.asarray(abs(h)//2,dtype=int)]*_fpow(r, (x*h)//2)
    def inverse(v):
        w=np.array([[v[i,j]*(-1)**((i^j).bit_count())/(r*r-1)**5 for j in range(32)] for i in range(32)],dtype=object)
        assert np.array_equal(v@w,np.eye(32,dtype=int))
        return w
    def funcN(adj,F):
       pts=tuple(dict.fromkeys(star(O)+(star(N) if adj else [])+[H]+([P] if adj else [])))
       sp=dict(zip(pts,X(len(pts)).T)); i=O;j=N if adj else i
       h=lambda j:sum(sp[q] for q in star(j)[1:])
       x=sp[i];y=sp[j];k=h(i);l=h(j)
       if not adj:
         v=U(-x,k,F);w=U(x,k,F)
         f=(-2*(a-1)*x*v*_fpow(r, -x*sp[H]) - b/2*(x*(_fpow(r, x*k)-1)*v+x*(_fpow(r, -x*k)-1)*w))
       else:
         f=-b/2*(-x*(_fpow(r, -x*(k-2*y))-1)*U(-y,l,F) + U(-y,l-2*x,F)*x*(_fpow(r, -x*k)-1))*_fpow(r, -x*sp[H]-y*sp[P])
       return pts,f/2
    def funcV(adj,F):
       if not adj:
         pts=tuple(star(O)+star(H))
         z=X(5)
         v=_fpow(r, (5+z@z.T)//2);u=U(z[:,0],z[:,1:].sum(axis=1),F)
         M=np.diag(u)[:,np.arange(32)^1]
         return pts,(((v@M@inverse(v)@M.T@v-M.T@v@M)/v).T/2).ravel()
       pts=tuple(dict.fromkeys(star(H)+star(N)))
       z=dict(zip(pts,X(len(pts)).T));A=z[O];B=z[H];C=z[N];D=z[P]
       L=sum(z[v] for v in star(H)[1:] if v!=P);R=sum(z[v] for v in star(N)[1:] if v!=O)
       def g(x,y):return _fpow(r, (1+x*y)//2)
       def ig(x,y):return x*y*g(x,y)/(r*r-1)
       f=0
       for i,j,k,l in product([-1,1],repeat=4):
          f+=g(A,i)*g(C,j)*U(i,j+L,F)*ig(-i,k)*ig(j,-l)*U(l,k+R,F)*g(k,B)*g(l,D)
       f=f/(g(A,B)*g(C,D))-U(-C,R+A,F)*U(-B,L+D,F)*_fpow(r, -A*B-C*D)
       return pts,f/2
    def weights(alpha,gamma,D,DY):
        p=2*J0+G0-Jalt
        secondary=2*Jhigh+Jalt
        alpha2=F(4623726,10000000)
        pw=G1+D
        py=YG1+DY
        t=J1+YG0
        n=2*alpha*p+2*alpha**2*gamma*t+2*alpha2*secondary
        v=-alpha**2*p-alpha2**2*secondary
        b=-alpha**2*gamma**2*t
        return [n,4*n-4*(pw*alpha+py*alpha**2*gamma),v,4*v+2*pw*alpha**2,4*v+4*F(246,125)*pw*alpha**2, 8*v+8*pw*alpha**2,4*v+4*pw*alpha**2,b,4*b+2*py*alpha**2*gamma**2,-2*alpha*pw,-8*v-8*pw*alpha**2,-4*v-4*pw*alpha**2,4*v+4*F(246,125)*pw*alpha**2,8*v+8*pw*alpha**2,4*v+4*pw*alpha**2,-4*pw*alpha**2/125,8*v+8*pw*alpha**2,-8*pw*alpha**2/125]

    def ZO(phi):
        pts=tuple(star(O)+[H])
        z=dict(zip(pts,X(len(pts)).T)); x=z[O]; k=sum(z[v] for v in star(O)[1:])
        return pts, -x*U(-x,k,phi)*_fpow(r, -x*z[H])

    def tables(phi):
        B=[b*(r**j+r**-j)/2 for j in range(3)]
        g,h,j=image(1,r,phi,1),image(1,r,phi,2),image(2,r,phi,2)
        return [funcN(0,phi),funcN(1,phi),funcV(0,phi),funcV(1,phi),g[:2],h[:2],j[:2],funcN(0,B),funcN(1,B),ZO(phi),(h[0],h[2]),(j[0],j[2]),cross(r,phi,1),cross(r,phi,2),extra(r,phi,2),image(2,r,phi,2,False)[:2],extra(r,phi,1),image(1,r,phi,2,False)[:2]]

    def terms():
        for c,e,f in zip(weights(alpha,gamma,Dlo,YDlo),weights(alpha,gamma,Dhi,YDhi),tables(phi),strict=True):
            assert type(c) is F and all(type(v) in (int,F) for v in f[1])
            assert type(e) is F
            yield (c,e),f
    grid=10**14
    scale=grid*1024
    obj=defaultdict(int)
    for c,(pts,v) in terms():
        indices=[SITES.index(i) for i in pts]
        assert len(indices)<=10
        x=[(min(c[0]*y,c[1]*y)*grid)//1 for y in v]
        assert x==x[::-1] and len(x)==(1<<len(pts))
        for j in range(len(pts)):
            m=1<<j
            for i in range(len(x)):
                if not i&m:
                    x[i],x[i+m]=x[i]+x[i+m],x[i]-x[i+m]
        for j,w in enumerate(x):
            if w:
                assert j.bit_count()%2==0
                obj[place(j,indices)]+=w*(1024//len(x))
    sym=defaultdict(int)
    for order in group():
        for mask,w in obj.items():
            sym[select(mask,order)]+=w
    _u_print('Local masks',len(obj),'after symmetry',len(sym),flush=True)
    return sym,48*scale


def unpack(n, text):
    raw = lzma.decompress(base64.b85decode("".join(text.split())))
    require(len(raw) % n == 0, "integer payload size")
    width = len(raw)//n
    planes = [raw[i*width:(i+1)*width] for i in range(n)]
    values = (int.from_bytes(bytes(b), "little") for b in zip(*planes))
    return [(v >> 1) ^ -(v & 1) for v in values]


INDEX = [
    (0, 0, [13245, 42315], [6, 2, 2, 0]),
    (0, 1, [13245], [7, 1]),
    (0, 2, [21435], [4, 4]),
    (0, 3, [], [8]),
    (0, 6, [13245], [7, 1]),
    (0, 7, [13245], [6, 1]),
    (0, 9, [21435], [4, 3]),
    (0, 11, [21435], [4, 5]),
    (0, 12, [], [8]),
    (0, 13, [], [7]),
    (0, 14, [], [9]),
    (0, 15, [-43215], [4, 5]),
    (0, 24, [13245, 42315], [4, 2, 0, 0]),
    (0, 25, [13245], [7, 1]),
    (0, 26, [], [8]),
    (0, 27, [], [9]),
    (0, 30, [13245], [7, 2]),
    (0, 36, [21435, 34125], [3, 1, 2, 2]),
    (0, 37, [], [9]),
    (0, 38, [21435], [5, 3]),
    (0, 45, [21435], [3, 3]),
    (0, 49, [34125], [2, 4]),
    (0, 50, [42315], [6, 1]),
    (0, 51, [-43215], [4, 4]),
    (0, 54, [], [8]),
    (0, 60, [43215], [6, 2]),
    (0, 102, [13245, 42315], [3, 1, 1, 0]),
    (1, 0, [1324657, 7564231], [6, 3, 6, 3]),
    (1, 1, [1324657], [14, 7]),
    (1, 2, [7564231], [10, 10]),
    (1, 3, [-7654321], [9, 11]),
    (1, 6, [1324657, 7564231], [6, 2, 6, 5]),
]
START = unpack(3, """
{Wp48S^xk9=GL@E0stWa761SMbT8$j;B)0&(Om!pn{CEqd{hOQ<2Rhiz7)OyIC(0iNntc<wZgrgAtT?+Lf3=9PuBWV<WP1sLv_p}W}m8hC5yL1PVg_L355H@6#wkj?rvWN5_H3*
B>MU0j+Vv1s2+b;IS+dUSng7S<dpk6r)K--gY*fizDoE6`4<q8(9$ww3H80gyDni?1aOkVu?gBcaY1Zt?G;Np?a7_vvi~>bF~q6`E5`@61e7mVsvJf2_j+(dezr5OeX>b2F&vat
E-+az64o-p8p`#+X_c6p7GT%W33Hb(`tl@Vguzq3*3I`ib8Ex(1kr&jPU=qZsU(3@@>RCN7P$-Picv%<gd!3s{F_-tnM)ZW@LsFbaVqzBd7J7uF|t5`$ZyI*y88zS&hHo<Yqvqz
mIRo+y^&n@U#MPO;HphE-}8>{tXOZ_UH=tjsn-_Cn|{IwW3~Y|U0O`#`T^cCmL9v>zgfjF4qY_7j;SW<yHgG*oPbLM6wyhg7m$V?;HCtwdoJ(RmsiPc1UCP)Rk$OvUGfv|c%^gu
a)V29*%wnnHAi;AG8cjm8-Z!XRY<Mt|0Jt7#__W#71H5^FlJ#Q8F?Lx#4Ic()->t*rdQ=o*_~R^PHDH&JZ1{*+YWC1(Rgu~*wBFMz_(KDqLB=mkVEnBdYHBM#%a<6Np-B!J!Wph
GCm$)TK_9u3Erd*07>*m?~>YP@tkPB^ZXFOg$1@C8SkGHB=R~refUCf$XE2Wr(Z(BJiK>H({Gj9XNdtdVICkq=ohMJGy;mK0>jd|nZEpY98v(F%{O#(Sn(?TrYtDMnL>Y(?co8~
LL-A;U^?1rJR~8^DTPI4T;mK&bueNI5F9fO&MK`!HMRUGpC_GAE941>zjHq}$UzFT5BSL|op}nDF6A}eB`%?z;k{!UqLq?V*i6iSz$5QyBTu~vEu&-s1ruafA<yH9)t4^zVAPhB
5icQgY{%Qb)2L^^5aIl1fLc1oxI8kZ^cnUI9p9}WFKvm~F?!P_4gxLN4Vn%K%@qlv!FE0Q&=(ir*tAsj{yt$~+FK<JFyfTu4Ql!*>R8THg33P1f%5tc0DSYIK~Ul)#g%%xn^qMp
$%2(pGiFFg2@v%0O)!9%>Xl<?`Nk*f9tcs(usua&>QgvZ?udF&@nq=KQ4f`(I`TqV?C{lZJusdPq3sO0$}RF36bD+u<klRSjJin`Wwf_!B39bon(NNDzY_4ck*1A)*g2?lF}2#E
r2&N`ytPA1xq4?q_qOCvt#?dGT@)ri%XmdR71;dy&0d29YYk1Fo-jK2WYciKPOi^PKJGaf8IwzR@8vcB`&_esP4;KG(ZTxpu%@_WCKCu!B<$}%Q#M9(Hh7Uo_NfKvydii3%)MyX
w7N%enCmEzYkE~EpVBn3vmYPQ;ITDs6`7E%?)52jXk!L9#~asC!`~P>)Fb6%(_tXWrjj<LA7aw%%}W!2#}8K8q)wfDis>KUHTuEq&5m$R)ibH!y`4sdaOJK;#a^JR_wzC%``t_9
9b++-{%8j2aR||a*DL#{?{7<v6^%Fu26%3ZT30IS|C3=ep&W#F5&SUZ-19L?1{JcZzyEE=;Lwp!%7Hy_H=MZ^*;RuB^%b!Njy3)5%y+{J9(>*Hs`eTU&q&X2BTsJx30U}!H_noo
O6O!NOrbXA333G^@g<%Y-dcK?mNyAbUZ*dTf*VfCX^|RNw)N~Mpz#uAOzrh$mLwn{!Wfp|!2KKXNB!;@?=l*Dzc>&I8;Hm9hAJ7;-6jZ@mPl9+?g!bT{Olv?ssp$8Svh6;3$r*K
0pmSD)}%VK&dHZVw6ITd>I3Hb;*S-s>zh4Z4MhiwKv!e&bAt_r?=%N$fO>(<hVYwi?XHxeAZ5z)xSLd_13;)O_#-$1J(O2tcuhvJwH+iD5Gy^B@e|r(4uK)aB72s)WRe_Dscug`
W0yh}GE5-1?q`a*76A8<h&nU*FE6t$qj>L+^0<EZm5v)4yQykwI__o&N(j5o_+oAa5jc@B1$erGdsldk8M)Kx?g7oK_pP>H$ht&Iid)X)O0zUP^LZ~k*D0(A=%;lNe(#d4l(bI=
JD<A;u4AqGvxfB**lwyO!H6HuqQC-<Rhh%4_I(l};?)JzMy^$GRE<HURLCU#ohYE9!i>$?OR>QIr9v7jp(2diT8G0pz&`_gZY?DMr(h|1Z|>pK@SbL$#xcQn%wuk~YOG)Q5iASI
^wF>3KaoOK(xLNur&ZRJkEwBcRQkW!s`F2b43@47hto`Zy+fM2OfTL>UNpr9=H|V-Go*OEm7>J_Q2!E&DHtfPq($#erQfelcokrvt;fuOuihy_=u?>9)Zmp6V~@uP9j;KaU35D7
Avtn=Mt641YYNIMR<w0qbKP`MZ?w8iZ;A2N8(D3-3Mg+PS9J!MUecx$CMXaR47yCakdjB0TM60|%`w|4fRWuz$<WR2rZe(cX(n@hg;cdbNzO!}m;i|xd%v4=Da5USN+(5Y+2GSW
pWRi))(G1Gi)G!UE_QglShl1mGC*>(l{0nPWpj}qi&wI6A0&E;d)*c<wqYG$!`ciF4mc74ArknIlp}r0V-;bT?@(Sl_2(xoe|*Vhd7pum5#96IxYlpp&M*B~qSjx9bjJg3#HuRZ
V!n^1fB4W`Z&Iu=P@%&GC$?!%dQU=O+Dt<c59W%b#pw&o*>oRgwJO29kl~`#M~7RXA8lg|BABX6RRSm7oFkvC=O+Jld2*o9d8m)Wi99ilN)|A3@u-ICXC#c;^2Bngc*1Z>gXLCA
>%l3SD>!;G;tbLw-@ENUFK#Z+&5K%z*CA9!(9Ay?RExmR@{vmR&OCLUV1syo+2^<2vzuC8%IYaHDSXJ`#ys_v{_IG{K3gdHz_EeeWm0=|RDBa%zu0jACvDv|>#~(k!i!eYD~GAS
m_k1xpjVC}cLd6hUenp;Z`-)J7*cJr`5i<)25xG8*4VV2zXK&F%tB7b+GNQ3DG^+>3iO-4@5<Sh{25)v*68C>dsKw1QZc)X?ma1<@}tV6m%s5EZD(l3taJI;s(?%f;qgZ_KnK0c
CQQ*kj@_idw0xsV_0brMDP!JF<Qcyj3>`bYE|I?E6zLM8`dxq0-jVivA{n87X}Dp<4(;!>AH75D+=1K^D}LTsc@{Ml<t5~vR0`ifc&cyI;@a9ussXS~Ws_9&`UO~oV@i6i`_AoM
Qa*O*pVZxVZ^zKy5WY*n%r&d;+f?vB@R#XDR=psTia$^tg#3jg9Nw1XakPLetVty0zlO{VxHh53lT}P$dpDR{Ep*d(DfO&k{yFS(4vQ5AFBimcK~yvuReVUG-_HdnP*IhsGD0jc
p_h^Kls1aRrm_0v8%r(AGUTmA^$T6U?yvM2V(LO=hQ>yAOqt2xZ!-$WS(|IYqr^%%=LA-3w}8JOfP02<8553ANmYt8{!afT*c0Ku<9vQNX<97l!-*g)(TThaLCPWaEmQrYwxhce
m*+b`ceSdM%ne>6@m+NIoHKj^+#*ociT3(XoIOzwH9K=!DLMeSryoUJ4?f>c`5G*c{4JgvePIs&)+s@-m&wMmo6-X5*3yM0=TD{j>s7B8k<!OU%OKAZ3yV8T@fI!Z?_hHg^@b=(
<LPa8NkpPs%Z{1n%}A9fhB%xR4oJys$=HX3ET~!(CtPd5m=lciwz@SRScQ<L64VQtdTuqT;)?^@785j@_#;benfgbL83$FymsIt~WY^Edw~#+foS?C!Sy$&N-j4~2u$xDut)78e
a>ZB}_pG7AIxy{Iu~WVIo^NPyfA%YItDghsL+8=0Wuy#hISM4L7RB$}pGVg=8mRGQz>xwpYncrxV{!zUl9N4n7glrbGYmH@_SW>~(lJ;*5>+#3X{xses1lade7j&f4P9X^$<vGh
UEj4j;+&TC9ivWVxkkt03r#pB2U3{wKk_^9Ec6}R2S5hDyu$g-q>Py6#O#F*{rsM<64JkXdWn)&QMNMMb{W%}ruTJ6PTNwS<`3t&>^2A=&M=h`Ehg47HVUi+iZP5XOxMow^!i`q
O7vU!*UZy<iz+|TWPb-Z73pbPKFBupOA%o|mc4O69hyL_IdRyXhJ2(1-}-8`Gb=#DkkY#G4WKrZjb-o~p-K97ikTW7KBp^fm=ohG*a_bSEFDD7XjATaKXr`DZ}60(y$3-o!(pxe
b(X|r{W2N{G}rxuyM8}(0g@?nmrF)t;dS+8+BCYUv{)08Rztmn6{tqHy(l^*ylqvat!+>SLlYeJ*@rE?Y=ES&;)>Zz>^K`qRJ&0lQI@)uorXVAxdJ!et9qdIwq!MJBXkD>@g`Sl
;GVoc9~DSBRPLEP82~W?Fa}LebxtY>x?@8U9>dASD8VEGHx!Li!zDha5#MN$t6+dul!NuHFKBJ{(|S8#UJT{rYU^l?f*_n=4HloeFPQ;O3hN<|2L@h>enavlOE{wApRlEiqTiNa
O;k`B1LE=UqME(5tYp>N;e}0wA3X|-fuU5*;f|){xD-&m(~bu-P~Ph+cM|e!!JHtrQ1Kx>E$_(tWxyJO0QY_OCqVj-I%oMHdy&ib!7<2b?+Jh?K)c;3QYOO#bzKcM3Fz*`(E8T9
N=JWzP_#6^%P-ktG*6*fSDEBZq2B>!;g4LKdpAslG&ABVfZ63%8bSC&{**m3A3A4@N|Y~Cvz30J*<ydWDS`cz4R<%q8Zh|L6yUk<s`lJITJ`4An>x9mU(NnLXi7ki(L%aM#I*%I
tlG8j+hH+UQvj8fW%H-jkmg>F;G8Nj;p@YH6p=~Cdseh$@U#t=HCyWXyy|}R%{4f?v?Q<vzF{-icOYbG4H_#rnB4`Y|9NS&u(iVdbfx}g9FDZ9x^B@|dRNb|Ws9O3h!Mx*xApC&
lo2HJtGcWl%xMV-Eq)`>E)(aV@5y=Gdui9q#WI(LujKubrQeBoiQ@VR#V^H>E+0wXaE2N9+Fq*DaEH)hge^rVi|4kiC*SfT{VzqVbFOE56-Yy;^buh;6rAx?!_<Fie}Q3n3Z3^r
s(z&Oe{tcTczI<n2qR{9eA94!r1g1O(*wZe8&uM^@Ceoi%%rNv!U)*q#C{TomS-b6<XL7Ct6RWH&DxPfZ6HqCuz_J7eOn>+M79`(F3YiNqRP?YEKK|6$Gow)W)G+ku7ehsD>*DR
;&JeGE!gnzh$hVAeF1XK{b%Q@E$4X*7(vl7<v|<A$UcP*l}_29WUA<#$e{gF0QLF*hFRd*tlGT3WYofwaf9FjMck7iC}@SnpUHApQT|__5g3!<dbB_hDro@5zzpx$-U(~CBr9hm
o{>Rt%Wkb+UwoJr2YPe=d0q>ax@xV%ip+uJi{1m=un3&^ciDg$M6%aT5%;i$EC5&~^{Bd_C@%I#iZK_F<w8r8d5cG^>8Ox72nZI!(`Z{W75%Sg7ydxH$^1nTT_B?lJ~th0BxY9`
B10-<HF-tN0!<_L^IOPL?5Y4~Zxx5E(<u`g*3^<Urnr53vQoFrYad#E2iHhpM1wGXtMx1h5+B-%!Gbz;1aoMPA7iO<-TNo9ZdjU+r|=D}T&OGN#IL~<?uFNqw&CO{o4d@D(ef(+
%tVYrY_7mL^t3gRJ)An8(Ycm#ani3;I;2iJ8E`pE)n!mvk$pN0&}XOTLS)RIkZ#BS(s)0_=~(t+DNHo9#%Rhqpl2KRl(LX*uPUFiur|p!Ff)A;qeX}V6stEFO?tq099{O+D64C=
#ROVu1FYzh$brI}+@J~NaOA^s{zywg&W7+w$da)cN%7DrucX^;RQWY`KKMZ9w_^y-wX>dO8s4MtgJAabWaGh1zvgLqWaBIT>pr_3qb-K9{D7AQ)Ejmj@EpCm+*}{TFk6VT&?kEB
XTR&b$4zhtm{G-chxEnlkf3rr%-rS92+E;`IH97T#XQ+N#H;+&7KW=b#7c#gij>4H1ynF2530cM?fdu38dkV#KVy@hYdzL8ido+TwK{=U^M!02u_x)%Ln{V`>vrtjpIv8_cr<nH
*yJgL!YuOU^oYi>&kl{^%BjM7WPI<hcn!t+rzGeGXh~d+<3kk?A1i1ZSa!O&HT@QxlXn!D8W7}1G%?1)z<<v^_RVbhqcY0#+7mZn$yZDh^4^#LR{i)zzs7LsOx4tZ5#>e*Yl2FK
winDVEy5;-y9#ob?uA4_2qbOssb3c2)GsgSlA$luu^qdJLOyUu`M8$KKaM4g`XKdJLX%RUNwaX{xck^SdO&q^+nDV9%*{U^O5>Y4>}t(BU^x8Ie4*OAdhiMpZq+{Y61T|Ji}!c-
_&c?`T&@{Oa%;Nv-MkakiG)19w<2;UT*pcPO0nq=8QhZ*_Mpym=2>&uR9P;oNgz$734%yUH{dRF?}51OfOnrm&cYPSdfyVrvy9gKGT$(zHtLb>__lDBn@OsDW}a<i3%zJ#kg)#6
WWz>!;))rmtGFC~N&%(_L}&A~F}`AjGX^)yuBXL<+$G*lV;5frtd(2TR`okSJ^EzQf>|D9OG%pXy#O!omaV)Pr6`6V0dfy>*A3L&b%|H%SoGpVTp5mA88NF&_}ghMd01JVRmZ1s
SjDBryuCaB@aanE)RA$k-YYRCL|j&jCco^-cU;yBmLk?K&!2MnS61mwXX?EJ&}UX)c6IN#VbWutrR5TbO|HOnQ(a`%;0od!v<AWjtCt|d`I-?PrihOw!9k74ZN0S!z?&ArTqY1D
RLH44`sQ&w!f9rXg!X!9W2V9(N^wu_WImWp>;uNjEqkT{;MSpb1N?Icp7?oH2ql~Z!%svD-<cR|*%2`2Vi6$dGlqmSBBkB%AfAfcItzN3uR~YJGD$UKYhljjsm3GM8BnwZP$v)M
m*}3#5isE+<ACj~X}J<9FpB#n`wo3F6GR)}P~+`YnCxr&>7I{$yjhMVL~Zt8a1r5N5$UYur9RsaZCF=>iJ%KV2Km$s;RHU`Q86nv{a{}FwyM1BRfQX{v@He#x(YM3^)->pYL$5@
DP_9RD6y4-%uM1_O5r$UU50*cVcIDpbM-%i!Qycm{c`%sTHu=QO|1v#{V=9;3&=}C9CDb%MuFrG7Zjh=Qe~8VK0|*h+wz=AoQO7;x?6zbv@nII2F!xiUJ*FLuboR#aK2v~ZQjOu
OMPPBja2TU^DD!9daGLq%BKa5E~d=mumx0<9@`vHCO@2CIn8}8N=lvfJRMU3tL8Et?~Ho5RW6^-sRDLvyPNMYbu2;TgYcYb3q=;WlLY}K0(f}bQI;4!vCjwc+)f3vye0x!a5u}F
DICLw@0_Ob_E-f(vu90cfDVOWep@5zOm?=fl(2JmlYjOmV|0}!fD;?|ZCmC8ban#$zJ3AI61;lB+`MT55y*cNS?S~xCYRUC`w_TL!8Z^i?DA(uYF`-tj+|aZ6SxWem9q<M5(kO!
)rrO9ESz94$@K^<lz(cOrYybG<HZWlbQZIgnAI>=gq;m{LwqI-PgRpGYc4$LJpO=m=#FoY!@*zc-Ij*7v2psE9lxjH5@+Pv-t!QkDed%iC{ov^Zen0lA`^*UTt>nbg0zhAFIVr}
3`~5}shiMHFzP<=K2US>Nx~!oUO4j#e2o)57A@xk!1RizKR)OMK`q(MiRfpnL@^yx+&8=}C}8r^j**nrCMx{W=$*@6zVx|F;syf~qT_)1JnZK_htwO32$r@JGH=2p>@=NDF`U6Q
SU_!qu?H2urvq08kmsgccq*6fMYykR@;gN)YFJj9OG8$o+ORH(Q9MYW?2m8fnsO=FO(RI?81p#-R=jqCmVkgtc}AWBQscidP6>#~ET{-??l@OOv?S0G)v0y(>8^};5}4CuBd)js
3)Vl$t&1Q^HAc!XtdOv=vO?}D7Fsfq6d&|f;oE2@=mfigS2-!FTb_Mz8Ag9nS-5&pth3X0v|2DBfq~nbYuMznOK_D%S`Nz77);17`-}8QzaJe0JE&Mh)2?^hoxUf3Lyq;WiiX+T
oFk)~PnpvFYl+@=wsHHWO;Z4And-<jU46@}M@3(0Sr^cR(7R2sXlK)Eb5hc0gIZjp0kY~89?pEe3`>2@-2pK?&5C?l*n4_dQ^@w#idY7&@3S(=a20Z|w$<B@Tk}e?C%c)yHw&pq
LY~C|EzaQ8mZ>+YE?(aeo;}+&fm#jJ%BE0?bjp@e?XAwXdd$eo9U>u)Od`v);Gc(6dHEfyBy#bOdFn;Qw;CqXcib=T(u6`pHA?@JZd9KSoz^w?1&^dFNRar;Y;$K{qctV-_LMNL
x%wx^l2$Y~=}3VlGSt@h0$cdv|KR2w?RMez+kw){bA8GA&LUCR1DZ$fT(uli)3+x)>K@nO3}+MmzvQY-vF)@{{_F<z#N!H#R`hv9jj43Uwi}nSqQ&{a;;JqY4#h?Wz4gly>ycz1
I$AgpHFGL$Hl?OGUFAw}pcQ(nv`xOQDZ1p?+M<w-U8Vi~e$hY0)tnGo(!^s?rXEUn&mW`_AD7;mVN*Gp46z-0lC-byOF&yHXkf_Zz+<hWu}^u8l1flDPiLBpN`@`XLKp6{u&iGD
Fl67H!tX1Fug1bG+jz<9Euukd>dYpuJP7Q);jJOst<W5$j>qxB6Q3Tt#TSpOSIM)9WXd$|VnET=_VppQkmed=BjnrX$w4QdL|q!xAm-56*&UE`zN%D*{NoDz%UX^4iPMX3kSqs{
IfaJYy0UrT5#eaLX@{ewx%I<s^*1qtL8))>IADdh4^ccGC8m+0vdx{0P;LlL3`zZq%HXM=AeH*G_>q-b*a@yV7txx4=y4I!;0A+AEsj;17f@IYv`butxi~Z-k9>3$2?4wTmn!H)
`u&4yI%&72{Qn33ABC?LFha}zQ99V|+4~LtuGof-fh^cbJxXdoYzt*UFgM0EozL7IRp4j2(&dP6-Ng=ZgzTfr$W~PPSiSpbV}Q27eP`l#y5_ifDsRZ6;52U6&#{30Z2kPSaW(nG
6+83^Nh9F90@=jjsB(rD^pIw#T^>iohE8p4cKV$IE0wulxU`DL6C`Qg3Aa_-wJTbD2@gAICkh~6_15P&ucn^STsdWfL$3mic&V#6H>ddr8Y1*$8%R8GZ!(>L8y_n~a|KcM>RD^A
5m|}<ToC0MP1wlu1E$r>UqS8tB9}rmI~1jy8ptDii`n2%F&<J-m$sG8L2Ys6^+k=F>vtP(^_;>uZ0CV)vCRzKB<(o^*e`-6va6_U))o(YjPmvg_>VL+n5(I(Ch&e@pBU8%1sMna
QNzqVE)On@S+y`Gj68ydn;)P#o|eFcTDw-9+gV9t`t(F8;*@<p&g>qRjby!dUOHsIff@PBJ)s$;=zX7MoU7u_$vJ!>+0BRWd@If1hG#utMtkfcjj$T*UF2-m;9{;`=)S-to3@XP
)5zupdW^Ec-3jL>x;l!r7XhiQQ9sv(ToCzg7EP_yY#8>EY+YO%WZ`a{c?Yx<LG_XHcmycOp~?5)xi(A#YN5XDjWBi1ap>K>!sD0p7~fKcN(MaU7q`OpjyeV!YKULHL4{zp&prHD
;ZQ=@9&rm?{?kQ-9d%FuLPH;^%Wlu4KL_4XeQAqC(;-;md#&r?maNX(F<;~;mVZV<2A^wptoN}@8lm_<)f@?};O1j7gplg=qkFNp|K8hX5ak5#%_}!%?i#;hNoVC{Sij_cegAOp
bA%VQ>^Tj~dnOI8<ilO<f154u9t|0D(qVsjZ|-#$Fys2Z3rqvvd9H1k!79d_yW7#l<a&(@Xz3v4lU(PIvrBPW<rz)3JDiS+WetZqh`uA5!av>*078~HKS*4z6#WiX!=~eu7X+U#
&s)$LFpcCA@|Gq&P!(w+1*#CWH5LWlcrchSbb#OrbAU#sKIlU<oE$!Y{k_|!6QOw6zvgt9y9$()k7Vp}i9!zrH=ARTP2#vf7O48eq!RiglXQpW0?~-6xPE@SEAd%3+H&iWBL9ZZ
f?*3+kXfM7BiI8=0Ds%IP<j|HpdF=xS*GL0#$9U7Ye07WYEqkDMz6VaP|a#PFbBjaKk&;W?Na-wgr@R>$&9}60xCtqAPL*<J~ozmF4K_nV9KUM=!E=zGpMd&ss~Id$74G}y8#u!
2kh~%42AbK_tzjJjq0yh8WGSk(<<{_3r(|u;B&NvDqdBlIH2md+7zhH9{#N2;#V=X_W3JKC1YO7wesqVvLUUNMh_uxld)-*(?G`i8H2Z|#~meFqFj8Gz_*|rWuRy4ZveC;^*xUR
o;#co7wMN0q-%-QzCxjJ$rIRn&sFf_O#55^^DC?QbX1<3jF_rr(6cwI>)wJvD%=7+Qh4{$m2g4b;eX$cpM)MBMT}$`Rtjd&<X;;PGCALop~F;DrvUR@^-wccV`Dsk<R!^tI`yC2
`B@F5FsHgu-Jl=0>rrF7UcK}ouL|LDmDFiv>bkZA3yo8p$<)=-QWufOA!yzC_q+`aI26<M2cn(GtKZ8-6GYB0a>>P*cJl1^*RGgeCd*mUI=7R%fZIij<`|j==zb|EYE*fW1E1nf
k6fgKs^T0Q$-4f*yet<YU+TTrb|t25CuSqJ3r2{_20++RWm){HP#9b>=G8ErTSwF`?qkPRQZ2H6A>CWV?0LFcwMI9qvhh>Agphf^S7J?tHXKwKv(1K1^2mA%3eO;c29UadGX<ob
e@%6SKJ8CULWS<gTV~}*GVBATS}q{NYp4KfpKn-L3}g%*%v)5)?flCbZQW}}MLh0ZetdQ(yTU9f1Xgs7zO5Xg<|WOyuN1Y1p|@e#1`=zy5K1ZG$oEQfYFWHd^5+@JJ(Vc!lT;Sd
Wcs;TC#tfkYY6z6N}B;`nI{da(TCj-%?2T;z{H?^Nz*MHfDLeD>ZFK{-$79gn&q{_j#SCrv4kw)gJb~_KL7>2<~TTESx0$xAmFD{e<)V9qB@(~(m(Cx19{?*_}+_Ug*uQsT!@7x
ksb@CXZ~fMK@oaMq<3lqUTU!hEV*e&56g!wwdnHMg~Yho$!vja>|UrvQJj}HzjzPUg;7Xy#tJIct}q_AB-o}mHe}p+i^+e-HNhP*_F3EL!*+84onUn;*^CScZ|_7PcK?%*zv-Nc
{;XU6vu}LM`U*Y*n`4U~3kc+evx4S4CV8iPZGZ%Wv_DlGWL&UI4!9gUd2FL|vD&+Ypd7hfM1(Aw$4?JoRlv#2&d>WvrZ^A-8nUJf_RpmyFaH2LJLsI??xKf#aYbrZR=IeL-*yLn
#a<Ey=#Bm1${*pov$E+t4&1CQL%IWV$C{bNkl*u#Zg)Aw7~I1HW;l7bN98`d^yaP5Mlhif!Z8zA@F=<QL|M>BfEdA7guNEtX}@8XuHuYpcwbOXBX@2Gh+i0;2&k)zJq`ZUJWs6(
$^V418?esxxjrcNTvmTSd0zPB+EAx^en%~Q(zHzY;AZ8*T%h+x>FL>E`AnDnO+|4v;`>n)XVA<)C04XTcg0#voKu38)U*LTR5Z@ohX_>W?6{7Bigz#8M|k)R0|U&?(G+`rC}{7K
*?Ok*1XEazwXnMUh&+$(V5c9%><E`@zC9|4uanp8H}Nan{9)q5NPwDN*C|}WuVrlzTl)?0d?WZmbYWIX9^Ymq^(^{P^4&Wz&&+u=c0X8<X<+4j?o)~ESzbW5_4Ag_%rGBtPnHlH
`1&_=L+>)bc4t0ANaPL{i&pC5xiZJl`LhD-;-VfR-8D+$Mv87)4OmLF_?BK^(+d4GMb<C3&WKv35oM_^HE~uIS6{XqWF8bbxz~s%UM}~fOVGX>UAY7MMs@l%JI|Ve;PM}7XWSH&
FXN6(;l>_|Z2o&}nrDS|cRq<LIiXB|0u1f{Jk^_B4sE_*E3D^&S48?pu`jwqT@JUv9tOgl*?&gnbQ^R9f5dm+|4E7|V@OK)uUhf_(U0ti$Y>jjaOsejpHDNp*qsr~$57FrJ0CGp
nZLd}TMsgtz@MXjRGItUOX$tl#6p75@T&X<=!rZhvJZIReZFu9R+OXX{RcfyE=<pjw>^Yutby&(?^CVLu4bGzb^=xQPUY2Mb=F=!P{_vhH%bg?d6?|~DZvLa!R$86@1G_tjDO%w
U`wo7o=Nwmp{gO>>rHvd6`*$YeTAW`82lXzrV4vNS3i9J`Wnssba#S$GXQNm0Vnp^L()PcGSEIoN+$;q^ympmC#<t66#$I>`+3u~HOd4E0w$l0h2VIBn#%{b7BBXZhlF64KUuwn
tK;i@GsA@d$f1@IA69$T+=14afO(;#G#M2caH8N{On9X_m}K$@L9p{!UDBr>A=3(A9S^G(A%XUPpQbaAW1t#KdrwW3IE^yxIxWPU=9afus9}pKNC^dyN`lY$aDtbuQFrq`V02E&
&`%oN-O<Cx_70E(ukw&d&jRv1xA6>mV_=Vljt(k9Z!pFEA)ex<Z2_@Y_4s)O4+JZhl$8s0Ubppq>T~XY;X2&knHCti5h=Db04)Liqhv6~04>14*^fzN?rC!wb8%U!Oy(ioj`H+e
^HXLP*jOqDh+;yQoEzlS?JWrK-V}JMwsPLUn^-C?wJ16@(R)%2K@eqjWM7}`B$%<(%m&36o3S>06)x4GRs0@xig&t`v1_5!<tO`Ri-j4OTlc*}MA7ZbxX2Ao-Mz3uto-pGqlq0m
iG`2exM0niQK(!yKEYst>zjOr)L3TSqM6^f;WNkK1TRX?WU0Z~XB2yknDJ{1$`gQq78~86$n!J^qJL@!(e~==ev;fLD7;QqYn7Dvysp)f(E#W^9%2|AemF8E>4--#He%l}64rX8
tV~5&h7zsy93tEE+dY;dFLM>vO;3&8kEpyTrZ%nSMDn+G!Ql=Cly}@%YZHwc37`b8)9}F8#K)X=@H455@UQ$EGP1ayeUhP75G6k4*oa3JSjLQMJq)2^pPH_<rN@{N?}L&qjQ_(@
og_XSJA2er3!xuy7oAQ;lHo-@HM17m*7t1zF$dn4y-k8pUAM!L-$@h1RfETGWn#X|#)<g&<O;Xa-I{-L(mszut{ZWu1?4=_nG0O#kY52PV$wj!>$caIAyE!&UAXSeVjoe&vmH7`
+=r`&CDY&6d2yj-w4vQJnEU<3=9MXCr$dz7zl}y19vVjajTBPes&8eoCDH7NP>={8#2irx@>&!>gHh&1$>f0FFt8cd)-f8=On>}dr2eG<-*9s&v5WhZJDFP`j}|H<|0l>hnG`Q@
j`^4TxqhJ0Cgweq|K=^Zf)l5fpt=`JdF~MyhUR`m7)8Gn9?+4`K8o$fA_jmo>9Uu6AAocjcrx84#^s-``C<)?l2Sv-sY}yLh31h1B3R?K0d9dfF386TjLp~5Imcwq*WNmpNCZ)X
rGlv5E4`4YBMB)fKS-G&bm`nmp<QI8Iu_X?a`&)QOScrwA7zW~@+`5&-E%XZF#CoL8rWtghU$^9=4L+a0okSKSi+JJr85VYAN4THEH8=|&GqtqW+nn%<M~jO*0@h%wH%nQiNY8F
PAASqwV=i08_$^(*<RAzCo<D=PLKi091eS_+(4+GkznXxE@#hAwVbkv8BU}8$))0L6H3yZl7#0`@_q8wXh-$jd!_k$=s*UX$yS}J2?C*qp|UC0QQ@2WcCuh|4-2Pscl#@wa0Lu-
odJn8L*_91Az>BRO}+Boyt>G-Xy7b)-ss+G-KcWI;}}~J#i~!mwEV>UmC3sb+Z1{-vwj&yfQN9lg4$u!1{iWR$uKByYS*OuePt3|%9hkkr#~0-TQWG+S5+9CLRmN!bc6@Lzh;q%
I}rFmvn4M27~{v0!m&Hw?0+!oFENJZEQ}Vd_+haWL7iBxl<PqN*NhYd#byn$CE+~F@S?#uirV4d-mlFe9zEg$+92>R@dWtrDQvIt3Ahjfjd1bN8J_xiBF!YaAUx(#0S-c9bevF3
onPg514INDVrSbLAd}?;U40`V=^&Wl<vIQT{QmaR15+Vgc!Z=3dR{Xtki70hgZ7gr4s<E@Tyg@1D7&%$>^dNB=?^<p0}`a)B{{CBxta|oud-^2*ISy9Ew+%+rta;O)+4X;0S2Ma
Kj|)9Xp2#Q^jEwX0J%MUK`^Br9@<XUQv|1##r?x)K97SESOwp1z9!bB#Du^-p+x-iA_pQ{?_!c&ZJd>o2T2z6Gx(BP2rKS#o=5<;{+GEMT(5D2Q^;%cffkOjE)IW@;9c#16*9&b
hmup_3Hy05gRUiWRY=$UxwCW}B6HV_#ktUg9z-FtD^0I?ou{*zXnUu~^~;$YQ+v@f4JzGeRH_l#f_uPz#V)6vLE0*+$CXrQ=^+wVpzaXNZht~-VWwOsk|4excb46B#Cvu5Q2``9
c~GNsXF#9ztb`*CA(BEf0MU!Dkm|R9MJ4iGYc(OG)`ph?9lomohZAqcx$CqJDd}db-cML?ftlg=_aZ_<JvY}8F>mZl-*Wi*7-NF;=&Nw(E2%xn{OA94NNQ!Mztt0ornbkkj1u+n
UJ1-6$t3A?WvyFMAWPT6^xA>e&g1ntqsv#rKp8A#cAP44x^`b7YC3I+*9z(+S_O-|=e-SFnzjpre(~d)1zK#+dssRo)@kou#mUzLN%;bKjOc~ik};7WIaX&TA^}Dn9$wx~bvId5
JK@LG0pZ5RqC1iCZ$rL(o2(}OXkE3C;1zJ>pqnlCL_}|L9*DA*uSeNgbaEM21ljqKyM&cA5*U`1Xa5Is?-x~n`raT?qBI=h0!e)Qs$f5_&J&|24@5?8ZEe;o2#Va=L;;qZq7Ed-
7=S?paPK2FxE&$a93)d>@?9xoWMMAXmM?1qI)AFTCX*Dt!MioLQLP(6)>(`oS?*(>BKfATvM}iIoF3t0P5|`Xv)L$n4visRP#NT!*DH9BF2@PTzrCZ>>I;&p@<&bL1g9$xtCon;
?X>9LYL@VWmFabRNOtr*WA_bF#_)#T!k0QAYDl27tGuQMF$kLMuz+U&X4z17a<b7_0QUZy;2b4vyJ7#K8Ekx~{O13bhacYsF7c-s=CX%>B;^4jBp%*m0K_j8EY2FRF(>aJP*;OG
Wn~nSsoinrtr7ufa?dhKq_JNe`FLU8><E}xd&0)`*?EgEkt@$aOg<~r;28=nuqg69NAoeLKXXeyF3pIwAIwiJkiV@fry1$79`1FwIVUsMJc@}Bf)w(sI1PPfdRbIP+-i5E1k*xb
Dm+QACXvK#$Wp3c0I^QF%5_7{mg22?HqWm-Z4B)!OL8Fy*H0q-mNP;Q3_FIjZynB*ojEY4U|wcl62+YBbW?%V<xgC}hsUQlo#&1tUx>S^?(urg{xh9N!0LL8$KIP%3|%wnbThN;
NY8*0?KVRl@uP5O)KJLU#&UdnQB;7`Ca#V!O|DG1jK@cs*j!k7jFbWIH4;QN0UTfgb9IMQjf{ZjMBe+Ur%NerH4jS7uqSmW8DN9s;*|`Jxov)3VXcfbyZ^n~=1JvUm9nv1Bg=(g
h)JRSv@b!<q3|n+_X#SNK@BeHbnr~dQBxSbb62-$YKcwi{ps?gI|c!WsndU}aG#Nh{R>m&;>(F3oWMTUtZ6HR5Uvy};Zei{jLW9s8sO?tbr+%DgOpOqf|-P+3meaG?R;ZP718Xo
^D}$avrzyjxdQ!=SfC=2d+BLZg}r6Clh2`1WqP2^CzMG0E-`E#PMTI)f_9xYZ>O}wDV;r0iZTiD@nr|k2e3k+PW7Ekc%Eq5e-ea37Ks^)RTI_jkxINvbVV2iT9;9EhNIL_{7G8<
ZC}}S?9$O3%$8pMZSd@?2$4PuHZ6~vA1{#U=q`EbAzU`hFM<AmKu9qG^K0ZGhpJc2H0Wt(QWwoL(#E7QL)1x2tSf+P)<(m{o}ILFS%IQr8h_inI50Lf|1Q0N#GrDgc+3?^o0Nnb
F}0MWE#c^NTySUm3f+BfSoiCI3tJa=3e^tDDF*jw21`MnrNdFtrU@w|rv@kW_!2R37xrZjon8N?LYVnxJmVh1$s4n5F-SFo`QowvJw~JMj%5$&$QV|%BTy0Fh%!1Hz+1HxdqhnG
_?jNc61lP#FSAfY#kDopU-!sNIh07)zZ=F@W8oAq`nFoJ>o3PgEk{6LVgcWU$d~F_<4sH&LV04&E2bHyE|6@<V$rbM2Xl?XZV(IA)mmmSeu<;eAar^^?8XK3GPf@Y<{b6byRKK>
l-u#A?sQ$~<)q#N#CW|}_RjvTdQyNGW(F|~5|+VEIIW_8!GykdsQ93*bp<B_x~QziblOKgYRqi|KYF0j;1I<xm9RXeL(;dMz*&O`K_hg-7o3122`%3W)<T!FvUVydGjNkeRM;YG
O)ka%r+N0llu(+@vz}MAE4nxef5QmHduqSXbVY~XspK%k>YNiRJ-=X?*M=QzG>RZq1i({@8>1)0Df&HRDCWVn3Cq))52UT4z7?exST*VYtnWl;nU;P{i#NR1vR%b4jb}=JrgfSk
RQW)5Ww%vutc|@^KDHA}LzMJdp-JQ0$@xHv$2g6Sl9Q;S?K*z^-Pr9ZrUVwsA(je~4-t<NLL}tPASD#+GPIu(GR0@AN}4kQ<7qt;ya8?Y)q8`3_GU63yJz4qF=tq@L8?MTH$mMn
8XF0K6I2u>1i4N5CuZZ=0vYxZY~*=x%Hj6B5N1LF7N?Hfly3!q;WQE1oPjZ>ls*=8XK<A2C_UH+7}n%;WcBVaXV(Rz6FRAlzQ+1~$`hA<WAUg4Mi5&!i#}M_sWjKOjB8or`^sa%
VMh1W38>a@w02N6TBz&^(OG;qBjNs_yqP7tYlSv;^Qh>cx1e52!tK^&9AqkE?Gt5}%b-h8XIv{Rp&y8eq%_(R2#7gLLI%P&a&g*}`BDKZZI#UmF#l58zrAC|ljGF+GGYTS-)tUq
?s+^MPOyFpH|I?6x?nW^=!%ypK~%jzf%2lG(7&28S<XN)41H*w)<5eeXrs|%XriNcw0b=r*TPM#TQ86iN}jCBUYcM>+=I+80)vrFCz5gK2i11`v{?!TB*?!I&t{T-fq<MmSPa{P
Q+UoSyJe|@<dTA366s3LA9K_#Y7D!t$TknJ>G~hgxy30?Mf!0MTEhO_E0JJt_+f}{e$BTT2N2w|&f%Zt?;QzT>=T)g^%*iwf2FGdwBbE0%VDRFMDT0$MdjR`Cb+Hwf4V>;{sLP}
hYO#DNo=pLITKm?Xj0D+lj{i37E;&9+&zsZIvVQ<zeiO-Ht(GE1E;=y{y{f;Pb35>DWN>6%hX~W7Z){P1X`biu2>?lZxDLUlA>La<C}*A<`k@oVUI-F*UGPie?8OI$`@=LcXM$q
)cwk!SCd?YW$)hzE-*4h$6fqp#6nrpf98J!awfXJ+8F+{Elz=pc*6wmwPj5|mD3&uh>toDh{gxPmw`8;;2ss96E-QjL66>KIcP56TKV<EJ}yef8nM|TDJU<8e7CJu&81_Y_>uQo
=)6=BQQ*nZ@Y7Z*m3J_NKrJgFo&Tp;IP;Kj+D`r*b0;AN8s9$^%_)tFyyM@tCtIm$bL{KNKyby67a<9~e;4d~p-rDZLZ&xw;Q8hu^%8d*2u;|8h{34VXMp0}(%bU}WK?O!CZi!N
R;dF0*3|>lJ0Qxyeq0?v7Y@NpW+1MK&nt{0Wa>rLPd1Kup%d!efd1IVX+qzSbtw>)8^qaMZ0IIrB?H_Sq^>eHmnDz(33GW(0cP5q#d>ONuFbo`;z_BBY-GT!>XgN>7A#B$E?==1
UjZ+v2VK)n+*BsQ)<#gGTA)Y89iih!G1xDvS0BfyJs#QsGPXM$Ln9JD0TS<nB{)G`qumkDvU}c!Qex3jU^^fXe*8-*FY)0=bgi^n)yek>R&o)Z1uQfMSb8$ctp!2#n2SX7>w)I<
&s-QE5xemLPa2?vu0FI<S2w3)Pnrie015jDA$9*Y*WQp0j%TVHn(4S}zfnL{^1mNaN7FDEW%w;laWmXbk=6?T@#%qSY}#kHV4o}*Zl1b;h~<m|lag}K!pzIAY%Q+FI9!<}sFbpT
wuTsZ7r1&9Fy%Er=Ep4LdNk#^Q-UIE5o0y&u*ZWYmajpiIC=Cf@!UEqv1OIDSRK`$C(KDn>n!{OJ$9bV+VpPL&5F2psg<JsWDEcNF%zP>@n`g=P*J@0vjYSGzKh5~np1|ern?Fo
VJVrFCMuJo!i0*@tbGZHAlPa!2euY-nKsmIw38vOPr9ey-qT0q#g=Bm)Soi7A-qzoOHPSPx;zH6nV^|PVo>qn-#NAqk$zs9eov!P0p(aHdU;T<n@cVl^*}rN;uc6jS`kg}g>eeP
sPZ_K61Jw3o7iTPD2{5oA#sBGR)QO`zxIMoSd*DyxZHsv63BNrdoRLXz=pSStLaQ#LU8{NL%4_#*%xl5{%{SNsh|R^z+5>8pHUL-0l2RAyImQm{8F^8`BAISH<1WO1KoF<0DlIF
QD!GNXyG|}0lzx{(uICw_fcWY5{$@k$P61tRTalN{9l*`;t7Hu6Emw`4Yyl7u0Zrm9*aS%YL4<rE%Hygq-HHo<xnjcRIgJqd<rq%A4M`;5g6KzM#sBiIgt;mIv#Y%*1MB&H^>K&
J<kWRop5#xr#*{7(&{v*?J-wWSf)t<13P+R{I06|D_u1N9m?zm+?1JQG8#P&r2E%R0aB4hpCPB*cZk?#?|byzk`PT4xE`}5EsFXsKr1+Sb`pJR^mdg>NYMZ!+m@BhL0XeW{*fbM
r^?^zoY@{Rwz9ClBF6{nR-O5nohBx_M<2FBLP$g_f+%*%m-WW&?yb_h*RU4+0h0r<Y?xU%slda4Jhatqaj@X3e3)5r@SDDM;8LFVT>jNxCRF4Ru5d+&w;*PW(Q(Hb>okAOu;YVZ
e+ENGZR!N`1j5#DtCen8%tST-Qv1+1m7N0VatKkPU!`io6u*_VRt*FoeXH)fewd#Oal%GrOtRI^n`gggjD*hRCh775j->wf(aH%T(k;Xq%OvO!D*9Jrh|$@}K5D#Q=L-M!iVfb5
K!l||q7s$3R-JXO`v?heFYTGt8rBFitk`SCMlTq7q4c{TI<~r5+5}8{As4~@fNpy{Q%c+oCLtNf&j`6MfL16U9k5DCfYvU3G<3rNm<i^r|5fsPmr1%kM}Dm|J(%;DjMU&Z_IOa`
wL@Gz!e@V^gAj;*H^AE-&M+5Z0rP@>w+t0QJ>R+-(b_m5u>v(SjX5|34ef#X^JCnkn%~sM%7syXQ}^QwRcZdF^Prm|TXk#S-RP^fkgQ1WjioZW+A<K(yyhI+`9?iIrW~sdEZ_m7
y*2^)HPXj9gJvC+q2Yvta&sUkrtv9cGQkVi0F8hYHsE~NU9k70|IM4lHGTk)U2=mYg1b~l;!ZNxAhn>degh2X;g)+jivr(4kc=5InKR_BMUIRrM3g7Ab(k*MzxAJUVof|^c6I#r
%`8GtNP?FgKr3eTlw1ct<BKg?5jx>}3PbAA3@-s7LX0}SloOPe^KM$sG$>S_nT<ndX_A!qX79}oAOPB@IfnO=Lf*=<@Wm9Q&`$nFF}NM_$Ct&jA>K)X?@fV{R^n8IN4@JjQ--lB
#kvG7xCr6+B?J*^<iA({s+t`vQSXvRhFw_F^DTW4lc@mPkAu2fB_U}&;z3Gz)BF^V6pbjie+o770EmDjNzD=Ftn}YRs%NXa_*TV?bnK=2qU&mLwEJmve5y6CPr-M|@p8y}5pG5F
xT58RVCDDVQ_Ug}DsIFch#jYB{3bEq7Mvz&@atp7_FQf7Lk->F8lQ7D^jw}Ug44<80{#68sc|XVXfl2@v%DE&`52Ay^dA*goy`>J>MM6cO@aiD5voyZ1ia!b5)}{!muDRIFVzmq
gPLvrc5JTHLb@0zsRNg2gAR68^{29r7_N~4+>RbzS2!t7ECSI8Z+ugK%0b0s=pl<3JJ!GSzsW3>Vh-<8k_T)(fS?=xTP_%rGvTzW?^bb*)N-*zcsd11+}epQ7{eiHuwyt8<WhQ@
=YRL2ba?bumW*|&SxPubMi=z-0MCLxC!-g?Pu?9gms~_pE;vEN%e&7)Y7~Sm+M}cDZu$G3Af+R3ePPHMdm-2MA?#SRIqyWF>cW<xq2=;gSZSa8=282QYtU1qDTzxJoS5D7Yq-!l
^DA52M{s$7;s#oFD@Erf>6HaUtxkVaeygo0iL*cGnY<7K#jaast?d{lJLaiRp810mo<cAgSz^{%B#)~*0*~Gbcq31wN(AmFHCAYYZjAYJ9ez`NkF!i(VHZ%6{Nr*?f$VV7^vjpg
!<9nX*b3A+%aJZrzv26=r0g4G^h$bLoW7T{VG7WQu3Bf<0x1a|0T*X~3-g=<4-Y1zD3#CQ$I@4qsGzWK1N6$NLOT=I<27AUI(yAx`N=)59&N`K>JCYEr$LJKY=mATprk}QtUykb
0d9=C;?69l_54iHRr<vkqq#+F3ul#FmzexSuA)$j_NeNxuU?-F`Pj4(Q4ix-pIf`T@{naC-yBPCKeVyJJY^u8rqxy&QHwEc*cDY8(l$@S^V}b7y9?WHDB(pkfQ#35oS$kcHJ6%l
dB+^^Qe50AAv<nnRn?QczDvD)v`!C!>t|xmJAtrj_JU8yZS))yiP&MKnX6Ngauvr&TnpMjtW<yoB1xy}WpKqVH(XfP48T^VOh7`6CJR7awwsKQ1qwP~#$uip*jTcs3u3~tk0$7s
Zqe)KEsb(ZJ4r}fVCViBfNe+hMT>2?K(`#;g{QFnC7!P`c^Ri#Vpx@1`kBTL)P4buXqU+uu&)oDUI{YRGa6sv7?dr<x(5=GUcuMArijVFlr5UZ_I_zNzg1x8()>vf_#uaB9?dYl
j<w>;xq!+_W?LdETqSpJ1Jq0~g}vBcdbO5)gb>o{2MY$pAnYquRyY|y1j;*P0T~V;P)cdXpA`mdG{A1)zBJ}~oshpOULx7OwhSOzGi^v!C9d5Zmi`tPOjo6~PS%A4@IkvyTEAIk
q;^w{nE)?E?Ugp_%~lemI!q_-rzU57^Vs$*j5;Yah{Iyl=m<M8F*j#<VJR|bYL<0WYX%hrbga*?mR5*`iaV5Qh5za!;b@DP3cfKD6;l9(rKP7e7|efl*6CeY%rOG<#CvCTVc7<l
Cr+I-BC0LVU%|@MoLlHk&fpa*S$5Rtk<?9cvNL0lwcZG7mJM-K&0x`B{42r31hqJg7pCT=%=E&=jCRD0-e|S&`kTVj25n)fwd~Dnj+VQ>*)ysNO#VJy^bB#aD`KCS|IR%wS*K%@
IW(tYLsQXn%)I9(<-=Q8wvb0SXn=zGmozKom3E+#X)sYG&Wq9P+3Aoh#K@2zQ1YGrHwVX~>JCrkJ&Bex%BABCHn4^P0s}YaG;ofGbnN*FPPBqlt5tLglB2+k;I6lL?v)qjQ1%;M
i*PAT+u$^U6SNiJeIH!WQKEFy>Gce(J)h{(P-<9FU@>-*vz7w=+=D4uvO%cF;sW_VJj&$VfXo?@-VRNdy}{Tnk59Rmx`pYRih1FZW4|}k$vB2JeH2%R2cuTcL5G_ZN5*!;T!GL$
fijhMsuZbLK2DpW!Ot+`sBHivn%)9o&rMDQ6Sz4W%O{1o*9ufwxr(FvH$*>Vm*v3fVmYWZ<3*MiKu{}HB3zEPb?P0Oj6m6m>#m6MCAN9UXa2LcbmU|fuXQpgt%1U9kBj9e2nsZP
555Mz_ugt%)&Y&>FYrlLmUE0Og&^ig^4e>c`oI}{a`n)yEjD+D4d?k<0Quw2fZqV2n~fb;$K6#ft4Xdb%_V7VsJ@j!PgG>_x%7tf_kGT*R+>4J*z7&<`>LNYt#w;eG_-Ur0aoQ#
(PmR~t?VTo-W`&|c~mIQa#2L@p#)WcZ@a6XQ&=Wup@ur@GH)%>KQloHt?heFF__lQkr(OPaN%jt+Tz-8b$hK#CJwm!p@s=W5LF&batEXMgAb}!P`y>`t0VjaUHi8<a?kpN=)?el
`WmObGV`(qY3cz(dIL%3Fl4#Q;7Oe}<bN*0r|GTu#}ZLGk~F4Bt5j`nH-bSs`@R;&L2VUg1T2XENkdXnkiuZ{&1lz$)+o$nTDEv~AL{I=UCuDF2|jwT9)t!ZnxVvRO1+PzA4G7?
c}oGuqk=72Wi%<ffXC%alY*f#CnKiJ6yJ5cG$?mTm4OEoOSOCW2i;2R(P%9gY5;k6+}KlR1AdK&nFl}uR3H-n+LOUYInuw0YUvQF?z<GKk2QCylB@ffdr5eYuBA5z)u#fqsWJMN
?Af9-srqyQ>)MQ5GvLGmX_}P%6Y)J_-T3nFT1|HkYL&D(vT_gx(Jw~?0$s()Vm)RBHOEF2Nf)Njt927wz%;SS$i{TlXYDGcf0gPh|Em|&?3YT{Smk9TO2w8>QB^pB@VIti!P~n^
-1(QhjiWq|Vewl5zXb=l*T47;Kjq$!nhF%fv4Aa!F5a5ubh#b$5VWY}>Mq!NHo{wPP8O83tz4F>QWLE}&0B$FA1bmiRKel(XL6hF3_<LwNPWa|<D!?u;Z7$*5l86jWQ!RGXOjnq
#I8Tapp~khbPo8fu7kXqc6Ke2V%Up3k($7--%?oh4!Ql@OQH*yH`ghbw(pa5^1(^wpu8`mi$rnJB*p|}2xsE5_I{WS*&WaVcZ9$FZbkAOzmNylOJ{968lI?N-hF!^*Gy!LjNDDx
gvM%nK?REUV_fAVvPtZTR-&IcJ7JR1yCB$Mn#W#6;C_Q^b-8cO&sxA)#W2uV4krHyb_P1qW*c-AMl~phz`SH9L25-H3&0OJEA0X~m_Q4b-HqP<^VL5`R7}i$*|`#z1&(7b)-ib^
o*9qHcH)kS__*hX&U*r?$~-wBP~C*3OSg${Lc^C>Zsb+|%m&N9<s_p|fekikFBtmV{eVK1N>rn&?<C$1!ulA)lO|?iK+i+dJGJ7pi*8sx<+>0AHG^(WM{zX~^z(RRjDa1dYWP;|
M5zs0^LCDmDa^_adn#Yi2&{uxY3KA3K#m2ufQb-B=Zwb<qfZE#)S@><Bf(cNUY#vwLj}#%)-#J4PV2a5#~)l0Kih$fC4j?mst5p8$sfjx6;0LKE32lwK~pqAZ5Cxj`zrIo!wg=?
i0I46qWFJ`zHO#;M_1ar-D92bgQG!QWr2BXNv|tOzcI0jk0j^>3zuzNoSV^rJW#YzN_d{6AmBYR>EK~p6EMUN_fX___9L0^E|x0<wGiJ?n=W+uI`nP4j#4<e`#X2q$v9nC(cBOn
vB+kTe;CVcP03J1o#X&SuwQb}R8;&(5F5VtkAMHs2E(@|c&`zE0+RgybFc<ZHd7F?;%x)9@jSU1NxEqm@&cVKr+~8QD!uc})G8)48zWepHrIwy2~7;BCJ7iY?vZuGy;##3lfR)V
l0jwzZ=mCxU0CiB*SKxm%dX4oU(VnniE+VMdo91i{4Vg@wctg+G={(KGOvrGJPuLBH^v=u(BCD0njdO6Dm(<BWuZLs-IW`+6esJCFqi5BL=S8*a}5y?zFIwz!#dB;6TyRB$A^s!
?YiYL0g4)GGB+bLAQ3FUlfgL0G)KhVgKMH(3xqbToUNw{0QGf@Ukb5Cgn&{YQhs1|?-0`&-(K`%GSS??-cSV%gzZP-pP21qGD~uPV~_r1quEgSnFx10f30sI5*o}Vpi(Lc7@ufK
zEeb-qLwv?y^ZS=2k@dry3a1w<`JCF-gT1?p5`!C)=M-+R^>6Y;De4H=gxJnqk>B7B3X4JO`DuPRZKg*QaG3=A>t!1kFe-5EM)#7@hlLf-0j+~0O(O>tO<U7L_GJ-OJ~`d7a$oq
uNLMbG$%)t&a<JER730*j$n(npku3#0J8Yei3z=$)NuXO)_KNDBa<7zuCFqQ%W=uYL5hqb0y;7y0rup{LMMb&)`nv4nq^7Bj@I+gU~!9PWZyDs+P~Z4a^r9Zp2Oq-WLN}1dtLJY
hl!_ZXi(IoK)f1*XTAu&rIKGG%uV>t{g@`S3{m4lvg%SnWFU>WcIVEId_;tX;sX_B8R4hH>Z13V(PA%<mR}VgL=vw?!b>bi@$(5$27(#vGg~I{8By;CASZ8e!Ktz=eBO<!=9$=;
JYaj!n}A3_hKhT94TsnmUTa#<7|e!HMx1ivu-}tIdpP6k^tyXyO^}KBPIFuf{Bba^lA<>xs%I?7aj!FJ_z&N~mH2)M*`S6p#>Js2b-`sAi$9fZ#gA-q27{^+aM@BHj8t4dl0wC+
r(o#e4*{h(HE>c~z1u4rXFK{Ciqxmmm2%x~x$z^?xIjM7iD)s+SHU8K`FJ>}jkfx_U)apzk$P+R4UC15j&~g)=WP51&+UL}rngtZ0j(`Gf3vO}WVuor>QP1Dck4dDaz*Sb92A|9
-s6M=fa~Z7^wilbQ8hGS^68r1j$d7QFDD?|6c@z+^x27E=woy82|jRl<Xu$dA%#8SxP+Ym<b7M2!uM@8QRW;M6c8Hw`+Fnpd%hFuUn~O8CEtS%<YVN}TP7i=e&RkR$ZI(`1(;>_
8jYG;z)SeZD53VQ;XIHQ9(CHwd_Eyb#RJn~`-r)vbV|snC0f5Ln;r}m3YM)>eW&*G+Vv*!RALx%oX;)csgP!3?2hQ+$>@jaa6iC!JtSA9l2f*UaU*-^owLA#Kc3NYbtT<=1&n}i
sptw;udy3%n{a*N0oBh9l6qvti_`Un?y04Shmw!<*_#h5jDI;V;_edk(&CRGpS;GgOWaW+$;uwk1HNwa2?Ghi2-LALp2vA2M{M{8LzQ|=JiRxThL_w>`5T@V6y}0(Hz~{?QV)XF
|4hmn!qFfUP7LIt9V@0<rvNvu;q+(Yc<*cAM35O2_M+OV=UsfZ7|}Xv)Aw{oqM$(3k+lziRmh@VU|yy>O-_Cxj)+yan)Tt+0$Z^fb$!k@*1wZ=4Z759KW^RoNpQ(8TigZX<4Vu0
#h16nlS}~peY*cPY!1xL-24D_FUHt`!KiJk^iJxjFp+1kGw}YYsxj!Y+A|T!f@n><%+-p+9Pah`=LnvtisG2#iW*sp3C@nQPLBhaRPXrSOWhn<)EOe0%$Nsj?z5=?Zk1fnNv^Z`
GM{}##X=16i&WXwop|gLG}H?S<bu!WcLzJ(qo7S#BvHTW5eo4-fA4@kH-S^;zr=(95@5&Xpl<VRwhWQWU*Vlau5jzgI4=9}coy+=v@%Ssx{$Q)uoW?CS?8_G#`_sFGm2eoS%I>P
JVlSxfvj_6U})~ghemGO_FX&Z(jWkp#KFn2!q*!RDOB}S>%9)av2*VX&TsYr%O(om<sGmIhi}FLll5W|#Z$4?`5=o@6N}K`SeK<MI(wX>y_$CxdtPiFR6M&{GqrmF9^1-=o9NEs
2dd$O<8z%R2qG6CY4`EOB37bSSodKX5)yNwS3=cG2o({O3q6+TTv951Ls!+--}%aYhT_Is`2|?8><CB|EOg@GA%?tp_F8w}^a92`*;SxY)CgMpfT|srXqK(ulO+S)@negWq-#ss
orJC!h3uC}R7H0da_)v=#-D2?nOnH^vh+x)BG|_w&7L=nSO)<ijw<9SUA002fW}<ga7yQ?z(4Cm7(Rz7Nt#ueILO!y{8eDeFurJVY*bTT!Ghti9Op_lLSLN{M=IuJ))ngHAQ`g@
UyNd`hRa!e&7)E1&GP1jalbH;=;Mp5wREpM`u6I2sfsN!zqc5u%Wb;wW<!W>rB1POJyg}F&Xk94WCM<MCO{Si7%0vxq<zRgKH!Itb=+=$dE=(XOSAr;uAyJK`EIuj+K(*==qpU(
lNP`=Zg;=P7AVa{lB~9PmItg$Qk`UhkLjIXBVNo1{>{mUdwsE<nYxLot}5Dlm!d2TVHVjH(h?~0n|Q;}QjA<f-_z&DyOYMPe)8`m;xHIjm~>TpR(<joMqA`D>mSnzfKC|UHlNPI
+)bV@+8JEeErPqvBd>j+QRzfV2U*Fh;{oPk+2rR|%;dZ(D)i_9*5WyMaoJfQGd=u6AT=Nu{x3mBU{}gmFk6QsS)Aeaa;e<c#WQCyN<4Mh1wo))2=t<oc~Wjv*AeU?a`88GFSiVl
YcQkOKc?F&d;;u8Sv3CGkkm*2C(fL&I^cz82}(uul`?u;N+P3z<HNwxKTdIE#E4L&h$BpOeyn?)tkE}r<vMzqCfnBBzhOoMY4$&6JM;SHc+wlX>4x7OAP%A5ggfp?BuMdY#P2aY
H-`Z%s4^=&olp__$n9F;@nl-F@Eh=7>2j(7U`X#F-k-|V_@kIz?^5Mb)JiV^wC*(bfz%#<7T;&-34HIMl|VnV27Rc)y-E~~$aN&kEEPaR%GHVA=8SJ19dkV*f!9K5hPpW8SI?VO
5r^>UEOz1?1X+NrI6cyq?6lD7b$d`vX_8}N?s_2sSjH10z6H!#Kzq(IrU=iQezMtq8V9n3e@{lnH?4b02r2BV8}zRHM{}FlWpLf}#*D;H%e|dmlvtnB%i{VmL+_#!S!h|=Gp5J~
F`yPg+n)H^(q*5hF}~U}((;79v}#v<k~$92y{s6C+^NuCArheL=UKIS05{D1P8J=^u5dLnY_X3~fi&?T1@2VojKn_!==-ocm-riQVGia6u}oIWXx@_g=u?kD_ADn8pxEnBgD7%f
ztTcUHJ#rf@OY4ni|_(`1m*OOru!aFSaF}&*DCBY+Y*ZD2S?o@cA~oL!y8ufCV{{+%O6|+@{XkP!k^d^saF2}P(RdxR+I)i6+3hvaTkaM3&n~c)JKxUo}(48zd~wvX*}l}tipJ;
og_K7`u;n@5j-uLxMr*=l?r2;{~ORBgDFpFFA4r~guX@BYFp{og#iG7#f32V>We!c%+2STT^l9EJ?@0cWuq#x6P?MNzq!jYiLW9jel=eBJyPTGZ|rcwfBo>Z)oq?T8|8dO*KqC!
NbOqz!2aqnu==<Z%i~i$XbovbN<lLqRXjuw3qW)WxuK*oB~xhE>t&KPVGOx!mqW$Cyr1U`3U-9MQ1dQl2_#EJhaL98yV2~LE@Z`XQt1h=^~j<mx2xigApUBQ3ShbGp09L`vinm*
^;q*9NAJ_;J>9%vC%SoN3k@@OLUPv@#ySFrgnXhCw%>?H45if$q023V3B@}29~4F-LWx^oLCBLz6e7sP>1stLYjyk%M9c?MY3yGz;dfQNEye*x?cI&AEq+Ukl4E$>VKOm*QELqC
w3eM`aMBy9>O;XoZzrkps_|hji(dfbiv#mV1zt}0Ck%;Ou_?oNT*#`6mx{dKXI+~=xETksw@JrV07`RDTf?OdeJ{GgftL^(ilOR$J@iG0cXUvy1QpT3qB%W>Z!}a1t!Sb!TD<a{
r}q@&;EXa>M?5NqGN)sh9?&B*b7^Ekp=e^CW){pJp{(AEZzOo}w0i0UC73>bK(oH_S#t%lA~*5lwKFrA9y~i40`uGr)tuv2Ee;@pXBgoXk4?!f_3#acQzf+KDgic>A#WAwRVr=5
7_BgD3H!}h!d~guc{n%psP;8pZGi1E;KVN!qf$z<fEL;s+_X*0k|SF_Ek;q`((x&DN1lFV;;LaR1f1vfJE#}@mHTaItMZFQ<cnB``QpS9HV4D6ra=;fM@;75A?4r7?{yfp-eRC$
MH=YFEYGzT^)~+aQ3HTuBmz!W{;-&y+V+{61YVzTI!RB%0VBf1_+xpez>3uPj^LbE{8=<V-X0RZze?@thZc3ZEBjoC{&9u672gVtI^i8&pg+9q%#N=8xo+Y>nJ`6dzmyUV8{t*9
!t$A%ZQQwjR1(i(Jptg}kMz=F#wazuT<5rmIg!eckZv;l#N=|8yb?EQfI7Cw;WI*D5l%k(p&Z9_3^3k{r~oB{u{#owHMtLq4|~EmnB(zXCi(4yk1YR2HC`>e<my;#==LM%icB1t
OK_OXdXtZC<PTDWfJ`%$B%$D!^`byLDdOl;{upR8Ls<PU5<J?Xt*Zcn{)mT2*H=ZVCCv|3JxV91=33D><rsdRcQtsS$c;<mXT=i0r2_W;3LKS}aOlzjgQz1l#ecoRN+gMdI%tTu
5gjR9WukcxsJ+h~7f83ii^zJ4O^^5jqsD5}-0y3TE|!c8j(U~nfTFVP-(dW{NNg<il2h(8@TuItBzx+M9W9T~=<O9eddgP^1(m+;LPbC2iQZu#fXR6DD{5^v5h;(%obnZ`%S+6Z
qjrma+wTA2IDPS&d@R7MKvyg!Nz$>;h<v`zG)6XaVonBsDdv|Y?)-D=SX#Mmwwqg~?L9j{`(b}yrDa=2CFNUX!96616M{M!hRM^oG6Qr|@w)6zC?ni&RTlXlat{7H!SrN_<-{-2
J2W5`&8ET)m1TOc1~+m)1eT@Y)qTyCz!5>vTLu=~Fk~HBqSeItrZ%$G18@(jvh=>{Kz7jw%^*((!<1bu#p?X?89nL%UdOfoGig8=DvMl>Tm@M_@V9$`zRM4JfQJI{VK<^o6L-M>
apI4dG6!n$DMwEe;8aDdp;c1!XK4~-%WG1|dVmiS8}N6a8J+(N_um*BMq79s?i`n6tq`55Pgxs4xODNd(~1go&=HKAtW`SZ;11@jHxf>lLqlS!&npOyObj;p^l@+1gcr}9*I!|N
+kZhVAq!_^Xklsmi>fbz(f*ey_GqA+*UAtII1g}R0%2V%b@t}3b0=FZvjBR1r)4s({843NM$$u~>A-d}Zw`5q0H~{E43Ok_V{6+3Hp@4IX%Ddd-|`g<(NJOQ8ZFiwiWBg<`eX~~
okXy(Wbs2e3+d}Nnid3bK<^Vnr(9;cmu1=`UIg!RPcq3(n032URcg{<2Cn@l3z=+F6)dADj7YIRN78q~bL<ybcpU2(c?<|4Q?o}PU)SUh)0+i(b}sa`wL`l}LUAx}x?=GShpiPo
LSUbYL>UF-NNMZ_vSKkk)~c=Bdr~BOL*(eIrnzH<OdGF4Ws}mW-4F$p1B0hnsy*S%j)Pa3!s?g&mtUmZm+g<QqMeWV&_%xlieQYaIh25qWs6D?enTfA{@vPt>5A+gBOKXnmn&&r
2pVP`P)EdyR^$O`fOwvtw6*7yGfG0@iOr}g&X3xhY~8N&Xk<9cp(EM2&H6`N)>Cr;U*L@Wb#dr!r$^>siQro0jBM~TTkZaK&coTViGE99cBkh4L`lS&&0!q-ErGJ4Nn(z_lw_F6
2Fs|P0rS^~+9cU&MxJ)KL>nUKuW0X0qAy^wp^#!f6&Oi{A{-z<-amEah0v!d=B{*jasSPAUx*|nv)};WMmE_g-eLt`Yb!lFBoQ~HS2<IS$nM~pK@!(jZD#cKrrHLVw=zGoh!Tt@
Y6XaITv^%QwY1(=dN3ep5{5d~IG&*t+7mbzs27hr#oTb?uRZ1Ew_>#sg*<c~x?<7X3oOAKP?W~=A}?I#GXZNa(X69W?(lz=W+sDf@qpMe9V4pg)|xC}L@yyCDx_LVwNK|GK7nBS
kx&`wQ`MByiLH}iPs2c>rYCtnvWWC!L%J*hyWc+}tNN<=0`%zs%POGH>bMMuE6#A>*3G%SNAW-Aav5ILi@I7tvQboR>jHlV-!npArCFQq%o+VvR}qSTTmApWOM-=bZ7?EB(p8CT
w#U|Qb(?c2-hW(^(meyLGDcdH#~6DRC=US<{@J|8eosyc92=y+mu9L@0;aUbQ`s^osKhcEc%En^+v^zOCB8(*P~)YSj<t1iYHd*|=MGhbVg%GX`s9Gj!2P*&g{fC;%^q(9%YU%d
UusL52ruWM*-8YI#Z3KW;6vVZ-X2;8OJ>=HA>5H1Vc=W?>TtfQi)g*@0}31WkqjyXQNanIAeWC6A)Y+BQ?bEqF!-xg{;!8#@I9NYQP(G=OsOdhK^6XTb*#J%dSj+?*3a}mtJvXf
_0%^fv9FHh8<_pXVP0-V@)%ICQgN<9f&2Twu`s;2Yp}TLB$bt;@Iik_%=J3H$^lzt)uhoU!3T;yCtnYV?GF`3*LYwKIKP&o8g>s(NkM6Cp1!K(=p;wnv1V-ki*rR;HtL_7Y0a^s
8HB!}4oanQ&~r^29|9*JtR}ctrXtM!vexm{v1et;igT@79p_bi<^EA1Cb)H1`ZRSkE2<%YtI3cuGlm6e1vFdm8a_4>edn9`qJDnn<|eA>#2$io)t-o_A42`hz^G65AuOwjDuUlG
pQV6eo^4ONY=F5KPjW*@pC54}(FfjH^3&=4FnK;%R8!yXReajU643LtRP6I`LuGT-fKWhHr0ke)x}>KV<6Q*vms-T;RSlf!2WJ<IeV-?GpBNN*SI%Zjg9Lu?X>GP?YNA_lhOskw
yY@D?tg^}5bqBl~F~Z2@vZ~Nwf+vP`dn6gO4uf0)n5#gg5W}Ul`YmBjIZ!)F|J4Egr}})CcnHYe_v<lV<22v=Qr-Gx&EZgZm*tUxdqw+bJ&-LR86iIN81UdvTC($HtOJvggMRLZ
Ydp)$L;mfV^;qr&j_erZt$RA)?e=W@o4$$5%CZt}fet&!r)G(zL4y1z68;m`C&k_#Yfis+fk>&ePrRhv?({VDcA)^vgE!WdK5ea7@RJVO8Q{XZ=c<TqL%jf1hjhnqm+gk*lJxyv
+A;I)gCDKV#Q=L)>dJ6~^6D;V)s-1&1E8C7{WQtAy+y->5|m7IPQ)2;wS0ThjbiGlv7fqiN1@psDwpf;pHiskMoTYp`=bj=AE<lI`0NZOIhX%_!y4FWAmZ(2gNzD3Ec`A&`pNHa
s^jIv`~cj0LLVp^cq_R^`Gz%#D#XXK5_|9*p{6Jk8b2*}>0_DKKF5AR-6SC48*BU400nw4badv^6!rvV&>X&`=QZfKp5>{<A?Ewuy|{^osFQgX(nc(B2V00Y0sR3qNR@FkHJjr*
p%BGntbDGB^~N)CWbj-0yX!r-$R=gBcjYxfah~Y_fMDOtrK5rOCCF|LFH*7HO{Tfdh1NLh9nv&umqpF_OVoNXx#F-0xr;mO@<}gFcZC4lZiWMc1ui@qtNN@2GO!ZVq<mwFtVKFx
=RJ&msimXh^Ge~1KeUWV)AfiB*_X(X0+xY8BeL6!By!{cB_;NA=O+x2ORI^auVkD%i%EDg=q<eXw$6wtx&CoQ?UfJO&PMjhSbU#4?%z{Sp;*=xo?QrIQ5t4e6pJw=%W)#4Wry@%
nJPXm@$Bm@tY0E3QUDo@grlGE_5^p@n35jGf9*5(vr+0=zSv!>pXrl&JsV8x6dDeALfwRP=qA{!m<#?VF~B6=lr}Mm0}CB`<^Oe#5TVj4G>n0j>r**AZU?H|L4yW73LUJg`!{ak
iSdm%pDT@((rz4$!|78R#fUvJM3KE6%Z%#~UL5nC2)klIsI2|;;No{C8?AoWG!%unyLKdJ%}MygO_NY=nim8%gn%pn00000Q&Rmz;CL7T00Hg00p{lcPJ45GvBYQl0ssI200dcD
""")


def initial_factor(n, generators, widths, raw):
    """Expand simultaneous sign eigenspaces for the proposed factor."""
    parts = []
    for t, width in enumerate(widths):
        if not width:
            continue
        B = np.eye(n)
        for k, code in enumerate(generators):
            perm = [int(c)-1 for c in str(abs(code))]
            p = [select(i, perm) ^ (n-1 if code < 0 else 0) for i in range(n)]
            B += (1-2*((t >> k) & 1))*B[p]
        # Keep the first nonzero column for each orbit of row indices.
        keep = (B.diagonal() > 0) & (np.argmax(abs(B), axis=0) == np.arange(n))
        B = B[:, keep]
        B /= np.linalg.norm(B, axis=0)
        data = [next(raw) for _ in range(B.shape[1]*width)]
        parts.append(B @ np.array(data).reshape(width, -1).T)
    return np.column_stack(parts) / 1048576


def gram_sums(num, weights, orbit_id):
    """Propose integer factors, then compute exact Gram contributions.
    Only the final integer contributions enter the acceptance inequality.
    """
    raw = iter(START)
    blocks = []
    factors = []
    n = len(num)
    tangent = np.zeros((n, n))
    for diag, h, generators, widths in INDEX:
        require(diag in (0, 1), "reflection label")
        left, right, fixed = front(diag)
        require(0 <= h < 1 << len(fixed), "fixed plane assignment")
        base = place(h, fixed)
        rows = np.array([place(i, left) for i in range(1 << len(left))])
        cols = np.array([place(j, right) for j in range(1 << len(right))])
        ids = orbit_id[base | rows[:, None] | cols[None, :]]
        blocks.append(ids)
        U = initial_factor(len(rows), generators, widths, raw)
        factors.append(U)
        gram = 2*U@U.T
        for line in ids:
            np.add.at(tangent, (line[:, None], line[None, :]), gram)
    require(next(raw, None) is None, "unused initial factors")
    # Fixed numerical linearization. Preserve the normalized margin direction.
    inv = np.linalg.inv(tangent + 1e-10*np.eye(n))
    w = np.array(weights)
    g = inv@w
    for _ in range(8):
        y = np.array(num)
        for U, ids in zip(factors, blocks):
            y -= np.bincount(ids.ravel(), weights=(U@U.T).ravel(), minlength=n)
        v = inv@y
        v -= g*((v@w)/(g@w))
        factors = [U + v[ids]@U for U, ids in zip(factors, blocks)]
    # All products and orbit sums from here on use unbounded integers.
    total = np.zeros(n, dtype=object)
    for U, ids in zip(factors, blocks):
        A = np.array([[round(float(u)*2**38) for u in row] for row in U], dtype=object)
        np.add.at(total, ids.ravel(), (A@A.T).ravel())
    _u_print("Integer Gram factors", len(blocks), flush=True)
    return total.tolist()


def upper():
    bound, ratio, den, rows = form()
    sym, scale = correction(ratio)
    common = lcm(scale, den)
    sums = defaultdict(int)
    for i, row in rows.items():
        for j, w in row:
            sums[i+(j << 7)] += w*(common//den)
    for mask, w in sym.items():
        sums[mask] += w*(common//scale)
    rows = defaultdict(list)
    for mask, w in sums.items():
        if w:
            rows[mask % 128].append((mask >> 7, w))
    den = common
    neighborhoods = [sum(1 << j for j in range(18) if sum(difference(i, j+7)) == 1)
                     for i in range(1, 7)]
    require(all(v.bit_count() == 5 for v in neighborhoods), "star edges")
    R, S = ratio.numerator, ratio.denominator
    powers = [R**i*S**(36-i) for i in range(37)]
    orders = [[i-7 for i in order[7:]] for order in group()]
    require(len(orders) == 48 and all(sorted(p) == list(range(18)) for p in orders),
            "octahedral group")
    orbit_id = np.full(1 << 18, -1, dtype=np.int64)
    num, weights = [], []
    for h in range(len(orbit_id)):
        if orbit_id[h] >= 0:
            continue
        images = {select(h, order) for order in orders}
        orbit = images | {i ^ ((1 << 18)-1) for i in images}
        require(h in orbit and all(orbit_id[i] < 0 for i in orbit), "disjoint shell orbits")
        orbit_id[list(orbit)] = len(num)
        tr = core_transform(h, powers, neighborhoods)
        q = sum(tr[a]*sum(w*parity(h, v) for v, w in row) for a, row in rows.items())
        num.append(q*len(orbit))
        weights.append(tr[0]*len(orbit))
    require(len(num) == 3236 and min(weights)>0 and den>0, "shell orbit count and weights")
    norm = S**36 * 10**9
    gram = gram_sums([y/(norm*den) for y in num], [z/norm for z in weights], orbit_id)
    bounds = [(2**76*y - v*norm*den)*SCALE // (2**76*z*den)
              for y, z, v in zip(num, weights, gram, strict=True)]
    _u_print("Shell orbit count and minimum residual in units of 10^-12",
          len(bounds), min(bounds), flush=True)
    require(min(bounds) > 0, "spectral contradiction")
    return bound


DEGREE = 128
CLASS_SUMS = {
    (0, 0, 0): -1029379622414,
    (0, 0, 1): 14993420379849,
    (0, 0, 2): -32757583672756,
    (0, 0, 3): -134202799131770,
    (0, 0, 4): 33128764517827,
    (0, 1, 1): -62682155291607,
    (0, 1, 2): 233365787567410,
    (0, 1, 3): 26252371993562,
    (0, 2, 2): -11070326977809,
    (1, 1, 1): 18804877444363,
    (1, 1, 2): -82969620661245,
}


# Independent Fourier coefficients in cubic class order, on a 2**22 grid.
DIRECTIONAL = unpack(8,"""
{Wp48S^xk9=GL@E0stWa761SMbT8$j?&XiOsa*g=1zBf_-g$svZ$`qq2y`ISp8=omy}1wZ?>`d{tib7I#XQ`Kcp%oKldn<ptZz=5j3|r+UGPk<g_X#43LvOrxkLddzx)mYu;cbZ!S@md
b5k}VSgXyVJlm?m$bR6#HO)mz_B8%JHyY}CExp9`zl+}<^D9~Ek&+KL8VWeNj!=3m4HcW{suf-d!pXFg{8ZtcQ+YMVD!f%INq^XOs9|RkX*P3U`#D|mFtXk^=lb~kg}8CZ85519(>D87
JOw&zRAGQ<{s6<*&hxkNRkoo=yYMG~QsdEY1RDS&14mA8$|u-epI&`1Aqd*n#cG@@7o~(07GT#AdC5>0I?ukQn!WnpqrcRPF`PE2a!R|FNS_3|8Z$n3T(cvUr2x;Uny=5YvH(mpM!wUz
+6;>K)y7@e(^nS{$wjt7FR+KC*F0D^mH2O7V2)mHkq3S=BX{bfHQ!x310nY$H9s0+SY*+C#UVsX2RYHo;so)(FkkP2W7o!8dmy+fPs6tqvgRf}y#E><d*-UDqUdo`BAO5U6h-(HAXPbi
nOa7-q(YsAK?EedoFoM#gBoTMs!Ss(wl*|3F7^68V#p}?58vF;hT-4VYk{v=k4CxcL*40+$Pm@q_w59o=dI60rIs4m9VFSlc8ilUN@C*5<Xf0!Fvl0qcM0UZ@^FPRp!O1Llv&Xbj6_?)
J{?T~Lw{%rJA)GhpmEMbuokJzoyNAvR@ha&b-rOBn=JFm?S-ugz3&U??f6jyFLHzmm{+mt1@elp7(Xl;0y5I>i%8d8x%Ejm97%X>VBshqT6@-ynXCd0+;N|twAP<td<NaWx9kcplnytU
@56Dr`M>p(9Y8zk(M^Vm8Ho%Jbv@dyr?}R#;EpJPM`dikFJxY=3VHuZ_E-SajUWaJiFHH{vK|JuVZdO8?LjoQLgvtJvHB>XBI$v{71aEq{fUMwpSW`n+R0`8gaQ|f5B1?srbgP~pRPqn
qQYoPLqFcaIVW+RMA782QNEk7nAs9C>%g|$s5k?Zzdnr#FhH5Y*`?2A9dHsl*)wsInf7QF42z9yGn54Tz7Um}c`%)`HZaFG5@5SMR<%dV{hb==@D)EmaH}?j;HYe+2+EBh3h%K(ck?;h
ezn(}H{f^=6yh!ef>Fv9qT=Ufrpo3%RpFiHho*MN{>H0_f~4suha)M4sYsg|Vy*)R*V)RB*!AThzH=CboWlXXb#Qtwv|Le+n8>k4`X9^^O`QYcI6PX9Ox4#L$Q)vp$h3&7HoSw5Vn!7E
aT_RmB`Ea!%fokIX{#&+e17_oweJvRHY7W7VF2LXUU{i@dF?Uf!J*P!H(avlLuqApNsCn4EPAixFwU0qEq%uA2XW0t|0>?UP{Uy_w1d8`U>fivfOo3~wUed8H*>ZW6oKYx9Myqg8c`2R
^`_YQ)#;VQgS7|Gjo3iG3BYkHgM%x}(SIQ~e@m<j9Au?`iB2Y+5mAwgTtzC=_8dk|;Cl(|5+DVPp<Z+?o2?=O2sFi6_Kz~w`N%A4TYS0HDmZE)E^CgZ583QPD<Ae~nAJ`}+D`+A8kKlH
ltlcJqdIjEs6F>wo7_GafBWozatY@r(L;eF!QhAKk{ffmp$+>5@ysz5o>?A7wMEs;PfxoVvpvR%mSh#GBX*viQmD$M!=_SO&|WFcTt3$uiALO1%|C$$W^?g5HvEO{{K;Y@lW`UugADT|
?%@5E5TxnKD#J3+!KXmS%DM@R+S}H}XFvOXLMiGhlup8@%$t;76qyZ3iTRnwlC*Z715Kbs!zhq2RLYR1cD=WUN;k%##@CA5+t5$h-_~RwLu`xOh8MaA)f6@Ij4tGN!x8<jX^PrFye_KT
w8oII^Br@f`EP%_7=HT>xppSHE%Hm_-1R6GEO5W)@t1O7^KT8)a9$+hG#=R5QUuDq0N>Ak=9+)Zd&T=@(3EmSR^YF$Ynt+0_fBpNeMJdE^X+ZdDUe(GnmkIMri!DlpMd=*lb~2clyHlt
0XG~s9q&;d3MQ~Aj7x9VkzGoKI@as~t2*?dpgHJd02K|pWyH2e94Uu6IS&*3TW~O+`SGYs!8z!j8s_8~BaMEdqX00C{7|5JYRV;;5N)a|Rt`hjt`MmoQa0J0IJAFK|LM=O2TikcH?Mpm
M~FsrmsHKJHm3zbcP6+POY83@J#w459Sl%c>+6jZIwTa`fGV-`8KSWaY2s1p?hmJV@P#M9(r~9EH6#;8N2dVHC^~A<d`lhD95OzlZKrez)2K|}Q$0maNY)SaurTUD;24{%zPZ#FVLL(f
mIRYEbnf9eLAN`B)(|~#NoJri=9<8ckbbVQ#stUu4yVwYz3~0UVO*+$3y0pcWG2)Bi@gIK3`HSNmaswwm69SlXmU|J6po^B4XBJ>u7*g>R61uUWMC3yc2&$V^^XxsZtQ;>am%Ot-J~(J
8{${GG37hTkLVu)M4^>q%NFEKkj$-RZjLm`0;KUla7;+LIi%C75y;PR^X#r<Sd7xYjdcQSwD4-EV$EM!JMCH-6e&Z0Q2tH=G=r?y4Zm3+r8}E;Szgn&kzHmWKR}aTeNr~N9@^<bGeFeN
`z@uRpb@T`(=uF$h03OT;W4?E3f!N=vEvv`=Pdq!l#2KOrEA+tYAkyTiF((ziL5xnYk<f(?w=_D?yk6!S1eK*s?Y0Cj|RRnS8hn_3)nS~ch)x32Z0~6F2(M)fsN;xrnD6}4CrPN=GhcK
rH_?9croGWhaukmJ2GIVa-e~FyvTdBwloqzj`f=Bso}Geabi00FYZ4!^mJ`GU|hQ%7^>B&!On63sNi1G6Il_snzB`6udG{6n=q8F;mV+MtVV3Sd_2P)7Q4!C{DZ?dEHMyuJ-!hS2nM&9
&wNRV=IBf6b<Q^txvbCs0+ocufXTQimQFT?{26|d!JTZ$@C({=z^uuWS422Pst>`L=02irDRD9XqEd5O`4`ye_*RvV*kJ2AdnKzs5#?0o(6tIB8J&`on{h;LhZs=+#e!uUSW@5$<QPb@
Sv>Me4((~lTg7atXiB`^o@EEqAMAg*#dl3|3Wh>bCQ19Hem%Vqb5ME$pH!2gd{)E>DBXyy=TK=>miCicAJ|yBD~xE&+qjY~f?vqN^vk#A=ub(wB{I^U|CaiHtuZT=^RHGG#iKPi*0ik&
<F87>h_cr|$T{ndd@uq{;mrXp^VM9Fn!tuaGR_yoBy+K<YFlNYVw+?MT(;%;LRwEy@QlyZvXEEC#1P6WHOqs(;Z~Ti$X|AWL1B%*0v{h1O7QttFBi<+2AB#EVEV!3I*;n+NL@t%XqXfd
p+WQ+O$1MTthl62qtm!|R{k)pQp<!#h?==0iBv)Su|Fxljw$M^w{O5bp-oc^%n^_%r_jT+6`9lfD9}|69h+cneY^S@91<xxChdvQHh#Mw_fux__t=e*%k9%i)t7u0&hjg&c0}7;tmnk|
fLo1GroHOB@a4mh+^#wWe9uG<6nxYWPcoR7oZh6<D7^C!*TljR8i)9=i&!nJia1|w#b@7d@Fhq;og-Sz<0^vR01sTUA7j>EXB(R|d5Q;q0~!rAef*A<4k1{sF(b16FTZH9M&@D>?8YDB
@{Yy)O442|*j_BwcPkib6sy>Mz$$MUV^ttZ3^7?80Gxk}!w2<4Z9W8`Mx;<iUM;Z+;I1F@U~aNHwB=N!^110v8-4DDLe8{%A!V(FajxUxO`UA5ZJpcYC@Cqh1xGl&o_Ku?DIE@^$A{+%
)H(obB|pRWM5J(^;(D=FMwpiKR(1jyrFV0rg$t*KWleDM(d?G?O~B&!gWfxpnH{zKfq$j#V?LsMV4Vgb7@Y-qAa7BlD0iT}n*92;F`mR^=E#6W&}CVEi+0+T>K>ySQ(mvWY1xAxMaOVn
g?4=BV2J#wX7NoIyy+3eis~PH7|ik^A{t_xEh*DxvlD!-z<GG91Ex_(mkVSV@xZzZ>ue@*h}0%GR%aFTWQN&dB`Q%vLvcTqFQ_{iJD0Ug_qc5Jv8n=wdczB^DTm4%z9iN6>D>GwiMe1-
IUz?0U@_by&j0<DUm_n{=;dQ4K?iP=q{j(6rMppME>Qb%Ct3LBN;60jU1$P3_@9d1s*>{;=|L~|+cj}&`L?2rRXDQ_b@NhS;CIj$%m9|MOqH6Ir3G7z9C~taY~tw3x*v&o8Av|ZW)euJ
f6o1i?>wV<NF#K0;VZMzH8VRXSLBR@>-vD2akz*Bt$c#BGb&Y#-hTOxwm2~n6VjrW$aRIlFHgW7*4Pcun7FFYQplPK!`%08)2{03Dv(Srfnab$KIY>QGgZv~9%}v`MP-P5?HID(Y3AzJ
Lkk?GU@`-$^b<WsGfz75#DyD&a-$*?qv|(70O$yMaPgj=(WEPEP|b}eXA6mhzs#*(+Q*pS8e(C$ICsldf|?VJ3#~mZGVjTOIWd$f8~d{{TJLM-iFeKr(f;#7rgdz-Y-2s(;)T)`8f$p$
*9#?)WVNy%`OKW7H`-_B2MerYDm)+P8iaI3xu=(~qvA<RuPTfa0~K61<Awr<g3G_0H6shv)sf!T(z+?jI~BxN{$`6UJJi_7RPIuF+Ip^8o`+Djsqwu1q4-E6tlN23C6=sh81+&k*tZ2~
cviQVES0vh{-+B9IB?#7GLVoO?wKUh*WP%Gawo*W=olI<U6e2C+fvaSg6TigH0)eGJl!WIe{xDBsV`U~;I4yNac*?-mcCij`qRV}69cJT@5>LYOlOXl!#nK*NCI6}KWQ@3#%xh41Yck=
5k^#h!nKN(&UYawtW&YNn19MnvUjGuE>7RiuS}Ec>UrXNSI8s(zJ${(jyG{SgjYW)>Pl_>7}Gy7OG&_lv_5%MIes(;3x-diksguz-Zo1`Z?ikzq3w9s7$Gvs9F24C%b_G?{1*B&sY5@h
>AF&UCRgNMFfX_&f2KA54f*%xg*-W%6b3P?oopEz{RcO9Lb~=>1PSr<iCUT>nlmZ=f!&22-i?q}pdQM^m7K7A&c)PpjzCK+W6_{-G%9Xxis!IJG%iJ#r~VRjX_PAL)XcVzPX>Pgsp=wv
13hdxD@o$C6YEGU6ndhDTvYSx+)zR!i44#1DmBFRNN{hf3YA~m{s#jmR+7*Oz5P;qA~~9J(SnKXR}k*_ueCC6dMV%Yc25;<?N7!2KrAZYsCv4{`c28?4(XOQjW$u<C70;}{KtRZ=h1f&
h1U~j?hg835R6F(<)(z=NT6f>6_V4jtP$@t4gXdp!d4Y@FRchspVRo|2c=fiz|mqvLBY*BRtZ_+D#E>P^e~MVP?-L^6-uvL`dNatO1ZUay5tXk3a?W=n*%=pBs6V?k9AuBHYqdK$Z-5C
V1!e3N6dN1SYW#8u#`1T!JI@$<bwDB9jWYY+N|%TcnwnZr=j^?$BUG218zUzib5$JE1_R$u{)=R_98?5&o0DZw^L1uq){zA7dVIw>X{Gi+k#EnacKy~kR@+o{9kGnGTHs9n{J?uhZ;fD
ZzJ#To(!dN=*Dqo^D*S3kjPLP7NYzjB_qj!rS{M5%n?j_puHhV^qG<XzHJ<%8H#P@rc0RMHxzV#C1RqbJJ+JC0<?U&n{`OJXdtdIQop==iB|D&V+JN}NrR37OI7%heE*<lVBdqJuQAQs
JQIdbXefr~2Q|iyFzjr6@q*av6~i>PfsQ^O%!C>9ap6=Vcl|D7Eobtdbkv3Soq^X5IM}h0OC@VG9mS1pGY{%(R6^agw&?r~EuYYnY`B)?QCNhU<{>C+NPYmvuRa0iot$@SRa?WC#8Y|h
LVj-g_u|V2$xgOkXdm!P3pq1#u5=Hr<oQdAWg*x(5mdH0K%)Ylu}*m~?1A=+CCaknv*dDOjKrKkqUEwnB6!7)jI~Ml?1ietcU;ak2fbR#EO>qlEa$y9IoWUk9B?ny)92m*`h%BH6YqP#
<Lu2l7eCgD$Wp4UkT12?&V18@SMSjK&Hb-0Gg}9ufInkz=5eS!jb4qz=j^iLCbQ&`-ZXRvuZlMG?gt0X<Y|!fG5@siVpwE3$ao25KF~!7CR49rF`8$(K&b0+q!R-7kYid(?zf~W*+{dA
>XDMQ!YIVs8+ghVY-_m0AzS8?&bFr*dcw)&dScoZ*Wz-v5QP(pML)xI7Ev8*VU0*&#^3)L_^I^{D8_V6L7tg5cb66fHv6szg+KBCuofg^rTt|<oVC+-y_>aj*Kp?2(ScLs#7>O>A%OQ8
8w-KKladT&NeLhm;k`MhP+9yP<x=hfvTRR)QMAJcl^ZaE;fTD`c`x%cDaw8V-G=NcW8!e9KlnWDQJH#>+`F0kfB{ey;?m<2>@3M)^()L)jD!SHLLCf17KeslH~otEu|O!WDbMR*?jp|$
h`+q+Q0X69lkN}Gh%4@|QM_j)kx-9;9F8aPq(qvsWk{HpWhk>R(J+f%frsz{H5-Z@wNZET+%;??W3W?Q;^c=2)ouHI!lKrqRa|i871whNE9W*Y_)PhoSc9kkB$F%%!B*W#QGK)lWA18Y
w;N)P%<Hj*5phWnRDU0Uz{VGzzo385`{rkx#1Z56nNl?UY$Tu&MaJ4Zbx{0OFiF3Sw5XBzrDrZFdZu~@TxRYiNQq~iYKfz@TUN0~Eyol~EB5xxSWBcn-6Qx(D4w!Y@q(HNzvuFwLzDA8
t$4`+lwvaA50!%{HX3QE!wXH5$}_#61F}c?`5)`vtq#<c<tnXrkqj)$u1S^!Cb?g<vKO&%;eH6AkR<~1Ag^?3exonkD9JKdaujetjOD07<vnGrpf5r^<QRhB5z_R)2o#-YpUoKOI|xJ4
_w56$zAG{w^l%*J!Db#yW<{PO;M9zP7d3MwLJd9oMH#KxsOgyMPlG!}RdUggK6b-JZP|HyNsze#ANUQxK!IZ11qG8&N;tm*BqLUoPC-~;;g`y{mg1SY^({gJ+e#FJQ?i`eauu4x@l{qU
R1;0UFRIXhxrA05r@;>(U68C_w~5n&D<t4Kg-+z26jT-RXn`4IePTH7Nz?rFDRIDX-|f|B1ZXz3yRqxIA7fE-@P$AxYLDf1{N3+Q_J$XS_<cXY@W+saqPM4;l@6>KJFx>}C<y7zuV)Gw
2;Wofz1ATvSUu@AYT;qN6!@BI?#<2JS+s_qChToHP~XwpMw>ek`P_C1yt|`2^*HOicBtxn^7Syj+`_wb+?ghMo7HRl-<S_?a^)|XVZELMf0}&RKJC~Rk&><1Pd3|7v{d%qa~*b1WT8i+
$`|4IQGHQ?g3uOo00#(x!YUvFHe4W0tvmkFXb(%L*!N-8jIB7+V8!{r5rwIYX4`uE2CkBRNO#f>;Lt$RuymBzbG91Q=0-vhyxsJC0WCP(WJ4MGN(u)`54$n0C(>kC2Z+F-f`p?au|p|*
Ql@mui^Clvu!QQzU#Z(4nhzKh2KnNS5h%o$WT_XI1o^z?)$9TYA-Fk&bpG>zSqJ@mG&|sI$*|408|-qy{IbHT;6%=HR(r)2PY8$A=GalzZ!PHcc^+*L<7EkZ$0iGQ<=d}A&$8YBJ3GMX
bNgSaf0Z|uJwN1r!dS~rOE~sA?ZlmFM8hZ&>>p3POpiY+-g?pz9X1YYQfZwv9domTeOl{*i*dw8<4;ji-oPZ1pH9;%Kwh{B`M)a09RAfGt3<D}Td^`&qFW&ZmHqB~Bs<8Q>f`Djb;4FE
y1%9@a5V18OXC>~DC^J)z^Y*wA%QM9du%UGxoyE$z?Ik#G(C$dK<%hi9CAvM@UxH)lKhauEN>5UO!&j3@~iAnmWwq@;R!pv%dA`2nK_o5D8fMw1T%<-eOhVzEW;T;F1~O>`0MmamKq&F
{zukOaQ#u}$7!LOFrZB>DW3P?56J;8eyZvgSqe})MS#h=B_N?tE_O&<=5<xVC@EV{I<<PWi7Q<qLa+A~&uoy!{$XvSGDD;)iTM#_#87RZ%3kiYD}l3kr;!K_)CGxsKL`#bmVip+oJ|C@
`q|QD5>R-d=v7jD8N(J9Q9@XQ9HYbVIthyJ!QG5rQ{Bm+TrbOAS+&ndw=)g}Z-zJmUJbEBmV9WS)L5+z9-+pgTX>9Q<_crdeQam9FyDJTK|Ex4lFR;fiWN)Iq?82tKC6lml6Zf6kSw;(
c`|D(VAy@rnnqw{Dq`_W0{`qxJM_$0W%|a?s!n&b`>ZvZU|EmX)GY{*9g<VSo}`K~r~hgE%!J8ured{<pj%VQ?q{oQSk!xBoAWw`hSlK!u@a=m?gm~Z-{dpJ&F~7hqsmo*)%k9p7ottg
+m{u$HV3_Sf&R@OnATwL+pp`$CJR=CDadot*G2Lu{Z1x8?7mJtNwp|3d$y)Xc3Q-@=<tbfvYdL2bkUi+cyg^QfYHdZ4Xcb9?W=rIMZV)D@pF>&O8Gs%<BDyc61xDK=jIT6Fz2st^=O<N
9-)ag)uCeyOH&9!DjN+JpB{zkDBV|!X2#2|WY>2P4jHVwU*q|*FwoCaoPF=(iOh>zAe<l&dbc(azw<0e&Ag{W2+3WIN2yCC-O~!7{hC~8dI^F|Pmc1&$neVJ)9H^DeHbPkE+i)lwZ0*%
o-^dYMhBK)&hQ8%Fo%_Ju(Cn?lJ!^3&xCX2DYxl%W`#t7kQ$^jA>#pSWA-@^)5+{wb=C7)Hr_g@&)}+f5i(b5`r(;QLWH1|3M+Iy{*(e8RpaNyctV_K?jK#xId432^4i&=^#fN8gqy<k
fE1#hjvY(CfkZF674-=!ve1?ts(EBwKkJllX4~%~#DlGrDD46SXo0D8Cll0E{z}gIe`0t5ktwyZUuk_IA)!KxRbW_aXt%q7k*DV~FgFir^Z$t5YgpChc{CJK!zi@4&N$F9=`!^hCew#f
BPetBe5l6$^7;qBoUG$(rD0o@3_<n>N-#;tCM>^x$xGQ>qJ5dH!!b)82i=UCr*V><?yB@->E;4;rRHk+pYKCmeG3w=Gn*`vY+^{^-{$mQ*dF`WD(LXzhy#V*JMH%ARyF?+V&tdM-<^`w
L)hj-wtxJBuWR=!^mTIjk{8i6YMCPqoILboIPH2-wBM`OGP#?MhZ$#0er`PViJqtfIR>9&TCGp1{;=F}=BRr`ZyKujP4N{fcD=3w*o7$Uf^Z=9mt-?PNG`Ilr6FgBoE!@OZ=w>rfx$z;
!Ha@gek?KIOE>LEFzaz+J_aKG%9WjPPISO)NjIAYh$}Rrj*ESAn(~LRhpb>skq*opX#-G!%1dYr;rLb&vD<P)X-MgXgIuwS`I!ret_XUviLB2cef><&1{+)W+F!Wno9QFU1D^u)Y%}M~
Nj(bao}mN`S;HmEoj{kEkFaC!b_`$;)8_KlK+#ePbr5`V^wUyCT{-kuI=V9#?dCeZ-#u~}bcczHbDp-Knn*{Y_q-INSgN~2<{JZ)nimLNG!a!c)CNfAJ=~&Ysx$A%d{+(A39RAz1!wk|
<P%1g=wFWWF|i&83L00aqfSGW$Hq04(6(7um1p0*lQ?Bm69^Zw@OW2mnEYXm_l$hui)}LB1CrIEyMY<LYk;(L3S(UrwwJKZYiZ3d857HGt+@Kj<g?=6w4lwBz>LQJq@^pr#n(H07T4KD
H?6jG;InM2TzUJxrDUy!o$%5w9fZWebR9n})}vX5h1zn;g-9=H8!~Jwt>8z|A?yX_Un`X0IDr;i>YP-gBtG^m8cGBM=1V4pgn;cQ=9e~$$m2j$uwctJ@F7*Oi}$;N?j9yK7!s{}yN&0{
T5oul=TDl675=80@<e8f=?Ai7PyzAs+31f(T473KR6IZ{?2&Es*pwvCgr~CWUc0jMLCIL~0V;&~)^*J%iQj_@H&sTqAkx`~V#mkT#0L>(u0uS>t;+<32-%?OBcX$Gmh8oY5PEh5;2&3u
S({)Z-!&L^2}yqP{(Tt5B6q(BDKJ(hvFwqKxldMr+ld!ZUn#WrmlxpcMmOmf(DIkwK06S|H`U3NE`}j)>qp>r<HOYA-y@I+?fgUye$WS{8Mg9IOC=Yg=uohYR-~s=%2e%YAb^w1MLwPh
o|#iqGO~1#=y0|R<qd0oMM)UUPDtm6q4W-wOFJz8t3ZISH5h_s6dE4CgqT)<AO1sM15(jGP0ro%p9!T@Vb@bItli93_G_&5or44wd7CzJw&$9j{sdi7v`+mhCa$$gZZAJKeuFrqg?Yr&
)g2=>KaX^7>C3YChdpoLRiq2*Jk_!lP5#Czw`vbNIsY30k!$KtxQ?7w{DKd`u7zBd$B!QsV``G1$#A8yE!(%O8Q_=tq_0Ygw>NF6#C?)Hu{7$As^re&oHo%SX&x?}%#$I&BggbI1wWj-
aH#{^la`t~oVA_nSebEzXzzy?9A8YrOY7=iZZ!5<rFr)OoHgCO*wwzX-ngKn_^I4Ym=_fOvWrxoC6cqkq$l);;SV3~7VE4czxHu&XF}mNZ0Er|chiioRTwk|HasjMjCdB=Gg2hVa9=v*
`K-K)C}5)Z?P1*y;JM|8dSTvE<NzWxL<q|&2D(^WObw+h(JQBdWo@_|7jOaOL6Rad_iotILf0ZY+gm>b)AOBg9{mXZKiOnldTL$d5jM_w?JMoL7(dmGI~%Db!A{t?Z$<F{g>{5cNc}3(
zrF=63Z6*Y)0Amo&S@-#NnJ?_HVm8@-cY^~#1<3Yyz@DfZj{7G_)6zORzA|~44_dAyaReuOlNu(HOA`Fd!Yzjy0c~mS;s=VfP{Q-xs348W@b8dy07CrS_7GLOQ+{D1&K*g;YjX4w#j1i
$0Bq;s@h9905N>Ku7xbV$NJFETo-mDk>$b;mEedQ<tg>y$Dz)I`bdNPr20Cp8L~+&E3$R|-k9%}g2-F}D-!3E`$4*Pwd5BYf`7BZgl2b+a^}?X1Jm^9-VMq(7STGG_*`tYYR~J7L@N!k
8eAQmtk=`KVz|&4GfL036d9m2p-^f`v!fp_5TkCvubK9Vf}a$P2Kz_LK&O5Yd2-|-JiZeCLcB&0njd#xmY5dcaTXA%o-@hY*UcePWfW+QLqE;MR!x>TpkP9+DAm}CVF|(~!Ggs`lh<TN
_=(`Qpb~0Q``UYQaW0TgQLsP!M&wzEjtS`H2K>42U~s6P%uo$r)ltR`I~1l_vzW^#rNz<dt~Wc-`(5blkKU1W`peJw61E>&D@Rlq_2jZ1VUWz08bNB^&8MesQgmD8Osd$v@u2|TL8;#=
+o}@PT+g5~QSxO2j2A4#bD`S2PFe3;Ox)<vZN*wzDf+xt?g)*Mv<}W(3FPim7N^H1Xx?uuP(t1LQ7r082-zm!a?>Uv9{`pbePk8%*hF-(%1^NAysK^p#=$?gaQs6D@Tj~UkzfgK{98N;
FfVoX><Ii^pImrEE4wL!2uvtdcKAy|75y5^;rb^6>PjE_(Ys8Dzb9HH5K>X{20w`vevrr`>{M-G<}KmEPKwFH*i{HEzKy$?wSW4|7KtslU&LdOZZ|1CxcLJ)6Y;rOXV|Pd@OKvq7$J@i
j8^!ao6iYRd@@uwq~mS7JX`>v?RAlvfowJ~OS|wy>35Oss@xyy79tL(@zd=GeUHbGW(ggHA(q9!70XQaqyr2j4!+VQ2psvgw4DgIj6%ffu3z~qrpG$x*XOw?ER47Rz9yQYs`Kgx+Nz>H
Kt8OGeL#~56RM-4_`9axR1fhpV<TeGWGebt@>?39fp1n^<{!P-B8L$%vJv90(`APz?i;eY*AG4@Yc7+}esLJN0$8rw9@6N%;x|t<ZWRmbaO5W#!|&ca78w%#W-$!RcYUh2tVf4beQvJP
3jUBP7~rJdEXPIc)fI3htet&g89FLF99LrA?%XRDC$mpjj?%KLDhkr3JajWcDE_!<7X%hsk}0bZB}aO(M$68JP;y%}CX~QMk)hAXm?2hj=k=Oswmx6C#*2Ej6R`MH|32rJ;>hgb=<~Tt
DRpV+rH&|NSA#bHTXE&lRMX&hPOmC8V#-v0ys9t`SuJe2`V<|9UHA-qC7iu1=tySj<&(qnJdqU!`&n0S^`5+TYse@mQBDnE#^n}nO1SLmMWpM?&#Yhen%0bdM-d?Yq6E&h!?NI0+GP76
yhhT&-OnK_!gh|R%P>L~f6%{iuoCGiv|9(qd9485j{+$qOi&!a$5;;Tr)>84FM*JMX*|iY@zmE<em%&a&v-)9+?;6EkDW?6go9wQv%%O0q(2PxRy<)gs!vG|q5c|CBPxBxgm5geW7H!+
18|fu&R$ilqJxWtQb%N=VOH`R5+)I={3TX*rO+EG=NTNmqHot8GrQc^4oN`qW45#F2TcU9!V{J|=&$__7Bh50joLE=b_3$^fEdQkR*;Z1sje#Nb9gpkCpnxuIlVANwffMZnTS{$1EY0z
(8~>o+eWVB+jvnFNJ6^Udkx#y@!USGo3NY8YX%hvM{1rnAsqp*|LM4(c|ZClIleQeHDy;$*f!I?83n^vw4hk~iY^$Ovjd(;hcUvgF6R0(qyY6V;po(z{!&VAYnaME5yBRfb{OcO8E89>
A&R(vUZvb=;vw$fui%mg*xlFP+$1h`eX?iibbN4<qKIb8{EW5{sUJVH$$)B(Q!--=7Ht7KpambTf*i0lB+%lH;s1|^)7jZjZ=Vw?ROEFGrAJE;T}OzbpwQDR47Emjmd=Q<NbnmY(r!*T
*Zv(XDft-2sk?XEOB;wz4)d6!mTjC=Q_PYhQ)%I_>XjReLTC7T2fVxq1_Q3o<7w<B`RF<K79+u7Hi;m{5!?}!BuxwCbg2=pED|*t$}_cl;zBJ$#ob;NB<KZ(?q)!BVn8T24J*ih7n$F_
D*m8L27uF;W_pu`muy1Rq4YPKgvR(1)oMW%BUBD7dn?M9GERGD$VPtS9@|R)w8q{m1_Z7YH^IPOd@TJdmk}BnMI**1+76=ApX}0bLlU&%fjrPx$A`*zj%a5L*<W#!g{1k}8r=b?fGPXa
%TiT58JtCQ74a2ByEe2X7b0~@w45;ybZx>J!5BqU^6s|X`Fp7%By6Trcs$`pG4%_AN3sDdrYH6(eGdB~@2+Z>a>Hk6iIU|-DT@D@mKoGq%S&&hJ+5Cwt`;EC9x>m`a|P>c+fZZz!>siJ
+{)^a%pFHp<U962IYVjYOMeh{j=y<IPc;A^y+Q6R6K^n0-J#u#x-1RN2qAxsw=l7}+--pMYerw$P^iK^>yR(xJzo_~Eg|aJUAY?K6uJTdhwZ-Y9|5{oGdV?)t7r3>;PKo8kpGa*BKYN6
4cF**y$YOT6|>h>vPkRBDf37{C_Q=5F2FzT>o?*=2dc@EO0cU%cVc`&<vaw{Ub*S6fvt%MK_oJ5V~-8x!aOf*Kv52|U4L2|=KSQW_SESH;L)@rh`q$+Got+l3N*k!J#w6+GE{Q_>Tu62
x*(F6ETk|=23*Sg*9UeB5+GbA-nQw&eI#(A#ue}tL-=ixSkAjbIpwO2JKErm6w$m2jenJvL!G|*pq;D{)kVwpyA5<MWviR@+u@+*Jn3mNbV}6Bu+m>x)V_=JbsKF+juSdUp3+XIo3|}=
Bk>jD_QZh|Z;Fv`Uw~wBmf^)YE=HYJ2#H`-_*$K<A9*L?gn_g9KNB4{%NYF+@}dTcBMnmsq1HvMy-LRqik+3%1#{?EBU0dqdCfU&yMk{Bj&v}P{JqGQD&ppDtM4(aDT!QNP98hAtvHIX
BwQDhcF-{#{v$>qZZFK?r>K18C}RU?XaXhWZuSj$5qOe-8)oeqtdVcsq@nK#$ouvje`P<P&Z%V<>TFNM8=ieAV6YIU6<Cp;cOv`lnv!Lmi|J@MOdqpO2=(<H<q>4ylZ1e2WRZ-zt-f3n
w}-NW`pb1gH0Q`bdTnOPk-ObM=97a0$4E2w2$|ED?3jdmkh{>W+a0o8suQ8+u&G8OtS_RQMFda1^QT9383&7+rd3cBcbmG|5iiZ?j#dMDCz3x-Qm|AL(kjLR>JM6y0lRdjHd~b%`O)XC
cH*eo*OV|ba4v6Z3WGR|57@DN>fr3F3I!z}Ny;9-*MICfgfUi@{v2nO%86+@a1x_z^!HrTStkDdT+}yH53<_xzAipJdcOuhse)_L=V_dqy@(@))RzjB_blE$*m(Tz!WUJu$3&qIDY;TA
V&G4f^>1-q?roknH!ldVbZ1oLTweuB&&sBWHPIs%&Gv+3V|7sG2R<U0TY9l8-8pMxs_Cwkk7R+Dyl#m33GBa2PpXRF{QKK|s&r%idCY~U4wpHQL_aU2V4j`ncBKhgO_i-0Ea&)guTw-v
hF8m&4QbP~{7x#kcjBm0p0I$Q(MEH{N39etp1uK;Y?mw<yi%J9;*HYpdkUm58154Lj!)6^sU)rI+)U2<7%c*IP<1K8D9Q#q1TvNBj8JKb%4-*57R*(8G@DyUq*(dj9fg$bETca3zY4A=
IUH?t(pj9J)yiMR3=`SifFLHxh%PtoX+N>!-|dd>iFQ6Xms3G|FM%utV%H~@YH)29&t1KdsaMQR*Rd1x5M6Fk&vI<%G0qS#38+jh<pL;Yd4tGBpKnu(M&U)u78{f<?yM=`vscEtvqFP5
%%?=G&6(8XFU(9y+9uOh-pfLaE-cl!te>^aosByg_4+ckoii3s+gqBzl>N?<TqRxBAo_xIxe4o$N_~r;BfTr^$IfI;pS^Rm`<zhGS2@fH?zM|Ecadq;>8YcAT<gMq*we)}CFb6d$Mu;f
XO|tWlPsv!tjP|$68{~NNGm$bo%YrMVnXRC=UsL&qA7ZdX}y)`ua6iSbnQ7(ah+OgVJet!M9fFDVIBJZ@K{y<jB9z+%Ws#(27Y&>FBh`~#8c1s1JAKQMQ?xq+XULtZiwRwnz?&)A}D7L
flhWUuk2~ymN&w~T69yxq2(K_ML!UBeufYagKto?Yb@kx=zG)t+6H1w*c#aZ<4uMd_>`iX{zx*dXk#JtTKdw*s|Kpk--Z8@*SNfLI-+a}!1GXT!pw-rW<9?AB}u=BLgQyMd3xIiDBYJM
w=_N1CGdVPilL;NDfY^Z`qd!sID#I5tefd|FCWByu^!U5a^}+<yCON{A7R43ER(T!q~UZ|ah5oPwfV7ISl!FaT?X{ZjjxV*QHCJTG}y4Hx3AMkPF0L1lm^32EDFw}DA(c!%c3pioG_M>
-ggYEh+<%4$_khGimT~G<Nx)p&R@u6k&Axk@m9l^#tK%9{e2>XL}v5Cb~kjB<OZ@pt`1YVLQd|dH!%_C>`2)tl^ZqUX$D`q(wuDropW^ZJ$wtgy@_GAwKJw0YSQ6ujPeH_#kM29T#6Kk
)cp<asEL7F0d~v6M;R{}t+04@i4&ocGDO;gq&j&4n4+*MtdVTVQmoFCs+AKF<WCvU2?hM!mI1l0MhsI)woE+!T=depc#-@L=%0Z<<ZM>{J{i)g5x^CRd0HFU_2cNxaQ+<#em~eWVx3V~
ZMsz%h)r{cJucn%&(x~JkMmE%BoV}oUSQwaUG8sNA|)MnL+_*ytPRDwu|*mp-EBD>@D^@Rgpx}I9U>BdlDONOqU~%FxHNm|{#Y1$0b`Q%$db~Te@N0;bkqbsah?;St{>+3=99rO26z$E
GYMyx;PL4=d$;=^PbDpegl+@+pXaN-(b0I{QNHjBg6>oMoD-zH6^2~cI~Dcv&sd=KLtO@JRXeg+v5^UbN^h;8RMF~ZkFXY3BLPUQ=ieIfI%oyGv&bx`l;XytXsj?==VWr@SF(HscRJxh
e_Me-l`nX$6z74$T#xW!e-{J!N{%?A>Qnb4NuN`zVnI=y2KTOmYp}XD{U^$V${6q6u7Ks5J7)*>upZ~mg(!8#9(H&y`UWam3`cF2GtRDF@~cuvV&6Nt0u)qYiq&D@x`j5q&dq+=l*M#e
_Q;map^Z_tPq`AONU0?Be~_2%u%S<g$h8Mu*Z_q|eRVVZGj;d*0BpRkEZT<48){uxOlA3fOwLDo(6-<9JQ{V6rf9)CjsGakz5VTzggqdr#b9fXOI$9&(YB;KllIOQA~{brxTKp#plVCm
HJ`c?DTV1fDZiP3Zw{9bn!r%>`q<3ZI}57-h)rLhknFsd1rH{UlfqvoV`azg?>z7plh2648%HXSRe3wDl<fAa%!Fp`h<)rPbHVM<rS)NG3>QEsl96_J?QTx-;HHBef2gW0)R3U2-tPJ$
U`=Qpm0`@oIXm?{&tQm+!uVe7wtTjvhnNY*&dYaSTbb-}e9UJ&1DI2y8TWPMsd5gjb2Tg;ObWpR1!fd{?3)Z4;<bb<l+;7$iof+kQke9ohndy25l4UM{t?EezXsyI0Y|DFiZ7~7!Yp4~
v5r+8(?u%3YBGGH-hF0fL^1yPusk*$i!tJ?<Xjn06>CrJ3CI*9$4nfOp10Ggq)jnn)hj|Fbks$A@;@l0>age(6MK^<7jEzk^Ungf&GHMrX>rM^Opc#lO}So0g-uk@*}~`6Vm-czUKhBF
03@Tyz$+=Rred7&Ch}ZCzHdT$->XZPDve?@Xq-kN6?lgw5MmruZ60p2II;f|s{E<dwV`iLa1!XsMy#M}kQ)V^@c@ob(}_KDgdyx?<iD&mSDGfp*TYoIJa<#k{cHx)n!wjWO2uk~Rzpl4
6Ridx!wbsD7o?Oq9odll)kf>sqw5V}AR~fX@M^&?iOTcFb^9F>Pmd}b&bw%i?K%c^02eCGjG~!#rm?x%SJQ!KXU3F<XD~3!epd8JbmsyFo#I&0%ny!T7W!9{Wd_y>kfL0NETzkVCUx3N
pL-r)p{j%3w4Vy3-Z20CF}$Kvtv%7QTYJ(-_qU3`LVT1fx(2MG+OO1UeXGW<<kPNH-Memj@LHe9ja88Vw1YcIj$UkvdnC-m@nngnY!+1}5T4wt{JzOuoUzM0I%LsNf;B!AbeQEpngSv2
A>t%Y9Ywy>Xx*u_5l^o>88LI+Ne_xTO;L!$6t<Fj$}P2}BPyfPHsC^%gt@w+DN98lS>1FGbEVx@PZ#k@t%qJ}wUUJWYGc(h5dXz9o0)I6DUKay8E|DRLNm|i4xbnaXp{yI`P4gWRm&&8
@CDkNLJ*CXNR$qOnktf@+@VA;Nayjq%WyyDVyM{nxqyh!C23B%L2|F|bQs`aB<-i*D5@fVf;}ut-id=BR6ppJx(RDMBQfMvsLn5hUUWc3pOhO`gx2D?j=TIq3nnvh+H`I1YbKf)W(SjA
fLhz$&z(;q`nx;L6yz>n?kn837v{$1QCL^p$Uwh|INo_r!mO##UoL=ywPQw@vhMd7rFRX)S8@xS5M%33>f%sM&>h!U^v4@P!C#mtp^7hGBcdy2lX<et6Lhl~qRm#A)+p?X6oQdFT)l=8
)clDoRyM9d3S7WKU9GU6+ilS!nThckd8W@*4IQFaMmpXm@^!Kb-aV5)V7YnZE;w}GQ`A)NnT-9N>S!5&Ek@$I8<%vLfY&?JGMM_K*_@Q%`hVeJ8JA^fh-$7tR4x@NrnhAtqS1ir{&LJS
(+x}D=D@a6p6}Lzi65{7@whmg7PY5hVW%}x`T#8+J*Njj!rt^gtSNl1^<_3~5ia<R)Sxd<gQ)F~aiG4Fv87%WbdVQW-g6QG#Sy6v-9?>6ip!kA<j?u2CG8fXLk9nl4?%H)qo|Ly^J8J7
rfO1pQ}ZVy-`p`OX>)F2HAAGyWj#2#wl=Dkr53u2J8<t7Q*9Wfbi|70r$ED}(r8}y$Sr#bS8QAn+7|Bc^Of8D^D6Y;K%{s(H{9ZO2!-;DFaP4SxO)UodTzfA{hjS6hW0zI+P#UuU@LwI
sTyT(PHsmpbZ3%fj#IToVqXtNcNU<yJ^tuvLJqm<Kt}7U^-%}$STO(;YuXbuTIc(JJ?<m_(q@1DM6p7D?9{XH0z{EeJh@)bH4ki!mW<{_g<|iCj&|A;7k07BU193fr9{nHm8NT)n!Fe(
GPPPrPNizacC3D5xU|$Ti#T{ETqV32Ss2HJlb&w|=WOEZ#%Tt*DgRa>xGPvQy2_se?Kv$a2GS@cdUGFo{Ab~*gy_`87H92r%ak^!tMSlH#Y}jDH2DzZ00JTkAgnK<el6}e&H)%Z(sKq+
BQp3aiX1sYF7P1d->-aWc|Dvc;#RvckHr75`@r@BscODhr2U#X@y;4mrWV%VG~z4|YU|FF$(G>}$8_T{E=yvF{DHKy%&3zQt3(2b+n>XHyfjTrOZmP{se`PzX;JO~h7TOXXq`t42tMx9
Pmd@q_*5;kT%6x8lW^l`7T++4Doq>XZdGiBj}U&Jyr=O3yHgQGqeB+%ey3i%Lv8&ouZjW=x9M;tse2`<HqHd}9t84j-_<&&zY~fMnLryI*e`(X6f(97B+^98ywY$eT77EFrh=a_aB?As
0`-B2+xI{OO=aRZ^S?8;Wse4F;dBi&9O*`id<Ab^5?Q>G`UpFDVFjgLIUNUF&5Z#oI;J0klwt*8VDDcW+7Kad=Pq>qgjdB)cZ!SJuwoBkj*^ZUn8vu>yJxJY98pT=L!L9^g+3Y@;ZW|`
<dY;*@c6gVxc=wRI$3Sl-yRW|ZvRGrP%TWjP-%)dzlR8rcCTj5p(*8I@lgI9goyxG^y>(sj7G{@x#-c1P|^e>Q^`WH=+d1NH3MMAXms*N=k1W{^Yu+PA9FU$i4n^AH9g6#9)@EV;LHId
FAnqbki<~^s>_w%L{l=twt-XLj{z|bTiot}`2iDp5_jxCG9rFy9Iz=v+gJnviD(khl2_M)0{gj2`4m#XoYd4|)_Ay0EMC`CLm5~0wL2?YIG+G#wd)4es<LliM33&c4!S@CH3{La3JHBH
UymVus4sel$$Y_sBtg*}#_}Pw&$<kzS6odg@@e8idc_uI5`+%o#oSPyY`G8+O5E&1alQ4mm!>i-&(jEk10Th<U>dDzr}HspqQMC-EW>xi+J_Pk=CiMUyne4E&+zqsWNq7WPn^DVwmEsA
Y}8Xmu{@Hr>@!A15C#6ZdBjPQJt0+Qm!uQXu*(WHtNZM-yjQ>iCF^4{>*>VC-;`F+o>2llc|74(<eJ=U?9;N%-EzZ}(31n$rnvdO)XO0Dc1a5*a2g>(NVNN3G4_cKtqKbGCR^IF_bK3{
oind&zk0&f8D)K!mVaMtj&OJOAV>~4+*{=xbn)~C=Oh0`=3Bgo-)2WqoZ%(=71W|@dmxZIf?J`<_OBkqBvVomM&&67@sX;5GAL*%_(8oPIN?SX5hZEMt%f{cNnqQtyxonazhgucpZxCf
m!U6YnCls1uy6*BY)uU>XBevHAHxl07ARQ-Q}f<}CSQF#*L#au>5W`2_J?a;O%AEqv|$w8K#XODu6+#UJ5Ll&ZB9K?o2TQVj_f6pu`uqq@AiUsQ^B*Y&JvYnQ4(~Y#(=kCnMJJ%bSyi-
8PoAr*()7!a8hy6Ea7>MySzx}{?RkcFm$V<)t9+A3L7>K_}G}CnpPAO4<lGbG4^%UlJBKGHnA(eeCP@gazP#}50MM0^PIfTp4fJP>#crFjxdbf6WC4DykmDWnB)CFx)2v!-BrYlgUhLK
i<yrz;}Iqdv|MV=;K`N<!*Pj_7x%5yN<?OX|MC_gUzo&=Dq30f%aJw+aqGp*10NU;5;nJom)-4yWMOP^_qfw>#iL0(qH`h5Csu7v7$qUv5DbBDRA>QpbqOynK1xxKL%~LMcW<qV?7PDO
6oS34lV4;2D6vIM&FIOnSBi`*lNZq&Xx|yE%}o>vg?-;FJpS=>(A&y^L{)5&#+qb~XFCoP;rglLQlP(ci=Xo!4szM}Nz+e7(qncn+CX6#Wz@RzX^i!?PH!$Ac5dsmPgZOzbQ|#o=X(nI
UW{G*NG*dx%;$@akagJa*QJhq58~%kM6Y$_!JNRyHzzd|napusek}Z-lZF$ZHJHTuT-|i}KoXt_t3NJzJ*GuW=o^NnhOoFjk1+T#{qn<|8pEdMQpS4V<3Za|Sr#ixP2Emb^da3)ZFeUV
F~`W)zCTUU!+OM@f;ExeS|EM!S^EqXI7n_Lx)Z~YFLPR7ZH6yIz}TjnA`ez*fE=D(E~)7LNrmUNb{{C2T2kue1tV{t;7OhhTE{-mR`D|UI{Wg}?}4$bz-2}<A1T(36UX;C%4Sx3w#mK&
`0<K$cx64XxL%Enl<0^K;XKGTHN=&yV$FJ6pg}-wgm>JRWbeojhaK*>En6qrd3a%Xl5?AcF;U^@|Ht)x0F*wQQr!4cXya))_`v~F?yc`1>%yZKsFJN0(*~9C3eBkE^=GfsR)7kzptoG0
T+Bi!Ot$U;>Y7z=bRNw3-herSQn(k2=B}Do6gmIe-jQu=H3KgGs=3R6#B1>1^)46xLKEVW2(4O#@Zrmg-BNw58QOP@$5=>i$yMf}@9HR`G%r){`wnngRyi{4%LQp<OPg?KLg|%@ZhX+M
*=uNSWjtoPCM*KIkkZ->Z4O1Mx6`w57_+oF48E8L?kWMtz#hFge70RBvwd+Y7MD|7u$2oQ8`uo8w0gmUb6y8nD2GU3tjVEra;|v$C}lf;kL3mgh)_!$V&cA^E`P6vn<~ZXt7DV{drTt&
O9xOfk0{S7g;}H(F}JA(WNQuHflws@-h<0AECDNO+gNezoGnP~5txg<Mxj7)U4%0`f3(?N=Belvio{2FXs}G#X9{1M!U?nA_KRV#n-I-+s=8AgMb9xf{hvNtWn=^FQ2lhN7xBqk=gI$E
lBJVqtOQ9Q;5mM+LidN}2(S4ZRvOUW4@s|9v%T(CjHk1iHA5&au2~;|5FDhS+OV{y7h0GetV{WMX=mU2_8AmVZ@7f3RP%?Ow#zmc)M@2m2F%U;7Z%2TN2sr6q53wMoa9+{!klw)(!A!S
RDo$8p6N_sAJ5OlEm;?K-^$gBhzhVy3Nqe}&dm1wcq}^@X`kH4<cV)fCw8b3Epf|({v=P~&|-69&V9udxOUMg{trs}eL^&?6rKVX?Y6<>(x7=biA#lM67@nb>S~yrt?ianYFa>ipn&sm
hJ!J|@-zPOzaJF+be1XlWW@+Qa*AO0KV}az^PK>kt4b=$o=F~C$Ht(cQXrWWKqNWwq%dd#g5ZM<7lbPXM#nyVob<`e=N$m8i{n_dS(%NwCWJAXwZCUgg(;Q9i{zG;JIGxC!$P!om(*Hv
sl}fLb`i#!I|O)qWK@w!J(ongBFi%1mA4hz!U5{sFUt5MP3+akd#4G26~>O$9bl~=G*`4}jj-{)A!y$-E2-r-+qJ1Z98Ks$UiB)oqp9sX*2C+y6NZNpLUhVWmhPceFT2$Sh8R|{tm46w
$5jv}a83JGZMxGkpf;|sO-!#s74q={hwomrXGI4-n&);}%jNdx1vaUTozb3WHcI=pYCx9a;el9UK*s;?m4fS3Uyl3#^M<*G;7tg)LUgJ;`FFwS2D?am9xI^(B;e_qBp!=pz2(^k9`eI?
oAe;z+c+^gtg)J>AqlZQ@_v6t;vF(K1qLQC*09dbYv`%&X{<78>$DF>&0qWwX7?qqf9?LV5~Z~-p)1DE+f@b?_hIaN4i^c2ds}gou7@@X&<SZUyeY^&LoTn>ei@!i@>-epc;jxe{KpW^
pMkVhHOdq4$TbQQ;mYV)8-BT{&k2E}Yla#NXBNrThayh6z5I?HJ(g~Z#S7nCV!0-e(=2GH-CMZ-5$y(XpoihLlivdHeCEly*O~u|^t+u)_NLPqzsVdVN1lPM;izcre`ZWMKezs+71Cdj
DoCgMU)S74`9{stQoELjyH(D3dmHQ0U*tmCA08f%Q$K27u2pfpdM?^8k*-bs5TPqs!MUM@lqZs@PxAKJBta8Bfn`nEb_x&ic=4rg4z+CZ-7QLTe8fcQ+P~p$p6<Q4Z9W_4KTPTFOtjdr
u`LI+YOFN}J=u3z5XvQ<4t8uPW^$jLtI-Kj;#x&Hq*{>1QuB&azlb|`gC^iqoxT6zQnC5{7)f(_SB7wvqN&21rl&&l4+V6M$aVA=CqV1veTWyGX3X_|7|PotIDr^ia*@b^os;?7iSFzK
ZCxkz=)i6(-UtPB9p0Kn`a_HK9)lnuD&D@1*aX#w@b&)mU8*Amz3tNbvM>VFP?Onjf&n~seDw4MG#UA%hw-Ik0B{W?j8_wTC(~-RkS;C13^)NkAG*@emACi4w%f>D)$iVWw%cK_*0MN|
PATdu5{F@+vy@^Ao8uE^-^-!PaxQ3T#~*--kzbNyEEs+QK!$!7QtxiyIY7)lF%nUXG?cnk9*OU(X21GJS^pTKbQoY8?^+WORpKN*6j~~*fD{Fu#0TOF{b{F91{6$b_p=^VKTNI&wA_cg
M08Y)K%E3xZW-P%oMLFr9QHv*<KVmh!zT1ewXj||Q3tna^=gm)J!^ij<p^9l9bM1A&jRHGCQD56d+(qFU9ufg4BwRBo!xxng0)mThts0d3{p$56NHQw0(aN7zmUame1y*P$BhgbW0svt
I8^emYdXU~EhAs6X&-d3U4*WRS+`=4qy1I?h;4Ns;FwZ5#Vs!LGULuL1n&!66$Rn63V4n`+A|C1qZ#jM05uh~FtxQX*na*?r!lXH9<Q}5w<HfTw`zcguzGf+b@lDZ!)sk54-v?}q-sDw
^1X>W?gn(2Nh-;AvL_3HrOE0*dqc@`4ga{}Wtq3sv(GgKzkN((L7Sxs6PvBz2~eu=G=Q@k?g?^S_H?g1%jh=;<#16q@j2RZ)V^;!!@QiNr0KV#VNXp}STr2Y&|T9g?lfVWwchkCg}~fc
=@$15UI9FcYcgjYjQkdBi>*3j%S&eTw0-&S)GCe^d7r<;IlUW`fHZ=S8Cth+RMkhQM6IKCNX;;d{4B+5k%n3PH&Be9<{WglD-{Fn+Ms*;r@~6<!@btyMG893rSOOoD$-%cEYKT<g)4uL
92|7dmKn73S~9xh`iMYHQ&EF5$@VIg%6i4VkBgc8-v>X%+~Ni~+7IMW3!i9X0Z<TaH*EDyoIR+U?ehtOGDi}(pv)T)U>Z+$ZLYcXEao|I&~ThWP$}Zx>wyqOvhL8a;nE@>IYyK3cVVF<
t^-y6oE)ClEw*6|HM)>>yztniuf53m6V`*Y>WX9KovJ^}$h9oTL2pqogufKWg*gw<-utbDf%P-4!wBmFGZG*!0=?|`qcbo~5ap>~a9{Sp`Z0vj_#Cn_<AO0Slhg5fE%~#e0wtwLM|~38
)aCvTU7a@#>~!n(97ggiB{$(?>C?um+0lU+*9}W3hW}vc*<~PX4)E`^F_#!LRAGa*Gz<h+?-=aWSw{>|-?ML5(b><^-B~kNmqASy12X}tw!um=W(22!UOf><uGO&t=mWv`BoXO}8!Yvd
%$i;!wVWn`a1zz?%ph*fQR7P%9&9OY4NG7w@LoJ{;z>7qkl@z{oBiJ@I!wIGbPCiWWWQT#%xd(pCc06WYF-T{=t1BdQ))P`j{m}FP9^`}k;6;rYK8hzJxG6_N-{ou6Keutn+Csr1zjnu
^F{kso^joY+ZmS0yXPMgx&Hig(MQLzW*6L==l`Dz?gttXe&5j_*Y5M~G1@coVzU8n*j%42kpmb+gWk&i5Xduvv+D&~BP3pKwz<VG4wCW42swEi=d(TxXaOd0+me#dJu++>w0%ZHz3<ry
Txp%KcTb@=nel#0oM{%mV4`Vl8iKMx8y>LKMiiNh_EtIx#Yi2Z+o8OchYw!trOTsH+0RD7E!L(mxB+lMEviaI*XhFhQ2_dh>XqQf;K`I0w0R$V7`G$AcA`wa_zF*cJSc*XGX9|kBzDX*
4GS8MnW00MHT*3>hYwV?BIqP<Q_W01UWn3Te>&5ebx(>Vs)5T4mAK1k0-@Bf+YmSQ{6WtrxH)9h6|$@fd(wbS2h1`s4GI(vZXm7!70F(SGhn{ulAUcyWa<On5HphsTXt(^##)h9C))qe
ln)=bB=fk+JnMo6UI4EW0OoV#kK5rxQS0GqObYw{!^%_y_25B?dfOmxHoSI!SesFD@4irVk!c?Kjyhij(@e4!y&&^UYW)42v21dl3e3tUEp+sD1tZqUJMsDa>sZ|t>xG2-AuFiG@G`x=
Qsll~(fPAF0oNU3*tYOE2*DeW{NB($>BEYdj<taW;Z5|gZXEVR{nO~OIc1^KT3<=c(Rdo=fxwR3&uU?>tmN=pEG93w+6aoOzo?~iiXE3Q`av?Dm*Q3H<6s!*oh52ECNb&GrS|PS*`q@(
&JH9T)99Bv_$=K6b{bd`qLfj~rHL?-#`e|%ots0!uwcS+USfrPA~Bg@#+>6?XGaW7bM_{Y&ANB{aQLpF>gzoi7ZJu>?<c}M9KsW-1Hw@LH4oCwI`8*V4`z_Wx8Lq1QCaQx651+T>`b+p
wS<+-IW2A{d`FLdlbFL|`VSz`Gj%+Gd2qv(pbd=P0`&q+YgKeiGdoeCVC37)YGWR1R=#83WY~>EEG2-O6SQ4ABga<sWiQ2=;&gVJOIhjqzdcKfM`z+M^MIEnB6x+sJ`xea+oVvG+TE_;
+>{Hd)c5<<Y1Wp7i$cA+E_%HjL*TM+>y2;Qme9@4O}xiKvtv}QL8}@~&+t2}$d^mN%GD8-&nmE*;ft$BEm8|dK_<|it5G!DDuQxPFfar#EuOz?X4~sKFz2~OI3ks6CH^GV(JpPc3^FqV
@YM?_Hb$GvR>GHkHussgwwg}AiSMey*7|$QuOlC+x2~5%bT8I{;Dpv6J%`ztD<J)NL|oOBm;5Ep$xc-LYvRDEF!h{<vwP9iW1IVo;S<D3%s#L>fI59%h|1JGtCqeMs{sD2j#N~Q^e+BR
QLzwhe6Lpzh}><@+LU$jVwvlpJ~9BISl6>I%)E*G71|=QDy1a^ySk^#`w=oNI0U)FALHL5X<Un7TvAe*r)!rdktsAghj3bqM8t9{c}f){>!=5&|Ez2v!Y}i9D+RYwXo_%Ii+gvN&E2T7
`$(c#;@u@|dPA3VBtDUUI=-ZWw!N~xdf@?_4Omt^7;#@YK_A8w)wPuSf%1G1*xBxSUZ^L!gdY4QwLC1xuE~_-$P|OhsOMu^58&*Jz_Hp6GP{LbgW@<*lW6j}hSdS~GYm!!guge5h%JZr
4>Wx8)%aHfVROM!d%EFu)&~3}if!Cmps@()%AZ7H>(}xvuQE>-irET_P$7Zv#rsMI`H#|vgu_#3pKPpO^&(HPO=YK=OWfc~3E@1$Hkg#@(tVYqHEP8lZ(3$EI?Sf?F*h<hZgQGDop<uR
+Fy|T3S2SxxN{NYG6Cs-CSbR=_oT`DUzB~7WuAr#g!bVtpsmu&AHj(?KT4tc9UKcn%+didIPfeq#4!M6n8aX!^N{@VQ#5}@CcE^F))$*Ljqf#<k=Mgx%;YHYUmzBR_!V2T;7GPw%y<*2
{IO1o5tk8gMX#<>EC;>fi>6iU8Cmt_$pipZTQEdI>WMVcmRJq?hNlHSM8O%lH0KqYK_6CqGAsO{9uz_<HYl4#SdaO+{^K3ohSyXk_;AVVEnMB<+nUUvTwEDTCF?I4s#59b=f|Wm#Jd`E
<G*{oTVLTQh8cTJJ)g8I4b*ZR>Z4>e*5C^idZB=!vVsKdw7~YKi>0Lxvafn9$r6*$+@^OFAl2YrbFMh(SE`OCrspz2H31((l7J~widE4;Pl9ynSDOysusJ>}5#IJ$U0#E|l}rV_;)|Ld
svJx$r}z{MmB&WP&Ydyg7!linj-SX-11?4`YA7Q%cqbtXsc;S<SM(F64I{{_phF4}=zu;f)*Liq<4HN}^R7|yT!N(%8EodM&3tlPT(G)aX(gV6anwD&){75k3@Pwkod^m|7yl7;9ZPhW
*X1(EkfRVDR^6E$-vdqQD+dz#3`=x%u*%G;a;jbrt-Ij5T`BIpXnq_OQ)G7diedq6Z)@Qz3zl#pE~%BLaGC;n4w)41DXcgIX}~tXh{ApTWRE&UcQBBXCURztfhGp(Upw##pmkbaECpiI
GlcXG!d300cws&->*E&6FtnV<xoDbPa+0ASzcQgFE`ZFqxp`xvwPZx+WwMJ-mu^Ogoj78-+w>L04ck4wxh|>W(k*aTM-d%RYRw+=R8xwpjeprx>Ki+rBtqU;9}NGR^;#1Af*tFC2+sGY
@w&f@7aUcWAVQh^o{)~#amW-wHS%c7ZIJed_4D9NuB1AGxgJKzNjE~>9F03j_Trr*XzpF*Mh17m1LdT=EWlBHWE7Lx`A366@Gotuk*!BXIeAW1_y!xUU2tC)eX=NP)_@+rC^x}Ql<YX2
!yU2EI)WAw66^z??@@v7I;<!MD*UYE<s%m#Le%VenIKd;23VyR8Qfq!gtRL=4a8lzP~WcT&pr~t(!|}D@j5hRGi>|D2ybLUH!&|jN@WPrZKFp7jopoi<62(o5j;*avGyppgLx<Is$=SS
1hG~cKW+&qx5(p5BqtoNz<GtkMuH`$wi7Jpy|v3_5mtc5G4N*IsOHSM^`<?7uxYJaD=7)<>L|EZ1aiXu<s+aCr(A=tn-{(9e_2~014|%}c+eqM;<nGTfKWT3;I>|!jY$30iW~^zgLyci
E^>Wv18oNZ(Yeb)M^R2vIgi&-=rCkK$0VS_IoIKBF%9*XlXH{G|7grh2z+xtRD}MuGV4eoY{!_9zz(!xh2>gj04`J>dz4zyh<YyZ3%T2WigIm(L&-%#CKpHx%OUw3RSVd$8_;=k!WW%&
sq!BBd5p=^6V4#VS_=m3Uq2^MlMbDMsJ{L0uGfplZ8%D_k}SRFQBLwBj7{E%(h5&)`iErtdnDagK&euKP1%8#I^*@8mwtOA_};(e@|oCBg26E~Nfsj<(>(g0oU4yR-R@qU&Y5p{(@zhy
R9SHY!%t!=V)ky7uzOYQxQ?kLvU*sqCkBYRw^JsC$NCc_C%b8_p3=e&h3-9&`FBBAKhFla&gx(~N~T5#<NcCC3Eur*BVWTMd%*sEV_<pW9L2dC6<g8dTOG=%Iq>1w=xx3iCR|dPuu*1B
(e8!8NuTW;QKb!vZ^`Ss$LzcIbLFeV^}CnN;h)k|IqA^~Hww+)e&Rg@vSelZ>o7{~-<8b}R>1bOOO#aG_d+71a1Myi&4WavnWnh*M`(VINhXL6`JFuvLZo7Qe7nqKVem=e0oZZG#a{>w
g@e&#c<>-kD~~pvhd&=WIyD<a9jK78z?H8eXIQ-6T!c5QqxkAo;OxxXR<!2u<f{tgon-KPV3ORP(xT0?>=3NdEJ()~??ydr`ml30VTSq&Er7CJls-DxzoSi7Uo?Ug3~dIf2bM($=u?WC
4*JmQW+{Pf{c06qo<5MR;3*gjQ#(zvGSa9Eeea*Mdx+ZdF~0cEt$(Iy^cF%1Sp%h>>E6+<*|zLZ?(9hCX%`9c2`y;hb6A*GKG#Nsr-W7oYu^P(UxWG(KuP9>5QKlQ(%KV97cmt#9w|V3
Ea^pfO-Ts&_Hzo`JCjO2`qtx_l20x&N9#w#;SBBtXEov&bPz>J6bNuBsNBh>bJLSCk1o;u4mWz1NUIktq5L+kM%^vPw<Q5jv0Dr?>!qg>YL!6}ny)Qny#s5+JbF5p!{W>to>IG&(s={;
B@!lq<Km`TS!;8*9Hr_zkGE8h4~3R-!tm{80p+N_WCO6NPAmyr>uEG65$IZ+wc)UFCkDB4^fSq$y>zTJw;bk`Ri~yfQsaw9q)tpgX7k2)I^p9gpH@BBB>o8y61h{DUJis^R^4$&rfJi0
)Z}xG9n!wOyNl>4S?_F%=M-t<gLOH?UH2Pf)am$jc%+-e$ZDqG!Cqel*<No}ZmO4`qlNNg6!C;7z-Xx}R(unYG@1~2i8@63CX90Ion!qSl7god;y;0&7}58v?9Yc23(AX|g+?$$JV<&1
w&s`qRw7{w;oh@Sp+-<Mnbd5M{Q?6h!X&U6t!-QPEG}v!<U#}2^|t8^mQ++<A<0~lpD!)(7;B!ScMxgzw@4@)*vNJ;mmXCk`?!jFRR)PRX;QnP5;hTccLdY5lY#X!=$&bQ!safeG4JoH
*Ggy+AagNm(X9`E_f;Oa$Gj714#GPt>^dK}T)H5ug!l>@5UK5&AMaLWE3Fks{U*65<p`z8<%7%oy|z|Dda>>Il*b79)3b&c`W6QDEwxK^n|zHuVzeb7B-UvF2;PEnpWiw><nbu{1IWIO
2yxLjukbaSa};_ZEt)CAT1rvv0U&ZV1`mFbOvJn$R8B5f#g0n@v_TbqRousG>9T!S6x!J(<bEKoWW;#=j|axqYhUk50!Jm*fy0dNe5~}v^fA^A5TkOYd=u(_8u)}6^$Ir0BkyXYFdADv
S|)TH71h|mTs!mo0auT$DsBPkb&Mo+0zB|?;&IkPp3M&fM^?71hZEnJRszj(*Iy2g{V7i_nm}K&bP;On2Q21E_Hkp^&LBq(A1|1Y(ERO{K7q0ucnHH}A9_gOLz=2XYDu3f(#WH~_P~Pf
apA~7?&-a+)Z5muq$Sd-=MLj*;-1rz7P-K<$Wh)E3NWH9dAp<+rbZEfx!IpQ5&hsHx3qzZDovWk)x<X(161M5TS#%F1uy+_otunF*LBee&fZ;?2aHNeiQni>EzH^2byC}KDf1n&ZSJcH
g8EJ}3KwnAeDTVZ$o{Y4U=1jL%w>NEH**=Fe`FB^ebm+<@V%2K>(1;4hNVzpA>PcNzXPzuE`GA9lkN!4K@8{>?hY#JklOddEv-ffG-LHOff;tAnkj@>S@MlR4E?rou$bBX0BaR3bQIDy
GKfqx?QJ@MIC?~d%aNDKOj5puZ$Nz-a?yg5>h0VfUp314$Rbc$Uv+z55voA!YQ0&`h_5(79yR&0?5k2|<2SEt7J7=h!V*Am{wdI{JfMG9cDRcV-~)S~em12XzZGy}Z3>hW=KxIb8eVm~
CZy<h6~jTrLWs-~vS`62`v9yTU)wi<8D;izxC_(nLRTOTjJr{TkYej+_1|Zp`<p`ppG3su@gy!@U)FGx(iW#NHZ0kLH0lXnWO9}D#)YScyLd!hwI#FC`V|&+N_CAf+F{m%DGnhLAGzfp
Cy^GUf&jqWJEI+#?^#Z9G70nZ&_%5Y%}%FLVYn4n?=kr{>xCZ}IJoS3HY<f3uGIRt%b%?Vzp4kx*pv*GtBIFf<MnQ*Z(#yct+3iy$#xA_&6HttK-3k?kF3|T6peT3SAwIhS}PwU!;`aN
9Zga{f`f*x3&5oqU+xl)TiZ8(ZiR7rG>Q|8z1(q{i%&)QP1{!jr1OZ2FpnK_gMkV_wa2e=LIr+BTj(<%=dQ2hBV)38oRy+PS892QN0Zipz&(hWoV&r~(~dJu-P>?>W_*qL7`da(4C(22
_;l)*&12HQ{&xw3u%S<i%bNJ-zD^4+ER3n6yg40Wu0+#MAKYf*B*RNDfbUY@)5t@xgJy|DLG8IW%_&_Y9ud;^w}6sMRsvd1KrPFLq7T5mOOHG7Z(V*28IN5D3!|2`_QXg0N>F~jTY;9<
7yo;9uzF7&4Wq2((x_M3_N0!9I2xQ!MvII)0985GQ<0Nrwq(76G;nALt?loQ_H;!k6783Sf$*+Z1rDfXVQ0X!5gl641M5qe*s(12Yb)`SfSnH&tXhs4UhfXm)(dsB3q}}ru&?DKjoBIm
4$Sa5fga+2;@xV7nyW#9{MsV`Xe>u8pV6=7Gfm}^Q6C0^f#Y_DU^C~+i?+e5QOe@hOl7ciGOLr&;TJipW*cqaqi-#1h=C~t4{T+xS(j|;_W^2L9I7cmQNQYMrl>74O^|#bEPQaZ>`(+-
V*HeMQ~2uNuu$Sk=FpRxeRTEfhxKE}1tdnQ!Pg6vaUtl?y;afHC}q)Zei&#*Auf{e;PBkWP0*ac4{!imMiInoB!tH$Jx*};FPV?Ph2D$pcB0y(et`^0tm#ai3+xTIT!$WdLt|TZ@r+E3
SlfFWZjD>YD_FeC%uqG>a-6Ym&;k&UfPcu;9KvZ;^iWuc?)doz;B{X4EsW^9`-(>OWWa`E5NFp#asgvpyfg;$^`GnhzSS5k5VLxxA}P!4ZD;uY+${(d=4LcN0qrH8)G18@1M<{5^k{P`
f6L=0l2S|!7DrG>7)<^KNnZ8gGIsC<XGE9?lAb-yvo$bDWbk9neHyjgqBky<-lmF?OJ%Vx7Kq<v9VDHWaSy*Ji~iK94ZKk+`djdb;27J%v3&q0%hNyP=^Rz@u^G^iZ4yQzn~sq0k517G
eBl8hfPa%>%2Ca>hc;BFyV12Z&^f2&>5%46XOg5m_H6k|r8E_#y<br#&KW3E9+Q{~Y-&z$4heU<G{7t!Llh<%_71AQB4y!k;5(5!SXcAO-R0mj^m{H4tA%vxv9lEA1Tmto@At%ux%-Yk
uFlTWL}f^e!~@bYQWo5y5LAb-Tp1372B${`11eqV<=L7X3U5nhBNHozifT-~%17(Zr|f!pnr-F)3{oe)HElRra^E>a^zu`T;Lok+Jq75kBMwa4Nw4tuWawdDh7Lm8VGPax5+yLBOl_GN
dcr!~h!ew;6f!83eBl2e70F1&LgvuC@n#>?)VqD)5dRHMGEluUfj%U6OoKh&_W=f%`Hf{a_LAj6y?yA1vfoAG%7x33Ct7$)H`dyg(bL)we>RL6wfl#Xnq+unxzN_n=6cBnu~=(9+#v+Z
q3aRJMGDe8Nt*~2h&=jaJNA!KWe4!st!!BDlj`L!9Dbt`42Rp?8X+wcUH`%(@~)?xjDSW8b9ScKY4>e}*{piS@~8+T8>Qgv$PQ%&gBd$h`_7NiK$!}S%6Auum~iC(W==#2cE2a*TzR@d
HtfXp*0YJ`7=8820cBnfHc7VbR9E7Gs0cbwIWGiym2bxSyqaYl;j=+0P8S4u#FvOCRbQ~G7qbW~biaOkax@_AC=w%F4=6dHdm{4i0psX|d5RV`>XyU)GGf{9`23yn%2Q(DjMO{N2i^rW
-m#978HuZ?S-YwT=2#s947OWVTrW>roWi}>hA6HTfaPRp^uh|$S}ZlHfJ1A18qq5B$Is87DxzxHNgaaUf`%=Uglb2lE1EsgnP?VOCkhz;9_RdKEB>6;>Kv`01(!0AQ2uwv*xBZN#P(fK
{@YGV*hc+7>g|#hFYyJr-OUJ&!zd@Kf$O^ksVMznjlk-g7Z~2UOufQM5uEw3CQ$N{`z%}q7`UuML+D=Hp&wI2CZ<AKD&QSG=GRLs-uPgy%EGC8#~Ng3P%Kh=7v^sX**l{w%t=WF?9ch?
!U2Sf3jO$Fo$O(?jS(L$shYgL6YsHW19%0EZuSMaDy<$p-LER_9%p+_UyF&`xih~hmiI1B<H9N7Z)T{R>CGs8&8&j$RMIkWrxu3{&6{mX5Q5$k(p%9;fWPFxuNcxvwc1~rqb(a45B+*~
%sj~_A$hni3{$hzF3ykK8>;}4p|B5zvpdLc;C#cU(~{S+lOpd2MBFwwy@}<JJ@wRCC+9vLcIX9|&!W^+4$7*q1X1K#BUaARbW1L#mN`w<c6=tcp#RMUR?XE*8_I`Sn6}I+D<<-23~7!o
ev(SuyAtRU>U&B&CXv+9*OeRV9{wef-ortj_pxyhzurKZl1}QucjZvvGcVM06fjrSZ*#~&NL%ceL9>yP=hj&TTdEOoqM^H4g3vM8s9v$PhS86`1-2<DtK4{eWA8_FG^UTNyz(d!86xR<
Eo?FpZ;@BL*dpR?&0<s8W`=}U4fV)CZf{CU0z@;av#2Tu<F9p5!bQc}+~p;td-tpr?R)*7aNLW!rQE8uskSO&F`;vku=JhRo5e6*PBo0b+c&E}INNwuT;y<0xD+5cQ-(PBf3etq!kzol
{>~`9Gxpb9YNTdr-Zbg*FvADWb1Gk@95azT%sgUf7%xyLGQc1!0=lHIQ4jpT<;|G}zpO99*E)$jWv?$~7)RVlL(?&ffM<Z$Y#VRJr?m=-hJh!|PEOi$VTr(QxA;zp_x_syAVV<&4t#jx
Bwg42-G((Vu5Q{0_n2MQhaYBd0ofTRV+YOcU|(7+qXU@FK%Us2TD(j^lIpVf&=tqNS<z7T7~ASNJ2|yeh<msxte3^%FCx&H9HME~ZirHzTEHF~X02_V*8@y4`@?H_OUQ)_9(m%e9w4O<
%9$k~q}~`>c9kxtonV2+XDe!(U*+NA#`qzyMfv15H9(5NMGm3?@FZ17mVRz(=c`FLna{Ji$GwK{a{t~}GlP7|?Q&cub?O@85y=_A7BrRP{K9IT<l@bw9H1Ynek?sz2_PLIemTXz>(?Np
SS{dybUfj$yDMF+9<o>1@zx9Hpn0{qB--3$EZ_4QZ`M7LhU6r+Qn;`MgoY_$hZ#G;%O&Rl1kE5tAW%mYQRQCciEqW#!ATJnQg!7NZjw2AhU@nE(fml2@mP+XTF~S+ZVbeU%vor#*?YZR
OC9O(U@`g?0sN7f#6)G7SX<aB*56;`YZ2Y{IG{wNJ+N0?JC3)@TSnkM4W>mIt^*)qj8vg<F+(tTToL<jXGTv*a!)w>HcSWIXsMtmW=?6mmOhBkyMs^4p#Yei@KOL(yn`Ff{&n0OVBSCQ
$n`>WJzitu@T*9sWT1uk>Xs1$6DP?KLEEK{&oI4k?NK?V`^n=+urjvP%f^ZS>1Se%u;7YwtD%=O&x^eF;&#f$gc9`fhgmb7*j`?z#bQ0+9ND%*#$3%Z&N57wF-JVb^)%+G1c6NyBvu?y
%wjytfS7FIXU1pr?WuW>eIC|xHy$horQfnVQp-}&+{K`9@)3L7hbh2SUaE!(;DFY%J$Zn1%qJRM^jB}sxD#!sDk&hs;q=Eu`}%y>iXN5;rxKm_rM>e+ze$^}tSmUUvL5lga<n3P9cRP>
L#~*Ko$@6y{^v4LNDj72T^%2QeZ|()Rbsnqa9<R*{1^KWl9!$aE8WH=T4K&%Hp3jrn-oefG(Y0q-HDp)d}x<8vf1z?wZ>wO;YbCId^a_%c}wwMAd(#;_?Q%(F?G2UUxk1*)s6brUpZiB
Lm<a}HVdvz$89?pT=tuqlLN^oa&!y&b4bt?6ELnEi|AYis8e<HxJv=`PB%%oHkKPmeSC;KG_Rs`k-XE-M;amsul*K5aK0>*==N2uTu9A?|AcG1*pKb<tX{Kvj(u9LqBz@UbrO|AIf>9Q
KS65QyKJOsP}b6Z<$Xk4FaCT;B%2-2M|Tm%G;@2`f)<EX)qccq&t9c_^jPTTSU-cNyw<s%Hb|A>`JAql;Mg}RF>Rai>?dgu<X(x+SusRu`s63dYDo?^Ev-9eH!QL?w(f4_D1s=#>&%|g
vRVn_3M~2AZTYYPLP*@(*am+cf)vYL*qj4(W3V5u<bKv(hz_D*^$_ig;JY%%3no2#q<Nb*JPppSTP?dZ?3p^<T2#fb5H)zi3`I>MjVFX?N$j;<&7QIxOw@cDZ?-*K%4X9fkEY<;a-y^t
&@ErLM-ILb@@Cai;;A!;(FstNW2U8Md97T`IfDrN)r9aWd+ZPswr=4dxHqzI|4l%gfg0egvNAPfFf>NS9T6^hvr>^Cu07%0U49WxUhAdjB381#^`{r4UXw7c-I85|QOoI<k&#R7%(o8J
_FJ^Q3=>$FI9RIE8afMh9SH5IR7^JZLPb+=ytjbPvbHktYo*C)pzM8b@EY3=wh~tk#~kYO#S;bk`+EFG1{1DrxHD|Xvd|^bf-3SIzFXyWNpMOQNt)<&7*&R(Me0hU!qG2jg*G!YRjIGZ
+iWf*++_^9Hu~fP<>bi2t^@|j1(ET&l<4Eu+gd2$Fa=6K^V`oB=EQ$W1z+<Xn8?>5m%kc%vCF74PFhR9;?2gdHB;7!a+C_{d?c}EVk>Q)$6|?c-oLr_>)QYB<<iOS){zys0J8ogcODAi
y57Gqq(*%SwQP_ohRwPxeIIJWi{@-iuXZjyRdDR%NDUgPg0r}TjR-)O_%T*XoeX-S%}9XSIgn}{qS5ZI5(?`T;gEiQjvjc}bmkxv0oH*=?IL*gK{O_mYz@UhY#hp+2=V_z(<s(n9bh0q
k5Q3!An#o|p!11lf0>(A$xmlq(FmcbNwc%sGvnHs-B$_zN?VTW{}yfI3K@M9$@?U&q-S_N74Xu2ZY*Q{+@oxq*Eah$Q%G^FpHJ?ww^bAz|4OsTDlGwfPI<$qnA{=6H*I{m`n%~Yl~fnV
=}Oa#_;chuDg914U(58*TXpet3-`fdNzR0{agT5|%oyZLpcqVvzA<G>eLqec3#Y?X|Mf`(R1H+{>az?=WL?l&<U^F|IX7fjQlTHMUO7bqoR+M#<hn4y+&0VTpUV+9;_abcwkxd{`(^lh
l29f3*2_;<xf+mjf1G_z?${;4HEZSb3=JtJLEi$ZvYTEvG{d7c9@WKN24%YCzd84%qwgM65jS>eHQp};L)Rvh-R5P8VGn12WIQQvzV%dDSm@I*PZJSQ5DF;Cx!68|a<@>qGpIoAjkLGj
by2H-X4}ZqP;7f{x$ij{HIU;F^Rxv_ir&k13iww#PQcl5`ytpE8d?O%Bi%B4`wUUcX#$2kuuto#$`8_7!579lK%I(XnL!G<2^iz<TGv9&%FsFgKM2mG$R#65J1w1hbnBceCX4<GsKrD!
?soH@>8&0F@1DdP3rugxQkiCRwkD#?v`<;F6kkeDIk1VgR&$lUBXv`@|LzCeD7cWVS=853Jv)lvIr{<=qMU#{wJ6|<C({2i581EJOj2&zre{jCDmWh%7uS$RS5Eudi76&R<af|t2w)U}
fB?slO=?DKBz60!<smd@gEiDg1~Qo$`JKxD+3)sp3_{pXR;g^sCjA1$HQ>}5J0Nkz)Kvg<b3B<Z&tb$loU`5Y&m!9@HS?`=Cy-MRbx8e)S+AE-FKf96i#rMnDO`s)p%317jh!bRyl77*
u5a(Jy_gGmO~mUCBljq<6sEaJ)EJ!FU+<mMP9Ioi`yD(5B;7<v-Kd>yJ36?g7O~{M5QC#<lq5DkxqI5w9{AZ|Ks9O@XJZ;M)b{Ej$XnDpdn9gyC+e0o_%c*TS?=vd%PU!0Pu`km`w9Ok
(KkkkrhMt?Q8YmTN3Es#(Q@jSQ&^B>hr$&c@?N*u<pCE@R9qz?LxM2-zK2e0Kl<uJQGj+)Z=%%66F!UA7c8fX{}HV6Sj<s{>C^1p4BW~S6?#&pdCT2(T^Rn;&KOAg&y4<JNa8VU?_mDt
Ao$`;j~NqQ3C!~fAJtf+{e+>^0UO^g`(|RoUwtm#&&q{)19PvLUEr#t*#w9s<7xXhKT8`{%D0wBknxh2Bc1zya!3bx+_$T?1A0wW>KI*C&DV~G=#JT7PF(&hvBk@KEcf?|XCtw)5>VH=
XTL}%u~Am~H`5<+XfS<zp4o=yB-s;>Ca3R2z4TLfnU!C#Ifn49Y+4qli0pw#2h80r@8_g$jm(g36jJP|L3Mr|bh`FaE?TTyjh_?<S~?|IYdlMac$IV$`heOcpy!ghb53!Gy=Uq@aGWT9
r6w2JRe3byBHfNV(qj3GXSCySCz~v~DVHLdGW~c&FM%-;bW|tBYo>%i`c=!E3=D#9)OrgZ$9n?6Hd$d*mNje`stkkbH>w(-{PhJdK_zSh5jffsSjju4RYp{gE^)G!AX4a0xJS92x^t*Q
Nz_q&`pVEx`upS1sekp%JfukfD#HHK@kIk2?q{N0TLjxrovUq^0A*s5Qh=2jw%j3G6qT_q7eu=pg^+#w7RgPQJxagLe~GrvHH6-LZ0xr-R0bQpn!R%pdE(hj<AT~Y%%?yIGbn~AJ{|AC
FB~TrLt31u;nBN;VH=}v*(r!u0D8tKE2OLrL4-JHW|2HxT{t<TW*%vS0^X@Y8*zMAu6@~A3A#{uc71w(a<)2{GyB6UDrpkmR~N$ji6oYFP~LX-U_<(}VgPG}U}U~s0Uy>q1u(}yBK3a7
Z?;*^p!DL7vPh!5T8_!u+PS2XyQYUG){&fUofS;3un**lit!RaR=9!k1YI{{WMlI2Gm}F}6Q@d-fI!T%RhvHD^#LMiA(nH5X@J)MGCmzCq+k`dtn*2?fd1*-hGqdhlj(HWWZzj77w!5h
cLtgHsw-h2s9FkSBN@(W)xiUG6q<k{UQ*c*bF5{JnpyW0WlRg-`P$D$7zc1jAukY6&^@;@)5Ja6$fQ^y$p|@wA=9Sz?@8WO?{ExbK>llFl&~iIhZ2ZLcG>iuPZle{mxvcb2%c$$J6UHH
S|PPaYk)d%C&sS?rs(;D0x(&kU8;AkNuhC(W5V@8CuNohm|p=Im81d_=kGw%+@SWoN@EvUcOkWh)CvVVz7g}KjWsiA5C{wcK;C-(dknI*XN_fHiNN84)7+(*ew#yO9Gp6a_fdq7*IznU
0ifz@{B-Vmn-(;D_I3h~?a^QHLyH9wgGc??>qsEszEHy*6sLCj!b@z_HPmToURlh#$~}r9Ze!UJvEd#DB0iPD$AISz*d&!b?Q`kDTDh=}{xoZ^0E<D&15&WNChjVL`5V*frI*W5ZtBt!
(r&PAqhFX{A0wl%CEhokM-yEL<*I+yRmapaY~rN6yQk2*a0$ED0iTOklo;nk>aYm9ctM<UX$)taXjxIJRe`Wl0ii#6^&G{fM<ymbhg+~?{DE3#D~qr{onAqVp_dwz8OE^QVzQBD>fRc?
W`!)%Q_xjDk&%I!pfv6aQiOrz{j_=7^2?Xy#@EHAGPDjWSaF32Jah!O2R!GQ{^L`o(X>&ECNL-AN34%sau%p+^#y$;<3-~-0Ow%Uz;wAo@6_z9nge|{*pgt{u-QQYGmf<5QoM7#MvLHx
OE)h=v?|}%ipgQs-krMzWMqMb38g7^j2eQyemt2ImjfA(yv;y24INt-&g)B^owkGTu$Mar-cDJBQq?PRp*Nr#El90=6{Q1MFdVr3wa-^aq&Q@cC6|wSPFHRC&~b!7w^l8Ax<T2g-oJvN
8iosV0};zAX~R2@knUdjUB5S@6Iieiyimz8vL}VT=k24P^*;A$>f@5B*6sC=xei@4bbqK=u1$tT<~+1QzL%9gAHqi5pa<F9>Wz)edslLw*z0s(rqx~ZdC9!2a{YgtZdwLpvbzpiU@haf
J6MdwzD1ZC>ez{ok)fF1f2)x^0@=N3QXsrfc?A08VOX7_p=8Qje&QAFV`?T*_5%Q4L_9qDQ(F{k(ExMLXpv_?Za70y{*p=hqbxoFKgsLlvddF_MA_G(<-Uz@k5jQ`J2^`X8${mZkCR8>
ISYd%>FTkY1#*M?BI4O5CpK0q7RQqQ$Vi(Y=l^*D0gezQiSGOR83Cls5fwGAUbzbAjgx1`-tApWbAz9jW&D^N(X7$UT_xVO--BipqhQpwUdmJ^TZV_-TcQ>{g#0uQwy|9)-qyvlG(!EF
;wI7s5aqmGe?7|?N?JewowtP%P9{a#p7}Tf+l-_$&AOxA{l4&@_dGXI3vte_nXPJOl{nEGYd={3LKLDk7nLlV@h}Dvi=xz@sKE>VVtj|AY=omfX+Fi_df>uvDKRej#2h7UyJKe9N`R&P
1~@5kSxU2ePMJIjFlEmIuZ=4lD3La12d;rw>y7l8Vaq~KWn*byHZ?dvt*Meh;M1_TbK%G&iD)6vO$yOzFifUE_yQKBR;$4}&+z-Qdlh=v3*Md&nKXrBDJ;W3U#6q1gEpYgQX-d3lxMI+
KpMSJTee85D-m^lj(wQMBVO`qoVHF=454M7^)Q6^C2c7%^wgCE@&@%1Gt>&hME&sHd=1!$r7gjnmrvnlq(Q4p--}C?N`5L-s}Sy``yde~X@6_QR}nA%64slJQf#ncTnMkH*b})FkP<CQ
k|8{Ljp9?G{O^}<8SMx`d<-X8x)1rSs2Ia|icMWUV>8czCBC!lZ<XgDCL*upx7(t}GKrEh^lKgNFZxg?ZGr&y5Wgn~tcTf&P1fk2ZVQ_TKd#2*HW1WWF1JfuAHQ((Kn_qu?VrYaIRx!y
WVq*qsux-q$Qt$svBTik(5J)g1K)ppjZIj5!8`u=P5sHKCoYnv7HD6{iMiPp@P_*jZkng#vfx7->fBb;PG*Rh+FqJ+nIf`{nH1FD6pAv>Lj#$T!zJKb^WY(Kz=413L90;CVXqw#WLj8Q
P23Kar{VN>($VM--INNw6E}gFNJFM!lEZ>?DSn#Q7X9K<zAmwPaIwJ(q>@Dp{5wk;RONG-GVb$BX)m}EGXA~12ftQ$Il$i9?_6g2#CM9YhTud9fuP)&a!yu!@%B~7-Nt{kKnzIOwmFNe
8SJi|G4^PsAkNvW$SrtJTVW?3dCnv&9QjfS?6Bh~tNTJu&WF9jld%PWkOmGH#2N0$B|muA0+9WA6#(xpw~}JU9F{rz8|%eLP2}Wq5N97YL(y4NoVE%^Z;;+z1*59TnOy_=Y~nR9dQ$fu
Ss|YQVh%F0MHpY>{6f%6r7Pd#-d$8{kB5babLY<ELar_@9Yxw~C7+GP7zLoomgm&DUJHo8{#Tq2E6M~cGhG}At`t>P{#-ib_LwT$ZoZQjsfX@n)1GXlZZ?z>bKOUo{bOV04TKW!8MhB!
o9pL-gA~m%)#;$%VzGDJzKhrO5hZ{YV_>P_BlgWYZs^kORlFW*xIZKK>L})pkYU49Gg)uka<f%I0sHX>wK-bjfecvW%DBrKz~>-i?R>GPV+&YB*n@4AM+iZ#EJAG;+YwAeeq9hdzr369
6o~Z-WpK;0`1ig?c`7nlZL6UTZ4k%F>+E1gk+&?i4@)CflyXjp&3a8Hf4VMKx5#cFP$vYeQ(t_K{@ET>q-4hI+sX>p{c$e%X&}}oVSypHw<Q<>c4lP4bbr6eRsbB=;7RM~>lsO-pcl5<
O%e6&@cQ=%(>kI6fMLBuetcnD?<~A;0F%gr`uEc?{-cAi2`D+c!el(?b68gnf6{STa;!cNupnHd29S!<QO=Uz*qtE!8m@nLYStUr;+V-=2klBNkqvZH|3{K%nzBiWs)qcyq%p4u&S&Hi
*;5|Z&!+O~`+W74joVdCs|(h*<Va)jX-Q0Jjfjo2KN=r6tQ;1Z4@PR;pD`RSb=Sy*>_fQNgp3IVIjd~^n|7eI$r@ASw}awn6|S5C?*956Ic_s3iE?=1Ns)z&@bqW=I77U`!8AuVDiWSy
M7e;y4)1>LwAR$xVb`Ir1KI%KoQHNST>m>yo0|A5)9ntp^HuET1yYw(qNr|j7EYHsDPEvPQ9Xr%zyGG@683$<51)C2x=dx>Up&i9G3j=D>;>WSPWh;GQ%YcqsiMKNagD|{$>L-!XK^KU
mJ6}aJDP;vz&^sS*xOo8VpH%|5N2h_wdq`VF2`Z4CJ-T}qK{~KHb+w9X{?_{$|fpa@jmGfk9P3`*!;yU2jGNWk@jR8M!Yr$`0{JI5*6APz|0_z^^(3j^MZ9uZ!%Ly+^f3d?#-z={5RX>
n`k)0FC?+vQ$PYl5y7YK#Nolj>}&&yBrN#?dQrAS4b!10A3VTY&=>~*c7_~$xnq+VWd^voQ#*`022S&k>`i@yTd!DqPbzQ%5}XpMiYMftV~-K~zNHbYV&S+yzII-Nwk!URaU}VU0uBK5
ne@F36~>IM>XqbHN=;+Sv8-v#K7%XxmA@{?<3wJg@!Hn2WsE>Hm~@EVcl-R{T6MxK+C*}rS(qD2jJovs&rl&ZT7V=k4MxnxQ#0&m{+18qr4dYi<WxW&z&U<2wuTsz{LDTq?aH<}{eKa1
QqR@@+ilW-0e?0u6*%namq*d&{g1aLx+Cdi&D&)f4Ur0`?_bx&l}lP1wiXn9a)!2qScG7yfx*c^{_121yR1Kd_bYImswViA-RGdI#}Ok^g9bJzSe5-38xU6LjbRx2-G$l!pHkxR^1X5x
gq_+4vP?Iu<kS*+cMan=d_v701Y8?#7bbc0dJHU;>J#I&`1TNKVp?f^!x2(EI??yEKMD!~QvChtWne(3{vY2vlXe1&7ES%-Mfc0%vC8zdqvuI7vG2jFrR>xkZOpttxy1E^NQQ(ifN9jG
|DwbW7$7ZCf|DE0!wKR%Mjg6{Yz^~r#cp5JPM9k4Y_@T<uhp<$8_#qRUXNqRIfQ=wiOaFwL_;P&GLypc7#q(1ma~+>>yXmmITcdOPrE`XWV1YUgGC(XV=k3h!FuE2A7*DWnV8n~IyWul
{fl-b7toEJOG=ZZFuha6hN_Pf&hco;>!@3IE;U2aQ%(1bUOohfzqMbWkL*b_FllpRQAI5GaOZ6}F31@$Ij=7pOnWMy%v3Oir|ybhaqEk9U!-5dJL8v{b!l@dz_O$xx{v!ND47=mfi^#t
Jt9Ip)E%?xnGVmxU;E(g#jT)q6WM<j1@H!}@`UR(GUC9st#Mt=Kw>4p;T1RSg>>>T;+=xtl#Ud@_V!z}>W=qH2E#~eVon1_uN@B>x7V6LpFc{^JQYSk8_G2u+T0u|0(MLcA3hZnRVk8<
Ta*PY;T&_4w}~f|Z9a!9hEtIM3`5|P`EC`R<geTRc41p(+B0^PW=)PBD<^WO^HezfAPif1vZ@xU+-&?cj1QkL`eQ5tPKK`rq1TQ^IM}Q2=92V>N)M<5I0ZVRB@1VL5XjWn^4arPtJ71t
|7lnBgZG-}ib_*yQd8p0%;Sp8zC3%*VP}5*6{pltD?O|+w9u7hOKAra8>^IA*{dJ%&05PO2o`$-T6f7DKIp4{sH3j8gAD2jyVZ#fEvax|Fz&MP6+&NeSaxgfjPzPdApi|q;XT1f0_LU*
0oBDN+k^StM8<_7enXo|&i-lyl>=NK<lTc73M5&5VnRpuf7{p<&n{A$6i>Z(7w<loBSfND?Ns1fP;4pMEpQMDU?@6}$(`*t?~Y!g^RKw~G&Zk<zV<%$W5eRO_S}MNF<*hKie57mye@Z2
)I&TLsu!RhB8_)+Bg#UM@myw7|0AuDNhk(7>QT3F^I)(J#IUvM8!?7T_ey@QEN4dotUk<4+@}GN#Cxlg17|r9vu<w;SgxO6DRz(Y_wx0{!eewOK=gp8nf&w5UxVj$Zz6`3tw8rb2@8`q
))x`+;`n{s^jDQ#&;-!+?Us@~q!0=@)kVm(Gvn(RiqL3T@G-U>ik~aQ2C@imv5{}HqZ!-wlyFO%gh=S23o7;Bk#f|x+=&Edz_<qdgNx%%m4*CG!%DE)$OPel!66QxP8_OR&)n0xW`P$L
dlP$kRijpT(}hD<MtUZ<VKFK570}+rGTWv`dVD}Hr_=@)3F{a%pNLpH8Vn!)HI2;vboOX+T8(HNQn&C^sU`8C3auW1)Pf6iMaJk;q^Vc)Bw_B-sH7L5=b<u0=pjBgOEdi<A8E&I&u5H6
3Bt7Ehy8^V0A1=fj>~<}<g)+m|2{v;12mXJ@Q&$QvNs(TJMLPEAg-28XI6TR73sP>>B;&FaqCurq#m2RtRF6J&6?CuwK_t^zNOgbR2Kpk&!<YsDzCbOAJl8ItS|7-{6M1m-eou1eqO(h
n;qT~F)@F(+s3O^xF2n?8AR$VK7&i}D?*;KoVL&C<QHs}tE<Y2uqyi~o7HiQd1=@PsZy)cpu8SB9j9AMv;+d{OpJNAoFz=^XSKI!E|b)~s#=T_;7+%}OvpAuQZQ9Tv=gTb$t($5-CJ!!
Pc7o0-<Z3B0jquAaV5y{q(I!`&=?X&qQLs9Q3da4z1@70{1<SAolRnT4__`|C6JuIp!#Vz?m7~0uYldP%N7a1#4FIX-vx@N(F-cx({>q-ZI|6Y@zJ%=CLdABGbJ9JMF=RfMXc``$s`>t
K`)eo5G5K8ZgH_p^w~|F;0biJF8)Oq^SyUo&pcoTjhUrIV*HKyaCE?g7rXTfYu*685bb0g4Es*5EYrM^T~#NV`;CH~40g9^{SyvmSS;Q0tZEw-7>vV|4#d^=V>#!l>ZxP4pU5}T-#Yp8
!af@x)7Z5#$6sIzeseMLYn_-H0KrU5_OQkx`U=bF<#Lqo;+3Oy)TlwMG!t!XUBAGXn!!{rVuj>q;^)1z$mY%QMf2aX!_&J|%M{nVDj0IGDtD0A-0y|W*G`e*2Y$QmspkBU3J?l`-c@Ro
a@qk@6R@4oxj2VVAl;wMO!a2s7U6IaQf4F5BD@FE2}^3rBOf0XV)Kx5-Ubl}04Ckv_g`f^=R4EEQ*<iqt`xfM`$=KoF^|A~<ke-PpW!ejv1~5o`lF=J85bC7-;h-_u07YTAJU_yduVUy
>}JwPV4ENCZ2Ii{j*o?7$6sh7*W6;n^`XI-?S6}hE&Jp%Cys^4!<)vaDV>41oiuNYqRempBVreZ>2|F_A)SilrWZ~4m%xqZ6O}Av9IMzDFWY%Jt)MG!S%Ma5py~c2l+V{~xC}?se6^Ly
h>m2OS}Zl%vp{C!9qr5;oUa+eAVLJ1%hAg%T4tE658sw*qk*ZM!50wne@;^J<Hatwo70t;^H>0}F%$u5=W-h!Vr*XyIGJD)PujgQaX&01YQC{{>2F4sM*ALz(^q!S&5zH`fgtF_QwC<z
8%TaXoS<<JE3$D!PyON}{-(6fw-@Wh_D4gn$7IEFZiW-B0t6Bs6>sUOIi^+&GTc}a?j+t5wZ%C;K35s8cFIW{BW-B{h2$G3ye5MulzM}ZzUrduK_o{#Q+|(79`K`|wOVe&$?@$VDjjuu
ojKLH@$oqjmfK|UCFN2p0S69h+{eS|JEq6<aV=e)K`^xXAPD0F86R=;vB|}`h0B97T<^)JD%lC&eF{5MnpnD}ga?$8uJ9{H9)*)E-V<?9e#SVcP$0iw9$wt5UHt12KAi-rd>ej+e!G62
=-H?4QL<NfTd)@<@r<Y(f#GI@JP$bW?@cRhwX4SrHoB-_+j18zz3i!3HFTX|Tlt1HWmBu)Df}I??$gT07EadA=-N<F1S^Eger@6)P-f4UflCS2J;Yn!-JA2v<vyCSkY36#zp|11K32J5
#grqn3qL=>Fw-8|<$GWmaCeVsAEJwD{q`u|G;;Z7!{7yr_IDTk+=z~qLtF?|;ZaARiNzHsOQCTJyfJyDK_M>_bLC?;n@7QRlA<rhWL8EjWEv{Hk0Ou(b@90-nu1Se1j@#Gy)?4D4SI;9
3M*Ft$pSKK<9CS%WQ6V1iV4A~%5G%}h4;SV%J-;fUBHWbrcNegOJ%|D4oXn^YlVw(fRl&F-TIe=n04USQC?7ZDbeJ6o>I4VN%hH}Xe%&T$U~hHN{~L15>0%p4_zKD$-qnqh2gL%EU2!F
)hQm<)TO)!N%zPTNnv(5%H@n{)4d8vrf%r~lNUe=I2;^gFON)hA~mF=&M9<}o4TRt)K7uwVp#YG`6^sXJWamZ<t^-749L)mqTm=)Yrg7`snv^Lj6`mugRp?5(y3Itwj~Ohg65K~>Yp+~
ax25!y%J$1W3XBDZiC(5q(c0L?#@~v^b6;4mUh+i#)Z7h;Np@qdHYeq>yN9a<X)LKQRknEHH|u}1?OIH7?qI=`RF=OY-a2weohXKUElsoe+p(Z)kZFHpjM=?^If^C@7zqQ)c;AUL3y1M
^1BO>^u^3M2|3saGrYUVYyq<$_Uxvu5m+}+kdiFb-18-~%k0ol)A!|e1IR@nyEKzPe|SI-0?`H5yQw(VD{&XFZ}L}-LPk~I>y^d^Cp=uQ1Z(UZ7cw*q<aHQVw*mAH0qKls>h8S%oe2Uh
T~x<b8}n8w&Ormw4nBalwG|nUw4o$SCEMm6Z^il)LVDuTX<L6>_Op7=E?L~B6@)q2!6RhG_b_v_htFoxo##|LI$K$R33GLegu(8dc5jS=33jtn{#XX^t5*sEsor(67a?}({P>@Ev1I&H
BtfVYVSY(4;DcQ*U}eo33>|oNml2m5rmV$p+{D`vV$W`Poj&P45JS9thaZgVlhIPVpV}p^-zo+z42W9&l_S{=AOPRmwbws<)U3?jLN({6-lNyEM<NSy3>M@aq-^+~yv=vBFLh$oDcB*1
#k&{nKcs>QYu?vcWtIzWaEQIY@MBq9%yX_yqFJ0l9DmsjGCp#{P%Eruy+Ow?B6;X0C`0U>cBJJX-FQzq6q&qnlAcDjA<a_ED=$KdbZ?jRHx_G@>@W!Oed|s7-f65(UlEL<L2F{2J={F=
J^SY`?g|;U0?HgvS6v0-i`1XgXk*pUat9V=!W8awXv>fH2MLul1tBbb36yEl#`n7CLF+duANJ^&8;54Lr4g`=I9xc7Squ@a-q45E>0EPJI0K370uV(2>T;?r@D4!dL>4vIL9b)dl+tcn
=yn?w=|NCyo<pEQZwQONH_nKst?$R=HJGUm!W{{gsR4uY=1i^v(kX+}PxY(M?f&V&+6?T=LB58&uH{u`hQEKb7~p3>D3LIK{OUs%{UHqV*&kAoU!7ve!dn<m+r1?+RFS&O3o8u?S1~;0
OB{@op~X#rN0G1Iyp|<$8O_TW4D0mlc2_s<Pa=dr0q`{Rt@fg1m=)_$_3&M`svE+HD5KC+ma#TE>*V1A8T&mz3&zZ4VoYeAX<Z~b&q4OQmxtE<dI!WQm>0|E?)2mwB$>#QNNNvN_JB~k
i!@1KYX9XMAtukwO*vi?wgyn5BgGWkdq~V}2HOnB)`=-?22a}?sfNX$BF*60FPGQd%ZBNOFK{W4!symoYwm1<C>-uWl>5K>1KPWK0nn8Y=BC=|KjtBCbN$|96DDH)DKgGIrT%7|A(L4J
O@-n{*A*p{PaXqc8x;LEYkUd}WS2o#2Po}#(mr}`Jy`tg^ozCyOLnc@S$oVqVYSiz%c=(1>YN(K_aUr|Eq%_=aO~&IscB6W#KKWwUY&n$KRYG}^}D=t?5V{BTG=1OxSg?>^6r|Qn6VIt
Bt7D+2Jo-W*=&)86PnlIJW<9AIr6hpo-Dlfv}3xfg89mG8->-=cW&D`OwxOiw1uzY^UON|-FpPukT|hm{!U0X%b9bmF|!>82iLKP;S==<PnFlX)%sQlUz(@Mhf0xX8BhEKNcqL;3kS^`
>Alg!$C$t!f2oc+PtAj_5Ob$55L&k6;p=`dzP6a3_o5d$kk#$v>0rI3&H@=*BOLzMy<*HU-J9$=3I_?0N?%URh9@E2-*g`r1hu-~As^hYviWiijV&PFXPrz6LQwkzKFxcbFhXuvL7caj
%aRCGM$`{YWF-Osy;Q4oS9<~;*$!dHThPwGqtJLA9+LnO(^ps4gR>$ekR0_ZY``9ttMZeO<IQSvxhAsvXf)K7xJUHGmmWxE&Dt0UBL&Dg42?<sQI9hF9F(UBm;TsYF{(_wgq1*3IMw6u
QiPXvj@tsy0@s~rurWUSFlHMPf~f<ZqqeVFx?<&TTIk|~>Bu<N2fI)X@Iwmn`Xs@Vz%^{EO99V|Fq7QlOfU?@lW544NVihXTQDK&U^oWvOgDqqN-YC(E$7gw50&3AqD<=FG{w%XA(kpz
5nJFh+q~g-GZwx$&=@A-R=o*`4?-JI0%T(@!JS*AFlE9{#nPfOG`xh0N={~r9kBkE7j#}m&W*ZEsnJ$g&y$HQ0=`}eE5_{?RZC0iRGs)fy(={j9&6{A%a8`7Q6FyGpGQWNM3~t;^ZXC-
|IBj80}K`fqTLb$pzJ;N)8y=1_mxRo2L3%;|2{U3xek3BOBT;ueJX-6MUAYDpUJq4iXn6_aPo}mPC0C?kc(Wfucmpmw2;LXcN`xLv>?-&Q5>lW@E4>}PC|N--{2P!gB5W51sSB7_e=<>
_6HhpVvd-_B?R-D<rY#NyyXX!Cwyp62g7z7y&{PBY@K^)@PQ-igYsfpGa{7P^nx^HR@lO%r@fQOhCqb%K9^JOgs@Bo^Lz=u>+Qje>`UHdqm+oGc&!f$!~B?um;*$OCI`nNX%}t-5z@O@
iwX+-S<`TGNZe5|4(*rX(z{=ZiFk3UcKxs!NmXJxqy#QYqw%VVS_5IJ+S!gxg3B`{*}_HXu1kW7KLzG4Q2JQ~PNk>vW5gA%Rs*|zCk_2X{E-Nbt`{K|@b~-%dsrR5mxDGT#)J-NEJY+M
cw1Nc5XJ&Dj(>8H^EZLo>#nT=4DvMpH(E;pVr#~feNq<?lk}o^&{|S%5XT@;Miz#`a2Zg*N#eJmUtB{wwXGplRoQgm4G6bK5B$e15eIW!TVOS-*Op!<_qg1Y8xVQ8@P=k89>IZ?%2}dR
FFETK%4g3LFBh6wX*bxnM07$O?0&V}F-#UoG`6Q=bX6rGFd&1%bv6&t&fr&p76*6mJk4W72I>4Rw~wUUu0b$PO{whe#G+OqKJ`YiC|rMb#Lqq{OoNxTz#PZKk3R`t<~Hh=(itagte=Wo
^d-rrx9PSkV1J=Q6QDt#Fz4YK_Bw?VftAG;1O0oZqvcb%;b&d)s4N=9-AxE?PIM^v>RJO%S8A%yfiCLFG7Tkhy|)$0qceblB9q`GSV7uzQ~Q;5{phNu$zH9CaLUe%ROPIluhwcpgXb!7
Q2TJwy^@6n47lr_2`>8E;2B!1#$b-XCX`DKi%D4z{~CQD*}tgBeDiV2>Y7ZzN&|LMO#;$Fw57AH2We6|RZ*K=nt9VWn5qR-<PYLO2^!Zw_uPeMUte8c7IIID4OB4hNg_c)F9tmS{X9C6
jHv?)bd*@F&kx0+fAtCxIx)}S)R}Aqkpx|b?|M-A%g1P0eEptmR6PaBon?m<7%%~pj`~n1lO}eugYyNg`TD#pRB>`qf#W!r_v32?2p%#FJ_=H?vgYK47Qa2yJ*$0jp%Ah1YB8Hf2}0>A
;Le3a`TL>J3EEjG0h3C|R%FP7+Rnek)rQbRZ#eG>QI2ks#+m{B`LPmPA2U+8lFm0fO(bQ!yu(uRZXvUY$z7;sY|XkatC3%;pw>+F=dvpUcmbFc<6O*fe~H1z+cw#09d5_lbPe}2Cc9`y
6z*VsGHXB6h){%NZI!Pc^VXXSkr2)|BGgZ{zT<y`lc8_!hn!nW-%3u<2*cve(6PDEy4BBjMQz57IgR|#6(8QJ<V9|ygVs&Vm2mswqp9kSX2xW6Q~RV70ij>&k!O^7z59hu^~8SnQ!-ly
7|g3-F81&RK&Wkv#AC_%Ij1o;2K+g6-aLakAk2rA-iOFpRHj{yS6TP~{hR9B5eF-dai{d^XAa)<(p02mK32J@%%hbd5#%B;{Mmtu$j9`7LlZFsCos>FphfW8HP1!Ple;UqKARKEHv-0|
m~H>xBbC4liMrSnc@2K|zHuCfU8$gfuAc0Pd4%+A8s!u5(<*Yu&~v)Ce|uzCtc9~3f^qo&WIy~>lH71_-2Jtf`W{Gg4pJI}B13NlN%4?QdzvWO@YJ{{wKXWK!sjC(*cWGw>)rgqH2gfH
zhnJ$!s?PU6E$dS2cnhoFL<6Mi2rS?fg5D5j0{jW#RTvJg2(_(YDWB+L^o*KwXSp_T99XsIkhXxZ+S0Ym9c~>vNt3W$Pguz6t%Lan$U-?=!?2<MZ^xXiH^oHy-V263rKbSD_Xt12?Xme
>TJaW+cffq&n~i#-4wDAk4wKI92p(O!S`rtL<*@s^yM3f+d?M<@EaZn&DYANnC4gh_8ag*=PU$wiwUo%TZeOEQDEO-&uzA4p5&Nc#FY)f*8Wugds7Ku>3QAQp$w0Lr5a}{XqSGNN`>ol
sjZ<r&{f-Ars6muw|_0ezm#bYq@4!-7VM%lJim3P3kc;=VEX*h6j99(9ZKr^XOFKN&+9A6gLhI03^)>dXUyFBwAJ+4bi?Kns`3~q->E;^0dmbL*bdoH485qmMAUr$b~FRlkAU)Ce=Nh$
ARY+&_6ZFJvYSf}yMdF7oX}2UxwI>^0bfUJU}CE~%3aL^|No&>t-1W^GaoyMa=<NHAEstV0Y`CAbFh42#m`;K_9P8;n6(#RGCsRGO;4Oeo&I#XPm7U!ho4^d{Ta~ER2$X-ayUI0l&@aj
M#MvPkR%`Jk}uOOYz{Ch3qd5v0bGEM_AD}H)97oa@XR%%ZWwK8F;3^ntgAW9L|KW^L_;Ey%e6~+CdLZohh!galoXi0e_%sb#5x*AfEV64hq{Kr+*QYdJY+`C3<7Wpr=m)C=n>z>Tx^%&
`ON4e7*zr4=2W<gtnBqtc}9vhPpZ~0$Md0WHl(&7P`<~D5I_rP-xF2}LJ<<F=HMZEIFVnYwyRSYW(Nd5lygx-7$dISjPSRx6rU!5!6x;M@K^x0pmm^I8>JDOfmQ5_$H#rsXyrgc>!sSc
o2I&Sv*t1F2U>dxq0_6H|9X4Ey3)Xwmp~e~W{IS_A1XOfwUUt`F?hh(t>7qWOoeTgydvy=AXFMDzpzj{T>!9o@^P?Ftf(xzz^1p#!@VZv$IN(?!7VCx(}_Q~zI3CQPEA;XbBc%hXn1p9
RhONuYHPipw>=4%vp>dbQYVhf<ZOyu9@L1PSJ__nA>6kK%m`@da3AA*Sy|a0cNSGhwXUhTwu-P1CWNNCXR(tE7eDK&MxP5szea~RCfyOp*zPQ_g|6(z@7vMEt%0;;4BN$TT8A4HJPZK0
P=J*fRu(N>JTn%G=Tzw8n(c0A%g6T1;Kv7;l05_xD>Di{ei6k-8eo}<#xf2<VHlbq$e<zFwynty`>E|CjzQ-3iqPb@`b;j^m{X<L>GIO>yttc9Sr0=v`nK|r)2KCI?Gu*}Ugkp6@a%<I
%0=k4IIVc1BVrOO&VPoj59v#6%fGY}rdMr|=9~d{Ksr<%glR~XRLLlJl5>KNIMj$g7mV__g<LoO2CK_d#@Rwqo$w_FtP?F_2ksuCsyUN3#0k1#rb@RNp)ULR6Y4eIgir*M_OLA^4}SC&
WEeSWrR|9@@fh?cyq0%r!p~gvSQf&|pxBo}O<+6%2@E1`nu7*aY7rTZta8hGSSj+`2I5c4`Cs*FS&ZOxkl1{9-<HQK`nZZ7s(ok}ftYKJ<XDYd-pi(|sCfHqHwRbE^r3jcamvPbk!}22
qTaAPWMra-YrijTcX3!Z8ajX_1i$(sX0*5lw3^S2{)S|GoiWdtV=7v+WXvcG7{WIbribMAp=d&jn%*<_7YNaj@ge8J$7X1@csv^t9}edQFN5K)-iv}oMxP%Gj%m~0bbLVG5>jd`*9-A{
?LaCB`hH|RV&Tg3l(+Qf4n9-1r7uL!{6ysZHTclW%oJ?fD+f0TiJE~7m!n&-vwd`@8PX3A@X@L`VuwE$*{Cp8xTSi_3`dWWV~+Ak=LN+pp?VgsW~iPj1r{&HP-3bbwoIrp)LUnR=%i;>
85d><WQv1T2_^&Kd{26yHtgGzgM%>E$wsuz+y5z?CBbZeCr-QP)M&Olow1|9jRvz!)c4R*zC8sg67Xuo-uJijKAK$FwUk<?s9<?lZ^<WGZE$&+tVxP|_SV%gen&)=Xo`j=e0XWM8W>^>
Y{eAI)ZLQGM`CmOU75BJRMZv1DpGnfU;Ov^ZY?eAXW4JeZKZ|=7wC=Av1y_~?8ThaDztNrnrf5rXxK;|skCE4T?OHxN&pGuG_*P~D&6{00Q&^UVvO2D{l1WlxbHGM<t7a`T-RIh#Ndsi
x`ABLgX=I~Vgke|MzJ?F|8nQg^nQ7Kl+RWeSF7ZkkKq5W>DWO6&~vVlFws1)+$XkZP<@p4?b^OuVi4>xVGF+Vw|H3rn-6H{s^eYTVjtD}HZ2J3j@|^8LH`k%Q1UV3+)oC5{+el3^0Z;W
o#3%5Ctym7?>dLpBg&}r8|*G#DvVgUz=(;AbVZ$Z+?w)roE69Ou4b}2OSEcKH^?oZ<TeoZ(|2|!;Hpv%vU*HN+13Q+nPx);CeWsShz3C%;6YvmxaNzvY{7OLfB5&w?SNwdjOM#vUd-d{
VHB2){Z1U2KLEcn=eLx0B&e#iNw?em$RUN8rRqQr;kR2;thU1P*M`fTt!rcJil+}n_BV#9<R$|9NcN2df#oR3!xg@^vDU?cVf(wNwV@=pXhg`x!Ey&h%QwD0TiPCEAX8;iw64+jj?5a7
!ihH)of<pm)rN@7rtc5~*=(bdGr|P#oW2-qm6itl!kWo3oTp0#zsax`cG@^KuaXExLYlm7eUA0+k&BSv0xbx&`g>(d#ws2gHOa(vMsje58%DHzP8+(KWd;(34R1@G`sfip!4Q9#62;<~
p-@m_=fB2tX?_cMCJW3MKZiQZe6Cb-<_1%d%e-+R@h(-ao!~vUj^)~vNskK#jkX5?6n~n}KI5Ggal3p3nbj8AU=iM<vxZErrXL1c9#RJ=-Gs-DD|II@othSR1zn%S^fJOPt{N=zJpwte
C?T)B0UCsNsR6;GgWGy#40)W^*E7W-v`bwbLk`)K_BDuLFI{IGjE>lfA>-bvBtvx*|1ql`YUtAl(x`i^;q5sfxL?h#2_iyqu@So6JTGjf!hwu}V~G-a@%zPEeRLep75sUHu5nO0R&YZa
MyCwDcrOyzaj0*)(~G#*?<!N3U2Cv9+M*I3=QHw~e_@5s0Xg_cxtLT9nCYq!U)edB26+{A^j5{QpVIXMU6IhiO7<wb>|M%Vm|4s9F>;ji`9eMxD8@YSGL8Nv5iI7MEcQDb(mFu&)${oe
G=t-0&)%CKW6-hMwr;~gGF|0>0alj$PUKp5>&?<P6uSgEgHJ)8QH%Gkb4x{-J9ex;AaqNad?rv~c1ug1AyEk?2p+EbG6u=Hkj)sbo?bS0V-}L3++T=gaUMZ#YqzZ<U=9S5NSZ9WX3~P7
xfDo$z<AvvK;?EEmS+@wBTX!4j=4d5u^)3K(dpl-75XUlanaMewj}9A>n9aKTJYn6Z%5uS%GxE!+=3yopYYUoZ2(L5?~&UU{lX_AL?{UDH_%HbV5FdD{om-EL|0{#KLsXM4CP;#{QgMM
CW(P1I7C0~noloZ?h3T@5>0Y@9O9_X=`!^rQ+!KFyPckf*1~c3f=-TXo9DYvME(9d6!(t!>1+f6CTnwLPot;LjK-xU*&B!i>5P6=S}|v>FtGN8TpmpFO2Z<)f7E6risRn4r!xog4s`s>
)9-QRoJdDtLg;ltv}dh(28yNzT=PBP>6_ISuX+wLg5o5(bX{~-G**b7B3yT6Rd!;2sf3{ghRs)qwjMZ1F|_o|8LMVSLRmecJW630g?*@+eQ%b)olL95n~lly<w(-c&O;R8+oCYd)M<QM
0J!@i<&S{pn9w}7s7j(Tu&yD|=YrwO?%f73)s#W{?*4!v=q<%W;bok1E*^wkfr44;NMVD=Z(z}I*=;nEr9PcO^60&z;X{Lk5e|ZW_l|OlzYF;~xzY@Iph|m)#+)XNZcvuRAhMm0JdcmR
%ls^Dp_~wUQF3fB!C<4}yAKED8F5j0?(=O`*yD5DEc3++!dZXqh?l419i0#NIAdl%c90Kc&7x?h^|u*-<7-*jZQy+Myp<K{@7c2SrP5HM2fhnHm-1W*C4vhT=|y=0cljp`Ln_Me!aN5P
qoPN0z>xb{RI*8j?KQ+`34hX1HCs^@i`}g^%hsj-EqrM${9=;8x~jo;@gM5g)XpmE;8%&IP6QfrfDat%aNXr*>pH#7v39bVqJF+-HaZ=qw3W2d*=?)qOv&+(M`<9GSb4A3>@{-cvXu`}
e44S(K3Ph~DVs~U&BwTFe^%r@DU^hM9~U%L)Y&`)vH35C1s8FAk-GqcXkZ#@h6WkH+)ojFxnK*m=(^T{f};Y5!Gh_(Z^x01$(3V|7uUiAoRYe>Za^o~ykZH=ow9MY@b~!|!A~P$BM)A7
IOO2K=_dpuS}*8SdxKUZS|y-5-9+C<1qKSlXA*YwWC3La(j(eJrvuwV-r+gSRwRDcI;Ma4#pawjJTT};t<o(%piyBRbC^EPtm9o{O=zl5{GSK{oeXwsv$BI`sL){=Y?Np>V;0%L2D9tZ
9&-wlskrR7JgCRKXAl5^q1s+BluQPrg3^^vu#(d({VugMwy@PbbcdLO+qpOZUc_X<Mqq7!v#i3_K!cdiM39sr5*toL2x4g~m>Om9ow$(Uop8TiTUiKwAQkt%*JtIKf%(Pk{yHU6G*`X<
R^d!z*AQjv126CYh+#CQB{V@Itg6XxI9E4Y>r-a&Zx#mGxtk>)ILl1DKiv%4jpb*GFXvy80gU8&>>nGx_<*Brq<@~D=QZW_@o9cu4*<cqAsDT?;=Y21sk3OIp!uoJ@Oh2D_?|9DM1f{?
1>e8G*t2%=cP0P@k6#D_t7kYxj(}=&G}h}&5&@t^7Gh`I_fgsTnJ^iaU_)Ty!A6zOQpriJ;q#0ChyZshB#zxpmDH+RKKbkIX2gE3$-$5i?putv60dw%<SIFY;{;Ba_@~%}ubg9eb^}3Z
u9Q0Kd>_V>z3M5l{&P++$fUPUb6!?!*7fwtveVkeH_K6O)TkIZt37oX7cH1c;S({AdH;MnY6l8${!U&aSyq{;#-m7#fAy7hu=}-FUk$L@AX5J>$*Ad=e$S)6JbXrZ#BR1r#q44z;m(Be
(5QQv^LDkWE4c}Rk9Qu~=`ryRM1*zND|CzJz0o`mu1A&DmM0)pdB;cP<xhX3=?XiF!|Oz1R|H@tAx@B}rsGQa2?foyi3L$cbW8mzb3CR|oru|X2YSCS)G`q@q6dKcRi&Fm(uSTqjjFWX
UD~t#tWZnr-+sD{U$due-iIn8Sj0wLt%V%@Y9(If$Czifk4xJ8v2RP`Ss_t3Nsx0Z_bMJu%FDgZ6upl;tWV-J0%G9c8=pm@ATxmzo1PIg9YR^jsX!(BYlhIbvzRchGi7}UYY@^9ecG7#
bEBuXLRXLmPEA_SUS{Vma3;Q91;&pCR&#uDBgrQrP>b5$;fU5BI$tV5`d8XNa7T(3T@bpu0E8!`0aBEEUPIw6PB-SmgXMrp(NXeH6t_H?1ufl*oH2UGvtVGzDYP7Up$TN5V=@a~lOp4w
(m%oP-f9`m)aRg2VY>7)-!AWx#}uf5CPm>=RvusVqz{4y%0{DzF*;al4Yg}2qPO$umKqD8>?J9&sqRu;7GtChrc9tK5#u%5J7Sf2(jO19LZgV40mb(>KWuu78)k;2`f9GWC{prP93jF(
G^rF_<*3{m%G8o<sDY0pOC<Fwg5|!;Xj=HG7VQYfr>dF3F?z}x3qVrz{Fu^y%{_*IB{6JQ&^gEKZodV<4Y@=+Gybu(lLy)yOTLA8)v|A<#RF9+NVq!$TuBAzr1;|lAT$@4_sUqtQ>%{V
O}mVbIHNZ4=<!rj8M1EhJrch98Sh4{7j(Ru*s(MBetu+@|2&xTVq|IC$^_-O*b%(6EOWX_UfzbDE=+c{IK2qqHO`GXoQUAc7s?=9N#<{XHWv+QEwrTgv{jJoht?x{{+=oupX>FB=??tS
ZIl2kr8{wXF&cDt_49cqE3;1lvV32%@xc*^2Q;!?Y1dDm(3q4MEe%Fgt5v*RLa;T$g(*Qt@88ASN&P&j))c2w4a!H_e=u@RPBt~bRe?+-`fFv;-+-K9?!j!RQge>Pr&(jVHdbgiYjRqF
0*pJwlS>yuYSMkz)sGP`>D0#eopl1q<r`D{J}z~>gZnKpm0iq{*v)asip{j#B`9;of4yN19?XMe&jg=D2{%5)>47(hiXzAMXk&=Z^k23A`q0H^0-h36-`%AFHE=1bK|!6020!eR11AY`
YER?*2RMug4&G(CJOWtdthTd#)k6}#<1X56=Y!uw3EV*_d^(o{`vB_J<3li=qLbQSA<!R;pCjd%0gQUL_~C1tfjQr8aqZFYx-Il3+%g9Ioq@F!a^Gm#WI6fnw<zq2`~+T+|ADyR-BXEN
D!GY`aXf!_<vb`JF!Ra=NOG%<p<ow$CPQlQlXHiJu?X!d%LeGmT8mQ+Jf(+QC1~j*fDD6AJo)q%#AoGWN+kG)A#|q|9;;OR5n#RZMpZ<~YOkahganH(KX{i4;_J`t`>}UIvaST;nMhCH
fU@?-h9zi_bjD18(So5zZFfBpR}HF&ONm23Nt?~a;lsfz)BTE8zQZErkS-1k?UjIQZa!C-e}*P5i~pON{wysx<YFw>LuoKY-9#B1Q<!QmeKFqY+|eYmZPkZ@S;VVqRcvxgsC4@{aKj}D
j5l2}ye1I0!jpO(c(G_D2u-#BA-j{B3v0oP*t`_WiF#A{ul*t;>e=lbahw*lNEIbXF6YJboZ8Ds1`&fMw3z(J8T5!WZcbs%$=8M>MU1&HS|bo6%MUuZ%o4OamQ0gm71{-wd^Hf~Zk?^|
Ce>upp-t{i0D9Fyklw3F%Rw6h$<QO4$u9PYf4XclKJf%$RfV>tKsGUpL*Zc4)xDKZoklAnCV|5>gM_p#{Mlb~UM%+55v_m_W*}!=ERTM{v5=l67)^V;62#9T);&T>K=uzHPoSZ_2w@iG
WFq9@>&BRFC=8TIpfVQz>*zJByE9XmdIBEXIPN7*W+DDG{Sa7e)1rYU{(})KgFxerAq2iSzOVt~gj_d~<pOZ8?X7#zEpmy8N5(PxEhBPF?`dY^*?(PU!9i?Hq49VMB^nij!{-bhoDlCn
7WC@hW!7MF*jl!7^LY!G?rJB*Xq_oAM5vV`CcWWsa~fx;!MUq7r+1f@jqIw9$|dEEF64$J^V4JzHjdEJYE7UuS2Qi4a4hoefPD*k{s<JAg3&Wy9>p82Gfs8e0DHvv4?yawo{0)HH$k)e
0b}{9moamMyt;FHvgLiVQ|4vSp9SX3ln}M7X7zZg#0JcErXc$Nt_f5Pub04F>2a<Gw{E~fic7gP8o*QqSXbp|>?3Zg6@Mzp<pgJka=+oU+po*99xG2^d_*$&CdlApL3*=zrMrz2@E~DA
v|l~DbAF#O-t`z0wGVy}=l1!Hkjw?)|K&wXflYqzXjPi@dKe80TI%a9+Lyxz5{<%Z_5@@-f(ut1t*oqt=gxb@PZO<y>Z&E0qlr!N7KU>{1_X5B)ZmXn`uIY1-Y=-HT85#lBmBrWAbrdN
xf8Nl8DRvyr$X$~t})yYoWH^!TWj|0C?5fyr_iNrjWB?Yi&cU+C5^B_xNVz-R)0~e{<lxp-xc`;%e_5Hml})^iH=54IwRF!-QP;-R7psw03Z+mjcs?RpX2Vwn)gl;rrv7W@xf$D32zf9
*w1r~_?kbaO1OY2=H|ciz1E$3{pOHq?ox&(xE^L!yAy@^C>*^@0S+#IkAUKfWvB~bEjb)4KS<R@F=F__saP--%y#+3XXirLB0~X3mVuk3nLv(&qrG4DSrr&gqgzfRs?h{R6|FV_q!ip*
=1F@fw`U@C)-%=jl@n8o<qpTpcA868ZZ2Stp&A#P08MLDl5S$b4y+yXaB?L$prPfHeL@uKh?@D*K3r^*l2x67R&DuCgn2(R>9*8YJDvTrAbuO*%*bgkSb|97*R;}D532uHB(HGj=}dfA
u<6MG=aNu2HjIT>d7=|@@w+~5PP9IwSvzV>VTjq!IHd5Iho;pFvR=P8=%F-Lz0_Tz#yto8DpZf!hJJC23*<{==^Ha|WeTs8aCZvkh|9UV#r*DKbl<U;(!U~MDk@U*hz`s??VjrJm8c<J
u-#&@HhEL~j3R(VNis$nI;@esy<W)&9n~{~KJA;kIT^EK5bXFL*4`nP=<pyilUMYdURa!n4*Hxq0Z0JB@H(KXG?4i+X%qv7Zg5vO7ctn@G&=ZU2#o$%SuqMY!v_{?2N{DF(!&ikd*JN-
G!G}}nD_`wq%tKQ0IZC)lYMEk2bVpQuZ5y2I3vM~1=EUL3)TV?9&G$Ro4i%kH#&obq_Ob^APES1I@85XOD6tQtC{&_=QMgiRprC8sQ@CUD-TiQXq*d3$&Q75h72IyX=I>%ny+fIKs_^h
`vlvyuK!i3GRaqFkfY#=q9ep`tfX*XOU2G{&^mU*PRMzo?i<+Ojj>V9UTeEb=s0H55PepXK)2eWT1hnLMI~{DFZ~q}P5>z(zYXUVawaZr%px~-ejc_Vz~btxy@wai__aso=Cht1qe~Vg
myLyB_x5=WgBp5~Tjh4`HezxIBfa>`A_q74S$NZ%`vJQ0ZVE}Z`!FCJUN#N_%B?rUsmK*M?a{WcmO*1vZeUCZVyvW13R%$#azP$+CK$*keibxW?*6pC_dtXmdTblIi7v)HgU&5UOeT`*
gECBWfC;VKgqBZ$K)E9O3TghRg7Hb*VHvuMqwm`vSqFK%o=N+$h5+?~gVcS%p0hHa;IB$oV@35w2z_ZhvtZ2$ALAy3W5?q>EtqYZ6mr-mU(q?LlE$r@Xstv<)^G=za$6hKX!H`$f*!RU
B56b7oL7;)VuBkoYYSQ{_&SDe`xk7zYz$AFI`0lIcoUYyU3{V`IGMB9z<<S5`QW~<#)wq^b4SDi<sEG19}o>I4OPzSSo%#5yt^Bp;ntSzsTd^;5XBPk1Q8)#<yWNWGgBaEa^LM>X=D}8
`*-EUE6id=wpyhd0qD~1?l|U3F{JKVoZzF{Q4^VMjIqK~8f>5IvE~8t$Fesdq2Xr^!^w#6DN!z0ObWmgnK5<2rwd=S1Fz|)skHu(8!)>>N&lxWY^;hGZ&~80ZKF25*&<R?(h_n(Iv6YH
4fh%yOx4b+;HB8!luwGyuiJu4G`O%0C+J;s>1v*z7Z%|LW?B<{miDYr<X5lbJ!D251L~xKby_c|c*4N}g9Kq7bTvig#C&om#G1>}rr%1gPxbJ;=R%rf+GyInNfLghhfJBaj$iFbXTp*E
4NWm|N%M9VedoT_cNCP#2{~c0on0L)BVbyJwh_K59R#BD*9EJmz&K?Mlg&x(9UK}2Bj^nA1fQiMu!C|CrT@wKVJTnqk$a@yGC;fE){@qcN?&txr;co8-|?UEOXI~_X^}jf7@CB(yeKk%
9jF41vS6%H_`ulAoQ^3so;LUOP=(8*ud~$2BfN(-R2%|}S@P-_jX8veBrf5$8NyHe*=R^jYog_xhn4+9EwXFqg+g;$Bi2s!+75rK*dQxYS!rCsRFHk4nU!L`y!?jxRSuyjj|rkp#?)c1
-d2Kpq(3B%P(y^mdc+N7!LVHzsg-DrdShnEaM%*q=~W5mo-}H7yy5!Fr%9v$I|9bmW_7<&z-a4KwVNqE_QjA-mk=L@EhsljU_lKB9CK2!5iI?Y!zLQMkcy4ZGI=dEf8n!IIk%<;a7_v1
OK4%~UE4CZ4*w@oMQO5cDfXa|0H~37O^Cd4`L%;>>xy3B0j=G@sD(tVGD8=j6+HcDnt!?14EMsp@YYIZE1OcTL<Py8S=eG%)!cf6$IvgDMKrBn9r_^-bZuHHSy`OWhR>t(ATZSi+oCyu
SU_iE;_Bn^JNjNvgrUMKD&;R-Qt4*7fJ)x3WNdhqkZ#Vr_`7wGW@iL<ZmW8LAu~JV*WbQQ$a{#rfvkB(7R0lJ>YBd{O4m%b?$Y^HYDj-@VKf7V8<9jWWwMl-SL;-VT>HUz?u37*)+5=o
aXwqKfGhoY!z+<rt=C?mvF5L9fil>rW5wX;o&+~+9Y3g94Qd`Nbi1t*G}AKBLijGJiMZm>bZ7jL#Elb;bz8ZQDE7x;#wXf54};bsiEMLwd%d3F5f9cOJdGRTQZ&$v&Jt0*04;8N>ok#;
4R88+zyMLn>P6{#4%leO@)7yOj8Ylst2R8ty0Ur~WGvTxS^xO?tMQh@6F1CG9<~2k{w@71d<m$T^VTykebFxNNE4}5Sj}>I)8)(7;%M9Ta*gbL`&x^#d{t~S2>0GmycUIA?T@Fh=VnPE
6zSy<Y#NebA%MuDQOp(ST97$S+)GExvT$wfRMxUQ)<{!Qf*gYE6>5N@(5`BPZ@FaRL`!U$KWc<O%fqy6t4)#)!0mJ|&d<VKXviBrA3k&kz6ggx9=W7p(^Gt7`nBKftxOwjoTfq6Qcm(z
Fbf2^-3_8OZh+Iu<<hRR7JXWZ`FYDcXv?!9G0gEtGQ~Kn<EY!`pJb&@5RwN_KVcEZ$SfGiq8=)0Q8uAAz6G;0p<JnJ=y|e86jxIvZGc>2mb4G6GW^_Q)P9jWWG~2FB~8#7v@4&P6}I#?
%TpV4)jY8#r2$lfwLuY(P8=8KEKzuM%}`PToid4TPF7yhV9uG6=xgmD9x~5XS+6heP^x)EHEp%aiyG5>sN(Dc95?>aHPf=mb?4A4e6MeTmg0;vJdxvgAh+ejP_C#;sD8IyF9B@0w>PaY
@V7ggPuFFV$h`lP+*0{?l=E`Anam9!k2Ro3fB&iu|CiksF;E&T%!c@qeeOuq*u*SsHAN}<vYk<Bm{T9|>suyy#s?a}hv*<eU@jLnPJoWFb4#PTaWTmjdPr!vVO#trSj`%mVcx<sYHgrC
dzkKO&U!xjp&79f1<BTPPWo_oV;zi%V0e%*VwmDG*arsj^JI(a!<>RQ;9?*;D2hAY-&ETAlcgl%M1W`A?p=>n8>662mNe6;wnTN$CZ*i|x^yjRuW4(^%)hJ=;s0M_r{(|QI<;j5h2w<F
XE!*Rp&tpS`H@<FS8!kyBGMs0&s0HV|7zQy-jpYAu(wlSt+`3l4KnJs=EdrLfk$lN#3zpWBW6BRH$R>2k1&U4f?ae8Jl)C{UK{DNu$CPwLi5hLlUa`}{)T2inPZl%(v)yYhui=O%T0R^
wI`c$A`BN7Gz=UVj(INH`#h%n-*|{rYpbj`>7E^sn%<O^cNEXFeYi~s8>cXXjrHFB3caj+^P3}ffLawfahTlwSpIx+8EEX_V;>(CHj&oc%(0Y$i7wvJ>A)!5v9@0Zlk{dNirMz*N0WH%
7}H)674da<=Zz}pg-`z)*?LHlYR<748dJ__YZK^5s*{>bi;X$mdR6L3IIR^}tpGMq1|>SS8D1+N_F)8QZhEPmvR~!>=Mtv6I^kOro3gGwRh7feiqjGxLES7at7S@T<==cRvF)7uPliy+
*k?cO#28)ArUJUy%M(uUTY`eo7QZ#1C33!IKXBJ4nZuupt~G#p+PhB=?6A=GX*ot6{@HYVR_}gtguDwiezU)~vqsjl4U^EMqZCrh3@_hx6b+8BE~`9VR`|h#-}8*W76kxGKK?;_5YbFd
aRbneyWFLI4G9OcXwgIgtnqB*?C=vEwI}osu$pM;P4ERSkP(r%Ya5_n{VAjmdIZ}!s!H|I*{>J(mC<IZ+2N7QLJ~8VnD1Ve@6H^+irW`$!}5!by?~9l$T%5@+8h*^%QI`U14YK0h^fx)
yrE{OU=^x**g|XNeoZGfX~Yu=oeSHsGjE%QM>kib{Ua=0%wkp`CZgH{21c!jSp7S+f=nb2K&{^$wRL?$=NKr}-JhYlJ)+y|y8bTcm@Zl;I&Wgk!;G24W9Yj-=A~Kr8mvCuP8tksofWyg
I5|n8n`c7z!jp0+o=lTKkyk4YCail*jjW{jN8IRqVIQtwZ2Iw0+pi*wKF?uhFm-TdV(37jEhmVNCVQOt>5)xf_ho#?6jy$+TANyhIhB2IDOGr+Z7YK);<v-rh0>NDoWJ+b(Q^-+#3<SY
G!Uf=C>d%f^-VbPNR$#TV6CcGDQjtY<Teji`3+_AFMfD!&#JOKY{_>ttNOi5WjjpGO28&NSu5&V(ek_Q@6KmgT5gOulP34ot6asBlcWZEj5PSNIPr4d!h{eZ)8PaCVW<Gr@LVf=7dya_
K!GRux6s<}0Qv_cjjs;|W7=Llne#GJ{`un^CsUD)WZT-;Hyi>vGcSz;wWeJ(QZ?o+ylX(r>5G`1`^8qK0#<rLu#w;FB?jGwdG||gh5`!J$Tx5Tq9m<;ZaEN+hrvKM=4}TtVXWn793M9}
H6DGl_S2B`|8)J={`_psx?t8s>O#4xR@dFr;>YIt-RhHIQ^%Xa>nvks%F2Pzur8<+edizyD=G+i^Q!!y(+|*2X~VH<o~aiu4z6E_SE}RFU4p6@q&}g@6J<Sc7lr{rMpb*$OcvUHr7tyj
I*Yub=OS91`@kUaLxFX9I(g+xiSWVbFo5>rZ+^KY=o3A+<AAy&sQ3np+4X<c4I4jwcdLUGA#Tytdh<RMQ(|_kS>)wg1qk`a+O7QiQY&=L9$O$n`Q1}J_$g!wJAkT;h!qL|00000@;a(U
tt@Qq00G740+7o)&)1vQvBYQl0ssI200dcD
""")

def decode_modes():
    # Recover the final transverse representative of each orbit from its sum.
    values = iter(DIRECTIONAL)
    out = []
    for a in range(DEGREE//3+1):
        for b in range(a, (DEGREE-a)//2+1):
            for c in range(b, DEGREE-a-b+1):
                if a == b == c and 2 <= a <= 5:
                    continue
                key = (a,b,c)
                rest = CLASS_SUMS.get(key,0)
                reps = sorted({(i,j,k) for i,j,k in permutations(key) if j>=k},key=lambda t:(t[1]==t[2],t))
                for i,j,k in reps:
                    size = 1 if j == k else 2
                    if (i,j,k) == reps[-1]:
                        require(rest % size == 0, "integer recovery")
                        w = rest//size
                    else:
                        w = next(values) * 2**22
                    rest -= size*w
                    out.append((i,j,k,w))
                    if size == 2:
                        out.append((i,k,j,w))
                require(rest == 0, "class sum")
    require(next(values,None) is None, "unused directions")
    return out

FREQUENCIES = decode_modes()
PAIRS = [[0, 1], [0, 7], [0, 8], [1, 7], [1, 8], [1, 13], [7, 24], [7, 20], [7, 12], [7, 13]]
EQUALITIES = [
    (4224, 147456, 12441724814448),
    (30336, 1076736, 477864324049),
    (54, 3840, 71829491706),
    (5760, 1052160, -3387202745901),
    (4608, 9216, 56849890590116),
    (13440, 1059840, -600427906009),
    (12928, 148224, 579813367195),
    (7680, 30720, -2484375148166),
    (18, 1536, 22633756613593),
    (26241, 28416, 869004042509),
    (6, 384, -14972720126286),
    (5633, 26880, 777167916019),
    (9088, 9473, 871520601479),
    (8064, 1052289, 755308491354),
    (32640, 1076865, 254003851512),
    (31104, 1056257, 1733145838732),
    (6528, 151553, 444829673007),
    (26496, 28161, -1717853696975),
    (5888, 26625, 3885204635681),
    (32385, 1077120, 491988269288),
    (6273, 159744, -6037177370842),
    (30849, 1056512, 643806274115),
    (16000, 1060480, -2677511372243),
    (6784, 151808, 566749249765),
    (13824, 27136, 110987699104),
    (31360, 1064448, -1044689852420),
    (7809, 1052544, 3181598570142),
    (14464, 152064, -1857346420855),
    (30, 1920, 7934939430816),
    (11649, 12160, 1650011927788),
    (6, 768, 6376496881297),
    (15489, 1060224, 4302933045985),
    (9600, 11265, -340380302949),
    (4737, 155904, 10927732981702),
    (14977, 160512, 1273679719755),
    (6912, 14337, 624514692224),
    (16128, 31233, -1454356113100),
    (4992, 147713, -74661205837),
    (13953, 1060608, 2076190842651),
    (15744, 1059969, 2129011063406),
    (15873, 31488, 1406846641314),
    (6657, 14592, -7992705870000),
    (15232, 152321, 1364729517902),
    (14208, 1060353, 362674043565),
    (4865, 9984, 1224064193755),
    (9345, 11520, 5041013738547),
    (27265, 27520, 399088567815),
    (184577, 192768, 1912963111727),
    (1064577, 1064832, 1164271043895),
    (9345, 9856, 5532513653015),
    (238, 3970, -4380960397995),
    (4481, 155649, 3263660825563),
    (30593, 1076993, -165443213535),
    (166, 1666, 4668959659725),
    (6017, 1052417, 2249133066042),
    (270, 900, -15802860186103),
    (13185, 156417, -3761929158120),
    (13697, 1060097, -4408688613414),
    (7937, 30977, -6358099408197),
    (172, 1794, -3102765901051),
    (142, 898, 13341777669223),
    (14081, 27393, -316062108243),
    (7041, 160001, -6312261021178),
    (16257, 1060737, -756984817547),
    (31617, 1064705, -2568949042682),
    (4865, 9729, -2402212283255),
    (14721, 160257, -3001415140736),
    (10113, 12033, 13026475226662),
    (456, 1542, -16706927436464),
    (330, 1668, -17801580195370),
    (1614, 1992, 4175799301934),
    (492, 3846, 15879441583195),
    (424, 802, -26169745990485),
    (1582, 1956, -1774889812662),
    (462, 1926, 9582785786565),
    (1644, 3876, 7377160285335),
    (396, 774, -17145552219587),
    (1774, 4006, -3082221577028),
    (1708, 1830, 1478280007503),
    (804, 1548, -5893426339581),
    (490, 1954, 13907993712048),
    (430, 1930, -19561312901679),
    (1740, 1866, 6420902032325),
    (814, 1932, -12526568112056),
    (1902, 4012, -10401986650713),
    (934, 1678, 16430594204078),
    (876, 3852, -47661435428552),
    (940, 1806, -54017149895849),
    (996, 1834, 9115530661501),
    (1006, 3982, 8283524064981),
    (2028, 3886, -6369873798000)]


if __name__=="__main__":
    right=upper()
    print(json.dumps({"interval":["0.208",UPPER]}))
