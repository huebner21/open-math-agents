# SPDX-License-Identifier: Apache-2.0
"""Cubic Ising two-sided certificate, adapted from K. Hübner (huebner21) #302393.
The reflection comparisons extend signed tests in #296213 (rongou) and #293392.
This version packs only the default witness and uses only origin mirrors.
Upper test modified from nikcron #267373 and huebner21 #293392 with new
Fourier data, transfer inequalities, projection tables and Gram factors.
See README.md for proofs, credits, changes and licence.
"""
import math, hashlib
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
    print(*args, file=sys.stderr, **kwargs)


def payload(text):
    # Only numerical tables are compressed.
    return lzma.decompress(base64.b85decode("".join(text.split())))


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
    a = [0]
    for j in p:
        a += [x | (1 << j) for x in a]
    return np.array(a)


B = sorted((p for p in product(range(-2, 3), repeat=3) if length(p) <= 2), key=length)
C, S = B[:7], B[7:]
N = 1 << 18
T = np.arange(N)
UNIT = 1 << 40


def geometry():
    orbit = T.copy()
    group = []
    for perm in permutations(range(3)):
        for sign in product((-1, 1), repeat=3):
            g = [B.index(tuple(p[i] * s for i, s in zip(perm, sign))) for p in B]
            group.append(g)
            np.minimum(orbit, images([i - 7 for i in g[7:]]), out=orbit)
    return group, orbit


GROUP, ORBIT = geometry()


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
    powers = np.array(
        [num**j * UNIT ** (36 - j) for j in range(37)], dtype=object
    )
    table = powers[(energy + 36) // 2]
    transform(table)
    # g takes a representative shell configuration to an actual one.
    # Apply its inverse to the core observable.
    which = np.full(N, -1, np.int64)
    inv = []
    for j, g in enumerate(GROUP):
        which[images([i - 7 for i in g[7:]])[reps]] = j
        inv.append(images([g.index(i) for i in range(7)]))
    assert which.min() >= 0
    inv = np.array(inv)
    return ix, which, inv, table


def local(num, terms):
    """Orbit sums of the Walsh coefficients times 128 * N * (num * UNIT)**18.
    Each term is an integer times a spin product on B.
    """
    assert UNIT < num < 2 * UNIT
    assert sum(abs(k) for _, k in terms) < 2**62
    ix, which, inv, table = core_table(num)
    by_core = {}
    for m, w in terms:
        assert 0 <= m < 1 << 25 and m.bit_count() % 2 == 1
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
    return out


def fuse(op,child,elim):
    # combine two independent factors, averaging over common eliminated coords only
    def add(a,b,S=()):
        AA=op[a][0];BB=op[b][0];A=set(AA);B=set(BB)
        keep=(A|B)-set(S)
        assert set(S)<=(A&B)
        i=len(op)
        if S and len(A|B)>=11 and A-B and B-A:
            head=sorted(A&B&keep)
            xx=[u for u in AA if u not in B]
            yy=[u for u in BB if u not in A]
            final=head+xx+yy
            ax=[AA.index(u) for u in head+xx+list(S)]
            bx=[BB.index(u) for u in head+yy+list(S)]
            v,w,m,n=map(lambda t:1<<len(t),[head,S,xx,yy])
            sh=tuple([2]*len(final))
            def f(x,y):
                return np.matmul(x.transpose(ax).reshape(v,m,w),y.transpose(bx).reshape(v,n,w).swapaxes(1,2)).reshape(sh)
        else:
            if len(A)<len(B):
                a,b=b,a
                AA,BB=BB,AA
                A,B=B,A
            both=AA+[v for v in BB if v not in A]
            ax=tuple(2 if v in A else 1 for v in both)
            bx=tuple(2 if v in B else 1 for v in both)
            tx=tuple(BB.index(v) for v in both if v in B)
            final=[v for v in both if v not in S]
            k=tuple(both.index(v) for v in S)
            if S:
              def f(x,y):return np.sum(x.reshape(ax)*y.transpose(tx).reshape(bx),axis=k)
            else:
              def f(x,y):return x.reshape(ax)*y.transpose(tx).reshape(bx)
        op.append((final,op[a][1]|op[b][1],(a,b),f))
        return i
    def reduce(a,S):
        A=op[a][0]
        axes=tuple(A.index(v) for v in S)
        i=len(op)
        op.append(([v for v in A if v not in S],op[a][1],(a,),lambda x:x.sum(axis=axes)))
        return i
    ch=set(child);E=set(elim)
    while True:
        sets={a:set(op[a][0]) for a in ch}
        unique={i:[s for s in E&S if not any(s in sets[u] for u in ch-{i})] for i,S in sets.items()}
        for i,S in unique.items():
            if S:
                E.difference_update(S)
                k=reduce(i,S);ch.remove(i);ch.add(k)
                sets[k]=sets[i]-set(S);del sets[i]
        if len(ch)==1:
            assert not E
            return next(iter(ch))
        if len(ch)==2:
            a,b=ch
            return add(a,b,sorted(E))
        candidates=[]
        for a,b in combinations(ch,2):
            A=sets[a];B=sets[b]
            shared=(A&B&E)-set().union(*(sets[i] for i in ch-{a,b}))
            candidates.append((len((A|B)-shared),len(A|B),a,b,sorted(shared)))
        _,_,a,b,S=min(candidates)
        E.difference_update(S)
        k=add(a,b,S);ch-={a,b};ch.add(k)

def fast(n,m,N,b,R,tape):
    nodes={i+len(b):(ix,[i] if i<n else []) for i,ix in enumerate(tape)}
    # Merge unary elim into pair nodes.
    for i in list(nodes):
        C,T=nodes[i]
        if T and len(C)==1 and C[0] in nodes and len(nodes[C[0]][1])<4:
            D,J=nodes.pop(C[0]);nodes[i]=D,J+T
    assert len(b)+18+sum((1<<len(T))-1 for C,T in nodes.values()) <= 3600
    op=[]
    for i,(a,c,s) in enumerate(b):
        A=sorted(t for t in (a,c) if t<m)
        mask=sum(1<<(t-m) for t in (a,c) if t>=m)
        init=1 if i<1499 else .5
        arr=tuple(np.array([R*init if ((j.bit_count()^s^h)&1)==0 else init for j in range(1<<len(A))]).reshape((2,)*len(A)) for h in range(2))
        op.append((A,mask,(),arr))
    lookup=list(range(len(b)))+[None]*(n+1)
    for i,(C,T) in nodes.items():
        lookup[i]=fuse(op,[lookup[j] for j in C],T)
    ps=[P for _,P,_,_ in op]
    root=len(op)-1
    assert sorted(op[root][0])==list(range(n,m))
    def score(p):
        return sum(1<<len(A) for A,P,_,_ in op if P&(1<<p))
    pins=sorted(range(N-m),key=score)
    old=[None]*len(op);val=[None]*len(op)
    weights=np.empty((1<<(len(pins)),1<<(m-n)))
    ids=[op[root][0].index(i) for i in range(n,m)]
    # Cache only where a parent depends on additional free pins.
    # Otherwise its cached ancestor avoids the same work.
    more=set()
    varying=((1<<(N-m))-1)^(1<<pins[-1])
    for i,(_,P,z,f) in enumerate(op):
        for j in z:
            if z and ((ps[j]^P)&varying):more.add(j)
    seq=[(i,z,f,i not in more) for i,(_,P,z,f) in enumerate(op)]
    # Scale intermediate averages exactly after last combination per node.
    norm=[0]*len(op)
    for i,(C,T) in nodes.items():norm[lookup[i]]=len(T)
    def compute(i):
        if (cur&ps[i])==old[i]:return val[i]
        _,z,f,free=seq[i]
        if z:
            v=f(*(compute(j) for j in z))
            if norm[i]: v*=2.**(-norm[i])
        else:v=f[(cur&ps[i]).bit_count()%2]
        if not free:
            old[i]=cur&ps[i];val[i]=v
        return v
    cur=0
    for it in range(1<<(len(pins)-1)):
        if it:cur^=1<<pins[(it&-it).bit_length()-1]
        weights[cur]=compute(root).transpose(ids).reshape(-1)
        weights[-cur-1]=weights[cur,::-1]
    val.clear()
    return weights


def marginal(order, negative, keep, pin, perm, omitted, R):
    n = len(order)
    assert 0 < keep < N and 0 < pin <= keep and keep & pin == pin
    assert n <= 1000 and sorted(perm) == list(range(n))
    assert all(len(x) == 3 and length(x) >= 2 and
               all(type(z) is int for z in x) for x in order)
    assert negative >= 0 and omitted >= 0 and negative & omitted == 0
    marks = [order.index(S[t]) for t in bits(keep)]
    pins = [order.index(S[t]) for t in bits(pin)]
    live = [i for i in marks if i not in pins][::-1]
    elim = [i for i in perm if i not in marks]
    rank = {v: i for i,v in enumerate(elim + live + pins)}
    end = len(elim)
    count = end + len(live)
    bonds, used = [], set()
    ratio = R / UNIT
    assert int(ratio * UNIT) == R and UNIT < R < 2*UNIT and R**3 < 4*UNIT**3
    for i, x in enumerate(order):
        for j,y in enumerate(order[:i]):
            if adjacent(x,y):
                if not omitted & 1:
                    key = tuple(sorted((x,y)))
                    assert key not in used
                    used.add(key)
                    a,b = sorted((rank[i],rank[j]))
                    bonds.append((a,b,negative&1))
                negative >>= 1
                omitted >>= 1
    assert omitted == negative == 0 and len(bonds) <= 2250
    q=[[] for _ in range(end+1)]
    scopes=[]
    for i,(a,b,_) in enumerate(bonds):
        q[min(a,end)].append(i)
        scopes.append({v for v in (a,b) if v<count})
    for i,ch in enumerate(q):
        U=set().union(*(scopes[v] for v in ch))
        assert len(U)<=24
        if i<end:
            assert min(U)==i
            V=U-{i}
            q[min(V|{end})].append(len(scopes))
            scopes.append(V)
        else:
            assert sorted(U)==list(range(end,count))
    raw=fast(end,count,n,bonds,ratio,q)
    weights = np.full(1 << len(marks),np.nan)
    dest = images([marks.index(x) for x in reversed(live)])
    offset = images([marks.index(x) for x in pins])
    weights[offset[:,None]+dest[None,:]]=raw
    assert np.isfinite(weights).all() and (weights > 0).all()
    transform(weights)
    return {int(i):math.floor(LOWER_SCALE*(float(w)/float(weights[0])))
            for i,w in zip(images(list(bits(keep))),weights,strict=True) if int(i).bit_count()%2 == 0}


def reflection(e, v):
    x, y, z = v
    if e == 0:
        return x, (-x, y, z)
    assert e == 1
    return x-y, (y, x, z)


def expand(entries):
    shell = Counter()
    for e, a, s, w in entries:
        assert all(type(j) is int for j in (e, a, s, w))
        assert e in (0,1) and w > 0
        assert 0 < a < (1 << len(S)) and a.bit_count() % 2 == 1
        pairs = []
        for i, v in enumerate(S):
            side, r = reflection(e, v)
            assert not (a >> i & 1) or side >= 0
            assert reflection(e, r) == (-side, v)
            if side > 0:
                pairs.append((1 << i) | (1 << S.index(r)))
        assert len(pairs) == [5, 7][e]
        assert 0 <= s < 1 << len(pairs)
        for f in range(1 << len(pairs)):
            b = a
            for i, pair in enumerate(pairs):
                if (f >> i) & 1:
                    b ^= pair
            weight = -w if (f & s).bit_count() % 2 else w
            shell[int(ORBIT[b])] += weight
    return shell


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
        assert moment[0] == LOWER_SCALE and ERROR < 1 << 29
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

LOWER_SCALE = 2**60
ERROR = 2**21
Q = Fraction

def verify_lower(data):
    P, M, equations, folds, systems = data
    assert sys.float_info.radix == 2 and sys.float_info.mant_dig == 53
    assert sys.float_info.rounds == 1 and np.finfo(np.float64).nmant == 52
    delta = Q(3600, 2**52 - 3600)
    assert 2*delta/(1-delta) + Q(1,2**51) + Q(1,LOWER_SCALE) < Q(ERROR,LOWER_SCALE)
    U = UNIT
    assert M > 0 and U < P < 2*U
    terms = [(1,-M)]
    for a,b,w in equations:
        assert 0 < a < 1<<25 and 0 < b < 1<<25 and congruent(a,b) and a.bit_count()%2 == 1
        terms.extend([(b,w),(a,-w)])
    shell = expand(folds)
    poly = local(P,terms)
    den = 128*N*(P*U)**18
    penalty = {a:0 for a in poly if a.bit_count()%2}
    assert len(penalty) == 3220
    for a,w in shell.items():
        penalty[a] += LOWER_SCALE*w
    compare = accelerate()
    for j,(order,neg,keep,pin,perm,skip,R,tests) in enumerate(systems):
        assert R < P
        moment = marginal(order,neg,keep,pin,perm,skip,R)
        compare(moment,keep,tests,penalty)
        report("graph", j, "sites", len(order), "rows",len(tests),flush=True)
    res = {a:LOWER_SCALE*poly[a]-den*v for a,v in penalty.items()}
    D = (sum(-v*a.bit_count() for a,v in res.items() if v<0)+den*LOWER_SCALE-1)//(den*LOWER_SCALE)
    data = "".join(f"{a} {b}\n" for a,b in sorted(res.items()))
    report("P",P,"M",M,"D",D,"residual",hashlib.sha256(data.encode()).hexdigest())
    assert D < M
    t=Q(P-U,P+U)
    val=sum(t**j/j for j in range(1,24,2))
    ans=math.floor(val*10**16)
    assert 10**15 < ans < 10**16 and Q(ans,10**16) < val
    return "0."+str(ans)


LOWER = """
{Wp48S^xk9=GL@E0stWa761SMbT8$j;ep(WdjtR;u}Q}4SCX=&?AA!DOis(o8-8ugdY@0AKtxY6Z~$hF4}jw=mwcPJo7p;;zdquAUyaaHM1p5(G{}mu#Kp>5^Ry3hSux-SfOs<rfe)Fvvms1!tu*_arYr(C@2@VG
_LV96t#FjJx8Q*z5TB|ub-hJVeId=I5HY=#TvRw*(7j82pIe_@a`r~JCYkLTQeg*uC(TH(br8oLvwx?rTMw)KzB4}2xEjjnb!|Qa#w?O*z7OoNR)5ZQUx&_XY8bj-7A~r3<B)8|=z4PPf=PGNH#RxA^aI9X2||yQ
H1U==?}k%J`@3RfLxp#1Js?DXBD+e1ehFmF^~;jQCtXrdJ4fATM=`Km-VPx<p|90y7#Ch2Wkdr^(n_ej@m}-F)Tq^kb-*n(+;twxsxcOf00OJD_knqkU4*<cK_{=~%3P8&0Bx5juQ%kzof_qVT|W^JXHguVpQdKh
nZ;zI$Ipb;>*J%1+pIK=WXra=-Nih+cAZDasNqkJl`QNCza@Sq)C}{NKvBH9C->T*3{{};1b4z17YwMwrcixT!nEx>9GMQhDa4+;pJiYmrB;_*eOLSxBnRN67cp0wuUR~|k#~}Nlp@JQnAIJ4rTXEkViL<er@_Ve
*bAhpDx@ch2#+W=I8mD=rx@)RoiG?hk7u^wSgao4WJ$|l%t9{p-WKp!Oc=YQnh$qW*YUBn)ji1gnbsz^(!AA+fk~Xf4YD_xGk5|)XKcdU&lH1!JLjCr3?Va2YfxNmRx6fB;sF8*z|{QNjC~t5Z!5&kpYC^{g&{GJ
+2uZ8WJb<dIun?pmRcM{;pu6BBbr`0>#fnHQ&DzLI7ej=WfHgaC2){<kRjs%elgGGHtT_EO4e7q${hD?k~^)k5i-SC@HI_&L_%n}Ldb>EQ8Wx9pYGw!%U<0WfMj6*JE<d)JX8v{QJmI@7+wetk>0iMKZLU3b2`g&
LZr1!%Sx+ctP23d&JMtnJBIl2!ly1|`xSI^C&+FGu59R{Rcn}iwOnWrJR?=!zPP|%{O64K*l#VbDAThOz(=x<uIp*d9*D7OLm{_#KKmC!L2G}_rm&8?B4dO=5O#EQDiDZ&e{?ilM_b@_bh-cV?4WT80-TgN`&<?H
5HD|1EoE5CM4K*`Pp&k_r0@*QauXqfxksaSWf=X`PnNCyAl!8Q%%(l$KJs>P3+9S!mk^p0YjYK!6vY9TzFAm*07yd*^pOTnJA~-6uuaF)aV7^wxe5U8wmZ;HkT*akZWYs^z(=|1&zrFeWLyV1(feZjv5gL}3YG8a
8*6Sbih}Sl>yW9NoIAGWJwlWz73;Y%mvG~+zF0&r9oc3X3aUBjI$Y};1Xit#;-&~VKJHfh^C+&_UkLIF66IGOH%rN&H^(erIdYAu5f3#>V)3pN3K9~yI6-P$Nwxi`lpfPLRAylwjnV3`q65>!OCPs`YDq#|TB^)P
212C2^Gxd$Mz`x73wV040z!L^yGzqPCfGRw#BV+*uT%Q(JYebAd3hw^mw+_Lt@5tfp%ENXPFRj1Ew)yQ8@<FvY3xz#uG~8$xY=YhjOb=vH`CY*HjDeRkd}ys`;W7JdBUab3?jmYA_Zunn-{bsAw1-WpSj=Jy*`pH
=ZW{4RP4*nFP3CmV&k_-2p1}T7#({Q7U#Wp)oCL>*@nV-Kp~m=A+&Jl@3^;@>edz~pfpmHkpRD_ssjU0V|(^5i}61G<%``GO4wr5tz}yJ_IfrRN50=2B6q9_!Z&5T6k$;u8Wwl12i!bbub<-i?9zT6$~|>J>m^OP
(dE=&e^0?EX!C?fZOjI{qdtg6HN2;n($Xh?tA{|g4Q9f-_uRFx)b4X?%QW}9|3wuaWJ;mNuAjkdFTiP0O+J>$fSt-bFtV*c8;0?g-SIM%!@u?<ztXXt2U~1Mjp|A4|Co*CV~m^zhz+E0wLx5>w=kKX3*fo}W2^?&
%MU{ZDt|!(!YtIWunJpgKs#(q$qAPw8vFo5ULmI^o^ufkT8L;CQB%}#&zz77^5;DBV^tW8Jak;N(C*jl$!Xp;X?n=zP~-y@_6H+mi}7f`12NVb*%4uu_M9gp=40dHzEnS;W^9s@4k5%*bCnjWe%+eU%a*GQ!g)X4
B+E!~20E%!`5|?KqeFn{-N$F^Vh_#Sj{WWG$9Y-SD7k?3;3*CQ9S#!5rk~Y13dH5lsI(lsgh+G-lr74>I4XFpp4EulBCqNN`FnuHey~=ur~n6USV&QDJlDbXTBWYHAza%J%&c(_plB^fkY8|IGlRIoFS6g14CM?v
0LZC1Ic`G84ura?$(v+HGmB^x9XgPWw^9|m1XPX!uVt%nW}!s>^9lhXmuI*6%0y^}_YQMvMEanmKR~8x#mR03Fag?~6*(q1OMA0)`zW`5C51Kz`LG{gyxNuW7&Qa>8>yRA?0t$G6H<WplMSQ}S?}k9s<;_7yIXb5
`X$;xgeD{q3rtg8n=QmkmT?_5s6^uksO4(re5o8h2egxp9HV5qo?b`6frPLx$#zc<yl=$zmd=BZaMYKixeca9c%#m=@5CYQ4q7a>S^ze&Y(PM+ZG5dywWOfsdH5G-Ia%;sQAzMpU@eIa6<(WBy|ra)l|6DjwG-IP
lv;seD#}6ERc5}Wgs3vX(eVV@Y;Ec!CL{`Ge8SEyP;ZLZkkzrXxwHoPYr#xZHarSt;EV7Mmt<$m$i0t+ObyQ0?-=tNXxp*@gv8zE%`H_9lRgO9*ehS%4X6^rQkXuF5(&bi?lZBT(QldjVZOj=wL6*q?du;M(3n>I
)_{KYeG)3?(Q=CnAPLjwgfYSSt77(k#?<4^UBpGKcWBKk?S3-Y_Uve7$_H5Nxpm$S4u>@x@$Gks+~)OOC6iZrEmc&jNEK)p5v)whVCAPme{dp~eqP<rJS~6p!ayjxyF7Hw7UbNK@U3H048SLZg)Wnk#ouad)<82Q
E8(it-NsAK<Gl;8y?6rZvn#c>tSNs!x`=DhY^Ok8Pm=1}{vW~^Y=HgL#EiUZsZJc^Q^|!Ma1Np*UT8e5`hRRNoPQVJJQ@yt#h_m#)}_Tn)X^o(!zVt(;2(N~pEdVjmQfI7z{bgq-=<fHvSQJz&=d}ahH~0s64sSy
WI)l^BWxXnR?OH*Sr|v>)Y3^7WM^8#kLOEg=C;r`IqD^b5sAf^%4~<Bp{xIAbZfDLnt9fQi_(qz)8n0>a0jw52Jmt`_gVcljb(h8Uwr`?G-wWui~}jJ1R~8xz>5W=l$*hm3-T&+JDnYS4v<o?*W*4mcL@9kFP8`z
jeqd~;F))N8)ra(2w4vmyeY-lg0v}&e)hAtH~hi>iKyv|V7@;({$uD1PUo32HRAj~+n;A`WBTdERQ+ZrZy4vhF>t?^$z;suyuuKm4QJLh-xbE#K@XoZBxwI&W>L**ml}}=<IjPi)e|2HaG%qqyIdfp(Wp+85ots?
gU3#L=gjH26`ISeTmO}ubw_v#wfpV!M=F4`m%D(iNUA|>y8qgS<w8AIIeXgdm(CSLI8UnZMn{oH!9NW?rA7JK+4PoD6M3DVFsOvhd%2YX#3^=%vq6y`Wa+jHn5z`*phX#mRC2=y1HF(|Vs?L4GB);W<bdOSKrwA%
I;jSNUKK<e<=&8=icdV0eFOhu-{;iuYDm0+RkX(BQdWvIbFn1W^B1s9y<^WFBKe27qo}eC;h9ZG`-GbGZ8cbKZ&mB8-0KcQUSrD^>`m1?EJM{kd$VdbgMgZV3)x9qWv-TSoyT>Whf<Kqb9h1WY-qYZ8^ZT;^GHM>
&sv&R^b$@JdyD=nVr{9D3U6R2(EbRCc)v#|L1<3QGm_j+j{#aC*)CcI-h|GXOM$dLw}}Ig_>Druz6h3Llz`Pj^<$JyjHR5{JKrzI3tyFa*T*saZJ{R~P*$WbiDa!-9>V_|_oMs8THgbCR$2|JkkBNw-6aD%cxtKW
VO-a^SwDNz93K{c&cEX#f+@O%wz;t-@bZbWJ7m{DKTS7yLsNB>anr68bqY>~#sXwVNkh?HK@?zfy2;m~wBWt@-4>0F3%P)oD*bqW61?p)n(b<dY4W3BSajN@Q}97O`%|pRaZEOaIUeHmo3p3aWfEvt*%Hgv61}Cp
J1v4>DpA7>{UUX=Y$ol?-1_5SOCdmC**mG7Zkj7;F&KeIV2iW8SS3YsN2(a>DNmln7=il9v_ze_+iciGgEp;Z6(Cni&gj+(zY|#k(JW5qhgwr@_Eh}oXmJ}z2zI|r7>txOUM%l$EE10j^UUj~5-{(5U!JUwSNq{;
(<$#D^FeEM0e^R~5ay_+ieB4%`U#|0nGqAHErc-jDnPR?WjeC6x;ND&lD+<5$k66I7UyhM``@I=J722%>U17dylSxBhpH(+LMJy?>v~F~i!|xSnaYH)StSep4Du%{K@XUGEdZ)_=Wllm#2<pIo6RD5VQ|m#Ec`O{
{jrV|bK^G%cUe^w#MjWUuu(1YDP-tm?r~egH&dhLiGlT=$0Htct;m)tV|X7ARJtL7qO+0Iit(jWa+_l<2WPr~q0)i+E@B`qZK@k($Z~$+t`n|uBFf}0@IiH`rk6~|roszFc1BkY0Lz%la0z4Wjg<>>g?8E`=7JAI
mRTt9mHS)kq6Do8>GR>YP)vJXm3>hCGweKXiK|?6ox3)tTR4HHN<mz8+ROmjQpe6ID(D;($_Ytcl>fPUp1%Rtcyj0>dM5aKe|W+Q=!yqBS_V=tgPH7ef+!ys_mPvim%KZ6uZRQxx3N^p-Yh{gSg&Hug@O)DMzm7^
^JxSOP~;bwRc+(WC`4q&3^X!RSJxDW5?~#-)w{5px5CBLOV_Yb?+Dh$4%&+E>+)p<_bAERO~{4;8!uyHXruppW|D2>0s@5s$e*j9MTx6;l-|u+|559ra7D)$LRp(tgEcS~KY;G`tmZUWG*M9`WE<X)*vhS!=-pl<
p?Dtj+WKs4@v6X2Ud1KHZ0QkxG9ouX=1Bf&@5nTNnnY5}R3jkUswZ@<vVt4VZ$7Fn-sW|C*(`#)=@Aq&6)_4|Q#eaA24Uepy~X9w(oAS@B`saloyp2Ak3*WrI+@FpqQ7P0DMdlhm*n961akg$b~QbTU)DA6J->;N
v1w+a!W}LLuFiR7b-n+-kfC5q_{Gw5d|3_lyx9YFX?&f`eLQ4K7Cp}`m$Zo`Pa0GJtr6c~%NTJ~PQv|&>j>Ls7#t|-Zf_j%jqu|<EO$`I2a2S|<E^zfVjATKZe>0U;#qfib+NAMAAI6*W=wrVAe3@)p6*dBqM+M-
1;8=ceou{Mx2{UwQCAd@ZB~W0e+=3#NF>q<p5!)D8$k}kf=Hq&L&kT)eWupOX(}!kAC(iPCn&9Ghy^wmYC$a%x_GE+bk7A%+{2E~e-1au3u=F{zK<|(?ky0LLf|kSy-iED>e+8W#N%$W<(8TeUEa8lFO?2mwVy{&
vz-Y<Mv}v23VTyBC-Fj>mM*y=IfpdG_(_GsMSZdBpmTwe4Ihzye_6nx$6|Ioi0M};+D<h@HaF@pAGPg$Pws`;onpG2us>iK_e1;Y0wlDayPZNO<z76xn^-rS#?XXOU=RhhUd=RKG(Gd@Po)6RCfScB*<|P}^uX6X
Sba(}a7Y8*TRc_&NMoP+?!beiAv<v|=-Hj`*2JVBIVG5F(W!`ONz&kTU_-<1&l2kz3)3lJ^|)_9Aia=HmiaU_(zr*s`%Q9djzw(K*^H)XqlDXBqo_fw{(yP5jcacL`IC^&8Rfau4U(bxr8RdUP2x3Kn?Mme2GNod
<C|=JaQ4;;W97Lbna<7+5Naeydj001Vv*Tc=Ui>il*v144?kcZ378Tw-OY~+nh?bOqzMAx*jxQ=Sc<unKb_y295y|<_cH)g02I2{I%LQ+<@I<n)vn&hLv{$3O6VFjj_OUW;&ZP0C{v^tF<ahNc_nR}=FV~nTQPw7
MCZJIGc1+jSL25tsLn)7VUtGA;zcXgV+WNM9V@o-(3<&x-R$!(55fV%rPJL>yx`Q39WiIxxALcNK^n&!IVzazqT}E%Dn;MO6A7>P<X)1Hb{E}F;tZ+GI<qsd5rak>hG6+HC#G1995kt75JXhiCG8;b5?ksZ!q$hS
8-AZ1h;#KBE#;5d-O>8Gx=qcR;<LbzjjYI~lSvIDyVB(Cb-p>ypod2vQHGhjY&RqDGI@+}b^gCU1#!{$%moDG)}-W7r!?dbDK{EiPa=i(Z)(yD5B5Oz8>E|3*DXr^;Hj|Xhn$=uU@Krm(fjwvVu@Y<YV>fkG3V)0
lKhtKU(pXkC#aS!bjcNfL#BHv2@zp&Bh^+1x3t-WE*7S$9M=y`4Wp<q{gL2NPCD8Fpsw<H!AZTO24%m{56DaGXbEi$yDUIHk2D+>)CG4H2xnK0^N`kZl|QJJWugWZajdT6K)<b?STJEls&2zB+Bi)(FV$8`*&^yQ
RskR1yY*A)gLHtNZS|b8<GqbQRID$a@~OJKwj~&xZzSW_Yen377`8U_4?fK|vQ<3+a1x&m?o~ynN~=DMrp(PJj8||s$W=LfImpWmuud%L0s7-hgkxRwIi^a8piHEOEk#GjdRqwY%kJs^A!t;;!XXaNyHr%YSb|T5
f4E+E+P7SHI7l+^f1c@vAdmP<2&n*aa}K>Cl6qIfI%O5WV%|GpmiQ9CKY{q&I<cF&mXn2xHtSn{8Vd)t1;5*9Y83=tq&*Sum0el8g~Rq<xrZyvY0~M8RFr7nbn=Bvu2m130yz7gQA}Rpc1L^R_?7_>oW1At{^zjo
<DYfLp3v+JJ`T?fK6xR+ZU|)z&SNpn><b{f;1&tUi#OeJfAe`HKWhY&b{PvL?DuZaPTzz36k5bgtw8#b-1!>XzaHHsyhIgy5Q(%9e~=wN--~n%Z=<}>59GR}A^b${B1wAbwt5fQ95$Y_?E9_mp|-&L!*P7*fFR!I
krsTNE8+*#g-V${)joEf+n-_7JBMz2#v-vh5*BbS3?Y7eb-aBf)pQO13HzmpX>^|p2;_1er6>`DY6mG(B)9Vw3|_g(j3NsHq5jPO;%}v~ljG&&AZFr(8)}~kYVWRYxb$L;rB&Y}>bK)S`p28(0LUpurn;nm0ApX6
8xRC`N&7Hm6TLeaU|sl9At>#L|E{0@fIk*c2G2G9E*|fdSS1%bDUu#;Zr|DGt8&#)<>MoDs~Z-Y@z6B@RumwMLO-g0N42LS;JktGIprf2`wnrv^?t@vE%QS$ag|ZI9C!2M{Yw7C+y;+^pOLy7VaWGj*&Et=xy8h$
ILH1;^5U@KAXPb|Sk;u;AprrDIwP&?u1^H%9BL!DnSs}UdgFOREBsO%qb)_hD(U7ysMOW)^=(n0sQI1@_b*XU58FaIS?n->wI^S?CBzWYRt~u<XqyOB^DXuFwti?S0|D|%Q$NJLxOiBYA=Vxg=~5bGWA22mmiC$w
io>n{cgO=Y{3#rsLv+?#B4C$G2K=p`L`hr|fe);_yWbkfd`1fQs`ixZ&K2)kkdT<CXpe#Svyp?pHzX22jqajkZctZa#h?At__I7nQSWx(XcdU_n1u!1M$sVUsZ)0a;>Eh8kl9KHb-}5ppA^QRR~$_(j5)$Kg?fG{
DcBq=BW*Z9V&XRs&*pT$^}p*P=-tMJ5CtpsN3Pd*A#i)BRQ4lGC1n%RWV3TQdK46aL^qLAr0%CKN$fult_y#7=Z5hk2~|1urEO>W`Ri0qNCZu0F<Gb~ZWD)Yw|Z!^1*K$$NmY~=&#5PB8Xp5Pg)#{x>~)Yq-?*f@
v*eD{mRc;}CICTIXzV!M+1_EX2BiH>1!&m^aC)7&6Edt$e~ln?dX__${tN$~2GT8*7BU7sG@50DDA#`P7D-Pk`_us?j3I!26no*Khk+{B9e^~8Wv$FdViE4tM2Yx}7`2rGK=Vb?B5bH>!3rKeIKepE%kb~o>t~gb
7eOpP3#kpkB^7nbfxJF;)>Dplu)Ie~ANCG_MQ-^_MFM4D2XK0lU}TM*Tk0EhgW;CT_8eODUYkj-=ITxyIfJ`w_Z2tGq!0XY7{pV%;`TMq>xvA?EF?1Zz+Lwn#3)VJMMwl7Nk)i)J;#WSw3&%(T<+hqm(%)_s>Ed&
ukeQtLuZ%oY>dJ@xbTPiNKb&RH+}15Z~q)i-+<ni9JzAkW#I_cydRWoF-IVS@B-TA4OjlG^Ys-?ZCRGpbDDT4mq^Ak3=>mYb)3VKVcTQ{f4rF5-EIFKT$x0Vk)y%FFk)2p62SheJPm%gd`f4yQ@%7%`~G7<XmoKy
VMhs!A68uVv6)BW?|Nw@*n5`GLCxK-DOsqH5Vy%2Bh4WB;50y&tUJFXf*D~AK-x=xi4j{7_&{iVKF$|SPHx`fZ@eqVq)`;5VI_l0#j~CYsg&uVIWaNgBiNOn{c*nym`|553t)*XbLuyVD-ghW7+GUF6(KLZSAI2X
4(8brm8oZB%U$gNSSIrFIR?=bGct$%DY16q3@$Y);ma5M5iZk@3!8F2lUtI5HT@?uSx&6jRRDq=caXgWa@D$Hr8M(?_gN!=*w_%~x?{NlTvKuqTMie6Uw4*G4fSHA3=WTV4%>90`?ZmK1g^MG#jJ?DPCORE@i)XJ
Pn}J==^Dn<#RwBHHaf?pYkd61&ty8K)cjN5seHz<N1qbX=!i~aj>-^Nqp`A?pFLEtt+jdYX4m9}^z35N*&&_y-jT;Zt5%-Ui8Hv##L!?~sI71b%v@0WlN?P2kPDs@WVOdlW2+Y;J?O#9^g;Ynu3fk<M&%@bn24Nh
aHb~NrkJgZR<_Cg3$!va;@rzv;MW)y>|VbBn;7Y2iVz)n3?)`ltY-B>m#CmAa13vcDF?#B<5XP<lME0!2~uryyt<ss$}a+(_S^yqGW{}J_r844wTV@E%&!SXZ7bQ6+&Ex@6n@>`5EE~9HQbrwEA#2cWT@@bS}uXa
(ygGGcSp)TcEziffVTKuf&=xv5?x?vS(kfOrU-$qYGQ76omU`Ic3DwD&vnZ^=mY<mg9k$k*43V3Z1bRio9nBy`Sa#EG`$F>LtOHU(d;yC?S)D%5GW5|H71La@AUu*7FCp>K_9Ag`Qa1J8=8bFyh45lO8jlv@`$mW
kgAN6VQfN!S^T=|A->ACCUMD+v?i?sFYfjNYf&ysk@ch2(gN$GzDCdcFmN};E~h~$Imlm2DvaZyL$chkikm6JpRa&kx65!)@fqzKX&7Ufe}Rc3>}B)a|37`5VTU0f=tu>za(nvo6i!)m><M}N%cKp3%az987lE*2
ed#B1;u0Xm9DaUfOJ((h8p!kECDlBfE;%+SvZ<WM<8hbiwJRF(mh+KkFYs*CgT+2%<bD?9NE)@+Cg*i<L8T+oKRurM2SKvbBp3O;YwnfEs1>w0uJ54Y9P84htN=X$!d?&bZ9PB!&B26e6?4H~({2C7HDGMf>h+Un
FUgMRn&5;|VrzMXv=oOf)$j-r4DTUrm;(4a_f0_dBO`DPXDh^&29H-t&CXcys(1CBx1YqJJ-q5~*c$89iBn^ON!~!l?`^Gjwsq!OOGnCC`KzWZIdN0p=*~Ja?Ekg(zLINd12+}~2C?>gx<yS;y+$T25SRTeX=qhv
Ypao4N{k<PQN^CPzW&q>W%wlJ(?!zqgz9XP_LV69-pCB6Nv{Y7=0P3$g<4v@CjZuD8A3}%^C`4A+K02AXs*kU?@E`G`!~zP$=(;TdoLRyaHd6r3B-cgJcB@c&C)tg7B<!Q5Ce<P+f(=1#8RR-+%nor-d^ggvbQuE
rl;2*5|6%MNo3~J=Qxn65@mgr*JNpoMK*J>s}Up)Gd6c_iq-~`6FhC`?^h<4vs|a&kr$@IEsUh(kDd+9jb+PA4MU{a*{M-vOdwPqm{1wLe$+T?m!o+#Dt1`da=ViXz$ZPSp_Q`x+Z5c~mnp#D>_ge?T6He%5@zQh
>|6kI!q^yhvuH|zcR>&A((2DkH};z=lL%ShW^{dP^Rb%%oB)Ed$B`q>@+bLCg#V9sIxc5qOoUtTRcF!Z=}eu|ZuhW<)^c0dMML6n@pG>z2T<$KhM`TV!Xx5j-}3Ex0YMLppP;vH&UAc2Hd%q>?<rI%zR#qwuYLqN
oP=@p7OzOEHa-5o;tvz__3uq3mV{{Q=;14(!aB>8=_j>gju~QEk<p<Br4`Wrn2^lK1L&xG-YoYX+Qt42R>HDT9`g=aa<ISBV=YH}j_9yi51)Lb(ocvP*bLD9G0b46I*Smxjm))Y!%u)L9$NOnaCCF6l~?Po{k*>G
8R`-C$5)mjsG8Qk!dFm6&pa(Dp4RJXrD`z)DW92A&?k0WAg5juY(tqKFq~{{?-SGKn1YHNO5Tbo3@AFOGAnbW&5_#B;@LN|v0<8_2cbNiRVFlJ#DSPJhc)d+oaZJC8<FiVU=^d!&qR4pKLm9OF3~X65TJUrjR%SG
6%phQ7Smhg0nn52Vdv8P%qscLS0h4Ha#=I6^lW*XAzP|V^b>ml$<`}({0ySQGx&IHj}+FT?L70LtB_l@Jnn+eg_I0buBfbP2I~Vo;s<Pq`j%64bu!)8$^u%*=J-Ec{G-2)II8ZP9KMbCOaq>|DfyHu*9GH4+$9S`
Po{o^%74w_bg+0HUjG6g;kZQJ#YmH3)RBB*G}hb+W^W-95fT=H=v^shqH37-MD4s@E~vTzq=QO@aKnYt*~}UE^gx_cC^OUC*Dt5Z`=9?!?ceVTKf2A|O_i>QkL;l5S)a8Iu2bDCTpl&We1r9~Ql1EruTCSq56H{I
dc1+xL3hr|&nPmlnD^KZOgcc)M{Wbt`SkoZgWJYe8&5cCzHbhoH`xmrpwUSkP}*3sYFZ`^XRE@%K|#-<OSlAoUzbxeyUYrI6d|+WmG*2^OAMsNaQ>q!Wi((pA)iYhig9>?UBn!H9LK@2<B^r|e48G1p8$rK*RRA1
i*W`1>SsOWBS?&$l&=XPMG13vuxAU}GSVKk`29(bl4TXmjFvrPWyAXB13^n4OC*bN?xiUKUbNaOt85@PkIh{{OPKxaS-o$!0J<C3u++u%y7UVf*(P`jTvY|T=`eHyN;FXW2@QDq+vqptK1w!(wFQTDKGtl21I!ip
)$KurW5#bt8#$;bE@(a}?oi-j7r>PrL#+f*f?y1@zkEaz?Cl5q=}|h1pC#Y_p^87y(#>vT5=sqBet%12JWw>RIbL@#04pXRNwlkqtJxzfyccGM`(RRYa+8zXA)j05`~~JjU`Zrgam~$u#IS3s{5Il2f`X^b&clex
->^}ditHy0L7^odkM;~}{UAX#(e4e!rE~tyzu&9oBj=I3+@AQeRvhUPPPuAZT>B8n7=(T17g8MsG2{Wv-pmz(@ruALA|Vgj7<vNx5Eu3b@l37<eu*TX_6wRf3xXC&DCZ#`R0DA@QIz6sQ`f{+ecZ!%lryl@9~Hd;
dq{^#Ox$srgM=pd@SCaeA}KeqkQFo9cy8^nrDwVti5=w*P=n67gS1l3n#8fJO@F3NK4Zs;!SHlA4C=a@{|u-j^NEHSyDDhNsfi7G*jc%F$?m-VDgMmS(0)?>B-njOF#d*p!CX~gfVXizK9=fs0=~yf;{!xSY{5V`
nph2{(QBqldLKe*0z|V3ZO*?l@M-+W7*S3@g>^zOgAfmLrS!3N#=)!3T7kmz0@Qw=%<bX(3LZ*A`t(l(2{%6hKja4lcnPTV9ls;DOTo7UE>_)*Cq3X=i6EsX?d%Q4elmhohK%_o!R2}&#@UfTMH6p4@pL0CCghvy
d{ipmd;Se%OL>lzt1w`q+vlF@T|c91A+c_NqfEBXKUaCD7_@C8vm`EgS+E-OS!}Lu77`F(8MmonJ2)b~fE2~-`=6AGB$7qW<yOkjXyp)G6(M6FInWKn!o1g1`xC=+rH8W{&B2z-EiV0Z2(8v|_OC>_S5gGg{{Con
2@C+e4v>;|U+UP@)tV^RPTKPP9BpilitrB~T;K2N28-+Vfa!?8SD=nwQaOFs;Wcp*xTdNgBnV6<q1Tv+jsj}S4$_-wP4v!YP`6YM5DAax++kv8j$C44J#;IV$V*Bwy6TXl1iQX4GkP<Xl&z-_Fwx+y?8To4AB>o8
A#&a{Xae}5kKib&a!LjwB*g+djk`#U$5=jgmWOtvO-exU)C5%z7v5GYO2jmg#TIo=^8NTqm8vOH39~I`jTKXqf!8Fkw-?47$&Ex|FY-u#nb$*l29F{jk7XGW?6Ss_fuj%q!e6yUW-i9+Mv*QOW~7n}HyF4llhbxW
y|WMkBNFL?BJWn~+~O{>70W!U*&)IUQf!wR5(et^VLcoOd9|Uo*;EJmg#scInbWQ#d#*qo>p#7s_-6|fa*9b;46_IyLHo&RizR(8izCkNx~*le(s=}?<i7p&K}1hx#_jhVEs!?!pvUv1taar|wlx_OTuCS-#-?iF
mbBUTu82LQgV0&Ct$x~Z;Q=Ez1B%oGr%{!}_UiV;uqJ4o9{YQzeP~kml;2Eo_CP%{zY5r7Jk3gOoDWH)5yI%2L1lCCS!&Az!U;QjH;AY!$oRf+ZFuY_{!L2gd6_b8`2PnUol)B4P%4jFPq%W-`$yqhQMo}7jha#J
(eP<>IeUZYyWRa;<(ZQ2StpIKa|)da<}1nX(EfR+|Mx4V(F2_32AIN~Q*U(=$g-&!T?Y0Ys<LzW*R{hqHNXvaYB;p;tB@<8`VVxs<`P`4o1t1;o`57!h04&I!A2x}a@?;xOb$_M8i2-p;UbUr8~T*S79uj3U9>g>
@9Zd_jI2axO0kkb>pODLY>Xv_@6pN}I6k7BIn@+(7Ucvb2l&8tb|sTl%2D0SAghT}CEom7jQX1QzF1}%58XD+Pp$%Iv?>2Kk487X2zQOV3e?ylyFuKZ^(7%r1q+hm3XP$J74$CGq&(dgksJvzKRIB${rwWd78@Z@
Iom(z%H~NH0jCTbazLrL>kF!ZvJzjT>N!r94f=_7e4}E!!FqJB_{oN;gv|rF$a?o34PbiVZ%C|s#2ZmH-G&oDFB)DkB|zj_gSC?+<urJ+F(w`q=Q1W<ty+%7qAl41I}4fxg6Es#nd>2pS>xb~R93d}u^x@o|2%`Q
WH0TW_~wXlAvHEIOj&L+D)B@1lqp!8B9l>4TW2XI`twBa1alQLZ+idJ-GVj$o{mvFr%Lj{4JneN71_=eZ!4iBd_D;VAC8e~<Ra)M!hqu8ic)x+QhuXAl4D+RK<eOSA%DE{@DxcTMbr78vWr`}CcCwz=(^<O*0UTp
m9QK7pAPf$U`xw#4=yewJO8WJg_)FWG>Ns6!N?m%5E}Jp%?h4o`g@5@TsYmtenqJvd_ydsK~q+~3f{j%7lujF+%lyf(Sg#RbKzdF<i2oI=@Vi65ti=jDgcj~nG5_s=GVOq54~@v(l=s~k#<>TU?^6v3Zv^piUnOs
^?xqkkONes1_^aH2=ZRI3ULTnK-<8NKNi80=l0R8z{+~vEz@5z_^tRpd!S1N-f@U)^3f4NsXlkIUZdUqkeQ${zggxn!w0Q7a2eji-0r-ki22ju`D|Ee-C`~f1Y_c7%9_R)a~O{$0L8F&r`|aGnnV9M)^v|*Ms#%a
{IS@MjpLM7(t_4@d(9tG`I(8<LN(T%To}pz<Y+Dm{edOsWq;AB2QT|z?a5};hbl73N?s6>HT`F<Q9f5nNAe$s%6dqe7`J9d;{ZL|{SWe*9@QfGsHvwQ1qPo%kMc4ssCS3MWEt%B&hIS$YtAZs#Lv%_<j@Q>)Fp$I
C{0L6Nu3*7ouCTClcIw}B+3Lo&KNKf4F||o2glYUPava5+d1<vIcW$9g!6ASZJ^Zb@lvNeM`c$g12WZplUPiz*PdY<w6M8D{l#&s($)a`bL-L#?#QGvEbktu_TEOTi>SUbtD}z8C*g{=$x<F+NiTNY$gLb--|xh;
pz(Ag0M|+NkKu*UM$2a*o1xmS&7DDPBZtY6V(D*Y^mC;v8<Ieeq3{w$W%ZiQ#BS#W7sv$JNu@KxC3KryXW{o{@D1+hH3;B9^L{L5jA9|fF8pIYjrNPNh<{ub#wPfL&%H}wvnvbodJD~qc0AxfC(ONOC(Y%F_ywV(
BB=AD(1jv@sNllDEAA)bF!jW9NF<Q8R8wQ3h#y*IGxn-?a~M5B07<PlJ8LN$kaoa3;PTLyO9F}>oNfN{U}p6^?ElSZZv*ic)>L%x!0GL+U0Ha!INKJWASz6#DietbY+ALb3<uJzDYA`XFYQPZ%k+FSTv2;t(l$cD
1=@sjTYj39+m^tj@ga%lF{T&n+^61oq4$C_FtjXNE!(K=m1%wrtB^xxn(Au^Rksi@``*HVta9a+8I($Jb-aom;QF$c;o6oF(!<^1JMO$2V;l-Q)yCVSu!(~Y)^@B3Ck5}IpPk^Fc#evi#&q;N<z3OS7Wh$cT4O@8
P79#x2y|a{@+Bs4FNDCmnb{*T4_{ZcgG~+R6hGdF(dyD#G_kOPFrPcJZ%ZJn<_<{##C_P^DidZJ#;l5@?7jz)Yf-yYg@1g%%slQ=d#=-6Y_A6<I3L|U$p)C!0q^gnpwjS{fQpCNPj;)7pf6rw5q|u^xc-${kqi=!
cQ5vd?kk@?!<U@%oP;=DW~l_8kcO9-&`RDQD#BB!2$RhUWV>!`-r@=_noxkgz*eRjrjE23)pej4<0V6Vqp3HcV$?;<wk7f`HMZh}>i#Y=X-*twMG{a>n^f{sK4WPo+q~4OW0q;t<C%}F1-#xySucn-?P!3FXT0T6
ob+`q?|Yw~_B8o@pJj^1tB<Wb^Ol7PQDo9+c7@!<)Sb}-^{NlNWvp`N(>qAxU@b;NXH~S(ff+NM0Gc6uxdgAuD~+9TQ|-ALQR+s9yUj6vBTw9~rSbM~TfQW`Jw~jmBz@WnFMA5pBZg67%#5|=91CXzjt4|V*3B!{
6~S<KWJe!ZVFE)F>~?+F*JSV*{VwP;ep~bA58wcO#c#Y&B6OLoJMf(u>6Tpl={HS<>**nQKrW=PeEjW>s5sq)X5%}!wj|a5qE?`t&q*vh#Z97gk0zdzL~Z*wTi4vfXeq#&U8z*4QXy7CxamR;fLrl}pLv>5gtzh0
ceX)Pdr_0()ZH(w)+dC+Zu}dkcBMa>*nN{MXcV?&M7u3WARyI_z72|MKD8oQBo&)Avi$uN94TZ^H)@956l=;mV&k61Po$pPLd5q)^ZSMp!0>70ZLtqH7-=dX5%s$90jLQOR|J}4-79MWbnV!izOVzxXoR~KbxNrk
<JY#vsK0tYT@Ed|9;O#!Y&9CsqhxZyt=mA2oXNzq#c~%1O%85Qa+I4%=4=F-nNRy}ksq^b(YsfMkz8CkV(u1R$#!OECsjd2R_A$XR3HQ_Yn>{oW*L~*1~ywNDTxO$JAHHoUQ$-UMi}fM^NNBLr5Vi-^1$Cz3v0iE
X`{vzDb>#no4>0`lmV5luRtKn`V`sQj%!iR2w)hK@>DH%51AE}7$4AF80#Vq-@-Puv*<7BN$%1^ZMYmu_ly$6y{M#qKAU@E2#f~%w14oQ^IM1-vM5q4tf!k@$-vGeb=*WQ`<Ah*Q7@-prL!55pi-mB%Y59tDsUZ1
xNU=YJ9O~I*oM{STNw}33TaFf-bY6}TdM1dA!9^>!{dk=UI`kDJLdVtuP*n>r4jh6r{^xJKY2JlCzMzD6zDl>BK)6y=u5rdUP*QEGX<jTL?}G7PxOKwR|4)7HCl@#Wy_v}gHuMcBJmoKeH1MnJ2JIFGB{;wF7wP2
;z)DgHM@^dl8E6YKs3OpJ`vL^ZW}E@wF{{PI-{u_ijBdvy?oI00ue`!tfO7}3g!Gou)(6%P%mXvgZHZnc{r6b5sC>DSP`+fBEOm3ad4mMPx*F_pjZaA$Z2estFWL9wu)GFX%{@?z8|lC@wZ{K;Uv4-_P-lv%ONM7
$NvU2jx};s%0(2Rh%KO@sUPRH)Jt-c;Ew5Bmq&URR))8gdQZ82xK$!T9)h{QHeT0OC3frx-j5;Ng2DYM`zR5f5pJOJ?K6O{c#i8;f9qu6;B<EIL=`HI&pfO+qb)M^MW!zgh$j;E@=gbwf_H!f^Wx<xV3r|LT~-@u
4!A1<2q(jmk@Rx#mjb>8P=(Dz`B>E@0L^UInO@d4Tlrl0T3gHwHH=XA&AE*17NW9Wz=eUygdeS3%EgqVm{L=iGjDaNXe6?#RmHi-CP^!+ujZL+<6ZoJbR&J%n-U<D#gYAXzv>5?s0j}q1U?BJTT~ym3KSQ+;t7GS
^Uxsi;Gi<g4Em7uGhU|<RIR>9OkI`7?Tspqpmp*%XI~&fU?=<8HZf3H{$`0$tBwN112z5PD+b-g?<#*(?RiS;^Kd=a-Eoz2SB}q}kK24NbWCCmT`l6_xsup^X{<y)7mIpVQ-2-GwIF)iW|OF^T_k|4RjRE?ykH?_
(LXo$G@p|%I`5jpSmW@9o4v^!cB^u%AP%uwrsH2~(tF_U0}HBoI+^17L8_j@B75O)#2gZ6)>XAvSFCH<kMy>9#*b!Kb-T{Y=?Y9yheJT0Bqb1*QjDH&JD#=fA6~c$`41_}u$uJ)HXwv^H;2#(a|O^A8Uz~f-Gxk|
?~g1&^jy6^dKlN|j02hp=#U!G&Rg(;3V_X!wI7(_)dp0W+*`K#SoaMY=*yE-V+C=hq5ps)vo?_~b~pE#CLv`gj_?t(e9lx{^itYrlmAdS12AEwhq7)Zs^Wla($K3k{P%ESm!x(JH0x6&>_0@YjdX0!0Mmmhm+?V!
i_R&ROi05}M6g3G$bn<M#%ML!UAA};n4O!;xitbMb(a0xhaXUK08xzoY+LYGjA}SoZBU2Rnzeh=o4jFe0C(loE?%hv^GP#f^+Sm<kK&y2Fh7P}O!!2gR3Zxk7ogcU7sg*3Ka-QYDgcIIZ1~Bqq>}O?cQQC&s#+@C
qB%3NL-5L%J-Kw3?8~*snLiksGq9)^t=$yK(QD8Z?pr@ppHum8JLg)T{AuA1#fxiS{kg%dIS*~0QgZMsBt-0tfw7OF9bWuYO<u?L9C}IyWN8V(@sTcok7$VwVLvFZ3ol$JEb=K=f-ObZB)6QZN_A}+8|S~UYUg13
norkb(i|$vQ$!>uBll8udGHFzxy)_EH*~wEzWii5VYvxjdu#PJEZkS>1P@P9wZDVw#^pMqL(EtFvWJk6=LjH6l?Y|u4L^B7Dy61x_eb`k|MOVV+>riHH$|3`bfR+^5?t*@a!9rYs>KY-?osCq_rg7P7tNeB;QIwm
X*)Tv@gNnbFk;p@@gl(t-9)}n@JXE(sXa~?;Q;k0OxY-NE{y@#jCr<dJHD&X0&N<=(S<fgXnhAy%cOZRs1+a4<*`b^xoXX4Gs40=_I7SwD}5Gpw2jjehH+8|TYy={R=MB@;1V6~$X$Ds4_tvQlnnti6NxKB*3?G7
cvsxUhm{oKAU@f0k!LAG?Iy*v|Lk+jRp1cQ7Zy%I(g@^7=FzF&5}dWJW{ME34fXfz8HvKapVvV~%HD}BkI}qv-cwI@lehm?CBy*Xrw@rbe8ExyfO$Of=r~-I0Xbh0=G5Ol9XUfGzu$>;&D8ni#d|6S_+0p)?(ODD
$*hP@RCVRs<9h-kZO5QG%T#5N8nkqFYz5y9Cv;LAzb64jB)eyR=L`E<SC3A1Pp}+l@JwqGa2{@RxqCXHl!U;Jl!^I$Y-M|}`9N8^C2$#k?rJot0@2X7t>t-E0vxXcT4(Ea<IRkHq(m|k>oJZgxLEI&8@Rkxf$uF}
*`i2R029jF{K6*LY^*kXv}8QK^el|%@@pI<YmA7N#=TT*X^pN=W^pd}({b#;;Alj;j&*Cx(G1LqRrIO4e~!|$0Y^BadomY8stKjw-iICbVmk}aL>j$<7xiiCTs@n5hpb4vzh2|w+<_C1A2kqqbMS{iyl(>=W84>L
^|GF!3eM?LoL2a>CdCq{JHjtbkuU1L8C{L&7`y)qFC%B;-5??8YtDsQk1<w@A*K{)re)g+63Q=Bf%)9F+8i*KFi^f<VvhP;kJYs<(RYmJF4FUEVzA(B<K0pI!SC`I5}1e@#GG>DPrwW|P1h<9uTX8=#KI1wd_ae-
yh-}0VyVIrWU?Vg)UxN!ls3Fw#T43Tn;-vH_CetyXM^s2jm4pI&Dq7oWBb1>lCb?9Lz{7)He>Qy^e6M%hhRuHx?VZnt(fZqWyo6=zYV%HHItYd3(-&U_8SW}l$d_%dsM!(3>to2sNfT%GZyXkb$GJJ8thbf1mQ`%
R;slzz&;tK=~tkq7-0&Sp6nca>g}sz1XFJcP*Lg911`h6b`gxYytX%(of%QA;DvND?l4hxUf?disM4PoM9}-7>vdT!;~3OYy~LV3U`OrHa2Im1{<TjrN5rrC!vq3ncvQ<#%Mu`9a&87w!3(NK#XGA`Rya`YFuu8M
R6+aj?;cK&Dw<GNzdxe<UN*JcU<OuoMen#l^Z3KMu@MX=Tz@b!RON{nG*81(1d@zbbPZ2}$TxuOou>z{(aFTRZ%>nG4FkX0?3Jp~eirj?I;VNx@+V)024m+m+ETW>Uzj3RY~3gZGw{6k)yMgUwXlFQ4L-?|su<9Z
_ie0T?u&%{Q7h&QOhR6dO@1g#RsE6iCpaDRr7-(RF_5}l;MLEK=a5M;p|OXe3oIu6L;J`Y0^kCDIgxy=%J8TQG~jcD+EYtZ<D#XgiWkvYp&mi-iQzi$So={!f}YpQ)H~@>w-@mo16TGG<EKGw`uvCH0$dt;z#~Md
Dmctd;P|EUd&bScAdIQw0^7YXHT(b5q4`OlvDIML=134@1$033&&VW>k*DVmAcN9wBAi|Jtg_WW=&&n8#j<TGs_ywE+%mZ(w)hBpnPd3pHZmpo`obRJIKaF;7`&6NBBP*oCH=uT9y=T0Ai+xUc^_)V$ldUyyXL&9
<`pvFx?T@o6iNhucQuocTa6RqFG-uUL3YRdj-s+~l;wtj<x7Y*RcD2oaaHnFlzCgZIDS?Fpx<!=fy(Xe!c&+g6$_E*S~5vB8`Oe)u3PHIIJe^mY<dRu?)<`*U2GCD5W)OV84Mp`(@pB0kN;}B$TOWf05u6w?{6P>
ZV~Vl!kBgr6Wh_aqcH!BP+k}rW`IcWrP7=lcQ=_j7Zq*r#8u;MlMmJcyd|f2SMnzxHB}CC8V{;h$<NKcu`g6W*i_dID}ir_@Dt9KCAR5_djW~7q~TD%llZ>T7a0jEBf&fZHX;=ZgCx!PGRO@7!0V-|&%bNav(|!l
?T;1M%XHzgb3*)E8eXTHq&wxq)+1M#XhIcN=OWtblZyX0y&|A0cb#$FTXTY@4Kr~9U{Mm!NED+K!pW)leS#dQA?(Lxu!)?*`?&_PgHdEffpx`Qs&`iBszYkw7o&$>qoyF^%EwZh;*cy{v3I3@#qVRtFZJlG3SxlD
<La~#tKjzWg1Xfo*X<Ef1<Tmf2w;yACw917SgnO?1KNcK#$k6bwx0Y>e$@PZXP|zDjsy!@DF_@IvjQm&cB}fmEwvW|Uu&KwuaI@Qwz>;(zREtTti<c}8qR`(vjSL_u63o*6}GPn96!2g+R~+J<eF*l@YGW1r5&|(
ww{zF)Q8n(NT!PtDo;97XeP`j(uQ~3P^M$(20hV@^R4q~RmY)dM@;N9J2WpFWfPw9DPTF9G|l)0N%D77qJ_w<H}24-sR8^M87qoH>!dS<NRtmS6Goy#LAG9aqdC0Q7Lw+P#bjq?t37|2gA;wTup>3hv$o=NRDY?0
AS{RovKRW03PL&QlENl?jq;%kb-{{!9KX@2Q=o!%OT9@FC5OdgulQW(b{uANftz(rCIphR-6C0I>KfzUmZHJ!t;>wM!!CXkh4WjfsePD@AhI5x^nO5FjXZEk6^Uz62*!^;{I<hUoCFiaY8dv2DA*WO?86ohq~Oo$
m`0O)Xq%fgx_#5>tLj^I4BEY3z&0YjvOKqpr+e9ThN~*N!G;?$ZrBu!!%DBW;zw#{ScltVJ9fYI^zfhXV7se9ECUF8(~cfmcW!wCejOR`cRNy{mIWx{ADe?Y`!!;AH(${|y<6B_Kg^$?at>XU_Yh;iVPDhrq2&ZW
Bex_M;~14`giYOS4FjdqP9G3cIlRqzoZ<d5%!_9A&*FF5v?Z$9R+ONMnx+w3d*9di-y&j|7BtwJvhW$pTmR)p_Sf1qO+TR|)K-NS)7@ehnK-p_B@pag1__=`6R`vrqXF*rWHa5#PZ-$Oda88A@<V;wbz;`i-Zg=f
wpFl42!_viz`59EX)f705~38)ivHa9)b$%PAjg<}nLMsfZ))K4b~WUoM21iOGwZYYxna<HQkFanng?a?&vR;>He>5Vd52{I!kt`E2WXm#&<3kjj=Z2jyOt=~ZjsTVW9f%N|K8DDV&%rXB7#h~_nJ8U?+03q;r`yp
(2D0%`8z{8R|}zP2t6iRXE>4zaS~R*Jl;Hxsuuirp*qWcG6xTS<Vp;%Cwh~~r$hSs>?q}qx$4`MWckw^vc9nOa{1ErfMDj*d8ioB{VuHHwHk3_@N&HIJzEV)+RNkz$J$cK7h66{<FGx?)~&5+OI2d#38a;1V5FkF
KO!B_Vp1$*SYk4VWvUGI=n}L@i_D4;b9l>Qb8C@(-!D-Ge<{XNv-g)(-C$A1l06isZUPajx4Q>H9&Q3VBx|V=IGd!tfn3Uqo2?;LK9(Rvm`@D_?tN6h!+WMF#uZx`%!sTtT8&LUM)tlj_Cx#<G5}nR^sDVB$Pi64
E#Wa^p4%rvE>DUh$BM3Q>R)fAdIF8y*WF^40+Drfhs{DonD9T|d+?uqDJL^BlM<gEAr386Ep;jFnF&uj47C<zxRMk_*C?P!-7Qq)Xoe3pire8@Bh`N6zX0RQ_uu!w=t(hY&6E;9T=mD$1>a{#MgRvc1J^kuWZYEg
WtAoWBb<21y=gkJ7BeYh)N>g9u8j{SqzCTI)^vwiOnd^;OxD$A27N)PGt`?lN#ty6h9=>l^NE#45;W}oho3x#tuga2eUdS6=2_nmJEVx>+CKU!ZPt|Y)D1Z59JqOY=i_8hxymKRPph<9GY4`z_MS`<o}29MYR3YL
=3ZSn5XL}KXzZuP<YkY{o;U17CT0ZVN!O{+dOFiff_~yiwec2CPZ$~TYZR(gSYh0r=g8*<sS$P&ac)X4BV$ATSm9998X<IiHlh68CLA)i8CpYqVnt{~@msh^AN6vzFugmF!`St)l=*jK+O7#>VAG!~)V@?t(?~c$
vT#pQV-UXfVdPPp@Ka+(6tD>JzOF4+3IJwkgw984K7Ano)lGaQ3r}dTnc;b6XjICb<6-E5qqW(jrb28{F5Z(M%f$lJ$AQ={jf%A|XN&Yp<Uudoo`*H$3<YuhkL`-tNQPp!L=_+Iu$J7);a_bcj^gHz97WiZ&E;dX
p*7)NYpH2B0CFI((OtMygwI9%{}88@4CuLHX-&hFd(^4fH{v=YLZj9!0`o`gw*lp~6-i-;%d5|LiW1O}J)@E7+vp>v;d?FdRxQQ%koq!Z4<2XOhPQ?trNnIIwMg9+?}v1H9XW^Z;iUJ|fl7Nay;dF)+&Zemn4E@6
;KZkjpbZ^_?9}rlHUa|Xl@x8;Xd$?G0*9C}Dx|P(q497E7YH%^5`60Nkqs#I0Krv(UcTxwag+7Ps|#OTtbUN@IAx8iR0^1YK*xDX7dI_z^_B8o2eMe=FMGntN+o#24GrUXnml;B!qVur{vquN3QIk$P>)th{gOqx
HwU<ToxQdt{~FkcTc}cqlWd;M3rWw70bWTg2X2y33E|XKq-c9m=ZoP7t*yEgvJ8x;w2ZvB^tSE`@Q&mqC=!X=dV-MkCU1I*ZpCT6B-aiWC`hJ5t^w@YqX2w*@^)P}11k2RwReq{jv!ENC|5;=IU;kS^AjvPyvYq#
Y}v_0!mGN2M<k!if&x@KylVE&RaO@B17=*G=jJ@{BBSy2QG<y};xLh-F(Jid{f?2sGIwLEO*cEOihkN}9?^Tl@&GSmK{iNmr`JmyAntPVA^K>UU-x7H{8Xt^QkBYye>D^e*F>V%wkgf(REgg=9`b|VsQ64XMt7`o
kMfWTt=`Yfw8+XM@ZITg##3AL>+`eFKKt2P`T#0XDcF19Arb}J(>Am*_sIJ<J#_x(6LnBsF4AKz)tmAqP+WJ$`h<4JjI6W<50OB%6X13eMW|Sxg;n^{Dmx)d9T;aP0uKQQMl)WL+{IWhXi9f=6HWF%vM>JFO9_3h
IR##R#UCb~K)gGVQH6@fUHmN%4^O8XjM(IxW2GM{uR>K&rwM_lljTD$zX1|?`LEcd1PYTt)mcJN?Lt8tB$^k$+CaJmkew-GX=PbvLZWFDs@^;gj(oAzmF+ri-Y1C91QpOfQ9#@S@nQiW2!=3+3CfiMmZpqsE;{v6
xXn5Fe-GOT@L;$+57A3fLmSc00ePycS`4B4sMu}6y6Qy@L!TBcx@P%JM}5NHzC!LCZBIm#cj{r7-CyW(M1{98;Lg#vj3f65rmO&%-z+h-m1=P=W_<vtYvn{;6d8(6Rx-ka?aAFcN+Ui`mb)}pPxE;v@RXhPe<3P{
dk9GlA}d?Vu1h$)Fcs=57Uslf$$|G1P4OT4jTMLKj=$$YPKy$tUnu0r>xOV59*nfkUr00wvJ<MSLc54edAuLbd8nyC*F`KwG)Omis>o~GEr!CEYTe%c;UK!(3~b51tYKa#xa-=ZW*!XdjTuJQTx4k7YCH-;`+P!-
u2_*98Z)@NPu~xJm5*13N2f(M0V!<a4BB3OEwj)<h~9I$EbGPGnL`qLba7yUqY?^!Qw^e(9<h{I^F(a_XvPt$IQ`45^D;t)7!e=f%ERlzGTr1q{qLA$w3HDJ-|6MA#&ljw+y#IHBzG-$`r#l|&5F1y{2=k6#SZSz
Xbq*M`;^Hmh#8s6!d{!~Qw@Oaa1+Ll1T=?w+}nkPF2JduV3BtE*$Jii(}}n(zo1RC^I4YevywcQzAE2|-3JyR#W&O_5t`Lh-?hU48EW*F(3XFU6;rJTilF5NJ>&}49ECFpFGZ5Nb+CF6hK<^;!NZ$<t^qoi%|2QO
lmb9ts6XMUh%f0uBxhfj^;5l=J7e^)bVvzlTb*(<MEW1<p4h&B=^ZL7=GLfg>4P0IeNh5Oo-52qdbY3c2Xu-p#6$SV`-Y1O1^`+&uCR_`m0copr!!Azzg_+qIWFTeD+TbMsuj!MuDQqQ2rqpucE|I<;7fm!ENujO
mGLmRXfKRvpHF*9wMPup_4jL%es{}(Ltq{$;S>+gwcSv`cw6|V<SU#Tr>~*s1h;UQOtXrxAl401Ui<a_T&X?NNebmofWVYQ0rc9f8!rLXOSPWXfCF?;H~mNrT)uC-b_w(!qxezK#bTG>X}Fpvp)R_2Yiz4vJy&7d
1C^o&G;t-GPy6t^<7@k0YCn38T%3f;3rZSXUbCH!o!&5X2Jbx7Y5AtlCmL9XZ`KTF1~G{**@!>eskRm5I1$D`Ze;?f#Jd=gpM2pkW=5plx5J__=W4B20QAhmui|cqg(^WK*wuRm2>QRDirS-+zQv;i50V)1g`N__
o!bEAr_r&R9c0fhMOQ%Hq5y@I#9mAvgC{Sy%x~Q{^Ux;Rg5v+yfVH*Hv{73kaNlT70^=D#?O3w(az%LF)Dtzw(qL^=1=!7b!~XVGqh{_DHnhFncAz%@=qIz7IQE`EZUT~DyyETr&Dr<10h5Hk0BG-`)#=nrl4JZt
V^RyxRtQXZ_Ep}9%zMiqnffSd;sAtjPj<i9sv$G&6MVO$qM@wzN}-F2dV!7aP|CsF2TYH*tDM~6Y5D<)C<!+OHhvji7g+xmsqtuPZ*g^F!*LJ|+wPlJwuO!RMZL<bE747gyLfMF5O=1}+mcJc^gyNY|Ih~CNQ_Gj
AD4#>9vYfxl7Pnc%AOePN-x5p_*1xd>&~b#_*%q@nc+DUgV(wq+Mq>h=KsI55(<EM4UV4!Q<_Gx-qG%_7f6nzj^1-!0x7fQP@|VxvE&wwSPyA>d#>OQ&t#iF0E`xO1|_3pAcpTqhv|z)Z-&B_(|FzsM0~2>cyzpi
P!J<6tNb>7ulEk`x?j)i&3nkc2RuNvn_iLe>-6i=m<?5<l;>#wBa`J5Z}dhDtxXR!X7gwD;UTc<n-KWF+2Z+>j-ybg2AW87ib`4gZEk1aY@0Mp;h3qMMoAGXe!rnVH)Iy3epEGMw4}tMv||lt&WFBH_-J&1X1n##
p{cuKDa82@&)Bfu7<+hEl{;nY4Rz>R`EVmqzht0#75}KfMpuB=uj<y~^``o+GxF;Dcy9Bu!mSQFEnNk_`=2qus&krumTX%JQ>Z+Q#zYAn;0!^8K|`onfK^uFTMx=Az@p<_PaE8B<=xozfJ3B#%o~bdsij=sMGkH<
S0?7G68A`|;v&#1=(k~Okd2{I2{3&~(p$h&E(E5oH2HRKPFI6Jhmr|#36ZC|{34UtYTc+YGG??LC$M`RAc4&B)E+;M={o+soj}w4T^SdBP4n5W$Y)Fk<mQJZksKJ^GptV$^z-W$^}U1>JNq!wAT}3L_yK)(U(p?d
O<!2iX$K+&L%tZN5fe|%6HVYp+<yNbEafFQw&@4=jFqRR={jg-+>e*ww9`c4^%6(rn>t@aSwtM&PyZSQ(H2tPgD`qV(pK&<DpIr3nct(B3Oqxe;CHgV1~lK|ht+3p-<{m1S?0@Hms3yPa-i^U2vn&a#Ohz=dJY&U
P=07v@}%e(Vkkka4hvH7NHt;GywW$+I(e<K2q`~}397`6xtlzA@j~VdR&Y8tXA@fwEL7zT_ji{%rqLn`ld?-}1MfSzrBW>`rw-0*eoK4U+G#}LD?Yn;MBrsH5X6~%yjkn8*F9CRoxUd-TW7tVRnG;Bs`y8I9+V{&
&GyV;c;XuTao-;OCLk;(ArZ29A{;GQRRZ3Yz>LO_Eqdx&KR(euNyZQ~y=}-Gjxs`4f5)p5vj8!~nZ4AHsU?wd?Cyb^S8wubha10*esB0}Szz93YYZ-0y92SM+DGWXy+}f;#DJqmY)Zp?o5_(^S{aUoxe>qD!MP|x
4B~DBUSb#>>Qv)s-|bmJY_h(Hg9iTkd9%;DS04gjTjpXF$hXk?dOBj5A#*agLwqatftR?JQ~1T>q7*BBz^E_C`8e^jeSDhVvNg*%v8NvIi-vl@mWW?asVKoHp`v~7U?D)b=$F4~AL~DHD5MRvZ&#qoplcIU9EPwG
HL9J@&V^^(0okX^9oi*RHQ4D+wEbtQ<zNtqoDDC`?^y*XY$FO^qnr2UHGm3Zv-<hJ!I*$Qai9onq+VT~LRX3VW82@nK=`t+N3MC5Yy;e6H~n}unWIMZHM=MEI_BkBZi9&}Sy6BXI8X5ntC)Fiu!qPE)Fo+sLgrBw
@nu2>a6sos*#M(V?+@)FOq0kJ=dkATe@WnOIeZ7BPs?+l!G=1*5zD<ou!^WiR+EK%>z-eZlXDC7g1}ZH{7T-h8-UH?lNA;)@bh*!C@M10Fl!*XV9Jike36)fu~FeXJ#~s6GJvDp`?OG4#!E*ws2vD)jKfVHF?;M(
*ooK-R0g?l@TYdR3Pyt11qZy>`}Q7I;2O3*<E=0*IXYGk5@NA^W)OCNr5jo0?Q6hb*WELBFnh~qYZ|lzNr<!WE5Bm{*DoMlSI%;Aw`&#}h9dl|m;Fn7J*$i5lrqWn@`F#l3X__nj8|=`S=c0j-k2UrijqmgODY3|
P&d^js*j?^^%Ps~5^<LdOd!e)K|Yx}tz=12N4x%9G>iA~89GktZ~V!&cXq|%2^8^~713!)r=*pKmGzSl4^UK(n|x!S4T(lL?wvfTwj$L&x;ZVyeT-YHC(0?JtLc#r(k(4-`oif9ltCCiKx2HwXg;FZG*ZW2Oghh0
9E&rN6*I<Tb?L6wiI^AhICY?$LyDm1n&qH~Ve>b7e;R+@Ov$T|GLtM(VXPaNh{|s^EEf9PoSl-sjgr%-gH2O_CHRRmAQa%B^}H%{30+X8ys+vj#8ZlpWBg}w-^slF@`<yYXFIa(@zRft!?%r6RfqLn>8{NeXZ8A|
6tqzmar-X@yNJD~ZMSQRE(~%T#fx-^;*b5e?aR-`{UpN}w|9ZO(~h3<c)jMVRwl4NJo_U7x@7lu+!iPLn2PGS%p?9@1GK7}GdQJLH!!qBEpAmn(xGcZf*p2r!H(M2WY#QpB0q+O;PIg8Gc#>cJ!@lJ_23Nnz!jT4
&CI?kW6EAL6%)uciy()o!Tm+@%g59o7-~In#d~r~I758YE*PmoA6lj-^<0nZ)t3m1<H-<Pj7LF_?F8hD{sqQSZn|-s#eM0#jC@Q`(b7@I^1W`A>j!tPzu=t%;~Z+GJlFuw0R*d{J71`oNLT>3$v+9Olt`^~uEUMF
03edYO@-yFM9ZASX!IJ7f=omG`jljRMZ<yO#<_pvL!JY5NY8Ck>6YaZ(WV+t>r~VB^gN=0G>qBK_*(tggOF7cJC6-ga9y5B=2@X5l3^8DGB)SaWu^#8b_~wky|~u@6lyQp0wZhFa7NryZxZ6qtQyPxsQQNI{O|v<
EKc!)-C`)qiOMzO8KMwMa582~D|}m6Um?iGAuk(~y#_|}-}3J#^48336lv*FBgrY5i3a_S{?}J~>63$N^5D-BFAU*%$j%Zk*Pl`qI|>zji8c)<sb<@Brx&2_WWte%VyOjG{C<_G)g;SR0Q3VSN!s$+mD2SP<wNBi
uk63HWk*7e<q}&yBqJE%Ft??q&n}F780IZzQ<_IeO}-90xdtM`FcR_OqGpaVdR0_!Oocf5szB*Cyz3>2SV`xy>ck(8R{NgR&lyVBx3~UVLG<Xl5W-p}t3H1A0kECym|`aWf#^LuW)eAv(K}kR>)rLtf^QBG?}6OB
yspQ!RNIhu@jwU;X2sZ$wnD}AlSO8$@ub|<RN$Os4oy4`U|h?G;UcThlsCl@kRj|Nmbx#J%)k3>+!6oBfrk-mA}i=_D%o4k8nPT2y8~A~s@=xAFZbLO$JhUlXo~cw%I#?VS$M<L%+n`@8o%TzJq;U*QW6wdeFUa@
a7|Xn=747jem#H44ZZ#2M5ottCTmue_j6YouffkP(~hJDzN2PF*e^XE(8nL>0&_hIk@@cn+Wcu0t<-NB25<T=(oZ?x1{G8GX!VB<|6uBZMuQ%QoM2xZzITDI%w|N+Lbsnr)7J|WT2AcT@qv9W1K<M|aRW+{il^^n
9GXiRcC=Q`ld}W+?wV|6GFc2f*66iW!mJ#XLODw_&<(DousIK}r!b@MEeFVzelp3gEw)|$=J>Le7=#1k><oW7oUpF8y4!P)>aQF5$h-rt^<bqL(f1-vF!oXko2x`b+WaUy^)>j*_8D5*G{9&j?~Uusn|?V-IHkWp
D%>KiDrJYQyR=O%1({!(A&UmQk<}wXsa8FRmz_1&CL0ipd-@-)o0J#dkr!HJ;J!Neojq|ZzVi+3y?&cj4yi55jUFGmHHC=)um7Vj&eE0|dGBWlHdb}bPc@~1X&)Y#L$-2P*}e-ef_1eHz(05yb<@p8u1zpLaD?$f
f@yQS>4@BBPB>SHJ5*^quvNZ#Z6G4-#yIT`ggttw#A2Gf4f9OEVh>D4{QkNEP~-oZQf_dYwIIQ>snX?eM1wuzrW@Qk*{kD%uX9|hFiFne_8a=&c1o$4>;HyO2sEah1-$&o@d>yn;l<igy67~!si@5#0L0ARHRFO~
&ZKPz1gHrqJbRCc9WZ19rN>>s-G=`iLSG<~iP?ow(xv?uz8a8esHQyx(wVC2sV=9hKDrlA^s}=KiHh6-K_b?#O^jT2+{79|%T0R^^42H-Q$ty|?G9@EeIXaw#>&)8560)on?H5viTtJgUKM(<S0}-wA=T7_PHO?H
L!mFNY2eq`G{>iC+1IxiG^XU_C}X%^*AbbsuZNfzoD)jGq;O)-rJ+Wj^_q!?RM=578)WvN65Mb~98Pg`Pt(105n5lUXo~KXNzcSF!B-+Bs_JDM$d_hbIs7ZfkZL-paqc&wSzrrVZU7q)+!gq{&L@d{n>XuBKRkg5
&*SBufGZ$Iu6?hfZYDWg!m0Pw)ekt<+{1O5I0Gl~5h6?L{tR@?oJpDV&9?Bn^2f(0NgfwmsC#%2IV>Y&%m*OVVeHo*G?z??V`IylQ;<;cotT_p6g_J?JxdU{MS~#P2<f(SsLN5y5?drX9k(m^%{W*E%qcHu&@Ui;
)9fbocybV<q%hnH*ylYs4{IOr7m<vE>sEjB+~q1Sq-6LpKHlGNx)=`}#r8?~c;Xs~kv2Xugpm0Sp%CYGfdrZ|1LJ~wD02GEEV&SGtTOwg`pZd({Mzlbc&*lMR>D024eQ13T(oLLYIxV1JvAT_Bf34Xzi$7sCBGR0
QCIS>?k}zw$YwK4svS)t((^BouXL*UP&P|q06b~bD-6C32He**5tl9kvz0Akmydop+fQ2Ff@HZ2ZZ~uW2zu@quBn?uA6;YFQAFfK$B6y0@0IawM*Ts5w?({@0gA*i1Z(tLHM#?)Rp&5>%Q)B{VIpJZ$_0xtXs621
xfe^;VWZ$~V;C08N?F0$n@*WA)#zie^f+ZQqK<|_lh1{ZVJT1)+Wr|!@cYe1?r-~(WjH9Jl{qL3ubjfF4&frF725m?>BY4)XhK@CF$YwtuAAUwh9WLX@`tdqqp*UMHHJJAzgW}avETUihs6uMfi#bYF#cpc1)|3+
TI|>!?mD)we_O2DEgsoex$W{|v|WZk14HLxoe`66gR+n=(FZpZSIW4tb3lu%5i+6CLs@M}MsqH8iFT0%w%n(&=?)=G_x5g11Cz8VD<3JT>&!A^u6qp^G1czRt&`mt_|cskhL)qT&VLq@5GQ5zo=F%PLBF*s%I2%y
55x_Lz)~lFnxrvCUlR*CI4V)B<)L<=c?cf-p?T~VrM&eO?y$lJRi_1CR$ZMp15`87v(}4+_Zp`b&)JaxH^b&YS2f>hD1E!TI1Pxx;r68t`vf_gbb<YSf5o^g?;6_S*Qv+TSJplGvR=1S8S_C7^~j9en1br?%+Aev
_1PW$sU1bu2{;RG(%3~t88doKg4zHJsOBf|Vt+Z-aa|QEYE|h0B!TlwJ0bUpkcgWG^xQan@My?Pxgat@Rzd7T-V^qe4mNF`>|bMoS@#Tez|fUUa|Z&ogf#mu9suU9CuP+TFY3I+BSL5@Q5inFCCYC9&Y24evMI*3
hW;9P(w-khoRB)2grnenZ(@6dCxFD!eZ17}^F@C(dZ|fgRL#s~OCgg*Q<oDJxTy&bT{&7JR~EBFG5%!vbIR%|Q2&b|F&B-YKA6V1Xu{SsxACo64o3!#*&g^w1PfSY!N)&(&g-2EhWT1=T3MqW&775?DJM6bw!(eJ
w})#L-sClnFWnbAwM$dd1`v`etUZm|@>3e@tc_~mB4F&+jV2r{v=^Qg7liJcX<XbxyoF{HT|m9>X|w)G?SQtl)m5G%pH)mae;DheB6z~~$fbw9IT#K!{p+^^Y!!N6tPxXmZTb>lJ0eT70h7I~>e!{eme?@nXr^U1
Yrtu3iWnzfsdjr$=6peL5JQb9k3x(a2uC7D%9aiVPOA{f8Ux*K18E1B6Vg<63+Ghm9?FShh41*ra)~(r$Rx^i4|gLm|Kptlc_2%f-PmSzbkNkofm!p_SV<Z|o@o&_*w^bk)jU#R`{%Jt_Y0Eng5w&71s9&BeSFJ?
`gNV~q9|7!1)r~2&VHzZs%Sy`NJY_deU=CbPjT-o)m?~G_%dk$gJ`OU>K(W68K1lYwIpF&tJr2QN-E_X!f^AfqzE0XcP5gmDMtQ@P-$cPQK&8B(Mnx6Dw)tG^g3O9?~N?H+z_?P`P+!Y^1$;*d$qDMJarrlzE69I
G(}sayE2P7eh~&jen@Qd>yVUY9&>+9J&@*bd_bVeQZhrW?fuoO?C*XP%w9n%ep7eQz>(h-`=ccR>4RkXTlh+EB))m={09ewwYsJ!u|+$?1E+18`l6I3fv#&ldym=ua_fzd_Nd_T{PgY+#$lY_%>|J$Hh_C$SCZby
7VQis_F}PRDA%)<xIMQO9-2`4SjXb@+2#bN^WyNyfmfvIYu5Cd(TKYVk7=5?yR=^jQq$`cOaTQl@{_+9-ihK-BTPX%d-4A9I=Mv=OfD14PaIsO`O<aSIyBljuWS#y7zqbT+Fc%bt_Q`X5Q1k^j(#sYG&Cv-Db%;5
M&pXq8rM{{!F<aZ8^6|CxYtP4E^ayYx9hlWGa{kEcPBcQ7Fu#q-dNJ?6!A677W}2$2Hbl=6%7IHL?ua)m~ptRZ8}^-d;T?t+f%NrWo>Y>JO7}oroVT@!f(oO(We@m*ExsE?K5&m%66AQfC?_z!)ITm3Kb6QL2G!P
ytuEQ-*Q{V#{W0oK*TM>A+WZdugHf4qy`uf<yS(kjnHO6p2mbb+puvkdH0EuQmjubfP44ukP7!9O@w83@*w_m$*DQXTN(0rS*f=XZSqaDGphs^6NrFtF`bW8svk4hCCj`;<NAqq5!}7h%FRJ(I!wjVt^|7RWPzpe
VBp%xSU*1B@a2sC04i`jT!p+2?sKm0R^grh+YmH{!D)+BSsF7F=6vhF_hiUDl-&eBnNiy~osJyB*_IN0&2!LEP93>K;<i68FxNI7G9eXdixat+#7;uY+0wMeKjgD%QxJ_jkwtq7XMBfiymj?{8{Jj~QzG;N@%0Vw
>yzutzd?y8Axrl{o&*9dxOim7uA>>!ymjYvPsDBy>;VbcxSS)8#XY=$*6SY)K<e(Uz)m<6Et}9zV9XpG#xtj2hACWq=L@OFb0nssx2cD1y~mjU0w-7Fl1Vw++HZY)P?*>3PPFM}%&&vpjK5Hvm~kwz<^$nSlAcf9
l5XSas<Ss?<kNrhyR+~5d}nNCOrx#5+fQWOgGH9KqFpLOsT#iNSWFjZq>pu5t->3O+I}c8G5Eo33SvUwpB@WoJWpyoLEs^miP~l`OTWHZl>^u!aKRSDk)`l4<;Vx(On_h&=0MEJ`X%N4D#8oO5p$_>Swkuu<>hAe
<P4Lz_lm)KOZrJWS7a&*OWlE5Nxw|cb7s1A<HzpF^M{D0%>4ThrjRh0z6Y<Y#X)8GrFQ^M*BF8@R6AABwYSyY%MDZQ-th_TX;hM51zIl<sCFq3AtBl#XOI!OVdL-x$}QpiV(S#Fq9YtZYm&GC%4nqNmrDT0O{`%#
;z*8?qqn(%HF~e~p*Mi{;AEak0RR($1}+FdX{vK%)E@gXFxHkKMAZIo3|_U4a>+4f??)+*n_!+oC!1e=AU+}=pn=^C<(}W5WG`GL!k(wy{hqkGhR+hTnoUDq*oEE<4zTMcOrYt1q9AVj?_iKt%uw_$p+}yrGo_{I
j*urD*tu={aTC9CpZ!OW8~B%ffSMAK+2O?fe?y=;n$lZiRSw%qaKTO?x}VuXfQl<GGzl3mbii^hEudw><b4hmu7u)8X8dw|_*kbXyEK0ObZ&W%7-;;$8{V0yTx>)ro}rFa^B8BoOm1pQYfd3S;5^HTlMQ=c|B^{-
!0p6%X?vy$y&y|i#JeHid@o7ez=4Z48S&#~<+YU;y?al79%{CA@t|@Si+V2FJ=?1J!oGgiJy+A$XDqLm_32c*svH(w(<hoUO6+)hF~X_@%!2-k755wRD1%;1N0NwLwMaPh5GOj5-3ms(Vs(bBGNdx1$9@o%-b~B7
mawar&Mi-58_r>dM{^HLgX_Tau?2;xKqTqfD3<GND|Yb9GxS@(7&+|Sl*5frZacuAzqSkh=phKba~!9%tX+>s@uuUhTK3X5dC3>Pz1aDw#GklGJJ7dPW0Z<kRR~$S{b}3m9)hGptu0m4ng}M5QtRbek@dtv;J!VS
hPCkP*M<p<USIRX&w@fvM_oIwXB^wG6)Dvb6MJW;a5+~w$5|e;<=-e_mpS}PUi>_@Mr3eBvdcvUk1lLjYf{Yej<gHw`tPC5yGw-vyM(r7ep<Pr{3F_p_Hv&;?roZH-5{=vO>UbMv1qLK{Q5f&F!tcMYjJ1nRR%+;
4XH+Tr~=jn=%%uq#ZY!)f4hJY7*roJpXg1p&Ylw*KizO1(LjDCe4nUwY=I-~CbmIwM>tZcIGNqeTD`n~d>GOZ-ChZ6;(>#?2MWj$BCS{3b&{dXW*SfHo+ANjdb^x!_fGM@GMX$=SUqP+bmwlwRq1lG?eE<>jr<9q
3SSrZ$|W~5w62cLk2Yv?>CqpWk>Zo*){i&wfsI@_X4B|-MyP)MZry^Md1pbnGH`H(SO9T<gMv(Xqm$u5*4+AYrdWf5^@{=kr6M3pn$iRm$*7D0KK}lV6)+<zY5{XDo}@v45H1qAa$EZ1jB0f`V$jOF!rkZ6pH*jE
Dai9BZGxjL0Mam}!t~&uS`}WY3*g<*gJL<tS{D|Zdf>+05RTru%Bc^%<bqj&OH=$AjEkCxMn6-WD9JQDaZ@ennMv^f)fJ1;8+U!CpW^4cCp|l<_YwEan9Zo=oW+ZCU!8f7Cjj>I_WKKMcv0Y2%@AR@cmKkB<!!+!
7=zzCtS=C`q1OXpl?k3t|30802#B85bQfvp0kv;X(0nU^nt6$y1wsf2uYXkc&ei!m{lmZ)<7-R2|D36t18s*~_&Caw*Vx!L@2RNzVx)W_?NHa=VbVc4sB_=LaL7GHlu&L{>d150v6V09ESI!F2j2b3LqH(kwQFlN
EosLt09#_jY&TyKU2A5#N>Hpmz?Qe*X3qgV$988#s&V@G4SWJFTCA|oX3uH0@8~K8DekK{X8Ut1y^3sFqNUiTWpG#G3h!FAlZvG7xDDnNW8zH9ELIf}doO8D9J#1o6dNJNz#66T1Y^ITfXSWG0vV>IGYk<-%M5r{
P2L0>=OF$`Y&`3erJqrt-n#s*t0X|-rj1Dl-v|uaah7HA@mHv#+W$DY%F20HiEeL(J~>RFBe{xHpw6U{8;JD9^RP)lCf6rnivC^Bx07G<tG}l{&yQ?8Az^|m1Saxv<k&gLwI|jTD~g9?jL$l?&zzL`^YW62)`MCA
i8NCpyU4S%7<}6&Yi<>e8mDjjd;5!rM!d9OYxUrF@Ls$)6HFpzc<Hf>o3D6W>_aHBip`bh`iNy6wjI=Tu2TsW>wA3N9cj%((NlVkl2wV!i1DADzAoBj{wk46pHE86R4=h$N%r8qn=)wB{Whno5uYy5qx~&;DIzL>
(tC+YXV|3ayN{&XPSQ#r5Oa=B8riZ`bBR%B{ZxJ3I&hYkR<sx3M%4ZgVBDCqlZ~s-E<UFu8#EgJZBIO0`-Z^P5EBGNm~XV~w;0er8&z|#8QVE$Ywf_S$z44eUN~A5be<UB&9X~;j4?Ky?c4i=2t;?MjQ>z5vd3w4
YPu^LG$9cbXEy(V?x6F=wBu7!S^*O$Aq;M@>Uv?nDf>Yo&LHC#Dyl%`g07!B8NRRN<RC5E^--|5E~6-Q1XviEs&eqG$kRdAy=GcKJGs8<R$mmajD@YnKrLx5F<$qK%i6qZ%X_}2zFRk1-W*-fJSl?^-q`9}W&%n5
K5BvVHp+2|f+GrvBf!CWgO<F;W<XGAb0M?Q1$?A^en!VPXPS^k11TDElare`4sOnO=VEB7AoLQad%!3v#>WyoMul*3xGrErT@ySS@k6+cl}~%EhsM<YQuF=aAC@falfrKJ-NUv)K3JtP%d*`rmRk%h(&ML$(y!e%
(#e}=2zekX=6s+s36QJ~N<I4`LH_z_ywh5#?QD+Qk7ODw;?H3M*8gtQ-I*=HB*wxLNtkRU9Tp5@0(^3A6tW`^+q`RmKxArgB_-*UDFHx-`q2nwB!Bf@$flD~)@8+Qht%3jjUaV{YmIM6SYgKPfq}Y6c9*V;6AWPn
a22l6j5-Vm3HSoED<Ridg=G>{<~U#he3^0#(ea_9cB`SWpN4&gh=+J9NCS<<q~RFL3{Mub3e4hG*qjo<1wre|Cb#r#kIo_&Irf>QO%8^#IQ{-gBR}%Xcx1h-x6>wgH_Q3>9EWDHC8~tfiDjIVv>|IPTgpsKff0#T
8M;?a!ISe?6Kg<(9TjOSpW@l3oV`AF7cN<@$ZUJ;xImdRQy>gE#jbDPg}n^&@-d1=EY)?wj5fz+N`-QnhxGSFSc%v5f<1`=&RP~`p%lvN+dqTo8L!U;ogelMghAPVCqf~bs~>|76=v@l<Dg32ac7S$7Ho6z(D_|q
=5-AG2_@|i_nG|O5V`}Ws=!D2&Yq*1ahx%7>Y}~{thTkw;Y)niff2Xdan^+y$>5b9l&bCEdLHux<FwTd>RlTqtY5J)C`KCV3wxDMQxdqHBfdD`zV7BwhIy8$zQqe%OQ6I@Byw&>t-%VTvesdmf{{<E=CJP2^hz>P
PBI%kvof)8vpxOoQXqK4H~CWn;k2VKy5KG{DvtiglP~FU%#c&z#8OELTHH<{=DnrjMv5Xx;>@h(zs}6-)jgee#T%_i7!X{QFmCiryEZIn-3`hsX*wf8BIEtu0#ZE!4Krd!h&j6N?7_?`&}y1e;S$@^dgDr#A)z}X
=zXke9VPLs!z!IQEo(k*D4*~N)2Ytr>{SY}Xq2t*#2}%u(v={9k^<r(!e?;<7h&lL?oPfiW@xQ*ecfD6;!A<-)2l;HzKqPy%@d&1828B|iVHJaTi{bon6~C=n5uc~^%YDXA=has7%}&3;FhJcTzBS=EBd}Zz2~8z
h<L1tqRe7%LKw#U2fp1Whf4Qw9^OjC)|G>0B`f&tCnMes-*p@orcGRKj^nnBNt)_&TBs6l(7NElG<OpxD4H6_O=J}Lm9h{~UO_>m3Y?Yl$uyQ`X*hMAnNUG&v|x)II%>_zD+lK`c<fzIS+tRu9=oJYD*q?svfe)$
A`mzJdb7xxt||FEJfPfu5TV8(QJ_VGcUws>V?Ff>J}$-{)85Ku8@i8qqO>YN5}(1E1o)+$3r9FTs2H4>9RpL_q_;uI2p}Fv$lE_nQ(|@Wi?jcJ_wG^{F5ypur<jo}&xR4)iWQ{0sQV>W6>3F;)@Mx=m@Sfyh43I5
P3GOl3y?e^V3n^m4!{tO<rqdUX0$7Kt9@^pG3$aGPiBnXorW&4F*R-A;#dhhI}MTeq`0_^FC#5HgFT}8xK{uKFY)vN?xxt{vmI~@yG!9BvJ^e3nexa2UMner$a-$+)IU}_MBXfq-XcDe$b5H4cj@o3l&_t{uMlnJ
-vKu>xzCo8i0CPnFkzacp3w_csO~LF`@0hK{irj^vfdBPW{PDytCKHjv^iPD(Zb^_RXijN9H`a5{Rg8^X>ER7UtxGcE3)rTC)nfP<0QdE?o}?_ZOFtH5w<zePE5!>7YrdQk<r!|u`_RYA&dMGXsTP$Xa8wP3>oxE
jjvb~pu=g^^uT=?@5>*rd{W45YC=w|t&eu#uYEOprO4%bbRdkJk6&UVwQj3B)}rbBw#64}ozULTDT##AvZi*;#M5OX9`Eak2d2B@?%imqLkenzUw*h6Wh+({mNg$vO1Tm>V*K3u0t%nhewBN0?B?+TWru%rRS?T<
p>$%qK`=8@P{WSAhvy$TtfqvVr85Sh;}gM3_pS56mzEi1(zI4<n+aH?1*LW1>&upb8Bno+b@62eqQNh!QLaIITCph{YUdh-L70^eP$EV^<K<PJ1yd_BoF!}*Ulc!x6Y6jNp0TQ(na03fyCqYP9(YtA(f!=v;c=Y&
{%=pn`$TMaluo`z%RYg$-)=Gm*;_s(rB4zXodUm%v|-C1oyma@m%|gaz9p!Z3aGrQvj2!0EPTC-^c^_pMRfp7Ncips)G<#ot$!c6lF~{x*Qa!A>MEIDy{C@JZOZrYU}_TGd4+O@4+|B=nNjHR#-#XB4;oRvbe_5r
;Zx>W3=6C@bd+q{Fwh&bE!@@KA+;Yb8tX)a&`OXtCWnBUFBUlA1rKX|^Q%CUOgwU2Sw{x+u7%uGCKCfKb_Te~h0tp|)MEer7p*mx2Ve9zb>2F~M$sQ?@YE90({2m&^k0HCg_x1(lir9NTt)G2uDmggQZxZ&C<|Yp
gvxM+zMbY^NSmI2bydE2u(}pisOE^G13JvZ^%GjHd7ozL0ND^JD9v(XyetA}EXFPU{)PTU;1&b9-y(Sgvd#^pbI0WuCqQUt_A>)V+$xFL>>7jAz0N}~=G+HNSS!(R%65Z3<|@-oP0Z@N^$W$yvz7&&a>jAJ!iuM>
DGEg6^ERg2_2#?xn-Y4MNf8tfdN5CM^h3IrnZJkvqNcRX!GGn3t8rWKzjd1VyFjofu#!9CJz>~7Sns-it*e?3grleB5BqR8{L9|oN_i<$A}ht=y@~izYs%yV&v1vrOcp{XsN<FjXrU}8^1mxyF^{1s_(kX%b4>EC
nogoVwGQO0w7WAdk&B<l7f#hD2G{yl7$~|sqo`Gf^bwoVy1Ob?v=9ls2vASzNhM?r<!AEL?~X#Pg0cJFbjP8@q)M%Igtup?G0BO8l@O+9f0~ULYgaqSKuLNUAcwK3UV3SquXVAwus}Z7$#eX9Mg(|MnmNMRW%|z=
%DyCdo8?17Xr*2eiCIPA%=<?u_nou%AdvK6*HYH($-dzU58~0faIOy#0Zh+Wvns8ZBIWvg!BE+ny^IDTBtJ#FCxw;x5>@hrWSSSLpGd%qP$-VOXN{A6&}lQScr!oo>AR#nP0(?HB~}NcJV;|9c{iic#=C&n@|CYg
?e+5%q|5H$YWE}KvYq^AS=*hx;J8Z>k3Gz`Q2h2*;VlhS_aSp_ul0o7LF@d>YYob4?E7$Y7KHb^uqFHp?|kIgN<cH#hc6$E*vaw0b1ZM3j;|5lJ4d9~*ghczYz=%2J6<=41S3<kj*xlR7GcSss;+g@fiBrX$2qb?
h@&lEA%-Q^;RLX5?dd)4&*i-Z!JiNA3iWglP7+-Kas_-Ay_*|#D5?&%|Axg9`8Oh)IJz`ST_J9xW^QJQRE#PfT!IbPYV;&;zN`6)TnY`;?g7-T)-ww70ORnLjGROs|05AeZz@<z()|iECEu#QMNxp+Al@Bm1}0OG
O_9dlxoLt`B=Ag7s)_r~dc>LHpS<Ly0L{Q+eU1`Ko(fub*I(bI?@+2^$Yu!J_Ii@NH!9z5Rsk~=-OTUyCA;}4$v5Z$r<Ia=^}N^+ACb7qHzK@psbq@tP5kfYH4+lF;_hKn$a=1E0sp{Q+$@c)h-HTWFznmsxW*jp
EnrMj<!AN=u`c$aLR#0eA7OVMQAKsV{n>tS_vKL$u3l3UaiVTy8+#!)X`#%ipnnf{uo~#-{T*e_?}Un=4GdZ7Ok6Xr1=}Xbt$?h$V&AV{#9?|R>^9<KTUQSQy=dW*PtvR$iTiQM=0nkeH+O&&olcheCCQ9gJ<mBW
C)x!_oY_R@=^}?G)eYfxh{a+`o^b)WsapeH*s!=JxTFCa>GR%~4i#5@%gwUbZwET{D%xY04iXo`Ccx5ejeJ}s7k1%UzFs!XE<5;qt2(aJhtQ&&!~$~%(gmUGlX&dOGe1NMM8FV|tOecp>yw|ix0W&C)zyJ>1#k|9
v5LqUm&^^0plUUki&0jp(zS92i2Qy~37{n%j}3x{RI7ZwRa_Zt28W+PO1v1(nQ-iUF*5oQ#QC!10-2Y4WmCCM&f+uRWX2dOvb$kUY3lj|v^#LK4!zkrV$-h8Lq%nA^cHzm5c?2fMXsy2wWcJVs{_Qo_?19epm*oP
1-t`Fcu~?k(*N)c-Et37a$3#xpzZMzDjfl6JHC1O&ad$Vv_C4&xwG-hIqoZzrS_umU($>R=?W3VnFn@5^09)wAVaYzD{T`mv%46>O!4Cqn#xn52&D;7X!R$V9I!~xIAj6)+v3b)7+4jw#i~#;PN7SH!|628bfBT*
<ws8p3;R&L_O*jIM&A26&vTg{eOf@@)d2pAf85eI##cXnrVAf$#X@BwDK|=}WU=jJ(F|2@V(k5)2qAN9oOp+SF$7g^jOaseIvNRZLS%*TPYu4v%?*B2_wF;bMd2E8%%YT@BNGO7D|M-Z%cpeKCM-O#s-;vKU!cEU
v5d^&T?aztRN0iS@xe~-2|dSAJiXb-gKEze3M=wmdYfH_Mngte<Vx-w0BHIgEiVHH<H>u~ON6PiAQRb20_%G~d)u$E*qR_H(8vF0<bn#Pl#j0RbRX_tp6Rl|ygicx)*mgJ1dYm{g}+E~@#TxvB?uyA6F|aY0>f9y
Tb=}GXF{S{P&``{mMUX1Fw|=IZ!H-fIqnvrVQM$fk@OYKzWpE&|JKs(FA{YYMGz(REbH%&B_3S%ZX!AuS$y?!jLm^pLl{g5q~6rp@O&D-nhl0kSOKPCDIZF*cd-I-hgdD%)-!Q9w<d#aO1wQ6scnY1W?ci)$D;G&
=U@PLl?@#rs+;jMIpP&pFJ>_i^m(zhjNl(H-uv&6a_s<9CE&^<S`$?{C_21a9l-to01M7!1OY29QPY$qr;@!Bs0?lr%4c$&ZhWwsw|^xav<A4IG!AFjc3zB&Y>%wA04K{!o;~oR((&BroZ5bw61hSyYPB=+<?B|e
EB&_<mdDxsoyk+50?8$PMD5%?7JC!nfh?c$P=(`|Y=U0zp;5RMed&hR@AU|M?^`-OzK7#=Uq@#9z01A~^|5U)zo)W_tMxc`Yo__yZuJ`RXx-2w3XCuEk2rG2k@6PH+ghoC)s$@cU>rRzpURg@4(Of;`=6PG4H-AA
b&D+vU7GKH4oV>|tc!2TKtff~MJKo2h6;O3L80R|$uKyuPDX^^Bd+JLKY_orX-r$~mTjIpC%pRp$IOssfw3uYQw_PPkEkl>5o11|75HZoaR=fpk6wF~Z&R@p6HOx#&2r-F{v>wHiULZ--#on2fy%CWo+v1V3POKn
)5>&q>ole>CbLuii6Nhki_nV>k6le{Z<m#mxKWCD_HFmQy*WD}ywHpABYkaFrjf9#`h)KN6ixXgA8X)plV1vd5J_ri^9%sCVJ%U{LY4z{!Lh{+hMKCinkS4C{CFVY(F{unVs#zWLXi0|R2;$m=FaBKmd8?-8x?Bl
Kh@fQFQ*G2e>LzFUnU`2Q(^JPP>Ell9H=V7pz7uYQFhDBxIFBHm^;ks#IfhqE7)$eu@Oh)D@EVS#G`C%(RquvJD-{W5BtDgV!Gf2=APa^uF*m9*_UNf@GHy}HzNx6&Rnym!XA8FxJsy-sW&p}fLUMr9gl3J-H#M%
&$b@#*o7-NgM1`{`Mt4T7jx4Sm&)oQ?*w^|G_x&lkv3|$_y%(4bN=!Xi%8PNM<#!8x12_T_Ty!HfkhVJBkWUh^Q%v#?qOeOytT|pq7)Eq8leASL4=TElkBYzZ5(3wQsm-JOs-mFn9JCXX?>Zqc$=KKY`_LzuLodE
5ontUcufBOFkgE|am)pwoCdCCZ4&3>;Ah%2F-C2I<COqv$5;-s#d};RQjDYy(lSxL>W20Mi}82MVS$LgZS&agUA~ootNw^=&wqHqs3y~p`qZO$bz8=nNt}LuF$o?yyGtrxVH$m6XmQg*DWjxEK-JIk#wCd{=PF-_
M{DCXkBNmrXDV9<q}!DV_FR@?RSl<ZrxbE|qyDXroje78#F22u;2QK;Oc@s0QO~kD7f+}g=@~jlQZv`SxM!oXEQ5}8;H&E}6j`FP&rVpqsMzvf3+DFioY(a%LQA{XdPP4PUa=nKpHP1<FcVh$Sjc3cHQ{^2pEej-
ZFPQHs(#D6SjRO_fQyQJ>z3H@X$<V=8f=%U4aw9nN|R4iIYO;8-c5v`QriX}c@|0vy__xna}-8s$43M|(RC>O7iP(K@t-Sb)eU^0McRiKxdi-1f0XA-h}ULe1C1t6aswn=?&J^IIQeZr=SfWQ@VK4jm^Q}p#6W+V
&RxyL`S&@$^OLHRdyHOPt&UQx%^|tnKN4euKwfdPD@q?xKeA2|mZq!L#OP(vGnAl}D&B1~F(K!M<=asi#=#)Qo_HydfMId8OqB`a6ugY4p42Fvu)E8bq4uGRs&$%esAKc((;CmWv?7UStl5q>mUyO_)p*9D<cux5
Hk5tbc#V=9S|aLl@7W8XrV;WI&!2|*wq@>kdIvEc>tZ&Us!w|J=5VSvK>{1xcc??(PZb)Y70V%M3zOdUN)~g<Hbzf`QY7Hxn!q~z?%-UaYNVThIyPd!XAaFg1!#E(6S@^Ih&dw<kjN3)ZvdS^o-r(Oj#Z?1h>o@X
lebJqhv}w}T3KW`v;+IosG{~`a$m-R(h@9A`gzIVbpxm>R<T#z)*hAG$N|BGZBLz~*1+oBjz)nlA`m<RWh+>5!`HBS2zokmNr-pe94x)c__jMOQ8rR$pDhT*`xGeW!vH~~*FWO}?~~z*CA1Q}jbJL?!#(~q#2BpO
=2<sBOqQr}5~Ck8b%nTto;Z5jrR7?pF4oILSXu*zKA^|Zr_NQ7A$7Foou3u-Ykghc{;$#ilPi{MkynOhXmD_b!hD!9fcdc6!?EM(Yf@!w;BU_XG(5Iu!Lr4b@Sh7?VIa!F)-)_al+Gif+mdOw=yVzSZGhfxm&n*&
_P3<6@oGwcucCv(4dT{B(u)?*xL<3`G?V#b+)ZJr3vA*1H3C0C0NVqdRGN@5yI@jv-Ui|pdJQ(IsqJ;^vq+ok>_wybJz8VESZ40(z_ipLMg}k!_sHcew$qS-S!LRCAvOMur2yw2&(R|NtR&_2g|rc{_`vNH99zs2
@C$myUC{w<j<`>l9NtQ)vxSzco?#fs9$0GBYHlW0(vG4Cc&}mGWymb=`<|I1O#-BUY$yUun8U^)h{aG(?4s)|kLzP^)A?e_^hI0zOE~dU5kMS(7F?Y{q2bkZ=NK3C9~<s%cLipaa%X-BNDZ+rx_rn{cs0DjUZ}gt
YNA3%8Vxo&<=@4cUzwJ2T#m2qYIrYxNDC_;-}b015Lkr!IShk~Nj^4t+oPjwfLd<?Rh49s;P3gxiL1`VRe=6Ei=qwh{>18m#)CqmM+6rSDydQBPJB>RtJ*+~TeGN>$#bX9#+&5DAKcDyLh=3%)bz^<R5Z_o%d@MR
6#HCEQvW-yQ@P02<eeFPAce^$gpHlfMvAcWvP-H8hK`j!pM31&KvM_9m6df8_K=WiY{nsOp^0=GZ^G2}g$E2={|BtpKAGkjpSb%Op*z3@+g_+1291Ttop+0AStEqr-odn*+3^CrSkWZE^!ku5svrs9B^TtI`KI@=
c$LArqXhlizW{TI#PSC~1eeoA2iOWkYYYQocMG*XvAyODm^?90T6Fyxw_aci$~Y9hkvSz55>n2V6>7onL|b(S8Ra@L=CxvkH_IEAba`1w@)CSAn^i58wn?mj2d|ij@64`a?xBrRi35{LI-I5_EFEWbo{pIv*)_FF
;ZdYYo<LghqVe)@L1P8Xgc{}VNd2V7?8xm6u4Yjk=2iz&8}nLdlKc*tdnz>J>3n-$*<L(}-=JBPhMeI&{!Tg9?j|fX+f6WotbQExpl){@^jayR*7@!|;Y~p<&o=$cXDZ$yLyQ81*ARhAyAG`Jx3N!Q)^<{a-o7$=
7}oGJ8&=z}DI4*GKu;sKyHB@odI;Rhxg!mdpw?_EM)yTjt+FM9EeR$o#iFyN^}QA`iv31HVND4B&Y{Iw-g){^c>9S=hFC4gDOZ8;H!iWi2zGjC!&I{3ubQr~BlAS`IIZ_}o?)Fi{GO=<uu2G}HNKq(QM?Ftpj5T^
pP(?oh3F34i=Vl1)uGq#O_Iq4Yb&~u-tpr_>b7sTi{GpqJhjMgOmrg8`&nuPYz@!UHjh9c#NRz5%V=3evi&&I6c|c{w~M3D|Jg#H8(TslVFzq(3Vg`0CCpar^%&e3GpG1988g4f-AH4*Jdlwm^(K^vrvV8WHyyAN
C+THeZ&zxd%lvH;nA}gVeZ5%B!#spS5EMa?@?_%!e;JN6F;_3bXQyeD@uY&jR;p+Xt#xGn!*{g$XM}VVGZdBbCiqE=ZSO_RQ7==l5Ge<#ij-Aerxukcnm7tYU(5Z^<g=a~+6?^wuHPQQk332$&VyQ7ze&I9dBcEP
du5`D&#B*6v>B?piV{lAE*CqqAe>&cg-k_ZoCWt6207?wN!tG!dy-3__YS>l!MJ_EiW-0fC<e-dEYTo`xlLc3Z88f$XV*#0)X@^wO3S1wcxxrZ7?Oi-)!jLI7WTPd6U?iJg2mUGJS@B`H)!BYY<#>&R{2+KW_t!`
+ZzgG<_7GEq>%dr!QkZ<WB#!)z<Sr@#)H1}#1=SBUtyKRgye1b<>vrSmLB$L-yK|b;02cXDZlMYoVU{#nti6n_OQRj-yKR8+XasZyZ>nv4N~3zij~s`c6u&2B|~0Pal{50hI;EJ@+ONLMn&#m??(ts>G2#+Y&N2b
S^*Q5+?-bn_V6)GZ6@;xsiCwNtw<1JRXE0^F|FOH`WkG(#x|*H`-+J>FhWk(AunHKYQg~50K*2Xr(alNzfAkDVVv|qcx`QyxJx5LS_XEb*k29G%-651fH`dhVU)8A_92|^b1B2M^4)S`PZp_*v`ODu5jR79I$c8~
k>TxyhY2A*PXNBTlIA#9<ENpHcSJ8))4wM+>J_^gl;hXz^ML#EFedJN@tPI1XKavT_s+c{lAFt}ly8LqVv4ToI;m9CtjwKB_KBW+jINU(`l|tb<LOj|Iu(`UaA#`*o}op>W70y|g7i7gG^`Mn{G&%rYVY0uS^hU8
<~Ftnqxi%nR)&+B39?2Sk}Of~<f)GQ8F*$<0>c`R3>{*3MeG)f%DT)&1e5zOgMv&!GX=))Vw7e%E^A{En1|!7nQ^^UR0<4H$!hJ0N<bpfznulWd>F;lt-d?CydM7(>*VE5Wpxd!t2ngBGI-ZvO`uV;X$yfuoJz^j
^0#cwX%BDdR9)Plaw&}#QwL81)#cx?@ZIYDxJTffrszFCMB~Rf{(6f&XD_}l-H9SP_kqsomOg{&@iNsk+_TG2S>(C_?b*7&jBH$$2hUwnxKy|=dmr+U<mOts#Y{K16<VMzP=>eA<W<5}O;{VwXaMmaj=i`~UKS^9
DOHTP@7Lk~9d~jF<SdPGe-cBnkwn~$!qm9|87eVd@?4*ZXMKLT9eu6uStPBMA?tapirf0Sf-SVdWjF&W*BzorXmNGQ2ruJ3%y}?5L5iWBU68x|9}@QhdJZnbtYQ7W33}56aN@-^?o%35l$60(SEXN;sN`?7%@vVj
iYT`@W<{SpUcA$YV0`#{5Wy=$^b%NI)PsU$C_H-e3n;FfK4Ft<>YxcP0+*r1H_*a2c6wp0_j^C+tsUT?LC{h<6qUmYsi8cu_JXbmPwj=IGLg+)5<tCsUT+2RYB$o%i~6al1S<Kb=|SHc-XWw@@1$E;IIxqbpRkFh
-`RqOi3;<foUfVt9?Nl5o8c!kTaxcKf%AM#n<MF`>`reL{&xcm`;#j5O8rJ52>i}O49UFquV-T}>DdfF5??fi(l<?)DTTfbnel(41Q{<3WL6tDQIM54xdeR^6O_i#v8bnF$Pb&v)k}b!+-Vz`U<wx~U==Qx!aTNB
w7y@~A~%Qo<<CZ$v6-%PF7^xOPHs#)=(b9(fZvy{B71_wYfjXb0CwFDg=dA%Ggp)>&9d{fM&Fl<pL!c5LL1|j3~;1gZ9#-o62%OdKK6$MlMkKV{P2$)sJLNqdjfZ!!H?&a--k6Jib8&H4AIr4Os;-`sjBGup?h%;
$U^qdTsvc8ozKjGD|(#-r>rwLvB658JOpl-6Fr_~OZ2u;Kq-gCb^dhd(XZ^Q9;o~dzs@KsnyV#B2=j@~_)~ZANT_rn-ud$6ELPcGIX8oGs)HPLlB>f*1DuchN2dv8(r@bqt5Wf=`CU15T0o=RMjc0d|D*2gGzP9~
gHQ7i&*O5Ww<{@1A4oFqmp|pj5F$qUjX4xmxYIG+ZjF?WCo4iUS7VAg3Z6+-@u}Rc$!gFlF?`_BAlV+@Q`GM;=%$`EhEG&H#{L(eb%xG|<;-1l#Bf4Y<&yvf3)I>2D?&xv;2z0zV0Nkz`zupjz}Mv{$i-j^Q|_=S
R$8&o7^0VKAv1+?zlOY9*Iej*(Z$ijbIJ_f)AHde;w!ts{B!IH$c}QdQmU?t=i(~Hzd2re8(;vUsobA~`VhrFG5hZ>M*QQKqaNN&jF^u59Utw%X{g)+6G1eHziE6#QqA&ESacA;l5^dosOD*0*-Z+GXzq!y=b4MA
fz9>{;W?gAQcoLV6lR4@)`>TPLI;s<_ce?y21l4>*v4rKumaNnIGinn#|%|gjK|ssn|3qBoT>W#X$p^~KR{~I1DH3uS$?;Gp5pCJbbe$XuEaa-QmP_}8q1W?S@hi_32`P$QnPe;RKLhwf{y!qE-|zt?t^87mcu*)
TyNv3GTL4jkovo`Ni>WEEP4&G_^8VXy*?0c36ANH{H^$`UaInPiw1Tb<8HPj0pJ=wZ$e9RJpOHC$Q1v;u;BXyi42V-dPH4gVZu?Feu}f068pKQ{1Ob(jGeK-v_uGdGPH*yl`#E@f%N-Wcfw0(K5WY1ksvz&$Ix>E
a#x<atVzC)SZxKR?Q62zxmS0^+xAg`H&N=ZzE1`rY9rv3cd}~(UxLYb068W$TD<X{KEO#|t4JTK{G&VUF5Ak!Ge1z~woUQ?3<p!Oou*P=)~PFek32N+GDK>%i%Avl2&~Q~=2~Kyy}7lx&>i&O4<ZEe&A={#ydp}u
g+u~HD`qQQQPB|HMCA2rA_)aa<c#Q$QAq3%4K{cOp=^w|DOsQcOur{eGO$h3O3O&rp0Jtwn!eo2pcoYVYo_cfoTF(G?@3{5yG!usIq>QiGh8rLa!_;apED*v30trjK0U-afMM3_WogW#IM3{u0WGmjYZ!C&KO0=w
$S0T(q~9atW0Q&(0vR(Hv574eY9s52Q&4z2WJLLY|6X;~S;5lj6no^wX1k=tN+VsfJRjsbQDHJ{jLJV{eSw(s)t^&$3olJRuGi*P$&H+Ncd4+Ez}9{i=nnz-1@DtH6$+ld-JuorT;20%FV11ocs3HK-&uJtTK>8y
y@}NRGRT4(bg%}IJcgUnP8TCnYD{z>L6#H4XwF=w)0<67CUxS(8~5Bw40GKz=4Bq*1r(~z_+i2;=&xiJasRia%Bc%$kv}bEU3N7dT8g<(1BV&ebR=Qx!T#)+6WAg}FuygR=175HnTjIJz$!cN5Wn=;&C2QUZM(FF
Wev1}$DK<b&@fgy`9ZfD(B=a8Gcd?^6@z6MXF%YALz*BdE3=Tg$2@kp3*zT-3lvyV3FW#Faa;i#{rc`1nK391#?KC|-`*|m9RRWbY@reyd2hj);PSrY+p0)yOlD6w7k1U4`e2+W2M)_B>;G&vALR-JWSgll&lPSa
E7-BGvUi)^KkxnZpY#qnfGw)G87j??tiqbx?j7<corpFzfzfDnr^QrF_CfEuENnu|CU4EVWDq47!%|0BCJwP15+V`>St<D8CK6HwiPw8d8T<v?AGRKY^xL}Y+*v3tB;8I%oz03}iwha;OC`yr_8e*ORb9CwN2X{B
jC}s}xW4!Oo;6zI_&|(7V}YRTcd-JcNX)C8C5_lcjV(-%P`(ibh`dTaSRdl5t;?|By2uaLvLjnSOi~>wg#iR-&#Km_x0-EmB0)Zfb2Dh8qRHd^*L$03S%<H}@#{W;tI>@hZS#XSoj>E)sV@#j(0A_3-u&ke^$A+&
4ucKG!R;9XX&w)DuWBJ+TI?Y}`V}YO+i}S;y1*l_D$?-U_;!~pOs;~RR6asnn<v}QD;I4p{R?_)76ES^y0q*=#nS9!e8Ny#QTfjtWo5XMN*fNjL)n*Gx>n)(^E3=TJ^2MkrV$Iz8qWvu>kiCPw;niP;0<*vX9fm=
7aM4o#2uyWHfsXNiY*+e54j5|;yr$l)_C|wE33`Jg=`SYi9a447lJ8bsfO<g24Uv3PZ{d%k`{Of$|kx+)TcW~U=-L7>6D*6MJ`_s0qTeyLiM~bJZaHl4??@V^?RsZf4RR#xk4G<=>OBpzMR&|K?stDV1c+u%L{|m
_1lQHrv*3bIxKF_IMj_V?|Z{|kBXAy!omOm)3##Z6qfq`00Ebk0^NfK6Iw+KvBYQl0ssI200dcD
"""


def decode_lower():
    """Unpack the signed tests, shell reflections and congruences."""
    raw = memoryview(payload(LOWER))
    def take(n):
        nonlocal raw
        head,raw = raw[:n],raw[n:]
        assert len(head)==n
        return head
    def ints(n,size=8):
        src=np.frombuffer(take(n*size),np.uint8)
        return iter(src.reshape(size,n).T.copy().view('<i'+str(size)).ravel().tolist())

    s=ints(131)
    P,M,n,k,g=(next(s) for _ in range(5))
    desc=[[next(s) for j in range(7)] for i in range(g)]
    assert next(s,None) is None
    xyz,perm=ints(9929,2),ints(9929,2)
    flags=take(3512)
    E=list(map(list,zip(ints(n),ints(n),ints(n))))
    F=list(map(list,zip(ints(k),ints(k),ints(k),ints(k))))
    A=iter(np.frombuffer(take(2160*4),'<i4').tolist())
    Q=ints(2160)
    V=iter(np.unpackbits(np.frombuffer(take(4065),np.uint8)))
    W=ints(2160)
    assert not raw
    # Each rank removes one item from the remaining ordered pool.
    pool=sorted((p for p in product(range(-6,7),repeat=3) if length(p)>=2),
                key=lambda p: sum(x*x for x in p))
    systems=[]
    for m,keep,pin,R,t,nneg,nskip in desc:
        points,indices=pool.copy(),list(range(m))
        order=[points.pop(next(xyz)) for _ in range(m)]
        elim=[indices.pop(next(perm)) for _ in range(m)][::-1]
        neg=int.from_bytes(flags[:nneg],'little')
        omit=int.from_bytes(flags[nneg:nneg+nskip],'little')
        flags=flags[nneg+nskip:]
        tests=[]
        for _ in range(t):
            q=keep^next(Q)
            assert 0<=q<N
            v=sum(int(next(V))<<j for j in bits(q))
            tests.append([next(A),q,v,next(W)])
        systems.append([order,neg,keep,pin,elim,omit,R,tests])
    assert not flags and list(V)==[0]*4
    assert all(next(c,None) is None for c in (xyz,perm,A,Q,W))
    return [P,M,E,F,systems]


def do_lower():
    return verify_lower(decode_lower())


# UPPER CERTIFICATE. A directional Fourier test with local transfer corrections.
import json
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction as F
from math import comb, factorial, lcm, isqrt, prod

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
        for j in range(1, n+1):
            v[j:] = v[j:] + v[j-1:-1]
        return v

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
        for j in range(n,0,-1):
            v[j-1:-1] = v[j-1:-1] + v[j:]
        v = lower(v,second)
        if not reverse:
            v >>= bits
        v *= scale
        for j in range(1,n+1):
            v[j:] = v[j:] + v[j-1:-1]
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
    a = a.reshape(n, -1)
    left = np.empty(a.shape, dtype=a.dtype)
    right = np.empty_like(left)
    batch = max(1, (20000 if p.dtype == object else 180000) // n)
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
    if not mask.any() or mask.sum()*10 > mask.size:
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
        for child in halves(q, axis):
            stack.append((child, level+1))
    return count, depth


def nonnegative(coefficients):
    den = 10**12
    lo = 5*den - isqrt(24*den**2) - 1
    mid = 3*den - isqrt(8*den**2)
    for small, a, b in [(False, lo, mid), (True, mid-1, den)]:
        q = polynomial(coefficients, small)
        assert q.shape == (259,128,65)
        if small:
            check_integral(q, coefficients)
            check_longitudinal(q, coefficients)
        else:
            check_high(q, coefficients)
        q = lower_table(q, a, b, den)
        print("Positive Bernstein boxes and maximum depth", *splits(q, small), flush=True)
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


UPPER = "0.2240085"
RATIO = "1565205303917517/1000000000000000"

# Integral estimates on the two transverse regions.
J1=F(43481,1000000)
Dlo=F(4497919533,10**15)
Dhi=F(4497919534,10**15)
L=F(99,50)
J0=F(13408,1000000)

def check_integral(q,co):
    d=max(j+k for i,j,k in co)
    assert d==128 and q.shape==(259,128,65)
    den=sum(co.values())
    assert den==1833356545410
    m=64
    l=q.shape[2]-1
    norm=den*4**(d+l+m+3)
    w=np.array([[comb(2*(j+k),j+k)*4**(l+m+3-j-k) for j in range(l+1)] for k in range(m+4)],dtype=object)
    Aw=q.sum(axis=1)@w.T
    A=Aw[:,:-2]
    B=2*A+3*Aw[:,1:-1]-Aw[:,2:]
    assert sum(A[:,0])==4*norm
    scale=10**14
    def coeff(b):
        eta=(1-b)**2/(2*b)
        t=eta/(4-eta)
        assert 0<=t<=1
        h=4/(1+b)**2
        # Contributions from powers in z^2.
        v=[F(0)]*(m+2)
        for j in range(m+1):
            v[j]+=h*(1+t/2)
            v[j+1]+=h*t/2
            h*=t*t*(2*j+1)/(2*j+2)
        return np.array([int(x*scale) for x in v],dtype=object)
    C=A-Aw[:,1:-1]
    d+=1
    r=len(A)+1-d
    M=lcm(*range(1,max(d,r)+1))
    def primitive(v):
        # Excluding the entry z^(−1) in the radial Laurent integral.
        a,b=v.numerator,v.denominator
        m=M*b**r*a**d
        return np.array([a**(k+d)*b**(r-k)*(M//k) if k else 0 for k in range(-d,r+1)],dtype=object),m
    def logbound(a,b):
        x=(b-a)/(b+a)
        assert 0<x<F(1,10)
        D=1<<1800
        num,den=x.numerator,x.denominator
        p,s=num,den
        K=501
        u=0
        for k in range(1,K,2):
            u+=(2*D*p)//(s*k)
            p*=num*num
            s*=den*den
        # floor error per term <1, tail at most 3x^K.
        return u,u+K+1+3*D*p//s,D
    grid=sorted(set([171573]+list(range(171580,172001,10))+list(range(172050,174001,50))+list(range(174100,180001,100))+list(range(180500,200001,500))+list(range(201000,1000001,1000))))
    a=F(grid[0],10**6)
    assert (1-a)**2 <4*a
    av,ad=primitive(a)
    out=0
    gain=0
    over=0
    low=0
    high=0
    sm=0
    for v in grid[1:]:
        b=F(v,10**6)
        bv,bd=primitive(b)
        coef=coeff(b)
        poly=np.array([0,*(A@coef),0],dtype=object)
        polyB=np.array([0,*(B@coef),0],dtype=object)
        l,h,t=logbound(a,b)
        num=int(poly@bv)*ad-int(poly@av)*bd
        lo=F(num,bd*ad)+F(int(poly[d])*(l if poly[d]>=0 else h),t)
        j=lo*10**16//(norm*scale)
        out+=j
        hi=F(num,bd*ad)+F(int(poly[d])*(h if poly[d]>=0 else l),t)
        over+=-((-hi*10**16)//(norm*scale))
        eta=(1-a)**2/(2*a)
        assert 0<eta<2
        numB=int(polyB@bv)*ad-int(polyB@av)*bd
        loB=F(numB,bd*ad)+F(int(polyB[d])*(l if polyB[d]>=0 else h),t)
        if a>=F(82,100):
            assert L<=2-eta
            gain+=max(0,j)*2*L
            sm+=-((-hi*10**16)//(norm*scale))
            p=C@coef
            polyD=np.array([*p,0,0],dtype=object)-2*np.array([0,*p,0],dtype=object)+np.array([0,0,*p],dtype=object)
            numD=int(polyD@bv)*ad-int(polyD@av)*bd
            loD=F(numD,bd*ad)+F(int(polyD[d])*(l if polyD[d]>=0 else h),t)
            hiD=F(numD,bd*ad)+F(int(polyD[d])*(h if polyD[d]>=0 else l),t)
            low+=loD*10**16//(4*norm*scale)
            high+=-((-hiD*10**16)//(4*norm*scale))
        else:
            gain+=(max(0,loB)*10**16*(2-eta))//(2*norm*scale)
        a,av,ad=b,bv,bd
    assert a==1
    ans=out*F(7,32*22*10**16)
    print('Radial lower bound',int(ans*10**10),'units 1e-10, credit per axis loss >',J0,flush=True)
    assert ans>J0
    gain*=F(7,32*22*10**16)
    print("Axis gain",int(gain*10**10),"units 1e-10",flush=True)
    assert gain>J1
    upper_mass=over*F(7,32*22*10**16)
    assert gain*J0>upper_mass*J1
    print("Normalized radial moment exceeds",int(10**12*gain*J0/upper_mass),flush=True)
    print("D range",10**15*low*J0//over,-((-10**15*high*J0)//out), flush=True)

    assert 0<out<=over and 0<low<=high
    print("Small disk coefficient below",int(sm*2*L*J0*10**10//out)+1, "units 1e-10",flush=True)
    assert sm*2*L*J0 < J1*out
    assert Dlo*over<=low*J0 and Dhi*out>=high*J0


Jhigh=F(126,1000000)

def check_high(q,co):
    d=max(j+k for i,j,k in co)
    assert d==128 and q.shape==(259,128,65)
    den=sum(co.values())
    assert den==1833356545410
    m=64
    l=q.shape[2]-1
    norm=den*4**(d+l+m+1)
    w=np.array([[comb(2*(j+k),j+k)*4**(l+m+1-j-k) for j in range(l+1)] for k in range(m+2)],dtype=object)
    A=q.sum(axis=1)@w.T

    scale=10**14
    def coeff(a,b):
        eta=(1-a)**2/(2*a)
        t=(4-eta)/eta
        assert 0<=t<=1
        h=4/(1+b)**2
        # Contributions from powers in z^2.
        v=[F(0)]*(m+2)
        for j in range(m+1):
            v[j]+=h*(F(1,2)+t)
            v[j+1]+=h*t*t/2
            h*=t*t*(2*j+1)/(2*j+2)
        return np.array([int(x*scale) for x in v],dtype=object)
    r=len(A)-1-d
    M=lcm(*range(1,max(d,r)+1))
    def primitive(v):
        # Excluding the entry z^(−1) in the radial Laurent integral.
        a,b=v.numerator,v.denominator
        m=M*b**r*a**d
        return np.array([a**(k+d)*b**(r-k)*(M//k) if k else 0 for k in range(-d,r+1)],dtype=object),m
    def logbound(a,b):
        x=(b-a)/(b+a)
        assert 0<x<F(1,10)
        D=1<<1800
        num,den=x.numerator,x.denominator
        p,s=num,den
        K=501
        u=0
        for k in range(1,K,2):
            u+=(2*D*p)//(s*k)
            p*=num*num
            s*=den*den
        # floor error per term <1, tail at most 3x^K.
        return u,u+K+1+3*D*p//s,D
    grid=[*range(101100,160000,200),*range(160000,170000,50),*range(170000,171560,10),171560,171565,171570,171572]
    a=F(grid[0],10**6)
    assert (1-a)**2 <8*a
    av,ad=primitive(a)
    out=0
    for v in grid[1:]:
        b=F(v,10**6)
        bv,bd=primitive(b)
        poly=A@coeff(a,b)
        l,h,t=logbound(a,b)
        num=int(poly@bv)*ad-int(poly@av)*bd
        lo=F(num,bd*ad)+F(int(poly[d])*(l if poly[d]>=0 else h),t)
        out+=lo*10**16//(norm*scale)
        a,av,ad=b,bv,bd
    assert (1-a)**2>4*a
    ans=out*F(7,32*22*10**16)
    print('High eta lower bound',int(ans*10**10),'units 1e-10',flush=True)
    assert ans>Jhigh

numerators=[260,726,1806,3950,7687,13348,20164,24563,19999]
width=F(11,200)
n=len(numerators)-1

def moments():
    g=[]
    for i in range(5):
        g.append(F(7,176)*width**(i+1)*sum(F(t*comb(n,j),10000*(n+1+i)*comb(n+i,j)) for j,t in enumerate(numerators)))
    # v(1+2d+2d^2) = 1+d-2d^3 for d=1-v.
    return g[0]+g[1]-2*g[3],(g[2]+2*g[3]+2*g[4])/2

G0,G1=moments()

def check_longitudinal(q,co):
    assert q.shape==(259,128,65) and sum(co.values())==1833356545410
    C=4**128*sum(co.values())
    # A(v)=sum_i a_i B_{i,8}((v-0.945)/0.055), expanded in powers of v.
    a=np.zeros(n+1,dtype=object)
    for i,t in enumerate(numerators):
        for j in range(i+1):
            for k in range(n-i+1):
                a[j+k]+=int(t*comb(n,i)*comb(i,j)*(-189)**(i-j)*200**j*comb(n-i,k)*(-1)**k*200**(n-i))
    assert sum(a)==numerators[-1]*11**n
    w=q*(10000*11**n*20)
    w[128:129+n,0,0]-=20*C*a
    w[128:129+n,1,0]-=17*C*a
    v=lower_r_table(w,189,200,200)
    del w
    v=project_lower(v,1,1,220)
    for i in range(0,len(v),4):
        block=bernstein_axis(bernstein_axis(v[i:i+4],1),2)
        assert min(block.flat)>0
    print('Longitudinal minorant verified on',v.size,'Bernstein coefficients. G0, G1',G0,G1,flush=True)


# Geometry of the two neighbourhoods before integrating auxiliary sites.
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
        print("displacement",disp,"common",len(C),"free per side",len(U),"verified")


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
        print('number of additional spins',len(leaves))

@lru_cache(None)
def envelope(r,b):
    # For b leaves per side use the extreme rows and all remaining fields.
    u=(F(0),F(57,10),F(253,50))[b]
    tip=F(861,100)
    assert tip*(r**5+r)>=r**4*(r**6+1)
    pair=list(product((1,-1),repeat=2))
    def matches(x,y):return sum(i==j for i,j in zip(x,y))
    def inverse(x,y):return prod(u if i==j else -1 for i,j in zip(x,y))
    for a in pair:
        for leaves in product(pair,repeat=b):
            w=[]
            for q in pair:
                field=r**((4-b)*matches(a,q))
                for z in leaves:
                    field*=sum(r**(4*matches(z,f)+matches(f,q)+int(f[0]==f[1])) for f in pair)
                w.append(field)
            for x in pair:assert sum(v*inverse(x,q) for q,v in zip(pair,w))>=0
    return u,tip

def image(n,r,phi,b):
    # b shared positions, including n differentiated ones.
    assert 1<=n<=b<=2
    a=(r*r+1)/(r*r-1)
    order=[(1,0),(0,1),(-1,0),(0,-1)]
    pts=[(x,y,-1) for x,y in order]+[(0,0,-2)]
    pts+=[(x,y,0) for x,y in order]+[(0,0,1)]
    @lru_cache(None)
    def cond(ha,hb,L):
        first=0
        total=0
        for A,B in product((1,-1),repeat=2):
            Z=0
            for t in product((1,-1),repeat=n):
                h=L+sum(t)
                Z+=prod(t)*(-B)*phi[abs(h)//2]*r**((-B*h)//2)
            wt=r**((11+A*B+A*ha+B*hb)//2)
            first+=wt*Z*r**(-A*B)
            total+=wt
        return first/(2**n),total
    table=[]
    for mask in range(1024):
        x=[1-2*((mask>>i)&1) for i in range(10)]
        H=prod(2*(a-x[i]*x[i+5]) for i in range(n))
        num,den=cond(sum(x[:5]),sum(x[5:]),sum(x[5+n:9]))
        l=r**sum(x[i]==x[i+5] for i in range(b,4))
        table.append((num*l,den*l,H/2))
    t,d,h=np.asarray(table).T
    U,tip=envelope(r,b)
    def act(a,inv=False):
        a=a.copy()
        for i in range(10):
            if i%5<b:continue
            u=tip if i%5==4 else U
            v=a.reshape(-1,2,1<<i);y,z=v[:,0].copy(),v[:,1].copy()
            if inv:v[:,0],v[:,1]=(u*y-z)/(u*u-1),(u*z-y)/(u*u-1)
            else:v[:,0],v[:,1]=u*y+z,u*z+y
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
    return tuple(pts),h*c
def projection(n,r,phi):
    p,t=image(n,r,phi,2)
    if n==1:t=(t*2+image(n,r,phi,1)[1])/3
    return p,t


# Local commutators and support corrections.

def correction(r):
    verify_geometry()
    alpha=F(457,1000)
    gamma=F(119,1000)
    phi=(F(1),F(9155,10000),F(7289,10000))
    a=(r*r+1)/(r*r-1)
    b=2*r/(r*r-1)
    dirs=[(1,0,0),(-1,0,0),(0,1,0),(0,-1,0)]
    O=(0,0,0);H=(0,0,1);N=(1,0,0);P=(1,0,1)
    def plus(i,d):return tuple(x+y for x,y in zip(i,d))
    def star(i):return [i]+[plus(i,d) for d in dirs]
    def X(n):
        return np.array([[1-2*((i>>j)&1) for j in range(n)] for i in range(1<<n)],dtype=object)
    def U(x,h,F):
        return x*np.array(F,dtype=object)[np.asarray(abs(h)//2,dtype=int)]*r**((x*h)//2)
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
         f=(-2*(a-1)*x*v*r**(-x*sp[H]) - b/2*(x*(r**(x*k)-1)*v+x*(r**(-x*k)-1)*w))
       else:
         f=-b/2*(-x*(r**(-x*(k-2*y))-1)*U(-y,l,F) + U(-y,l-2*x,F)*x*(r**(-x*k)-1))*r**(-x*sp[H]-y*sp[P])
       return pts,f/2
    def funcV(adj,F):
       if not adj:
         pts=tuple(star(O)+star(H))
         z=X(5)
         v=r**((5+z@z.T)//2);u=U(z[:,0],z[:,1:].sum(axis=1),F)
         M=np.diag(u)[:,np.arange(32)^1]
         return pts,(((v@M@inverse(v)@M.T@v-M.T@v@M)/v).T/2).ravel()
       pts=tuple(dict.fromkeys(star(H)+star(N)))
       z=dict(zip(pts,X(len(pts)).T));A=z[O];B=z[H];C=z[N];D=z[P]
       L=sum(z[v] for v in star(H)[1:] if v!=P);R=sum(z[v] for v in star(N)[1:] if v!=O)
       def g(x,y):return r**((1+x*y)//2)
       def ig(x,y):return x*y*g(x,y)/(r*r-1)
       f=0
       for i,j,k,l in product([-1,1],repeat=4):
          f+=g(A,i)*g(C,j)*U(i,j+L,F)*ig(-i,k)*ig(j,-l)*U(l,k+R,F)*g(k,B)*g(l,D)
       f=f/(g(A,B)*g(C,D))-U(-C,R+A,F)*U(-B,L+D,F)*r**(-A*B-C*D)
       return pts,f/2
    def weights(alpha,gamma,D=Dlo):
        p=2*(J0+Jhigh)+G0
        l=F(37,20)
        pw=G1+D
        py=G1*l+L*D
        t=J1+l*G0
        n=2*alpha*p+2*alpha**2*gamma*t
        v=-alpha**2*p
        b=-alpha**2*gamma**2*t
        return [n,4*n-4*(pw*alpha+py*alpha**2*gamma),v,4*v+2*pw*alpha**2,12*v,4*v,b,4*b+2*py*alpha**2*gamma**2,-2*alpha*pw]

    def ZO(phi):
        pts=tuple(star(O)+[H])
        z=dict(zip(pts,X(len(pts)).T)); x=z[O]; k=sum(z[v] for v in star(O)[1:])
        return pts, -x*U(-x,k,phi)*r**(-x*z[H])

    def tables(phi,projection):
        B=[b*(r**j+r**-j)/2 for j in range(3)]
        return [funcN(0,phi),funcN(1,phi),funcV(0,phi),funcV(1,phi),projection(1,r,phi),projection(2,r,phi),funcN(0,B),funcN(1,B),ZO(phi)]

    def terms():
        for c,e,f in zip(weights(alpha,gamma,Dlo),weights(alpha,gamma,Dhi),tables(phi,projection),strict=True):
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
    print('Local masks',len(obj),'after symmetry',len(sym),flush=True)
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
START = unpack(2, """
{Wp48S^xk9=GL@E0stWa761SMbT8$j;7vm|Azc74q-|m^YrY6WIO?TI&quUP1mGs(ERLEwxF$Dx$vKXs=f<L+yM;s1B7w9sMD|MC
^g!023A^Sfd?OWpyFsZ#Hzc3Pu`8+)ee$i@9jRSevt4_PUt^R-1CyEZq}CoBkAm;}J&$h&G3-QiPkfPN(@s)S7>uI@L>kRD^ZM_2
D6h^8QzG;j9}LT%20o72>8;9bXd9h?LK=B{4jL=xNmXxI*1b5qi-a}GWT2Y6r_{)P|4YDx#wxY5cbDenP0n;v>QvKWFuaM^+3nk4
bi1I1Jr>R-&|WUiG9S@gFR7`gyk#qTgMsJ-YG<KW<?SgF%F<}P3vd8o7e>L||62&kg}hZGPEL2mZ0Z|u#IeMSz+1fHj3A1KC*3&D
*H(<56j!aemwruG#l}d;ze`RihZ+}r9}H_G4!V*mi$71p4Kt5^z7+6QdZvD3?ww@rgFss-dX4R&FbcDK7DtozG5*++#Zu1_B`x<q
Y0a)+eiT<<mn!t@Kd#AXCXR3JUEf6W(QOErb;rcRv$sGE3)N5&cEmTU^;=QlQH~;Rp(M`{lmjsl7_Z@9X!04)d@aeOXKZTXSl-}6
!vdfbK3%L|`5sVBee^LxV+ls)Ta?F}QjTRwsYHHw+xTkbRl9(zW1B@3Jkdug`^u)#8uR5sOoPJf`p`<q#JxJ(03KG!@gnb}A<YFI
D#o}kJ#2FC`WpdIfs@u|ua6BEpcUdNLmaSg=J;W-jrAJTAduaMq2mdW*0CCf-14d9xW*iQYGY)G_ySUiqqCvd<pOW0qX3g)oj4}&
wg*x^Z_-y}XD$Z-vjYb?rKBcrOu-%Lg3M%*-(-_^VD7_oYrm0z2Qo3Ro+C!?8LU%tOHgRDhz**AT8|LYo)|VkKht^6E?vuq(hq`E
RS-HFnjYlb!;T8TykX)S>)$K@RAE<THrg2NFb_!kKzwcwJ)_j`uUxqK8AV2ALPMZQ|Dj?{j6Sa<4T`Z#&G(f!9X#hzTmAdon<j;p
a}t)HiYDZri6ZBP+$AAB(8xH>U;Acm<xxLmmOgAXV!m1fRz)(zgojukP%VwW(=M7M;k5C&mNi7$!B0A^D54-2#`MQ#ih4%bIfg%h
a5;S_cYbSRBZ6p4!|2HA%j?_kvg7=AvUQqvK{woj*R_%-7m-f+36U|_`*~s~B)Gbl!!QymER#o_)}?nt)oH9<<rwu7n~H%WASaRT
@fF4UfS-oNQ-Tqzg*uzsxZ$vH*ndjMCYl_*l4uHmli$Cov{(P4s@5X(JjBB4GnAc9vXmf!Q}Q7iJA6GbIQ5#3qr>~wj{Swtlhi(<
K}uay^F#}tOcheG4}IUj5V3*-Yv2cE2WnY!;wgLOWo0pEadlZ*wb1nWAK+t!I)fEJ!niYqp%Rx!pF^4|Gf)q`WH+E5fO(p0T^GpX
Jm!Zt%j6UNtv_jLG}5XNGT)vwIgYqyE=EyQ2G~<$d=~|L>`~@FnSV+8W^i;V$Q8(?23v>ITPH{LPo+4&a;Qmf^)=)vwx<ueGLR<x
GDT&&;Af<g@P*nVS#<l~9>eRp^txC>6;X;PD{O<;;xVCh%iq`{?Xtt~{O4|%J=Z6MWoyg5)I#YAv96@Zy;6-kdCQ_jCd>q`V+i_e
VBkkZ_5)}M3%C>atq!>AM*sF^uCjd{&1VRck_o?|&AFeLB<%KlpAs)$n(se%z$i8PvU>Uq{(7WnI{p{pa{pncKd`9Em)YdPU07iH
c+LV;f)`CTC_Vt%z=Sw=^~~Le+c6c*hMxizxFg<)V5qfR1GoclUf1p{rgNPXaeHrQpAvv$ae0O=`vhAkDPUp${d|Ij0f_On<Zm^+
QJj7(|M|sLV{#O=^wh02=T~7XPcj_r&8WX98Tab(j-dL&;lQ*K8+eXXfIDfN-N2^}lW6fFpJrMS24mrQh{t6e1?t~h3v;(LaB2r0
A5V?_Vm4xk8Wh5Bh_t6pHXwf-o(NY^Z^X3<7H`JelE71&D=XZXjSr;~@r}>2rF(aJ$rdqfE!<V^%mvMyGT5uy>X6uqPcH_&*sA@n
w}nO8w69r8MTX{DQ8lb_hIPwWwru2et6d%96&oKw@>eDDvIrMV3HC{2KBt{TMZtByTGHW=sByr~zz+XloVlq_&FJKWgt7?07F(cp
ied?A%cz}xHpN@-a9`eKPy(UPjdqJcZIzjT=flgrQ;p?K9#Zsx2`_4L3YARCgc`IV3zPS2XpAGhdyq+ZevLbhX0b#tsj*)D_Vv%S
WHz-$ws+8b^RrJ5?&lvTKwBz$-h7ucn~@8OkoLJ^di*lqak!n=t5N=n%ZL|d6^V-t13|3&lkB;9c!3RXucW>Jy4p8qd`Hs<_~SMB
mk|zPQuXzQ-?N<#VJWczhUA@(W=kv3h*}BEbpw_1<>tY<;rT1By$7RTwY9Ahr)p*%(;C^9N?B{6eP-ELsnbOC#)UwX@wu*M*tHTE
!=3i3pAEn3^~4YujpNr~Fy{NTN8}VCH8lnB1cxrBPV=pSU7VKkkLMKW>@va&eIi513J2-~K*JL|Djom!8YZz%YIXa?uWFT_M30G>
DglC<4+V+4o<V|2-LhJLV3(2bAT?t1mq_QTw$WXYycw_jTI5gvE9R#~uD4qz!~iDAkEb_o0V%-FAm5eqEkNKUq-siM3YYRD>N>~=
7p2)2z<(##Y#{>lKso-|0KpL{{}4WdTKq+;ax`l#Off{YgobP7Y`|Y^?F_XPStpHEnrIf<tg-Bbg=cl`%?whIp9~e;<Om)U=ZRG;
){7l~cs%i7zk<^EM;uS)UpHR*oql%cFWDdW`Zu&lZKFJ^d8r>l+?%fh8*nGPcQRRLVFNxLJDW5}Mt~@8ZP<RHPA7EGkv+(Vc*0Y?
0!`o^%s4V<05zNYR64rw>d1&OYxNwjylN*}+%_jk)&9B1K^SLNbq9udJzC)6nz`3QfTramP58jK2_~Y;jc6+A%dXUL5)pD@(fnHD
fW_W72Ro~pea*_Ymay_bl$`Q;n|tjXXZ}LG3^q$DI01)<cTf4dm5+E&l>Q<by<54<VeH{K4?PQEb#JLSaNFN2V-UM?;do`AP~(KL
m~)YmXI()Z362dw!-c>7Ql{Fp@t{KXPL{7uFECE;*+f-(Gu|iJ81a-vUPjIEHi3=#S}fD;6p9u)ncz9pLd;JU)SgsuVAhjCxyewt
z3q5k9*|v8wcu!64h{@|03S4Jo|SjyYTS@loo#oQ*eQ-A)})SZ505>kENK4hca^BtCLZ5wZUQhF^-l2Hs%MK;+ebt<!f7EQpl8m2
Tx#eMw%Sryuz|SAsY|W=GNm%|LjdjI6k}$5&y?pj{-2;xkBotLePS7;@YR(iv+Uj;w}|MI(R`7RFMi7MhI~>eB%bC)9h#TUTSK<D
IeZIBP`^c++!R?P=!7+X$t5Z$^QyQ6+0KS|Se6TU-hJU0<9)pP9Hz7;JkC&PK#gPzS7LqG`NA3c)TAjFm#oX?V2Il68}<GuFRU|H
Bxhf_L1TN$X{BTUKX}>Th6e{M_QIT9<jq111CTxr7wO$7EV4(ycHa~GHc3Y<OJZC`PjMY>3L0M=b1w3l`%$ZByLTFL(E`;LJ)vio
Xg?d75K9WEoOmWXEXAc)p7SpxYSmtOC~WxZj`FO<@=m4~AhQZsfI0exR>fn2@?`yTMn;d4Q8Jiqu?gPrsnuUyoJSrb%3whk4*oV`
p88;Qf8zP*349mYt<SBS9>5<*lFx#*gl|=tM!@`Jhe!m;Z0Nt{GDZe17yP&U3$;0BjoUebek_}3f8!7c?R~SeVmn?+0`!kC^*nX!
o4bE!LlKqcXRN2u|8RT*ikGOF9XXh;>_+pv*5E-35}Jf_9^CInHB46GB05_x;1KuM9|kNv|2Z40Ka+`RR@1rvCWSrrQm2>cSRGY=
#rCabHn>#XE@JwXF;{?m7Fes~cw2d9X;MrZyrkiGlId_fAm_jIJbL8F>|J%n7smrW^Mv%!&(eom!{;^ND3=Abv#R<8{iF@*0y6F6
f?g*L#gQ)pp>q1^^;lMeN3tlNyN?s3*D+5S$kevGTPH+Gm0@HCiKF*DR-Tt}Zu9BWPnsV~Q*#3Ki5I9W8_>aNR*J`ZSu(gT)%NZ=
MOR;s`+?Y?EHLI{K_tvC7jMnQ!$G9Or0qLFoUB<=3hn{*qGk-hilf!GT)6Hhx#$MII<X(wjm>WtN@Nq5S|4A9y0~&Xp#0;9$yx+t
H9vEMce!ikA#?OMx;$O9Qzn_EIhDk<@Fti1?}YV*#6QgNouwBfD;b}}g8amVn*bZHdUT7D;PxS&(wV>~+T{HT8%i?6C4W%ozqmbw
P4{J9ZEXTeiXZ>HsNP@L2bc$2GU<RT9m-T`x(|k}xDKD;Qf;la!sxFDb+_J_VdQ8MYHIQlGycQUFWT?r#S`3eM#y(=+TM{y5Jc^z
bJWFc5kCIo!st(5_Y2Iun>O2B1~U&wnNU}GCaSIg;~_$qC>Ep0{J3V$L;ciq<DT8BH^I^T97MTRLllkD?uuIIYSd4~wo-)8AlUm!
&>)haEUgVg$V*GV<=t|$pQOCq!0A+lGNz}p6|@?@hiFCzB3|iUDH7P^az15wUoa=wmtAa+OjgNq;Wh#HKEQCu|D~u6D5{Esy~Cg;
>++HhbxpLy7!I5iQobj~@bTrteH<n+K~1-belwWVM@Tt_2%)EE(4=RXGuf(40ba*~Xy!J9t_Y61Du$|7jo_5s-0L`HS^l?BuWKd|
<O;hI8}}fcq#kCMkwbg1%|KGzkL3hVs;gq>cXSvBM0)kjRAIFtcNYf#Cb6qy=|CnY5Nay)=n2LhROdkn3t17+cswOqxJt9y_Dc<7
3W>rV&#qJV(nh*(Rb}zjg5xZNADl3w1tXVL`TP5VVw?!O$m<@(@umBz_^iLkCUEhGFoSuL^+__IxfPdm8En-B^hzAe2C`LOJ;8Ou
l-SwA?6gUbsfHCQ#J}Ohg+-#GuKhsp&{%cor{5P9pv5>sWBT=KWf#c4`0r*U_Xwq*%5R43CJa2cYru+nVB~X;-;FS+)5y}xK8;)F
FhQYnY?NX`89VlStqepvMCceEVgOTxDx@TtAY=%7+44p<2+>)}<X>srFN}v7Ybv^$mJYuoZdbzQD7tXjk#SWbRcC*`=G0s|Jh308
%26TxBBKbuo;fjsg2F@#_q7AUBA@Qwb*Ou|$^+EvMWntM+76}$%X}jpFX_YtWjH2zST@{j{^EAtQ@VpK;v@&o=hiil!a6~4`fMsc
LPP<Qr~b_#KH0pyO)3rapald=AF9~DArxU}qO`pAVU<aO*r1QWAQK0K1TbWz1c4R?$jyC8w-@jzw!~0?y_y(FDyR;qG_u8GjNHAg
(EQ2vOP)hC>_L?V`dS&#1o9c3S2ko{mqVLhrc~zK_#3QI>|Nc)fsp5|N4Z2&UH(7*G?=q6lFfpcRT_!aIAjbO<M<2Y6c)LU==wTr
PImLBR!Y$oveiV9AS6HRCkF5%-Xnf+rwaHz`c34_cA!C$5NvYI8ZdAw9#=$?V!fzxDO?=1*~G(o0x5b-sF~Sc*^QJ?0Wd|rM!Z`2
-}5TT&T)QX1kOI`f$raFaJ<Pp8nN^Nt=F#Q!i2XhCt(V`g$)0Ir6blhy_Iugl~hI1aRnY{Z{;7T1fBVOfQ2|i?VI~o(*g4sMB`_K
>LzL>z1dZF0nMc9p^N?mz5H=X0ju!;pVpkU+icWhpO~_((t0o?B;;F)p74`cCIrhO@Km7$u4bcU^4D`PncBHL-z^5P{g+4dD0!5z
@9&pPBItk$GfP9<P=y0-rEv987C<k`xw~*%&}~%{Po29PL?rRgO5hPA>Bh0-6pS!dADx5_s(O&?xP81LUOaSkzi~6N#{7?}ng|kK
Y&eS^7u@6X=q5k2I16q!s)my3uucFE0HGv{g<47FG{*J=yUd%M8WZ~u&F4GHWZ|mZDQO_}!#hcH_Y5w(Z(3jAXytWHmwfK<3|(Ve
R1eAu`TayaPv&FMyUv-CZ<x2!D^I*&*5K_S^Tu(A51;9X$5r_F1n&eYV?e{%$CC&<sm#0{*KpFSjE+pa%AGz{vDg0hf-TzrvZ{B2
;KI08!xk_Z;gLu76t2;>tcGPa5>&#U_S0c9w2Rm&4Mjhc`yQu-+x2(nga+(HXvfLnn0&@`d6s^*Kv+k;EodK1h*{Me_d=A3$2j5h
cRO~*^0KDY`~T&grbd@+bVt(PnD6KbxwBnXB8DTeBD7Be{r0DNk|I#*%j>-l(`d(M4NoXi^~|%0(&H(FCDf|zs<?>T9=0P{{=Ov9
_j24EwH26zHCfyH;6{ORl=Cu<9Zf&k(Mljkw+EF%Z1LoweWW=cegMD_LQmbX=A>m_!}OeJtjv0Px!gFzVJUSoAOWDcdf%h2)IQw3
H{xr_FN^XOGjJ}fA-=@=pn2AcZGKL7*`shKXpsZcwkSv*LAg!b5*}nth9XafuV2Jnlf|2k!-ta1u%awJ8<Q=6)TXkKlB~}ItB0iO
>SPZ^si;KYJlS8;tp5{Fk6M~IT<lPe3D-@dL@%6MSP)`do=p`?)!gnmm^H$K$K@47#Fvage3RG}v61nBW6r4`)+@Kk?`3J?GEqt%
o?iwVo5&fptT;PoKnA-VQ-07BVU(+DQ5g1S;YUD!c9qc-ZlYi3;6~3!9Co{X91V(B6SHjc-r7)~&X+i%N8zowB|uQaWL@CZkaVIL
Z3cp8G>`pUCE;Voa<$Z~k8HI&5<bGhQ4&@WJTS+?RP`BQNBruLsq}&XG^u)Hb;;XJF$Wvfl>;oqH4%mhRRb0$AYEZB52gOdEW7%Z
4ajRFon?sL7prr2yuw!EcB$2Id15X4%a_ytqlVFnoGE7;8@5pwqu45bL-stc>@<oD1Eq?KdvUSbHqv{u<;zt=efd*%U!}c{2nD8C
NtkW-nau71BKS=6Mr2KD)*=8h9~m@xysAD=0x$eriV<B~I<VhD=subl?gKtboJyAk68m!HGkQlXLJAp6BN)M3I%QA6pQbnAO(NYO
QzGMBzkCShqdfJ%i<^Un@4L9CCX6Fj*V@k}(v<O~2vt+H^v*&#^}_{s*FjP6&X7z^d{<%}{;0E@7g!sd6kc`1`%VjmIRt(<wC8fB
$wZq~Q4&#vP?~n?6x{#-Ra5rR%Q2lzt4`s-Gz{*yjuW5>C@p>#aD>4;$^uLbz{DfzI9ixsDaG3;iyGmJeE~lF|J?z^nZcN+Tc=f$
FF6$mJ@nxC6z2C|1BH-Hv3>!m6&<CTh*ARW(zx4Xy9mp^rk9>_Gjx*<Hq8qpo>YTT7U;+-ZU{zUx#7%5;G54#wN=?i@Jg?C3SC0I
zU9*F6nz`7)A}x|%J_e}1=OxM3Mc>8;Q98x#WVC<q)pWi+#|$};xaRckhuevZpvJ+hNNLN@9zj7#zk1}Qjpe+2;Zl`4@4qwdCq98
2Os%DlW$+XAJrPPB4kur3VDmm!|sXkPv<ukiqU*)<cShjue%CPy+6Xy&uSEHVZ06R=-7yk%Cp)7Ao$1Z>|Mb%TMmad6~J|uh2?9o
+loiplgHGv54zK9T%-t}7e6@N#63ctXyO`M&3XE`d{KS!5>X-PFR|ZApkn{)D>ou|7M$L>c?oQ0(}S%NI%_vubr#`wFib&Dm%MQ*
_Pw_S4JP;PE3|#m5#^Jv7bW%5=AOsK3`0L|><=)X#jJ^VrN-WFx#k?}|87MqT(M2pX42)+$h8?!w8vE%zuzVoXWJ3qBM!k0FGWMZ
yhUXx1HGHz=tt4Z3nHJ|dUBtFyTKUt7N^ENW+RNpf3xOBr(zeMH=b;Q-SaGTAuqxb-PzzOTD+Csz@R3nx3{Kr#ORHuW)U3X4I*LN
PQ_>(cFK%;8ra-FBmpdm-mrSKH3ck=jd!I*T8`@Th1`~UNE0b31)rEv5*}XceEynHicJ85fjAFLNlzZyfWsI)O*8NK^4PM9p+h5b
N*fR3esjbK&%UX1igvLj+WR>W)6ag!ttVjzq7^AI#+>gq(GGHR@1A;psI`YBlschMYGk^c-iBc>fa%4rC({8Qn{MktvW3CBR@tWR
a2Haybgsh71yO@1)isMTBI6*r_@I>Ec3$=;tZ_e-A}ikl8xRv_V588PU^rr?B52O*WDL#Mv#v?NdbjnPPP`?U*5Th~Fky6Wdnc@j
wV18|6fUk(_1E7K_sqDc0Am-y9cdY)^fTeR^_4Xl4y`_nOQ9oHRAJ2llt7|(w>5cpX**b`GTfwTdH6oDLs^+Ey16H_!NlpAZ7ptc
feiR!0awO_@XLG2$C~B>6fu{Mv|zz5sWhU{aLRulYUPh-$I4?it1wFTQ&);_>}ng4WN%5d9{g8295S`sPN#yb!__H2l+y>>b?~(<
jWj1Jb!U9<L|tjLQn6<)z~gWe-I~&$-P@=}TF#EUz{&`IM)2QUsT(@fBrk;muUmRKE+Br(*WEW<vF8g;3bl;hlj;0sDuOHKO#s(e
PI8T#T9;2diCP<r?S<qnb4+!oX#w%cmkI2ZW65{8%BY=YJ~NL?um+8#*7OlwbHqmuP&}oq{J`8AZ2M^IQ1bnt|A~f@V;mj0VQy^@
*rUV^NeF1ZoVUXk+HuZW5)VJUyJ0rPm7^y1xYnpM(<glEom%@SC;f)o8Y4Z@QkOkCE-FA(3Rx24x>Vv4EMa_B^Xp#r*tIP=<92V=
wAL|9XV4DX1l#Ul_mVw$(OYIIw->UHG(l9EiQGee%`N09tK=Z*S1+;kY7durGw+_=P3IEN)xQ=Im<YU;D?+P_amzE(+ay><w%FV3
PCW|=Jx$BMmpOIP4`&7ze_Aw}W0Q40dV0BPGFQEz1*KLl*sPMap{u#2s;h+wnT`4y5KNVS;Fz9X$Cq1DbTBx2A}al3q1h8}o2*zr
FIETZ{}@GrkPM0`f~>l>Vko)?;~H;Rl})nFdo@AQ1w+vc9V{HZp@?q+uUj6CHbe_ZI-2iSed2RM67NPwVA=2)_Ws2>_RIz2b7Z^M
n*a$nnM(SKSG(DUfLko1mr1sc$1GP#p}0qrbXRC68G7<S4Mb1WN(*}zDuVz$nR^!YA9X-Dgc}{=FN0+dj&O2h21ASOK=wwE7|O85
(EpHiE)@t~ItWZc0xIC4pOz!O!x*mIce#=RjeqqHQXM+ceOroz36|;J)|VMQV-AmP3(38K9I3Huqm7X?r%>C#vyfbH#G-Wi8p#pz
<414p-{+2!->ao7&RyuBbw@naSs0|Q&6WcKOA&wbg<Z8K?R2fFtlhl{*2X$!+!zoUB*by%LNcoz_O{~zhY1NeArJy2nRMhJ^oMbb
uy#<KLt|Sgx%8P@r=qMQP^<45!I>gr&dc#L{d6_t+x!pY#Mp<a1dc4o$7X7o@ARa^?)V8)u7^hyR2>q5>R%u|OpCst|G!TFDe*+T
%S5~=>>d35wE9=qO}(BgaCx;1Mpqm4aa6!GJCE`m`Qa`sY_IM2D#g;kBDkrW*<F2L9#;(J0to}uruIO7LR)lIY^x74FCT-3_`5Ad
WKNP>J#)v!%+X!eeV#QPax9nSYDVM;K=Bm`zYBqDR65}Np`B61IUPK*I%zYbWz#XRLz&V1f`GAY??4};@{flcxdF5xTon>OpGV<&
E-vc=QPTB&cVJHp<Q=``m-vS+E}xORo~gJ^Q4dlbdT1CZ+P(XT@ji#fSQ!rfeZP$~j=LsH{Nmu~+L|V{@aEAdaGj8nj^uW9#92@_
U*1ueN{Oe%LFYj&*G~T`>p6FinUUE45+upK^1~CKBc%Zgx|+)C2%ku~ZJQe(;p->?Rb!OPx||SDHRz>@W$*~zslg9CJdQZYU#i{`
)99a44dfjfRA3#&p{Tu7w}^`o<Z@_mgLQjansWsgVafcG<lI%sN0HOKz9-5dw_#&<RUT{JDSv=U`tW|kCujw1w{@I~0)Y%1A4See
Sz60LOtFw4P6#n1zeDBvdS&c2RovbA?WkJ&Ry(_|M17keRYTWpMsc2QD0y3hEx?EB_UjNr<W`5Qjk_m_{U87j7iB2_-nx~WXqtcP
Z3_wprP98k8NTQylUFzE&gU=jNeE6JK#^Dae7rTEg$d6SO81K<W9Du|ebPT275yCvXAFUuV1c>xR1S;kGnRW!$H@xF@0=A{0)_$c
Pp`YD`gPj67WDWsC)BM~shc{fS$Tg7BY|fR@J8`y)=Vj`)nl(fVQC;a=JpjZD@PLO8yT^sB3Ld45?U?!p^GT`+)u#QS(Tl|`utf#
I5EQK<J~dp#c^$>yyhhk#<>N{<5s4)T&;W@0ua@Dq}Dl?wUxdE&7>VqX|I0xU$>Y4XlKgJVyqHERS{I56#@tlWc7BZGShR%Q$M_w
!Z#uJ0R%h{K;IS>=Z}`;uH1l&6|uuiEyS1;4`+W8unf9=J+#V<r1H1ozV*1(XhL{?!cO=5pV%wep)mnZXAKx9-*p=XU1s5g7oazB
2maX{C?AxoNa*WHTR`09hRQb^!c9-+FvoL@Iln&bn+f-mra|Ped=XqdixcF2$rChptdaC$$}<s4(~*9CF#6q2SvhT9Dyy~7UPjt&
_uT<lT`w*ddkzMMJIg8zM0hp4CWQ(R7HgpkTyQO(`rSd76rB#{{p?ldAp(=xTRsjE4l8=H(Hq`Kqe<K;YgH=-tLZ}9*Csypv{x6c
UJj%k@gf<I1*hA1gL2=B>NS>f5CNI8z8Ja&wTZix!|w4^j|VhAv#n;ekF5dro_dCS+vKpq^eAl23wfAH6dYDN&@<r{C8n<pm**KN
CmG?p*^g_3>Ut!uz$s!ND@Zxv_@OqB8r}nl+=8PPVr98TRIsRyZ!)GJAsC4}dWf2ZPQHMHK5XBG(R-?re1|GJ`H$anN8Kz(A(=sV
Y`VX&U+W*ZeA&G^rl`5ATf6tZLNn(M##U)KGs#nk99ksmED>&fAV&kNu)L3th3QEzJr$r?XgMLNM7BhK?_-Q9`3kQY_EPU%;~Ib$
L5ZFKA9oK1I#X%*7KK+8rB7Rz0ua=|o=OG<KW;hN=(;JV5f0?Vk+whB4ES<>R3R`%Dbm`o<&QadB<qSw5s;_zV?Q2E_awoH+w-~b
Da|4@NY9q@<XYf4&$s$Aj8B5FWQtc`82Z$bSd<Ulu}V)7qT8S>g(~}F;5Uy~qjx@FQsGXprZWv`$p`Q%X$(ln%u$;CR_?5wd-nsU
KdMc1We~n8wWHeLazJ!!Bk4-%_Eydx<F8ktd}Y!xVG}_+u#?mNOjSD-8@P|noiV@#OBQ=Ixwj=19Du5drc56`Gg$Yf2oXi_0-bTv
Rq*u$&=mVt`@R4&8(fZW`vu~H|7SHo^5A<qK&0O}VW6fC((BXQZvfL0yIXQ=HY{(z?$t9b=6;BuUnd~s!^x2zUTld02W(MKZci7F
O5)(2b5o0mpE8QWpCjYdT~ODh5b<^VCLtS^L9_T;RRx@Q6vKXaE?`R#?!kX)Ld%dEM7rNHGbt^@m`JeSwA7me#w{J>7Ea4oavzSS
$yK!d;2EG&;r7Hu@dh7mAS*43gN+&QKx+3jvQ&7#7ARvjY&?Tparx=%DFYEix-la6(N$gaQUeL6o#KmAPx8Xl4{w5Y2P#cHU^Lxj
#|(vX9%C?VQOH@|Jmpfvz;4dS2HvMLq{-5|0Pqr0#0<9*>)JzA=BLXe8q+jt-vIZ3joe56-`qP}G2^Mqq2P&CXnZ-UyBg;&kgkX@
g!aZIQ8Wbt(+vQRJaEukaro>W4gANS3sZl%$p=iSc;{n_f@k!2TV!UwW)1v{S8C~=yL|YT4ZVz`&Egt~9*)E=Jd13!0n_eBj=&B|
hyT-R%Oz;ue|@1iJ9FX5M1~#r-a)9v+Z8B>6PvX`uPVZl1q8MO5+!fHQ<WCBk&L!|QJcM|fHER^(YF}$GQpSEk}NH-(}I|aG!k9z
!A#ura!d+rES7@5z3gW)@Mx~!sSs$XejopH+A6kb3o*}r3SWeDnuTbt_w{~@MUuw<K<;3UT5%ae`EJlMjeW*4AU}Ts@bjZ7H5?Ty
4@@P!B@aYExQU_?P=KD#U->l^3#@RT1*PxLJOPM6h7#{2py543b(ppm_GeptDGvhJIkoOZo_N7rq7Z8KQh;W>QJ%gc`{|B;l;36{
Z;C)TuH#gS1}V=({ib07qj;a%izc8&DwpP2GLn0VI?52$(_Hn#BG-W1;DjL~ou#vCsYopy_f6#{o|B|Z&tKt}#YQI8sJK>gZ|QSS
aSQ^zfaUUtExTYCZsRQ8c?UgH_l3$sp7cD%+W?sX(0e8TAw6VL4UOT_ERh_IT!2b|<pz^)kNFZMe^mm&WqK{pKIp@UnME|}Ns3FE
0oB~-J2wKpNTj0kXVLJ@w#pzOHKgy}W1@D(7@5czH|CR=$6W)Ooh_s`Rl8b|Mzv1SF1K8&uB-#VwQ5^e2P?u`gQDt9Ds7OUx=Wju
neWl<T8c3S5d3R$50fT#-q&&y!JgQ&Vnv@PjxI6BfHL6n?=Dd{Sr=9yT|vmU=rd_NvcA}2_f2wbt06t))f<%Bl^qSg5+QY*z@;y$
12aFA!`Eb<j#OAmn0xM@MT3ifua=zI4IolBf@a)jCMC|753vru69sggpn=3@JG9!wQ!nqkT70>a)>FP9nMT;F&{lHUfhf+RmfYvY
X{^0Sq+28f^&b%KZq(+oEGfyNT5UW3VQcZ&7&gia*d(0>P(PNn&d3iULFIMQhLJ+9&pvM#1TtF--6mWiSm~#Vg@db+QFG#z;#ES+
IRT!aQW+e<F^M$zNhW<bv=gxW4!Ajx0e_te>pebApL~7O12Y0btlb^qqS-Mhh}afZa1MLOZ!0>jTbs7c-!iA&u7>Sy+O7#ca%A>E
{!q?=M5`nNExB#rIo_IBPURnesd;SGkMduxn%z}qEUe$E)&iD3aS3jyU?cX#P1Bi~AGW+VGZBSnJj?VKFx0;aI(L!SG4#H^WfG-)
v62}xLyxUpWE3IqrB~cL@$RmgU(=W2|CXnBq07A!$^vtzCe;+K#PVE`Zx{MmTA3K0_f`4?g>`5R1mdNynLkFm%KrI09g(yy7Yw|o
8)*n_o;#kNX9w3Z{Bo&ArvUk`1JM$kWyM5Ti?Ywla-ILVFh(^z((tIdJ^zkiSD0CV&r=d0k_Cik&BKnmxg?pp4;tRf_r)wkZSFdr
2v~-<w8dH>TBa+zHf0Yu_F^g~vcFgKc49;8v{qR}3|iMi<#CF31X%72V;)YGEP~n6%!TO#x#q-9OT>8Z7j^0tiWFLfdmz#k9|mz{
I>$g1x$N7jnN*Ed>n<$CiWjxD2Bs9Gz~!~}Xv&y;;33EgR?0@^GNVuqyAHZ}AomsrbiUytE;t6O8jP-^6gSMidaH7ivUXFDW8MlG
?I=pKU`tlmXzzmoLu=vUZL`VYIno(%4skiXXSF2-FpR9?C54OD63m;Ef{B}eZwMrFNa0q2kr^i?i-zuEc)Ml#)@G!4;O9OpKmCta
)HH=K@5yzNS^p|Yi0-Z1M|`zg+1*#Xd=zyY&1Dy+Y%~Sk6nP{5eHo6B=G?T186W56=9)`c`;~&y%v22cbFYu1F}HK!!${Bl`zTra
S}++j21soGsc43(Ec!9Xk3tE0uB_;I%?7WPHUF&G3tm!TjA_o7NQ<>(BnAr1-EY=s$AcNb#zfxTeAe)q+U}#xPSqMRKCNw(^nzDm
q3Yl^3237_Lv3;%%jl6fG2xTKI6RvqNf+FB3jed9IwoLs$KK$y3ke6S^q!`iUUGuc{|n$1kTj?fC2;Q%6mD^7KKW!O1@X2&M*(wL
>(%2kaoU@{V=83WuK1Yik6g^nQv9+7T%kXV_-L>n?PU4ytP52ssz&Ju*>w5%U4@=b^Y~%~R=|@QPH)L^mKZI?u4s7|L6AP~1tDC6
{a01Rv(~XLWT7jcq2?^<+m)x@VaMFWsC_6O9Lg?I)1sXC#xTe{fbkW1^mQgY)aABRf=H1{T_seK7GS%7wJ9z=!TbOc%dV|X<Y+vi
#j3_o<BIbC=?Sy;{{{wZ4VpUrS~;Zwec6?3^Sbz>6lcMZK|y9BuxR4yTDG1zvQZ=JXvBN^Qk>&++d~g;1cTW~AA??tL}bujzR!t@
l-uYuH3i6bvnL46j|^fSo|f<CDUHgeZTL0Viq|Yx8MGYD%zXcrPIkTz$ab6;5lH-y<vymQ@FW&Sx80%MxpZylrzC$#V3WQo(`f&l
(;Iz8z=t-V)yOL&*=|EPLb;r#g)>z~b41^gDXqU7vx*ma>EO=lZp|1Bn9DRi<OipYs?&|l)4*V?CjY?F-?Cb;Z(_*dPxjQPrxK~0
<~6$VmXl5tXcKgLbvbo=G-$`;U{UNom;aRWoRoJk)t3D`4xf?5rRLAe{ql=K_JXVNe^q9mZnkXV<Zv_*D|pjA2H3PJo>=cM-;qIQ
0IDX)rVnrD4+QpeBWza>rM|lGDLB#Jd6Joi!J%vOuxy?v5(=mePzlhSsbQEpP4v4O`w<BG58rOU6Xi|7S13!Y(ypBQkv80;#DW9z
cuirSQp6T91mvgkmTpFFtwPM2XGlF_-gud|p(>Ffzr9F-NKBdhH3ffdJd&xqU!fcBMpKD9*$tlv_cYEXtQF6&9SM}eLAU{P(^rrX
$NE`6HyN~NZi``Wa3t9hW6{n!xc~VTBOy^)TW`hP;J27j<t?WlhGruuy+z@&NfXqIs0AqhxdrjIPlIF`Ob<c=+iu|yqO^$VTFigf
uvS`|7n&{i4*Hy$t2xAW3Mt1{@84g9l=>h9*}8p?{pf~}BV=h^2LgxgC&Dtg8DG@5KF&_^&puOs$z_@1`pn2|i_RYjcx4J<x}b(l
gheoEt7H(FfRy8JBPZ$R5mAwZ`7K&$Ov>%q2P7&3vB*BFL4(L^B*bAr-rSO2P?4xmx&;uje<mwLV}5X2FCZ^-;#U6g_I?jzrPMR+
sJRBJ7IKxMXg?Ekx)N5NCi@f%O;~D--)|FcP_@hy7tRokmr(`;fi}hL`y)oikf?RXNe1iEdSes6LCLvk7y-#SWF{q?SIz_6ybAm{
^W<U^Li2GBysmh~1QCUv4w>+}$LDjh7uaL+njd)M99sxyod1oXA?{$4OSj%anl(yE(Q|C;kGwusG=TsFItRPcoTR!fcgk=8w@#-G
EtgbI>rOiiPfeQ_SAWS@1)9H@Cd5Jo1@f_#0?=#oI#8fE!cS$1=NM&)t$aGAf3$$VvR>71$;Hu^W_x{LD5D4pT4=H?%k(xp#hl3K
h#;N$4#x9A;}75Ape2ZmNWU<-+{W~*vFxHe_BcOtKfXN8iHZNv|MXLd^iMFRByQKPYcnX&PRyCW{ov+3x+gO}Lct=KtJc}eX?-=$
1kQR-T^$Q$XZ+d{+sp<%O;9gh_cKT#&rCOXcb9SXRZ3xAQ1;`e!Q1Cw>|P&De|fycG$TY}2d>Xju6nPTZ^4?tqH$rhjRCoh{7b6?
g`FP-5i_t=rj;q-;39@N9+*u5GE(4JA|C3^8FZj7xP<J1X#6Y1PZxjhjPL$&SxA5X><VR9h~46phft1+>}UJz!h%}jV}RITi!M%&
asiX!E)1dgf=q`Bl+JyEH=T(ICG|SgNE+`WBc`Ve1{<(}fGUX2E<e!oqSh-Any%`&j_MlzPEe`xB0i+xU3U)En0+6GQQ8`nVx<xn
_Y>sS0KS$Isj@=p3X`6Kl-F!DcNy?rJmsIly!`=4;e(R5$*`3ca0PU;SMpG{4NE@`M?-@K5k@HeACg?t62|E>jzR_$Bb^j<_cPX@
dxek2jt+Tkhh$~hZ*DLz48tc2dhTT(v=`of^#zHXwzT$-gLnFtC(m(C$@xwa9)7#TtJf|zD<^kM6NUPjhyw0629njNmX3G|4cHii
aREk0!W$dUUwu^(!yd7<N<AX$We6vwr{DPD?l1rnRIT1hOOHOV^wh(&r|FwF<Lq52%1x<_hBY)bH}<|@>XdxcVD~Icpv#9*zd%Tb
jK1KiA)djA&g4S0XOYb0cZw21G{A^g!PQu#{;m{s?=2hr2_879zTsmGTH968g6yNU>Ws24-Ho)PO8DOZ)N4}@)%6(e+eawCw#5Uj
0kDmK?rccO_KKUW2>GO-PFO}Ry#`p_(?>bebkuL|cf;)(pCxfHGVVg=HQ5tMY^|qeCEPwwFlyVDUOB@mxd*<9HGS%)|Joa0;q8mM
%HOWDWdErv53U!97|+G+J<a*S+QdJoqxd)D9q`eq;Rj;3oE4QGX*5|f+I_Wy?1^fGD{iyzBmpO)E`l0;#Hu%H=KbqQ1d@BeAniL}
f!^M-A=KqhOzvDS5#TnAZ>(c3%ruyetB9g1kXK=)k$6^%&quMDtm0El3L01eG$<kbyB6UF*q(7?K6V@s{Q*_kpZ0UAfO^^<2SSEM
(3ng0?>S(cVn`P*!4_-=fo$v#{(jOboi3aTQ|{k!2dlg0Ev<{dO-ax{G7C+(rh|ajn;?*by;8VQm&QA(liw;N6vslUlYjj1X`N8y
PyN35!ubJEisV;hn!D>SKRy8}N)w=_E~1Z%_s^;)jI7K$O+9VJzh6rkE?O#@sJ9iev#x<yV31mE7J=UKP1O2n#9qs!+!*-+*X4Y0
e2JoWV-aoaDpo5ch_oseuLA4cOWdie6C{hsQQvav{e)m-_G08;5aLqeoW{-}N^93Ew`PD!T0PaK-w!<m21pR~UkTZvB82w|DaxOK
n%WM_18-KyYn<OOMg>P}^$&Fk)^kz<=C1Jk1_B5o<sCLc<L>i16mO=3CuC&WxYzTC!ZG=}`%%$Zr5lt_i(D8Jj*BKzF-RI7)zyH!
iWfCP!d<hb_4Rydne1SDJmL(Ko}eX>kiuwUU&q6F($oF3*vj$6xsP+;npvq23nbI940Gf|`iJ!41?V~fBT?3={JoNO#%Nnj*r1vJ
<iNv^;tttDH`Sn4_6Y{LuUxC(MDP?ZJZRL$)^Xg{K5k*OQncL!#VdnpVwD%F^t~Oif*2^Y(QnDKsN@+1m9{Tsu=67;#$KjkPGIN<
dOk2YE-npk79p0RLR-x8Q)2{lzjQnu!Z~s}K7Q54NW%8%SwM%<cg}0$)P(+w79M(Nte@UZ-AY<W>dG75W%PP8pX3f8m;C-}W?U|N
nHA7Y<VU0+&^PA);DDn#p6>U6;LRFFYolul0^M&dFIbg>dfadw06C_xNG~;vk~^~}!3RB)fM@c^KWrlB(+%(-C=aAOgfo-=yYh(j
-x!8L{q->Wy)sp%l>eaw-1O>C38I7Rjj!8>u93_XiLU8;QoZo5^U0Kh4hvexy-KE!^McMY0kza|OmavZbRUfFTT7+2O+Q%HeyE#-
;>=2^9WxJm!e=v($CzkfM;kUeydLB#31`OvH|2>9I8Vjnm3AL4c`$nKt$na9h=?n*M)-=Eo%oL}b`HrDqF%miwpTp7hDT;Jv;o%`
>n>&sxFH;cBJ(PVv}T;9&zxh<oRR1n=gA0MX_`{%E+Xhu%IPI9RVw^_>j%ibjtq!>G|@FJ-z@x^#9dUvPwWvL`O{sHAb|gB=a|P#
oABT0uaYP1&ML<KYLhu(2xyS6AlT&n*R$2uU;rl9q9clKdvyN?!sA>Ki}Kf8PD<)@aX~aylCT2PZBS$oICN`Tx4B$3`nv|W!Z{fn
*-^L5qx0jFXdb=gd28pECk0dEX^s(;wdbiaQ)5!2r63IWU0O4?zaf5oD-#Pj&HHJb)oA?sF!npZ!*F<c5lRmA5Y0kO01xu>KG{y4
)~?Tvt**V_K5uDRXn&vslNGP8Bwn>Bi3G>7*JpMxzXTPei|FeV&ncB>$DLe|v^#Aj$mVhp(6bgsB>;hEGisIT=yGvsWQ@EV{zT@z
oz28efS|@{Sn%NPeh~UE>|r)G8J0L*jMkX5GWWbMl$j_S{d435m$Yk5a*VA?7osI-MGM=Ewd$D%&2F|{JAvY?o(V!}5k7+cOL0Qq
7<6^@;E&P{bTKMWil8~yT<)bW`pScH-Z%JIY&jp-wdKH_&{;%VwN@rNYq_`p00000koztU_%3(+00F&h#F_yB3_EivvBYQl0ssI2
00dcD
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
    return np.column_stack(parts) / 4096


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
    for _ in range(5):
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
    print("Integer Gram factors", len(blocks), flush=True)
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
    print("Shell orbit count and minimum residual in units of 10^-12",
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
    (4224, 147456, 12445104828370),
    (30336, 1076736, 478544166014),
    (54, 3840, 70441138154),
    (5760, 1052160, -3385405273788),
    (4608, 9216, 56852202561208),
    (13440, 1059840, -596940457387),
    (12928, 148224, 580871876231),
    (7680, 30720, -2487197338550),
    (18, 1536, 22629393743320),
    (26241, 28416, 864957063135),
    (6, 384, -14979002845153),
    (5633, 26880, 777178052390),
    (9088, 9473, 868140325904),
    (8064, 1052289, 757463653121),
    (32640, 1076865, 254124403560),
    (31104, 1056257, 1730677155737),
    (6528, 151553, 442689964304),
    (26496, 28161, -1717583311767),
    (5888, 26625, 3880226405696),
    (32385, 1077120, 489804974488),
    (6273, 159744, -6047644068219),
    (30849, 1056512, 640060876384),
    (16000, 1060480, -2678271483296),
    (6784, 151808, 577024817169),
    (13824, 27136, 109575023032),
    (31360, 1064448, -1043365933629),
    (7809, 1052544, 3181374779559),
    (14464, 152064, -1854139962323),
    (30, 1920, 7929594553733),
    (11649, 12160, 1643125278833),
    (6, 768, 6368329050983),
    (15489, 1060224, 4302152552980),
    (9600, 11265, -342964794330),
    (4737, 155904, 10908006154762),
    (14977, 160512, 1275369598812),
    (6912, 14337, 623570880149),
    (16128, 31233, -1454552628678),
    (4992, 147713, -75750207565),
    (13953, 1060608, 2074175446719),
    (15744, 1059969, 2130870198792),
    (15873, 31488, 1405815611759),
    (6657, 14592, -7986192232153),
    (15232, 152321, 1363228516999),
    (14208, 1060353, 361372759381),
    (4865, 9984, 1224601484419),
    (9345, 11520, 5044525592039),
    (27265, 27520, 396833805640),
    (184577, 192768, 1912299683741),
    (1064577, 1064832, 1165878755114),
    (9345, 9856, 5535426285428),
    (238, 3970, -4384310719968),
    (4481, 155649, 3272882874071),
    (30593, 1076993, -165333863658),
    (166, 1666, 4681663184476),
    (6017, 1052417, 2266304329136),
    (270, 900, -15801590731311),
    (13185, 156417, -3767553691089),
    (13697, 1060097, -4421564733570),
    (7937, 30977, -6359481588394),
    (172, 1794, -3095678327409),
    (142, 898, 13327003540507),
    (14081, 27393, -310189313850),
    (7041, 160001, -6323964728899),
    (16257, 1060737, -748917681573),
    (31617, 1064705, -2570240964805),
    (4865, 9729, -2347617210064),
    (14721, 160257, -2985520183053),
    (10113, 12033, 13028940245446),
    (456, 1542, -16698094434696),
    (330, 1668, -17804308571144),
    (1614, 1992, 4172474116492),
    (492, 3846, 15857047359149),
    (424, 802, -26214533117461),
    (1582, 1956, -1768695727422),
    (462, 1926, 9594559858914),
    (1644, 3876, 7360659728798),
    (396, 774, -17171099397653),
    (1774, 4006, -3091796321706),
    (1708, 1830, 1501514008473),
    (804, 1548, -5964030326037),
    (490, 1954, 13916572074249),
    (430, 1930, -19574901463958),
    (1740, 1866, 6427255808624),
    (814, 1932, -12475069441665),
    (1902, 4012, -10363118603476),
    (934, 1678, 16440820800626),
    (876, 3852, -47652392223900),
    (940, 1806, -53979964193249),
    (996, 1834, 9099972826106),
    (1006, 3982, 8276901727839),
    (2028, 3886, -6316296816629)]

if __name__ == "__main__":
    left = do_lower()
    right = upper()
    assert 0 < F(left) < right == F(UPPER)
    print(json.dumps({"interval": [left, str(right)]}))
