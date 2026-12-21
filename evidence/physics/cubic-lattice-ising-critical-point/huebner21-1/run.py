# SPDX-License-Identifier: Apache-2.0
"""Cubic Ising enclosure, huebner21, 21 December 2026.
Based on PR 293392 and the upstream work identified in README.md.
Adds a source bound, colored path moments and a degree-25 test with transfer correction.
The complete comparison data and all witnesses are inline.
"""
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[var]="1"
if not __debug__:
    raise RuntimeError("Run with assertions enabled")
import json, base64, zlib

def numeric_data(data):
    # The packed tables are plain JSON arrays of witness data.
    return json.loads(zlib.decompress(base64.b85decode("".join(data.split()))))

def lower_certificate():
    # SPDX-License-Identifier: Apache-2.0
    # Experimental variant of Ajaypal260 PR #286310 (f5a27521f8bf0050671a5084450ce33ebbe20dc9).
    # Modified by Codex on 2026-12-14. See README for the changed trial and weights.
    """An odd-moment bound for the simple cubic Ising model.

    The order of sites, symmetry and Walsh helpers, and the initial comparison
    graphs are adapted from mrcoven94's #284590 (Apache-2.0). See README.md.
    Here we change the trial, comparison graph, comparison strength, tests
    and integer multipliers of the previous certificate.
    """

    import math
    import os
    import sys
    from fractions import Fraction as F
    from itertools import permutations, product

    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[variable] = "1"

    import numpy as np  # noqa: E402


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
        which = np.empty(N, np.int64)
        inv = []
        for j, g in enumerate(GROUP):
            which[images([i - 7 for i in g[7:]])[reps]] = j
            inv.append(images([g.index(i) for i in range(7)]))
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


    def marginal(order, negative, keep, anchor, permutation, ratio):
        """Contract the exterior with marked spins visible, then transform once."""
        n = len(order)
        check(len(set(order)) == n and sorted(permutation) == list(range(n)))
        check(all(len(x) == 3 and all(isinstance(v, int) for v in x)
                  and length(x) >= 2 for x in order))
        check(0 < keep < N and 0 < anchor <= keep and anchor & keep == anchor)
        marks = [order.index(S[t]) for t in bits(keep)]
        pins = [order.index(S[t]) for t in bits(anchor)]
        # Axes for marked spins are in descending order so the least bit
        # varies fastest. The positive sign is stored at index zero.
        live = [x for x in marks if x not in pins][::-1]
        elim = [x for x in permutation if x not in marks]
        rank = {x: j for j, x in enumerate(elim+live)}
        edges = []
        for i, x in enumerate(order):
            for j, y in enumerate(order[:i]):
                if adjacent(x, y):
                    edges.append((i, j, negative & 1))
                    negative >>= 1
        check(negative == 0 and n+len(edges) < 900)
        check(1 < ratio < 2 and int(ratio*UNIT) == ratio*UNIT)

        def contract(fixed):
            factors = []
            for i, j, s in edges:
                u = sorted([x for x in (i, j) if x not in fixed], key=rank.get)
                c = s ^ fixed.get(i, 0) ^ fixed.get(j, 0)
                if len(u) == 2:
                    a = np.array([[ratio, 1.0], [1.0, ratio]])
                    if c:
                        a = a[::-1]
                elif len(u) == 1:
                    a = np.array([1.0, ratio] if c else [ratio, 1.0])
                else:
                    a = np.array(1.0 if c else ratio)
                factors.append((u, a))
            for site in elim+[None]:
                chosen = [(u, a) for u, a in factors if site is None or site in u]
                factors = [(u, a) for u, a in factors if site is not None and site not in u]
                scope = sorted(set(x for u, _ in chosen for x in u), key=rank.get)
                check(len(scope) <= 23)
                if site is None:
                    check(scope == live)
                else:
                    check(scope[0] == site)
                value = np.array(1.0)
                for u, arr in chosen:
                    value = value * arr.reshape(tuple(2 if t in u else 1 for t in scope))
                if site is None:
                    return value.reshape(-1)
                factors.append((scope[1:], value[0]+value[1]))

        off = [1 << marks.index(x) for x in pins]
        dest = images([marks.index(x) for x in reversed(live)])
        full = 1 << len(marks)
        weights = np.empty(full)
        for z in range(0, 1 << len(pins), 2):
            v = contract({x: (z >> i) & 1 for i, x in enumerate(pins)})
            loc = dest + sum(off[i] for i in bits(z))
            weights[loc] = v
            weights[full-1-loc] = v  # Global flip
        transform(weights)
        check(weights[0] > 0)
        return {int(u): math.floor(2**60 * (float(w)/float(weights[0])))
                for u, w in zip(images(list(bits(keep))), weights, strict=True)
                if int(u).bit_count() % 2 == 0}

    def validate():
        check(sys.float_info.radix == 2 and sys.float_info.mant_dig == 53)
        check(sys.float_info.rounds == 1 and np.finfo(np.float64).nmant == 52)
        check(UNIT < REF < LOCAL < 2*UNIT)
        t = F(LOCAL-UNIT, LOCAL+UNIT)
        check(sum(t**j/j for j in range(1, 31, 2)) > F(LOWER) > 0)
        check(MARGIN > 0)
        terms = [(1, -MARGIN)]
        for a, b, w in EQUALITIES:
            check(congruent(a, b))
            terms.extend([(a, -w), (b, w)])
        poly, _ = local(LOCAL, terms, 1)
        den = 128*N*(LOCAL*UNIT)**18
        residual = {a: p*2**60 for a, p in poly.items() if a.bit_count() % 2}
        check(len(residual) == 3220)
        for order, negative, keep, pin, perm, rows in SYSTEMS:
            if not rows:
                continue
            moment = marginal(order, negative, keep, pin, perm, REF/UNIT)
            check(moment[0] == 2**60)
            for a, q, s, w in rows:
                check(0 <= a < N and a.bit_count() % 2 == 1)
                check(0 <= q < N and keep & q == q and s & q == s and w > 0)
                u = q
                while True:
                    if u.bit_count() % 2 == 0:
                        mask = a ^ u
                        j = int(ORBIT[mask])
                        sign = -1 if (s & u).bit_count() % 2 else 1
                        residual[j] -= w * den * sign * moment[u]
                        if u:
                            residual[j] -= w * den * 2**19
                    if not u:
                        break
                    u = (u-1) & q
        deficit = sum(a.bit_count()*max(0, -v) for a, v in residual.items())
        err = deficit
        print("margin and upper bound on total error in the same units",
              MARGIN, (err + den*2**60 - 1)//(den*2**60),file=sys.stderr)
        check(err <= 100000*den*2**60)
        check(MARGIN==1410115789 and UNIT==2**40 and LOCAL==1701093239563)
        return EQUALITIES


    # Integer certificate
    LOWER = '0.21820251'
    LOCAL = 1701093239563
    REF = 1701050678742
    MARGIN = 1410115789
    EQUALITIES = [[4736,147712,-38452864182771],[13952,1060352,-5171501205607],[1664,1792,70012730806928],
     [5632,26624,-16641329783627],[7808,1052288,2522705539128],[30848,1056256,-1832300143804],[26240,28160,
     -1550794115469],[32384,1076864,542787947716],[6272,151552,-13162239684787],[6656,14336,-9611084646536],
     [62,3968,3129102998962],[15872,31232,1782644831623],[15488,1059968,-574216271005],[9344,11264,
     -17571928028531],[4225,155648,75241306038339],[14976,152320,758499421159],[30337,1076992,
     -1227625793058],[4864,9472,25032305328803],[14,8960,-23933128226084],[30592,1076737,-226179698557],
     [5761,1052416,20353185519185],[4480,147457,-2857617240306],[1080961,1081216,-7909284159],[184321,
     192512,149734795133],[13696,1059841,13630025606880],[26113,26368,2080594958749],[7681,30976,
     -14706425286923],[12929,156416,3080076116681],[7936,30721,-21573628518300],[13184,148225,
     13396060913168],[14465,160256,11788968720682],[14080,27137,15317662684534],[1064065,1064320,
     -609864504121],[16001,1060736,-2594036134058],[13441,1060096,10562993791224],[6016,1052161,
     12481509584431],[9857,12032,49545809363477],[31361,1064704,-3726780628303],[31616,1064449,
     853550404591],[6785,160000,-1959947382228],[7040,151809,-10968338395020],[769,896,-54021695651217],
     [14720,152065,11664023433008],[13825,27392,4996446785880],[4609,9728,77968966617304],[26753,27008,
     -2627213499574],[28289,28544,-178919563001],[32257,32512,-1232581151949],[16256,1060481,
     -3492775082144],[185089,193280,-1299446960182],[6145,6400,27294741916348],[1056385,1056640,
     522711232423],[14849,15104,677893401489],[9601,10112,543959837461],[15361,15616,1946147577162],[11393,
     11648,12075668429441],[385,1664,55739374202947],[4864,9217,-34866536662313],[352,416,-90541354118344],
     [26497,28417,-2428474096318],[31105,1056513,-2432962291933],[32641,1077121,621775084578],[188,3904,
     -13408461364550],[5889,26881,-10113862447784],[6529,159745,4595218637033],[1636,1700,24326725404988],
     [8065,1052545,1052449630813],[220,1984,25856238344009],[1660,3992,18779521996510],[6913,14593,
     193512655194360],[16129,31489,16623526111685],[1624,1688,37153095721619],[152,1600,-202172730539697],
     [14209,1060609,5348476968716],[15745,1060225,11613548038218],[4993,155905,-175219900846611],[15233,
     160513,9801173735783],[9601,11521,-142838148500615],[140,832,45315802893056],[9089,9985,
     -158489055850670],[880,944,71744226347379],[196,448,-26265136278844],[280,1540,-482614968334495],[472,
     1732,46213026163196],[1580,1828,-103197494756033],[1724,3928,-45768457384294],[508,4036,
     -8370460723159],[376,1952,7034590184306],[412,1860,137452762806704],[1564,1816,291153045620104],[440,
     1888,56574477470615],[484,1736,24676416708948],[3964,4028,-2600439938962],[844,908,-145707769947546],
     [2,128,1276479773269452],[1912,1976,-40907472475943],[488,976,25240024796651],[1772,2020,
     9674155004405],[856,1676,-99601999045068],[460,964,-162007442136860],[296,784,-636938976468004],[892,
     3980,-10691169756722],[852,916,13341304949257],[796,1804,139994047903039],[820,1832,13083433434893],
     [1756,2008,9696290351597],[956,3916,27910506621464],[1852,3868,-31531413048307],[1884,1948,
     10899284791336],[920,1612,371528678342562],[1012,2024,-13614632527221],[988,1996,-39945735614364],
     [1900,1964,86264312903773],[2044,4060,127472279261],[128,256,1000000000000000]]
    SYSTEMS = [(list(map(tuple, order)),neg,keep,pin,perm,rows) for order,neg,keep,pin,perm,rows in numeric_data("""
c-n-W39{t4u4Fe9Va9n_OWE81HX6r4Nu=WD@BXi=vQi3(B0&&?!|~sL|NWOg-}DLp`}`L^-(r8ZKiOZ{ANjj){zU&n{G?CvyYeU7ANY&!`kQF?>rcV|
z!lwXKi0pKJ!ah;KhYn|v#%$|b!olbe!nj1K7V5LKQUSjz%B*9Pq(G(57%AS{rbRl-}8*?ar#rd@4G%fuVL?l{5}`gw_M}Q>ofI&xMm_>6Y*U`OP_mW
X?<O}p3c-q{owhg`>%N6{dd<7(t1Jg@8HGP^L;)2BeUNg*AhRYxz{zU+5fJwYk=2Vw!6OfZSj(paDCz}BH><zZL;FEY~h-$YrVH+PHPRWkzPxsPu<ou
-Q&sku=6E+_e|f*obF$I<1?suPiXwyzgeGk3qiQ$J3rU%4-EIK;&s#aS)1?ugZuUOPu4h|VSMk`f1laR_us`!;P2snAE`~-OypY>?%jL6B5hAwQW35{
oRgWZf#>@R^8KuIt^6hA_iChjmptF`h`=M|kEXe&EnFh{?0{!}E-i9R<Fkl|^xU(&ZPT>v>t{Od4g2hoa82YRDe=B|3&XQgx2n0f=PeAk?B3&!_qg+=
A#SO9L?d1gxTpV?&qtCTLA&?xwnxG<8INQ<-?44TaBrMvGo@QwT}%6YWbWC1_gdY0_xZqQ^F1r@Y_m%Y?`Qbm{qNIbi=~zpN)BPB-bxR-SNqSNb1W&@
-}X{kZKL*BL!Tv#R8yK`jNW6JHQWEMbCelUiEYkU<LK#A!mOX1?6u?5!e@+6%<(h&r?gKQACuzLKg}lJ{uj$9*H6!%);{*qPq8n`_Fs07J;Q!!512Ls
A%1%M%<-`&#V|j^9%z3ZZNJ#P+15UEySaX*{j1nRZSUGYZLQlUO^&)|KP>h}{>z49qlo>J=cj&3{fzmUc8RGT_Po$O)&3RZr`QelsE>^%w$HFf+VeyH
R9<ewu>UBZW)BPe(Z*_*>?OgzB!BEH?Kb;m{7id$<jJ3IH`}{H{j~9!_8;A@+8(gmbtpueq3|jFlk6vUhyAF3hTUL~vcIzV)t7LmJ=s1W+MIP86|<G>
ubD}PXA?7+Vg71-xMJ^!jIP_CD-&%GsP_Gd)rz)Swr<m=hZVA~vPbLhdEWf+BNnajR^~c=y1lV8wf3Kt5!erHwxX?bw;%I>!X^7_`yaDp%O9E9YX7#W
we_;!*?-tAHlShuY5%i#F=r+P_G4uFzhtwpq>2a3RK{%fzf$T%ysyj2#MfrBk7P4ZO18z`FXzFx%-Tw*ql{|*T9@;*cjY$upc#7^W5$_Mzb*$`o1%d?
+aG<5)@<XftM)3%o{4(Rd4|?gZ8Pt0why<fw#kMGN*Xp}$5nn?dzjPyYmTg|IUwn_WX0wu+i308$>y|3W!QVxH`!=RN<(R*hgN25Ty8em_Dwe6VSh^Y
Ma70?Lz@iR<Qvhq8MnDI$!a#*oLeyoo$Jl|Cf;036O2BpjU>$L&AFOn<;3%CKJ3=iOX!2k<yHXfqLgi1CP6kKjd4%go{5jLeU0FZZiAdHrL+&bGi+PU
g4#ht)yhI;+qYVYi8$5XYpJQ^JjxohE}9H5tY)iVvKo4e=Y%wNstvn^nQg)gqwWZ^33p<%L|fis3a$lzt4&kpbL|>yU>|7mU!-8G4a7cYJ$2Zqn`uuQ
wSH*JY`?TUoRV!<8&I<)4y`7x_JWv4)IpuKXB(hRRJvBjrgQr0*z@d_VHO(^R|_h#Adfa66QyA*YfCX%oY-yiq<~`RsFq?MmF?r2)}{m$a6n$zjwS&1
=Qxr}YJHv>r%g`CHvO6%7nhRPfReq@M(=}R)(e6p)f4Q8reTuJpq@F<Wu~KTm284d+4syjlJ;%Imgbz9vtEB6CmPZ>g)M#4yZi?M!A-UhHUOKodlzvm
*coJc({`GTWfMg$T`{4Vw)gV?{)a+2t-!K58~OUHaJn<-=5n3y#sB8Af68qXmCx<e9mdhi`@tZ4Opav)-rmOTitM&WeEU?7>vP?l{;&YAVa3hPy}hVq
V5Z9nSZ^ttakkq?@$g{M^MJQOyBX2>^B5z$<9dB^y1d<d{o(sKqw7zPWtBf^cT&P*6{dR@-bNaq74FZv&Cq8khevWa6t{i88JMTjw%L_wvy~4Q@4MTh
o1YaAPevjU)~v+CcL|%BdHv00nQ!jF?R4IzVBUp%cgEvs)L))XIE~KDip_^B`8Y(I0~h{uk<#0{3eUxKeRe!T9-AW_&rro}?mmXSo|vz>xxJxVvg6_V
`JTO|;k3;Ec2%`?4)5aeMK+i7_H5!KT8}AzZI5q!xnEc8<%(NK#N%oIA0ERd2XV<txPEs}UOZg-Ctl;*>&HpiRyQAxSlGAh85@eb<MntlTc}`jejZOS
y`B@_zTn|4KhAtSysfagyJ-{Vc({!Dk;wE2MminL{P<7TH>WKma?e^k-SoFlFHs9el<Dx=zOP`GYw!QzshHtpeuf!It(wu9lNl^+3_EcP|DCcO({_%U
p)u_~`%AOpikTyJCRg*dW-$}kyf3q_%)Z1-w?CQZ)iE1Cvhk<<DvT{0E<13s;yD?U`xZq$maKgIq9{Y(j1!EAfxl*cmz~5I^I`cg^W(mSnG<%x<6*g#
Upb-iY3$G1&L6kq&8(I;go9)!dy&tF%^c+AU|3AKO$jH=9UCmBgg1gmfk$Fa5MD)=Ghw4PKW#*LIrs!gE*b_W9$LXTmXC$|Gvo;35*7Ds@L#fANpq@-
+&#H**}X(OEk+mJk19=WDn2a!5$=lIqU!FE8LId}SY>7mnLC3ohNH>v<&RCdia2)esJbI3&&ft1hgJUB%yMYuN`)+kOs*Ac7Q37<Tw#1C{L0?s*x?5E
><%a%3d@K8grCNox?hD;Ee{Nz4>Q>2(VX59<N;2(=k_kUV&7x;**w_a+jGn{HSw_b$kY07%Ee=iY%NPMFRGbc+RcGL#0Q>Smk*tCnq~`|h?=R5&}V+p
v%R$F)6MW~<}b~T@hZn6V)ojLGt+7!IHygp-4ptCSrTp@iAjQ8&vUe4CM?^mRJ?dDw~F0p-)hEXuFXE2%L9qgWphMKV$Ad$X0w~Ms<9QK1W04H#m};g
&08>kQFe1l&3`O2-wf7ZkJGo8?eg%;$qaV0@y)a7LpHft{WgWTQ!UCSFD>JO+Dm0zvvHU-8!g}6>a?k`50Li}dF_yIn<YTz7=<ch|M_GylFjmM%_Mi)
H?{S}gf0T|SZvPFG3IYnpRHzsq@QLS(}pKClliAztH|Ha%q#87YPW4_j#3=4-vg4SVL)<f$}|r{&a%0f(nD7W!sfJQG*;P`u=^6?MFji5v|bs9$)LFo
wkd5J*k@kf*w8q&vT;MI=C4R&D|9pn#n`4QHh1<k6GpiN6*mDllbt!T!dN!ZbG<3e82#gl`S~V^{3hZ5nNMlYEBH8L#TJ%WW*5tDA5*4zJUxVKHu^w=
1(Pdtg^}21&QiLht|^Sv++{UK*!Han?Y8s;u9EE>^8j=9D}^|QuaC|AhdDGQH7{Z7?A~f>jWuae+e=HTcSW2na{_V6+r9B@0e$0Tydc|mb0!5>))YrJ
e8OR6y@&0Cx?H8(8`|QJk00~Ic=O}7gfp)ct~}M9Ceoo;cGo0siH*ks&rftS?MaW@klxZ^aWi}#>)<x4zUfT)#63X%&ZNaH+jL!gjI**QZH}~5J`xP+
9hJ@Ri1!_MzU`6pj>3me-h85TTXgx1@|WEuNc-2Gq5mT;pYOj*r#+dUz<Ib0;mb@bpU1M>vMcd4jnb2~2xm%T%YCIS_W#a!#a}mgcU{8ne%;>F=8HdT
c!b0si+wXt!zKwo0sGxfT_*V+75J9JTYP+su;owk=bgq&Z<{x7HhFlZfz!Q9;@h2m{H0$v>2blzVes$yi639^dpJ73X|^Xbm9~BQO3gmmz%$493S->v
)onN*nUqbKjtofHVgkD(7<T6>{$z+wH|dokI&v>>7yNq$K>qC%?Ow{JLef7nWpDrZNZfwYZz3t4`QorUC@=pm9*)VOC|@CqJw5c!3+}$%nbdtnZ1yDN
5$}j^7cuN;fVc%%wpdTz_D=YmzU4LtdG{0J9`*=ZJmY_MSjreI#O3Ya%YiU$uJ$i8U;DIk*K8*<WSUtGHPza4u+!MiX|tPVXlBLOi5bjr9{fjZwVU1A
h}ZXQ|L)TcVf!mW$2d%#bkctq6f1Ql_sCAyApgd!{+i^9;iL`aqo#Z-vwpF(KeBC<YciL}4s8-Y8AqlxxAM(nAf@E~m7Vw1Q!i$-%fV^xNf0p4I9nMz
ZuvhMCoQ_)<!K-sMVt+6lz_FP1Ps1Wmt$zIo>_^@VYI&+p3=gvlYgS5Tvwuv_^`QQ-P3F4IbfM)cYg3CMwew+<d_wbHF7rb>Tsw$<&@=P+6}mWO1NEK
XvceyqtvQAC=yEcV{@YLOzbl|X$yC}vgZ=r8JlwC<Pgc;!Zi)cU6PL++z&2MxxSL*WHFbq%F)Cl!+8qD^I$kZIGDXCw<d2f%bSv$n}a+vc?D69n)`Ac
CsGcZvS;<<ens<ST9lK9C0FE#CH!u4neg)lZk19xAJ5bLXOmeg2|J}U%<Qvg4Kt7%!r$WL_DYI~dAF7A=8?=%lrAB&P)ThdFQiIrXwf__#oD=QK1@eU
3npmqEfChnfVRJFxX!$EblkTbsvF)p;~eLyt9ae^TeF`d$tl^=@?#jWQjmF?)f|QmS(dh0xi<Gj$tUJJH*-mBr%iXlf^V!=i+q=6mauJ28SjkO+&)&t
<fN2pTiMKiGrI9fu<Z4%<Zeugrg<M`!h62K>~E9*qLpO>h1$y`j}p>7iHw-dVZKr(p%7nlsJEs#doqhZnzzF*t9)tOI;jxBu=~h^g{;J&8Q``qHf#Kh
+^&he`4u*cGRb+Nc`UNn?dmLKh-ym8I{75mIDL{$yli=9T?4XjoSvPQLlon_oC(pi)w4n7v3*|D=h=kW#3{>Ui>%3Jk<A&lkIC2Hl9?vi)v}4i_7M9Z
a=+6=-jk3%&SC<nah7E6PM^;e&5gdm+}ki)T>i#mz?a7^%Qv3wL}aDy)V{GZ<$;!z<0MW8rl=ei<o(Rs1WlVsy;)X|k)Pk0h8-BU`3Lt;%V~SOJ%zZR
%Hgvg^xp#n=m%>#@NJK2ksiMyZFs3YQR3D`KJa(<Gfy<j25(D8y60^Mq#Y7?n6R6Xln)o=3XR{`raPQ}r`z)8PL}oHd^kuCZt%P1f6|#M+LAeEpf?`2
|LKFI$Mgul*_~HHY_n$8AJS$D#x1FIBF@5=W6K+wDD1Gr6J_^C#XVu^%@oQnPvW~JQ(o}59eo#17h(gOee>r?-)(85Ej5}BKPqe~!T5qlrp<PX8|*E;
083%_wbDDcv7`0MHN3LrRJP2(p8vac`U&FPJdI!9=Y<9f2flC1THSvWw`b*7(l+fOk}XA)UdfdmrWSutetCCT(@)~#NYkZXi~I~eq$drSwjG||S&X<_
^6|)xrO#h!o5OBTZ(}_^({%)Uo_tL_Wc`RU`~y*VrkD=U--dTQGDqnFrAp4sX)xnIlw|)f<7t{bYo{YfjhyVf3T9QL%C%g3sx!4wdK=R$7CX%9;8eB?
jbNs{gJBj)OWCXovrFu6BEi5>&4BA>vXR-bvm59}vcnb|Kz1p{VIW{Ft2THBCJQZv<u8DRX9uzj!-<!ngimqfmq@4M#mpWtlim#ODI^})u;K|6Gc(P!
>_l@`7N}r)V|oN^d*yVp`w!rlRw}5<V#dl9CamIw42*m%TrfoV92n?P`4@Q*#d8~^7Y3$$UBI*E06sVTNzVkl8i53Z?0>VZi$HodG1ap~#ho0mI|&zy
@5CZ63$xbb24K{8IUr=I<d8M|Byvrl)IwRnIJ_ny;)-WtrV>X)M3r{2kqbk#kc75c_%;~u*+G2R`Zx;da;ug{AY5KiT1e?6PifuxBPOUVpMrZx7xe|>
iz}Cd_fQ?*$j_Ad@r01_cb7Lo#>Nv%X3^Pi>{0fGSZ(s3%x%MCt9WOEnEeNo#)ZzjTU!gW7mFF2DJR+Mx-6VnG10^Mtn7!Di^;l7c0$emfMWY10F(;$
TiXw<$~b)9V2_X!lrWL2ITW!ka8cG<NWsXbupMFccriQL;d^ES=WA~;FhLSWAm=%!1KLUsWIS^i5-+ALwARfmH*aIO)m)~DZmuM+5;F+K39!&Gf638h
z{BhYEOYx0lV!V@zysDa;_pCA_NMtiH4JkI(oFj^<aj4iluG0bAXCAica>+@=bF9U6CQ2Fl%C3?DWeeL_7Xf_QyMv#t7Qv2o;&go2G1tao?#Y#H|M1F
@|tw=4>{S#Pv%3p1?8Da#4xu%Cw$F`W0*<Dq3kCK6?03n)CQpu8-RImdHw#F1yVEFrZ`mdPP$S=IkQFV8|AGhB&$azp__kE<;;OSmT1}Y3ALD-7{Nrt
e4L)$$q58NvXWP5Ig^Q+ZNHl{5_~zyjwo^Ft5r-lo5<KbHWI&sSb$BfoOgGP8c=6j7h&E?E=%-^i-i3;<I+~Je;Q`Nafw>g9D*jp#N50m`x=HZa8=h_
=sT*-RyUzEiI7K3o^-NUZ0$gn-t>O~2S{pE;%yEz+ozzOY!1k0mjt|x$dhMP!;mM~*Ls^1T1vCy#5_Frr_c_W)R^rdlJ9ZY|3&hnB^{#>@|f)L2%(N{
Le+*IQ42c$*&c~dLB|)iUE)3)Z?-+BWmm$~&Y5lp-5m0yFTp}^Y}tux*_sZ!!RE0$l+wO@y~JhP7S3Ek8%r>u_U#dvjEQX9l#o*EARuhzOzfUJ)|A_}
vnK_4-p$lP*(P*E_vsT(DB~cu(E7cDOqg`Ya{k!}#tdT#UcXM_Zu&Br*j0NpPY9261KU{pClOSvHV-C$r^1R$VI>;?;964;Nh{i;R+Jc+$tE|nk&8{I
sm^+@C|jtyd(1FqGF??nOPA**($2mO6ChsO$;lL2bl@uR_&V$)bGb>T*inzuM(yDm)5JCcTWX0fQ08iaV~-h*$h~Gtij~94rqZ^RP55LkI)^_wW)r;+
IbvHV;Z2W)%4?xoVG_(L%4>`JHx`)-g=4Z4!fFDzbmeN%AnWvCkK1`3?AR!vaJ7)32>M_WC~a*Aoo!ANe3Zc>_k|&nK(%R%tfo!0Em?DrC{l=yAmmrm
#7^UYaiJF;K|-IJKo`VofUw57)~QL6QP*I`1?Tt(HbsQGQrXY9!Nwwt8p!*aT^Nc-f)bhsoV3GaNt&BUR5Ba&(#8(fjzZg@9-2S|u54Ss6eXh}glVFm
ZBN?Ud_VNa;n=kwa*%xpq}%4PrX?wbFmV$EI?7&&d;+HH71v98i8h@ro6Sh&STThi)>mZ7D-fcpICDgKkX^qNjPHGP={m*j4Q4LbiKw|8lWiM?#J3R<
L$x#3bbyUPnfnHmr4fuy>`ODY&1$aCfrUv_^t0BRofe?6HTay04gwB|i4kIUj+y3mc9^&?F*ZGisl+UfQXKp&z`IRz)K+ARHPxbI^7AH0OEXe4V>cv^
4r9039<%)eNI>SvGd_-sM69a_0@BkZ<^FmS@NwWaWJE~HioyAhHM)h37`6qb>#HXFnz)>Hp)D{m)3yK#OQDW>Sv3)`v{{-$pNu-C#j2_aIw<MNxzfmK
_?l>Jm9b&Hn?Yn7+SYXZ=;ERZ6)YWlXc<xvHY?$on{0cWP^Aq`7#fFh2p@$3ZEDB{U_WH(Y%0<c@4mE%TaXF;YtDl0j%7cR3gC-A6or@`s0CGR(psMf
*#46hOSKS)6q`a@oOYNiBVXnU)<{{Wvoa#v;+pEVrK9+y`~L3DrHgZM>iKb)3`xUIJvy4=H-8Hin9ZIyC5c?$3Qne&*4{J}01rEM)~BhC2-}5Y$$pO9
c9X~In2-Am2-kUP2O*YLUhonDwQ$Rr8T%}x3armOjIb!}uUt~bERMzD{m%(9)(K+1Xd*;DYH$mxQr4BL+gP?|DMc_Dpp+nOmWhp?DhTo|)ub)EnQCS}
!qM<)!T>#J2V5N_+^U~(jkDOcQPkX0>@|a3#g3e7>3DpSEy_+Yt7>qDn6;MwI0HM7C|i!uyL&jccc-+{byS0p;#iC>UiMnodCiS&dDRp$$oi}HaTL`E
(wI9nMYcX}w4tqh=M49j&4Q(LF2r$|mVKF)rZBVFOQzO~tJGWP7U^6(7E+8e+~%=crhwpV_u7+9RoNKZVd1z=#A&mgXtsf$I!F$ZH?-}fR%{)XX{{Y&
&l*#f9_FM;_e^y^5y5ITAvA5r>!7kTOj||88!}{Vq6;O4Z7Jf~*MqB<#6+enpzEZD3%X2Js^E-rjLnWVkt5}zQJeJL`-L2W9Z-#ep`vUJtIgoLY$C_K
QR!t%w2pJugZ<Q(y<^j2Pm94Hjx0y~3Y?J-Suc~y9+sb4L29CCJ_r~kC}t9NY_gXcW?KQ~vdOpA+fCyvZHsAKvBFB;v?%&&39%^}JhJu8gmG*q0QT!q
rA9e;wa;Z*V8URtH)`TcJLlalpt?_XL9)Zz+_<qVKOny;NlNBzl#;jQAIZ1Ga(z<X?ekpn8ms->l=-NeDkQDt>PS_1=03K=ZIv5CMWbrBX3zUMH7>K>
6e1`!4xE0N-Iv>H%WT6d;jp+bMQHYG89ozkSFA(I?TP|Uu>+^>`#cgO!bCF@6%*H0pxq>q(yxi4Bw&_tQ*NDnCvI1vaxCgtaK|uHk9AE&<?GVpuVI$5
5t!jnfE<k9Pa(x^J9im-YovCu_()AQOedIDZ&$2DI-T;i>%I0|VB*`wiA&_(s?BlqK+UzcP)H{Eg#PTHXxaA-DABB(BVItq?S2Uo+5Id(n#)wzh241S
c^OY;RgomU6`boZ+tX}!Q>*6QtW&w(h7VVPLD-H-85HX-F{FJ>V6?7y=UxeCrfE`!b@E~Yb-3ha2KBl*Ct2YG{kYnL>{usgGu|_u^wH+d5y7z2>-IcY
U^b`Z0zDHju*Yq!GW@&_fI!^A^a>`cCpvdti94<MTQ#y5c75Zk+8}S~ophil^XC_*lnxZrnY7$-hEFBPm3z3-9d~}_3Yu?q4|nG6dt?!gg8BSpOVWXm
%v&i|ey*LhEcrKYa3nd7>alAQ!j|cIGI<+H?_dNtb5u_%?I^1XPxZ+6fIG$$y!xsD+(3mFi9z@r*wH65^}t(SHDo)D#yfTSBsbqk$*s~YKI{>%dc*rE
VPj3mX96khbTRS3JMQV%Ke!d1(zSdoW!N&s`QSSFzHnh--Fu|K!V7JC<Oh!o>`tijjc+2IEmxV=NWzAOJ;@{D$vN?jCmF|IHFw`FxAdC=%MTAk*tTxm
a+l%B)b8RHUXaUo-CQ~;HNs!aKrbX@dV&9r0=IX@?N!V7e=<+RfAEXsHxM|zp|}Uj#+G8wF9M98gmt*7dd|Yf^oEmeX~949>-m}2Bh$ZUK+^_;d~t|u
c+0q^KK!DH&;02_>XV$V!_HfRI(66?Xl7fjX390{MDSFI(_&DPZ5+wYA<R~@8SL-O9Enu3!xIqAX2q^fL;%b}G84%hA1FTTfVSH}OyM<{or0ZX*2908
yIonQ>f{k6I#zLf(p{y*5$WI`l?#zyN=g`36=#_tIU8BS?xY!{^t#Z4B(2N@B^BwJMy_}<))3;+!GKX9MSzD&#SMWYhu61Z(F70Pk)Z?%=_xs&l_VfV
ydZ#~5|oOvBN9L&SL#v(6;r9o?vOqFu|~Gh#v}vU!Gfv)i(bD)j0^is0XNZi1W)7*r7{&|Qj)O<wOPElOMynu(FSF3l^%rZ0VkN*FAmJKUrt9!3hS9Y
o128@B)vI3nc0;z%?=?H@rJU6N*k{{WN?O#x!5?!5W?<p0TZ*+u|yH6G-m`+qEd00>a}J(PYKAd*h7NytM=oj(m=VPDj-w!7%9g{T3Oki|0aRaK`7Af
?ZQ-=TSC%15T(al(k)0{m#I{MdnR%i9iE2lv7&&($X#79!=c$GeQu6(B~7MSTh+u4WqQr%mT=g+J={6ni^-JHFd!wFCWa|Nt%?a3y!42C7-cg;Vs=F|
&6qT=jD4hxp-CBQI{-79Pbtu%@WP4cqOga=dB*zm?t>?!W_DmCA}qJ4P)RpP7B>7ILU%TJTXnC-itP0Li--hN+x55;vj}SUbB}%XXib35OxWGOC;8q^
woqLKVAPz3K|(h?Ln*j2iGYKt0Q-NYahliQ-LD~($|^zdQz^uY(35z%8*hKU7$G4MYi7NDadBsuo#9`cag%Bv<kK2~wRS8I2@+pt;Hwagm|v~X5Me~B
?vQSC*FatO(r_ONs?h<XWn9W^&0C|4HkeZ|h663_12vT7fJyEkFhhK`<-W~{P@0aY70?p^xSXn<agpuEqe%+j=dmdzLzr<$RAEKnevQPuyTCZI{XY`e
imJGnJa?Gq(U|uROkIIATQOk>0x7Z7fP;iOZCH5i*@Y1=XNJlq8&C)pB4sU9bKm9CC=MPKW%`iMMJd6RK~~3;Up9|EtG-joTv0n`&aiok3S~o$;{v@t
h2%o&_T(@X=l4f!(+={)UNXoKWQP|MlbrYdvyUXrZ2y?VSZtJvpXF!u>^(w{RM<r*rJLiHqjgIo5<qT+-`nSVTH=-xgi%sr3tmb4@-i=*6E+pxKf%S~
86v!60$ur*Bl8Ta*4OS%5VpXbRr;cGS#zQSS0XLcVs?AN^a#ZLy}rJ6#wM1c90{QWA1b?pQ-;(a3I|H4NSSH}Loj~iNC7fCu}x2yx?F{<d`{Bd5<n&>
$kN$QL=iklLt(k3onw)CQ`V1S26q0lxvt3vA_0+4XOEf{(!IP?2fua>v2XjJN*yq%rz$0TYjl@`0&9zH;mTg}eR0YXyU2bl@}=Pz>PTYBZU~qPB=50;
5`gg#7Ls@p`^KVa*YX7uY;(nDU;6bqG<1-oOtKx6$sSNlQzX&<OzJUgb9wlPBbO7SvHRk#)X+8(S34Dx`Tiz0eU@Vfb82K&)CcH-2*^6}<5Heo28Jdi
Qf8XSY!{tymk`(|aGD~pc7)pp6Qt}40ReJpuQL$14OP@OUQbB~0dr{+hFganEB2_BUbX`<jiu>b?-3IxxhpaAzqZX8^mBX96k<GFao8ICEa_FjGMh2e
sP_1l3DfQ3K_N?<l2nSs?IFXZJ*x7Y{6^vwApvS?%ia^N&F_NIh@6_Hw0RB$z5BfpeAAkZi<SzkjngMxr!umuC5`NW27oUqk!VX?m$89d%_g29ih2mG
GK2PKNo^-!mbIpAtlr7b>tMIZ@T!lIE~%OdqS|R!N<3DfhqVd`NWh?!TCfczH*W>j6%qv;C5|X5LEiw9s<w83&5Ri!wuibh;B0uNLSL&5Fe!9`jL&7k
p3s(VviZd<C&SMPkv+rrOtnP6OIOclf7-TSbEPJ0l!JV(cy4N5X8;(alk>*F#C8dGTJmhuQC(g_;}DoiAlaUPyb0*!t!cUfj&3cGnH*m7LB7oeRBteS
3FyT1_9&(m=Z|@%dY!1U{Y_i?8RO{$4zZr#SgXe|gq^YWb&7)Uq}yT&v-|Rhc8cu2=bV>K8z|A~lu2}Q6?6P?zPbE#(u(nvoy)wjA?KBhevUPuSvuD2
FGzDpBwoi+0#H;LN8C=cM;dJMY+rQKMZ<FjB;T&{t}CBvJAaTk@EVWP9!2w;++%EB6H<oQ60i?Ve}>|glxw$pSZ>wz;=$6}CXZgi58wr>({l>XX@ec@
r%kej%9_jLELxVH+=pqZe?BK?R~FO{&T2BmdH3vflEtz_QNan2jECvntYVGHvb7*Ekcn?Aj|u5&GK<a3oE4b%<kmbEihim)DZ+AO%DuOf%x#W1b7)#A
<+O0wTM_{~24-rlr9%ctB}oPnCtVGjX%yKHZgEmR)E(2~Yh*(XzD5A*Oep$pc#{}Xe!|{oD;sWYwV!ar80>Vb+dN<dlba#4K@>milO+BFPF1qhro#L~
)>-1JR%eMBZ>Fy87^ussTQ826B?wm^4#hExeJl-`?JHIS`(>sG$t#XI>4tkR;Nr>JjU;`-LLi<?n}}EplT&3t?<1tixPf5K45+bIc1ij=UyyXuG|lr0
?hOo3hMFU2A#$sZcUs4epQ}1{Y-f?z4{vFjghNcLm=D1M>(qLzrLn9f*2BKYwywh&{ZJpi*>tFzuOg7^0Ecq3IsDez<SSUWBlYuH!V(`E?fg?D^nC|@
(?QbxC;Rs+H&M25|5F8g2VCPBDBlX0(vwuUWA$4t##vL4&l--jR|4!Td0VZ^o$v@pxl}rt5zfNoEx5e%M2CZnVxxP$DeBVx%s+?<(wh`wug8Dthw@YX
oerLka+jdod5|rSvIpqDKbeA~MCzY>4JW7G85BLLc@7SMty*pmQ{RPUJDJ<gx%`uX`2Im9xIU;nk?Z`EP6)5qc{%vM!cPeN`^#~6ELiwWo4j&xM<vb1
;&*TkzA6rXGfVLgn#sL}DV)UC8&UpIfwb{3JbV{>Y327!Ka^t%4hpq+)I`NMCv|u+CmwwH4-d*6Jr8fX?C=Lk<dM32)x|xDuJl*1{zY7oezPD?9cnp9
^};Lbk~W^oGfDGXY!wdfm!q8Sn~tQ}50Sz<L2>f<r%(L9==aW?+s+WVu}HkrBk3naxEGndn8lyu<;lhOJ=2Hzq#-%ULa%)G|Lmj#PgHA%zbe^jn9S0$
GtGRGPN)ZzND=XFu#<mq=r{1c!%pmJ27ujQ#w!>I`$HB8wF92SOfa+GjN1YX+#Un`AOVL;P?wVr=n9mRIfx>#3r@)3yw_MBsyh;?w}SW4D{+dbvnj0-
wKWL_5!#sr^Qo%BiWf!p45F$NN%&MoBRFZF6J~oMRdVWYQ7{x$N-4gd#g7e6ekvV8CIU}b84}SUKrP%!vka#xA7V!sD`}!4C@13X$|lH7BI#1Iin_?$
IAI`64#SJB!q_Mxa&j_<A@&G@O;dDwE1OY8!%ntmdRY{vcGcmOo%=%7V2i^dDk~DbJgazBRauOKdXZQx$bN|Ny^|B660LfnoNBnJK}$}rp1r!OhE)a^
JoR*uE~wHfdZAczhIHX+?vkpo%B;MIOqFt?oQR$fDam;ynySE5jipSAmtPGL=&kICGy3sk<(?)9k~uF9ho}#5gnCpBAhDrP0pWH}5a@>F3z5WYW)2U)
y6nib?S?`yBvA`w=I|9LJ)VFY5A)ZssVTLpqG)FE#{*W<4Q9ofmp-Z3m;G;^Az}i8YNm{Mw+vj-h7#lb`)h~_f&!xM1jx#LJ!qE16PYKlZ}7}|{us){
C6TNnL(oQmBsQN_$)WC)_w0+xHprQ9WQ51fJu$(_0q`O!rP=E%5$7_u#|t?IOx;F@$6U$Ngll*crVNeF<~Eq-fbcrz*Vi?wC|WlKQq2LVGi}%X_p-~)
`(h%TVC}lz;Gk6HA37*&^2<H?HG71sC#bh%16Dk1%CGUsNn-1?S#4Ci<osH^3bN3KW{zYZ@qYBPu(qkFWTB2#G!#*wT7UQiyhm2T^q)EQ*)v?j>rm}_
RUzgy$q4+dGlQFZE3Qs5qlrC{5Q-Y-3ea4G2PDRINX{XHPj$hgrRowW-=u^pNdkMn`7Iu-4oZL`bQNz_<+d%rgs~vfL98Dj@MnS=FED&~1ykQYux0;1
N_xoBO;QSsph<N_1<pv%!kJEb&f~r$Blv!ZKf&dVk<Cji^uADSMzM`-k3i{?o*{6{w-=vXq;LtItu?fX6H*g?Uj5x74K@8lMu2!twFmO``_O^bb=3%&
FIgJkeNAm6-L9I5LRlw?KB)b&gTJ$CDYKa8L8}tlwEbq6$IrYtohg|jb7Q9uEwCjrjH4Vk;M&Z~o@1_M7q<>Y1?FJGz0!dan!*XLFKj28{t!Tp;0Qb@
qobG}ZK79~sX!S1ZoyFwD`o%>3;eRU;Xy@tEqWMzG))($D#+xC9}WW8!T6X4Y(P;P;YkC9EFIEK=ByGDt4bL(#rh{DB;-&0*U6=g>s7dM2ysZD)^aKW
?KE3BGRlOvJ>m<#`cgDXo`GJq|Mb9{@*(gleujodO+lcf#)&>NEc;xCUkL)$BA#EhY1!tSQYEoTlGW>#Dwyax(wT>%6Ig<SH*1G=(}$bNB?KuwAU^&X
h}Z<LnClZ-TY61!P$n`CCgiQGkfFp_Q5K3Pp@_7JQ?9^1fC_7lz5&i)bW|&u?tIHZ6RbKq7fc_MD!lc@s-6~FLS-|V5Nfv#<X~3>Rw8V_@8n+tES89A
UK<3BpvsO05I0Qp9_4y3y@?f&Co#pi;!?L_Y2XZqIMNP;H|xQ|S(_XHZw|5qGGbVgmvrS8C1u{MMjGFarNXf=c7-pEY|pTxnz}u2OHg6rT>89tVR=%}
D$jDvHnd!vdxUU_AWjd|Eg|E$k&s1Y*UbP{WN}ltvVG8(6moG%QD;+?#rKBnUI+?`>v}tG>+@ie&7G7E2DRQR1WXYPvTxgDhJ^It%GCuwW#O+9MqxmW
My={=H3nH5sv)j3#y=Py;-sp4J3l;Rh6sqri#!p<Ns;miLVEk*k#%I-QkklxOrc-<EoeV^dlWc!8IB*S_s1ghz4$7axRYH;Z;MDhFDQ^+XTqgf6Z}pe
kw1WKo=^5^op|Ik67;v!NDe>I;9go!w(pl3=w3e?7Y;>-O<I)0CY0R)$M^E&weHnBHofgHSs*j?;`!cNAiB>I?6sV6*S42ZC|TqXrHv&;*XKt!Svuup
4oBIZC+Y&TRiY#GmyW4R$6!Nrq-!%l)tLlCWKeWHggUv5KYS*PKNEotyPo}fw>>$JFavB$)JZyPvn%ns^xc%zl@-vwPq<~;G>p0y=VKO$Fid7qB85F^
Ml<)RmL6x$W{Rtk%(FeaODn5CScg&CZVav=nT<#|{4lmCsp~Sc6NJUdivq5BKyb>W8&RY5IP3}~x<cWZN~3$=_ptI1IXk_vkK%6oX19Gw(9e`#YDz!j
95mZ9yq;LZp<x>xoYboGSVkAsBgye@wkBTnd#NYX8)B-=w7D~N?kXK=RCYUJw={^pA9M2A0UZ!ltbG&7vPKJGLaFVL*1ndL!pum5V%Fmvss7RipIYqg
FmOd<AR`s=bDHea^d?mevx6VUYYqfooXR7M+BthE%=JsPz)}slZU6flFa2#AlS&|vQ*uV$Hi()=1qvqfe9f(XYV#0Px&AZpd}W8(xlyFA=ZY`Io;w9(
qb*w~8u6o*+z%kvOs*eO)3(#zFejfB%HNH&Ih?5QxY299xSw|-;TxyDN6GU>_qCI_rJHK^Vr0%gJWOXD!rtg6-K@juLAM`ykev!Gyny|$0Ab$nygSux
{G7>&n^5{7DZ3b@)5&-BS5wvWCPV$+^Rl;yOs}eljURjO=#qaTZ~4_GHN6Ou^P4g(y`s@K-&Wc)3MWJDAN*(WXo&bP0=BbDYWYbelvk(HBP#hD5#94d
>BY?TJ<?j~i1FsLbIbQ6K@Y!l!QrRw;MFEI9^}#CXyo~B-n28Xr5|eMznYl7x~U%ZMB$VEOdh;DoQ8Yfr4wL(=A)i$THG4qo&<&`W7t7z7LI6p{40@?
{>n-1bva@C!^t^!bT9s^{pwE2wkI_AmO0-)`nZI5KiqfmME+L~pK$VG|5QZ$a=h&|Jx5`~&LWrpm1OvB(HizDjr`)X+o`g{C;j#X`r(I5e{jw1&Bo5W
-k#XG^x=~l%RfAC-+e$o#TrK&qwr@pp}z>U^SeJ)-U;b{GumnIRs273I4e<Lh7|Vc#|gRsCxsP6Rv`hgcMm?RMT@sCO)5f&-YiCO?V*Ub<NC8A$z2S<
KoUfcTs_GkdH@eXdqjDL)$ql8=kQoOZKr92@;9saVt$<3Z93JB=#drm7NHs)2**VT?F7ce&-oteItGlmqzsBPmu2tJiu>EWC60P?$dDtSkUhd5hXV20
%OIF&_+td^Cz;_5d7?@TRQBnS`*}08HD|c)&RrK)VFg$FRSq&eR<B|Vr>#~mRpRj8tTlN`AbR>{F-f=J1sBEZH?Rm->l{tNBtg<wc;91po=O<2T4JoW
JVCuTyf;u%E@XOX#YH2nV9cUwQ}3g>dJ)l8i4;yzqJS8fbIp;anW~dXi&3tsiK?wfQ`X2y`baAj)xkIcU{qfjEVSM)!HiMJ!%=aTLuuv|InGKq5UYt<
!J5hc>oBc3kZONIP!Ev|Rt@03@L#$iDz*?r<^TxR9G_lt6mtK0g3y3XA?`lF7LW4<{`+Ekh&W1t6hr+h;UiKzRWQG8B%)s-UF{|z<+xrT54q#hraD?G
b(QtDb%R;`MO?>lv(4TwPK+$RL}ye=#EZet6=3%H^@>bkM^!Imvx%dZQP9!!BS&^XoIVHzn*&G_9IrJOHMoiB5O;@tMwrA+y|!N6Et8D!sj7bY5oyK+
cwD1{V_Cj%fI0!Pl<MB6k4|kqH32p=311XcP<x)>&1@>%?-Snc+;Z_7x;mEnzHN%khFT-OdiMDr-g;ECM+TKt5d0X6<Y4%>XJomVQwaA0k!K+y^=ejc
Q16|AtI<W*yvDvSj+*lbc5W(#Ub(?L?Or#Cj3|o#9#)V7n9pOV*W!p^01hC?#6u&tGV}I?`wJjhFbT=D5X!F!BvV0tnTR8SOAk}1nOO2@16VXu0~Gxb
V-s`}5V;srq(_L(<~n8$60bD{=*FQPFih_U(n;+iWw_=yJ4rmPp1}OKWA)U=Rz&D?Miv+Ns^5^V;RE`oi4l=|8<rEBv3}PUCbl_A5aiGZzCXeXDJ1Qc
Axeimz{?nJ*)`D)A`62u(PT9^TDhzCO?wae1=<*!qfODkyk^EfjhPv(PRQr&EW9Q*US9^!!h}K~s~zlE)De9NPg1VAf(cG=G>9n20}eE^l1661Ol&<<
qFKEa7m+L&X@tX80Kh(^uCG=CotHsX=8n9{Ad#a=`Z}p@ioFzROB}X`D?cl(NZV*+7MdxwG_Jm*7}|gWAkW-ZA7-`E65|EZIGgQ4u*)9chV4YWPhc^J
0^<}U`LJ9Q>ICp4I!U%nC*X4K#FU{bnQ#i48ecnYQ({8;3Q`@#Dp5B%gm{%I%xRuKH3VTHfE6T2;;sOA4#Qqme$|2BO*E%yFw^3Sx7ej{HN;BeR?+Gf
2Q8oN<8aD9!|t{}?5Q2nBaf`Y%L1@~*&=5^cdXT+c>Aq4Ei}!p_(yf#zM=HvtvjG7vRfeES11RHxV5oW5NR6M9x=SP@bzP;KlyQ@Y4vo5H*q#fmw;j?
g)!^6#^Zb?s`TWC-XS5<<Sv&i4p1|)BGB#enw(4mqEW!tE0r0Hv5KKBK-5oLag#4N7{luAyrw<DtgC6S38Jg%ot?uvHycP1NHA&a;AeuS^%g?Y8<qdd
>%aq7qcewCbymmlT45^mereBZyI2Z8bn>3GJe$tgXhuL$#J3BnkBMeNYP)OEbllQX*RYl5OygM6xl-VESleOg4gV%Zwpwqc8v>MKy_0L%zPS1q+ouK{
W37kBP>~%0+BvGY14_&8Iftdol;51{eo5PIQ+>__d!IycDSB$g=4f?O2yF>5+k%=4Q<nXCwFn2@#-UwAjJx=E|0VJ9>CwCOE3H4jO0deB3~qYa4k@V^
Y7^m?dw-@(Q4&q5A7>>ptzArULRs0bbxf8e6X;7*s`FM^I^iVrf%B_i{Dl4dOx?{R@++jb<}Th;8*5s-eIRua^D+R^rIvJh@igd$CR*UI&Z1i{q(F<4
%3eonjLW*PtzNuZ=Q*_(2*5<Q3522G=Gs=6<R$4~CJ~wYk3FEKBu#BI7O-ZCew8_fFV!d#gYjoS?J?^SV8}I1X_oz`Vr<q=q0FrHZ3M!pSJ9rNiqrGU
2yJarR<uE~b38O;zhriq9SG-GbqxqoBZv*eCm!SBQ!s2`@q{kSnfxv-H<p$Q><}nsS0{Tv+t+3&mBzF%**H58zoq8L_kV_DH}t2``W<b^ZxHDL#x9>1
<3+yXBxOTbrdI&MZ+{|mJB>)$LUsAKGgN-}0^Z{R-<_&qLs_Sj8{=tYkbjzb#dovAqa)o8885Hi1K~xElg<$179xyq#{2XW``Qqy-y7(^g)#Hz;O$9!
%Z#)2!yd7`Kj~@icsEgeIyt7J8A#k2LrxrdK10MmL@@CMAKn|9|Nk3sq=QoC`|3IP7llmP(X~GmHanj7gmV8hL{EGFlY<`Rj0T^<-MED^(;h-idsF)F
K`Qj!{}lGXWBv&W{zM1E7QIbxbn%nY`RVev^;`MA8x(GZ1@F#tPuIlnu}j{ZLFv^`<OD+RU;Ao0ellvkGDAO*^6z;uA939H+xKx}NV@A?c3Adr<MzLL
yzCLiS0lbxX!cDuvytTFKgtTe=?vy>xbGwRu!FUa7LP~s_3vNZN5n~!li(J$VL97j--#C4ahn0uRWrPy3I(=Z%)!8X!l8ue+sr%|<Ukcfm2v|n1yv+)
9ZcLq?2??RpZ`{n4%bT^EYxz2NSWfIN^3gimtbmevX)E~HFs}6UOl|0HW2E9t}Yn@7&kR1Uohk%NHrloBC1(^v|wCm>c|Gx?c+9;Fuzd&y*5^(3I%5g
(J27xTr&!;7Parlj*hNEOMldiOxS90&*h_5TOS&+39P-Eg(r_|a_kbT9qQzbH5xqbr#1(xxnPtVC@P)c%_fq-+zNHBz8V)4J*%@fZRI?uid6>1sx!+7
5+0m=X5p%3UPT3#=W1gC$D$f#jMWQ0I<Jf(vSszPAVea3c3JE^-XKrF^X9EEvigivhbvX@5#Q9TWQe=R1D-Nl{{u*4E2jeZBzjPDp;dG}7K>yrRaNy_
4K#v6)PO}oQ1yUrslxD*KNn7^4|R*fT$&;s7oDbrFCx$Y8KH|HX5jv>UXp0*0O<jXo~REr?-^?2?T&yYUo?y{aL_ZD5?QlD!6nM$%|jikdo9`;Hrn}o
NuTQW*Hljn8vDBHAJL#G6$SkSN=PRfCuW~b?Fj*AK&)uqJ#~*}f+n}bhX|aS;>3;jLlH>@ZEe|OarYZoWJ(LDSRG)R9U%%IB1A@%SAwy`3s&W9t6pXA
^JuQ*Sn~+-B+wx*h2@fGO{1{eQN-7H*Fgl++bjx_=(AWec$zly@-4+LKzM;P2tj&t>dh||idOm#W`EwHtr8GV^H(Uug;BToBe2dJD3@7PmJN3S*qY!N
5W4rxE`Q14hG9-d)7|dAhM<B0<q6D_#^Z^Q2>Trbn+apGA#gwlHqooYqaJG_v)lSa{%u(u@v+22k-oCZ-*Mye&vR|2np49=!|Cw2uC{|!knyR)ZD@yx
*R}1v^nIX^^dlOV1PhNZ4@Uo-Dwu#Fq1Y~?yn2d@#NO4k{2DbqO@Q=4!W5i|GzPVM3CVf=6-cL%Jbrq(!~<N_2h<xxWyvW$B8(VF9&l{<$dcF_r~>jh
q@)_jOpdxvM9n5xL=U14<=^0-MoaNW@y4X=GI0+~u?qL<a$6#|q`^6s(AqX3rDYZL`m?o}#qUvh4An`@w8IAPS&=7M#U>Lvq~Dt`N|J*{)~MPpHty!q
N*)neETUEZ&@sw%Zj1eVxmwACu<HdZdUi=(JC?Ufu~D|49hG(~y|TcWgoNXQ;VxYu2d*Jx1Xd$xzWu4p$l3sTQP1ByTrG&86Qawm$7k-DguIM>1t|}_
Icp{eFx$*3*GHx>P#o`!OOi_^u9jkHSQRmDTCpehiy;`ZfhKR|a6Ogrn35pDK;W@6-tEE4eIf7>KR$$XNNaFuZ3^e5yy+oMghaa%rU~sZ^N*I|D(F1O
xV4AoSZX+-eGpMNPHaedtH*v!^m2nm%4u)z)?nV+AjS>s@b2sUbRGX`7au<xr{RfoI%zA@)}J!{v}wyfhT~p^dGJhrH(uAB*fF1O_TC5Y4L{f_NAsI*
GJpQ)ul?>IpB{)vzS$LjnvUNnhxjKkW_VSleqXKVkM5C2W%XX0y5St2@BHa<|5HHyfI)tkJ-23`FA&lJP)ZNr?(kbqbVoXi^uts8e{hb*jlXt>qND>W
la9*K^F=Q%)EyOaM@ZtUonQPZXa2@F7wO|No<V>YHRtJ#z2PNCk^D}_`#}G;j){M_ZTzc~dfa-Ne*fK5^F-@xfSm91_IOr0Z+r80dgBoQ`JRB5U)0eL
@MgnY?QJ3ByMblgQ99u&;5E~jEFZ04=srLd48;_*J4^J#qD672l&YvLvk0_iZK~O&kqPbO;AM&GO<e5Q62ThA_aHJU->`q=5Jok-tKL3*c<m@?3Ot*E
&qe8rqhW;9z->w1T0A+`C$66;b?`E~N^-kHUep!N!64qK5Ysuy&Fqf#XhQMe9^s`<?|@FMUtJt=cjOahRp9Db)clfA`BagIjs;~=SM{-cv*<2ci1I$W
xJ<*Rdr!h3FBYJHz%sO6%wC8qq7i)3<@~CjxtwS@fx_SjKN42w_2_-Z)$wqOvvsU`*5qDqcFxc=ALleV*(wEKINn9BFs%ngyb4`^_gdp3myRBgDtWEy
btL~O4W~_mPSMWb<Ye^Q9XgH0-exOLn-z!XZ#OjJ@8l4Ix^TInu)hNOF}op9>kUm++HY9rJq2Cl>E{?Tp4S<p-#}3gG*-%!P(8&RqJg5wgdC8)%%0#?
ME(SKMQQY<On&HqNy>TM-=G_yYiUl>cD=z2>Q9#;Y){S&wx%MonSBU;gEFmyex(kF=@`jC+BJ{DikS^)7F_qnPb4ffh(WbD<qD97R&VV>3Q{v@7UmGB
9`iku+vBI^?A=qGa}cOX-4dz9_as~t$EYf-DgBIOg94;ejE&wPB+eOIp`|-CHl(nV+;G}>m1~LZno2X_4r^XE!ZeVvB$+`e?T3CB#ceX$yZGRh`lbNB
WO5w~#{wh;iqi?83fHJcI{HwE<$!?@qz6dfsz)GRewpew;WU{VS`-4MkvTC#Qf!}2E@V@LlA_-$P9YndnlZGO=W^SSEh&VFKfrttvvbqpYUQVz99n9s
Ghu;DYtp)DyguH3jtnQ5KY2~x7Dom#wl(Q#s-45}b;Z9f52)G9QD2pYT@i&s*0sxV6f2`BFGVsoMbE7K9r{A83Mnu3SCfMRmjdS*`Q+3a+s-^N|8(kk
1{r+%`Y9Vtu`cnGeQbb}ikvsK-mUg1mpbngIxDQaOmZ||-yG^b+>Upt2_AVu2<Tu&S}qnxZwUaEyJ)3ED9Klec4<AI$<p&}Wr!$Ds&I01HZq|GKKygI
({0+CMKdo#<u6q7sokG5Zz<q_Z{hVVDJ20QlUmgBpkyDJaJ7`FOsjssC=IV>ayFUJM|n|iidjsG%nr<wHifj)m{E}mS9FY>B5)WQCayePK<cxs@GLTQ
kOsn<SRZjLLsKihKoX?(YI(h`9}oxyvXay`xy9VWd`V;HKuH;iaIbVNNEQ^NdvCN%Gsk1LwUH(t1icoV9^tu8&EC46iu#nKUB<y{KygMFm2SVBoA!{e
*NVqUMt2_EHKbBkwzCeJA1N4feF_!T)%%hHP8^pyTPKG4a#c`vSzBY<vPEr)1pBOFxNDo9#T)L5GC{&vx>}l+ZBKFhH}QH7)9t68E3W6%&}%^MP*Yz{
<d)Ofn|PFq`YFECf43=_Pj_JBt|?CzGXA5q=4dN^XDRZFNa*o{!s8*m8Tqe-&_laa&RkqR_^+N)ovXa(mE^sdke<X%Ig5Xe97j0oX!dHK^jNs%$yDZ(
xGH}Rq<?w0Jy|s}Pi;Wn$}wK4+ow|FVRX8a#O3q}&;0UTixZAKaK4?5a$xK8XCtBtXHGP4=6`s#Ac=R8QTSmi+tQfjaonE23P1kVkutwmVz0K!?=);W
siDHoX_oi=a(HTl!c+Vd4$tjLMTTpE;}hzL{~-Q4Jolp>A)P+c5C7Lb%BS4mfF9(%DlNQRw|v%+JvsRYr11EG;oThL$)l#vyK~KNRZslMKR*RK<#Y1I
g<ra?ykRSjlB@9MeL9M4ev_xK(w!|ITu!h+esie3DuUkm=Jc-TNxMeMCywL5d8Bvd`1|Ul5|7q0PfY0ui)`d)X|Hk0uU0!-c~*KQ!oxqP!P3FywS!xJ
t7r0yNA8_Xe`+?5W>WD*EA|k+<=>*Ty=~Gr{=1jVR)6?g@bl`fv(c1MmqWL?E_at2ZaiJG7pj|}Q=MFGfVxpB%tdKsjyrxT9Z<=wx?yOKY~ED_nh<B8
%IbvTetK8-lQ(5mT8I!!{9H~ai@%K_phUC$<cQ}_?Y@&ysXRz2QbiY31+!?Urs_VNE-I};4=PDM<U2m9!J*J6DR@9ZOjbs9b}uDSm_nWG<luLYY^d|4
cW#-=moHwduADMFS_-!lWEkC(x#Sj`=Wv@>=&0gGBoZ_@ByK|Fz}|paqE;i$4o0q**ahiabz_-#;gd25MYT(5C5+W~#QDIybSB)5Wt7+stD=gq3H)V*
R#v**)7$EB5*C>k0zmb1cAhWQ+9WT_>fTmGwKoJex(7C*n9|%&9gYf^i`;7}gAQ`LI(&fYD`#D6Y4ti`=)nt)hDxQBF|R-gRF>0(?}iIUjlO9G4ueS_
UQuveXF+iqLQ;d?FzNA*=7rq`nuRRZGI!$Pg)pBpuB?@AS;FtP;3vazV)mzJr1x8fa_57D8bt!x9d29?=r2@WMkWdne8M3UDpZ;5>=(_ih#>95Vy$O2
VUHmYArkCKW9e04-;{`(zN8<L;E*7vF+I`)=`qW}O3>l&12P$IFKBn%9ffo&(pu47E(ifka6-9IqxTJUB|<xKltNWVzp5e-1!wSL5Q%^jJ%)o*Ev+$T
l~n-DNHfu-7&iNHEE2UOrU^i_!0Qmh^AQl}tFDK#n~|XJEiiF;l9$bJEzx>Lpa(bUWG@Xulg#0nLnxNp08!A%smY}=|0ijX64o-D=b=+Pv@)kQ5fW|i
9nhpzf~Ca8qTI_0Xcsx6+lmbUoDCtT;jA_$mVQ}8^l+L7`Sk*bN&skuTSXyXCW!0q!vf>FBnwVtS~f<K&7<7Ug}MqZ9ieZjV;D}O|9q4>7=gN}5eh88
r5;8b0tmSLXJWg3*vt>bl76NZJhhVE0}lHz9IDW~^M^JWv<)fr8sNb%>m3~hvmP;n5}vuyDtWFhtUMxI<D@1Dl?}jYLenv>&rG7oBbN@ZGs7rj^j$(q
yWT+m*$lzOT;(-Vmun-aPxWkwtVr}6sz6BK{?H_ur*(&E631jHda!mWWntt^!+Lvtq)!xyHrII6eWAY9Co@RLHswYWm~|5#`-XXZKwtY58kS7^&#S+y
ucW|F()3iLRB_9vmmW|fdz%JgH!F9&JzX0JsYFkW<QeQWz@kHfMUJ)s>A{^Llw0AA`-U(b3QebR$Oc`~IJiYczuLIluAuJ;)m?gk2<!x0&zwCCW-dBV
c?0{p>U<`_EsTU(!(_pOzh4qUk7Z3{&><Fj5R$};_q2Xgq{ZtSvbHll+C1pIi!$t`9G!Fx$iue!rRy{gBGB|&W3gVf8oWZRi)E2b_7Ru_)*HzEdv{pI
6nbiM+$8}KA_bz8$dtp+7d?^6uqYlR36rW{y!JY8m!_g-!p@rN&AyZ1X{Zq)#ppC{yJB^`J~kO`z#vi#-r;Mtr%jKFF}+JM$f&Dp&HdwR|In<$4nh+(
SK;fsN@992h-foia*K7ve9E=|GIgI6t(q!Q514g?QP$<6kpPt0NNn;K7|KhyqjPeZA)_Yd1hcPqU)w8zX=o@IiqJe#CDjlqz>yMhxw0=`9T{HAM_UvE
ACoR;hMPo)ftj%5i<I-ELkwkC3b_XCCwoFt<uzXj0VZIC6$}$^q*)Y6k_|pZ5v1$#8b1B^6q=kt(dw~^YS-L3`@c%jGvtHgXV<|4OF1kXyR2|5+Gt89
r8aFsO}VMd!?7&gmqoCi-0gYMi?4L#dLbINHB6w;#(8KlU>n<hl0bQ*6mpAz?b;=eMg7WUT$@G%WmWoiR#K?b)$)0$JGhwiifFAC{Vb5ZNH4E@DQ)!K
Hy5d+MGp9!WL3xW{LorH<q|jL?iPq|eR?jM9ns&qUzh3a7=RsKhFL|gQrTrH)8$6nr6#x63ccaiLA2xvMdb37L2k9y4|7XIwKhMKl}3eBj}l8(DTm<$
g~)3oZz@_lK|63#qB_(3Io>i=lq1r_W1t|P^Ai;05(J8Bv-g3zAB`QUN7HKolGdemWtB+l_C~73u~@!>^lp-_0;5#DMC-A~r17&lV%d%q%VWimXeR4b
UAO|An02l*>{73(yLvUDgjp}YO#qG3b`%vf@t!t4RcCY%wE0+CCS0UVy{g$=+bvUxu;8jgD}V2uq`EJkvO;>X3-$S4XA_!9Dr+?X$q*R&C7Snfsu7K*
!mb=UT1D<6$C_ZxZbiD(5d>$MjbT=7^Eyj3Wggu>6spvk0kF|?$79j?PjCGIE#$NMAnh$%w?ditil@G7Pr}iq;sN=ey{lhQo0FXCX~%p;Kk`;5lJ@}F
&OfpND87F*!#D^?(%v`w;A+WRC_e7gQ}O?fJME3P(-u0*8%pUQCVJpb`OV|B1ze7xaePB&;=iK7VGnl2v+N+eT0(@ANGTk#ya)0UZV*x0dtg5hsf{;j
tH4TUgl{k4NI%iXzbY|KGXJorI=*LblwXpt6CieW2Hv~>eoq)u*n6e?#V+;T>u2_rO7AFX*tXNji1ginZ#OC`yko`jH%s%xQ`3$@{G*dX+B;Q;zv!i&
&}cf4V{Zge+{v)wJJgv@1Xwz|M867;;!owz9>vbDQ0-sPyuXOa&N9I8M+H}SuihK1mYyyg-}G*kvY{G}fO39yJKsa*LRvLD%di}A-7#Be=m_&g#Z|+m
q<*zcwQwW20U!Yrmg@aT4MYJ*-KY%@q<&!~G5d%Lb?{74iDRJN|3ONlu%>YTYC@nc1yh7YLjf`GV+<R-$M8h(3n>60(5^rmfFa?ah&3*7kyE&v!8@H#
$@y=l`WRpUQAJKPwSGMEsipx*J%}?PuPUgMmkTMjDBf+we8v4t+!T7rtU#-y!&Cuu6$?!@fmQ%Ukzb%YA{83mJ313fr53w+2zY+P5K16e{PqN1F^2=G
UN01aH~ixSMR=w}NM&Gn@lx`J*NV9c1Gb2Ny5MS#{R#?)&eg;KvnH*w8kK#=)ubS=*yZ9ga-;WiMQ^jC%0!**#W+OM6sWFZ0wtDNGjUq4y;*QAn)vzh
6V4EyQifC5+=MRwh<2+KqBJ_N4Yl2+%c@D5JiKw-g4K|`D>Kjp=-$WlR&7muvch(YIy7a{-hpPEf+=+HFfg_98Z06z65v*tKqdq(DFm0z0W9kov_j0K
1Yz3cgl``MKQDdb2u)1$C52Dv6CRH$Y&u|$N*%s1RZiD`y+doIceJ2J?2xp~@tO|*R<n;HUHWVc{r(X6m9g~2JOZQuJpUXD)j{mdBc>`_5IvfnrmC(E
>IZC_k}|JK2^y60w%_PZ3AUm5IQ1bmn*yLQPFjZIcSIT--{Zu_AJ?+QYQ8HrZ&{NeE*Gtuza@t;>GH;xc+CPi4=Pqx;K+<Yijh<!F|P?96{pH4oOpqj
0|=;myrlV-D#;>DP9t}D2ja!0<0%~XG*B5)m>&D~VBb+a{%teEW~{_B8Xcm!!`zyb%wo^|C4K&-LR-N*1ia2?i+VZDs`q*{vC1^8jm!QwH)wssxME~O
wT!vb!0%qxOSl*>47gxedw23~Ik5K~-e9D|abXkU?UUDhsv)&r0^dmS>XS(qyy+Z2gzv;XKzNACpZZ8m5&4-QZk^?<VggQ8t%<oAkDNHUdJ#~w<qa)i
h2@`Ry*g9JY3GGwlh)5c#;A@9?)_3%cy0#3aPlJgvB-^qQWAS|NL*v~s86~eakLsJxQDgoW9-exZUVukG(R!4{Q*w91g1`%scAPY$7GEk4*4~H`!i@p
n{#n8G<u4lKB&PWpNEq}pFD?dt$kgTO=`}p4q(}2dsL+|Or{|EZMeXh2qs}50=)|n8Nh7~HA1yvLY30-@#oc;Ui*=j_aC1>#LtvoSNi4N@iF+0rzPu9
xl~i8<d&|GE<J3&lmN76pV2AR_gM-mvYma`oRDKk;Rpt5+h*=x-Y(4>Y2J{p`n7EX>$Sn|3_$|DYckt;RB{EC-?e&gnTbBQmc)jjM#3d-BKKUk^%X->
e4fo2@}ccJ5KoGw;&ah8{YdJBX=jO@B<<O%l@8ZytJ;}3qjNL+Oq=RVY3bG^$ZFe$lobT>T@VUj^mG4e4X`^p0KVcmvh5;S3o3z333S`hemGqxi&$Y4
|5UAGd1h*Rt)18%$m*lMMk)DHU*^q^;kBGgw^4d_T?`|v_9nh-5xR2kTH+v-P%12c-QX%CsuU{(ap5cQx?eZhQqh`8aI=TB(c|kCgMhDd!Vl<^o)V|L
!;wxm^@O0@jz&H~U>nfG{!njgyzYbyc>_x14drmsrG_^aV`GH<1;<=W%_ll0y-{C><5qT0Xd{f?-L?(&RSs<1N#e2jp+8PRe)(k^DfH16a;Jb^pK}y^
TnyE_`+xgO<p)O+f2d`D30=~GetQ)iJzU=5lb)bX`hlSB0F(5_LjAJ?<<YP*y<!UwE+yWvkrREk`}N_IUwkFuo{{iJ|GM~Y_m}=f<gqikydn_a_ya53
`APCmFf5<Qv6GDC6#>{GQ2CF}d+8TWw*PhykHr_F><Gf8R}0Y{>h)qm{-bE?U=jXd_RW8lRK+(B%{P7C%^G){>u>Sd_vDh!ua2(YABO7<trlMqsqjL7
K3B^N=eA+?UeToR1GxR}klFMGLZuBmc*;&bAYcd8O!#F3PbbFfdm{M4i+cPGh<gG2b|_iigFz2qi?ZVXKw_y6p<|}96GkYf4vn&0*-m&N0c6UK%BpzU
L&aJEyv*HJKta|1>O@$aAwyjioA6o1U2AYXDqbqymN0tx6@_FFi(r3>W+ZwCL`XNV8gc1~T~v3#i~Mt3W_qZ|*(XUc-QR|}PE@^Fkqr?iI~vPNx}5BS
kbpVxO++Dt7aWAPnkvS{{M@cE00wrA&U_LSey9StsWoNwevIDJ@Fw0+i!BcxsPc{Y#dK^}6K2V~ObYj<5-yc91+Vd9KB-3^PL|^29;77rSkZRW1=$)3
Jj}AFLR5X`^viQW!O99gWG5#nL>^#HsX|jlLE0iwl%|M_kTd_`IA7US5!tocftWN5a|a%5H(>Gs-WgEKb*IS_C4>^FKwnbuR)OZU!M8c?Cx9`D{tESF
kBj__c4QCJAifqA3f(Jp*42FFZz4sDUV?T%bP@2`t>$;PxL7prQByQ1nF>(A(TU@-o65n>llJ1?bfSn~G()!m6^<Usuj4vB!Qi+({#6Hkkfz=6<EKZ$
50P2?!JLMtLw9-?9{i<D@)r5u`NKB&Yu+Ny`Bln%aG!nmmK@=460;i#pH5<~gBR_wk9IEo->&Fex+?#{2X&;f;>$|f`;^4pKsn>k;iY2ZPt%MaJ19Ou
?eJ%}?(j#Cix>CTZ%gC+K4H>bAD(_2WrtS<MEJy4+UJ{oijcQ-MfwwBzgcoyy+Qm(lk|-X;2=2r?)B40XYPHX^4Zd37s2oYbANU6-m+HTt)}EO#C8KH
zt{s_WC8EPIPDb;`IU3s42if~_+fLHellIJ+LTv$M>=Hb?^YaJrTgKv>`BQDke>I%$k}t^Y;N&eA`pIUv+vF)cjP1E%T4(qQQY9^>0f;=(r@GMKkT%)
myWz_&?Dvb%-2zLb)ewWZ>Q}ii}urdC%xMp-7>amuk@z6`{^GZ&MK8HKm0$lPyi8Ams}zwJ6R1-?N9~(TUvvkhIoCR^j3tFrKJ>w7N8^I;6$~v+OF5h
nGPvwr&)KS<99AY(F}3*n(g%;@N2Lz9|gr7wGGyi4jkSmg6LOP`bBNI0Z=4oGn1V}n#M8d4$KD&s7@DIDJk&*(6<kp5A-;OmZRy#!M%E0tCgM1D?x=n
t4XzTDjzSY7XzF6XJa0D6+)4M3JX$SSN4Y?3H9R$bXb<%wxx>Jc?YV4<Gp(_W+ZXMAe&815|oE(vQW)p#SRT_X)<=P<tZsPy<^`{PY`cT5!G{|$o8#R
(O^2<umrE$JR|1)y0Z*yr9Qkzg|`x~X_faY6P4WpmdPhV_bB*$al(M<cA<dystIu9|5*LF%j)f+j@eTdrdSZ1rQzbDE6Jhw*=qo5UrDvB>WR8Y6!O)E
rFr#2@c!Ne<(lXiL<Rv%0R|;ja2NZ5;%)zxu;75=HnPD0f`mI@W~bW@E|%0XPt}eG7~dUQ=2s!2XcTVGW`-!0pWY;P`z-~Xw75<r!n`@CUqx)1K*(ez
asVZs*VSByGIUAN^Wa=#Wq+_<YgX!HGq&bPJHHAAg9sxa_Xj1HF8ZU{{4xyrw4MMnHfR`Jj~`Qd5$M_-GE~{Q9xt9n^$kiT+l%utX7NEMF=Y+L9`^@}
rvScpFmgSFJdUXf9>)do55Bn`ivUL!8z%sL9rP|geoPhnj1b$+Vc%4q&$Wv~we?_ZLkH`hkME&Ko#;Q;v&Wss&_!)tc(dC~bx>iQSD6G6)+TOmd^iVC
L#}rWnJ(j#*gVk8*w42T<h6a5bDBt<Q-29Y$^IeJMsIQor6Eu`zBSS~SRFxHOZFpYLjX1Jm!<H?V9~8Mc*EIi%%a{$U(!p&KFn@%qKv*SQ`1j#c}Z2K
i|=z8P`54*NThS*9p0nYi=vl48-$7b98^v)Za6gqt$WjOws2Lxbnke|RD1tdeoCi{8A)iAx-O=<JV|m$aA9<sAPd1M;2b)g(w!2;4WEiTZ1D2eBK~)B
2QbUERD<{TSXaAWtu)9DCKsy|Ww~sE`O;FGW~4Zx*AgYC;5W?zyG?7F;PoBwd=63qB1{M?bADYzQ+9~bzzlmzk_5U<58(mM!3qOCC+u)IA_;0*#FNKT
uSk0HQtt2IKqWWCMv91Mz=8$OH93C;NNcYXpmQ;`=uS?)<QoV#oTnrLyoLZ~eK<ByxkVl=or5^O+a{pX1r(0BL{?_i0965Ty#s(c&(uYg;_a429U483
V2-sJ0F|aZYWz_b{4?vsY$m<7Bh6oKyM!bif9ymDjjqMuxIjf0x`5LoV@)gMKSA|rO5}HN{4>lYIYJC4GKAjd!$f1KScTLH`4g9`45dY{b`FkflX(ko
s{J}ZcBIU~4@0N53u~j`$MZUCm;{6xfK2;I8(rw$M`%=(Ml>VVaO+db390cQ?GyT=g?SV@U>z#6iW2eB4?q%F>PBvNHM<5`ibm6$?AoL)%=ISbsj8P2
w3yx<L3=Maw+|;K<!HfH`qsM|coh)7QipMkJA%DcNgu@<VP0cf+eVccwpXui0kb*OTGdK+P8O`g8RK#2m<ATwrP1Z(*};NK1I5iYtEJ?9b5Fkn72klv
-n+<ZG1e@xf#Lng;>u~;G*zD_)2{$kHVx;5yR_CVaeEx?E6AwR1PM@cchW^ET^~P6mnxb}RI1!bv)d)iPwpYTD6Q{$|GyXp%FDsc2faeP2=^Zr`SMWN
rFY}ebTS>pgMwk}2%EMV-#5d&az0NSD7>0Qp1k(2R9oC0cZ5EEW9{V$J)}2|Hau|Q@Wvv)(vxXtH2a~U*qP|^=1T26iF=kX91RIP26t0FK9h6u_=Phn
5jP%<@J0as_TW4lukJCG@JA}~pK+n@A7IZ78oFgs%7I7R13LL|t-t9cy1TQl-}re^=zm|7h6i%;B<k3+h2iWNx#6In@Zk?t{=tIrK!eMxwtlCs$p0XL
I2`p?NNX?n|LJpjCI!RiZ-&N`#o#ZFgYpPmeD%2vXD@>%^t7kf!W(xQejv05;P_+!{mBc)J23U;H94}5KYR*jyepo4Gd8e!I$^)zMZCCY$l`AZ<sipQ
za4jv7}6gEmEV2S@3E4zOUDsb4WFG>@_PjNj%0d#g*sp1@>j;~U2yT+R5rXDvc?}WhWOi$HT>Q3_v!=C%v<Q@<U%l90nm`#7{h#<-V)Ha)@hOmfgZsf
fm1pdQoA;UQij*5HkAS<c&7%vk>t12qiJwl{|9V%UVvIf7N9qbiW`W-jo?I8GgN{u&Tu%y1DOQ)T@e*CK(e|Bm?5BeP<AFqEM}3}trnrxVabXysWFhp
htkI@!?IjU!XVzPQ*4T!i&Kn(vYSCXB6*uqb$?Z4r>#Dwr9JsE;wOSUi`}0Jay2L=1E=to+7?trXGBjg&P&Jb3aJ)6(v#IxK<(}nPg3;C<3^yU6x$*m
B5H49K4AKYniZ!^Ah_hs6hw?DVoXiObb<#VvV+5;FWQQ(uut}+=f!Oq<LVCU&2bf?Nl%+q!arjL(7H#|g7Zqm?zzROVAK@<X7t8{P7_g`t|B-aga?W`
$x8vmn>VHfrLDjY0X66#+Gj<9CO)6?jlyRS#nqI`qmLB*4ZQZNsLT<XyJSzRSEH$0B&R(EM><jgMGfz~ZkS@HR`pmj2cS^>7~Emm9std}388s&)RKz#
biZM&Cs5vOzFTd85B&x$j>3#`@hFu9@#QVX3RfmmTSeK>+o1m|J5Wwzyx%{;a^XcPj~cr36eJ0w8l&M`(l(360<+M`6Wc%87BYi>s_fA0d}_f>P~1a0
eomLi!q?Mota@P{xK<U(dyTj=!V`U|eU)C0^?NuS@b<DAHBQBCXe9bfAE1Bwwwa$0Rta}j?E%L46p44Dh|r#4-qpNbZ}K624j4Pl(=gS7<D6cPPolg}
gir>h$kCfBX!g(}fimD$p{k1lQp#g#BC+Vw59WB%7a~K2pl}A^F}mV?XvPUNI1vA7S1Bw%rV>MC**58LPvnsuoJ!=8SBJjHL<{BfDx)29n>Y$niO52J
PzhUl27FycO>r5RZh=?V{OG=aSn>}`vp`~w*thh&UA4(AI1HP3TAj<~%WF}a82O6c8&^M#driF{o#0di_g|cx<NC6^o?VCqC2GfeNIz>XY;+k_RQ6#!
lRi}dZA(fk+juo|eYP`AOYN(OiuK@q0>mt;2X}R!plKiNCAyQUY+I#xpBX@}w0QLP3e?|DuaZ=;rEL<ZOZ${8XxLg#i4r>)@ah!>KE5i6Q7|Nxl{;I)
aoqvU;;M(-<CrzRUB#~)ws6O^_(=MrCMYL|@WD2Uejb9FFQ7_QL<>J59Tvvi-ySYam`zPYx;p0ktH#8XX)mZE*43kZ4?=d!Z+mH=8p3>!yh(!*KTm@$
57A-L=#A!eK=x8<AWAKHEE1FzPlV5A*tl&;dT@>kS`9BL7u!vzQnrd4GYYuu)Rx}uwW6y+@QUwkwy6ppfIE`#y!HH~;V|gZP<z7}{v%y7Y*!~0GMVx>
O-WCqO(QWR0stRT=Hy0vw>%@}#igl53A~xvM0k4p59D@6KPYDrFUqh9Dc3|@i{NY%l>%R{4qjvSqe@FWY%hEIf}$Dv12SeW&Vml7WK)-`bB7WtwxpUZ
(sP-x-crK8fS#!-UL`>0uXG&&Bdu6hUy6j5FJm<Cr6L6T8u1`XlVuYs5R|WzD-60IO{r!YV6XlRqOT6gnT*lP1dEn(y%b#Y!u$kdIM{xZ5Y0xb0#K>_
CRJeMKS;TxN94LHtJo{{h10f~?fQP7csaWHR%m!!V%l}`;yy5qNCh2P&$e%(D-s3UC!tMePMAb(?H`nI1N{=~f$6C_uf7pelm<a|i)p69!PV2X3EW61
q%Rw(f&lTty+xupnTi;N0BA#~>QO0CCZHD>az@&6Qa9NB_y#Q|a2tHmwh7`~A!pEA%`423=wAqP`{6iLJXf4ofLf!d`uI}3>58bmv;w25;R`)z8^O1^
A5g`K6-fO~Z?F?oG#_YPLJXS>ggFw0_Bo5uAY3L#Z|X#%M4X+;S|r#MCe`tFl=4NUW*b!0tBDa{e}v9|%Yn-Qo}Ah!I75ogCL0Dezn$j+CYiY{A>2^#
&395c)fJB0VHX*W&7<ieDmq%4+a3zj_Ykd*%zYvhU7pRmdYzJ<ZSYFisn^GRota%-Xd(<ioSb<-uBWfExn>b@50}Ov<+0c;V1Y_zVpVS&wV4^+Nvhxz
Q}W7pi8iS6>2z}~`9A)y2yUs=j0Qs4xjqM>$75BxV@qoWXZ3LLGRYiB2&Z#|8BF`G>)`T^EJU1bkW}SWH@5r;BhBhlG_xJt_P-L+Wo%tifx|@nnEH@s
yDu}1BdxkNb_-3XB4uE9pklo(`>X86Ld~WEy!q^IvW}uFG&O%rb&#N(!IVqbAx9m`Go5ACrK0Mn{&@6_Qd_2PIQ}oDwBUx0n*WG*s5n)6bpo00I=52Q
=EuArPIyd_PqQN;uf9_2z^iUv(BPX|-~Cc|%fv5*{qXI6_y$@zuor!wF1541N5{!(TjZU1IKV&xz=&pQ_aZJ1uco0lMQph_T+6E-U}JS%QH*?J=E4I|
4FBK)J)5<L0}Gap-jMmI-+$sV;fKm~D~ot;kFQ3v9`wn3*?%}#DB{`DC!Ccg{-N(~jmI3E9V62dy$?T_rM-^)D5?J*AhF*LI7iGl9TDa4^RRcvoOc6~
KRVp(CH?OZ^n(X|_k;cZ(lUJCongcAweS9y;ji8&Pg9?hvHEPo^L$;n*C6~sWpPjypA^O4=Qn3}*|UAm5x$JSak&kv7jDF4{Dp5FRTED?pZFK3FYQs`
c=o#eKU(F4e^qd7ZG+O2(t0EF;x9VxP6Nb~H#{8OYQOQtR2x4Bv2(n;YOP$^6Z*e^);D!=-Wk%@P|I`6BZTFMxR-l@%1<NSmHXMo=fU}MFshWj<MoT&
xEx8OR|q%11GeQ%8swdz<EKg_?!oDNq95;g{RQvMCvo!y<~%B5@{ur%FJ9yHTT>J6qMbYBerd7vrsPSxn%_3>31&Q~VA4Ij{04N!rv+F%QjJfe+tsVn
fpGshsce0SWJNF=ACg)1OzaLmBQh-iE3Zgx^k}UBf5U^p-b2xWYB;`ag*p{Dn5*Wauab-E*um=2W^Xnd9^MD+uyV0Hl*I{=9Cuf|U_{~V>|t9chA1Ai
&8s@)3eu*r`omr*yt3NCs^RUVkB0)>&W|Bp4L)xw7T?9iF~r!RQXOx(M57>cEyOeo8bGkjtf+ZZh#okn*VP0S1JS>LULxvYB&^V9HQ;sXWb?1ON6YD^
k_F{dqunc54MtDVU-cuBgDFapq$WoM>9g7>DXQ%3A7B#1_N;0aatBQvc&E424bBlw5HvW6w8$WWw|tsva-qxwuAw_|LSLp;`GfTxm7wUVW@<`W4E24&
H5ZdG7zB|qx3*YRIw5~&<R}VSOITu2iyrW6W?<3D)|+T@N2tP7X22y7d=Yaj9+soMp#s2psHX%WKmxh;5WEfd+V*?QR22(~c?8tcfLrjQXGlZL(iGXU
IBaX8fPa{Oz-Ti)IEwe|&Fc5qllt{~#M|t7K!t#UK>z}#NTStC5DbU=TOvf1qO^9NT=P#0U2DAcNo^v_h8KGg@pW)DSqUYt0V<F-hlWQWM+DxFDk=)c
1p17DE?h5Z4SwXFN0-ClUkWds^S`kt37MK(X~z2SkYR9VrHkvPh-!qMNeY2&GuogOWIpWvZoWygv6wZT)*V&dPWTp^M0FaaXNmYQqc^&w&^!-?CBdIW
z|?~Ua{7=pRx{!QkWT0CHu<cCrWPu&Lf}bb8UQxh-T)x!nAumincCsk8Ch+}=pi-m>i}j27Z0k?0gBDx{EUMdEOX4dw|IrxK#7PvFKS*I-arVNiQa6J
S{GR%yQo1^WDZyrD=0WKRG+<+6kQcD0to@3db|Lgl6|#TG8I9WmTEpv8#c$m8+g(M^`j`1%HI`GvE2X;t0=-(0T8i2r#8b-(7+r`yyhO)#{^ZzHM$m=
(;ZY5---G*UzX?{Wk9lvVMmTsoF>HG{+F+|xkZ~uEDv&uY<JQZeL71j?rl<^(B?FPl)H7>Pn!T&kB2bEpbe$gPl0wdeZYLuJ;*lQ;a0Pu0+Ftb;>s@-
Q!pLE2J|Coz-%tJy$HmvPbQ0CtD-}TSDWgg`7kr*4O$5`vSZQDw$`RoYlX7gludesyiDoILdzo36%!cjbk8`Dy|Fco^J-3vj08`{WEUNEKJGQBg0esr
S#470V$v;ykdgr84SvU|?!s!ZC8XCB<Wwr7={2-BYend?>b-V_vt=5AXeXfor?_~Xb`wAw2MA2nAHdM0bi`Rg>mz3ZYK%e(RCGigM)6@2-o31_LY$Qo
fjSYVn(R#VdP>@*wE79^k9E&NQnTk|lBvZou}C7d<&XsJtDq6FjOq|+NW7rjE<`pv{5N63M<HURrS=+oBVOIkA$brxyf+%7V>!4*<ru2?QKrcwv6j`U
H|qg8i}>2MA}k`PwCX*$>3lmyyAlNr|1dkm*uvsAwY86g*9faLgu!-0B;;aR*cm1i+N13;7)~fARGV45387T8oj3HATD;M=$;7ddyx00M1AsOMXOXF1
I#E3uw-2nCQnQQ|Q!yQ8Q;&B`<Jx@mAf`?L){VsEB%G&No@o%6R8WK#fp!iLc${sYdSfrs`BWhf-O$u>VyZR0sr}&9o>(ssqVjd>_*MwI+w>~)nT5$6
FragcHqqci+FYE8$t)8JD6+|dF4;UcS_#r7z|T<|c)2u-*n#L27(!E`&v{%#fE~K`Lx61y1i9T|H@G$qY87WnnJQYCvnkPq<`uH?w4HJ4x+OkgN*J0$
VD)Pg2ZVscL094%Xh(eJ8A@+X1JdUxAR4N59pW}vrTQsfpbUX@7L>TdVbo@E(4f-JT2A^wDJ}q9`)`bqrI(1>v0s^CD8g)TG|k!sp*WYb)RM`dsXMy4
bvI`0AW?R-igFcdFEE?7N1)7-tZFa&mJje@^@8NVQ|1XBLC2#AWXb9?NQh@>_t0JMBri{4>o=!ivJW4S!DmnX710E#<$Dl?5ENo2KnmOuWz#>3T2FKW
yci(G4^vs_lZcxWVL?C-c?;eDB&Qv7++?l0I%tp<QRdN{<zJiGbO=SsY-W?#qSoM^)%4Q|HI}`tx~+eK!-ldCY33+`w=P0k@-G@AN&e`dVn1nZY9sV=
fiH}Jf^5T%=@5cJ{w^dL>a^3YkT3;k3)52E#775CgXw_5H%#%jH79zfX#&m9NxY1v&ZwwPI1N1)NWvZio?@}2bU3@!1aoP$!Ko8b5hkO9e(LsUut_jT
R~JR{JsBb;&b$v6ukH47;ktEjn@z5=FtwPYV*(`W)j4zEPF9luz&AJn3W}R;Ff|Fev9~zisIGv3$;=6R0v+JfvzhDc-dI#U$<1)9Bq3dIcj1JfImhS3
W+5gYy=WupT*)d2qqG2UKb*<IE%qoTeCljOM<@&s$sE&vZLxU?K%Ikl8H2D!=6g{7=T;1R@&oNOYy-nVPaG-BP?Dak07s-sAW-CV=R{wu$v`CFX~HuL
G|4p!#dbDlxybm<F3~n}2dpS1Xos4KdL@AFJ@?oKN!)M%_D#@(nMH|Ai>oV@R%DeWU^ZrvR+}m6gj=@ju#l_VZvbs{@yy(RDRsJQNRYA)Adct>p;z%P
wq!6r`bU{+0g3_7whDe^6aj#m`x_iiW=dAJMt1XiDq9*<!6&WJD0T=oi`womQxhu?kS5EwFPIsw3=^CLQ?(4yjxy{A(<1V!R$mSIJJsnZvS(TBM1wli
(K5Ev)G-Gy>4TBT(Pf7<3<!%|%A^LTDl7OQIj6ic(0b)c+t%nE3p*AVWs@mL8`@1;NLyDHH<C}FV9NZ|Ku-XTQIu&}%=F|LJEU+lwe0XMYKEP20j)%v
1t~nU3(P@nG2Ql0B&j3R-T=K~o)7kQabZ-t*<8FyML-lSmwiR0icMtMwv#CM8Q!-*tm^~bbNlw@!b<yUdx8^qCPthp#b$PH3M!%or|f3+Yu2ey0`7}h
aVzmki4nmAm<g*WJg^i+OBruhOr)DcepI<=dK77BN>xf0$nbx(sbdt#vJTs_b=6Yb2RjW*(Hbm@U6>A*sou0h1!Sl+b8~EClVvYUp2TiK3}|SS@Ra+N
Ng0DJ63!wDOS3aTNGu95QK}8XPF*Wj=n=%=yccuPIZ32S43m+>8`@M=VD=PV7u-lz;SH3YbT{e}LJE*o!#6)gG#!a_FJc_)Ixq^MkSS8t)SMVSI-y(E
Ur<&g?9-&=Bv)Hlir7>ZVn<H}3f2`=O7s!{X_2VLdX7XJ(3tB;q_rpMPcpJPPKrw3)HFk{1MNBy^L+KZ?dp)Ko+YM*XqFpMrNK`l+0R4Z6qa62t9bva
%O`G}9Ss~>vuT1V%Q0=9+>6MR!Lgc)w9do{WSt!seyV%-)F_qe*?BVyuyDIqXu+NTggz8g%Vt*E?-qCD<v#<f5V}Tvfiu-EwCT|>Id(rFP;7;&b^`pd
^gK?(t8-}Jl&Jg0xWJw_4<4A@n5#vO8GuA7r(%&<@^tLZG@W)-R1>JN*|-RD68}U0)rKZp<+a3@MpH5p*aba0IyeM(eyN&502Sb!>XOBwM1y3f_>)S^
#7>lyXPXRcT~k;N5DnE&U5-TPAd}h$H@a;oEKZRm_J_*AqqmjIbn_U?OhvgUwrBHHrVc<tSmFP*b!G{Y<3<v_P<{|Qa2VbH8uDl6T%sg>uzRMuG9yS3
a5uL_b6c79Q<H&4!jOz!B0kGHPzl~Qi5o3e0j#j-q=%E4H%t>EX_e?Ez%({>#J+tby;a-kAZt$c%^Q+T?As<w#124JHw9rzN8G?$c6Y(S27%@b;Cc|c
LBbUoEf&AVuc;y=42Qd6a|HMhh2dpcVge`xl3fN+_<~}C>rFV`-)5~(1``=Ug#LOHbomRyaukXI1CgKOeack_MOeG54yA#_p&JLj%d(;ud?~L*5nB^i
g1AZ7wV%zX#wUSfRGNv;MbxTd3M_0JY=77>{>UD}={lAN747zk15^Sf1f_ngB~Cajh_{$h&U5KWsHE8vx`Xh!Y7Im4(F+p26HOYPjug)WfvDTK;mA1D
(zGeu#!VXahSL1m6N|`W+LNNMiX(8ttUPZ+yBo*%5%3SiI7xW%+M;HSeH~S>d~7RuISW{ze&H2xhxqt<RR?cEe{jJ{r^b=04;wFO9Nk2Ewdde3oC&7n
LDMF{nO9AXkoskW`R8t!iCUg871nk`T`~Ix2wEbY@?yfTgc;oLZih(&<ijk%4!PG3dLf7G&(}?iI+Yd1rqMR92b#f4`FfC<I;BrdN^U%*rHnSj-aLs$
AvM!8^O7&O1kkWy;Y(52n3&o$-|1$|G>P6jY~J!5<@jl6sB~1Q<7^xqj12}(ae`43(4h$H*xJW@iXAWmEX6briaWFv;w9b;Es4_0@G)0ZI}~OTKF)PR
cNmc`MVkvS0yaj|5pQvS-cpK!E{{}NBvyI+pV3g6v9<eK+_Px_Gm`k0$n>*M-J58Gan-q)t{lf>G-j0Ds7^qCsMR~sf;XteiWEy-PzWb3bWon3w*rji
wswLd+wu6Iu-v1MI}ftGrI#174Z8(ubktc+M33dp)T16X1stgbCQ;l)l~Z>MRTb$IeUo04N<$Re;P6?)RLjsFa4y@5=!M6F0N0(MWK;)({{XH|6nf<!
Tn_qDtRr&lWBu3W-Ttu8$4e&H0CM0}h(|pb^?GLgAoVrkLh~>$8RZUA6R&n|*one1cFs#IVTe|vK}0m-;!)(m%K|Jyocj2Hv08?U=UK7o2eQ09s|jah
<1QL9i0GtCloOmEl3a7fuY5!0<IH%jsw9Z>Bfb-3tm|_iHzktckBf?k#`OVXuJnD=k#NC`$MxAf=4LkxlHnA1sM@V1E*akvY@n+QQ0&%Z&yC9U$_WbN
u1O`Up;K4(UK}s6p6~uo1oUpoW1Nt9FLwx}x_L{To30{=s#YTQ%~}X{S1iWa;gEk|e2yH$uG8Z2LObTt<rYGeqsA}oyMwEm8tk!^#Q1pknqGB-n(^`$
4c>|ZN+D^(Gj#XG$x&#V|5W70F$eXT-N=8RUvP#xOzMqjnkXp9%j(be8pS8|hPKzKj$=V4FK-i%!$Q5Acp@>QAY5sw950v_1vWK99}xoCIqR7bfcsa?
PQf1+VtxBom@yosJkf5I_nH0+iar#7ug&X7tKM!9Ls?HzWU6VZEEH+_aTG!*#R_NKHOkX`c2d5w_oO|UQq(wpOhbs+D*CvG5b@r`r;7Uia;lw7;^SfR
`l#Xsh+&*G>{TFjNfZe*2l1ig2{}Ln%H>lo@%_tA28!m~e68c4E4e^wfoZF5QHg;W$BQvO^EoG{Iw2Og%GC8lkfQp#5<!Zu2ea_Xa?uMYc6zpttwd5P
03h4$VJEPrwg>*P<&I7%Otmzg%^{x0(h}X57aNE0aG+_nt%J5AHtQq)HaR7S#45uWQR4wYOzsc^W+G2e4FN`(fv<9|ag#W#nv?*VKS#UmuR4KRct7P9
#8M`n0KLXC^Lb3qVO0QAFH{NzTAa%nd3SM1lwKB>vC|=h!6DL<y`_R=X~JLiBS^Aii0Il<Nnf$JF2#5Z8$7V*6BO#QD4IspR~?%ej`{c>fO>T{m#Z$y
5bZ3Z%Ih+k3#y)RS;K@<4z9a)w?W)3m6x?N&6$%oF32<vObYBR`$U)&vJsV;ICxxBU6Z+D7|+Kq*O|7|{vacWGoja?UbwcbJG&$KPHdp(0si7f@IZ|G
#a+e-KUR&~`K8FgSZCZ}am9CROQxD$8aY<m+=vTX;3>>zjg=9-C<eGaWE5+0VibCfzModvfD^}+0^mA3$uSqfz-QBe&N_?jEf%?J>Lz^@gC10+HkKz`
<I)}bLC@<A6<me6K)+Qx@rA|H8QS#eeOUIqFeAC$_k6Z$Rt`6t@*h8yoOa3Tbcx6fErC5J?!Sl-uFrC+uNg;?2R<>WneuB~7q=X5iPR)uBt(F`pkWbM
VbCycHW8}C81HAMS;k(rL{l2aK!gao*gowEFrspL^jbz;N;By=!NgpsiNRc`Z7v3}yR7<C`v{U1X2iS8VmzNAgoJ(?LI7>VH){-9R2T@@7ADBBjwRf!
6mbt)fk$-jDX=T;e>^;ZQTA0(Um6jYhK;owU#6FlsIx*TO~Bfc)5Ut+@%SiHazMcZV^(F9>)<RfXijxnL-hB+{_$|w2t-Q1*aArfzNZIzi2(|xSX(p)
1fC|MwAqc|t{1s#$$5)YhSe^u%@ECnY5+4Eq5~)`$--Ev)Ip8NMSlJa#=+}y0@Db=tjp}Cp+r^+lt!%R^Xut_bi7o}Sa8@WcJ_OAsvDPuFw-Sgz0wkB
4|y3c=>}*=$R&uoaAC^g%5p$yBO)35WQErpMs;GKl!xF_s1gJhO^Jt@@E2q)>#1L>X-i01xeIs@UK!i$Q4l`~64pkELXUk&CH5pp&@OY`d)^nHq6$GY
;YSUsF59}%wJDH?^G)3&9=L^!#R(?4c>D40@w<BX^=AIFt5&pd5RA;gL2K5mZ2Vh<jsI<Fa;jMr_!cPv6YN@=1&COnO~>ea1BoCihu~L{7C~%iR18HG
=R7NAv<urRNN(3qK93|5cnbn#;^D>D-+=24m$2f~7lHg_PC&C!<)u`LVQqIDU1`fYEhb3Eyu0U>#g}1U65j{pn%**3NS1}eZd}^;<F~{oi6_&4s14`t
R0+hr&>Zdl)PLAHXZ;7+Dhp4c{o8@Qm#U(;KiIhW^@3-{sC{UEQEkH8HQwGaPQsF`C;(1I=t;TofK!B>zbWzx!Lwb^y6_?DAFyctvqDC3tcuv!8hibD
VM;oDnw~>s^cICGzJ<ALcl&DV=`O_xk-UVSe4q)Y)SbdSI!-iXSydBpomamZc)ej^sJ<k}^yqT>R2tJoQ3(X>qOV#3sM@1wqd)BDJ&Qh#2B{k5iy+=1
(Zp1dB#HRVRe8kq2*aXejjk}Zpex6(3Sq`$F(rXS0u4Ef3T0(QN1a_XpH`3C3CKMjW<a0$)1@qF<YEa5+wpvuLFQjx^))s;%2*B7{b2&hxiRk=1_ZNv
?HI9_PwBQPL`@!5rLh?9?2oFTqr7IiWd#~-Zqv%i8){Hr&!tk5>|%`JY(yq(t9W+Fz!#~1g<f$ELC7wJlvc;}r0|N8rx(lS9)P0jTXrEXa&AO>=bI$;
Fa%^vv4DV3`&6~BvE|?@8oxI79Pv6iAK(WX=w>p%j|?OA5>TT?$w=+@V4wuaX(}`H5To?(IMtn-bi*mP*+AkZIj098G?t;4!P6WKHAf=$L|F`qsr^gV
>nuBnyGPUzxK~g-+e=^6@#MDzro)ga$#@15RPQIdvpom2pJ?X$x0=+1QM&pINHl8UVxTvUI|7z#)%#q9BXl+C-F^k?Z}1h>YbG%7Km;tv?u^IbjOZpk
_Fo9(@tj%iEcT~ffv-D-Q*xR_KSzwa(~f-vz}O<&kB%++`=~|m#B|_$moucUmsTsq<N@lKDfTYHg<um(t{U%BoHE-1K}V9WvW+A!f%3d(71PgupL86)
prO1?D?tQr^Ib@=;Y4!TNPhQ!pz#+?LTx$!qL7Pfs={RYP~2eh9i1XTRL35Y9!^s4F${+<s6{Zc-Jw{nz>_d0k9I6(NvsC9b)M%?xNlYBU5tO;kSNDa
|FDi=G;)x|@6yD|Rmwe}9vaITBp_d@>=(+-kU!Z5H>$~a1GD`nDGLs%s`&+3sB+FI<=k7P-tBlN)QK}WJ{Y&Iep3*WHb!!sX=6w1K`1_Ed{O4+PRFB<
Q?5Zv)=P|*la_TKI-PFJmnAvaH_EqRn&rm#h)2umzsL8{iHXom!OTg(@S)`7T(SpU1(C&p1qjM`#X@JPA>{rd>~C0o?L7nv@SiTlHE>kTU?f+cZ+!p-
di}{OgTy%mi&_?vWiAMvv3E#r8;g=h+6)QYFCOSCOfTp4ZRkKh^AUcG&^0)+use<cVptBQ(H<R^j=e*n%UJe7Cu0wJOGj8tY^av0K7(IuYPC`p*zq|%
lPn*0DO)TA2>3=(kil><B*6(wh-M=o9SYC@8JWcm>(3ym(1I|;0G>j`oRg@wQ-iD2xPmz;VQ6J0!L`eD_M%VI1{}vrwCb_@pY+gB-iLZpz1;C85<1w-
V!E-JEu{p-o0Jti5D1$48CAuHtLvVhqr9awJ?_VR-tu20>5M%n{%EQWJx@b5<9nWLsH&Jg%(xB4C&xoawg*!2c;GKY*_Q+gApB_K=3P>Ovr|jE<$}SX
;pnqooa`7q>2`SOmByGEIv1Z;#x*>XM1!xtyj~;k)uF9(42es9W;O+oowigK1zlj6PP^4_z4X+5q+m<FmYO9dNiCZtCgvQl(>4`wvHyH^wNSB|jZawS
3(E|4{X}KD>}35e#Ii=SquHr|LS_h<OkB2)jz7Od4!(v*a1>W@YX&&rd~vH-(4zMnx4JsmSA2vd?fDd1;%}h*KFqArL?)I3kv>Bn-d!FOm{M4^oXQWV
;K!!EQ1TOVV+ey-c{5*-OiJl4(Gz<83!TW*rz>MG&Sq>HqEIoGpz=bOWuH_SR&kSU#&Dm0<62LhgG&Nlyv?ofr8zE>B%RbeHNsQpgKlE-I-&+rx5P|e
TtS2QRwZbnnW}^di5xV&Cw-<aQ6zZ<FZr`CD)I#Ysv!avAzZL=hrYD2`{+3yk!nm@bPf-hPA4yA3Y68ADP7g(K+a+{xD6SDV4sR~Dw^IuMmCCN9oG-p
V7kY;*bL%W(YY<613uJnzQlBZXfR}_b<GdcV&t!%>h9o?rd%g(vX0I}G?a)fZaq)ZzT)vg7^nS+YJ4er2_F;!d*_FTL8WaT#%AxoMJa{>2S5lgAVUui
D81o)u|S|_`HIjQqki$p>^2Y$M7DwOb{U^|$C8Z+aE+{Yl>`;{6K;obZ|(kEA++h-#m=doPk%It$-dN~C~6YlsX3mhnMg!bgMeX>t(m>pDR*#gM(OL}
k?fBqzo0@IYA=QdCe)K+5NGpXWN_Uw6&@W_7~nOT?ubbptA1wXCvQBZx)z$884Voq#U{-?ZFIY<bIP|pdODRX_IxiB$*2kfDZI_?<v=#DS{m>hRwj?3
#o>msp}jofwGrY~4LRsI<z#$)rx*D4=JWy{&?cDJC%ArlWlbDmSbBXG3^jjbG5{OQNLXf=ZO7xhKJzt3Tvq)oLk!3M-$0WxpF;VRo#up)08@A7cQ|zE
MT736%nRfhqOf^m<vglOyuk}{J8&t!+;L-jl3<5$xG9vCCg<?#)SGm(Sf;@3(zB`tXbjS#A94knRNu2tQhmh_g*Ltt($~13)#Gu$mPUNe;~xNMFBvDO
>Tp(Tr5dl6GCmYNfNxXu3e=(~LgI0F2L;hq8z`YA%(z>`_RJWyP(5Q5XZE7z(sLksdTOiKpmc~Bz-#c^sW*WxnH*{-eG<ez^!t#c8{}PzRRZ<<<k&|<
5xP#iVm5;n(!gqU<w1!rDHar$hHDgO5HK9Xqn?V3X2~Fc@{lRtQSw9e;KBO0!Hm8`jRZ$yAXReAY&ZLH9786T{aD1e_(fp`9FMA@IA4MDAS_KYFn##P
>%z~kcIt;;f*dAQ1-#|H3i3G|n1dd0=T@s{<}i<;S#RuB5|ZYq*0wWX39_|^(VqNW8be)Rk{r*XhS|SG$CECcLd<0uOPNks%#i7>yt_1ilDic9xA|xt
vOCGaArR}zkF2{AMN-vN4=fL(oKtRgcAP7?;VhVT$bfmPq87=$t7+EQi&+U8!c72|_~7RSCM3=j4-PZ&lY|C=l4$k}N;ZOiFW%aoaSSql;YI7>zOy}a
Oe%e<x(HDbY`HB<%SEi|k$kJIL`Ce2WWNY8+yln0sa^-@?iz_lo4Lt*&a4Qgfm9Gwp-8IY2SB%vDq!2R-E@M*v8yM>fk;u{F{!@zAxuJSkHxhP+s4tp
OVoH}6Wx0ftO3rPF(Hp2m`E3dNY{=k(ZC<gO_cchg8UL^RL;<KmNB(y@}KI5lXlwVDWw)$_HB|{fMu{xEQ9D!(*AT&9U+E9G@|?b3^d36_A{m;wWGSv
l(SJ@Y0@`yQy45CAQm6RIF7|8inp$D_h!vQ==l6QC<&Hcpv5+A9gDLeOva-CT$JDZwDvgyiARB}$kqt7a!<X9ZYnQBL@;qY#S<G;5?sK#Zt~8OsF|2|
FqKxWhXw_a5wZV)|KFLN%*<e6zb${hibSVoh@#){hOj9}H7%zTeB^0;gf*UV4vG3xyloef!^gSFx-j-8sxE*z<d^Y}fpDjMwyh{BdDjkPF;)6E54g)Y
QV=!nsT66)(E@CAik0YcnnUzLbjJR)VKlaG!z94(#iL1n#Gfz3qC?3!#eAEC?#vgsG^LnGp<@`y1k>uJ`8)e2Dlf#Ur~$?+o{LjdhzL4@3pH(fB$mAC
*dXWy##ky&d26nU4@jP^fJ_-29^mrTbN}8Fdhpev>z#6a5}x7%&~tqNf~hnu2<II!xZOdAAvQJg@f3)@nMh$XGKI3pR}Tw0X%iirs!J9a-9lvehqiPe
9!UU6_7^M=*@qqRTWU`|Be@}?NguPN_oc9?3K-KQL%eu>R<yZM(=2qauD;2+m*65B-Z<NtkvG5A;Hf0U&z{gTuNroh6h6P?y36D`tS8{lF6mG7#W5Y-
c-m3lvlW7biH&>`xkI9F@=e$K$sl2?V)@{c5@C-V=1ZHN6SA!WT35@HP>3PRFaav*R}dqUeueu3%ceg7eUw;Z-y<RlOPZwZO;g8KMNcqsYx`S+Xg3X_
{MlsjtOy>+G1_{dzg=0hP^bAiWg>}fYm~3<$whkx4nvnjBUXW<2PaD&f>Vd4w1RB0Gd52s3@1%rNnruGmu~@xykx~Yp5peHi9YbpR}FDiT7H(9>^K=l
TxQ8?@5HbU)Xy^<&Ucw!c8&4*2!l|q!B&|?OZUvehgrN2aIkB?-zic4xNbZrCwyu0@5cKLbq4*(lCM+H0&?y7fL>5w$D<kHNLg7=S!r}B|Cj<Njw+lD
`$My5qbtd>FZA5>l{H1>kh&{=dHe@Fx^@`iUDh4~a;!gJg_meQM``4b7VVDIhDgS@V27)#%e;Y_B~hHN7b#f!aFm|sb7ruNP(`wNL-|{xfj#eqL_oL1
mKIDCQZF6F(fC>=y@A_Xn@g*g!Y_q}&@^eBTDBS{e#l!I^kIM)3?KB^qQ>(>x=ZmJ9~``t7BuA(O2HGW7&}MC{)L%g_WUN+kOy@Gm7T=0i>cH}jIXgn
4?%dW88&>h?z^0)4yO4ju7j!dT3s)W-(~PF9A7kn;((%eR6wzJa#VmcyEWveE$L+<lh0eaJUQw?yDYxo;FSy>k$?0Q$YX}SK%4{i6kgH;N(t5UN)?HR
&HCU39J!@xBG?$&u2Wwmsb#G$c|-g)P3qc<V<}Wh<RNT)2!q2KSS27fAzQ&r5^gh1!>VT3@KWap9-%GI5!|DrB8O_~Pp-r(HM!2is$_*lF`MtIn2uXH
jRgkV(NMs}LX)_%iR54c6vFrmK8JyJhIN0wYFr&}b$r0x4OI+>jU8$|`jIJ$98Ydt$yAuV-u@G6@r0Jdojj=&UABr(y1}KF7pdKPxHPKc<k~4u54I6=
1t4G`i9^T0L%~0|NKR^wF#{-{>QbUF42VGheb*HJ%~j+TDE?cM$K;-9pD3#4i(H^Vv%7@?C#@ifK{^cHmL`t)6C~Bm2Al#;32wxy{fc%dTW+X^*wZf6
ruaW?DI~f;g&SOKMd;k65f?PZ<+d@ZQL)ejpNUzDz>21KnaX%fWz^hJRJ^$F2VRH0zpr5$plog-7sFYJBeS|L>A<xx3YNkAfrC%uq{_2LF$fn;TxV#&
coOajua%EK4ZBd0;}*)B9vvOTqH=d}2&XGMC2#2;_`)H(+=Ig*0UAkSMx6z`8dntVS#k6qQb*{qG5)!$=KSJy<c*E(DM|t~vDf48(An<crD(A!25o;P
?nPmN(x1^8#wSduhpqN6uTvHjTWwEE;}}!Mxbh^WioZ~aU-Q}d4=ldip>Y0B%Uh{hu$&q4)|rRykqH5dwPvBI#<*8=W8q<sDX{8cydf=<^X<kYNZ;EZ
+ts6_BxGL5%{qQ^zFsI(r(;H7{BPsDCgUX+Lmt`8@HvhduJ;sssR>KE%<))8>WJ$jgzCLN1Z;l#MRk?-E0<`xOC_xEeF<m0X+}N3R?T(8-|A#*Vgk^z
#*sQBN)Tf@Kn9Z=x}kcwh*M|?R~;>&`%CL^y%063v74#1;+x~&zvrV+z!e%YEFW~UL7);ywPd1?727o&dk#^VCmoe;ZHa~|OP(lDyW>@Jc}sa8S5bv!
$^x`HFw{D)R?{k>LrX<tLN{2=|APX)<gw5M8^TV%!0lpP?2iE!e!rRwNLsjT9$@ZAQRZusKZJzhK)mKn6<&Y7a+dQF!tTc=N&6r1vAR%VF-%}Eb4-lC
6@YkexfDJ__Q0>t$)GB<&j}9cn4<NS1&|Kfc-E{Mm=frp!H;%nHzup72F=`a{J>;=j)c}PyZcgY3@H#ON3k$j?&p>e7*XAEHO4vOa$>7zc?e$R$~DCZ
;gn}PNa>##w7LrL>`f85J11h@uGdAV4c1N6M^kcf4|Dasg{rDwWDdX}(ZLA?4WbldI*g@Y;h;SGA>0rF!R$c;X$Vo>zu23mu1Bg%;5}>gIOO`DuW=A6
UxV7P=32xa8vwW}*9YtX9|pXyGWKLG!D0$prtW8z4!ZYgX)K}3uv`CNs^e1>eTgxcBY}&+4@fO+nNf9KCMiG$*H!0lS7%MVcyb0M`Xb~NsGm_PVR6Il
{!wR;(dYpaT>O?)d6x5^uZ-W2$2GKDGfkjn^NrHlyj5wrJzdgn<!h6vo3wSnd~U4{J8cvkWN1^};<<)!h8!DfDa0z}3K<He0EbpuiwONT2F}uukC^D~
t9Z7Ba?)2hm+{jt5WkfQU5)p31u<Z>0#RUOa0a6<X3_3$Fe~7xu@xB3*W>f`EGPWR$?x(B*5%dNWsXK$+o(@PU3XI~yvtYgsI0MAD3I>Ti_RuS+f2Rh
n7VY=1+c{aeBD0w@vmoyp9dt2#`sGktLWbCf|o<F222xsB-?p(eAKycBiP+C+(!awc{rS<9aW(NclOUv$iXNXW`UJC9rf_0HEp-Xm>kK*pQK<Aa?Rzr
?WIn+ZhI*#>lv`6Ej=k2g3ML3bf_k%8SdHun6)A5j3Uir5D5`)E)gY>@`_*#VP=Tp7vDO6b&)c4O(Yj&f6b)oF;376thfc3Juovs3sg|0RH~axD#qoM
Hp9CLV^Iox4#F;?*JcP2{Ydj+0f$W&pfhL<Xd6noVHW6}rQc_;qQK*jYUw|s;0a$LjZ0CDcKaIZ?R<s=r0~NjVasPf<FmypfZf)mbm3;XJ0<d8UcpTN
uuQ^FA-V6}10~0LG3tyTPieBP!HBn*Vyw}M$_NSpM?BW7ujO!{E8=4I9zsosbjXk9CYeK`EfLS5N4K8bqaq`-ysEOm78EPYGV}0nVl`7>pCQ{6ZfkYW
Q+f$N6_b|$Yi+_WIBBlKi6Pyfc>yqQ2vgbV<E7(_vp=dqb`R34G1rOSy?&H`6sl7G;hJY;1}{4N8j8*6KqzN+?+ly&e6`*?_KwD|BWd5&EW0L2@fIe1
l%(W9*hU1Mu4O359;GL7Ksn8_Yngl_b(}+2sMY<BM}Q2?^o5~$|1qGA`(1kK#^cyx!l$d`kSsGeltTymz}90FndC~>83hB=#=DEu#-?i>ir)bSo@hny
23(izh<G-g8#RgbORR%~+EoiPDTFTV5rM3KxymE4q20SsOuQv%H9xD+C~AsZlYGjKC?74UNX`~;-BDDXnJ}aZLtVE<?3d*7Ie66CWtz(&22_N1r)wy<
P%<wqEg$EQjpj*NVTC;571VW7G`PV^i*so$6A@h*xWhXo@)%bU%cO)B42gTio?#f)h0tNgMH4gktz4-1WE_~QhR{?U@j?_yTQ#RcoQU^CDmMrc)AiOX
Qtdz;e1(LSyRlM9c*&savIiae0ot}nj$RkNoUtoLlon1`#b@a1?e@aX7mQu7!cYZ}19@UkKx&I|0kl`>P^Tbm&__5xUgbq8EWU~aCp$CLVdky8%CXzn
VzN&{f@`_y$)!mlffhw~ICe>qv-@e>6`5|+m~B8~`la?_XmO*C9SS)u7t{#g9@mLxQ{%QRpB&6|2X3<coz2SRQtmQj=ggDAd!7hO&cfNnzODMXf5v>A
-<Yn5YaH#To;K5VdKZ|72m79lx~R{bf67_XS45P`y#l?B-621eXe_#F`mQ9ecp1v=uVgJq?DRUG=;w-^b>s7i0A@SC*bsDxVkn7=;(0{EWV6G&rrH;I
J>{0qbaQLEDbr<H{*;oXBsMc;i+~+lxr(0#k!qNl@ovNrOtJT}b@X*op)Ma=U*p|EW!AAjZPuYp5vMqmWVo(=KyCg`@1`m#>!s)^kuu>yG`f-0P+X!X
U&HkhTC#>?r3pSub5Yt6_=<37u5xGEe_Jf=9vZyBm(4LbFTSp1dg=8n@KI8;ykuV9yzL=TxTMj+dM@4JQoP>B?Z9^xMchQAeYek^AUqokW*{pXWuyFC
%tu{Q{LZIUpX%*Pts~bVV;>C580(#WTUKF?QvLCC+Tr>YeV`AFUIp)QRmG&qZ9KSg8@pX{a*`Dg&9ii4u;H|5?L}o%R|q+R=MeX>@E!u2HB`2JkgWuu
sL9Wj_$Yz(je`*D7qS{LFB!IBV&bR)9M~ZaPf_NM`r9~-Y@FDGSyjiV4ThY5c`cf^#$FTq-(DF4s%DY^Mx~?4QjV4nM`@q+QFv<VCNF-TjpCgs^yiBo
#+Te9@k8bvm-eFe_?Iw5JpzS9VH7LKwHbHCSFDQuB*lmWw>sr=fwC<RSpc6<+&4Rcy}D32tf+}%V$ZSSC`i-lDf4AACEXpOmpnA>{Je#`+G3T%dX7ZG
A34L&jG|-v96u2sye#6iDg--=)Td@9_UClX#4j_iFjJ)Nr0*O_wUR@^F^^VM5J)Vz*IN>BX<VqQ<pzpgtsYFtM@|z$q3jFKB<!zp+Ia+&*~nbv?ty8n
C2@$P6?W&T<&vR3uBNm5fw`ZKo5XUwoV<z}4a=CE5lm90hS<&Gd5|^<l`WYV)ZmgnW&MTr>-O{>@fITy6pW9;Jjz?BnrR_Xjbuqe)Oxj55tgo3lJN0I
DWXs-G`2x^V$_<Lil#og>PV%6FGzdMl)9A^8yN!#^&bokdZ3vNvtor~hsOEwZ_#pk(8#@?H_u(iiwFRiBH_OGvZqmFkDEOWl?bn@<vI1G<Y%f@HSP?7
@KRlO^{4zyjjhy(MK?4talHJ*34Y_UrMK%?{$dL|e&%5lpUy!^#%ve$Xc-1F#u6oIOU6EBo1S5=>Sp=e6p3nQ8|rahuRcBw=BqgpO%%MIkz%xu?Juw5
IV132NG!im1`7A;wn11Ja92Bf+93^A4jTGuhp0}Bo>2%(|0q6;Tt<10aK_T|HKc`+8wbT6oiv?&O;;HOEnrHdk5-gGct8QYF=t3DgwvC}-ywDTS?8Zo
*SJSroke+F^(zFJY6=EB$RI$srqw1yDm=zA2A4dz%wCvP0|H&U;utqpCnNdPw@;9qo#p=!#d3q>>IhJGgs5efjEMzi<2ivLQ?}DmBQh{*f_4C2A^ZEU
cbON0#>%(9%1dYsJg&XiO%#PKE*p}~CJ=X<dZNC3B_85(a|p~Zu~>ZNnn&)~F5_suK(B4Q?CCQ+*K=FC;XHw9>az(D2g0tu<!1$`Rnlro84K9XNX8A+
iFww}UWB4<(RoGzs5pS@II<HK{7}K%1Q#MNSo{_;8qbgX%!cObGkAr(@pJ{KYbjJZ1zWiFOs~_9q>GS`22O{0V9Sp+<Xg<JOOeNlxky<=vVs_JwfNM$
WjIho5#F*pOE(z(1Fv!j?=>}la`mnB5OVc}Q+BfMx%<stv)^1yPitvk)pb9n)POlkFK@Zw<E=KNtj3~(ki3ofBJ+yHoZyOQw|HJ>{+QStFCvf{-UHMo
PgFsyMiE66_OT@_j)y!RItlt3X_UmLZU9*ArGM2et=5zu^ky<n{BwClFqHA<rdX0w&{N+zRh%A<4#y;r&kI{(XQk>PSF_w%9UP<hD`yen&!R}7Py}kh
3G)?x)j1v#4770*D{ZBc`{$8-qcT`D_5Pg>7f*-Fg*igf9;N&+gZAK=Ur=4f4%yp!oP3V_1zlSWM)@3|w^#?AAcq~hz!K$<>DKyMM(yE#1-u7#;SW>1
-24y-TWyT5ul^9i15T%P1`oUExG%?X%s}sP9Qo?lnU3;nJ+dC_5oqL|O25wi(;>KYL8X-+5wXNFSSb-CJyPUnmpH|1OT^5L?l?KE@z9Yvk*hZwX~}Qp
4${623unzSpBu!KADiOms~LWZ_WrB@O6zCY(g50L!NCtx-v=ce&N@&w%*nWQzd+7i$;>#1Q0Lw@g)Ce8%$eC6jBw+tmb+ZjW!sS#Oi3;;KOq5Eh6E5-
lhMf{n)oWB3GA6}CAQs@n!NgE)nE(9`Q%;SQ}^y?gV1JP?KA5a=nq-}5s#-qHTkuqJ@Vi_!cR!cz_O}*T*_&Z?NZ)IDM#pEUj?tEOne<>X}~S1*FEBe
FMM*s%SlcJxbjrXeQ9awHTwuaGRlH`+l0JX{KmURF%&DTrWuh$9by*VZbl4j5lCDf7kQRh@giCGER*O{UWV!E+wFzVG)G?ez*i_(plQBFaTi?)G)c0D
=k4bzE?ko3hDd%Rk5pwa6xHMcMsV|*>4tsxIV!mu4Ll=Jg&d5ZjX;A)?Z}MC#{AB`$G%1X7c7CaJiKimmlEwYjpAwIC!RLGNjbOwghIe+fRG?~#Rv<6
qI_qKz=MLP^Qe+iO+$K*K+09Dq<K@ahPi)5CauuC>I2?6IYI3HsuLNP@YX-ZC}lrFT)fDrZ~J3VRumR9Qgju6Qx*TOXQqOp@a^B4JpU*$ZLsE;7{uyp
f1-3G1lQ{f*=Jkien(1-cJ4?C25$5G!*}UQ<6=qPQAo;_a+PZZKg6pmAqZK9yPjo=renD|75+_Yxt_X5iq!s?T5_-{M{Y<7p&BXKJvWh#HWkj+D)O?q
(lhAe(M3`L-PdL|SHC$kf*!QlGJuE!Y$vlBdXO$sGpvFf$m{CKusNAw)08Pib+_klyxG3v&75d)ftbxVN~epr8Y`9vn1(a?Z8Z?JkP6r;gJV!tz}p|o
uVI^YM0*2=@JwS;V-XJ)4yO7Fq$(&azOHN=+m{M-A)4veoqi}@M@CAx3|()+nap9Df;yyVJtT$o_r#W;b}G-sa6@#uzavk<9XayEp8?}*+qBwY>OTAw
_&A1+#|O@yw_(npi3fpnP`6^dxajnP88dF4sl1yh13IJ+D|$14<&6QdA%l8;b}JiPE24)JU61f!ip=Po)66`nCoqcBQDQj^ATz|>>U6W}`gD#>!)^8Y
Fhee&B_ivV5(#3Re!{Ml<JNCuIC9z6zMa*(4HU;K^JgR8*S|o388cnvQ@aXk9)jQi{;tpRimCYdI#krhffj?6xu3TIJFAvlImW)2HGEvON89_BxYBiC
p6|ja-?c844R!OzyWc09<z*F7z)I=16ceyU&ibFXX?E>>3@ADLrbZ>toCkfqa_z<BXPj>96}e2J1^lzWET3Yv*9cM9*arD>K(;^IR?BS*QkgvXlehk{
SL8LLN_4_hLVvjMm4yE265RacSO>Euwu`N0m%a7l;tE!cDuU06ry}a>uML}sU`51%ibu|qs6=h9q7)l2@IfeS*VknmpJk!#U<Yvs#|cq>93gi)LIQE_
^L;lj>7V(v6Gc?HCktw$I2J@C8r(wX-6xf>b!+_4buuu)7w38&3rZ_J7W6H6OFxEcp!o*HfOb&oq7Qo}J+X2W&bm-4;`f3c_&iyOkS}3Di-NL6Gp;2q
$<rTSyAef4B|!^2qVnv{azVrIxRCOuyxMv51!d?9v!7jK!ao5)D7bN6KemG{RWb3(px)T;UI}K>BqW|NvEy|(AD3GE#9dZ&NcEmOgWxTuV}MjJ=Hgb)
Hz^7RBz*@ayaec+pG3#1CWvDWVssAal*b}6!kxzwhij~p@$koDIc$;VAdnpeU#^d*9ENya;B=#R@>zz_pqmhifn?;d*|{9+NrMKA$@qJZ@j*ZlXN{V+
ut<PyB=g)Fl*{Zfq=Cj0YOjNxjM812$Mz84r@qG8wJUK>3}+sz3W79-l6Oxmn$=|F28SYk>&*^Jes#Z7OX4-h#E7=x`P*0%mHf*%sQ2_9_@E~mr^>o|
mo&1?2gm>G4;x#-t}Gs$eb+biQwDeJf7&>0T=ql7N!vbT|F}-Sjk3~f_(J@0=oH;{;%}%^%TOnLM50A+kBQ4#a#I2(!5gd@AbhR3F1M)=0qNciYpMq(
_hY*Url^U<(tg0RW$+B(HOUQG4ppTn&>3U0&`95UjQUGgV8&F8!;t$_x<fx90W5uvED_!o=zP0Rw)W>M3?6UzFs6LsS~!pC%b<p^(GEB)9If;7AIO5?
(zKiR@27)?#wzD5rF`0<aEf@KVY=yd2#AqB^{+4Xek`v#=BE1-;%9mfDSsquTxn)<OM~i2X;76JOJbDvIzTa%ZtIPn-qpkHn5uELK2rSq@miOWoi6gR
L+iAKh$u9vD}J~tv6t9Bj}`8Cv8fDcy9QutP`>a2B*c?dWz<lq^0^yotV{f6#z)5$z5Kk=D_`j{WUM%!K(AU&h?$O7IH|Y0ABU<!m4pS7`SsfN(l?*9
?T!68wmeK%=O+^Ha)_sfIM|4vwLe0RE{U_m!V|0zmBO1yyQTnW{vAtvD2pxAMs6e4l13gH(qjqhWvY<@_DthsI5Pz|X?H(&tKByQll+mItA7S-YO?sb
xH0}@N~+w|46VatDL?V5SN4SXq&4daZtXEIhi&mXN`)h%tYoNNG7i=}LrLnyyA2tLygX(zI^>&ukg48LlX8i$(`A#lzeI2;!LUM4R#7$@Q2#_v-d_vi
<#;#kfD?C2o0jg4WN@;a=aR{CtP=EXXO|l^XGCTrB+?IL!E-t3Nj%7Q*{l#Aq>TU4SzE6ky8%Ogzkis5UNZRpnw&S8R96{>VS_&LA|3mi)-~ivBkxXb
Yf0HG;ymwYtQs{x*Pgw+j0Rb2a|0c26czgV{Gm{)q5v}7+s625Or`E~V@mf}r1`!1b8hn!{469t#m#70pge!P^~c0zvgh?@8wR_VqH#4v|G=Zbi>UoT
tJ8m-;STQInA84XyS+ZxE;_Z@M?F73K+5yV?zxj?;>L(j8{^TMODXheraek?RR|D(RRky@=uvySDok+i;5ZyU92fdXv!|U=D$WWpAn7N6lr8d(lCq^}
iO1nv*1z{H)j~xUPUW>bA4<VIL(cN`=GJW8O`JH*yn!y;(=|X;->wQpCKR;m<;`b`qq3~jsl&!kmx$ZLO(bUJ^x=+%6JvFkn82D4Kj*0^^%`#O?you&
uA0@M#78;F(Wu$%GAojo53J|y7!G57+*D;=$vrI|tUV5L&?^QHqmt>+syaT<tfr|=a2eIQ%is5>!j%998X)=m{QLKS5tYiAu^xFF6z!yG3$cN*0Mfz#
*!5Kumo074xZ8u&Y^y<6+(<=GQ^xn^$!Vu2yLEct{Crd@Qr&>~H=+igf~;f=lPa<*zK1Oc`5wp&a$?4rwn;%8qkQ!Laey50N$6$~0U}j?t$T=*gYYNo
o=L9rsV}9RbfcWX$KDR)`OMV#;X?(5fA&EPtkl&HwjFP+t){@XH#9SkHnlCJ3p(ksN;<iDD0ZG6B{%TJIy}PF-$QHJB66oia`9v{eJ=!A+xMbTFAqvw
%R=tYg`V-91rlpgesB1lYr4Q#??S<GJmRqchOpX59Pj7Xu6xL?yTCGzlckxpoo=R*Ww^A1vo*3pSvYNzA6BH<5I(!MduAU?aTevd1gxyc$@-dVP>qU8
v4&~-7r4nzheB20@V|i)F7`6>zY}nMxEL+D7<k<3WfArQCsSd?_|WkvQVM@RsOvsyPn=cAj-NV~xS*$w#YRO275hut)D}hM0<3nf_ArZm4(j_36uFd$
^WACmra7T2diL0*Tn0bZZgzE&y<e=~zSj@K%Bz+Zk6WXg)Q<?L_>rpW#tSNrX-=}&CS)Lu@A^>3hGY+qlcCTZ_QD;;4!)Y~LS;8ZdMoM2PFyeYcRQHe
^%QD5lTM(|++lFptE%NzMGUcPm@Rk6B&9%+lt3OAoEeFAqS1r6!ds4+0Q%xITDLBn%}nAc(I{~&8JNA+w`N9)ku3~!w<|3cZhybo<S?k|0g<7lBt?*;
R;+uJI;1n|0Dq{hs&m>y(Pm*3{o1e7r!11ddjOYjfAPl-bIA@<rutB9`u|BFsit1-iD%mQP$QQh^r1|FlCp?bC9v&m9ybyR(E0pXIhR8(l-icOW!^1x
o}>_Tqm1!W(=)+Y*5W9|iHePGe0O7*HxsF@WFiq-Q4;z#9?XprsKxJq*>%a%vps2*0M|+Wg<%kdDtR?8Psx)_^OSfq?_e;6<S9oxK9(qTNC(bcf;*G1
H=SwFFcj5Iqc^7yLw7~6tX2kvgFrI9^Z{W27;ZCo8}>)!I=iVcAf4GxRgq7e`X{{*j7l>8+mcH&d|ZM+GFL*`)L0J1O>;OkNU<#}Zm^rd89BeK{dLK{
Y|UGb=q}QJQ!-{kn<11VLr~4hQ3xvHB6va{>L@lfNpGkm<D$aa@7w_b563+wC`?4-&yWRO??*ol3DQOYVWZqG8V?a^KD3Ro;8e%vrq%YObS|ZIRxIb4
wU>YH+>zfbbjX&h;1?^Cf^*4{6I##@#!P=KSC_$X|CSACZ_s&6tx|^k6##15>!QkJ|5jPc#)|+N8)7=Mr7qd1PI;D+3~MpcLqrfFx)fERxcL_zY5;M-
@KQZsV)tT^re+SAR6;6+qqMU2uS$?Ru+(KU3IlYTh5Y2ip4`8{$oZx>ttZ|V%~~<nZV04f10i|a@Zb|1rb#b^*yeEabAw0nzaCx2^WxoB=y!d4E`R4D
Bcz0s#nH*GwVpd7*(7C-I(SS3xF!7?FyGx$EJ#+5ZPVaJ0x|8h0ibA`nJ6aG;;;dZ!uy0y#)(%fgpwEW6z$z!#LPWb$}8<NsL{IoRbo#=R<_#yym$i%
ZCbuY5eon{Kc0PDg_U6;($SKbRehu-MP?pVhMKvHcy96*=VP6K6p{s+#tRpmCD@E+!>SOiLh~5w$6Hx^uT4#!@*<B%*kG37qK(JDE8RxOou)7G;S?@`
G%oJSG$i}*;drg+OM%u%%FU30F8?s)xDR33l<|0YS!nURT~JQ7^IhPoYk$W=lz&FeY0xh5u;=>N&0-7T9Qn$@9w*awlknu40X#IFP2kvdJx)n+(q7e0
T@8kvZhQTDpJ4<-QG+4(WB~M^_}_m4Zza`A
""")]
    return validate()



def source_bound(E):
    import math
    from itertools import permutations, product
    from collections import defaultdict
    from fractions import Fraction as Q
    import numpy as np
    P,U=1701093239563,2**40
    M,D=1410115789,100000
    B=sorted([p for p in product(range(-2,3),repeat=3) if sum(map(abs,p))<=2],key=lambda p: sum(map(abs,p)))
    idx={x:i for i,x in enumerate(B)}
    group=[[idx[tuple(r[j]*s for j,s in zip(pi,sign))] for r in B] for pi in permutations(range(3)) for sign in product((-1,1),repeat=3)]
    def bits(a):
        while a:
            i=a&-a
            yield i.bit_length()-1
            a-=i
    def image(a,g):
        return sum(1<<g[i] for i in bits(a))
    def canonical(a):
        return min(image(a,g) for g in group)

    def tr(a,d):
        k=[tuple(B[i][j]+d[j] for j in range(3)) for i in bits(a)]
        return sum(1<<idx[p] for p in k) if all(p in idx for p in k) else None

    def equiv(a):
        if not a: return [0]
        p=B[next(bits(a))]
        options=set()
        for q in B:
            d=tuple(s-t for s,t in zip(q,p))
            v=tr(a,d)
            if v is not None: options.add(canonical(v))
        return sorted(options)
    def terms():
        base=defaultdict(int)
        for i in range(7):
            base[canonical(1^(1<<i))]+=M
            for a,b,w in E:
                base[canonical(a^(1<<i))]+=w
                base[canonical(b^(1<<i))]-=w
        return base

    def orbit():
        a=np.arange(1<<18,dtype=np.int32)
        rep=a.copy()
        for g in group:
            b=np.zeros_like(a)
            for i,j in enumerate(g[7:]): b|=(a>>i&1)<<(j-7)
            rep=np.minimum(rep,np.minimum(b,b^((1<<18)-1)))
        reps=np.unique(rep)
        assert len(reps)==3236
        return reps

    def core(reps,exact):
        core=1-2*(np.arange(128)[None,:]>>np.arange(7)[:,None]&1)
        shell=1-2*(reps[:,None]>>np.arange(18)[None,:]&1)
        links=np.array([[int(sum(abs(r-s) for r,s in zip(x,y))==1) for y in B[1:7]] for x in B[7:]])
        energy=shell@links@core[1:]+core[0]*core[1:].sum(0)
        powers=np.array([P**j*U**(36-j) if exact else (P/U)**j for j in range(37)])
        a=powers[(energy+36)//2]
        n=1
        while n<128:
            block=a.reshape(-1,2,n)
            x,y=block[:,0],block[:,1]
            z=x-y
            x+=y
            y[:]=z
            n*=2
        return a

    assert len(E)==115
    for i,j,_ in E:
        assert canonical(i) in equiv(j)
        assert i.bit_count()%2==1
    T=terms()
    eq=[[389,294,-3935399],[771,15,696356145],[912,360,-75981698],[960,204,-33685452],[1545,294,103581320],[1604,408,5976564],[1608,420,-121126645],[1668,312,17928409],[1672,354,-15513603],[1689,1626,-33023589],[1728,216,22274661],[1740,984,-3454064],[1800,300,109724797],[1805,798,-112263582],[1830,1581,294662327],[1833,822,-429072564],[1856,156,33731025],[1868,924,41047511],[1892,1708,-4946773],[1896,948,69923332],[1920,30,-106194913],[1932,860,17171425],[1944,1628,-43125195],[1956,1644,-77371756],[1960,884,-50797823],[1977,1914,141555921],[1988,476,-2722668],[1992,492,16772795],[2016,504,-10260347],[3840,60,-8498768],[3864,1596,-79528217],[3869,1854,33410923],[3993,1662,209850834],[4029,3966,-80361992],[4037,510,-4190645],[4038,509,46644455],[4044,1020,-16082333],[4056,1788,-47310365],[6402,6149,-218524093],[8962,270,19427411],[9225,4866,-635513111],[9473,9088,4056946],[10120,9609,463843163],[11265,9600,-9141127],[11525,9605,-26657686],[11650,11395,9189329],[11652,11397,397734887],[14592,6657,38723288],[15108,14851,-430275000],[26625,5888,-32859807],[26885,5891,421734432],[27010,26755,-408430353],[27012,26757,-11597015],[27393,14081,11748398],[28419,26499,-61602621],[28421,26501,59784526],[28546,28291,-578626],[28548,28293,-63241319],[30980,7683,-68625789],[31233,16128,-798585],[31236,15874,-2924309],[31488,15873,72753420],[147461,4482,216879614],[148229,13186,-4167139],[151556,6274,-307195493],[151560,6276,-16880934],[151817,7044,393758422],[155904,4737,-87436943],[156417,13185,-11180234],[160001,7041,60779708],[160004,6787,137822043],[160257,14721,-8688948],[192516,184325,204066768],[1052163,6018,40797883],[1052289,8064,90302862],[1052292,7812,-28357133],[1052544,7809,64446512],[1052547,8067,-447360751],[1056258,30852,20637301],[1056517,31107,-4651904],[1060224,15489,-77475838],[1060354,13954,25043340],[1064322,1064067,37460680],[1064451,31620,64027506],[1064453,31618,-48119560],[1076739,30594,17906390],[1076993,30593,-12562438],[1076994,30339,-22096297],[1077120,32385,12358542],[1077125,32645,-6101318],[1081218,1080963,31270195],[126207,0,398612],[72,0,820156503],[36,0,1789309],[126174,0,29608],[11271,0,2901793],[11308,0,336114],[11277,0,4720273],[11278,0,1655002],[27823,0,800104],[11530,0,1101268],[65501,0,331440],[9240,0,82577320],[848,0,11061948],[54899,0,892184],[1188,0,6660065],[62939,0,118611],[25788,0,172067],[11337,0,1198894],[1152,0,173909799],[8976,0,5914196],[48,0,261212070],[1824,0,2419562],[816,0,10564598],[13089,0,268209],[52446,0,20597],[129023,0,118166],[127998,0,304132],[15389,0,13890],[9225,0,98721317],[9226,0,166389348],[9729,0,25075355],[1217,0,3924790],[9730,0,31242389],[147453,0,338485],[8472,0,51482905],[65326,0,435530],[432,0,9663505],[56831,0,176304],[26520,0,30554],[62463,0,81236],[804,0,3864588],[768,0,14230153],[1515,0,80982],[45,0,1938278],[9828,0,858513],[9732,0,31639252],[1162,0,62302052],[464,0,59803161],[360,0,14441890],[3264,0,1878415],[57324,0,17121],[128958,0,151312],[1224,0,60695120],[56549,0,643692],[60729,0,549103],[52434,0,78391],[401,0,27742906],[3495,0,253694],[54655,0,42375],[1192,0,61928845],[15375,0,704557],[26417,0,451068],[63047,0,29906],[28499,0,112168],[4899,0,725192],[404,0,62055412],[1602,0,40905588],[786,0,4807708],[1601,0,7334412],[1164,0,17845402],[26937,0,49133],[801,0,1038084],[62417,0,368671],[89,0,49299433],[1925,0,1163362],[1569,0,8806191],[8160,0,37554],[1155,0,27975525],[1572,0,25059587],[11361,0,2282226],[1696,0,6041600],[1570,0,25355419],[408,0,30017708],[1185,0,9178786],[64719,0,762244],[16349,0,6453],[402,0,32811332],[9357,0,2078607],[15411,0,1501134],[128993,0,617071],[9889,0,164730],[15455,0,513288],[15575,0,294231],[62253,0,227469],[312,0,8331142],[1632,0,8003984],[9360,0,8573321],[8280,0,22494433],[11592,0,3898350],[16338,0,127825],[13530,0,791352],[53484,0,302274],[32475,0,12542],[771,0,2152604],[12785,0,49869],[9862,0,1733839],[8506,0,2397005],[14082,0,671546],[27132,0,408372],[163833,0,153642],[14220,0,364211],[14286,0,76787],[62403,0,193044],[9747,0,2010670],[9183,0,24231],[298,0,3873561],[62415,0,42980],[212,0,33304976],[12705,0,560853],[9739,0,2184417],[28582,0,302245],[30407,0,1230095],[126843,0,359196],[11457,0,2011873],[64749,0,1398],[9859,0,2472718],[291,0,1398313],[393,0,3634327],[32460,0,1160805],[9812,0,3394128],[12689,0,291487],[9832,0,1147410],[53292,0,169538],[1728,0,5305114],[53025,0,447794],[9754,0,4695302],[8979,0,915538],[4896,0,381139],[12675,0,1466719],[10049,0,2905034],[773,0,1193884],[101,0,8636816],[9763,0,738994],[9825,0,1110438],[9778,0,2830547],[11573,0,318378],[12677,0,520145],[9874,0,4299845],[1862,0,3015322],[394,0,6726177],[11313,0,225660],[9936,0,2322956],[12139,0,53720],[12033,0,732367],[11292,0,1854908],[9876,0,2036530],[8602,0,160343],[1619,0,1672552],[28588,0,1012587],[12682,0,2665009],[15810,0,671096],[1186,0,112133411],[11532,0,2199097],[53207,0,163979],[9657,0,1056347],[13260,0,110512],[52347,0,926229],[9741,0,2864750],[15743,0,226935],[11619,0,1235848],[31637,0,256414],[126771,0,119260],[9396,0,3965201],[3267,0,1290919],[26334,0,969678],[4961,0,747426],[28131,0,637274],[12718,0,1127108],[52653,0,469008],[12492,0,916418],[1699,0,446934],[9896,0,2152983],[29356,0,1089725],[15695,0,1057050],[53487,0,799605],[9756,0,2602951],[10182,0,424434],[1932,0,1559070],[1731,0,1980529],[11367,0,43723],[16211,0,439881],[13061,0,1809576],[11500,0,14624],[13488,0,2418380],[13090,0,137892],[135981,0,329348],[11316,0,586402],[28137,0,243595],[8313,0,2374416],[53310,0,120183],[31455,0,812221],[9801,0,1383450],[28413,0,831888],[13829,0,589545],[11331,0,1618435],[12252,0,141537],[29399,0,439354],[147429,0,142207],[8574,0,1095235],[52479,0,542388],[63173,0,450779],[9996,0,3712985],[12514,0,1102232],[8538,0,2411041],[31323,0,383758],[9466,0,2263410],[11352,0,4693745],[13059,0,165469],[53043,0,411368],[9766,0,4119677],[9336,0,3619045],[12757,0,40358],[11368,0,3346660],[162741,0,48899],[13157,0,284678],[64733,0,553842],[57315,0,20435],[139233,0,123463],[27825,0,3505],[13074,0,393363],[28505,0,611002],[60861,0,841380],[31445,0,1076632],[12528,0,263867],[13775,0,1100458],[9245,0,8359907],[1535,0,856909],[2040,0,278567],[9750,0,2407717],[12144,0,304336],[990,0,684085],[9400,0,2375110],[60894,0,916722],[15795,0,236001],[503,0,775754],[13994,0,959359],[9305,0,4749315],[28439,0,79154],[10116,0,3260457],[11649,0,2009066],[1859,0,572858],[887,0,425441],[9946,0,552275],[9928,0,2798324],[53247,0,469669],[9259,0,3735572],[13830,0,1648009],[28318,0,764755],[12268,0,53301],[9873,0,515268],[11656,0,2058980],[29292,0,699615],[8220,0,25622962],[28671,0,282784],[13546,0,1477565],[9385,0,3658238],[9901,0,119926],[9417,0,2689760],[28611,0,997967],[13938,0,497515],[14162,0,914217],[139239,0,193159],[9393,0,2499051],[15466,0,428587],[9513,0,694938],[14087,0,1347330],[851,0,1284033],[1206,0,1799469],[14242,0,99489],[9451,0,788485],[9753,0,2434937],[120,0,1599182],[1706,0,495852],[8537,0,4811878],[240,0,26274015],[52654,0,640071],[836,0,20249609],[9534,0,629303],[28204,0,1462351],[9022,0,41017],[10236,0,465162],[13092,0,602670],[12271,0,246026],[10017,0,239388],[63102,0,799096],[11508,0,1109010],[15423,0,107038],[9459,0,431766],[31483,0,281183],[9355,0,3228871],[16158,0,674722],[56556,0,81465],[12744,0,2121842],[12513,0,1754459],[9720,0,590849],[15414,0,1330768],[10020,0,1312892],[61899,0,745513],[62718,0,29772],[11460,0,3031765],[12695,0,1438984],[9770,0,2625962],[62429,0,287184],[9261,0,1501668],[62430,0,660273],[11690,0,1007783],[9990,0,1425110],[12156,0,769910],[26170,0,1908152],[1871,0,682248],[27870,0,1191355],[13145,0,913523],[1218,0,48357999],[4077,0,120586]]
    punct=defaultdict(int)
    for i,j,w in eq:
        w *= 10000000
        if j==0:
            assert 0<i<1<<18 and i.bit_count()%2==0 and w>=0
            for g in group:
                punct[image(i<<7,g)>>7]+=w
            continue
        assert 0<i<1<<25 and i.bit_count()%2==0 and j in equiv(i)
        T[i]+=w
        T[j]-=w
    t=defaultdict(int)
    for m,w in T.items():
        for g in group:
            t[image(m,g)]+=w
    rows=defaultdict(dict)
    for m,w in t.items():
        rows[m&127][m>>7]=w
    rows[128]=punct
    bound=max(sum(map(abs,row.values())) for row in rows.values())
    assert bound<2**63
    reps=orbit()
    A=core(reps,True)
    H=np.zeros(len(reps),dtype=object)
    for c,row in rows.items():
        q=np.zeros(1<<18,dtype=np.int64)
        for mask,w in row.items(): q[mask]=w
        k=1
        while k<1<<18:
            block=q.reshape(-1,2,k)
            x,y=block[:,0],block[:,1]
            z=x-y
            x+=y
            y[:]=z
            k*=2
        H+=q[reps].astype(object)*(A[:,c] if c<128 else 128*(P*U)**18)
    div=48*(M*A[:,0]-D*128*(P*U)**18)
    assert min(div)>0
    ratios=[Q(int(x),int(y)) for x,y in zip(H,div)]
    cap=max(ratios)
    ceil=math.ceil(cap)
    assert all(ceil*div>=H)
    t=Q(P-U,P+U)
    k=sum(t**j/j for j in range(1,31,2))
    inc=Q(P,6*U*ceil)
    print("PASS",len(E),"odd and",len(eq),"even terms;",len(reps),"shell representatives")
    print("int64 absolute sum maximum",bound)
    print("ceiling on susceptibility",ceil)
    print("K_c lower integer in units 1e-14",math.floor((k+inc)*10**14))
    print("chi at K<=0.21820000 by trial monotonicity",ceil)
    print("extra",sum(j==0 for i,j,w in eq))
    assert k+inc>Q('0.21820270051964')
    assert k+inc<1
    
    return ceil

"""Upper certificate. Local research version, December 2026.
Modified from nikcron PR 267373, commit 095750998aa6c9b60d13ab6f2a5e75b0eca0b788,
github.com/lefttosolve2/open-math-agents. Apache-2.0. See accompanying report.
Degree-25 polynomial, transfer correction and exact verification of integer Gram factors.
"""
import json
from collections import defaultdict
from functools import cache
from fractions import Fraction
from itertools import product, permutations, combinations
from math import comb, factorial, lcm, isqrt

import numpy as np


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
    d = max(j+k for i, j, k in coefficients)
    mid = 6*r - 1 - r*r
    half = (1-r)**2 if small else 10*r - 1 - r*r
    left = chebyshev(mid + half*z, d)
    right = chebyshev(mid - half*z, d)
    by_order = defaultdict(lambda: Poly(0))
    for (i, j, k), a in coefficients.items():
        by_order[i] += a * (4*r)**(d-j-k)*left[j]*right[k]
    return sum(transform_numerator(i)*q for i, q in by_order.items()).table()


def bernstein_axis(p, axis, a=0, b=1, den=1):
    """Power to Bernstein basis on [a/den,b/den], up to a positive factor."""
    q = np.moveaxis(p, axis, 0)
    n = len(q)-1
    common = lcm(*(comb(n, i) for i in range(n+1)))
    matrix = np.zeros((n+1, n+1), dtype=object)
    for i, j in product(range(n+1), repeat=2):
        v = sum(comb(j, k)*comb(n-j, i-k)*a**(j-k)*b**k
                for k in range(min(i, j)+1))
        matrix[i, j] = v*den**(n-j)*(common // comb(n, i))
    return np.moveaxis((matrix @ q.reshape(n+1, -1)).reshape(q.shape), 0, axis)


def halves(p, axis):
    """Midpoint subdivision, scaled by a positive power of two."""
    a = np.moveaxis(p, axis, 0)
    left, right = np.empty_like(a), np.empty_like(a)
    for j in range(len(a)):
        scale = 1 << (len(a)-1)
        left[j] = a[0]*scale
        right[-1-j] = a[-1]*scale
        a = a[1:] + a[:-1]
    return np.moveaxis(left, 0, axis), np.moveaxis(right, 0, axis)


def splits(p):
    stack = [(p, 0)]
    count, depth = 0, 0
    while stack:
        q, level = stack.pop()
        index = tuple(map(int, np.unravel_index(q.argmin(), q.shape)))
        if q[index] > 0:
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
            diff = q[tuple(left)] + q[tuple(right)] - 2*q[index]
            scores.append((k*(n-k)*diff, j))
        require(scores and level < 80, "failed polynomial bound")
        for child in halves(q, max(scores)[1]):
            stack.append((child, level+1))
    return count, depth


def nonnegative(coefficients):
    den = 10**12
    lo = 5*den - isqrt(24*den**2) - 1
    mid = 3*den - isqrt(8*den**2)
    for small, a, b in [(False, lo, mid), (True, mid-1, den)]:
        q = polynomial(coefficients, small)
        if small:
            check_integral(q, coefficients)
        q = bernstein_axis(q, 0, a, b, den)
        q = bernstein_axis(bernstein_axis(q, 1), 2)
        print("Positive Bernstein boxes and maximum depth", *splits(q), flush=True)


# Lattice Green integrals. The two parts meet at T=98.
T = 98
M = 384
B = 18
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
        term = (term*(3*T))//k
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
    u, v = negative_exp(3*T)
    scale = 3 * 6**(len(table)-1)
    # I_n(t) <= exp(t) and its omitted series is bounded by the
    # tail of the ordinary exponential on [0,T].
    require(2*T < M+1, "series length")
    error = 6*T*Fraction(T**M, factorial(M))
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
    half = [Fraction(comb(2*j, j), 8**j) for j in range(B)]
    poly = times(a, half)

    def moment(j):
        return Fraction(factorial(2*j), 4**j*factorial(j))
    v = [w * moment(j) for j, w in enumerate(poly)]
    # Uniform bound on the error in sqrt(2*pi*t) exp(-t) I_n(t).
    x = 2*moment(B)/(2*T)**B
    y = 3*T*negative_exp(T)[1]
    z = 2*negative_exp(T//2)[1] * sum(abs(w)*Fraction(2, T)**j for j, w in enumerate(v))
    return v, x+y+z


def long_time(d):
    coeff = [1]
    norm, err = 1, 0
    for n in d:
        v, e = large_coeff(n)
        coeff = times(coeff, v)
        upper = sum(abs(w)/T**j for j, w in enumerate(v))
        err = err*(upper+e) + norm*e
        norm *= upper
    u = sum(w/((2*j+1)*T**j) for j, w in enumerate(coeff))
    lo, hi = pi32()
    require(u > err and 2*T == 14**2, "large time integral")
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



import base64,zlib

UPPER = "0.224148"
RATIO = "1565642057121549/1000000000000000"
"""Directed lower bound on the signed spectral correction. See Radial.md."""
from fractions import Fraction as F
from math import comb,lcm
import numpy as np
if not __debug__:
    raise SystemExit('Assertions required')
J0=F(10300,1000000)

def check_integral(q,co):
    d=max(j+k for i,j,k in co)
    assert d==25 and q.shape==(53,26,13)
    den=sum(co.values())
    assert den==1884976565301
    m=64
    l=q.shape[2]-1
    norm=den*4**(d+l+m+1)
    w=np.array([[comb(2*(j+k),j+k)*4**(l+m+1-j-k) for j in range(l+1)] for k in range(m+2)],dtype=object)
    A=q.sum(axis=1)@w.T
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
    grid=sorted(set([171573]+list(range(171580,172001,10))+list(range(172050,174001,50))+list(range(174100,180001,100))+list(range(180500,200001,500))+list(range(201000,1000001,1000))))
    a=F(grid[0],10**6)
    assert (1-a)**2 <4*a
    av,ad=primitive(a)
    out=0
    for v in grid[1:]:
        b=F(v,10**6)
        bv,bd=primitive(b)
        poly=A@coeff(b)
        l,h,t=logbound(a,b)
        num=int(poly@bv)*ad-int(poly@av)*bd
        lo=F(num,bd*ad)+F(int(poly[d])*(l if poly[d]>=0 else h),t)
        out+=lo*10**16//(norm*scale)
        a,av,ad=b,bv,bd
    assert a==1
    ans=out*F(7,32*22*10**16)
    print('Radial lower bound',int(ans*10**10),'units 1e-10, credit per axis loss >',J0,flush=True)
    assert ans>J0

"""Two-centre conditional projection with the radius-two shell.
Arguments are exact Fraction values unless used for numerical discovery.
Mask bit one means spin minus. See Projection.md.
"""
from functools import lru_cache
from itertools import product
from math import prod

def projection(n,r,phi):
    assert n in (1,2)
    a=(r*r+1)/(r*r-1)
    order=[(1,0),(0,1),(-1,0),(0,-1)]
    pts=[(x,y,-1) for x,y in order]+[(0,0,-2)]
    pts+=[(x,y,0) for x,y in order]+[(0,0,1)]
    @lru_cache(None)
    def square(ha,hb,L):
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
        return (first/(2**n*total))**2
    table=[]
    for mask in range(1024):
        x=[1-2*((mask>>i)&1) for i in range(10)]
        H=prod(2*(a-x[i]*x[i+5]) for i in range(n))
        table.append(H*square(sum(x[:5]),sum(x[5:]),sum(x[5+n:9]))/2)
    return tuple(pts),table



def correction(r):
    alpha=F(371,1000)
    phi=(F(1),F(920,1000),F(742,1000))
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
    def terms():
        for coef,f in [(4*alpha,funcN(0,phi)),(16*alpha,funcN(1,phi)),
                       (-2*alpha**2,funcV(0,phi)),(-8*alpha**2,funcV(1,phi)),
                       (-24*alpha**2,projection(1,r,phi)),(-8*alpha**2,projection(2,r,phi))]:
            assert all(type(v) in (int,F) for v in f[1])
            yield J0*coef,f
    grid=10**14
    scale=grid*1024
    obj=defaultdict(int)
    for c,(pts,v) in terms():
        indices=[SITES.index(i) for i in pts]
        assert len(indices)<=10
        x=[(c*y*grid)//1 for y in v]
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


def gram_sums(num, weights, orbit_id):
    """Propose integer factors, then compute exact Gram contributions.
    Only the final integer contributions enter the acceptance inequality.
    """
    raw = iter(START)
    blocks = []
    factors = []
    n = len(num)
    tangent = np.zeros((n, n))
    for diag, h, width in INDEX:
        require(diag in (0, 1), "reflection label")
        left, right, fixed = front(diag)
        require(0 <= h < 1 << len(fixed), "fixed plane assignment")
        base = place(h, fixed)
        rows = np.array([place(i, left) for i in range(1 << len(left))])
        cols = np.array([place(j, right) for j in range(1 << len(right))])
        ids = orbit_id[base | rows[:, None] | cols[None, :]]
        blocks.append(ids)
        size = len(rows)*width
        U = np.array([next(raw) for _ in range(size)]).reshape(width, -1).T / INITIAL_SCALE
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


def unpack(n,text):
    raw = zlib.decompress(base64.b85decode("".join(text.split())))
    require(len(raw)%n==0,"integer payload length")
    width = len(raw)//n
    return [int.from_bytes(bytes(b),"little",signed=True)
            for b in zip(*(raw[i*width:(i+1)*width] for i in range(n)))]

INDEX = [(0, 0, 11), (0, 1, 8), (0, 2, 8), (0, 3, 9), (0, 6, 9), (0, 7, 9), (0, 9, 9), (0, 11, 10), (0, 12, 8), (0, 13, 9), (0, 14, 10), (0, 15, 12), (0, 24, 8), (0, 25, 10), (0, 26, 10), (0, 27, 10), (0, 30, 10), (0, 36, 9), (0, 37, 9), (0, 38, 8), (0, 45, 9), (0, 49, 9), (0, 50, 8), (0, 51, 9), (0, 54, 9), (0, 60, 8), (0, 102, 8), (1, 0, 28), (1, 1, 27), (1, 2, 28), (1, 3, 27), (1, 6, 24)]
INITIAL_SCALE = 1024
START = unpack(2,"""
c-kCU1z3}97e4D?0o#Dl-6@?45+=5v-Q6wfXZL3(b_ceiB8W&yC`iNTjxjb^v9AB+-*fHS&d$5{iT9lQ-1qZ*y?b}U-3bRB?;f1s
IKk1;t<uXY+$-GbnU_`gv+!rnQgo)V<5RzP%rm8p_y6uT&k|CO=Ou+^Y)Dz3hYPjYfYJ@auZS@0n&G}*gs`ABws3N#&z0Yt11G2X
$bS<KpjDgTDLid^SRkE6m_=9-109MOMU34`C*Rk)*SZ+&&=DX5Il&+JB8G^uEC=}7SK3!zysq$^yqr8cS6LDmfl*&K9Mi1QtTOBc
hri$dey3lzg5tp9z%Py%K41ac&;>rk0AfH>9~?idJ*<V_CqWsbjLF4OGJ%J*H((s2jnS4o0UP=teGr6Yz{l}%_DqZbe4zmVut5*n
FG>4=k%e`Zg1rf#%tRTMIO=B@1MZ051jp0Ce|MpXp|F;LKNH%RE#wN8(N8dd6XK_1S0R_Bf~`bYB8P>3(4EF>3Nm4?PnIXkzl8*7
(!A5Wk5{9`D=d+=OKvr<XkO9rG<54Wk8K_v-7!;xDuXJO2|!31NgBzk#7O9S=zC`U#YRs#{zU2;Lxg@eg=teSkWS1$u<k)kzFE)p
PxqQW;Pq!KVSm8O?;teq>9=hLqs9B5_*byr*}Ta38*F=nQVO<UTmN<vEZeedOL8Jmk1>uhQY>8=un-nDUH>c_UB9ZY!7x90ezKzm
P7VYO1g)D1<Kk=LYZ9loyTV4;csa5fU?1#5X6SeN(CI^gZ4mh9+MjC!r_o-(0@h||hU~)Z!Y2UodCBvVyJO+QFm;$ZefGRtw<d0P
?Bs0kbmZ{#`e2v7K6lyPi7#Xm_r935VZ$WZoJfbVi4Dq!5V~yZ4c|g=JJ*6<uRpz?o+7HkH`)qj1c$@=Jk3_k&e=be4`+hY+&qQ<
!HCxTrdL12mj;@II0(VV?>kh-?!qPO3t@U-T&3fl6T+iG-s^jB`8cH5w!@CKi{S1$t&utB9H_A;VS%<~uVTij@&U$zkwE7h_){JL
U-9OqoPk4Nh9-fedppz&yK^2dC5Zi_K7!_zBmDdmX4z477YOD?z(-=TeR$8`gU3k_{R?0fClx#&EP&Go0IqKV_z4<-I2?SO361vs
lg2-tSh{4eeR+7{j?|Fy>yJy`JwN+lW^}LY_2thK&-m?Y_Pocfi~n3#@NNGkU`!u;u;{brnf-Mam+XJIlRIm_?erI(_?`PJqYiFA
IsxRN-|cwPP0d{px~<kyoph9Z+a(v)jr7<a$O@Tx94>!Dmy9)8x0(mR+1N62uDuX7?-tZ>FDN&qd>%I*{=)fe&Wc;%5l}Q<KXYbq
D%}ef0J_an!9klUY9I=fyMOSerVxP`{(Cb)<(bZgf1%j67$#mPZ@i8~I`>KCJNs)VAph0a3MYJ6XeK;>gsNx=RqaH+O@XD;X61)%
>43?rA&E9TK=T4I1jo{#)yxyJpdWseM{rgjx(A$H@E3DOG3&{!C&!kUMt>^&RG4yit>=c24IziF7Hr;Kxx4cCz15`UpO$}Gx?&Gp
>blgmG%~N$b%pDSFJ^udC@iGuSc{$c&iv%Flffd|BKp5}P`SKzc}*Hum-TbO&jl8RubnfHmrdRju=ck0maYI3|K0w(-7az-cCPAN
1^Y&LrfsHer_F!Bm0eeM%>zjMwBgeR?wNqK>PB@Vcw%x^TCd!6u4pcVyi@In1elzjH@9eL60GkqX-@@U4Gu$biDFC#WZi7fMjrb*
!jb2`d;fqEGj8iE@FpLl!4AIj;~PMX2&&x#@Fe^r`cC$KBt~|$m4Feg{W+LJqX`OdwfVU;fJH9{t2aCl0vkrS;b1%amD^9ZpTpLf
<V?#<%Z+>XgrE9y>PtfW+m?j031@foyxcc={N(WuF2U)FT@|~&1qg0$Pu-pxoFvN++!?sjpN=1gJV-d(0!%Y6GcW6FcfshE(XG8>
U#=WpHN2{I{+f5uOQV;1Jb{<ba-QYnk{saS*N0ypv%v>-6Lk{~a=om#S>lNjm^Q1O)z*8z2Kr}joC~Iki&n>6)1j!(*P3d(geZnN
gyz|;-KmwZVG&FKGx;sI_eK{X54CiXaFTH9VX$<5>ijgv&<jX3{R?}tq5XUNci6A)oDcKixhdSdT6?v2=dv^aEz&Uf23wvj56~DD
0SM4-0>HQD+j~^V0We6D%*f=}a%=(Xw05nbv(j>Mr)A~jw@;t;^1gnx-8$Ls$5y+^KQ7<7L!r)ps@pg23S~o9u_^Y@?P8d9$)w5?
ThMbJH`a!cFg!Rv-N<eUhy)j|f7NW8JQnW%;a%$76gENIlT$u7$fNDRdB+Mo)TAV7?(lHcFW|)IhV<VzuE3-6<WD!w`nIF3NRSBe
{Dd3shSKK=@XW9MZiB;ji23XNaT;M#gGv1)2!zW`Gf7vPdRZ=zEv|-A+903`BHs2&tkfochd~5Q{L58GqCUg`=ofOKDtHKdKC5Zk
pBOzK!odu{7eDY{#n*IzTrz+gWdLYGzrMhqSf!;*2Au$*Ux$)9Z;aNl!6B%MrbCDX)!ki5;yihh_SO3S!LRqN57wYiY^(VAD09Y2
l=(^qYIAL^9N*5+wZ7q8#aL}TXtU}H6R1{#%W2NS1Cfq&eTo}JH}S3StSJt&(hq$)q0M70L*jO$xH^09_sA23Lz~4OVuQKSBLB1<
#M<ZS%~xl&!DnF7prCT<+oJ8PTuL?S*m@`7--pS#B;tE!{JD$J2XQF4?vZTza_=f|bCJwZ_BdCrN_JQ~gL6K>)EM4^%NN+S(^3d;
W$>^J_p>FgH5vjvgMAm@U)A*lsn-3mFg_qO7rN(wu^qq5%G(+sIeE&Go!Z@&H{m8Yro&vnn6uz84Wdd3o+th8Ak}&CCi7=UEfRi0
FmOBJxyk$0pq&L^L6>3%N&zC}Q$gXB+DC^Z5ZnhVv9J=D`v69W*T18d=ggJmY{e{SILcllJG~&&Y4_EqORtTefAP`JfZ!?DGBdSC
ssE)^lP`w)&IVPHm*!>?X`G%=KE~ovgtWYPV9n6VWnX39dEjpD4Qj7(kKQ$<!bRe+seks}#PlBjc?P2k&V)TF+uo*xf$hHq+Usmz
z|StGYGBL57vnyi+cg(<`xjhbci(yd^*d+_9P&mW;OwuPo8Wdg)EaLeJOvhTj~>i@mk6YNoW}Gi>%lwb%Dh;(-Im7MrogqqREWjO
fL;u|@<UUD7Dhm0cJYT~IIDdfeq_wXb)W`ICwt&(z$?`{`wLu#<hvbdmf+X8;M-^7-dA_aQ5!Y8@Ecxl|L54MF-?=j*I2uEtXg(-
0^y(ao+-x$K4%zD<9F?R^cHSpQwwtmq?KDJ8=WlOD*CVQMd$8Ht9lZvb<SBH#RKd8TfuSQ9`UdyOsMwLx$M|=e8b9)fyK$m3&x3G
Il;FbwqV$s0*7fgZ~FWxcycv<TR`BGEFY(3tL7*sF9Lr56<8DgA9y`G4wDC>P1n8F6<c^S(;4eJ{1OqESb~JbP09lhWuJ$#cd=Od
<GOXb`n%`&KWfNtIR*$$TEGd>Pl%tk2Vh)L`|Vl#cig`pX%+tY&A2l|NCNqP18GbM*xo_Nj;F>tsN&`8OUCid?Jh@LZX#~bY=h&q
kHK@m17J?$r{17HAyfYBWF|k{{~CMcLWj%W*Kt>>Mcd|eH%43hmjLf?xUzTtseb?&xN!etLQYM45lM0N&ik!bo0!YePnaG*?7!Q!
Gs6xJRd5`xjX99~LE09xn!~+yCEX_-ta;_PeU?cKO+%2-V{uH>0P3YG?=X{HT<V9Vd~dLh5TCxb$8FcT5%^Vi@7$f^0AsHy_eiGw
M!omjW(m)GD#DE)ckdtG1$UnJ?OhQLa0{PEzm^75&-HK21syLm^Y~=zGR<PZ?@Y8UX99!`fS=_;sIQ#<=mOLSeTiFlCcB4{3d<s&
0_PUM{sK7bHxaf|*F0<o=~x?WY1#J4Ni>*kDnpPQVCF_hu=Iy>uPTkBV2-9REuDP5;TZ=gt8N1Y@uxc=Y3B+L-dwJufI1dG>FL9f
39VR~vt-0=dFuAcsY5q=UzxnN9whv`@X)<S47GB0k3C#|t)G11R{p;io9my@x`>2DVNR2D*Qt@mZz)#qb_;|0>a1zw@YUwgu=B#$
7|CAef7X3_vgPsqIkrV7lPUr35b6)%p+58-s00uGohtZyWcq!EP0=2%aB~K45a1US`?syw5#bAUpZVkpeTqC=&cWCC-LcBT50DVp
g}5LlX32&Nz`72zE^PVo6@|LK@rBR=U9A|{2uKYVeTsZt{U!mFwE*q7n_%YWz2ArUhO=4veGI@sIBNF-bTxXQ-9Y#>stjIx-s|D|
VBI=Ot|0vnKu6CtsQVQQakj7lTKyqKTl~w3Ois02!F~-e2`=upgyxjZaO(yfK)5@Ea~?g)*1ENFDQV*YkvKNvPXMq7K-~>PfCd=C
ezYpWyK=?7y;cCvK<|w#zKjCXm5=~+0H!_bKBb3Dv38!}JY)E$wSLCB8S8#dIWYZ!`vdna;nPdqo!p(m-v-^KiD}{`6Ys7S-xc4T
Xa&`$Z=Swce7X9^&1E;2UA7^!?P=3$=00Tu?RE|3=>_<iwd{uBWBt!_%ZP@!dYzHY%vuzF%@rG{72|JR*$ba8(P8<c@=wp{3CmgK
+A$lv1uoRUwHrXdqSmc#g5zKV!r)iOLu>@XNv|C7^q-bL9I(6SU<nS=U4`%*1kmF%{JdDu(<2|IG2EW{X4Elr+>pXhmzIMdITXM+
^NvV*!P#;Dbx`GI*6r5qd2VLVjx;xbJg^6QtSs+|eW!h=Og?3|u1nYTdL{&IytMIBm3g%N)kRkq-JZelTxGV(EaWQf6Lt!AO5L?T
5QYiEEJ}Xqps-WeB~aZH(`?ghKhH0YeX{(?@@1}KXv=8J*lG=qd+zPI=dlnWJsctD>D#Krz8ifv+V29~4!9k#xf3{pO@mG2d(#x_
i`Ex?N}@fpQv}!rBhO>xUlW^*P=Lk8LsQDGhD|^Ir2C(_1$|c*hWz7`d<Y;7-kPpM{I~C=T{L)ZTnd5w_->}m<8up+KIR=j29zHu
cmZHp({mxecOINQ{_tNbD=ia8`O!B20YEuq?YW6u2jeVmy)?6h-Cqto8NuR)CGHlD=2`$BX#d=Ag!uEJMdDHm{V@`4&#+!ZpcCjC
A|Q{&28NJGMx<V|%8Ca<Q=ut;Bz}VK>D-|gsp2z}hI0<DK9RFb<01Xr7iq1%6;!;@b<CgU(=&XA-yGZWriPH-(DfT47WQvvUSBwL
A(nr)%-H_tKW!<ftx1m(H`>hHyxMgYc*0TH-hbxpJ?<K5|H#dCWzh6=^rksl+Xt^J$7p_xApM)UD~3BS5Y|m(UajO$tUA}^<y83Y
!^EeMb&Kmf3NY{YTqLGh{K{CaEMI0^zcHiaC)c*~NHwGt>_AFA1fBRMErU~c#*}$p>|9F0y?x&y(WsCNzL<1$1>#?n`lfy({QIZd
oAcm-5ocjJ48|r0Be65FsT3h-;B52#^C|dcIDPlc=I*qYCc8k;tfqk<Jl4yG5&zDVnq)1Q?zwHf9r~n>m_gvNhP;vJ>oV?Aj_xG%
16zlDkVxJjTsk38nwU6|){RQO?Pa(0(<%Svw1~}UV&iGMnwT4h*X+4)89#gcw5!j$tv`u}W-hZxvT3`tVZn|J_%Z2(?zi^+72B84
-SBYVf0^Y9n?)o0PA1*^F=vXj5*}WS{k5aH=f$r7V6I1|?bh`X6>wSo=lZ#x$h`|+S-{!!HN`tij(JVF4`KASJ;y&TEd;L-IJ_ZZ
`?>Ugd|>IB<FEY%wht!p;n<~1fb)oLfYQwn6Yl=AfO-%G7beave73=ZxR?cVJpExoE0S1Ui7;kGj@#6dtwr$q`|Op!c7?6o*9@Gz
eV~5~9B|A5@{%3v_(7&V2v!}8x;WQUIfT^OYrRkb&<&T#5R%RQ%sP8~KfqMO#jweCp9xDLk%Z`a02GWIg%=<G7{MA{J)+c}xc(<Q
+}pptfBo&o+AW9996Hm!-q&M0eLH<&>E1KBOLCXQ<c98idi3d0kN6sp8l;9xb+ZF!Tg<lD$Yu!!a|d(fe^)HHhQ5a8r20bh^5*3*
C4ZgmpzYw%)BO<{bs2SI^V|jmRv6NMtt%mBrQ2~}W&PXx+$c1j$-h@}KC=YoMV?sV^GOg$y9_61x)*>V%zo1i5PwhIKu$PE+6|-`
@m<Qhe(dj_0Dq=!1P#^!;UJp|9=U}ZrUV@Y7frkA$NY%Bf1<!+!owr*@L(?%36XZp`U|zJSBaq3@;|TeyF9(!3nUQh3%PTK)rg;m
o{;u6UZw&K$8E~_Dd&%7|M&lGE_l0c{3u6RRcSRmHFIhv_~VuRlzvJ#Qr{ww2KTnLjru3^+(fU!UxfqhNm<#`GI)8d>?K@#dhOc$
=Im_S>_6-Jve*6Tv+e66G*6$NJH4vae0pn@d9JznGsw!ill6L+SJtlAUU$5_ZeyD)MoL1<)0b>-y>4>oIY8Xi=9BKh|M2qO;)pY{
`M6(8>4b#)fzq@ZP?nxW;0<F~5>V<j$Ni?FWwo|XxhUMdUe60!cclsbb|XW}le~AIL2)dnn*NvKKG{z`u)S`!{_IzFWhK~-?!!4$
X2B|Br5)We;I7N9NYL`I1VbT?6^#b1Zgg(82#Fj2vhAl~FJs;%fLM>`xd4HqTYQTvM*S_mNVUZ}v!S#`6ACEn0kq8kFuCS-NJ$*^
H){Y#>TZ+p#;9d>$|C%=;we{yiM!II8(-aDK6K6FNLq?+&DmD;+AZ%U@*;~0Tb8u_QuMzUpDIpi<o*|MPpJg%NWhAPvm+Pf%s+HU
I}o_umvb`E=VZ`yT?wp5`=&tYllS+%f1X{<is|FKX8$#jDQ?aPs<pR9%K8PH<EF@y=!@hO&$+b8=j)hnRP?RSZ!H*RrBsC7!kY)Y
C|J0k-)#|O-XwYGz3O)zJIdh)Od5aRVjkijaq1}rJhpG#x(PQQ49%#Uu%yy_9!dq6g`KD;qtp9Q=?LrN;=}7ctyQMYT4ZeUIq}ih
qj2q>fgU{Sf3W=}WO?VbT>zV+T6tMNhZ;!=_JlQuwfyu^e-!Z^JUQjYJOJP8p(GG%Z@(_dFRVK$%&+^5nOOtJ%q%e~Klfr(ZvMrD
l9Gh&4c~rzJD$ScTyJ&fp6?>K_2gl)5u@naNZ77>=Uo>*_J~s)ILp2~K0hToEs|gbhhggM%`4Y$4+_CdBh2}jT+m{E|3g6?G#?$x
MeRHc55aj|zD^%5+<I;Di3m-eK&fKB`!0a{-fYNuG7nrpqwb*%xx`?8X$(utgp7}Kt@Ky!fat~^P!L=Yn0ZId>&H!+(Pi^_7#tK!
tXwiCEGva$ytQB)05Aj8PM@~?bF#8^sZa~c6F$i(>{Z@xVQmF*bYBm?!^pLbS^E=@Zp@1`1;y|_5-Hzw*`5ccdzL+T-QR!ZgsZEa
tm&Cd_N+-(v|)o3i$+H*Fx-E;;J)FlI5X1^8XHaXM1}A33Pta&&CSC_+zDL|&mH=<?9t}zzln&XV1xwP_3V%JeWU+oVLeCWKR0~#
B42D|O19K(*^OubmC0r2e|kSm&Fb3l9(r6^j9<*V4wU!v6@%PKuokIKXWCQ=FSg%yHk?z!efo&TO*Z-OGjZlZ-;~eL1wgfQ6#ghh
pIQbu4NRA!=9QxF(Y!=c>QuM)!#M<%KLo&KeNv%4<kdr*Xu!3FKvf2}1zu2~h;SRgaJ~-O%7S4B^xy%78?K>yI?$dtkKuET$Pk1;
4?;D6%{PJ`aP5S*CXXxDzq(n$NbsmVI4Ik{=eCfs%_wYVtQ)I-%|5RgzPp~KxF}02Th44_9^LzTlKlQaD0mUK*3R1+vC@m|d}O<W
w)GK)^8G?w%(C7SmqYy~Tmk<ne_|LATKr?J`4WK-Dsr>d*cXQX934||P&$sZ6?~R|gJm%Bb5decU4IjMbsjsy0aiOKzLN)c=Ju?I
@9V#3`#^Ri`@0YOxlzmc$42T5n6hd(<}9L57&D==MOVOrGHIB#ykBK4ouO(a=EANe@(GJZ(cvzvDwFOlg)-C9+v7tq4bF2K+?6-M
IKu4cTg30a5rJ980S<iO_j1fBAfTF;8d`0j9^J5e6kaa=L4e#ujUd%)=L&jk&*HfJExp_yXX9>c8RV+Y_N)=y^Oi<%ECq?)$0BSk
k1g79JNkV>^sXJhqDcwayP{zI%#Pos=k~03={R1xf6q(aiZ9*#l-&<kn0I4RC=U@@ai#Ko&w`UC=PN(;Ts~>@{1OT%m+7&W7J=hs
hy|dZIh&BAxR20dv!plo`&x$+Jwqo=r=<k@Pu~i&0j!}ax9e?khdN@(6V`vX+Hb}A1#g-<n;RH7b;fA^^B^k!>4%dx>ZS#K%pLdg
PfSVX&zHi9nB<^Q^#>newQ*on=*P0vCj&h~%Z8op-UupYfHS<A^MCkFf_CG<7i*K;+ZzV+)^caoBqZA{Sbh8b^O?<y4A)Y>=c2Nn
<7jSt*QFC)82S(04x3%hXQo0^`|UBMx1QX|PVA`r+wy2@z|||fkel|VOAqib#jLjn%bxb%pQ6uUf5M!%kz-c;*y~ifXv@bHTPJC!
?>?eG3Z=X&3oR3$r+I>1+^xlo3&sCJ{KdVq{3cU!TIy;(Lb3}?kGoy8<t^MSFq`n1+kF!Ra|%9nNqDW9>CxG6F%#ac)z>27y}Rsg
7Ym<#7cv(VE>DOJJZ>?K*batQU{Kj0G#-9EYT0=zGvYmL<#iYW$vfWX?YaH|sm$<!`(*&}hg_ZfOnDk?p~c9@;4$Ejkt;eqU|K!Y
l>3Y>P>tNDv)&&(08_4*Hjp?gJ@?$*%S%?ShFhfKqn4Vi%9UK=^R?$N#p5I&-0iOY6FXA8A#mpL%|HI`yl@wCpT_*jG!eGHs1U4t
Vj;Y|bDu5Ar@*0guHT0@cfX+k3y1fv*)}!W?%0W`+hv!FLTlo8xBQ2N=|5-9vCi9usDy<(j7z$cCp1}|T;F2feW>#sdh5?MU^sOQ
viTbk9qinn=d!Yl^r_Rm`RC#_rpsfl92FNrXF)H3atidq$(?(brEmskZ}xEd^tJE#${@u;YBFpFg!(S_0xR(8fa|F1Ho@%E>r78{
xVvuJ)R_JisP~bz8`lPfa8?O56TgU$sV_p(Z!X_o&I$SZ5XhU@FbcqBFjNeS<Ex(MZ$1nP9#%VH^~^^<#m|@88BTo93>L1BUS)GH
C2C%DZ}`TMJIQq2l{5E4S+a@S&9k0whK`Y`+fNLJE%AP_U2x=x<GB4si9~U@SQdMk=q-bAxV&#<^9<pPGz@=pNm`|_l3%QGf3)>?
gBN?4Z-gXv4Wumd&wTO5esYV$h7_YOV5ye;^twavuXi12gk8XdRCtYbUExez;_@~1`^CvN;q^*uWtW{reRmg<S{5J$yaRqPjS2Gx
B@Pm18#ZISaQyHc$e2A0LS%*&u&HB{@KXr95vFydg&4nIu_$X%rX{R!%Y>}a?OiC(DgS1?6yV$HoYhNTd@+a$7>{eN8uAM+KhC;3
^>BAjj3k2gyPF(S6p{P;yqoCt;^+!zThYK`Y{hq5#qXj5DYS7din^rcZ7Pc{^WmUhALFdC!*#!&#sRjZM;$5v!vIy?DHt^1sc6Pa
$rQ<yroI^VH$-7R`8%i`Jul=EqX&mbLnI!~G(cD&EU13;$$A`&11RW^h9Ma086@<hj8H~cJXDQAjX`xml>-Xl?|?I?kVzQUc&P3}
lcC8&Z_rEe6uA!cdOXMh<Y=O?3dmp}>Qq>=(ttxCSveXyBQSc7fxMLe|Dq=T|7Sc5Sjc>2J~0^mo~ZLt=WzovAxYWAjU9*zBnrh!
y+9`H;*yl3wpd9N>IE@BW6`nb>;l{eJx|ZG3%4i~S_mzEvi8gk><#SwVB=$<ByhdZqVv5%rZRxX@Uh@}DG8&tGC;`WF)*wF(SWGH
cECo!5HP}r_B!$-`H=_Ke>u>Y)0mUEioYSwj21U@W8=dw>cx#aIs6T@xHz*>dvW6z^-j(K)y$-sNdZ$6@9$LZRKB_32pbk|Sg4wD
K=Y9BkZ@ldxzH>)j-F(mLr~9dY*&&Z7sk=ef=BJfcJ*u}Y5k0i<{QnYx~&p(NF34yXNrjJ!geuthN+|HXV=<m8)zykiD+cvbRLZl
OMcWgSV?HAQJW7u+L9l=FQnt7<4iW#Z%c7capxXsg;}+;YG-`o^<_q6Mm*pt3dmaC;J}<EQWDQgQi4?!@CM1+QQJ#G;vx2TGMCJK
nQh(~jtWQd&FKw|&^W3*v>`J?X5#47$tEPHzF}fsX%DsE`;7;6vQwW4Y1Hob?xDW%Fpd-`1xhnW$w;V5sOl)?0zaLfp3yh4Z5(PG
YGIRezD6VHjnp=Wn{*ouTcMrv1-%;0sBJWC(rtxydZU=3n6dO#Pv>vkZ`>YRpHrv`RK-y#*h-E_j*Q<(>f>xM8}J=lG{THG9Y__D
`pgD68%Ax@0cL!va8cQ-(pROspgVIKaT*b2QV!_*==<{@9GWy>JYYOV*iDvvOtg1j#6$}jF15_7-Q+}j$;VOKrB=vbULAaT{LAq#
5acr$5*ZRXMI8Q~Tu-ha*AHj&0`dYR6ET`HBkS>LmwNix1}po>AdJR(e3{XxZDr3kL<U_yX=!a~odnSy8D<$~sF{19PtqrOb!P06
Vf-*2`it(bzoYc1EjeQ{-dt2dbu7BC^jLpq)E1SDH>Wxdop6}qFa^dZ^R)N1_nn3?%raYtW?L1s#kmfVa#bN1y`zP&&HjS`gXzte
J2ZL;+EAZXTy$u&d~G0_7Y+EcLmpLYkX$vc={%%g)CY1=t8W#}3uQiRSr7JItU;NZzNn?cQe&8h4VOFoF-Ik#Lq^no(Fz@$72t-t
-8SI?M{VoEMVr1hV3-cgWp<<e3y5*9d8!64)F(mPii?hI2BPH~^TJS!g-Gwz>hNKxw*Uh&hXMab)fS-|7z>?;jcfG_`=HfVF07_`
qAcspg<$9SCkbta3YDq-bP%ODE9hdm>Upxl)((q*aC$?i95=KH-|05mf3#^A?u~)aLNO7tQ8Ji{CAYV$S(*W~D6(kSwP~gp+<3$x
vXaxUZ|3^CW=kFX!9u3*QLy@k1qf10n5PJXg9sSOY*iNAVR8D1jRWXpEbo59WB(DbP!S9aF0s)u+|jtR!<I^9NXXEkrb$hW`9(ls
bWmC;#uPlheb}5zN68_vt&Kp{Fvx0MOErJM%QJlph@9AR&A_-4v{dBCndja=1o&ZnU*C`lhQS0*<FyQd0MV;zo!p!!k~lej7K5(I
fzloB*<we<8yOg)F16A`{lJSCC^1;*SxUkni8{jjWo`;a#@$9NqZT8)BG?0DP4#$4eQh}@6H7u5={);pdBlp|v;%qy=96*+ZA_#}
C%RDeL<XqKtz<+XAq@v8su`fAeITxNB<jYGCAw2%binuWB96RNm-VoDN==8V_k-GosCwp4aM3jWW#NblKCa})^~~$Q?RA;p6&OUv
699y`W&<4r{RAsAi-AL9eYin7vZ1^Obhtr^%+8CXF>M>_#9AATg_BH_wFuz|0tCBl`>36KYBThhs$DxJ)5Ounl}u>27?cdRP`rUC
Q;}>H>@JqBETgWWr?kUvh(gxkX;NMw)}0MhQ#~JqC>~zzJ6!9lYbL?_xt||<5-Car*#wOFaUOIN(CJ26Q1an_)P633T`x#82B9yD
t;fOW5i%O=6oA(%JHXDA*CY#>jG1a+GNDh!xa&{TS%az(XT)KlM1gKMc+_raHc@n|RI0wusNdyJD^g)dVDIcV)`ft_l1w_4LrN-i
Va+u{6Jwc;($t$VFw&qL3wAaqP&ie`7^0`%nprQ`Hv<lhGvy+47lRtG1CE12QX8nuhFSfFDY63ALNat(8+BG^e&j&6BU#l&QKRWY
BAaex$kaXywUWy2koPe0_5vVKa46ykNrbm@)?&1nc|CBu+O^s>SJPvqGPm^=zH{%PftrJ6^jO*Ys?0}iHHQXhM*rhcysiWv5N!}`
7_q(xgB61nTPMCoqnuIB@J)ba*A3DDj4X|Gwp^}<06R!y*Nxh?Tq7OV!|*VmA)o=GV%%_laeoa$i8bBHsGmrHt~!*pR6F3q)j0{K
FgwzCy`bTaSn{m<b15Gf{i|YVVj{5hEgWwo`f&&k<POnH)kY))6Zk|T5op!w=vu&#L<Ffo3ou5ZRrOg)j5?xxYeX>sFZ<#FXdNtL
wZ${POsGa1xBSwBhSoHL=uZp~5aEk)J(csf5amYi9{THS>DJQ&BBDbl)@7)Q-tTPb&?zEzBk)#W!v;%u1TwIE&3+YB<pNACOE<?J
iU*}!8Iasbe6K<}K#4-4@?~F&_rMpJ2oPCbru4LsC@;q`B-3FU5jtC)8eJNkexL>JOo^#EodPwakyf3qRcB(9(b8#Moe-@9S~rv8
CTb5s8?65}5YesuptUJMNSqrIf!=^-4r-(<3Upfxco2=i()TaF7jW&7BjbGj0A#cqs8N(=3nc~HgGR<f<)N&#(9g6`M1kK`NXMBE
cQj>b%utdh0og>T0NOEK8B1#{4#c#PD$LyiMIE4}iTU=G%0RtMUev7$^%zTVl9{>3kM05>T&ukeM<McX5dNZtH9!OdmTSTQns|_(
7%Umx1+!+z41Id58Eq){k4VP2H7bVqUR+Y|uhD8xPzq7DEILi6Gm=S&7`YO-pkn&tbe26bI)AW(Ei$+OifD!fG7Cp)q2M?;6C4l7
a<st+s7U`zpbhaDLJSU6a#2s8J7A7*%Y{JXhw?=Z$b7~60b`2VXpl~*Cb1on4mFi*q5`8Jsd`4oKO)l_VNEn9SOd+hAI+xW5!NXz
U|=N!6h$ke!nWLguLaQajB&<;Vqc<*x=UB0Gm^rPnXs*M^l%JlK*BMZLu@S!cxXvfEb^lYhX%Q@-vnsL0OkE+Q)4qO1*7UDc98+R
G{y>ym;o9y7eI!mz*6yC$uN?83=(=|NFswK2r?%V)y5;Zelk%>&jBqkDdtFWOFNV*f%y=bgs}uRpfn^z1t6#o5)-tr55do#0aaI1
6vC>xyPAMv<YsD8%>W>3)v8K!8lN9z!5lV1Kvt&14KeXtnzC{9@NP(?Wvfh3Yyw7xCkdol9kQslc7s|n;j=lNG`-8fg=WwZJdCtc
3>kbG&XL%sFmZrBK8@9n=nz2S--5**kZS<m`z*-PAfKQ@?twKP@09l37=WR{Q&buTUtF<~KM)PTH5cp9BU%Dl)-=lF381i44zbC)
VJjL9ZQKXY2YedONPvL!aJSakS_wK}VfiBzyEd^_>}^l%HK8h?QQD!hhft(5D`@9(IyN*SP(!v8Xw5(mB18aDOw7TYhs0l}OsXSM
d+8K32nNFeIusO=M%Be6>g<sG1)h+qqez+cM)*Fol7o@R!5*{=m`V!*TB;+9>&9jy0$OQp$3>&i7RCgzAM=CIuM~+j$B;f4-RI<j
LMssg7Y%5QbtYeh^v^~_29@IMRfbds;JQm>9G#g2MFp9Vg)9zPEO5kO#e@z4d<HPl@r>CRTZT%9CCCjVEgJd10x&4O+DXZSLMDZX
EG8b05mTDw<A|m*nHsc8A?RotB>3=1|7hT2P35DX#zO)&X0#*`Kmurklwg65K;mDk)8kZwI537^@?ijyPD?}KX<D>l^xvR0U;wLE
8_={NDTpu(6{3^qK-ZGQWWZPmMLG>q<8^oxT81$Llo4O8(yOrq<QFUCX5!I(VlWuvC<yrhqJ$(DkFGuw=}U=Zm_*J*@Wuoy(+|-N
C<Um{A^<v5E5^#q^oSeLu)x5Haac4KtJDD+g+VKE$ovg}#_2FP14^SMs{gO{bP6mQ$paLMph6o^dM%P-ATuDB0`ev(i5lb|i1JgS
Ohm~1b;zZ7Jz9$+Blxe<8_*~$3Xtid^vJC=It&`Q#-K-_mW13HrB{K*phK<mKegr5mP20`f86H2&ArF&G~om*s($svm;X-17Xv-`
G$E?~1Z&hThN*aZuxnWR!uEx0$|^bgH|^h48F6pPn5|>BTJ5U3x2bAV)sc@cIH6YtQqIn$?VegxEhJxg!5K&iy)tT73#S&5ui&rl
Ji7Dfmx#}A=4Q^#6pY{fMvslT5V`L{F#Z{JS7OI@+}0q^LccZ3%Y8Cute&WLIyY#4uyAA5g|p>@+g(;|yPe_czDV;%f2^E+uqE_#
%^?s^8;&bk8Mi+;DRo=)l9=QV4$6T${<gr$eVMbjcF)7G@T=Rf`JpHHpMEYlTU+&dUD~|z`yHjn&y%l~{t5W^Nz4VcE^NoC7|K58
+v#0i=aTaW%+{BlKDWi4Bi+1htIn%nou}u*b+xnB#1+m!Uwywo?O^p(e5Q&!*6s9#?qm>->z({_am>-@8zbgUSi9qP%GPinO-}If
+$F-Vm+Ql~$@*Tx9TyLLYQezogPfwrGYeO~yiwbH_ST=P)W3ccrxUqE?z<NUW-PK?WVtPm@BRE@MQZ2EP}<wbShMD7eD8|X=NCuq
ShKg0&C~83F!nX}?cS?<ac}*-_3@<=_#E;%B(V8mo2T4U{<%t4oea(W)(=@B=LbVzY^bcdxjz|3?GQLWI5xD=aofUe3xB!xAINdd
aU~d@JcNWlQPULL*A?nR`m3Hd#M>niuf>`)M|@4)eh9B1my3fOlMfoTk9(HaC@IZ9diG>cOl5b1Ay;v-a~s@$0j#bhe)!I#E6IKL
@T4MBqiBdc|7`v*?-GOTd7)TVxZ0WtLkW9W9Kl@FZwx!M{oJY>(tSJLeXF}<(7B1au@ap0{`B$sH;Pn6>wLfKuCw|>nNebc$lu-Z
AkH_18}2%jf!J;iLf=D#D3corDHGbxJGK-_i$|bY3Va5SasS+Y=c9j5{LQ@Ef_()MG0Vd-#$5{jtF4??2#<RWOT)3og47<x)_P0!
EXH)kW&hejK3aeZqpT8(O8B{A(m%bv)8c*kU%LAKRGXi-{J~xkVG)4RdE~!Zu=Tgh^3=#(eDDYFqGeZ9cS;!Pam@vi<*MhlaG435
%=TYHKDi$(H%YI<+QC0D(2>*fELLw!8he!Mss%~uZy0#Kk7POqKM+8_uyXgdvIB==c7#kwUJ-iun|5N8=t%xVyjkV?&JBkkugWX#
n`sp(%9`B$gF-nQ{B%Jeo90E3ntv<zgo?-RbSXmeox9vfK~-d*9B{1zYnxX$vVyuRy8UkIp`F~LfH#TOIyP&kM5n-X2Sej)M=0DC
ZG|oqHXbgtNKwT)wf{@f6RS-zCN3iFgwutk(gYl{;-AyUdiA+4))PHFUGXx@H?q=ltFQJo44Z=SKaIzjvdJtcJ`!%Kka;U5y{-g5
&-5k}aA|?ZSKT2uxTEZutR)J%f@DF^^g44-nB`DArGCdB0(_a+2rg1{=E%r;A+Fc-E}26~JcHL0a27Q*SCQ!iytT;U2K&4jA7df+
Koez-ZhzL~>*Gt>`<+97EMn!Ck9CfymyWIXnFpBrv(xiiTi&IM<?|+B90>^D9)PWI5~3GgEKL?o!GeUIp@M>|8+}{qm?N`DghvFZ
-Chf4TuUorm;#~c6Z2hihd{T#Q?kOXrA)ak*}mc68{;B-<*c~b+(ccT;#)!wW{tzIzr`K1-4F6S1GEOO8#4J&pg!1s5GM4!={r62
zAr_!YQbvbZ8scXTQrz~KVa9uQlr_cLZQF&(j92_&ks3MXod?aiRR?M$k$+q>xgE%&%Q=c`d5zWKfL64|H)|)SK7wStl_Is#DU#~
-tvFV6GtYr<cMU(M4ET8c!Hdk>xwFGO)Za&pE=^%*;06XO%pizn)A{zS$<CkcCMIv8Yh_mVH>~~yue~F#4NWUML}6b^m@Q`#Hb+X
6xPB);@$!yfhCZ;WbtS3;$gZ|+2G<`d72+pB`iA!-<6y^l&VZS4&B?rj3r&w=+NdKUP+W6_a=7Ff2ACJ?oE=oh^pNm$*t(5sZj}&
Ve)5<phljgcwJs=iC-b!kv)3Y>jKX3n*)gyQ2+;U&bwy-!Dkq$hYy=?1a`D{gYrc=oE?N-r-5`+n;yOUCEvM<NGl0mEyEk+CWWsO
aPExDk;32mDEFl%k!Eg#HYpQZ#;*JIQ#t5kuJjUL2ot;W0|Kjh=7Ls&9~pLn64%xYBVMQ(!x#7?$ohvs(jth;{dS-eX6Aom!>%eK
6<*E8EUL$s{edf`eSpZMr<QI1@T`jdw*M6X_UK~F77RusT`W=|rM}6fJ`ja<GYo!wAD=xy^bd6@@?0#ioEdF#VZht;fjiZKJ@4B!
d>5e9qIGy84D7FC5JO#e9exQVK}g|Ggn>Z-zr2NNkgKd}p%wzl!Fvs%^O1Gy7-+tVhJAR*GV|w9ld9Uq&KCXCqb8Pin4$Z|U~!z7
0jnSr1#A2AzUHSEBftHB8c%y=_7A0L-9&U#a4P2Q0{4k{`ys1{nu1Em`WqB8xePpQIW%|8ud=y6p~VYkLIv0-0Gy4nX$5Gv`3j3)
BNQ>Ua=3kx;I|$q7Dk|U0@uVxj1l9CfsX;>iy6Hk`RqzZR=+=f2uKEH7*;*6JQtHn_7lpPXuQP_FBaLNSz*m8HDfu|yPMUb0zYeA
oFMI!PqP4F-bVTTVXBCN3ms6c23K&0Ja2#mULy&(qa=8w6rraBT8a}{)j<J^>Hz3t0AZ{9hH9@iGkZs4PH>z_vqmYGc6K>pFu^@W
^58$lD3kg5;@F(8a(V9tZhm>f`uSY)m`6Tw4$q5~9nttdr3D<w`-k0tt3YU;p2KatVQn%7rgXq9L<{hz0&KABn+y78gtvzuf?u%H
rR`oiilu~QMg}B9ATQ|rVfr5<Y`yXGUQSb4yp?}-Ly$--#dzwZc=r}YVo{KHjRORDYir9A_?BKb!||@2Ghb-?;_|Tu3@>Xz)(8xm
+8v^6;Rn>R`uu*>1^EN(4???~0Bb-L#@|*;Xm5a282E@#R4&@1awT#*K&=o$%`jN^Rr?I$EaNC?<=ZuuB&J$oPyKMuSVS1H?R6AW
LtX-lI#O>z3K+(*EbDlw-W>*<bgO{oZmts1xxGi@xx+BB2ZQJY$c6c=!F9d5VHRY&AW9UWt_b6|E_3MuogU^wkqJT`#p#szbTDQ?
d14^6BkE|;hZ0-|`St3FuA71{nKh#7P*o#Xwn3v-45)^}SmNF;^sib{3);_rC~AstWL7bSX1h#VB4C&Yg(o>VOL%rbnB~-P65uId
!@#i8{&Fb1G>0(|3ty)JxL{o@p<jcLP!kkv0mrrxT`9ab2G_8kFtP+m(g&hWNEHQlY_Lwwa(hxCC#ZWbE9HD+iG$j$-7LOOW@@8E
51JWwQt26<(M?_EUmwL8nVXrm@U8Khn|59}=&!3DCEwk^CP3rt&H`7k6e3FWE3lmb%qbVmptS}XA<GJp7-O9X@*!X_Ad|Tk@b*BK
$zM>XG0+eP>LGoDS9i6}o|M6q0}YQhl2BbbTFuKfTA6?j6nnWAkFlkx%_Zd&lDUG9CY!Sc^w0tlB^3cXgnP4WpiqJCCPF;{)QBFW
B8*=@WTOS891yYD3!Xq7P%`>Kqz4lOd@2KBAc%oNWemF+3Zn8SKYqbOoA5Qd4tq(9gUVqjxXNrV3U5N`GY#_{qV@Mn94|Ll$tc-A
nRUjKFgWoAJ4bqDDmYpyM-RC;;Evofo4BR}Jci&8ltZu$K)NLd4`mqG0}wyDLGjYf#1$Ny;I@MZW<P?hweRY&^BuGXl5nj6{w9>G
yd~UI*2oA^A_B)sXGv$Gq&ibnj}qlXlnKQ_bhaf%JLn-0%avGbZ9a=21d=-!5q`*w186{R!)Gu-i0E%bcwP7x0L!z}0Yf>uJJ5vW
Kch=6=>--6(Wgf6%Lh8GEfu(T484~F)zSu(q$aFLNF=K%MuUuAmP}UBYD>11>&yvSyg<xs#n=kE?E{rT67q;bhgA>DwOF<mO#KOn
&PVVrEC*3^44NCLY><3MhQvqkr+!8cFo#BW2kMcl6n(g1CL*o?1jqxi2B8s=Zy1v6?7J~)5@`5Dn$ny{B5U<39aD|Q8RN~=^*EeD
2RJoWN~CJ>dJRe|)9cX~vX;t{=+S&CNc)M%<beTVMA2&WLIddJh-@SS-~d_}NY-gk2p)hNv;&c);u?U0DAO(k8+^cEsluSKVw{dl
)o2h&r{m*{v>3hhShCcZS`pY<!L@02YJZqxV$~4F>pOx;XpZk7e1Gxw@fi2nA7$Ql{|vT~9lI03+39HK<)ly6Nil;<xsQB`zIZf}
cw1gAaV`?oa7rAbQWM)sFPSI;z6~qq&M19pQfg!TUxvltTtQoqvOY_ma3$};_c?nWu>S_c?TX0rcdW{Zc*l~@tec|`XD>CwX?+~V
jkU0C;?`7ad)j>M4f6QvwFlesI(nL?Qw(#amnRFng`rEKhjXPU@5_JJ1D{wvcw89ysna_$ZF)~!jiIQo-bQsg+r4wVd^n*az@&Zn
a_P(4M?<O&iyg`u!^hv;(`#4u^vo0U_n#M{ts)1CKJ;h*m~ZND^$&}@C&Ac)Tl4LhBnNwV&C6TDc9r=={%wziw*Sn~?W^OP%>9~m
;ELy1k=rK7DB{);h=I44Wk!sD|9%C9XZ!ZQe`s^lPR)Ai;{0n{>`Tln@~$xj^LK8_=kKkU`eK{^JHs1-vX$yP)As2tVDu9sE>ULM
*rs&M4TFt*zpJS|?X0~oWos^&{_ggUg<p4Tt&i~fJWb=t<)>zv)|5#8Ee`wk`l4y1w+sHa9bElDl%?yQJ&+CWs)(FGFM1UJr<<Ys
RXAP#82%=Cud8?+s%ajQ3QnzbnH~0~;>8SfcmKm~O`C7&J@)s*pct;6V{vCVZA{5z`n8aK<Ly_sUwD|bJ%d|xFu!Jd?lEw9vMcQ4
jl&YoyHDPaPBVMIdE{>perawwc$0g3!G)*54sL$)L|xF^2~twSn$@0w$+x@`R@31!?Q)1;&)!=+*9<C!`fa|ZyX&{=`OaZyhjc%8
3@+Z4*-TrU3KrOBo+qA4{|l8K??WYFB`w~uPIv#*&JVVoPuPCR&l*0Ylev1~lg=-wJO7$18S|_nbRpcDXR4^wx?iY?oseg;{K&6)
Hl)q)FwLOt_|sm#Px2^Ktw8nM$lho*(<Q)|Xg5;6x171+i`Ine)G#8GqGCk9>0Yxym*oRWPL@LmO(r+wMZ5ao4dIUVO|1;Z?uvTj
FEKCXG?fDQYi+)2CBcLVy_NHFVkTlr8a{MkPs*%tgC^WLbPyLCV-YSeJQe|)`g8xaw{gO2zcK;~oYrR=SBC`VloNz<!d1rzmm5z0
BlP*<ySzro^{LSkt6_+pzX+tfuMUO++fEhhfp)U<uVN#+xwOfbrk2`CoG=z%9YpAJ$+28A@XXw(CTI1KVwK}~x~plWe<g);U6^5W
ISQ@>j7MV~xgsMt14`)I%a>Wsu|l2DG@!yI1MPW3cpDsU>2q&<-k06`BIk4$&+g0FCTV#o8y5t!swUWl%d+~z3&9S8kERj-mp9R|
woN<F`9C>!i>cMGecfPeSBN9!&UAIhgh~lx%sS5CCrz*5D%<Kx&~>YEkx+f)R`8FP&4$+q*l^%n%=DokKP?|#EjH8Z=AJK>#ZR;{
=(p)>DreTT_RdI^ThWHkdX+>(kXM6nd<U#Fm)bEg;sJh>KiOaDfu@jUOn&PJt<-|(@l`@HK#xwv$DzrljHm8BftcEu@Xu*<36K59
{YOnqJc9+5ARqf;3a8Z--orMqZLX1w9YWbd6W*%RwoBN*l&)|RrCW7C|1`sl5@yWoH(K>4<?lvQ8#UZ=rGd7+)72R(Lu-aK3sBFN
QhmJ7oRQGR-tB62H^K+C1JDEsk)`ax3X!c>htKIS62b8>oWY$R)7w>Ib!e6uEQdX7_PuHr1tV-E5!ADs?#IV@mqDJ@+OmvR^B|IB
B!}GDM)8>mk4UeYBF#(dXjc`I?tP?IsIs&LuR@A#kP)+qiVnxOt!KCMy8d|d-ewH8GYhDU*AFc~8>ZS5&d>|bZBOXrH|0#*Gx1@z
X?Lbx_^^Z#&h<fPNNB-cnJ`F%@SV%xOCq!Xcs?5ea5$P9?`2<?64jpGn&3}#6vFDZjm<F0dVq@4;<*yn=V1Pw3wFeCHdQ-ZsFJKI
wbI6R<1GW+N%-uInX7giy$rqd6D~RhW}K%y4Ec~iL)#x&XJl;JQT5XBKuf~1Cc1c7!dXaL@U_3C`7bOQtv_`~vkW|sI<U|M_%xIn
B>DW<$w1Etjz|O(i_{+QpV7d6rIcrcy2b&Efsi##*-tayjY<-#nr)V)YBq1y&@GePWK=qxDZ(sm25XkC{iPWd<&h;2_iqan6g4rT
Se;4GX(9Vw1u+QAn((e!$Zgn!%svU=Y93oMNasQ9;KIN2*b)yJ-DOEtv06iMfV(t#5%8_rEar;|_01SP+_YZ|e!ofhaXOKOoaas&
>ZKEnNM&R%E#JS7;Y@32TTljV7(1?8RT>c!<uQS5%$BS2Qphd(9t#05*Tf?9q8MiLC!ksl)=2%2Lu$OLsXTB=6EwLrLf1PSpxbOL
_1CAqXS={htFp-uB-5<;TB96Pvx*_ebQp#e-o38UVG+h&P9P{1QKhY)%EtvbH1yVvX#WZ~XT!o713YvV%az_nt<b1ieB~Ai6YW&Z
=-)8oodVH(zEHnNinqmcz!aV#{crKi=)q{9Os5$i<@ysU+Bnwy?y#V)YPiWVZiD|w&bGoJv6Y$Kai}U-2oBcaARr3F`i@}B-)!p<
9B!zyR?5l~uoqHIb5@ZdBA@rKkUXV^yxpc)Q;zTHkbTpdehGUFKy*+coYw{fjPZsK!vJd#3t^uwbL90uz&@}c-8jY<?uJS45()+R
^>irFbdLqc$E09WFN>^hWh*>7FM)ak&E4AB%9$<@S^4WM$wMQx5_{XGQmTGS9~#{m0)_};;cv%$rdSJT+aFaBnpmD8YOd>7{;!Vf
0F0wL+OvB_S9I#V_ikBox7;h3VoYpGi0O$5A%srg4+%+35{ms32=%8K(?WBhy5e4C*^*_+l5O>RDtD5uw|)O!fAdxdWa)H!yKm>s
o0;#M?=8gYR4@lF!rWbR`k#(iDWaiO-g2}2#K55mi0%DMUXba42|1VU?CxG|(L#RZ`8lwA;B-PXpZh^g^Z-1*WHI#Eh~984idQ<K
%uc1<W1mo_Xr?whREf~5a;IvbugKNEC$7M1E|M#fdNq()t9E*_U`PcE`*({)_<lG)t@iCLDGDg`_2W9LM@+MfV2eAdD@)FRDRGwt
SCiH~91DH++60J^4=P8RGquSsHN;Hmfbocg=>D@6X8Dwh7ai&|o$~Ld-Vl?Kk`CrnPf5448r)Ydrrt5MGu891E{V5y!QupiyP^m@
X)yYNUR?8Mq4)_XaE+Kn{I%PwYh9o9Q%wZqXYXtJd#wd_FFInZhw>L|2O#C-MHf^i$|fq4`bW%H4!}0m=TP0_s=NX^w_F>qh}B0;
r1rnjn3T4_bg6f?B1KUb11eXwWhk-*+RU;2nXS`d%GV_?f7JwqeQ@T+hagV`m<=|NIWJ~I5+ry#8tvaKi52nR)VG_XFII!A(B`^4
kdhfY3VBVA`#^8+8J(9~8#R(A!iVp3p!|w9t|Yss8*-f&oUM9Z>nLk$Tc6jPWEpLq6InG3Z67Ymn{vh0(_mfFkXs-c6ok2_Y%rV&
+2%$O@x;N-A}Gup9)J(wZSnG_PLy)%bTE(>S<t((9j?t@_P*sp&nT}Dqjvmph|Mf@SYyV=BHaKdpJ;}nxRbHji)L_oRZQIJOKGJp
&9OFFT!|3flhad}aeOMII+cT9a@(VSig;C?^)E<<elEQiWD2kx(t;WYq^5(FD7+hzV#M#qjG9&36W~C~wJG{N#W1z59wKkHG}tVV
^F!)ukalEN?9QxAuA*B!yvGWo(|EmnI3>@l>vdc6FFJ%=^`P=tO>&}9H<4|r%Y?Bd!|=>^2h+2++hAN*FJhdj6{cdaSiybXDSDq3
WK$vfS6sbMa|lpWu=Kcc6p~0`_GoP(G}?C=i<V`STsjQe?1B+ETBJHFi_^%XM08}<e+|=$<8_UeD49#Cwx@auG=l?CQC#<xTr;GA
HSUlKEW>#Oayn#3HA$eoV1avJ-&t)WsMFw5nq18J7hp;&M0TmX_b!4z=xO;e%cBD_>=xXG&2UAr+&bje%Sv@HA4)8s5;C&}&e^O9
Vy;*@RtRHU?O>FKv)N3p6sIS0A|bZVFlde$Aa?CUnkg<H5|zW*U^eRGhz)d!qSruu=9L(5=^?F8gvgKvnPPJ9^u+mkabi@8PIM>s
gG^_!dG}f5*@pDsu&S*hL^AeRV8MWiD^X~aXGJ_{9ghN&StsLVTB0*4%&}#rZZ0J|+tjWvw`aJlwjM4M2Bx-IpqoUACjn)L#@lg=
X-)-~333Osz%1UsMgeIK&hG2Q0(9ggoRkkjzS)tc<9eZWz?`Njsu^(zkP=sD1<2_iA-bpzWx9yYoE6|vDu;($C!DeF2uFlUZg<Lb
QR=aQOuJZ`SOhBvql7m@tXpZ-sDKQJC=SNVNjwk^w0#PQ74yGZ2QU!f-EHLUDE7K7_C(PX7Cw@fyTHmNDTQ(16*{nF@Zte#lGZ&A
Jt^Y-=c%K?>@k^Kf`=2{uZ-lM`BO#xGhOxn`|#qus~X=b-<A#6T)X1Y#69nQH2gs4LCwOkySChP)zD2Pv!<?^_VkLoue$!a9iQDY
wl8^ko$^S*>zQA^@Zg5|&O5(ZSXuGWCtu3C=5F8f`KISSymIzGAAChp@B3T*R^jxm`X`r1Y5wQr{l9K_V(X6=cYmF7^EGh);Ej(x
evmxy+v=^Wwtcbry4!A9(7+|u?b4Mj*!=OTx!W5SeJR(U`C#i)m1T=sZ`db;dmj4pO~x&cJgL9Eqw#9_JNF-aed-$cYT(4xAMM(^
^Q-I5Y`t&Fsy%ISOV@sT_Q|_@%Kxs-jNGu~)pyj>r#`f2^|tI!#$WtX!c7~O53F$gdBdN+YE17eeDBw$o-MuqdAz&$gRkG){%Yw`
?%hA$;COi5O%?yH*}uqh^RLpLjgNmK_3)>6{`;=#it(H~yEp!O$9G5Hn|S(>UAO;l0;CAw;13wDJhbPJAAa;y&6X$D&sq1z;WN{&
KX&ch8)r5*C%yi!zPy*WZ(UindYSsc4=(0p{G@y3lZupsb=j?+UmgF~)~K7dk3K)eF|}yNhUH|fZhh8n^WgMe)v2Tk*kM@qfqLQe
*K;E09$t9tyPM{%sQ7ne?E4LedTv&H`<G40u95p;_W~%s;l!7>EOk%()wWc%>?fPWa{R8&JMP%o^mfgL!Ty!WeJ#U#_diz`_u2UD
!RiK^VeQN(w<TwP&8^LR@#Uq@&sp-}GBC?_uHU}z!RE`W7telSykhH|^1+#ZtOti>_O0e+zZ|G8nku`YaKmu#fw@O!-uSmuC0o83
e*Lb`<Oj#6!tXc3*$<CBb(JeU=H{eVjz7T1DW4k}UHjZE%bQI0_Lpbxc&>YcrG5T<;|~3XnMcxpdU5nm|EE!%g=`@qGBb0|YURlP
UNOva^4FaCLuu#njyncU#U(8$Qp6eS_QCy$(QPe#OW#>?&(e-H!nbobUmA6N(o~jSy-xeyXHn$9+ZR^DqZ?t?Z#K-~F2V0_?L2<n
=F5M0_2?({v(qd09$a(b+4r|w(#pG5%e%*-vc7n9O|yAR{KDD4&od3clB4ib^RD0YWw~3&N6Pjq9Wx$^-CLja&Gg!D$=7#%lc?4>
plFG(`qW(;pSq`N;&$0jN2he3U7<hjn$_RfaByo&g5tIwXBt$9k;k}sJv<5b#9sNK>tYK@dE_6@ty^?ox%)+@VUzwsyXU!7Yk!k#
qUzk7w%Iq&i=Uolsp*9w*U7@&#>ln0+}HFwb9T4r@3`~!#F1GuxPw2$rr6HKHf$Y%9eL|G&y5E^cDFmb_)*2hGQ$5lqyMuVJ6Cm;
*N(@2vafIr-2M{`TuIy~CWPhD`Tw~M9)B_6@s~>vc$%M5o?q~rU2mQ~@x1HgwnlgN^5n9A+_q}0esAUQfB$kDES$SCr?$GNs&DQW
FI_aA{KhhE^tC6ySn){f+(%WfolVSKS~&wgvnKz<U$_6{Nay}rA9@=Gr)yWmmk-@M{*dS6lOLq+f<J5Tg}<i4(tmw?Gql0fro@^t
c;slq$QQ=Z@8Vjs<z<RL)=w$#h&iB-_~YB%Ra}+2`t|a$n$?YWaq#Q-@mqE^?%dI>K74hC+Vu93u1Dei`&4r@b6U(R>yLe)z9}CR
i}G%oQ>uFRqwP(fy%5hmIBfy^yX)*wnPcN0b3Z+u3-8_f3Ow~by!MpxoEU=F-o0Pd01rM|pZTW3^VXw_uOA(~9Jy|Z)7tQZ@!We`
1xsE*`I@d@dOmr-C-+NO{9w;a^CE8l_l{XdUAt4)$P??pom{ck(*1GHqmQYT6Yq6HMPFL<(VXHvQ>vWT7jDjIJkbhJdyULG?uuFy
b=5~O@ZoOwX${<HzECP=%^H$1vjI%HO+PqN8sg%5zk5z?->>yl<lR-ZcI<Bl?^rj}u*;fWlBQqv{DLC5w_)hVLuaO6jFCTEapBbL
*O$odhiqe3&x&cQBW!ZR{mmJx;32NkBb)L{SHWOT^ux+ITlsH`LHj#?c+Z(9Pp`eO46feO3FE(j8*X;JEEYj2zji*(K}s#W^xKH&
=f9a(cX_a7`Ue*k5mzrO$XNUFn~U1CgJ%69UHP$#OYVd}ZF1eweCgnth|^^S`|eE6%1oaN)3!cZvpxP4e>`h`(GYBegx_yFT)N`1
`23Q&d6mmv>v@IW0wYQ7%BNR9(_+}=fbwl4P`(4s-2cy6VtFzLy7wIhYdl=rS-9Z%#9mitV$-5Xx9+jUZ(n<xV)OEidk<_q{8a1j
@>X89t%CpVGqx5MY$g@0DS5?(P5Jr#?Xb=?Z0gFM*>F_hs!bSQ23sdC3>2m(bfnGdYEliiwjQWgLz<$vNL5!p^`{?CLO!PiTPFNq
*|-9_VL80#ei>RK;EfeI8|GjCLb9X(!m;dMtyyARlM8NP_xFiLW&L93b>@UT`4b{eY&jm)VmoPaFB~r%E94_Sc^dQ+vxa1ODfX^C
`%2OWYT*3CA8s~X`Lt(6biE_#<9l+y9gh*~FIDgQ!Ux9Qa&3gflqN9U3R%-^01Z$C-<i)t)I6x4T`ruc-*CS6JKe4CX|<VLq#PD6
sBLYIbV8jmWqtI2w><(~=gX9w`Pixy$LRrEU0mmlch^Gp=Nrz=RvKJIuDCQldJrmSDev!64)k5yn-uMo-KaHm&44N7e|l`CWiX@F
1n-+J!n@Pp`ac^1j)?{7oI5VV{xWcYeS77jUw976OOxKe*<P;~IJmuT{ud)T@qOmz{SA+5>&$SE<?e=5j?1yAZp;0&WG<<Hb_297
d}X=w`S(kvef8@<%=qsn&|X{K`|SNS@}YebwGV&%-0S_1$sm80z30f$^>hDlBogiu4SRPT{Ny?eutJ0+&#TXZGZGHMfg_N7!Nn!t
v+voN%L-Sxi(n+LG<yFV<b39$l$|FpFMbAIsEQR{owakX*=k6L;8nvy%oH#uHKhsiweI|ccth0IcVW=ExW{DvJt#ZtGWwst;ZlQk
HSkTno>{ibOJ@%6g}u)2yxjWGSc3PNQ>maI?SsrT(1;Z>RL4ekCJgIy1`Ga@<tl=Tft8=dSJ&qE@js+Rtz2k?AI&Mf<FRRVh54ot
k21F0(vSvSr+UXUo%N~CMc;O3T|EtA_^3L$dKb(o-Ox6eaPmZr`A0D4f2IBC^L2UiK>^GDehc&*gPS5m`)7-pz*<%SmyBXHo;@I5
UzRss(6uLusN2Uo!CW~%#v)|2X+1)};;Shyg0SmIbZm(x-Wop^pO>WmF|ySOQ@>O#wWm)^v?OoutQ?sShsvuiq&YeurNdNoC~n=J
(Z~gmd#T7-)^?;SQoPL6y9c1}63D;4AR0lOe^dPkI7Y;Q9MM2shHTkri_<ohJ2@gwcf`=WwhGnRu_CP<NaP(6-kn$d5ps7k&vzHA
BeQJo=9w@Hc2B6%l12_Wow9`36qq<(@O`rEGAuPM9Jaal8NTS^AzJ8HCz7=?4$5HYbPIT{K<klQfW@#31|bm+42Zu>e;>xXxJ>JK
dVE^cA9|{<z^TtxUpX8P-EFDkkY>EQ0M5G`&AINOhJ;vNsTeUk44n>GutY0B{J8q^SfA5s$^b`p`x2Ml0nGy~rskGut1o`<hP>>K
kp(+5M_Zs7;>PZSbRJGLp7BBu83>RAvKCN5ODcRdyB%U<3-VHn%vRgG0Q*u*#=<D`w2aFTbNZJ5gN4eRM3;K}$}rb_ZsBN7TK60y
ywy9)R&wg*2<^%@&)j#e1iGs=wK7)?98*Qj$WZO?{an1mqjS4PGn={iy-)z7mv@0I6`s82qzHfD4D`V$jOU3HbH~%r-I2R+xalwT
DX!GhO}_+?_oj6l|6DxV;Dqbe*fXHmb*Q1+aDA*pHq@FJJvy$KegGWuJ13Og^WFAyLxomXK4@fDrbQd3z~RATk?ZnSE%rv4(e&+O
WzQ^q=R^1us+&r{Jq=W|_j)^iuZp1D10IDq2>Wt4Z&wm?k)>*&voT+FH9+56n>!ol40OgNL$dRWRd8*DJhHQPB%UK_L*|K*WKP!&
n!Gr@)idHuGFNfu?H));te?d@3!x#iwWrKpk_6uKkMbqMQF4PDY9UoDew@)zKGyDSNgWjzULt6f-p9X90hcc7w60yAtxvD}cu60?
=s9?@CoA@}+6IF9e4Pkab4K*m_!PU%6(R8B29-<&5pkNd31eKMvnQX|PpyYcS@f`w*$1aGEGpUdjJe*;bIJtXkk!^9!fFEjx*Uk9
ghL`MhkkKv<02?7xd0boRR?f<b@bRN+iwPA+#RJo05$_ax>DsaO$TMOcu&#IhFrPK)+LwOW8#c*qiRTir1U|X%pJ}37MXfgayb|d
Uu}-Es>A}{?Q(0qs_9Ztx@KH1Zr^>4QuH@&$vGI(!DXXY4-7UiiZRF;A!4)r9&kBHp?S$^h)z20u@8#iH47lwGdfFVg(!7pC8!Nn
!QGP8!Np~n<R<x7r8`~AJ<C0weSBlqr!!=28@|nn7;I6@et~bCA<O#I`?^IDF*y5$;zw&<t9h;9>e~79lIA5XTz95GlcmX;{Ws@C
Vq;?CH;HSyS5G*N2Y*#C<Put<4GC+yoyOG@-q$VBF2Rssy5IPT@e`+E-nX}?Zc&xQXEwRlyVvuIzgo`}pD8|)YqC_At#eMzDJ+gO
9B5u#XtJzxR+o8SA83v=EH3=vNvq5%tAXwlm#vqr$1bYoH5wWX@4RW#SJqe7XM8s${;(c;|9LX{aJOeXH9CGuJoFycdtZ;Ic6*}Z
i<kdy&hO@Ey3db)n*M3}x~%Iro_pZj11C%e>aSgJ?SiyT=Uy5#bf3HJFV`-4Xjyvx8>Q!7>OMDU@V-vZe`whor6;!B_W5m}e*<Zr
H)`Ifd9!NcFJIdD(#9?I^*Kw{FIn%|^uR{Li|58Z-?U);vV#19nv@4No*Of~=zX0(u&kga#Z>>7O@G-0m76w|rj({sZMu-6O||Al
PHV6!`c&TuwKa353_FWei+7x=GoLqo=1RVEep%tvm~~qoI&kXW37^(JxLa`~W0oEIzK*-8BN7fge#)p_uUlRAYRBAc?X>s4O1<2c
(`#S-&}MsK-J#6*+U%7(Z%D}8_}Gzp!<9W<mJ8YB<5tyWI5BuUwN$MfnA`kVa@M?*2QwT0v*qZHm-~jyw-qEfdomPS-79+<4|S_G
BQ@L0ugE`CEj&EdP>__SS`+h+i0d3cwtO=2-#8dbsJ&~&%u7ECuFeO~owDvYm8+=AD6vn!xNBN`k0nE^N`WcY4`m-{8pt`_W;=Ux
d3E_MPb_*EPMz6y`n>D(!P&!~)|6gdSlwfKY0H(5uGA0f;}so4g82zKKgi|l#&Ye3!EyD$(OXr8`S}rX?rFQfUp6}Lum^sjd~@`Z
2zcg&oASWjUlkpv-_v(x=sk@l^Q!E@@&#kjGcJ$zTGY`>F)fzl#v65W&sxWN@)EDI?7!i?)zH@d?)fX-J&z^zZCA#+5{@i2T8#41
h^t$cgC@79zvkHwuW-hS{`d7YS=|#6bC<mJ!Qm-Q`i}p!<rI6OWmDbI^G<hGixxI-e$WbHP_u99Nto%V8hxj9q`u5Hr~bMQo4QRo
uIaA;!%ThY`1S3kWRs`Q(rMQHoqt;njosrVx^&gAGA7cvYK5#Qp>5c3u+wQZDl(J4)J#NlbylBU^3%bLL)^TQk)+4D8p9d0=IoZ;
6-B@mMy#}f_3Pcb3<dP0x#mIUZy{;;*qLjpw|zY*`|acI3DwHk&TU)B!BK^$8b+@A(p}hb@EXnhB}AuBNUG`Rnhit7!3zB$Pfww`
CN0HMGPlV(Y7n+JjYP#BSA8({Vau!0f1OVjWUnnfTApvWl-pI)RQsFu)XwRt2g{M-K?fvu8<xHEUnu-G>JYrL6tXMpryY93y1UAF
uc|8pTK~nboD#8ZVZjVHC}uu76x}+btx!>0*)A`2bGQCo1v;l)*>t9%POaH@l8d&s=9??3W^k@JkNpMfy@tq~M|OO1<n*d<K5L9U
St?gXn`E{bJF}_^ZCo{2<?UdHv2SPTmnFgZ%9vbe|2=S)6S3zXUfIkQ6;J8?82Zc?`14h<tG;ec0sEqzZO7I|?76J8L@#W*lC2v2
?4J-5HMPf`J0(NoNwQR!=amn2#?&2kIt0gPj_SH!^p7oYUOG^_YbbswGp+q>+?Ek#%e6_D#Te5Q1=%f5FoENX!<U<{5`!}L3<xGz
V%QdAi?#hDDr!x-Ud#uUxW3*TU6kEq2FHfGJ6CkHlF!#DV#kzK)@0j23=oI2qcg3iJ6Evh_l>!sMn5<>;!1S79HyA-=M9qvcXnj*
nZ&yM;r|)b$QG0&U9`pQI54z*pai<aL?c%G@2qg;b%H*bn}EDuLTB=^Yxwj1XDxFtzS=M5ngkOWkLc4}-#;DdR#i=$;m_J^b5CTn
x3yj+bgnW2am9|rcDl!t6+?~^S4nZi`Ff=-zI(XKm6gJ&ViIHG?I%aSOg*M`#20%~RB>))-;b#$b#;njG1VrDHO_EWo%)yzhK7#B
L)HkS)pztM?24=dB_pb;7=T&b3f<+@CYh}SJegb-6x$T3dq*#;BO=n=#WAzsV%Gshgw{5cW}7Zc_mo{XU}<$7*b{GY*pJ4#AB{b;
g>(+*Caa5*H7TFpsdy*n(%h#$clPf$r?*1BZ}*)m<=mKX7D|TU7Km5`ar_u`Y@FF<vR{=j_94Jqg)=WWOyA^QGXPHI?KzNIdq^|m
>am<l6@&MFof84QhQ5yNqlG7<?Y)|A`$S!pRW<K|I^Sa?G5j6(yr-?)^UuNM@e>X`zwY~y*!=9@O&Gt|8rthGuZ486^x!}oZ(eaJ
9G(S{aAYC$wM;yHY@#xApnT?=dD&vFjjB8{uHAnsJsa*;7>41?<Ae4oN$%lqJCkbR|6Ydyw>76fZAG<CxKSX2@RMFK#zlbY(;sw4
o$Z!RYte{9H;}C2Y*DAi+8rI9q7iqZDze|>m<lo8{X_8d{bRGu(;)6^m<O{th}Gy~zmDDZ>?Q}F>&^iniY1A%k%&g619CiBJb-M$
xHg4v;!_7NfmrLyR&0tiN7{`9j>HLWn^~!ljYOu}L8llo9x>f0&rnyYRVAmKYQ>BZxw0$|2JDGd@hMwmW~hdp-tL2XeB#D0!97zf
yLQ_lU&tOEpI9^6JE2dTt^zph7>=@xx`~#+$FA;H(ICfku^kc5H`w~yK&yagM@5v&R1)Fj%H$kp66`!blo&q&yltPl-4VY{n{U>3
XAIqJib^nlV$Pr5GCrV6;FCsm7IFT)n{5;$A8k~Qf#RGvp3Z*I%TtZ@r6eQCVJ>g~1pqg3W4gT7`b9YhcF(?Q0PV;etvGlGUj&eM
1fo?#`~_vK;1CAXM%`F#ob!BzGB+C9O(~HXI(^EF!3kTU+jGusO>tXg@}hZ0jd{qVyC9;AMi>z9U!PD81q8aX#r4>$fCtMWjgf<L
&X}a_@@N5geZqu2W-MtqPK0Lq41hLul0z{LgT_xA;rKAfiVTn*k()-GH^eGPbdlcCWA5maiFIqM`BHRS`j4?nV{-IpLY||3AT{IC
{?2JKPcmsOm3Ko8OnAXo^eNcC7P9w3E@b5aMCJ2M-zpS3vuf~O4&WOSm(o@|&{t-LRL?9Cpo}hU74lq=l$N;^X6J!gc@%~Q^%n()
CD|ZWy*k~{i27nC$fFXCX?^<ip-alV=%uDkZKS#`%HWJ7hMf8Bc^0##O}w_Z=W*Nj2Dp^r#oI$*6&Jivo?!Lp72t~L^hy++35|L=
AD3;lLW)h0iw@a7mZgw^RWKw1u|dS}0?sb8M-XkQM?JyG%@L-y3Y`GfabdL65F>Xc-Nc=3ZeO4rgjr|!8bial(~_Z)=X%^C)N1o~
T)bL?L5RO7uE+Qeu{1s~)|@+Ltr8k$z*GRum_0jHRkYosfmRj&4M1^hg!^nMs1(g(P`Vt9k<kuMf4^HsWbz2X#c|;2mnVq$LKuRP
@oW$hfJDgk0?(($bwaXC)-Sgt5DO>pKA<OBSo{_|-hN0b42cuY*<>b<ngf?6Nt_W-xztt|;ax-}`p2k8Tz{4XPlWg}&MAIg18#BA
14jricvNnM$Li8*+;Wp>NBOV=G#;0H0%DX&b{Qxg!%8PnMY^<VA=Wx3^FF@9<`n^Ej)7Rr6DK%fSOX9<ps~3XSsp>--5mu(QA!(e
SxvDX5Y6in9nvM}6aX%lEfN$4h>^KuZXuR92=m2rzMWUZ`wjlTh(Eyl?fv2VtM3O1yc9q@LbQe8JqSYIzT=7ieeVk{@L}H@5IjTZ
_we5Xe<qy&3c+Lj?~}j*9Ptk%d_eHSfj@_S3I2e<{REB;oh>xx&@G0}2_*bp@FfB2gQ4?>zX)ZS!1#$bzzf9tkNBks+LsHCM-cz>
5MCDeI4Af%K#!UCnJ+Nt(Er45TY>lf$_XL6_{PckuIvApe=PoULGVv}@PxkieID&QPiXvHXnuUNLD|@Uxu6*#Y>Tj2NO&rIUxNRp
#2<3jzXWgp)ayT?x$w^}2|9v*w;%6aaK3R65}HO57>4(zd~PpzKkYkE2;3Khy(l>UzT-Hb?SiHZ`YwGtv<DFgeFuFeJkJ2(UjS&I
@XjvhyK|4v2Rwox=l%E32j|~+BqzQlI)V2!=QjlBkqN;wazsYNGx!H0p3rL_A?&F>ClY*<?|q*S%$@gxg6~b<cgOy-`^F}4{!t5|
d*-|!=X_@k%!_|<b0mCQzK;igLk5`S&VA<M2)%{~wr%KNpW|{e@#LI$-n{F9guTbNeuC>>pyN|`g@%`e5cWIoKRh95p@#jK5b6gZ
)J^-(%Z1#GaKX5N!bH#vgoI8KJ^}H2ao8w~1;UGxG7ynoAQ%q?j`uDS&O4)CbA-a25LiUM#o&tvy#EqjWBNS>!cmS2U?i~8!hZ@n
NWe@Sp*@?>F_<GEuP1cW_uGM^ogy5UsmKtt389xxC|(BdJM<F`KfFRiZ;LAneE)mDWIq4kg7GzQH!@Ce2L|u={m{olQH*$(2n6D<
H$H~P=e3DIMZ?f^2~?^GB|MIBtfe93%zj_;9>MwJ7oq%-y6>>PDWAk^38gxeSLtvk_?Le0n*{6w90wuq2frV2erxhRhxf01oK8bW
a{_gZV1l5=5?l)${W`ql{Zqq*&kzU{gt{~8)DSp1S~0X|aiPRZxm_Tvg%9L{?nBthfmx=6&}-4Zyn^{ljNiO>i3RhQ?+`IGbDVE7
y(1BPsYMp>r{H=0^WY8cLeNhHe-`%r&j&{6yR;{`I{oQQ@cz&7!CV+j!E_Au*_0!JITg^N1-i-#WCD(gzLYTmh4nyn;vKvo1d_Nv
fBF13WJ2!+J%Y~w-Ya`Uc_34B{wWcBwh4rGuX~Aqm-+lDRG$dG{O>CwxzH5xfiZFcGYVci2_z84g>dBJxbR{nK}&{msox?T1cpZ^
`q2GTbsJq6hU+<k{!Y~t{y4yMa<L2+=g8wPb$nCp53hkB1;k(I1+$xYfH$xEQhA_u@g5-KAQ&G=&=E!J_;1+zf+vAmC%7hj`7#i<
eGy4Ku|W8cclvBB`0|Fon(+BAU8RNYjHld%prsUCq+Gbp@n>7wJ|Qm(1Otvv^1<>F=m;KK9zL(~VJhE3BUHs2aA?1KdHpBg?_4l2
_%VuaFy62qxEn4UbA0yYeRCghjKFv}Arv!&;O&IGhY%FO=^CGe4?=Yy7j{AfG{Rv$SmA~e0)-R8aL4EKDBk1Z0Rbo~O``WhX@n{!
XoN-q3jg}_*H`Sl2G<WyNNA+gBm&N*0jx);3W;Du7z|Q?LTzxF(<_h=x@-Xy`9m|r-Z6zhDIaDm5Sk=^>FoXT2JAqD2^CPj8wuDa
P-h7|2SFbPI>&P??hB{PfCC0A0NSxASMdQCI$6>+DWQR8Fee6mo=RV#q)XvMb}0wkG`utsvI`rOGBMC)B#n&%2u%p0H7~xSb9``i
#gyh7s~5z`{1eU7wFNainLpfd^df@5A`hnekShwo@JTod-g!$r9tgFtyvalWdLqJp;0+1_stE!|A-qpl=o}FOtB(s^f%8}6VZ(A%
qG0S#uk%2P6@0Ns^hHig^xj17O_2Vq;mxOk;w|`De-#nnR>B@3czxItgm!*^4kKj0v-=WgD1HPBG*00C#t}j^0n46ngbz)tK>413
r64fmOSQn^<u7n-KBX`<p>6D+OrW7V6>kt~A|cr2b*oTxr|=^xzX|UjwQoEm?B0Py8Yo~$80zpoTXWziWc=6k8$zJrFO6&|yhxQ8
gu(#9JQ0qH5X>l4kRpUO773>fI-F89GK$Mo;vy)A5jKqklSt5#oCNQoN`a%67409vqB2~S1dB`>)CghF5rRxWb3K6-NwF~@U==(S
hZ#E>ff9_32%R-hNrzT5qWqZ4hU_Z{flAi9Hf6qg${RR5;TY||1z+^?(P<p<FG4?A48Cmwya4_ac`*YC)yKYo<NKZW|4t~L(@#b4
T)5~87ZOB@|F|H@7kWp)$T^&D2nZOQvzZZbBH>@9Kr=jFJV97EP*em0hA;i`Twsh;UM4;YIdp$vUYNpkUgsfHVMmbnqOu{38wHHS
!zh(u{Ro94!v(7(Vq;zx=ZHXz=BYvmM=#$&yw3rIF!uKWZU6cS06u?Z>-#h>(1!3O#c<8-r@LrE9x$)YQd_iD=^_d6REJ3!A}Jl%
G)7aO1l7lA6$a9mzmVsH>zfLhB*0$<DMkolln|3h^L!M5#fXd}z%cv-=URWlL$oE8gM$2K7)uh&1XI!BXLtjep9x25rh21_t^mIA
JA~IY_&@;W!kmZK=Q%%D%kg1z`Qr<rBM?u~aP+7Np(8}_`W#@+GmIib2q`pBjy{ZipHO`T0Bns(I0iz8*Z}{{`~T#<PhW)O1R;P*
I3Mpo#SfaNq@tG)Ug=yoc7|a`08;}dxPhrhxUh?bT$7sYV1oo0TtQQHB*<=21Sg@p4^$_O(2l~;zmotU4&*|ROo0%SAOve{UmB4G
i!xsk7Cf<+v<j4OLZD0~RFUMf7|&5P2f;*fh&mCdtQ#_-5G1?8IS4Vnh@=m-l)^k|Ft&06L&l>lj9U$KQ!;ofT-aiS;8p_x6f-Dr
jlx-=kA~(R^VA$5K8Wg(p;9$$gJAoUgozO<wlKXW+8`3%iGZ~25)K9gH6RfDrhkxdb|N$>5$;LQWi^!@F<*#HIZ5@vLPo$nRT2ir
Z0D7s4sc<M`EQVvx#7?hwhA3;!yqHn=cLmGZC4tA(yu9e9<~C<PQcH+rW*#Rq(Ui$1`BlfKrAh57&=&C_e8G)bv*pcfrKh>!pMMn
O%H{zY<f7;qV!C^riu~DdFg&PLCgsAI*^VSvY()a0GT9DqjW`guIbNn(sxkf4+up&VFHNqh_IP4GlN>i92Kev4kwaE1Ra5pL(yUY
no=c`l`no|iq<+anH1%UNizsYIp~%@q5q+yNbs~ATAH*|(R3l;f-HPJAshv$Pzp5jjua8NXs3MxnGdaN<cS36st<MVSWwPbMiOBu
c#rzslU*MuxP$~KgwDi-Mkbi$1l;?eTV+7kIdqc{tyIA50HLrOs*b6+NeJS@QT-2yfdO3lAW99(bubPg^!!l=(A7M{9}>0*r}=T5
q!}`ah7mYl0^n>i+5HogW631i5VpNE+5JoVO$6zps9G9N7kw_=yrGLFoZ#uuMF^vD!aa7}DJ6`a3Ii}g0M(F4YDE}IkK%@KwadT*
Jg)>RI2g)@Fla~8&!Wl_B4L<`WD(HK2xjm^qCg`w^-rsFP@qAMgP9kCKrYk!kh~&HZXigJMo_}0eH;+^!u9}ZUnT@cS4=n2@q-{H
npq%|=z~z(h>lfA977l}9+6-swvW$xD3y;1uBlkv8qi@Ap?5~^2Y~f1Otxo4BDlO^`gvp$$75(Fdf^a^840U6q;L|N5H?jy6*s8U
h_W40J4vDgOSv+XH4PJ4J`q_BbsDhm(IcN^{ZYY_sVe|a7olqpy6&RGCZIZqV1|KU-W;SH8GUh<>p<}eb%BV)B@jD4nd${qTfio8
jBY7C4jm5ZYMJq0hI>WYS|aVEVmS75%sW>7O%ida;3X|{XnO;SGh9ID6YS@3K$l^J>LuZ27!X7fpYG5nJqhxU9O`{?fm%H%X+ptX
z^oQSr(p#%Ap+z50#cCSl>_wYc<JW_1a#>tGH5SB0zgrX=6_!R)D7_+zyn3uPCA~To)pD6pn)}O27-cqNXW#~H3$WOkSLO-)&kQk
NazImgJ`~ykV`U3g1cQnsJ=eI4KX@M5V~iDQ3_p?(@iOfDuhTVm@t7wjTo<Cg7H6fqu9&C-3%&*bBHkl+%KTUjixq0!=kDK(K$GZ
vOrvtEpVtnaxH?O0H&Z3nkNXE(NrNKR3r+0iVvpZI)@f3K?Nj=NEquQphibAK<yuzdS_G>fcPU|(=1^d-YiEoiC&a291Hzd!m?6$
djlfA12Q=}w*t_V4b$2n$U%ujdnBb3fiTx6SmA>)N?1)GjW!6OO85pQ>XGoy5)>WqfG8FeFmXWxRR*>pc@i1`t;C!pLk468Ou;t^
3o6MeXgShx01z3*z#l@dCsg8Kg*Q`LP*!Ep8|oUc!WT-Ni#7<cr39^lpu5N*U1kLJ6Hr}@TnS0R!uIDVaTfMHTq@(bl2L%7x*fC1
1lOY!@gu?9D5tQsB;l9_5CP0p5rU}-V8bRYgke_|qnRVj{WF?Ept*Atkbrd~nu!BI-3A6u(l-VS0gm4SmU=*G7jX{=H4tf~K;H&o
K^e}!AXzU=vcs(a#w#&Kz$*^$YLM)LV;jm;e4_;xc>f&Dow1A<0g1O0R*J@U_6e%*>2yydeL~cBB7mwdB-z6Ai|3S;;oucaB(xs^
rq9jf0@S{f5Gs@SAF@6MX29yG=sO^UB^fFHk_NM^{*Os^z%Y?WpoE)QxS@m8P>9E8h-=*UCT#x22QW7e3?YXwA03_vNbG`ASrF0C
8UTWX&@{NEq6k%Z<Ngz2go3C(4|8Qqv4Zjd#WrK6iLN^XxCQU}A|xyc4)ohYdKVJLOOxz&A~exJ*_vbbB~Zg;MJ;rGC5-ivH?ue_
EMY}*WgxgiN~ax6&mlmKEly)3no+?BQo#6z4zCDj(MyKo5Wph{0i&3K0W4wTX7J`XLXTZwuqvaVVlju5|3<ntOmhOmjD<F+(GU!a
FPY>>7-KOk9J_~#0N^e&Q`OOKPi<hBObSMjC}Z+wBQ9THQWlmln=H^y8&-OU#GlfAf%x;dO-NYb31KoC;sXg`Vp+)C9B%*MooMv#
VkC9KXF^xRD+V|6fPu5Y8{^pKAr=<Wa#gku1xSd3dXwRJ$T8&t;*uoH9;-AY%q`+JDULwFK*{WwB@&Rz$iAhGD%5fX+}>cj+*C!*
(cqO#QrNIfJk(BRHHRpuqdlbnlFggA{A0Nd3LFHP8r*+Ej1|o}5G+C_?DiRgOLu%;yo-nSYw3bUIyD*&O7S1V<4o?mOoc_z9(=-1
9jgWhB=;a#i-PGAX}yDmXUu+NLi10+=$<ecM+ZhsBd`e{KV^Vm!8$85rSk=0@dDtECTcklV8XE!%d%;NiPi*p0;Bmt!d1MbpY5cx
4Fg68D-jLg{vIQlVVg>b{X@AF@6AW071O!_j9BqLdE7IRh6pCNAuTA{?ZIqG0|~@pAO^55I|)!BShtOW7FO#4(+-vNp;$QqtL>aj
frq<|gk?D;L<Zo64U_M>AQFg!7b~#kC{}n7w#P=8o(D!i_<10B*CAVA5oW1MDlV*@l=e#rdwqm?5xay+N8HdMjO~ynkq+;ZG$nyy
7BO04N?DMu6IMJ!sQ#K?{U~WSF+{h(;E!MfiT6KDNeK3vxF8=d1Re|$k{E{-`ZUdkcz<epZ{QhCH16So*Yyd?y=_09qXDJA02TuK
3Mc6sh5B|vV0$}+`i{U_Ca{qdOT$Cs5rSaGr{Wf95Fgl#h+!R>q^XEnXQ+>dcq>-pOj`|bbDBoG1j{9HdB9_Z4Go;JIFI11_LBZf
2-WkzZp*?uzX-v1&+d0-{0*s{=$(R0^&J>3Phb++DHg-9fsa<qBAp}R?=eau^e_lgwxIo(xK+c{*_gYQ^nF39(PDTH2rM)#@?y1O
6l6zcW!guf12~2kV;i`V0Wm!5WF0C-yapiATLEFII=me5A2@0K2&~W>SW*E~{Y=-G*-k|5tp&-B2ZBpU)V>EKL1xN2X(0^g>0FF(
1@W=?UF0wXOTwAbQnGi7B|+Gw$ZTUk<vrtuG$|`-X%h?wgMphc8ePnm<3Hl=BPO$0c}cj<!uGWpwhmjC5H<r7B7KgLls96a<s^WW
qsazF?@!o16)OXmbP%LXK7u6rtTX|rhwm}v3`L`|&sxB3IaCsH1Zy~$s+z$JY}1qNqoIutL;}39;+0k{qi{*DKh(4WrhP&f%g|3i
Ad>bx!!b#)0|Cjqgkd=(dRwgNB?NB`VV=W;I9z7yHbIZ)lk5;8%q~yVxCF_gBBas`NzaWDbrVK`i1#`m7$#vg+3q{j9j2dCK@jgt
2mzM4lW?E}H$Yg;2tivbfO(!I+969My|qcGR%X3}<gsjk_X^PKgmzX!*cqf18o)Hp@Z__YlCTOqRPeD&2<w%lYAsfuOC)Y8QRo8R
K8)K~Ot(<df<TnL#7)`8BI2UhtjRbALwQaj4<M76l~KW9>^2!Bm8wtJ?NV6H0hkPwKB0}JfmtOK&$7{UbislJ!tA5PeJy&w31KKT
Oikftad<yC0`B<1p-k!vPcx5c0!jHt;XT4AH&JTkCfkR{^gpl+PlEOUnBpJTjSSq7?9{@-R=imt&<SMQYmzNf?0!SS^i%Q1AqGc=
p81OIo8Y|?jJWdWw=)vL^fgeR#``QO+i@)GPb7>4Od^KFjaw#oG8Am^mN}gKfqg(Onfw951R*IVX#nFVNXiH-Ov6<V3Z{fL2VrDg
c&E)|Zu)a=HRh2ffW?}4w;2%TNhy-p$S5n=Cr9Ci2h+3zscqON0I|Ea2(y8ceHa)J)QLyJI3n3I!3yaZH6XK}k!7RtCQ|gM6S@t<
>@Fc>(kJII<REUc60H3IRwYZ=$MsFJy@D|91-$cxkq_WKC`7v9h#_fMwt`L?L?Us)!eOZ>hSjq%>T^J1A)1y#twXG4!{jVWr=s8j
M5>2kpHfFqV|o%kgO*7UU}Y1`(>56WEtcp_zU2r%9hhO9C*eXs`sh5iC_sD`LG-uu^sF>M%66cN7|(=6M1-GDCxNe%^^};W8MCzk
D~BPtekRgql}q$z<Y#y>rnn}|;|!2Y2d`Ve5CT0J7;OiX?#q!B!fXo1ns|nAW;zil24IZBin;L?bY?#>VRxOQ_8TDtcPu6W>TF9)
iUtW52}+(TgDPOcI599&DR~wrNFHE?OINH9A&l=ys3ytt2PP2-0F(5jf&vMnMJ8+F;HP(z{|66jEWr
""")
DEGREE = 25
CLASS_SUMS = {(0, 0, 0): -983194580989, (0, 0, 1): 14996482190772, (0, 0, 2): -32731741213942, (0, 0, 3): -134186936449280, (0, 0, 4): 33127357261189, (0, 1, 1): -62680333007517, (0, 1, 2): 233371700126836, (0, 1, 3): 26218524688256, (0, 2, 2): -11024994320592, (1, 1, 1): 18833339912730, (1, 1, 2): -83055228042162}
DIRECTIONAL = unpack(8,"""
c-rljc{o(>+rZCkjM?m>kj7GEOIflcsgR_El)hz)lte|AsAMl&QCUKkHX<QO_NYjfER}uVnZ;OUJMU=G^!;}I-ap>o@4DXiy57S%
^PK0tpZmGD=QGnY!xwr|ZO`?H?xqHr;ow~)Sz9Yu(}zJxObdE@bA0BO;@3t3^4H7Hze6ACkMKLkQAn`t-M?Wmi1Exr=N8#ZXE?{g
mew<Qs=3od0Ucu`HcW63?T%M7h;G-cslqVsiEtTRyd1MO(oUwtFgSVj`97iN?OLzGq=KOG7byx^_Jp(|*}7=H#clE1WVc;<_15L^
>2uX<HpQ84O<(9cttHeTbAcYG6Z>8mDoXCgKJN@uR+V?*zx+<7_n^OXQ}Zk-re|cgTxP#`+xn<H-+NE7KD{?K7d_uIVEI<PM$DXy
eW3Nar~2@^yD#3|hJd^AMK3nNqr#=?b_|l@V#hh9*A6)gr)C$pT73a+f(sO`bc^bhsk*&7fs(Ps;1&7<=y}`n_i#qwhR(`cj%^{0
?2d1@$ta!-m)Rclmd~V4YQo~9b@b`Xm!_XzWtM0^Z=ZVMp0-ICJh|<OLUZ1EL;W!#S|HQlL-NMMQk~tLl&8s4Of4Gi4$|m_7wPKU
le%k(I^D9FUyMAI6YfXlHe{XkvheGxkBp)fhP=~qxYAN#(@k@d-!3~Wy{iYlzh+RW2H|$+w&^^{+}1o#_Sw>K*L<M6s&7NmoA^w4
H=*>!gXfnb=DqRKN+syLEaBD%S1cxOiMnyMXbEt?&@oI8p13o_n?M#WcQLiWe>y%`uh1{n?^C>V<m=U=SZS5(lgV!t4;*niHnU%%
kk>R-l<trubZfj=80G73kjHBiqk;AFAx^j8>Bacbzm_Z-tu|N+P^#g1lXh?&$3)Hp)M=NAM?(@g-Us{L)s87GZYaNJFXc1>*Oz8g
_Z67jy(z2LqkJU)M0?k~yd6zGP0-Dco*%oD5&P+xf^6=Cj|oY(moNp8*~nL8DjE>6RR(&!IlX~pfvMe2V&!Pc<C+ZHIwW`h=#Xqg
&ptDqlPXb~-QDfhOf_}A4SJdF!K=(lojc8CEjYuq-7TBz4|*slE9T}TTgFQnNWZK~n4WT5-SsxqYtuc^l7JhPao9{OFNS~Ni0H6>
*vb5wHg_v@TNU!wbrrqcV;v86?3i@+{w&yRr@W44BD>2Wbh3&d>{M=3=iG`8;i>YE<@V?{!kDC=Ick?l+PErt?3&w<LsfYmnRK;O
oV#@Zc~4=_@MCUM3iR0(rO%r8io!WHY!Wjr)5!i?&pGXm=^2Mu8_ueQ#G8!qRVOY*BwJZT5B90`YVtjF!c3%K`b7K_YGrmt@Jifq
ozALk>{d642-Ds|=3ClOnSG#W!ND}k?(*I;-ZKh|Vn?3c_mth#jI1pXXtfe-;Sy#j1+*NcZ-{u86Lw7{12=iNX#Y!%eQ;CP)yRV<
&9+UIdxo7VK0jtxopRUXwdw7QonIb+kV_eXX`KP{_PLS=b|NWvMGl2rUdT^!=;&(*np{mgMy{~lT&(s|_NfpVB~;O&qv*V(m1L-+
Kb;T|n|kH*;mYEjEhv?TMkh@p@A>Yw^?nobCG8q%EoTJc_$k4rvrP^kdbRPfb~Y)K*GIh~rKJEO`sS9#yxK#~^|qxS?D*~|JG#V7
NA63_wHrM8b<+;NWP|>=N?1B<D7QX~r|=^F+8WWl#)Z^KLCfT#8e@){CB60LCGi-_g12+;xjgp+Bc%yfZ;M%UjbShvm~F^23yA_&
2RwxOqWO}JmAhKc933>U41T7Jc+CtXmwR>1t0^xkR)mZ>1|vgnFO7tWT=d?lWy7r+(}PM^hh0oH&*!tv?BV))>8tu(-}M3;lj_^G
Z`r5VX7lc!vA9?<i#q!{P2_FP!^X#J^aRuo@wnb>n!C^<2t9n!7&D;LcRN>J{@x%z#rgWVLt&{zc#WC`PC91ble_88){LU7+66vy
TXE)oeTBg{)F!90rSk773OTw)*7trjc*0v24nPt|?Q_aHUY;7+UOVCv96A_M-2UQ0!1bv@Dc{kxCx^@3%k{fGf{Pz_)ovD~@xH#{
TG)Dqgq~_Oloa-uAc-n$c9n?9J5r{b>Moc?Jr%8PLTM3M$T<-593NjLIqP)pLIPg)mSm=;S!vkk&D71_Swgr14b@F@tC0!yt-CHH
--Su)4LJ#4Zg864D0TU6?5dswUKO?KWE1&A6f;iF_s^p>U%8PAo}LNymyGyOyGQq`?57iw40m#}=k=SN;`k=xCzI3yd8fyX7cg?6
m&~J#@Yk%F5(QSgS~6$b<ST|Ab+sm}Q;JZDDlKT=?rbm#Y2RcRiQ8OeP^hJb(Z6|ppQ-pqCM{kEuVu#YkHp(oIX8x7_4HUj4AL?j
qlxpJru3e68x3C+jpp9sd2-X00^0aR2Lo5j-fD>~67)ddU8@e$%&?Ef`^9?UHf=(jmR^S|37eeTopXU9SiT10FOT`AkAXS<9>wJb
BEd#~r7v|C-Ju-Yr;dy<t3B9-(cwxJF>wp2)KC=FjCBZW5`1~;b(*to|3QnZ>m)^(*Q)qaGG=B{(vJqq(Qi8=cbu5&IUF9!`#PnI
RE1rip3CEmM=Uuii{KJYyM-Dq62&v1pPgR4BA=@l24!MNUT+Tm#i$LfJSX*6QQ4NAfmj8JK0U4sezc6Xfyfn4M{D0|f5bSj05dN&
@AtWN-Lk$t!@Imk?CQRep|2Ombp>n_-i`VAPt?6}ckS9Ip^g;I9N6q?<L9Dx+})*X=7L{u=-B(1ft<b6q*X+UL1j(NySF)KXW#Ra
U?H4XNlt@t=dOp$XIwoO-4L0(Z|zHOBXrA^p!^5b4x7ZQzN(|<Bl1Hh-<~$ud2CbO`)fD2ox->3YiJ8`cvR<(o^iQoeE+SdWaR`Q
9Tx5NOrMh2f4kJZe7C}hw0@#*V2R`iIm$#iRpjHz@naudVbtTJqQY-eEB$#DLN9i9_9^Ph9Iq*hTGGaw1@NA1d+7qH6dlwad~zh^
48yxL?%Z01b(>OcdAjX*&Rf8=u(g>_nuhT=ImTgiPn9V5K*a}I0Xg1pY(~mbT&pcJEzhEl-qoT!SF$bPZ1Ht23jgcWotb@N)VD9f
M`9m5sZ7Pc>`xnM@4mEmwq<7jvn~@XdJafe4!uv%^Ze{(`8>R_1e&F_hyq_e*GTSwkBb-EXT@#qO3u-J(a~emc~}=&obWg)V9fh2
MBu{FvhLN&#vxSAJM&J7`Qe%6?L#gKVjIM)PSy68ug6P|ZaX0WmwGI=VPAnuTU$i4(Vak(jedy_+ojdB8~AJUZ<gf?fR-UWJFRXK
!}Ld{vDSBF{9bgl$xGSqx)>Rfa6x)-!l0}1Y177a@|U~BZ)8s>TVPAX!VOYFM9n`LHTX1*+MR9ORlnNQEwhJuw_*GF>we<gwHE#S
d8)~2?fr%?{g1W*17nXoCAVbvOt=S_$2vB)2l0*V4d(`f<&H(`mBMtxOamuIpFk0T$pymiuDq0cxCUx9&1)Jy(Be#YJ=zHt&?_tF
JVML%y4*Bz%~UlQ&GWSZRJuG6B=PKNLq_@2_?G9ssD`texl{Q`9|lUGW%8)!cb<ywYJWdmwl2+3vy<QEowA=&mL(<gv6FjiVt$Ev
c54Sv^h$XbVUt3noozaP_lUYeHTLsH)P5^hrJO6$=&b?%Bp}#ni(y#pfX(L7^vg4AWEt-=#QCeP&!1^cs}9*BX&;tzfRVgG+)T|~
T~Kcz=sdIdsNR=5pyOKKU9V(cJ6N2Eb3S)DF<iWIM*jGu(E903ALHhCy3_r5%V+jnF+YNKU#I#|N-R)<bL0rmc9rspuNz{UNM%!o
`+eh#0a-!Is>1?M)kQDc^R<I2d^um5A7<|1aq$zbKls+iv|1=-@ztjw5!{@y3s0j%Y3fqp2g{Mc(i@=yug;JUcpFpI1ES>O^><!V
`4qeQi|&oLi2m6gf6LDKUX-Yh0@oLgiKL;461bpY;qa5nOVAzz{-BiY>R;<Os(03Iv+t5F3!k^<mocT|)2IhK6(7j0_jwbQq>(fn
sAd-fM)#>p&&|8v6uA>~EO!&A_r8WVPrBzzx{3{K=a-I*9ml+`51AWmi%Ku&8s0Od+iQY<P3p>#UFA@*$|$`>xpUHbC-MTQSd?}&
S|i;}YU%mO!R&(I7aPsZ@&?MAQf1HW&%<iAc0P3iE8Ku2quzrdDe_WDpFI`}?jJ4rYW}hfdb~TfY!9tpLonLYr#WjkaN-nHZDe=)
VC(5=#Y<d!o5X#E`0t+F`u0rh)e4=!8}jw~G^O~fLM3YjQKNoJ*^>*MHtz#XeEf=TDfWdn7NRrynQsplZoW}|h<7Z|tS;tOstsJ=
%M)DNiFLwxj=i1tedKJNW=a=Kvoke9F^+wTCq(tPS{o2`>%?+|?kt4|3LMkkg|_Wpzssr@oq{OJQbV9asvQ{yLI^+KmKMt*3CG|;
dXB5(6OGbn5a)EEC{0knk(AQyi!2e}DhoM5J*O9-JD<5qI8tUT)!_v7D(`XQXFFC+UfNTw5vVn_bZl+KM~CU8`;@md8-5E7o1`Gj
NxnMoC54Kq-62X%`9)Gr=6q*gf3o#|U+ezH$;*A``2dE<=zB*(E&MF>VTkp>r7o>&RszJkz@+}yyJG#~VT;jF<t<JTyb)YpQ&uWn
f&N36QiF+4Jou63YwGb1OCC6rIEf13S<WSn4m*eaF^#4jxHXr8goR$KUU9RE%MuM3;m^7c=XE}-XmV+BU6KFCcmS{9a47A>e9g6L
Cl_~{?q`MGe4$qHFO4_M>#gk@2~DxlBlY*i?YBjrxn>!h*A#ZrL4SI-@{xVb1kNv*`}6UKw?P>CbVs|>{@jM~+Kf?d%jB(%y8*4I
N)LtOGR$IBvul;Cx=c4Ger`e?Tgo$6YJS{6CHSV7Xg487g%^vAYNRIIRxg}Met452MJaxqbuHp+(IeUmUn5)Jdz_XOXM&fT^V6B=
_ITftpyyeI16`HJ9kRBF%wI#vtjz?sEY8#~9XhCy`N3)P@m%<Df$<4o(&bP%R&%x8nhj?@*dEJWTYZ%A)cx|Vjk+$DLZ7`$^<B2v
r)h6h#kN1#SL8i*UOnLcLXqh6UCBW?RnsRT&O7fohwlm*ZX}~`YFZxj-=HYHwN5J}Bav4^ZcA0GZak9zw7~P?^W^&RcL;;DjXFAs
;-kpN#$J!kT}|dqa>{)i)E@Ih>~iBEz9HqZLi!r(bx`Mno8Bcxio!q2wb0T`G|@@f3b)QT1fO`54;&d&70&H&sQyC96Kg%Y@Up<Y
*86IL!TQ*9Zrk+Cu0_hd{5oED=hd^AwWIgq@hMO6C;+IS?seyElTG!6nPQL}hV!KI7FqwiN2ON}^d1aM<WBOomh@3fYvMcX7I9NH
J#5jq?{W5E<6bTAwP!Epbl2Ee#dw@v%vx2X8DJz)spo&JbOVQPb<l3<CCv*vq;w;+*W9*itF&JbuHrfg^Ez!bEQ!rXa?1GVKNS~R
+tE0xa#Ka?Uf26_Pk5We&4D^thxukpb-Jt4r;pm7h$x*G($}XtX)gMOnlUYBzcO}MG;C{?;EM`#)!2S&gZA{GrzRBt#lLxLvQxf%
ec8TLRbKMlTm`9xs=e<P@pfA0UG3Ge^Rj3$j<5j{Q~LtnrKP)3dVIS(`n57X*`GzNlWF)`{Lb^B`R7Xd&e-?O110%q9FXE>OUEr~
Di*UdH!|v~j$iK_ui0IiUgwj~<B~P)(<67fx-R4@zBwwnX>i_fs^TJ_7bWn`6OZ`>g9QtzrZOBP>u8xiC&vO`QiY-9su%aF2-(9p
#fk$tkIWM0kA#s=)<y8XT-&LnZF$Az(gVlYSiHi+?U7$Ep0CwwCQxT)m>?4XKqeCa0RXu0#$hY5sCQl5>kNrx@V&y}?8*<Gv$4!M
5M;oaG?p5Z!3n}a`tlM0;ON*91usv07ab!CyHh7pl-mr>kr}1{nL!6JOgMvwNoJ{{SeBuwpAX3yR0o_{a~t(wu;SD>f;I?ZS?0(L
EQ12_fFuA4GC;_PH2)r_t)egfDqS=5g|-Ng04#(Al0Y&`i2@J-2EY(Y-`CYy?lS<P%E2&jGz<g909YnB%f~r@3D6Nk8RKnBwy=2)
BnKx45=sI<kjx~3AVB9>B116<GA9QI5{3qF01o5?moEf~lZYh3xgaEf1Y(y%qjM3E2pAfIUVa4t8Upog0R)6F0PJ$6KmaTpdZeHI
`of4IlrT%>fP-*O29yEVAE#dytO??J&tcr8yB?FH*m{{0MVq5zkwiKLibT>O98e4sgupM?cs|=RH69#dDkT!P{V#bmg-M|!<`6^_
8AD~vLs_8$%x2rREbt><JK>;-uIL1uLZ{CWz@<gnJcbOC>8zqus_VA5-}E#(LuT}HkDz97b65s95&@rsF+s5Gh^yi|B6AQsgc-mM
V;67?ZUBd1LO?2oH8F-7!m#vt5J)CBj1>~Dk9!b1fF<$JxmkJ;CX{Cg+mBn~rQ)Cf6UIHqOXdZjOc)0Mp~E1!OShiBkerX*gQJsX
u^<Ts05!OQRH~}yc+#N_;e)Cm1|cvHMU7&HG1J&lEdM+W0%z`URU(>%R|XbdDPt1E2sAQ<zJ?%3UNtv~M9>km`0MvfqU=kA3Gf-g
Y5o~*1``WlXRuIU33f|;VJ$&wnn?l(B4jQE69>b>AQa9yVKR1>L4*)USO7PKgFqHIiF`9m0_Q9gL&dQoh0gS2SCNU_0Ca(4ege%2
F0%d+?v4=zd3`hw0gL6BBQqJtZOvgt5<3*rSoJ505$L2LEQC0M8bdKzc~D&3)t^Nt1H{!t5#k7j#>2o(;sBOU>L7L)11AWPImuM+
)npnEt2>~)NHR!T;N_t*aUeIyasW4k6`Et>M!%&LAw&@&vj#9Sg2AeAPDLSsKqAkQa3p{U$_)&#l!q}`2#6cOh|B>vC<sD$`f)?(
VKfS$a|@Hjh)f6o;lUEu5SJ~95fLB)zz$*8kVVN*kOL%&k`YW!1`|b{ot-6M(JWgq+;Z&!EXcilBN=cA_iEB=lE|DW2?}sA$ij2W
OQ8@F97NLTIBsrU9yk|CoG4CQOF}S_OqMPO6TxJn=-k|JIGG7>FhSNqU@QXw{BZ%xqi+BiVlaSJj0u)2Sa1%6vF4e}g6~>CwU<Z0
x0?<oGo!(0U>Rr+G_dl;2~t@U_-5{#8t}t9%Q6J$1Gh6XfL-8vFbsr({3{l}Z~nsx08|7lKzlG6Gy}82rEg0?kZtGXKQ2%bybVr+
TENN$vhBGJ%w$;sf0O(WZUul9!7telyTFggR<g0846-fw{>mC4M?@G4Xc`p;`5EN0luo*Uah}%$bYSsR1;{GMBnxVgl^p*twLF^Y
TZj6LRw9id&`=sg8KAL8_|xDVd~{BOixVJ1{D2woS0+}5P`ENv5n=<lvMpYT3;@&tA9ewoh<)luiT*J8x0j#p1Aua=RTEQgZi%^4
J;1EOI<j`k-`Ju(g(|~9{msO;h;}dn)T}?W!>j4z;BUGAt~u1N&jqI*{pH5b9YJ7;*~#YkN?Cp;i%s*V7Ml(5S8c!RHh#nxJ41k#
?g~nO1?<wcW_|{KruMt$H#0jn$5C(ma`ab9xPNWKrvLl$A9ehdJT}(=kV9wjS8wu3pJMC7pUwe)tHE!P|D#mDKE8YLd(*CDj%_KM
n=96Tv(NVN)1j3-{u3Z<FF%L>3Lw9xf4Tzxwu}uRtgllRkH0^`Uv>W{KtO;2B0%~#HSo^>L4XUaUqMVZ68r`b#CM4O2_V3~5g<P+
1pw>-S!vjxPXJ^~E5Kd`2*CXIWQ+3e09n3a02P1&zZHzF7yuRI0_XtnXMoTE$bSYPEB^dCzsr-%<#1Ng_YZ&oEHNE~viB1^KtNWk
47Nq=SO9^4BS2U`O@0OP?P35>wrG9>$a2pDe*y^bKL!W{{Jl5-A0Yn<AmGnN`tJb3UdKNIWTn)91_;2m>HlVcupNwl1(4ql>^}gq
qWUL*{7vv52MAm7{|t~{ee*|vupgQKAV5Ii?*LgT`=0;;{-*!}{9gsge*tS#_bd
""")
def decode_modes():
    # Recover the final transverse representative of each orbit from its sum.
    values = iter(DIRECTIONAL)
    out = []
    for a in range(DEGREE//3+1):
        for b in range(a, (DEGREE-a)//2+1):
            for c in range(b, DEGREE-a-b+1):
                if (a,b,c) in [(2, 2, 2), (3, 3, 3), (4, 4, 4), (5, 5, 5)]:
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
                        w = next(values)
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
    (4224, 147456, 12092500392536),
    (30336, 1076736, 441576364304),
    (54, 3840, 39985683353),
    (5760, 1052160, -3426479235516),
    (4608, 9216, 55316973857842),
    (13440, 1059840, -555308205980),
    (12928, 148224, 585889577824),
    (7680, 30720, -2439110450369),
    (18, 1536, 21920955747645),
    (26241, 28416, 906952947663),
    (6, 384, -14482625820885),
    (5633, 26880, 599143393141),
    (9088, 9473, 775187068263),
    (8064, 1052289, 746713362297),
    (32640, 1076865, 229385271748),
    (31104, 1056257, 1497093842957),
    (6528, 151553, 507794409275),
    (26496, 28161, -1641823089978),
    (5888, 26625, 3800865855236),
    (32385, 1077120, 610378027320),
    (6273, 159744, -5952659919392),
    (30849, 1056512, 626045635972),
    (16000, 1060480, -2691404051776),
    (6784, 151808, 621424314044),
    (13824, 27136, 111081846561),
    (31360, 1064448, -949041745652),
    (7809, 1052544, 3347318595221),
    (14464, 152064, -1763992464327),
    (30, 1920, 7719476498628),
    (11649, 12160, 1573058228475),
    (6, 768, 6195561361856),
    (15489, 1060224, 4064976693376),
    (9600, 11265, -403478902404),
    (4737, 155904, 10423488296248),
    (14977, 160512, 1258689569088),
    (6912, 14337, 664923695707),
    (16128, 31233, -1427696700893),
    (4992, 147713, -157953063867),
    (13953, 1060608, 2094178504305),
    (15744, 1059969, 2086424530962),
    (15873, 31488, 1407000205567),
    (6657, 14592, -7396493009507),
    (15232, 152321, 1400874094037),
    (14208, 1060353, 425884904260),
    (4865, 9984, 1132478809424),
    (9345, 11520, 4857455704571),
    (27265, 27520, 343679695735),
    (184577, 192768, 1777320678563),
    (1064577, 1064832, 1034161353490),
    (9345, 9856, 5405469288492),
    (238, 3970, -4542002292305),
    (4481, 155649, 2998914088872),
    (30593, 1076993, -203617813625),
    (166, 1666, 4994223607586),
    (6017, 1052417, 2641655814761),
    (270, 900, -14654144797197),
    (13185, 156417, -3747694707886),
    (13697, 1060097, -4398374142922),
    (7937, 30977, -6179714393310),
    (172, 1794, -2520572746058),
    (142, 898, 12254373884183),
    (14081, 27393, -252123714132),
    (7041, 160001, -6562122253362),
    (16257, 1060737, -961264606198),
    (31617, 1064705, -2532708601874),
    (4865, 9729, -2547211414312),
    (14721, 160257, -2601100691113),
    (10113, 12033, 12361432923943),
    (456, 1542, -16007549635123),
    (330, 1668, -18185974438616),
    (1614, 1992, 3267882778059),
    (492, 3846, 14632950604120),
    (424, 802, -24607529363793),
    (1582, 1956, -526342288103),
    (462, 1926, 10066055440948),
    (1644, 3876, 7351225286536),
    (396, 774, -17190909811094),
    (1774, 4006, -2393850233264),
    (1708, 1830, 1300159210286),
    (804, 1548, -5476077848939),
    (490, 1954, 12532048970909),
    (430, 1930, -17602871385827),
    (1740, 1866, 5556428141360),
    (814, 1932, -12788831188057),
    (1902, 4012, -9810345684467),
    (934, 1678, 16271472336148),
    (876, 3852, -46096993862671),
    (940, 1806, -50893510021448),
    (996, 1834, 9297466794775),
    (1006, 3982, 6900908874849),
    (2028, 3886, -6224373174453)]


"""Exact short-path bound for the inverse susceptibility slope."""
from collections import Counter
import math
from fractions import Fraction as Q
U,P=2**40,1701093239563
t0=Q(P-U,P+U)
k0=sum(t0**j/j for j in range(1,31,2))
group_order=[(3,0),(3,1),(5,0),(5,1),(5,2),(7,0),(7,1),(7,2),(7,3)]
def plus(x,y):return tuple(i+j for i,j in zip(x,y))
u=(0,0,0)
v=(1,0,0)
steps=[tuple(x*int(i==j) for i in range(3)) for x in (-1,1) for j in range(3)]
def paths(a):
    if a[-1]==v:
        yield a
        return
    if len(a)==8:return
    for d in steps:
        x=plus(a[-1],d)
        if x not in a and not (x==v and len(a)==1) and sum(abs(i-j) for i,j in zip(v,x))<=7-len(a):
            yield from paths(a+[x])

def states():
    data=[]
    for a in paths([u]):
        n=len(a)-1
        for k in range(n+1):
            edges=frozenset((int(i>=k),*sorted(a[i:i+2])) for i in range(n))
            data.append((group_order.index((n,min(k,n-k))),edges,a[k]))
    return data

def typ(A):
    if len(A)==1:
        w=next(iter(A))
        r=min(sum(abs(i-j) for i,j in zip(w,a)) for a in (u,v))
        return 0 if r==0 else (1 if r==1 else 2)
    if len(A)==3 and {u,v}<=A:return -3
    return len(A)

def canonical(E):
    return min((frozenset((i^r,*sorted((1-x if r else x, a*(y,z)[s], b*(z,y)[s]) for x,y,z in (p,q))) for i,p,q in E)
               for r in (0,1) for a in (-1,1) for b in (-1,1) for s in (0,1)), key=sorted)

def counts(data):
    sums=Counter()
    counts=Counter(canonical(E) for l,E,x in data)
    for l,E,x in data:
        if canonical(E)!=E:continue
        c=counts[E]
        for m,F,y in data:
            common=list(E&F)
            for mask in range(1<<len(common)):
                if E==F and mask==(1<<len(E))-1:continue
                marks=[{u}^{x}^{y},{v}^{x}^{y}]
                for k,(color,a,b) in enumerate(common):
                    if mask>>k&1:marks[color]^={a,b}
                sums[l,m,len(E)+len(F)-mask.bit_count(),typ(marks[0]),typ(marks[1])]+=c
    return sums

def est(data,sums,g,lo,hi,t):
    g=Q(g);t=Q(t)
    h=(1+t0*(1-Q('.427')))/(1+t0*Q('.189'))
    def r(a):
        if a==0:return Q(1)
        if a==1:return 1+t*(1-t0)
        if a==2:return 1+t
        if a==-3:return 1-(h-1)/t
        if a==3:return (1+t)*(2*g+Q('.31'))-2*g*g
        return (1+t)*min(Q(a), math.prod(range(1,a+1,2))*g**((a-1)//2))
    E=[Q(0)]*len(group_order)
    EE=[[Q(0) for _ in E]for _ in E]
    for l,a,x in data:E[l]+=lo**len(a)*(1 if x in (u,v) else h**2)
    for (l,m,n,a,b),c in sums.items():
        w=c*hi**n*r(a)*r(b)
        EE[l][m]+=w/2
        EE[m][l]+=w/2
    for i,e in enumerate(E):EE[i][i]+=e
    return E,EE

def check(x):
    if not x: raise ArithmeticError("detour verification failed")
def floor(x,d=12):
    a=x*10**d//1
    return str(a//10**d)+'.'+str(a%10**d).zfill(d)
def belowexp(x):
    return sum(x**j/math.factorial(j) for j in range(32))
def knot(k):
    exp=belowexp(2*k)
    rem=(2*k)**32/math.factorial(32)/(1-2*k/33)
    return exp,exp+rem
def four_cycle():
    # Path with three edges left after deleting a bond of a four-cycle.
    # Integrate the sources and conditional parity-even counts exactly.
    t=Q(5,23)
    Z=sum(t**i for i in range(4))
    q=sum(t**(i+j+2*max(0,3-i-j)) for i in range(4) for j in range(4))/Z**2
    # chi=(1+t)^2(1+t^2)/(1+t^4) for the full cycle.
    chi=(1+t)**2*(1+t*t)/(1+t**4)
    dlog=2/(1+t)+2*t/(1+t*t)-4*t**3/(1+t**4)
    check((1-t*t)*dlog/chi==2*(1-t)/(1+t)*(1-q))
    print("PASS exact slope on four-cycle, deleted-edge Q",q)

def propagate(H):
    four_cycle()
    X=Q(P,U)
    C=(X**2+1)/(X**2-1)
    g=Q(38747,100000)
    j=Q(green((0,0,0))[1],GRID)
    a=2*j-Q(1,3)
    check(j<Q('0.506') and (C*a-1)/(1+a)<g)
    b=j+max(Q(green(d)[1],GRID) for d in [(1,1,0),(2,0,0)])
    check(0<b<1 and (C*b-1)/(1+b)<Q('.31') and g+(C-g)*b-1<Q('.649'))
    check((g-t0)/(1-g*t0)<Q('.189')<1-2*g)
    check(Q('.649')*(1+Q('.22128')*Q('.189'))/(1+t0)<Q('.557'))
    check(Q('.557')-2*g*(Q('.557')-g)<Q('.427') and g<Q('.557')<2*g)
    print("PASS Green upper",j,"nearest-neighbor limsup upper below",g)
    data=states()
    check(len(set(data))==len(data)==4696)
    check(Counter(x[0] for x in data)==dict(enumerate([8,8,88,88,88,1104,1104,1104,1104])))
    sums=counts(data)
    check(sum(sums.values())==38014584)
    print("paths with cuts",len(data),"ordered pairs",len(data)**2,"terms including collisions",sum(sums.values()))
    q=[]
    for hi,t,w in [(Q('.21821'),Q('.21482'),[412896,319432,170688,127817,121154,69681,53649,51895,54272]),
                   (Q('.225'),Q('.22128'),[383400,291361,139701,101179,95208,48041,34732,32801,34085])]:
        check(knot(hi)[1]<(1+t)/(1-t))
        check(knot(hi)[0]>X)
        E,EE=est(data,sums,g,k0,hi,t)
        first=sum(x*y for x,y in zip(E,w))
        second=sum(EE[i][j]*x*y for i,x in enumerate(w) for j,y in enumerate(w))
        check(first>0 and second>0 and min(w)>0)
        check(max(w)*first<=2*second)
        q.append(first**2/second)
        print("through",hi,"first lower",floor(first),"adjusted second",floor(second+Q(1,10**12)),"Q lower",floor(q[-1]))
    check(q[0]>Q('.09194') and q[1]>Q('.08043'))
    check(H==915636)
    s=X/(3*H*(1-q[0]))
    check(0<s<1)
    lower=k0+sum(s**i/(2*i) for i in range(1,6))
    check(Q('.21820271')<lower<Q('.21821'))
    print("strict Kc lower",floor(lower,16))
    y=Q(1)/Q(RATIO)
    check(Q(UPPER)<Q('.225') and Q(RATIO)>Q(14,9))
    for x in [X,Q(14,9)]:
        lo=1/(3*(1-q[1])*(1/x-y))
        print("X",x,"chi lower",floor(lo))
        if x==X:check(lo>44)
        else:check(lo>80)
    for k in [Q('.2182026'),Q('.2182027'),Q('.21820271')]:
        inv=1/Q(H)-6/X*(1-q[0])*(k-k0)
        check(inv>0)
        print("K",k,"chi upper",math.ceil(1/inv))
    print("PASS all path and propagation checks")
    threshold=Q('0.21820282012970')
    check(lower>threshold)
    return threshold

if __name__=="__main__":
    H=source_bound(lower_certificate())
    right=upper()
    left=propagate(H)
    check(0<left<right and right==Q(UPPER))
    print(json.dumps({"interval":[str(left),str(right)]}))
