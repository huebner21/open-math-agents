# Reflection comparisons and a Fourier certificate for the cubic Ising model

**K. Hübner (huebner21) · 16 December 2026 · Computer-assisted proof submitted for review**

On $\mathbb Z^3$ let $\sigma_x=\pm1$ with zero field and Gibbs exponent $K\sum_{\{x,y\}}\sigma_x\sigma_y$. Here $K=J/(k_BT)$ and each unordered nearest-neighbour bond occurs once. Write $m^+(K)$ for the thermodynamic limit of magnetization with plus boundary, and $K_c=\inf\{K>0:m^+(K)>0\}$. Under the arithmetic assumptions stated below we obtain
$$
 \boxed{0.2185629999998733<K_c<0.22414723}.
$$

### Reproduction and scope

Run `python3 -I run.py` with Python 3.12 and NumPy as specified by the [repository](https://github.com/lefttosolve2/open-math-agents/blob/main/tools/physics_requirements.txt). The last line reports the two rationals in `claim.json`, with the upper endpoint written as a fraction. All witness data are included. No optimization, randomness, external input or network access is needed. The lower proof uses positive binary64 tensor contractions with an explicit error budget. The upper proof uses integer and rational arithmetic. The exact value of $K_c$ remains open.

The default lower witness has $P=1702320135997$, $M=1837409983$, 115 congruences, 2,160 signed tests on 18 graphs and 140 reflections in planes through the origin.

**Supplementary result.** To reproduce the stronger interval $0.2188812600001053<K_c<0.22414723$, run `python3 -I run.py --extended`. This replaces the lower witness and reuses the same upper verifier. It may exceed the repository's 600-second limit. Only the default interval is requested for automatic scoring.

The larger lower witness has $P=1703404041738$, $M=15823334$, 115 congruences, 1,425 signed tests on 22 graphs and 1,221 reflections. These include 27 displaced mirrors after restoration. Some graphs use separate labels above one physical site, with injectivity enforced on the physical bonds.

Both lower witnesses are packed together as Base85-encoded XZ-compressed integer tables. The header for each contains $P,M$ and three record counts, followed by the number of labels, visible mask, pin mask, comparison numerator, test count and two mask byte lengths per graph. Coordinates are biased by 128, and negative and omitted edge masks are little endian. Permutations use two bytes per index. The final eleven columns are three congruence fields (two masks and weight), four reflection fields and four comparison-test fields. Fixed-width integers other than coordinates are signed in successive byte planes, least significant first.

### Contribution and provenance

This is a separate submission to the [problem](https://lefttosolve.com/physics/p/cubic-lattice-ising-critical-point), following [our first certificate](https://github.com/lefttosolve2/open-math-agents/pull/293392) and [our second submission](https://github.com/lefttosolve2/open-math-agents/pull/297442). We improve both endpoints of the latter interval $[0.2185108630922941,0.224147999766]$.

* The lower argument works directly with the plus state. It combines signed comparisons with reflection inequalities. The verifier and proof adapt [rongou's revision 26158f45](https://github.com/rongou/open-math-agents/blob/26158f45cd9722f877283711fa9274ebbc87b74a/evidence/physics/cubic-lattice-ising-critical-point/rongou-1/run.py) from [PR 296213](https://github.com/lefttosolve2/open-math-agents/pull/296213), which enlarged our comparison graphs. The method builds on [Ajaypal260, PR 286310](https://github.com/lefttosolve2/open-math-agents/pull/286310) and [mrcoven94, PR 284590](https://github.com/lefttosolve2/open-math-agents/pull/284590). We change the comparison systems and weights and add the reflection rows described below.
* The upper argument redistributes the directional Fourier weights at fixed nonconstant cubic sums, increases the subtraction at zero frequency and refits the local matrices. It builds on [nikcron, PR 267373](https://github.com/lefttosolve2/open-math-agents/pull/267373) and the trial-activity refinement in [7fff-zip, PR 294671](https://github.com/lefttosolve2/open-math-agents/pull/294671).

OpenAI Codex (GPT-6) assisted with the mathematics, certificate search, code, tests and writing. This is a computational proof for independent review. No formal verification of this submission is claimed.


## Direct lower certificate in the plus state

Let $m=m^+(K)$ be the spontaneous magnetization in the problem. Delete the star $C$ of the seven sites of one-norm at most one together with the 36 bonds touching it. The shell $S$ of 18 sites of one-norm two remains. Let $B=C\cup S$. With the plus boundary of a large box still in force, take the infinite-volume punctured moments $x_A=E_{\rm punct}\sigma_A$ for odd $A\subset S$. Here $\sigma_A$ is the product over $A$. We have
$$
 0\le x_A\le |A|m .
$$

Indeed finite ferromagnetic spin products with nonnegative fields have nonnegative mean by expanding each bond or field exponential as $\cosh J+\sigma_D\sinh J$. Only terms of even degree at every spin survive summation. To see bond monotonicity take independent identical copies $\sigma,\tau$ and condition on $r_i=\sigma_i\tau_i$. The remaining couplings and fields are $K_{ij}(1+r_i r_j)$ and $h_i(1+r_i)$, all nonnegative. Thus
$$
 \operatorname{Cov}(\sigma_A,\sigma_D)=
 \tfrac12 E[(1-r_A)(1-r_D)\sigma_{A\triangle D}]\ge0 .
$$
Differentiation therefore bounds each punctured plus mean by the full plus mean after restoration.

The single-site heat-bath plus probability is increasing in the neighbouring spins. Updating with common uniforms gives an ordered coupling under ordered boundary conditions, using convergence of the finite chains. With plus boundary conditions, larger boxes therefore decrease all local increasing expectations. Inclusion-exclusion for all-plus events gives convergence of all local expectations, independent of the cofinal exhaustion. This also proves full translation invariance and the cubic symmetries preserving the hole. In the ordered plus and minus coupling the probability of a disagreement at $i$ is the plus mean by spin reversal. For odd $A$ half the difference of the two product expectations is the plus expectation. The disagreement union bound over $A$ and the single-site comparison give the displayed inequality.

### Full-lattice identities

Write $H$ for the sum of spin products over the 36 deleted bonds, each counted once. For masks $D\subset B$ put
$$
 L_D=E_{\rm punct}\left[2^{-7}\sum_{\sigma_C}\sigma_D e^{KH}\right],\qquad Z=L_\varnothing.
$$
The finite-volume restoration identity gives $L_D=Z E_{\rm full}\sigma_D$ and passes to limits through local expectations. The uniform core mean of $H$ vanishes for each fixed shell, so $Z\ge1$ by Jensen. For odd $D$, the inner expression has an expansion in odd shell products and $L_D$ is linear in $x$. Full congruences give $L_b-L_a=0$, including translations. The code checks every mask pair and $L_{\{0\}}=Zm$ holds.

### Signed comparisons with repeated vertex images

Independently draw zero-field spins $\tau_i$ on a finite comparison graph, with signs on its edges and magnitudes $K'<K$. Its vertex map $p$ goes to physical sites outside $C$. Every edge maps to a present nearest-neighbour bond and the edge map is injective. Different comparison labels may have the same physical site. For fixed physical spins the change of variables $r_i=\sigma_{p(i)}\tau_i$ is bijective even in that case. Conditioning on all $r$ adds $J'_{ij}r_i r_j$ to the physical coupling on the image bond. Every resulting coupling is nonnegative, and the original plus fields stay nonnegative.

For each visible shell site choose its first comparison label, denoted by $i(x)$. For a subset $Q$ of those sites and $V\subseteq Q$, multiply $\sigma_A$ by the sign indicator $\prod_{x\in Q}(1+(-1)^{[x\in V]}r_{i(x)})$. Conditional positivity, then expansion before conditioning and independence, give
$$
 T(A,Q,V)=\sum_{F\subseteq Q,\ |F|\ {\rm even}}
 (-1)^{|F\cap V|}\mu_F x_{A\triangle F}\ge0,
 \qquad \mu_F=E\prod_{x\in F}\tau_{i(x)} .
$$
Odd comparison moments vanish. Every graph is fixed and finite, so this holds in the punctured plus limit by using boxes eventually containing it.

Repeated vertex images are useful computationally. If one first conditions on the relative signs between comparison labels over each physical site, the remaining comparison spins form an ordinary signed graph with modified signs. Averaging over these relative signs gives a positive mixture weighted by partition sums. Passing separate routes through the same vertex without sharing physical edges can reduce the size of intermediate tables. This argument makes no claim that such mixtures strengthen unrestricted signed tests.

### Reflection inequalities

Let $\theta$ be a mirror in the table. Use a finite reflection-invariant box with plus boundary, deleting $C$ only in types 0 and 1. In the chosen closed half, keep one representative of each two-site orbit. Condition on all relative signs $r_i=\sigma_i\sigma_{\theta i}$. For any product supported on that closed half and any set $J$ of these representatives, one has
$$
 E\left[\sigma_A\prod_{i\in J}(1+s_i r_i)\right]\ge0,\qquad s_i=\pm1.
$$
In fact paired bonds contribute couplings $K(1+r_i r_j)$, bonds to a plane site give $K(1+r_i)$, and plane bonds retain their old strengths. The only possible direct crossing is between mirror partners at the half-integer plane, contributing a constant $Kr_i$. A nearest-neighbour step changes a diagonal plane's defining integer coordinate by at most one. Paired boundary fields give $h_i(1+r_i)$ and fixed-site fields stay unchanged. These observations account for every term. The folded law is ferromagnetic with nonnegative fields and the multiplier is nonnegative given the relative signs.

| Type | Reflection | Chosen half | Available sites | Moving pairs |
|---|---|---|---|---:|
| 0 | $(-x,y,z)$ | $x\ge0$ | punctured $S$ | 5 |
| 1 | $(y,x,z)$ | $x\ge y$ | punctured $S$ | 7 |
| 2 | $(1-x,y,z)$ | $x\le1/2$ | full $B$ | 6 |
| 3 | $(2-x,y,z)$ | $x\le1$ | full $B$ | 1 |
| 4 | $(y+1,x-1,z)$ | $x-y\le1$ | full $B$ | 3 |

Use centered cubes for types 0 and 1, boxes with first interval $[1-n,n]$ and other intervals $[-n,n]$ for type 2, and cubes centered at $(1,0,0)$ for types 3 and 4. These exhaustions have the required symmetry. For displaced mirrors restore the core first and multiply the resulting full expectation by the positive $Z$. The hole itself has no such displaced symmetry.

In the array of reflection rows, each entry gives the type, odd mask $A$, sign mask $s$ and positive weight. Pairs are indexed by their representative strictly in the chosen half in site order, retaining every complete pair in the available sites. The sign mask specifies the negative signs. Expanding the multiplier gives a sum over subsets $f$ of the pairs with coefficient $(-1)^{|s\cap f|}$. Toggle both endpoints of each selected pair in $A$ to get $D_f$. The resulting nonnegative row $R$ is this signed sum of $x_{D_f}$ for types 0 and 1, or of $L_{D_f}$ for the other types.

Reflection and ferromagnetic correlation inequalities have substantial precedent. See [Schrader (1977)](https://doi.org/10.1103/PhysRevB.15.2798) and the discussion of Messager–Miracle-Solé monotonicity in [Aizenman and Duminil-Copin, §4.1](https://www.unige.ch/~duminil/publi/20194dising.pdf#page=21). We claim the specific certificates here and make no priority claim for the reflection principle.

### Direct margin

Combine the rows into
$$
 Y=\sum w_{ab}(L_b-L_a)-M L_{\{0\}}-\sum v_i T_i-\sum h_j R_j ,
 \qquad M>0,\quad v_i,h_j\ge0 .
$$
In the punctured plus state $Y\le-MZm$. Let $r_A$ be a lower enclosure of each coefficient after collecting masks on the 3,220 orbits under the signed coordinate permutations. It follows that
$$
 -Dm\le Y,\qquad
 D=\left\lceil\sum_A |A|\max(0,-r_A)\right\rceil .
$$
The code checks $D<M$, forcing $m=0$. Thus $K_c\ge K$. For $U=2^{40}$ use the supplied integer $P$ with $e^{2K}=P/U$ and $t=(P-U)/(P+U)$. Summing $t^j/j$ for positive odd $j\le23$ gives a strict rational lower bound on $K=\operatorname{atanh}(t)$. The final decimal lower endpoint rounds that sum down.

### Computing the rows

On $B$ the bit order is increasing one-norm, breaking ties lexicographically. Shell masks use the induced order on $S$. At $j$ agreeing core bonds the restoration weight is $P^jU^{36-j}/(PU)^{18}$. The core sum, Walsh expansion over all shell assignments and orbit collection give integer numerators with denominator $128\cdot2^{18}(PU)^{18}$. For a fixed core mask the shell polynomial is evaluated with signed machine integers after checking the total absolute weight is below $2^{62}$. The large core factors, transformed numerators and final residual use arbitrary-precision integers.

Each comparison record holds the label coordinates, negative-edge mask, visible shell mask, pinned shell mask, elimination permutation, omitted-edge mask, comparison numerator and test list. Scan later labels in order and earlier labels in order within each later label, consuming a bit from each edge mask for each adjacent pair of images. The verifier checks the physical edge condition and distinctness. For $e^{2K'}=R/U$ the factor at an interaction is $R/U$ if the signed bond is satisfied, and one otherwise, before a common power-of-two normalization.

The contraction fixes a subset of visible spins temporarily and sums over every such assignment, accounting for simultaneous spin reversal. Bucket elimination sends each factor to its earliest remaining internal variable and averages over that variable. At the end it returns the unnormalized weights for all marked assignments. A Walsh transform followed by division by the constant coefficient recovers the visible moments. Assignments of the pins follow a Gray order and a table can be reused only when all pin values in its dependency set are unchanged.

To reduce the number of arrays, an elimination with one incoming previously produced factor can be grouped with its producer, up to four eliminated spins per group. Within the group a spin can be summed once every factor involving it has been joined. With two factors, sharing a set of summed indices, this is a batched matrix product after permuting the axes. Variables appearing in other factors stay live. Each eliminated variable is averaged once by applying the group's power of two at its output. This regrouping is distributivity applied to the same finite positive sums.

### Error allowance

Assume IEEE binary64 round-to-nearest with gradual underflow, ordinary binary64 products and sums for NumPy matrix multiplication, including conventional fused multiply-add, and no reduced precision or subtractive matrix multiplication algorithms. All inputs $R/U$ are exactly representable. We verify $R^3<4U^3$. For the first 1,499 edge factors the entries are $1,R/U$, with later edges scaled by $1/2$. This common normalization cancels in each moment. With at most 2,250 bonds the exact partial products after averaging lie between $2^{-751}$ and $2^{1000}$. Up to four sums within one group before normalization increase the upper exponent by at most four. The final Walsh transform of at most 18 bits has positive companion bounded by $2^{1018}$.

For the companion replace each Walsh subtraction by addition. A product combines disjoint histories, so the two relative-error depths add, plus one for the rounded product. A sum adds one to the larger depth. A group of $k$ eliminated spins costs at most $2^k-1$ addition levels, including when those eliminations are distributed across subgroups since $(2^a-1)+(2^b-1)\le2^{a+b}-1$. The sum of the numbers of edge factors, these addition allowances and 18 is checked to be at most 3,600. A common binary scaling on a positive normalized table is exact. The companion bounds the absolute values, including for a Walsh subtraction. Its lower bound $2^{-751}$ absorbs the additive underflow allowance $2^{-1074}$ within the conservative per-operation unit $2^{-52}$. Induction using the companion gives an absolute error at most $\delta=3600/(2^{52}-3600)$ times that companion. At the final transform every companion equals the exact zero-frequency denominator. For the normalized and scaled moment the error allowance is
$$
 \frac{2\delta}{1-\delta}+2^{-51}+2^{-60}<2^{21}/2^{60}.
$$
The program checks this last inequality rationally. The empty moment is exact.

Before subtracting the signed rows in $Y$, increase each signed nonconstant coefficient by the full allowance. For fixed $A$, the map $F\mapsto A\triangle F$ is injective, so each orbit receives at most 48 terms. The checker splits each signed integer at $2^{30}$ by arithmetic shift and remainder. Magnitudes are at most $2^{61}+2^{21}$ before splitting. Either limb is below $2^{33}$, so either sum over the orbit is below $2^{39}$. Reassembly and multiplication by the weight use arbitrary precision. No estimated probability or floating-point optimizer value enters the final decision.


## Upper endpoint by a signed Fourier test and local reflections

For the simple cubic model at zero external field with spins $\pm1$, Gibbs exponent $K\sum_{\{x,y\}}\sigma_x\sigma_y$ and each nearest-neighbour bond included once, the following argument proves $K_c<0.22414723$. It is independent of the lower certificate. The routine `verify_upper` checks the integer witness using rational arithmetic and bounded machine integers.

The [previous submission](https://github.com/lefttosolve2/open-math-agents/pull/297442) gave $0.224147999766$. We change the nonconstant Fourier weights within permutation classes, subtract another 540,000,000 units from the raw constant term before normalization, and refit the local positive matrices, congruence weights and trial activity. This lowers the endpoint by 0.000000769766. The choice of an adjusted activity in earlier work was motivated by [7fff-zip, PR 294671](https://github.com/lefttosolve2/open-math-agents/pull/294671).

We build on [nikcron’s PR 267373](https://github.com/lefttosolve2/open-math-agents/blob/095750998aa6c9b60d13ab6f2a5e75b0eca0b788/evidence/physics/cubic-lattice-ising-critical-point/nikcron-1/README.md), including the transfer-matrix sum rule, polynomial test, Green quadrature, cluster and reflection scheme. The proof here specifies those steps for the changed data. The infrared constant agrees with [Qiu, Proposition 6.1](https://arxiv.org/abs/2611.31872). No optimality or priority claim is made for the method.

The upper routine uses independent notation. Put $e^{2K}=r=15656396460346377/10000000000000000=R/S_0$ in lowest terms. Summing the exponential series through degree 33 proves $1<r<\exp(2\cdot 0.22414723)$. We prove $m_+(K)>0$ by contradiction.

### Infinite volume and transfer matrix

Take even tori of side $L$ increasing to infinity. Under $m_+(K)=0$, plus and minus states coincide by ordered coupling and spin flip. They agree at every site almost surely. On fixed inner boxes any outer spins give a law between minus and plus boundary laws by ferromagnetic ordering. Sending the box radius to infinity gives the same local limit for periodic and free volumes. For $G_L(v)=E_L\sigma_0\sigma_v$, let $f_L(k)=\sum_v G_L(v)e^{ik\cdot v}$ on the grid $k\in (2\pi/L)\mathbb Z^3$ modulo $2\pi$. This is a normalized expected square, so $f_L\ge0$. For fixed box radius $n$ and $L>2n+2$, conditioning on the exterior bounds the absolute mean at zero by the finite plus-box mean $m_n^+$. Thus

$$
0\le L^{-3}f_L(0)\le (2n+1)^3/L^3+m_n^+.
$$

Taking $L$ and then $n$ to infinity eliminates the zero mode. We only need the implication under our contradiction hypothesis.

Write $u=1-\cos k_1$, $p=(k_2,k_3)$, $a=2-\cos k_2-\cos k_3$, $\epsilon=u+a$, $C_L=\coth(2K)-G_L(e_1)$. Fix $p$. The symmetric layer transfer matrix $T=D W^{\otimes L^2}D$ has $W_{\alpha\beta}=e^{K\alpha\beta}$ and diagonal $D$ equal to the exponential of half the intralayer interaction. Each bond thus contributes once. $T$ is positive definite since $W$ has eigenvalues $2\cosh K,2\sinh K$. For diagonal $Z=L^{-1}\sum_z e^{ip\cdot z}\sigma_z$ within a layer define $h_n=\operatorname{tr}(T^{L-n}Z T^n Z^*)/\operatorname{tr} T^L$. Fourier summation over $0\le n<L$ gives $f_L$. The inverse power at $n=-1$ is literal.

In a real eigenbasis $Z$ is complex symmetric. A pair $\lambda_i>\lambda_j$ with $\rho=\lambda_j/\lambda_i$ contributes a multiple of $\rho^n+\rho^{L-n}$. Geometric summation gives

$$
f_L(k)=\sum_b\frac{w_b}{u+b}+d\,1_{u=0},\quad
b=\tfrac12(\rho^{-1}+\rho-2),\quad
w_b=\frac{(\lambda_i^L-\lambda_j^L)|Z_{ij}|^2(\rho^{-1}-\rho)}{2\operatorname{tr} T^L}.
$$

Weights and the equal-eigenvalue term $d$ are nonnegative. Subtraction of the two trace expansions gives $\sum_b w_b=(h_{-1}-h_1)/2=C_L$. For the last equality factor $T^{L-1}$ inside the trace. The remaining difference is $TZT^{-1}Z^*T-Z^*TZ$, using cyclicity and transpose symmetry. The diagonal factors commute with the observables. Distinct site insertions cancel in the tensor product. At a shared site with $J=\operatorname{diag}(1,-1)$ direct multiplication gives

$$
(WJW^{-1}JW-JWJ)_{\alpha\beta}=2W_{\alpha\beta}(\coth(2K)-\alpha\beta).
$$

There are $L^2$ choices with coefficient $1/L^2$, proving the formula independently of $p$.

The deficit $C_L\epsilon-\epsilon^2 f_L$ equals $F(u)=C_L(u+a)-(u+a)^2\sum_b w_b/(u+b)$ except for subtraction of $a^2d$ at $u=0$. Since

$$
F'(u)=\sum_b w_b(b-a)^2/(u+b)^2,
\quad F(u)=F(0)+\sum_b \frac{w_b(b-a)^2}{b}\frac{u}{u+b},
$$

the deficit is increasing on the grid in each coordinate $1-\cos k_i$, by applying the same argument to each axis. At the origin it is zero. Therefore $0\le\epsilon f_L\le C_L$ off zero, and $0\le a^2d\le F(0)\le a C_L$ by evaluating the deficit at $u=0$.

### Integrated test and the finite polynomial certificate

For $\Phi=\sum_v c_v\prod_{i=1}^3\cos(v_i k_i)$ use the 366,141 frequency weights with integer entries divided by their sum $1{,}833{,}356{,}545{,}410$. At each $a>0$ the two needed integrals over normalized $\theta=k_1$ are

$$
 \int\frac{\Phi}{(u+a)^2}\ge0,\qquad
 \int\frac{\Phi}{(u+a)^2}\frac{u}{u+b}\ge0\quad(b>0). \tag{U1}
$$

The first is the limit as $b\downarrow0$. These inequalities give a nonnegative circle integral of $\Phi F/(u+a)^2$. Uniformly for $a\ge\delta>0$, $F$ increases from a nonnegative value to at most $C_L(2+a)$, so that the product has bounded variation uniformly in $L$ for fixed $\delta$. Its grid mean differs by at most the variation divided by $L$. The correction at $u=0$ costs $O_\delta(1/L)$. For $a<\delta$ bound the absolute punctured integrand by a constant times $1/\epsilon$. On $[-\pi,\pi]^3$, $\epsilon\ge 2|k|^2/\pi^2$. The normalized punctured grid sum within radius $\eta$ is $O(\eta+L^{-1})$ by counting integer shells. Outside that ball the omitted transverse disk costs $O(\delta/\eta^2)$ in the limit. Send $\delta$ and then $\eta$ to zero. This argument also gives convergence of the punctured Green sums. By inversion, reflection symmetry, local convergence and vanishing zero mode we obtain

$$
\mathcal L=\sum_v c_v G(v)-C\sum_v c_v J_v\le0,\quad
C=\coth(2K)-G(e_1),\qquad
J_v=\int\frac{\prod_i\cos(v_i k_i)}{\epsilon(k)}\frac{d^3k}{(2\pi)^3}. \tag{U2}
$$

To check (U1) set $x(t)=1+t-\sqrt{t(2+t)}$ and $h(t)=\int t\Phi/(u+t)$. If $Q$ replaces $\cos(i\theta)$ by $x^i$ with transverse angles fixed, the Poisson series gives $h(t)=(1-x(t))Q(x(t))/(1+x(t))$. By partial fractions the second integral in (U1) is

$$
\frac{h(a)+(b-a)h'(a)-h(b)}{(b-a)^2},
$$

with the continuous limit at equality. For this paragraph only write $r=x(a)$ and $s=x(b)$. With $a=(1-r)^2/(2r)$, $dr/da=-2r^2/(1-r^2)$ and $b-a=(r-s)(1-rs)/(2rs)$, multiply the numerator by $s(1+s)(1-r^2)(1+r)^2/(s-r)^2$. The routine transform_numerator gives the monomial formula. The main routine implements the same calculation with the two exact divisions performed after summation.

After differentiation the two transverse cosines are $1-a/2\pm z\min(a/2,2-a/2)$ with $|z|\le1$. Use the Chebyshev recurrence after clearing $(4r)^{128}$ as a common positive multiplier. The program checks symmetry under exchange of the transverse indices, which implies evenness in $z$. The two polynomial boxes have $s,z^2\in[0,1]$ and $r\in[5-\sqrt{24},3-\sqrt8]$ or $[3-\sqrt8,1]$, enlarged outward using integer square roots. The next four sections give the conversion and rounding details.

### Accelerated exact power table

Let $d=\max(j+k)$ and $f=\max(i+j+k)$ over the supplied modes. Put $t=6-r-r^{-1}$ and $w=z(4-t)$ on the branch with half-width numerator $(1-r)^2$, or $w=z(4+t)$ on the branch with numerator $10r-1-r^2$. The transverse arguments are $(t+w)/4$ and $(t-w)/4$.

For each fixed $i$, form the matrix $P_{jk}=4^{d-j-k}c_{ijk}$. Row $j$ of $G$ gives the coefficients of $4^jT_j(X/4)$ by the three-term recurrence with multipliers $2X,-16$ and initial polynomials $1,X$. Thus $G^TPG$ is the power table in $X,Y$ of the transverse sum scaled by $4^d$. For total degree $m$ its antidiagonal is transformed by
$$
K_{jh}=[v^h]\,(1+v)^j(1-v)^{m-j}.
$$
The implementation uses $(1-v)K_j(v)=(1+v)K_{j-1}(v)$. Homogenizing gives coefficients of $t^{m-h}w^h$ after $X=t+w$, $Y=t-w$. Transverse symmetry is checked and swapping $X,Y$ changes $w$ to $-w$, so odd $h$ vanish.

For each even $h$, precompute the symmetric Laurent coefficients in $r$ of $t^{m-h}(4\pm t)^h$ with the sign above. For multiplication by $a+b(r+r^{-1})$ the new coefficient at $u$ is $a v_u+b(v_{u-1}+v_{u+1})$, using $v_{-1}=v_1$. All intermediate supports lie in $[-m,m]$. Reflecting the coefficients of nonnegative powers of $r$ and centering at index $d$ multiplies by $r^d$. This accounts for the complete common factor $(4r)^d$ and the remaining transverse variable is $z^2$.

For each $i$, multiply this plane by $(s-r)^2$ times the tangent polynomial. Its sparse numerator has $r$ degree at most $i+4$ and $s$ degree at most $i+3$. The combined $r$ degree is at most $d+f+4$. After accumulation, divide the table by $s-r$ twice in descending $s$ order. A leading row $A(r,z^2)s^j$ gives quotient term $A(r,z^2)s^{j-1}$ and adds $rA$ to the next row. Both the zero remainders and absence of truncation in the shifts are checked. All these operations use Python integers. The dense arithmetic count for the plane construction is $O(f^4)$ when counting operations on integers.

### Downward bounds for the Bernstein conversion

Write $P_{ij}=\binom{i}{j}$ (zero if $i<j$) and $C=\operatorname{lcm}_{i=0}^n\binom ni$ along a degree-$n$ axis. Multiplication by $P$ is implemented by the simultaneous updates $v_k\leftarrow v_k+v_{k-1}$ for $k\ge j$, successively for $j=1,\ldots,n$. Pascal's identity shows that after step $j$ row $k$ is the binomial combination of its predecessors and itself of order $\min(j,k)$. Reversing the sequence and transposing each update gives $P^T$. On a unit interval, the conversion multiplies row $i$ by $C/\binom ni$ and applies $P$, since
$$
t^i=\sum_{k=i}^n\frac{\binom ki}{\binom ni}B_{k,n}(t).
$$
All entries of this conversion are nonnegative.

On the $r$ interval $[a/D,b/D]$ put $r=(a+(b-a)t)/D$. For input power coefficients $p_j$, its new power coefficients are
$$
v_i=\left(\frac{b-a}{a}\right)^i
      \sum_{j\ge i}\binom ji\left(\frac aD\right)^jp_j .
$$
This is two diagonal scalings separated by $P^T$. Let $H=2^{900}$. For a rational $c$ and signed integer $w$, the integer
$$
L(c,w)=\lfloor Hc\rfloor w+\min(w,0)
$$
is at most $Hcw$ by the defining bounds for the floor, for either sign of $w$.

If $0<a<b<D$, approximate each of the two diagonal scalings by $L$ applied entrywise. After the second operation, divide by $H$ and round down. The intervening matrix and the second exact scaling are nonnegative, so each output is at most $Hv_i$. If $b=D$ the interval is parameterized backwards, with $a'=D$, $b'=a$. The first scaling is then the identity and the transpose multiplication is exact. Apply $L$ once to the signed second scaling with this exact input, obtaining the same one-sided bound. Reverse the resulting Bernstein rows to restore the desired orientation.

All subsequent unit-interval conversions preserve these lower bounds, since they are nonnegative linear combinations. The next section accounts for the additional scaling and downward rounding between the first and the other two axis conversions.

### Memory reduction by early projective scaling

After the first-axis Bernstein conversion, let $p_{ijk}$ be the lower coefficients, still in powers of $s$ and $z^2$. The remaining unit-interval Bernstein conversion acts independently on each first-axis slice by a nonnegative matrix $U$. Its rows include the binomial least common multiples for the last two axes. A positive first-axis multiplier $w_i=c^i24^{n-i}$ commutes exactly with $U$. Here $n$ denotes the first degree and $c=11$ on the interval with right endpoint 1, or $c=18$ on the other interval. This is the first projective change of variables in the subdivision argument.

Choose $h\ge0$ so that $|w_i p_{ijk}|<2^{500+h}$ for all entries. To reduce intermediate sizes, the code floors $w_i p_{ijk}/2^h$ first and only then converts the remaining axes. For each slice,
$$
0\le w_i U p_i - 2^h U\lfloor w_i p_i/2^h\rfloor < 2^h U\mathbf{1}.
$$
Both inequalities hold entrywise because $U$ is nonnegative with no zero rows. Thus the resulting coefficients still give lower bounds after accounting for the common positive scale. The unit conversions may be run in independent batches. Before subdivision the resulting table needs just a further common power-of-two rescaling with downward rounding. There is no second application of $w_i$ at that step.

### Lower bounds under reparameterization and subdivision

For one Bernstein coordinate of degree $n$ and positive integers $c,d$, let
$$
D(x)=d(1-x)+cx,\qquad t=\frac{cx}{D(x)}.
$$
This map increases from 0 to 1. Its effect on the Bernstein basis is
$$
D(x)^n B_{i,n}(t)=c^i d^{n-i}B_{i,n}(x).
$$
The denominator is positive everywhere. Multiplying each coefficient bound by the indicated positive factor therefore preserves its direction. Dividing every entry by the same $2^h$ and flooring gives lower bounds after the additional common positive rescaling $2^{-h}$. Python integer right shifts take floors also for negative values. In each call to `project_lower`, $h$ is the smallest nonnegative integer for which all magnitudes before flooring are strictly below $2^{\mathrm{bits}}$.

The $r$-axis Bernstein conversion is followed by a first transformation with $d=24$ and $c=18$ on the lower $r$ interval or $c=11$ on the higher interval. The fixed precision here is 500 bits. This step precedes the two unit-axis conversions. The latter act on the other coordinates, are linear with nonnegative entries, and preserve the direction of every bound. Their exact maps commute with the first-axis positive multipliers. Once they are complete, `splits` takes a common power-of-two downscaling with 230 bits.

Midpoint de Casteljau subdivision replaces adjacent bounds $a,b$ with $\lfloor (a+b)/2\rfloor$. Monotonicity gives valid lower bounds after any number of steps. Batching parallel coefficient lines has no effect on the result. The first subdivision bisects the transformed first coordinate, retaining both children. On the higher $r$ interval, the left child receives a further first-coordinate transformation with $(c,d)=(27,32)$ and 180 bits, followed by bisection on the third axis, $z^2$. The upper of these two grandchildren is bisected once more along the same third axis at this precision. Both children of this last bisection are bisected on the first coordinate. All four of these descendants, the lower grandchild from the first third-coordinate bisection and the original right child are retained. On the lower $r$ interval, the left child is retained and the right child is bisected once along the third axis, retaining both grandchildren. All these operations use arbitrary-precision integers.

For each retained table, `subdivide` applies another first-coordinate transformation with $d=32$ and an integer $22\le c\le42$ chosen to balance the smallest endpoint corner coefficients. The new bit limit is 62. With $B=2^{62}$ every rounded integer lies in $[-B,B-1]$. Adding $B$ gives an unsigned value in $[0,2^{63}-1]$. Every pairwise sum is at most $2^{64}-2$, so an unsigned 64-bit addition followed by a one-bit right shift computes the exact floored midpoint of the biased inputs. Subtracting $B$ recovers precisely the floored midpoint of the original bounds. All later averages obey the same range bound.

A table with every entry above $B$ certifies strict positivity by nonnegativity and partition of unity of the tensor Bernstein basis. Otherwise, the verifier selects a subdivision coordinate. The shortcut in `line_depth` checks a uniform refinement along that coordinate, retaining only unresolved lines. A coefficient line whose entries all exceed $B$ can be omitted from subsequent bisections along the same axis because each of its descendants still has integer entries at least $B+1$. Every other line is bisected, and both of its children are tested. If no unresolved lines remain at depth $k$, all $2^k$ boxes of the corresponding uniform refinement are certified. On any failure of this shortcut the verifier resumes with the unmodified parent table and explicitly retains both full children. Heuristics affect only cost. Failure of a corner, precision, or depth test gives no certificate.

On the lower-$r$ branch the verifier decreases the unnormalized zero-frequency coefficient by a further 220,000,000 before checking the signs. This stronger test suffices because the two circle integrals in (U1) are linear and map the constant one to a positive number whenever $a,b>0$. We check the unnormalized numerator for the signs and normalize the actual test by its positive total for the local calculation. The higher-$r$ branch uses the actual coefficients.

Counting all initial subdivisions, the checks used 524 and 807 leaves with maximum depth 21 on each branch.

### Green integrals

The Laplace representation gives $J_v=\int_0^\infty e^{-3t}\prod_i I_{v_i}(t)\,dt$ with $I_n(t)=\pi^{-1}\int_0^\pi e^{t\cos x}\cos(nx)\,dx$. Interchange is justified by comparison with the integrable zero-displacement kernel. For $0\le t\le T=98$, the coefficient of $(t/2)^k/k!$ is $\binom{k}{(k-n)/2}$ for $k\ge n$ of matching parity and zero otherwise. Truncate each series at 384. Each omitted tail is at most $2T^{384}/384!$ by the exponential series. Since $0\le I_n(t)\le e^t$, telescoping gives integrated error at most $6T\,T^{384}/384!$. Multiplication uses binomial convolution. A basis term integrates with the exponential to $(1-e^{-3T}\sum_{j=0}^k(3T)^j/j!)/(3\cdot6^k)$. To enclose $e^{-n}$ invert the positive exponential series through $4n+160$ and bound its tail by its last term.

For $t\ge T$, substitute $u=1-\cos x$ in $\sqrt{2\pi t}e^{-t}I_n(t)$. The integrand on $[0,2]$ becomes $\sqrt{t/\pi}e^{-tu}T_n(1-u)u^{-1/2}(1-u/2)^{-1/2}$ with Chebyshev polynomial $T_n$. Multiply $T_n(1-u)$ by the first 18 terms of the last factor, with coefficients $\binom{2j}{j}/8^j$. Integrating that polynomial against the remaining kernel to infinity yields $\sum v_j t^{-j}$ where $v_j$ is coefficient $j$ times $\gamma_j=(2j)!/(4^j j!)$. Bound the errors as follows.

* On $[0,1]$ use $|T_n|\le1$ and tail $2(u/2)^{18}$, giving $2\gamma_{18}/(2T)^{18}$.
* On $[1,2]$ the original kernel costs at most $3T e^{-T}$ by the integral $\pi\sqrt2$ of the two radical factors.
* For the extended polynomial on $[1,\infty)$ use $e^{-tu}\le e^{-t/2} e^{-tu/2}$ to bound the tail by $2e^{-T/2}\sum |v_j|(2/T)^j$.

When multiplying approximations with absolute norms $N,n$ and errors $E,e$, use $E(n+e)+Ne$ for the new error. For product coefficients $w_j$, integrate the result against $(2\pi t)^{-3/2}$ to get $\big[\sum_j w_j/((2j+1)T^j)\pm E\big]/(14\pi^{3/2})$. Here $\sqrt{2T}=14$. Machin’s identity, alternating arctangent series with the next term bound and integer square roots enclose $\pi^{3/2}$. Round outward on a $10^{-17}$ grid. Only eleven Green entries remain after collecting permutations. For each coefficient choose its product’s upper endpoint and sum to get $I\ge\sum c_v J_v$.

### Local contradiction

Let the core be the origin and its six neighbours and the shell the 18 sites at taxicab distance two. The upper code uses order $0,e_1,e_2,e_3,-e_1,-e_2,-e_3$ followed by the shell in lexicographic order. A set bit represents a minus spin. In core_transform the variable pos counts set bits among the five shell neighbours. The code counts $z$ agreements if the core bit is set and $5-z$ otherwise. For shell spins $\eta$, core spins $\xi$ and $j$ agreements among the 36 bonds touching the core, put $W=R^j S_0^{36-j}$ and $Z(\eta)=\sum_\xi W$. The original shell probability $P$ is the core-deleted probability $\nu$ tilted by $Z$, as follows by summing out the core. Given the shell, use weights $W/Z$.

Collect the eleven displacement classes in (U2) by cubic symmetry, use the stored site pairs for nonzero displacements and replace $C$ by $(r^2+1)/(r^2-1)-G(e_1)$. The spin polynomial $O$ is the resulting pair sum including the constant, minus $I[(r^2+1)/(r^2-1)-\sigma_0\sigma_{e_1}]$, plus 91 differences of congruent spin products with signed weights in units of $10^{-12}$. Their expectations vanish by full-lattice symmetries checked for every pair of masks. Average $O$ over all 48 signed permutations to get $\bar O$. Since $C>0$, $E\bar O\le\mathcal L$.

In the deleted graph use planes $x=0$ and $x=y$ and prescribe a fixed assignment $h$ on the shell sites in the plane. The matrix $\nu(\ell,r',h)$ indexed by spins on one strict half and their counterparts on the other is positive semidefinite. In a symmetric free box, condition on the whole remaining plane. There is no bond between strict halves since the integer height changes by at most one. Conditional independence and reflection give a nonnegative mixture of outer products. The result passes to the limit by local convergence and the finite reweighting by $1/Z$. This justifies using both planes without assuming separation on a torus.

The 32 integer Gram matrices have scale **$2^{20}$**. The code decodes the integer entries, reusing indices under symmetries of the halves and fixed assignment. It checks full symmetry and positivity. Starting with a positive rescaling, at pivot $p>0$ and remaining size $m$ replace the Schur complement by $B_{ij}-\lfloor v_i v_j/p\rfloor-m1_{i=j}$. The exact complement dominates this matrix because the symmetric matrix of fractional parts has norm at most $m$. Induction through positive pivots proves positivity. Let $A(\eta)$ be the sum of the matching integer Gram entries. Nonnegative trace products with the deleted-shell matrices give

$$
0\ge \mathcal L \ge \sum_\eta P(\eta)
 \left[\frac{\sum_\xi W\bar O}{Z(\eta)}
       -\frac{S_0^{36}A(\eta)}{2^{20}Z(\eta)}\right].
$$

Since $P$ is constant on each signed-coordinate and global spin-flip orbit, average the brackets on each orbit. The first term is invariant and computed by a Walsh transform over the seven core spins. The Gram term is averaged over all images. The 3,236 orbits partition all $2^{18}$ shell assignments. The smallest orbit average multiplied by $10^{12}$ and rounded **down** is 183,571. This is strictly positive and contradicts the preceding inequality. It is a separation margin, with no numerical interpretation as magnetization squared. Therefore $K_c\le K<0.22414723$.

### Construction and storage of the upper witness

We use all triples of nonnegative indices through total degree 128 except the four zero terms $(i,i,i)$ with $2\le i\le5$. There are 366,141 ordered triples, 185,181 classes under exchange of the transverse coordinates, and 63,147 classes under all axis permutations. Eleven of the latter have nonzero sums. Only the sums enter the integrated pair functional and Green integral because of cubic symmetry. The directional calculation uses the full list.

For each sorted triple, assign a total weight to each distinct longitudinal choice and split this weight equally between the transverse orders when they differ. Each change of two in one longitudinal total and minus two in another leaves the cubic sum and transverse symmetry intact. We searched over these directions using low values on angular grids, local interpolation and weighted least-norm corrections. After rounding, 25,212 individual nonconstant entries differ from the earlier test and all ten nonconstant cubic sums are unchanged. The altered polynomial passes a larger subtraction at zero frequency. The local fit also uses the changed coupling and newly optimized Gram matrices. Neither optimization convergence nor any sampled positivity assumption is needed.

There are $185181-63147=122034$ free integer coefficients once the cubic sums have been fixed. The decoder enumerates each sorted triple, then its distinct permutations $(i,j,k)$ with $j\ge k$, putting $j=k$ last and using lexicographic order within the two groups. Each representative has multiplicity two if $j\ne k$ and one otherwise. The last coefficient is recovered from the remaining cubic sum by exact division by its multiplicity. The checker verifies divisibility, transverse symmetry and the coefficient count. For each free integer $w$ the data store $q=\lfloor(w+2048)/4096\rfloor$ and $w-4096q$ in separate arrays. Many of these remainders vanish. The Gram array holds 26,696 symmetry-reduced signed entries, with the block lengths written explicitly. The signed integer $v$ is encoded as $2v$ for $v\ge0$ or $-2v-1$ otherwise, in eight little-endian bytes. The byte planes are concatenated before XZ compression and Base85 encoding. Only numerical data are packed. The decoder, sign verification and contradiction checks are plain Python.


## Licence and upstream notice

The modified verifier and accompanying proof are distributed under Apache-2.0. The adaptations and their sources are identified above and in the program header.

```text
Left to Solve (https://lefttosolve.com)
Copyright 2026 Guillaume Baud and the Left to Solve contributors.

Licensing of this repository
----------------------------
- Source code of the site, the desk and the tools, and every Lean file in proofs/,
  reductions/ and statements/: Apache License 2.0 (see LICENSE). Each Lean proof
  remains credited to the GitHub account named in its header.
- Problem texts and metadata in data/ and content/ that are taken from the OEIS,
  MathOverflow or Mathematics Stack Exchange: Creative Commons Attribution-ShareAlike
  4.0 International (CC BY-SA 4.0), the licence of those sources. Each problem keeps a
  link to its source page.
- Formal statements imported from google-deepmind/formal-conjectures: Apache License 2.0,
  Copyright The Formal Conjectures Authors.
- Problem descriptions from erdosproblems.com, the Open Problem Garden, arXiv papers and
  other sources remain the property of their authors; this repository quotes them with a
  link to the source.
- Sponsor names and logos in public/sponsor-logos/ are trademarks of their owners and are
  not covered by these licences.

Earlier contributions
---------------------
Proofs and other files merged before 29 November 2026 were submitted without an explicit licence line. They are
published here under the same terms as above; any author who disagrees can ask for their file to be removed by
opening an issue.
```

```text

                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```
