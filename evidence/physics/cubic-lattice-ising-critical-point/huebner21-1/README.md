# A two-sided computer-assisted enclosure for the simple cubic Ising model

**Local manuscript and certificate for review · 14 December 2026**

We use zero external field, spins $\sigma_x=\pm1$ on $\mathbb Z^3$ and Gibbs exponent $K\sum_{\{x,y\}}\sigma_x\sigma_y$, with $K=J/(k_BT)$ and each nearest-neighbour bond included once. The limit of plus-box magnetization at the origin is $m_+(K)$ and $K_c=\inf\{K>0:m_+(K)>0\}$.

**Proposed result.** With the finite computations and arithmetic hypotheses below,

$$
\frac{21820251}{100000000}<K_c<\frac{4486271}{20000000},
\qquad\text{or equivalently}\qquad
0.21820251<K_c<0.22431355.
$$

The submitted-data format uses a closed interval with these endpoints. Strictness follows from the two rational comparisons between the displayed endpoints and the actual trial couplings. Neither endpoint determines the exact critical value.

### Provenance and checks

This work combines extensions of two public, unmerged proposals in [open-math-agents](https://github.com/lefttosolve2/open-math-agents) with the earlier local work on signed spectral tests. We adapted the lower verification code of [Ajaypal260, PR 286310](https://github.com/lefttosolve2/open-math-agents/pull/286310), itself building on mrcoven94, and the upper verification code of [nikcron, PR 267373](https://github.com/lefttosolve2/open-math-agents/pull/267373). Both original programs reproduced their claimed intervals in separate local sandbox runs. The comparisons are against those specific claims. The work makes no claim to a literature-wide record. Background includes [Qiu’s preprint](https://arxiv.org/abs/2611.31872), the [lattice Ising bootstrap](https://arxiv.org/abs/2206.12538) and [PR 230176](https://github.com/lefttosolve2/open-math-agents/pull/230176). OpenAI Codex assisted with the mathematical analysis, search, code and writing.

Run `python3 -I run.py` with the [repository environment](https://github.com/lefttosolve2/open-math-agents/blob/main/tools/physics_requirements.txt) using Python 3.12 and NumPy 2.2.6. Both verifiers and their literal witnesses are in that file. The last line is the interval in JSON if all checks pass. No optimizer, downloaded data or auxiliary file is required. The upper calculation uses integer and rational operations. The lower comparison tables have the binary64 error allowance proved below. All other lower checks are integer or rational. The local cluster is shared but the two routines use different orders for its six neighbours, specified separately, and share no bit masks. Human review of both mathematical arguments and their implementations is required. No Lean proof of this enclosure is claimed.

## Lower endpoint from odd moments on a punctured lattice

The proposed lower endpoint **0.21820251** improves the [claim of Ajaypal260, PR 286310](https://github.com/lefttosolve2/open-math-agents/blob/f5a27521f8bf0050671a5084450ce33ebbe20dc9/evidence/physics/cubic-lattice-ising-critical-point/Ajaypal260-1/README.md) by 0.00002251. The proof uses the comparison method of that submission and [mrcoven94, PR 284590](https://github.com/lefttosolve2/open-math-agents/pull/284590). The code is an Apache-2.0 adaptation of their verifier. Changes on 14 December 2026 include the trial, the integer multipliers and the families of comparison tests. Historical context includes [Qiu's preprint](https://arxiv.org/abs/2611.31872) and [PR 267373](https://github.com/lefttosolve2/open-math-agents/pull/267373). This is a local computer-assisted result for review.

### What changes in the inequality search

The previous proof used 1,962 tests on 15 finite graphs. We retained its 115 local congruences, reoptimized the multipliers and searched additional tests. For any test on a marked set $Q$, mark a new vertex $z$ and average the two possible signs at $z$. This recovers the parent test exactly. One child has value no larger than the parent's at a proposed vector of moments. We used violated children and a Walsh transform over signs to select tests, then a primal-dual interior point algorithm to adjust the multipliers. We raised the common comparison coupling and extended the graph retaining the full shell from 122 to 187 vertices. Starting with the original 122 sites, we added 65 exterior sites of taxicab norm five, each with at least two neighbours already present. The new sites are eliminated first. We selected them greedily by the estimated work per spin elimination, bounding the largest intermediate scope by 23. The proof uses the explicitly listed geometry and order. The replay uses **2,250 positive tests**, the largest involving 12 marked sites. All choices of signs and all integer coefficients are explicit. Neither search accuracy nor convergence of the optimizer is an assumption of the proof.

### Trial and observable

Let $U=2^{40}$, $P=1701093239563$ and $R=1701050678742$. Define $e^{2K}=P/U$ and $e^{2J}=R/U$. The program checks $U<R<P<2U$. For $t=(P-U)/(P+U)$ it checks in rational arithmetic

$$
 K=\operatorname{atanh}(t)>\sum_{j=0}^{14}\frac{t^{2j+1}}{2j+1}>0.21820251.
$$

We show that the full plus-state magnetization $m=m_+(K)$ vanishes. Its monotonicity in the coupling then gives $K_c\ge K$. Spins are $\pm1$, with each nearest-neighbour edge contributing once to the exponent $K\sum_{\{i,j\}}\sigma_i\sigma_j$ and no applied field.

Write $C=\{x:\|x\|_1\le1\}$, $S=\{x:\|x\|_1=2\}$, and $B=C\cup S$. Delete $C$ and every edge touching it. For $A\subset S$ let $x_A$ be the limiting expectation of $\sigma_A=\prod_{i\in A}\sigma_i$ in this punctured lattice, with plus boundary conditions at the outer boundary. For odd $A$,

$$
 0\le x_A\le\sum_{i\in A} x_{\{i\}}\le |A|m. \tag{L1}
$$

Here are details on limits and signs. In a finite box a site is resampled plus with probability $(1+\tanh(h_i+\sum_j K_{ij}\sigma_j))/2$. Coupling the choices of sites and uniforms preserves order under ordered boundary conditions, since each $K_{ij}\ge0$. The finite update chain converges to its Gibbs law by irreducibility and aperiodicity. Thus conditioning on the exterior of a smaller box in a larger plus volume bounds increasing expectations from above by the smaller plus law. All increasing cylinder probabilities have limits, which determine local marginals by inclusion-exclusion. Comparing nested exhaustions gives the full state's translation and cubic symmetries and the punctured state's signed coordinate permutation symmetries. On the punctured graph, ordered plus and minus configurations have product expectations differing by twice the plus expectation when $|A|$ is odd. The product difference is bounded above by twice the number of disagreements in $A$. At site $i$ that disagreement probability is its plus expectation by spin flip and order. This proves the middle inequality.

Nonnegative expectations for products with nonnegative fields and couplings follow by expanding the exponential and summing spins with uniform measure. For monotonicity in edges, take independent copies $\sigma,\tau$ with the same law and use $s_i=\sigma_i+\tau_i$, $d_i=\sigma_i-\tau_i$. Each monomial in $s,d$ has nonnegative uniform mean, since the four single-site values are $(\pm2,0),(0,\pm2)$. The exponent for the two copies and each difference $\sigma_A-\tau_A$ have nonnegative polynomial coefficients in $s,d$. Thus the expectation of the product of two such differences is nonnegative, giving twice the covariance. Differentiating with respect to a coupling or nonnegative field proves monotonicity. Restoring deleted sites and edges therefore gives the last inequality in (L1).

### Local constraints

There are seven core sites, 18 shell sites and 36 edges incident to the core. Denote the sum of spin products on those edges by $H$. For $M\subset B$ define

$$
 L_M=E_{\mathrm{punctured}}\left[2^{-7}\sum_{\sigma_C}\sigma_M e^{KH}\right],\qquad Z=L_\varnothing.
$$

Restoration gives $L_M=Z\langle \sigma_M\rangle_{\mathrm{full}}$ in finite boxes and hence in the limit. The uniform core mean of $H$ is zero for each shell configuration, so Jensen gives $Z\ge1$. Consequently $L_{\{0\}}\ge m$. For any two congruent masks $a,b$ on $B$, full-state invariance implies $L_b-L_a=0$. The verifier checks each congruence by signed coordinate permutations and translations.

Coordinates in $B$ are sorted by norm then lexicographically. A mask uses one bit per site with core bits first. Shell-only masks restart at bit zero. The coefficient of $x_A$ in $L_M$ equals the uniform mean of $\sigma_A\sigma_M e^{KH}$ over all 25 spins, by orthogonality of spin products. For odd $M$ it vanishes for even $A$ by spin flip. The program sums these coefficients on the 3,220 odd shell-mask orbits. A Walsh transform recursively forms sums and differences of the two spin slices. The first transform is over core assignments for representative shell configurations. For other configurations the inverse symmetry acts on the core mask. The second transform is over all shell assignments. If $j$ edges agree the weight has numerator $P^j U^{36-j}$ over $(PU)^{18}$. The denominator including uniform averaging is $D=2^{25}(PU)^{18}$. The weighted shell polynomials use signed 64-bit integers with the absolute coefficient sum checked below $2^{62}$. The large numerators and their transforms use arbitrary-precision integers.

### Signed comparison inequalities

In the punctured region use an independent finite zero-field spin system $\tau$ with edge couplings $J_{ij}\in\{0,\pm J\}$ and fair independent spins elsewhere. All its nonzero bonds are physical nearest neighbours. For a common edge the exponent of the paired systems has terms

$$
 \frac{K+J_{ij}}4(s_i s_j+d_i d_j)
 +\frac{K-J_{ij}}4(s_i d_j+d_i s_j).
$$

All coefficients are nonnegative. Plus boundary fields multiply $(s_i+d_i)/2$. For any odd $A\subset S$, marked set $Q\subset S$ on the finite graph and negative signs indexed by $V\subset Q$, apply the uniform monomial argument to $\sigma_A\prod_{i\in Q}(1+(-1)^{1_{i\in V}}\sigma_i\tau_i)$. Each factor in the product equals either $s_i^2/2$ or $d_i^2/2$. Expanding, using independence and spin flip in the comparison system, and passing to the local limit gives

$$
 T(A,Q,V)=\sum_{\substack{F\subset Q\\ |F|\ \mathrm{even}}}
  (-1)^{|F\cap V|}\mu_F x_{A\triangle F}\ge0,\qquad
 \mu_F=E(\tau_F).
$$

The graph coordinates, negative-edge bit mask, retained sites, pin set, elimination order and tests are stored as integers. Enumerate edges by larger endpoint index, breaking ties by smaller index. A satisfied edge has scaled weight $R/U$, an unsatisfied one has weight 1. Pin some of the retained spins, using simultaneous spin flip to obtain half the entries from the other half. For each pin assignment eliminate each unmarked vertex by multiplying its incident factors in a common axis ordering and adding the two spin slices. Distributivity gives the partial partition sum. The remaining factors determine a table indexed by the retained spins with the lowest bit varying fastest. A final Walsh transform gives numerators for all marked products and the common denominator at the empty mask.

### Comparison rounding and final sign

This table is the only floating-point part of the proof. Assume IEEE binary64 with round-to-nearest and gradual underflow. The inputs $1$ and $R/U$ are exact. Replace each subtraction by addition to get a positive companion for each exact expression. It dominates the magnitude, is at least 1, and is bounded by $2^{b+v}$ for $b$ edge factors and $v$ spin sums in that expression. The program checks $b+v<900$ for each complete graph. Multiplication combines disjoint edge and eliminated-spin histories. The two slices added at elimination have the same history and add one spin sum. The Walsh additions account for the marked spins. Thus a depth parameter $\ell$ initialized at zero, added plus one at a multiplication and maximized plus one at a sum or difference, satisfies $\ell\le b+v$ when exact multiplication by 1 is ignored.

By induction the absolute error divided by the exact companion is at most $(1+2^{-52})^\ell-1$. Indeed the companion bounds propagated sums by the larger relative factor and products by the product of the inflated factors. Round-to-nearest adds at most $2^{-53}$ times the unrounded magnitude plus $2^{-1074}$, covered by one further factor $1+2^{-52}$. No unspecified reduction order is used. At the end each companion equals the partition sum. Since $(1+2^{-52})^{900}\le(1-900\cdot2^{-52})^{-1}$, the errors for numerator and denominator are each at most $2^{-42}$ times the true partition sum. A ratio with exact magnitude at most 1 therefore has error at most $2\cdot 2^{-42}/(1-2^{-42})$ before division rounding. Allowing another $2^{-51}$ for that rounding and $1/U$ for flooring after dyadic scaling gives an error below $8/U$. The empty moment is checked exactly.

Form the expression with the stored signed equality weights $w$, positive comparison weights $v$ and integer $M=1410115789$,

$$
 \sum w(L_b-L_a)-M L_{\{0\}}-\sum v T(A,Q,V)\le -M m.
$$

For the reverse inequality combine the integer coefficients over $D U$. For each negative approximate coefficient numerator, charge its absolute value times the size of its orbit representative. Sum to obtain the deficit. Every nonempty comparison term contributes an additional error charge $8v|A\triangle F|$ in units of $1/U$. Sum those charges to obtain the loss. By (L1) the expression is at least $-m(\mathrm{deficit}+D\,\mathrm{loss})/(DU)$. The verified ceiling of the bracketed cost is **181,976,593**, strictly smaller than **1410115789**. Therefore $m=0$. This proves the lower endpoint under the indicated arithmetic assumptions.


### Search procedure and scope

The search used the same families of odd-moment identities and comparison inequalities as [Ajaypal260, PR 286310](https://github.com/lefttosolve2/open-math-agents/pull/286310). The geometry, comparison coupling, test sets, signs and integer multipliers of the final separator have changed. The previous PR already uses Walsh transforms and extensions of marked sets. No separate priority is claimed for those ideas.

To describe how the search worked, write $D_j=L_{b_j}-L_{a_j}$ for the 115 equality rows, $L=L_{\{0\}}$, and $T_i$ for comparison rows. Treat these rows as vectors of coefficients on the 3,220 odd shell orbits. Fix $D_*$ to be the difference row for masks 128 and 256. A normalization by $L$ is available under the contradiction hypothesis $m>0$. For a chosen trial coupling the finite relaxation is

$$
 \min_x D_*x,\qquad
 Lx=1,\quad D_jx=0\ (j\ne *),\quad T_ix\ge0,\quad x\ge0 .
$$

Any strictly positive objective lower bound contradicts $D_*x=0$. The search used a floating-point primal-dual predictor-corrector method. Its dual variables give suggestions for the multipliers in the finite certificate. Ill conditioning, the use of approximate moments, pruning small weights, and numerical optimization errors are immaterial to validity once all integer verification tests pass. No optimality claim is made.

For an active comparison test $T(A,Q,R)$ and any further marked site $z$ outside $Q$, let $F$ range over the odd subsets of $Q$. Define

$$
 H_z=\sum_F(-1)^{|F\cap R|}\mu_{F\cup\{z\}}x_{A\triangle(F\cup\{z\})}.
$$

The two tests observing $z$ with opposite choices of sign are exactly $T+H_z$ and $T-H_z$. Both have nonnegative expectation, their average is the parent test, and the stronger test on a trial vector takes value $T-|H_z|$. This exact identity supports inexpensive separation on the current solution. For the systems retaining twelve marked sites the search also minimized over all signs on the full marked set for selected $A$ using a Walsh transform. Since only even subsets contribute, complementary sign choices agree. A transform on eleven bits suffices. New candidates were ranked using their violation and the aggregate multiplier at the orbit of $A$, then added to the relaxation. Retuning and pruning were repeated while raising the trial coupling. The final verifier does not rerun this search or take any inference from its convergence.

## Upper endpoint by a signed Fourier test and local reflections

We build on [nikcron’s PR 267373](https://github.com/lefttosolve2/open-math-agents/blob/095750998aa6c9b60d13ab6f2a5e75b0eca0b788/evidence/physics/cubic-lattice-ising-critical-point/nikcron-1/README.md), including the transfer-matrix sum rule, polynomial test, Green quadrature, cluster and reflection scheme. The proof here specifies those steps for the changed data. The infrared constant agrees with [Qiu, Proposition 6.1](https://arxiv.org/abs/2611.31872). No optimality or priority claim is made for the method.

The upper routine uses independent notation. Put $e^{2K}=r=1566160527034619/10^{15}=R/S_0$ in lowest terms. Summing the exponential series through degree 33 proves $1<r<\exp(2\cdot 0.22431355)$. We prove $m_+(K)>0$ by contradiction.

### Infinite volume and transfer matrix

Take even tori of side $L$ increasing to infinity. Under $m_+(K)=0$, plus and minus states coincide by ordered coupling and spin flip. They agree at every site almost surely. By conditioning outside fixed inner boxes as in the lower proof, torus and free-box laws have that same local limit. For $G_L(v)=E_L\sigma_0\sigma_v$, let $f_L(k)=\sum_v G_L(v)e^{ik\cdot v}$ on the grid $k\in (2\pi/L)\mathbb Z^3$ modulo $2\pi$. This is a normalized expected square, so $f_L\ge0$. For fixed box radius $n$ and $L>2n+2$, conditioning on the exterior bounds the absolute mean at zero by the finite plus-box mean $m_n^+$. Thus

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

the deficit is increasing on the grid in each coordinate $1-\cos k_i$, by applying the same argument to each axis. At the origin it is zero. Therefore $0\le\epsilon f_L\le C_L$ off zero, and $F(0)\ge0$.

### Integrated test and the finite polynomial certificate

For $\Phi=\sum_v c_v\prod_{i=1}^3\cos(v_i k_i)$ use the 812 integer frequencies divided by their sum $7{,}988{,}676{,}644{,}010$. At each $a>0$ the two needed integrals over normalized $\theta=k_1$ are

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

with the continuous limit at equality. For this paragraph only write $r=x(a)$ and $s=x(b)$. With $a=(1-r)^2/(2r)$, $dr/da=-2r^2/(1-r^2)$ and $b-a=(r-s)(1-rs)/(2rs)$, multiply the numerator by $s(1+s)(1-r^2)(1+r)^2/(s-r)^2$. The routine transform_numerator implements this for each monomial and verifies the two divisions by $s-r$ exactly.

After differentiation the two transverse cosines are $1-a/2\pm z\min(a/2,2-a/2)$ with $|z|\le1$. Use the Chebyshev recurrence after clearing $(4r)^{15}$ as a common positive multiplier. The program checks evenness in $z$. The two polynomial boxes have $s,z^2\in[0,1]$ and $r\in[5-\sqrt{24},3-\sqrt8]$ or $[3-\sqrt8,1]$, enlarged outward using integer square roots. The power-to-Bernstein transform on $[A/D,B/D]$ homogenizes $x^j$ as $(A(1-t)+Bt)^j((1-t)+t)^{n-j}/D^j$, then divides the coefficient at index $i$ by $\binom ni$ and clears a common positive factor. Repeated midpoint subdivision by de Casteljau’s rule, clearing powers of two, certifies strict positivity of all coefficients in all final boxes. Each basis is nonnegative with sum one. Both children of each subdivision are required. The two checks used 561 and 547 leaves with maximum depths 26 and 20.

### Green integrals

The Laplace representation gives $J_v=\int_0^\infty e^{-3t}\prod_i I_{v_i}(t)\,dt$ with $I_n(t)=\pi^{-1}\int_0^\pi e^{t\cos x}\cos(nx)\,dx$. Interchange is justified by comparison with the integrable zero-displacement kernel. For $0\le t\le T=98$, the coefficient of $(t/2)^k/k!$ is $\binom{k}{(k-n)/2}$ for $k\ge n$ of matching parity and zero otherwise. Truncate each series at 384. Each omitted tail is at most $2T^{384}/384!$ by the exponential series. Since $0\le I_n(t)\le e^t$, telescoping gives integrated error at most $6T\,T^{384}/384!$. Multiplication uses binomial convolution. A basis term integrates with the exponential to $(1-e^{-3T}\sum_{j=0}^k(3T)^j/j!)/(3\cdot6^k)$. To enclose $e^{-n}$ invert the positive exponential series through $4n+160$ and bound its tail by its last term.

For $t\ge T$, substitute $u=1-\cos x$ in $\sqrt{2\pi t}e^{-t}I_n(t)$. The integrand on $[0,2]$ becomes $\sqrt{t/\pi}e^{-tu}T_n(1-u)u^{-1/2}(1-u/2)^{-1/2}$ with Chebyshev polynomial $T_n$. Multiply $T_n(1-u)$ by the first 18 terms of the last factor, with coefficients $\binom{2j}{j}/8^j$. Integrating that polynomial against the remaining kernel to infinity yields $\sum v_j t^{-j}$ where $v_j$ is coefficient $j$ times $\gamma_j=(2j)!/(4^j j!)$. Bound the errors as follows.

* On $[0,1]$ use $|T_n|\le1$ and tail $2(u/2)^{18}$, giving $2\gamma_{18}/(2T)^{18}$.
* On $[1,2]$ the original kernel costs at most $3T e^{-T}$ by the integral $\pi\sqrt2$ of the two radical factors.
* For the extended polynomial on $[1,\infty)$ use $e^{-tu}\le e^{-t/2} e^{-tu/2}$ to bound the tail by $2e^{-T/2}\sum |v_j|(2/T)^j$.

When multiplying approximations with absolute norms $N,n$ and errors $E,e$, use $E(n+e)+Ne$ for the new error. For product coefficients $w_j$, integrate the result against $(2\pi t)^{-3/2}$ to get $\big[\sum_j w_j/((2j+1)T^j)\pm E\big]/(14\pi^{3/2})$. Here $\sqrt{2T}=14$. Machin’s identity, alternating arctangent series with the next term bound and integer square roots enclose $\pi^{3/2}$. Round outward on a $10^{-17}$ grid. Only eleven Green entries remain after collecting permutations. For each coefficient choose its product’s upper endpoint and sum to get $I\ge\sum c_v J_v$.

### Local contradiction

Let the core be the origin and its six neighbours and the shell the 18 sites at taxicab distance two. The upper code uses order $0,e_1,e_2,e_3,-e_1,-e_2,-e_3$ followed by the shell in lexicographic order. A set bit represents a minus spin. For shell spins $\eta$, core spins $\xi$ and $j$ agreements among the 36 bonds touching the core, put $W=R^j S_0^{36-j}$ and $Z(\eta)=\sum_\xi W$. The original shell probability $P$ is the core-deleted probability $\nu$ tilted by $Z$, as follows by summing out the core. Given the shell, use weights $W/Z$.

Collect the eleven displacement classes in (U2) by cubic symmetry, use the stored site pairs for nonzero displacements and replace $C$ by $(r^2+1)/(r^2-1)-G(e_1)$. The spin polynomial $O$ is the resulting pair sum including the constant, minus $I[(r^2+1)/(r^2-1)-\sigma_0\sigma_{e_1}]$, plus 91 differences of congruent spin products with signed weights in units of $10^{-12}$. Their expectations vanish by full-lattice symmetries checked for every pair of masks. Average $O$ over all 48 signed permutations to get $\bar O$. Since $C>0$, $E\bar O\le\mathcal L$.

In the deleted graph use planes $x=0$ and $x=y$ and prescribe a fixed assignment $h$ on the shell sites in the plane. The matrix $\nu(\ell,r',h)$ indexed by spins on one strict half and their counterparts on the other is positive semidefinite. In a symmetric free box, condition on the whole remaining plane. There is no bond between strict halves since the integer height changes by at most one. Conditional independence and reflection give a nonnegative mixture of outer products. The result passes to the limit by local convergence and the finite reweighting by $1/Z$. This justifies using both planes without assuming separation on a torus.

The 32 integer Gram matrices have scale **$2^{20}$**. The code decodes the base-36 entries, reusing indices under symmetries of the halves and fixed assignment. It checks full symmetry and positivity. Starting with a positive rescaling, at pivot $p>0$ and remaining size $m$ replace the Schur complement by $B_{ij}-\lfloor v_i v_j/p\rfloor-m1_{i=j}$. The exact complement dominates this matrix because the symmetric matrix of fractional parts has norm at most $m$. Induction through positive pivots proves positivity. Let $A(\eta)$ be the sum of the matching integer Gram entries. Nonnegative trace products with the deleted-shell matrices give

$$
0\ge \mathcal L \ge \sum_\eta P(\eta)
 \left[\frac{\sum_\xi W\bar O}{Z(\eta)}
       -\frac{S_0^{36}A(\eta)}{2^{20}Z(\eta)}\right].
$$

Since $P$ is constant on each signed-coordinate and global spin-flip orbit, average the brackets on each orbit. The first term is invariant and computed by a Walsh transform over the seven core spins. The Gram term is averaged over all images. The 3,236 orbits partition all $2^{18}$ shell assignments. The smallest orbit average multiplied by $10^{12}$ and rounded **down** is 278,655. This is strictly positive and contradicts the preceding inequality. It is a separation margin, with no numerical interpretation as magnetization squared. Therefore $K_c\le K<0.22431355$.

### How the upper witness was found

The earlier local 12-site test used a signed spectral weight and two squared filters on adjacent sites and their neighbours. A direct attempt to add the old conditional-residual test to the 25-site calculation showed no benefit in a floating-point diagnostic. We instead used the old **squared filters** to suggest changes to the signed weight in the directional test (U1).

In the search, a perturbation with zero sum on each permutation orbit of frequencies changes the directional test while leaving the cubic observables in (U2) fixed. We searched over these perturbations with transverse symmetry, plus subtractions of simple spectra. One search used a constant subtraction. Another also allowed the two old filters and short pair filters. For a real vector $b$ on positions $x_i$, the proposed subtraction was the cubic average of $|\sum_i b_i e^{ik\cdot x_i}|^2/\sum_i b_i^2$. The selected old vector is proportional to $(0,0,0,1,1,-1,-1,0,1,1,-1,-1)$ in the order $0,e_1,-e_1,e_2,-e_2,e_3,-e_3,2e_1,e_1+e_2,e_1-e_2,e_1+e_3,e_1-e_3$. The other selected vector represents a difference across displacement $(1,1,0)$. We used an approximate local distribution to rank proposals, then added constraints at sampled minima of the polynomial sign test. The removed terms themselves carry no proof obligation because the **entire new polynomial** is checked afresh.

After removing a further constant 0.00032 in the same initial normalization from each candidate, we averaged their unnormalized integer Fourier lists with equal weights. We then refitted all equality and reflection weights. In the numerical step we store one number $v_o$ per orbit and form $V_h(i,j)=v_{\mathrm{orbit}(i,j,h)}$ in each block. This is symmetric by reflection. For an initial Gram block $A_h$ the proposal is $(I+V_h)A_h(I+V_h)$. Its linearization has terms $V_h A_h+A_h V_h$. A linear solve balances the orbit residuals and subsequent corrections include $V_h A_h V_h$. There is no assumption of exact positive definiteness after rounding. The integer matrices are recertified.

At the same coupling and after separate refits, the two unblended controls had minimum residuals floored to $-211429$ and $-255921$ in units of $10^{-12}$. The mixed result was $+278655$. This shows a benefit among these tested witnesses. It cannot exclude a better choice of weights in any one family. Nothing about the optimization or those control failures is used to prove the enclosure.

## Licence and upstream notice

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
