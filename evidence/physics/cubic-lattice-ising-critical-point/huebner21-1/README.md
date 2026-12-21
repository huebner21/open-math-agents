# A two-sided computer-assisted enclosure for the simple cubic Ising model

**Revised certificate for review · 21 December 2026**

We use zero external field, spins $\sigma_x=\pm1$ on $\mathbb Z^3$ and Gibbs exponent $K\sum_{\{x,y\}}\sigma_x\sigma_y$, with $K=J/(k_BT)$ and each nearest-neighbour bond included once. The limit of plus-box magnetization at the origin is $m_+(K)$ and $K_c=\inf\{K>0:m_+(K)>0\}$.

**Proposed computer-assisted bound under the arithmetic assumptions below**
$$
 0.21820282012970<K_c<0.224148.
$$

This revision preserves the endpoints of [7959820](https://github.com/huebner21/open-math-agents/tree/7959820da717fc324ba73570497980763acb1089/evidence/physics/cubic-lattice-ising-critical-point/huebner21-1) and replaces the degree-128 upper calculation with a smaller degree-25 calculation to meet the merge size limit. The earlier [degree-21 test](https://github.com/huebner21/open-math-agents/blob/74ab6c0557202a2dd62ee02ee537f82ee4f30fea/evidence/physics/cubic-lattice-ising-critical-point/huebner21-1/README.md) used a wider interval. The lower proof charges uncertainty to individual orbits, bounds susceptibility by a source sum and 324 nonnegative moments, then propagates that bound using a deleted-edge current identity and short paths. The upper proof now controls an axial spectral deficit by local spin functions. The claim file gives the closed enclosure. The calculations below give strict inequalities.

### Provenance and checks

This work combines extensions of two public proposals in [open-math-agents](https://github.com/lefttosolve2/open-math-agents) with the earlier local work on signed spectral tests. We adapted the lower verification code of [Ajaypal260, PR 286310](https://github.com/lefttosolve2/open-math-agents/pull/286310), itself building on mrcoven94, and the upper verification code of [nikcron, PR 267373](https://github.com/lefttosolve2/open-math-agents/pull/267373). Both original programs reproduced their claimed intervals in separate local sandbox runs. The comparisons are against those specific claims. The work makes no claim to a literature-wide record. Background includes [Qiu’s preprint](https://arxiv.org/abs/2611.31872), the [lattice Ising bootstrap](https://arxiv.org/abs/2206.12538) and [PR 230176](https://github.com/lefttosolve2/open-math-agents/pull/230176). OpenAI Codex assisted with the mathematical analysis, search, code and writing. See also [K. Hübner, Hexagon 2612.04854v1](https://hexagonmath.org/2612.04854v1) for related bounds. The data and argument for this particular interval are given here.

Run `python3 -I run.py` with the [repository environment](https://github.com/lefttosolve2/open-math-agents/blob/main/tools/physics_requirements.txt) using Python 3.12 and NumPy 2.2.6. Both verifiers and their numerical witnesses are in that file. The last line is the interval in JSON if all checks pass. No optimizer, downloaded data or auxiliary file is required. Numerical proposals for the upper Gram factors are checked by integer and rational operations. Run with assertions enabled. References in the comments to Projection.md refer to the shared-neighbour calculation included below. The lower comparison tables have the binary64 error allowance proved below. All other lower checks are integer or rational. The local cluster is shared but the two routines use different orders for its six neighbours, specified separately, and share no bit masks. Human review of both mathematical arguments and their implementations is required. No Lean proof of this enclosure is claimed.

### Reading order

The first calculation proves absence of magnetization at a trial $K_*$ just above the earlier decimal endpoint 0.21820251. The second bounds $\chi(K_*)$. The third proves the upper endpoint independently. The final calculation uses the susceptibility bound to prove the improved lower endpoint. Notation is local to each calculation. In particular $D$ in the first calculation is a common denominator. In the source estimate it denotes the certified cost ceiling 100000. Equation numbers in the source and current arguments are local.

## Preliminary lower test from odd moments on a punctured lattice

The earlier lower endpoint **0.21820251** improves the [claim of Ajaypal260, PR 286310](https://github.com/lefttosolve2/open-math-agents/blob/f5a27521f8bf0050671a5084450ce33ebbe20dc9/evidence/physics/cubic-lattice-ising-critical-point/Ajaypal260-1/README.md) by 0.00002251. The proof uses the comparison method of that submission and [mrcoven94, PR 284590](https://github.com/lefttosolve2/open-math-agents/pull/284590). The code is an Apache-2.0 adaptation of their verifier. Changes on 14 December 2026 include the trial, the integer multipliers and the families of comparison tests. Historical context includes [Qiu's preprint](https://arxiv.org/abs/2611.31872) and [PR 267373](https://github.com/lefttosolve2/open-math-agents/pull/267373). This is a local computer-assisted result for review.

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

By induction the absolute error divided by the exact companion is at most $(1+2^{-52})^\ell-1$. Indeed the companion bounds propagated sums by the larger relative factor and products by the product of the inflated factors. Round-to-nearest adds at most $2^{-53}$ times the unrounded magnitude plus $2^{-1074}$, covered by one further factor $1+2^{-52}$. No unspecified reduction order is used. At the end each companion equals the partition sum. Set $\delta=900/(2^{52}-900)$. The binomial series estimate $(1+2^{-52})^{900}\le(1-900\cdot2^{-52})^{-1}$ bounds the errors of numerator and denominator by $\delta$ times the true partition sum. Each true ratio has magnitude at most one. Let $W=2^{60}$ and $\widehat\mu_F$ be the integer obtained by flooring the ratio of the two computed sums after binary64 division and multiplication by $W$. Multiplication by this power of two is exact. Including division rounding and flooring, we get
$$
 |\widehat\mu_F/W-\mu_F|
 \le 2\delta/(1-\delta)+2^{-51}+1/W
 <1/(2U)=2^{19}/W.
$$
The empty moment is checked exactly.

Form the expression with the stored signed equality weights $w$, positive comparison weights $v$ and integer $M=1410115789$,

$$
 \sum w(L_b-L_a)-M L_{\{0\}}-\sum v T(A,Q,V)\le -M m.
$$

For the reverse inequality combine the integer coefficients over $D W$, where $D=2^{25}(PU)^{18}$ is the local denominator in this section. When subtracting each comparison term $v(-1)^{|F\cap V|}\mu_F$, use the computed moment and additionally subtract $vD\,2^{19}$ from that orbit's numerator whenever $F$ is nonempty. This gives a lower bound $r_A$ on every combined numerator. Charging errors within each orbit before taking the negative part lets positive coefficients absorb their own uncertainty. By (L1) the expression is at least
$$
 -m \sum_A |A|\max(0,-r_A)/(D W).
$$
The program verifies that the factor multiplying $-m$ is at most **100,000**, strictly below $M=1410115789$. The observed ceiling is 44,749. Hence $m=0$ at the trial. The trial, comparison graphs and weights are unchanged from the earlier test.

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

## Susceptibility bound at the preliminary trial

In this section $D$ denotes the residual bound, replacing the local denominator notation above. Use the simple cubic Ising model, spins $\pm1$, zero field and exponent $K\sum_{\{i,j\}}\sigma_i\sigma_j$, counting each nearest-neighbor bond once. Define the dimensionless susceptibility $\chi=\sum_z\langle\sigma_0\sigma_z\rangle_{\rm free}$, including the origin and with no extra factor of $K$. Write
$$
 U=2^{40},\quad P=1701093239563,\quad K_*=\tfrac12\log(P/U),\quad
 M=1410115789,\quad D=100000.
$$

### 1. Inserting a source without reoptimizing the signed comparisons

Take a sufficiently large periodic cubic torus containing every comparison graph and the core neighborhood without identifications. In this section $\chi_L$ is its zero-field row sum at $K_*$. Use the exact core $C$ of seven sites, shell $S$ of 18 sites, punctured torus formed by deleting $C$, and the 36-edge restoration in the preliminary proof. For each odd shell set $A$ put
$$
 y_A=\sum_{z\notin C}\langle\sigma_A\sigma_z\rangle_{\rm punct}.
$$
These are invariant under signed coordinate permutations. They obey
$$
 0\le y_A\le |A|\chi_L .
$$
Indeed expand each bond as $(1-p)+p\,1_{\rm equal}$ after removing the equal-spin weight, with $p=1-e^{-2K_*}$. Conditional on the chosen open edges the cluster spins are independent fair signs. A nonzero conditional product requires the cluster of $z$ to meet $A$, including possible coincidences. A union bound and GKS restoration give the claim.

Every preliminary signed comparison row $T(A,Q,V)$ remains nonnegative on $y$. For each term of the source sum use the preliminary two-copy high-temperature positivity proof, multiplying the observable by $\sigma_z=(s_z+d_z)/2$. This extra factor has nonnegative coefficients in the paired variables, also for $z$ on a marked site. Summing over $z$ gives the same row. This does not require the auxiliary graph to avoid $z$.

Let $\zeta(\eta)$ be the core partition sum at shell assignment $\eta$, including the factor $2^{-7}$, and $Z=E_{\rm punct}\zeta(\eta)$. Write $L_a$ for the preliminary linear form for an odd mask $a$. Then
$$
 L_a(y)=Z\sum_{z\notin C}\langle\sigma_a\sigma_z\rangle_{\rm full}.
$$
For congruent $a,b$, the two full source sums over **all** $z$ coincide by torus symmetry. With the preliminary 115 triples $(a,b,w)$ define
$$
 F=\left(M\sigma_0+\sum w(\sigma_a-\sigma_b)\right)\sum_{j\in C}\sigma_j.
$$
The missing seven sources now have an explicit cost. Using the exact signed rows with their positive weights $v$, we obtain
$$
 -D\chi_L\le \sum w(L_b-L_a)(y)-ML_0(y)-\sum vT(y)
 \le Z\big(E_{\rm full}F-M\chi_L\big).
$$
The lower inequality uses the refined residual and rounding estimate, which only uses nonnegativity, symmetry and the bound $y_A\le |A|\chi_L$. The upper inequality uses the preceding full-source cancellation. Thus
$$
 (M-D/Z)\chi_L\le E_{\rm full}F. \tag{1}
$$
The code checks $D=100000$ by charging individual rounding errors to their own orbit before taking the negative part. Merely verifying that the deficit is less than $M$ does not certify this numerical choice of $D$.

### 2. A finite even-moment upper certificate

Add 91 integer-weighted differences between congruent even observables to $F$ and average over signed coordinate permutations to obtain $\bar F$. Full torus expectation is unchanged. For the shell assignment $\eta$, also form
$$
 R(\eta)=\frac{1}{48}\sum_g\sum_A u_A\,\eta_{gA},\qquad u_A\ge0,
$$
using 324 even shell products and the same 48 symmetries. Each punctured moment is nonnegative by the zero-field expansion. The full shell law is the punctured law tilted by $\zeta/Z$, so
$$
 E_{\rm full}[R/\zeta]=E_{\rm punct}[R]/Z\ge0,\qquad
 E_{\rm full}[1/\zeta]=1/Z .
$$
For each shell assignment the certificate verifies
$$
 E_{\rm full}(\bar F\mid\eta)+R(\eta)/\zeta(\eta)
 \le H\left(M-D/\zeta(\eta)\right),\qquad H=915636. \tag{2}
$$
Average (2) and apply (1). As $\zeta\ge1$ by Jensen and $M>D$, this gives $\chi_L\le H$. Any finite free box embeds in an arbitrarily large torus, so GKS and monotone exhaustion give $\chi\le H$. Smaller couplings follow by monotonicity.

The function source_bound checks the 115 odd triples and 415 additional triples $(i,j,w)$. The actual additional weights equal $10^7 w$. For $j>0$ the two masks specify a congruent pair on the full neighborhood. For $j=0$ the first entry specifies an even mask on the 18 shell spins and the weight must be nonnegative. The verifier sums the symmetries and checks all 3,236 shell representatives. For $j$ agreeing incident edges the integer core weight is $P^jU^{36-j}$, so $\zeta=\sum_{\rm core} P^j U^{36-j}/[128(PU)^{18}]$. The extra row with index 128 represents the numerator of $R/\zeta$ after clearing this denominator, so its Walsh output is multiplied by $128(PU)^{18}$. Signed 64-bit shell Walsh intermediates are bounded in magnitude by the maximum absolute row sum $1479617308320000000<2^{63}$. All larger products use Python arbitrary-precision integers.

The discovery calculation used a linear program for (2). We retained the 91 even differences and iteratively added even products having negative moments under the current dual distribution reweighted by $1/\zeta$. A Walsh transform evaluated these moments. After 17 batches of 30 proposals the rounded witness contained 324 nonzero punctured weights. Validity depends only on the integer checks.

## Upper endpoint by a signed Fourier test and local reflections

We build on [nikcron’s PR 267373](https://github.com/lefttosolve2/open-math-agents/blob/095750998aa6c9b60d13ab6f2a5e75b0eca0b788/evidence/physics/cubic-lattice-ising-critical-point/nikcron-1/README.md), including the transfer-matrix sum rule, polynomial test, Green quadrature, cluster and reflection scheme. The proof here specifies those steps for the changed data. The infrared constant agrees with [Qiu, Proposition 6.1](https://arxiv.org/abs/2611.31872). No optimality or priority claim is made for the method.

The upper routine uses independent notation. Put $e^{2K}=r=1565642057121549/1000000000000000=R/S_0$ in lowest terms. Summing the exponential series through degree 33 proves $1<r<\exp(2\cdot 0.224148)$. We prove $m_+(K)>0$ by contradiction.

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

the deficit is increasing on the grid in each coordinate $1-\cos k_i$, by applying the same argument to each axis. At the origin it is zero. Therefore $0\le\epsilon f_L\le C_L$ off zero, and $0\le a^2d\le F(0)\le a C_L$ by evaluating the deficit at $u=0$.

### Integrated test and the finite polynomial certificate

For $\Phi=\sum_v c_v\prod_{i=1}^3\cos(v_i k_i)$ use the 3,272 frequency weights with integer entries divided by their sum $1{,}884{,}976{,}565{,}301$. At each $a>0$ the two needed integrals over normalized $\theta=k_1$ are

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

After differentiation the two transverse cosines are $1-a/2\pm z\min(a/2,2-a/2)$ with $|z|\le1$. Use the Chebyshev recurrence after clearing $(4r)^{25}$ as a common positive multiplier. The program checks evenness in $z$. The two polynomial boxes have $s,z^2\in[0,1]$ and $r\in[5-\sqrt{24},3-\sqrt8]$ or $[3-\sqrt8,1]$, enlarged outward using integer square roots. The power-to-Bernstein transform on $[A/D,B/D]$ homogenizes $x^j$ as $(A(1-t)+Bt)^j((1-t)+t)^{n-j}/D^j$, then divides the coefficient at index $i$ by $\binom ni$ and clears a common positive factor. Repeated midpoint subdivision by de Casteljau’s rule, clearing powers of two, certifies strict positivity of all coefficients in all final boxes. Each basis is nonnegative with sum one. Both children of each subdivision are required. The two checks used 412 and 431 leaves with maximum depths 20 and 19.

### Green integrals

The Laplace representation gives $J_v=\int_0^\infty e^{-3t}\prod_i I_{v_i}(t)\,dt$ with $I_n(t)=\pi^{-1}\int_0^\pi e^{t\cos x}\cos(nx)\,dx$. Interchange is justified by comparison with the integrable zero-displacement kernel. For $0\le t\le T=98$, the coefficient of $(t/2)^k/k!$ is $\binom{k}{(k-n)/2}$ for $k\ge n$ of matching parity and zero otherwise. Truncate each series at 384. Each omitted tail is at most $2T^{384}/384!$ by the exponential series. Since $0\le I_n(t)\le e^t$, telescoping gives integrated error at most $6T\,T^{384}/384!$. Multiplication uses binomial convolution. A basis term integrates with the exponential to $(1-e^{-3T}\sum_{j=0}^k(3T)^j/j!)/(3\cdot6^k)$. To enclose $e^{-n}$ invert the positive exponential series through $4n+160$ and bound its tail by its last term.

For $t\ge T$, substitute $u=1-\cos x$ in $\sqrt{2\pi t}e^{-t}I_n(t)$. The integrand on $[0,2]$ becomes $\sqrt{t/\pi}e^{-tu}T_n(1-u)u^{-1/2}(1-u/2)^{-1/2}$ with Chebyshev polynomial $T_n$. Multiply $T_n(1-u)$ by the first 18 terms of the last factor, with coefficients $\binom{2j}{j}/8^j$. Integrating that polynomial against the remaining kernel to infinity yields $\sum v_j t^{-j}$ where $v_j$ is coefficient $j$ times $\gamma_j=(2j)!/(4^j j!)$. Bound the errors as follows.

* On $[0,1]$ use $|T_n|\le1$ and tail $2(u/2)^{18}$, giving $2\gamma_{18}/(2T)^{18}$.
* On $[1,2]$ the original kernel costs at most $3T e^{-T}$ by the integral $\pi\sqrt2$ of the two radical factors.
* For the extended polynomial on $[1,\infty)$ use $e^{-tu}\le e^{-t/2} e^{-tu/2}$ to bound the tail by $2e^{-T/2}\sum |v_j|(2/T)^j$.

When multiplying approximations with absolute norms $N,n$ and errors $E,e$, use $E(n+e)+Ne$ for the new error. For product coefficients $w_j$, integrate the result against $(2\pi t)^{-3/2}$ to get $\big[\sum_j w_j/((2j+1)T^j)\pm E\big]/(14\pi^{3/2})$. Here $\sqrt{2T}=14$. Machin’s identity, alternating arctangent series with the next term bound and integer square roots enclose $\pi^{3/2}$. Round outward on a $10^{-17}$ grid. Only eleven Green entries remain after collecting permutations. For each coefficient choose its product’s upper endpoint and sum to get $I\ge\sum c_v J_v$.

For the transfer correction we revert to $r=e^{2K}$ and use $a=\coth(2K)$ and $b=1/\sinh(2K)$, independently of the integration variables above. All inverse powers of the transfer matrix below are in finite volume.

### 1. What the signed Fourier test leaves available

Use $u,x,y$ for the three variables $1-\cos k_i$, $\epsilon=u+x+y$, $f_L$ for the torus two-point Fourier transform, $C_L=a-\langle\sigma_0\sigma_{e_1}\rangle$, and
$$
 F_L=C_L\epsilon-\epsilon^2 f_L,\qquad D_L=F_L(2,0,0).
$$
At zero transverse momentum take the symmetric layer transfer $T=D V D$ of the base calculation. $D$ gives half the in-plane bond weight and $V$ is the tensor product of the vertical matrices $v(s,t)=r^{(1+st)/2}$ up to a common scalar. Let $Z_i$ multiply by a spin and $Z=L^{-1}\sum_{i\text{ in plane}}Z_i$. In a real orthonormal eigenbasis write $\omega=\log(\lambda_m/\lambda_n)$ and $\Delta=(\lambda_m^L-\lambda_n^L)/\operatorname{tr} T^L$ for each ordered pair with $\lambda_m>\lambda_n$. The exact spectral identity of the base calculation gives
$$
 D_L=2\sum_{\lambda_m>\lambda_n}
 \Delta\sinh\omega\,\tanh^2(\omega/2)\,Z_{mn}^2. \tag{1}
$$
Indeed the weights are $\Delta\sinh\omega\,Z_{mn}^2$ and $\xi/(2+\xi)=\tanh^2(\omega/2)$ for $\xi=\cosh\omega-1$. The equal-eigenvalue term is absent at $u=2$.

Let $\mathcal L$ be the infinite-volume signed functional (U2) above for the degree-25 polynomial $\Phi$. The proof in the radial calculation below uses the **whole** coordinate chord to show
$$
 \mathcal L+\mathcal J\liminf_L D_L\le0,\qquad
 \mathcal J>J_0=103/10000 .
$$
Here each variable separately gives an increasing concave deficit, with a possible downward endpoint correction. The chord still lies below the grid values. Interpolation first in $x$ and then in $y$, and $F_L(0,2,2)\ge D_L$, give the lower bound $(x/2+y/2-xy/4)D_L$. The two longitudinal integral inequalities of the base calculation apply to the constant and increasing parts. This does not require the signed $\Phi$ itself to be nonnegative.

#### A larger integrated credit using the full transverse chord

This calculation strengthens the radial integral step of the preceding upper proof. Let $u,x,y$ denote the three quantities $1-\cos k_i$, $\eta=x+y$, $\epsilon=u+\eta$ and let $D_L$ be the axial deficit $F_L(2,0,0)$. Write $\Phi$ for the same normalized signed test as in the degree-25 calculation above, with $\sum c_{ijk}=1$. Put
$$
 H(p)=\int\frac{\Phi}{\epsilon^2}\frac{dk_1}{2\pi},\qquad p=(k_2,k_3).
$$
The polynomial check in the base calculation ensures $H\ge0$ for $\eta>0$. Monotonicity and two coordinate chords give
$$
 F_L(0,x,y)\ge D_L(x/2+y/2-xy/4).
$$
We retain this entire expression as the lower bound on the constant part of the one-dimensional deficit. The periodic endpoint correction and passage to the integral use the same bounded-variation and small-disk argument as in the preceding upper proof. The multiplier is bounded by $\eta/2$, so the absolute majorant for the three-dimensional integrand is a constant times $1/\epsilon$. The increasing remainder is nonnegative after longitudinal integration by the second directional test. Consequently
$$
 \mathcal L\le -\liminf_L D_L\, \mathcal J,\qquad
 \mathcal J=\int H(p)(\eta/2-xy/4)\frac{d^2p}{(2\pi)^2}.
$$

### Explicit lower bound

Set $v=1+\eta-\sqrt{\eta(2+\eta)}$, $z=(x-y)/\eta$, $t=\eta/(4-\eta)$ and $v_0=171573/10^6$. Retain only $v_0\le v\le1$, where $0\le\eta=(1-v)^2/(2v)<2$. Then $|z|\le1$ describes the full transverse range at each $\eta$. The transverse measure has density
$$
 \frac{d\eta\,dz}{\pi^2\sqrt{1-z^2}\sqrt{(2-x)(2-y)}}=
 \frac{d\eta\,dz}{2\pi^2\sqrt{1-z^2}(1-\eta/4)\sqrt{1-t^2 z^2}} .
$$
Let $Q(v,z)$ be the small-branch polynomial of run.py evaluated at its second variable equal to one, with third variable $z^2$, divided by $4^{25}$ and by the integer sum of the Fourier weights. Then
$$
 Q(v,z)=v^{25}\frac{2(1+v)^3}{1-v}\eta^2 H(p) .
$$
Indeed, the longitudinal integral for mode $i$ is $v^i[(1+\eta)/\nu^3+i/\nu^2]$, where $\nu=\sqrt{\eta(2+\eta)}$. Multiplication by $2(1+v)^3\eta^2/(1-v)$ gives $2v^i[(1+i)+(1-i)v^2]$, exactly the cleared tangent formula. In particular $Q\ge0$ on this domain.

Write $\langle\cdot\rangle_z$ for integration with density $1/(\pi\sqrt{1-z^2})$. Substituting $|d\eta/dv|=(1-v^2)/(2v^2)$ gives
$$
 \mathcal J\ge\frac1{32\pi}
 \int_{v_0}^1 v^{-26}\frac4{(1+v)^2}
 \left\langle Q(v,z)\frac{1+t/2+(t/2)z^2}{\sqrt{1-t^2z^2}}\right\rangle_z\,dv.
$$
Expand $(1-t^2 z^2)^{-1/2}$ through the nonnegative terms $\binom{2j}{j}t^{2j}z^{2j}/4^j$ for $0\le j\le64$. Each multiplier of $Qz^{2j}$ outside $v^{-26}$ is nonnegative and nonincreasing in $v$, so replace it on each rational interval by its value at the right endpoint, rounded down in units $10^{-14}$. This rounding is justified before expanding $Q$ into signed monomials. Integrate exactly in $z$ by $\langle z^{2j}\rangle_z=\binom{2j}j/4^j$.

The script run.py integrates each resulting Laurent polynomial. Its only transcendental term is a multiple of $\log(b/a)$ on each interval $[a,b]$. With $h=(b-a)/(b+a)<1/10$, this log is $2\sum_{k\text{ odd}}h^k/k$. Through power 499 round each summand down in units $2^{-1800}$ and account for the rounding and the remaining tail $<3h^{501}$ in the upper endpoint. Choose the log endpoint by coefficient sign. Round each lower integral down in units $10^{-16}$ and finally use $\pi<22/7$. The result is
$$
 \boxed{\mathcal J>0.01030}.
$$
The proof relies on the original integer Fourier weights and their full nonnegativity test. The incremental check runs on the same polynomial array used by that test.

### 2. A local variational bound for the deficit

Let $X_i$ flip spin $i$ and $S_i$ sum its four in-plane neighbours. Define the real antisymmetric operator
$$
 O_i=Z_i X_i\phi(S_i),\quad O=L^{-1}\sum_i O_i,
 \qquad (\phi(0),\phi(\pm2),\phi(\pm4))=(1,920/1000,742/1000).
$$
Write $\langle A\rangle=\operatorname{tr}(T^L A)/\operatorname{tr} T^L$ and
$$
 H_i=(TZ_iT^{-1}+T^{-1}Z_iT)/2-Z_i,\qquad
 H=L^{-1}\sum_i H_i.
$$
The two numbers needed are
$$
 N_L=\tfrac12\langle[H,O]\rangle,\qquad
 V_L=\tfrac12\langle[TO T^{-1},O^*]\rangle .
$$
Pairing reversed matrix entries gives
$$
 N_L=-\sum_{\lambda_m>\lambda_n}\Delta(\cosh\omega-1)Z_{mn}O_{mn},\qquad
 V_L=\sum_{\lambda_m>\lambda_n}\Delta\sinh\omega\,O_{mn}^2.
$$
For $\alpha=371/1000$, completing the square in (1) gives
$$
 D_L\ge 4\alpha N_L-2\alpha^2 V_L. \tag{2}
$$
In fact the difference is the sum of $2\Delta\sinh\omega$ times $(\tanh(\omega/2)Z_{mn}+\alpha O_{mn})^2$. No division by a variance or hypothesis on its size occurs.

The plane sums contribute a factor $L^{-2}$ to each commutator. Translation cancels this factor by fixing the first centre and summing the relative displacement of the second. Below we write $x,y$ for spin configurations on two adjacent layers, unrelated to the Fourier coordinates of Section 1. Inserting a matrix $M$ in place of one $T$ in the trace takes the ordinary classical expectation of $M_{xy}/T_{xy}$. In the local tables the vertical axis can be the third coordinate by rotation.

### 3. Exact contact tables

Define $U_i=D O_i D^{-1}$, with sole nonzero entry in row $x$ at column $x^i$ obtained by flipping $i$. Its value is
$$
 U(x_i,S_i(x))=x_i\phi(S_i(x))\, r^{x_i S_i(x)/2}.
$$
Direct two-by-two multiplication gives $TZ_i T^{-1}=aZ_i-bZ_i e^{K Z_i S_i} X_i$. Its transpose is $T^{-1}Z_iT$. Thus $W_i=D H_iD^{-1}$ has diagonal $(a-1)x_i$ and flip entry $-b x_i(r^{x_i S_i(x)}-1)/2$. The half commutator in $N_L$ for $i,j$ is the expectation of the entrywise quotient
$$
 \frac{[(W_i U_j-U_j W_i)^{\mathsf T} V]_{xy}}{2V_{xy}},
$$
because $D^{-1}H_iD=W_i^{\mathsf T}$ and $D^{-1}O_jD=-U_j^{\mathsf T}$. It vanishes beyond nearest neighbours. The two tables in funcN of run.py evaluate the remaining diagonal and adjacent cases. Their multiplicities are 1 and 4.

For $V_L$, cycle one factor of $T$ in the second term of the trace. The corresponding quotient is
$$
 \frac{[V U_i V^{-1} U_j^{\mathsf T} V-U_j^{\mathsf T}V U_i]_{xy}}
 {2V_{xy}}. \tag{3}
$$
This is local by tensor multiplication. If the two stars do not intersect, the two expressions agree. For $i=j$ the script evaluates (3) on two five-spin stars with the exact tensor inverse, verified by multiplication. For adjacent $i,j$ put $(A,B,C,D')=(x_i,y_i,x_j,y_j)$ and let $l,m$ be the sums of $y$ neighbours of $i$ excluding $j$ and $x$ neighbours of $j$ excluding $i$. Unique sites collapse by inverse multiplication. Before dividing by two, the first term of (3) becomes
$$
 \frac{\sum_{e,f,g,h=\pm1}
 v(A,e)v(C,f)U(e,f+l)v^{-1}(-e,g)v^{-1}(f,-h)U(h,g+m)v(g,B)v(h,D')}
 {v(A,B)v(C,D')},
$$
where $v^{-1}(p,q)=pq\,v(p,q)/(r^2-1)$ denotes the inverse matrix entry. Subtract $U(-C,m+A)U(-B,l+D')r^{-AB-CD'}$. These are exactly funcV's two cases, again of multiplicities 1 and 4.

### Distance two

For nonadjacent distinct centres, the only surviving differences come from their shared neighbours. At a shared site with exterior spins $x,y$, summation over the two intermediate spins $p,q$ uses signed weights
$$
 \frac{v(x,p)v^{-1}(p,q)v(q,y)}{v(x,y)} .
$$
Their sum is one. The first moments of $p,q$ are $y,x$ respectively and the mixed moment minus $xy$ equals $2(a-xy)$ by direct multiplication. Every function on binary variables has a unique expansion multilinear in those spins. At each shared site the contraction either evaluates at $p=y,q=x$ or applies the mixed coefficient times $2(a-xy)$. The second term of (3) cancels the choice of ordinary evaluation at every shared site. The centres of the two flip matrices contribute the factor $r^{-AB-CD'}$.

For each nonempty subset of shared sites we therefore obtain exactly the product in the shared-neighbour calculation below. Conditioning on the exterior of the two vertical pairs lets us replace the factors by their separate conditional means. Cauchy's inequality bounds their product by the mean of their squares, which have equal expectations by symmetry. A straight displacement gives one singleton, and a diagonal displacement two singletons and one doubleton. Four displacements of each kind yield 12 singleton terms and 4 doubleton terms. This applies on all sufficiently large tori with the sign of the inequality preserved since $a>1$. It gives the upper estimate on $V_L$ required by (2).

The projected tables have ten spins each, all within taxicab distance two of a suitable centre. The diagonal and adjacent tables have this property too. For adjacent $i,j$ in (3), take the centre at $i$ in the $x$ layer. The two stars are centred at $i$ in the $y$ layer and $j$ in the $x$ layer. Hence a single 25-site neighbourhood suffices for the expectations, using translation and rotation for each summand.

#### A sharper estimate for every shared-neighbour term

This improves the Cauchy estimate for the terms in the contact of two in-plane centres $i,j$ at distance two. Retain the same notation $A=x_i$, $B=y_i$, $C=x_j$, $D=y_j$. If the set $S$ of shared neighbours chosen for differencing has size $n=1,2$, put
$$
 W=\prod_{m\in S}2(a-x_m y_m).
$$
Within the factor $1/2$ each contribution is $E[W L_i R_j]$, where
$$
 L_i=r^{-AB} Z(-B,l),\qquad
 Z(-B,l)=2^{-n}\sum_{t\in\{-1,1\}^S}\left(\prod_{m\in S} t_m\right)
 U(-B,l+\sum_{m\in S}t_m),\qquad l=\sum_{m\sim i,m\notin S} y_m.
$$
Here $R_j$ is the reflected version interchanging the two layers and two centres, with $y$ replaced by $x$ on the unmarked neighbours. In particular $C,D$ cannot occur in $L_i$, nor $A,B$ in $R_j$.

Condition on all spins except $A,B,C,D$. Since the two centres have in-plane distance two, no bond connects the two vertical pairs. The conditional law factors between $A,B$ and $C,D$, and $W\ge0$ is fixed. Conditional independence followed by $2uv\le u^2+v^2$ yields
$$
 \tfrac12 E[W L_i R_j]\le \tfrac12 E[W\,\bar L_i^2],\qquad
 \bar L_i=E[L_i\mid\text{exterior}].
$$
The two squares have equal expectations by symmetry. For either shared neighbour when $n=1$ the remaining directions are equivalent by square symmetry. For $n=2$ the two marked directions are perpendicular.

Let $h_A$ and $h_B$ be sums over the other five neighbours of $A$ and $B$ respectively, with their mutual edge omitted. Then
$$
 \bar L_i=
 \frac{\sum_{A,B=\pm1} r^{(11+AB+Ah_A+Bh_B)/2} r^{-AB} Z(-B,l)}
 {\sum_{A,B=\pm1} r^{(11+AB+Ah_A+Bh_B)/2}} .
$$
All ten exterior spins are within the taxicab shell of radius two about $B$. The denominator is positive and all powers are integers. The two tables from run.py use this formula and include the factor $1/2$ and $W$. Their multiplicities remain 12 and 4 respectively. The Cauchy step uses the physical Gibbs state before reweighting by the deleted graph.

### 4. Infinite-volume contradiction and exact replay

Let $W$ denote the local signed sum of the six tables. The diagonal and adjacent $N$ tables have coefficients $4\alpha,16\alpha$. The diagonal and adjacent $V$ tables and projected singleton and doubleton tables have coefficients $-2\alpha^2,-8\alpha^2,-24\alpha^2,-8\alpha^2$. All tables already include the half commutator. We have
$$
 D_L\ge \langle W\rangle_L,\qquad D_L\ge0.
$$
Since $W$ is a bounded local observable, $\liminf D_L\ge\langle W\rangle$ under the uniqueness assumption. Even if this last expectation were negative, $\mathcal J\liminf D_L\ge J_0\langle W\rangle$ would still hold. Thus
$$
 \mathcal L+J_0\langle W\rangle\le0. \tag{4}
$$
This is where the thermodynamic limit enters. There is no exchange of a limiting spectrum with an inverse transfer matrix and no extrapolation of finite-volume critical points.

### Local contradiction

Let the core be the origin and its six neighbours and the shell the 18 sites at taxicab distance two. The upper code uses order $0,e_1,e_2,e_3,-e_1,-e_2,-e_3$ followed by the shell in lexicographic order. A set bit represents a minus spin. In core_transform the variable pos counts set bits among the five shell neighbors, regardless of the comment. The code counts $z$ agreements if the core bit is set and $5-z$ otherwise. For shell spins $\eta$, core spins $\xi$ and $j$ agreements among the 36 bonds touching the core, put $W=R^j S_0^{36-j}$ and $Z(\eta)=\sum_\xi W$. The original shell probability $P$ is the core-deleted probability $\nu$ tilted by $Z$, as follows by summing out the core. Given the shell, use weights $W/Z$.

Collect the eleven displacement classes in (U2) by cubic symmetry, use the stored site pairs for nonzero displacements and replace $C$ by $(r^2+1)/(r^2-1)-G(e_1)$. The spin polynomial $O$ is the resulting pair sum including the constant, minus $I[(r^2+1)/(r^2-1)-\sigma_0\sigma_{e_1}]$, plus 91 differences of congruent spin products with signed weights in units of $10^{-12}$. Their expectations vanish by full-lattice symmetries checked for every pair of masks. Average $O$ over all 48 signed permutations to get $\bar O$. Since $C>0$, $E\bar O\le\mathcal L$.

For each of the six complete signed contributions to $J_0 W$, round the table values **down** to multiples of $10^{-14}$ before taking the Walsh transform. Each table uses at most ten spins, so a common denominator $1024\cdot10^{14}$ suffices. The resulting spin monomials are averaged over all 48 signed permutations and added to the earlier local observable with a common exact denominator. The 91 equality terms have expectation zero. These replacements and the outward Green bounds make the test no larger in expectation than the left side of (4).

We now let $\bar O$ denote this full corrected observable. In the following Gram calculation $W$ again denotes the core weight. We write $N$ and $\widehat V$ for expectations of the local tables for $N_L$ and the upper estimate of $V_L$, respectively, with their multiplicities.

In the deleted graph use planes $x=0$ and $x=y$ and prescribe a fixed assignment $h$ on the shell sites in the plane. The matrix $\nu(\ell,r',h)$ indexed by spins on one strict half and their counterparts on the other is positive semidefinite. In a symmetric free box, condition on the whole remaining plane. There is no bond between strict halves since the integer height changes by at most one. Conditional independence and reflection give a nonnegative mixture of outer products. The result passes to the limit by local convergence and the finite reweighting by $1/Z$. This justifies using both planes without assuming separation on a torus.

The 32 trial Gram matrices are now represented by rectangular integer factors. Let $A(\eta)$ be the sum of the matching entries of $D D^\mathsf{T}$ with $D$ the integer factor for a prescribed plane and assignment. Such a product is positive semidefinite for every integer matrix $D$. There is no spectral approximation in this step. The physical Gram multiplier is $10^9/2^{76}$. Nonnegative trace products with the deleted-shell matrices give

$$
0\ge \mathcal L+J_0(4\alpha N-2\alpha^2\widehat V)
\ge \sum_\eta P(\eta)
 \left[\frac{\sum_\xi W\bar O}{Z(\eta)}
       -\frac{S_0^{36}10^9 A(\eta)}{2^{76}Z(\eta)}\right].
$$

Here $\bar O$ includes the rounded-down and symmetrized local correction above. Since $P$ is constant on each signed-coordinate and global spin-flip orbit, average the brackets on each orbit. The first term is invariant and computed by a Walsh transform over the seven core spins. The Gram term is averaged over all images. The 3,236 orbits partition all $2^{18}$ shell assignments. The code checks that the smallest orbit average multiplied by $10^{12}$ and rounded **down** is strictly positive. This contradicts the preceding inequality and gives $K_c\le K<0.224148$.

### Construction and storage of the upper witness

The directional coefficients are reconstructed from the eleven prescribed cubic sums (zero for every other class). Within each class use distinct permutations with $j\ge k$, putting $j>k$ first and sorting lexicographically in each group. Each has multiplicity two if $j\ne k$ and one otherwise. Recover the last representative from the prescribed sum with an exact divisibility check. The checker expands both orientations and calculates the orbit sums again.

For compactness the checker stores numerical starting factors and improves them with five linearized corrections to the Gram residuals. The correction at a block with orbit indices $I$ and factor $U$ is $v[I]U$ with $v$ a shared vector indexed by shell orbits. The linear response to the Gram products at the starting factors, summed over orbits and regularized on the diagonal, supplies the matrix used for these proposals. We remove the component that would change the common normalized margin in that linearization. This search uses ordinary double precision. It makes no sign decision. Each factor is then multiplied by $2^{38}$ and rounded to integers. All factor products, orbit sums and final residual tests are recomputed from these integers with unbounded precision. Different numerical libraries can yield different factors and margins. No accuracy or convergence assumption on these proposals is needed for an accepted upper bound.

The arrays DIRECTIONAL and START use signed little-endian eight-byte and two-byte integers, respectively, grouped by byte position, zlib-compressed and Base85 encoded. INDEX gives the reflection type, plane sign mask and factor width. For each block, START lists successive columns of its starting factor scaled by $2^{10}$.

## Propagating the susceptibility bound to the critical point

Write $G$, $\chi$ for the free spin two-point function and its row sum, including the origin, at zero field on the simple cubic lattice. Each unordered bond contributes $K\sigma_i\sigma_j$ to the Gibbs exponent. Write $X_*=1701093239563/2^{40}$ and $K_*=\frac12\log X_*$. The source insertion supplies $\chi(K_*)\le H=915636$ and $K_*<K_c$. The upper certificate gives $K_c<0.225$.

For $K_*\le a<b<K_c$ this note proves
$$
 \chi(a)^{-1}-\chi(b)^{-1}
 \le 3(1-q)\,[e^{-2a}-e^{-2b}], \tag{1}
$$
where one may take $q=0.08043$ on the whole interval and $q=0.09194$ if $b\le0.21821$. The argument uses information about a finite number of paths on an otherwise unrestricted torus. It does not truncate a series for the infinite susceptibility.

### Exit test and the thermodynamic limit

For a fixed cube $D$ about 0, with its own free bonds, set
$$
 \phi_D(K)=t\sum_{u\in D,\,w\notin D,\,u\sim w} G_D(0,u),\qquad t=\tanh K.
$$
For any larger finite graph with these local bonds and a mark $y$ outside $D$,
$$
 G(0,y)\le t\sum_{uw\ {\rm exiting}\ D}G_D(0,u)G(w,y).
$$
Here and in this argument use zero field. Expand bond factors as $\cosh K(1+t\sigma_i\sigma_j)$, so the two-point function is the ratio of the parity sum with two marks to the even sum. Multiply the large graph's marked sum by the even sum in $D$. Take a deterministic simple path between the marks in the symmetric difference of the two edge sets. Such a path exists by parity. Up to the first exit $uw$, exchange membership in the two sets, then remove $uw$ from the large set. The result has marks $0,u$ in the small graph and $w,y$ in the large graph, with repeated marks canceling. The weight loses a factor $t$. Given the exit, restoring it recovers the symmetric difference and the path, so this is injective. Summing without the restriction that the exit be absent gives the bound.

For plus boundary use a ghost spin joined to each boundary site by one bond per missing neighbor. A correlation with the ghost equals the plus magnetization by conditioning. If $\phi_D<1$, iterate toward the ghost in increasingly large cubes, moving at most the cube radius plus one in sup norm per step. The resulting geometric decay gives $m_+=0$. The inequality $\phi_D<1$ persists on an open coupling interval by continuity, which therefore implies $K<K_c$. If $\chi(K)$ is finite, some large free cube has $\phi_D<1$ by GKS since a boundary vertex has at most three exits for positive radius. In particular $K_*<K_c$.

At $K_c$ every positive-radius cube has $\phi_D\ge1$. Each shell contributes at least $1/(3\tanh K_c)$ to the free row sum in any containing box, by GKS. The shells are disjoint, so arbitrarily large finite free row sums already occur at $K_c$. Continuity for each fixed box and GKS give $\chi(K)\to\infty$ as $K\uparrow K_c$. This reasoning uses only $0<K_c<\infty$, established by the preliminary lower and upper tests.

For $K<K_c$, the periodic row sums satisfy $\chi_L^{-1}\to\chi^{-1}$, with $1/\infty=0$. Embedding finite free boxes gives $\liminf\chi_L\ge\chi$, which settles the infinite case. In the finite case use one fixed $\phi_D<1$. Iterating the same inequality toward a target on the torus gives an exponential bound in minimum periodic distance, with constants independent of all sufficiently large $L$. This is a summable envelope in three dimensions. Local convergence to the unique state follows by ordering as in the transfer proof, so the row sums converge. Separately, $\chi_L/L^3\to0$ for every $K<K_c$ by the zero-mode argument in the upper proof. This last assertion does not require the row sums to be bounded.

### 1. Uniform control of the nearest-neighbor correlation

Work on even periodic cubic boxes $\Lambda$ of side $L$ increasing to infinity. For $b<K_c$ the zero-mode estimate just proved applies at $b$, and the inverse row sums converge at the endpoints of every fixed compact subcritical segment. 

Use the directional transfer inequality of the upper proof above, section “Infinite volume and transfer matrix”. With $g_L=G_L(e_1)$, $f_L$ the unnormalized Fourier transform of $G_L$, $\epsilon(k)=\sum_{j=1}^3(1-\cos k_j)$ and $C_L=\coth(2K)-g_L$, it gives $\epsilon f_L\le C_L$ off zero. This finite-torus inequality needs no phase hypothesis. Average against $1+\cos k_1\ge0$. At coupling $b$,
$$
 1+g_L\le 2\chi_L/L^3+C_L L^{-3}\sum_{k\ne0}(1+\cos k_1)/\epsilon(k).
$$
The last grid average tends to $A=2J_0-1/3$, by permutation symmetry and integrability of the singularity in dimension three. The Green integral $J_0=\int\epsilon^{-1}d^3k/(2\pi)^3<0.506$ is bounded by the rational quadrature repeated in the function propagate. Since $\coth(2b)\le(X_*^2+1)/(X_*^2-1)$, this gives
$$
 \limsup_L g_L(b)\le\frac{\coth(2K_*)A-1}{1+A}<0.38747 .
$$
By monotonicity we may thus use $g_L\le g=0.38747$ uniformly on the fixed compact interval, on all sufficiently large tori.

Every noncoincident pair is bounded by $g_L$. Choose an axis on which the sites differ by $1\le n\le L-1$. At each transverse frequency the transfer trace $h_n$ in the upper proof is a sum of nonnegative multiples of $s^n+s^{L-n}$ with $0<s<1$ and a nonnegative constant. Convexity and symmetry give $0\le h_n\le h_1$. Take absolute values in transverse Fourier inversion and average $h_1$ to get $g_L$.

For a fixed non-nearest displacement $y\ne0$, averaging instead with $1+\cos(k\cdot y)$ gives
$$
 1+G_L(y)\le (C-g_L)D+o(1),\qquad C=\coth(2K_*),\quad
 D=J_0+\max(J_{110},J_{200}),
$$
where $J_y$ denotes the lattice Fourier coefficient of $1/\epsilon$. Indeed $J_y$ is harmonic off zero by multiplication by $\epsilon$, and tends to zero by integrability and the Riemann–Lebesgue lemma. The maximum over $|y|_1\ge2$ therefore occurs on $|y|_1=2$ by the maximum principle, with the two possibilities above up to symmetry. The code uses rational upper bounds in $D$ and checks $0<D<1$. Combining $G_L(y)\le g_L$ and $g_L\le g$, respectively, gives
$$
 \limsup G_L(y)\le (CD-1)/(1+D)<0.31,\quad
 \limsup (g_L+G_L(y))\le g+(C-g)D-1<0.649 .
$$
As before apply these estimates at $b$ and then use monotonicity. Only finitely many local displacements are needed.

### 2. Current identity in the deleted graph

Delete one edge $e=uv$ and denote quantities in this graph by a prime. Put $t=\tanh K$, $g'=G'(u,v)$ and $\chi'_u=\chi'_v$ by symmetry. For an odd set $A$, put
$$
 B(A)=\frac{\sum_z\langle \sigma_A\sigma_z\rangle'}{\chi'_u}.
$$
Repeated marks cancel in pairs. A sourcelist on a finite graph is the set of vertices of odd incident current count. A current with nonnegative integer edge counts $n_e$ has unnormalized weight $\prod_e K^{n_e}/n_e!$. Summing these weights for source set $A$ gives the spin moment times the common zero-source partition sum by Taylor expansion.

On the deleted graph draw two independent currents. In the first sum over all second sources $z$ with source set $\{u\}\triangle\{z\}$ and use the weights just described. The second uses $v$ and a separate second source. Thus a source $z$ in the first has probability $G'(u,z)/\chi'_u$. Write $Q_L$ for the probability that the occupied union joins $u$ to $v$. Then
$$
 -\frac{d}{dK}\chi_L^{-1}=6e^{-2K}(1-Q_L). \tag{2}
$$

For details, differentiate $G_L(x,y)$ in the one restored bond. Reweighting by $1+t\sigma_u\sigma_v$ gives the deleted four-spin covariance times $(1-t^2)/(1+tg')^2$. The [random-current switching argument](https://www.unige.ch/~duminil/publi/2016EMS_proceedings.pdf) gives that covariance as the sum of the two crossed pair products, minus twice the current weight with sources $(u,x),(v,y)$ for which $u,v$ connect, divided by the squared zero-source sum. To see the coefficient directly, fix the total current and regard its edge copies as individually labeled. The number of colorings of the copies with given first-color source list is constant for all lists having even cardinality in every occupied component, and zero otherwise. Switching a path changes the list by its endpoints and bijects the colorings. With all four marks connected all three pair partitions are available, whereas if the marks split into two separate pairs exactly the corresponding partition is available. The same count treats coinciding marks by counting their multiplicities. This proves the covariance formula.

Sum over $x,y$ and the $3|\Lambda|$ edges, and divide by $|\Lambda|$. The crossed terms give $2(\chi'_u)^2$ per edge, the connected subtraction gives $2(\chi'_u)^2Q_L$, and $\chi_L=(1+t)\chi'_u/(1+tg')$. This proves (2). The factor six counts the two crossed terms and three bonds per site.

### 3. Bounds on the shifted sources

We have $B(\{u\})=B(\{v\})=1$. If $w\ne u,v$ then
$$
 1+t=B(\{w\})+tB(\{w,u,v\}).
$$
This follows by summing the restored two-point function from $w$ and using translation invariance of the full torus. By deletion and the single-edge identity
$$
 g'=\frac{g_L-t}{1-tg_L}\le\frac{g-t_*}{1-t_*g}<0.189,\qquad t_*=(X_*-1)/(X_*+1).
$$
The pairing upper bound $B(\{w,u,v\})\le g'B(\{w\})+2g$ first gives $B(\{w\})\ge1$ since $1-2g>0.189$. Positivity gives $B(\{w\})\le1+t$. If $w$ is a neighbor of either endpoint then $B(\{w,u,v\})\ge t$ by GKS, pairing $w$ with that endpoint and summing the correlation of the other endpoint with $z$. This gives the sharper upper bound $1+t(1-t_*)$ in that case.

Apply the zero-field four-spin form of the Griffiths–Hurst–Sherman inequality, [Theorem 2, equation (2.10)](https://doi.org/10.1063/1.1665211), to the deleted graph with distinguished spin $a$. All remaining couplings are ferromagnetic. For distinct $a,b,c$, take the other marks to be $b,c,z$. Writing $G_{ij}=G'(i,j)$, the result is
$$
 \langle\sigma_a\sigma_b\sigma_c\sigma_z\rangle'
 \le G_{az}G_{bc}+G_{ab}G_{cz}+G_{ac}G_{bz}-2G_{ab}G_{ac}G_{az}.
$$
Sum in $z$ and divide by $\chi'_u$. With $B_a=B(\{a\})$ this gives
$$
 B(\{a,b,c\})\le G_{bc}B_a+G_{ab}B_c+G_{ac}B_b-2G_{ab}G_{ac}B_a .
$$
For $z=a$ this holds with equality. For $z=b$ the difference between the right and left sides is $2G_{ab}(G_{bc}-G_{ab}G_{ac})\ge0$ by GKS, and the same reasoning applies to $z=c$.

For each of the finitely many local choices of $w$ in the enumeration, on all sufficiently large tori set $A=G'(w,u)$ and $F=G'(w,v)$. Restoring the bond gives
$$
 A+F=\frac{1+tg'}{1+t}\big(G_L(w,u)+G_L(w,v)\big)<0.557
$$
since at least one pair is non-nearest, and $t\le0.22128$. Both $A,F$ lie in $[0,g]$. On this rectangle with $A+F\le0.557$, the increasing function $A+F-2AF$ attains its maximum at $(g,0.557-g)$ or its reverse, giving less than $0.427$. The four-spin bound with $a=w$ gives
$$
 B(\{w,u,v\})\le0.189 B_w + 0.427,
 \qquad B_w\ge h:=\frac{1+t_*(1-0.427)}{1+0.189 t_*}.
$$
The lower ratio increases with $t$. Thus also $B(\{w,u,v\})\le1-(h-1)/t$. For any other triple choose $b,c$ non-nearest, possible because the torus is bipartite. Since $B_a\ge1$ and all singletons cost at most $1+t$, the same inequality gives
$$
 B(\{a,b,c\})\le (1+t)(2g+0.31)-2g^2 .
$$
Indeed $(1+t)(X+Y)-2XY$ increases in each variable on $[0,g]^2$.

For any odd set $A$ of cardinality $r\ge3$ use
$$
 B(A)\le(1+t)\min\{r,r!!\, g^{(r-1)/2}\}.
$$
The first bound follows by the free cluster coloring argument in the source proof. For the second bound pair the mark $z$ with one of the $r$ sites and pair up the remaining sites. The spin moment is at most the sum over such pair products. This follows by the path switch with an even companion graph, choosing a deterministic partner of the first mark in its component, bounding by the sum over partners, and iterating. If two marks coincide one may simply pair them first, and all other terms are nonnegative. The $z$ sum costs at most $(1+t)\chi'_u$ and the other pairs are noncoincident. Here $r!!=r(r-2)\cdots1$.

### 4. A count of paths including collisions

Enumerate all simple paths from $u$ to $v$ of lengths 3, 5 and 7 that avoid $uv$ in the cubic graph. Tori sufficiently large contain precisely the same local paths. For each cut $i$ along a path of length $n$, assign the first $i$ edges to the first current and the rest to the second. Let $Y_p$ be the product of those colored counts and $x$ the cut vertex. The identity $mK^m/m!=K\,K^{m-1}/(m-1)!$ and the shifted parity sources imply
$$
 E Y_p=K^n B(\{x\})^2.
$$
The two currents shift independently to $x$ even for cuts at $u$ or $v$.

For $Y_pY_r$, let $D$ be the common **colored** edges. On each use $m^2=m(m-1)+m$. For a subset $I\subset D$ use $m$ on $I$ and the falling factorial on the others. If $x,y$ are the cut sites, the term is
$$
 K^{n_p+n_r-|I|} B(\{u\}\triangle\{x\}\triangle\{y\}\triangle\partial I_1)
 B(\{v\}\triangle\{x\}\triangle\{y\}\triangle\partial I_2),
$$
where $I_j$ are the edges of color $j$ and $\partial$ denotes odd boundary. This accounts for repeated uses of an edge. Distinct currents using the same spatial edge have separate factorials.

Group the 4,696 choices by $(n,\min(i,n-i))$, ordered lexicographically. Their counts are $8,8,88,88,88,1104,1104,1104,1104$. The enumeration uses all 22,052,416 ordered pairs. For speed, the first path is reduced by the group of eight signed transverse permutations and the optional reflection $x_1\mapsto1-x_1$ exchanging the endpoints and both current colors. This acts bijectively on the choices, preserving the groups. Under simultaneous transformation of both paths the two source factors are preserved or exchanged. The sum over all second paths is therefore constant on each first-path orbit. The checker uses the lexicographically least sorted edge list as representative and multiplies by its true multiplicity.

Let $Y=\sum_p w_pY_p$ with positive group weights. Set $e_p$ to the lower first moment obtained with the positive partial sum for $K_*$ and singleton lower bound $1$ at $u,v$ and $h$ elsewhere. Define $M=\sum_p w_pe_p$. In the second moment omit the full collision $I=E_p$ for $p=r$, whose exact contribution is $w_p^2 E Y_p$. Bound the remaining 38,014,584 terms from above with the preceding estimates, the indicated upper endpoint for $K$, and upper bounds on $t$ of 0.21482 and 0.22128 respectively. Add $\sum_p w_p^2e_p$ to this upper bound to obtain $S$. Writing $\Delta=EY-M\ge0$, we have
$$
 E Y^2\le S+(\max_p w_p)\Delta .
$$
The check $M\max_p w_p\le 2S$ implies $(M+\Delta)^2 S\ge M^2(S+(\max_p w_p)\Delta)$. Since $Y>0$ implies connection, Cauchy–Schwarz now gives $Q_L\ge(EY)^2/EY^2\ge M^2/S$. This retains the exact dependence of the diagonal on the unknown first moments.

| Range from $K_*$ | Weights in order | Certified lower bound on $Q_L$ |
|---|---|---:|
| through $0.21821$, below $K_c$ | 412896, 319432, 170688, 127817, 121154, 69681, 53649, 51895, 54272 | 0.091947366548 |
| through $0.225$, below $K_c$ | 383400, 291361, 139701, 101179, 95208, 48041, 34732, 32801, 34085 | 0.080437927258 |

These inequalities hold on sufficiently large tori for each compact subcritical segment. Integrate (2) there and take $L\to\infty$ to obtain (1). No limit of a current event at criticality is assumed.

### 5. Endpoints and control

Using $\chi(b)\to\infty$ as $b\uparrow K_c$, which follows from the exit criterion and the disjoint-shell argument above, gives
$$
 K_c\ge K_*-\tfrac12\log\left(1-\frac{X_*}{3(1-q)H}\right)
$$
with the first row's $q$ if $K_c\le0.21821$. If $K_c>0.21821$, the numerical lower bound follows directly. The verifier uses the exact rational moment ratio and lower Taylor sums to certify $K_c>0.2182028201297063$ in either case. For any subcritical trial $X=e^{2K}\ge X_*$ the second row gives $\chi(K)\ge[3(1-q)(X^{-1}-X_{\rm up}^{-1})]^{-1}$ provided $X<X_{\rm up}$, where $X_{\rm up}$ is the rational activity in the upper witness. For $K\ge K_c$ the row sum is infinite and the lower bound is automatic. The upper estimate at a subcritical $K$ close to $K_*$ follows from $1/\chi(K)\ge 1/H-6(1-q)(K-K_*)/X_*$ whenever the right side is positive. The function propagate prints each resulting bound.

As a separate normalization test the script deletes one edge from a four-cycle. The two forced segments on the remaining path have lengths $i,j$ with probabilities proportional to $t^i,t^j$. The remaining gap has $(3-i-j)_+$ edges, each covered by a positive count in at least one current with probability $t^2$ conditional on even parities. The script compares the resulting $Q$ with direct differentiation of $\chi=(1+t)^2(1+t^2)/(1+t^4)$ at $t=5/23$, replacing six by two in (2). This exact control checks the normalization and the source summation. The three-dimensional bound uses the separate counting proof above.

### Exact comparisons in propagation

All estimates use rational input. For $\exp(2k)$ at $k=0.21821,0.225$, we use terms through order 31 and bound the tail by the order-32 term divided by $1-2k/33$. For the final lower comparison use the terms through degree 29 of $\operatorname{atanh}(t_*)$ and terms through degree five of $-\log(1-s)/2$ for $s=X_*/[3H(1-q)]$, where $q$ is the exact first-row moment ratio. Both omitted tails are strictly positive. The displayed lower endpoint rounds down again. The integrated inequality also gives
$$
 47.444718370912<\chi(K_*)\le915636,\qquad
 \chi\big(\tfrac12\log(14/9)\big)>87.525608700009.
$$
The second quantity could be infinite. No phase inference at $14/9$ follows from that lower bound.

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
