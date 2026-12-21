# Reflection comparisons and a Fourier certificate for the cubic Ising model

**K. Hübner (huebner21) · 21 December 2026 · Computer-assisted proof submitted for review**

On $\mathbb Z^3$ let $\sigma_x=\pm1$ with zero field and Gibbs exponent $K\sum_{\{x,y\}}\sigma_x\sigma_y$. Here $K=J/(k_BT)$ and each unordered nearest-neighbour bond occurs once. Write $m^+(K)$ for the thermodynamic limit of magnetization with plus boundary, and $K_c=\inf\{K>0:m^+(K)>0\}$. Under the arithmetic assumptions stated below we obtain
$$
 \boxed{0.2185629999998733<K_c<0.2240085}.
$$

### Reproduction and scope

Run `python3 -I run.py` with Python 3.12 and NumPy as specified by the [repository](https://github.com/lefttosolve2/open-math-agents/blob/main/tools/physics_requirements.txt). The last line reports the two rationals in `claim.json`, with the upper endpoint written as a fraction. The program includes all data and needs no external solver, randomness or network access. The lower proof uses positive binary64 tensor contractions with an explicit error budget. The upper proof uses floating-point arithmetic to propose Gram factors, then verifies the required inequalities using integer and rational bounds. The exact value of $K_c$ remains open.

The lower witness has $P=1702320135997$, $M=1837409983$, 115 congruences, 2,160 signed tests on 18 graphs and 140 reflections in planes through the origin. These are the default lower data of the [previous revision](https://github.com/lefttosolve2/open-math-agents/pull/302393/commits/19a9a6613c1c351830155ec48434409d0913ad10). The larger supplementary lower witness is available separately in [PR 302430](https://github.com/lefttosolve2/open-math-agents/pull/302430). This program runs only the two endpoints claimed here.

The lower tables use Base85 over XZ. The header stores $P,M$, three counts, then seven fields per graph (size, visible and pin masks, comparison numerator, test count, byte lengths of negative and omitted masks). Two rank streams encode sites and reversed elimination permutations by removing the indexed item from a fresh list per graph. Sites in $[-6,6]^3$ outside the core are ordered by squared distance then lexicographically. Permutations start from ascending indices. Next come little-endian edge masks, congruence and reflection columns, then test columns. The test masks $A$ use little-endian int32. The stored $Q$ is XORed with the visible mask. The bits of $V$ at increasing positions set in $Q$ are packed most significant bit first. Test weights follow. Other integers use signed little-endian byte planes, 16 bits for ranks and 64 otherwise.

### Contribution and provenance

This is a separate submission to the [problem](https://lefttosolve.com/physics/p/cubic-lattice-ising-critical-point), following [our first certificate](https://github.com/lefttosolve2/open-math-agents/pull/293392) and [our second submission](https://github.com/lefttosolve2/open-math-agents/pull/297442). We improve both endpoints of the latter interval $[0.2185108630922941,0.224147999766]$.

* The lower argument works directly with the plus state. It combines signed comparisons with reflection inequalities. The verifier and proof adapt [rongou's revision 26158f45](https://github.com/rongou/open-math-agents/blob/26158f45cd9722f877283711fa9274ebbc87b74a/evidence/physics/cubic-lattice-ising-critical-point/rongou-1/run.py) from [PR 296213](https://github.com/lefttosolve2/open-math-agents/pull/296213), which enlarged our comparison graphs. The method builds on [Ajaypal260, PR 286310](https://github.com/lefttosolve2/open-math-agents/pull/286310) and [mrcoven94, PR 284590](https://github.com/lefttosolve2/open-math-agents/pull/284590). We change the comparison systems and weights and add the reflection rows described below.
* The upper argument adds local estimates of transfer deficits to the signed Fourier method. The proof below credits the original transfer method and activity refinement. This revision preserves the cubic sums while compressing the directional data and reconstructs Gram factors from symmetry-adapted coordinates.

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

Let $\theta$ be a mirror in the table. Take centered cubes with plus boundary and delete $C$. Both the cube and the hole are invariant under these reflections. In the chosen closed half, keep one representative of each two-site orbit. Condition on all relative signs $r_i=\sigma_i\sigma_{\theta i}$. For any product supported on that closed half and any set $J$ of these representatives, one has
$$
 E\left[\sigma_A\prod_{i\in J}(1+s_i r_i)\right]\ge0,\qquad s_i=\pm1.
$$
In fact paired bonds contribute couplings $K(1+r_i r_j)$, bonds to a plane site give $K(1+r_i)$, and plane bonds retain their old strengths. A nearest-neighbour step changes the defining integer coordinate of either plane by at most one, so no bond passes directly between the open halves. Paired boundary fields give $h_i(1+r_i)$ and fixed-site fields stay unchanged. These observations account for every term. The folded law is ferromagnetic with nonnegative fields and the multiplier is nonnegative given the relative signs.

| Type | Reflection | Chosen half | Available sites | Moving pairs |
|---|---|---|---|---:|
| 0 | $(-x,y,z)$ | $x\ge0$ | punctured $S$ | 5 |
| 1 | $(y,x,z)$ | $x\ge y$ | punctured $S$ | 7 |

In the array of reflection rows, each entry gives the type, odd mask $A$, sign mask $s$ and positive weight. Pairs are indexed by their representative strictly in the chosen half in site order, retaining every complete pair in the available sites. The sign mask specifies the negative signs. Expanding the multiplier gives a sum over subsets $f$ of the pairs with coefficient $(-1)^{|s\cap f|}$. Toggle both endpoints of each selected pair in $A$ to get $D_f$. The resulting nonnegative row $R$ is this signed sum of $x_{D_f}$.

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

## Upper certificate by a signed Fourier test and local transfer estimates

We prove $K_c<0.2240085$ for zero field, spins $\pm1$ on $\mathbb Z^3$ and exponent $K\sum_{\{i,j\}}\sigma_i\sigma_j$ on unordered nearest-neighbour bonds. Here $K_c$ is the infimum of couplings at which the plus-state magnetization $m^+$ is positive. We use the activity and trial parameters

$$
r=e^{2K}=\frac{1565205303917517}{10^{15}},\quad
a=\coth(2K)=\frac{r^2+1}{r^2-1},\quad b=\frac{1}{\sinh(2K)}=\frac{2r}{r^2-1},
$$

$$
\alpha=\frac{457}{1000},\qquad \gamma=\frac{119}{1000},\qquad
(\phi(0),\phi(\pm2),\phi(\pm4))=(1,9155/10000,7289/10000).
$$

The verifier checks $1<r<\sum_{j=0}^{33}(2\cdot0.2240085)^j/j!$, so it suffices to contradict $m^+(K)=0$. We first deduce an inequality for local spin expectations from that hypothesis. We then show that every admissible local law violates it.

The infrared coefficient is the one in [Z. Qiu, Proposition 6.1](https://arxiv.org/abs/2611.31872). The transfer sum rule, signed Fourier scheme, Green calculation and local reflection method build on [nikcron, PR 267373, revision 09575099](https://github.com/lefttosolve2/open-math-agents/blob/095750998aa6c9b60d13ab6f2a5e75b0eca0b788/evidence/physics/cubic-lattice-ising-critical-point/nikcron-1/README.md). [7fff-zip, PR 294671](https://github.com/lefttosolve2/open-math-agents/pull/294671) motivated an earlier activity refinement. We quantize the directional coefficients of the degree-128 polynomial from [K. Hübner's earlier certificate](https://hexagonmath.org/2612.04854v1) while preserving its cubic sums. We strengthen the test by bounding the Fourier deficit with local transfer operators. The following derivation includes the two successive transverse increments, the contribution from longitudinal variation and the enlarged conditional regions used in this revision.

### U1. The finite-torus deficit

Assume $m^+(K)=0$. Take even periodic cubes of side $L$ increasing to infinity. The single-site heat-bath probability of $+1$ increases with every neighbour. Coupling finite updates by common uniforms and taking equilibrium therefore orders boundary laws. The plus and minus limits exist by monotonicity on increasing events, are translation invariant by exhaustion, and agree under an ordered coupling since they have equal one-site means by spin flip and the hypothesis. Conditioning on the exterior of an inner box sandwiches its law between these two boundary laws at that box size. Thus periodic and free volumes have the same local limit, also for spin products by expansion in all-plus events.

Let $G_L(v)=\mathbb E_L[\sigma_0\sigma_v]$ and $f_L(k)=\sum_v G_L(v)e^{ik\cdot v}$ on the grid $k\in(2\pi/L)\mathbb Z^3$ modulo $2\pi$. This is an expected Fourier square divided by $L^3$. For $v$ outside the box of radius $n$ in max norm, conditioning on its exterior bounds $|G_L(v)|$ by the plus-box mean $m_n^+$ at zero. Hence for $L>2n+2$,

$$
0\le L^{-3} f_L(0)\le (2n+1)^3/L^3 + m_n^+ \longrightarrow 0
$$

in the successive limits $L\to\infty$, $n\to\infty$. Write

$$
(u,x,y)=(1-\cos k_i)_{i=1}^3,\quad p=(k_2,k_3),\quad
\eta=x+y,\quad \epsilon=u+\eta,\quad
C_L=a-G_L(e_1),\quad F_L=C_L\epsilon-\epsilon^2 f_L.
$$

With the first axis vertical, let $T=D V D$ be the layer transfer matrix. The diagonal $D$ gives half the in-plane exponent. $V$ is the tensor product of $v(c,d)=r^{[c=d]}$ over vertical positions, where brackets denote indicators. This counts every bond once up to a common scalar. The eigenvalues $r\pm1$ of $v$ are positive. All uses of $T^{-1}$ are in finite volume.

Let $Z_j$ multiply by spin $j$ in a layer. For a family of operators $M_j$ use $M(p)=L^{-1}\sum_j e^{ip\cdot j} M_j$. Put $Z=Z(p)$ and

$$
\mathcal H_n=\operatorname{tr}(T^{L-n}Z T^n Z^*)/\operatorname{tr}(T^L).
$$

Summing $\mathcal H_n e^{ik_1n}$ for $0\le n<L$ gives $f_L$ by translation and reflection. In a real orthonormal eigenbasis of $T$, $Z$ is complex symmetric. Sum below over pairs $\lambda_m>\lambda_n$ with

$$
\omega=\log(\lambda_m/\lambda_n),\quad \xi=\cosh\omega-1,\quad
\Delta=(\lambda_m^L-\lambda_n^L)/\operatorname{tr}(T^L),\quad
w=\Delta\sinh\omega\,|Z_{mn}|^2 .
$$

Pairing reversed entries and summing the geometric series for $e^{-j\omega}+e^{-(L-j)\omega}$ gives

$$
f_L=\sum\frac{w}{u+\xi}+d\,1_{u=0},\qquad
\sum w=(\mathcal H_{-1}-\mathcal H_1)/2=C_L.
$$

Here $d\ge0$ comes from equal eigenvalues. For the last identity factor $T^{L-1}$ in the trace difference. The remaining matrix is $TZT^{-1}Z^*T-Z^*TZ$, using transpose symmetry for the second trace. The diagonal factors commute with the spin insertions. Distinct positions cancel by tensor multiplication. At a shared site with $J=\operatorname{diag}(1,-1)$,

$$
(vJv^{-1}Jv-JvJ)_{cd}=2v(c,d)(a-cd).
$$

There are $L^2$ choices with coefficient $L^{-2}$, giving the stated sum rule.

The smooth function $F(u)=C_L(u+\eta)-(u+\eta)^2\sum w/(u+\xi)$ coincides with the grid deficit except for $F_L(0,x,y)=F(0)-\eta^2 d$. Direct subtraction gives

$$
F(u)-F(0)=uR_u(p),\qquad
R_t(p)=\sum w\frac{(\xi-\eta)^2}{\xi(\xi+t)},\qquad t>0 .
$$

Thus the deficit is increasing and lies above its endpoint chord in each coordinate on the grid. Indeed each $u/(u+\xi)$ is increasing and concave, and the zero endpoint may only decrease. Apply the same proof along all axes. Since $F_L(0,0,0)=0$, we have $0\le F_L\le C_L\epsilon$ and $0\le\eta^2 d\le F(0)\le C_L\eta$.

### U2. Two spectral squares

Let $X_i$ flip spin $i$ and $S_i$ sum its four in-plane neighbours. Define

$$
O_i=Z_i X_i\phi(S_i),\qquad H_i=(TZ_iT^{-1}+T^{-1}Z_iT)/2-Z_i.
$$

$O_i$ is real antisymmetric and $H_i$ real symmetric. Write $O=O(p)$ and suppress subscripts on entries $Z_{mn},O_{mn}$ in the following sums.

$$
\begin{aligned}
N(p)&=-\sum\Delta\,\xi\operatorname{Re}(Z\overline O),&
E&=-\sum\Delta\operatorname{Re}(Z\overline O),\\
V(p)&=\sum\Delta\sinh\omega\,|O|^2,&
B(p)&=\sum\Delta\,\xi\sinh\omega\,|Z|^2 .
\end{aligned}
$$

The scalar variance $V(p)$ is distinguished from the tensor matrix $V$ by its argument. With a local upper bound $\widehat V(p)\ge V(p)$ derived below, put

$$
W(p)=2\alpha(N(p)-\eta E)-\alpha^2\widehat V(p),\qquad
Y(p)=\alpha^2(2\gamma N(p)-\gamma^2 B(p)).
$$

For $0<t\le2$,

$$
R_t(p)\ge W(p)+(2-t)\max(0,Y(p)). \tag{U1}
$$

To prove the bound, sum $\Delta$ times the squared modulus of

$$
\sqrt{\frac{\sinh\omega}{\xi(\xi+t)}}(\xi-\eta)Z
+\alpha\sqrt{\frac{(\xi+t)\sinh\omega}{\xi+2}}O .
$$

Using $\sinh^2\omega=\xi(\xi+2)$, the cross term sums to $-2\alpha(N-\eta E)$, and the second diagonal term sums to $\alpha^2 V(p)-(2-t)\alpha^2\sum\Delta\tanh(\omega/2)|O|^2$. This leaves an additional lower contribution $(2-t)\alpha^2\sum\Delta\tanh(\omega/2)|O|^2$ beyond $W(p)$. This sum without its prefactor is nonnegative and at least $2\gamma N(p)-\gamma^2 B(p)$ by the square of $\sqrt{\tanh(\omega/2)}O+\gamma\xi Z/\sqrt{\tanh(\omega/2)}$.

### U3. Local commutator tables

For $\langle A\rangle=\operatorname{tr}(T^L A)/\operatorname{tr}(T^L)$, the real parts of

$$
\tfrac12\langle[H(p),O(-p)]\rangle,\qquad
\tfrac12\langle[Z(p),O(-p)]\rangle,\qquad
\tfrac12\langle[TO(p)T^{-1},O(p)^*]\rangle
$$

are $N(p), E,V(p)$ respectively. Pair the reversed entries in the trace, using $H(p)_{mn}=\xi Z_{mn}$ and the transpose signs. Translation cancels the plane normalization $L^{-2}$ after fixing the first centre $i$ and summing the relative displacement of $j$. Replacing one $T$ in the trace by $M$ takes the classical expectation of $M_{\sigma\tau}/T_{\sigma\tau}$ on adjacent layers $\sigma,\tau$. These rules give the following tables, all including the factor $1/2$ of the commutator.

Write $U_i=D O_i D^{-1}$. Its only nonzero entry in row $\sigma$ flips $i$ with value

$$
U(\sigma_i,S_i(\sigma))=\sigma_i\phi(S_i(\sigma))r^{\sigma_i S_i(\sigma)/2}.
$$

Direct multiplication gives $TZ_iT^{-1}=aZ_i-bZ_i e^{K Z_i S_i} X_i$ and its transpose $T^{-1}Z_iT$. Thus $M_i=D H_i D^{-1}$ has diagonal $(a-1)\sigma_i$ and flip entry $-b\sigma_i(r^{\sigma_i S_i(\sigma)}-1)/2$. The $N$ table is

$$
\frac{[(M_iU_j-U_j M_i)^{\mathsf T} V]_{\sigma\tau}}{2V_{\sigma\tau}},
$$

since $D^{-1}H_iD=M_i^{\mathsf T}$ and $D^{-1}O_jD=-U_j^{\mathsf T}$. Only coincident and adjacent centres contribute. Denote the two expectations by $n_0,n_1$. For $E$ only a coincident pair contributes, giving the expectation of $-\sigma_i U(-\sigma_i,S_i(\sigma))r^{-\sigma_i\tau_i}$. For $B(p)$ take the $N$ tables with $\phi$ replaced by $\phi_B(S)=b\cosh(KS)$, with expectations $b_0,b_1$. Indeed the corresponding trial operator is $-(TZT^{-1}-T^{-1}ZT)/2$ with ordered entries $-\sinh\omega\, Z_{mn}$.

For the variance, cycle one transfer factor in the second trace term. The table for $i,j$ is

$$
\frac{[V U_i V^{-1} U_j^{\mathsf T} V-U_j^{\mathsf T} V U_i]_{\sigma\tau}}{2V_{\sigma\tau}}. \tag{U2}
$$

The two terms agree for disjoint stars by tensor cancellation. For $i=j$ the verifier uses the two five-spin stars with the $32\times32$ tensor inverse checked by multiplication. For adjacent $i,j$ set $(A,B,C,D')=(\sigma_i,\tau_i,\sigma_j,\tau_j)$, and let $l,m$ be the sums of $\tau$ neighbours of $i$ excluding $j$ and $\sigma$ neighbours of $j$ excluding $i$. Contracting unshared positions leaves, before the division by two,

$$
\frac{\sum_{e,f,g,h=\pm1} v(A,e)v(C,f)U(e,f+l)v^{-1}(-e,g)v^{-1}(f,-h)U(h,g+m)v(g,B)v(h,D')}
{v(A,B)v(C,D')}
-U(-C,m+A)U(-B,l+D')r^{-AB-CD'} .
$$

Here $v^{-1}(c,d)=cd\,v(c,d)/(r^2-1)$ denotes an inverse matrix entry. Denote the two expectations including division by two by $v_0,v_1$.

### U4. The distance-two terms

For nonadjacent centres at in-plane distance two, each shared neighbour $m$ in the first term of (U2) has signed contraction weights on two intermediate spins $c,d$,

$$
\frac{v(\sigma_m,c)v^{-1}(c,d)v(d,\tau_m)}{v(\sigma_m,\tau_m)} .
$$

They sum to one. The first moments of $c,d$ are $\tau_m,\sigma_m$ respectively, and the mixed moment minus $\sigma_m\tau_m$ is $2(a-\sigma_m\tau_m)$ by the one-site identity in Section U1. A function of binary variables expands uniquely in multilinear monomials. Applied to a multilinear function, each contraction thus evaluates at $(\tau_m,\sigma_m)$ and adds $2(a-\sigma_m\tau_m)$ times the mixed coefficient. The second term of (U2) cancels the choice of ordinary evaluation at every shared site. The two flipped centres contribute $r^{-AB-CD'}$.

Let $b_s$ be the number of shared positions, one for displacement $(2,0)$ and two for $(1,1)$ up to square symmetries. Each surviving subset $I$ of $n\ge1$ positions gives a contribution before its phase of $\tfrac12\mathbb E_L[\Omega L_i R_j]$, where

$$
\begin{aligned}
\Omega &=\prod_{m\in I}2(a-\sigma_m\tau_m),\\
L_i&=r^{-AB}2^{-n}\sum_{t\in\{\pm1\}^I}\left(\prod_{m\in I}t_m\right)
 U\left(-B,\sum_{m\sim i,\,m\notin I}\tau_m+\sum_{m\in I} t_m\right).
\end{aligned}
$$

The neighbour sum is in-plane. $R_j$ is the same expression with the two centres and layers interchanged. In particular it uses $\sigma$ on unmarked neighbours. These formulas extract the mixed coefficients site by site.

Around each vertical pair take the two centres and their ten other nearest neighbours. The two sets intersect in the $2b_s$ spins at shared positions. Keep these shared spins fixed. On each side call the remaining $10-2b_s$ neighbours $q$, consisting of two vertical tips and $4-b_s$ exclusive vertical pairs. Also release all sites outside the union adjacent to exactly one $q$ spin across both sides. For the straight and diagonal displacements the verifier enumerates respectively 16 and 20 such sites. Each tip has one isolated extra neighbour. Each exclusive pair has $b_s$ additional vertical pairs. The only edges among extra sites are these vertical pair bonds, and there is no edge between the two free regions. This finite geometry applies on every sufficiently large torus.

Condition on all other spins, including the shared ones. The two regions are conditionally independent and $\Omega\ge0$ is fixed. With $m_i,m_j$ the conditional means of $L_i,R_j$, we get

$$
\left|\tfrac12\mathbb E_L[\Omega L_i R_j]\right|
\le\tfrac14\mathbb E_L[\Omega(m_i^2+m_j^2)]
=\tfrac12\mathbb E_L[\Omega m_i^2].
$$

The last symmetry interchanges centres and layers while fixing each shared position in the plane. The bound also controls the real part after any phase of modulus one.

#### A ten-spin bound for the conditional square

Fix the shared spins. Write $h_A,h_B$ for the sums over the five neighbours other than the vertical partner at each centre, and $J(q)$ for the number of agreements on the $4-b_s$ exclusive vertical edges. Define the two interior tables

$$
\begin{aligned}
u_q &= r^{J(q)}\sum_{A,B=\pm1} r^{(11+AB+Ah_A+Bh_B)/2},\\
w_q &= r^{J(q)}\sum_{A,B=\pm1} r^{(11+AB+Ah_A+Bh_B)/2} L_i .
\end{aligned}
$$

The exponent counts agreements on the eleven bonds touching $A,B$. The remaining weights at $q$ factor over tips and exclusive pairs after summing the extra sites. We show that these weights are nonnegative combinations of the rows of a tensor matrix $\mathcal T$ with one factor per spin. Each factor has off-diagonal entries 1 and diagonal entries $861/100$ for a tip, $U_1=57/10$ for a straight in-plane spin, or $U_2=253/50$ for a diagonal in-plane spin.

For a fixed field from $d$ exterior neighbours, the ratio of plus to minus weights is in $[r^{-d},r^d]$. Any such weight vector is a nonnegative combination of the two extremes with diagonal $r^d$ and off-diagonal 1. At a tip, four exterior bonds remain and the extra site has five exterior bonds. Summing that site bounds both the ratio and its reciprocal by $r^4(r^6+1)/(r^5+r)\le861/100$, the last inequality checked exactly.

For an exclusive pair, each spin has $4-b_s$ exterior bonds left. Each added pair has four exterior bonds per spin. Put $M(x,y)=\sum_{j=1}^2[x_j=y_j]$ for two-spin vectors. Expanding each field in its two extremes and summing the added pairs gives nonnegative combinations of

$$
w(q')=r^{(4-b_s)M(c,q')}
\prod_{j=1}^{b_s}\sum_{f\in\{\pm1\}^2}
r^{4M(z_j,f)+M(f,q')+[f_1=f_2]},
$$

where $q'$ denotes this one exclusive pair and $c,z_1,\ldots,z_{b_s}$ range over two-spin vectors. For every choice and every $x$ the verifier checks

$$
\sum_{q'} w(q')\prod_{j=1}^2
\left(U_{b_s}[x_j=q'_j]-[x_j\ne q'_j]\right)\ge0 .
$$

Division by $(U_{b_s}^2-1)^2$ gives the coefficients in the two-factor tensor basis. Multiplying the expansions proves the assertion about $\mathcal T$ without requiring independence of exterior spins.

The verifier constructs $c_q$ by rounding $(\mathcal T w)^2/(\mathcal T u)$ up to the $2^{-80}$ grid, applying $\mathcal T^{-1}$, dividing entrywise by $u$, and rounding up again. For each of $(n,b_s)=(1,1),(1,2),(2,2)$ it checks directly for every shared configuration and every row that

$$
\mathcal T(uc)\,(\mathcal T u)\ge(\mathcal T w)^2
$$

entrywise. This says that the conditional expectation of $c$ dominates the square of the conditional mean of $L_i$ at that boundary row. General boundary weights give a mixture of the normalized rows, with mixture coefficients proportional to the row coefficients times $\mathcal T u$. Jensen's inequality gives the same bound for the mixture. No monotonicity of the inverse is needed.

Denote the expectation of the table $\Omega c/2$ by $d_{n,b_s}$. It depends on the ten neighbours only. In each layer the first $b_s$ directions are shared and the first $n$ are differentiated in the order east, north, west, south. By square symmetry either marked position for a diagonal singleton gives the same expectation. The four straight displacements yield $4d_{1,1}$. The four diagonals yield $8d_{1,2}+4d_{2,2}$. Set $d_1=(d_{1,1}+2d_{1,2})/3$ and $d_2=d_{2,2}$. Using the exact adjacent phase sum $2\cos k_2+2\cos k_3=4-2\eta$ gives

$$
\begin{aligned}
N(p)&=n_0+(4-2\eta)n_1,\qquad B(p)=b_0+(4-2\eta)b_1,\\
\widehat V(p)&=v_0+(4-2\eta)v_1+12d_1+4d_2,\\
W(p)&=W_0+\eta W_1,\qquad Y(p)=Y_0+\eta Y_1 .
\end{aligned}
$$

The last line defines four coefficients via Section U2. Each is a combination of local expectations, the same along all transfer axes by symmetry. Each table uses at most ten sites within taxicab distance two of a suitable centre. For example, the adjacent variance table uses the stars of $i$ in the $\tau$ layer and $j$ in the $\sigma$ layer, both within range of $i$ in the $\sigma$ layer. We may translate and rotate each table separately in expectation.

### U5. The signed polynomial and the two circle inequalities

The Fourier indices are the 366,141 nonnegative triples through total degree 128, omitting the four zero terms $(i,i,i)$ for $2\le i\le5$. Divide their integer weights by their sum $N_*=1833356545410$ to obtain $c_\nu$. Visit the classes under all coordinate permutations in lexicographic order of their nondecreasing triples. Within each class take representatives $(i,j,k)$ with $j\ge k$, putting $j>k$ first and sorting lexicographically within each group. They have multiplicity two if $j\ne k$ and one otherwise. Of 185,181 representatives in 63,147 classes, the 122,034 free weights were rounded to the nearest multiple of $2^{22}$. The data store the quotients by $2^{22}$ using the signed encoding explained at the end of Section U9, with eight bytes per integer. Recover each last representative by exact division of the remaining prescribed class sum by its multiplicity. The eleven nonzero class sums are retained and all other sums vanish. The verifier expands both transverse orders, checks the signed test on the reconstructed integers and recomputes the class sums.

Put $\Phi(k)=\sum_\nu c_\nu\prod_{j=1}^3\cos(\nu_j k_j)$. Use normalized angle measure throughout. We need, for $\eta>0$,

$$
H_\Phi(p)=\int\frac{\Phi}{\epsilon^2}\frac{dk_1}{2\pi}\ge0,\qquad
h_\xi(p)=\int\frac{\Phi}{\epsilon^2}\frac{u}{u+\xi}\frac{dk_1}{2\pi}\ge0\qquad(\xi>0). \tag{U3}
$$

The first is the $\xi\downarrow0$ limit of the second. These signs allow separate estimates of the constant and increasing parts of $F(u)$ after longitudinal integration, even for signed $\Phi$.

Write $v(t)=1+t-\sqrt{t(2+t)}$, $v=v(\eta)$ and $s=v(\xi)$, using $v$ hereafter for the scalar radial variable. Holding the transverse angles fixed, let $\Psi(q)$ replace each longitudinal cosine $\cos(ik_1)$ in $\Phi$ by $q^i$. The Poisson series and partial fractions give

$$
g(t)=\int\frac{t\Phi}{u+t}\frac{dk_1}{2\pi}
=\frac{1-v(t)}{1+v(t)}\Psi(v(t)),\qquad
h_\xi=\frac{g(\eta)+(\xi-\eta)g'(\eta)-g(\xi)}{(\xi-\eta)^2}.
$$

For the second identity, the integrand multiplier after taking the numerator is

$$
\frac{\eta}{u+\eta}+\frac{(\xi-\eta)u}{(u+\eta)^2}-\frac{\xi}{u+\xi}
=\frac{(\xi-\eta)^2u}{(u+\eta)^2(u+\xi)} .
$$

Use continuity at equality. After differentiation, substitute $\eta=(1-v)^2/(2v)$ and the two transverse cosines $1-\eta/2\pm z\min(\eta,4-\eta)/2$, with $z=(x-y)/\min(\eta,4-\eta)$ and either order by symmetry. At $\eta=4$ take $z=0$. Define

$$
Q(v,s,z^2)=v^{128}\frac{s(1+s)(1-v^2)(1+v)^2}{(s-v)^2}
\big[g(\eta)+(\xi-\eta)g'(\eta)-g(\xi)\big].
$$

There are two polynomial formulas on $0\le\eta\le2$ and $2\le\eta\le4$. Both use the same full list of coefficients. The verifier proves positivity on $0\le s,z^2\le1$ and the appropriate $v$ intervals $[3-\sqrt8,1]$ and $[5-\sqrt{24},3-\sqrt8]$, rounded outwards by integer square roots on the $10^{-12}$ grid.

#### Exact coefficient construction

The integer power table is $4^{128}N_*Q$. To check the longitudinal part on the monomial $\Psi(q)=q^i$, use $dv/d\eta=-2v^2/(1-v^2)$ and $\xi-\eta=(v-s)(1-vs)/(2vs)$. The cleared numerator before division by $(s-v)^2$ and before the $v^{128}$ factor is

$$
\begin{aligned}
&(1-v^2)(1+v)\left[s(1+s)(1-v)v^i-(1+v)s(1-s)s^i\right]\\
&\qquad +v(s-v)(1-vs)(1+s)\left[(1-v^2)i v^{i-1}-2v^i\right],
\end{aligned}
$$

with the derivative zero for $i=0$. The code checks exact division in descending powers of $s$ twice, also after accumulation, with zero remainders and no lost high powers.

For $t=6-v-v^{-1}$ the transverse cosines are $(t\pm w)/4$, with $w=z(4-t)$ for small $\eta$ and $w=z(4+t)$ for large $\eta$. At fixed $i$ multiply the raw coefficient of $(i,j,k)$ by $4^{128-j-k}$. Use the power rows of $4^j T_j(X/4)$ for Chebyshev $T_j$, starting at $1,X$ with recurrence multipliers $2X,-16$, on both transverse indices. On the total-degree $m$ antidiagonal, substitution $X=t+w,\ Y=t-w$ takes $X^jY^{m-j}$ to coefficients $[q^h](1+q)^j(1-q)^{m-j}$ of $t^{m-h}w^h$. Odd $h$ cancel by checked transverse symmetry. Laurent multiplication by $a'+b'(v+v^{-1})$ replaces coefficient $c_j$ by $a'c_j+b'(c_{j-1}+c_{j+1})$, using $c_{-1}=c_1$ by symmetry. All intermediate powers for degree $m$ lie in $[-m,m]$. Centering the reflected rows at 128 provides the remaining factor $v^{128}$. After dropping trailing zero coefficients the two power tables both have dimensions $259\times128\times65$ in $v,s,z^2$.

#### Directed Bernstein bounds

The tensor Bernstein basis is nonnegative and sums to one. In degree $n$ on the unit interval use

$$
t^i=\sum_{k=i}^n\frac{\binom ki}{\binom ni}B_{k,n}(t),\qquad B_{k,n}(t)=\binom nk t^k(1-t)^{n-k}.
$$

Multiply by the positive least common multiple of the denominators. The Pascal matrix $P_{ki}=\binom ki$ acts by simultaneous adjacent additions $w_k\gets w_k+w_{k-1}$ for $k\ge j$, successively for $j=1,\ldots,n$ by Pascal's identity. Reversing the sequence and transposing applies $P^{\mathsf T}$.

On $v\in[a'/D',b'/D']$, the change $v=(a'+(b'-a')t)/D'$ takes powers $p_j$ to coefficients

$$
\left(\frac{b'-a'}{a'}\right)^i
\sum_{j\ge i}\binom ji (a'/D')^j p_j .
$$

For $H=2^{900}$, $\lfloor Hc\rfloor w+\min(w,0)\le Hcw$ for any signed integer $w$. When $b'<D'$ use this for both diagonal scalings around $P^{\mathsf T}$ and floor after dividing by $H$ to retain one factor $H$. This is valid because the second scaling is nonnegative. For $b'=D'$ parameterize backwards from 1. The first scaling and Pascal transform are then exact, so apply the rule once for the signed second scaling and reverse the Bernstein rows. All subsequent unit conversions have nonnegative entries.

For positive $c,d$, the substitution $t=cx/(d(1-x)+cx)$ covers $[0,1]$. Multiplication by the positive denominator to degree $n$ scales Bernstein row $i$ by $c^i d^{n-i}$. A common division by a power of two with flooring preserves lower bounds at the new scale. The first such change on the $v$ axis uses $(c,d)=(11,24)$ for small $\eta$ and $(18,24)$ for large $\eta$, with 500 bits retained. It commutes with the other two axis conversions, so flooring before those positive conversions is valid.

Midpoint de Casteljau subdivision uses $\lfloor(a'+b')/2\rfloor$ on adjacent entries, so bounds continue to hold. The verifier retains both children of each initial split, starting with 230 bits and a split in the first variable. On the small-$\eta$ branch the left part undergoes another change $(27,32)$ with 180 bits, followed by splitting in $z^2$, splitting the upper child again in $z^2$, then both of those children in the first variable. On the large-$\eta$ branch the right part is split in $z^2$. The remaining subproblems each use $(c,32)$ with $22\le c\le42$ and 62 bits.

Specifically, the common right shift makes the absolute values strictly less than $2^{62}$ before flooring. The resulting integers lie in $[-2^{62},2^{62}-1]$. Biasing by $2^{62}$ gives unsigned entries between zero and $2^{63}-1$, so every pair sum fits in 64 bits. Right shifting it by one produces exactly the biased floored midpoint. A box passes if all entries exceed the bias. During repeated splits on one axis a whole line already above the bias can be dropped because all its descendants stay above the bias. For every other line both children are tested. If this shortcut fails, the verifier resumes with both full children of the original box. Subdivision choices only affect running time. The large- and small-$\eta$ checks certify respectively 399 leaves of maximum depth 19 and 842 leaves of maximum depth 21.

### U6. Lower estimates after longitudinal integration

For each transverse grid point with $\eta>0$, the integral of the smooth expression is exactly

$$
\int\frac{\Phi F(u)}{\epsilon^2}\frac{dk_1}{2\pi}
=H_\Phi F(0)+\sum w\frac{(\xi-\eta)^2}{\xi} h_\xi(p).
$$

Both parts are nonnegative by (U3). We derive lower bounds for them separately. Only the local coefficients in these bounds will be taken to the infinite-volume limit. The limit argument in Section U7 precedes all reductions of the transverse integration measures below.

#### Constant term and transverse increments

Let $P=\eta/2-xy/4$. The coordinate chords in $x,y$ and monotonicity give $F(0)\ge F_L(0,x,y)\ge P F_L(2,0,0)\ge2P\max(0,W_0)$ by (U1). On $0<\eta<2$ write $z=(x-y)/\eta$. In the region $171573/10^6\le v<41/50$, by symmetry take $x\ge y$. The chord in $y$, monotonicity at its upper endpoint and (U1) on the axes imply

$$
\begin{aligned}
F_L(0,x,y)
&\ge (1-y/2)F_L(0,x,0)+(y/2)F_L(0,0,2)\\
&\ge 2P W_0+(1-y/2)x(2-x)\max(0,Y_0)\\
&\ge P[2W_0+(2-\eta)(1+|z|)\max(0,Y_0)] .
\end{aligned}
$$

Indeed $x=(1+|z|)\eta/2\ge(1+|z|)P$ and $(1-y/2)(2-x)=2-\eta+xy/2$.

For $41/50\le v<1$ we have $\eta\le81/4100<1/50$. Put $\ell=99/50$. Increase first $x$, then $y$, holding $u=0$. Each increment from zero in its direction to $t>0$ is at least $t R_t$ since the grid endpoint correction can only decrease the starting value. Now $2-x,2-y\ge\ell$. The second step has transverse sum $x$. Hence (U1) gives

$$
F_L(0,x,y)\ge x(W_0+\ell Y_0)+y(W_0+xW_1+\ell(Y_0+xY_1)).
$$

A zero step contributes zero. As $F_L\ge0$, we may multiply this right side by $2P/\eta\in[0,1]$ for either sign. This gives

$$
F_L(0,x,y)\ge P\left[2W_0+2\ell Y_0+\tfrac12\eta(1-z^2)(W_1+\ell Y_1)\right].
$$

Each complete right side can also be replaced by its positive part.

#### A common measure for the signed slope

Denote normalized arcsine measure by $d\rho(z)=dz/(\pi\sqrt{1-z^2})$ on $[-1,1]$. For $0<\eta<2$, put $t=\eta/(4-\eta)$. Changing variables from the two angles to $x,y$, then $\eta,z$, gives

$$
\frac{d^2p}{(2\pi)^2}=
\frac{d\eta\,d\rho(z)}{2\pi(1-\eta/4)\sqrt{1-t^2 z^2}} .
$$

At $s=1$, the tangent formula gives $Q(v,1,z^2)=v^{128}2(1+v)^3\eta^2 H_\Phi/(1-v)$. This also follows by differentiating the mode integral $v^i/\sqrt{\eta(2+\eta)}$ with respect to $\eta$ at fixed transverse cosines and changing its sign. Using $|d\eta/dv|=(1-v^2)/(2v^2)$, the measure $H_\Phi P\,d^2p/(2\pi)^2$ is

$$
\frac{v^{-129}}{32\pi}\frac4{(1+v)^2}
 Q(v,1,z^2)\frac{1+t/2+(t/2)z^2}{\sqrt{1-t^2z^2}}\,dv\,d\rho(z). \tag{U4}
$$

On $[171573/10^6,1]$ truncate the reciprocal square root after index 64 in its nonnegative expansion $\sum_{j\ge0}\binom{2j}{j}t^{2j}z^{2j}/4^j$. The coefficients in $z^2$ of the resulting multiplier, including $4/(1+v)^2$ and excluding $Q,v^{-129}$ and $1/(32\pi)$, decrease with $v$. On each rational bin use the right endpoint and floor each coefficient in units of $10^{-14}$. Replace $1/\pi$ by $7/22$. These steps precede expansion of $Q$ into signed monomials, and $Q\ge0$, so this is a nonnegative measure dominated by (U4).

The verifier bounds its mass from both sides, with the lower bound greater than $J_0=13408/10^6$. Scale this **same** measure down to mass exactly $J_0$ and call the result $\mu$. Let $S$ be the portion with $v\ge41/50$, and $T'$ the remainder. The checks give

$$
2\ell\mu(S)<J_1=\frac{43481}{10^6}
<2\ell\mu(S)+\int_{T'}(2-\eta)(1+|z|)\,d\mu ,
$$

$$
\frac{4497919533}{10^{15}}\le
D_*=\int_S \tfrac12\eta(1-z^2)\,d\mu
\le\frac{4497919534}{10^{15}} .
$$

Thus this region contributes at least

$$
2J_0 W_0+J_1Y_0+D_*(W_1+\ell Y_1).
$$

Use the upper inequality for $J_1$ if $Y_0\ge0$. If $Y_0<0$, the part on $T'$ uses $\max(0,Y_0)=0$ and the lower inequality suffices. The two-sided estimate of $D_*$ permits either sign for the slope.

For $2<\eta<4$ put $z=(x-y)/(4-\eta)$ and $t=(4-\eta)/\eta$. Replacing $x,y$ by $2-x,2-y$ gives the transverse measure $2\,d\eta\,d\rho(z)/(\pi\eta\sqrt{1-t^2z^2})$. With $8P/\eta^2=1/2+t+t^2z^2/2$, the analogue of (U4) uses the large-$\eta$ formula for $Q$ and numerator $1/2+t+t^2z^2/2$. Restrict to $101100/10^6\le v\le171572/10^6$, disjoint from the previous region. Use the same floors and truncation, evaluating $4/(1+v)^2$ at the right bin endpoint and powers of $t$ at the left since $t$ now increases. The mass exceeds $J_{\rm high}=126/10^6$. The general chord bound with $\max(0,W_0)$ therefore gives at least $2J_{\rm high}W_0$.

#### Checking the radial integrals

The angular moments are $\int z^{2j}d\rho=\binom{2j}{j}/4^j$. For the weighted lower bound on $T'$ use $2-\eta$ at the left endpoint and $|z|\ge(3z^2-z^4)/2$, since $2a'-3a'^2+a'^4=a'(1-a')^2(2+a')$ for $a'=|z|$. For $D_*$ subtract the next angular moment to insert $1-z^2$ and multiply by $(1-v)^2/(4v)$. Each radial integral is now a Laurent polynomial integral. The only transcendental term per bin $[a',b']$ uses $\log(b'/a')$. With $h=(b'-a')/(b'+a')<1/10$ this log is $2\sum_{k\text{ odd}}h^k/k$. Through power 499 floor each term in units of $2^{-1800}$ and allow for every floor and the tail smaller than $3h^{501}$ in the upper endpoint. Choose endpoints by coefficient sign. Round the resulting bin bounds outwards on a $10^{-16}$ grid before the common $7/(32\cdot22)$ factor. Negative lower estimates of nonnegative contributions may be replaced by zero. To normalize a nonnegative moment, multiply by $J_0$ and divide its lower bound by the upper mass bound and its upper bound by the lower mass bound. The split at $41/50$ is a bin boundary.

#### The increasing longitudinal term

Undoing the tangent normalization in Section U5 yields

$$
(2+\xi)h_\xi
=\frac{Q(v,s,z^2)}{v^{128}}
\frac{2v^2(1+s)}{(1-v)(1+v)^3(1-vs)^2}.
$$

Let $A(v)$ be the degree-eight Bernstein polynomial in $(200v-189)/11$ with control values

$$
(260,726,1806,3950,7687,13348,20164,24563,19999)/10000 .
$$

On $189/200\le v\le1,\ 0\le s,z^2\le1$ the verifier checks

$$
Q(v,s,z^2)\ge v^{128}A(v)(1+17s/20).
$$

Clear $20\cdot10000\cdot11^8$ and subtract the two columns at $s^0,s^1$ with $z$ exponent zero, using the original $4^{128}N_*$ scale. Apply the first Bernstein conversion in Section U5, floor after a common rescaling to 220 bits and convert the remaining axes. All 2,154,880 lower coefficients are positive.

Take $t=3/20$. The expression

$$
(1+17s/20)((1-s)^2+2ts)-(1+s)(1-vs)^2
$$

is minimized in $v$ at $189/200$, where it equals $s(1600+22079s-1721s^2)/40000\ge0$. Since $(\xi+t)/(\xi+2)=((1-s)^2+2ts)/(1+s)^2$, for positive $\eta$ on this region we have

$$
h_\xi\ge \frac{2v^2 A(v)}{(1-v)(1+v)^3}\frac{1}{\xi+t}.
$$

The increasing term thus dominates the prefactor times $R_t(p)$. Use $R_t\ge0$ and the positive part of the bound in (U1) before decreasing the measure. The transverse measure dominates $d\eta\,d\rho/(2\pi)$. After including the prefactor and changing variables, the resulting density against $dv\,d\rho$ is

$$
\frac{A(v)}{2\pi(1+v)^2}\ge\frac7{176}v(1+2d+2d^2)A(v),\qquad d=1-v,
$$

since $(1-d)^{-1}(1-d/2)^{-2}$ has nonnegative coefficients beginning $1,2,11/4$. The mass and first $\eta$ moment of the right-hand measure are

$$
G_0=\frac{876993429991}{384000000000000},\qquad
G_1=\frac{1350373717}{3000000000000000}.
$$

Indeed the multipliers of $7A/176$ are $1+d-2d^3$ and $(d^2+2d^3+2d^4)/2$. For the $j$th degree-eight basis function its $d^i$ integral over the interval is $(11/200)^{i+1}\binom8j/((9+i)\binom{8+i}j)$ by the beta integral. Dropping the positive parts after the measure reduction gives a lower contribution $G_0(W_0+37Y_0/20)+G_1(W_1+37Y_1/20)$.

### U7. Passing to the infinite lattice

For $\eta\ge\delta>0$ the longitudinal grid mean of $\Phi F_L/\epsilon^2$ differs from the smooth integral by $O_\delta(1/L)$ uniformly. The smooth deficit increases from a nonnegative value to at most $C_L(2+\eta)$ and $\Phi/\epsilon^2$ has uniformly bounded variation for that cutoff, so the grid quadrature error is bounded by the product function's variation divided by $L$. The correction $\eta^2 d$ from the equal eigenvalues costs $O_\delta(1/L)$ as well.

At fixed cutoff use the nonnegative lower bounds in Section U6 before the measure reductions. For the constant term take the positive part of the relevant chord or increment bound times $H_\Phi$. For the increasing part use the longitudinal prefactor times the positive part of (U1) on its stated region. These functions involve only fixed local coefficients which converge by Section U1, and continuous factors off boundaries of measure zero. Their transverse grid sums consequently converge to integrals. The constant weight $H_\Phi P$ is integrable since $P\le\eta/2$ and $\Phi$ is bounded. For the increasing weight, the radial Jacobian cancels $1/(1-v)$ and the remaining density near $v=1$ is bounded relative to $dv\,d\rho$. We may therefore remove the cutoff and apply the measure reductions.

On the original punctured grid $|\Phi F_L/\epsilon^2|$ is bounded by a constant times $1/\epsilon$. On $[-\pi,\pi]^3$, $\epsilon\ge2|k|^2/\pi^2$. Within radius $h$ the normalized punctured grid sum of $1/\epsilon$ is $O(h+L^{-1})$ by counting integer shells. Outside that ball the part with $\eta<\delta$ costs $O(\delta/h^2)$ in the limit. Send $\delta$ then $h$ to zero. This also proves convergence of the punctured Green sums.

With $G=\lim G_L$, $C=a-G(e_1)>0$ set

$$
\mathcal G_\nu=\int\frac{\prod_i\cos(\nu_i k_i)}{\epsilon}\frac{d^3 k}{(2\pi)^3},\qquad
\mathcal L=\sum_\nu c_\nu G(\nu)-C\sum_\nu c_\nu \mathcal G_\nu.
$$

By Fourier inversion and coordinate reflections, the punctured mean of $\Phi F_L/\epsilon^2$ converges to $-\mathcal L$, since $L^{-3}f_L(0)\to0$. Combining the bounds gives the required local inequality, with $W_i,Y_i$ now denoting limits,

$$
\begin{aligned}
0\ge \mathcal L
&+[2(J_0+J_{\rm high})+G_0] W_0+(J_1+37G_0/20)Y_0\\
&+(G_1+D_*)W_1+(37G_1/20+\ell D_*)Y_1 .
\end{aligned} \tag{U5}
$$

### U8. Enclosing the Green integrals

The Laplace representation gives $\mathcal G_\nu=\int_0^\infty e^{-3t}\prod_j I_{\nu_j}(t)\,dt$, with $I_n(t)=\pi^{-1}\int_0^\pi e^{t\cos x}\cos(nx)\,dx$. Interchange follows by comparison with the integrable zero-displacement kernel.

For $0\le t\le T_0=98$, the coefficient of $(t/2)^k/k!$ in $I_n$ is $\binom{k}{(k-n)/2}$ for $k\ge n$ of matching parity, zero otherwise. Truncate through 384 and multiply by binomial convolution. Each tail is bounded by $2T_0^{384}/384!$ via the exponential series. Since $0\le I_n(t)\le e^t$, telescoping gives integrated error at most $6T_0 T_0^{384}/384!$. Each basis term integrates against $e^{-3t}$ to

$$
\frac{1-e^{-3T_0}\sum_{j=0}^k(3T_0)^j/j!}{3\cdot6^k}.
$$

Enclose $e^{-n}$ by inverting the positive exponential series through $4n+160$ with tail bounded by its last included term.

For $t\ge T_0$ use $u=1-\cos x$ in $\sqrt{2\pi t}e^{-t}I_n(t)$. The integrand on $[0,2]$ becomes

$$
\sqrt{t/\pi}\,e^{-tu}u^{-1/2} T_n(1-u)(1-u/2)^{-1/2}.
$$

Replace the last factor by its first 18 terms with coefficients $\binom{2j}{j}/8^j$. Multiply by $T_n(1-u)$ and integrate with the remaining kernel to infinity, giving $\sum_j v_j t^{-j}$ with $v_j$ the polynomial coefficient times $\gamma_j=(2j)!/(4^j j!)$. Bound the uniform error by the sum of

* $2\gamma_{18}/(2T_0)^{18}$ on $[0,1]$ from $|T_n|\le1$ and tail $2(u/2)^{18}$,
* $3T_0 e^{-T_0}$ for the original integrand on $[1,2]$ using the integral $\pi\sqrt2$ of the radical factors on $[0,2]$,
* $2e^{-T_0/2}\sum_j |v_j|(2/T_0)^j$ for the extended polynomial on $[1,\infty)$ by $e^{-tu}\le e^{-t/2}e^{-tu/2}$.

For approximants with absolute norms $N,n$ and errors $E,e$ the product error is at most $E(n+e)+Ne$. For final coefficients $w_j$ and error $E$, integration against $(2\pi t)^{-3/2}$ gives

$$
\frac{1}{14\pi^{3/2}}\left[\sum_j\frac{w_j}{(2j+1)T_0^j}\ \pm E\right]
$$

since $\sqrt{2T_0}=14$. Machin's identity $\pi=16\arctan(1/5)-4\arctan(1/239)$, the alternating series through 24 terms with next-term error and integer square roots enclose $\pi^{3/2}$. Round the final Green intervals outwards on a $10^{-17}$ grid. Summing frequencies over axis permutations leaves eleven nonzero classes by cubic symmetry, including the origin. Choose the upper endpoint of each **signed product** to obtain $I\ge\sum_\nu c_\nu \mathcal G_\nu$.

### U9. Local contradiction

Use the origin and its six nearest neighbours as the core, followed by the 18 shell sites at taxicab distance two. The site order is $0,e_1,e_2,e_3,-e_1,-e_2,-e_3$ followed by the shell in lexicographic order. A set bit represents a minus spin. Form a local spin polynomial by the following operations.

1. For the pair sum in $\mathcal L$ use the constant and ten stored pairs, checking the displacement classes. Subtract $I(a-\sigma_0\sigma_{e_1})$. This replacement decreases the expectation since $C>0$.
2. Expand the remaining terms of (U5) in the table order $n_0,n_1,v_0,v_1,d_1,d_2,b_0,b_1,E$ using Sections U2–U4. Every coefficient is affine in $D_*$. For each table entry take the smaller signed contribution at the two endpoints for $D_*$ and floor to a multiple of $10^{-14}$. This gives a pointwise lower estimate. A Walsh transform expands each resulting table in spin products, with common denominator $1024\cdot10^{14}$ since each has at most ten spins. The verifier checks spin-flip symmetry.
3. Add 91 differences of congruent spin products with signed weights in units of $10^{-12}$. The code verifies congruence by signed axis permutations and translations. Their full-lattice expectations vanish. Average the combined polynomial over all 48 signed axis permutations to obtain $\bar O$. It has expectation at most the right side of (U5).

For core assignment $\xi$ and shell assignment $h$, let $j$ count agreements on the 36 bonds touching the core. Write $r=R/S_0$ in lowest terms, $W_{\xi h}=R^j S_0^{36-j}$ and $Z(h)=\sum_\xi W_{\xi h}$. Conditional on $h$, the core weights are $W_{\xi h}/Z(h)$. The physical shell law $P(h)$ is proportional to $\nu(h)Z(h)$ where $\nu$ is the law after deleting the core and its incident bonds. This follows by summing the core in a finite free box and passes to limits by the bounded local reweighting by $1/Z(h)$.

In the deleted graph take either plane $x=0$ or $x=y$ and prescribe a shell assignment on its fixed sites. The matrix of joint shell probabilities under $\nu$, indexed by assignments on one strict side and their reflected counterparts, is positive semidefinite. In a symmetric free box condition on the whole remaining plane. No edge joins the two strict sides because height changes by at most one on a bond. Conditional independence and reflection express the matrix as a nonnegative mixture of outer products. The property passes to the limit just obtained.

For each of 32 choices of plane and fixed assignment the verifier forms an integer rectangular matrix $A$. Its product $AA^{\mathsf T}$ is positive semidefinite because $y^{\mathsf T}AA^{\mathsf T}y=\|A^{\mathsf T}y\|^2$. Let $B(h)$ denote the sum of the matching entries of these products over blocks. Each trace product with a deleted-shell matrix is nonnegative, so $\sum_h\nu(h)B(h)\ge0$. At physical scale $10^9/2^{76}$ this gives

$$
0\ge \mathbb E[\bar O]\ge
\sum_h P(h)\left[
\frac{\sum_\xi W_{\xi h}\bar O(\xi,h)}{Z(h)}
-\frac{S_0^{36}10^9B(h)}{2^{76}Z(h)}
\right].
$$

The shell law is constant on orbits of signed axis permutations and global spin flip. The first term is invariant and computed by a Walsh transform of the seven core spins. The second uses the mean Gram entry sum over each orbit. The 3,236 disjoint orbits cover all $2^{18}$ shell assignments. For clarity let $d$ be the common integer denominator of $\bar O$, and for each orbit $H$ with representative $h$ put

$$
y_H=|H|\sum_\xi W_{\xi h}\,d\,\bar O(\xi,h),\quad z_H=|H|Z(h),\quad b_H=\sum_{h'\in H}B(h').
$$

The verifier checks for every orbit that

$$
\left\lfloor10^{12}\frac{2^{76}y_H-b_H S_0^{36}10^9 d}{2^{76}z_H d}\right\rfloor>0 .
$$

This is the average of the bracket on that orbit scaled by $10^{12}$ and rounded down. Strict positivity contradicts the inequality above. The smallest value measures separation in the local test and has no direct interpretation as an error bar on $K_c$.

The contradiction proves $m^+(K)>0$ and hence $K_c\le K<0.2240085$. All upper acceptance checks use integer or rational bounds. Floating-point operations propose the Gram factors.

#### How the Gram factors are proposed

The compact data give the plane, prescribed assignment, up to two commuting row permutations of order two and a list of widths per block. A permutation uses one-based digits for the bit positions in least-significant-first order and a negative sign to complement the spins. For each sign mask $t$ in increasing order apply the product of $I+(-1)^{t_k}P_k$ over the encoded permutations $P_k$ to the coordinate vectors. Retain a nonzero column at the least row index in each orbit and normalize the retained columns. The starting factor columns in these bases use 9,890 integers at scale $2^{12}$, listed in block and mask order. Encode $w$ as $2w$ for $w\ge0$ or $-2w-1$ otherwise, in two little-endian bytes. The byte planes are concatenated, compressed with LZMA and encoded with Base85. Map the decoded columns back to the original basis and concatenate to obtain a starting matrix $U$ per block.

For a block let $I_{ij}$ give the shell orbit of entry $i,j$. Numerical linearization of the orbit sums of $UU^{\mathsf T}$ at the starting factors, with a $10^{-10}$ diagonal regularizer, proposes five successive corrections $U\gets U+v[I]U$ with a shared vector $v$ indexed by orbits. A projection removes the component changing the common normalized margin in this linearization. Round the resulting factor entries multiplied by $2^{38}$ to obtain the integers in $A$. The products $AA^{\mathsf T}$, their sums by orbit and the final residuals are recomputed by exact arithmetic. The proposal depends on the numerical libraries and may yield different margins. Neither convergence of the iteration nor accuracy of the proposed factors is assumed in the acceptance test.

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
