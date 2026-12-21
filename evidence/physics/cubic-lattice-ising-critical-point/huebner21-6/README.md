# An exterior-field test for the simple-cubic Ising transition

**K. Hübner (huebner21) · 21 December 2026 · Computer-assisted lower bound for review**

For spins $\sigma_x=\pm1$ on $\mathbb Z^3$ use the zero-field weight $\exp(K\sum_{\{x,y\}}\sigma_x\sigma_y)$ with one term per unordered nearest-neighbour bond, $K=J/(k_BT)$. Let $m^+(K)$ be the infinite-volume plus magnetization and $K_c=\inf\{K>0:m^+(K)>0\}$. Under the binary64 assumptions below the certificate gives
$$
 \boxed{0.2189014134695880<K_c\le0.2528}.
$$

The direct positive comparison gives $K_c>0.2189010399998655$. Bounding the susceptibility jointly with the nearest-neighbour correlation gives the stronger displayed number. The other endpoint is the published [Fröhlich, Simon and Spencer (1976)](https://math.caltech.edu/SimonPapers/65.pdf) allowance for one-sided submissions in the [problem statement](https://lefttosolve.com/physics/p/cubic-lattice-ising-critical-point). It is printed directly. No critical exponent or numerical estimate of the critical coupling is assumed.

Run `python3 -I run.py` with assertions enabled and [the specified NumPy](https://github.com/lefttosolve2/open-math-agents/blob/main/tools/physics_requirements.txt). The program needs no other file or network access. The final stdout line gives the rational interval in `claim.json`. Diagnostics go to stderr. Base85 and XZ encode only JSON integers and arrays in eight fields. In order these are $P,M$, congruences, ordinary reflections, comparison graphs, path rows, the two path numerators with denominator $2^{36}$, and the even source tests.

## Contributions and attribution

The immediate predecessor is [Hübner #327468](https://github.com/lefttosolve2/open-math-agents/pull/327468), with the [verifier and proof at 24fd9b65](https://github.com/huebner21/open-math-agents/tree/24fd9b65cc00e065907c9483eecefecc66010029/evidence/physics/cubic-lattice-ising-critical-point/huebner21-5). See also the [companion preprint](https://hexagonmath.org/2612.04854v1), sections 2 and 3. That certificate gave $K_c>0.2189014059427234$. This revision keeps its entire odd witness, even masks and arithmetic requirements. It refits the 556 even weights with the new shell test by linear programming, retaining 371 nonzero multipliers. Only the resulting integers enter verification. It averages over the 18 shell spins at bounded exterior fields, changes the slope of the joint test and integrates a temperature-dependent odds bound. The improvement is $7.5268646\times10^{-9}$. The results and explanations of the earlier construction are retained below.

This calculation builds directly on [magnusbjorklof #324839](https://github.com/lefttosolve2/open-math-agents/pull/324839), which reported $K_c>0.2188950000000360$. That submission introduced the two-bond conditional paths, changed the auxiliary temperatures and refitted the tests. We use its [data at 046bf871](https://github.com/magnusbjorklof/open-math-agents/blob/046bf87146f19f510bd5a21fcd7b3aca5ddcf0cb/evidence/physics/cubic-lattice-ising-critical-point/magnusbjorklof-1/run.py), retaining the comparison ratio $1703404041737/2^{40}$ and 19 of the 22 graphs. We dropped the three graphs with zero selected rows. The geometry and contraction code originated in the earlier line described below.

* [nikcron #267373](https://github.com/lefttosolve2/open-math-agents/pull/267373) used signed two-copy comparisons on a punctured lattice. [TheBeems #271625](https://github.com/lefttosolve2/open-math-agents/pull/271625) separated the physical and auxiliary temperatures. See also [Nyovelt #280186](https://github.com/lefttosolve2/open-math-agents/pull/280186) for larger comparison domains.
* [mrcoven94 #284590](https://github.com/lefttosolve2/open-math-agents/pull/284590) used the seven-site deletion, congruences and signed graph tests. [Ajaypal260 #286310](https://github.com/lefttosolve2/open-math-agents/pull/286310) computed joint marked-spin tables and transformed them to recover moments. [rongou #296213](https://github.com/lefttosolve2/open-math-agents/pull/296213) enlarged the comparison graphs by adding bonds and short paths. The implementation descends in part from [rongou's code](https://github.com/rongou/open-math-agents/blob/26158f45cd9722f877283711fa9274ebbc87b74a/evidence/physics/cubic-lattice-ising-critical-point/rongou-1/run.py).
* Our [#293392](https://github.com/lefttosolve2/open-math-agents/pull/293392) and [#297442](https://github.com/lefttosolve2/open-math-agents/pull/297442) developed orbitwise error bounds and susceptibility comparisons. [#302393](https://github.com/lefttosolve2/open-math-agents/pull/302393) introduced the reflection rows in this line and supplied the 22-graph family. Its extended lower witness became [#302430](https://github.com/lefttosolve2/open-math-agents/pull/302430). The verifier here modifies the [combined program at 19a9a661](https://github.com/huebner21/open-math-agents/blob/19a9a6613c1c351830155ec48434409d0913ad10/evidence/physics/cubic-lattice-ising-critical-point/huebner21-3/run.py). The core, comparison, contraction and error sections below adapt those proofs, including material retained in #324839.
* In #327468 we reinforce paths by parallel detours, average over the allowed choices with an exact correction, refit the tests and add an even certificate for the field derivative. A two-copy inequality eliminates the remaining local correlation. The 115 congruence and 531 ordinary reflection masks are inherited. Of 2,350 path masks and 479 signed tests counted with their original graph index, 434 and 241 respectively occur in #324839. The numerical search added violated rows and refitted multipliers jointly. Replay uses only the stored integer witnesses.

For related finite certificates see [Z. Qiu, arXiv:2611.31872](https://arxiv.org/abs/2611.31872). K. Hübner directed this work. OpenAI Codex (GPT-6) was used extensively to develop arguments, search for prior work, implement the search and verifier, draft the text and run checks. This contribution is primarily AI-generated. Internal checks do not constitute independent peer review. No Lean verification is claimed.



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

### Reinforced conditional paths

A path row specifies the same ordinary reflection data for a central mirror and includes the extra product
$$
 \prod_{(i,z,j)\ {\rm retained}}(1-\rho\sigma_i\sigma_j).
$$
We follow #324839 in enumerating fixed-plane sites $z$ with $|z|_1=3$ and exactly two shell neighbours in the chosen closed half. On the coordinate mirror this gives eight paths of two fixed-plane bonds. On the diagonal mirror it gives four candidates with one moving endpoint each. A moving endpoint must have prescribed relative sign $+1$ for its path to be retained. Use
$$
 U=2^{40},\quad P=1703471429734,\quad K=a=\tfrac12\log(P/U),\quad t=(P-U)/(P+U).
$$
A central reflection preserves the punctured lattice. Condition on the products of spins at each moving pair. In the retained half the fields are nonnegative and every folded coupling is nonnegative. The odd observable may use any spin product on the retained closed half. Its sign-event factor is a product of terms $1\pm\sigma_i\sigma_{\theta i}$, with $\theta$ the mirror. These select the specified relative signs. Work first in symmetric plus boxes containing all the comparison paths, then exhaust. The same argument works in a uniform nonnegative field, since a moving pair contributes field $h(1+r_i)$ for relative sign $r_i$.

On the fixed coordinate plane $x=0$ write the other coordinates as pairs. Consider
$$
 a_0=(2,0),\quad b_\pm=(1,\pm1),\quad z_\pm=(2,\pm1).
$$
Use the two paths $a_0,z_\pm,b_\pm$. Reinforce **one** of their first edges by the parallel route
$$
 a_0,\ (3,0),\ (3,\pm1),\ z_\pm .
$$
Rotate about the origin at the other three cardinals, with independent choices. Each selection uses 28 distinct surviving bonds. The verifier checks all 16 selections, using the same two-bond endpoints as #324839. The simple and reinforced two-terminal correlations in the independent auxiliary graphs are
$$
 t^2,\qquad t\,\frac{t+t^3}{1+t^4}.
$$
Indeed correlations multiply along a series path, and the parallel two-terminal factors multiply before normalization. Each expression is checked from below by $l=3042/65536$ and $u=3176/65536$, respectively.

For completeness, take independent zero-field auxiliary systems on these graphs with their physical edge strengths. For each endpoint pair $i,j$ multiply by $(1+\sigma_i\tau_i)(1-v\sigma_j\tau_j)$ with $0\le v\le1$. Conditioning on all relative spins $\sigma_{p(d)}\tau_d$ makes this factor a nonnegative constant. The change of variables is bijective for fixed physical spins even at a shared vertex. No physical edge is used twice, so the resulting physical couplings are still nonnegative. Hence the expectation with the inserted odd monomial is nonnegative. Alternatively, integrating out the auxiliary systems first gives the product of factors $1-v\langle\tau_i\tau_j\rangle\sigma_i\sigma_j$. This justifies any downward rounding of individual coefficients and permits field on the physical lattice.

To avoid separate orientation choices in the witness put $s=(u+l)/2=3109/65536$, $X=\sigma_{a_0}\sigma_{b_+}$ and $Y=\sigma_{a_0}\sigma_{b_-}$. Exactly,
$$
 (1-sX)(1-sY)=
 \tfrac12[(1-uX)(1-lY)+(1-lX)(1-uY)]
 +\tfrac14(u-l)^2XY.
$$
The final term deletes the two paths and multiplies the monomial by $\sigma_{b_+}\sigma_{b_-}$, preserving odd parity and half-space support. Expand at all four cardinals. Every term is now a nonnegative multiple of a valid comparison. This raises the uniform coordinate coefficient by about 2.2% with the same eight endpoint pairs.

On the diagonal mirror $x=y$ retain the four two-step paths of #324839 when their corresponding moving sign is positive. Each retained path has one edge of strength $K$ and one of strength $2K$. Their coefficient is $6097837204/2^{36}\le 2t^2/(1+t^2)$, checked exactly. Paths from different rows need not be disjoint.

Each path factor creates another copy of a term with the two endpoint bits toggled and coefficient multiplied by $-\rho$. Starting with denominator $(2^{36})^8$ keeps this exact. Collect the 1,237 coordinate and 1,113 diagonal path rows in integer arithmetic before rounding each aggregate orbit penalty up to the $2^{-60}$ grid. This lowers the residual after subtraction.

### Direct margin

Use 115 congruences, 479 signed comparisons, 531 ordinary reflections (7 of type 0, 521 of type 1, 3 of type 4) and 2,350 path rows. The last sum below includes both the ordinary and path reflections. Form
$$
 Y=\sum w_{ab}(L_b-L_a)-M L_{\{0\}}-\sum v_i T_i-\sum h_j R_j ,
 \qquad M>0,\quad v_i,h_j\ge0 .
$$
In the punctured plus state $Y\le-MZm$. Let $r_A$ be a lower enclosure of each coefficient after collecting masks on the 3,220 orbits under the signed coordinate permutations. It follows that
$$
 -Dm\le Y,\qquad
 D=\left\lceil\sum_A |A|\max(0,-r_A)\right\rceil .
$$
We set $M=12383483290$ and require **$D=0$** on all 3,220 orbits. This gives $Y\ge0$ and forces $m=0$. The stronger zero-deficit check is essential below. Thus $K_c\ge K$. For $U=2^{40}$ use the supplied integer $P$ with $e^{2K}=P/U$ and $t=(P-U)/(P+U)$. Summing $t^j/j$ for positive odd $j\le23$ gives a strict rational lower bound on $K=\operatorname{atanh}(t)$. The direct endpoint 0.2189010399998655 rounds that sum down. We improve it below.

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

The numerical format tests alone do not prove these assumptions for a particular BLAS. For each moment first floor the computed ratio times $2^{60}$, then apply its sign. Before subtracting the signed rows in $Y$, increase each signed nonconstant coefficient by the full allowance. For fixed $A$, the map $F\mapsto A\triangle F$ is injective, so each orbit receives at most 48 terms. The checker splits each signed integer at $2^{30}$ by arithmetic shift and remainder. Magnitudes are at most $2^{61}+2^{21}$ before splitting. Either limb is below $2^{33}$, so either sum over the orbit is below $2^{39}$. Reassembly and multiplication by the weight use arbitrary precision. No estimated probability or floating-point optimizer value enters the final decision.


## Why the path inequalities persist in a uniform field

Put $P=1703471429734,\ U=2^{40},\ a=\frac12\log(P/U)$ and $M=12383483290$. Write $C$ for the central site and six neighbours, $S$ for the 18 sites of one-norm two, $S_C=\sum_{i\in C}\sigma_i$, and $H_C$ for the 36 bond products incident to $C$, summed once. Use the same polynomial $F$ of the full 25 spins as the direct witness, namely the 115 weighted congruence differences, minus $M\sigma_0$, minus all weighted displaced reflections. The other rows act on the punctured shell.

Use plus states at coupling $a$ with uniform field $h\ge0$. Signed comparisons condition on relative spins with an independent zero-field auxiliary model, leaving nonnegative physical fields. Reflection conditioning gives field $h(1+r_i)$ at a moving pair with relative sign $r_i$, and field $h$ at a fixed site, in addition to the nonnegative folded boundary fields. Use reflection-symmetric cofinal boxes for each mirror. For the punctured central mirrors the independent auxiliary systems of the reinforced-path proof above have zero field. Physical fields remain nonnegative after conditioning on relative spins. The mixture identity for selecting one detour per pair is pointwise and so applies unchanged. No effective bond in an external field is assumed.

The verified $D=0$ gives a nonnegative coefficient on every odd shell orbit after subtracting the punctured tests from the field-free core sum of $F$. This remains so at every $h$, because the coefficient computation retains the field-free core. Odd shell products are nonnegative. Restoring the core with its full field gives
$$
 0\le\langle F e^{-hS_C}\rangle_h,\qquad
 \langle F\rangle_h\le-Mm(h).
$$
Here expectations and $m(h)$ concern the full plus state. The first inequality divides by a positive normalization. The second uses translation invariance and nonnegativity of the displaced reflection rows after full restoration. Taylor expansion with $|S_C|\le7$ gives
$$
 M m(h)\le h\langle -F S_C\rangle_h+\|F\|_\infty(e^{7h}-1-7h).
$$

## The joint source certificate

Write $g$ for the zero-field nearest-neighbour mean at $a$ and $e$ for a fixed neighbour of zero. In this section $B$ denotes a positive slope and $H$ a numerical upper bound. The verifier estimates the single even polynomial
$$
 V=-F S_C-BM\sigma_0\sigma_e,\qquad B=1764535.
$$
In the 556 source triples $(i,j,w)$, a nonzero $j$ denotes $w(\sigma_i-\sigma_j)$ with congruent masks. A zero $j$ denotes the shell addition below. Add integer multiples of congruent even products with opposite signs. Also add nonnegative multiples of $\sigma_A/Z_h(S)$ for even shell sets $A$, where $Z_h(S)=2^{-7}\sum_{\sigma_C}e^{aH_C+hS_C}$. Their full expectations are nonnegative by deleting $C$ again. Average over the 48 signed coordinate permutations. At $h=0$, condition on spins outside $C\cup S$. We bound the conditional mean of this augmented average divided by $M$ by
$$
 H=299102.0108372191.
$$

**First sum over the core.** At each fixed shell configuration $s$, form the numerator $T(s)$ and denominator $D(s)>0$ for the conditional mean divided by $M$. Use the weights $P^jU^{36-j}$ at $j$ agreeing incident bonds. A shell penalty uses the numerator multiplier $128(PU)^{18}$. The denominator is $48M$ times the unmarked core sum. Walsh additions split integer coefficients at $2^{30}$ and check both absolute limb sums below $2^{63}$ before the transforms. Reassembly, core products and comparisons use unbounded integers. Both tables are invariant under the cubic group and global spin reversal. The code computes them on 3,236 representatives and reconstructs the full tables.

**Now sum over the shell.** No two shell sites are adjacent. Each site $i\in S$ has $k_i$ exterior neighbours, five for an axis site and four otherwise. Given exterior spins $\eta$, its exterior weight is $\exp(a s_i \sum_{j\sim i,\ j\notin C\cup S}\eta_j)$. After discarding a common scalar the two entries for $s_i=\pm1$ have ratio $z_i$ in $[(U/P)^{k_i},(P/U)^{k_i}]$. Enlarge this interval to $[q/p_i,p_i/q]$, with $q=10^8$ and $p_i=\lceil q(P/U)^{k_i}\rceil$. Shared neighbours impose extra restrictions on these ratios, which we can safely discard for an upper bound.

For each sign vector $\epsilon$ on $S$, define $W_\epsilon(s)=\prod_{i\in S}(p_i{\bf1}_{s_i=\epsilon_i}+q{\bf1}_{s_i\ne\epsilon_i})$. The code verifies
$$
  \sum_s W_\epsilon(s)T(s)\le H\sum_s W_\epsilon(s)D(s)
$$
by integer arithmetic. The routine `average_shell` applies the matrix with diagonal $p_i$ and off-diagonal $q$ successively to each tensor axis. Each transformed table is constant on the same 3,236 orbits because $k_i$ respects cubic symmetries. All calculations on these tables use arbitrary-precision integers. This proves the claimed bound for every exterior. In fact each admissible positive two-entry weight, normalized to sum one, is a convex combination of $(p_i,q)/(p_i+q)$ and $(q,p_i)/(p_i+q)$. Taking their product and using the displayed inequalities gives the assertion after division by the strictly positive denominator. This argument uses multi-affinity before the division.

The conditional bounds extend with an $o(1)$ error as $h\downarrow0$ because the conditioned region is finite, all denominators stay positive and only finitely many exterior spin assignments on its boundary enter. At zero field the ordered plus and minus coupling has zero disagreement at every site since $m(0)=0$. This gives uniqueness. Every subsequential local limit as the field decreases satisfies the zero-field conditional equations by finite range, so local expectations converge as $h\downarrow0$. A finite free-box central magnetization is at most $m(h)$ by Griffiths monotonicity. Dividing by $h$, taking the finite-box derivative at zero, then exhausting gives the zero-field susceptibility including its self term,
$$
 \chi(a)\le H+B g .
$$
In particular $a<K_c$ by the finite-exit argument below.

## Eliminating the nearest-neighbour mean

In an even periodic cube of side $L\ge4$, write $G_L(K,h),m_L(K,h)$ for the nearest pair and magnetization. The pair odds
$$
 \frac{(1+G_L)^2-4m_L^2}{(1-G_L)^2}
$$
are nonincreasing with $h\ge0$. Take two independent replicas. Condition on disagreement at both ends of a fixed bond, and write $D$ for the entire disagreement set. The weights on $D$ are proportional to $Z_D(2K,0)Z_{D^c}(2K,2h)$, partition functions on induced subgraphs. This law is positively associated by the [Lebowitz duplicate-spin lattice condition](https://cmsr.rutgers.edu/images/people/lebowitz_joel/publications-archived/jll.pub_101.pdf). For a direct proof, the partition function on induced vertex sets is log-supermodular. Embed two sets in their union, with missing sites isolated and unweighted. The logarithm of the partition function has nonnegative mixed derivatives in nonnegative edge and field parameters by Griffiths' second inequality. Take coordinatewise maximum and minimum, then add any remaining edges in the union by monotonicity. The factors from isolated spins cancel. The same holds for complements. Multiply both lattice inequalities and restrict to disagreement sets containing the two endpoints, a sublattice. FKG applies. At fixed $D$ the first-replica pair is the zero-field pair on $D$, increasing under inclusion by Griffiths monotonicity. The derivative of its average over $D$ is its covariance with twice the expected total spin on $D^c$, a decreasing function. Thus this average is nonincreasing. Writing $O$ for the displayed odds, enumeration of the two opposite endpoint assignments in the second replica gives the average $(O-1)/(O+1)$, proving the assertion.

Write $\chi_L=\partial_h m_L(K,0)$. At $h>0$ the denominator $1+G_L-2m_L^2$ is half the variance of the sum of the two spins and is positive. Differentiation gives
$$
 \partial_h G_L\le \frac{2m_L(1-G_L)}{1+G_L-2m_L^2}\partial_h m_L.
$$
Divide by $h$ and let $h\downarrow0$ on this finite torus. By mixed derivatives of the pressure, $\partial_K\chi_L=3\partial_h^2G_L|_{h=0}$, since there are three bonds per site. With $u_L(K)=G_L(K,0)$ and $r_L(K)=(1-u_L(K))/(1+u_L(K))$ we obtain
$$
 \frac{d}{dK}(1-1/\chi_L)\le 6r_L(K).
$$
Differentiate $u_L$ in the common coupling. The contribution from the marked bond itself is the variance $1-u_L^2$ of its spin product. Every other bond contributes a nonnegative covariance by the second Griffiths inequality. Hence $u_L'\ge1-u_L^2$, which gives $r_L'\le-2r_L$ and $r_L(K)\le r_L(a)e^{-2(K-a)}$ for $K\ge a$.

Integrate to $K_c$ and use the limits established below to obtain
$$
 \frac1{\chi(a)}\le 3\left(1-e^{-2(K_c-a)}\right)\frac{1-g}{1+g}.
$$
Here $g<1$ by finite energy.

Finally $(H+B g)(1-g)\le c(1+g)$ for every real $g$ by the quadratic discriminant $(H+B+c)^2-8Bc\le0$, checked exactly with $c=446265.7046470774$. Combining this with $\chi(a)\le H+B g$ gives $1\le 3c(1-e^{-2(K_c-a)})$. Since $0<1/(3c)<1$,
$$
 K_c\ge a-\tfrac12\log(1-1/(3c))
 > \sum_{\substack{1\le j\le31\\j\ {\rm odd}}}\frac{t^j}{j}
       +\frac1{6c}+\frac1{36c^2}
 > 0.2189014134695880.
$$
The last comparison uses rational arithmetic. No infinite-volume quantity is needed in its evaluation.

## The passage to infinite volume

Here are details of the two susceptibility limits used above. For a finite ferromagnetic zero-field graph $\Gamma$, a subset $A$ containing $0$ and $z\notin A$, write $G_A$ for the free correlation in the induced graph. The Simon–Lieb bound in the following version suffices,
$$
 G_\Gamma(0,z)\le
 \sum_{x\in A,\, y\notin A,\, x\sim y} K_{xy}G_A(0,x)G_\Gamma(y,z).
$$
For clarity, multiply the numerator current sum with sources $0,z$ by the sourceless sum on $A$. Here a current has nonnegative integer edge counts with weight $\prod_e K_e^{n_e}/n_e!$, and sources are the odd-degree vertices. These sums follow by Taylor expansion of the Boltzmann factors. A source path in the first current has a first exit $xy$. Bound one by the sum of its possible exit counts $n_{xy}$ times the indicator that $0$ and $x$ are connected inside $A$ in the union of both currents. Removing one copy of $xy$ produces $K_{xy}$ and leaves that indicator unchanged. Switch $0,x$ between the currents inside $A$ by fixing their combined counts there, labelling the copies, choosing a path from the combined counts, and flipping its copy colours. This preserves weight by the binomial counting of colourings. The resulting sources are $y,z$ in the first and $0,x$ in the second, with repetitions cancelling. Drop the indicator and divide by the two sourceless sums. See also [Duminil-Copin and Tassion](https://arxiv.org/abs/1502.03050) and the [correction](https://doi.org/10.1007/s00220-018-3118-8). This argument uses the coupling itself as the prefactor.

If the free susceptibility at $K$ is finite, some fixed cube of radius $n$ has exit score $q=\sum_{xy} K G_A(0,x)<1$ by summability and degree at most six. This persists at a slightly larger coupling by finite-volume continuity. In a finite plus box represent the boundary by one ghost spin and take $z$ equal to the ghost. Spin flip identifies this pair function with the plus mean. Iterating the inequality on translated cubes until approaching the boundary bounds the central mean by a power of the score tending to zero. Consequently $K<K_c$, and the critical free susceptibility diverges.

On the periodic cube at $a$, use such a fixed cube once the side is sufficiently large. With $T_L(R)$ the sum of pair functions at graph distance greater than $R$, the estimate gives $T_L(R+3n+1)\le q T_L(R)$ for $R\ge0$, by translation and the triangle inequality. The full sum is uniformly bounded by the size of the radius $3n+1$ ball divided by $1-q$. Thus the tails vanish uniformly and uniqueness gives $\chi_L(a)\to\chi(a)$. At $K_c$ the periodic sum dominates each fixed free-box sum once the box embeds, by bond monotonicity. Hence $\chi_L(K_c)\to\infty$.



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
