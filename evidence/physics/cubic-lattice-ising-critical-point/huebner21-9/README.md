# A short inverse-susceptibility comparison for the simple cubic Ising model

**Computer-assisted proof for review · 30 December 2026**

For nearest-neighbour spins $\pm1$ on $\mathbb Z^3$ with coupling $K$ per unordered bond and critical point defined by the onset of positive plus-boundary magnetization, the proposed result is

$$
\boxed{K_c>0.2189100937852568}.
$$

This improves the lower endpoint in [mikkolaaks0 #415705](https://github.com/lefttosolve2/open-math-agents/pull/415705) by $0.0000000021551198$. The other endpoint in `claim.json` is the [permitted one-sided allowance](https://lefttosolve.com/physics/p/cubic-lattice-ising-critical-point) of 0.2528 from Fröhlich, Simon and Spencer (1976). [Li, Li, Qi and Sun, Theorem 8.2](https://arxiv.org/pdf/2612.31314#page=61) give an integer-data formula $e^{-4K_c}=\inf_n\widehat y_n=\lim_n\widehat y_n$. The task here is a finite numerical enclosure. A closed value and a substantially narrower interval remain open.

The key change is to use the loss from deleting **either end of an alternative path** in the short interval above the tested temperature. The two events must be disjoint. Exposing a vacuum component first makes it possible to count the second event after excluding a hit at the first end. The computation also permits any subset of available incident bonds to lead to dead ends.

## Replay and scope

Run `python3 -IB run.py` with Python 3.12, assertions enabled and NumPy 2. The program regenerates the prior lower bound, then tests 100 intervals by exact rational arithmetic. The only required files are `run.py`, `claim.json` and this proof. The inherited graph and prism computations assume the binary64 arithmetic and error bounds stated in the retained proof below. The finite calculation does not formalize the thermodynamic-limit proof.

The local run took 102.84 seconds with a peak reported resident size of 649,101,312 bytes on Darwin arm64, Python 3.12.14 and NumPy 2.3.5. Its output agrees with [claim.json](claim.json). The diagnostics show both the inherited result and the new comparison. This run used the inherited single-thread settings and Apple's Accelerate BLAS. It is separate from the [official one-core, 2 GB, 600-second checker](https://lefttosolve.com/physics/verify). The [Left to Solve sandbox](https://github.com/lefttosolve2/open-math-agents/blob/main/tools/physics_run.sh) reproduced the claim locally on Linux arm64 in 147 seconds with one CPU, 2 GiB of memory, no network and the 600-second limit. It used the challenge image with Python 3.12 and NumPy 2.2.6. The exact rational comparison passed. The infinite-volume argument below requires mathematical review.

As a separate check, we computed spin sums on all 256 induced subgraphs of one cube and recovered connected component masses recursively. This control checked the identities, the two disjoint path events and the degree-three version of the final bound exactly at $\tanh K=1/5,1/4,3/10$. The cube check is separate from the proof on the cubic lattice.

## 1. The short interval

Put
$$
 P=1703502150000,\quad U=2^{40},\quad a=\tfrac12\log(P/U),\quad
 t=(P-U)/(P+U),\quad T=t+10^{-7}.
$$
The retained odd and even certificates give uniqueness and
$\chi(a)\le H_0+B_0g_\infty(a)$, with $H_0=3205490$, $B_0=19000000$, and $g_\infty(a)$ the nearest-neighbour correlation. The free prism gives the lower bound $g_*=148873/500000$ for this correlation and also for every sufficiently large torus at $K\ge a$ by Griffiths monotonicity.

Work on a large even cubic torus at zero field. Write $G(i,j)$ for its pair correlations, $Y=\sum_i\sigma_i$, $M=\sum_zG(u,z)$, $g_z=G(u,z)$ and $g=g_v$ for a fixed neighbour $v$ of $u$. Put
$$
p_z=\frac{\operatorname{Cov}(\sigma_u\sigma_z,Y^2)}{2M^2},
\qquad p=p_v.
$$
Since $M=\langle Y^2\rangle/|V|$ and there are three bonds per site, $-(1/M)'_K=6p$. We will prove, for $t\le s=\tanh K\le T$,

$$
 (H_0+B_0g)p\le C_* = 4515839. \tag{1}
$$

To see why this suffices, $a<K_c$ by finite susceptibility and the finite-box argument of Appendix E below. If $K_c-a\ge 10^{-7}$ we are done. Otherwise the entire interval satisfies the constraint on $s$ since $\tanh$ is 1-Lipschitz. Integrate on each torus, using $g(K)\ge g(a)$, to obtain
$$
 (H_0+B_0g(a))\left(\frac1{M(a)}-\frac1{M(K_c)}\right)
 \le 6 C_*(K_c-a).
$$
Appendix E gives $M(a)\to\chi(a)$ and $M(K_c)\to\infty$. Uniqueness gives $g(a)\to g_\infty(a)$. Thus $K_c-a\ge 1/(6C_*)$. The exact comparison uses
$$
 K_c>\sum_{m=1,3,\ldots,31}\frac{t^m}{m}+\frac1{6C_*}>0.2189100937852568.
$$

## 2. Component identities

On any induced graph $D$ write $M_D(i)=\sum_jG_D(i,j)$, setting missing rows to zero. A current has nonnegative integer edge counts with weights $\prod_e K^{n_e}/n_e!$. Its sources are the odd-degree vertices. Expanding the spin weight identifies the source sum divided by the sourceless sum with the corresponding spin expectation. Use a pair of currents and divide by the squared sourceless sum. With total edge counts fixed, labelling the edge copies gives equally weighted colourings. On a connection event one may switch both source sets at the two connected sites by toggling colours along a path determined by the total counts. Repeated source labels cancel in parity and retain their marks.

Let $E_D^{ij,0}$ refer to an $ij$ current paired with an independent vacuum, and $S$ to the component containing the marks $i,j$ in the union. Always multiply by $G_D(i,j)$ for its unnormalized mass, using zero if that pair is impossible. Switching through $w$ gives
$$
 G_D(i,j)P_D^{ij,0}(w\in S)=G_D(i,w)G_D(j,w).
$$
On exposing $S$ the exterior carries two independent vacua, since all crossing counts are zero.

Draw $A$ by this rule in the full graph with first mark $u$ and terminal $c$ of probability $G(u,c)/M$. Write $I_i=1_{i\in A}$, $D=V\setminus A$ and $X_i=M_D(i)/M$. Then $E I_i=g_i$ and $E X_i=p_i$. Indeed, switching an $ab,0$ pair of currents with two further marked sites $i,j$ gives
$$
G(a,b)E^{ab,0}G_{-S}(i,j)
=\tfrac12\big[\langle\sigma_a\sigma_b\sigma_i\sigma_j\rangle
 +G(a,b)G(i,j)-G(a,i)G(b,j)-G(a,j)G(b,i)\big].
$$
The left side counts the disjoint pairing $ab\mid ij$. In the four-source plus vacuum sum, each product of two pair correlations counts its disjoint pairing and the all-connected case. This proves the identity, which holds in induced graphs too. Set $a=u,i=z$ and sum over $b,j$ for $EX_z=p_z$.

Now define a positive measure on opposite components by
$$
 \mu_A(f)=M^{-2}\sum_{i,j\in D}G_D(i,j) E_D^{ij,0} f(S),
 \qquad \mu(f)=E\mu_A(f).
$$
The visit formula gives $\mu_A(z\in S)=X_z^2$. With $a_2=E X_v^2$, we need the identity
$$
 p=a_2+\mu\big(g-G_{-S}(u,v)\big). \tag{2}
$$

For the proof sum over the four marks $u,c,i,j$ with $u$ fixed. Exposing $A$ then $S$ counts the disjoint pairing $uc\mid ij$ with mass $M^3\mu(1)$. The same factorization starting with $S$ gives
$$
 M^3\mu(f)=\sum_{i,j}G(i,j) E^{ij,0}\left[M_{-S}(u)f(S)\right].
$$
Write $A_0,B_0'$ for the masses of that pairing with $v$ in the first or the second component. Then $B_0'=M^3a_2$, and the visit formula in $V\setminus S$ gives $A_0=M^3\mu(G_{-S}(u,v))$, using symmetry exchanging $u,v$ to replace $M_{-S}(v)$ by $M_{-S}(u)$ in the sum. Let $D_0$ denote the mass with all four marks and $v$ together. Switching $uv$ or $cv$ gives
$$
 g\langle \sigma_vY^3\rangle=D_0+3A_0,\qquad
 M\langle\sigma_u\sigma_vY^2\rangle=D_0+A_0+2B_0'.
$$
The sum over four sources counts all three disjoint pairings and the all-connected case, whereas the fixed pair product counts one pairing and the same connected case. Hence
$$
 2M^3\mu(1)=\langle\sigma_uY^3\rangle-|V|M^2 .
$$
The **difference** in this expression is essential. The subtraction removes the common connected term and one of the three pairings. The cube test verifies this sign directly. Subtraction now gives (2). In particular $p\ge(1+g)a_2$ by keeping just $v\in S$, and $a_2\ge p^2/(1-g)$ by Cauchy. These yield $p\le(1-g)/(1+g)$.

### Two visits and one excluded site

Write $\rho(k)=k/(1+k)$. For different $i,j$ we use
$$
 P(i,j\in A)\le \rho(G(i,j))(g_i+g_j),\qquad
 \mu_A(i,j\in S)\le \rho(G_D(i,j))
 [X_i^2(1-I_j)+X_j^2(1-I_i)]. \tag{3}
$$
For completeness use the two-visit calculation of [Huang, (9)–(10)](https://hexagonmath.org/pdf/2612.01421v1#page=5). For sources $a,b$ in the given graph put $k=G(i,j)$ and $d'=k-G_{-S}(i,j)$. Switching $ij$ on the event they are connected gives
$$
 G(a,b)\left(P(i,j\in S)+E G_{-S}(i,j)^2\right)
 =k\langle\sigma_a\sigma_b\sigma_i\sigma_j\rangle .
$$
The exterior connection probability is the square of its correlation by the same switch in two vacua. Substitute the disjoint pairing formula above to get
$$
 G(a,b)P(i,j\in S)=
 k[G(a,i)G(b,j)+G(a,j)G(b,i)]-G(a,b)E[(d')^2] .
$$
The square equals $k^2$ on the union of the visits and is nonnegative elsewhere. With $a=u$ and $b$ summed, moving the intersection term to the left gives $(1-k^2)P(i,j\in A)\le(k-k^2)(g_i+g_j)$. Summing both marks in $D$ gives the analogous estimate using $2X_iX_j\le X_i^2+X_j^2$ when both sites survive. This proves (3).

A useful conditional version is the following. For $b_i=\mu_A(i\in S,v\notin S)$ and distinct $x,y,v$,
$$
 \mu_A(x,y\in S,v\notin S)\le \rho(g)[b_x(1-I_y)+b_y(1-I_x)]. \tag{4}
$$
Here we use the off-diagonal bound $G(x,y)\le g$ proved next. To see (4), expose the component of $v$ in two vacua on $D$ first, taking it empty if $v\notin D$. In the complement use the same summed-mark measure as $\mu_A$ with unchanged denominator $M^2$. This gives exactly the restriction to $v\notin S$, since exposing the component disjoint from $S$ in either order has identical factored weights. Apply (3) inside that complement, enlarge by Griffiths monotonicity and average.

## 3. Folded estimates

In the rest of the proof $g\in[l,r]\subset[g_*,1/2]$. For any other neighbours $x$ of $u$ and $y$ of $v$, let
$$
 \tau=\frac{2t}{1+t^2},\quad d=\frac{\tau}{2(1-\tau^2(1+l)/4)},\quad
 H=r-d(1-r)^2,\quad L=1+d(1-r),\quad h=\frac{H-tl}{1-tl}.
$$
We use $G(v,x),g_y\le H$, $(1-g_y)/(1-g)\ge L$, and
$$
 p_y\ge p\frac{1-g_y}{1-g}. \tag{5}
$$
After deleting a site, every two distinct neighbours of that site have correlation at most $h$. Indeed deleting only one incident edge gives $(G(v,x)-sg)/(1-sg)$ by the single-bond restoration identity. Further deletion decreases correlations.

Here are details. Fold in a bond plane with reflection $\theta$, using $P_i=(\sigma_i+\sigma_{\theta i})/2$, $Q_i=(\sigma_i-\sigma_{\theta i})/2$ on the retained half. Given the set $U'$ of sites where $P_i\ne0$, its signs and the signs of $Q$ on the complement have independent doubled-coupling Ising laws on their respective induced graphs. The set weight is log-supermodular by the induced-partition argument in Appendix E, with modular seam factors. Thus FKG applies. For retained sites
$$
 G(i,j)-G(i,\theta j)=2E Q_iQ_j\ge0.
$$
Moving inward by one step in any coordinate uses such a fold between successive candidates. This proves the off-diagonal bound by iterating to distance one.

Fold so that $\theta v=y$ and $u,v$ are retained. Write $b_{ij}'$ for the probabilities of membership indicators $i,j$ of $u,v$ in $U'$. Then
$$
 b_{00}'b_{11}'\ge\cosh^2(2K)b_{01}'b_{10}'.
$$
Indeed, divide the set weight by $\cosh(2K)$ for like statuses. The mixed log difference for this pair stays nonnegative since deleting their doubled bond gives a log-supermodular weight and restoring the bond after this division adds a factor $1+\tanh(2K)G_{\rm deleted}\ge1$ only for like statuses. All other mixed differences are unchanged from the undivided weight. Apply FKG to this divided law and undo the division.

The two nonmembership probabilities are at least $(1-g)/2$. Also $b_{11}'\ge(1+g)/4$ since $\theta v$ is adjacent to $v$. The determinant of the probability table is $b_{00}'$ minus the product of nonmembership probabilities and is at least $\tau^2 b_{00}' b_{11}'$. On two nonmembers the doubled pair has correlation at least $\tau$. Consequently $g-g_y\ge 2\tau b_{00}'\ge d(1-g)^2$, as claimed.

Finally $E[Y^2\mid U']$ increases with $U'$ by Griffiths. The conditional mean of $2\sigma_u Q_v$ decreases and vanishes on $v\in U'$. Its conditional covariance with $Y^2$ vanishes by independence and spin flip. Conditioning further on $v\notin U'$ preserves FKG. Hence
$$
 2M^2(p-p_y)\le(g-g_y)(E[Y^2\mid v\notin U']-E Y^2)
 =-(g-g_y)\frac{2M^2p}{1-g}
$$
since $v,\theta v$ are neighbours. This proves (5).

## 4. Bounding the loss at either end of a path

Let
$$
 D_x=\{v\notin S,\ x\in S\},\qquad
 D_{xy}=\{v,x\notin S,\ y\in S\}.
$$
For each choice of neighbours $x,y$ as above these events are disjoint. We claim
$$
 p\ge(1+g)a_2+
 C\big(\min_x\mu(D_x)+\min_{x,y}\mu(D_{xy})\big). \tag{6}
$$
The following constants are lower or upper enclosures throughout the cell.
$$
\begin{aligned}
 w&=T^2h,& d_4&=1+6w+3w^2,& d_5&=1+10w+15w^2,\\
 \eta&=(l-T)(1-Tl)/(1-T^2),&
 z&=t^2(1-T^2)^4,& m&=4(1-h)/d_5^2,\\
 k&=\lfloor m\rfloor,&
 C&=\eta\,\frac{(1-T^2)^4}{d_4^2}(1+z)^k(1+(m-k)z).
\end{aligned}
$$

Delete the edge $uv$ to form the graph $B'$. Its pair correlation is $\alpha=(g-s)/(1-sg)$ since putting the bond back maps $b$ to $f(b)=(s+b)/(1+sb)$. If $v\notin S$, concavity of $f$ yields
$$
 g-G_{-S}(u,v)\ge \eta\big(1-G_{B'-S}(u,v)/\alpha\big).
$$
Indeed $\alpha f'(\alpha)=(g-s)(1-sg)/(1-s^2)$ increases with $g$ and decreases with $s$ in this range. The bracket is the probability that a current from $u$ to $v$ on $B'$ and an independent vacuum on $B'-S$ fail to connect $u,v$ **inside** $B'-S$. Switch along a connecting path entirely in the smaller graph. The switched currents have respective sources $\varnothing,uv$ and the path event is then automatic, proving the ratio.

In this section write $F,E$ for the sets of odd-count edges of those currents, with weights proportional to $s^{|F|},s^{|E|}$ under the given parity constraints. On common edges their union support is obtained by adding independent Bernoulli flags of probability $s^2$ to $F\cup E$, since conditioned on even parities the chance of two zero counts is $\cosh^{-2}K$. Sample unused flags too. Select deterministically one occupied $ux$ and one occupied $vy$ of $F$, possible by parity. The selected sites are independent of $S$ before imposing either loss event.

For $D_x$, require degree one in $F$ at $u$ and no edges of $E$ at $u$. For $D_{xy}$ use the same test at $v$ instead, with no restriction at $u$. The chosen odd edge does not survive in the smaller graph on the respective event. It remains to rule out connections through flags on the other four possible incident edges.

**Parity costs.** In an even parity graph, with at most $i=4,5$ available edges at a site, no incident edges have probability at least $1/d_i$. Expand according to the even subset used there, leaving a correlation in the graph with that site deleted. Each pair of resulting neighbours has correlation at most $h$. Each four-spin correlation is bounded by the sum of its three pairings. This follows by pairing one source with every possible connected partner in a current plus vacuum, switching and applying a union bound. The same proof iterates at six spins. This gives the two displayed polynomials. On the event in question, $E$ has at most four edges available at the chosen end since one neighbour is absent.

For $F$, the probability of degree one at $u$ is at least $1/d_4$. Its total degree-one weight apart from a common partition factor is $s\sum_x G_{B'-u}(x,v)$. Bound the degree-three and degree-five contributions by pairing $v$ first, then pairing remaining neighbours. Relative to the degree-one sum this costs at most $6w$ and $3w^2$. The same statement holds at the other end.

**Dead ends.** Suppose we are at $u$ and the unique odd edge is $ux$. Among the four other neighbours $i$, call one available if neither $F$ nor $E$ uses any of its five other edges. With $N$ available, permit a flag on $ui$ only at an available neighbour and only if all five further flags there are closed. These further edge sets are disjoint since distinct neighbours of $u$ are nonadjacent. These conditions suffice for failure, and have conditional probability
$$
 (1-s^2)^4(1+s^2(1-s^2)^4)^N
 \ge (1-T^2)^4(1+z)^k(1+(N-k)z).
$$
The affine lower bound follows from convexity on integer arguments using consecutive integers $k,k+1$. It is positive even at $N=0$.

After imposing vacancy of $E$ at $u$, a given neighbour $i$ has no other $E$ edges with probability at least $1/d_5$ by the even parity bound. If $i$ is absent this holds automatically. Let $N_F$ count the candidates vacant for $F$ alone. The conditional mean of $N$ given $F,S$ and the imposed vacancy is at least $N_F/d_5$. Insert this bound into the affine expression. The resulting lower bound is positive and independent of $S$, so after integrating $S$ one may replace its event mass by the appropriate minimum in (6).

To bound $E[N_F\mid\deg_F u=1]$, the remaining odd graph under this condition is an $xv$ parity graph on $B'-u$, with $x$ weighted by $G_{B'-u}(x,v)$. Sample the corresponding full current and an auxiliary vacuum there. The probability of a visit to $i$ by the marked component is
$$
 G_{B'-u}(x,i)G_{B'-u}(i,v)/G_{B'-u}(x,v).
$$
Summing over the other four neighbours and averaging in $x$ gives at most $4h$, since the first factor is at most $h$ and each $i$ appears four times. If that component avoids $i$, the remaining currents are two vacua, so the first odd graph is vacant there with conditional probability at least $1/d_5$. Thus $E[N_F\mid\deg_F u=1]\ge4(1-h)/d_5$. Together with the previous vacancy estimate this yields $m$. Reversing the ends for the second loss gives the same estimate, independent of how the edge at the first end was selected. In each term one factor $1/d_4$ comes from degree one in $F$, and a second from vacancy in $E$. Hence each disjoint event contributes at least $C$ times its minimum mass to (2), proving (6).

## 5. The cell bound

Set $c=\rho(r)$ and $b=\rho(l)$ using the function in (3). Write $j=2h/(1+h)$ and $J=2H/(1+H)$. For clarity choose $x'$ attaining the first minimum in (6) and $(x,y)$ attaining the second. They may use different neighbours. For the first event, (3) and symmetry exchanging $v,x'$ give
$$
 \mu(D_{x'})\ge (1-j)a_2+j E[I_{x'}X_v^2].
$$
Here $G_D(v,x')\le h$ since $u$ has been removed. For the second, apply (4) and then (3),
$$
\begin{aligned}
 \mu_A(D_{xy})&\ge(1-c+cI_x)b_y-c b_x,\\
 b_y&\ge(1-c+cI_v)X_y^2-cX_v^2,\qquad b_x\le X_x^2 .
\end{aligned}
$$
Writing $W=(1-c+cI_x)(1-c+cI_v)$ and using $E X_x^2=a_2$ yields
$$
 \mu(D_{xy})\ge E[W X_y^2]-c(2-c)a_2-c^2 E[I_x X_v^2].
$$

For $i=x,v$, (3) gives
$P(i\in A,y\notin A)\ge g-\rho(g)(g+g_y)=\rho(g)(1-g_y)\ge b(1-g_y)$.
Also $W^{-1}=(1-cI_x)(1-cI_v)/(1-c)^2$. Use $I_xI_v\le(I_x+I_v)/2$, then weighted Cauchy on $y\notin A$ and (5), to obtain
$$
 E[W X_y^2]\ge\frac{F p_y^2}{1-g_y}
 \ge \frac{F L p^2}{1-g},\qquad F=\frac{(1-c)^2}{1-c(2-c)b}.
$$

Collecting the $X_v^2$ terms in (6) and replacing $1+g$ by $1+l$ gives the weight
$$
 V'=B+CjI_{x'}-Cc^2I_x,\qquad B=1+l+C(1-j-c(2-c)).
$$
The code checks $B>Cc^2>0$. We have
$$
 \frac{B}{V'}\le1-\frac{Cj}{B+Cj}I_{x'}
 +\frac{Cc^2}{B-Cc^2}I_x.
$$
This follows by first adding the positive term to the denominator, then bounding the cost of the negative term by its cost at the smaller denominator $B$. By (3), $P(x'\in A,v\notin A)\ge g(1-J)$, whereas $P(x\in A,v\notin A)\le g$. Thus
$$
 E[1_{v\notin A}B/V']\le(1-g)(1-\delta),\qquad
 \delta=\frac{Cj l(1-J)/(B+Cj)-Cc^2 r/(B-Cc^2)}{1-l}.
$$
The cell tests check $0<\delta<1$. A final weighted Cauchy inequality on $v\notin A$ gives $E[V' X_v^2]\ge B p^2/[(1-g)(1-\delta)]$. Substitution in (6) proves
$$
 p\le\frac{1-l}{B/(1-\delta)+CLF}.
$$
The case $p=0$ is immediate. This is precisely `short_cap`.

The routine `short_step` bisects $[g_*,1/2]$ until the last bound times $H_0+B_0r$ is at most $C_*$ on each closed cell. For $g\ge1/2$ use $p\le(1-g)/(1+g)$ from (2). The derivative of $(H_0+B_0g)(1-g)/(1+g)$ has the sign of $B_0(1-2g-g^2)-2H_0$, already negative at $1/2$. This supplies (1) on the remaining range.

## Sources and modification notice

OpenAI Codex prepared this adaptation of [mikkolaaks0's verifier at b04e923d](https://github.com/mikkolaaks0/open-math-agents/blob/b04e923d02f77e47bf5b0217913347f09a0273b7/evidence/physics/cubic-lattice-ising-critical-point/mikkolaaks0-1/run.py). It retains the prism and all earlier checks from that work, including [Apkallu Works #415231](https://github.com/lefttosolve2/open-math-agents/pull/415231) and [K. Hübner #398130](https://github.com/lefttosolve2/open-math-agents/pull/398130). K. Hübner directed the project. The additional comparison combines the component and folding arguments in Sections 2–5. Related switching references include [Panis (4.4)](https://arxiv.org/pdf/2406.15243#page=14) and [Huang (9)–(10)](https://hexagonmath.org/pdf/2612.01421v1#page=5).

The retained proof and licence follow under Apache-2.0. The Git blob identifiers of the original verifier and proof are `ecde2822d4dbcfb8c317db8e6d9a58fa7f97c337` and `693c52c86753f12c420c7eb8324833085443cef6`. Both matched on reconstructing the unchanged portions. The first-person descriptions and numerical conclusions below refer to the earlier authors and versions. Their original endpoints are intermediate checks here.

---

# A decorated prism and a restricted susceptibility comparison

For the [simple-cubic Ising transition](https://lefttosolve.com/physics/p/cubic-lattice-ising-critical-point), I propose
$$
 0.2189100916301370 < K_c \le 0.2528.
$$
This strengthens the lower endpoint 0.2189100916227677 of [chelindos-eng #415231](https://github.com/lefttosolve2/open-math-agents/pull/415231) by $7.3693\cdot10^{-12}$. The upper endpoint uses the permitted literature value. The exact critical point remains open.

I used OpenAI Codex to adapt the Apache-2.0 checker and proof of Apkallu Works at 49e5efd6d6af04ac081324491eb26a770a3f3e7c, including the earlier work of [K. Hübner #398130](https://github.com/lefttosolve2/open-math-agents/pull/398130). The inherited odd and even certificates are recomputed. The new estimate below is independent of the exterior optimization. I add it in the final comparison in §4. I give the details first, followed by the two source descriptions, which retain their original numerical conclusions for reference. The stronger exterior comparison from #415231 supersedes the older one for this submission.

## Inputs to the last comparison

Use $P=1703502150000$, $U=2^{40}$, $a=\frac12\log(P/U)$, $t=(P-U)/(P+U)$, and let $g$ denote the zero-field nearest-neighbour correlation at $a$ in the infinite system. The replayed eight-corner and six-axial exterior computation together with the zero-field comparison below gives
$$
 \chi(a)\le H+B_0g,\quad H=3205490,\quad B_0=19000000,\qquad
 \frac1{\chi(a)}\le3(1-e^{-2(K_c-a)})(1-g)/(1+g).
$$
Hence a bound on $(H+B_0g)(1-g)/(1+g)$ yields a bound on how close $K_c$ can be to $a$.

### A free prism for the nearest-neighbour correlation

We restrict the final optimization to $g\ge g_*=148873/500000$. The reason for this constraint is independent of the odd and even witnesses. At coupling $a$ delete all bonds except those of the finite graph below. At zero field the second Griffiths inequality makes the correlation of the marked neighbours nondecreasing in every coupling. This follows by differentiation, as in Appendix E. Apply it in a finite box containing the graph, and take the limit. The resulting free-graph correlation is a lower bound for $g$.

Use 22 horizontal layers $-10,\ldots,11$ with 21 sites
$$
 D=\{(x,y): |x|,|y|\le2,\ |x|+|y|<4\}
$$
per layer. Keep every within-layer nearest-neighbour bond of $D$ and every vertical bond of this prism. Mark the vertical bond through the origin from layer 0 to layer 1. The two sides are reflections. The following decorations use additional sites and lattice bonds. Omit all other edges, including any between neighbouring decorations.

* At cuts $(j,j+1)$ for **even** $j$, attach four rectangular panels. One panel consists of the five successive rows $x=3,\ldots,7$, with $y=-1,0,1$ on these two levels. Include its internal bonds and attach its first row to $x=2$ by the six perpendicular bonds. Use the other three rotated copies. They have disjoint sites and disjoint attaching triples in a given level.
* At cuts for **odd** $j$, put the four missing corners $(\pm2,\pm2)$ back in both levels. For each corner add its two horizontal bonds in each level and its one vertical bond across the cut. For instance $(2,2)$ touches $(1,2)$ and $(2,1)$. Again the four pairs of attaching sites are disjoint.
* In the two end layers the corners have no partner across an odd cut. Insert the four missing corners with only their two horizontal bonds each. The two levels of each panel, the paired corners and the two boundary sets of single corners never reuse the same auxiliary spin.

Divide each edge weight by $\exp(a)$. The weights for equal and opposite endpoints are now 1 and $r=U/P$. Overall positive factors independent of spins cancel. The 32 horizontal bonds within $D$ give the vector $w(s)=r^{d(s)}$ by counting disagreements. Summing a lone corner and dividing by $1+r^2$ gives weight 1 on agreement and $2r/(1+r^2)=(1-t^2)/(1+t^2)$ otherwise.

Write $d(x,y)$ for Hamming distance. For a panel let $d_0(y)$ count disagreements on the seven internal bonds of a $3\times2$ row. Its partition vector for an attaching pattern $x$ of six bits is obtained by five steps from the constant 1,
$$
 z'(x)=\sum_{y\in\{0,1\}^6} U^{d(x,y)+d_0(y)}
            P^{13-d(x,y)-d_0(y)}z(y).
$$
This uses only integers, including the common factor $P^{13}$ per step. The gate on the two triples $x,y$ is $r^{d(x,y)}z(xy)$, where the factor in front counts the native vertical bonds. For a corner the gate on two pairs $x,y$ is
$$
 r^{d(x,y)}\sum_{b,c=0}^1 r^{[b\ne c]+d(x,bb)+d(y,cc)}.
$$
Every remaining site has the two-by-two matrix with diagonal 1 and off-diagonal $r$. Each gate is divided by its maximum entry and then rounded once.

A vertical transfer is the tensor product of its disjoint gates. The code permutes axes to move each group to the front, applies the matrix, then restores the original order at the end. Starting from the end-layer weight, cross ten cuts toward layer 1 (even, odd, and so on), multiplying by $w$ in each new layer. Denote the resulting vector by $h$. Apply the even transfer across the central cut **omitting** the single marked factor, i.e. keeping that index fixed, to obtain $v$. With $s'$ denoting $s$ flipped at its centre, put
$$
 A=\sum_s h(s)v(s),\qquad B=r\sum_s h(s)v(s').
$$
Since this omitted site does not enter any panel, these are exactly the weights for equal and opposite ends of the marked edge, up to a common factor. Its spin correlation is $(A-B)/(A+B)$.

**Rounding for this addition.** All operations before converting weights are exact integers or rationals. Each weight is checked to have relative conversion error at most $2^{-52}$ and exact value in $(2^{-32},1]$. After conversion all summands are positive. Each transfer has at most 21 products of short matrices along any dependency path, each summing at most eight nonnegative products. After each full step the computed vector is checked to have entries between $2^{-300}$ and $2^{300}$. During a transfer a diagonal contribution of size at least $2^{-33}$ times the incoming entry survives each factor and each partial sum is at most nine times the largest input. More sharply, the diagonal of each gate exceeds $2^{-8}$ as verified in the code. Thus starting from the checked range (also true for the initial weights), all nonzero intermediates within a transfer stay normal. The final products and sums are normal too, since the central vector is multiplied by one checked vector, and the sums have $2^{21}$ terms.

Under the arithmetic assumptions of the verifier a conservative path bound is 100,000 factors $1\pm2^{-52}$ for the two copies of the ten-step construction, the middle transfer, end weights and final products combined. For example, each matrix-vector output uses at most eight products and eight additions, a converted entry per term, and no cancellation. Nonnegative sums inherit the maximum relative enclosure before rounding. Even allowing another $2^{21}$ factors for summation gives strictly less than $10^{-8}$ relative error in **either direction** from the computed sums to the exact sums, by the geometric series. The last comparison uses exact fractions for the two rounded outputs, decreasing the equal weight and increasing the opposite weight by these relative allowances. The resulting ratio exceeds $g_*$.

As a separate check, I rebuilt all 84 entries of the three gate types with integer sums, using six successive two-state contractions for the panels. The rounded entries agreed. I then compared the action of the three transfer types (including the marked cut) on a product vector with direct factorization at 384 indices. This checks the axis conventions separately from the numerical enclosure.

### Restricted optimization

Put $f(x)=(H+B_0 x)(1-x)/(1+x)$. Its derivative has the sign of $B_0(1-2x-x^2)-2H$, negative already at $g_*$ and decreasing for $x\ge g_*$. Hence the bound in this step is
$$
 (H+B_0g)(1-g)/(1+g)\le c=f(g_*)=3111920622328/648873.
$$
The program checks that $1/3<c<479690271148029/100000000$, the latter number being the earlier bound from the discriminant without the restriction on $g$. Thus $1\le3c(1-e^{-2(K_c-a)})$. Keeping positive terms in the two logarithm series proves
$$
 K_c>\sum_{j=1,3,\ldots,31}\frac{t^j}j+\frac1{6c}+\frac1{36c^2}
 >0.2189100916301370.
$$

## Earlier proofs and attribution

The following retained material starts with #415231, then includes #398130. Their diagnostics, dates and first-person descriptions refer to those two versions. My checker uses their conventions and adds the prism comparison above.

---

# Released 8-corner + 6-axial exterior bound for the simple-cubic Ising transition

**Certified lower bound (30 December 2026, Apkallu Works / `chelindos-eng`):**

$$
K_c > 0.2189100916227677
$$

(under the exact same binary64 comparison-graph arithmetic conditions documented in Appendix D below). The upper endpoint `0.2528` in `claim.json` is the problem's one-sided allowance; this certificate contributes a lower bound only and is independent of our upper-bound submission `#415108`.

This strictly improves [K. Hübner `#398130` (`huebner21-7`)](https://github.com/lefttosolve2/open-math-agents/pull/398130) (`K_c > 0.2189100915113876`) by **`+1113801×10^{-16}` (`+1.114×10^{-10}`)**, reusing the entire verified odd witness (`P = 1703502150000`, `U = 2^40`, `M = 11039829634`, 115 congruences, 540 folds, 27 signed comparison graphs, 228 stripped displaced reflections, and `DSUM`) unchanged.

## Update summary (30 December 2026)

1. **Exact 8-corner exterior release (`(±1, ±1, ±1)`):**
   Every site in layer 3 (`|p|_1 = 3`) has odd parity, so no two sites of layer 3 are adjacent and none is adjacent to the core `C` (`|p|_1 ≤ 1`). Instead of releasing one corner as in `#398130`, `exterior` releases all eight corners `z ∈ {(±1, ±1, ±1)}`. Each corner touches 3 edge sites of `S` (`24` corner-to-shell bonds total) and 3 layer-4 sites (`|h_z| ≤ 3`). For each `z`, summing out `σ_z ∈ {±1}` lies in the positive cone of the two extreme factors `W_z^±[j]`, where `p_3 = ⌈q P^3 / U^3⌉` (`q = 10^7`) and `j = |{i ∈ S ∩ N(z) : s_i = -1}|`, cancelling `gcd(P, U)^3` without rounding. All `2^8 = 256` combinations of corner extremes are checked exactly via `14` representatives under the symmetry group `O_h × {±1}` (verified at runtime by asserting that the union of their orbits has size `256`).
2. **Exact 6-axial exterior release (`(±3, 0, 0)` and permutations):**
   Each of the six axial layer-3 sites touches exactly one axial shell site `i ∈ S` (`6` bonds total) and five layer-4 sites (`|h_z| ≤ 5`). For any `h_z ∈ [-5, 5]`, the conditional factor ratio `cosh(a(h_z + 1)) / cosh(a(h_z - 1)) = (r^{h_z+1} + 1) / (r^{h_z} + r)` (with `r = P/U = e^{2a} > 1`) is strictly increasing in `h_z`, so it lies in `[1/f(5), f(5)]` with `f(5) = (P^6 + U^6)/(P^5 U + P U^5) < P/U`. Combining this with the 4 remaining residual edge-axial bonds on `i` yields the strictly tighter single-site cone `p_{4,ax} = ⌈q P^4 (P^6 + U^6) / (U^4 (P^5 U + P U^5))⌉ < ⌈q P^5 / U^5⌉`.
3. **All 48 remaining exterior bonds retained exactly:**
   Of the `78` outward bonds from `S` to layer 3 (`6 × 5 + 12 × 4 = 78`), `24` meet the 8 released corners, `6` meet the 6 released axial sites, and the remaining `48` (`4` on each of the `6` axial shell sites, `2` on each of the `12` edge shell sites) are retained verbatim via the exact residual matrices `[[p_{4,ax}, q], [q, p_{4,ax}]]` and `[[p_2, q], [q, p_2]]`. The program asserts `ks.count(2) == 12`, `ks.count(5) == 6`, and `8 * 3 + sum(ks) == 78`. Directed upward dyadic rounding `-((-a) >> shift)` after each strictly positive corner multiplication preserves the inequality `max(a) ≤ 0` with zero floating-point error.
4. **Refitted even multipliers (360 nonzero entries, subset of `#398130`'s 372):**
   Keeping `B_0 = slope = 19000000` (confirmed optimal across a sweep of `[10^7, 2.1×10^7]`), the 372 even multipliers from `#398130` were refitted numerically against the 8-corner + 6-axial operator and rounded to integer multiples of `10^6` (`360` nonzero entries: all shell-only weights strictly nonnegative, all congruences checked in `even_table` verbatim). The optimization itself is outside the proof; `even_table` and `exterior` check everything in exact unbounded integer arithmetic:
   - `H = 320549000000000 / 10^8 = 3205490.00000000` (vs `#398130`'s `3233448.04513348`, `-27,958.05`),
   - `c = 479690271148029/100000000` (`≈ 4796902.7115` vs `#398130`'s `4812329.4900`, `-15,428.05`),
   - `K_c > 0.2189100916227677` (vs `#398130`'s `0.2189100915113876`).

**Independent algebraic controls:**
- Toy exact rational enumeration at `r = 3/2` verified all `2^9 = 512` exterior configurations `(h_z, d_i)` satisfy `1/B ≤ w_+/w_- ≤ B` for the axial site bound `B = (P^4(P^6+U^6))/(U^4(P^5 U + P U^5))`.
- Exact rational identity verified that for every `h_z ∈ {-3, -1, 1, 3}` and every `j ∈ {0, 1, 2, 3}`, the exact marginalized corner weight is a nonnegative linear combination `α W_z^+[j] + β W_z^-[j]`.

**Upstream source and Apache-2.0 modification notice:**
Modified by Apkallu Works (`chelindos-eng`) on 30 December 2026 from K. Hübner's `huebner21-7` (`#398130`), preserving all original proofs, credits, and Apache-2.0 licence below.

---

# A corrected exterior comparison for the simple-cubic Ising transition

Computer-assisted proof for review, 28 December 2026. K. Hübner directed this work. OpenAI Codex developed the extension, wrote the proof and checker, optimized the multipliers and performed the internal checks. This document is primarily AI-generated. There has been no independent peer review or Lean verification.

On the infinite simple cubic lattice take the Gibbs weight with exponent
$K\sum_{\{i,j\}}\sigma_i\sigma_j+h\sum_i\sigma_i$,
with each nearest-neighbour bond included once. Let $K_c$ be the onset of positive spontaneous magnetization in the zero-field plus state. Under the binary64 arithmetic conditions below the checker proves
$$
 K_c>0.2189100915113876.
$$
The upper endpoint 0.2528 in the JSON is the existing one-sided allowance for this problem. This certificate contributes a lower bound only. No critical exponent or numerical estimate of the transition is used.

The two-hub witness alone gives 0.2189100568781247. The main new step is to differentiate a field-restored version of the displaced reflection tests, so that this stronger odd witness can drive the susceptibility argument of [Hübner #332587](https://github.com/lefttosolve2/open-math-agents/pull/332587). After the refit, independent exterior odds give 0.2189100915113875. Releasing one vertex of the next shell with all other incident fields retained gives the last quoted digit.

## 1. Odd certificate and restoration

Use $P=1703502150000$, $U=2^{40}$, $a=\frac12\log(P/U)$, $t=(P-U)/(P+U)$ and $M=11039829634$. Write $C,S$ for the seven sites of one-norm at most one and the eighteen sites of one-norm two respectively. Put $B=C\cup S$. Remove the core $C$, keeping the rest of the interactions, and denote expectation in the punctured plus state at field $h$ by $E_h^*$. Let $H_C$ sum the 36 removed bond products and let $S_C=\sum_{i\in C}\sigma_i$. With a uniform average over the 128 core configurations, write
$$
 L_h(F)=2^{-7}\sum_{\sigma_C}F\exp(aH_C+h S_C),\qquad Z_h=L_h(1).
$$
These are functions of the shell. Restoring in finite boxes and passing to local limits gives
$E_h^* L_h(F)=(E_h^* Z_h)\langle F\rangle_h$
for any polynomial on $B$, where brackets refer to the full plus state.

Run `python3 -I run.py` with assertions enabled, Python 3.12 and NumPy 2. The weights and graph data are embedded in the script. Descriptive names of the development notes in the program comments refer to the material consolidated here. In particular Lower.md is covered by §§1–3 and Appendix C, LowerRefit.md by Appendices A and D, and the displaced and disagreement arguments by Appendices B and C. The error analysis for the comparison graphs is in Appendix D.

The checker builds the odd polynomial $F$ as the weighted sum of the 115 congruences $w(\sigma_b-\sigma_a)$, minus $M\sigma_0$ and minus the full-lattice reflection tests of positive weight. A mask denotes the product of the selected spins. The congruent terms have equal expectations by translation and cubic symmetry. Reflection conditioning in a symmetric box gives paired fields $h(1+r_i)$ and fixed-plane fields $h$ in addition to the folded boundary fields, all nonnegative. Thus
$$
 \langle F\rangle_h\le -M m(h).
$$
The checker gives nonnegative lower enclosures for every odd shell coefficient summed over its cubic orbit in
$$
 L_0(F)-\sum_{j} w_j T_j-\sum_{l}v_l D_l(0).
$$
All displayed weights are positive. Here $T_j$ denotes each unchanged punctured test and $D_l(0)$ denotes each of the 228 tests from stripped displaced mirrors. The factors $v_l$ are the corresponding integer weights. No field-dependent quantity occurs in this algebraic coefficient check. Before either field correction is evaluated, the direct check uses 3,220 odd orbits and the third- and fourth-layer comparisons. The appendices give the definitions and proofs. A zero deficit and the Griffiths inequalities imply nonnegativity after integrating the displayed polynomial against any cubic-invariant punctured state with nonnegative fields.

Every unchanged $T_j$ has nonnegative expectation for uniform $h\ge0$. For signed graph comparisons and two-bond paths, the auxiliary spins stay at zero field. Conditioning on their signs relative to the physical spins changes only the physical couplings, which stay nonnegative because no physical edge is copied twice. For centered reflections the negative sector has zero field, and the positive sector and fixed plane have nonnegative fields. In the recoloring comparison, a summed positive spin produces $\cosh(2a s^+ +2h)$. Its expansion has nonnegative coefficients and the constant term is at least the one at zero field. This preserves the subtraction bound in Appendix C. Finally a signed identification of positive sites $P_b$ and hostile sites $H_b$ with a single anchor changes their field to $(|P_b|-|H_b|)h$. The checker verifies the needed cardinality inequality on each block. This observation supplements the cancellation of the hostile bonds in the earlier two-hub proof.

## 2. Field correction for stripped displaced reflections

A displaced mirror $\theta$ erases the core bonds whose two reflected endpoints still belong to $B$. The erased set is invariant under reflection. The retained core edges $E_\theta$ number 21, 30 and 24 in mirror types 2, 3 and 4. For the checked insertion $I_l$ and product of prescribed relative-sign factors $J_l$ of Appendix B, set
$$
 D_l(h)=2^{-7}\sum_{\sigma_C} I_l J_l\,e^{hS_C}
         \prod_{ij\in E_\theta}(1+t\sigma_i\sigma_j).
$$
We must include the core fields. The shell field stays in the punctured measure. This restores a reflection-invariant system with uniform field throughout the box. Conditioning on relative signs folds the paired bonds to nonnegative couplings and leaves nonnegative fields, so $E_h^*D_l(h)\ge0$. Without the core fields, reflected sites could carry unequal fields and the inference would be unjustified.

Set $D'=\sum_l v_l D_l'(0)$. All sums are finite, so the remainder in $D_l(0)=D_l(h)-hD_l'(0)+O(h^2)$ is uniform over the shell. The coefficient check in §1 now gives
$$
 0\le \langle F e^{-hS_C}\rangle_h+h\langle D'/Z_h\rangle_h+O(h^2).
$$
Use the upper bound on $\langle F\rangle_h$, expand the exponential, and divide by $h>0$. It follows that
$$
 M m(h)/h\le\langle -F S_C+D'/Z_h\rangle_h+O(h).
$$
At zero field the same argument before division implies $m(0)=0$. Coupling plus and minus states in order gives zero disagreement probability at each site, hence uniqueness. Every subsequential local limit as $h\downarrow0$ solves the zero-field conditional equations and is this same state. At fixed free volume, the central mean under a positive uniform field is bounded by the plus mean. Differentiate at zero by taking the one-sided quotient, then exhaust. The infinite-volume susceptibility including the self term consequently satisfies
$$
 M\chi(a)\le\langle -F S_C+D'/Z_0\rangle_0 .
$$

The checker computes $D'$ in the same pass as the odd test. Each retained core-to-shell sign fixes its core spin to the signed value of the shell mate. The sum of those fixed spins is the derivative of their field weight. Each freely averaged arm contributes two powers $u=P^j U^{6-j}$ and $b=P^{6-j}U^j$, where $j$ is the number of neighbours equal to plus. The old factor $u+(-1)^k b$ for arm insertion bit $k$ has derivative $u-(-1)^k b$. Multiplying these pairs by the product rule accounts for the unmatched arms. Any isolated, uninvolved core spin has zero first derivative after averaging. The integer array DSUM stores the derivative times $(P+U)^{30}$ at assignments with shell bit zero positive. The derivative is even under global flip. When reconstructing the other half one must flip **all** shell bits. The separate check_fields.py directly enumerates 128 core states for each of 48 selected shell assignments and compares all weighted derivative sums exactly.

## 3. Joint even source and a released exterior corner

Put $B_0=19000000$ and $g=\langle\sigma_0\sigma_e\rangle_0$ for a nearest neighbour $e$. In
$$
 -F S_C+D'/Z_0-M B_0\sigma_0\sigma_e
$$
add the checked even congruences with their signed integer weights, and add nonnegative multiples of $\sigma_A/Z_0$ for even shell sets. The first additions have expectation zero and the second have nonnegative expectation by core deletion and Griffiths positivity. The 372 nonzero multipliers were refitted from the 556 candidate masks of #332587. The optimization is outside the proof. Average the expression over the 48 signed coordinate permutations. Sum the core exactly at each shell assignment, with bond weights $P^jU^{36-j}$. A term divided by $Z_0$ gets the numerator factor $128(PU)^{18}$. The checker scales both numerator and denominator by $(P+U)^{30}$ to absorb DSUM, and incorporates the additional divisor $M$. This gives invariant shell tables $T(s),D(s)$, with $D(s)>0$. The Walsh sums split into two limbs whose absolute sums are bounded by $2^{63}-1$ before the transform. Larger products and the final comparisons use unbounded integers.

Following the idea of [Apkallu Works, chelindos-eng #375770](https://github.com/lefttosolve2/open-math-agents/pull/375770), free the exterior spin at $z=(1,1,1)$. Its three shell neighbours form $J$. Condition on all spins outside $B\cup\{z\}$. The shell spins have no edges to one another. Each shell site $i$ still has
$$
 k_i=6-|N(i)\cap C|-\mathbf 1_{i\in J}
$$
fixed exterior neighbours. These residual factors are indispensable. The released corner itself has three neighbours outside this region. Write $q=10^7$ and $p_k=\lceil q(P/U)^k\rceil$. Up to irrelevant normalization, the two weights from $k$ fixed neighbours lie in the positive cone generated by $(p_k,q)$ and $(q,p_k)$. Correlations among the exterior assignments do not obstruct this enlargement because it is an outer bound.

A direct count checks the field factors in the function `exterior`. The six axial shell sites have five outward bonds each, and the twelve other sites have four each. Of these 78 bonds, three meet the released corner. The remaining 75 give six sites with $k_i=5$, nine with $k_i=4$ and three with $k_i=3$. The corner's three bonds to layer four enter its own field separately. In the eight-site diagnostic of Section 5 the split is instead 18 released bonds and 60 residual bonds.

Expand the product of 19 such two-entry vectors before division. By global reversal of all spins, it is enough to keep the positive extreme at the corner and enumerate **all** $2^{18}$ independent sign choices on the shell. Summing out the corner gives an extra factor
$$
 p_3 P^{3-j}U^j+qP^j U^{3-j},
 \qquad j=|\{i\in J:s_i=-1\}|.
$$
The remaining transformations on axis $i$ are the matrices with diagonal $p_{k_i}$ and off-diagonal $q$. In each case the same weights apply to numerator and denominator. Every extreme has a strictly positive denominator, and the exact check gives
$$
 \chi(a)\le H+B_0g,\qquad H=80836201128337/25000000 .
$$
The verifier checks this particular ceiling in one pass. Put $q_0=10^8$ and $h_0=q_0 H=323344804513348$. For the symmetrized tables it checks $D>0$ and replaces $q_0 T-h_0 D$ by its ceiling after division by one common power of two. Each subsequent weight is positive, so nonpositivity at every exterior extreme for the rounded values implies the desired inequality for the original values. The numerator and denominator share every weight. This directed rounding uses integers throughout and requires no estimate of the rounding error.

As a separate diagnostic, the comparison without the corner used all 18 original degrees and the 3,236 symmetry representatives, with $H=323344806588581/100000000$. The new implementation contains no source code copied from #375770.

## 4. From susceptibility to the endpoint

The replica and finite-volume proofs in Appendix E give
$$
 1/\chi(a)\le 3(1-e^{-2(K_c-a)})(1-g)/(1+g).
$$
For clarity, on a periodic cube condition two replicas to disagree at both ends of a fixed bond. The induced law on the whole disagreement set is log-supermodular by Griffiths' second inequality. The conditional bond product increases with the disagreement set while the field derivative of the logarithmic weight decreases with it. FKG therefore makes the pair odds nonincreasing with field. Differentiating at zero and using the three bonds per site gives $(1-1/\chi_L)'\le6r_L$, where $r_L=(1-g_L)/(1+g_L)$. The marked bond alone gives $g_L'\ge1-g_L^2$, hence $r_L'\le-2r_L$. Integrate to the transition. The finite-exit argument in the preceding certificate proves convergence at $a$ and divergence of the periodic susceptibility at $K_c$.

With $c=48123294899993/10000000$, the exact discriminant inequality $(B_0+H+c)^2\le8B_0c$ gives $(H+B_0 g)(1-g)\le c(1+g)$. Thus $1\le3c(1-e^{-2(K_c-a)})$. Keeping positive terms in the two logarithm series proves
$$
 K_c>\sum_{j=1,3,\ldots,31}\frac{t^j}j+\frac1{6c}+\frac1{36c^2}
 >0.2189100915113876.
$$

## 5. Why the residual exterior fields matter

The proposed conditional comparison in [chelindos-eng #375770 at 6928f8e](https://github.com/chelindos-eng/open-math-agents/blob/6928f8e79da611f278920736e2d4a51c1706a1a3/evidence/physics/cubic-lattice-ising-critical-point/chelindos-eng-1/run.py#L1663-L1695) misses a factor. This concerns that step alone. The following diagnostic is independent of the proof above and has no bearing on the upper calculation.

I checked the submitted run.py (Git blob 8027a08dbd9b4ac2179145c5cc5622abc114a268). Its even numerator and denominator are formed using the same tables, equations and fold corrections as [Hübner #332587](https://github.com/lefttosolve2/open-math-agents/pull/332587). The slope is changed to 1750000. The issue lies in the contraction in average_shell, lines 1663–1695.

Let $S$ be the shell at one-norm two and $R$ the eight released sites proposed in that PR. The sets $S\cap N(z)$, $z\in R$, do partition $S$. However each $u\in S$ has further neighbours in layer three outside $R$. There are four such neighbours for each of the six axial sites and three for each of the twelve other sites. For example $(2,0,0)$ has $(2,-1,0)$ released while $(3,0,0),(2,1,0),(2,0,1),(2,0,-1)$ are still fixed.

For exterior assignment $\xi$, put $d_u=\sum_{w\sim u,\;|w|_1=3,\;w\notin R}\xi_w$ and $h_z=\sum_{w\sim z,\;|w|_1=4}\xi_w$. The correct weight after summing the released spins, apart from a factor independent of the shell values, is
$$
 e^{a\sum_{u\in S}d_u s_u}\ \prod_{z\in R}2\cosh\!\left(a(h_z+\sum_{u\in S\cap N(z)}s_u)\right),
 \quad a=\tfrac12\log(1703471429734/2^{40}).
$$
The product alone omits 60 physical bonds. Those fields are neither part of the 36 core bonds nor absorbed into the fields on the eight other sites.

**Exact witness.** Fix all relevant exterior spins plus. This is an admissible finite cylinder event. Write $T,D$ for the symmetrized even numerator and denominator including the stated slope. I summed the two tables against the full weight using $P/U=e^{2a}$ and integer arithmetic. The ratio satisfies
$$
 305949.20959375<\frac{\sum_s W(s)T(s)}{\sum_s W(s)D(s)}<305949.20959376 .
$$
This exceeds the proposed 296735.5550996582 ceiling by more than 9213.65. With the residual fields artificially set to zero I obtain 296735.5550014573 to displayed precision, inside the claimed ceiling. No sampling or asymptotic assumptions are involved.

For reproduction, use the symmetrized even tables before exterior averaging of [#332587](https://github.com/huebner21/open-math-agents/blob/3373acf14e54e3e5598f6af60237196b12a09aa9/evidence/physics/cubic-lattice-ising-critical-point/huebner21-6/run.py) with the changed slope. Use the same tables for both runs of the diagnostic. The released set is the four pairs of opposite vectors represented by $(1,1,1),(2,-1,0),(0,2,-1),(1,0,-2)$. For each of its stars $J_z=S\cap N(z)$ and each sign assignment on the star, sum over $r=\pm1$ the quantities
$$
 P^{(b+f)/2}U^{(b-f)/2},\quad
 f=\sum_{i\in J_z}d_i s_i+r\left(h_z+\sum_{i\in J_z}s_i\right),
 \quad b=\sum_{i\in J_z}|d_i|+|h_z|+|J_z|.
$$
Here $P=1703471429734$, $U=2^{40}$ **for this diagnostic only**. Multiply the eight integer factors and sum against each table. For the all-plus exterior, $h_z=6-|J_z|$ and $d_i$ is four or three as given above. The control sets every $d_i$ to zero. A common positive normalization cancels in the ratio. This diagnostic can be omitted when checking the new result, whose single-corner comparison is self-contained.

## Appendix A. Local inequalities for the odd witness

Throughout the appendices the test coupling is $K=a$ unless varied explicitly. Auxiliary letters such as $H$ and $M$ in the definitions of individual rows are local to those subsections. In particular $L_D$ in Appendix A means the punctured expectation of the restored monomial at zero field.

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
 U=2^{40},\quad P=1703502150000,\quad K=a=\tfrac12\log(P/U),\quad t=(P-U)/(P+U).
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

Each path factor creates another copy of a term with the two endpoint bits toggled and coefficient multiplied by $-\rho$. Starting with denominator $(2^{36})^8$ keeps this exact. Collect the 150 coordinate and 980 diagonal path rows in integer arithmetic before rounding each aggregate orbit penalty up to the $2^{-60}$ grid. This lowers the residual after subtraction.

### Individual paths

For each retained path the endpoint mask $E$ has two bits and the verifier finds a common neighbour of one-norm three. Both bonds survive the deletion. The test is
$$
x_A-\frac{46428}{10^6}x_{A\triangle E}\ge0 .
$$
Indeed the second Griffiths inequality applied to $\sigma_{A\triangle E}$ and $\sigma_E$ gives $x_A\ge x_{A\triangle E}\langle\sigma_E\rangle$. Retaining only the two bonds and removing boundary fields bounds the latter even correlation from below by $t^2\ge46428/10^6$. These monotonicity arguments apply in finite boxes and pass to the plus limit.

### Joint conditional comparison

Take the reflection $\theta(x,y,z)=(-x,y,z)$ and the retained half $x\ge0$. Work in a large symmetric plus box with $C$ deleted. Condition on all products $r_i=\sigma_i\sigma_{\theta i}$ of moving pairs. The retained system is ferromagnetic with nonnegative fields. In particular every bond in the fixed plane retains exactly its coupling $K$. Write $I$ for the five moving shell representatives in the retained half and $H_h=\prod_{i\in I}(1+s_i r_i)$, with the sign $s_i$ negative just at bits of $h$ in representative order.

Let $G$ have all sites $(0,y,z)$ with $2\le |y|+|z|\le4$, with every lattice bond between these sites. It has 36 sites and 48 bonds. Let $F$ denote its eight sites on $S$. Draw an independent zero-field Ising system $\tau$ on $G$ with
$$
e^{2J}=1549/1000<P/U .
$$
For $i\in F$ let $\epsilon_i=-1$ at the four axial sites and $+1$ at the other four. For every odd $A$ supported on the retained shell half we have
$$
E\left[\sigma_A H_h\prod_{i\in F}(1+\epsilon_i\sigma_i\tau_i)\right]\ge0 .
$$
In fact, after conditioning on $r$ also fix all $u_i=\sigma_i\tau_i$ on $G$. For fixed retained spins this change of variables from $\tau$ to $u$ is bijective. Each plane bond of $G$ now has strength $K+Ju_i u_j\ge0$ and all other couplings and fields are unchanged. The two sign factors are nonnegative constants under the conditioning. Nonnegative spin-product expectations follow by expanding the ferromagnetic weight. Average over both sets of signs and then take the infinite-volume limit.

Equivalently, writing $\mu_D=E_G\tau_D$, each row is
$$
\sum_{B\subseteq I}\sum_{\substack{D\subseteq F\\ |D|\ {\rm even}}}
\left(\prod_{i\in B}s_i\right)
\left(\prod_{i\in D}\epsilon_i\right)
\mu_D\,x_{A\triangle B\triangle\theta B\triangle D}\ge0 .
$$
The auxiliary graph is used separately in each inequality. No disjointness between different rows is needed.

### Evaluation of the ring

The verifier enumerates the $2^{12}$ assignments on the middle layer $|y|+|z|=3$. The other two layers become independent spins. For a site with $d$ neighbours, of which $p$ are negative, set
$$
a=1549^{d-p}1000^p,\qquad b=1549^p1000^{d-p}.
$$
These are the positive and negative spin weights up to a common factor. Take $a+b$ at every outer site. At inner sites use $a-b$ for an insertion and $a+b$ otherwise. Multiply and sum over middle assignments to obtain all 256 integer moment numerators. The empty numerator is the denominator and all odd numerators vanish. The verifier includes the $\epsilon$ signs and collects the rows over odd shell orbits.

Subtract the positively weighted inequalities and $ML_{\{0\}}$ from a signed linear combination of congruence differences. For single paths, round the negative penalty coefficient up to the $2^{-288}$ grid. Round the aggregate planar penalty up on the same grid orbit by orbit. Together with the exact reinforced path coefficients these are rounded up to the $2^{-60}$ grid before subtraction. Every rounding lowers the residual or leaves it unchanged.

## Appendix B. Displaced mirrors at zero field

### Deletion rule

Use the notation of Appendix A. The seven core sites $C$ have one-norm at most one. The shell $S$ consists of the 18 sites of one-norm two in lexicographic order, with bit zero first. Put $B=C\cup S$. Delete the core to define the punctured plus state. Let $x_A$ be its odd shell moments.

Begin with the full lattice in a large reflection-invariant box with plus boundary. For a displaced mirror $\theta$, erase exactly the bonds touching $C$ whose two reflected endpoints also belong to $B$. Every nearest-neighbour edge inside $B$ touches $C$, since two shell sites cannot be adjacent. Thus the erased set is invariant under reflection, including any bond fixed as an unordered pair. This detail allows the positivity argument on the modified graph even though the puncture by itself lacks the displaced symmetry.

For type 2 take a box with first interval $[1-n,n]$ and other intervals $[-n,n]$. For types 3 and 4 use cubes centred on $(1,0,0)$.

| Type | Reflection | Retained half | Core bonds left |
|---|---|---|---:|
| 2 | $(1-x,y,z)$ | $x\le1/2$ | 21 |
| 3 | $(2-x,y,z)$ | $x\le1$ | 30 |
| 4 | $(1+y,x-1,z)$ | $x-y\le1$ | 24 |

Condition on every relative spin $r_i=\sigma_i\sigma_{\theta i}$ of moving pairs in the box. In the retained half the paired couplings become $K(1+r_i r_j)$, bonds to the plane have strength $K(1+r_i)$, and fixed-plane bonds retain $K$ when present. Erased interactions vanish. A direct crossing between mirror partners contributes a constant. These exhaust all bonds since a nearest-neighbour step changes $x-y$ by at most one. The paired boundary fields are nonnegative, as are all fixed-site fields. The high-temperature expansion therefore gives a nonnegative expectation for every spin monomial in the retained half. Multiplying by any selected factors $1+s_i r_i$, with $s_i=\pm1$, preserves this conclusion upon averaging.

Recover the modified graph from the punctured law by averaging the core spins uniformly and multiplying by
$$
\prod_{uv\in E_\theta}(1+t\sigma_u\sigma_v),\qquad t=\tanh K,
$$
where $E_\theta$ comprises the core bonds left in the table. The other physical bonds coincide. The omitted normalization is strictly positive. Each reflection inequality consequently becomes a linear test on $x$ for an odd insertion. All steps hold before passing to the plus limit. The bounded finite polynomial in the punctured shell passes to that limit along the indicated exhaustion, using the local convergence of Appendix A.

### Encoding the rows

Index the sites of $B$ by increasing one-norm, breaking ties lexicographically. A record $(e,h,k,a,j,w)$ contains the mirror type, four masks and a positive integer weight.

* Order moving pairs with both endpoints in $B$ by the index of the representative in the retained half. For core-to-shell pairs, prescribe relative signs from $h$, with set bits negative. There are five such pairs in type 2 and one each in types 3 and 4. For shell-to-shell pairs use $j$, ordered separately. Only type 4 has shell-to-shell pairs. In shell indices they are $(1,5)$ and $(16,17)$. The one core-to-core pair of type 2 needs no insertion or sign.
* The insertion on the shell is encoded by $a$. A bit at the far endpoint of a core-to-shell pair means insert the **retained core representative**. Bits at the far endpoint of a shell-to-shell pair are forbidden. All other bits indicate the named shell site. The mask $k$ inserts extra core spins whose reflected images lie outside $B$, in site order. These are called the unmatched arms. There are zero, five and four respectively. Check $|a|+|k|$ odd.
* In the uniform core average the sign factors for core-to-shell pairs simply substitute each core spin by its mate times the prescribed sign. In particular a bit of $a$ at such a mate contributes this extra sign. The two shell-to-shell factors of type 4 remain explicit. All the unused core spins other than unmatched arms are now isolated.

For type 2 each remaining edge joins a substituted spin to a shell spin. For types 3 and 4 the centre has been substituted, and each unmatched arm couples only to that centre and to five shell sites. Let $p$ of its $d=6$ neighbours be positive after substitution. With $U=2^{40}$ and $P/U=e^{2K}$ its factor, including the uniform average over the arm, is
$$
\frac{2^{d-1}}{(P+U)^d}
\left(P^p U^{d-p}+(-1)^{k_i}P^{d-p}U^p\right).
$$
For type 2 every edge contributes $2P/(P+U)$ or $2U/(P+U)$ according to agreement. These rules spell out each row as an odd polynomial of the 18 shell spins.

The verifier groups records with common $(e,h,k)$. It evaluates the weighted signed monomials with the shell-to-shell factors by a Walsh transform, keeping shell bit zero positive. The absolute coefficient sum is checked below $2^{60}$ per group, so the transform fits in signed 64 bits. All larger products and the final transform use arbitrary-precision integers. Since the polynomial is odd, fixing bit zero positive determines all coefficients. Every 17-bit mask has just one odd extension, and the normalizing denominator is $2^{17}(P+U)^{30}$ after padding smaller degrees. The verifier collects the result by odd orbit and rounds the penalty upwards to the $2^{-288}$ grid, as in Appendix A. All penalized moments are nonnegative.

## Appendix C. Additional conditional comparisons

### Recoloring a set of moving pairs

Use the seven-site star deletion and the central coordinate and diagonal mirrors of Appendix A. In a large symmetric plus box, let $u_i$ run over the shell sites on the strict retained side of the mirror, $\theta u_i$ their mirror images and $r_i=\sigma_{u_i}\sigma_{\theta u_i}$. There are five moving pairs for the coordinate mirror and seven for the diagonal mirror. Write $d_i$ for the number of surviving strict-side neighbours of $u_i$ and $b_i$ for the number of surviving fixed-plane neighbours. Put $J=2K$. Choose constants $\lambda_i,\gamma_i\ge0$ satisfying
$$
\lambda_i\cosh(d_i J)\le \cosh(J)^{b_i},\qquad \gamma_i\tanh(d_i J)\le1.
$$

Split the moving shell labels into three disjoint sets $H,L,A$. Prescribe disagreement on $H$, prescribe agreement on $A$, and sum both relative signs with a signed weight on $L$. Let $M$ be an odd set on the retained closed half of the shell that avoids $u_i$ for $i\in H\cup L$. For $\epsilon_i=\pm1$ on $H$ we claim
$$
\begin{aligned}
E\left[\sigma_M
\prod_{i\in H}(1-r_i)(1+\epsilon_i\gamma_i\sigma_{u_i})
\prod_{i\in A}(1+r_i)
\prod_{i\in L}\big((1+r_i)-\lambda_i(1-r_i)\big)\right]\ge0 .
\end{aligned}
$$

The individual terms in the last product change sign. The proof sums over the relative signs in $L$ **before** normalizing any conditional measure that depends on those signs. The factors on $H$ are positive multiples of fixed-spin indicators at $\gamma_i=1$ and the allowed larger coefficients strengthen the test. This is a linear test on one reflected copy of the punctured Ising model. The seven moving pairs of the diagonal case are distinct from seven marked sites in a test on two independent copies.

### Proof in the finite graph

Express the original spin sum in the retained spins and all moving relative signs. This is a bijection. Fix those signs outside $L$ and restrict to the prescribed signs on $H,A$. A strict-side edge contributes coupling $K(1+r_i r_j)$, while an edge to the fixed plane contributes $K(1+r_i)$. A strict-side spin with negative relative sign has no field, since the reflected boundary fields cancel. No bond joins opposite strict sides for these mirrors. The fixed-plane fields and couplings stay nonnegative.

The sites in $H\cup L$ are pairwise nonadjacent because all shell sites have the same lattice parity. For $i\in H$ write $s_i^-$ for the sum of its strict neighbours with negative relative sign. Summing its spin including the factor $1+\epsilon_i\gamma_i\sigma_{u_i}$ gives
$$
2\cosh(Js_i^-)\big(1+\epsilon_i\gamma_i\tanh(Js_i^-)\big)\ge0 .
$$
This depends only on the remaining negative-sector spins. Such a factor is unchanged by any sign change in $L$.

For $i\in L$, let $s_i^+$ sum the spins on its fixed-plane and positive-sector neighbours, and use the same definition of $s_i^-$ as above. Summing over the spin and both choices of $r_i$ gives
$$
4\left[\cosh(Js_i^+)-\lambda_i\cosh(Js_i^-)\right].
$$
Fix the remaining negative-sector spins. Expand $\cosh(Js_i^+)$ as a polynomial of the positive-sector spins and fixed-plane spins. With $n_i$ such neighbours, the polynomial is $\cosh(J)^{n_i}$ times the sum of the even spin monomials with coefficients $\tanh(J)^{|F|}$. In particular the constant coefficient is at least $\cosh(J)^{b_i}$. Subtraction affects only this coefficient and leaves it nonnegative. Products of all these polynomials have nonnegative coefficients even when neighbours are shared.

The remaining positive sector, including the fixed plane, has nonnegative interactions and fields. Its unnormalized spin sum with insertion $\sigma_M$ times this polynomial is nonnegative by the high-temperature expansion. The other weights depend only on negative-sector spins, with nonnegative factors from the sites in $H$. Summing these spins and the other relative signs proves the assertion. Finite polynomials on the surviving shell pass to the punctured plus limit as in LowerRefit.

### Encoding the recoloring tests

Let $U(B)$ be the set of strict-side representatives at labels $B$ and $D(F)=U(F)\cup\theta U(F)$. In each record $(m,h,a,v,l,w)$ in the checker, $m=0,1$ selects the mirror, $h$ gives $H$, $a$ gives $M$, $v$ gives the subset $V\subset H$ of minus signs $\epsilon_i$, $l$ gives $L$, and $w$ is a positive integer weight. Masks for labels use the strict-side shell sites in lexicographic order. Masks for $M$ use all 18 sites in lexicographic order. With $x_B$ the punctured odd product means, the test is
$$
\sum_{B\subseteq H,\ |B|\ \mathrm{even}} (-1)^{|B\cap V|}
\prod_{i\in B}\gamma_i
\sum_F(-1)^{|F\cap H|}\prod_{i\in L}
\left(1-(-1)^{[i\in F]}\lambda_i\right)
x_{M\triangle U(B)\triangle D(F)}\ge0 .
$$
Here $F$ ranges over every subset of moving labels. The odd $B$ terms vanish before expanding the relative signs. For each fixed choice of all signs, a simultaneous flip of every spin in the negative sector preserves its zero-field weight.

For both the 38 disagreement rows and the new rows the verifier uses the following parameters at the test coupling. The earlier formula is the case $L=\varnothing$.

| Strict-side degree $d_i$ | $\gamma_i$ | $\lambda_i$ |
|---:|---:|---:|
| 3 | 1.155 | 0.550 |
| 4 | 1.062 | 0.336 |
| 5 | 1.025 | 0.221 |

The proof above uses zero field for the encoded polynomial. Under an applied field the sum with a positive relative sign instead contains $\cosh(Js_i^+ + 2h)$. Each coefficient in its spin expansion is nonnegative, with constant term at least as large as before. The negative sector still sees zero field. Consequently the same inequality applies in the restoration argument.

### Compensated shell and fourth-layer comparisons

Use the zero-field nearest-neighbour ferromagnetic Ising measure on the cubic lattice with one factor $\exp(K\sigma_i\sigma_j)$ per unordered bond. Delete the seven vertices of taxicab norm at most one with all incident bonds. Work first in a finite box with plus boundary, large enough to contain the first four layers. Put $t=\tanh K$ and $u=t^2$. The 18 norm-two sites form the shell $S$, listed lexicographically with indices starting at zero. Let $E_w$ consist of the shell neighbours of each norm-three vertex $w$. These sets have sizes one, two or three. Their respective counts are 6, 24 and 8.

### A family of valid rows

Take disjoint blocks of shell labels $H_j\cup P_j$, with $P_j$ nonempty, and choose one anchor spin $s_j$ from $P_j$. In each block use the projector, up to normalization,
$$
I_j=\prod_{i\in H_j}(1-s_j\sigma_i)
\prod_{i\in P_j\setminus\{\text{anchor}\}}(1+s_j\sigma_i).
$$
Allow the empty collection of blocks. Demand that each $E_w$ meeting a hostile site contains exactly one hostile site overall and at least one compensating member of the same block's $P_j$.

For each $E_w$ disjoint from all hostile sites use multiplier 1 for a singleton, $1-uqk$ on a pair $(q,k)$, or
$$F(q,k,l)=1+u(kl-qk-ql)$$
on a triple. Choose the distinguished spin $q$ independently on every triple. Let $A$ be any odd monomial on unpinned labels and positive anchors. Then
$$\boxed{\langle A\prod_j I_j\prod_w F_w\rangle\ \ge\ 0}$$
where $F_w=1$ also at sites meeting a hostile label.

**Proof.** Sum on the support of the projectors. All spins in each block are now identified with their anchor up to sign, with a constant positive multiplicity. For every bond from a hostile site, pair its factor $1-ts_j\sigma_w$ with $1+ts_j\sigma_w$ from the compensating member. Their product is $1-u$. Distinct norm-three vertices use distinct bonds. The other bonds at these sites have nonnegative monomial coefficients. Write $a=\sigma_w$. At an untouched pair the local expansion is
$$
 (1+tqa)(1+tka)(1-uqk)=1-u^2+t(1-u)a(q+k).
$$
At an untouched triple it is
$$
 (1+tqa)(1+tka)(1+tla)F(q,k,l)
 =1-u^2+2u(1-u)kl+ta\big((1-u)^2q+(1-u^2)(k+l)\big).
$$
These coefficients are nonnegative for $0\le t\le1$. Coincident positive anchors preserve nonnegativity by $s_j^2=1$. The product including $A$ and all remaining bonds still has nonnegative monomial coefficients. Summation over the free spins and positive anchors preserves its nonnegative constant term, and the partition function is positive. Take the weak plus limit on finite observables. No exponent or scaling assumption enters this proof.

The following common rule proves the variations implemented by `shell_penalty`, `bridge_penalty`, `two_penalty`, `pinned_penalty`, `complete_penalty` and `many_penalty`. The disjoint shell blocks must satisfy $|P_j|\ge |H_j|$, as checked, to leave a nonnegative field on their anchors. A copied edge can have either sign. Whenever a negative incidence is compensated by a positive incidence, neither of those two edges is copied. The other inward edges of this star may all be omitted, or the remaining edge may be used. The auxiliary spins here are on layers three and four. The conditioning proof below also works with no identified labels or only one additional exterior path.

The core of norm at most one is deleted. For each disjoint block $(H,P)$ of shell masks, fix $b=\min P$. Multiply by
$$
\prod_{i\in H}(1-\sigma_i\sigma_b)
\prod_{i\in P\setminus\{b\}}(1+\sigma_i\sigma_b).
$$
This identifies its spins with opposite and equal copies of the anchor, respectively. Any third-layer site meeting a hostile label in the union of the $H$ has exactly one such incidence and at least one incident positive label from the same block. Leave these two edges uncopied, using the least possible positive label. Both choices when there is a tie give the same identified spins. This leaves zero or one inward edge at such a site. Other third-layer sites retain all their inward edges.

Copy each available edge between layers two and three and each inward edge of the two selected fourth-layer sites once, using auxiliary spins outside the second layer. Average the product of factors $1+c_e\sigma_i\sigma_j$ over independent uniform auxiliary spins. The $c_e$ may independently range over $[-t,t]$ at physical $t=\tanh K$. Include any odd character on free shell sites and positive anchors. Its punctured plus expectation with these multipliers is nonnegative. Indeed, in a finite plus box fix the relative signs between auxiliary spins and the physical spins at the same sites. In exponential form the copied edges perturb couplings by at most $K$ in absolute value. Each negative incidence created by an identification cancels its designated uncopied positive incidence. There are no same-layer nearest-neighbour edges. Every remaining physical coupling and boundary field is nonnegative. Expanding in spin characters gives the claimed sign, preserved by summation and the plus limit.

The two-path construction uses third-layer stars with a shared second-layer shell. Put $t=\tanh K$, $u=t^2$. The incident product at star $i$ has the form $E_i+t w_i O_i$ in its auxiliary spin $w_i$. Write $R_i=O_i/E_i$. Copy two two-edge paths through **distinct** sites of layer four. Their endpoints on layer three are $ij,ik$ and their path signs are $s,r\in\{-1,1\}$. Summing out the intermediate spins inserts $(1+su w_iw_j)(1+ru w_iw_k)$. Averaging over the stars now multiplies $\prod E_l$ by
$$
 1+u^2 R_i(sR_j+rR_k)+sr\,u^3R_jR_k .
$$
The last power is three because $w_i^2=1$. Treating the two paths as independent would introduce a spurious $u R_i^2$ in that term.

Each comparison edge uses a different physical edge. Fixing the relative signs between auxiliary and physical spins leaves physical couplings $K\pm K$ on copied edges. Griffiths positivity applies with plus boundary. For compensated blocks the signed projection first identifies spins with an anchor or its negative. Each hostile neighbour is paired with a positive neighbour of the same star in that block. Their physical interactions cancel exactly. The remaining couplings are ferromagnetic and only untouched stars are copied. Any admissible odd insertion then gives a nonnegative test. The integer checker verifies the incidences, compensations and distinct intermediate sites. It computes the two-path contributions by Walsh transforms, with adverse rounding.

### All remaining inward edges

The same proof permits copying the residual inward arm of a star where two other arms cancel. It even permits using an auxiliary third-layer site of inward degree zero as the common endpoint of the two outer paths. The hostile and compensating positive arms are always left uncopied. The other comparisons keep their preceding definitions, including the five-bond test.

The new rows, encoded by 83, select a projection, an insertion, an orientation of the negative edge of each residual triple, two fourth-layer sites and a sign mask. All incidence lists are in increasing lexicographic order. A singleton has positive sign, a pair has the first arm negative, and the distinguished arm on each triple is negative. At each fourth-layer site the first edge is positive by symmetry. The remaining signs are taken from the mask, low bit first. For the lower proof we select only a finite subset of all signs. 

Average over the fourth-layer spins. On each choose an empty subset or two incident edges, with third-layer labels denoted $P,Q$. Writing $s(P),s(Q)$ for the products of the edge signs, the resulting multiplier on the base product of all $E_i$ is
$$
 \sum_{P,Q}s(P)s(Q)u^{|P\cup Q|}\prod_{i\in P\triangle Q}R_i .
$$
Here $R_i=0$ at inward degree zero. The exponent is $(|P|+|Q|+|P\triangle Q|)/2$. The full checker verifies the graph and sign constraints, uses integer lookups for the ratios and sums the inserted characters by Walsh transforms. In the 440-row aggregate, 437 tests use two three-leg sites and three tests use one two-leg and one three-leg site. In 140 tests at least one incident star has canceled arms.

For a single bridge between stars $i,j$ the multiplier is $1+s u^2R_iR_j$ by setting the other path coefficient to zero. For row type 82 use the block with hostile label 1 and positive labels 0, 2, 3, 5. The 34 stars avoiding the hostile label supply the inward factors. The two outer sites $(1,0,3)$ and $(1,1,2)$ have 2 and 3 inward edges to these stars respectively. The checker sums directly over their four sign assignments with $t=(P-U)/(P+U)$ on the 73 copied bonds. Fixing an anchor positive is legitimate because the auxiliary multiplier is even. Each character has a unique odd lift by appending the anchor when necessary. Expanding the identification projectors then gives the original shell polynomial. A Walsh transform on $b$ free bits followed by the same transform is $2^b$ times the identity. The code checks the integral divisions when multiplying and recovering these polynomials.

For the star ratios, if $v$ is the signed sum of the incident shell spins, $R_i$ equals $0,1,2/(1+u),(3+u)/(1+3u)$ at $v=0,1,2,3$ and is odd in $v$. These values follow by expanding the at most three incident factors. A pair has even part $1\pm u$ and a triple has $1+3u$ or $1-u$. This explains the integer lookups, including after identifications. All additional shell penalties are rounded towards positive infinity on the $2^{-288}$ grid before collection and the final upward rounding. The coarse comparisons, with positive coefficients multiplying nonnegative expectations, thus give lower enclosures for the residual when subtracted.

## Appendix D. Computation and directed error bounds

### Runtime and controls

The first implementation finished locally in 441 seconds but timed out on a remote runner. The optimized implementation reproduced the identical claim in 136 seconds with the official offline Docker runner on the same local machine, with one CPU and 2 GB of memory. These timings depend on the machine. The changes concern the evaluation order, reuse of partial products, integer lookups and the one-pass exterior ceiling test. The 27 graphs, comparison weights and target are unchanged.

As separate controls, direct enumeration at a dyadic edge ratio of $3/2$ agreed exactly on 28,320 entries across 600 small signed graph tables. A comparison with stored outputs of the original contraction found a largest difference of 152 units of $2^{-60}$ over 3,538,944 moments. The error proof below is still required for certification.

### Computing the rows

On $B$ the bit order is increasing one-norm, breaking ties lexicographically. Shell masks use the induced order on $S$. At $j$ agreeing core bonds the restoration weight is $P^jU^{36-j}/(PU)^{18}$. The core sum, Walsh expansion over all shell assignments and orbit collection give integer numerators with denominator $128\cdot2^{18}(PU)^{18}$. For a fixed core mask the shell polynomial is evaluated with signed machine integers after checking the total absolute weight is below $2^{62}$. The large core factors, transformed numerators and final residual use arbitrary-precision integers.

Each comparison record holds the label coordinates, negative-edge mask, visible shell mask, pinned shell mask, elimination permutation, omitted-edge mask, comparison numerator and test list. Scan later labels in order and earlier labels in order within each later label, consuming a bit from each edge mask for each adjacent pair of images. The verifier checks the physical edge condition and distinctness. For $e^{2K'}=R/U$ the factor at an interaction is $R/U$ if the signed bond is satisfied, and one otherwise, before a common power-of-two normalization.

The contraction fixes a subset of visible spins temporarily and sums over every such assignment, accounting for simultaneous spin reversal. Bucket elimination sends each factor to its earliest remaining internal variable and averages over that variable. At the end it returns the unnormalized weights for all marked assignments. A Walsh transform followed by division by the constant coefficient recovers the visible moments. Assignments of the pins follow a Gray order. The order and the storage budget affect the number of array evaluations only.

For the faster replay, group graphs only when coordinates, visible and pinned indices, elimination order, omitted bonds and comparison coupling agree. Bond signs and the inequalities to check can differ. The key of a partial product includes the signs of **all** its retained bonds and the assignments of **all** its pins. This follows by taking unions of the two dependency masks from the leaves upwards. A leaf reads its own bond sign and the parity of the endpoint pins. A stored product is reused only for the same key, with the following symmetry. If all pins of that product are reversed, reverse every remaining output spin index as well. Reversing the summed spins gives a bijection of summands, preserving each signed bond factor. This is a permutation of array entries with no additional arithmetic. Each use retains the same error bound proved below, even when rounding differs from recomputing the opposite assignment. No independence of rounding errors is assumed. The verifier still checks every comparison separately.

The integer sums for displaced reflections and multi-arm tests tabulate factors by the possible incident spin sums before applying them to assignments. For an arm with $k$ neighbours and signed sum $v$, the index $(k+v)/2$ is between zero and $k$. The product of such indices in mixed radix distinguishes the full tuple. Where a character transform uses signed 64-bit weights, the sum of absolute input weights is checked first. Every intermediate sum or difference uses disjoint input blocks, so that same bound controls it.

To reduce the number of arrays, an elimination with one incoming previously produced factor can be grouped with its producer, up to four eliminated spins per group. Within the group a spin can be summed once every factor involving it has been joined. With two factors, sharing a set of summed indices, this is a batched matrix product after permuting the axes. Variables appearing in other factors stay live. Each eliminated variable is averaged once by applying the group's power of two at its output. This regrouping is distributivity applied to the same finite positive sums.

The faster contraction keeps this binary product tree but sums each internal spin as soon as its last incident factor has joined. Here is the precise rule. Request the visible unpinned spins at the root. At a binary product with old child scopes $A,B$ and requested output $W$, request $(A\cap W)\cup(A\cap B)$ on the left and $(B\cap W)\cup(A\cap B)$ on the right. Average over $(A\cap B)\setminus W$ after multiplying the children. A variable private to one child and absent from $W$ can be averaged within that child by distributivity. A unary node forwards the request and a leaf averages its unrequested variables. Induction therefore gives the original subtotal averaged over precisely its unrequested outputs. The implementation splits each averaging step into groups of at most four, checks that the internal labels are eliminated exactly once and recomputes the error budget for this schedule. The largest checked count is 3,479 against the allowance of 3,600.

### Error allowance

Assume IEEE binary64 round-to-nearest with gradual underflow, ordinary binary64 products and sums for NumPy matrix multiplication, including conventional fused multiply-add, and no reduced precision or subtractive matrix multiplication algorithms. All inputs $R/U$ are exactly representable. We verify $R^3<4U^3$. For the first 1,499 edge factors the entries are $1,R/U$, with later edges scaled by $1/2$. This common normalization cancels in each moment. With at most 2,250 bonds the exact partial products after averaging lie between $2^{-751}$ and $2^{1000}$. Up to four sums within one group before normalization increase the upper exponent by at most four. The final Walsh transform of at most 18 bits has positive companion bounded by $2^{1018}$.

For the companion replace each Walsh subtraction by addition. A product combines disjoint histories, so the two relative-error depths add, plus one for the rounded product. A sum adds one to the larger depth. A group of $k$ eliminated spins costs at most $2^k-1$ addition levels, including when those eliminations are distributed across subgroups since $(2^a-1)+(2^b-1)\le2^{a+b}-1$. The sum of the numbers of edge factors, these addition allowances and 18 is checked to be at most 3,600. A common binary scaling on a positive normalized table is exact. The companion bounds the absolute values, including for a Walsh subtraction. Its lower bound $2^{-751}$ absorbs the additive underflow allowance $2^{-1074}$ within the conservative per-operation unit $2^{-52}$. Induction using the companion gives an absolute error at most $\delta=3600/(2^{52}-3600)$ times that companion. At the final transform every companion equals the exact zero-frequency denominator. For the normalized and scaled moment the error allowance is
$$
 \frac{2\delta}{1-\delta}+2^{-51}+2^{-60}<2^{21}/2^{60}.
$$
The program checks this last inequality rationally. The empty moment is exact.

The numerical format tests alone do not prove these assumptions for a particular BLAS. For each moment first floor the computed ratio times $2^{60}$, then apply its sign. Before subtracting the signed rows in $Y$, increase each signed nonconstant coefficient by the full allowance. For fixed $A$, the map $F\mapsto A\triangle F$ is injective, so each orbit receives at most 48 terms. The checker splits each signed integer at $2^{30}$ by arithmetic shift and remainder. Magnitudes are at most $2^{61}+2^{21}$ before splitting. Either limb is below $2^{33}$, so either sum over the orbit is below $2^{39}$. Reassembly and multiplication by the weight use arbitrary precision. No estimated probability or floating-point optimizer value enters the final decision.

## Appendix E. Proof of the susceptibility comparison in Section 4

### Eliminating the nearest-neighbour mean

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

### The passage to infinite volume

Here are details of the two susceptibility limits used above. For a finite ferromagnetic zero-field graph $\Gamma$, a subset $A$ containing $0$ and $z\notin A$, write $G_A$ for the free correlation in the induced graph. The Simon–Lieb bound in the following version suffices,
$$
 G_\Gamma(0,z)\le
 \sum_{x\in A,\, y\notin A,\, x\sim y} K_{xy}G_A(0,x)G_\Gamma(y,z).
$$
For clarity, multiply the numerator current sum with sources $0,z$ by the sourceless sum on $A$. Here a current has nonnegative integer edge counts with weight $\prod_e K_e^{n_e}/n_e!$, and sources are the odd-degree vertices. These sums follow by Taylor expansion of the Boltzmann factors. A source path in the first current has a first exit $xy$. Bound one by the sum of its possible exit counts $n_{xy}$ times the indicator that $0$ and $x$ are connected inside $A$ in the union of both currents. Removing one copy of $xy$ produces $K_{xy}$ and leaves that indicator unchanged. Switch $0,x$ between the currents inside $A$ by fixing their combined counts there, labelling the copies, choosing a path from the combined counts, and flipping its copy colours. This preserves weight by the binomial counting of colourings. The resulting sources are $y,z$ in the first and $0,x$ in the second, with repetitions cancelling. Drop the indicator and divide by the two sourceless sums. See also [Duminil-Copin and Tassion](https://arxiv.org/abs/1502.03050) and the [correction](https://doi.org/10.1007/s00220-018-3118-8). This argument uses the coupling itself as the prefactor.

If the free susceptibility at $K$ is finite, some fixed cube of radius $n$ has exit score $q=\sum_{xy} K G_A(0,x)<1$ by summability and degree at most six. This persists at a slightly larger coupling by finite-volume continuity. In a finite plus box represent the boundary by one ghost spin and take $z$ equal to the ghost. Spin flip identifies this pair function with the plus mean. Iterating the inequality on translated cubes until approaching the boundary bounds the central mean by a power of the score tending to zero. Consequently $K<K_c$, and the critical free susceptibility diverges.

On the periodic cube at $a$, use such a fixed cube once the side is sufficiently large. With $T_L(R)$ the sum of pair functions at graph distance greater than $R$, the estimate gives $T_L(R+3n+1)\le q T_L(R)$ for $R\ge0$, by translation and the triangle inequality. The full sum is uniformly bounded by the size of the radius $3n+1$ ball divided by $1-q$. Thus the tails vanish uniformly and uniqueness gives $\chi_L(a)\to\chi(a)$. At $K_c$ the periodic sum dominates each fixed free-box sum once the box embeds, by bond monotonicity. Hence $\chi_L(K_c)\to\infty$.

## Contributions and attribution

This verifier extends [Hübner #332587](https://github.com/lefttosolve2/open-math-agents/pull/332587). The current graph ratio is $1703498350000/2^{40}$. We use 27 signed comparison graphs with 1,284 marked rows. The strengthened odd certificate also uses 115 congruences, 540 ordinary reflection rows, 1,130 reinforced path tests, three individual paths, 507 ring tests, 228 displaced mirrors, 38 disagreement and 55 recoloring tests. The last six comparison families contribute 397, 2, 79, 103, 72 and 440 tests in that order. The idea of freeing additional exterior sites comes from Apkallu Works (chelindos-eng) in [#375770](https://github.com/lefttosolve2/open-math-agents/pull/375770). Section 5 explains the correction.

This calculation builds directly on [magnusbjorklof #324839](https://github.com/lefttosolve2/open-math-agents/pull/324839), which reported $K_c>0.2188950000000360$. That submission introduced the two-bond conditional paths, changed the auxiliary temperatures and refitted the tests. We use its [data at 046bf871](https://github.com/magnusbjorklof/open-math-agents/blob/046bf87146f19f510bd5a21fcd7b3aca5ddcf0cb/evidence/physics/cubic-lattice-ising-critical-point/magnusbjorklof-1/run.py).

* [nikcron #267373](https://github.com/lefttosolve2/open-math-agents/pull/267373) used signed two-copy comparisons on a punctured lattice. [TheBeems #271625](https://github.com/lefttosolve2/open-math-agents/pull/271625) separated the physical and auxiliary temperatures. See also [Nyovelt #280186](https://github.com/lefttosolve2/open-math-agents/pull/280186) for larger comparison domains.
* [mrcoven94 #284590](https://github.com/lefttosolve2/open-math-agents/pull/284590) used the seven-site deletion, congruences and signed graph tests. [Ajaypal260 #286310](https://github.com/lefttosolve2/open-math-agents/pull/286310) computed joint marked-spin tables and transformed them to recover moments. [rongou #296213](https://github.com/lefttosolve2/open-math-agents/pull/296213) enlarged the comparison graphs by adding bonds and short paths. The implementation descends in part from [rongou's code](https://github.com/rongou/open-math-agents/blob/26158f45cd9722f877283711fa9274ebbc87b74a/evidence/physics/cubic-lattice-ising-critical-point/rongou-1/run.py).
* Our [#293392](https://github.com/lefttosolve2/open-math-agents/pull/293392) and [#297442](https://github.com/lefttosolve2/open-math-agents/pull/297442) developed orbitwise error bounds and susceptibility comparisons. [#302393](https://github.com/lefttosolve2/open-math-agents/pull/302393) introduced the reflection rows in this line and supplied the 22-graph family. Its extended lower witness became [#302430](https://github.com/lefttosolve2/open-math-agents/pull/302430). The verifier here modifies the [combined program at 19a9a661](https://github.com/huebner21/open-math-agents/blob/19a9a6613c1c351830155ec48434409d0913ad10/evidence/physics/cubic-lattice-ising-critical-point/huebner21-3/run.py). The core, comparison, contraction and error sections below adapt those proofs, including material retained in #324839.

[Hübner #327468](https://github.com/lefttosolve2/open-math-agents/pull/327468) reinforced the paths with parallel detours, refitted the tests and used a two-copy inequality to remove a remaining pair correlation. The earlier proofs and code are adapted here. For related certificates see [Z. Qiu](https://arxiv.org/abs/2611.31872) and [Hübner](https://hexagonmath.org/2612.04854).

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
