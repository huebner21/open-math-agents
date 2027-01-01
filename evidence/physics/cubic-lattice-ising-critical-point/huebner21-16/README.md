# A fourth-shell and joint neighbour comparison for the simple cubic Ising model

**Computer-assisted lower bound for review, 1 January 2027.** At zero field, with spins $\sigma_i=\pm1$ on $\mathbb Z^3$ and weight proportional in each box to $\exp(K\sum_{\{i,j\}}\sigma_i\sigma_j)$ over unordered nearest-neighbour bonds counted once, let $K_c$ be the onset of positive spontaneous magnetization in the plus state. Under the binary64 arithmetic conditions in Sections 8 and 9 and Appendix D, the result is

$$
\boxed{0.2189104790406609 < K_c \le 0.2528}.
$$

The upper endpoint is the [permitted one-sided allowance](https://lefttosolve.com/physics/p/cubic-lattice-ising-critical-point) from Fröhlich, Simon and Spencer (1976). Only the lower endpoint is claimed here. No critical exponent or numerical estimate of the transition enters the argument.

**What changes.** The short interval starts at the same coupling as [Hübner #432285](https://github.com/lefttosolve2/open-math-agents/pull/432285). We reduce its susceptibility ceiling by optimizing the signed comparison again and including every free bond through shell four. We keep the entire 25-site prism cross section using spin reversal. We sum the four spins of a competing detour jointly to bound its conditional probability of being usable. In the derivative estimate we control all five remaining neighbours together after deleting one site. We also separate the two locations where a current component loses a neighbour. The method retains the nonlinear odds and detour surplus of [Francisco Perez #432616](https://github.com/lefttosolve2/open-math-agents/pull/432616), which proposed $0.2189104742629641$. The upper endpoint is unchanged.

## Reproduction and scope

Run python3 -IB run.py with Python 3.12 and NumPy 2.2.6 under the binary64 arithmetic conditions in Appendix D, with a single CPU, 2 GiB and no network. The optimization is only a way of proposing multipliers. Each required inequality is checked anew. No critical exponent or Monte Carlo estimate is used. A local replay in the repository’s pinned Linux image produced the displayed endpoint in 111.79 seconds on one CPU within the 2 GiB limit. K. Hübner directed this work. OpenAI Codex developed the changes and wrote the proof and code. Numerical constants below give the values from the pinned Linux replay. The program recomputes all certificates and uses its own enclosures if a floating-point intermediate rounds differently. Internal review is not external peer review.

## 1. The short interval

Put
$$
 P=1703503220000,\quad U=2^{40},\quad a=\tfrac12\log(P/U),\quad
 t=(P-U)/(P+U),\quad b_*=1082/10^{10},\quad T=t+(1-t^2)b_*.
$$
Let $\chi(a)$ denote the zero-field susceptibility, including the self term, and $g_\infty(a)$ the nearest-neighbour correlation in infinite volume. The odd certificate in Sections 6–7 gives uniqueness and finite susceptibility at $a$. The even certificate in Section 8 and prism of Section 9 give
$$
\begin{aligned}
 \chi(a)&\le H_0+B_0g_\infty(a),&
 H_0&=213540907747/50000,& B_0&=-4039075,\\
 g_\infty(a)&\ge g_*=\frac{29937015509}{100000000000},&
 \chi(a)&\le U_*:=H_0+B_0g_*=\frac{12246558583079433}{4000000000}.
\end{aligned}
$$
This use of the correlation floor is at $a$ only. Substituting a larger correlation at $K>a$ into the negative-slope line could invalidate the upper bound. The floor $g_*$ itself holds on every sufficiently large torus at $K\ge a$ by the same prism comparison and Griffiths monotonicity.

Work on a large even cubic torus at zero field. Write $G(i,j)$ for its pair correlations, $Y=\sum_i\sigma_i$, $M=\sum_zG(u,z)$, $g_z=G(u,z)$ and $g=g_v$ for a fixed neighbour $v$ of $u$. Put
$$
p_z=\frac{\operatorname{Cov}(\sigma_u\sigma_z,Y^2)}{2M^2},
\qquad p=p_v.
$$
Since $M=\langle Y^2\rangle/|V|$ and there are three bonds per site, $-(1/M)'_K=6p$. We will prove, for $t\le s=\tanh K\le T$,
$$
 U_*p\le C_* =154172893879/100000 . \tag{1}
$$

The finite-exit argument in Appendix E gives $a<K_c$. If $K_c-a\ge b_*$, the desired bound follows from $1/(6C_*)<b_*$. Otherwise the full interval $[a,K_c]$ satisfies the constraint on $s$ since $\tanh(a+x)\le t+(1-t^2)x$ for $x\ge0$ by concavity. Integrating on each torus gives
$$
 U_*\left(\frac1{M(a)}-\frac1{M(K_c)}\right)\le 6 C_*(K_c-a).
$$
Appendix E gives $M(a)\to\chi(a)$ and $M(K_c)\to\infty$. Since $U_*/\chi(a)\ge1$, the result follows from $a=\operatorname{arctanh}t$ and
$$
 K_c\ge a+\frac1{6C_*}>
 \sum_{m=1,3,\ldots,31}\frac{t^m}{m}+\frac1{6C_*}>0.2189104790406609.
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
The **difference** in this expression is essential. The subtraction removes the common connected term and one of the three pairings. Subtraction now gives (2). In particular $p\ge(1+g)a_2$ by keeping just $v\in S$, and $a_2\ge p^2/(1-g)$ by Cauchy. These yield $p\le(1-g)/(1+g)$.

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

For the cell calculation in Sections 3–5 suppose $g\in[l,r]\subset[g_*,1/2]$. For $x$ adjacent to $u$ other than $v$, and $y$ adjacent to $v$ other than $u$, let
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

### Conditioning each detour at both ends

We use the orientation split and the conditional odds-ratio argument of [Francisco Perez #431117](https://github.com/lefttosolve2/open-math-agents/pull/431117). We keep the denominator in that odds estimate. We also apply the estimate to each of the two outer edges of a three-step detour before using it on the middle edge.

Call a site open here if it disagrees with its mirror. At finite $K$, each assignment of statuses has positive weight. Fixing arbitrary statuses on other sites preserves log-supermodularity both for the original weights and for the weights divided by the adjacent-pair factor used above. Thus we can marginalize the divided weights and then restore that factor, which depends only on the two sites kept. For two neighbouring retained sites with open probabilities $a_1,a_2$ and joint probability $q$, the divided-weight proof above therefore gives, even after such conditioning,
$$
 q-a_1a_2\ge\tau^2 q(1-a_1-a_2+q).
$$

Use the iteration in [Perez #432616](https://github.com/lefttosolve2/open-math-agents/pull/432616), starting at the product. For floors $a\le a_1,b\le a_2$ with $a+b\le1$, start at $x=ab$ and fourteen times replace it by
$$
 \frac{ab}{1-\tau^2(1-a-b+x)}
$$
rounded down to a multiple of $10^{-17}$. Call the result $R(a,b)$. The map is increasing and preserves $[0,\min(a,b)]$. If $q<\min(a,b)$, the right side of $q\ge a_1a_2+\tau^2q(1-a_1-a_2+q)$ is increasing in both margins down to those floors. Hence $q$ is at least its own image, and $q\ge ab$ by association. If $q\ge\min(a,b)$ the bound is immediate.

For an interior site of open margin at least $a$ and adjacent endpoint of margin $y\le1/2$, the conditional chance $z$ of an open interior given an open endpoint satisfies
$z\ge a+\tau^2 z(1/2-a+z/2)$ by dividing the same odds inequality by $y$ and using $z\le1$. Thus $z/2\ge R(a,1/2)$ by the preceding iteration, starting at $a/2$. Conditioning the other endpoint open only improves the bound by FKG. Put $L_0(a)=2R(a,1/2)$. Given both endpoints open, apply $R$ to the two interior floors to bound the probability of a usable detour.

Measure depth in the retained half from the reflecting seam through the bond from $v$ to $y$. Take the even torus sufficiently large that the other seam is beyond the detours. At depth zero the reflected spin is at distance one and at depth one it is at distance three. The corresponding unconditional margins are at least $(1-r)/2$ and $(1-H)/2$. Write $A=L_0((1-r)/2)$ and $B=L_0((1-H)/2)$ in this paragraph. A bond parallel to the seam has two retained three-step detours with both interiors at depth zero and one with both at depth one. A normal bond has four, with one interior site at each depth. Within each family the interiors are disjoint. Retaining just the bond and the $n$ usable detours gives a doubled correlation at least
$$
 f_n=\tanh\big(\operatorname{arctanh}\tau+n\operatorname{arctanh}(\tau^3)\big),
$$
by summing the interior spins on the retained paths. Each path is in parallel with the direct bond. Griffiths justifies discarding all the other edges.

For each family of $m=3,4$ detours write $N$ for the number usable given both endpoints open. Put
$$
 b_m=(f_m-\tau)/m,\qquad
 k_m=\min_{1\le i<m}\frac{f_i-\tau-i b_m}{i(m-i)}>0.
$$
Perez's interpolation gives $f_N\ge\tau+b_m N+k_m N(m-N)$. We estimate the chance that another detour is unusable by summing both its interior pairs together.

Condition on all original spins except the two interior sites of a detour and their two reflected sites. For a retained site at depth $i\in\{0,1\}$ let $d=1-i$ indicate a seam bond. Write $s_1,s_2$ for the remaining neighbour sums, excluding the seam and the mutual edge of the two interiors on each side. Each sum has absolute value at most $5-d$. Divide the pair weight by $2e^{Kd}$. Before including the mutual edges, the disagreeing weight summed over both signs is
$$
 X=e^{-2Kd}\cosh(K(s_1-s_2))\le x_i=
 e^{-2ad}\cosh(2(5-d)\operatorname{arctanh}T),
$$
where $a$ denotes the starting coupling. The agreeing weight is at least one. Denote the other site's disagreeing weight by $Y$ and its depth by $j$.

When both pairs disagree, restoring the mutual edges gives weight at most $r_T XY$ with $r_T=(1+T)/(1-T)$. For opposite statuses the two mutual interactions cancel, so the two mixed weights are at least $X$ and $Y$. When both pairs agree, summing over the four sign assignments gives at least $\cosh(2K)$, by pairing each with its simultaneous reversal and using $\cosh\ge1$ on the external fields. Thus the conditional probability of usability is at most
$$
 \frac{r_T XY}{r_T XY+X+Y+\cosh(2a)}
 \le u_{ij}=\frac{r_T x_i x_j}{r_T x_i x_j+x_i+x_j+\cosh(2a)} .
$$
The second step is monotonicity in each argument. The estimate persists given just both endpoints and the usability of any one different detour, because the interiors are disjoint.

Count ordered pairs of a usable and an unusable detour in $N(m-N)$. In the parallel case a usable depth-zero detour has two others of types $00,11$, while a usable depth-one detour has two others of type $00$. In the normal case every remaining detour has type $01$. Hence, with $w_m(e)=b_m+k_me(m-1)$, $a_0=(1-r)/2$ and $b_0=(1-H)/2$, the two conditional correlation floors and the resulting losses are
$$
\begin{aligned}
 f_\parallel&=\tau+2w_3(1-(u_{00}+u_{11})/2)R(A,A)+w_3(1-u_{00})R(B,B),\\
 f_\perp&=\tau+4w_4(1-u_{01})R(A,B),\\
 D_\parallel&=2 f_\parallel\max\{(1-2r+2r^2-H^2)/4,R(a_0,a_0)\},\\
 D_{\rm ax}&=2 f_\perp R(a_0,b_0).
\end{aligned}
$$
The endpoint margins give the two $R$ terms. For the parallel case the plaquette expectation is at least $2g^2-H^2$ by the disjoint pairing identity of Section 2, using the two edge pairings minus the diagonal pairing. This gives the additional floor on the probability of two open endpoints since $1-2g+2g^2$ decreases up to $1/2$.

With $D=\min(D_\parallel,D_{\rm ax})$, the fold proves $g-g_y\ge D$. Update $H\leftarrow\min(H,r-D)$ ten times, rounding up to the $10^{-16}$ grid each time. Use the last $D$ to raise $L$ to at least $1+D/(1-l)$ before rounding down on that grid. The last axial loss alone gives the additional axial bound $r-D_{\rm ax}$, rounded up.

There is a further improvement for $h$. For $k=G(v,x)$, deleting the two spokes $uv,ux$ multiplies the density by a constant times $(1-s\sigma_u\sigma_v)(1-s\sigma_u\sigma_x)$. The resulting pair correlation between $v,x$ is
$$
  \frac{k-2sg+s^2}{1-2sg+s^2 k}.
$$
The derivative in $k$ has positive numerator $(1-s^2)(1+s^2-2sg)$. First set $k=H$, then bound numerator and denominator separately. Deleting the remaining spokes can only decrease the correlation, so take
$$
 h\leftarrow\min\left(h,\frac{H-2tl+T^2}{1-2Tr+t^2H}\right).
$$
All denominators are positive by the cell restrictions.

### Controlling the punctured neighbours together

For the axial distance-two pair apply both deletion bounds with the smaller of $H$ and $r-D_{\rm ax}$, the latter rounded up on the same grid. Call the resulting bound $h_{\rm ax}$. The symbols $D,A,z,a_0,b_0,e$ now have local meanings within this calculation.

On the torus with $u$ deleted let $D,A$ denote the diagonal and axial pair correlations among its six former neighbours. Thus $D,A\le h$ and $A\le h_{\rm ax}$. Take a current with axial endpoints and an independent vacuum on this graph, with total mass $A$. Each of the four other former neighbours has visit mass $D^2$. Two have joint visit mass $z$ satisfying
$$
 z\le 2kD^2-k^2(2D^2-z),
$$
by the two-visit identity of §2, since their mutual correlation is $k$ and the squared loss is $k^2$ on their union. Thus $z\le2\rho(h)D^2$. The first two terms of inclusion-exclusion give
$$
 A\ge c_0D^2,\qquad c_0=\max(0,4-12\rho(h)).
$$

Restore the five spokes other than $uv$. The resulting correlation of $u,v$ is $(g-s)/(1-sg)\le a_0=(r-t)/(1-tr)$. Put $z=4D+A$, let $Q_4$ be the sum of the five four-spin expectations on these five neighbours and let $Q_6$ be the six-neighbour expectation, all before restoration. Expansion in the five factors $1+s\sigma_u\sigma_x$ gives
$$
 a_0\ge \frac{s z+2s^3 Q_4+s^5 Q_6}{1+2s^2 z+s^4 Q_4}.
$$
Indeed the ten denominator pairs have sum $8D+2A=2z$. Of the total four-spin sum on the six neighbours, precisely two thirds involves $v$ by symmetry. Thus with $b_0=t-2a_0 T^2,\ e=(2t^3-a_0T^4)/b_0$, both checked positive, Griffiths gives $z+eQ_4\le a_0/b_0$.

Every four of six neighbours admits two diagonal pairings. In four of the five terms the third pairing has product $DA$, and in the remaining term it has product $A^2$. Three useful bounds follow.
* Griffiths gives $Q_4\ge5D^2$.
* Also $Q_4\ge 4DA+A^2=Az$. If $A\ge D$, then $A\ge z/5$. Otherwise $D\ge z/5$. Either way $Q_4\ge z^2/5$.
* The disjoint-pairing lower bound from this section gives $Q_4\ge10D^2-Az$ by subtracting the third pairing from the two diagonal ones.

Take $Z$ an upper bound on the positive root of $Z+eZ^2/5=a_0/b_0$, so $z\le Z$. Then $Az=z(z-4D)\le Z(Z-4D)$. Using also $z\ge4D+c_0D^2$ gives
$$
 (c_0+5e)D^2+4D\le a_0/b_0,\qquad
 (c_0+10e)D^2+(4+4Ze)D\le a_0/b_0+eZ^2.
$$
Use the smaller of the two resulting upper bounds $h_d$, replacing $h$ by $\min(h,\max(h_d,h_{\rm ax}))$. Repeat the update four times with the improved $c_0$, then reduce $Z$ to $\min(Z,5h)$. All quadratic upper bounds are certified by direct substitution after four rational Newton updates rounded up to multiples of $10^{-16}$. No ordering of the two shapes is assumed.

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
 d_4&=1+(Z+h)(T^2+T^4h/2),&d_5&=1+2ZT^2+Z(Z+h)T^4/2,\\
\eta&=(l-T)(1-Tl)/(1-T^2),&
 z&=t^2(1-T^2)^4,& m&=4(1-Z/5)/d_5^2,\\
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

**Parity costs.** In an even parity graph, with at most $i=4,5$ available edges at a site, no incident edges have probability at least $1/d_i$. Expand according to the even subset used there, leaving a correlation in the graph with that site deleted. Each pair of resulting neighbours has correlation at most $h$. Each four-spin correlation is bounded by the sum of its three pairings. This follows by pairing one source with every possible connected partner in a current plus vacuum, switching and applying a union bound. The same proof iterates at six spins. We bound the sums jointly as follows. On the event in question, $E$ has at most four edges available at the chosen end since one neighbour is absent.

Temporarily use $z$ for the local correlation sum from Section 3. The row sum of punctured neighbour correlations, excluding the diagonal, is $z\le Z$. All pair sums on four and five neighbours are bounded by $Z+h$ and $2Z$, respectively. Indeed the full sum is $3z$, and removing two indices $i,j$ removes $2z-k_{ij}$, where $k_{ij}\le h$ is their correlation. The three pairing products on four neighbours have sum at most $h/2$ times the pair sum, by bounding one factor in both orders. Across all six neighbours the sum of pairings of four distinct sites is
$\frac12\sum_{i<j}k_{ij}(z+k_{ij})\le 3Z(Z+h)/2$.
Deleting one neighbour leaves exactly one third by symmetry. The parity costs here can therefore use
$$
 d_4=1+(Z+h)(T^2+T^4h/2),\qquad
 d_5=1+2ZT^2+Z(Z+h)T^4/2 .
$$

For $F$, the probability of degree one at $u$ is at least $1/d_4$. Its total degree-one weight apart from a common partition factor is $s\sum_x G_{B'-u}(x,v)$. Bound the degree-three and degree-five contributions by pairing $v$ first, then pairing remaining neighbours. Relative to the degree-one sum this costs at most $d_4-1$ in total, since at most four neighbours remain after the first pairing. The same statement holds at the other end.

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
In the marked visit estimate, summing over $x,i$ gives, writing $z$ for the correlation sum again,
$\sum_{i\ne v} k_{iv}(z-k_{iv})\le 4z^2/5$
by Cauchy, with indices among the six neighbours. Divide by the degree-one normalization $z>0$. Thus the number of candidate visits has mean at most $4Z/5$, allowing $m=4(1-Z/5)/d_5^2$. If the marked component misses a candidate, the remaining two currents are vacua, so the first odd graph is vacant at that site with probability at least $1/d_5$. Together with the independent second vacancy estimate this yields the two factors $1/d_5$. Reversing the ends for the second loss gives the same estimate, independent of how the edge at the first end was selected. In each term one factor $1/d_4$ comes from degree one in $F$, and a second from vacancy in $E$. Hence each disjoint event contributes at least $C$ times its minimum mass to (2), proving (6).

## 5. The cell bound

Set $b=\rho(l)$ using the function in (3). Write $j=2h/(1+h)$ and $J=2H/(1+H)$. For clarity choose $x'$ attaining the first minimum in (6) and $(x,y)$ attaining the second. They may use different neighbours. For the first event, (3) and symmetry exchanging $v,x'$ give
$$
 \mu(D_{x'})\ge (1-j)a_2+j E[I_{x'}X_v^2].
$$

Here $G_D(v,x')\le h$ since $u$ has been removed. To treat the second event, set $d_0=2l^2/(1+H)$. For full-lattice diagonal endpoints the two common neighbours have visit masses $g^2$ in a current plus vacuum weighted by the endpoint correlation. Their joint visit mass is at most $2\rho(H)g^2$ by the same two-visit estimate as in Section 3. Hence the diagonal correlation is at least $d_0$.

When applying (4) to $x,y$, its exposed graph omits both $u$ and $v$. Nonadjacent $x,y$ therefore have correlation at most $H$ by coordinate monotonicity on the full torus. If adjacent, $u,v,y,x$ form a plaquette. Delete only the two bonds $ux,vy$ in the full torus. Multiplying the density by $(1-s\sigma_u\sigma_x)(1-s\sigma_v\sigma_y)$ gives the upper bound
$$
 G_{-\{u,v\}}(x,y)\le
 \frac{g-2sG(u,y)+s^2g}{1-2sg+s^2\langle \sigma_u\sigma_v\sigma_x\sigma_y\rangle}
 \le R_0=\frac{r-2td_0+T^2r}{1-2Tr+t^2\max(0,2l^2-H^2)} .
$$
The plaquette bound is from §3 of #432285. Consequently (4) uses $a=\rho(\min(r,\max(H,R_0)))$ instead of $c=\rho(r)$.

* If $y$ is diagonal from $u$, the graph for estimating $b_y$ excludes $u$. Deleting just $uv$ from the full torus gives
  $$
  G_{V\setminus\{u\}}(v,y)
   \le \frac{g-sG(u,y)}{1-sg}\le \frac{r-td_0}{1-Tr}.
  $$
  Keep $a$ from the preceding paragraph and use $c=\rho(\min(r,(r-td_0)/(1-Tr)))$.
* If $y$ is axial from $u$, then $x,y$ are never adjacent. Use $a=\rho(H)$ and $c=\rho(r)$.

Within Section 5 the symbol $a$ denotes a visit coefficient. All uses of $b=\rho(l)$ in the full-lattice visit bounds remain unchanged. Evaluate the final upper bound on $p$ separately with each choice and keep the larger. This is valid because the minimizing pair was fixed before applying the bounds.

$$
\begin{aligned}
 \mu_A(D_{xy})&\ge(1-a+aI_x)b_y-a b_x,\\
 b_y&\ge(1-c+cI_v)X_y^2-cX_v^2,\qquad b_x\le X_x^2 .
\end{aligned}
$$
Writing $W=(1-a+aI_x)(1-c+cI_v)$ and using $E X_x^2=a_2$ yields
$$
 \mu(D_{xy})\ge E[W X_y^2]-(a+c-ac)a_2-ac E[I_x X_v^2].
$$

For $i=x,v$, (3) gives
$P(i\in A,y\notin A)\ge g-\rho(g)(g+g_y)=\rho(g)(1-g_y)\ge b(1-g_y)$.

We have $1/W=(1-aI_x)(1-cI_v)/[(1-a)(1-c)]$. The joint term can be bounded by $I_xI_v\le (I_x+I_v)/2$, or in expectation by $P(x,v\in A)\le Jr$ from (3). Since $1-g_y\ge1-H$, either bound gives an upper estimate of $E[1_{y\notin A}/W]$. Weighted Cauchy and (5) now give
$$
 E[W X_y^2]\ge\frac{F p_y^2}{1-g_y}\ge\frac{F Lp^2}{1-g},\qquad
 F=\frac{(1-a)(1-c)}{\min(1-(a+c-ac)b,\,1-(a+c)b+acJr/(1-H))}.
$$

Collecting the $X_v^2$ terms in (6) and replacing $1+g$ by $1+l$ gives the weight
$$
 V'=B+CjI_{x'}-CacI_x,\qquad B=1+l+C(1-j-(a+c-ac)).
$$
The code checks $B>Cac>0$. We have
$$
 \frac{B}{V'}\le1-\frac{Cj}{B+Cj}I_{x'}
 +\frac{Cac}{B-Cac}I_x.
$$
This follows by first adding the positive term to the denominator, then bounding the cost of the negative term by its cost at the smaller denominator $B$. By (3), $P(x'\in A,v\notin A)\ge g(1-J)$. For the term with the opposite sign, let $k=G(x,v)$. The squared loss in the two-visit identity is at most $k^2$ since $0\le G_{-A}(x,v)\le k$. Summing over the other source gives $P(x,v\in A)\ge k(2g-k)$. Griffiths on the two bonds at $u$ gives $k\ge g^2\ge l^2$ and the off-diagonal bound gives $k\le g$. Thus
$$
 P(x\in A,v\notin A)\le X:=r-l^2(2l-l^2).
$$
Using these estimates,
$$
 E[1_{v\notin A}B/V']\le (1-g)(1-\delta),\qquad
 \delta=\frac{Cj l(1-J)/(B+Cj)-Cac X/(B-Cac)}{1-l}.
$$
The numerator is positive by the cell checks, so division by $1-l\ge1-g$ is conservative.
The cell tests check $0<\delta<1$. A final weighted Cauchy inequality on $v\notin A$ gives $E[V' X_v^2]\ge B p^2/[(1-g)(1-\delta)]$. Substitution in (6) proves
$$
 p\le\frac{1-l}{B/(1-\delta)+CLF}.
$$
The case $p=0$ is immediate. The final loop bisects $[g_*,1/2]$ until $U_*$ times this bound is at most $C_*$ on each closed cell. For $g\ge1/2$, equation (2) gives $p\le(1-g)/(1+g)\le1/3$ and the program checks $U_*/3<C_*$. This proves (1).

The cap is rounded strictly up on a grid of mesh $10^{-5}$ from the point cell, then verified separately on all 35 closed cells. The point evaluation alone would not suffice.

## 6. Odd certificate and restoration

In Sections 6–8, $M$ denotes the integer weight of the anchor spin and $h$ the physical field. The other symbols local to the current proof in Sections 2–5 are no longer in force.

Use $P=1703503220000$, $U=2^{40}$, $a=\frac12\log(P/U)$, $t=(P-U)/(P+U)$ and $M=29827831735$. Write $C,S$ for the seven sites of one-norm at most one and the eighteen sites of one-norm two respectively. Put $B=C\cup S$. Remove the core $C$, keeping the rest of the interactions, and denote expectation in the punctured plus state at field $h$ by $E_h^*$. Let $H_C$ sum the 36 removed bond products and let $S_C=\sum_{i\in C}\sigma_i$. With a uniform average over the 128 core configurations, write
$$
 L_h(F)=2^{-7}\sum_{\sigma_C}F\exp(aH_C+h S_C),\qquad Z_h=L_h(1).
$$
These are functions of the shell. Restoring in finite boxes and passing to local limits gives
$E_h^* L_h(F)=(E_h^* Z_h)\langle F\rangle_h$
for any polynomial on $B$, where brackets refer to the full plus state.

The weights and graph data are embedded in the script. Descriptive names of development notes in the program comments refer to material consolidated here. Appendices A–D justify the tests and error allowances.

Write $m(h)=\langle\sigma_0\rangle_h$. The checker builds the odd polynomial $F$ as the weighted sum of the 115 congruences $w(\sigma_b-\sigma_a)$, minus $M\sigma_0$ and minus the full-lattice reflection tests of positive weight. A mask denotes the product of the selected spins. The congruent terms have equal expectations by translation and cubic symmetry. Reflection conditioning in a symmetric box gives paired fields $h(1+r_i)$ and fixed-plane fields $h$ in addition to the folded boundary fields, all nonnegative. Thus
$$
 \langle F\rangle_h\le -M m(h).
$$
The checker gives nonnegative lower enclosures for every odd shell coefficient summed over its cubic orbit in
$$
 L_0(F)-\sum_{j} w_j T_j-\sum_{l}v_l D_l(0).
$$
All displayed weights are positive. Here $T_j$ denotes each unchanged punctured test and $D_l(0)$ denotes each of the 228 tests from stripped displaced mirrors. The factors $v_l$ are the corresponding integer weights. No field-dependent quantity occurs in this algebraic coefficient check. Before either field correction is evaluated, the direct check uses 3,220 odd orbits and the third- and fourth-layer comparisons. The appendices give the definitions and proofs. A zero deficit and the Griffiths inequalities imply nonnegativity after integrating the displayed polynomial against any cubic-invariant punctured state with nonnegative fields.

Every unchanged $T_j$ has nonnegative expectation for uniform $h\ge0$. For signed graph comparisons and two-bond paths, the auxiliary spins stay at zero field. Conditioning on their signs relative to the physical spins changes only the physical couplings, which stay nonnegative because no physical edge is copied twice. For centered reflections the negative sector has zero field, and the positive sector and fixed plane have nonnegative fields. In the recoloring comparison, a summed positive spin produces $\cosh(2a s^+ +2h)$. Its expansion has nonnegative coefficients and the constant term is at least the one at zero field. This preserves the subtraction bound in Appendix C. Finally a signed identification of positive sites $P_b$ and hostile sites $H_b$ with a single anchor changes their field to $(|P_b|-|H_b|)h$. The checker verifies the needed cardinality inequality on each block. This observation supplements the cancellation of the hostile bonds in the earlier two-hub proof.

## 7. Field correction for stripped displaced reflections

A displaced mirror $\theta$ erases the core bonds whose two reflected endpoints still belong to $B$. The erased set is invariant under reflection. The retained core edges $E_\theta$ number 21, 30 and 24 in mirror types 2, 3 and 4. For the checked insertion $I_l$ and product of prescribed relative-sign factors $J_l$ of Appendix B, set
$$
 D_l(h)=2^{-7}\sum_{\sigma_C} I_l J_l\,e^{hS_C}
         \prod_{ij\in E_\theta}(1+t\sigma_i\sigma_j).
$$
We must include the core fields. The shell field stays in the punctured measure. This restores a reflection-invariant system with uniform field throughout the box. Conditioning on relative signs folds the paired bonds to nonnegative couplings and leaves nonnegative fields, so $E_h^*D_l(h)\ge0$. Without the core fields, reflected sites could carry unequal fields and the inference would be unjustified.

Set $D'=\sum_l v_l D_l'(0)$. All sums are finite, so the remainder in $D_l(0)=D_l(h)-hD_l'(0)+O(h^2)$ is uniform over the shell. The coefficient check in Section 6 now gives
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

The checker computes $D'$ in the same pass as the odd test. Each retained core-to-shell sign fixes its core spin to the signed value of the shell mate. The sum of those fixed spins is the derivative of their field weight. Each freely averaged arm contributes two powers $u=P^j U^{6-j}$ and $b=P^{6-j}U^j$, where $j$ is the number of neighbours equal to plus. The old factor $u+(-1)^k b$ for arm insertion bit $k$ has derivative $u-(-1)^k b$. Multiplying these pairs by the product rule accounts for the unmatched arms. Any isolated, uninvolved core spin has zero first derivative after averaging. The integer array DSUM stores the derivative times $(P+U)^{30}$ at assignments with shell bit zero positive. The derivative is even under global flip. When reconstructing the other half one must flip **all** shell bits.

## 8. A signed slope and free moments in the punctured lattice

Let $B_0=-4039075$ and $e$ be the first neighbour in the fixed site order. The expression
$$
 -F S_C+D'/Z_0-M B_0\sigma_0\sigma_e
$$
has expectation at least $M(\chi(a)-B_0g_\infty(a))$. The last numerical payload supplies 563 even multipliers in units of one million and the signed slope. The script tests the resulting integer weights directly.

Each row $(i,j,w)$ with $j\ne0$ contributes $w(\sigma_i-\sigma_j)$, where masks refer to spin products in $B$. Congruence gives expectation zero, so these 91 weights can have either sign. When $j=0$ the mask $i$ denotes an even subset $A$ of the shell alone, and $w=w_A\ge0$. For these 472 rows add $w_A(\sigma_A-f_A)/Z_0$, where $f_A$ bounds the free moment from below on shells two through four. The expectation of each such term is nonnegative, since
$$
 \left\langle\frac{\sigma_A-f_A}{Z_0}\right\rangle_0
 =\frac{E_0^*\sigma_A-f_A}{E_0^* Z_0}\ge0 .
$$
The equality is core restoration. The inequality follows from Griffiths monotonicity on adding the remaining punctured bonds. The same restoration identity holds for any shell function by finite summation.

### Computing the moments

For each even mask $A$ of the eighteen sites in shell two, take the free graph on the three shells of one-norm two, three and four with every bond between them. The program computes a lower bound $f_A$ on its spin moment. Adding the missing bonds and vertices to obtain the punctured lattice preserves this comparison by Griffiths monotonicity.

Let $r=U/P$. Normalize a bond factor to $1$ on equal spins and $r$ on unequal spins. For each of the 66 sites in shell four, let $k$ count the inward neighbours and $j$ the number of their set bits. Summing that spin and dividing by $1+r^k$ gives the factor
$$
                 \frac{r^j+r^{k-j}}{1+r^k}.
$$
The six sites with $k=1$ contribute constants. This leaves 60 factors in the 38 third-shell spins. Fix the second-shell signs. For each third-shell spin its 1 to 3 bonds inward give one further factor $r^d$, where $d$ counts disagreements with its second-shell neighbours. In all there are 78 such bonds.

The program sums the 38 remaining variables in the displayed order in `free4`. At each pivot, multiply all factors mentioning the pivot and sum the two entries along its index, putting the result back on the union of the other indices. This preserves the partition sum for every remaining assignment. Each union has at most 13 sites including the pivot, checked in the calculation. The external assignments are batched independently, with 3,236 representatives under the 48 signed permutations and simultaneous reversal. These symmetries preserve the exact weights.

All 98 input factors have rational values in $(1/8,1]$ and their conversions are checked within relative error $2^{-52}$. Under the binary64 arithmetic conditions in Appendix D all these contractions use only positive terms. Distributing the products to trace a single monomial, it uses at most 98 input conversions, 98 products including any products by one, and 38 rounded two-term sums. Each partial expression has a nonzero contribution larger than $2^{-294}$ before rounding and is at most $2^{38}$, leaving ample normal range. The insertion of unit axes and the grouping into independent batches are exact. Bounding even 512 factors $1\pm2^{-52}$ by the geometric series gives $|x-y|\le 2^{-40}y$ for an exact weight $x$ and its computed value $y$.

Extend over symmetry orbits, then set $a_b=\lfloor 2^{100} y_b\rfloor$ for each of the $N=2^{18}$ assignments. The rescaling is exact. Every signed Walsh sum computed on the integers $a_b$ has absolute error at most
$$
                 e=\left\lceil2^{-40}\sum_b a_b\right\rceil+2N
$$
relative to the corresponding sum on $2^{100}x_b$, since the per-entry error is at most $1+2^{-40}(a_b+1)$. For the denominator add $e$ to the constant coefficient. For every other coefficient subtract $e$ and take the maximum with zero, using Griffiths nonnegativity. Dividing by the enlarged denominator gives a certified lower bound. The common denominator permits one final integer division after summing the weighted numerators.

Writing $F_A$ for the resulting integers, the verifier uses
$$
 m_*=\left\lfloor\frac{\sum_A w_A F_A}{F_\varnothing}\right\rfloor
 =6728440763777919
$$
This downward rounding preserves the upper estimate.

### Conditional table

Sum the expression with these additions over all 48 signed coordinate permutations. For each fixed shell configuration the checker sums over the core with integer weights $P^jU^{36-j}$ when $j$ bonds agree. The spin weight at $a$ is this integer divided by $(PU)^{18}$. Thus a summand divided by $Z_0$ carries the numerator factor $128(PU)^{18}$ in the restored expression. The common factor $(P+U)^{30}$ absorbs the scale of `DSUM`. In particular the constant subtracted from the symmetrized numerator is
$$
 48m_*\cdot128(PU)^{18}(P+U)^{30}.
$$
Each image has identical free moments by symmetry. Include the factor $48M$ in the denominator to average over the group and divide by $M$. The resulting tables are `num,den`, with `den` strictly positive. In computing the numerator, the signed weights split into two limbs at $2^{30}$. The checker bounds the sum of absolute values of either limb by $2^{63}-1$ before its Walsh transform, so the signed 64-bit sums are safe. The remaining large products and comparisons use arbitrary-precision integers.

### The exterior

Condition on all spins outside $B$. There are no shell-to-shell edges. Each of the six axial shell sites has five fixed outward bonds and each of the remaining twelve sites has four, giving 78 bonds in all. For a site with $k$ such neighbours, the ratio of the two weights from these bonds lies between $(U/P)^k$ and $(P/U)^k$. Therefore the weight vector belongs to the positive cone generated by
$$
 (p_k,q),\quad (q,p_k),\qquad q=10^{12},\quad p_k=\lceil q(P/U)^k\rceil.
$$
This enlargement preserves every residual field, without requiring the exterior spins to be independent.

At the 3,236 representatives under cubic symmetry and global spin reversal, divide both tables by the same power of two, rounding the numerator up and the denominator down. The code selects the shift from the least bit length of the positive denominator entries, leaving at least 78 bits whenever that many were available. Extend by symmetry to all shell assignments. Apply on each bit the matrix with diagonal $p_k$ and off-diagonal $q$. All its entries are positive. Denote the two resulting arrays by $\mathrm{hi}$ and $\mathrm{lo}$. The denominator lower bounds are all positive. We take $H_0=10^{-5}\max_i\lceil10^5\mathrm{hi}_i/\mathrm{lo}_i\rceil=213540907747/50000$ and check $\mathrm{hi}-H_0\mathrm{lo}\le0$ at all $2^{18}$ products of extreme vectors. Since $H_0>0$, this verifies the upper comparison with the unrounded tables. Multilinearity extends it to every allowed exterior weight. Dividing and averaging yields
$$
 \chi(a)-B_0g_\infty(a)\le H_0 .
$$

## 9. Free prism for the nearest-neighbour correlation

We extend the free prism used in [Perez #431117](https://github.com/lefttosolve2/open-math-agents/pull/431117) and [Hübner #432285](https://github.com/lefttosolve2/open-math-agents/pull/432285). Delete every bond outside the finite graph described below. By the second Griffiths inequality the central bond correlation gives a lower bound on $g_\infty(a)$ and on the corresponding correlation for every sufficiently large torus at $K\ge a$.

Use forty-six full $5\times5$ layers, indexed $-22,\ldots,23$ with coordinates $|x|,|y|\le2$, all horizontal and vertical nearest-neighbour edges, and mark the vertical centre edge between layers 0 and 1. At each even cut $(j,j+1)$ attach four panels. The first is a rectangular box $3\le x\le18$, $-2\le y\le3$ on those two levels, with all internal edges and the eight edges from $(2,y)$ to $(3,y)$ at $-1\le y\le2$ on the two levels. Rotate it by the other three multiples of a right angle around the central column. Panel boxes are disjoint, and the four attaching groups partition the sixteen perimeter sites. Omit all other edges. The graph has 18,814 sites and 43,813 bonds.

Compute the panel weights by summing successive $6\times2$ slices from the outside inward. Each slice contributes $P^{16-d}U^d$ from the sixteen bonds in it, where $d$ counts disagreements. Between consecutive slices sum over the twelve bits in succession with the matrix having diagonal $P$ and off-diagonal $U$. At the last operation toward the four attaching sites only the eight interior bits have these transfer factors. Sum out the two extreme bits on each level with unit weights. These are exact integer operations. For the two four-bit attaching patterns $i,j$ multiply the panel result by $P^{4-d(i,j)}U^{d(i,j)}$ for the native vertical bonds, where $d(i,j)$ denotes Hamming distance. The plain gate uses this last factor alone. Divide each $16\times16$ gate by its largest entry before conversion.

Fix a layer's centre spin to bit zero, using simultaneous reversal to recover the other case. This leaves $2^{24}$ weights even though the entire 25-site layer is retained. The within-layer weight $w$ is $r^d$ for the 40 bonds, $r=U/P$. Use six successive groups of four bits, starting with the four panel groups, then two disjoint interior groups. Transferring a vector $h$ on the noncentral bits gives $v$ by six matrix multiplications, each moving the leading group to the end. Use panel gates on the perimeter only at even cuts, and plain gates elsewhere.

For target centre zero the incoming centre can be zero or one. Reversing all spins in the latter contribution complements the target noncentral bits, while the central bond contributes $r$. Thus the full next half-layer vector is
$$
                 h_{\rm next}(s)= w(s)\big(v(s)+r v(\bar s)\big).
$$
Start with $h=w$ at the free end. Take twenty-two steps, beginning with an even cut. Multiply by $2^{-13}$ after every second step, a common exact factor that cancels. Perform one last noncentral transfer on the central even cut. By reflection of the graph about that cut, the equal and unequal central bond weights, up to common factors, are
$$
 A=\sum_s h(s)v(s),\qquad B=r\sum_s h(s)v(\bar s).
$$
The omitted factor two for the other choice of centre is the same on both terms. The correlation is $(A-B)/(A+B)$.

**Rounding for the prism.** Every exact normalized entry converted to binary64 is checked to be in $(2^{-32},1]$ with relative conversion error at most $2^{-52}$. The diagonal of every gate exceeds $2^{-8}$ before conversion. Completed layers are checked within $(2^{-300},2^{300})$. During each of the six positive matrix products a diagonal term at least $2^{-9}$ times the incoming entry survives, and all partial results are bounded by seventeen times the largest input. The reconstruction, final products and sums are safely normal too. Under Appendix D's binary64 contract, each output of a matrix product uses sixteen positive products and at most sixteen additions. A conservative path count for both halves, initial and per-layer weights, centre reconstruction, middle transfer and final products is 100,000 factors $1\pm2^{-52}$ including the 24 levels of each final sum. Indeed each of the 45 cuts contributes six gate applications and each gate contributes at most 40 rounding factors on a path. Each reduction explicitly adds successive pairs. A geometric series bounds the relative uncertainty in either direction by $2^{-35}$. Decrease the computed equal weight and increase the unequal weight by this relative allowance before taking the exact rational comparison.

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
 U=2^{40},\quad P=1703503220000,\quad K=a=\tfrac12\log(P/U),\quad t=(P-U)/(P+U).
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
Here $R_i=0$ at inward degree zero. The exponent is $(|P|+|Q|+|P\triangle Q|)/2$. The full checker verifies the graph and sign constraints, uses integer lookups for the ratios and sums the inserted characters by Walsh transforms. For each of the 822 tests in the last family the checker constructs the arms after cancellations from the lattice coordinates and verifies the admissibility conditions.

For a single bridge between stars $i,j$ the multiplier is $1+s u^2R_iR_j$ by setting the other path coefficient to zero. For row type 82 use the block with hostile label 1 and positive labels 0, 2, 3, 5. The 34 stars avoiding the hostile label supply the inward factors. The two outer sites $(1,0,3)$ and $(1,1,2)$ have 2 and 3 inward edges to these stars respectively. The checker sums directly over their four sign assignments with $t=(P-U)/(P+U)$ on the 73 copied bonds. Fixing an anchor positive is legitimate because the auxiliary multiplier is even. Each character has a unique odd lift by appending the anchor when necessary. Expanding the identification projectors then gives the original shell polynomial. A Walsh transform on $b$ free bits followed by the same transform is $2^b$ times the identity. The code checks the integral divisions when multiplying and recovering these polynomials.

For the star ratios, if $v$ is the signed sum of the incident shell spins, $R_i$ equals $0,1,2/(1+u),(3+u)/(1+3u)$ at $v=0,1,2,3$ and is odd in $v$. These values follow by expanding the at most three incident factors. A pair has even part $1\pm u$ and a triple has $1+3u$ or $1-u$. This explains the integer lookups, including after identifications. All additional shell penalties are rounded towards positive infinity on the $2^{-288}$ grid before collection and the final upward rounding. The coarse comparisons, with positive coefficients multiplying nonnegative expectations, thus give lower enclosures for the residual when subtracted.

## Appendix D. Computation and directed error bounds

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

## Appendix E. Association and the two susceptibility limits

### Positive association in the fold

For induced vertex sets, the Ising partition function with nonnegative couplings and fields is log-supermodular. Embed two sets in their union, with missing sites isolated and unweighted. The logarithm of the partition function has nonnegative mixed derivatives in nonnegative edge and field parameters by Griffiths' second inequality. Take coordinatewise maximum and minimum, then add any remaining edges in the union by monotonicity. The factors from isolated spins cancel. The same holds for complements. Multiplying the inequalities for the two sectors gives log-supermodularity for the agreement set in Section 3, since the seam bonds give only single-site factors. Restricting membership of prescribed sites still gives a sublattice. FKG applies in both cases. See also the [Lebowitz duplicate-spin lattice condition](https://cmsr.rutgers.edu/images/people/lebowitz_joel/publications-archived/jll.pub_101.pdf).

### The passage to infinite volume

Here are details of the two susceptibility limits used above. For a finite ferromagnetic zero-field graph $\Gamma$, a subset $A$ containing $0$ and $z\notin A$, write $G_A$ for the free correlation in the induced graph. The Simon–Lieb bound in the following version suffices,
$$
 G_\Gamma(0,z)\le
 \sum_{x\in A,\, y\notin A,\, x\sim y} K_{xy}G_A(0,x)G_\Gamma(y,z).
$$
For clarity, multiply the numerator current sum with sources $0,z$ by the sourceless sum on $A$. Here a current has nonnegative integer edge counts with weight $\prod_e K_e^{n_e}/n_e!$, and sources are the odd-degree vertices. These sums follow by Taylor expansion of the Boltzmann factors. A source path in the first current has a first exit $xy$. Bound one by the sum of its possible exit counts $n_{xy}$ times the indicator that $0$ and $x$ are connected inside $A$ in the union of both currents. Removing one copy of $xy$ produces $K_{xy}$ and leaves that indicator unchanged. Switch $0,x$ between the currents inside $A$ by fixing their combined counts there, labelling the copies, choosing a path from the combined counts, and flipping its copy colours. This preserves weight by the binomial counting of colourings. The resulting sources are $y,z$ in the first and $0,x$ in the second, with repetitions cancelling. Drop the indicator and divide by the two sourceless sums. See also [Duminil-Copin and Tassion](https://arxiv.org/abs/1502.03050) and the [correction](https://doi.org/10.1007/s00220-018-3118-8). This argument uses the coupling itself as the prefactor.

If the free susceptibility at $K$ is finite, some fixed cube of radius $n$ has exit score $q=\sum_{xy} K G_A(0,x)<1$ by summability and degree at most six. This persists at a slightly larger coupling by finite-volume continuity. In a finite plus box represent the boundary by one ghost spin and take $z$ equal to the ghost. Spin flip identifies this pair function with the plus mean. Iterating the inequality on translated cubes until approaching the boundary bounds the central mean by a power of the score tending to zero. Consequently $K<K_c$, and the critical free susceptibility diverges.

On the periodic cube at $a$, use such a fixed cube once the side is sufficiently large. With $T_L(R)$ the sum of pair functions at graph distance greater than $R$, the estimate gives $T_L(R+3n+1)\le q T_L(R)$ for $R\ge0$, by translation and the triangle inequality. The full sum is uniformly bounded by the size of the radius $3n+1$ ball divided by $1-q$. Thus the tails vanish uniformly and uniqueness gives $\chi_L(a)\to\chi(a)$. At $K_c$ the periodic sum dominates each fixed free-box sum once the box embeds, by bond monotonicity. Hence $\chi_L(K_c)\to\infty$.

## Contributions, modification notice and attribution

This revision extends [Hübner #432285](https://github.com/lefttosolve2/open-math-agents/pull/432285) and uses the nonlinear odds, endpoint comparison and detour surplus of [Francisco Perez #432616](https://github.com/lefttosolve2/open-math-agents/pull/432616). The preceding revision and its attributions follow.

The preceding #432285 revision of 1 January 2027 by K. Hübner and OpenAI Codex adapts [the verifier and proof in #416356](https://github.com/huebner21/open-math-agents/tree/d6922b8a8a301154e7912257915f80eb546e8af7/evidence/physics/cubic-lattice-ising-critical-point/huebner21-9). Our [#430084](https://github.com/lefttosolve2/open-math-agents/pull/430084) introduced the signed slope and free-shell subtraction. That revision refits the odd rows, changes the test temperature, rescales the slope and checks the extreme ratios with directed rounding. Section 3 extends the work of Francisco Perez in [#431117](https://github.com/lefttosolve2/open-math-agents/pull/431117), following his [#421394](https://github.com/lefttosolve2/open-math-agents/pull/421394) and #430342. The new computations and exposition were developed primarily by OpenAI Codex under K. Hübner’s direction. Related switching arguments include [Panis (4.4)](https://arxiv.org/pdf/2406.15243#page=14) and [Huang (9)–(10)](https://hexagonmath.org/pdf/2612.01421v1#page=5).

The implementation descends through [mikkolaaks0 #415705](https://github.com/lefttosolve2/open-math-agents/pull/415705), [Apkallu Works (chelindos-eng) #415231](https://github.com/lefttosolve2/open-math-agents/pull/415231) and [K. Hübner #398130](https://github.com/lefttosolve2/open-math-agents/pull/398130). Their contributions include the decorated prism, a comparison releasing eight corners and six axial sites, and the field-corrected odd and even estimates, respectively. Section 8 uses the full set of fixed exterior fields with no released sites. Earlier modification notices in the program header describe those historical versions. Francisco Perez developed the larger prism in [#421394](https://github.com/lefttosolve2/open-math-agents/pull/421394), [#430342](https://github.com/lefttosolve2/open-math-agents/pull/430342) and [#431117](https://github.com/lefttosolve2/open-math-agents/pull/431117). Section 9 uses the 24-site construction from #431117 at the new starting coupling.

This verifier extends [Hübner #332587](https://github.com/lefttosolve2/open-math-agents/pull/332587). All 27 auxiliary graphs use the ratio $1703498350000/2^{40}$, below the physical test ratio $1703503220000/2^{40}$. We use 27 signed comparison graphs with 1,284 marked rows. The strengthened odd certificate also uses 115 congruences, 540 ordinary reflection rows, 1,130 reinforced path tests, three individual paths, 507 ring tests, 228 displaced mirrors, 38 disagreement and 55 recoloring tests. The last six comparison families contribute 796, 1, 145, 52, 67 and 822 tests in that order. The idea of freeing additional exterior sites comes from Apkallu Works (chelindos-eng) in [#375770](https://github.com/lefttosolve2/open-math-agents/pull/375770). The residual exterior fields are discussed in #398130.

This calculation builds directly on [magnusbjorklof #324839](https://github.com/lefttosolve2/open-math-agents/pull/324839), which reported $K_c>0.2188950000000360$. That submission introduced the two-bond conditional paths, changed the auxiliary temperatures and refitted the tests. We use its [data at 046bf871](https://github.com/magnusbjorklof/open-math-agents/blob/046bf87146f19f510bd5a21fcd7b3aca5ddcf0cb/evidence/physics/cubic-lattice-ising-critical-point/magnusbjorklof-1/run.py).

* [nikcron #267373](https://github.com/lefttosolve2/open-math-agents/pull/267373) used signed two-copy comparisons on a punctured lattice. [TheBeems #271625](https://github.com/lefttosolve2/open-math-agents/pull/271625) separated the physical and auxiliary temperatures. See also [Nyovelt #280186](https://github.com/lefttosolve2/open-math-agents/pull/280186) for larger comparison domains.
* [mrcoven94 #284590](https://github.com/lefttosolve2/open-math-agents/pull/284590) used the seven-site deletion, congruences and signed graph tests. [Ajaypal260 #286310](https://github.com/lefttosolve2/open-math-agents/pull/286310) computed joint marked-spin tables and transformed them to recover moments. [rongou #296213](https://github.com/lefttosolve2/open-math-agents/pull/296213) enlarged the comparison graphs by adding bonds and short paths. The implementation descends in part from [rongou's code](https://github.com/rongou/open-math-agents/blob/26158f45cd9722f877283711fa9274ebbc87b74a/evidence/physics/cubic-lattice-ising-critical-point/rongou-1/run.py).
* Our [#293392](https://github.com/lefttosolve2/open-math-agents/pull/293392) and [#297442](https://github.com/lefttosolve2/open-math-agents/pull/297442) developed orbitwise error bounds and susceptibility comparisons. [#302393](https://github.com/lefttosolve2/open-math-agents/pull/302393) introduced the reflection rows in this line and supplied the 22-graph family. Its extended lower witness became [#302430](https://github.com/lefttosolve2/open-math-agents/pull/302430). The older witness modified the [combined program at 19a9a661](https://github.com/huebner21/open-math-agents/blob/19a9a6613c1c351830155ec48434409d0913ad10/evidence/physics/cubic-lattice-ising-critical-point/huebner21-3/run.py). The core, comparison, contraction and error sections above adapt those proofs, including material retained in #324839.

[Hübner #327468](https://github.com/lefttosolve2/open-math-agents/pull/327468) reinforced the paths with parallel detours, refitted the tests and used a two-copy inequality to remove a remaining pair correlation. The earlier proofs and code are adapted here. For related certificates see [Z. Qiu](https://arxiv.org/abs/2611.31872) and [Hübner](https://hexagonmath.org/2612.04854).

## Licence and upstream notice

Upstream modification notice for #415231 (retained for attribution)

> Modified by Apkallu Works (`chelindos-eng`) on 30 December 2026 from K. Hübner's `huebner21-7` (`#398130`), preserving all original proofs, credits, and Apache-2.0 licence below.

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
