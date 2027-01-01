# An upper bound for the simple-cubic Ising critical coupling using both reflected squares

**K. Hübner (huebner21) · 1 January 2027 · Computer-assisted proof for review**

For spins $\pm1$ on $\mathbb Z^3$ at zero field with each nearest-neighbour bond counted once, we obtain
$$
 K_c\le \frac12\log\left(\frac{1565166737733966}{10^{15}}\right)<0.22399618.
$$
This lowers the proposed upper endpoint of [#430085](https://github.com/lefttosolve2/open-math-agents/pull/430085) by $0.00000757$. The lower endpoint $0.208$ is the Fisher allowance in the [challenge](https://lefttosolve.com/physics/p/cubic-lattice-ising-critical-point).

The Fourier test reduces part of the proof to an upper bound on a variance. At distance two, reflection expresses each contribution as the difference of two conditional squares. In #430085 we bounded the first by Jensen's inequality and discarded the second. Section U4 now evaluates a local part of the first square exactly, so that Jensen applies only to the residual. For diagonal pairs we also extract a lower estimate on the second square from four spins on the separating plane. For both diagonal mark counts the subtraction can depend asymmetrically on the four shared spins, provided the other layer uses the exchanged rule. Using opposite layers keeps the remaining product within two lattice steps of a common centre. In U6 we improve the radial measure, enlarge the range for the two increments and subdivide angular intervals to obtain two further longitudinal contributions. We refit the diagonal subtraction and projection, the trial parameters and the 91 translation coefficients. We check the resulting inequalities on every shell configuration. The argument assumes no critical exponent.

### Reproduction and scope

Run the self-contained [verifier](run.py) with assertions enabled.

~~~sh
python3 -I run.py
~~~

The full run passed locally on Linux in 370.99 seconds using the [challenge environment](https://github.com/lefttosolve2/open-math-agents/blob/main/tools/physics_run.sh) with Python 3.12 and NumPy 2.2.6. Docker had one CPU, a 2 GiB memory limit with no extra swap, no network, a read-only system and program, a 256 MiB temporary directory, and a 600-second timeout. The [exact comparison](https://github.com/lefttosolve2/open-math-agents/blob/main/tools/physics_claim.py) of the output with the claim passed. The program certified 426 and 864 Bernstein boxes and checked all 3,236 shell orbits after 32 Gram products. The minimum rounded residual was **185,233** in units of $10^{-12}$. It measures separation in the local test and gives no error estimate on $K_c$. Floating-point linear algebra proposes witnesses. As a cross-check, independent local reconstructions using identical moment inputs on Linux and macOS gave the same exact numerators and weights before the Gram fit. The proposed integer factors differed, giving minima of 185,233 and 185,166 respectively. Both sets of factors passed direct summation on every orbit. The acceptance inequalities use integers and rationals. The infinite-volume proof below requires mathematical review.

### Prior work and attribution

K. Hübner directed this work. OpenAI Codex developed the changes, wrote the exposition and ran the checks. We start from the comparison in [#430085](https://github.com/lefttosolve2/open-math-agents/pull/430085) and retain its frequency polynomial. We change the radial and longitudinal estimates as detailed in U6. That work adapted [#416365, revision 3c75e4f477e2](https://github.com/lefttosolve2/open-math-agents/pull/416365), retaining its vertical-pair treatment, second trial, tangent estimates, two transverse increments and common measure for the longitudinal moments. Both the verifier and the accompanying proof retain the Apache-2.0 terms and upstream notices below.

[Francisco Perez, #429695](https://github.com/lefttosolve2/open-math-agents/pull/429695) improved the radial multiplier with a quadratic lower approximation. We retain second-order terms of the powers as well and recompute all moments of the common reduced measure. This is separate from the new local argument in U4.

[Apkallu Works (chelindos-eng), #415108](https://github.com/lefttosolve2/open-math-agents/pull/415108), revision b7e92b81, contributed the sharper Machin bound, adaptive reciprocal-square-root truncation, second-order chord and extended longitudinal interval. The change to use the same reduced measure for the mass and the first moment is explained in U6. [K. Hübner, #398135](https://github.com/lefttosolve2/open-math-agents/pull/398135), revision 3dcb88d58977, adapted [Apkallu Works, #375770](https://github.com/lefttosolve2/open-math-agents/pull/375770), revision 6928f8e, retaining the exact power helper, Machin estimate and radial arithmetic. Its upper calculation incorporates the length-three exterior chains of [n8butcher-debug, #373701](https://github.com/lefttosolve2/open-math-agents/pull/373701). The mathematical exposition and underlying test derive from [K. Hübner, #302393](https://github.com/lefttosolve2/open-math-agents/pull/302393) and the further sources cited below.

## Proof by a signed Fourier test and local transfer estimates

We prove $K_c<0.22399618$ for zero field, spins $\pm1$ on $\mathbb Z^3$ and exponent $K\sum_{\{i,j\}}\sigma_i\sigma_j$ on unordered nearest-neighbour bonds. Here $K_c$ is the infimum of couplings at which the plus-state magnetization $m^+$ is positive. We use the activity and trial parameters

$$
r=e^{2K}=\frac{1565166737733966}{10^{15}},\quad
a=\coth(2K)=\frac{r^2+1}{r^2-1},\quad b=\frac{1}{\sinh(2K)}=\frac{2r}{r^2-1},
$$

$$
\alpha=\frac{5064873}{10^7},\qquad \gamma=\frac{1135486}{10^7},\qquad
(\phi(0),\phi(\pm2),\phi(\pm4))=(1,9120439/10^7,7192776/10^7).
$$

The verifier checks $1<r<\sum_{j=0}^{33}(2\cdot0.22399618)^j/j!$, so it suffices to contradict $m^+(K)=0$. We first deduce an inequality for local spin expectations from that hypothesis. We then show that every admissible local law violates it.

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

The scalar variance $V(p)$ is distinguished from the tensor matrix $V$ by its argument. For any upper bound $\widehat V(p)\ge V(p)$ put

$$
W(p)=2\alpha(N(p)-\eta E)-\alpha^2\widehat V(p),\qquad
Y(p)=\alpha^2(2\gamma N(p)-\gamma^2 B(p)).
$$

For $0<t\le2$ we have the following inequality. The local upper bound in U4 will only be used for $\eta\le2/25$, with the vanishing finite-volume error specified there.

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

#### Reflection in a lateral plane

Put $i=(0,0)$ and $j=(2,0)$ or $(1,1)$. Write $R_i$ for $L_i$ with the two layers exchanged. Reflection in the lateral bisector $P$ interchanges the centres and fixes every shared position. In the straight case it is $(x,y)\mapsto(2-x,y)$ and in the diagonal case $(x,y)\mapsto(1-y,1-x)$. This reflection preserves heights, so it sends $R_i$ to $R_j$ even with only one of the two diagonal positions marked. The weight $\Omega$ is nonnegative and measurable on the common plane.

First work in large **free boxes** symmetric under this reflection. For example take lateral intervals $[1-M,1+M]\times[-M,M]$ in the straight case and $[1-M,M]^2$ in the diagonal case. Choose the height range symmetric about $-1/2$, with the two layers at $-1,0$, and let it increase to the full height. Conditional on the plane spins the left and right sides are independent and reflected copies. No nearest-neighbour edge crosses the plane without touching it, since $x$ and $x+y$ change by at most one. Each insertion uses only spins in its own closed half. Writing $a_P=\mathbb E[L_i\mid P]$ and $b_P=\mathbb E[R_i\mid P]$ gives

$$
 C_{ij,I}:=\tfrac12\mathbb E[\Omega L_iR_j]
 =\tfrac12\mathbb E\left[\Omega\left(\frac{a_P+b_P}{2}\right)^2\right]
 -\tfrac12\mathbb E\left[\Omega\left(\frac{a_P-b_P}{2}\right)^2\right].
$$

Around each vertical pair take the two centres and their ten other nearest neighbours. The two sets intersect in the $2b_s$ spins at shared positions. Keep these shared spins fixed. On each side call the remaining $10-2b_s$ neighbours $q$, consisting of two vertical tips and $4-b_s$ exclusive vertical pairs. Also release all sites outside the union adjacent to exactly one $q$ spin across both sides. For the straight and diagonal displacements the verifier enumerates respectively 16 and 20 such sites. Each tip has one isolated extra neighbour. Each exclusive pair has $b_s$ additional vertical pairs. The only edges among extra sites are these vertical pair bonds, and there is no edge between the two free regions. From each such extra site append three new spins vertically away from the layers. The verifier checks that the paths are disjoint, that each new site meets just its path neighbours in the enlarged region, and that no new bond connects the two sides. This finite geometry applies inside every sufficiently large box.

Integrate the left central pair, its unshared neighbours, the added sites on its side and the paths attached to them. Denote the spins outside this region by $\mathscr D$. The verifier checks that the entire released region on that side is strictly to the left of the bisector. Thus $\mathscr D$ contains the plane spins. The following refinement uses these inclusions to control the two squares separately.

#### Which parts can we evaluate exactly?

Write $s_P=(a_P+b_P)/2$, $u_P=(a_P-b_P)/2$ and $L_i^+=(L_i+R_i)/2$. For a singleton mark $m$, let $x=\sigma_m,y=\tau_m$ and take
$$
 Q_i=10^{-5}[vAB+w(Ax+By)+g(Ay+Bx)+hABxy].
$$
The integer coefficients $(v,w,g,h)$ are $(-14483,-873,1336,124)$ for a straight displacement and $(-10093,882,2080,422)$ for a diagonal one. The four coefficient names are local to this formula. Lateral reflection defines $Q_j$. The two conditional means given $P$ coincide, say with $q_P$. Since $Q_i$ is unchanged by layer exchange, conditional independence across $P$ and symmetry of the box in height give
$$
 \tfrac12\mathbb E[\Omega s_P^2]
 =\tfrac12\mathbb E[\Omega(s_P-q_P)^2]+d^{\rm cross}_{n,b_s},
 \qquad d^{\rm cross}_{n,b_s}=\tfrac12\mathbb E[\Omega(2L_i-Q_i)Q_j].
$$
Indeed, the cross product first contains $2L_i^+$, which may be replaced by $2L_i$ in expectation. After translating the marked position in layer $\tau$ to the origin put $i=(-1,0)$ and $j=(1,0)$ or $(0,1)$. The three remaining neighbours in $L_i$ are $(-1,1,0),(-2,0,0),(-1,-1,0)$. Together with both centre pairs and the marked pair they give the nine sites in the function **cross**. Each lies within two steps of the origin. Its variable L accumulates $2L_i$, and $a-xy=\Omega/2$ for the singleton. For the residual square, the tower property and conditional Jensen give
$$
 \tfrac12\mathbb E[\Omega(s_P-q_P)^2]
 \le\tfrac12\mathbb E[\Omega\,\mathbb E(L_i^+-Q_i\mid\mathscr D)^2].
$$

For straight displacements we discard the negative square, obtaining a nonnegative upper estimate. In the diagonal case we can do better by adjusting the two layer insertions separately.

#### Opposite layers for diagonal displacements

Write $A=\sigma_i,B=\tau_i,D'=\tau_j$. For the diagonal pair put $(x,y)=(\sigma_m,\tau_m)$ at the marked position $m=(1,0)$ and $(w,v)$ in the same order at $(0,1)$. Write $f=f_n(x,y,w,v)$ and $g=f_n(y,x,v,w)$, where $n=1,2$ is the number of marks. Let $Q_i$ be the symmetric singleton regressor above when $n=1$ and zero otherwise. The right-side counterpart is $Q_j$. Subtract
$$
P_i=Q_i+A f,\qquad P_i'=Q_i+B g
$$
from $L_i,R_i$, respectively. Under layer interchange the two subtractions are exchanged. They need not be equal.

Set $s'=\mathbb E[L_i-P_i+R_i-P_i'\mid P]/2$ and $u'=\mathbb E[L_i-P_i-R_i+P_i'\mid P]/2$. The vertical reflection followed by lateral reflection maps $P_iR_j$ to $L_iP_j'$ and preserves the weight $\Omega$. Conditional independence of the two halves given the bisector $P$ therefore gives
$$
C_{ij,I}=\tfrac12\mathbb E\big[\Omega \big((s')^2-(u')^2+(2L_i-P_i)P'_j\big)\big].
$$
The mixed term $AfQ_j$ has the same weighted expectation as $Q_i D'g$, by these same reflections. Consequently the last contribution equals the sum of
$$
d^{\rm cross}_{n,2}=\tfrac12\mathbb E[\Omega(2L_i-Q_i)Q_j],
\qquad
d^{\rm extra}_{n,2}=\tfrac12\mathbb E[\Omega(2L_i-2Q_i-A f)D'g].
$$
The first agrees with the singleton cross term above when $n=1$ and is zero for $n=2$. The second is the function **extra**. Its support is within two steps of $\tau_i$. It uses the two common vertical pairs, the pair at $i$, two exclusive neighbours of $i$ in layer $\tau$, and $\tau_j$. In particular no $\sigma_j$ occurs in **extra**. The mixed-term equality is in expectation. It avoids putting the two contributions into a single table with excessive support.

Use $10^6 f_1=-29952x-34144y-26113w-22203v-2182wxy-330vxy-2948xwv-1737ywv$. The entries for the double mark are

| Common vertical pairs | $10^6 f_2$ if $x=w$ | $10^6 f_2$ if $x\ne w$ |
|---|---:|---:|
| Both aligned | $-50228$ | $-39250$ |
| Exactly one aligned | $-51369$ | $-37399$ |
| Neither aligned | $-47856$ | $-39437$ |

For a diagonal singleton the other choice of mark uses the rotated formula with the roles of the two common positions exchanged. For two marks the function is already invariant under this exchange. With exactly one aligned pair, layer exchange changes the column of the table. This is allowed because the opposite side uses $g$.

#### Both squares must be updated

In the ten-spin table defined below let $w^*_q$ replace the numerator for $L_i$ by that for $L_i-P_i$. Use the swapped configuration in its entirety, including the shared spins, for $w^*_{\rho q}$. Thus the positive square uses $(w^*_q+w^*_{\rho q})/2$, and the negative-square lower estimate $t_n$ has entries
$$
\frac{\Omega}2 F\left(\frac{w^*_q-w^*_{\rho q}}{u_q}-F\right).
$$
Indeed $F=F_n$ is measurable on $P$. Conditioning on the full bisector, the expectation of the table gives
$$
 t_n=\tfrac12\mathbb E[\Omega F_n(2u'-F_n)]\le\tfrac12\mathbb E[\Omega (u')^2],
$$
since the difference is $\tfrac12\mathbb E[\Omega(u'-F_n)^2]$. We take
$$
10^6 F_1=-2039(xv-yw)+6892(xw-yv),\qquad
10^6 F_2=6063(x-y+w-v)+191((x-y)wv+(w-v)xy).
$$
They change sign under layer interchange. There is no further correction to the cross term because the numerator of $t_n$ already contains the subtractions. The positive-square Jensen argument uses the released sites described above and the exterior weights and rational table inequalities below. Let $D_{n,2}$ be its weighted upper estimate plus $d^{\rm cross}_{n,2}+d^{\rm extra}_{n,2}$. Repeat the positive-square calculation with $P_i=P_i'=0$ to obtain $d^+_{n,2}\ge\mathbb E[\Omega s_P^2]/2\ge0$. Including the straight singleton gives five ten-spin tests, hence 5,120 row inequalities.

#### A ten-spin bound for the conditional square

Fix the shared spins. Write $h_A,h_B$ for the sums over the five neighbours other than the vertical partner at each centre, and $J(q)$ for the number of agreements on the $4-b_s$ exclusive vertical edges. Define the two interior tables

$$
\begin{aligned}
u_q &= r^{J(q)}\sum_{A,B=\pm1} r^{(11+AB+Ah_A+Bh_B)/2},\\
w_q &= r^{J(q)}\sum_{A,B=\pm1} r^{(11+AB+Ah_A+Bh_B)/2} L_i .
\end{aligned}
$$

In these tables $q$ indexes the unshared neighbours with the shared spins held fixed. To average $L_i$ with $R_i$, swap the two full lists of five neighbours, including any shared positions, and interchange the two interior spins in the sum. Write $\rho$ for this permutation of the ten bits. The denominator $u$ and the weight $\Omega$ are invariant. For a diagonal mark use $w^+_q=(w^*_q+w^*_{\rho q})/2$ as above. For a straight mark use the same formula with $P_i=P_i'=Q_i$. In each case the tower property and Jensen bound the positive conditional square on the plane by the corresponding square after conditioning on $\mathscr D$. For an unshifted table set both subtractions to zero. The entries of **neg** are the diagonal projection terms just computed, with no projection needed in the unshifted case.

The exponent counts agreements on the eleven bonds touching $A,B$. The remaining weights at $q$ factor over tips and exclusive pairs after summing the extra sites. We will express these weights as nonnegative combinations of rows of a tensor matrix $\mathcal T$ with one two-state factor per tip and one four-state factor per exclusive pair. A tip factor has off-diagonal entries 1 and diagonal entries $85324/10000$.

For a fixed field from $d$ exterior neighbours, the ratio of plus to minus weights is in $[r^{-d},r^d]$. Any such weight vector is a nonnegative combination of the two extremes with diagonal $r^d$ and off-diagonal 1. The terminal spin on each new path has five fixed neighbours, giving a ratio bound $R_0=r^5$ in both directions. Each step inward to a site with four other fixed neighbours replaces this bound by $R_{i+1}=r^4(rR_i+1)/(R_i+r)$, since the transfer ratio is increasing. At a tip, four exterior bonds remain and the extra site thus has bound $R_3$. Summing it bounds both ratios at the tip by $r^4(rR_3+1)/(R_3+r)\le85324/10000$.

For an exclusive pair, each spin has $4-b_s$ exterior bonds left. Before its mutual interaction, each added pair member has three exterior bonds plus the attached path, giving ratio bound $R_3/r\le S=54516/10000$. Put $M(x,y)=\sum_{j=1}^2[x_j=y_j]$ for two-spin vectors. Expanding each field in its two extremes and summing the added pairs gives nonnegative combinations of

$$
w(q')=r^{(4-b_s)M(c,q')}
\prod_{j=1}^{b_s}\sum_{f\in\{\pm1\}^2}
S^{M(z_j,f)}r^{M(f,q')+[f_1=f_2]},
$$

where the four entries $w(q')$ are boundary weights distinct from the insertion numerator $w_q$, $q'$ denotes this one exclusive pair and $c,z_1,\ldots,z_{b_s}$ range over two-spin vectors.

For each $b_s$ use the following matrices in the order $++,+-,-+,--$. Here the parameters $p,g,q$ and matrices $C,T$ are local to this construction.

$$
 C=\begin{pmatrix}
 1&-g&-g&q\\
 -p&1&q&-p\\
 -p&q&1&-p\\
 q&-g&-g&1
 \end{pmatrix},\qquad
 T=2(1-q)\big((1+q)^2-4pg\big)C^{-1}.
$$

| $b_s$ | $10^6 p$ | $10^6 g$ | $10^6 q$ |
|---|---:|---:|---:|
| 1 | 186905 | 185011 | 34585 |
| 2 | 209668 | 205440 | 43080 |

The program checks $T>0$ entrywise, its displayed inverse relation with positive scalar, and $wC\ge0$ for all $4^{1+b_s}$ rows. Thus $w=(wT^{-1})T$ is a nonnegative combination of these rows of $T$. The ordering of the middle two states is immaterial because simultaneous exchange preserves $T$. Tensor the pair matrices with the tip matrices. The coefficients of the product expansion are nonnegative for each exterior configuration, without any requirement that exterior spins be independent.

The verifier constructs $c_q$ by rounding $(\mathcal T w^+)^2/(\mathcal T u)$ up to the $2^{-80}$ grid, applying $\mathcal T^{-1}$, dividing entrywise by $u$, and rounding up again. For each of $(n,b_s)=(1,1),(1,2),(2,2)$ it checks directly for every shared configuration and every row that

$$
\mathcal T(uc)\,(\mathcal T u)\ge(\mathcal T w^+)^2
$$

entrywise. The conditional mean of $c$ dominates the square of the conditional mean of the corresponding half-sum of residual insertions at that boundary row. General boundary weights give a mixture of the normalized rows, with mixture coefficients proportional to the row coefficients times $\mathcal T u$. Jensen's inequality gives the same bound for the mixture. No monotonicity of the inverse is needed.

For each choice of $(n,b_s)$ there are $2^{2b_s}$ choices of the shared spins and $2^{10-2b_s}$ rows per choice. Let $d^{\rm res}_{n,b_s}=\mathbb E[\Omega c/2]$ for the shifted tables. Then
$$
 D_{1,1}=d^{\rm res}_{1,1}+d^{\rm cross}_{1,1}\ge\tfrac12\mathbb E[\Omega s_P^2]\ge0,\quad
 D_{n,2}=d^{\rm res}_{n,2}+d^{\rm cross}_{n,2}+d^{\rm extra}_{n,2}.
$$
For each diagonal mark count $n$ we have two upper bounds,
$$
 C_{ij,I}\le D_{n,2}-t_n,\qquad
 C_{ij,I}\le\tfrac12\mathbb E[\Omega s_P^2]\le d^+_{n,2}.
$$
Only the second diagonal majorant is known to be nonnegative. The first $b_s$ directions are shared, the first $n$ are differentiated in the order east, north, west, south. By square symmetry either marked position for a diagonal singleton gives the same expectation in the limit.

#### Phases and order of limits

Here write $k_\perp$ for the transverse momentum and $p=x'+y'$ for the sum of its two values of one minus cosine. This is the $\eta$ of U2 in the direction in which we apply the transfer estimate. It can differ from the radial variable in U6. The chord terms applied along axes, including the high-region trial, have $p=0$. The first inner increment also has $p=0$. In the second one the transverse pair is $(0,x)$ up to interchange, where $x\le (1-0.68)^2/(2\cdot0.68)=32/425<2/25$. In the longitudinal range $p\le (1-0.78)^2/(2\cdot0.78)=121/3900<4/125$.

Each straight real phase is at least $1-4p$ and each diagonal one at least $1-2p$, using $|\sin k_2\sin k_3|\le2\sqrt{x'y'}\le p$ in the transverse coordinates. The phases are positive, and by in-plane symmetry their averages satisfy
$$
 z_{\rm st}=1-2p+(x')^2+(y')^2\le1-p(2-p),\qquad
 z_{\rm diag}=1-p+x'y'\le1-p(1-p/4).
$$
Use the straight phase bound on the nonnegative $D_{1,1}$. On each diagonal use $1-p\ge0$ on the shifted bound. The remaining $x'y'$ vanishes along the axes and in both transverse increments. In the longitudinal range $x'y'\le p^2/4\le p/125$. Since $d^+_{n,2}\ge0$, the same upper estimate with $\kappa=1/125$ holds throughout. We have
$$
 z_{\rm diag} C_{ij,I}\le (1-p)(D_{n,2}-t_n)+\kappa p\,d^+_{n,2}.
$$
There are four straight singletons, eight diagonal singletons and four diagonal doubles. With $c_s(p)=2-p$ and $Z_+=8d^+_{1,2}+4d^+_{2,2}$,
$$
\begin{aligned}
N(k_\perp)&=n_0+(4-2p)n_1,\qquad B(k_\perp)=b_0+(4-2p)b_1,\\
\widehat V(k_\perp)&=v_0+(4-2p)v_1+4(1-p c_s(p))D_{1,1}\\
&\quad+(1-p)\big[8(D_{1,2}-t_1)+4(D_{2,2}-t_2)\big]+\kappa p Z_+,\\
W(k_\perp)&=W_0+p W_1(p),\qquad Y(k_\perp)=Y_0+p Y_1 .
\end{aligned}
$$
This defines the pointwise slope through U2. We keep $\kappa=1/125$ even in the inner increment. Write $W_1$ without argument for the expression with $c_s=246/125$. The constant substitution for $c_s$ lowers the longitudinal estimate since $p\le4/125$ and $D_{1,1}\ge0$. In the second inner increment we keep the pointwise slope until after reducing the measure in U6.

The separation by the plane was used only in free boxes. In particular a diagonal plane on a torus need not separate the torus. Under $m^+(K)=0$, U1 gives the same local limit in the free boxes and periodic cubes. Every $C_{ij,I}$, $D_{n,b_s}$, $d^+_{n,2}$ and $t_n$ in the last bounds is a fixed local expectation. Pass the free-box inequalities to that limit. On periodic cubes add a nonnegative error $\varepsilon_L=o(1)$ to the displayed $\widehat V(k_\perp)$. It can be taken uniformly in the allowed momenta, since there are finitely many local coefficients, each converges, and the phases are bounded. For instance, bound the absolute differences between the finite-volume and limiting versions of both variance expressions term by term. This lowers $W_0$ by $\alpha^2\varepsilon_L$ and leaves the slopes unchanged. Use this adjustment in every trial below until the limit in U7.

Each coefficient is a combination of local expectations, the same along all transfer axes by symmetry. Each table uses at most ten sites within taxicab distance two of a suitable centre. For example, the adjacent variance table uses the stars of $i$ in the $\tau$ layer and $j$ in the $\sigma$ layer, both within range of $i$ in the $\sigma$ layer. We may translate and rotate each table separately in expectation.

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

In the unsigned arrays midpoint de Casteljau subdivision uses $\lfloor(a'+b')/2\rfloor$ on adjacent entries, so bounds continue to hold. The verifier retains both children of each initial split, starting with 230 bits and a split in the first variable. On the small-$\eta$ branch the left part undergoes another change $(27,32)$ with 180 bits, followed by splitting in $z^2$, splitting the upper child again in $z^2$, then both of those children in the first variable. On the large-$\eta$ branch the right part is split in $z^2$. The remaining subproblems each use $(c,32)$ with $22\le c\le42$ and 62 bits.

Specifically, the common right shift makes the absolute values strictly less than $2^{62}$ before flooring. The resulting integers lie in $[-2^{62},2^{62}-1]$. Biasing by $2^{62}$ gives unsigned entries between zero and $2^{63}-1$, so every pair sum fits in 64 bits. Right shifting it by one produces exactly the biased floored midpoint. A box passes if all entries exceed the bias. During repeated splits on one axis a whole line already above the bias can be dropped because all its descendants stay above the bias. For every other line both children are tested. If this shortcut fails, the verifier resumes with both full children of the original box. Subdivision choices only affect running time. The large- and small-$\eta$ checks certify respectively 426 leaves of maximum depth 19 and 864 leaves of maximum depth 24.

For multiprecision arrays the program forms exact midpoint numerators and floors only the extracted endpoints after division by the corresponding power of two. Packing adjacent columns into integer fields is exact. If the original absolute values are below $2^b$, adding a bias of $2^b$ and allowing $b+1+n$ bits per field suffices for at most $n$ layers of pairwise additions. The bias is subtracted with the appropriate row sum before flooring. For unsigned machine integers the program floors each midpoint directly.

A further shortcut groups up to 24 active coefficient slices along an omitted axis and checks their coefficientwise minimum as a two-variable Bernstein polynomial. Since the remaining basis functions are nonnegative, this polynomial bounds every slice in its group from below. Strict positivity of all such bounds and of the inactive slices implies strict positivity of their weighted sum because the omitted-axis Bernstein functions form a partition of unity. An inconclusive attempt falls back to subdivision of the original box.

### U6. Lower estimates after longitudinal integration

For each transverse grid point with $\eta>0$, the integral of the smooth expression is exactly

$$
\int\frac{\Phi F(u)}{\epsilon^2}\frac{dk_1}{2\pi}
=H_\Phi F(0)+\sum w\frac{(\xi-\eta)^2}{\xi} h_\xi(p).
$$

Both parts are nonnegative by (U3). We derive lower bounds for them separately. Only the local coefficients in these bounds will be taken to the infinite-volume limit. The limit argument in Section U7 precedes all reductions of the transverse integration measures below.

#### Constant term and transverse increments

Let $P=\eta/2-xy/4$. The coordinate chords in $x,y$ and monotonicity give $F(0)\ge F_L(0,x,y)\ge P F_L(2,0,0)\ge2P\max(0,W_0)$ by (U1).

Write $\widetilde W_0$ for $W_0$ computed with $\widetilde\alpha=4623726/10^7$. On $2<\eta<4$ use the same chord with $2P\max(0,\widetilde W_0)$. For $0<\eta<2$ let $S$ denote $0.68\le v<1$ and $T'$ denote $0.171573\le v<0.68$. Take the positive part of every complete estimate before decreasing an integration measure.

On $T'$ order $x\ge y$ by symmetry. Use the chord in $y$, monotonicity at its upper endpoint and (U1) on the axes. With $w=\eta(1-z^2)/8$ and $z=(x-y)/\eta$, this gives

$$
\begin{aligned}
 F_L(0,x,y)&\ge(1-y/2)F_L(0,x,0)+(y/2)F_L(0,0,2)\\
 &\ge 2P W_0+P C_2\max(0,Y_0)+y\max(0,\widetilde W_0-W_0),\\
 C_2&=(1+|z|)(2-\eta+2w+2w^2).
\end{aligned}
$$

Indeed $F_L(0,x,0)\ge x[W_0+(2-x)\max(0,Y_0)]$ by the increment formula and $F_L(0,0,2)\ge2\max(W_0,\widetilde W_0)$ by the two trials. The formula holds at a zero step by continuity of its right-hand increment. The exact multiplier of $\max(0,Y_0)$ divided by $P$ is

$$
\frac{x(1-y/2)(2-x)}P=(1+|z|)\left(2-\eta+\frac{2w}{1-w}\right).
$$

Here $x(1-y/2)+y=2P$. The difference between the exact $Y_0$ multiplier divided by $P$ and $C_2$ is $2(1+|z|)w^3/(1-w)$. Since $w\le1/4$ and $0\le\partial_\eta w\le1/8$, the function $C_2$ decreases in $\eta$. Thus on each radial bin $[a,b]$ substitute $\eta(a)$, the largest value of $\eta$ on that bin. Since $y/P\ge1-|z|\ge(1-z^2)/2$, the last summand contributes at least $J_{\rm alt}(\widetilde W_0-W_0)$ for any nonnegative lower bound $J_{\rm alt}$ on $\int_{T'}(1-z^2)d\mu/2$.

In $S$ we have $\eta\le32/425<2/25$. On each radial bin with left endpoint $a'$ let $\ell=10^{-6}\lfloor10^6(2-\eta(a'))\rfloor$, with $\eta(v)=(1-v)^2/(2v)$. Thus $19/10\le\ell\le2-\eta$. Increase first $x$, then $y$, holding $u=0$. Each increment from zero in its direction to $t>0$ is at least $t R_t$ since the grid endpoint correction can only decrease the starting value. Now $2-x\ge\ell+y$ and $2-y\ge\ell$. The second step has transverse sum $x$. Applying (U1) at both steps gives
$$
 F_L(0,x,y)\ge x(W_0+\ell Y_0)+xy\max(0,Y_0)+y(W_0+xW_1(x)+\ell(Y_0+xY_1)).
$$
In the second term we used part of the slack in the first step. Since $xy=\eta^2(1-z^2)/4$ this is
$$
 F_L(0,x,y)\ge
 \frac\eta2\left[2W_0+2\ell Y_0+\tfrac12\eta(1-z^2)
  \big(W_1(x)+\ell Y_1+\max(0,Y_0)\big)\right].
$$
Here $W_1(x)$ is the pointwise slope from U4. At this stage we have used no averaged slope.

Here $\ell\ge0$ and $\ell\le2-x,2-y$. Thus use the measure (U4) on $T'$ and multiply it by $\eta/(2P)$ on $S$. This replaces the angular numerator by $1+t$ on $S$ since $(1+t/2+tz^2/2)\eta/(2P)=1+t$.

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

In our integral over $S$, the numerator $1+t/2+(t/2)z^2$ in (U4) is replaced by $1+t$ as explained above. In both regions truncate the positive series $\sum_{j\ge0}\binom{2j}{j}t^{2j}z^{2j}/4^j$ for the reciprocal square root. On a radial bin $[a,b]$ take the last index to be 384 for $b\le0.185$, 96 for $0.185<b\le0.215$ and 24 otherwise. The low-$\eta$ grid in the program begins at $v=171573/10^6$ and includes the boundary $0.68$. We use $I_\pi=3183098861837906715377675/10^{25}$, a lower bound for $1/\pi$ checked by successive partial sums of Machin's alternating series, using 48 terms at $1/5$ and 16 at $1/239$.

In a radial bin $[a,b]$, write $d=b-v$, $e=\eta(b)$, $s=4-e$, and
$$
 e_1=\frac{1-b^2}{2b^2},\qquad e_2=\frac1{2b^3}.
$$
The following two lower polynomials in $d$ have nonnegative coefficients.
$$
 \frac4{(1+v)^2}\ \ge\ \sum_{j=0}^2\frac{4(j+1)d^j}{(1+b)^{j+2}},\qquad
 t(v)\ \ge\ \frac e s+\frac{4e_1}{s^2}d+
 \left(\frac{4e_2}{s^2}+\frac{4e_1^2}{s^3}\right)d^2 .
$$
The first is the binomial expansion. For the second, expand $\eta(v)=(1/v+v-2)/2$ to obtain $\eta(v)-e\ge e_1d+e_2d^2$, then expand $4/(s-(\eta(v)-e))-1$. This argument includes $b=1$.

The recurrence for the reciprocal square root in U6 now operates on triples of coefficients. Keep degrees zero through two at each multiplication and round down on the $10^{-24}$ grid. If the current triple represents a lower polynomial for the term at $j$, two multiplications by the lower polynomial for $t$, followed by multiplication by $(2j+1)/(2j+2)$, give a valid lower polynomial at $j+1$. One multiplication instead supplies the additional numerator terms. These operations only discard nonnegative contributions. The radial grid, angular orders and logarithm enclosures are retained. The final conversion of the triple to powers of $v$ is exact after multiplication by the square of the denominator of $b$. The extra degree is included in the Laurent primitive. The lower bound on $Q$ remains valid because measure reduction precedes expansion in signed monomials.

The verifier bounds its mass from both sides. Scale the **same** reduced measure down to mass exactly $J_0$ and call the result $\mu$. The checks give

$$
 J_0=\frac{1345721480157}{10^{14}},\qquad
 J_{\rm alt}=\frac{1636570841}{2\cdot10^{13}}\le\int_{T'}\frac{1-z^2}2\,d\mu ,
$$

$$
4\mu(S)<J_1=\frac{4391889488927}{10^{14}}
<2\int_S\ell\,d\mu+\int_{T'}C_2(\eta(a),z)\,d\mu+D_* ,
$$

where $a$ denotes the left endpoint of each bin. With
$D_*=\int_S \tfrac12\eta(1-z^2)\,d\mu$ and
$D_Y=\int_S \tfrac12\eta(1-z^2)\ell\,d\mu$, one obtains

$$
 \frac{56109904808}{10^{16}}\le D_*\le\frac{56109904816}{10^{16}},
 \qquad
 \frac{11136153088}{10^{15}}\le D_Y\le\frac{11136153090}{10^{15}} .
$$

For the slope term first apply the positive part to the full lower bound, then decrease the integration measure, then drop the positive part. On $S$ write $d\nu=\eta(1-z^2)d\mu/2$. Since $\ell\le2-\eta\le2-x$,
$$
 \int_S(2-x)\,d\nu\ge D_Y\ge \frac{246}{125}D_*.
$$
The last comparison uses the lower endpoint for $D_Y$ and the upper endpoint for $D_*$ above. The only dependence of $W_1(x)$ on $x$ comes from $c_s(x)=2-x$, whose coefficient $4\alpha^2D_{1,1}$ in the slope is nonnegative. The diagonal remainder uses the same $1/125$ throughout. This gives $\int_S W_1(x)\,d\nu\ge D_*W_1$.
The region $0<\eta<2$ contributes at least

$$
2J_0 W_0+J_{\rm alt}(\widetilde W_0-W_0)+J_1 Y_0+D_*W_1+D_Y Y_1.
$$

For $Y_0\ge0$ the additional $\max(0,Y_0)$ term contributes $D_*Y_0$, so apply the upper estimate on $J_1$ with its extra $D_*$. If $Y_0<0$, the part on $T'$ uses $\max(0,Y_0)=0$ and the lower inequality suffices. Both signs of each slope are allowed.

For $2<\eta<4$ put $z=(x-y)/(4-\eta)$ and $t=(4-\eta)/\eta$. Replacing $x,y$ by $2-x,2-y$ gives the transverse measure $2\,d\eta\,d\rho(z)/(\pi\eta\sqrt{1-t^2z^2})$. With $8P/\eta^2=1/2+t+t^2z^2/2$, the analogue of (U4) uses the large-$\eta$ formula for $Q$ and numerator $1/2+t+t^2z^2/2$. Restrict to $101021/10^6\le v\le171572/10^6$, disjoint from the previous region. Use the same nonnegative series with orders 384 for $a\ge0.165$, 96 for $0.145\le a<0.165$ and 24 otherwise. Evaluate $4/(1+v)^2$ at the right bin endpoint and powers of $t$ at the left since $t$ now increases. Round the recurrence down at scale $10^{22}$. The reduced mass exceeds $J_{\rm high}=14677975151/10^{14}$. The general chord bound with $\max(0,\widetilde W_0)$ therefore gives at least $2J_{\rm high}\widetilde W_0$.

#### Checking the radial integrals

The angular moments are $\int z^{2j}d\rho=\binom{2j}{j}/4^j$. For the weighted lower bound on $T'$ use $C_2(\eta(a'),z)$ on the whole bin because $C_2$ decreases in $\eta$ and $\eta$ decreases in $v$. By the beta integral
$$
\int |z|^{2j+1}\,d\rho=\frac{2\cdot4^j}{\pi(2j+1)\binom{2j}{j}}.
$$

In the odd moments the additional replacement of $1/\pi$ by $I_\pi$ scales the entire nonnegative $|z|$ part of the bin integral by the same factor $\pi I_\pi<1$, even though individual monomial coefficients can have either sign. For $D_*$ subtract the next angular moment to insert $1-z^2$ and multiply by $(1-v)^2/(4v)$. Each radial integral is now a Laurent polynomial integral. The only transcendental term per bin $[a',b']$ uses $\log(b'/a')$. With $h=(b'-a')/(b'+a')<1/10$ this log is $2\sum_{k\text{ odd}}h^k/k$. Put $m=501$ for $h\ge1/500$ and $m=211$ otherwise. For odd $k<m$ floor each term in units of $2^{-1800}$ and allow for every floor and the tail smaller than $3h^m$ in the upper endpoint. Choose endpoints by coefficient sign. Round the resulting bin bounds outwards on a $10^{-16}$ grid before the common $I_\pi/32$ factor. Negative lower estimates of nonnegative contributions may be replaced by zero. To normalize a nonnegative moment, multiply by $J_0$ and divide its lower bound by the upper mass bound and its upper bound by the lower mass bound. For $J_0$ and $J_{\rm high}$ floor the lower masses on a $10^{-14}$ grid and subtract one grid unit. Apply the same rule to the lower gain after normalizing to get $J_1$. For $J_{\rm alt}$ floor the normalized lower estimate on that grid. The enclosures of $D_*,D_Y$ use outward rounding to units of $10^{-16},10^{-15}$ respectively.

#### The increasing longitudinal term

Undoing the tangent normalization in Section U5 yields

$$
(2+\xi)h_\xi
=\frac{Q(v,s,z^2)}{v^{128}}
\frac{2v^2(1+s)}{(1-v)(1+v)^3(1-vs)^2}.
$$

Use each of the intervals $[0.78,0.80],[0.80,0.82],[0.82,0.88],[0.88,0.93],[0.93,1]$ in turn. On the interval $[a,b]$ set $a_0=a$, $w=b-a$, $b_i(v)=B_{258,i}((v-a_0)/w)$, where $B_{n,i}(x)$ now denotes the Bernstein polynomial indexed by degree first, $B_{n,i}(x)=\binom ni x^i(1-x)^{n-i}$. On $a\le v\le b$ compute a coefficientwise lower table $(q_{ijk})$ for $Q$ in the basis $b_i(v)B_{127,j}(s)B_{64,k}(z^2)$. In detail, use the first-axis Bernstein bounds in U5, floor all coefficients after one common right shift $h$ retaining 290 bits, and use both positive unit-interval conversions. At this stage the table of integers must be divided by
$$
4^{128} N_*\, 2^{900-h}
\prod_{n\in\{258,127,64\}}\operatorname{lcm}_{0\le j\le n}\binom nj .
$$

Use disjoint half-open pieces at all shared radial and angular endpoints, assigning a final endpoint to the last piece when needed. This convention also applies to the finite momentum grid. For each fixed radial index $i$ subdivide the angular coordinate $z^2$ by midpoint de Casteljau until **all** degree-$(127,64)$ coefficients on that piece are strictly positive. Floor every midpoint. Each radial basis function is nonnegative, so different rows may use different partitions. The verifier visits both children of every split and fails if a depth-four box is still inconclusive.

On each resulting subinterval write $z^2=(a'+u)/d$ with $0\le u\le1$, $0\le a'\le d-1$ and $d$ a power of two. Use $B_{64,k}(u)$ on this piece and zero outside it. Let $q_{ik}(s)=\sum_j q_{ijk}B_{127,j}(s)$ now use the lower coefficients on this subinterval. Suppress its label in the indices. For each $(i,k)$ retained, choose $t_{ik}$ on a $10^{-8}$ grid in $(0,2]$ satisfying
$$
 q_{ik}(s)((1-s)^2+2t_{ik} s)\ \ge\
 q_{ik}(0)(1+s)(1-a_0s)^2
 \tag{U4a}
$$
by comparing all degree-129 Bernstein coefficients. With out-of-range coefficients set to zero, the left coefficient at $j$, multiplied by $129\cdot128$, is
$$
(129-j)(128-j)q_{i,j,k}
 +2t_{ik} j(129-j)q_{i,j-1,k}+2t_{ik} j(j-1)q_{i,j-2,k}.
$$
The power $s^l$ on the right has Bernstein coefficient $\binom{j}{l}/\binom{129}{l}$. Since $(1-vs)^2\le(1-a_0s)^2$ and $(\xi+t_{ik})/(\xi+2)=((1-s)^2+2t_{ik} s)/(1+s)^2$, (U4a) implies
$$
 h_\xi\ \ge\ \frac{2v^2}{(1-v)(1+v)^3 v^{128}}
 \sum_{i,k}\frac{b_i(v)B_{64,k}(u) q_{ik}(0)}{\xi+t_{ik}}.
$$

The Bernstein coefficients on the left have strictly positive slope in $t_{ik}$ at every $j>0$. Take the maximum of the required ceilings on the grid, with at least one grid unit, then recheck every coefficient exactly. Discard terms with a required grid value above 2. This only drops terms with positive Bernstein coefficients and therefore preserves the lower bound. The sum above extends over retained indices and angular pieces, including their indicators. Here the transverse sum is at most $121/3900$, so $2-p\ge246/125$ and $1-p/4\ge124/125$. The constant slope $W_1$ is valid pointwise throughout these longitudinal integrals. The increasing term of U6 dominates a sum of the corresponding weights times $R_{t_{ik}}(p)$. Use $R_{t_{ik}}\ge0$ and the positive part of (U1) before decreasing the measures. The transverse measure dominates $d\eta\,d\rho/[2\pi(1-\eta/4)]$. Including the previous prefactor and applying the Jacobian gives a lower density against $dv\,d\rho$ of $v^{-128}/[2\pi(1+v)^2(1-\eta/4)]$.

Under $d\rho(z)$, the variable $w=z^2$ has density $dw/[\pi\sqrt{w(1-w)}]$. Relative to the normalized arcsine density $du/[\pi\sqrt{u(1-u)}]$ on $[0,1]$, the restricted measure therefore has density
$$
 R(u)=\sqrt{\frac{u(1-u)}{(a'+u)(d-a'-u)}}.
$$
Use the exact multiplier 1 for $d=1$. For $d>1$, the lower bounds are
$$
 R(u)\ge
 \begin{cases}
 (1-u)/\sqrt d,& a'=0,\\
 u/\sqrt d,& a'=d-1,\\
 4u(1-u)/d,&0<a'<d-1 .
 \end{cases}
$$
The endpoint cases follow by cancellation. In the interior, the denominator inside the square root is at most $d^2/4$ and $2\sqrt{u(1-u)}\ge4u(1-u)$.

Let $W_k=\binom{2k}k\binom{128-2k}{64-k}$. Under the arcsine measure weighted by $B_{64,k}(u)$, the mass equals $W_k/4^{64}$. After normalization this is the beta distribution with parameters $k+1/2,64-k+1/2$. The three lower multipliers after integration are therefore
$$
 \frac{129-2k}{130\sqrt d},\qquad
 \frac{1+2k}{130\sqrt d},\qquad
 \frac{(1+2k)(129-2k)}{65\cdot66\,d}.
$$
The program floors $1/\sqrt d$ to $10^{-8}$ using the integer square root of $\lfloor10^{16}/d\rfloor$, then floors the product of $W_k$ with the appropriate multiplier to an integer. It keeps the denominator $4^{64}$. This yields the angular weights in the otherwise unchanged longitudinal integration. We write $\widehat W_{ik}$ for the resulting integer on each angular piece, including the original $W_k$ when there is no subdivision.

For the radial integrations only, reuse $d=b-v$, $u=1-b$, let $c_j$ be the coefficients through degree 66 of

$$
 \left(1+\frac{(u+d)^2}{8}\right)
 \sum_{j=0}^{64}d^j
 \sum_{l=0}^j\frac{(l+1)\binom{128+j-l}{j-l}}{b^{j-l}(1+b)^l}.
$$

The sum is the positive truncation of $(1-d/b)^{-129}(1-d/(1+b))^{-2}$. The initial factor is at most $(1-\eta/4)^{-1}$. The reduced radial density is therefore
$I_\pi v\sum c_jd^j/(2b^{129}(1+b)^2)$.
The same factor must be accounted for when integrating the signed affine expression. In the earlier calculation of [#415108](https://github.com/lefttosolve2/open-math-agents/pull/415108) the extra summand in the mass $U$ appears without a corresponding change to the first moment $V$. The displayed measure reduction there does not by itself justify dropping a term with unknown sign. The calculation here avoids that inference.

For $A_{ik}=q_{ik}(0)\widehat W_{ik}/4^{64}$, put
$P_{ik}=I_\pi A_{ik}/(2b^{129}(1+b)^2)$ and
$g_j=(b-a)^{j+1}\binom{258}i/((259+j)\binom{258+j}i)$.
The angular factor is the reduced mass just computed, and $g_j$ is the integral of $b_i(v)d^j$ against $dv$. Thus

$$
 U_{ik}=P_{ik}\sum_j c_j(bg_j-g_{j+1}),\qquad
 V_{ik}=\tfrac12P_{ik}\sum_j c_j(u^2g_j+2ug_{j+1}+g_{j+2}),
$$

because $v\eta=(u+d)^2/2$. Accumulate $(U,V,(2-t_{ik})U,(2-t_{ik})V)$ as $(G_0,G_1,YG_0,YG_1)$ across pairs and intervals. Grouping by $i$ with the $A_{ik}$-weighted mean of $2-t_{ik}$ is exact.

The four exact rational values are used without rounding. Their floors in units of $10^{-14}$ are $238556280174,87891690,475715315182,175101126$, respectively. Dropping the positive parts after the measure reduction gives a lower contribution

$$
 G_0W_0+G_1W_1+YG_0Y_0+YG_1Y_1.
$$

### U7. Passing to the infinite lattice

For $\eta\ge\delta>0$ the longitudinal grid mean of $\Phi F_L/\epsilon^2$ differs from the smooth integral by $O_\delta(1/L)$ uniformly. The smooth deficit increases from a nonnegative value to at most $C_L(2+\eta)$ and $\Phi/\epsilon^2$ has uniformly bounded variation for that cutoff, so the grid quadrature error is bounded by the product function's variation divided by $L$. The correction $\eta^2 d$ from the equal eigenvalues costs $O_\delta(1/L)$ as well.

At fixed cutoff use the nonnegative lower bounds in Section U6 before the measure reductions. For the constant term take the positive part of the relevant chord or increment bound times $H_\Phi$. For the increasing part use the longitudinal prefactor times the positive part of (U1) on its stated region. The vanishing error from U4 enters only through $W_0$ and $\widetilde W_0$, with bounded multipliers at the fixed cutoff. It disappears before we remove the cutoff. These functions involve only fixed local coefficients which converge by Section U1, and continuous factors off boundaries of measure zero. Their transverse grid sums consequently converge to integrals. The constant weight $H_\Phi P$ is integrable since $P\le\eta/2$ and $\Phi$ is bounded. For the increasing weight, the radial Jacobian cancels $1/(1-v)$ and the remaining density near $v=1$ is bounded relative to $dv\,d\rho$. We may therefore remove the cutoff and apply the measure reductions.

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
 &+(2J_0-J_{\rm alt}+G_0)W_0+(2J_{\rm high}+J_{\rm alt})\widetilde W_0\\
 &+(J_1+YG_0)Y_0+(G_1+D_*)W_1+(YG_1+D_Y)Y_1.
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
2. Expand the remaining terms of (U5) in the table order $n_0,n_1,v_0,v_1,d^{\rm res}_{1,1},d^{\rm res}_{1,2},d^{\rm res}_{2,2},b_0,b_1,E,t_1,t_2,d^{\rm cross}_{1,1},d^{\rm cross}_{1,2},d^{\rm extra}_{2,2},d^+_{2,2},d^{\rm extra}_{1,2},d^+_{1,2}$ using Sections U2–U4. Each coefficient is affine in $(D_*,D_Y)$. The coefficient of $n_1$ decreases in both variables. Each remaining coefficient depends on at most one. For each table entry take the smaller signed contribution at the lower-lower and upper-upper corners of the enclosing rectangle and floor to a multiple of $10^{-14}$. This gives a pointwise lower estimate. A Walsh transform expands each resulting table in spin products, with common denominator $1024\cdot10^{14}$ since each has at most ten spins. The verifier checks spin-flip symmetry.

   In particular, set $p_0=2J_0-J_{\rm alt}+G_0$, $p_2=2J_{\rm high}+J_{\rm alt}$, $p_w=G_1+D_*$ and $v=-\alpha^2p_0-\widetilde\alpha^2 p_2$. In the table order above the three residual weights are
   $4[v+(246/125)\alpha^2 p_w]$,
   $8(v+\alpha^2p_w)$ and
   $4(v+\alpha^2p_w)$. Each cross or extra table has the same weight as its residual. The weights on $t_1,t_2$ are $-8(v+\alpha^2p_w)$ and $-4(v+\alpha^2p_w)$, respectively. The two unshifted diagonal weights for one and two marks are $-8\alpha^2p_w/125$ and $-4\alpha^2p_w/125$.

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

The contradiction proves $m^+(K)>0$ and hence $K_c\le K<0.22399618$. All upper acceptance checks use integer or rational bounds. Floating-point operations propose the Gram factors.

#### How the Gram factors are proposed

The compact data give the plane, prescribed assignment, up to two commuting row permutations of order two and a list of widths per block. A permutation uses one-based digits for the bit positions in least-significant-first order and a negative sign to complement the spins. For each sign mask $t$ in increasing order apply the product of $I+(-1)^{t_k}P_k$ over the encoded permutations $P_k$ to the coordinate vectors. Retain a nonzero column at the least row index in each orbit and normalize the retained columns. The starting factor columns in these bases use 9,890 integers at scale $2^{20}$, listed in block and mask order. Encode $w$ as $2w$ for $w\ge0$ or $-2w-1$ otherwise, in three little-endian bytes. The byte planes are concatenated, compressed with LZMA and encoded with Base85. Map the decoded columns back to the original basis and concatenate to obtain a starting matrix $U$ per block.

For a block let $I_{ij}$ give the shell orbit of entry $i,j$. Numerical linearization of the orbit sums of $UU^{\mathsf T}$ at the starting factors, with a $10^{-10}$ diagonal regularizer, proposes eight successive corrections $U\gets U+v[I]U$ with a shared vector $v$ indexed by orbits. A projection removes the component changing the common normalized margin in this linearization. Round the resulting factor entries multiplied by $2^{38}$ to obtain the integers in $A$. The products $AA^{\mathsf T}$, their sums by orbit and the final residuals are recomputed by exact arithmetic. The proposal depends on the numerical libraries and may yield different margins. Neither convergence of the iteration nor accuracy of the proposed factors is assumed in the acceptance test.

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
