# Linear solvers: operators, CG, and MINRES

DEC turns differential equations into sparse linear systems. This page covers
the iterative solvers in `mojodec.routines.linalg`:
- conjugate gradients (`cg`) with or without a preconditioner;
- MINRES (`minres`) for symmetric systems that are not positive definite;
- the operator traits both solvers are generic over;
- starting guesses, null spaces of singular systems, and eigenvalue
  estimates from the solvers' Lanczos coefficients.

It also covers how to put a DEC system into the symmetric form these
solvers need.

## Which solver

| System | Solver | Notes |
|---|---|---|
| symmetric positive (semi)definite: Poisson, a Hodge Laplacian, a stiffness matrix | `cg` | the cheapest per step; add `M=` to precondition |
| symmetric indefinite: a mixed formulation's saddle point, a shifted Laplacian | `minres` | takes a `BlockOp` whole |
| rectangular, or a least-squares problem | `lsqr` | |
| symmetric, any of the above, solved often or badly conditioned | `SparseCholesky`, `SparseLDLT` | sparse direct; see [Sparse direct solvers](sparse-direct.md) |
| non-symmetric, or small | `spsolve` | dense pivoted LU; for moderate sizes |

`cg` and `minres` both raise on an operator that is not symmetric (see
[the symmetry check](#the-symmetry-check)).

## DEC systems in symmetric form

The operators DEC builds are symmetric when they are written as a product
$K = d^T \star\, d$ ("stiffness" form), and usually not otherwise. The
Laplacian on k-cochains, `delta(d(.))`, is

$$
\delta d = \star_k^{-1} \, d_k^T \star_{k+1} d_k = \star_k^{-1} K .
$$

$K$ is symmetric. $\star_k^{-1} K$ is not, unless $\star_k$ is a multiple
of the identity: entry $(i, j)$ is $K_{ij} / \star_k[i]$, and entry $(j, i)$
is $K_{ij} / \star_k[j]$. What $\star_k^{-1} K$ is, is **self-adjoint in the
star inner product** $\langle x, y\rangle_\star = x^T \star_k\, y$:

$$
\langle x, \star^{-1} K y \rangle_\star = x^T K y = \langle \star^{-1} K x, y \rangle_\star .
$$

CG needs symmetry in the inner product it computes with. Plain CG uses the
Euclidean one, so it must not be given $\star^{-1} K$. Two equivalent
fixes:

1. **Multiply through by the star.** Solve $K x = \star_k b$ in place of
   $\star_k^{-1} K x = b$. The matrix is now symmetric.
2. **Precondition with the inverse star.** Preconditioned CG on
   $K x = \star_k b$ with $M = \star_k^{-1}$ is exactly CG on
   $\star_k^{-1} K$ in the star inner product. The residual of the
   multiplied system is $R = \star b - K x = \star r$, where
   $r = b - \star^{-1} K x$. So the preconditioned residual is
   $z = M R = r$, and the inner products PCG forms are
   $R^T z = \langle r, r \rangle_\star$ and
   $p^T K p = \langle p, \star^{-1} K p \rangle_\star$.

Both fixes together are what the HodgeDecomposition example does:

```mojo
ref S = sc[0].star
var A = S @ delta(d(sc.get_cochain_basis(0))).v   # K = d0^T star1 d0, symmetric
var b = S @ delta(omega).v                         # star0 (delta omega)
alpha.v = cg(A, b, M=sc[0].star_inv, rtol=1e-8).take_x()
```

PyDEC's driver hands $\star^{-1}K$ to SciPy's `cg`, which does not check
symmetry. MojoDEC refuses it. The symmetric solve gives the same harmonic
space (the largest principal angle between the two is $3 \times 10^{-6}$,
within the solve tolerance).

In the typed layer the symmetric form is the natural one. A stiffness
operator such as `d0.T() @ tc.star[1, PRIMAL]() @ d0` maps primal
0-cochains to dual n-cochains, and is symmetric as a matrix.

## Operators

`molina.operator` defines what a solver needs of a matrix.

```mojo
trait LinearOperator:
    def num_rows(self) -> Int: ...
    def num_cols(self) -> Int: ...
    def apply_into(self, x: RealArray, mut y: RealArray) raises: ...   # y = A x

trait Preconditioner(LinearOperator):
    pass                                         # a promise: symmetric positive definite
```

| Type | `LinearOperator` | `Preconditioner` |
|---|---|---|
| `CSRMatrix` | yes | no |
| `DiagonalOperator` (a Hodge star, `jacobi(A)`) | yes | yes |
| `Identity(n)` | yes | yes |
| `MatrixOp` | yes | no |
| `DiagonalOp` | yes | yes |
| `BlockOp` | yes, block by block, never assembled | no |

`Preconditioner` has no methods of its own. It marks the types whose
values can be symmetric positive definite, and a type takes on that promise
by conforming. A general `CSRMatrix` cannot conform, because nothing about
its type says it is symmetric, so a one-sided Gauss–Seidel sweep or an
arbitrary matrix cannot be passed as `M` by mistake. A `DiagonalOperator`
is always symmetric but can have negative entries (a Hodge star on a mesh
that is not well-centered). The solvers catch that case at run time (see
[breakdown](#stopping-and-breakdown)).

Your own operator only needs the three methods. For example, a product
applied without forming it:

```mojo
struct Stiffness(LinearOperator):
    var d: CSRMatrix                 # d0
    var dt: CSRMatrix                # d0^T, stored once
    var star: DiagonalOperator       # star1

    def __init__(out self, sc: SimplicialComplex) raises:
        self.d = sc[0].d.copy()
        self.dt = sc[0].d.transpose()
        self.star = sc[1].star.copy()

    def num_rows(self) -> Int:
        return self.d.ncols

    def num_cols(self) -> Int:
        return self.d.ncols

    def apply_into(self, x: RealArray, mut y: RealArray) raises:
        var t = self.star @ (self.d @ x)   # two allocations per product
        self.dt.apply_into(t, y)

var res = cg(Stiffness(sc), b, rtol=1e-12)
```

`apply_into(x, y)` overwrites `y`. The solvers call it with the same `y`
every iteration. This one allocates its intermediate vectors; storing the
matrix product once is usually faster anyway, but the pattern applies to
operators that are never stored, such as a matrix-free stencil.

## Conjugate gradients

For symmetric positive definite $A$, the k-th CG iterate minimizes the
energy norm of the error over the Krylov space:

$$
x_k = \operatorname*{arg\,min}_{x \in \mathcal K_k} \| x - x_* \|_A,
\qquad
\mathcal K_k = \operatorname{span}\{ b, A b, \dots, A^{k-1} b \},
$$

with $\|e\|_A^2 = e^T A e$. It needs one product with $A$ per step and three
vectors of storage. The classic bound in terms of the condition number
$\kappa = \lambda_{\max} / \lambda_{\min}$ is

$$
\| x_k - x_* \|_A \le 2 \left( \frac{\sqrt\kappa - 1}{\sqrt\kappa + 1} \right)^k \| x_0 - x_* \|_A .
$$

On a mesh of size $h$, the Laplacian has $\kappa \sim h^{-2}$, so the
iteration count grows like $h^{-1}$: doubling the resolution doubles the
iterations.

**Singular systems.** A Laplacian with Neumann conditions, or on a closed
surface, has the constants in its kernel. CG still converges when the
system is consistent ($b$ orthogonal to the kernel, as for $b = A f$).
Starting from $x_0 = 0$, every iterate lies in the range of $A$, so the
limit is the solution of least norm, in exact arithmetic. To make that
hold in practice, and for right-hand sides that are not consistent, pass
the kernel (see [Null spaces](#null-spaces)).

## Preconditioning

A preconditioner $M \approx A^{-1}$, symmetric positive definite, replaces
the spectrum of $A$ by that of $M^{1/2} A M^{1/2}$. In exact arithmetic,
preconditioned CG is CG on that operator, written so that $M^{1/2}$ is never
formed. Each step costs one product with $A$ and one with $M$.

```mojo
var res = cg(A, b, M=jacobi(A), rtol=1e-10)
```

`jacobi(A)` is the diagonal $\operatorname{diag}(1/|a_{ii}|)$. It undoes
bad scaling between rows, which comes from strongly graded meshes, material
coefficients that differ by orders of magnitude, or mixing units. On
`tests/test_linalg.mojo`'s 1-D Laplacian scaled by a diagonal from 1 to
1000, it brings CG from 173 iterations to 60 (the dimension). Jacobi does
nothing for the $h^{-2}$ growth of $\kappa$, which needs multigrid or an
incomplete factorization. Neither is in MojoDEC yet.

`jacobi` raises if a diagonal entry is zero or not finite. A saddle-point
matrix has zeros on its diagonal, in the constraint block.

**The kinds of a typed preconditioner.** The preconditioner approximates
$A^{-1}$, so it maps the kind of cochain $A$ produces back to the kind $A$
takes. For a stiffness operator from primal 0-cochains to dual n-cochains,
`M` is a `DiagonalOp` from dual n to primal 0:

```mojo
var A = d0.T() @ tc.star[1, PRIMAL]() @ d0          # primal 0 -> dual 2
var J: DiagonalOp[2, 2, DUAL, 0, PRIMAL] = jacobi(A)
var u = cg(A, b, M=J, rtol=1e-12).take_x()          # TypedCochain[2, 0, PRIMAL]
```

A preconditioner of the wrong kinds does not compile.

## MINRES

When $A$ is symmetric but indefinite, $\|e\|_A$ is not a norm and CG can
break down: the step length $r^T r / p^T A p$ divides by a $p^T A p$ that
changes sign. MINRES (Paige and Saunders, 1975) instead minimizes the
residual over the same Krylov space:

$$
x_k = \operatorname*{arg\,min}_{x \in \mathcal K_k} \| b - A x \|_2 .
$$

The method:
1. The Lanczos process builds an orthonormal basis $V_k$ of
   $\mathcal K_k$ with a three-term recurrence,
   $A V_k = V_{k+1} \bar T_k$. Here $\bar T_k$ is $(k+1) \times k$ and
   tridiagonal, and $V_k$'s first column is $b / \beta_1$, with
   $\beta_1 = \|b\|$.
2. Writing $x = V_k y$, the residual norm is
   $\| \beta_1 e_1 - \bar T_k y \|$, a small least-squares problem.
3. That problem is solved by a QR factorization of $\bar T_k$, which grows
   by one Givens rotation per step. The rotation's sine $s_k$ updates the
   residual norm, $\phi_k = s_k \, \phi_{k-1}$, so it is known without
   forming the residual.
4. The solution is updated through short recurrences, so storage is a
   handful of vectors, like CG's, and each step costs one product with $A$.

The residual norm never increases from one step to the next. It is
reported in `residual_norm`, recomputed as $\|b - A x\|$ from the final
$x$ rather than taken from the recurrence.

**Convergence** depends on the eigenvalues on both sides of zero. For a
spectrum in $[-d, -c] \cup [c, d]$, with $\kappa = d / c$,

$$
\frac{\| r_k \|}{\| r_0 \|} \le 2 \left( \frac{\kappa - 1}{\kappa + 1} \right)^{\lfloor k/2 \rfloor},
$$

which behaves like CG with the condition number squared. An indefinite
system takes more iterations than a definite one of the same $\kappa$.

**Singular systems.** On a consistent singular system MINRES converges to
the solution of least norm, as CG does. On an inconsistent one (b has a
component in the kernel), the residual stalls at the least-squares
residual and the iteration runs to `maxiter`. Make the system consistent
first (for a Neumann problem, remove the mean of the right-hand side).

### Saddle points

The mixed formulation of Darcy flow solves for a flux $u$ (primal
1-cochain) and a pressure $p$ (dual 0-cochain) at once:

$$
\begin{bmatrix} -\star_1 & d_1^T \\ d_1 & 0 \end{bmatrix}
\begin{bmatrix} u \\ p \end{bmatrix} =
\begin{bmatrix} f \\ g \end{bmatrix}.
$$

The matrix is symmetric and indefinite: $n_1$ negative eigenvalues from the
$-\star_1$ block, and $n_2$ positive ones from the constraint. It is
non-singular when $\star_1$ is definite and $d_1$ is onto (no dual
0-cochain is in the kernel of $d_1^T$), which holds on a disk. `minres`
takes the `BlockOp` and applies its four blocks to the stacked vector one
at a time, without assembling them:

```mojo
var A = BlockOp(tc.star[1, PRIMAL]().to_matrix_op() * -1.0, d1.T(), d1,
                tc.zero[0, DUAL, 2, PRIMAL]())
var res = minres(A, b, rtol=1e-12)            # b: CochainPair[2, 1, DUAL, 2, PRIMAL]
var x = res^.take_x()                         # CochainPair[2, 1, PRIMAL, 0, DUAL]
```

The whole `BlockOp` must be symmetric: $a_{11}$ and $a_{22}$ symmetric,
and $a_{21} = a_{12}^T$. Scaling one off-diagonal block breaks that, and
`minres` raises. The DarcyFlow example prescribes some unknowns (boundary
fluxes, one pressure). That reduced system is solved by the
`spsolve(..., values=, fixed_first=, fixed_second=)` overload, with
`method=DirectMethod.sparse_ldlt` (see [Sparse direct](sparse-direct.md));
`minres` has no such overload yet.

### Preconditioned MINRES

A MINRES preconditioner must be symmetric positive definite even though
$A$ is not: it defines the norm being minimized, $\|r\|_M = \sqrt{r^T M r}$.
It should approximate $|A|^{-1}$ in size, not in sign. That is why
`jacobi` takes $1/|a_{ii}|$. On the indefinite test matrix (the shifted
Laplacian, scaled by a diagonal from 1 to 100), Jacobi brings MINRES from
159 iterations to 60.

With `M=`, the stopping test is in the M-norm:
$\|r\|_M \le \max(\texttt{rtol} \cdot \|b\|_M, \texttt{atol})$. Preconditioned
CG keeps the Euclidean test.

### Block preconditioners for saddle points

For a saddle point, a good preconditioner is block-diagonal, with one
block per unknown. `BlockDiagonal(P1, P2)` combines any two
preconditioners into one for the 2 × 2 system. It applies `P1` to the
first `P1.num_rows()` entries and `P2` to the rest, and it is symmetric
positive definite when both blocks are.

Which blocks? For the mixed Hodge Laplacian (see
[Convergence](convergence.md)),

$$
\begin{pmatrix} -M_{k-1} & B^T \\ B & A \end{pmatrix}, \qquad B = M_k
d_{k-1}, \quad A = d_k^T M_{k+1} d_k ,
$$

Arnold, Falk, and Winther showed that preconditioning each unknown by the
inverse of its natural norm keeps MINRES's iteration count bounded
independently of the mesh. The natural norms are $M_{k-1} + d^T M_k d$ for
$\sigma$ and $M_k + d^T M_{k+1} d$ for $u$. Measured on the 1-form problem
on Kuhn grids of 4, 8, and 16 cells per side:

| preconditioner | iterations |
|---|---|
| `jacobi(K)` | 79, 205, 424 |
| diagonal blocks: $\mathrm{diag}(M_{k-1})^{-1}$ and the diagonal of $A + B\,\mathrm{diag}(M_{k-1})^{-1} B^T$ | about the same as Jacobi |
| `BlockDiagonal(DenseCholesky(M0 + d0^T M1 d0), DenseCholesky(M1 + A))` | 7, 7, 7 |

```mojo
var P = BlockDiagonal(
    DenseCholesky(M0 + sc[0].d.transpose() @ B),   # sigma's H(grad) norm
    DenseCholesky(M1 + A),                         # u's H(curl) norm
)
var res = minres(K, b, M=P, rtol=1e-10)            # 7 iterations
```

`DenseCholesky(A)` factors a symmetric positive definite matrix densely
and applies $A^{-1}$ exactly. That costs $n^3/3$ operations and $n^2$
storage, so it only suits a few thousand unknowns. `SparseCholesky(A)`
(see [Sparse direct solvers](sparse-direct.md)) is the same exact inverse
for sparse matrices, practical in 2D at a hundred thousand unknowns. It shows what the
ideal preconditioner achieves. A scalable one replaces each exact inverse
by something spectrally equivalent at linear cost, which for the $H(\mathrm{curl})$
and $H(\mathrm{div})$ blocks means multigrid with smoothers that respect
the kernel of $d$ (Hiptmair; Arnold, Falk, and Winther). On refined
meshes, `GeometricMultigrid` is that (see
[Geometric multigrid](geometric-multigrid.md)): with a V-cycle per block,
MINRES takes 26 to 30 iterations from 289 to 66,049 unknowns. On other
meshes, use `SmoothedAggregation` for the $H(\mathrm{grad})$ block and
[`auxiliary_space`](auxiliary-space.md) for the others.

Diagonal approximations do not help. They miss the $d^T M d$ part, which
dominates as $h \to 0$. An inner iterative solve is no substitute for the
exact block either: CG to a tolerance is not a fixed linear operator, and
MINRES needs one.

## Starting guesses

Both solvers start from `x0=` when given, zero otherwise:

```mojo
var res = cg(A, b, M=jacobi(A), rtol=1e-10, x0=previous.copy())
```

The stopping test stays relative to $\|b\|$, not to the starting residual,
so a good guess only saves iterations; it never loosens the answer. A guess
that already passes the test returns at once with 0 iterations and `x`
equal to the guess. A zero right-hand side (or one entirely in the
`nullspace`, to rounding) returns `x = 0` whatever the guess, as SciPy's
`cg` does: no relative tolerance can be met otherwise, and zero is the
solution of least norm.

What a guess saves depends on what its error contains. CG removes error
components roughly in order of eigenvalue, smooth (small-eigenvalue)
components last. A rough solve to `rtol=1e-3` has mostly smooth error
left, so it saves only part of the work. On a 30 × 30 grid Laplacian,
solving to `1e-10` takes 101 steps from zero and 88 from a 13-step rough
solve (`tests/test_linalg.mojo`, `test_starting_guess`). On the 1-D Laplacian,
whose $n$ distinct eigenvalues make CG take exactly $n$ steps, it saves
nothing. The solution of a nearby problem, such as the previous time step,
is a better guess.

## Null spaces

A symmetric $A$ with a kernel $N$ (constants for a Neumann or
closed-surface Laplacian; harmonic forms for a Hodge Laplacian) maps onto
$N^\perp$, so $A x = b$ has a solution only when $b \perp N$. Then it has
a whole affine space of them, $x + N$. The solvers' iterates stay in
$N^\perp$ only in exact arithmetic. A preconditioner that is not
constant on $N$ reintroduces kernel components at every step, and rounding
lets them grow. Pass the kernel and the solvers keep it out:

```mojo
var ns = NullSpace.constants(A.num_rows())      # a connected mesh
var res = cg(A, b, M=jacobi(A), rtol=1e-10, nullspace=ns)
```

With an orthonormal basis $Q$ of $N$ and the projector
$P = I - Q Q^T$, the solvers:
1. replace $b$ by $P b$, which makes an inconsistent system consistent: its
   solution is the **least-squares** solution;
2. replace the starting guess by $P x_0$;
3. apply $P$ after every application of the preconditioner (CG's
   $z = P M r$, MINRES's next Lanczos vector).

Since $A$ is symmetric, $A$ commutes with $P$, so this is CG (or MINRES)
on $A$ restricted to $N^\perp$ with the preconditioner $P M P$, which is
positive definite there. All iterates are orthogonal to $N$, and the limit
is the least-squares solution of **least Euclidean norm**: for the Neumann
path in `test_nullspace`, $f$ minus its mean, from any guess and with or
without Jacobi.

`NullSpace(vectors)` orthonormalizes any basis by modified Gram–Schmidt,
twice. For example, `harmonic_basis`'s forms are not orthogonal. It
raises on dependent vectors, on vectors of different lengths, and on an
empty list. The solvers check that the basis fits $A$. Each $q$ must
satisfy $\|A q\| \le \sqrt{\varepsilon}\,\|A\|$, with $\|A\|$
estimated from the symmetry probes. This catches the kernel of the wrong
operator. Vectors computed by an iterative solve still pass.

What the residual measures: with a null space, `residual_norm` is
$\|P b - A x\|$, the residual of the consistent part. The part of $b$ in
$N$ cannot be matched by any $x$, and is not counted.

The null space is Euclidean. For a typed operator, such as a stiffness
matrix from primal 0-cochains to dual n-cochains, the same vectors serve
the input and output kinds, because the matrix is symmetric. For a
Hodge Laplacian on 1-forms the kernel is the harmonic forms, and its
dimension is the first Betti number. On a flat 2-torus, in stiffness form,
`harmonic_basis`'s forms are harmonic in the same diagonal star:

```mojo
ref d0 = sc[0].d
ref d1 = sc[1].d
var g = sc[1].star @ d0
var K = d1.transpose() @ (sc[2].star @ d1) + g @ (sc[0].star_inv @ g.transpose())
var H = harmonic_basis(sc, 1)                # 2 forms
var vectors = List[RealArray]()
for ref h in H:
    vectors.append(h.v.copy())
var res = minres(K, b, rtol=1e-10, nullspace=NullSpace(vectors))
```

Without the null space, MINRES stalls on a `b` with a harmonic part. With
it, MINRES and CG converge to the least-squares solution orthogonal to the
harmonic forms (`tests/test_cohomology.mojo`,
`test_harmonic_forms_as_null_space`).

## Ritz values and eigenvalue estimates

CG is the Lanczos process in disguise. Its step lengths $\alpha_j$ and
ratios $\beta_j = r_{j+1}^T z_{j+1} / r_j^T z_j$ define a symmetric
tridiagonal matrix $T_k$, with

$$
(T_k)_{jj} = \frac{1}{\alpha_j} + \frac{\beta_{j-1}}{\alpha_{j-1}}, \qquad
(T_k)_{j,j+1} = \frac{\sqrt{\beta_j}}{\alpha_j},
$$

which is the matrix of $M^{1/2} A M^{1/2}$ in the Lanczos basis of the
Krylov space. Its eigenvalues, the **Ritz values**, lie inside the
spectrum of $M A$ and approach its ends first. MINRES runs the Lanczos
process directly: its $\alpha$s and $\beta$s are $T_k$'s entries, and its
Ritz values have both signs for an indefinite $A$. `ritz=True` returns them
in `res.ritz_values`, ascending, for one extra $O(k^2)$ tridiagonal
eigenvalue solve (`dense.tridiagonal_eigenvalues`) at the end.

`eigenvalue_range` packages the common use, the top of the spectrum of a
preconditioned operator. It runs 10 CG steps on a fixed pseudorandom
right-hand side and returns the extreme Ritz values:

```mojo
var lam = eigenvalue_range(A, M=jacobi(A))
var top = 1.1 * lam.highest                 # a bound with a margin
```

Both values are inner bounds: `lowest` $\ge \lambda_{\min}$ and
`highest` $\le \lambda_{\max}$. `highest` converges fast: within a few
percent after 10 steps on the 200-point Laplacian. `lowest` converges
slowly and is usually far above $\lambda_{\min}$. Multiply `highest` by a
margin where an upper bound is needed. Chebyshev smoothers, for example,
target $[0.1, 1.1] \cdot \lambda_{\max}$. The right-hand side is the same
every call, so the estimate is reproducible. Pass `nullspace=` to leave a
kernel's zero eigenvalues out. `steps` is capped at $n - \dim N$, the
largest Krylov space there is.

## Stopping and breakdown

| | `cg` | `minres` | `minres` with `M=` |
|---|---|---|---|
| stops when | $\|r\| \le \max(\texttt{rtol}\,\|b\|, \texttt{atol})$ | the same, from the recurrence | $\|r\|_M \le \max(\texttt{rtol}\,\|b\|_M, \texttt{atol})$ |
| `residual_norm` | from the recurrence | $\|b - A x\|$, recomputed | $\|b - A x\|$, recomputed |
| `maxiter` default | $10 n$ | $10 n$ | $10 n$ |

The result's `stop` says why the iteration ended:

- `StopReason.converged`: the test passed.
- `StopReason.max_iter`: the limit came first. The `x` is the last iterate.
- `StopReason.breakdown`: the iteration cannot go on.
  - In `cg`, $p^T A p \le 0$: $A$ is not positive definite on the Krylov
    space. A stiffness matrix with a negative Hodge-star entry (a mesh that
    is not well-centered) can do this; use `minres`.
  - In either solver, $r^T M r < 0$: the preconditioner is not positive
    definite.
  - Any NaN reports a breakdown too, rather than running to `maxiter`.

Always check `res.converged()` (or `res.stop`) before trusting `x`.

## The symmetry check

Before iterating, `cg` and `minres` apply $A$ to two fixed pseudorandom
vectors $u$ and $w$ with entries in $[-1, 1)$, and raise unless

$$
| u^T A w - w^T A u | \le 10^{-8} \left( \|u\| \|A w\| + \|w\| \|A u\| \right).
$$

The left side is $u^T (A - A^T) w$. For a non-symmetric $A$ it vanishes
only for $(u, w)$ on a set of measure zero, so the check is reliable while
costing two products. The tolerance passes matrices that are symmetric up
to rounding, such as `B.T() @ S @ B` assembled in floating point, by a wide
margin. A NaN in either product passes the check and is reported as a
breakdown.

The message gives both values:

```
cg: the operator is not symmetric (u^T A w = -484.22, w^T A u = -400.53)
```

## Pitfalls

- **`delta(d(.))` is not symmetric.** Multiply by the star, or use the
  star inner product through `M=` (see above).
- **Shapes.** A stiffness operator from primal 0 to dual n is square, but
  an operator between different degrees (`d0`, for example) is not. Use
  `lsqr` for those.
- **Negative stars.** On a mesh that is not well-centered, some
  $\star_1$ entries are negative. Then $d^T \star d$ can be indefinite,
  `cg` can break down, and an inverse star is no longer a valid
  preconditioner.
- **`rtol` is relative to $\|b\|$.** For a right-hand side that is mostly
  cancellation, pass `atol` too.
- **Reproducibility.** Without `M=`, both solvers run with `Identity`,
  and `cg` produces exactly the iterates it did before preconditioning
  existed. Likewise, without `x0`, `nullspace`, and `ritz`, the iterates
  are bit for bit those from before those options.
- **A null space with Dirichlet conditions.** Fixing values removes the
  kernel: a Laplacian with Dirichlet rows is nonsingular, and passing the
  constants as its null space raises.

## Tests to read

- `tests/test_linalg.mojo`:
  - `test_pcg`: Jacobi on a badly scaled Laplacian; Identity giving
    exactly the plain iterates; a `DiagonalOperator` as `A`.
  - `test_minres_indefinite`: a shifted Laplacian, where `cg` breaks
    down; monotone residuals.
  - `test_minres_singular_consistent`: the least-norm solution.
  - `test_preconditioned_minres`.
  - `test_dense_cholesky_and_block_diagonal`: `DenseCholesky` applies
    $A^{-1}$ and makes CG converge in one step; `BlockDiagonal` applies
    each block to its half.
  - `test_solver_input_checks`: non-symmetric operators, indefinite
    preconditioners, `jacobi`'s errors.
  - `test_starting_guess`: an exact guess takes 0 steps, a rough one
    fewer; wrong lengths refused.
  - `test_nullspace`: the least-squares solution of least norm for an
    inconsistent Neumann problem, by both solvers, from a guess, with
    and without Jacobi; orthonormalization; the errors.
  - `test_ritz_values`: Ritz values inside the spectrum of the 1-D
    Laplacian, `eigenvalue_range` against the closed form, MINRES's of
    both signs.
- `tests/test_typed.mojo`, `test_solvers`: typed `cg` and `minres` with a
  `jacobi` preconditioner of the right kinds, and with `x0`, `nullspace`,
  and `ritz` on a stiffness matrix with constants in its kernel.
- `tests/test_typed_block.mojo`, `test_minres_on_blocks`: the Darcy
  saddle point against `spsolve`, and a non-symmetric block operator
  refused.
- `tests/test_convergence.mojo`, `test_mixed_block_preconditioner`:
  bounded iterations with the block preconditioner, growing ones with
  Jacobi.
