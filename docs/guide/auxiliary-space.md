# Auxiliary-space preconditioning for k-forms

`auxiliary_space(A, sc, k, mass=...)` preconditions a symmetric positive
definite operator on Whitney $k$-forms, $0 < k < n$, such as

$$
A = \alpha M_k + d_k^T M_{k+1} d_k ,
$$

on any mesh. [Geometric multigrid](geometric-multigrid.md) needs a mesh made
by `refine`; this needs only the mesh itself, from a generator such as Gmsh.
For edges ($k = 1$, $H(\mathrm{curl})$) the method is known as AMS, and for the
faces of tetrahedra ($k = 2$, $H(\mathrm{div})$) as ADS. Here it is one
function, for every degree in every dimension.

```mojo
var sc = SimplicialComplex(read_gmsh("part.msh").reorder_vertices().mesh())
var M1 = whitney_innerproduct(sc, 1)
var A = M1 + sc[1].d.transpose() @ whitney_innerproduct(sc, 2) @ sc[1].d
var P = auxiliary_space(A, sc, 1, mass=M1)
var res = cg(A, b, M=P, rtol=1e-8)               # 13 iterations
```

## The idea

A point smoother leaves two kinds of error on $k$-forms: smooth ones, as for
functions, and forms $d p$, on which $A$ is only the mass term, however
oscillatory they are. Algebraic multigrid finds neither, because it is built
for functions: `SmoothedAggregation` takes 134 to 975 iterations on
$H(\mathrm{curl})$ as the mesh is refined.

Hiptmair and Xu's method hands both to spaces of functions, where algebraic
multigrid does work. Every Whitney $k$-form splits stably as

$$
u = v + \Pi_k z + d_{k-1} p ,
$$

with $v$ small and oscillatory, $z$ a $k$-form with continuous piecewise
linear components, and $p$ a $(k-1)$-form. The smoother handles $v$. The
components of $z$ are functions given by their values at the vertices. For
$k = 1$, so is $p$; for $k > 1$, $p$ is split in the same way, and the part
$d d q = 0$ drops out.

**The nodal interpolation** $\Pi_k$ is the de Rham map of forms
$f\,dx^I$ with $f$ piecewise linear. The integral over a $k$-simplex $\sigma$
is the mean of $f$ at its vertices times that of $dx^I$, so

$$
(\Pi_k^I)_{\sigma, v} = \frac{1}{k+1} \int_\sigma dx^I ,
\qquad v \in \sigma .
$$

`nodal_interpolation(sc, k)` returns one such matrix per component. For
$k = 0$ it is the identity.

**One application** of the preconditioner starts from zero, and each step
uses the residual that the ones before it left:

1. smooth, with $A$;
2. for $k > 1$, smooth on the forms $d p$, with $d^T M d$, where $M$ is the
   mass term;
3. correct in the span of `harmonic`, if given (below);
4. correct in the range of each $\Pi_k^I$, by one `SmoothedAggregation`
   V-cycle for $\Pi^T A\, \Pi$;
5. correct in the range of $d_{k-1}$: for $k = 1$ by a V-cycle for
   $d^T M d$, a scalar Laplacian; for $k > 1$ by one for each
   $(d\,\Pi_{k-1}^J)^T M\, (d\,\Pi_{k-1}^J)$;
6. the same in reverse, so that the whole is symmetric, as CG needs.

The parts that don't depend on forms are molina's `SubspaceCorrection` and
`Subspace`, which take any matrices $P$ whose ranges hold the errors that the
smoother leaves.

## The mass term

`mass` is the part of $A$ without derivatives, with its factor. It is an
argument of its own because on the forms $d p$ it is all there is. Computing
$d^T A d$ instead would subtract large numbers that should cancel, and with
$\alpha = 10^{-9}$ their rounding errors are larger than what is left.

If $A$ has no such part, as in magnetostatics, say so with a matrix that has
no entries:

```mojo
var K = sc[1].d.transpose() @ M2 @ sc[1].d
var P = auxiliary_space(K, sc, 1, mass=CSRMatrix(K.nrows, K.nrows))
var res = cg(K, b, M=P, rtol=1e-8)               # b in the range of K
```

`K` is singular, and the solution is determined up to forms $d p$ (and
harmonic ones). CG finds one if $b$ is in the range of `K`. Rounding errors
collect in the kernel, so don't ask for more than about `rtol=1e-10`.

## Boundary conditions

With unknowns only on the simplices off a part of the boundary, pass that part
as `fixed`, with the matrices restricted to the others:

```mojo
var walls = sc.boundary_cells()                  # tangential trace zero
var free = sc.interior_cells()[1].indices()
var P = auxiliary_space(
    A.select(free, free), sc, 1, mass=M1.select(free, free), fixed=walls^
)
```

Any `CellSet` that contains the faces of its cells will do, such as
`sc.closure(...)` of a Gmsh group.

## Holes and tunnels

On a domain with holes, some closed $k$-forms are not $d$ of anything: one per
class of cohomology, $b_k$ in all. None of the corrections reaches them, so
each leaves one eigenvalue of the preconditioned operator proportional to
$\alpha$, with all the others in a fixed interval. CG deals with a few such
eigenvalues by itself, at some iterations each. With small $\alpha$ it pays to
give it the forms:

```mojo
var P = auxiliary_space(
    A, sc, 1, mass=M1 * alpha, harmonic=harmonic_basis(sc, 1)
)
```

| mesh | $b_1$ | $\alpha$ | Jacobi | without `harmonic` | with it |
|---|---|---|---|---|---|
| block with a tunnel, 6,122 edges | 1 | 1 | 1212 | 12 | 10 |
| | | $10^{-3}$ | 3276 | 16 | 12 |
| | | $10^{-9}$ | 9078 | 25 | 13 |
| plate with 2 holes, 26,506 edges | 2 | $10^{-6}$ | 23919 | 28 | 11 |

The integer cocycles of `cohomology_basis` are quicker to find, but helped
less: 20 iterations in the third row, and 18 in the last. With `fixed`, pass
the forms relative to it, `harmonic_basis(sc, k, fixed)`: on the faces of the
block with its whole boundary fixed, they take 52 iterations to 16 at
$\alpha = 10^{-9}$.

## Measured

One thread, release build, CG to $10^{-8}$, $\alpha = 1$, meshes from Gmsh: a
unit cube with a cylindrical tunnel, graded about 1:5 toward its side, and a
unit square with two round holes, graded about 1:10. Times are the best of 3, on a
Ryzen 7 9800X3D that other programs were using too.

| problem | unknowns | Jacobi-CG | auxiliary space, setup + solve | `SparseCholesky` |
|---|---|---|---|---|
| 3D $H(\mathrm{curl})$ | 6,122 | 1212 it, 54 ms | 12 it, 8 + 9 ms | 17 ms |
| | 39,435 | 2768 it, 975 ms | 12 it, 59 + 102 ms | 519 ms |
| | 112,510 | 4155 it, 4.01 s | 13 it, 145 + 271 ms | 6.04 s |
| 3D $H(\mathrm{div})$ | 9,365 | 1341 it, 57 ms | 9 it, 20 + 19 ms | 12 ms |
| | 63,609 | 3245 it, 755 ms | 9 it, 107 + 96 ms | 215 ms |
| | 184,897 | 5209 it, 3.40 s | 9 it, 300 + 298 ms | 1.71 s |
| 2D $H(\mathrm{curl})$ | 6,757 | 2831 it, 43 ms | 13 it, 5 + 6 ms | 3 ms |
| | 26,506 | 5880 it, 374 ms | 14 it, 16 + 31 ms | 15 ms |
| | 105,511 | 12984 it, 3.73 s | 14 it, 70 + 126 ms | 72 ms |

**In 2D, factor instead**, if the factor fits: `SparseCholesky` is faster at
all these sizes. In 3D its fill grows (42 times the entries of $A$ in the third
row), and the two break even near 6,000 edges, or 60,000 faces.

**On refined meshes**, `GeometricMultigrid` takes about as many iterations, or
a few less, but a longer setup. On Kuhn grids refined
to the sizes below, one thread, one run each:

| problem | unknowns | `GeometricMultigrid`, setup + solve | auxiliary space, setup + solve |
|---|---|---|---|
| 2D $H(\mathrm{curl})$ | 49,408 | 9 it, 76 + 39 ms | 11 it, 37 + 66 ms |
| 3D $H(\mathrm{curl})$ | 102,024 | 10 it, 271 + 192 ms | 10 it, 137 + 145 ms |
| 3D $H(\mathrm{div})$ | 169,344 | 7 it, 402 + 409 ms | 9 it, 207 + 296 ms |

## Jumping coefficients

With materials, the operator is $A = M_k^b + d^T M_{k+1}^a d$, where the mass
matrices are weighted by coefficients $a$ and $b$ that are constant on each
element (see [Coefficients](derham-and-whitney.md#coefficients)):

```mojo
var M = whitney_innerproduct(sc, 1, b)            # b, a: a value per element
var A = M + sc[1].d.transpose() @ whitney_innerproduct(sc, 2, a) @ sc[1].d
var P = auxiliary_space(A, sc, 1, mass=M)
```

The corrections are formed from `A` and `mass`, so they see the coefficients.

CG iterations to $10^{-8}$ on an unstructured cube, with coefficients 1 but in a
ball, where one or both have the factor given; on a mesh and its refinement:

| in the ball | edges: 10,997, 81,832 | faces: 17,244, 133,824 |
|---|---|---|
| no jump | 10, 11 | 9, 9 |
| $a \times 10^4$ | 14, 18 | 11, 13 |
| $a \times 10^{-4}$ | 21, 23 | 21, 23 |
| $a \times 10^{-8}$ | 23, 30 | 23, 29 |
| $b \times 10^4$ | 12, 12 | 13, 17 |
| $b \times 10^{-4}$ | 10, 11 | 14, 19 |
| $b \times 10^{-8}$ | 14, 13 | 15, 19 |
| $a, b \times 10^4$ | 14, 18 | 14, 18 |

Refined once more, to 629,984 edges, the first three rows take 14, 20, and 21.
On the coarser mesh, Jacobi takes from 600 to over 20,000. Many materials are
no harder: with a random one of nine in each block of a $4 \times 4 \times 4$
division of a cube, and $a$ from 1 to $10^4$, it is 16 iterations from 4,184
edges to 238,688.

**The mesh must resolve the materials.** With $a$ random in every single
element, the nodal functions can't follow it, and the counts grow with the
contrast: 19 iterations on the 10,997 edges for $a$ from 1 to $10^2$, 88 to
$10^4$, and over 2,000 to $10^8$ (faces: 24, 157, over 2,000). Changes in $b$ from
element to element matter less: 9, 11, and 17 (faces: 19, 63, 83).

**The ratio $a / b$ within a material** is limited by double precision, with any
solver: `A` holds their sum, in which $b$ drowns. Where the ratio is $10^8$, the
solution was within $10^{-5}$ of a direct one in the energy norm. At $10^{12}$
the two differed by 3 to 29%, though CG reported convergence, and beyond that
CG or the factorization broke down.

## The mixed Hodge Laplacian

In the block preconditioner for mixed problems (see
[Linear solvers](linear-solvers.md#block-preconditioners-for-saddle-points)),
it takes the place of the exact blocks on a mesh without a hierarchy:

```mojo
var P = BlockDiagonal(
    SmoothedAggregation(M0 + d0.transpose() @ M1 @ d0),
    auxiliary_space(M1 + d1.transpose() @ M2 @ d1, sc, 1, mass=M1),
)
var res = minres(K, b, M=P, rtol=1e-10)
```

On an unstructured cube and two refinements of it, MINRES takes 20, 36, and 52
iterations for 2,091, 14,381, and 106,041 unknowns. The count is not constant:
algebraic multigrid gets a little worse with each level it adds, and MINRES
shows it twice over. Exact blocks take 7.

## Pitfalls

- **`0 < k < n` only.** Use `SmoothedAggregation` for $k = 0$, and `jacobi`
  for $k = n$, where $A$ is a mass matrix.
- **`mass` must be the mass term in `A`,** factor included. With another one
  the result is still a valid preconditioner, but a worse one.
- **Coefficients that change from element to element** by large factors, and
  very large ratios of the two coefficients: see
  [Jumping coefficients](#jumping-coefficients).
- **Numbering.** The V-cycles aggregate vertices in order; call
  `reorder_vertices` on a mesh numbered at random.
- **Serial setup.** Forming the products and the hierarchies runs on one
  thread. The products with `A` run on every core for large matrices: 170 ms
  instead of 271 for the 13 iterations above.

## The API

```mojo
var P = auxiliary_space(
    A, sc, k,
    mass=M,                               # with its factor; no default
    fixed=None,                           # Optional[CellSet]
    harmonic=List[Cochain](),             # closed forms, one per class
    relaxation=Relaxation.chebyshev,      # or .gauss_seidel
    degree=2,                             # of the Chebyshev smoothers
)                                         # a molina SubspaceCorrection
P.apply_into(r, z)
var Pi = nodal_interpolation(sc, k)       # List[CSRMatrix], one per dx^I
```

## Tests to read

- `tests/test_auxiliary.mojo`:
    - `test_nodal_interpolation_is_the_derham_map`: against `derham_map`, in
      the plane, in space, and on a surface;
    - `test_iterations_do_not_grow_with_the_mesh`: edges and faces of an
      unstructured cube;
    - `test_every_dimension`: 2D, a sphere, and 4D;
    - `test_small_mass_and_zero_trace`: $\alpha$ from $10^{-9}$ to $10^3$, with
      nothing, one side, or the whole boundary fixed;
    - `test_harmonic_forms_of_a_tunnel`: the one small eigenvalue;
    - `test_jumping_coefficients`: a ball of another material;
    - `test_without_a_mass_term`;
    - `test_symmetric_positive_definite`;
    - `test_mixed_hodge_laplacian_block_preconditioner`;
    - `test_vertices_without_elements`;
    - `test_errors`.
- `tests/test_properties_robust.mojo`,
  `test_auxiliary_space_is_a_valid_preconditioner`: random grids with their
  vertices moved, any degree, weight, fixed part, and smoother.

## References

- R. Hiptmair, J. Xu, "Nodal auxiliary space preconditioning in H(curl) and
  H(div) spaces", SIAM J. Numer. Anal. 45(6), 2483–2509, 2007.
- J. Xu, "Iterative methods by space decomposition and subspace correction",
  SIAM Review 34(4), 581–613, 1992.
- T. V. Kolev, P. S. Vassilevski, "Parallel auxiliary space AMG for H(curl)
  problems", J. Comput. Math. 27(5), 604–623, 2009.
- T. V. Kolev, P. S. Vassilevski, "Parallel auxiliary space AMG solver for
  H(div) problems", SIAM J. Sci. Comput. 34(6), A3079–A3098, 2012.
