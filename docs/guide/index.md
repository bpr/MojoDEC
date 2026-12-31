# User guide

Topics that go beyond the API reference: the mathematics behind a feature,
how to use it, and what can go wrong.

- **[Arrays](arrays.md)**: `RealArray` for reals, `IntArray` and
  `IArray[dtype]` for integers and file I/O; layout, checked and flat
  access, building, reading and writing any dtype, and seeded random
  arrays.
- **[Orientation and pseudomanifolds](orientation.md)**: what a coherent
  orientation is, why DEC's dual operators need it, what the
  `SimplicialComplex` constructor checks, and fixing a mesh with
  `orient_coherently`.
- **[Homology](homology.md)**: Betti numbers of complexes, subcomplexes,
  and pairs; what they say about harmonic forms; rational coefficients
  and how the ranks are computed; homology manifolds and
  `non_manifold_cells`.
- **[Cohomology bases and harmonic forms](cohomology.md)**: integer
  cocycles and dual cycles by exact elimination (`cohomology_basis`),
  periods, and a harmonic basis with period 1 around each hole
  (`harmonic_basis`) in the Hodge star or the Whitney inner product;
  relative to the boundary, the harmonic forms with Dirichlet conditions.
- **[Kuhn grids and flat tori](kuhn-grids-and-tori.md)**: boxes and
  flat tori in any dimension, why the torus in R^(2d) is exactly flat,
  the circumcentric dual being the dual cube grid, the Whitney stiffness
  equal to finite differences, and closed-form spectra.
- **[Quadrature](quadrature.md)**: Grundmann–Möller rules on simplices
  of any dimension and odd degree, their negative weights and the degree
  limit, and integrating functions over the simplices of a mesh.
- **[The de Rham map and Whitney forms](derham-and-whitney.md)**: forms
  as component lists, integrating a form into a cochain (`derham_map`),
  evaluating a cochain's Whitney form (`whitney_form`), the L²
  projection (`l2_projection`, `whitney_load`, `l2_error`), mass matrices
  with material coefficients, orientation, and why `R d = d R`, `R W = id`, and `d W = W d`.
- **[Uniform refinement and prolongation](refinement.md)**: Freudenthal
  subdivision into 2^n children in any dimension, why the vertex
  numbering keeps the shapes bounded, the exact prolongation
  `P = R_fine W_coarse` of k-cochains, and two-level error estimates.
- **[Convergence](convergence.md)**: the rates Whitney forms reach (and
  why), measured for projection, interpolation, and Poisson's equation in
  1–3D, and what the convergence tests assert.
- **[Linear solvers](linear-solvers.md)**: putting DEC systems in
  symmetric form, the `LinearOperator` and `Preconditioner` traits,
  conjugate gradients and preconditioning, MINRES for saddle points,
  starting guesses, null spaces of singular systems, Ritz values and
  eigenvalue estimates, stopping tests, and the symmetry check.
- **[Sparse direct solvers](sparse-direct.md)**: `SparseCholesky` and
  `SparseLDLT` (`P A P^T = L D L^T`), the AMD ordering and why it puts
  zero diagonals last (saddle points factor without pivoting), the
  elimination tree, supernodes, regularization with refinement, inertia,
  and when a direct solve beats CG.
- **[Algebraic multigrid](multigrid.md)**: `SmoothedAggregation`, a
  V-cycle preconditioner built from the matrix alone (amgcl's aggregation
  and smoothed prolongation, Chebyshev or Gauss–Seidel smoothing), with
  CG iterations that stay near 10 as meshes grow.
- **[Geometric multigrid](geometric-multigrid.md)**: `GeometricMultigrid`
  on a `refine` hierarchy, with Arnold–Falk–Winther's vertex-star
  smoother, for $H(\mathrm{grad})$, $H(\mathrm{curl})$, and
  $H(\mathrm{div})$ operators of every degree, and as the scalable block
  of the mixed Hodge Laplacian's preconditioner.
- **[Auxiliary-space preconditioning](auxiliary-space.md)**:
  `auxiliary_space`, for $H(\mathrm{curl})$ and $H(\mathrm{div})$ operators
  on meshes that no `refine` hierarchy goes with (AMS and ADS, for every
  degree): the splitting it rests on, boundary conditions, small and absent
  mass terms, and domains with holes.
- **[Eigenproblems](eigenproblems.md)**: the symmetric-definite problem
  `K x = lambda M x`, how `eigh_generalized` reduces it, a few eigenpairs
  of large problems by shift-invert Lanczos (`eigsh`, with locking for
  multiple eigenvalues and deflation of curl-curl kernels), and checking
  eigenpairs with their backward errors (`EighResult.residuals`).
- **[Time stepping](time-stepping.md)**: the leapfrog for Maxwell's
  equations and other wave systems, its conserved energy, the stability
  limit, dispersion, mesh requirements, and boundary conditions.
- **[Vertex numbering](vertex-numbering.md)**: why a mesh numbered at
  random in space builds 1.5–1.7× slower, Morton order (`morton_keys`),
  measuring a numbering (`numbering_spread`), renumbering a mesh or a
  Gmsh file with `reorder_vertices` and when `read_gmsh` warns, carrying
  data across, and not reordering between refinements.
- **[Performance against other DEC libraries](performance.md)**: build,
  geometry, and Whitney matrices timed against PyDEC, dexterior, and
  formoniq on the same meshes, with checks that they compute the same
  numbers, and what the results say about MojoDEC's parallel scaling.

The repository's `README.md` covers installation, a tour of complexes,
cochains, and operators, the differences from PyDEC, and the examples.
