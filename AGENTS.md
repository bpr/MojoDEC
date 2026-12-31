# AGENTS.md

Project context for AI coding assistants working on MojoDEC. Tool-specific
workflow instructions live in each tool's own file, e.g.
CLAUDE.md.

## What this is

MojoDEC is largely inspired by PyDEC (Discrete Exterior Calculus). It runs
on Mojo 1.3, using
its own `RealArray` (real vectors and matrices) and `IntArray` (integer
arrays; `IArray[dtype]` for the other dtypes) in place of PyDEC's NumPy
arrays, and its own `CSRMatrix` in place of
PyDEC's `scipy.sparse` matrices. README.md has the full MojoDEC ↔
PyDEC file mapping, the list of deliberate differences from PyDEC, and the
features added beyond PyDEC.

## Commands

All tooling runs through pixi (linux-64, linux-aarch64, and osx-arm64):

```sh
pixi install                          # Mojo 1.3.0, molina, Python, NumPy, matplotlib
pixi run test                         # every tests/test_*.mojo
pixi run examples                     # all examples; figures saved as PNG
pixi run examples DarcyFlow --show    # one example, figures in windows
pixi run test-release                 # tests with -D ASSERT=none (also examples-release)
pixi run bench                        # timings of the parallel loops (release build)
pixi run bench-compare                # vs PyDEC, dexterior, formoniq (benchmarks/compare)
pixi run package                      # build/mojodec.mojoc
pixi run format                       # mojo format mojodec tests examples tools
pixi run doc-check                    # doc string warnings vs docs/docstring-baseline.txt
pixi run docs                         # API reference -> docs/api/ (Markdown, not committed)
pixi run docs-site                    # MkDocs site -> build/site (pixi's `docs` env)
```

Run a single test file from the repo root:

```sh
pixi run mojo run -I . tests/test_cochain.mojo
```

The property tests need proptest at `../proptest`; set `PROPTEST_PATH` to
use another checkout.

## Project layout

The linear algebra is molina, a separate package
(github.com/bpr/molina, usually checked out at `../molina`; see Linear
algebra boundary below). `mojodec/core` holds data structures,
`mojodec/routines` holds algorithms, `mojodec/vis` holds plotting.
`mojodec/__init__.mojo` re-exports the public API (add new public names
there); `mojodec/prelude.mojo` is the small common subset.

- `tests/`: one `test_*.mojo` per area; mesh fixtures in `tests/meshes/`.
- `examples/`: each example runs from its own directory
  (`examples/run.sh` cds into it) and writes outputs that `.gitignore`
  excludes.
- `tools/export_molina_fixtures.mojo`: writes the Whitney-form matrices
  molina's tests read into `../molina/tests/data/matrices` (see the
  README there); add a spec there when a molina test needs a new one.
- `benchmarks/`: timings of the parallel loops; `benchmarks/compare/`
  times MojoDEC against PyDEC, dexterior, and formoniq on shared meshes
  (Rust crate pinned by git rev, PyDEC cloned and patched into
  `build/compare`, scipy from the `bench` pixi environment).
- `docs/`: doc string guide, doc-check baseline, MkDocs sources.
- `docs/publishing.md`: how a version goes to Mojo Forge (`[package]` in
  `pixi.toml`, `.github/workflows/publish.yml`); `tests/package/` has the
  package's smoke test.

## Tech stack and toolchain

- MojoDEC targets Mojo 1.3.0, the stable release (2026-12-17), and is
  published on Mojo Forge as sources that Mojo 1.3 and 1.4 compile; it
  must not need a 1.4 nightly, and neither may molina, mogeometry or
  proptest, but it should compile on one without warnings. `pixi.toml` takes
  Mojo from the stable channel and pins it exactly (`mojo ==1.3.0`).
  MojoDEC needs nothing but the standard library and molina (and Python
  for `mojodec.vis`), and not MAX. `max-core` (pinned to `==26.8.0`, the release that
  goes with Mojo 1.3.0) is only in the `bench` environment, for
  `benchmarks/parallel_for.mojo`, which times molina's POSIX-threads
  pool against MAX's `parallelize` (`pixi run -e bench mojo run -D
  ASSERT=none -I . benchmarks/parallel_for.mojo`).
- molina comes from Mojo Forge (`https://forge.mojolang.org`): a release,
  with bounds in `pixi.toml` and the version in use in
  `pixi.lock`. The package holds molina's sources, installed in the
  environment, so it needs no `-I`, and Mojo 1.3 and 1.4 compile
  them. To change molina: release it (its
  `docs/publishing.md`), then `pixi update molina` here, and raise the
  lower bound if MojoDEC needs the change. To work on both at once, set
  `molina = { path = "../molina" }` (pixi 0.84 or newer, `pixi
  self-update`) and don't commit it.
- `.github/workflows/test.yml` runs the tests on GitHub, on Linux x86-64,
  Linux ARM, and macOS, for each push to `master` and each pull request; the
  job `nightly` runs them every Monday with the newest Mojo nightly. It
  splits the files over four jobs for each system.
- **One source for every platform**: no system calls of one system, no CPU
  intrinsics, no branches for a platform. If one source can't do it, use MAX
  before platform-specific code.
- `-D ASSERT=none` removes `debug_assert` bounds checks. `mojo run`/`build`
  accept it (the `*-release` tasks pass it via `MOJO_FLAGS`); `mojo
  precompile` does not, so it applies only to code compiled from source.
- Don't add dependencies: arrays are MojoDEC's own (`IArray`) and
  molina's (`RealArray`). Dense linear algebra is
  molina's `dense` (pivoted LU, Householder/QL `eigh`) and `linalg`
  (`cg`, `minres`, `lsqr`, dense `spsolve`, `eigh_generalized`).
- Modular's official agent skills
  ([modular/skills](https://github.com/modular/skills)) are cloned at
  `~/src/mojo/repos/skills` and linked into `~/.claude/skills/`;
  elsewhere, install them with `npx skills add modular/skills`.
  `mojo-syntax` corrects outdated Mojo: read it before writing Mojo here;
  `mojo-python-interop` covers the matplotlib calls in `mojodec/vis/` and
  the example drivers. This repository's own skills,
  `.claude/skills/mojo-code-style` and
  `.claude/skills/mojo-docstring-style`, apply Modular's stdlib code and
  docstring style guides with this project's exceptions; other agents can
  read their `SKILL.md` files directly.

### Known toolchain bugs

- Write floats as text with `io/scan.mojo`'s `write_float`, not
  `String(x)`: Mojo prints about one in five integral doubles between
  ~1.8e16 and 1e23 with a digit too few, so they don't read back, and
  some Float32 values too (widen them to Float64 first). Parse integer
  text with `atol`, not `atof`, which loses digits past 2^53.
- `assert_almost_equal` has a default `rtol=1e-5` on top of `atol`, so
  every call passes `rtol` explicitly (normally `rtol=0`, with an `atol`
  from the problem's conditioning); `tests/run_all.sh` fails on a call
  without one.
- `RealArray`'s `+`, `-`, and scaling are plain loops, but each
  allocates its result: in hot loops, write the loop over
  `unsafe_get`/`unsafe_set` (the AMG cycle went from 3 ms to 0.09).
- Write `sqrt(x)` (`std.math`), never `x ** 0.5`: Mojo's `**` with a
  fractional exponent is off by up to ~5e-12 relative, which Cholesky and
  Gram-matrix solves amplify (it cost DarcyFlow two digits and Sphere's
  spectrum check three).
- Mojo's float operations allow contraction, so LLVM may fuse `a * b + c`
  into one rounding, or not, depending on how the code around it is
  laid out: the dual walk's loops fused all three of their multiply-adds,
  and the same arithmetic unrolled fused different ones and changed the
  last bits. Where two code paths must agree bit for bit (the dual walk's
  `_walk` and `_walk_soa`), write the multiply-adds as explicit
  `x.fma(y, acc)`.
- Mojo 1.3.0rc4 miscompiled two `__init__`s that grow a `List` field of
  `out self` (`self.xs.append(...)` in a loop, before every field is
  set): molina's `SparseLU` freed the last factor's lists a second time,
  and MojoDEC's `_WhitneyElement` wrote past a buffer. Not reduced to a
  minimal repro. Build such lists in locals and move them in at the end
  (`self.xs = xs^`); `mojo build --sanitize address` finds the symptom.
- A pointer cast to an untracked origin (`unsafe_origin_cast[
  MutUntrackedOrigin]`, as `_ElementArgs` and the `simplex_array`
  kernels hold) does not keep its list alive: Mojo frees a list after its
  last direct use, so keep it with `_ = x^` after the pointer's last use
  (on Mojo 1.3.0rc4 the Whitney inner product read freed scratch without
  it).
- Since Mojo 1.3, `find()` and `rfind()` on strings return
  `Optional[Int]`. `s.find(x) == -1` and `s.find(x) != -1` still compile
  but are always `False` and `True`; test the `Optional` instead (`if
  case .some(i) = s.find(x):`), or `.or_else(-1)` to keep a sentinel.

## Architecture

`docs/architecture.md` is the overview, with the complex's memory and
build times. `docs/plan.md` lists future ideas and rejected designs;
check it before proposing a design change. The complex caches nothing:
operators other than `d`, `boundary`, and the stars are functions whose
results the caller owns (caching Whitney sparsity was rejected, see the
plan). Key design points that span several files:

- **Linear algebra boundary**: the package `molina` (its own repository,
  `../molina`; its AGENTS.md describes the solvers, the sparse direct
  factorizations, AMG, and the thread pool; mogeometry and minigrad use
  it too) holds `real_array`, `utils`, `parallel`, `index_set`,
  `operator`, `diagonal`, `sparse`, `dense`, `ordering`, `supernodal`,
  `sparse_ldlt`, `linalg`, `lanczos`, and `amg`. It imports nothing from
  MojoDEC (no complexes, cochains, subsets, typed layer, or `IArray`) or
  MAX. Its tests read DEC matrices that `tools/export_molina_fixtures.mojo`
  writes; MojoDEC's tests cover only what it adds (the typed solvers and
  factorizations, the Hodge stars as operators). Real vectors and dense
  matrices are `RealArray` (C-contiguous `Float64`, rank 1 or 2,
  `unsafe_get`/`unsafe_set` for flat access, `+`/`-`/scaling entrywise,
  `to_numpy`), which the rest of MojoDEC uses too
  (`mojodec.core.utils` re-exports it and `molina.utils`'s builders and
  kernels, `real_vector`, `real_array`, `dot`, ...;
  `real_array_from_iarray`/`iarray_from_real_array` convert to and from
  `IArray[DType.float64]`). `read_array(path)` and `loadtxt(path)`
  without a dtype give a `RealArray`; with one, an `IArray` of that
  dtype.
  `CSRMatrix` and `DiagonalOperator`'s
  `exclude_subset`/`restrict_to_subset` take any `IndexSet`
  (molina's `index_set`: `universe_size()` and `in`), which `Subset`
  implements. The typed overloads are in `mojodec/routines/linalg.mojo`,
  `lanczos.mojo`, and `sparse_ldlt.mojo`, which re-export the molina
  modules' names and define the overloaded ones (`cg`, `minres`,
  `jacobi`, `lsqr`, `spsolve`, `eigh_generalized`, `eigsh`) again as
  forwarders (to `molina_linalg.cg`, ...): Mojo does not merge overloads
  of one name imported from two modules (the second import is
  ambiguous); importing one function by two paths is fine. Put new
  solver code in molina, importing nothing from MojoDEC; a forwarder's
  signature must match its molina function's, so a change to a molina
  signature lands with the `pixi update molina` that brings it here. molina's
  `__init__` re-exports its public names, and `mojodec/__init__.mojo`
  re-exports them too (from the typed modules where there are overloads).

- **`IArray[dtype]`** (`core/iarray.mojo`): MojoDEC's own C-contiguous
  array of any rank, with `RealArray`'s method names
  (`unsafe_get`/`unsafe_set`/`unsafe_load`/`unsafe_store`/
  `unsafe_ptr`, `size`, `ndim`, `shape` as a `List[Int]`); `IntArray` is
  `IArray[DType.int]` (a bare `IArray` is not a type: Mojo does not fill
  in a default parameter). Simplex arrays, parities, cube arrays, and
  bitmaps are `IntArray`; other dtypes are for `read_array`,
  `write_array`, `loadtxt`, and file scratch. No arithmetic: storage and
  checked (`a[i, j, ...]`, raising) or flat unchecked access only.
  `unsafe_uninit_shape=` for outputs a loop writes in full; `from_string`
  (`int_array_from_string`, `real_array_from_string`) parses NumPy
  brackets with `atol`/`atof`. Tests build random arrays with
  `random_real_vector`/`random_real_array`/`random_int_array`
  (`core/utils.mojo`), which draw from `std.random`'s global generator,
  so `std.random.seed` makes them repeatable. `docs/guide/arrays.md` is
  the user guide.
- **`SimplicialComplex`** (`core/simplicial_complex.mojo`) stores its
  `ComplexData` (mesh + one `SimplexLevel` per dimension) behind an
  `ArcPointer`, so copies and cochains share one complex like Python
  references. `sc[k]` gives a `SimplexLevel` with simplices, parity,
  `d`/`boundary` `CSRMatrix`es, `simplex_to_index(s)`/`index_to_simplex(i)`
  lookups (binary search over the sorted rows, no per-level dictionary), and geometry
  (circumcenters, primal/dual volumes, diagonal Hodge `star`/`star_inv`).
  The constructor raises unless the elements form a coherently
  oriented pseudomanifold (`require_coherent_orientation` in
  `routines/simplex_array.mojo`, on the top-level boundary);
  `orient_coherently(mesh)` fixes an orientable mesh, so tests of
  non-manifold or non-orientable input use `coherent_orientation` on the
  element array instead.
  Geometry is computed eagerly at construction, unlike PyDEC's lazy
  `__getattr__`; `compute_geometry=False` skips it for degenerate meshes.
  `simplex_array_boundary` builds `d` directly (k+1 entries per row) and
  `boundary` is its transpose. Circumcenters are closed-form up to
  triangles and for tetrahedra in 3D (cross products, each weight from
  its own face's normal); other cases solve PyDEC's system with positions
  relative to the first vertex, and from triangles up the Cartesian center
  is built relative to it too (absolute positions lose precision far from
  the origin). Embedded volumes use Householder QR
  (`parallelotope_volume`), or for triangles in 3D the cross product
  `|u x w|` (its components are 2 x 2 minors, as accurate as QR; the
  triangle circumcenter's area uses it too), never the Gram determinant;
  tetrahedra in 3D take the triple product. The Whitney top-form mass
  (QR gradients) and the primal volume therefore agree to the
  conditioning `eps L / h`, not to the last bit. Barycentric
  gradients use QR too (`dual_basis`, `frame_dual_basis` in `core/utils.mojo`),
  never `(E E^T)^-1 E`. Dual volumes come from one walk down the chains of
  circumcenters (`_add_dual_pieces`; `compute_dual_volume` runs it as
  `_DualWalk`, breadth first and four chains per SIMD vector in
  `_walk_soa` for triangles in 2D and 3D and tetrahedra in 3D, the
  recursive `_walk` otherwise, the same sums bit for bit; check a change
  there against the committed build on jittered meshes, serial and
  parallel, by the bits of every level's dual volumes). `_run_fixed`
  gathers one top simplex ahead into `_FixedTables`, laid out so that
  each lane vector is one or two vector loads and a shuffle (`_lanes`,
  `_face_slot`); the scatter sums each face's pieces in a register, in
  chain order. Its two sets of tables are separate allocations: in one,
  the walk took 1.3x as long. The next simplex is gathered in three
  parts (`_gather_part`) between `_walk_soa`'s levels, where the
  processor would otherwise idle on the square roots and divisions, and
  the divisions by 3! are `_div6` (a multiplication and two fused
  multiply-adds, correctly rounded for magnitudes in [2^-1000, 2^1000];
  others, zeros included, are divided);
  `dual_edge_piece_values` runs the
  same walk to keep the edge pieces per top simplex, which `flat` and
  `dual_edge_pieces` use. In loops, look faces up with
  `level.find_vertices(sorted_list)`, not `simplex_to_index(Simplex(...))`.
- **Cochains** (`core/cochain.mojo`): PyDEC's dual-typed `cochain.v` is split
  into `Cochain` (a `RealArray`) and `CochainBasis` (`CSRMatrix`), both
  implementing the `CochainLike` trait. `d`, `star`, `delta`,
  `laplace_derham`, `laplace_beltrami` are generic over `CochainLike`.
- **Operators**: on `CSRMatrix`, `A @ B` / `A @ x` are matrix products
  (PyDEC's `A * B` on SciPy matrices); `A * s` scales. Hodge stars
  (`sc[k].star`, `star_inv`) are `DiagonalOperator` (molina's `diagonal`):
  `D @ A` scales rows, `A @ D` (via `__rmatmul__`) scales columns;
  `to_csr()` when a `CSRMatrix` is required. `CochainLike.mapped` is overloaded for both.
- **`Primality`** (`core/primality.mojo`): `.PRIMAL`/`.DUAL` in place of
  PyDEC's `is_primal` Bool, on cochains, `get_cochain(_basis)`, and
  `Subset` (read with `.primality()`; `p.level(n, k)` gives the level).
  The typed layer keeps `primal: Bool` parameters with `PRIMAL`/`DUAL`
  Bool aliases, because Mojo 1.3 does not fold `p.dual()` in a parameter
  (`star`'s result type would not match `DUAL`); convert with
  `Primality(primal)` at the untyped boundary.
- **`Subset`** (`core/subset.mojo`): bitset of primal k-simplices or dual
  k-cells (indexed by primal level k or n-k). Boundary/coboundary walk the
  rows of `sc[m-1].d` / `sc[m+1].boundary`, swapped for dual cells.
  `CSRMatrix`/`DiagonalOperator` have `exclude_subset`/`restrict_to_subset`,
  `Cochain.overwrite`, `sc.boundary_cells()[k]`. `cochain` and
  `simplicial_complex` import each other.
- **`CellSet`** (`core/cell_set.mojo`): one primal `Subset` per dimension
  `0..n`; the neighborhood queries take and return it. They are generic
  over the `CellComplex` trait (`num_cells`, `faces_of`, `cofaces_of`,
  `boundary_faces_of`), which the four complex types and `ChainComplex`
  implement by walking incidence rows (`cells_in_rows`), so nothing is
  copied per query. A trait cannot return a reference to a field in Mojo
  1.3, hence these value-returning primitives.
- **`DecError`** (`core/errors.mojo`): what every raising function declares,
  with a `DecErrorKind`. molina's `LinalgError` and `IOError` convert to it.
  The exceptions: `apply_into`, molina's trait method, is `raises
  LinalgError`; functions the caller passes in are plain `raises`, reported
  as `.external`.
- **`ChainComplex`** (`core/chain_complex.mojo`): `boundary(k)` = `B_k`
  (k = 1..n) and `coboundary(k)` = `d_k` (k = 0..n-1), no PyDEC padding.
  Abstract and Rips complexes store one and return it by reference from
  `chain_complex()`; `SimplicialComplex` and `RegularCubeComplex` keep
  `sc[k].boundary`/`sc[k].d` per level and build a copy.
- **Typed layer** (`core/typed.mojo`): `TypedComplex[n]` wraps a
  `SimplicialComplex` (`.sc`); `TypedCochain[n, k, primal]`,
  `MatrixOp`/`DiagonalOp[n, in_k, in_primal, out_k, out_primal]` wrap
  `RealArray`/`CSRMatrix`/`DiagonalOperator`. Composition is checked by
  `__matmul__` signatures; degree ranges by `comptime assert`. Ops built
  by `TypedComplex` record its complex (`Optional`, `None` when wrapped
  from a bare matrix) and refuse cochains and ops from another one.
  `TypedSubset[n, k, primal]` types subsets the same way; typed `wedge`,
  `flat`, `whitney_innerproduct[k](tc)`, solver (`cg`, `lsqr`,
  `spsolve`, `eigh_generalized` -> `SolveResult[TypedCochain[...]]`,
  `TypedEighResult`) and `GmshMesh.subset[k](tc, ...)` overloads live next
  to the untyped ones. A typed solve takes `A: in -> out` and `b: out` and
  gives `x: in`. `MatrixOp`/`DiagonalOp.T()` maps `(k, p) -> (l, q)` to
  `(n-l, !q) -> (n-k, !p)`; build symmetric operators as `B.T() @ S @ B`
  rather than with a dual `d`, which carries a sign. `visit_typed[min_n, max_n](sc, visitor)` turns a runtime
  dimension into the parameter of a `TypedComplexVisitor.visit[n]`; it
  compiles `visit` for every n in the range, so its `comptime assert`s
  must hold for all of them. `core/typed_block.mojo` has `BlockOp` (2 x 2
  typed blocks, zero blocks from `tc.zero[...]()`) and `CochainPair`;
  its `spsolve` overloads are in `routines/linalg.mojo`. Mojo
  simplifies parameter expressions (`n - (n - k + 1)` = `k - 1`), but
  `comptime if k == 0` does not refine `k` inside the branch, so write
  branches in terms of `k`. Keep it a thin layer: operators are built
  from the untyped levels and must match `d`/`star`/`delta`.
- Other complex types (`AbstractSimplicialComplex`, `RipsComplex`,
  `RegularCubeComplex`) expose the same neighborhood API
  (`star`/`closure`/`link`/`boundary`/`interior`, `euler_characteristic`),
  implemented on top of `routines/topology.mojo`, and the same
  `betti_numbers`/`relative_betti_numbers`/`non_manifold_cells`/
  `is_homology_manifold` methods, which pass
  `chain_complex()` to `routines/homology.mojo` (sparse column reduction
  modulo a 30-bit prime; `_betti_of` touches only the given cells, so
  per-cell link checks cost the size of the link). `ChainComplex` checks `B_k B_{k+1} = 0` and
  `d_k = B_{k+1}^T` when built. `len(cells)` on a `CellSet` counts cells;
  `len(cells.levels)` is the number of dimensions.
- **Solvers** (molina; its AGENTS.md has the Krylov solvers, `eigsh`,
  the sparse direct factorizations, and AMG): MojoDEC adds the typed
  layer. `MatrixOp`, `DiagonalOp`, and `BlockOp` (applied block by
  block) implement molina's `LinearOperator`, and `DiagonalOp` is a
  `Preconditioner`. Typed preconditioners map `A`'s output kind back to
  its input kind (`jacobi(A)` does). The keyword options of `cg` and
  `minres` (`x0=`, `nullspace=`, `ritz=True`) are on their typed
  `MatrixOp` overloads too, not on the `BlockOp` one.
  `TypedEighResult.residuals` mirrors `EighResult.residuals`.
  `TypedSparseLDLT`, `TypedSparseCholesky` (`MatrixOp`) and
  `BlockSparseLDLT` (`BlockOp`, assembled by `to_csr`)
  (`routines/sparse_ldlt.mojo`) wrap molina's factors, `comptime assert`
  that each output kind is the dual of its input kind, and refuse
  cochains from another complex at `solve`; they overload `solve` on a
  `List` of cochains (`BlockSparseLDLT`: of `CochainPair`s), packed into
  one n x m solve (`_typed_solve_many`, `_columns_of`, `_column`).
  `spsolve(..., method=DirectMethod.sparse_ldlt)` (CSR, `MatrixOp`,
  `BlockOp`, fixed cells) uses `SparseLDLT`; DarcyFlow does, and its
  pressures need the default refinement step to agree to 1e-14.
- **Geometric multigrid** (`routines/gmg.mojo`, from the papers):
  `GeometricMultigrid(A, hierarchy, k)` takes the finest operator and a
  `List[Refinement]` (`refinement_hierarchy`), checks the chain
  (`coarse.is_same(previous.fine)`), and builds levels finest first:
  `P = prolongation(k)` (`select`ed to interior simplices with
  `dirichlet`), `R = P^T`, `A_c = R @ (A @ P)`; coarsest by
  `SparseCholesky`. `_Patches`: per vertex, the free k-simplices
  containing it (counting sort, so each patch is sorted), with the dense
  Cholesky of `A` on them stored row-major. Multiplicative smoothing
  visits vertices forward before the coarse correction and backward
  after (symmetric cycle); additive sums all patches from one residual,
  damped by `1/(k+2)`. Serial.
- **Auxiliary spaces** (`routines/auxiliary.mojo`, Hiptmair-Xu for any
  `0 < k < n`): `auxiliary_space` lists the subspaces of molina's
  `SubspaceCorrection`: `d` of (k-1)-cochains (smoother, `k > 1`), the
  `harmonic` forms, `nodal_interpolation(k)` per component, then
  `d @ nodal_interpolation(k - 1)` per component (for `k = 1`, `d0`). The
  ones made with `d` take `mass`, not `A`, whose stiffness would cancel to
  noise there; an empty `mass` drops them. With `fixed`, the components of
  `Pi_k` keep the boundary's vertices (16 to 9 iterations: only the trace is
  zero), but those under `d` must not. Needs molina 0.2.3 or newer.
- **Kuhn grids and flat tori** (`routines/mesh_generation.mojo`):
  `kuhn_grid(dims[, lengths])` cuts each cell into d! simplices (one per
  axis permutation, odd ones with the last two vertices swapped);
  `flat_torus` is the same grid glued periodically (at least 3 cells per
  axis) and placed in R^(2d), each axis on a circle of radius
  `h / (2 sin(pi / n))` so the chords have length h and the complex is
  exactly flat. All simplices of a cell share the cell center as
  circumcenter, so diagonal simplices have zero dual volume: test with
  `whitney_innerproduct`, not `star_inv`. `mobius_band` and
  `klein_bottle` (2D grids glued with a flip) are non-orientable test
  meshes: `SimplicialComplex` refuses them; use
  `AbstractSimplicialComplex`.
- **Quadrature** (`routines/quadrature.mojo`): `grundmann_moeller(n,
  degree)` gives barycentric nodes and weights summing to 1 (degree
  rounded up to odd, capped at `MAX_DEGREE = 21` because the negative
  weights' cancellation costs digits); integrands are
  `def(List[Float64]) raises -> Float64` functions or closures taking
  Cartesian coordinates. `integrate_simplices` integrates densities
  (unsigned volume), not k-forms.
- **de Rham map and Whitney forms** (`routines/derham.mojo`): forms are
  component lists over increasing index sets in lexicographic order
  (`form_index_sets`). Both maps orient k-simplices by sorted vertices
  but the elements by the mesh (`simplex_parity`, negated when 1), as
  the cochains of `sc[k]` are; hand-written top-degree integrals must do
  the same. `tests/test_derham.mojo` checks R d = d R, R W = id from every
  element of a face, d W = W d, and the mass matrices against
  `whitney_innerproduct`.
  `_WhitneyElement` precomputes an element's Whitney basis (wedge minors
  of the gradients, signs) for `whitney_form`, `whitney_load`, and
  `l2_error`; `l2_projection` solves `M c = b` with Jacobi-PCG and raises
  if CG stops. `tests/test_convergence.mojo` holds the rate tests
  (thresholds just below the measured rates in `docs/guide/convergence.md`).
- **Cohomology** (`routines/cohomology.mojo`): `cohomology_basis` runs
  two exact integer column reductions (lowest pivot, as persistence):
  the boundary of the k-simplices gives the gauge set `G` (and, tracked,
  the dual cycles), the coboundary of the rest gives the cocycles. It
  raises if a pivot does not divide (torsion) instead of going rational.
  `harmonic_basis` solves `d^T M d p = d^T M z` with Jacobi-MINRES
  (singular, consistent; the star may be indefinite) and returns
  `z - d p`; the periods stay the identity. The `relative_to` overloads
  (Dirichlet) drop the subcomplex's cells from both reductions and solve
  for `p` only off it.
- **Refinement** (`routines/refinement.mojo`): `refine` splits each
  element in its sorted vertex order by the Kuhn simplices of the doubled
  simplex (`_template`, vertex codes `i (n+1) + j` for the midpoint of
  `i`, `j`); fine vertices are numbered in lexicographic order of their
  coarse pairs `(a, a)`/`(a, b)`, which makes sorted order the inherited
  (Bey) order, so shapes stay bounded; don't renumber them old-first.
  `prolongation(k)` integrates coarse Whitney forms over fine simplices
  from barycentric coordinates alone, in integers (`_whitney_integral`).
- **Time stepping** (`routines/time.mojo`): `Leapfrog` takes diagonal
  masses `Mq`, `Mp` and one coupling `K` and steps `Mq q' = K p`,
  `Mp p' = -K^T q`, so the system is skew by construction; it raises on
  non-positive masses (stars on meshes that are not well-centered) and on
  `dt` at or above the stability limit (power iteration). `TypedLeapfrog`
  infers its kinds from the operators and checks them with
  `comptime assert`. `ImplicitMidpoint` (any SPD `Mq`, diagonal `Mp`)
  and `CrankNicolson` assemble one SPD matrix `S`.
  `solver=StepSolver.AUTO` (default) counts `nnz(L)` under AMD
  (`cholesky_nonzeros`, symbolic only) and factors `S` once
  (`SparseCholesky`, reusing the permutation) when it is at most
  `_FACTOR_FILL = 24` times `nnz(S)` (Kuhn grids: 2D 2.4-5.7, 3D 16^3
  9.1, 28^3 22.8, 32^3 28; break-even about 28 with the parallel supernodal
  factor on 8 cores, 26 on one),
  recording the choice in `.solver`; `CHOLESKY` and `CG`
  force one. CG solves each step with Jacobi-PCG for the increment (the tolerance is relative to the change,
  not the state), started from Fischer's guess (`_Guess`: an
  `S`-orthonormal basis of the last 16 solutions, the projection of the
  new one; never worse than zero in the `S` norm), so a step's bits
  depend on the history, its value only within `rtol`.
- **`mojodec.vis`** uses matplotlib via Python interop and is intentionally
  *not* re-exported from `mojodec`, so non-plotting programs never load
  Python. `pyplot(interactive=show_requested())` uses Agg unless `--show`
  is passed. `simplex_quivers`/`cube_quivers` are pure Mojo.
- I/O (`routines/io/`): PyDEC array/mesh formats, VTK `.vtu`
  (`VTKFormat.ASCII`/`.BINARY`/`.APPENDED`, pure Mojo), PLY, and Gmsh `.msh` input
  (4.1 and 2.2, ASCII and binary; physical groups -> `GmshMesh.subset`).
  Formats are small structs with `comptime` members (`ArrayFormat`,
  `SparseFormat`, `PlyFormat`, `VTKFormat`), passed as `format=.BINARY`.
  Readers go through `io/scan.mojo`'s `ByteReader` (in-place number
  parsing, block copies of binary data); check a count read from a file
  against the bytes left before allocating for it, with
  `require_items(count, size)` rather than `require(count * size)`, which
  can overflow. File bytes need not be UTF-8: never build a `String` or
  `StringSpan` from them with `unsafe_from_utf8` (an assertion, or worse,
  on invalid input); use `from_utf8_lossy` for text and messages and the
  raising `from_utf8` where invalid bytes are an error (number fallbacks,
  Gmsh names), and search for ASCII markers by byte (`_find_byte`).
  Never index a table by a number read from a file unless
  the table is bounded by the file's size (Gmsh node tags index a table
  only when they span less than 4 times their number, and are hashed
  otherwise), and bound sizes the file cannot vouch for (`read_sparse`'s
  `max_dim`). `ByteReader` reads the file with its size given (8x faster
  than reading to the end) and parses numbers in one pass, decimals by
  Clinger's exact fast path with `atof` for the rest; keep parsed values
  equal to `atof`'s bit for bit (`tests/test_io.mojo` checks). A loop per
  digit beat SWAR (8 digits a word): each token's start waits on the
  last one's length, and SWAR's chain is longer. Indexing a SIMD
  constant at run time spills it to the stack on every use; `_pow10`
  builds powers by selects instead. `read_gmsh` parses ASCII `$Nodes`
  and `$Elements` sections of 256 KB or more with `parse_numbers`
  (chunks per core: count tokens by SIMD masks, then parse into one
  array), and the section readers take the numbers from it
  (`_Cursor.tokenized`; bulk `ints`/`floats`); any token the serial
  reader might read differently makes it None, and any error reruns the
  section serially, so results and messages are the serial reader's
  (`test_parallel_parse_agrees` checks with the threshold at 0).
  `read_gmsh` drops format 2.2's repeated elements by `_unique_rows`:
  rows into parts by their smallest vertex position, then a hash table
  per part, threads balanced by rows (smallest entries skew low);
  `_unique_rows_sorted` (by `lexsort_rows`) when rows do not pack into
  63 bits. Grow lists per block with `_reserve_more` (doubling), never
  `reserve(len + n)`, which grows to exactly that: 2.2 starts a block
  whenever the physical group changes, possibly per element. VTK ASCII output raises on NaN
  and infinity, which VTK's text reader cannot parse.
  The Gmsh fixtures in `tests/meshes/gmsh/` are generated from the `.geo`
  files there: `pixi exec --spec gmsh gmsh -2 square.geo -format msh41
  [-bin] -o square_v41[_bin].msh` (and `msh22`; `-3` for the cube).

### Parallel loops

`parallel_ranges(n, serial_below, body)` (molina's `parallel`; the pool
is described in molina's AGENTS.md) runs `body(chunk, lo, hi)` on one
chunk per logical core (per physical core with `memory_bound=True`), or
serially when `n < serial_below`, on molina's own POSIX-threads pool
(1–8 µs a call). A loop started inside a body, or from a second thread
while one runs, runs serially. The thresholds are set where the serial
loop takes a few hundred µs: circumcenters and primal volumes at 50k
simplices, `whitney_innerproduct` at 4096 top simplices (element loop
and row assembly), dual volumes at 4096 top simplices. `MOLINA_NUM_THREADS=k` caps the chunks at k (1 runs
everything serially, for single-threaded benchmarks). Bodies must not
raise: record failures per chunk and raise afterwards. Keep a hot serial loop out of a function that also
holds the parallel branch (`CSRMatrix._matvec_parallel` is separate): in
the same function the serial loop ran about 15% slower. The workers keep
the default floating-point environment (MAX's flushed subnormals to
zero), so subnormals need no special case. Loops that sum
into shared entries stay bit for bit serial by ownership: each chunk owns
a block of outputs and adds only to those, in the serial order (dual
volumes: faces by first vertex id, which can exceed the number of
0-simplices when vertices are unused; `whitney_innerproduct`: matrix rows,
each summed over its top simplices in increasing order, as `from_coo`
would). Faces of codimension 1 take `_assemble_codim1`: in a
pseudomanifold each lies in one or two top simplices (the rows of the
top level's `boundary`), which share no other face, so a row is their
faces merged, each simplex's faces being in increasing order. Other
faces take `_assemble`: `_incidence` (a stable counting sort, parallel
by blocks of faces, 32-bit entries), then two passes, one counting each
row's columns (each slot marked with the row, no branch) and one
writing them straight into the result through a per-chunk slot array. `whitney_innerproduct`'s element loop for
triangles in 2D and 3D and tetrahedra in 3D is `_whitney_element`
(which takes a weight per top simplex: volume times coefficient),
unrolled at compile time with the general loop's arithmetic and its
fused multiply-adds explicit, four top simplices to a SIMD vector
(`_whitney_range`; the remainder, and a batch with a degenerate
simplex, take the one-lane form of the same code). `_minor_det`'s row
pivoting becomes selects, the term tables are compile-time constants
(`_term_pair`, `_term_coef`, `_comb_mask`; bind them with `comptime`),
and `_element_faces` reads each face from one row of d
(`_first_container`), the four simplices' rows level by level. The
bits are the general loop's (check a change by hashing every k's
matrix against the committed build, on meshes whose element counts
leave remainders too). Ownership by vertex blocks assumes the vertex numbering is
spatially coherent: with randomly numbered vertices a tetrahedron touches
3.6 blocks instead of 1.4 and the 3D walk on all cores takes 2.6× as long
(`tet_40_shuffled` in `benchmarks/compare`), and every loop in face order
loses locality; `reorder_vertices` (`routines/mesh_generation.mojo`:
Morton order by a radix sort of the codes, which are computed in
parallel; elements sorted by their sorted rows, orientations kept)
restores it (see `docs/guide/vertex-numbering.md`). `numbering_spread`
measures a numbering (blocks per element, 16 blocks; in parallel, each
vertex's block from a byte table filled from the bounds ceil(k nv / 16),
which equals `v * 16 // nv` exactly; a 64-bit division per entry was
4.5 ns), and `read_gmsh`
prints a warning to stderr for 50k+ elements above 1.9 (Gmsh's own
numbering is 2.1–3.6; `warn=False` silences it, and tests check the
message through `_numbering_warning`). It must not run
between refinements, whose numbering keeps shapes bounded. Mojo's `>>`
by 64 or more is undefined (it gave garbage): bound shift loops. Allocate a body's scratch with `chunk_scratch(n, fill)`, never a
bare `List(length=...)`: two chunks' small lists can share a cache line,
and writing them in an inner loop (false sharing) made the 3D dual walk
slower on two threads than on one; helpers called per element take
their scratch as an argument (`frame_dual_basis(..., diag)`,
`parallelotope_volume(..., diag)`) instead of allocating it. Large
outputs the parallel loops write in full are created with
`List(unsafe_uninit_length=n)`: a `fill` is a serial memset that also
takes every page fault on one thread (it doubled the first call of
`whitney_innerproduct`). Topology is parallel too:
`simplex_array_boundary` sorts face occurrences into one bucket per
first vertex (`_boundary_by_buckets`, from 16384 occurrences with vertex
ids in a narrow range; occurrences are `r << sh | i`, as divisions by
the row width dominated the sort; each chunk counts only the band of
buckets from its rows' smallest first entry to their largest second) and
reads faces, `d`, and the boundary off the sorted runs, equal entry for
entry to `_boundary_by_lexsort`. Each bucket sorts occurrences packed
into one integer key (the rest of the face, the occurrence, and the sign
of its boundary entry) when that fits in 62 bits, and falls back to the
`_occurrence_less` comparator otherwise (`pack=False` forces it, for
tests); bit 62 marks each run's first occurrence, and the faces are read
back from the keys. A sorted simplex's faces come in decreasing
lexicographic order of the entry left out, so the runs write `d`'s
columns in place, with no pass sorting its rows; with rows of 2 entries
the buckets arrive sorted. The scatter, the runs, and `d`'s values are
unrolled for rows of 2–4 entries (`_scatter_packed`, `_runs_packed`,
`_d_rows`); check a change by hashing every level's simplices, parity,
`d`, boundary, and `_order` against the committed build. Sorts in
topology avoid data-dependent branches, which mispredict more or less
with the vertex numbering: sorting networks for rows of 3 and 4
(`sort_each_row`), parity by counting inversions, and rank sort (SIMD)
for buckets of 9 to 96 keys. The rank sort compares keys as doubles
(key + 2^52 is a positive normal double's bit pattern, so keys must stay
below 2^62), since AVX2 compares 64-bit integers on one port only. `require_distinct_simplices` skips its
sort when the rows are already in strictly increasing order; otherwise
`lexsort_rows` (a counting sort by the first column, in parallel like
topology's, which also packs each row's other entries into one key
when they fit in 63 bits; then each run by insertion on those keys, in
parallel, by merging past 32 rows) also reports the first repeated row, and its order becomes the top level's `_order`. `tests/test_parallel.mojo` uses meshes past
every threshold, and compares each parallel path with the serial one
exactly; the other tests' meshes run serially.

## Coding standards

- Follow Modular's stdlib code and docstring style guides as
  `.claude/skills/mojo-code-style/SKILL.md` and
  `.claude/skills/mojo-docstring-style/SKILL.md` apply them here: they
  hold the current guides and list where this project departs from them.
- Use American spelling everywhere (code, comments, doc strings, docs,
  commit messages): "-ize", not "-ise" (`normalize`, `initialize`).
- Return a small struct with named fields (`SimplicialMesh`,
  `EighResult`, `SolveResult`, `Quivers`, ...) rather than a tuple, and an
  enum-like struct with `comptime` members (`Primality`, `StopReason`, the
  I/O formats) rather than a Bool or String flag.
- A public function that raises checks what its `unsafe_` accesses rely on
  (sizes, index ranges, geometry having been computed) before its loops: struct
  fields are public, so a constructor's check may no longer hold. Only
  `unsafe_*` functions, flat accessors such as `Cochain.__getitem__(Int)`, and
  the element helpers of `core/utils.mojo` (`fget`, `iget`, ...) leave it to the
  caller, and their doc strings say so. Where a function can't raise, use
  `debug_assert[assert_mode="safe"]`, which `List` indexing uses.
- Public symbols get Google-style doc strings (`Args:`, `Parameters:`,
  `Returns:`, `Raises:` with `DecError: If ...`; see `docs/writing-docs.md`). The doc-check
  warning count must not get worse than `docs/docstring-baseline.txt`.
- Features beyond PyDEC (wedge, flat, curvature, quality, etc.) are
  implemented from the published mathematics, never from GPL-licensed
  code — keep it that way, and don't name GPL projects as sources.

## Testing

- Each test file ends with
  `TestSuite.discover_tests[__functions_in_module()]().run()`, so any
  `def test_*() raises` in the file is picked up automatically. Mesh
  fixtures live in `tests/meshes/`.
- `tests/test_properties.mojo` (combinatorics, simplex geometry, sparse
  kernels against a dense model, complexes) and
  `tests/test_properties_dec.mojo` (rigid-motion and relabeling
  invariance, volume identities, thin and far-away simplices, the
  codifferential's sign, curvature, Whitney, wedge, flat, I/O round trips)
  and `tests/test_properties_robust.mojo` (readers given truncated and
  corrupted files, raw CSR input, kd-tree and eigensolver against brute
  force or their definitions, every dtype through every format) are
  property tests using proptest, a sibling `../proptest` checkout.
- The examples double as regression checks against PyDEC; README.md's
  Examples table lists the expected results (e.g. DarcyFlow pressures to
  1e-14, ResonantCavity eigenvalues m²+n², MakeMesh matches
  `examples/MakeMesh/ExpectedOutput/`). DarcyFlow, HeatConduction,
  ResonantCavity, and CavityWaves use the typed layer. HeatConduction imposes Dirichlet rows
  with `exclude_subset(fixed.dual())` plus `tc.dual_diagonal[...]`
  restricted to the same cells; DarcyFlow solves the mixed `BlockOp` with
  `spsolve(..., values=, fixed_first=, fixed_second=,
  method=DirectMethod.sparse_ldlt)`: PyDEC's elimination (the same rows
  and columns dropped, the same right-hand side), then the reduced saddle
  point factored sparsely with one refinement step (pressures to 4e-16).
