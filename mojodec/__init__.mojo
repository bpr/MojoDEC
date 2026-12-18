# ===----------------------------------------------------------------------=== #
# MojoDEC: Discrete Exterior Calculus in Mojo.
# Largely inspired by PyDEC (https://github.com/hirani/pydec).
# ===----------------------------------------------------------------------=== #
"""
MojoDEC Top-Level Package (`mojodec`).
======================================
Discrete exterior calculus on simplicial and cubical complexes, largely
inspired by PyDEC, with `RealArray` and `IntArray` (`IArray`) in place of
NumPy and `CSRMatrix` in place of `scipy.sparse`.

```mojo
from mojodec import SimplicialComplex, d, star, delta
from mojodec.core.utils import int_array_from_string, real_array_from_string

def main() raises:
    var V = real_array_from_string("[[0,0],[1,0],[1,1],[0,1]]")
    var S = int_array_from_string("[[0,1,3],[1,2,3]]")
    var sc = SimplicialComplex(V, S)
    var L = delta(d(sc.get_cochain_basis(0))).v.copy()   # 0-form Laplacian
```

Layout
------
- `molina`, a package of its own: the linear algebra (`RealArray`,
  `CSRMatrix`, `DiagonalOperator`, dense and sparse direct solvers,
  Krylov solvers, Lanczos, AMG), whose public names are re-exported
  here.
- `mojodec.core`: data structures (simplices, meshes, simplicial /
  abstract / Rips / cube complexes, cochains, subsets, the typed layer,
  k-d trees).
- `mojodec.routines`: algorithms (simplex and cube arrays, geometry,
  combinatorics, Whitney inner products, typed solver overloads, mesh
  generation, I/O, the wedge product and flat, surface curvature, mesh
  quality).
- `mojodec.vis`: matplotlib drawing through Python interop, and sampling
  of 1-cochains for `quiver` plots. Not re-exported here, so programs that
  do not plot never touch Python.
"""

comptime __version__: String = "0.1.0"
"""The MojoDEC version."""

from molina.sparse import COOEntries, CSRMatrix
from molina.diagonal import DiagonalOperator
from molina.operator import (
    BlockDiagonal,
    Identity,
    LinearOperator,
    Preconditioner,
)
from mojodec.core.primality import Primality
from mojodec.core.subset import Subset
from mojodec.core.cell_set import CellComplex, CellSet
from mojodec.core.chain_complex import ChainComplex
from mojodec.core.simplex import Simplex
from mojodec.core.mesh import SimplicialMesh, RegularCubeMesh
from mojodec.core.ncube import NCube
from mojodec.core.simplicial_complex import SimplicialComplex, SimplexLevel
from mojodec.core.abstract_simplicial_complex import AbstractSimplicialComplex
from mojodec.core.rips_complex import (
    RipsComplex,
    rips_simplices,
    rips_chain_complex,
)
from mojodec.core.regular_cube_complex import RegularCubeComplex, CubeLevel
from mojodec.core.cochain import (
    Cochain,
    CochainBasis,
    CochainLike,
    d,
    star,
    delta,
    laplace_derham,
    laplace_beltrami,
)
from mojodec.core.typed import (
    TypedComplex,
    TypedCochain,
    TypedSubset,
    TypedComplexVisitor,
    visit_typed,
    MatrixOp,
    DiagonalOp,
    PRIMAL,
    DUAL,
)
from mojodec.core.typed_block import BlockOp, CochainPair
from mojodec.core.kd_tree import KDTree
from mojodec.core.iarray import IArray, IntArray
from mojodec.core.utils import RealArray

from mojodec.routines.simplex_array import (
    FacesAndBoundary,
    simplex_array_searchsorted,
    simplex_array_parity,
    simplex_array_boundary,
    coherent_orientation,
)
from mojodec.routines.cube_array import cube_array_search, cube_array_boundary
from mojodec.routines.combinatorial import (
    combinations,
    permutations,
    permutation_parity,
    relative_parity,
)
from mojodec.routines.geometry import (
    Circumsphere,
    unsigned_volume,
    signed_volume,
    circumcenter,
    circumcenter_barycentric,
    is_wellcentered,
    barycentric_gradients,
)
from mojodec.routines.innerproduct import (
    COOPattern,
    whitney_innerproduct,
    regular_cube_innerproduct,
    massmatrix_rowcols,
)
from mojodec.routines.linalg import (
    DenseCholesky,
    EigenvalueRange,
    NullSpace,
    cg,
    eigenvalue_range,
    jacobi,
    minres,
    lsqr,
    spsolve,
    eigh_generalized,
    SolveResult,
    StopReason,
    DirectMethod,
    TypedEighResult,
)
from molina.dense import (
    EighResult,
)
from molina.amg import Relaxation, SmoothedAggregation
from mojodec.routines.gmg import (
    GeometricMultigrid,
    PatchSmoother,
    refinement_hierarchy,
)
from mojodec.routines.lanczos import eigsh
from molina.ordering import amd_ordering
from mojodec.routines.sparse_ldlt import (
    FactorLayout,
    FillOrdering,
    Inertia,
    SparseCholesky,
    SparseLDLT,
    TypedSparseCholesky,
    TypedSparseLDLT,
    BlockSparseLDLT,
    cholesky_nonzeros,
)
from mojodec.routines.time import (
    CrankNicolson,
    ImplicitMidpoint,
    Leapfrog,
    StepSolver,
    TypedCrankNicolson,
    TypedImplicitMidpoint,
    TypedLeapfrog,
)
from mojodec.routines.derham import (
    derham_map,
    form_index_sets,
    l2_error,
    l2_projection,
    whitney_form,
    whitney_load,
)
from mojodec.routines.quadrature import (
    QuadratureRule,
    grundmann_moeller,
    integrate_simplices,
)
from mojodec.routines.cohomology import (
    CohomologyBasis,
    cohomology_basis,
    harmonic_basis,
)
from mojodec.routines.refinement import Refinement, refine
from mojodec.routines.homology import (
    betti_numbers,
    non_manifold_cells,
    relative_betti_numbers,
)
from mojodec.routines.mesh_generation import (
    CubeGrid,
    flat_torus,
    klein_bottle,
    mobius_band,
    kuhn_grid,
    simplicial_grid_2d,
    cube_grid,
    triangulate_ncube,
    loop_subdivision,
    orient_coherently,
    ReorderedMesh,
    morton_keys,
    numbering_spread,
    reorder_vertices,
    icosahedron,
    icosphere,
)
from mojodec.routines.wedge import wedge
from mojodec.routines.musical import DualEdgePieces, flat, dual_edge_pieces
from mojodec.routines.curvature import (
    angle_defect,
    gaussian_curvature,
    mean_curvature,
    mean_curvature_normal,
)
from mojodec.routines.topology import (
    star_of,
    closure_of,
    link_of,
    boundary_of,
    interior_of,
)
from mojodec.routines.quality import (
    well_centeredness,
    well_centered_fraction,
    shape_regularity,
)
from mojodec.routines.io.arrayio import (
    ArrayFormat,
    SparseFormat,
    read_array,
    read_sparse,
    read_header,
    write_array,
    write_sparse,
)
from mojodec.routines.io.meshio import read_mesh, write_mesh
from mojodec.routines.io.text import loadtxt
from mojodec.routines.io.vtk import (
    VTKField,
    VTKFormat,
    write_vtu,
    write_vtu_cubes,
)
from mojodec.routines.io.ply import PlyFormat, read_ply, write_ply
from mojodec.routines.io.gmsh import read_gmsh, GmshMesh, GmshGroup
