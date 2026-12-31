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
from mojodec import SimplicialComplex, d, delta, star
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

comptime __version__: String = "0.2.4"
"""The MojoDEC version."""

from molina.sparse import COOEntries, CSRMatrix
from molina.diagonal import DiagonalOperator
from molina.errors import LinalgError, LinalgErrorKind
from molina.operator import (
    BlockDiagonal,
    Identity,
    LinearOperator,
    Preconditioner,
)
from mojodec.core.errors import DecError, DecErrorKind
from mojodec.core.primality import Primality
from mojodec.core.subset import Subset
from mojodec.core.cell_set import CellComplex, CellSet
from mojodec.core.chain_complex import ChainComplex
from mojodec.core.simplex import Simplex
from mojodec.core.mesh import RegularCubeMesh, SimplicialMesh
from mojodec.core.ncube import NCube
from mojodec.core.simplicial_complex import SimplexLevel, SimplicialComplex
from mojodec.core.abstract_simplicial_complex import AbstractSimplicialComplex
from mojodec.core.rips_complex import (
    RipsComplex,
    rips_chain_complex,
    rips_simplices,
)
from mojodec.core.regular_cube_complex import CubeLevel, RegularCubeComplex
from mojodec.core.cochain import (
    Cochain,
    CochainBasis,
    CochainLike,
    d,
    delta,
    laplace_beltrami,
    laplace_derham,
    star,
)
from mojodec.core.typed import (
    DUAL,
    DiagonalOp,
    MatrixOp,
    PRIMAL,
    TypedCochain,
    TypedComplex,
    TypedComplexVisitor,
    TypedSubset,
    visit_typed,
)
from mojodec.core.typed_block import BlockOp, CochainPair
from mojodec.core.kd_tree import KDTree
from mojodec.core.iarray import IArray, IntArray
from mojodec.core.utils import RealArray

from mojodec.routines.simplex_array import (
    FacesAndBoundary,
    coherent_orientation,
    simplex_array_boundary,
    simplex_array_parity,
    simplex_array_searchsorted,
)
from mojodec.routines.cube_array import cube_array_boundary, cube_array_search
from mojodec.routines.combinatorial import (
    combinations,
    permutation_parity,
    permutations,
    relative_parity,
)
from mojodec.routines.geometry import (
    Circumsphere,
    barycentric_gradients,
    circumcenter,
    circumcenter_barycentric,
    is_wellcentered,
    signed_volume,
    unsigned_volume,
)
from mojodec.routines.innerproduct import (
    COOPattern,
    massmatrix_rowcols,
    regular_cube_innerproduct,
    whitney_innerproduct,
)
from mojodec.routines.linalg import (
    DenseCholesky,
    DirectMethod,
    EigenvalueRange,
    NullSpace,
    SolveResult,
    StopReason,
    TypedEighResult,
    cg,
    eigenvalue_range,
    eigh_generalized,
    jacobi,
    lsqr,
    minres,
    spsolve,
)
from molina.dense import (
    EighResult,
)
from molina.amg import Relaxation, SmoothedAggregation
from molina.subspace import Subspace, SubspaceCorrection, SubspaceSolver
from mojodec.routines.auxiliary import auxiliary_space, nodal_interpolation
from mojodec.routines.gmg import (
    GeometricMultigrid,
    PatchSmoother,
    refinement_hierarchy,
)
from mojodec.routines.lanczos import eigsh
from molina.ordering import amd_ordering
from mojodec.routines.sparse_ldlt import (
    BlockSparseLDLT,
    FactorLayout,
    FillOrdering,
    Inertia,
    SparseCholesky,
    SparseLDLT,
    TypedSparseCholesky,
    TypedSparseLDLT,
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
    ReorderedMesh,
    cube_grid,
    flat_torus,
    icosahedron,
    icosphere,
    klein_bottle,
    kuhn_grid,
    loop_subdivision,
    mobius_band,
    morton_keys,
    numbering_spread,
    orient_coherently,
    reorder_vertices,
    simplicial_grid_2d,
    triangulate_ncube,
)
from mojodec.routines.wedge import wedge
from mojodec.routines.musical import DualEdgePieces, dual_edge_pieces, flat
from mojodec.routines.curvature import (
    angle_defect,
    gaussian_curvature,
    mean_curvature,
    mean_curvature_normal,
)
from mojodec.routines.topology import (
    boundary_of,
    closure_of,
    interior_of,
    link_of,
    star_of,
)
from mojodec.routines.quality import (
    shape_regularity,
    well_centered_fraction,
    well_centeredness,
)
from mojodec.routines.io.arrayio import (
    ArrayFormat,
    SparseFormat,
    read_array,
    read_header,
    read_sparse,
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
from mojodec.routines.io.gmsh import GmshGroup, GmshMesh, read_gmsh
