# ===----------------------------------------------------------------------=== #
# MojoDEC: Discrete Exterior Calculus in Mojo.
# Largely inspired by PyDEC (https://github.com/hirani/pydec).
# ===----------------------------------------------------------------------=== #
# Written from the published mathematics: R. Hiptmair and J. Xu, "Nodal
# auxiliary space preconditioning in H(curl) and H(div) spaces", SIAM J.
# Numer. Anal. 45(6), 2007, stated for k-forms in any dimension.
# ===----------------------------------------------------------------------=== #
"""
Auxiliary-space preconditioning for k-forms (`mojodec.routines.auxiliary`).
===========================================================================
`auxiliary_space(A, sc, k, mass=...)` preconditions a symmetric positive
definite operator on Whitney k-forms, such as `alpha M_k + d^T M_{k+1} d`, on
any mesh: no refinement hierarchy is needed, as `GeometricMultigrid` does. For
edges (k = 1) it is known as AMS, for the faces of tetrahedra (k = 2) as ADS.

Algebraic multigrid fails for `k >= 1`, because the kernel of `d` is large and
oscillatory. But every k-form is, up to an oscillatory part, a form with
continuous piecewise linear components plus `d` of a (k-1)-form of the same
kind. So the errors that a smoother leaves are corrected in spaces of vertex
values, where algebraic multigrid works; `nodal_interpolation` and `d` map
them to k-forms.
"""

from molina.amg import Relaxation
from molina.sparse import CSRMatrix
from molina.subspace import Subspace, SubspaceCorrection, SubspaceSolver

from mojodec.core.cell_set import CellSet
from mojodec.core.cochain import Cochain
from mojodec.core.errors import DecError
from mojodec.core.primality import Primality
from mojodec.core.simplicial_complex import SimplicialComplex
from mojodec.core.utils import cols_of, fget, rows_of
from mojodec.routines.derham import _minor, form_index_sets


def nodal_interpolation(
    sc: SimplicialComplex, k: Int
) raises DecError -> List[CSRMatrix]:
    """The de Rham maps of the k-forms `f dx^I` with `f` piecewise linear, as
    matrices on the vertex values of `f`.

    There is one matrix for each basis form `dx^I` of `R^N`, in the order of
    `form_index_sets(N, k)`. Its entry for a k-simplex and each of its
    vertices is the integral of `dx^I` over the simplex, divided by `k + 1`:
    the integral of `f dx^I` is the mean of `f` at the vertices times that of
    `dx^I`. For `k = 0` the one matrix is the identity.

    ```mojo
    var Pi = nodal_interpolation(sc, 1)       # one per axis
    var c = Pi[0] @ f + Pi[1] @ g             # the 1-cochain of f dx + g dy
    ```

    Args:
        sc: The complex.
        k: The degree of the forms, `0..n`.

    Returns:
        The `num_k_simplices x num_vertices` matrices.

    Raises:
        DecError: If `k` is outside `0..n`.
    """
    var n = sc.complex_dimension()
    if k < 0 or k > n:
        raise DecError(
            .index, t"nodal_interpolation: k = {k} is outside 0..{n}"
        )
    ref V = sc.vertices()
    var N = cols_of(V)
    var sets = form_index_sets(N, k)
    ref level = sc[k]
    ref S = level.simplices
    var m = level.num_simplices
    var w = k + 1
    var scale = Float64(w)
    for j in range(2, k + 1):
        scale *= Float64(j)
    # every matrix has the same pattern: the vertices of each simplex, by
    # their places among the 0-simplices (a mesh may have unused vertices)
    var place = List[Int](length=rows_of(V), fill=-1)
    ref vertices = sc[0].simplices
    # SAFETY: `sc[0]` has one vertex, a row of `V`, for each 0-simplex.
    for i in range(sc[0].num_simplices):
        place[Int(vertices.unsafe_get(i))] = i
    var indptr = List[Int](capacity=m + 1)
    var indices = List[Int](capacity=m * w)
    var values = List[List[Float64]](capacity=len(sets))
    for _ in range(len(sets)):
        values.append(List[Float64](capacity=m * w))
    var edges = List[Float64](length=k * N, fill=0)
    indptr.append(0)
    # SAFETY: The level has `m` rows of `w` vertices and `m` parities.
    for s in range(m):
        var first = Int(S.unsafe_get(s * w))
        for j in range(w):
            var v = Int(S.unsafe_get(s * w + j))
            indices.append(place[v])
            if j > 0:
                for c in range(N):
                    edges[(j - 1) * N + c] = fget(V, v, c) - fget(V, first, c)
        indptr.append(len(indices))
        # cochains follow the orientations of `sc[k]`, as in `derham_map`
        var odd = level.simplex_parity.unsafe_get(s) == 1
        for I in range(len(sets)):
            var value = _minor(edges, k, N, sets[I]) / scale
            for _ in range(w):
                values[I].append(-value if odd else value)
    var out = List[CSRMatrix](capacity=len(sets))
    for var data in values^:
        out.append(
            CSRMatrix(
                m, sc[0].num_simplices, indptr.copy(), indices.copy(), data^
            )
        )
    return out^


def _free(
    sc: SimplicialComplex, k: Int, fixed: Optional[CellSet]
) raises DecError -> List[Int]:
    """The k-simplices that are not in `fixed`."""
    var m = sc[k].num_simplices
    var out = List[Int](capacity=m)
    if case .some(ref cells) = fixed:
        for i in range(m):
            if i not in cells[k]:
                out.append(i)
    else:
        for i in range(m):
            out.append(i)
    return out^


def auxiliary_space(
    A: CSRMatrix,
    sc: SimplicialComplex,
    k: Int,
    *,
    mass: CSRMatrix,
    fixed: Optional[CellSet] = None,
    harmonic: List[Cochain] = List[Cochain](),
    relaxation: Relaxation = Relaxation.chebyshev,
    degree: Int = 2,
) raises DecError -> SubspaceCorrection:
    """The auxiliary-space preconditioner of `A = mass + d^T S d` on Whitney
    k-forms, `0 < k < n`, on any mesh: AMS for `k = 1`, ADS for `k = 2` in 3D.

    ```mojo
    var M1 = whitney_innerproduct(sc, 1)
    var M2 = whitney_innerproduct(sc, 2)
    var A = M1 + sc[1].d.transpose() @ M2 @ sc[1].d
    var res = cg(A, b, M=auxiliary_space(A, sc, 1, mass=M1), rtol=1e-10)
    ```

    One application smooths, and then corrects in turn:

    1. `d` of the (k-1)-forms, by smoothing (for `k > 1`);
    2. the span of `harmonic`, exactly;
    3. the k-forms with piecewise linear components, one component at a time
       (`nodal_interpolation`), by algebraic multigrid;
    4. `d` of such (k-1)-forms, likewise; for `k = 1` they are the piecewise
       linear functions, so these are all the gradients;

    and then does the same in reverse. On the forms `d p`, `A` is just the mass
    term, which is why it is an argument of its own: taken out of `A`, a small
    mass would drown in the rounding errors of the rest.

    Where the domain has holes or tunnels, there are closed forms that are not
    `d` of anything, one per class of cohomology. Each costs CG a few
    iterations, more the smaller the mass term is, unless `harmonic` has them:
    `harmonic_basis(sc, k)`.

    Args:
        A: The operator on the k-cochains, symmetric positive definite, or
            semidefinite without a mass term; on the free ones with `fixed`.
        sc: The complex.
        k: The degree of the forms, `1..n-1`.
        mass: The part of `A` without derivatives, with its factor: `alpha
            M_k`. If `A` has none, a matrix without entries, `CSRMatrix(m, m)`;
            `A` is singular then, and its kernel is left alone.
        fixed: The cells without unknowns, such as `sc.boundary_cells()` where
            the tangential trace is zero; `A` and `mass` act on the k-simplices
            that are not among them. It must contain the faces of its cells.
        harmonic: Closed k-cochains, one per class of cohomology (relative to
            `fixed`): `harmonic_basis`'s, or any others, which help less the
            farther they are from harmonic.
        relaxation: The smoother: `Relaxation.chebyshev` or `.gauss_seidel`.
        degree: The degree of a Chebyshev smoother.

    Returns:
        The preconditioner.

    Raises:
        DecError: If `k` is outside `1..n-1`, a matrix, `fixed` or a
            harmonic cochain does not fit the complex, or `A` or `mass` has a
            diagonal entry that is not positive.
    """
    var n = sc.complex_dimension()
    if k < 1 or k > n - 1:
        raise DecError(
            .index,
            (
                t"auxiliary_space: k = {k} is outside 1..{n - 1}; use"
                t" SmoothedAggregation for k = 0, and jacobi for k = {n}"
            ),
        )
    if case .some(ref cells) = fixed:
        if len(cells.levels) != n + 1:
            raise DecError(
                .mismatch, "auxiliary_space: fixed is for another dimension"
            )
        for j in range(n + 1):
            if cells[j].universe_size() != sc[j].num_simplices:
                raise DecError(
                    .mismatch, "auxiliary_space: fixed is for another complex"
                )
    var rows = _free(sc, k, fixed)
    var m = len(rows)
    if A.nrows != m or A.ncols != m:
        raise DecError(
            .shape,
            (
                t"auxiliary_space: A is {A.nrows} x {A.ncols}, for {m} free"
                t" {k}-simplices"
            ),
        )
    if mass.nrows != m or mass.ncols != m:
        raise DecError(
            .shape,
            (
                t"auxiliary_space: mass is {mass.nrows} x {mass.ncols}, for {m}"
                t" free {k}-simplices"
            ),
        )
    var vertices = _free(sc, 0, fixed)
    var spaces = List[Subspace]()

    def add(
        P: CSRMatrix, op: CSRMatrix, solver: SubspaceSolver
    ) raises DecError {mut spaces, imm relaxation, imm degree}:
        spaces.append(
            Subspace(P, op, solver=solver, relaxation=relaxation, degree=degree)
        )

    var d = sc[k - 1].d.select(rows, _free(sc, k - 1, fixed))
    if k > 1:
        add(d, mass, .smoother)
    if len(harmonic) > 0:
        add(_columns(harmonic, sc, k, rows), mass, .multigrid)
    for ref P in nodal_interpolation(sc, k):
        # the vertices of fixed cells too: only the trace there is zero, not
        # every component. Those that no free simplex has are dropped
        add(P.select_rows(rows), A, .multigrid)
    if k == 1:
        add(d, mass, .multigrid)
    else:
        for ref P in nodal_interpolation(sc, k - 1):
            add((sc[k - 1].d @ P).select(rows, vertices), mass, .multigrid)
    return SubspaceCorrection(A, spaces^, relaxation=relaxation, degree=degree)


def _columns(
    cochains: List[Cochain], sc: SimplicialComplex, k: Int, rows: List[Int]
) raises DecError -> CSRMatrix:
    """The values of primal k-cochains on the simplices `rows`, as columns."""
    var indptr = List[Int](capacity=len(rows) + 1)
    var indices = List[Int]()
    var data = List[Float64]()
    for ref c in cochains:
        if (
            c.k != k
            or c.primality() != Primality.PRIMAL
            or c.v.size != sc[k].num_simplices
        ):
            raise DecError(
                .mismatch,
                (
                    t"auxiliary_space: a harmonic cochain is not a primal"
                    t" {k}-cochain of the complex"
                ),
            )
    indptr.append(0)
    # SAFETY: `rows` holds k-simplices, and each cochain has a value on each.
    for i in rows:
        for j in range(len(cochains)):
            var value = cochains[j].v.unsafe_get(i)
            if value != 0:
                indices.append(j)
                data.append(value)
        indptr.append(len(indices))
    return CSRMatrix(len(rows), len(cochains), indptr^, indices^, data^)
