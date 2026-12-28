from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_raises,
    assert_true,
)

from mojodec import (
    NullSpace,
    SimplicialComplex,
    TypedComplex,
    cg,
    cohomology_basis,
    d,
    delta,
    flat_torus,
    harmonic_basis,
    jacobi,
    kuhn_grid,
    minres,
    read_mesh,
    whitney_innerproduct,
)
from mojodec.core.cell_set import CellSet
from mojodec.core.cochain import Cochain
from mojodec.core.errors import DecError
from mojodec.core.primality import Primality
from mojodec.core.utils import (
    RealArray,
    dot,
    fget,
    norm2,
    real_vector,
    rows_of,
    take_int_rows,
)
from mojodec.routines.cohomology import _Sparse, _reduce


def _remove_cells(
    dims: List[Int], boxes: List[List[Float64]]
) raises -> SimplicialComplex:
    """A Kuhn grid of the unit square without the triangles whose centroid
    lies in one of the boxes `[x0, x1, y0, y1]`."""
    var m = kuhn_grid(dims)
    var keep = List[Int]()
    for t in range(rows_of(m.elements)):
        var x: Float64 = 0
        var y: Float64 = 0
        # SAFETY: `elements` has a row of 3 vertices per triangle.
        for j in range(3):
            var v = Int(m.elements.unsafe_get(3 * t + j))
            x += fget(m.vertices, v, 0) / 3
            y += fget(m.vertices, v, 1) / 3
        var inside = False
        for ref b in boxes:
            if b[0] < x and x < b[1] and b[2] < y and y < b[3]:
                inside = True
        if not inside:
            keep.append(t)
    return SimplicialComplex(m.vertices, take_int_rows(m.elements, keep))


def _complexes() raises -> List[SimplicialComplex]:
    var out = List[SimplicialComplex]()
    out.append(SimplicialComplex(flat_torus([3, 4], [1.0, 2.0])))
    out.append(SimplicialComplex(flat_torus([3, 3, 3])))
    out.append(SimplicialComplex(read_mesh("tests/meshes/torus_tet.xml")))
    out.append(SimplicialComplex(read_mesh("tests/meshes/sphere3.xml")))
    # a square with two holes, and two squares (the middle column removed)
    out.append(
        _remove_cells([5, 5], [[0.2, 0.4, 0.2, 0.4], [0.6, 0.8, 0.6, 0.8]])
    )
    out.append(_remove_cells([5, 2], [[0.4, 0.6, 0.0, 1.0]]))
    return out^


def test_cocycles_and_cycles() raises:
    # counts equal the Betti numbers; cocycles and cycles are integer, closed
    # and boundaryless exactly, and dual to each other exactly
    var expected: List[List[Int]] = [
        [1, 2, 1],
        [1, 3, 3, 1],
        [1, 1, 0, 0],
        [1, 0, 1],
        [1, 2, 0],
        [2, 0, 0],
    ]
    var complexes = _complexes()
    for c in range(len(complexes)):
        ref sc = complexes[c]
        var n = sc.complex_dimension()
        var betti = sc.betti_numbers()
        for k in range(n + 1):
            assert_equal(betti[k], expected[c][k])
            var B = cohomology_basis(sc, k)
            assert_equal(len(B), betti[k])
            assert_equal(B.k, k)
            for i in range(len(B)):
                ref z = B.cocycles[i].v
                ref cyc = B.cycles[i]
                # SAFETY: `z` and `cyc` have a value per k-simplex; `dz` and
                # `bc` are read over their own size.
                for t in range(z.size):
                    var a = z.unsafe_get(t)
                    var b = cyc.unsafe_get(t)
                    assert_true(a == Float64(Int(a)) and abs(a) <= 1)
                    assert_true(b == Float64(Int(b)) and abs(b) <= 1)
                if k < n:
                    var dz = sc[k].d @ z
                    for t in range(dz.size):
                        assert_equal(dz.unsafe_get(t), 0.0)
                if k > 0:
                    var bc = sc[k].boundary @ cyc
                    for t in range(bc.size):
                        assert_equal(bc.unsafe_get(t), 0.0)
                var p = B.periods(B.cocycles[i])
                for j in range(len(B)):
                    assert_equal(p[j], 1.0 if i == j else 0.0)


def _fit_residual(h: RealArray, basis: List[RealArray]) raises -> Float64:
    """`|h - P h| / |h|`, P the least-squares projection onto the span of
    `basis` (at most three vectors, by Gram-Schmidt)."""
    var q = List[RealArray]()
    for ref b in basis:
        var v = b.copy()
        for ref u in q:
            var c = dot(u, v)
            # SAFETY: The callers pass cochains of one degree on one complex,
            # so `h`, the basis and the vectors made from them all have one
            # size.
            for t in range(v.size):
                v.unsafe_set(t, v.unsafe_get(t) - c * u.unsafe_get(t))
        var s = norm2(v)
        for t in range(v.size):
            v.unsafe_set(t, v.unsafe_get(t) / s)
        q.append(v^)
    var r = h.copy()
    for ref u in q:
        var c = dot(u, r)
        for t in range(r.size):
            r.unsafe_set(t, r.unsafe_get(t) - c * u.unsafe_get(t))
    return norm2(r) / norm2(h)


def _grid_index(v: Int, dims: List[Int]) -> List[Int]:
    var out = List[Int]()
    var rem = v
    for a in range(len(dims)):
        out.append(rem % dims[a])
        rem //= dims[a]
    return out^


def test_constant_forms_on_flat_torus() raises:
    # on a flat torus the harmonic 1-forms are the constant dx_a, whose
    # cochains are h_a times the edge's step along axis a; both the
    # Whitney and the diagonal-star harmonic bases span exactly those
    var dims: List[Int] = [3, 4, 5]
    var lengths: List[Float64] = [1.0, 1.5, 2.0]
    var sc = SimplicialComplex(flat_torus(dims, lengths))
    var E = sc[1].num_simplices
    var constant = List[RealArray]()
    for a in range(3):
        var w = real_vector(E)
        # SAFETY: `simplices` has a row of 2 vertices per edge, and `w` and the
        # harmonic 1-forms have a value per edge, `E` of them.
        for e in range(E):
            var iu = _grid_index(Int(sc[1].simplices.unsafe_get(2 * e)), dims)
            var iv = _grid_index(
                Int(sc[1].simplices.unsafe_get(2 * e + 1)), dims
            )
            var s = (iv[a] - iu[a] + dims[a] + 1) % dims[a] - 1
            w.unsafe_set(e, Float64(s) * lengths[a] / Float64(dims[a]))
        constant.append(w^)
    var W1 = whitney_innerproduct(sc, 1)
    var whitney = harmonic_basis(sc, 1, W1)
    var star = harmonic_basis(sc, 1)
    assert_equal(len(whitney), 3)
    assert_equal(len(star), 3)
    var B = cohomology_basis(sc, 1)
    for i in range(3):
        assert_true(_fit_residual(whitney[i].v, constant) < 1e-12)
        assert_true(_fit_residual(star[i].v, constant) < 1e-12)
        # a constant form is harmonic in both inner products, and the
        # periods fix the combination: the two bases agree
        for t in range(E):
            assert_almost_equal(
                whitney[i].v.unsafe_get(t),
                star[i].v.unsafe_get(t),
                atol=1e-12,
                rtol=0,
            )
        var p = B.periods(whitney[i])
        for j in range(3):
            assert_almost_equal(
                p[j], 1.0 if i == j else 0.0, atol=1e-13, rtol=0
            )
    # 2-forms: closed, and coclosed in the Whitney inner product
    var W2 = whitney_innerproduct(sc, 2)
    var H2 = harmonic_basis(sc, 2, W2)
    var B2 = cohomology_basis(sc, 2)
    assert_equal(len(H2), 3)
    for i in range(3):
        var dh = sc[2].d @ H2[i].v
        assert_true(norm2(dh) < 1e-14)
        var co = sc[2].boundary @ (W2 @ H2[i].v)
        # MINRES stops at 1e-12 relative in its preconditioned norm
        assert_true(norm2(co) < 1e-10 * norm2(H2[i].v))
        var p = B2.periods(H2[i])
        for j in range(3):
            assert_almost_equal(
                p[j], 1.0 if i == j else 0.0, atol=1e-13, rtol=0
            )


def test_top_degree_is_the_volume_form() raises:
    # with the diagonal star (1 / area), the harmonic 2-cochain on a closed
    # surface is the area form over the total area: its period over the
    # fundamental cycle is 1
    var sc = SimplicialComplex(flat_torus([3, 4], [1.0, 2.0]))
    var H = harmonic_basis(sc, 2)
    assert_equal(len(H), 1)
    var area: Float64 = 0
    # SAFETY: The complex has its geometry, so an area per triangle, and the
    # 2-form a value per triangle.
    for t in range(sc[2].num_simplices):
        area += sc[2].primal_volume.unsafe_get(t)
    var sign = 1.0 if H[0].v.unsafe_get(0) > 0 else -1.0
    for t in range(sc[2].num_simplices):
        assert_almost_equal(
            sign * H[0].v.unsafe_get(t) * area,
            sc[2].primal_volume.unsafe_get(t),
            atol=1e-14,
            rtol=0,
        )
    # 0-forms: the indicators of the connected pieces
    var two = _remove_cells([5, 2], [[0.4, 0.6, 0.0, 1.0]])
    var H0 = harmonic_basis(two, 0)
    assert_equal(len(H0), 2)
    var total = real_vector(two[0].num_simplices)
    # SAFETY: `total` and the 0-forms have a value per vertex.
    for ref h in H0:
        for t in range(h.v.size):
            var x = h.v.unsafe_get(t)
            assert_true(x == 0.0 or x == 1.0)
            total.unsafe_set(t, total.unsafe_get(t) + x)
        assert_true(norm2(d(h).v) == 0)
    for t in range(total.size):
        assert_equal(total.unsafe_get(t), 1.0)


def test_square_with_holes() raises:
    # one harmonic 1-form per hole, circulating once around it
    var sc = _remove_cells([5, 5], [[0.2, 0.4, 0.2, 0.4], [0.6, 0.8, 0.6, 0.8]])
    var B = cohomology_basis(sc, 1)
    var M = whitney_innerproduct(sc, 1)
    var star = harmonic_basis(sc, 1)
    var whitney = harmonic_basis(sc, 1, M)
    assert_equal(len(star), 2)
    for i in range(2):
        assert_true(norm2(d(star[i]).v) < 1e-14)
        assert_true(norm2(delta(star[i]).v) < 1e-10 * norm2(star[i].v))
        assert_true(norm2(d(whitney[i]).v) < 1e-14)
        var co = sc[1].boundary @ (M @ whitney[i].v)
        assert_true(norm2(co) < 1e-12 * norm2(whitney[i].v))
        var ps = B.periods(star[i])
        var pw = B.periods(whitney[i])
        for j in range(2):
            var want = 1.0 if i == j else 0.0
            assert_almost_equal(ps[j], want, atol=1e-13, rtol=0)
            assert_almost_equal(pw[j], want, atol=1e-13, rtol=0)
    # a closed cochain is its periods' combination plus an exact part: d of
    # a vertex function changes no period
    var f = real_vector(sc[0].num_simplices)
    # SAFETY: `f` has a value per vertex, and `z` and `df` one per edge.
    for v in range(f.size):
        f.unsafe_set(v, Float64((7 * v) % 11))
    var z = B.cocycles[0].v.copy()
    var df = sc[0].d @ f
    for t in range(z.size):
        z.unsafe_set(t, 3 * z.unsafe_get(t) + df.unsafe_get(t))
    var p = B.periods(Cochain(sc, 1, Primality.PRIMAL, z^))
    assert_almost_equal(p[0], 3.0, atol=1e-12, rtol=0)
    assert_almost_equal(p[1], 0.0, atol=1e-12, rtol=0)


def test_relative_counts_and_duality() raises:
    # relative to the boundary: b_k(K, dK) classes (Lefschetz: b_(n-k)),
    # cocycles zero on the boundary and closed, cycles with boundary in
    # it, pairing the identity
    var complexes = List[SimplicialComplex]()
    complexes.append(
        _remove_cells([5, 5], [[0.2, 0.4, 0.2, 0.4], [0.6, 0.8, 0.6, 0.8]])
    )
    complexes.append(_remove_cells([5, 2], [[0.4, 0.6, 0.0, 1.0]]))
    complexes.append(SimplicialComplex(read_mesh("tests/meshes/torus_tet.xml")))
    complexes.append(SimplicialComplex(kuhn_grid([2, 2, 2])))
    for ref sc in complexes:
        var n = sc.complex_dimension()
        var bd = sc.boundary_cells()
        var rel = sc.relative_betti_numbers()
        var b = sc.betti_numbers()
        for k in range(n + 1):
            assert_equal(rel[k], b[n - k])
            var B = cohomology_basis(sc, k, bd)
            assert_equal(len(B), rel[k])
            var on_bd = bd[k].mask()
            for i in range(len(B)):
                ref z = B.cocycles[i].v
                ref c = B.cycles[i]
                for t in range(z.size):
                    if on_bd[t]:
                        # SAFETY: `z` and `c` have a value per k-simplex; `dz`
                        # and `bc` are read over their own size.
                        assert_equal(z.unsafe_get(t), 0.0)
                        assert_equal(c.unsafe_get(t), 0.0)
                if k < n:
                    var dz = sc[k].d @ z
                    for t in range(dz.size):
                        assert_equal(dz.unsafe_get(t), 0.0)
                if k > 0:
                    var below = bd[k - 1].mask()
                    var bc = sc[k].boundary @ c
                    for t in range(bc.size):
                        if not below[t]:
                            assert_equal(bc.unsafe_get(t), 0.0)
                var p = B.periods(B.cocycles[i])
                for j in range(len(B)):
                    assert_equal(p[j], 1.0 if i == j else 0.0)


def test_dirichlet_harmonic_forms() raises:
    # on a square with two holes, the Dirichlet harmonic 1-forms are d u,
    # u piecewise linear, harmonic inside, 1 on one hole and 0 on the other
    # boundaries
    var sc = _remove_cells([5, 5], [[0.2, 0.4, 0.2, 0.4], [0.6, 0.8, 0.6, 0.8]])
    var bd = sc.boundary_cells()
    var W1 = whitney_innerproduct(sc, 1)
    var H = harmonic_basis(sc, 1, W1, bd)
    var Hs = harmonic_basis(sc, 1, bd)
    assert_equal(len(H), 2)
    assert_equal(len(Hs), 2)
    var K = sc[0].d.transpose() @ W1 @ sc[0].d
    var on_bd = bd[0].mask()
    var free = List[Int]()
    for v in range(sc[0].num_simplices):
        if not on_bd[v]:
            free.append(v)
    var du = List[RealArray]()
    # SAFETY: `u` and `rhs_full` have a value per vertex, and `free` holds
    # vertices; `rhs` and `uf` have a value per entry of `free`.
    for hole in range(2):
        var lo = 0.2 if hole == 0 else 0.6
        var u = real_vector(sc[0].num_simplices)
        for v in range(sc[0].num_simplices):
            var x = fget(sc.vertices(), v, 0)
            var y = fget(sc.vertices(), v, 1)
            var eps = 1e-12
            if (
                on_bd[v]
                and lo - eps <= x
                and x <= lo + 0.2 + eps
                and lo - eps <= y
                and y <= lo + 0.2 + eps
            ):
                u.unsafe_set(v, 1.0)
        # K_ff u_f = -K_fb u_b
        var rhs_full = K @ u
        var rhs = real_vector(len(free))
        for i in range(len(free)):
            rhs.unsafe_set(i, -rhs_full.unsafe_get(free[i]))
        var Kf = K.select(free, free)
        var uf = cg(Kf, rhs, M=jacobi(Kf), rtol=1e-14).take_x()
        for i in range(len(free)):
            u.unsafe_set(free[i], uf.unsafe_get(i))
        du.append(sc[0].d @ u)
    var on_bd1 = bd[1].mask()
    for i in range(2):
        assert_true(_fit_residual(H[i].v, du) < 1e-10)
        # SAFETY: The 1-forms have a value per edge; `dl` is read over its own
        # size.
        for t in range(H[i].v.size):
            if on_bd1[t]:
                assert_equal(H[i].v.unsafe_get(t), 0.0)
                assert_equal(Hs[i].v.unsafe_get(t), 0.0)
        assert_true(norm2(d(Hs[i]).v) < 1e-14)
        # coclosed at the interior vertices
        var dl = delta(Hs[i]).v.copy()
        for v in range(dl.size):
            if not on_bd[v]:
                assert_true(abs(dl.unsafe_get(v)) < 1e-9 * norm2(Hs[i].v))
    # 2-forms: one class per piece; with the star it is the area form
    var H2 = harmonic_basis(sc, 2, bd)
    assert_equal(len(H2), 1)
    var area: Float64 = 0
    # SAFETY: There is an area and a value of the 2-form per triangle.
    for t in range(sc[2].num_simplices):
        area += sc[2].primal_volume.unsafe_get(t)
    for t in range(sc[2].num_simplices):
        assert_almost_equal(
            abs(H2[0].v.unsafe_get(t)) * area,
            sc[2].primal_volume.unsafe_get(t),
            atol=1e-12,
            rtol=0,
        )
    assert_equal(len(harmonic_basis(sc, 0, bd)), 0)


def test_typed() raises:
    var sc = _remove_cells([4, 4], [[0.25, 0.5, 0.25, 0.5]])
    var tc = TypedComplex[2](sc)
    var H = harmonic_basis[1](tc)
    var Hw = harmonic_basis(tc, whitney_innerproduct[1](tc))
    var U = harmonic_basis(sc, 1)
    var Uw = harmonic_basis(sc, 1, whitney_innerproduct(sc, 1))
    assert_equal(len(H), 1)
    assert_equal(len(Hw), 1)
    # SAFETY: All are 1-forms on one mesh, with a value per edge.
    for t in range(U[0].v.size):
        assert_equal(H[0].v.unsafe_get(t), U[0].v.unsafe_get(t))
        assert_equal(Hw[0].v.unsafe_get(t), Uw[0].v.unsafe_get(t))
    var bd = sc.boundary_cells()
    var R = harmonic_basis[1](tc, bd)
    var Rw = harmonic_basis(tc, whitney_innerproduct[1](tc), bd)
    var UR = harmonic_basis(sc, 1, bd)
    assert_equal(len(R), 1)
    assert_equal(len(Rw), 1)
    for t in range(UR[0].v.size):
        assert_equal(R[0].v.unsafe_get(t), UR[0].v.unsafe_get(t))
    var other = TypedComplex[2](_remove_cells([4, 4], [[0.25, 0.5, 0.25, 0.5]]))
    with assert_raises(check=lambda (e: DecError): e.kind == .mismatch):
        _ = harmonic_basis(tc, whitney_innerproduct[1](other))


def test_errors() raises:
    var sc = SimplicialComplex(flat_torus([3, 3]))
    with assert_raises(check=lambda (e: DecError): e.kind == .index):
        _ = cohomology_basis(sc, 3)
    with assert_raises(check=lambda (e: DecError): e.kind == .index):
        _ = cohomology_basis(sc, -1)
    with assert_raises(check=lambda (e: DecError): e.kind == .index):
        _ = harmonic_basis(sc, 3)
    with assert_raises(check=lambda (e: DecError): e.kind == .shape):
        _ = harmonic_basis(sc, 1, whitney_innerproduct(sc, 0))
    var square = SimplicialComplex(kuhn_grid([2, 2]))
    var tops = CellSet.top_cells(square)  # triangles without their edges
    with assert_raises(check=lambda (e: DecError): e.kind == .topology):
        _ = cohomology_basis(square, 1, tops)
    with assert_raises(check=lambda (e: DecError): e.kind == .topology):
        _ = harmonic_basis(square, 1, tops)
    var B = cohomology_basis(sc, 1)
    with assert_raises(check=lambda (e: DecError): e.kind == .mismatch):
        _ = B.periods(sc.get_cochain(2))
    # an elimination that needs the multiple 3/2 raises
    var a = _Sparse()
    a.idx.append(0)
    a.val.append(2)
    var b = _Sparse()
    b.idx.append(0)
    b.val.append(3)
    var cols = List[_Sparse]()
    cols.append(a^)
    cols.append(b^)
    with assert_raises(check=lambda (e: DecError): e.kind == .topology):
        _ = _reduce(cols, 1, List[Bool](), "test")


def test_harmonic_forms_as_null_space() raises:
    # the Hodge Laplacian on 1-forms of the flat 2-torus, in stiffness form
    # (symmetric): K = d1^T star2 d1 + star1 d0 star0^-1 d0^T star1. Its
    # kernel is the harmonic forms, two of them
    var sc = SimplicialComplex(flat_torus([5, 4], [1.0, 1.5]))
    ref d0 = sc[0].d
    ref d1 = sc[1].d
    var g = sc[1].star @ d0
    var K = d1.transpose() @ (sc[2].star @ d1) + g @ (
        sc[0].star_inv @ g.transpose()
    )
    var H = harmonic_basis(sc, 1)
    assert_equal(len(H), 2)
    var vectors = List[RealArray]()
    for ref h in H:
        vectors.append(h.v.copy())
    var ns = NullSpace(vectors)
    var E = sc[1].num_simplices
    var b = real_vector(E)
    # SAFETY: `b`, `Pb` and `r` have a value per edge, `E` of them.
    for e in range(E):
        b.unsafe_set(e, Float64((e * 7) % 11) - 5.0)
    # b has a harmonic part: no solution, and MINRES alone stalls
    assert_true(not minres(K, b, rtol=1e-10, maxiter=2000).converged())
    # with the kernel, the least-squares solution orthogonal to it
    for solver in range(2):
        var res = minres(K, b, rtol=1e-10, nullspace=ns) if solver == 0 else cg(
            K, b, rtol=1e-10, nullspace=ns
        )
        assert_true(res.converged())
        for i in range(2):
            # the iterates stay orthogonal to the kernel, to rounding
            assert_true(abs(dot(ns.vector(i), res.x)) < 1e-12 * norm2(res.x))
        var Pb = b.copy()
        ns.remove_from(Pb)
        var r = K @ res.x
        for e in range(E):
            r.unsafe_set(e, Pb.unsafe_get(e) - r.unsafe_get(e))
        assert_true(norm2(r) <= 2e-10 * norm2(Pb))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
