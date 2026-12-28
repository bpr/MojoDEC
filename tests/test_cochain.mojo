from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_raises,
    assert_true,
)


from mojodec.core.errors import DecError
from mojodec.core.iarray import IntArray
from mojodec.core.utils import int_array_from_string
from mojodec.core.simplex import Simplex
from mojodec.core.simplicial_complex import SimplicialComplex
from mojodec.core.cochain import (
    Cochain,
    d,
    delta,
    laplace_beltrami,
    laplace_derham,
    star,
)
from molina.sparse import CSRMatrix
from mojodec.core.primality import Primality
from mojodec.core.subset import Subset
from mojodec.core.utils import real_array_from_string
from molina.real_array import RealArray


def I(s: String) raises -> IntArray:
    return int_array_from_string(s)


def R(s: String) raises -> RealArray:
    return real_array_from_string(s)


def all_cases() raises -> List[SimplicialComplex]:
    var out = List[SimplicialComplex]()
    out.append(SimplicialComplex(R("[[0],[1]]"), I("[[0,1]]")))
    out.append(SimplicialComplex(R("[[1],[0]]"), I("[[1,0]]")))
    out.append(
        SimplicialComplex(
            R("[[0,0],[1,0],[0.5,0.8660254037844386]]"), I("[[0,1,2]]")
        )
    )
    out.append(
        SimplicialComplex(
            R("[[0,0,0],[0,1,1],[1,0,1],[1,1,0]]"), I("[[0,1,2,3]]")
        )
    )
    out.append(
        SimplicialComplex(
            R("[[0,0],[1,0],[1,1],[0,1],[0.5,0.5]]"),
            I("[[0,1,4],[1,2,4],[2,3,4],[0,4,3]]"),
        )
    )
    out.append(SimplicialComplex(R("[[0],[1],[2]]"), I("[[0,1],[1,2]]")))
    out.append(
        SimplicialComplex(R("[[0],[1],[2],[3]]"), I("[[0,1],[1,2],[2,3]]"))
    )
    return out^


def test_three_edges() raises:
    var sc = SimplicialComplex(R("[[0],[1],[2],[3]]"), I("[[0,1],[1,2],[2,3]]"))
    var f0 = sc.get_cochain(0)
    assert_true(f0.complex.is_same(sc))
    assert_equal(f0.k, 0)
    assert_true(f0.primality() == Primality.PRIMAL)
    for i in range(4):
        assert_equal(f0[i], 0.0)
        f0[i] = 10.0
    var f1 = d(f0)
    assert_equal(f1.k, 1)
    assert_true(f1.primality().is_primal())
    assert_equal(f1.v.size, 3)
    for i in range(3):
        assert_equal(f1[i], 0.0)


def test_get_set() raises:
    var sc = SimplicialComplex(
        R("[[0,0],[1,0],[0.5,0.8660254037844386]]"), I("[[0,1,2]]")
    )
    var c0 = sc.get_cochain(0)
    c0[Simplex([0], 0)] = 10.0
    c0[Simplex([1], 0)] = 20.0
    c0[Simplex([2], 1)] = 30.0
    assert_equal(c0[Simplex([0], 0)], 10.0)
    assert_equal(c0[Simplex([1], 1)], -20.0)
    assert_equal(c0[Simplex([2], 1)], 30.0)
    assert_equal(c0[0], 10.0)
    assert_equal(c0[1], 20.0)
    assert_equal(c0[2], -30.0)


def test_kinds_must_match() raises:
    """Arithmetic and indexing reject cochains and simplices of another
    kind, instead of reading past the end of the values."""
    var sc = SimplicialComplex(
        R("[[0,0],[1,0],[1,1],[0,1]]"), I("[[0,1,3],[1,2,3]]")
    )
    var p0 = sc.get_cochain(0)  # 4 vertices
    var d0 = sc.get_cochain(0, .DUAL)  # 2 triangles
    with assert_raises(check=lambda (e: DecError): e.kind == .mismatch):
        _ = p0 + d0
    with assert_raises(check=lambda (e: DecError): e.kind == .mismatch):
        _ = d0 - p0
    # the same size (5 edges each way) is still a different kind
    with assert_raises(check=lambda (e: DecError): e.kind == .mismatch):
        _ = sc.get_cochain(1) + sc.get_cochain(1, .DUAL)
    with assert_raises(check=lambda (e: DecError): e.kind == .mismatch):
        p0.overwrite(Subset.full(sc, 0), d0)
    with assert_raises(check=lambda (e: DecError): e.kind == .mismatch):
        _ = sc.get_cochain_basis(1) + sc.get_cochain_basis(1, .DUAL)
    # a dual 0-cochain is indexed by triangles, a primal one by vertices
    d0[Simplex([0, 1, 3])] = 2.0
    assert_equal(d0[0], 2.0)
    assert_equal(d0[Simplex([0, 1, 3])], 2.0)
    with assert_raises(check=lambda (e: DecError): e.kind == .mismatch):
        _ = d0[Simplex([0])]
    with assert_raises(check=lambda (e: DecError): e.kind == .mismatch):
        p0[Simplex([0, 1])] = 1.0
    with assert_raises(check=lambda (e: DecError): e.kind == .mismatch):
        _ = p0[Simplex([0, 1, 3])]


def test_d() raises:
    for ref sc in all_cases():
        for p in range(sc.complex_dimension()):
            var df = d(sc.get_cochain_basis(p))
            assert_equal((df.v - sc[p].d).max_abs(), 0.0)
            assert_equal(d(df).v.max_abs(), 0.0)


def test_dual_d() raises:
    for ref sc in all_cases():
        var N = sc.complex_dimension()
        for p in range(N):
            var df = d(sc.get_cochain_basis(p, .DUAL))
            var sign: Float64 = -1.0 if (N - p) % 2 == 1 else 1.0
            assert_equal((df.v - sc[N - p].boundary * sign).max_abs(), 0.0)
            assert_equal(d(df).v.max_abs(), 0.0)


def test_star() raises:
    for ref sc in all_cases():
        var N = sc.complex_dimension()
        for p in range(N):
            var wellcentered = True
            # SAFETY: The complexes have their geometry: a dual volume per
            # simplex.
            for i in range(sc[p].num_simplices):
                if sc[p].dual_volume.unsafe_get(i) <= 0:
                    wellcentered = False
            if not wellcentered:
                continue
            var result = star(star(sc.get_cochain_basis(p))).v.copy()
            var sign: Float64 = -1.0 if (p * (N - p)) % 2 == 1 else 1.0
            var diff = result - CSRMatrix.identity(sc[p].num_simplices) * sign
            assert_almost_equal(diff.max_abs(), 0.0, atol=1e-15, rtol=0)


def test_laplacian() raises:
    for ref sc in all_cases():
        var f = sc.get_cochain_basis(0)
        assert_almost_equal(
            (laplace_beltrami(f) - laplace_derham(f)).v.max_abs(),
            0.0,
            atol=1e-13,
            rtol=0,
        )


def test_laplacian_is_positive_in_every_dimension() raises:
    # PyDEC's dual d sign made delta d negative semidefinite in 1-D and 3-D
    for ref sc in all_cases():
        for i in range(sc[0].num_simplices):
            var f = sc.get_cochain(0)
            f[i] = 1.0
            assert_true(laplace_beltrami(f)[i] > 0)


def test_zero_dual_volumes_raise() raises:
    # the diagonals of simplicial_grid_2d are hypotenuses of right
    # triangles, with zero dual volume; delta once returned NaN there
    from mojodec.routines.mesh_generation import simplicial_grid_2d

    var sc = SimplicialComplex(simplicial_grid_2d(2))
    var f = sc.get_cochain(0)
    f[0] = 1.0
    var df = d(f)
    var w = sc.get_cochain(2)
    w[0] = 1.0
    # delta on 2-cochains needs star_inv on edges
    with assert_raises(check=lambda (e: DecError): e.kind == .geometry):
        _ = delta(w)
    with assert_raises(check=lambda (e: DecError): e.kind == .geometry):
        _ = star(star(df))
    with assert_raises(check=lambda (e: DecError): e.kind == .geometry):
        sc[1].require_finite_star_inv()
    # the 0-form Laplacian needs it only on vertices, which are fine
    _ = delta(df)
    sc[0].require_finite_star_inv()


def test_basis_matches_vector() raises:
    var sc = all_cases()[3]
    var L = laplace_derham(sc.get_cochain_basis(1)).v.copy()
    var c = sc.get_cochain(1)
    for i in range(c.v.size):
        c[i] = Float64(i + 1)
    var Lc = laplace_derham(c)
    var Lv = L @ c.v
    # SAFETY: `L` is square, with a row per 1-simplex, so `Lv` has the size of
    # `c.v`.
    for i in range(c.v.size):
        assert_almost_equal(Lc[i], Lv.unsafe_get(i), atol=1e-13, rtol=0)
    var h = delta(c)
    assert_equal(h.k, 0)


def test_values_are_counted_where_used() raises:
    var sc = SimplicialComplex(
        real_array_from_string("[[0,0],[1,0],[1,1],[0,1]]"),
        int_array_from_string("[[0,1,3],[1,2,3]]"),
    )
    var short = Cochain(sc, 1, .PRIMAL, RealArray.zeros(2))
    with assert_raises(check=lambda (e: DecError): e.kind == .shape):
        _ = short[Simplex([2, 3])]
    with assert_raises(check=lambda (e: DecError): e.kind == .shape):
        short[Simplex([2, 3])] = 1.0
    # a dual 2-cochain has a value per vertex
    var dual = Cochain(sc, 2, .DUAL, RealArray.zeros(3))
    with assert_raises(check=lambda (e: DecError): e.kind == .shape):
        _ = dual[Simplex([3])]


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
