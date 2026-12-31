from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_raises,
    assert_true,
)

from mojodec import (
    BlockDiagonal,
    Relaxation,
    SimplicialComplex,
    SimplicialMesh,
    SmoothedAggregation,
    auxiliary_space,
    cg,
    cohomology_basis,
    derham_map,
    form_index_sets,
    harmonic_basis,
    icosphere,
    jacobi,
    kuhn_grid,
    minres,
    nodal_interpolation,
    read_gmsh,
    read_mesh,
    refine,
    whitney_innerproduct,
)
from molina.sparse import CSRMatrix
from mojodec.core.cell_set import CellSet
from mojodec.core.errors import DecError
from mojodec.core.utils import (
    cols_of,
    dot,
    int_array_from_rows,
    norm2,
    probe_vector,
    real_array_from_rows,
    real_vector,
)


struct _Problem(Movable):
    """`A = mass + d^T M_{k+1} d` with `mass = alpha M_k`, on the k-simplices
    that are not in `fixed`."""

    var A: CSRMatrix
    var mass: CSRMatrix
    var rows: List[Int]

    def __init__(
        out self,
        sc: SimplicialComplex,
        k: Int,
        alpha: Float64,
        fixed: Optional[CellSet] = None,
    ) raises:
        var rows = List[Int]()
        for i in range(sc[k].num_simplices):
            if fixed and i in fixed.value()[k]:
                continue
            rows.append(i)
        self.mass = (whitney_innerproduct(sc, k) * alpha).select(rows, rows)
        var S = whitney_innerproduct(sc, k + 1)
        var stiffness = sc[k].d.transpose() @ S @ sc[k].d
        self.A = self.mass + stiffness.select(rows, rows)
        self.rows = rows^

    def jacobi_iterations(self) raises -> Int:
        var b = probe_vector(self.A.nrows, 3)
        return cg(self.A, b, M=jacobi(self.A), rtol=1e-8).iterations


def _gmsh_cube() raises -> SimplicialComplex:
    """An unstructured mesh of the unit cube."""
    var msh = read_gmsh("tests/meshes/gmsh/cube_v41.msh").reorder_vertices()
    return SimplicialComplex(msh.mesh())


def _solid_torus() raises -> SimplicialComplex:
    """A mesh of tetrahedra with a tunnel through it."""
    return SimplicialComplex(read_mesh("tests/meshes/torus_tet.xml"))


def _linear(x: List[Float64]) -> Float64:
    var s = 0.3
    for c in range(len(x)):
        s += (Float64(c) - 0.7) * x[c]
    return s


def test_nodal_interpolation_is_the_derham_map() raises:
    # the integrals of f dx^I for f linear, exact by quadrature of degree 1
    var complexes = List[SimplicialComplex]()
    complexes.append(SimplicialComplex(kuhn_grid([3, 2])))
    complexes.append(_gmsh_cube())
    complexes.append(SimplicialComplex(icosphere(1)))  # a surface in space
    for ref sc in complexes:
        var N = cols_of(sc.vertices())
        var values = derham_map(
            sc, 0, 1, lambda (x: List[Float64]) -> List[Float64]: [_linear(x)]
        )
        for k in range(sc.complex_dimension() + 1):
            var Pi = nodal_interpolation(sc, k)
            assert_equal(len(Pi), len(form_index_sets(N, k)))
            for I in range(len(Pi)):

                def omega(x: List[Float64]) {I, imm Pi} -> List[Float64]:
                    var w = List[Float64](length=len(Pi), fill=0)
                    w[I] = _linear(x)
                    return w^

                var want = derham_map(sc, k, 1, omega)
                var got = Pi[I] @ values.v
                for i in range(got.size):
                    assert_almost_equal(
                        got.unsafe_get(i),
                        want.v.unsafe_get(i),
                        atol=1e-14,
                        rtol=0,
                    )


def test_iterations_do_not_grow_with_the_mesh() raises:
    # an unstructured cube and two refinements of it, for edges and faces;
    # Jacobi's count doubles with each
    var sc = _gmsh_cube()
    var counts = List[List[Int]]([List[Int](), List[Int]()])
    for step in range(3):
        for k in range(1, 3):
            var p = _Problem(sc, k, 1.0)
            var M = auxiliary_space(p.A, sc, k, mass=p.mass)
            var res = cg(p.A, probe_vector(p.A.nrows, 3), M=M, rtol=1e-8)
            assert_true(res.converged())
            counts[k - 1].append(res.iterations)
            if step == 2:
                assert_true(p.jacobi_iterations() > 20 * res.iterations)
        if step < 2:
            sc = refine(sc).fine.copy()
    for ref c in counts:
        assert_true(
            c[2] <= 14 and c[2] <= c[0] + 4, String(t"{c[0]} {c[1]} {c[2]}")
        )


def test_every_dimension() raises:
    # edges of plane grids and of a sphere, and every degree in 4D
    var plane = SimplicialComplex(kuhn_grid([20, 16]))
    var sphere = SimplicialComplex(icosphere(3))
    var four = SimplicialComplex(kuhn_grid([2, 2, 2, 2]))
    for alpha in [1.0, 1e-4]:
        for ref sc in [plane.copy(), sphere.copy(), four.copy()]:
            for k in range(1, sc.complex_dimension()):
                var p = _Problem(sc, k, alpha)
                var M = auxiliary_space(p.A, sc, k, mass=p.mass)
                var res = cg(p.A, probe_vector(p.A.nrows, 3), M=M, rtol=1e-8)
                assert_true(res.converged())
                assert_true(
                    res.iterations <= 13,
                    String(t"{k} {alpha}: {res.iterations}"),
                )


def test_small_mass_and_zero_trace() raises:
    # nine orders of magnitude, where the mass term is lost in the rounding
    # of the rest; free and fixed boundaries, and one fixed face
    var sc = refine(_gmsh_cube()).fine.copy()
    var bottom = List[Int]()
    ref V = sc.vertices()
    ref triangles = sc[2].simplices
    # SAFETY: `sc[2]` has rows of three vertices, and `V` rows of three
    # coordinates.
    for t in range(sc[2].num_simplices):
        var on = True
        for j in range(3):
            var v = Int(triangles.unsafe_get(3 * t + j))
            on = on and V.unsafe_get(3 * v + 2) == 0
        if on:
            bottom.append(t)
    assert_true(len(bottom) > 0)
    var face = sc.closure(CellSet.from_lists(sc, [[], [], bottom^, []]))
    var conditions = List[Optional[CellSet]]()
    conditions.append(None)
    conditions.append(sc.boundary_cells())
    conditions.append(face^)
    for ref fixed in conditions:
        for k in range(1, 3):
            for alpha in [1e-9, 1e-3, 1e3]:
                var p = _Problem(sc, k, alpha, fixed.copy())
                var M = auxiliary_space(
                    p.A, sc, k, mass=p.mass, fixed=fixed.copy()
                )
                var res = cg(p.A, probe_vector(p.A.nrows, 3), M=M, rtol=1e-8)
                assert_true(res.converged(), String(t"{k} {alpha}"))
                assert_true(
                    res.iterations <= 20,
                    String(t"{k} {alpha}: {res.iterations}"),
                )


def test_harmonic_forms_of_a_tunnel() raises:
    # the closed 1-form around the tunnel is no gradient, and with a small
    # mass term CG has to find it by itself, unless it is given
    var sc = _solid_torus()
    var h = harmonic_basis(sc, 1, whitney_innerproduct(sc, 1))
    assert_equal(len(h), 1)
    var b = probe_vector(sc[1].num_simplices, 3)
    var with_it = List[Int]()
    for alpha in [1.0, 1e-8]:
        var p = _Problem(sc, 1, alpha)
        var M = auxiliary_space(p.A, sc, 1, mass=p.mass, harmonic=h)
        var res = cg(p.A, b, M=M, rtol=1e-8, ritz=True)
        assert_true(res.converged())
        with_it.append(res.iterations)
        assert_true(res.ritz_values.value()[0] > 0.1)
    assert_true(
        with_it[1] <= with_it[0] + 3, String(t"{with_it[0]} {with_it[1]}")
    )
    var p = _Problem(sc, 1, 1e-8)
    var M = auxiliary_space(p.A, sc, 1, mass=p.mass)
    var without = cg(p.A, b, M=M, rtol=1e-8).iterations
    assert_true(without > 2 * with_it[1], String(without))
    # any closed form of the class will do, less well
    var z = cohomology_basis(sc, 1).cocycles.copy()
    var N = auxiliary_space(p.A, sc, 1, mass=p.mass, harmonic=z)
    assert_true(cg(p.A, b, M=N, rtol=1e-8).iterations < without)
    # the reason: one eigenvalue as small as the mass term, and just one
    var q = _Problem(sc, 1, 1e-3)
    var res = cg(
        q.A,
        b,
        M=auxiliary_space(q.A, sc, 1, mass=q.mass),
        rtol=1e-8,
        ritz=True,
    )
    ref ritz = res.ritz_values.value()
    assert_true(ritz[0] < 1e-3)
    assert_true(ritz[1] > 0.5)


def test_jumping_coefficients() raises:
    # a ball of another material in the unstructured cube, in either term
    var sc = refine(_gmsh_cube()).fine.copy()
    var inside = List[Bool]()
    for e in range(sc[3].num_simplices):
        var distance2 = 0.0
        for c in range(3):
            var x = 0.0
            for t in range(4):
                x += sc.vertices()[Int(sc[3].simplices[e, t]), c] / 4
            distance2 += (x - 0.45) ** 2
        inside.append(distance2 < 0.09)
    for k in [1, 2]:
        for jump in [1e4, 1e-4]:
            for in_mass in [False, True]:
                var ones = List[Float64](length=len(inside), fill=1)
                var ball = [jump if b else 1.0 for b in inside]
                ref a = ones if in_mass else ball
                ref b = ball if in_mass else ones
                var mass = whitney_innerproduct(sc, k, b)
                var S = whitney_innerproduct(sc, k + 1, a)
                var A = mass + sc[k].d.transpose() @ S @ sc[k].d
                var M = auxiliary_space(A, sc, k, mass=mass)
                var res = cg(A, probe_vector(A.nrows, 3), M=M, rtol=1e-8)
                assert_true(res.converged())
                assert_true(
                    res.iterations <= 25,
                    String(t"k {k} jump {jump}: {res.iterations}"),
                )


def test_without_a_mass_term() raises:
    # d^T M d alone, singular: a consistent system converges, and to a
    # solution
    for ref sc in [_gmsh_cube(), _solid_torus()]:
        for k in range(1, 3):
            var p = _Problem(sc, k, 0.0)
            var n = p.A.nrows
            var M = auxiliary_space(p.A, sc, k, mass=CSRMatrix(n, n))
            var b = p.A @ probe_vector(n, 3)
            var res = cg(p.A, b, M=M, rtol=1e-10)
            assert_true(res.converged(), String(res.stop))
            assert_true(res.iterations <= 18, String(res.iterations))
            var r = p.A @ res.x
            for i in range(n):
                r.unsafe_set(i, r.unsafe_get(i) - b.unsafe_get(i))
            assert_true(norm2(r) <= 1e-9 * norm2(b))


def test_symmetric_positive_definite() raises:
    var sc = _solid_torus()
    var h = harmonic_basis(sc, 1)
    for k in range(1, 3):
        var p = _Problem(sc, k, 0.1)
        var n = p.A.nrows
        var x = probe_vector(n, 1)
        var y = probe_vector(n, 2)
        for relaxation in [Relaxation.chebyshev, Relaxation.gauss_seidel]:
            var forms = h.copy() if k == 1 else type_of(h)()
            var M = auxiliary_space(
                p.A,
                sc,
                k,
                mass=p.mass,
                harmonic=forms,
                relaxation=relaxation,
            )
            var Mx = real_vector(n)
            var My = real_vector(n)
            M.apply_into(x, Mx)
            M.apply_into(y, My)
            var scale = norm2(y) * norm2(Mx)
            assert_almost_equal(
                dot(y, Mx), dot(x, My), atol=1e-12 * scale, rtol=0
            )
            assert_true(dot(x, Mx) > 0)
            assert_true(dot(y, My) > 0)


def test_mixed_hodge_laplacian_block_preconditioner() raises:
    # Arnold-Falk-Winther without a refinement hierarchy: MINRES on the mixed
    # 1-form problem of an unstructured cube. The count grows as algebraic
    # multigrid gains levels (20, 36, 52), but Jacobi's doubles
    var sc = _gmsh_cube()
    for step in range(2):
        if step == 1:
            sc = refine(sc).fine.copy()
        var M0 = whitney_innerproduct(sc, 0)
        var M1 = whitney_innerproduct(sc, 1)
        var B = M1 @ sc[0].d
        var S = sc[1].d.transpose() @ whitney_innerproduct(sc, 2) @ sc[1].d
        var blocks = List[List[Optional[CSRMatrix]]]()
        blocks.append([Optional(M0 * -1.0), Optional(B.transpose())])
        blocks.append([Optional(B.copy()), Optional(S.copy())])
        var K = CSRMatrix.bmat(blocks)
        var P = BlockDiagonal(
            SmoothedAggregation(M0 + sc[0].d.transpose() @ B),
            auxiliary_space(M1 + S, sc, 1, mass=M1),
        )
        var b = probe_vector(K.nrows, 3)
        var res = minres(K, b, M=P, rtol=1e-10)
        assert_true(res.converged())
        assert_true(res.iterations <= [24, 42][step], String(res.iterations))
        var plain = minres(K, b, M=jacobi(K), rtol=1e-10)
        assert_true(res.iterations * 6 < plain.iterations)


def test_vertices_without_elements() raises:
    # Gmsh files often have some; vertex 0 here
    var x = real_array_from_rows(
        [[9.0, 9.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    )
    var t = int_array_from_rows([[1, 2, 3], [2, 4, 3]], 3)
    var sc = SimplicialComplex(SimplicialMesh(x, t))
    for _ in range(4):
        sc = refine(sc).fine.copy()
    assert_true(sc.vertices().size // 2 > sc[0].num_simplices)
    var p = _Problem(sc, 1, 1.0)
    var M = auxiliary_space(p.A, sc, 1, mass=p.mass)
    var res = cg(p.A, probe_vector(p.A.nrows, 3), M=M, rtol=1e-8)
    assert_true(res.converged())
    assert_true(res.iterations <= 12, String(res.iterations))


def test_errors() raises:
    var sc = SimplicialComplex(kuhn_grid([2, 2, 2]))
    var p = _Problem(sc, 1, 1.0)
    var n = p.A.nrows
    with assert_raises(check=lambda (e: DecError): e.kind == .index):
        _ = auxiliary_space(p.A, sc, 0, mass=p.mass)
    with assert_raises(check=lambda (e: DecError): e.kind == .index):
        _ = auxiliary_space(p.A, sc, 3, mass=p.mass)
    with assert_raises(check=lambda (e: DecError): e.kind == .index):
        _ = nodal_interpolation(sc, 4)
    with assert_raises(check=lambda (e: DecError): e.kind == .shape):
        _ = auxiliary_space(p.A, sc, 2, mass=p.mass)
    with assert_raises(check=lambda (e: DecError): e.kind == .shape):
        _ = auxiliary_space(p.A, sc, 1, mass=CSRMatrix(n, 1))
    with assert_raises(check=lambda (e: DecError): e.kind == .shape):
        _ = auxiliary_space(p.A, sc, 1, mass=p.mass, fixed=sc.boundary_cells())
    with assert_raises(check=lambda (e: DecError): e.kind == .not_definite):
        _ = auxiliary_space(p.A * -1.0, sc, 1, mass=p.mass)
    var other = SimplicialComplex(kuhn_grid([2, 2, 1]))
    with assert_raises(check=lambda (e: DecError): e.kind == .mismatch):
        _ = auxiliary_space(
            p.A, sc, 1, mass=p.mass, fixed=other.boundary_cells()
        )
    var plane = SimplicialComplex(kuhn_grid([2, 2]))
    with assert_raises(check=lambda (e: DecError): e.kind == .mismatch):
        _ = auxiliary_space(
            p.A, sc, 1, mass=p.mass, fixed=plane.boundary_cells()
        )
    var one = derham_map(
        sc, 2, 0, lambda (x: List[Float64]) -> List[Float64]: [1.0, 0.0, 0.0]
    )
    with assert_raises(check=lambda (e: DecError): e.kind == .mismatch):
        _ = auxiliary_space(p.A, sc, 1, mass=p.mass, harmonic=[one.copy()])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
