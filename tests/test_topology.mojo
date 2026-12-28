from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)


from mojodec.core.errors import DecError
from mojodec.core.utils import int_array_from_string
from mojodec.core.abstract_simplicial_complex import AbstractSimplicialComplex
from mojodec.core.cell_set import CellComplex, CellSet
from mojodec.core.chain_complex import ChainComplex
from mojodec.core.mesh import RegularCubeMesh
from mojodec.core.regular_cube_complex import RegularCubeComplex
from mojodec.core.simplex import Simplex
from mojodec.core.simplicial_complex import SimplicialComplex
from mojodec.core.subset import Subset
from mojodec.routines.io.meshio import read_mesh
from mojodec.core.mesh import SimplicialMesh
from mojodec.core.utils import (
    IntArray,
    cols_of,
    iget,
    iset,
    rows_of,
    sort_each_row,
)
from mojodec.routines.simplex_array import (
    coherent_orientation,
    simplex_array_parity,
)
from mojodec.routines.mesh_generation import (
    icosphere,
    orient_coherently,
    simplicial_grid_2d,
)
from mojodec.routines.topology import (
    boundary_of,
    closure_of,
    interior_of,
    link_of,
    star_of,
)
from mojodec.core.utils import real_array, real_array_from_string


def triangle() raises -> SimplicialComplex:
    return SimplicialComplex(
        real_array_from_string("[[0,0],[1,0],[0,1]]"),
        int_array_from_string("[[0,1,2]]"),
    )


def cells[
    C: CellComplex
](cx: C, lists: List[List[Int]]) raises DecError -> CellSet:
    return CellSet.from_lists(cx, lists)


def assert_cells(got: CellSet, expected: List[List[Int]]) raises:
    var g = got.indices()
    assert_equal(len(g), len(expected))
    for k in range(len(g)):
        assert_equal(len(g[k]), len(expected[k]), String(t"dimension {k}"))
        for i in range(len(g[k])):
            assert_equal(g[k][i], expected[k][i])


def assert_simplices(
    sc: SimplicialComplex, cells: CellSet, expected: List[List[Int]]
) raises:
    """The cells, as simplices, are `expected`, lowest dimension first."""
    var got = cells.simplices(sc)
    assert_equal(len(got), len(expected))
    for i in range(len(got)):
        assert_true(got[i].vertices == expected[i], String(got[i]))


def test_triangle() raises:
    var sc = triangle()
    assert_simplices(
        sc, sc.star(Simplex([0])), [[0], [0, 1], [0, 2], [0, 1, 2]]
    )
    assert_simplices(sc, sc.closure(Simplex([0, 1])), [[0], [1], [0, 1]])
    assert_simplices(
        sc,
        sc.closure(Simplex([0, 1, 2])),
        [[0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2]],
    )
    assert_simplices(sc, sc.link(Simplex([0])), [[1], [2], [1, 2]])
    assert_simplices(sc, sc.link(Simplex([0, 1])), [[2]])
    assert_cells(sc.link(Simplex([0, 1, 2])), [[], [], []])
    # orientation does not matter
    assert_true(sc.link(Simplex([1, 0])) == sc.link(Simplex([0, 1])))


def test_sets() raises:
    var sc = triangle()
    # the star of two vertices is the union of their stars
    assert_cells(sc.star(cells(sc, [[0, 1]])), [[0, 1], [0, 1, 2], [0]])
    assert_true(
        sc.star(cells(sc, [[0, 1]]))
        == sc.star(Simplex([0])) | sc.star(Simplex([1]))
    )
    # a shorter list leaves higher dimensions empty; the edges are 01, 02, 12
    assert_cells(sc.closure(cells(sc, [[], [2]])), [[1, 2], [2], []])
    # the link of an edge's two vertices: the opposite vertex, and the
    # edge itself is not in it because it touches them
    assert_cells(sc.link(cells(sc, [[0, 1]])), [[2], [], []])


def test_cell_set() raises:
    var sc = triangle()
    var a = cells(sc, [[0, 2], [1]])
    assert_equal(len(a), 3)
    assert_equal(a.dimension(), 1)
    assert_equal(a.complex_dimension(), 2)
    assert_equal(a.euler_characteristic(), 1)
    assert_true((1, 1) in a)
    assert_false((1, 0) in a)
    assert_false((5, 0) in a)
    assert_true(CellSet.empty(sc).is_empty())
    assert_equal(CellSet.empty(sc).dimension(), -1)
    assert_equal(len(CellSet.full(sc)), 7)
    assert_equal(CellSet.full(sc).euler_characteristic(), 1)
    var b = CellSet.from_simplices(sc, [Simplex([0]), Simplex([2, 0])])
    assert_cells(b, [[0], [1], []])
    assert_cells(a & b, [[0], [1], []])
    assert_cells(a - b, [[2], [], []])
    assert_cells(a | b, [[0, 2], [1], []])
    assert_cells(
        CellSet.from_subset(sc, Subset.from_indices(sc, 1, [2, 0])),
        [[], [0, 2], []],
    )
    assert_cells(CellSet.from_indices(sc, 2, [0]), [[], [], [0]])
    assert_equal(String(a), "CellSet(0: [0, 2], 1: [1], 2: [])")
    # levels are subsets, and can be changed in place
    a[2].add(0)
    assert_equal(a.dimension(), 2)
    with assert_raises(check=lambda (e: DecError): e.kind == .index):
        _ = a[3]
    with assert_raises(check=lambda (e: DecError): e.kind == .mismatch):
        _ = CellSet.from_subset(sc, Subset.from_indices(sc, 1, [0]).dual())


def test_surface_links_are_circles() raises:
    var vt = simplicial_grid_2d(4)
    var grid = SimplicialComplex(vt)
    var vt2 = icosphere(2)
    var ball = SimplicialComplex(vt2)
    var boundary = List[Int]()
    for ref e in grid.boundary():
        for v in e.vertices:
            boundary.append(v)
    for v in range(25):
        var lk = grid.link(Simplex([v]))
        assert_true(lk[2].is_empty())
        # a circle around an interior vertex, a path from a boundary one
        assert_equal(lk.euler_characteristic(), 1 if v in boundary else 0)
        # the link is a subcomplex
        assert_true(grid.closure(lk) == lk)
    for v in range(ball[0].num_simplices):
        var lk = ball.link(Simplex([v]))
        assert_equal(lk.euler_characteristic(), 0)
        assert_true(len(lk[0]) == 5 or len(lk[0]) == 6)
        assert_equal(len(lk[0]), len(lk[1]))
    # on a closed surface an edge's link is its two opposite vertices
    for e in range(ball[1].num_simplices):
        var lk = ball.link(CellSet.from_indices(ball, 1, [e]))
        assert_equal(len(lk[0]), 2)
        assert_equal(len(lk[1]) + len(lk[2]), 0)


def test_tetrahedral_links_are_spheres_or_disks() raises:
    var mesh = read_mesh("tests/meshes/torus_tet.xml")
    var sc = SimplicialComplex(mesh.vertices, mesh.elements)
    var on_boundary = sc.boundary_cells()[0].copy()
    var interior = 0
    for v in range(sc[0].num_simplices):
        var lk = sc.link(Simplex([v]))
        assert_equal(lk.euler_characteristic(), 1 if v in on_boundary else 2)
        if v not in on_boundary:
            interior += 1
    assert_true(interior > 0)


def test_star_and_closure_laws() raises:
    var vt = icosphere(1)
    var sc = SimplicialComplex(vt)
    var cc = sc.chain_complex()
    var S = cells(sc, [[3, 7], [5], [11]])
    # the free functions agree on the complex and on its chain complex
    var st = star_of(cc, S)
    var cl = closure_of(cc, S)
    assert_true(st == star_of(sc, S))
    assert_true(cl == closure_of(sc, S))
    assert_true((S - st).is_empty() and (S - cl).is_empty())
    # the closure is closed and the star is open: applying them again
    # changes nothing
    assert_true(closure_of(cc, cl) == cl)
    assert_true(star_of(cc, st) == st)
    # the link misses everything touching S
    var lk = link_of(cc, S)
    assert_true(lk == link_of(sc, S))
    assert_true((lk & star_of(cc, cl)).is_empty())


def test_chain_complex() raises:
    var vt = icosphere(1)
    var sc = SimplicialComplex(vt)
    var cc = sc.chain_complex()
    assert_equal(cc.complex_dimension(), 2)
    assert_equal(len(cc), 3)
    for k in range(3):
        assert_equal(cc.num_cells(k), sc[k].num_simplices)
    for k in range(1, 3):
        assert_equal((cc.boundary(k) - sc[k].boundary).max_abs(), 0.0)
        assert_equal((cc.coboundary(k - 1) - sc[k - 1].d).max_abs(), 0.0)
    assert_equal((cc.boundary(1) @ cc.boundary(2)).max_abs(), 0.0)
    # built from boundaries alone, the coboundaries are their transposes
    var again = ChainComplex(
        sc[0].num_simplices, [sc[1].boundary.copy(), sc[2].boundary.copy()]
    )
    assert_equal((again.coboundary(1) - sc[1].d).max_abs(), 0.0)
    with assert_raises(check=lambda (e: DecError): e.kind == .index):
        _ = cc.boundary(0)
    with assert_raises(check=lambda (e: DecError): e.kind == .index):
        _ = cc.coboundary(2)
    with assert_raises(check=lambda (e: DecError): e.kind == .shape):
        _ = ChainComplex(
            sc[0].num_simplices,
            [sc[1].boundary.copy(), sc[1].boundary.copy()],
        )
    # the boundary of a boundary must vanish
    var bad = sc[2].boundary.copy()
    bad.data[0] = -bad.data[0]
    with assert_raises(check=lambda (e: DecError): e.kind == .topology):
        _ = ChainComplex(sc[0].num_simplices, [sc[1].boundary.copy(), bad^])
    with assert_raises(check=lambda (e: DecError): e.kind == .value):
        _ = ChainComplex(
            sc[0].num_simplices,
            [sc[1].boundary.copy(), sc[2].boundary.copy()],
            [sc[0].d.copy(), sc[1].d * 2.0],
        )


def test_other_complexes() raises:
    # a 3x3 grid of squares: the link of the middle vertex is the ring of
    # 8 vertices and 8 edges around its 4 squares
    var rcc = RegularCubeComplex(RegularCubeMesh(IntArray.ones([3, 3])))
    var middle = -1
    # SAFETY: A vertex of the square grid is a row of 2 coordinates.
    for v in range(rcc[0].cube_array.shape[0]):
        if (
            rcc[0].cube_array.unsafe_get(2 * v) == 1
            and rcc[0].cube_array.unsafe_get(2 * v + 1) == 1
        ):
            middle = v
    var lk = rcc.link(cells(rcc, [[middle]]))
    assert_equal(len(lk[0]), 8)
    assert_equal(len(lk[1]), 8)
    assert_equal(len(lk[2]), 0)
    assert_equal(len(rcc.star(cells(rcc, [[middle]]))[2]), 4)
    assert_true(lk == link_of(rcc.chain_complex(), cells(rcc, [[middle]])))
    # the boundary of a triangle, as an abstract complex: a vertex's link
    # is the two other vertices
    var circle = List[IntArray]()
    circle.append(int_array_from_string("[[0,1],[1,2],[0,2]]"))
    var asc = AbstractSimplicialComplex(circle)
    assert_cells(asc.link(cells(asc, [[0]])), [[1, 2], []])
    # top simplices keep their given order, so edge 2 is [0, 2]
    assert_cells(asc.closure(cells(asc, [[], [2]])), [[0, 2], [2]])


def test_boundary_and_interior() raises:
    var sc = triangle()
    # a triangle's boundary is its three edges and vertices
    assert_cells(sc.boundary_cells(), [[0, 1, 2], [0, 1, 2], []])
    assert_cells(sc.interior_cells(), [[], [], [0]])
    assert_simplices(sc, sc.boundary(Simplex([0, 1])), [[0], [1]])
    assert_cells(sc.interior(Simplex([0, 1])), [[], [0], []])
    # vertices alone have no boundary
    assert_cells(sc.boundary(cells(sc, [[0, 2]])), [[], [], []])
    assert_cells(sc.interior(cells(sc, [[0, 2]])), [[0, 2], [], []])
    # on a 4x4 grid the boundary is the 16-gon around it, and the
    # boundary vertices are those of PyDEC's boundary faces
    var vt = simplicial_grid_2d(4)
    var grid = SimplicialComplex(vt)
    var bd = grid.boundary_cells()
    assert_equal(len(bd[0]), 16)
    assert_equal(len(bd[1]), 16)
    assert_equal(len(bd[2]), 0)
    assert_equal(len(grid.boundary()), 16)
    assert_true(
        CellSet.from_simplices(grid, grid.boundary())
        == CellSet.from_subset(grid, bd[1])
    )
    var interior = grid.interior_cells()
    assert_equal(len(interior[0]), 9)
    assert_equal(len(interior[2]), grid[2].num_simplices)
    # boundary and interior split the complex
    assert_true((bd & interior).is_empty())
    assert_true((bd | interior) == CellSet.full(grid))
    # a closed surface has no boundary; its boundary's boundary is empty
    var vt2 = icosphere(1)
    var ball = SimplicialComplex(vt2)
    assert_true(ball.boundary_cells().is_empty())
    var cc = grid.chain_complex()
    assert_true(boundary_of(cc, bd).is_empty())
    # the closed star of a vertex has the link as its boundary and the
    # open star as its interior
    var st = grid.star(Simplex([12]))
    var cl = closure_of(cc, st)
    assert_true(boundary_of(cc, cl) == grid.link(Simplex([12])))
    assert_true(interior_of(cc, cl) == grid.star(Simplex([12])))


def test_boundary_of_a_solid() raises:
    var mesh = read_mesh("tests/meshes/torus_tet.xml")
    var sc = SimplicialComplex(mesh.vertices, mesh.elements)
    var bd = sc.boundary_cells()
    # the boundary of a solid torus is a closed torus
    assert_equal(len(bd[2]), len(sc.boundary()))
    assert_equal(len(bd[3]), 0)
    assert_equal(bd.euler_characteristic(), 0)
    assert_true(sc.boundary(CellSet.from_subset(sc, bd[2])).is_empty())
    # each level is the boundary subset of that dimension
    for k in range(3):
        var faces = Subset.full(sc, 3).manifold_boundary(sc)
        for _ in range(2 - k):
            faces = faces.boundary(sc)
        assert_true(bd[k] == faces)


def test_cube_boundary() raises:
    var rcc = RegularCubeComplex(RegularCubeMesh(IntArray.ones([3, 3])))
    var bd = rcc.boundary_cells()
    assert_equal(len(bd[0]), 12)
    assert_equal(len(bd[1]), 12)
    assert_equal(len(rcc.interior_cells()[0]), 4)
    var circle = List[IntArray]()
    circle.append(int_array_from_string("[[0,1],[1,2],[0,2]]"))
    assert_cells(AbstractSimplicialComplex(circle).boundary_cells(), [[], []])


def test_errors() raises:
    var sc = triangle()
    with assert_raises(check=lambda (e: DecError): e.kind == .index):
        _ = sc.star(Simplex([0, 3]))
    with assert_raises(check=lambda (e: DecError): e.kind == .mismatch):
        _ = sc.link(Simplex([0, 1, 2, 3]))
    with assert_raises(check=lambda (e: DecError): e.kind == .index):
        _ = cells(sc, [[], [7]])
    with assert_raises(check=lambda (e: DecError): e.kind == .shape):
        _ = cells(sc, [[0], [], [], [0]])
    with assert_raises(check=lambda (e: DecError): e.kind == .topology):
        _ = sc.boundary(cells(sc, [[2], [0]]))
    # a cell set of another complex
    var vt = simplicial_grid_2d(2)
    var grid = SimplicialComplex(vt)
    with assert_raises(check=lambda (e: DecError): e.kind == .mismatch):
        _ = sc.star(cells(grid, [[0]]))


def flip_every_third(mesh: SimplicialMesh) raises -> SimplicialMesh:
    """`mesh` with elements 1, 4, 7, ... reversed (first two vertices
    swapped, unlike `orient_coherently`)."""
    var out = mesh.copy()
    for t in range(1, rows_of(out.elements), 3):
        var a = iget(out.elements, t, 0)
        iset(out.elements, t, 0, iget(out.elements, t, 1))
        iset(out.elements, t, 1, a)
    return out^


def assert_same_orientation(a: IntArray, b: IntArray) raises:
    """Each row of `a` is an even permutation of the same row of `b`."""
    var sa = a.copy()
    var sb = b.copy()
    var pa = simplex_array_parity(sa)
    var pb = simplex_array_parity(sb)
    sort_each_row(sa)
    sort_each_row(sb)
    for t in range(rows_of(a)):
        for j in range(cols_of(a)):
            assert_equal(iget(sa, t, j), iget(sb, t, j))
        # SAFETY: There is a parity per row, and the callers pass arrays of one
        # shape.
        assert_equal(pa.unsafe_get(t), pb.unsafe_get(t), String(t"element {t}"))


def signs_of(elements: IntArray) raises -> List[Int]:
    """The signs that orient `elements` coherently; raises if none do."""
    var found = coherent_orientation(elements)
    guard case .some(ref signs) = found else:
        raise Error("the elements are not orientable")
    return signs.copy()


def all_ones(signs: List[Int]) -> Bool:
    for s in signs:
        if s != 1:
            return False
    return True


def test_oriented_meshes() raises:
    var meshes = List[SimplicialMesh]()
    meshes.append(simplicial_grid_2d(4))
    meshes.append(icosphere(2))
    meshes.append(read_mesh("tests/meshes/torus_tet.xml"))
    for ref mesh in meshes:
        assert_true(all_ones(signs_of(mesh.elements)))
        _ = SimplicialComplex(mesh)


def test_orient_coherently() raises:
    var meshes = List[SimplicialMesh]()
    meshes.append(simplicial_grid_2d(4))
    meshes.append(icosphere(1))
    meshes.append(read_mesh("tests/meshes/torus_tet.xml"))
    for ref mesh in meshes:
        var flipped = flip_every_third(mesh)
        with assert_raises(check=lambda (e: DecError): e.kind == .topology):
            _ = SimplicialComplex(flipped)
        # connected, element 0 kept: exactly the flipped elements reverse
        var signs = signs_of(flipped.elements)
        for t in range(len(signs)):
            assert_equal(signs[t], -1 if t % 3 == 1 else 1)
        var fixed = orient_coherently(flipped)
        assert_same_orientation(fixed.elements, mesh.elements)
        # a constant dual 0-cochain is closed on interior faces
        var sc = SimplicialComplex(fixed)
        var n = sc.complex_dimension()
        ref B = sc[n].boundary
        for f in range(B.nrows):
            if B.indptr[f + 1] - B.indptr[f] == 2:
                assert_equal(B.data[B.indptr[f]] + B.data[B.indptr[f] + 1], 0.0)


def test_orientation_of_pieces() raises:
    # two triangles touching at a vertex (no shared edge), and a separate
    # coherent pair
    var V = real_array(8, 2)
    var S = int_array_from_string("[[0,1,2],[2,3,4],[5,6,7],[6,5,4]]")
    assert_true(all_ones(signs_of(S)))
    _ = SimplicialComplex(SimplicialMesh(V, S), compute_geometry=False)
    # the second pair with one triangle reversed
    var T = int_array_from_string("[[0,1,2],[2,3,4],[5,6,7],[5,6,4]]")
    with assert_raises(check=lambda (e: DecError): e.kind == .topology):
        _ = SimplicialComplex(SimplicialMesh(V, T), compute_geometry=False)
    var signs = signs_of(T)
    assert_equal(signs[0], 1)
    assert_equal(signs[1], 1)
    assert_equal(signs[2], 1)
    assert_equal(signs[3], -1)
    _ = SimplicialComplex(
        orient_coherently(SimplicialMesh(V, T)), compute_geometry=False
    )


def test_moebius_band_is_rejected() raises:
    # the 5-vertex Moebius band: triangles {i, i+1, i+2} mod 5
    var V = real_array(5, 3)
    var S = int_array_from_string("[[0,1,2],[1,2,3],[2,3,4],[3,4,0],[4,0,1]]")
    var mesh = SimplicialMesh(V, S)
    assert_false(Bool(coherent_orientation(S)))
    with assert_raises(check=lambda (e: DecError): e.kind == .topology):
        _ = SimplicialComplex(mesh, compute_geometry=False)
    with assert_raises(check=lambda (e: DecError): e.kind == .topology):
        _ = orient_coherently(mesh)


def test_non_pseudomanifold_is_rejected() raises:
    # three triangles on one edge
    var V = real_array(5, 3)
    var S = int_array_from_string("[[0,1,2],[1,0,3],[0,1,4]]")
    with assert_raises(check=lambda (e: DecError): e.kind == .topology):
        _ = SimplicialComplex(SimplicialMesh(V, S), compute_geometry=False)
    with assert_raises(check=lambda (e: DecError): e.kind == .topology):
        _ = coherent_orientation(S)
    with assert_raises(check=lambda (e: DecError): e.kind == .topology):
        _ = orient_coherently(SimplicialMesh(V, S))
    # three edges at a vertex
    var E = int_array_from_string("[[0,1],[0,2],[0,3]]")
    with assert_raises(check=lambda (e: DecError): e.kind == .topology):
        _ = SimplicialComplex(SimplicialMesh(V, E), compute_geometry=False)
    # a path of edges must run head to tail
    var path = int_array_from_string("[[0,1],[2,1],[2,3]]")
    with assert_raises(check=lambda (e: DecError): e.kind == .topology):
        _ = SimplicialComplex(SimplicialMesh(V, path), compute_geometry=False)
    var fixed = orient_coherently(SimplicialMesh(V, path))
    _ = SimplicialComplex(fixed, compute_geometry=False)
    # dimension 0: points are trivially oriented
    var P = int_array_from_string("[[0],[1],[2]]")
    assert_equal(len(signs_of(P)), 3)
    _ = SimplicialComplex(SimplicialMesh(V, P), compute_geometry=False)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
