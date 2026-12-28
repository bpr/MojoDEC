# ===----------------------------------------------------------------------=== #
# MojoDEC: Discrete Exterior Calculus in Mojo.
# Largely inspired by PyDEC (https://github.com/hirani/pydec).
# ===----------------------------------------------------------------------=== #
"""
Abstract simplicial complexes (`mojodec.core.abstract_simplicial_complex`).
===========================================================================
Largely inspired by `pydec.dec.abstract_simplicial_complex`: a purely
combinatorial complex (no vertex coordinates) built from its maximal simplices
of each dimension, e.g. the graph used for least-squares ranking.
"""

from molina.sparse import CSRMatrix
from mojodec.core.errors import DecError
from mojodec.core.utils import (
    IntArray,
    cols_of,
    compare_rows,
    int_array,
    int_vector,
    lexsort_rows,
    max_entry,
    require_distinct_simplices,
    rows_of,
    sort_each_row,
    take_int_rows,
    vstack_int,
)
from mojodec.core.cell_set import CellComplex, CellSet
from mojodec.core.chain_complex import ChainComplex
from mojodec.core.subset import Subset
from mojodec.routines.homology import (
    betti_numbers as _betti_numbers,
    non_manifold_cells as _non_manifold_cells,
    relative_betti_numbers as _relative_betti_numbers,
)
from mojodec.routines.topology import (
    boundary_of,
    closure_of,
    interior_of,
    link_of,
    star_of,
)
from mojodec.routines.simplex_array import (
    simplex_array_boundary,
    simplex_array_parity,
    simplex_array_searchsorted,
)


struct AbstractSimplicialComplex(CellComplex, Copyable, Movable):
    """A simplicial complex given only by its simplices.

    ```mojo
    # two edges plus an isolated vertex
    var simplices = List[IntArray]()
    simplices.append(int_array_from_string("[[4]]"))
    simplices.append(int_array_from_string("[[0,1],[2,3]]"))
    var asc = AbstractSimplicialComplex(simplices)
    ref B1 = asc.chain_complex().boundary(1)
    ```
    """

    var simplices: List[IntArray]
    """`simplices[k]`: the k-simplices. Lower dimensions hold sorted rows in
    lexicographic order; the top dimension is the array given, unchanged."""
    var _chains: ChainComplex

    def __init__(out self, simplices: List[IntArray]) raises DecError:
        """Build the complex from arrays of (maximal) simplices.

        Each array holds simplices of one dimension (its column count minus
        one); arrays may be given in any order and any dimension may be
        missing. Faces of the top simplices are generated automatically and
        merged with user-given simplices. Vertices are numbered
        `0, ..., max id`, so ids that appear in no simplex become isolated
        vertices.

        Args:
            simplices: Arrays of simplices, one dimension each: an
                `N x (k+1)` array of vertex ids holds k-simplices.

        Raises:
            DecError: If `simplices` is empty, the highest-dimensional array has
                no rows, or a top simplex repeats a vertex or has the same
                vertices as another.
        """
        var D = 0
        for ref s in simplices:
            D = max(D, cols_of(s) - 1)
        var given = List[Optional[IntArray]](length=D + 1, fill=None)
        for ref s in simplices:
            given[cols_of(s) - 1] = s.copy()
        guard case .some(ref top) = given[D] else:
            raise DecError(
                .value, "AbstractSimplicialComplex: no simplices given"
            )
        if rows_of(top) == 0:
            raise DecError(
                .shape, "AbstractSimplicialComplex: the top array has no rows"
            )

        var s = top.copy()
        var parity = simplex_array_parity(s)
        sort_each_row(s)
        require_distinct_simplices(s, "AbstractSimplicialComplex")

        var out_simplices = List[IntArray](length=D + 1, fill=int_array(0, 1))
        var chain = List[CSRMatrix](length=D + 1, fill=CSRMatrix(0, 0))
        # as in PyDEC, the top simplices keep the order and orientation given
        out_simplices[D] = top.copy()

        for d in range(D - 1, -1, -1):
            var fb = simplex_array_boundary(s, parity)
            s = fb.faces.copy()
            var B = fb.boundary.copy()
            if case .some(ref extra) = given[d]:
                var old_s = s.copy()
                var user = extra.copy()
                sort_each_row(user)
                var merged = vstack_int(s, user)
                merged = take_int_rows(merged, lexsort_rows(merged))
                s = _unique_rows(merged)
                var remap = simplex_array_searchsorted(s, old_s)
                var coo = B.to_coo()
                var rows = List[Int](capacity=len(coo.rows))
                # SAFETY: `r` is a row of `B`, which has one row per row of
                # `old_s`, and `remap` holds one entry per row of `old_s`.
                for r in coo.rows:
                    rows.append(Int(remap.unsafe_get(r)))
                B = CSRMatrix.from_coo(
                    rows_of(s), B.ncols, rows, coo.cols, coo.values
                )
            parity = int_vector(rows_of(s))
            out_simplices[d] = s.copy()
            chain[d + 1] = B^

        # vertices are 0..max; renumber B1's rows from positions to vertex ids
        var num_vertices = max_entry(s) + 1 if rows_of(s) > 0 else 0
        if D >= 1:
            var coo = chain[1].to_coo()
            var rows = List[Int](capacity=len(coo.rows))
            # SAFETY: `chain[1]` has one row per row of `s`, the one-column
            # array of the 0-simplices.
            for r in coo.rows:
                rows.append(Int(s.unsafe_get(r)))
            chain[1] = CSRMatrix.from_coo(
                num_vertices, chain[1].ncols, rows, coo.cols, coo.values
            )
        var verts = int_array(num_vertices, 1)
        # SAFETY: `verts` was made with `num_vertices` entries.
        for i in range(num_vertices):
            verts.unsafe_set(i, Scalar[.int](i))
        out_simplices[0] = verts^

        _ = chain.pop(0)
        self.simplices = out_simplices^
        self._chains = ChainComplex(num_vertices, chain^)

    def complex_dimension(self) -> Int:
        """Dimension of the top simplices.

        Returns:
            The highest dimension given to the constructor.
        """
        return self._chains.complex_dimension()

    def betti_numbers(self) raises DecError -> List[Int]:
        """The Betti numbers over the rationals; see
        `mojodec.routines.homology`.

        Returns:
            `b_0, ..., b_n`: the numbers of connected pieces, independent
            loops, enclosed voids, and so on.

        Raises:
            DecError: Never in practice.
        """
        return _betti_numbers(self.chain_complex())

    def betti_numbers(self, cells: CellSet) raises DecError -> List[Int]:
        """The Betti numbers of a subcomplex, such as a link.

        Args:
            cells: A subcomplex: every face of a cell in it is in it.

        Returns:
            `b_0, ..., b_n` of the subcomplex.

        Raises:
            DecError: If `cells` does not belong to the complex or is not
                closed.
        """
        return _betti_numbers(self.chain_complex(), cells)

    def relative_betti_numbers(self) raises DecError -> List[Int]:
        """The Betti numbers relative to the boundary, `b_k(K, ∂K)`.

        Count the harmonic forms that vanish on the boundary; for an
        orientable manifold, `b_k(K, ∂K) = b_{n-k}(K)`.

        Returns:
            `b_0, ..., b_n` of the pair (complex, `boundary_cells()`).

        Raises:
            DecError: Never in practice.
        """
        return _relative_betti_numbers(
            self.chain_complex(), self.boundary_cells()
        )

    def relative_betti_numbers(self, sub: CellSet) raises DecError -> List[Int]:
        """The Betti numbers of the pair (complex, `sub`).

        Args:
            sub: A subcomplex: every face of a cell in it is in it.

        Returns:
            `b_0, ..., b_n` of the pair.

        Raises:
            DecError: If `sub` does not belong to the complex or is not closed.
        """
        return _relative_betti_numbers(self.chain_complex(), sub)

    def non_manifold_cells(self) raises DecError -> CellSet:
        """The cells around which the complex is not a homology manifold;
        see `mojodec.routines.homology.non_manifold_cells`.

        Returns:
            The cells whose links have the wrong homology; empty for a
            homology manifold.

        Raises:
            DecError: Never in practice.
        """
        return _non_manifold_cells(self.chain_complex())

    def is_homology_manifold(self) raises DecError -> Bool:
        """Whether every cell's link has the homology of a sphere (inside)
        or of a point (on the boundary).

        Returns:
            True if `non_manifold_cells()` is empty.

        Raises:
            DecError: Never in practice.
        """
        return self.non_manifold_cells().is_empty()

    def chain_complex(self) -> ref[self._chains] ChainComplex:
        """The boundary operators `B_k` and coboundary operators `d_k`.

        Returns:
            The complex's `ChainComplex`, by reference.
        """
        return self._chains

    def star(self, cells: CellSet) raises DecError -> CellSet:
        """Every cell that has a cell of `cells` as a face, `cells` included.

        See `mojodec.routines.topology` for the definitions.

        Args:
            cells: Simplices of this complex.

        Returns:
            The star.

        Raises:
            DecError: If `cells` does not belong to this complex.
        """
        return star_of(self, cells)

    def closure(self, cells: CellSet) raises DecError -> CellSet:
        """Every face of every cell of `cells`: the subcomplex they generate.

        Args:
            cells: Simplices of this complex.

        Returns:
            The closure.

        Raises:
            DecError: If `cells` does not belong to this complex.
        """
        return closure_of(self, cells)

    def link(self, cells: CellSet) raises DecError -> CellSet:
        """The closure of the star minus the star of the closure of `cells`.

        Args:
            cells: Simplices of this complex.

        Returns:
            The link.

        Raises:
            DecError: If `cells` does not belong to this complex.
        """
        return link_of(self, cells)

    def boundary(self, cells: CellSet) raises DecError -> CellSet:
        """The closure of the faces bounding exactly one top cell of `cells`.

        Args:
            cells: Simplices of this complex.

        Returns:
            The boundary, a closed set.

        Raises:
            DecError: If `cells` does not belong to this complex or is not pure
                (a lower cell is not a face of a top cell).
        """
        return boundary_of(self, cells)

    def interior(self, cells: CellSet) raises DecError -> CellSet:
        """The closure of `cells` minus its boundary.

        Args:
            cells: Simplices of this complex.

        Returns:
            The interior.

        Raises:
            DecError: If `cells` does not belong to this complex or is not pure.
        """
        return interior_of(self, cells)

    def boundary_cells(self) raises DecError -> CellSet:
        """The boundary of the whole complex: the faces bounding exactly one
        top cell, and their faces.

        `boundary_cells()[k]` is the `Subset` of boundary k-cells.

        Returns:
            The boundary cells.

        Raises:
            DecError: If the complex's operators are inconsistent.
        """
        return boundary_of(self)

    def interior_cells(self) raises DecError -> CellSet:
        """The cells not on the boundary of the whole complex.

        Returns:
            The interior cells.

        Raises:
            DecError: If the complex's operators are inconsistent.
        """
        return interior_of(self)

    def num_cells(self, k: Int) raises DecError -> Int:
        """The number of k-cells.

        Args:
            k: A dimension in `0..n`.

        Returns:
            The cell count.

        Raises:
            DecError: If `k` is outside `0..n`.
        """
        return self._chains.num_cells(k)

    def faces_of(self, cells: Subset) raises DecError -> Subset:
        """The (k-1)-cells that are faces of some k-cell of `cells`.

        Args:
            cells: Primal k-cells, k > 0.

        Returns:
            Primal (k-1)-cells.

        Raises:
            DecError: If k = 0 or `cells` does not fit the complex.
        """
        return self._chains.faces_of(cells)

    def cofaces_of(self, cells: Subset) raises DecError -> Subset:
        """The (k+1)-cells that have some k-cell of `cells` as a face.

        Args:
            cells: Primal k-cells, k < n.

        Returns:
            Primal (k+1)-cells.

        Raises:
            DecError: If k = n or `cells` does not fit the complex.
        """
        return self._chains.cofaces_of(cells)

    def boundary_faces_of(self, cells: Subset) raises DecError -> Subset:
        """The (k-1)-cells that are faces of exactly one k-cell of `cells`.

        Args:
            cells: Primal k-cells, k > 0.

        Returns:
            Primal (k-1)-cells.

        Raises:
            DecError: If k = 0 or `cells` does not fit the complex.
        """
        return self._chains.boundary_faces_of(cells)

    def complex(self) -> List[IntArray]:
        """The simplex arrays of every dimension.

        Returns:
            A copy of `simplices`.
        """
        return self.simplices.copy()

    def euler_characteristic(self) -> Int:
        """The alternating sum of the numbers of k-simplices.

        Returns:
            `N_0 - N_1 + N_2 - ...`.
        """
        var chi = 0
        for k in range(len(self.simplices)):
            var n = rows_of(self.simplices[k])
            chi += -n if k % 2 == 1 else n
        return chi


def _unique_rows(a: IntArray) raises DecError -> IntArray:
    var keep = List[Int]()
    for i in range(rows_of(a)):
        if i == 0 or compare_rows(a, i, a, i - 1) != 0:
            keep.append(i)
    return take_int_rows(a, keep)
