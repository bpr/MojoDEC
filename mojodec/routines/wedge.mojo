# ===----------------------------------------------------------------------=== #
# MojoDEC: Discrete Exterior Calculus in Mojo.
# Largely inspired by PyDEC (https://github.com/hirani/pydec).
# ===----------------------------------------------------------------------=== #
"""
Wedge product (`mojodec.routines.wedge`).
=========================================
The discrete wedge product of primal cochains, which PyDEC lacks.

For a k-cochain `a` and an l-cochain `b`, its value on a (k+l)-simplex
`[v_0, ..., v_{k+l}]` is

    (a ^ b)[v_0..v_{k+l}] = 1/(k+l+1)!  sum over permutations t of 0..k+l of
                            sign(t) a[v_t(0)..v_t(k)] b[v_t(k)..v_t(k+l)],

the antisymmetrized cup product (A. N. Hirani, *Discrete Exterior
Calculus*, PhD thesis, Caltech 2003, ch. 7). It is bilinear, satisfies
`a ^ b = (-1)^(kl) b ^ a` and the Leibniz rule
`d(a ^ b) = da ^ b + (-1)^k a ^ db`, and is exact for constant forms
(`dx ^ dy` is the signed area of each triangle). With a 0-cochain `f` it
gives `(a ^ f)[s] = a[s]` times the mean of `f` over the vertices of `s`.
Unlike the smooth wedge, it is not associative in general.
"""

from mojodec.core.cochain import Cochain, _check_values
from mojodec.core.errors import DecError
from mojodec.core.primality import Primality
from mojodec.core.simplicial_complex import SimplexLevel
from mojodec.core.typed import PRIMAL, TypedCochain
from mojodec.core.utils import real_vector
from mojodec.routines.combinatorial import (
    combinations,
    permutation_parity,
    permutations,
)


def wedge[
    n: Int, k: Int, l: Int
](
    a: TypedCochain[n, k, PRIMAL], b: TypedCochain[n, l, PRIMAL]
) raises DecError -> TypedCochain[n, k + l, PRIMAL]:
    """The wedge product of two typed primal cochains.

    The degree of the result is in its type, and a product past the complex
    dimension does not compile:

    ```mojo
    var dx = tc.cochain[1, PRIMAL](...)
    var area = wedge(dx, dy)          # TypedCochain[2, 2, PRIMAL]
    # wedge(area, dx)                 # error: k + l exceeds n
    ```

    Parameters:
        n: The complex dimension.
        k: The degree of `a`.
        l: The degree of `b`.

    Args:
        a: A primal k-cochain.
        b: A primal l-cochain on the same complex.

    Returns:
        The primal (k+l)-cochain `a ^ b`.

    Raises:
        DecError: If the cochains live on different complexes, or one does not
            have one value per simplex.
    """
    comptime assert k + l <= n, "wedge: k + l exceeds the complex dimension"
    return TypedCochain[n, k + l, PRIMAL](wedge(a.untyped(), b.untyped()))


def wedge(a: Cochain, b: Cochain) raises DecError -> Cochain:
    """The wedge product `a ^ b` of two primal cochains on the same complex.

    ```mojo
    var w = wedge(alpha, beta)      # a (k+l)-cochain
    ```

    Args:
        a: A primal k-cochain.
        b: A primal l-cochain on the same complex.

    Returns:
        The primal (k+l)-cochain `a ^ b`.

    Raises:
        DecError: If either cochain is dual, they live on different complexes,
            or `k + l` exceeds the complex dimension, or a cochain does not have
            one value per simplex.
    """
    if a.primality().is_dual() or b.primality().is_dual():
        raise DecError(.mismatch, "wedge: only primal cochains are supported")
    if not a.complex.is_same(b.complex):
        raise DecError(.mismatch, "wedge: cochains live on different complexes")
    var k = a.k
    var l = b.k
    var sc = a.complex
    if k + l > sc.complex_dimension():
        raise DecError(
            .value,
            (
                t"wedge: degrees {k} + {l} exceed the complex dimension"
                t" {sc.complex_dimension()}"
            ),
        )
    # The sum over permutations depends only on which faces the two
    # halves of a permutation pick and in what order, so it collapses to
    # coef[x][y] * a[face x] * b[face y], with the faces as combinations of
    # the target simplex's (sorted) vertex positions.
    var m = k + l + 1
    var positions = List[Int](capacity=m)
    for i in range(m):
        positions.append(i)
    var a_faces = combinations(positions, k + 1)
    var b_faces = combinations(positions, l + 1)
    var na = len(a_faces)
    var nb = len(b_faces)
    var coef = List[Float64](length=na * nb, fill=0)
    var scale: Float64 = 1
    for i in range(2, m + 1):
        scale *= Float64(i)
    for ref p in permutations(positions):
        var sign: Float64 = -1.0 if permutation_parity(p) == 1 else 1.0
        var x = _face_of(a_faces, p, 0, k + 1)
        var y = _face_of(b_faces, p, k, l + 1)
        sign *= x[1] * y[1]
        coef[x[0] * nb + y[0]] += sign / scale
    _check_values(a, "wedge")
    _check_values(b, "wedge")
    ref target = sc[k + l]
    ref a_level = sc[k]
    ref b_level = sc[l]
    var a_vals = List[Float64](length=na, fill=0)
    var b_vals = List[Float64](length=nb, fill=0)
    var verts = List[Int](length=m, fill=0)
    var key = List[Int]()
    var out = real_vector(target.num_simplices)
    # SAFETY: `target` has `m = k + l + 1` vertices and one parity per simplex,
    # `verts` has `m` entries, `a_vals` and `b_vals` have `na` and `nb`, `coef`
    # has `na * nb`, and `out` one per simplex of `target`.
    for r in range(target.num_simplices):
        for i in range(m):
            verts.unsafe_set(i, Int(target.simplices.unsafe_get(r * m + i)))
        for x in range(na):
            a_vals.unsafe_set(
                x, _face_value(a, a_level, a_faces[x], verts, r, m, key)
            )
        for y in range(nb):
            b_vals.unsafe_set(
                y, _face_value(b, b_level, b_faces[y], verts, r, m, key)
            )
        var total: Float64 = 0
        for x in range(na):
            var ax = a_vals.unsafe_get(x)
            if ax == 0:
                continue
            for y in range(nb):
                total += coef.unsafe_get(x * nb + y) * ax * b_vals.unsafe_get(y)
        # values refer to each simplex's stored orientation, which for top
        # simplices is the mesh's rather than the sorted vertex order
        if Int(target.simplex_parity.unsafe_get(r)) == 1:
            total = -total
        out.unsafe_set(r, total)
    return Cochain(sc, k + l, Primality.PRIMAL, out^)


def _face_of(
    faces: List[List[Int]], p: List[Int], start: Int, size: Int
) -> Tuple[Int, Float64]:
    """The face `p[start:start + size]` picks, as an index into `faces`
    (sorted combinations), and the sign of `p`'s order on it."""
    var inversions = 0
    for i in range(start, start + size):
        for j in range(i + 1, start + size):
            if p[i] > p[j]:
                inversions += 1
    var sorted_face = List[Int](capacity=size)
    for i in range(start, start + size):
        sorted_face.append(p[i])
    sort(sorted_face)
    var index = 0
    for f in range(len(faces)):
        if faces[f] == sorted_face:
            index = f
    return (index, -1.0 if inversions % 2 == 1 else 1.0)


def _face_value(
    c: Cochain,
    level: SimplexLevel,
    face: List[Int],
    verts: List[Int],
    r: Int,
    m: Int,
    mut key: List[Int],
) raises DecError -> Float64:
    """The value of `c` on the face of target simplex `r` (vertices `verts`,
    sorted) at local positions `face`, in sorted vertex order."""
    var index = r
    if len(face) < m:
        key.clear()
        # SAFETY: `face` holds positions below `m`, the length of `verts`.
        for i in face:
            key.append(verts.unsafe_get(i))
        index = level.find_vertices(key)
        if index < 0:
            raise DecError(
                .topology, "wedge: a face is missing from the complex"
            )
    # SAFETY: `index` is a simplex of `level`, which has a parity for each.
    # `wedge` checked that `c.v` has a value for each too.
    var v = c.v.unsafe_get(index)
    # stored in the opposite orientation (only top simplices can be)
    if Int(level.simplex_parity.unsafe_get(index)) == 1:
        return -v
    return v
