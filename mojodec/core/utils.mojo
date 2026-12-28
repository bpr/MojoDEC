# ===----------------------------------------------------------------------=== #
# MojoDEC: Discrete Exterior Calculus in Mojo.
# Largely inspired by PyDEC (https://github.com/hirani/pydec).
# ===----------------------------------------------------------------------=== #
"""
Array helpers (`mojodec.core.utils`).
=====================================
Small conveniences over the arrays used throughout MojoDEC.

MojoDEC stores integer arrays (simplex arrays, cube arrays, index lists) as
`IntArray` (`mojodec.core.iarray`) and real arrays (vertices, volumes, cochain
values) as `RealArray` (`molina.real_array`, the linear algebra's
type). All arrays built here are C-contiguous, so element `(i, j)` of an
`r x c` array lives at flat offset `i * c + j`. The `RealArray` builders
and kernels (`real_vector`, `real_array`, `dot`, `norm2`, `axpy`, ...)
are `molina.utils`'s, re-exported here.
"""

from std.math import sqrt
from std.random import randint, random_float64

from mojodec.core.errors import DecError
from mojodec.core.iarray import IArray, IntArray
from molina.parallel import chunk_scratch, num_chunks, parallel_ranges
from molina.real_array import RealArray
from molina.utils import (
    axpy,
    dot,
    fget,
    fset,
    norm2,
    probe_vector,
    real_array,
    real_array_from_rows,
    real_vector,
    real_vector_from_list,
    scaled,
)


def int_array(rows: Int, cols: Int) raises DecError -> IntArray:
    """A zero-filled `rows x cols` integer array.

    Args:
        rows: Number of rows.
        cols: Number of columns.

    Returns:
        A `rows x cols` array of zeros.

    Raises:
        DecError: If a dimension is negative.
    """
    return IntArray.zeros(rows, cols)


def int_vector(n: Int) raises DecError -> IntArray:
    """A zero-filled 1-D integer array of length `n`.

    Args:
        n: The length.

    Returns:
        A length-`n` array of zeros.

    Raises:
        DecError: If a dimension is negative.
    """
    return IntArray.zeros(n)


def int_array_from_rows(
    rows: List[List[Int]], cols: Int
) raises DecError -> IntArray:
    """Build an `len(rows) x cols` integer array from nested lists.

    Args:
        rows: The rows, each of length `cols`.
        cols: Number of columns.

    Returns:
        A `len(rows) x cols` integer array.

    Raises:
        DecError: If a row does not have `cols` entries.
    """
    # SAFETY: `a` is a fresh `len(rows) x cols` array, and each row was checked
    # to have `cols` entries.
    var a = int_array(len(rows), cols)
    for i in range(len(rows)):
        if len(rows[i]) != cols:
            raise DecError(.shape, "int_array_from_rows: ragged rows")
        for j in range(cols):
            a.unsafe_set(i * cols + j, Scalar[.int](rows[i][j]))
    return a^


def real_array_from_string(text: String) raises DecError -> RealArray:
    """Parses a real array from NumPy-style text, `"[[0, 0], [1, 0]]"` or
    `"[1.5, 2]"`.

    Args:
        text: Nested brackets of numbers, rank 1 or 2.

    Returns:
        The array.

    Raises:
        DecError: If the text does not parse, or has rank 0 or above 2.
    """
    var a = IArray[.float64].from_string(text)
    if a.ndim == 1:
        return RealArray(values=a.to_list())
    if a.ndim == 2:
        return RealArray(a.rows(), a.cols(), values=a.to_list())
    raise DecError(
        .shape, t"real_array_from_string: rank {a.ndim} (1 or 2 needed)"
    )


def real_array_from_iarray(a: IArray[.float64]) raises DecError -> RealArray:
    """Copies a `Float64` array of rank 1 or 2 into a `RealArray`.

    Args:
        a: The array.

    Returns:
        The same entries and shape.

    Raises:
        DecError: If `a` has rank 0 or above 2.
    """
    if a.ndim == 1:
        return RealArray(values=a.to_list())
    if a.ndim == 2:
        return RealArray(a.rows(), a.cols(), values=a.to_list())
    raise DecError(
        .shape, t"real_array_from_iarray: rank {a.ndim} (1 or 2 needed)"
    )


def iarray_from_real_array(a: RealArray) raises DecError -> IArray[.float64]:
    """Copies a `RealArray` into an `IArray[.float64]`, for the array
    writers.

    Args:
        a: The array.

    Returns:
        The same entries and shape.

    Raises:
        DecError: Never in practice; the shape is that of `a`.
    """
    var values = List[Float64](capacity=a.size)
    # SAFETY: `i` runs over `a.size`, the number of entries of `a`.
    for i in range(a.size):
        values.append(a.unsafe_get(i))
    if a.ndim == 1:
        return IArray[.float64](values=values^)
    return IArray[.float64]([a.rows(), a.cols()], values=values^)


def random_real_vector(n: Int) raises DecError -> RealArray:
    """Returns a vector of `n` samples from the uniform distribution on
    `[0, 1)`, drawn from `std.random`'s global generator.

    The samples are `random_float64(0, 1)` in order, so a
    `std.random.seed(s)` call before makes the vector repeatable.

    Args:
        n: The length.

    Returns:
        The random vector.

    Raises:
        DecError: If `n` is negative.
    """
    var out = RealArray.zeros(n)
    # SAFETY: `out` was made with `n` entries.
    for i in range(n):
        out.unsafe_set(i, random_float64(0, 1))
    return out^


def random_real_array(rows: Int, cols: Int) raises DecError -> RealArray:
    """Returns a `rows x cols` matrix of samples from the uniform
    distribution on `[0, 1)`, drawn row by row from `std.random`'s global
    generator as `random_real_vector` draws them.

    Args:
        rows: The number of rows.
        cols: The number of columns.

    Returns:
        The random matrix.

    Raises:
        DecError: If `rows` or `cols` is negative.
    """
    var out = RealArray.zeros(rows, cols)
    # SAFETY: `out` was made with `rows * cols` entries.
    for i in range(rows * cols):
        out.unsafe_set(i, random_float64(0, 1))
    return out^


def random_int_array(
    rows: Int, cols: Int, low: Int, high: Int
) raises DecError -> IntArray:
    """Returns a `rows x cols` matrix of integers drawn uniformly from
    `[low, high)` by `std.random`'s global generator.

    The entries come from one `randint` call over the whole array.

    Args:
        rows: The number of rows.
        cols: The number of columns.
        low: The smallest value.
        high: One past the largest value.

    Returns:
        The random matrix.

    Raises:
        DecError: If `rows` or `cols` is negative, or `high <= low`.
    """
    if high <= low:
        raise DecError(.value, t"random_int_array: empty range [{low}, {high})")
    # SAFETY: `randint` writes all `out.size` entries, so none is read before
    # it is written.
    var out = IntArray(unsafe_uninit_shape=[rows, cols])
    randint[.int](ptr=out.unsafe_ptr(), size=out.size, low=low, high=high - 1)
    return out^


def int_array_from_string(text: String) raises DecError -> IntArray:
    """Parses an integer array from NumPy-style text, `"[[0, 1], [1, 2]]"`.

    Args:
        text: Nested brackets of integers, of any rank.

    Returns:
        The array.

    Raises:
        DecError: If the text does not parse.
    """
    return IntArray.from_string(text)


def int_vector_from_list(values: List[Int]) raises DecError -> IntArray:
    """Build a 1-D integer array from a list.

    Args:
        values: The entries.

    Returns:
        A 1-D array of length `len(values)`.

    Raises:
        DecError: If a dimension is negative.
    """
    var a = int_vector(len(values))
    # SAFETY: `a` was made with `len(values)` entries.
    for i in range(len(values)):
        a.unsafe_set(i, Scalar[.int](values[i]))
    return a^


@inline(.always)
def rows_of[dt: DType](a: IArray[dt]) -> Int:
    """Length of the first axis (0 for a 0-d array).

    Parameters:
        dt: The element type.

    Args:
        a: The array.

    Returns:
        The number of rows.
    """
    # SAFETY: The constructors set `ndim` to `len(shape)`, so axis 0 exists.
    return Int(a.shape.unsafe_get(0)) if a.ndim >= 1 else 0


@inline(.always)
def rows_of(a: RealArray) -> Int:
    """Length of the first axis.

    Args:
        a: The array.

    Returns:
        The number of rows (a vector's length).
    """
    return a.rows()


@inline(.always)
def cols_of(a: RealArray) -> Int:
    """Length of the second axis (1 for a vector).

    Args:
        a: The array.

    Returns:
        The number of columns.
    """
    return a.cols()


@inline(.always)
def cols_of[dt: DType](a: IArray[dt]) -> Int:
    """Length of the second axis (1 for a 1-D array).

    Parameters:
        dt: The element type.

    Args:
        a: The array.

    Returns:
        The number of columns.
    """
    # SAFETY: The constructors set `ndim` to `len(shape)`, so axis 1 exists.
    return Int(a.shape.unsafe_get(1)) if a.ndim >= 2 else 1


@inline(.always)
def iget(a: IntArray, i: Int, j: Int) -> Int:
    """Element `(i, j)` of a C-contiguous 2-D integer array.

    Args:
        a: The array.
        i: The row (not bounds-checked).
        j: The column (not bounds-checked).

    Returns:
        The element as an `Int`.
    """
    # SAFETY: The caller keeps `i` below `rows_of(a)` and `j` below
    # `cols_of(a)`.
    return Int(a.unsafe_get(i * cols_of(a) + j))


@inline(.always)
def iset(mut a: IntArray, i: Int, j: Int, value: Int):
    """Set element `(i, j)` of a C-contiguous 2-D integer array.

    Args:
        a: The array to modify.
        i: The row (not bounds-checked).
        j: The column (not bounds-checked).
        value: The new value.
    """
    # SAFETY: The caller keeps `i` below `rows_of(a)` and `j` below
    # `cols_of(a)`.
    a.unsafe_set(i * cols_of(a) + j, Scalar[.int](value))


def row_list(a: IntArray, i: Int) -> List[Int]:
    """Row `i` of a 2-D integer array as a list.

    Args:
        a: The array.
        i: The row (not bounds-checked).

    Returns:
        The `cols_of(a)` entries of row `i`.
    """
    var c = cols_of(a)
    var out = List[Int](capacity=c)
    # SAFETY: The caller keeps `i` below `rows_of(a)`, and row `i` has `c`
    # entries.
    for j in range(c):
        out.append(Int(a.unsafe_get(i * c + j)))
    return out^


def real_row_list(a: RealArray, i: Int) -> List[Float64]:
    """Row `i` of a 2-D real array as a list.

    Args:
        a: The array.
        i: The row (not bounds-checked).

    Returns:
        The `cols_of(a)` entries of row `i`.
    """
    var c = cols_of(a)
    var out = List[Float64](capacity=c)
    # SAFETY: The caller keeps `i` below `rows_of(a)`, and row `i` has `c`
    # entries.
    for j in range(c):
        out.append(a.unsafe_get(i * c + j))
    return out^


def take_rows(a: RealArray, rows: List[Int]) raises DecError -> RealArray:
    """The rows of a 2-D real array selected by `rows`, in order.

    Args:
        a: The array.
        rows: Row indices; may repeat.

    Returns:
        A `len(rows) x cols_of(a)` array.

    Raises:
        DecError: If a row index is out of range.
    """
    var c = cols_of(a)
    _check_rows(rows, rows_of(a), "take_rows")
    var out = real_array(len(rows), c)
    # SAFETY: `out` is a fresh `len(rows) x c` array, and every entry of `rows`
    # was checked to be a row of `a`.
    for i in range(len(rows)):
        for j in range(c):
            out.unsafe_set(i * c + j, a.unsafe_get(rows[i] * c + j))
    return out^


def take_int_rows(a: IntArray, rows: List[Int]) raises DecError -> IntArray:
    """The rows of a 2-D integer array selected by `rows`, in order.

    Args:
        a: The array.
        rows: Row indices; may repeat.

    Returns:
        A `len(rows) x cols_of(a)` array.

    Raises:
        DecError: If a row index is out of range.
    """
    var c = cols_of(a)
    _check_rows(rows, rows_of(a), "take_int_rows")
    var out = int_array(len(rows), c)
    # SAFETY: `out` is a fresh `len(rows) x c` array, and every entry of `rows`
    # was checked to be a row of `a`.
    for i in range(len(rows)):
        for j in range(c):
            out.unsafe_set(i * c + j, a.unsafe_get(rows[i] * c + j))
    return out^


def _check_rows(rows: List[Int], n: Int, who: String) raises DecError:
    """Raise unless every entry of `rows` is in `0..n-1`."""
    for r in rows:
        if r < 0 or r >= n:
            raise DecError(.index, t"{who}: row {r} is outside 0..{n - 1}")


def compare_rows(a: IntArray, i: Int, b: IntArray, j: Int) -> Int:
    """Lexicographic comparison of row `i` of `a` with row `j` of `b`.

    Returns -1, 0 or 1. Both arrays must have the same number of columns.

    Args:
        a: The first array.
        i: A row of `a`.
        b: The second array.
        j: A row of `b`.

    Returns:
        -1, 0 or 1 as row `i` of `a` is less than, equal to, or
            greater than row `j` of `b`.
    """
    var c = cols_of(a)
    # SAFETY: The caller keeps `i` and `j` within the rows of `a` and `b`,
    # which have the same number of columns, `c`.
    for k in range(c):
        var x = Int(a.unsafe_get(i * c + k))
        var y = Int(b.unsafe_get(j * c + k))
        if x < y:
            return -1
        if x > y:
            return 1
    return 0


def lexsort_rows(a: IntArray) -> List[Int]:
    """Stable permutation that sorts the rows of `a` lexicographically.

    Equivalent to NumPy's `lexsort(a.T[::-1])`: the first column is the
    primary key. When the entries span a range not much larger than the
    number of rows, as vertex ids in a simplex array do, this is a counting
    sort by the first column, then a sort of each run of equal first
    entries by the other columns, in parallel; otherwise a merge sort.

    Args:
        a: A 2-D integer array.

    Returns:
        The row indices of `a` in sorted order.
    """
    var duplicate = 0
    return _lexsort_rows(a, duplicate)


def _lexsort_rows(a: IntArray, mut duplicate: Int) -> List[Int]:
    """`lexsort_rows`, also setting `duplicate` to the first position `t`
    of the sorted order whose row equals the one before, -1 if there is
    none, or -2 if it was not looked for (the merge sort's case)."""
    duplicate = -1
    var n = rows_of(a)
    if n < 2 or a.size == 0:
        var perm = List[Int](capacity=n)
        for i in range(n):
            perm.append(i)
        return perm^
    var lo = 0
    var hi = 0
    _scan_bounds[False](a, _no_copy(a), lo, hi)
    # hi - lo can overflow when lo < 0; lo + span cannot
    var span = 4 * n + 1024
    var narrow = hi - lo <= span if lo >= 0 else hi <= lo + span
    if narrow:
        # the scatter writes every entry
        # SAFETY: `_bucket_sort_rows` writes all `n` entries before it reads
        # any: its scatter puts each of the `n` rows at a position of its own.
        var perm = List[Int](unsafe_uninit_length=n)
        duplicate = _bucket_sort_rows(a, perm, lo, hi - lo + 1)
        return perm^
    var perm = List[Int](capacity=n)
    for i in range(n):
        perm.append(i)
    var scratch = List[Int](length=n, fill=0)
    _merge_sort_rows(a, perm, scratch, 0, n)
    duplicate = -2
    return perm^


@inline(.always)
def _exchange(mut x: Scalar[.int], mut y: Scalar[.int]):
    """Order `x <= y`, by min and max."""
    var lo = min(x, y)
    y = max(x, y)
    x = lo


def sort_each_row(mut a: IntArray):
    """Sort the entries of every row of a 2-D integer array in place.

    Args:
        a: The array to sort.
    """
    var r = rows_of(a)
    var c = cols_of(a)
    # SAFETY: `ap` points to the `r x c` entries of `a`, borrowed for the whole
    # loop. A chunk reads and writes only its rows `lo..hi - 1` of the `r`, and
    # no two chunks share a row.
    var ap = a.unsafe_ptr()

    def rows(chunk: Int, lo: Int, hi: Int) {ap, c}:
        # sorting networks: compare-exchanges by min and max, with no branch
        # to mispredict however the rows are ordered (rows are short:
        # simplex vertex lists)
        if c == 3:
            for i in range(lo, hi):
                var x0 = ap.unsafe_offset(3 * i)[]
                var x1 = ap.unsafe_offset(3 * i + 1)[]
                var x2 = ap.unsafe_offset(3 * i + 2)[]
                _exchange(x1, x2)
                _exchange(x0, x2)
                _exchange(x0, x1)
                ap.unsafe_offset(3 * i)[] = x0
                ap.unsafe_offset(3 * i + 1)[] = x1
                ap.unsafe_offset(3 * i + 2)[] = x2
            return
        if c == 4:
            for i in range(lo, hi):
                var x0 = ap.unsafe_offset(4 * i)[]
                var x1 = ap.unsafe_offset(4 * i + 1)[]
                var x2 = ap.unsafe_offset(4 * i + 2)[]
                var x3 = ap.unsafe_offset(4 * i + 3)[]
                _exchange(x0, x1)
                _exchange(x2, x3)
                _exchange(x0, x2)
                _exchange(x1, x3)
                _exchange(x1, x2)
                ap.unsafe_offset(4 * i)[] = x0
                ap.unsafe_offset(4 * i + 1)[] = x1
                ap.unsafe_offset(4 * i + 2)[] = x2
                ap.unsafe_offset(4 * i + 3)[] = x3
            return
        for i in range(lo, hi):
            # odd-even transposition: c rounds of neighbor exchanges
            var base = i * c
            for round in range(c):
                for j in range(round % 2, c - 1, 2):
                    var x = ap.unsafe_offset(base + j)[]
                    var y = ap.unsafe_offset(base + j + 1)[]
                    ap.unsafe_offset(base + j)[] = min(x, y)
                    ap.unsafe_offset(base + j + 1)[] = max(x, y)

    parallel_ranges(r, 50_000, rows)


def require_distinct_simplices(
    sorted_rows: IntArray, who: String
) raises DecError:
    """Raise unless every row (simplex) has distinct vertices and no two rows
    hold the same vertices.

    Args:
        sorted_rows: Simplices with each row sorted (`sort_each_row`).
        who: The caller, named in the error message.

    Raises:
        DecError: If a simplex repeats a vertex, or two simplices have the same
            vertices (in any order).
    """
    _ = _distinct_simplices_order(sorted_rows, who)


def _distinct_simplices_order(
    sorted_rows: IntArray, who: String
) raises DecError -> List[Int]:
    """`require_distinct_simplices`, returning the rows' lexicographic order:
    empty when the rows are already in increasing order, else
    `lexsort_rows(sorted_rows)`."""
    var r = rows_of(sorted_rows)
    var c = cols_of(sorted_rows)
    # one pass, in parallel chunks: the first row of each chunk that
    # repeats a vertex, and whether the rows are in strictly increasing
    # order, which makes them distinct without sorting them (generated
    # meshes usually are)
    comptime SERIAL_BELOW = 50_000
    var chunks = num_chunks(r, SERIAL_BELOW)
    var repeats = List[Int](length=chunks, fill=-1)
    var unordered = List[Bool](length=chunks, fill=False)
    # SAFETY: `sp` is indexed only by rows below `r` and columns below `c` of
    # `sorted_rows`, which has `r x c` entries. `rp` and `up` point to `chunks`
    # entries, one per chunk of the loop (the same `num_chunks` arguments), and
    # each chunk writes only its own.
    var sp = sorted_rows.unsafe_ptr()
    var rp = repeats.unsafe_ptr()
    var up = unordered.unsafe_ptr()

    def rows(chunk: Int, lo: Int, hi: Int) {sp, rp, up, c}:
        var ordered = True
        for i in range(lo, hi):
            for j in range(1, c):
                if (
                    sp.unsafe_offset(i * c + j)[]
                    == sp.unsafe_offset(i * c + j - 1)[]
                ):
                    rp.unsafe_offset(chunk)[] = i
                    return
            if ordered and i > 0:
                for j in range(c):
                    var x = sp.unsafe_offset((i - 1) * c + j)[]
                    var y = sp.unsafe_offset(i * c + j)[]
                    if x != y:
                        ordered = x < y
                        break
                    if j == c - 1:
                        ordered = False
        up.unsafe_offset(chunk)[] = not ordered

    parallel_ranges(r, SERIAL_BELOW, rows)
    var sorted = True
    for k in range(chunks):
        var i = repeats[k]
        if i >= 0:
            for j in range(1, c):
                if iget(sorted_rows, i, j) == iget(sorted_rows, i, j - 1):
                    raise DecError(
                        .value,
                        (
                            t"{who}: simplex {i} repeats vertex"
                            t" {iget(sorted_rows, i, j)}"
                        ),
                    )
        if unordered[k]:
            sorted = False
    if sorted:
        return List[Int]()
    var duplicate = 0
    var order = _lexsort_rows(sorted_rows, duplicate)
    if duplicate == -1:
        return order^
    # neighbors in sorted order with the same vertices: each chunk's first
    # SAFETY: `order` is a permutation of the `r` rows, so `op` has `r`
    # entries, each a row of `sorted_rows`. `t - 1 >= 0` because `t` starts at
    # 1 or later. `fp` has one entry per chunk of the loop, and each chunk
    # writes only its own.
    var op = order.unsafe_ptr()
    var firsts = List[Int](length=chunks, fill=-1)
    var fp = firsts.unsafe_ptr()

    def pairs(chunk: Int, lo: Int, hi: Int) {sp, op, fp, c}:
        for t in range(max(lo, 1), hi):
            var a = op.unsafe_offset(t - 1)[] * c
            var b = op.unsafe_offset(t)[] * c
            var same = True
            for j in range(c):
                if sp.unsafe_offset(a + j)[] != sp.unsafe_offset(b + j)[]:
                    same = False
                    break
            if same:
                fp.unsafe_offset(chunk)[] = t
                return

    parallel_ranges(r, SERIAL_BELOW, pairs)
    for k in range(chunks):
        var t = firsts[k]
        if t >= 0:
            var a = order[t - 1]
            var b = order[t]
            raise DecError(
                .value,
                (
                    t"{who}: simplices {min(a, b)} and {max(a, b)} have the"
                    t" same vertices"
                ),
            )
    return order^


def unique_sorted_rows(a: IntArray) raises DecError -> IntArray:
    """Remove consecutive duplicate rows of an array whose rows are sorted.

    Args:
        a: A 2-D integer array with its rows in lexicographic order.

    Returns:
        The distinct rows of `a`, in order.

    Raises:
        DecError: If a dimension is negative.
    """
    var keep = List[Int]()
    for i in range(rows_of(a)):
        if i == 0 or compare_rows(a, i, a, i - 1) != 0:
            keep.append(i)
    return take_int_rows(a, keep)


def _copy_with_bounds(
    a: IntArray, mut lo: Int, mut hi: Int
) raises DecError -> IntArray:
    """A copy of the non-empty array `a`, setting `lo` and `hi` to its
    smallest and largest entries: one pass, in SIMD, and in parallel for
    large arrays."""
    # SAFETY: `_scan_bounds[True]` writes one entry of `out` per entry of `a`,
    # and the shapes agree, so nothing is left uninitialized. The cast drops
    # the origin; `out` is returned, so it outlives the call that uses `dst`.
    var out = IntArray(unsafe_uninit_shape=a.shape.copy())
    var dst = out.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    _scan_bounds[True](a, dst, lo, hi)
    return out^


def _bounds(a: IntArray, mut lo: Int, mut hi: Int) raises DecError:
    """Set `lo` and `hi` to the smallest and largest entries of the
    non-empty array `a`, in SIMD, and in parallel for large arrays."""
    _scan_bounds[False](a, _no_copy(a), lo, hi)


def _no_copy(
    a: IntArray,
) -> Pointer[Scalar[.int], MutUnsafeUntrackedOrigin]:
    """A pointer for `_scan_bounds[False]`'s `dst`, which it never writes."""
    # SAFETY: The pointer is only passed as the `dst` of `_scan_bounds[False]`,
    # which neither reads nor writes it, so the added mutability and the
    # dropped origin are never used.
    return (
        a.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )


def _scan_bounds[
    copy: Bool
](
    a: IntArray,
    dst: Pointer[Scalar[.int], MutUnsafeUntrackedOrigin],
    mut lo: Int,
    mut hi: Int,
):
    """The range of the contiguous array `a`, also copied to `dst` when
    `copy` is set."""
    var n = a.size
    # SAFETY: `src` has `n` entries and so does `dst` when `copy` is set (the
    # caller's contract); chunks cover disjoint ranges of `0..n`, and a vector
    # is moved only when all `W` entries lie below `end`. `lp` and `hp` have
    # one entry per chunk of the loop, and each chunk writes only its own.
    var src = a.unsafe_ptr()
    comptime SERIAL_BELOW = 1 << 18
    var chunks = num_chunks(n, SERIAL_BELOW)
    var los = List[Int](length=chunks, fill=Int.max)
    var his = List[Int](length=chunks, fill=Int.min)
    var lp = los.unsafe_ptr()
    var hp = his.unsafe_ptr()

    def body(chunk: Int, start: Int, end: Int) {src, dst, lp, hp}:
        comptime W = 4
        var mn = SIMD[.int, W](Int.max)
        var mx = SIMD[.int, W](Int.min)
        var i = start
        while i + W <= end:
            var x = src.unsafe_load[width=W](i)
            comptime if copy:
                dst.unsafe_store(i, x)
            mn = min(mn, x)
            mx = max(mx, x)
            i += W
        var m0 = Int(mn.reduce_min())
        var m1 = Int(mx.reduce_max())
        while i < end:
            var x = src.unsafe_offset(i)[]
            comptime if copy:
                dst.unsafe_offset(i)[] = x
            m0 = min(m0, Int(x))
            m1 = max(m1, Int(x))
            i += 1
        lp.unsafe_offset(chunk)[] = m0
        hp.unsafe_offset(chunk)[] = m1

    parallel_ranges(n, SERIAL_BELOW, body)
    lo = Int.max
    hi = Int.min
    for c in range(chunks):
        lo = min(lo, los[c])
        hi = max(hi, his[c])


def max_entry(a: IntArray) -> Int:
    """Largest entry of a non-empty integer array.

    Args:
        a: The array (not checked to be non-empty).

    Returns:
        The largest entry.
    """
    # SAFETY: The caller ensures that `a` is not empty, so entry 0 exists; `i`
    # stays below `a.size`.
    var ap = a.unsafe_ptr()
    var m = Int(ap.unsafe_offset(0)[])
    for i in range(1, a.size):
        m = max(m, Int(ap.unsafe_offset(i)[]))
    return m


def min_entry(a: IntArray) -> Int:
    """Smallest entry of a non-empty integer array.

    Args:
        a: The array (not checked to be non-empty).

    Returns:
        The smallest entry.
    """
    # SAFETY: The caller ensures that `a` is not empty, so entry 0 exists; `i`
    # stays below `a.size`.
    var ap = a.unsafe_ptr()
    var m = Int(ap.unsafe_offset(0)[])
    for i in range(1, a.size):
        m = min(m, Int(ap.unsafe_offset(i)[]))
    return m


def vstack_int(a: IntArray, b: IntArray) raises DecError -> IntArray:
    """Stack two integer arrays with equal column counts vertically.

    Args:
        a: The top rows.
        b: The bottom rows.

    Returns:
        A `(rows_of(a) + rows_of(b)) x cols_of(a)` array.

    Raises:
        DecError: If the column counts differ.
    """
    if cols_of(a) != cols_of(b):
        raise DecError(.shape, "vstack_int: column counts differ")
    var c = cols_of(a)
    var out = int_array(rows_of(a) + rows_of(b), c)
    # SAFETY: `out` has `(rows_of(a) + rows_of(b)) * c` entries, which is
    # `a.size + b.size` for arrays of rank 1 or 2 with `c` columns each.
    for i in range(a.size):
        out.unsafe_set(i, a.unsafe_get(i))
    for i in range(b.size):
        out.unsafe_set(a.size + i, b.unsafe_get(i))
    return out^


def factorial(n: Int) -> Float64:
    """`n!` as a float.

    Args:
        n: A non-negative integer (negative gives 1).

    Returns:
        `n!`.
    """
    var f: Float64 = 1
    for i in range(2, n + 1):
        f *= Float64(i)
    return f


def parallelotope_volume(mut a: List[Float64], m: Int, n: Int) -> Float64:
    """The m-volume of the parallelotope spanned by `m` vectors in n-space.

    It is `prod |R_ii|` from a Householder QR factorization `A^T = Q R` of
    the `m x n` matrix `A` whose rows are the vectors, which equals
    `sqrt(det(A A^T))` without the Gram form's loss of precision near
    degeneracy (a rounding error of `eps` in `det(A A^T)` becomes
    `sqrt(eps)` in the volume).

    Args:
        a: The vectors, row after row (`m * n` entries); overwritten.
        m: Number of vectors, at most `n`.
        n: Their dimension.

    Returns:
        The volume (1 when `m == 0`).
    """
    var diag = List[Float64](length=m, fill=0)
    return parallelotope_volume(a, m, n, diag)


def parallelotope_volume(
    mut a: List[Float64], m: Int, n: Int, mut diag: List[Float64]
) -> Float64:
    """`parallelotope_volume(a, m, n)` with caller-provided scratch, for
    loops that must not allocate per call.

    Args:
        a: The vectors, row after row (`m * n` entries); overwritten.
        m: Number of vectors, at most `n`.
        n: Their dimension.
        diag: Scratch of at least `m` entries; overwritten.

    Returns:
        The volume (1 when `m == 0`).
    """
    if not _householder_rows(a, m, n, diag):
        return 0
    var product: Float64 = 1
    for j in range(m):
        product *= abs(diag[j])
    return product


def dual_basis(
    mut a: List[Float64], m: Int, n: Int, mut work: List[Float64]
) -> Bool:
    """Replace `m` independent vectors in n-space by their dual basis in
    their span.

    The rows `g_i` of the result satisfy `g_i . a_j = delta_ij` and lie in
    the span of the `a_j`: they are the rows of `(A A^T)^-1 A`, the
    gradients of the barycentric coordinates when the `a_j` are the edges
    `x_j - x_0` of a simplex. They are computed from a Householder QR
    factorization `A^T = Q R` as the rows of `R^-1 Q^T`, so for a simplex
    of width `h` and size `L` the error is about `eps L / h` relative; the
    Gram matrix `A A^T` would square that.

    Args:
        a: The vectors, row after row (`m * n` entries); overwritten with
            the dual basis.
        m: Number of vectors, at most `n`.
        n: Their dimension.
        work: Scratch space, resized to `m * (n + 1)` entries if smaller.

    Returns:
        False, leaving `a` undefined, if the vectors are linearly dependent
        (a zero diagonal entry of `R`).
    """
    if len(work) < m * (n + 1):
        work.resize(m * (n + 1), 0)
    var diag = List[Float64](length=m, fill=0)
    if not _householder_rows(a, m, n, diag):
        return False
    # g_c is column c of Q [R^-T; 0]: solve R^T y = e_c, pad y to n
    # entries, and apply H_(m-1), ..., H_0 (Q = H_0 ... H_(m-1))
    for c in range(m):
        var w = c * n
        for i in range(n):
            work[w + i] = 0
        for i in range(c, m):
            var t: Float64 = 1 if i == c else 0
            for k in range(c, i):
                t -= a[i * n + k] * work[w + k]  # R[k, i] is in row i
            work[w + i] = t / diag[i]
        for j in range(m - 1, -1, -1):
            var vv: Float64 = 0
            var vw: Float64 = 0
            for k in range(j, n):
                vv += a[j * n + k] * a[j * n + k]
                vw += a[j * n + k] * work[w + k]
            var f = 2 * vw / vv
            for k in range(j, n):
                work[w + k] -= f * a[j * n + k]
    for i in range(m * n):
        a[i] = work[i]
    return True


def frame_dual_basis(
    mut a: List[Float64], m: Int, n: Int, mut out: List[Float64]
) -> Bool:
    """The dual basis of `m` independent vectors in n-space, as coordinates
    in an orthonormal frame of their span.

    With `A^T = Q R` (Householder QR of the `m x n` matrix `A` whose rows
    are the vectors), the dual basis of `dual_basis` is the rows of
    `R^-1 Q^T`; this returns `R^-1`, its coordinates in the frame `Q`.
    Inner products and Gram determinants of the dual vectors are the same
    in either form, and the triangular `R^-1` keeps their minors free of
    the cancellation a Gram matrix would bring.

    Args:
        a: The vectors, row after row (`m * n` entries); overwritten.
        m: Number of vectors, at most `n`.
        n: Their dimension.
        out: Set to the `m x m` row-major `R^-1` (resized if smaller).

    Returns:
        False, leaving `out` undefined, if the vectors are linearly
        dependent.
    """
    var diag = List[Float64](length=m, fill=0)
    return frame_dual_basis(a, m, n, out, diag)


def frame_dual_basis(
    mut a: List[Float64],
    m: Int,
    n: Int,
    mut out: List[Float64],
    mut diag: List[Float64],
) -> Bool:
    """`frame_dual_basis(a, m, n, out)` with caller-provided scratch, for
    loops that must not allocate per call.

    Args:
        a: The vectors, row after row (`m * n` entries); overwritten.
        m: Number of vectors, at most `n`.
        n: Their dimension.
        out: Set to the `m x m` row-major `R^-1` (resized if smaller).
        diag: Scratch of at least `m` entries; overwritten.

    Returns:
        False, leaving `out` undefined, if the vectors are linearly
        dependent.
    """
    if len(out) < m * m:
        out.resize(m * m, 0)
    if not _householder_rows(a, m, n, diag):
        return False
    # column c of R^-1 solves R x = e_c; R[i, k] (k > i) is in row k
    for c in range(m):
        for i in range(m - 1, -1, -1):
            var t: Float64 = 1 if i == c else 0
            for k in range(i + 1, c + 1):
                t -= a[k * n + i] * out[k * m + c]
            out[i * m + c] = t / diag[i] if i <= c else 0
    return True


def _householder_rows(
    mut a: List[Float64], m: Int, n: Int, mut diag: List[Float64]
) -> Bool:
    """Householder QR of `A^T`, for the `m x n` row-major `A` in `a`.

    Afterwards row `j` of `a` holds `R[k, j]` in columns `k < j` and the
    Householder vector `v_j` in columns `j..n-1` (`H_j = I - 2 v v^T / v^T
    v`), and `diag[j] = R[j, j]`. Returns False if a column of `A^T` is
    zero after the earlier reflections (dependent rows).
    """
    # Checked as `diag[j]` is below: compiled out with `-D ASSERT=none`.
    debug_assert[assert_mode="safe"](
        len(a) >= m * n, "expected ", m * n, " entries but got ", len(a)
    )
    # SAFETY: `a` holds `m * n` entries, as asserted above, and `r + k`
    # and `l * n + k` are entries `(j, k)` and `(l, k)` of that `m x n` matrix:
    # `j, l < m` and `k < n`. If `m > n`, row `j = n` has an empty sum and the
    # function returns before indexing past the row.
    for j in range(m):
        var r = j * n
        var norm2: Float64 = 0
        for k in range(j, n):
            norm2 += a.unsafe_get(r + k) * a.unsafe_get(r + k)
        var norm = sqrt(norm2)
        if norm == 0:
            return False
        # reflect row j onto -sign(x0) |x| e_j, and every later row with
        # it; row j itself becomes the Householder vector
        var x0 = a.unsafe_get(r + j)
        var alpha = -norm if x0 >= 0 else norm
        diag[j] = alpha
        a.unsafe_set(r + j, x0 - alpha)
        var vv: Float64 = 0
        for k in range(j, n):
            vv += a.unsafe_get(r + k) * a.unsafe_get(r + k)
        for l in range(j + 1, m):
            var dot: Float64 = 0
            for k in range(j, n):
                dot += a.unsafe_get(r + k) * a.unsafe_get(l * n + k)
            var f = 2 * dot / vv
            for k in range(j, n):
                a.unsafe_set(
                    l * n + k, a.unsafe_get(l * n + k) - f * a.unsafe_get(r + k)
                )
    return True


# ===----------------------------------------------------------------------=== #
# Private helpers
# ===----------------------------------------------------------------------=== #


def _bucket_sort_rows(
    a: IntArray, mut perm: List[Int], lo: Int, span: Int
) -> Int:
    """Stable sort of `perm` by the rows of `a`, whose entries lie in
    `[lo, lo + span)`: a counting sort by the first column, then each
    bucket of equal first entries by the other columns (insertion sort, in
    parallel, up to `_BUCKET_INSERTION_TO` rows; merge sort beyond).

    The counting sort runs in parallel by chunks of rows, each counting
    only the band of buckets between its rows' smallest and largest first
    entries; a bucket takes the rows of each chunk in turn, so the order
    is the serial one. When the other columns fit in 63 bits, the scatter
    also writes each row's other entries packed into one integer next to
    it, and the buckets sort by those keys instead of reading the rows
    again (`_row_tail_greater`).

    Returns the first position of the sorted order whose row equals the
    one before (equal rows share a bucket), or -1."""
    var n = rows_of(a)
    var c = cols_of(a)
    # SAFETY: For the loops below: `ap` has `n * c` entries and
    # `parallel_ranges` never passes an empty range, so row `r0` exists. `blp`
    # and `bhp` have one entry per chunk (`C` comes from the same arguments as
    # the loops'), and a chunk writes only its own.
    var ap = a.unsafe_ptr()
    # the count and the scatter are limited by memory, not arithmetic
    comptime ROWS_SERIAL_BELOW = 16384
    var C = num_chunks(n, ROWS_SERIAL_BELOW, memory_bound=True)
    var band_lo = List[Int](length=C, fill=0)
    var band_hi = List[Int](length=C, fill=span)
    var blp = band_lo.unsafe_ptr()
    var bhp = band_hi.unsafe_ptr()

    def bands(chunk: Int, r0: Int, r1: Int) {ap, blp, bhp, c, lo}:
        var x = Int(ap.unsafe_offset(r0 * c)[])
        var y = x
        for r in range(r0 + 1, r1):
            var v = Int(ap.unsafe_offset(r * c)[])
            x = min(x, v)
            y = max(y, v)
        blp.unsafe_offset(chunk)[] = x - lo
        bhp.unsafe_offset(chunk)[] = y - lo + 1

    if C > 1:
        parallel_ranges(n, ROWS_SERIAL_BELOW, bands, memory_bound=True)
    # rows per (chunk, bucket in its band); chunk k's counter of bucket v
    # is at band_base[k] + v
    var band_base = List[Int](length=C, fill=0)
    var total_band = 0
    for k in range(C):
        band_base[k] = total_band - band_lo[k]
        total_band += band_hi[k] - band_lo[k]
    # SAFETY: `counts` holds one counter per (chunk, bucket in the chunk's
    # band). `count` zeroes its chunk's whole band before adding to it, and
    # every chunk runs, so none is read uninitialized. The bands are disjoint
    # in `counts`, and a row's first entry minus `lo` lies in its chunk's band
    # by the choice of the band.
    var counts = List[Int](unsafe_uninit_length=total_band)
    var cp = counts.unsafe_ptr()
    var bbp = band_base.unsafe_ptr()

    def count(chunk: Int, r0: Int, r1: Int) {ap, cp, blp, bhp, bbp, c, lo}:
        var base = bbp.unsafe_offset(chunk)[]
        for v in range(blp.unsafe_offset(chunk)[], bhp.unsafe_offset(chunk)[]):
            cp.unsafe_offset(base + v)[] = 0
        for r in range(r0, r1):
            cp.unsafe_offset(base + Int(ap.unsafe_offset(r * c)[]) - lo)[] += 1

    parallel_ranges(n, ROWS_SERIAL_BELOW, count, memory_bound=True)
    # bucket v holds positions start[v]:start[v + 1]; chunk k writes its
    # rows of it from start[v] + counts[band_base[k] + v] on
    # SAFETY: `start` has `span + 1` entries and `v < span`. A chunk of
    # `totals` touches only the counters and the entry `v + 1` of its own
    # buckets `v`, and only those inside chunk `k`'s band.
    var start = List[Int](length=span + 1, fill=0)
    var stp = start.unsafe_ptr()

    def totals(chunk: Int, v0: Int, v1: Int) {cp, stp, blp, bhp, bbp, C}:
        for v in range(v0, v1):
            var t = 0
            for k in range(C):
                if blp.unsafe_offset(k)[] <= v < bhp.unsafe_offset(k)[]:
                    var at = bbp.unsafe_offset(k)[] + v
                    var x = cp.unsafe_offset(at)[]
                    cp.unsafe_offset(at)[] = t
                    t += x
            stp.unsafe_offset(v + 1)[] = t

    parallel_ranges(span, 65536, totals)
    for v in range(span):
        stp.unsafe_offset(v + 1)[] += stp.unsafe_offset(v)[]
    var bits = 0
    while (1 << bits) < span:
        bits += 1
    var packed = (c - 1) * bits <= 63
    # SAFETY: `perm` has `n` entries, as has `keys` when `packed` (it is not
    # touched otherwise). The counts make `at` a different position in `0..n`
    # for each row, so `scatter` writes every entry of both exactly once,
    # before `by_keys` or `buckets` reads them, and no two chunks write the
    # same one. Each chunk updates only its own band of `cp`.
    var keys = List[Int](unsafe_uninit_length=n if packed else 0)
    var kp = keys.unsafe_ptr()
    var pp = perm.unsafe_ptr()

    def scatter(
        chunk: Int, r0: Int, r1: Int
    ) {ap, cp, stp, pp, kp, bbp, c, lo, bits, packed}:
        var base = bbp.unsafe_offset(chunk)[]
        for r in range(r0, r1):
            var v = Int(ap.unsafe_offset(r * c)[]) - lo
            var at = stp.unsafe_offset(v)[] + cp.unsafe_offset(base + v)[]
            cp.unsafe_offset(base + v)[] += 1
            pp.unsafe_offset(at)[] = r
            if packed:
                var key = 0
                for j in range(1, c):
                    key = (key << bits) | (
                        Int(ap.unsafe_offset(r * c + j)[]) - lo
                    )
                kp.unsafe_offset(at)[] = key

    parallel_ranges(n, ROWS_SERIAL_BELOW, scatter, memory_bound=True)
    _ = counts^
    _ = band_lo^
    _ = band_hi^
    _ = band_base^
    comptime SERIAL_BELOW = 16384
    var chunks = num_chunks(span, SERIAL_BELOW)
    var large = List[Bool](length=chunks, fill=False)
    var dups = List[Int](length=chunks, fill=-1)
    # SAFETY: Bucket `v < span` holds the positions `b0..b1 - 1` of `pp` and
    # `kp`, disjoint from every other bucket's, and `t`, `u`, and `u + 1` stay
    # in it (`u >= b0` is tested before each read). `lp` and `dp` have one
    # entry per chunk of the loop, and each chunk writes only its own. The
    # entries of `pp` are rows of `a`, as `_row_tail_greater` needs.
    var lp = large.unsafe_ptr()
    var dp = dups.unsafe_ptr()

    def by_keys(chunk: Int, v0: Int, v1: Int) {pp, kp, stp, lp, dp}:
        for v in range(v0, v1):
            var b0 = stp.unsafe_offset(v)[]
            var b1 = stp.unsafe_offset(v + 1)[]
            if b1 - b0 > _BUCKET_INSERTION_TO:
                lp.unsafe_offset(chunk)[] = True
                continue
            for t in range(b0 + 1, b1):
                var key = kp.unsafe_offset(t)[]
                var row = pp.unsafe_offset(t)[]
                var u = t - 1
                while u >= b0 and kp.unsafe_offset(u)[] > key:
                    kp.unsafe_offset(u + 1)[] = kp.unsafe_offset(u)[]
                    pp.unsafe_offset(u + 1)[] = pp.unsafe_offset(u)[]
                    u -= 1
                kp.unsafe_offset(u + 1)[] = key
                pp.unsafe_offset(u + 1)[] = row
            if dp.unsafe_offset(chunk)[] < 0:
                for t in range(b0 + 1, b1):
                    if kp.unsafe_offset(t)[] == kp.unsafe_offset(t - 1)[]:
                        dp.unsafe_offset(chunk)[] = t
                        break

    def buckets(chunk: Int, v0: Int, v1: Int) {ap, pp, stp, lp, dp, c}:
        for v in range(v0, v1):
            var b0 = stp.unsafe_offset(v)[]
            var b1 = stp.unsafe_offset(v + 1)[]
            if b1 - b0 > _BUCKET_INSERTION_TO:
                lp.unsafe_offset(chunk)[] = True
                continue
            for t in range(b0 + 1, b1):
                var key = pp.unsafe_offset(t)[]
                var u = t - 1
                while u >= b0 and _row_tail_greater(
                    ap, c, pp.unsafe_offset(u)[], key
                ):
                    pp.unsafe_offset(u + 1)[] = pp.unsafe_offset(u)[]
                    u -= 1
                pp.unsafe_offset(u + 1)[] = key
            if dp.unsafe_offset(chunk)[] < 0:
                for t in range(b0 + 1, b1):
                    if not _row_tail_greater(
                        ap, c, pp.unsafe_offset(t)[], pp.unsafe_offset(t - 1)[]
                    ):
                        dp.unsafe_offset(chunk)[] = t
                        break

    if packed:
        parallel_ranges(span, SERIAL_BELOW, by_keys)
    else:
        parallel_ranges(span, SERIAL_BELOW, buckets)
    _ = keys^
    var duplicate = -1
    for k in range(chunks):
        if duplicate < 0:
            duplicate = dups[k]
    var any_large = False
    for k in range(chunks):
        any_large = any_large or large[k]
    if not any_large:
        return duplicate
    var scratch = List[Int](length=n, fill=0)
    for v in range(span):
        var b0 = start[v]
        var b1 = start[v + 1]
        if b1 - b0 > _BUCKET_INSERTION_TO:
            _merge_sort_rows(a, perm, scratch, b0, b1)
            if duplicate < 0 or b0 < duplicate:
                for t in range(b0 + 1, b1):
                    if compare_rows(a, perm[t - 1], a, perm[t]) == 0:
                        if duplicate < 0 or t < duplicate:
                            duplicate = t
                        break
    return duplicate


comptime _BUCKET_INSERTION_TO = 32
"""`_bucket_sort_rows` sorts buckets up to this long by insertion."""


@inline(.always)
def _row_tail_greater(
    ap: Pointer[Scalar[.int], _], c: Int, x: Int, y: Int
) -> Bool:
    """Whether row `x` of the `c`-column array at `ap` is greater than row
    `y` from the second column on."""
    # SAFETY: The caller passes rows `x` and `y` of an array with `c` columns,
    # and `j < c`.
    for j in range(1, c):
        var p = ap.unsafe_offset(x * c + j)[]
        var q = ap.unsafe_offset(y * c + j)[]
        if p != q:
            return p > q
    return False


def _merge_sort_rows(
    a: IntArray, mut perm: List[Int], mut scratch: List[Int], lo: Int, hi: Int
):
    if hi - lo < 2:
        return
    if hi - lo <= 16:
        for i in range(lo + 1, hi):
            var key = perm[i]
            var j = i - 1
            while j >= lo and compare_rows(a, perm[j], a, key) > 0:
                perm[j + 1] = perm[j]
                j -= 1
            perm[j + 1] = key
        return
    var mid = (lo + hi) // 2
    _merge_sort_rows(a, perm, scratch, lo, mid)
    _merge_sort_rows(a, perm, scratch, mid, hi)
    var i = lo
    var j = mid
    var k = lo
    while i < mid and j < hi:
        if compare_rows(a, perm[j], a, perm[i]) < 0:
            scratch[k] = perm[j]
            j += 1
        else:
            scratch[k] = perm[i]
            i += 1
        k += 1
    while i < mid:
        scratch[k] = perm[i]
        i += 1
        k += 1
    while j < hi:
        scratch[k] = perm[j]
        j += 1
        k += 1
    for t in range(lo, hi):
        perm[t] = scratch[t]
