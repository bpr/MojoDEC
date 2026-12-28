# ===----------------------------------------------------------------------=== #
# MojoDEC: Discrete Exterior Calculus in Mojo.
# Largely inspired by PyDEC (https://github.com/hirani/pydec).
# ===----------------------------------------------------------------------=== #
"""
Text tables (`mojodec.routines.io.text`).
=========================================
`loadtxt` for whitespace-separated tables, as NumPy's default `loadtxt`
reads them: any run of spaces or tabs separates columns and `#` starts a
comment, so the space-padded tables shipped with PyDEC's examples read.
"""


from molina.real_array import RealArray
from mojodec.core.errors import DecError
from mojodec.core.iarray import IArray
from mojodec.core.utils import real_array_from_iarray


def loadtxt(path: String) raises DecError -> RealArray:
    """Read a whitespace-separated table of reals: `loadtxt[dtype]` with
    `Float64`, as a `RealArray`.

    Args:
        path: The text file to read.

    Returns:
        A `rows x cols` array, or a vector when there is one column.

    Raises:
        DecError: As `loadtxt[dtype]`.
    """
    return real_array_from_iarray(loadtxt[.float64](path))


def loadtxt[dtype: DType](path: String) raises DecError -> IArray[dtype]:
    """Read a whitespace-separated table into a 2-D `IArray` (1-D for
    one column); `loadtxt(path)`, without a `dtype`, gives a `RealArray`.

    Blank lines and lines holding only a comment are skipped. Values are
    parsed as `Float64` and truncated toward zero for integral `dtype`s.

    Parameters:
        dtype: The element type of the returned array.

    Args:
        path: The text file to read.

    Returns:
        A `(rows, cols)` array, or a `(rows,)` array when there is one
        column.

    Raises:
        DecError: If the file cannot be opened, a token is not a number, or rows
            have different numbers of columns.
    """
    var text: String
    with open(path, "r") as f:
        text = f.read()
    var values = List[Float64]()
    # integers apart, so 64-bit ones do not lose digits through Float64
    var ints = List[Int]()
    var rows = 0
    var cols = -1
    # split on "\n": Mojo 1.2's `splitlines()` also broke lines at tabs
    for line in text.split("\n"):
        var body = line
        if case .some(hash) = line.find("#"):
            body = line[byte=:hash]
        var n = 0
        for tok in body.split():
            comptime if dtype.is_integral():
                ints.append(_parse_int(tok))
            else:
                values.append(_parse_real(tok))
            n += 1
        if n == 0:
            continue
        if cols >= 0 and n != cols:
            raise DecError(
                .format, t"loadtxt: row {rows} has {n} columns, expected {cols}"
            )
        cols = n
        rows += 1
    var shape: List[Int] = [rows, cols]
    if cols <= 1:
        shape = [rows]
    var out = IArray[dtype].zeros(shape^)
    # SAFETY: Each of the `rows` rows appended `cols` values, all to `ints` or
    # all to `values`, so that list is as long as `out`.
    comptime if dtype.is_integral():
        for i in range(len(ints)):
            out.unsafe_set(i, Scalar[dtype](ints[i]))
    else:
        for i in range(len(values)):
            out.unsafe_set(i, Scalar[dtype](values[i]))
    return out^


def _parse_int(tok: StringSpan) raises DecError -> Int:
    """An integer token exactly, or a real one (`3.0`, `1e3`) truncated."""
    try:
        return atol(tok)
    except:
        return Int(_parse_real(tok))


def _parse_real(tok: StringSpan) raises DecError -> Float64:
    """A real token."""
    try:
        return atof(tok)
    except e:
        raise DecError(.format, t"loadtxt: {e}")
