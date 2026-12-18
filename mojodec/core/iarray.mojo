# ===----------------------------------------------------------------------=== #
# MojoDEC: Discrete Exterior Calculus in Mojo.
# Largely inspired by PyDEC (https://github.com/hirani/pydec).
# ===----------------------------------------------------------------------=== #
"""
Integer arrays (`mojodec.core.iarray`).
=======================================
`IArray[dtype]`: a C-contiguous array of any rank, and `IntArray`, its
`Int` form, which holds MojoDEC's simplex arrays, cube arrays, parities,
bitmaps, and index lists. Real vectors and matrices are molina's
`RealArray` instead; the other element types serve the array readers and
writers (`read_array`, `write_array`, `loadtxt`), which move any NumPy
dtype through a file.

The method names are those of NuMojo's `NDArray`, which `IArray`
replaced, and of `RealArray`: flat element access (`unsafe_get`,
`unsafe_set`, SIMD `unsafe_load`/`unsafe_store`, `unsafe_ptr`), `size`,
`ndim`, and `shape`. Element `(i, j)` of an `r x c` array is at flat
offset `i * c + j`, and in general the last index varies fastest.

```mojo
from mojodec.core.iarray import IArray, IntArray

var S = IntArray.from_string("[[0, 1, 2], [1, 2, 3]]")
print(S.rows(), S.cols(), S[1, 2])          # 2 3 3
var B = IntArray.zeros([3, 3, 3])           # rank 3
var x = IArray[DType.float32].zeros(4)      # for a binary file
```
"""

from std.memory import unsafe_memcpy, unsafe_memset_zero
from std.python import Python, PythonObject


comptime IntArray = IArray[DType.int]
"""A C-contiguous array of machine integers."""


struct IArray[dtype: DType](Copyable, Movable, Sized, Writable):
    """A C-contiguous array of `Scalar[dtype]` of any rank.

    Parameters:
        dtype: The element type.
    """

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    comptime Element = Scalar[Self.dtype]
    """The element type."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _data: List[Self.Element]
    """The entries, last index fastest."""
    var shape: List[Int]
    """The length of each axis."""
    var ndim: Int
    """The rank: the number of axes."""
    var size: Int
    """The number of entries."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self, var shape: List[Int], *, var values: List[Self.Element]
    ) raises:
        """Creates an array of the given shape holding `values`.

        Args:
            shape: The length of each axis.
            values: The entries, last index fastest, taken.

        Raises:
            Error: If an axis length is negative, or `values` does not have
                one entry per position.
        """
        var n = _product(shape)
        if len(values) != n:
            raise Error(
                t"IArray: {len(values)} values for {n} positions of the shape"
            )
        self.ndim = len(shape)
        self.size = n
        self.shape = shape^
        self._data = values^

    def __init__(out self, *, var values: List[Self.Element]):
        """Creates a vector holding `values`.

        Args:
            values: The entries, taken.
        """
        self.size = len(values)
        self.ndim = 1
        self.shape = [self.size]
        self._data = values^

    def __init__(out self, *, var unsafe_uninit_shape: List[Int]) raises:
        """Creates an array of the given shape without initializing its
        entries.

        Write every entry before reading any. Use it for outputs a loop
        fills in full, parallel loops especially, where zero-filling would
        be a serial pass that takes every page fault on one thread.

        Args:
            unsafe_uninit_shape: The length of each axis.

        Raises:
            Error: If an axis length is negative.
        """
        var n = _product(unsafe_uninit_shape)
        self.ndim = len(unsafe_uninit_shape)
        self.size = n
        self.shape = unsafe_uninit_shape^
        self._data = List[Self.Element](unsafe_uninit_length=n)

    # ===------------------------------------------------------------------=== #
    # Factory methods
    # ===------------------------------------------------------------------=== #

    @staticmethod
    def zeros(var shape: List[Int]) raises -> Self:
        """Returns an array of zeros of the given shape.

        Args:
            shape: The length of each axis.

        Returns:
            The array of zeros.

        Raises:
            Error: If an axis length is negative.
        """
        var out = Self(unsafe_uninit_shape=shape^)
        if out.size > 0:
            unsafe_memset_zero(out._data.unsafe_ptr(), out.size)
        return out^

    @staticmethod
    def zeros(n: Int) raises -> Self:
        """Returns a vector of `n` zeros.

        Args:
            n: The length.

        Returns:
            The zero vector.

        Raises:
            Error: If `n` is negative.
        """
        return Self.zeros([n])

    @staticmethod
    def zeros(rows: Int, cols: Int) raises -> Self:
        """Returns a `rows x cols` matrix of zeros.

        Args:
            rows: The number of rows.
            cols: The number of columns.

        Returns:
            The zero matrix.

        Raises:
            Error: If `rows` or `cols` is negative.
        """
        return Self.zeros([rows, cols])

    @staticmethod
    def full(var shape: List[Int], value: Self.Element) raises -> Self:
        """Returns an array of the given shape with every entry `value`.

        Args:
            shape: The length of each axis.
            value: The entry.

        Returns:
            The filled array.

        Raises:
            Error: If an axis length is negative.
        """
        var n = _product(shape)
        return Self(shape^, values=List[Self.Element](length=n, fill=value))

    @staticmethod
    def ones(var shape: List[Int]) raises -> Self:
        """Returns an array of ones of the given shape.

        Args:
            shape: The length of each axis.

        Returns:
            The array of ones.

        Raises:
            Error: If an axis length is negative.
        """
        return Self.full(shape^, 1)

    @staticmethod
    def ones(rows: Int, cols: Int) raises -> Self:
        """Returns a `rows x cols` matrix of ones.

        Args:
            rows: The number of rows.
            cols: The number of columns.

        Returns:
            The matrix of ones.

        Raises:
            Error: If `rows` or `cols` is negative.
        """
        return Self.full([rows, cols], 1)

    @staticmethod
    def from_string(text: String) raises -> Self:
        """Parses NumPy-style nested brackets, `"[[0, 1], [2, 3]]"`.

        Numbers are separated by commas or white space; the depth of the
        brackets around them gives the rank. Integer types parse each
        number with `atol` and floating-point types with `atof`, so
        exponents (`1e4`) are read.

        Args:
            text: The brackets and numbers.

        Returns:
            The array.

        Raises:
            Error: If the brackets are unbalanced or ragged, a number does
                not parse or is out of the type's range, or `dtype` is
                neither an integer, a floating-point type, nor `bool`.
        """
        var tokens = List[String]()
        var shape = List[Int]()
        _parse_nested(text, tokens, shape)
        var values = List[Self.Element](capacity=len(tokens))
        for token in tokens:
            values.append(_parse_element[Self.dtype](token))
        return Self(shape^, values=values^)

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __getitem__(self, *index: Int) raises -> Self.Element:
        """Returns the entry at a multi-index, bounds-checked: `a[i]` for a
        vector, `a[i, j]` for a matrix, one index per axis in general.

        Args:
            index: One index per axis.

        Returns:
            The entry.

        Raises:
            Error: If the number of indices is not the rank, or an index is
                out of range.
        """
        return self.unsafe_get(self._offset(index))

    def __setitem__(mut self, *index: Int, value: Self.Element) raises:
        """Sets the entry at a multi-index, bounds-checked.

        Args:
            index: One index per axis.
            value: The new entry.

        Raises:
            Error: If the number of indices is not the rank, or an index is
                out of range.
        """
        self.unsafe_set(self._offset(index), value)

    def __eq__(self, other: Self) -> Bool:
        """Returns whether the shapes and every entry are equal.

        Args:
            other: The array to compare with.

        Returns:
            True if the arrays have the same shape and entries.
        """
        if self.shape != other.shape:
            return False
        for i in range(self.size):
            if self.unsafe_get(i) != other.unsafe_get(i):
                return False
        return True

    def __ne__(self, other: Self) -> Bool:
        """Returns whether the shapes or some entry differ.

        Args:
            other: The array to compare with.

        Returns:
            True if the arrays differ in shape or in an entry.
        """
        return not self == other

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def __len__(self) -> Int:
        """Returns the length of the first axis, as NumPy's `len`.

        Returns:
            The number of rows (0 for a rank-0 array).
        """
        return self.rows()

    def write_to(self, mut writer: Some[Writer]):
        """Writes the entries in nested brackets, as NumPy's `repr` does
        without the `array(...)`.

        Args:
            writer: The destination.
        """
        if self.ndim == 0:
            if self.size > 0:
                writer.write(self.unsafe_get(0))
            return
        self._write_axis(writer, 0, 0)

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    @always_inline
    def rows(self) -> Int:
        """Returns the length of the first axis.

        Returns:
            The number of rows (0 for a rank-0 array).
        """
        return self.shape.unsafe_get(0) if self.ndim >= 1 else 0

    @always_inline
    def cols(self) -> Int:
        """Returns the length of the last axis of a matrix.

        Returns:
            The number of columns, the second axis's length, or 1 for an
            array of rank below 2.
        """
        return self.shape.unsafe_get(1) if self.ndim >= 2 else 1

    @always_inline
    def unsafe_get(self, index: Int) -> Self.Element:
        """Returns the entry at a flat index, unchecked.

        Args:
            index: The flat index, `0 <= index < size`.

        Returns:
            The entry.
        """
        # SAFETY: The caller keeps `index` within `size`, the list's length.
        return self._data.unsafe_ptr()[unsafe_offset=index]

    @always_inline
    def unsafe_set(mut self, index: Int, value: Self.Element):
        """Sets the entry at a flat index, unchecked.

        Args:
            index: The flat index, `0 <= index < size`.
            value: The new entry.
        """
        # SAFETY: The caller keeps `index` within `size`, the list's length.
        self._data.unsafe_ptr()[unsafe_offset=index] = value

    @always_inline
    def unsafe_load[
        width: Int = 1
    ](self, index: Int) -> SIMD[Self.dtype, width]:
        """Returns `width` consecutive entries from a flat index,
        unchecked.

        Parameters:
            width: The number of entries (defaults to 1).

        Args:
            index: The flat index of the first, `index + width <= size`.

        Returns:
            The entries as a vector.
        """
        # SAFETY: The caller keeps `index + width` within `size`.
        return self._data.unsafe_ptr().unsafe_load[width=width](index)

    @always_inline
    def unsafe_store[
        width: Int = 1
    ](mut self, index: Int, value: SIMD[Self.dtype, width]):
        """Stores `width` consecutive entries from a flat index, unchecked.

        Parameters:
            width: The number of entries (defaults to 1).

        Args:
            index: The flat index of the first, `index + width <= size`.
            value: The entries.
        """
        # SAFETY: The caller keeps `index + width` within `size`.
        self._data.unsafe_ptr().unsafe_store(index, value)

    def unsafe_ptr[
        mutable: Bool,
        //,
        org: Origin[mut=mutable],
    ](ref[org] self) -> Pointer[Self.Element, org]:
        """Returns a pointer to the first entry.

        Parameters:
            mutable: Whether the pointer may write (inferred).
            org: The origin of the array the pointer borrows (inferred).

        Returns:
            A pointer whose origin is tied to this array.
        """
        # SAFETY: The list is a field of `self`, so the cast pointer has the
        # origin and mutability of the reference to `self`.
        return (
            self._data.unsafe_ptr()
            .unsafe_mut_cast[mutable]()
            .unsafe_origin_cast[org]()
        )

    def reshape(deinit self, var shape: List[Int]) raises -> Self:
        """Returns the same entries under another shape.

        Args:
            shape: The length of each axis.

        Returns:
            The array, taken, with the new shape.

        Raises:
            Error: If `shape` does not have `size` positions.
        """
        return Self(shape^, values=self._data^)

    def to_list(self) -> List[Self.Element]:
        """Returns a copy of the entries in flat order.

        Returns:
            The entries, last index fastest.
        """
        return self._data.copy()

    def to_numpy(self) raises -> PythonObject:
        """Returns a NumPy copy of the array, with the same shape and the
        matching NumPy dtype.

        Imports NumPy, so it loads Python; nothing else here does.

        Returns:
            The NumPy array.

        Raises:
            Error: If NumPy cannot be imported, or `dtype` has no NumPy
                equivalent.
        """
        var np = Python.import_module("numpy")
        var dims = Python.list()
        for d in self.shape:
            dims.append(d)
        var out = np.empty(
            dims, dtype=_numpy_name[Self.dtype](), order=PythonObject("C")
        )
        var dst = out.__array_interface__[PythonObject("data")][
            0
        ].unsafe_get_as_pointer[Self.dtype]()
        # SAFETY: `out` is a fresh C-ordered NumPy array of `size` entries
        # of this dtype, and the list holds `size` entries.
        unsafe_memcpy(dest=dst, src=self._data.unsafe_ptr(), count=self.size)
        return out^

    def _offset(self, index: VariadicList[Int, ...]) raises -> Int:
        """The flat offset of a multi-index, bounds-checked."""
        if len(index) != self.ndim:
            raise Error(
                t"IArray: {len(index)} indices into a rank-{self.ndim} array"
            )
        var at = 0
        for d in range(self.ndim):
            var i = index[d]
            var n = self.shape[d]
            if i < 0 or i >= n:
                raise Error(t"IArray: index {i} out of range {n} on axis {d}")
            at = at * n + i
        return at

    def _write_axis(self, mut writer: Some[Writer], axis: Int, start: Int):
        """Write the sub-array at flat `start` that spans axes `axis..`."""
        var n = self.shape[axis]
        var stride = 1
        for d in range(axis + 1, self.ndim):
            stride *= self.shape[d]
        writer.write("[")
        for i in range(n):
            if i > 0:
                if axis == self.ndim - 1:
                    writer.write(", ")
                else:
                    # as NumPy: a blank line per axis closed, then indent
                    writer.write(",")
                    for _ in range(self.ndim - 1 - axis):
                        writer.write("\n")
                    for _ in range(axis + 1):
                        writer.write(" ")
            if axis == self.ndim - 1:
                writer.write(self.unsafe_get(start + i))
            else:
                self._write_axis(writer, axis + 1, start + i * stride)
        writer.write("]")


# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


def _product(shape: List[Int]) raises -> Int:
    """The number of positions of `shape`; raises on a negative axis."""
    var n = 1
    for d in shape:
        if d < 0:
            raise Error(t"IArray: negative axis length {d}")
        n *= d
    return n


def _parse_nested(
    text: String, mut tokens: List[String], mut shape: List[Int]
) raises:
    """Append the numbers of NumPy-style nested brackets to `tokens`, in
    order, and their shape to the empty `shape`."""
    # `shape` holds the length of each axis seen so far, or -1
    var counts = List[Int]()  # entries of each open bracket
    var leaf_depth = -1  # the depth of the numbers, once one is seen
    var closed = False
    var bytes = text.as_bytes()
    var n = len(bytes)
    var i = 0
    while i < n:
        var c = bytes[i]
        if c == UInt8(ord("[")):
            if closed:
                raise Error("IArray.from_string: text after the last ']'")
            var depth = len(counts)
            if leaf_depth >= 0 and depth >= leaf_depth:
                raise Error("IArray.from_string: ragged nesting")
            if depth > 0:
                counts[depth - 1] += 1
            if depth == len(shape):
                shape.append(-1)
            counts.append(0)
            i += 1
        elif c == UInt8(ord("]")):
            var depth = len(counts) - 1
            if depth < 0:
                raise Error("IArray.from_string: unbalanced ']'")
            var m = counts.pop()
            if shape[depth] == -1:
                shape[depth] = m
            elif shape[depth] != m:
                raise Error(
                    t"IArray.from_string: ragged axis {depth} ({shape[depth]}"
                    t" and {m} entries)"
                )
            if depth == 0:
                closed = True
            i += 1
        elif (
            c == UInt8(ord(","))
            or c == UInt8(ord(" "))
            or c == UInt8(ord("\n"))
            or c == UInt8(ord("\t"))
            or c == UInt8(ord("\r"))
        ):
            i += 1
        else:
            var depth = len(counts)
            if depth == 0 or closed:
                raise Error("IArray.from_string: a number outside brackets")
            if leaf_depth < 0:
                leaf_depth = depth
                if len(shape) > depth:
                    raise Error("IArray.from_string: ragged nesting")
            elif depth != leaf_depth:
                raise Error("IArray.from_string: ragged nesting")
            var j = i
            while j < n:
                var b = bytes[j]
                if (
                    b == UInt8(ord(","))
                    or b == UInt8(ord("]"))
                    or b == UInt8(ord("["))
                    or b == UInt8(ord(" "))
                    or b == UInt8(ord("\n"))
                    or b == UInt8(ord("\t"))
                    or b == UInt8(ord("\r"))
                ):
                    break
                j += 1
            tokens.append(String(from_utf8_lossy=bytes[i:j]))
            counts[depth - 1] += 1
            i = j
    if len(counts) != 0 or not closed:
        raise Error("IArray.from_string: unbalanced '['")
    if leaf_depth >= 0 and len(shape) != leaf_depth:
        raise Error("IArray.from_string: ragged nesting")


def _parse_element[dtype: DType](token: String) raises -> Scalar[dtype]:
    """One number of `IArray.from_string`, as `dtype`."""
    comptime if dtype == DType.bool:
        if token == "True" or token == "true" or token == "1":
            return Scalar[DType.bool](True).cast[dtype]()
        if token == "False" or token == "false" or token == "0":
            return Scalar[DType.bool](False).cast[dtype]()
        raise Error(t"IArray.from_string: {token} is not a bool")
    elif dtype.is_integral():
        var v = atol(token)
        var back = Scalar[dtype](v)
        if Int(back) != v:
            raise Error(t"IArray.from_string: {token} is out of range")
        return back
    elif dtype.is_floating_point():
        return atof(token).cast[dtype]()
    else:
        raise Error(t"IArray.from_string: unsupported dtype {dtype}")


def _numpy_name[dtype: DType]() raises -> String:
    """NumPy's name for `dtype`."""
    comptime if dtype == DType.int:
        return "intp"
    elif dtype == DType.uint:
        return "uintp"
    elif dtype == DType.bool:
        return "bool"
    elif dtype == DType.int8:
        return "int8"
    elif dtype == DType.int16:
        return "int16"
    elif dtype == DType.int32:
        return "int32"
    elif dtype == DType.int64:
        return "int64"
    elif dtype == DType.uint8:
        return "uint8"
    elif dtype == DType.uint16:
        return "uint16"
    elif dtype == DType.uint32:
        return "uint32"
    elif dtype == DType.uint64:
        return "uint64"
    elif dtype == DType.float16:
        return "float16"
    elif dtype == DType.float32:
        return "float32"
    elif dtype == DType.float64:
        return "float64"
    else:
        raise Error(t"IArray.to_numpy: no NumPy dtype for {dtype}")
