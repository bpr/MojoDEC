# Arrays: `RealArray`, `IntArray`, and `IArray`

MojoDEC has two array types, both C-contiguous (row-major) and both
standing in for NumPy's `ndarray`:

- **`RealArray`** (molina's `real_array`): `Float64` vectors and
  matrices, rank 1 or 2. Vertex coordinates, volumes, cochain values,
  dense matrices, and everything the solvers take. It has `+`, `-`, and
  scaling.
- **`IntArray`** (`mojodec.core.iarray`): `IArray[DType.int]`, of any
  rank. Simplex arrays, cube arrays, parities, bitmaps, and index lists.
  `IArray[dtype]` holds the other element types, which the array readers
  and writers need to move any NumPy dtype through a file.

`IArray` stores data and nothing more: it has no arithmetic, no
broadcasting, and no views. MojoDEC's integer arrays are built once and
read many times, so the loops that build them write entries directly.

```mojo
from mojodec import IArray, IntArray
from mojodec.core.utils import iget, int_array_from_rows, int_array_from_string

var S = int_array_from_string("[[0, 1, 2], [1, 2, 3]]")    # 2 x 3
var T = int_array_from_rows([[0, 1, 3], [1, 2, 3]], 3)       # the same shape
print(S.rows(), S.cols(), S[1, 2], iget(S, 1, 2))            # 2 3 3 3
var bitmap = IntArray.ones([3, 3, 2])                         # rank 3
bitmap[1, 1, 0] = 0
var block = IArray[DType.float32].zeros(4)
```

## Layout and indexing

An array of shape $(n_0, n_1, \dots, n_{r-1})$ keeps its entries in one
list, the last index varying fastest. Entry $(i_0, \dots, i_{r-1})$ is at
flat offset

$$
i_0 n_1 n_2 \cdots n_{r-1} + i_1 n_2 \cdots n_{r-1} + \dots + i_{r-1},
$$

so entry $(i, j)$ of an $r \times c$ matrix is at $i c + j$. `shape` is a
`List[Int]`, `ndim` its length, and `size` the product. `rows()` is the
first axis's length and `cols()` the second's (1 for a vector), as on
`RealArray`; `rows_of` and `cols_of` in `mojodec.core.utils` take either
type.

There are two kinds of access, as on `RealArray`:

- **Checked**: `a[i]`, `a[i, j]`, `a[i, j, k]`, ..., one index per
  axis. They raise when the number of indices is not the rank or an
  index is out of range.
- **Flat and unchecked**: `unsafe_get(k)`, `unsafe_set(k, v)`, SIMD
  `unsafe_load[width](k)` and `unsafe_store(k, v)`, and `unsafe_ptr()`.
  The hot loops use these, or `iget(a, i, j)` and `iset(a, i, j, v)`,
  which compute `i * cols + j`.

## Building arrays

| Need | Call |
| --- | --- |
| zeros, any shape | `IntArray.zeros(n)`, `.zeros(rows, cols)`, `.zeros([n0, n1, n2])` |
| ones, or a constant | `IntArray.ones(rows, cols)`, `.ones(shape)`, `.full(shape, value)` |
| from text | `int_array_from_string("[[0, 1], [1, 2]]")`, `IArray[dtype].from_string(text)` |
| from nested lists | `int_array_from_rows(rows, cols)`, `int_vector_from_list(values)` |
| from a list and a shape | `IArray[dtype](shape, values=values^)` |
| filled by a loop | `IArray[dtype](unsafe_uninit_shape=shape^)` |

`from_string` reads NumPy's bracket notation: numbers separated by
commas or white space, the bracket depth giving the rank. Integer types
parse each number with `atol` and floating-point types with `atof`, so
`1e4` is ten thousand. Ragged rows, unbalanced brackets, and numbers out
of the type's range raise.

`unsafe_uninit_shape` leaves the entries uninitialized. The parallel
loops that fill an output in full use it: zero-filling first would be a
serial pass that also takes every page fault on one thread.

## Reading and writing

`read_array[dtype](path)` and `loadtxt[dtype](path)` return an
`IArray[dtype]`; without a `dtype` they return a `RealArray` (rank 1 or 2).
`write_array` takes either, and writes an `IArray` in its own dtype, so
`IArray[DType.int32]` round-trips as `int32`. Binary values are converted
from the file's dtype directly, so 64-bit integers keep every digit.

`to_numpy()` copies an array into NumPy, with the same shape and the
matching NumPy dtype (`IntArray` becomes `intp`). It imports NumPy;
nothing else in `IArray` loads Python.

## Random arrays

`random_real_vector(n)`, `random_real_array(rows, cols)`, and
`random_int_array(rows, cols, low, high)` in `mojodec.core.utils` draw from
`std.random`'s global generator, so `std.random.seed(s)` makes them
repeatable. They draw in the order NuMojo's `random.rand` and
`random.randint` did, so tests and examples seeded before the move from
NuMojo see the same numbers.

## Pitfalls

- **No arithmetic.** `IArray` has `==` and `!=` (same shape and entries)
  but no `+` or `*`. Write the loop, or use a `RealArray`.
- **A bare `IArray` is not a type.** Write `IntArray` or
  `IArray[DType.int32]`; Mojo does not fill in the parameter.
- **`unsafe_uninit_shape` means uninitialized.** Every entry must be
  written before one is read; `zeros` is the safe default.
- **Checked indexing raises.** `a[i, j]` is for tests and setup; inside a
  loop, check the bounds once and use the flat accessors.
- **Floating-point `IArray`s are for I/O.** `IArray[DType.float64]` moves
  arrays of any rank through files; convert to a `RealArray` with
  `real_array_from_iarray` (rank 1 or 2) to compute with them.

## Moving from NuMojo

MojoDEC used NuMojo's `NDArray` until it replaced it with `IArray`, under
the same method names. Code that used NuMojo changes as follows:

| NuMojo | MojoDEC |
| --- | --- |
| `nm.NDArray[DType.int]` | `IntArray` |
| `nm.NDArray[dtype]` | `IArray[dtype]` |
| `nm.zeros[DType.int](Shape(r, c))` | `IntArray.zeros(r, c)` |
| `nm.ones[DType.int](Shape(3, 3, 2))` | `IntArray.ones([3, 3, 2])` |
| `nm.fromstring[DType.int](text)` | `int_array_from_string(text)` |
| `a[Item(i, j)]` | `a[i, j]` (one index per axis) |
| `a.flags.C_CONTIGUOUS` | always true |
| `nm.random.seed(s)` | `std.random.seed(s)` |
| `from_ndarray(nm.random.rand[f64](Shape(r, c)))` | `random_real_array(r, c)` |
| `from_ndarray`, `to_ndarray` | `real_array_from_iarray`, `iarray_from_real_array` |
