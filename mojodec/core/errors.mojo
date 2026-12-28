"""What MojoDEC raises (`mojodec.core.errors`): `DecError`, with its kind.

```mojo
from mojodec import DecError, SimplicialComplex, SimplicialMesh

def build(mesh: SimplicialMesh) raises DecError -> Optional[SimplicialComplex]:
    try:
        return SimplicialComplex(mesh)
    except e:
        if e.kind == .topology:
            return None
        raise e^
```
"""

from std.io import IOError

from molina.errors import LinalgError


enum DecErrorKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Tells what went wrong, for a caller that handles some failures.

    The enum is open: later releases can add kinds, so a `match` over it needs a
    `case _` arm.
    """

    case shape
    """Sizes do not fit: of arrays, of values for a set of cells, or of a matrix."""
    case index
    """A cell, a vertex, or a dimension is out of range, or is not in the
    complex."""
    case value
    """An argument is outside the values it can have."""
    case mismatch
    """Operands belong to different complexes, or are of kinds that do not go
    together."""
    case topology
    """The mesh is not orientable or not a pseudomanifold, or the cells are not a
    subcomplex."""
    case geometry
    """A simplex is degenerate, or the complex was built without geometry."""
    case singular
    """A matrix is singular, or too close to it to be factored."""
    case not_definite
    """A matrix that must be positive definite is not."""
    case not_symmetric
    """A matrix that must be symmetric is not."""
    case not_converged
    """An iteration did not converge in the steps it may take."""
    case file
    """A file cannot be read or written."""
    case format
    """A file does not hold what it should, or cannot hold what was given."""
    case external
    """Python, or code of the caller's, failed."""
    case internal
    """A bug in MojoDEC or molina."""

    comptime _enum_is_exhaustive = False


struct DecError(Copyable, Writable):
    """The failure of an operation of MojoDEC."""

    var kind: DecErrorKind
    """What went wrong."""
    var message: String
    """The description, with the operation and the sizes or values."""

    def __init__(out self, kind: DecErrorKind, message: Some[Writable]):
        """Describes a failure.

        Args:
            kind: What went wrong.
            message: The description.
        """
        self.kind = kind
        self.message = String(message)

    @implicit
    def __init__(out self, error: LinalgError):
        """Converts a failure of molina's: of the same kind, or `value` for
        arrays that are inconsistent.

        Args:
            error: The failure.
        """
        match error.kind:
            case .shape:
                self.kind = .shape
            case .index:
                self.kind = .index
            case .value:
                self.kind = .value
            case .structure:
                self.kind = .value
            case .singular:
                self.kind = .singular
            case .not_definite:
                self.kind = .not_definite
            case .not_symmetric:
                self.kind = .not_symmetric
            case .not_converged:
                self.kind = .not_converged
            case .external:
                self.kind = .external
            case _:
                self.kind = .internal
        self.message = error.message.copy()

    @implicit
    def __init__(out self, error: IOError):
        """Converts the failure of a file operation: of kind `file`.

        Args:
            error: The failure.
        """
        self.kind = .file
        self.message = String(error)

    def write_to(self, mut writer: Some[Writer]):
        """Writes the description, without the kind.

        Args:
            writer: Where to write.
        """
        writer.write(self.message)
