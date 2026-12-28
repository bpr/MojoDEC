# Read ASCII vertex and element files, write a MojoDEC/PyDEC mesh, read it
# back, and plot it to square_8.png. The written files should match those
# in ExpectedOutput/.
#
# Run from the repository root:  pixi run examples MakeMesh [--show]
# or from this directory:  pixi run mojo run -I ../.. -I ../../build make_mesh.mojo [--show]
# --show also opens the figures in windows (see examples/README.md).


from mojodec import RealArray, SimplicialMesh, loadtxt, read_mesh, write_mesh
from mojodec.vis import pyplot, show_requested


def same_values(a: RealArray, b: RealArray) -> Bool:
    if a.rows() != b.rows() or a.cols() != b.cols():
        return False
    # SAFETY: The arrays have the same shape, so the same size.
    for i in range(a.size):
        if a.unsafe_get(i) != b.unsafe_get(i):
            return False
    return True


def main() raises:
    var vertices = loadtxt("v.txt")
    var elements = loadtxt[.int]("s.txt")  # 1-based in the file
    # SAFETY: The loop runs over the array's own size.
    for i in range(elements.size):
        elements.unsafe_set(i, elements.unsafe_get(i) - 1)
    var mymesh = SimplicialMesh(vertices, elements)
    write_mesh("square_8.xml", mymesh, format=.BASIC)
    var rmesh = read_mesh("square_8.xml")
    print(rmesh)
    var expected = read_mesh("ExpectedOutput/square_8.xml")
    var same = (
        same_values(rmesh.vertices, mymesh.vertices)
        and rmesh.elements == mymesh.elements
        and same_values(rmesh.vertices, expected.vertices)
        and rmesh.elements == expected.elements
    )
    print("round trip matches input and ExpectedOutput:", same)

    var show = show_requested()
    var plt = pyplot(interactive=show)
    var V = rmesh.vertices.to_numpy()
    plt.triplot(V.T[0], V.T[1], rmesh.elements.to_numpy())
    plt.savefig("square_8.png")
    print("wrote square_8.png")
    if show:
        plt.show()  # one window per figure; returns when all are closed
