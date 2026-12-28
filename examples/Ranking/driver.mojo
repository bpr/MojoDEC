# Least squares ranking on graphs.
#
# Reference:
#   Least Squares Ranking on Graphs, Hodge Laplacians, Time Optimality,
#   and Iterative Methods. A. N. Hirani, K. Kalyanaraman, S. Watts.
#   arXiv:1011.1716 [cs.NA]
#
# Run from the repository root:  pixi run examples Ranking
# or from this directory:  pixi run mojo run -I ../.. -I ../../build driver.mojo


from mojodec import AbstractSimplicialComplex, loadtxt, lsqr
from mojodec.core.utils import iget, int_array, iset, real_vector, rows_of


def main() raises:
    # load graph and edge values: each row is (i, j, omega_ij)
    var data = loadtxt[.int]("data.txt")
    var n = rows_of(data)
    var edges = int_array(n, 2)
    var omega = real_vector(n)  # pairwise comparisons
    for r in range(n):
        iset(edges, r, 0, iget(data, r, 0))
        iset(edges, r, 1, iget(data, r, 1))
        # SAFETY: `omega` has `n` entries.
        omega.unsafe_set(r, Float64(iget(data, r, 2)))

    # abstract simplicial complex from the edges
    var asc = AbstractSimplicialComplex([edges^])
    ref B1 = asc.chain_complex().boundary(1)  # boundary matrix

    # least squares problem B1^T alpha ~= omega
    var alpha = lsqr(B1.T(), omega).take_x()

    # set the minimum to 0
    # SAFETY: `alpha` has a value per item ranked, at least 1, and the loops
    # run over its size.
    var lo = alpha.unsafe_get(0)
    for i in range(alpha.size):
        lo = min(lo, alpha.unsafe_get(i))
    for i in range(alpha.size):
        alpha.unsafe_set(i, alpha.unsafe_get(i) - lo)
    for i in range(alpha.size):
        print(i, alpha.unsafe_get(i))
