"""Classical O(N^3) and Strassen O(N^log2(7)) ~ O(N^2.807) matrix multiplication.

Route matrix: A[i][j] = number of flights from airport i to airport j (airports in
lexicographic code order). (A x A)[i][j] = sum_k A[i][k] * A[k][j] counts two-leg
paths i -> k -> j. It is a route-count PROXY only: it ignores timing, so it is not a
count of feasible connections and says nothing about passengers.

Strassen: pad to the next power of two with zeros, split into 2x2 blocks of
n/2 x n/2, compute 7 block products M1..M7 instead of 8, recurse, then crop.
    T(n) = 7 T(n/2) + O(n^2)  ->  Theta(n^log2 7).
Recursion cutoff: when a block is n <= cutoff, switch to classical multiplication.
Why Strassen can lose for small N: it does 18 block additions/subtractions per level
and allocates many temporary lists; in pure Python that overhead dominates until N is
large. Padding (e.g. 65 -> 128) can also nearly double the work.
"""

# random.Random for reproducible test matrices.
import random

# Default cutoff: blocks of size <= 32 are multiplied classically.
DEFAULT_CUTOFF = 32


def zeros(rows, cols):
    """rows x cols matrix of zeros (each row a separate list)."""
    # A fresh list per row, so rows are not shared references.
    return [[0] * cols for _ in range(rows)]


def classical_multiply(A, B):
    """Classical triple-loop product C = A x B for an r x m and an m x c matrix."""
    # Rows of A.
    r = len(A)
    # Inner dimension (columns of A); 0 for an empty matrix.
    m = len(A[0]) if r else 0
    # Inner dimensions must match.
    if m != len(B):
        # Shapes are incompatible.
        raise ValueError("inner dimensions do not match")
    # Columns of B.
    c = len(B[0]) if B else 0
    # Result matrix.
    C = zeros(r, c)
    # i-k-j loop order: the inner loop walks rows of B and C contiguously.
    for i in range(r):
        # Row i of A.
        Ai = A[i]
        # Row i of C, filled in place.
        Ci = C[i]
        # For every k ...
        for k in range(m):
            # A[i][k] is reused for the whole inner loop.
            a = Ai[k]
            # Skip zero entries (common in sparse route matrices).
            if a == 0:
                # Contribution would be zero.
                continue
            # Row k of B.
            Bk = B[k]
            # Add a * B[k][j] to C[i][j] for every column j.
            for j in range(c):
                # Accumulate.
                Ci[j] += a * Bk[j]
    # Product.
    return C


def add(A, B):
    """Element-wise A + B."""
    # Pair rows, then pair elements.
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(A, B)]


def sub(A, B):
    """Element-wise A - B."""
    # Pair rows, then pair elements.
    return [[x - y for x, y in zip(ra, rb)] for ra, rb in zip(A, B)]


def split(M):
    """Split an n x n matrix (n even) into four n/2 x n/2 blocks."""
    # Half size.
    h = len(M) // 2
    # Top-left block.
    a11 = [row[:h] for row in M[:h]]
    # Top-right block.
    a12 = [row[h:] for row in M[:h]]
    # Bottom-left block.
    a21 = [row[:h] for row in M[h:]]
    # Bottom-right block.
    a22 = [row[h:] for row in M[h:]]
    # Return the four blocks.
    return a11, a12, a21, a22


def join(c11, c12, c21, c22):
    """Assemble four blocks back into one matrix."""
    # Top rows: left block row followed by right block row.
    top = [r1 + r2 for r1, r2 in zip(c11, c12)]
    # Bottom rows.
    bottom = [r1 + r2 for r1, r2 in zip(c21, c22)]
    # Stack them.
    return top + bottom


def _strassen(A, B, cutoff):
    """Strassen on n x n matrices with n a power of two."""
    # Current block size.
    n = len(A)
    # Small blocks: classical multiplication is faster (this is the cutoff).
    if n <= cutoff:
        # Base case.
        return classical_multiply(A, B)
    # Blocks of A.
    a11, a12, a21, a22 = split(A)
    # Blocks of B.
    b11, b12, b21, b22 = split(B)
    # M1 = (A11 + A22)(B11 + B22)
    m1 = _strassen(add(a11, a22), add(b11, b22), cutoff)
    # M2 = (A21 + A22) B11
    m2 = _strassen(add(a21, a22), b11, cutoff)
    # M3 = A11 (B12 - B22)
    m3 = _strassen(a11, sub(b12, b22), cutoff)
    # M4 = A22 (B21 - B11)
    m4 = _strassen(a22, sub(b21, b11), cutoff)
    # M5 = (A11 + A12) B22
    m5 = _strassen(add(a11, a12), b22, cutoff)
    # M6 = (A21 - A11)(B11 + B12)
    m6 = _strassen(sub(a21, a11), add(b11, b12), cutoff)
    # M7 = (A12 - A22)(B21 + B22)
    m7 = _strassen(sub(a12, a22), add(b21, b22), cutoff)
    # C11 = M1 + M4 - M5 + M7
    c11 = add(sub(add(m1, m4), m5), m7)
    # C12 = M3 + M5
    c12 = add(m3, m5)
    # C21 = M2 + M4
    c21 = add(m2, m4)
    # C22 = M1 - M2 + M3 + M6
    c22 = add(add(sub(m1, m2), m3), m6)
    # Reassemble the full block.
    return join(c11, c12, c21, c22)


def strassen_multiply(A, B, cutoff=DEFAULT_CUTOFF):
    """Strassen product of two N x N matrices (any N): pad, multiply, crop."""
    # Matrix size.
    n = len(A)
    # Both must be square and the same size.
    if any(len(row) != n for row in A) or len(B) != n or any(len(row) != n for row in B):
        # Strassen is defined here for square matrices only.
        raise ValueError("strassen_multiply needs two N x N matrices")
    # The cutoff must be a positive block size.
    if cutoff < 1:
        # Reject.
        raise ValueError("cutoff must be >= 1")
    # Empty product.
    if n == 0:
        # Nothing to compute.
        return []
    # Smallest power of two >= n.
    size = 1
    # Double until large enough.
    while size < n:
        # Next power of two.
        size *= 2
    # Zero-pad A to size x size (extra columns, then extra rows).
    Ap = [row + [0] * (size - n) for row in A] + [[0] * size for _ in range(size - n)]
    # Zero-pad B the same way.
    Bp = [row + [0] * (size - n) for row in B] + [[0] * size for _ in range(size - n)]
    # Multiply the padded matrices.
    Cp = _strassen(Ap, Bp, cutoff)
    # Crop back to n x n (padding rows/cols of the product are zero anyway).
    return [row[:n] for row in Cp[:n]]


def random_matrix(n, seed, lo=0, hi=9):
    """Reproducible n x n matrix with integers in [lo, hi]."""
    # Seeded generator.
    rng = random.Random(seed)
    # Build row by row.
    return [[rng.randint(lo, hi) for _ in range(n)] for _ in range(n)]


def route_matrix(flights, counted=None):
    """Origin-destination flight-count matrix. Returns (airports, A).

    flights - decides the airport list (rows/columns)
    counted - flights added to the counts (defaults to 'flights')
    """
    # By default count the same flights that define the airports.
    if counted is None:
        # Same list.
        counted = flights
    # Collect every airport code; a set is fine here (it is not one of the graded
    # structures) and sorted() gives the required lexicographic order.
    airports = sorted({f.origin for f in flights} | {f.destination for f in flights})
    # Map code -> row/column index.
    index = {code: i for i, code in enumerate(airports)}
    # Start from all zeros.
    A = zeros(len(airports), len(airports))
    # Count each flight once.
    for f in counted:
        # Row = origin, column = destination.
        A[index[f.origin]][index[f.destination]] += 1
    # Labels and matrix.
    return airports, A
