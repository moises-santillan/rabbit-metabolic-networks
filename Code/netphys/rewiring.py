"""Degree-preserving rewiring null model.

Within each layer, links are randomly rewired by double-edge swaps:
two links (a, b) and (c, d) are replaced by (a, d) and (c, b), provided that
the four nodes are distinct and the new links do not already exist. Every swap
preserves the degree of every node (hence the number of links of the layer and
its degree sequence) but destroys the specific pairs of individuals that are
linked. Because each layer is rewired independently, the alignment of links
across layers is destroyed too.

Comparing the observed Jaccard index with that of rewired layers tells how much
of the overlap between layers is more than expected from the layers' density
and degree sequences alone.
"""
import numpy as np


def rewire_layer(A, n_swaps_per_edge, rng, fixed=None):
    """Return a rewired copy of the boolean adjacency matrix A and the acceptance rate.

    fixed: optional boolean matrix of node pairs that are left untouched (links in
    those pairs are kept, and no new link is created there). Used to keep the
    links between replicates of the same animal out of the rewiring.
    """
    A = A.copy()
    movable = A if fixed is None else (A & ~fixed)
    iu = np.nonzero(np.triu(movable, 1))
    edges = np.column_stack(iu)
    m = len(edges)
    if m < 2:
        return A, 0.0
    attempts = int(n_swaps_per_edge * m)
    accepted = 0
    picks = rng.integers(0, m, size=(attempts, 2))
    flips = rng.random(attempts) < 0.5
    for k in range(attempts):
        i, j = picks[k]
        if i == j:
            continue
        a, b = edges[i]
        c, d = edges[j]
        if flips[k]:
            c, d = d, c
        if a == c or a == d or b == c or b == d:
            continue
        if A[a, d] or A[c, b]:
            continue
        if fixed is not None and (fixed[a, d] or fixed[c, b]):
            continue
        A[a, b] = A[b, a] = False
        A[c, d] = A[d, c] = False
        A[a, d] = A[d, a] = True
        A[c, b] = A[b, c] = True
        edges[i] = (a, d)
        edges[j] = (c, b)
        accepted += 1
    return A, accepted / attempts


def rewire_multilayer(A, n_swaps_per_edge, rng, fixed=None):
    """Rewire every layer of an (M, N, N) multilayer independently."""
    out = np.empty_like(A)
    rates = []
    for k in range(A.shape[0]):
        out[k], r = rewire_layer(A[k], n_swaps_per_edge, rng, fixed)
        rates.append(r)
    return out, float(np.mean(rates))


def expected_jaccard_independent(p1, p2):
    """Expected Jaccard index of two independent random layers of densities p1, p2."""
    inter = p1 * p2
    union = p1 + p2 - inter
    return inter / union if union > 0 else 0.0
