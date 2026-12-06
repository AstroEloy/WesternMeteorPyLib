""" Tests of the crater merging, the median of the distances between craters and the impact sites for fields of 10^5
craters (fits with grains of grams): the merging in grids against comparing every pair after each merge, the median
without keeping the distances against numpy, and the impact sites without a list of the pairs against such a list.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_PlanetEntryCratersFast.py -v
"""

from __future__ import print_function, division, absolute_import

import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from wmpl.Utils.CythonBuild import installPyximport
installPyximport()
from wmpl.MetSim.PlanetEntryCratersCy import mergeOverlapping, medianPairDistance
from wmpl.MetSim.PlanetEntryClusters import impactSites


def _mergeEveryPair(x, y, diam):
    """ The merging by comparing every pair after each merge (with numpy), once the craters at exactly the same place
    are one crater of their summed volume there (summed in the order of the craters). """

    x, y, diam = [np.array(v, dtype=np.float64) for v in (x, y, diam)]
    index = np.arange(len(diam))

    keep = np.ones(len(diam), dtype=bool)
    for k in range(len(diam)):
        if not keep[k]:
            continue
        same = np.nonzero(keep & (x == x[k]) & (y == y[k]) & (index > k))[0]
        if len(same):
            total = diam[k]**3
            for m in same:
                total = total + diam[m]**3
            diam[k] = total**(1.0/3)
            keep[same] = False
    x, y, diam, index = x[keep], y[keep], diam[keep], index[keep]

    while len(diam) > 1:
        r = diam/2
        large = np.maximum(r[:, None], r[None, :])
        limit = 0.75*large + 0.25*(r[:, None] + r[None, :])
        ratio = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])/limit
        ratio[np.tril_indices(len(diam))] = np.inf
        ratio[ratio >= 1] = np.inf
        best = int(np.argmin(ratio))
        if not np.isfinite(ratio.flat[best]):
            break
        i, j = divmod(best, len(diam))
        vi, vj = diam[i]**3, diam[j]**3
        x[i] = (x[i]*vi + x[j]*vj)/(vi + vj)
        y[i] = (y[i]*vi + y[j]*vj)/(vi + vj)
        diam[i] = (vi + vj)**(1.0/3)
        x, y, diam, index = [np.delete(v, j) for v in (x, y, diam, index)]

    return x, y, diam, index


def testCoincidentCratersAreOne():
    """ Craters at exactly one place are one crater of their summed volume there, in the place of the first of them;
    then it merges with the others. """

    x = [4.0, 3.3, 9.0, 3.3, 3.3, 9.0]
    y = [0.0, -1.1, 0.0, -1.1, -1.1, 0.0]
    d = [0.1, 0.3, 0.2, 0.3, 0.3, 0.2]
    mx, my, md, index = mergeOverlapping(x, y, d)

    assert index.tolist() == [0, 1, 2]
    assert (mx[1], my[1]) == (3.3, -1.1) and (mx[2], my[2]) == (9.0, 0.0)
    assert md[1] == ((0.3**3 + 0.3**3) + 0.3**3)**(1.0/3)
    assert md[2] == (0.2**3 + 0.2**3)**(1.0/3)

    # A crater on top of the joined one merges with it, one at the same x but elsewhere does not
    mx, my, md, index = mergeOverlapping(x + [3.4, 3.3], y + [-1.1, 5.0], d + [0.05, 0.3])
    assert index.tolist() == [0, 1, 2, 7] and md[1] > ((0.3**3 + 0.3**3) + 0.3**3)**(1.0/3)

    # The volumes are summed in the order of the craters: 1 and then twelve times 2^-54 is 1, the other way round it is
    #   1 + 3 2^-52
    small = 2.0**-18
    mx, my, md, index = mergeOverlapping([0.0]*13, [0.0]*13, [1.0] + [small]*12)
    assert index.tolist() == [0] and md[0] == 1.0


def testMergedCraterTiesWithAPartner():
    """ A merged crater exactly as close to a crater before it as that crater's closest one, which comes after it, is
    the closest (the first of the two in the order): craters 1 and 2 merge into one as large as crater 3, as far from
    crater 0 on the other side; crater 0 then merges with it, and the merged crater is too far from crater 3. """

    x, y = [0.0, -0.125, 0.125, 0.0], [0.0, -0.3125, -0.3125, 0.3125]
    d = [0.5, 0.5, 0.5, (0.5**3 + 0.5**3)**(1.0/3)]
    ref, new = _mergeEveryPair(x, y, d), mergeOverlapping(x, y, d)

    assert new[3].tolist() == [0, 3] and new[1][0] < 0
    assert all(np.array_equal(a, b) for a, b in zip(ref, new))


def testMergingOverManySizes():
    """ Craters from millimetres to tens of metres (in many grids, growing from one into the next, a large one taking
    in many small ones), groups at one place and lattices of exact ties: those of comparing every pair, bit for bit. """

    rng = np.random.default_rng(23)
    n_merges = 0
    for case in range(24):
        n = int(rng.integers(40, 220))
        kind = case%4
        if kind == 0:
            x, y = rng.normal(0, 3, n), rng.normal(0, 2, n)
            d = np.exp(rng.uniform(np.log(0.002), np.log(2.0), n))
        elif kind == 1:
            x, y = rng.normal(0, 8, n), rng.normal(0, 8, n)
            d = np.exp(rng.normal(np.log(0.3), 0.5, n))
            d[rng.integers(0, n, 3)] = rng.uniform(5, 30, 3)
        elif kind == 2:
            centres = rng.uniform(-3, 3, (6, 2))
            which = rng.integers(0, 6, n)
            x, y = centres[which, 0].copy(), centres[which, 1].copy()
            spread = rng.random(n) < 0.4
            x[spread] += rng.normal(0, 0.3, int(np.sum(spread)))
            d = rng.choice([0.05, 0.1, 0.4], 6)[which]
        else:
            side = int(np.sqrt(n)) + 1
            gx, gy = np.meshgrid(np.arange(side)*0.3, np.arange(side)*0.3)
            x, y = gx.ravel()[:n], gy.ravel()[:n]
            d = np.full(n, rng.choice([0.3, 0.4, 0.5]))
            d[rng.integers(n)] = 2.0
        order = rng.permutation(n)
        x, y, d = np.asarray(x)[order], np.asarray(y)[order], np.asarray(d)[order]

        ref, new = _mergeEveryPair(x, y, d), mergeOverlapping(x, y, d)
        n_merges += n - len(ref[2])
        for a, b in zip(ref, new):
            assert a.shape == b.shape and np.array_equal(a, b), case

    assert n_merges > 1500


def testSizesSpanningTooManyOrders():
    """ Craters whose merging could outgrow the largest grid (2^63 times the cells of the first one, as large as the
    smallest crater) stop the merging. """

    mergeOverlapping([0.0, 1e-9], [0.0, 0.0], [1e-9, 1e9])
    try:
        mergeOverlapping([0.0, 1e-9], [0.0, 0.0], [1e-9, 1e11])
        assert False
    except ValueError:
        pass


def testMedianPairDistance():
    """ The median of the distances between every two craters is that of numpy over all the pairs, also without keeping
    the distances (in passes over the bits of the distances, down to a few or a single one left in a bin): scattered
    craters, ties on a lattice, craters at one place, an odd and an even number of pairs. """

    rng = np.random.default_rng(4)
    for case in range(120):
        n = int(rng.integers(2, 160))
        kind = case%4
        if kind == 0:
            x, y = rng.uniform(0, 100, n), rng.uniform(0, 50, n)
        elif kind == 1:
            x, y = np.round(rng.uniform(0, 4, n)), np.round(rng.uniform(0, 4, n))
        elif kind == 2:
            x, y = np.full(n, 3.3), np.full(n, -7.1)
        else:
            x, y = rng.normal(5000, 300, n), rng.normal(-200, 20, n)
        i, j = np.triu_indices(n, 1)
        ref = float(np.median(np.hypot(x[i] - x[j], y[i] - y[j])))
        for max_pairs, max_collect in ((10**9, 10**9), (0, 10**9), (0, 1), (0, 5)):
            assert medianPairDistance(x, y, max_pairs=max_pairs, max_collect=max_collect) == ref, (case, max_pairs,
                max_collect)

    # Distances 1, 2, 3, 4, 6 and 7 (an even number of pairs: the mean of the two middle ones), and 1, 2 and 3 (odd)
    assert medianPairDistance([0.0, 1.0, 3.0, 7.0], [0.0]*4, max_pairs=0, max_collect=1) == 3.5
    assert medianPairDistance([0.0, 1.0, 3.0], [0.0]*3, max_pairs=0, max_collect=1) == 2.0
    assert np.isnan(medianPairDistance([1.0], [2.0])) and np.isnan(medianPairDistance([], []))


def _sitesFromPairs(x, y, link):
    """ The impact sites from the list of all the pairs of craters within link. """

    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    n = len(x)
    if (n < 2) or (math.hypot(np.ptp(x), np.ptp(y)) <= link):
        return np.zeros(n, dtype=np.int64)

    pairs = cKDTree(np.column_stack([x, y])).query_pairs(link, output_type='ndarray')
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    n_sites, label = connected_components(graph, directed=False)
    first = np.full(n_sites, n)
    np.minimum.at(first, label, np.arange(n))

    return first[label]


def testImpactSitesWithoutPairList():
    """ The impact sites from cells are those from the list of the pairs within the link: scattered craters over many
    cells, lattices at exactly the link and a rounding off it, groups at one place, and chains. """

    rng = np.random.default_rng(8)
    for case in range(160):
        kind = case%4
        n = int(rng.integers(2, 300))
        link = float(rng.choice([0.5, 1.0, 3.0]))
        if kind == 0:
            x, y = rng.uniform(0, 40, n), rng.uniform(0, 20, n)
        elif kind == 1:
            side = int(np.sqrt(n)) + 1
            step = link*rng.choice([1.0, 1.0 + 1e-12, 1.0 - 1e-12])
            gx, gy = np.meshgrid(np.arange(side)*step, np.arange(side)*link)
            x, y = gx.ravel()[:n] + 1234.5, gy.ravel()[:n] - 77.25
        elif kind == 2:
            centres = rng.uniform(0, 30, (8, 2))
            which = rng.integers(0, 8, n)
            x, y = centres[which, 0], centres[which, 1]
        else:
            x = np.cumsum(rng.exponential(link*0.8, n)) + 5e4
            y = rng.normal(0, link*0.3, n)
        assert np.array_equal(_sitesFromPairs(x, y, link), impactSites(x, y, link=link)), case


if __name__ == "__main__":

    testCoincidentCratersAreOne()
    testMergedCraterTiesWithAPartner()
    testMergingOverManySizes()
    testSizesSpanningTooManyOrders()
    testMedianPairDistance()
    testImpactSitesWithoutPairList()

    print("All tests passed")
