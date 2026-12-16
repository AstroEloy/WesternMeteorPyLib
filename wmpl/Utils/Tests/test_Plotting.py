""" Tests of the functions in wmpl.Utils.Plotting.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_Plotting.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np

from wmpl.Utils.Plotting import histogramEdges



def testHistogramEdges():
    """ Check that the bins cover all the values, at round numbers, on linear and log scales. """

    rng = np.random.RandomState(1)

    # Values over very different ranges: every value falls in a bin, and there are at most one bin more than asked
    for scale in (0.01, 1.0, 13.0, 2e4):
        values = scale*rng.lognormal(0.0, 1.0, 500)
        for log in (False, True):
            edges = histogramEdges(values, n_bins=30, log=log)
            hist, _ = np.histogram(values, bins=edges)
            assert hist.sum() == len(values)
            assert 2 <= len(edges) <= 32
            assert np.all(np.diff(edges) > 0)

    # Linear edges are whole multiples of a round width
    edges = histogramEdges([2.5, 18.3, 9.0], n_bins=30)
    assert np.allclose(np.diff(edges), 1.0)
    assert np.isclose(edges[0], 2.0) and np.isclose(edges[-1], 19.0)

    # Log edges are equal in log10, starting at a round power
    edges = histogramEdges([138.0, 3.4e5], n_bins=20, log=True)
    assert np.allclose(np.diff(np.log10(edges)), 0.2)
    assert np.isclose(edges[0], 10**2.0)

    # Non-finite values are left out, and so are the non-positive ones on a log scale
    edges = histogramEdges([np.nan, -1.0, 0.0, 5.0, 50.0], log=True)
    assert edges[0] <= 5.0 <= 50.0 <= edges[-1]
    assert edges[0] > 0

    # Equal values get one bin around them, and no values the default range
    edges = histogramEdges([5.0, 5.0])
    assert (len(edges) == 2) and (edges[0] <= 5.0 <= edges[1])
    assert np.allclose(histogramEdges([], default=(0.0, 3.0)), np.arange(0.0, 3.01, 0.1))
    assert np.allclose(histogramEdges([], log=True, n_bins=10), 10**np.arange(0.0, 1.01, 0.1))
