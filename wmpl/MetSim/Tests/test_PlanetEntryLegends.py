""" Tests of PlanetEntry.keepLegendsOffData: no legend of the study figures covers the drawn data. """

from __future__ import print_function, division, absolute_import

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from wmpl.MetSim.PlanetEntry import keepLegendsOffData, _legendOverlap


def _overlap(fig, legend):
    fig.canvas.draw()
    return _legendOverlap(fig, legend, fig.canvas.get_renderer())


def test_a_covering_legend_is_moved_to_a_free_place():
    """ A legend put over a curve is moved inside the axes to a place where it covers nothing. """

    fig, ax = plt.subplots(figsize=(5, 4))
    x = np.linspace(0, 10, 200)
    ax.plot(x, np.full_like(x, 9.0), label='high line')
    ax.plot(x, x, label='rising line')
    ax.set_ylim(0, 10)
    legend = ax.legend(loc='upper left')
    fig.tight_layout()

    assert _overlap(fig, legend) > 0
    moved = keepLegendsOffData(fig, verbose=False)
    assert len(moved) == 1
    assert _overlap(fig, legend) == 0
    plt.close(fig)


def test_a_line_crossing_the_legend_between_its_points():
    """ A straight line of two points that crosses the legend between them covers it too. """

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 10], [5, 5], label='two-point line')
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    legend = ax.legend(loc='center left')
    fig.tight_layout()

    assert _overlap(fig, legend) > 0
    assert len(keepLegendsOffData(fig, verbose=False)) == 1
    assert _overlap(fig, legend) == 0
    plt.close(fig)


def test_a_free_legend_stays():
    """ A legend that covers nothing is left where it is. """

    fig, ax = plt.subplots(figsize=(5, 4))
    x = np.linspace(0, 10, 200)
    ax.plot(x, 0.1*x, label='low line')
    ax.set_ylim(0, 10)
    legend = ax.legend(loc='upper right')
    fig.tight_layout()
    before = legend.get_window_extent(fig.canvas.get_renderer()).bounds

    assert keepLegendsOffData(fig, verbose=False) == []
    fig.canvas.draw()
    assert np.allclose(legend.get_window_extent(fig.canvas.get_renderer()).bounds, before)
    plt.close(fig)


def test_bars_markers_and_histograms_count_and_full_axes_send_it_out():
    """ Bars, markers and step histograms count as data; when the data fill the axes, the legend goes below them. """

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    ax = axes[0]
    ax.bar(np.arange(10), np.full(10, 10.0), width=1.0, label='bars')
    ax.set_ylim(0, 10)
    ax.set_xlim(-0.5, 9.5)
    legend_bars = ax.legend(loc='center')

    ax = axes[1]
    rng = np.random.default_rng(1)
    ax.scatter(rng.uniform(0, 1, 4000), rng.uniform(0, 1, 4000), s=2, label='markers')
    ax.stairs(np.ones(5), np.linspace(0, 1, 6), label='histogram')
    ax.set_yscale('log')
    ax.set_ylim(1e-3, 1)
    legend_pts = ax.legend(loc='center')
    fig.tight_layout()

    assert _overlap(fig, legend_bars) > 0 and _overlap(fig, legend_pts) > 0
    moved = keepLegendsOffData(fig, verbose=False)
    assert len(moved) == 2
    assert _overlap(fig, legend_bars) == 0 and _overlap(fig, legend_pts) == 0
    plt.close(fig)


def test_texts_band_edges_and_a_margin_count():
    """ A legend may not cover a text inside the axes, nor the edge of a shaded area between curves, nor come closer
    than a few pixels to a line. """

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    x = np.linspace(0, 10, 50)

    ax = axes[0]
    ax.plot(x, 0.2*x, label='low line')
    ax.text(9.5, 9.5, 'a note\nin the corner', ha='right', va='top')
    ax.set_ylim(0, 10)
    legend_text = ax.legend(loc='upper right')

    ax = axes[1]
    ax.fill_between(x, 7.0, 9.0, alpha=0.3, label='band')
    ax.set_ylim(0, 10)
    legend_band = ax.legend(loc='upper center')

    ax = axes[2]
    ax.plot(x, 0.2*x, label='low line')
    ax.set_ylim(0, 10)
    legend_free = ax.legend(loc='upper right')
    fig.tight_layout()

    assert _overlap(fig, legend_text) > 0 and _overlap(fig, legend_band) > 0 and _overlap(fig, legend_free) == 0
    moved = keepLegendsOffData(fig, verbose=False)
    assert [k for k, _ in moved] == [0, 1]
    assert _overlap(fig, legend_text) == 0 and _overlap(fig, legend_band) == 0

    # A line passing just outside the legend box is too close
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = legend_free.get_window_extent(renderer)
    x_data, y_data = axes[2].transData.inverted().transform([[box.x0 - 1.5, box.y0], [box.x0 - 1.5, box.y1]]).T
    axes[2].plot(x_data, y_data, color='k')
    assert _legendOverlap(fig, legend_free, renderer) > 0
    assert _legendOverlap(fig, legend_free, renderer, clearance=0.0) == 0
    plt.close(fig)


def test_shaded_bands_do_not_count():
    """ A span across the axes (a shaded band) is background: a legend over it is not moved. """

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.axhspan(0, 10, color='grey', alpha=0.2, label='band')
    ax.plot([0, 1], [0.5, 0.5], label='line')
    ax.set_ylim(0, 10)
    legend = ax.legend(loc='upper right')
    fig.tight_layout()

    assert keepLegendsOffData(fig, verbose=False) == []
    plt.close(fig)



if __name__ == "__main__":

    test_a_covering_legend_is_moved_to_a_free_place()
    test_a_line_crossing_the_legend_between_its_points()
    test_a_free_legend_stays()
    test_bars_markers_and_histograms_count_and_full_axes_send_it_out()
    test_texts_band_edges_and_a_margin_count()
    test_shaded_bands_do_not_count()
