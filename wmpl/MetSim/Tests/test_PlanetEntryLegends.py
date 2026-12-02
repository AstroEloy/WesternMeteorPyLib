""" Tests of PlanetEntry.keepLegendsOffData and keepTextsOffData: no legend or movable text of the study figures covers
the drawn data; and of the limits of the figures of the begin and end heights. """

from __future__ import print_function, division, absolute_import

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from wmpl.MetSim.PlanetEntry import keepLegendsOffData, keepTextsOffData, movableText, limitingMagnitudes, \
    _legendOverlap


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



PLACES = [(0.02, 0.95, 'left', 'top'), (0.02, 0.05, 'left', 'bottom'), (0.98, 0.05, 'right', 'bottom')]


def test_a_covering_text_goes_to_its_first_free_place():
    """ A movable text over a curve goes to the first of its places which covers neither a curve nor another text; one
    that covers nothing stays in its first place. """

    fig, ax = plt.subplots(figsize=(5, 4))
    x = np.linspace(0, 10, 200)
    ax.plot(x, 10 - x, label='falling line')
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    text = movableText(ax, PLACES, 'a list', transform=ax.transAxes)
    fig.tight_layout()

    assert _overlap(fig, text) > 0
    assert keepTextsOffData(fig) == [(0, 'a list')]
    assert text.get_position() == (0.02, 0.05) and text.get_ha() == 'left' and text.get_va() == 'bottom'
    assert _overlap(fig, text) == 0

    # Another text in that place too: the next place is under the end of the line, so the list stays where it covers
    #   the least
    ax.text(0.02, 0.05, 'fixed text', transform=ax.transAxes, ha='left', va='bottom')
    free = movableText(ax, [(0.6, 0.8, 'left', 'top'), (0.02, 0.95, 'left', 'top')], 'free', transform=ax.transAxes)
    assert (0, 'free') not in keepTextsOffData(fig)
    assert free.get_position() == (0.6, 0.8)
    assert text.get_position() == (0.02, 0.05) and _overlap(fig, text) == 1
    plt.close(fig)


def test_the_label_of_a_bar_leaves_a_line_not_its_bar():
    """ A label in a bar (bars=False) moves off a reference line inside the bar, and not off the bar; with bars=True it
    leaves the bar. """

    for bars in (False, True):
        fig, ax = plt.subplots(figsize=(5, 2))
        ax.barh(0, 60, left=0)
        ax.axvline(30, color='k')
        ax.set_xlim(0, 100)
        ax.set_ylim(-1, 1)
        label = movableText(ax, [(30, 0, 'center', 'center'), (24, 0, 'center', 'center'), (80, 0, 'center', 'center')],
            '60', bars=bars)
        fig.tight_layout()
        assert keepTextsOffData(fig) == [(0, '60')]
        assert label.get_position() == ((80, 0) if bars else (24, 0))
        plt.close(fig)


def test_texts_keep_a_clearance():
    """ A text beside a line, not over it, stays, or moves away if it has to keep a clearance. """

    for clearance in (0.0, 20.0):
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.axvline(5, color='k')
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        text = movableText(ax, [(5.1, 5, 'left', 'center'), (8, 5, 'left', 'center')], 'a', clearance=clearance)
        fig.tight_layout()
        assert len(keepTextsOffData(fig)) == (0 if clearance == 0 else 1)
        assert text.get_position() == ((5.1, 5) if clearance == 0 else (8, 5))
        plt.close(fig)


def test_legends_keep_off_the_moved_texts():
    """ A legend in the place where a text went is moved away from it. """

    fig, ax = plt.subplots(figsize=(5, 4))
    x = np.linspace(0, 10, 200)
    ax.plot(x, 10 - x, label='falling line')
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    text = movableText(ax, PLACES, 'a list', transform=ax.transAxes)
    legend = ax.legend(loc='lower left')
    fig.tight_layout()

    keepTextsOffData(fig)
    assert len(keepLegendsOffData(fig, verbose=False)) == 1
    assert _overlap(fig, legend) == 0 and _overlap(fig, text) == 0
    assert text.get_position() == (0.02, 0.05)
    plt.close(fig)


def test_limiting_magnitudes_cover_the_thresholds():
    """ The limiting magnitudes go from -9 to 4 every 0.25, farther only if a threshold is beyond them. """

    assert np.array_equal(limitingMagnitudes(0.1, -8.0), np.arange(-9, 4.01, 0.25))

    mags = limitingMagnitudes(-5.2, -12.3)
    assert mags[0] == -13.0 and mags[-1] == 4.0 and np.allclose(np.diff(mags), 0.25)
    mags = limitingMagnitudes(5.1, 1.0)
    assert mags[0] == -9.0 and mags[-1] == 5.75


if __name__ == "__main__":

    test_a_covering_legend_is_moved_to_a_free_place()
    test_a_line_crossing_the_legend_between_its_points()
    test_a_free_legend_stays()
    test_bars_markers_and_histograms_count_and_full_axes_send_it_out()
    test_texts_band_edges_and_a_margin_count()
    test_shaded_bands_do_not_count()
    test_a_covering_text_goes_to_its_first_free_place()
    test_the_label_of_a_bar_leaves_a_line_not_its_bar()
    test_texts_keep_a_clearance()
    test_legends_keep_off_the_moved_texts()
    test_limiting_magnitudes_cover_the_thresholds()
