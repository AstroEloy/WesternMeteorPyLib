""" Tests of the smallest crater of the crater clusters (--min-crater): the craters smaller than it are neither
merged nor counted, their number and mass are given apart, and a limit below every crater changes nothing.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_PlanetEntryClusterMinCrater.py -v
"""

from __future__ import print_function, division, absolute_import

import ast
import inspect
import math
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

from wmpl.MetSim.PlanetEntryClusters import runCraters, assembleClusters, summarizeClusters
from wmpl.MetSim.Tests.test_PlanetEntryClusters import _everyKindOfPiece
from wmpl.MetSim.PlanetEntryCraters import craterDiameter
from wmpl.MetSim.PlanetEntryStudy import marsInputs, stepCommands

# Root of the checkout (the directory that holds the wmpl package)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

SOIL = 'collins2022'
COMBOS = [(0.0, SOIL), (1.5, SOIL)]

# Main fragment, three pieces of 30 g of an F entry and five of 1 g of another, all arriving at 5 km/s
MASSES = (0.33, 0.03, 0.03, 0.03, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3)
SPEED, ZENITH = 5000.0, math.radians(47.0)


def _event(eid, number, length, mass):
    return {'id': eid, 'type': 'F', 'number': number, 'time': length/1.5e4, 'length': length, 'height': 0.0,
        'height_track': 0.0, 'velocity': 15000.0, 'air_density': 3e-3, 'parent_mass': 0.42, 'mass': mass}


def _run():
    """ The pieces of one run at one ground elevation, and the empty results of its dark flights. """

    n = len(MASSES)
    a = {'level': np.zeros(n, dtype=np.int16), 'cid': np.array([-1, 12, 12, 12, 13, 13, 13, 13, 13], dtype=np.int16),
        'main': np.arange(n) == 0, 'grain': np.zeros(n, dtype=bool), 'n_grains': np.ones(n, dtype=np.int32),
        'mass': np.array(MASSES), 'velocity': np.full(n, SPEED), 'zenith': np.full(n, ZENITH),
        'length': np.full(n, 1.75e5)}
    d = {key: np.array([]) for key in ('cid', 'main', 'grain', 'n_grains', 'mass', 'velocity', 'zenith', 'height',
        'length', 'lowest', 'gamma')}
    p = {'index': 0, 'events': [_event(12, 3, 1.5e5, 0.09), _event(13, 5, 1.6e5, 5e-3)],
        'line': (140e3, math.radians(45.0), 3389500.0), 'rho': 2100.0, 'shape_factor': 1.21, 'arrive': a, 'dark': d}
    dark_res = {key: np.zeros((0, 1)) for key in ('vel_ms', 'angle_deg', 'along_m', 'cross_m', 'response_along_m',
        'response_right_m')}

    return p, dark_res


def _diam(mass):
    return craterDiameter(mass, SPEED, 90 - math.degrees(ZENITH), 2100.0, params=SOIL)


# Between the craters of 1 g and those of 30 g
MIN_CRATER = 0.5*(_diam(1e-3) + _diam(0.03))


def testSmallCratersAreLeftOut():
    """ Without separation all craters merge into one; with the limit, the five craters of 1 g are left out of it,
    and counted apart with their mass. """

    assert _diam(1e-3) < MIN_CRATER < _diam(0.03)

    p, dark_res = _run()
    levels = np.array([0.0])
    all_craters = runCraters(p, dark_res, levels, COMBOS, [1, 2, 3])[(0.0, SOIL, 0.5)]
    cut = runCraters(p, dark_res, levels, COMBOS, [1, 2, 3], min_crater=MIN_CRATER)[(0.0, SOIL, 0.5)]

    assert all_craters['n'][0] == cut['n'][0] == 1
    assert np.isclose(all_craters['d_eff'][0], (_diam(0.33)**3 + 3*_diam(0.03)**3 + 5*_diam(1e-3)**3)**(1/3),
        rtol=1e-12)
    assert np.isclose(cut['d_eff'][0], (_diam(0.33)**3 + 3*_diam(0.03)**3)**(1/3), rtol=1e-12)
    assert cut['n_small'][0] == 5
    assert np.isclose(cut['mass_small_kg'][0], 5e-3, rtol=1e-12)
    assert 'n_small' not in all_craters


def testLimitBelowEveryCraterChangesNothing():
    """ A limit below every crater gives the properties without it, and nothing left out. """

    p, dark_res = _run()
    levels = np.array([0.0])
    ref = runCraters(p, dark_res, levels, COMBOS, [1, 2, 3])
    low = runCraters(p, dark_res, levels, COMBOS, [1, 2, 3], min_crater=1e-3)

    for key in [key for key in ref if isinstance(key, tuple)]:
        for q, arr in ref[key].items():
            assert np.array_equal(arr, low[key][q], equal_nan=True), (key, q)
        assert low[key]['n_small'][0] == 0


def _craterMasses(p, dark_res, levels, k, soil):
    """ Diameters and masses of the craters of a ground elevation, piece by piece (as runCraters counts them: every
    grain of a group, the dark pieces flying at that elevation, none of those climbing or slower than 0.5 km/s). """

    a, d, level = p['arrive'], p['dark'], levels[k]
    out = []
    dia_a = craterDiameter(a['mass'], a['velocity'], 90 - np.degrees(a['zenith']), p['rho'], params=soil)
    for r in np.nonzero(a['level'] == k)[0]:
        if np.isfinite(dia_a[r]):
            out += [(dia_a[r], a['mass'][r])]*int(a['n_grains'][r])
    for r in range(len(d['mass'])):
        if (d['height'][r] <= level) or (np.isfinite(d['lowest'][r]) and (d['lowest'][r] <= level)) \
                or dark_res['climbing'][r]:
            continue
        dia = craterDiameter(np.full(len(levels), d['mass'][r]), dark_res['vel_ms'][r], dark_res['angle_deg'][r],
            p['rho'], params=soil)[k]
        if np.isfinite(dia):
            out += [(dia, d['mass'][r])]*int(d['n_grains'][r])

    return np.array([dia for dia, _ in out]), np.array([m for _, m in out])


def testEveryKindOfPieceBelowTheLimitIsLeftOut():
    """ In a run with fragments, grains, arrivals and dark flights at several ground elevations, the craters merged
    with the limit are those without it that reach it, at the same places, and the craters left out are counted with
    the mass of their pieces, arrivals and dark pieces alike. """

    module = sys.modules['wmpl.MetSim.PlanetEntryClusters']
    p, dark_res, levels = _everyKindOfPiece()
    combos = [(0.0, SOIL), (1.5, SOIL), (1.5, 'williams2014')]

    # The median of the craters, so that arrivals and dark pieces fall on both sides
    dia_all = np.concatenate([_craterMasses(p, dark_res, levels, k, SOIL)[0] for k in range(len(levels))])
    limit = float(np.median(dia_all))
    dia_a = craterDiameter(p['arrive']['mass'], p['arrive']['velocity'], 90 - np.degrees(p['arrive']['zenith']),
        p['rho'], params=SOIL)
    assert np.any(dia_a < limit) and np.any(dia_a >= limit)

    merge = module.mergeCraters
    captured = {}

    def _capture(x, y, diam):
        captured.setdefault(name, []).append((np.array(x), np.array(y), np.array(diam)))
        return merge(x, y, diam)

    module.mergeCraters = _capture
    try:
        name = 'all'
        ref = runCraters(p, dark_res, levels, combos, [9, 4, 2026])
        name = 'cut'
        cut = runCraters(p, dark_res, levels, combos, [9, 4, 2026], min_crater=limit)
    finally:
        module.mergeCraters = merge

    n_dark_left_out = 0
    for k in range(len(levels)):
        for j, (c_s, soil) in enumerate(combos):
            x, y, dia = captured['all'][len(combos)*k + j]
            keep = dia >= limit
            got = captured['cut'][len(combos)*k + j]
            assert all(np.array_equal(u, v) for u, v in zip(got, (x[keep], y[keep], dia[keep]))), (k, c_s, soil)

            dia_k, mass_k = _craterMasses(p, dark_res, levels, k, soil)
            small = dia_k < limit
            for md in (1.0, 0.5):
                assert cut[(c_s, soil, md)]['n_small'][k] == np.sum(small) == np.sum(~keep)
                assert np.isclose(cut[(c_s, soil, md)]['mass_small_kg'][k], np.sum(mass_k[small]), rtol=1e-12,
                    atol=0)
        at_k = p['arrive']['level'] == k
        n_dark_left_out += np.sum(small) - np.sum((dia_a[at_k] < limit)*p['arrive']['n_grains'][at_k])

    assert n_dark_left_out > 0
    assert np.array_equal(cut['n_meteorites'], ref['n_meteorites'])


def testRunsAndSummaryGiveTheSmallCraters():
    """ The runs of a Monte Carlo pass the limit to every run, and the summary gives the craters left out (averaged
    over the surface) only with it. """

    p, dark_res = _run()
    levels, weights = np.array([0.0]), np.array([1.0])
    dark = {key: np.zeros((0, 1)) for key in dark_res}

    props, n_met, _ = assembleClusters([p], dark, levels, 9, COMBOS, n_workers=1, min_crater=MIN_CRATER)
    assert props[(1.5, SOIL, 0.5)]['n_small'][0, 0] == 5

    summary = summarizeClusters(props, n_met, weights)['combos']['1.5|{:s}|0.5'.format(SOIL)]
    assert summary['small_craters_left_out'] == 5.0
    assert np.isclose(summary['small_craters_mass_kg'], 5e-3, rtol=1e-12)

    props_all, n_met_all, _ = assembleClusters([p], dark, levels, 9, COMBOS, n_workers=1)
    assert 'small_craters_left_out' not in summarizeClusters(props_all, n_met_all, weights)['combos'][
        '1.5|{:s}|0.5'.format(SOIL)]


def testDriverPassesTheLimitToTheClusters():
    """ The driver passes the limit to the clusters only, whose command line takes it. """

    out = tempfile.mkdtemp()
    commands = stepCommands('fit.json', 'traj.pickle', out, marsInputs(), odf_python='python', odf_path=out,
        min_crater=0.25)
    assert [step for step, cmd in commands.items() if '--min-crater' in cmd] == ['clusters']
    assert commands['clusters'][commands['clusters'].index('--min-crater') + 1] == '0.25'
    assert not any('--min-crater' in cmd for cmd in stepCommands('fit.json', 'traj.pickle', out, marsInputs(),
        odf_python='python', odf_path=out).values())

    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get('PYTHONPATH', ''), MPLBACKEND='Agg')
    out_help = subprocess.run([sys.executable, '-m', 'wmpl.MetSim.PlanetEntryClusters', '--help'], cwd=out, env=env,
        capture_output=True, text=True)
    assert out_help.returncode == 0
    assert re.search(r'--min-crater\b(?!-)', out_help.stdout.replace('--min-crater MIN_CRATER', '--min-crater '))

    # The command line passes it to the clusters of every Monte Carlo
    module = sys.modules['wmpl.MetSim.PlanetEntryClusters']
    calls = [node for node in ast.walk(ast.parse(inspect.getsource(module))) if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name) and (node.func.id == 'clusterStudy')]
    assert len(calls) == 1
    passed = [kw.value for kw in calls[0].keywords if kw.arg == 'min_crater']
    assert passed and (ast.dump(passed[0]) == ast.dump(ast.parse('args.min_crater', mode='eval').body))


if __name__ == "__main__":

    testSmallCratersAreLeftOut()
    testLimitBelowEveryCraterChangesNothing()
    testEveryKindOfPieceBelowTheLimitIsLeftOut()
    testRunsAndSummaryGiveTheSmallCraters()
    testDriverPassesTheLimitToTheClusters()

    print("All tests passed")
