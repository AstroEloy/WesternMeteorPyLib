""" Tests of the PlanetEntryMonteCarlo sampling, geometry and outcome bookkeeping. """

from __future__ import print_function, division, absolute_import

import math
from types import SimpleNamespace

import numpy as np

from wmpl.MetSim.PlanetEntry import PLANETS, encounterSpeedOpik, AU
from wmpl.MetSim.PlanetEntryMonteCarlo import encounterStates, sampleEncounters, impactPoint, periodicInterp, \
    terrainLevels, levelOutcomes, weightedQuantiles, OUTCOMES, depositionProfile, fateBudget, FATES


def test_subradiant_local_time_cardinal_directions():
    """ A meteoroid falling straight towards the Sun comes from midnight, one overtaken by the planet from the apex
    (6 h), one overtaking the planet from the antapex (18 h), whatever the season. """

    for ls in (0.0, 75.0, 251.0):
        for u_rtn, lt_expected in (([-1.0, 0.0, 0.0], 0.0), ([0.0, -1.0, 0.0], 6.0), ([0.0, 1.0, 0.0], 18.0),
            ([1.0, 0.0, 0.0], 12.0)):

            lt, lat, lt_sub, lat_sub = impactPoint(ls, np.array(u_rtn), 0.0, 0.0, 0.0)
            assert abs((lt_sub - lt_expected + 12)%24 - 12) < 1e-9
            assert abs(lt - lt_sub) < 1e-9 and abs(lat - lat_sub) < 1e-9
            assert abs(lat_sub) < 1e-9


def test_subsolar_latitude_follows_the_season():
    """ With the obliquity, a radiant at the Sun has the sub-solar latitude: +obliquity at Ls 90, -obliquity at
    Ls 270, 0 at the equinoxes. """

    eps = 25.19
    for ls, lat_expected in ((0.0, 0.0), (90.0, eps), (180.0, 0.0), (270.0, -eps)):
        _, _, lt_sub, lat_sub = impactPoint(ls, np.array([1.0, 0.0, 0.0]), eps, 0.0, 0.0)
        assert abs(lat_sub - lat_expected) < 1e-9
        assert abs(lt_sub - 12.0) < 1e-9


def test_impact_point_at_the_zenith_distance():
    """ The impact point is at the zenith angle from the sub-radiant point. """

    eps = math.radians(25.19)
    for az in np.linspace(0, 2*np.pi, 7):
        lt, lat, lt_sub, lat_sub = impactPoint(40.0, np.array([0.0, -1.0, 0.0]), 25.19, math.radians(30), az)

        def _vec(lt_h, lat_deg):
            lon = math.radians(15*lt_h)
            return np.array([math.cos(math.radians(lat_deg))*math.cos(lon),
                math.cos(math.radians(lat_deg))*math.sin(lon), math.sin(math.radians(lat_deg))])

        sep = math.degrees(math.acos(np.clip(np.dot(_vec(lt, lat), _vec(lt_sub, lat_sub)), -1, 1)))
        assert abs(sep - 30) < 1e-6


def test_encounters_with_a_circular_planet_have_the_opik_speed():
    """ For a planet on a circular orbit every encounter has the Opik speed. """

    planet = dict(PLANETS['Mars'], e=0.0)
    rng = np.random.default_rng(1)
    n = 1000
    states = encounterStates(2.649, 0.627, math.radians(5.0), planet, rng.uniform(0, 2*np.pi, n),
        rng.choice([-1.0, 1.0], n), rng.choice([-1.0, 1.0], n))

    v_opik = encounterSpeedOpik(2.649, 0.627, math.radians(5.0), planet['a'])
    assert np.all(np.abs(states['v_inf']/v_opik - 1) < 1e-10)
    assert np.all(np.abs(states['r_au'] - planet['a']) < 1e-12)


def test_encounter_sampling_respects_season_range_and_reach():
    """ Only the requested seasons are drawn; an orbit that never reaches the planet raises. """

    planet = PLANETS['Mars']
    rng = np.random.default_rng(2)
    enc = sampleEncounters(2.649, 0.627, math.radians(0.45), planet, 500, rng, n_pool=20000, ls_range=(180, 360))
    assert np.all((enc['ls'] >= 180) & (enc['ls'] < 360))

    try:
        sampleEncounters(1.0, 0.1, 0.0, planet, 10, rng, n_pool=1000)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_periodic_interpolation_wraps():

    nodes = np.array([90.0, 0.0, 270.0])
    values = np.array([[1.0], [0.0], [3.0]])
    assert abs(periodicInterp(315.0, nodes, values, 360.0)[0] - 1.5) < 1e-12
    assert abs(periodicInterp(45.0, nodes, values, 360.0)[0] - 0.5) < 1e-12
    assert abs(periodicInterp(360.0, nodes, values, 360.0)[0] - 0.0) < 1e-12
    assert abs(periodicInterp(180.0, nodes, values, 360.0)[0] - 2.0) < 1e-12


def test_terrain_levels_cover_the_surface():

    elev = np.arange(-3000.0, 3001.0, 100.0)
    hyps = {'elevation_m': elev, 'cumulative_fraction': np.clip((elev + 2000)/4000, 0, 1)}
    levels, weights = terrainLevels(hyps, step=250.0)

    assert abs(np.sum(weights) - 1) < 1e-12
    assert np.all(np.diff(levels) < 0)
    assert levels[-1] <= -2000 and levels[0] >= 2000
    assert abs(np.sum(weights*levels)) < 1e-6


def test_level_outcomes():
    """ Main fragment arriving above 1 km, dark flight below its ablation end at 1 km, and pieces counted. """

    levels = np.array([2000.0, 1500.0, 1000.0, 500.0])

    def _rec(height, mass, main, n=1, velocity=3000.0):
        return {'height': height, 'mass': mass, 'main': main, 'n_grains': n, 'velocity': velocity,
            'zenith_angle_local': math.radians(40.0)}

    const = SimpleNamespace(
        terminated_fragments=[dict(_rec(1000.0, 0.4, True, velocity=2490.0), reason='v_kill'),
            dict(_rec(1800.0, 0.01, False, n=3, velocity=2490.0), reason='v_kill')],
        height_crossings=[_rec(2000.0, 0.5, True), _rec(1500.0, 0.45, True), _rec(2000.0, 0.02, False, n=3),
            _rec(2000.0, 0.0005, False, n=10)],
        )

    out = levelOutcomes(const, levels)
    assert [OUTCOMES[s] for s in out['state']] == ['arrives', 'arrives', 'ablated', 'dark']
    assert out['main_reason'] == 'v_kill'
    assert abs(out['main_mass_kg'][3] - 0.4) < 1e-12 and abs(out['main_impact_angle_deg'][0] - 50) < 1e-9
    assert list(out['n_pieces_arrive']) == [4, 1, 0, 0]
    assert list(out['n_pieces_dark']) == [0, 3, 3, 4]

    # A main fragment that leaves the atmosphere
    const.terminated_fragments = [dict(_rec(140e3, 12.0, True, velocity=15e3), reason='escaped')]
    const.height_crossings = []
    out = levelOutcomes(const, levels)
    assert all(OUTCOMES[s] == 'escaped' for s in out['state'])


def test_weighted_quantiles():

    vals = np.array([1.0, 2.0, 3.0, np.nan])
    assert abs(weightedQuantiles(vals, [1, 1, 1, 1], [0.5])[0] - 2.0) < 1e-12
    assert abs(weightedQuantiles(vals, [0, 0, 1, 1], [0.5])[0] - 3.0) < 1e-12


def test_fate_budget_closes():
    """ Deposited, impacting, dark flight and escaped mass and energy, plus the untracked rest, give the initial
    values at every ground elevation; the deposition below the ground is not counted as deposited, and the grains
    in the erosion bins of a piece go with it. """

    levels = np.array([1000.0, 500.0, 0.0])
    bin_size = 250.0

    const = SimpleNamespace(m_init=2.0, v_init=10e3, deposition_bin=bin_size,
        deposition_mass={-1: 0.1, 0: 0.2, 1: 0.3, 2: 0.4, 3: 0.5, 40: 0.2},
        deposition_energy={-1: 1e6, 0: 2e6, 1: 3e6, 2: 4e6, 3: 5e6, 40: 80e6},
        terminated_fragments=[{'reason': 'v_kill', 'height': 600.0, 'mass': 0.05, 'mass_total': 0.1, 'n_grains': 2,
            'mass_bins': 0.05, 'velocity': 2500.0, 'main': False}],
        height_crossings=[{'height': 1000.0, 'mass': 0.3, 'n_grains': 1, 'mass_bins': 0.1, 'velocity': 4000.0},
            {'height': 0.0, 'mass': 0.2, 'n_grains': 1, 'mass_bins': 0.0, 'velocity': 3000.0}])

    dep_mass, dep_energy = depositionProfile(const, -500.0, 60, bin_size=bin_size)
    assert abs(np.sum(dep_mass) - 1.7) < 1e-12

    out = fateBudget(const, levels, dep_mass, dep_energy, -500.0, bin_size=bin_size)

    # Above 1000 m: bins 4 and up (0.2 kg); above 0 m: bins 0 and up (1.6 kg)
    assert np.allclose(out['mass_air_kg'], [0.2, 0.2 + 0.5 + 0.4, 1.6])
    assert np.allclose(out['mass_impact_kg'], [0.3 + 0.1, 0.0, 0.2])
    assert np.allclose(out['mass_dark_kg'], [0.0, 0.1 + 0.05, 0.1 + 0.05])
    assert abs(out['energy_dark_MJ'][1] - 0.5*0.15*2500.0**2/1e6) < 1e-12

    e0 = 0.5*2.0*10e3**2/1e6
    for k in range(len(levels)):
        assert abs(sum(out['mass_{:s}_kg'.format(f)][k] for f in FATES) - 2.0) < 1e-12
        assert abs(sum(out['energy_{:s}_MJ'.format(f)][k] for f in FATES) - e0) < 1e-9


if __name__ == "__main__":

    test_subradiant_local_time_cardinal_directions()
    test_subsolar_latitude_follows_the_season()
    test_impact_point_at_the_zenith_distance()
    test_encounters_with_a_circular_planet_have_the_opik_speed()
    test_encounter_sampling_respects_season_range_and_reach()
    test_periodic_interpolation_wraps()
    test_terrain_levels_cover_the_surface()
    test_level_outcomes()
    test_weighted_quantiles()
    test_fate_budget_closes()

    print("All PlanetEntryMonteCarlo tests passed.")
