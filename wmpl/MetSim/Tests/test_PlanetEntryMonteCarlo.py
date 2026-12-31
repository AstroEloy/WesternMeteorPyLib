""" Tests of the PlanetEntryMonteCarlo sampling, geometry and outcome bookkeeping. """

from __future__ import print_function, division, absolute_import

import json
import math
import os
import tempfile
from types import SimpleNamespace

import numpy as np

from wmpl.MetSim.PlanetEntry import PLANETS, encounterSpeedOpik, AU
from wmpl.MetSim.PlanetEntryMonteCarlo import encounterStates, sampleEncounters, impactPoint, periodicInterp, \
    terrainLevels, levelOutcomes, weightedQuantiles, OUTCOMES, depositionProfile, fateBudget, FATES, \
    singleRunDeposition, findMarsInput, loadAtmosphereSources
from wmpl.MetSim.PlanetEntryMonteCarlo import taskConstants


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


def test_atmosphere_sources_of_a_moved_checkout_are_found():
    """ The profiles of a Monte Carlo whose paths are gone (the checkout moved or removed) are found under their
    names in wmpl/share; one that is in neither place is named. """

    tmp = tempfile.mkdtemp()
    seasons = [[0.0, '/gone/MCD6.2_0N0E_Ls0_clim_ave_solar_above_areoid.csv', 0.0]]
    local_times = [['03', '/gone/MCD6.2_0N0E_Ls160_clim_ave_solar_LT03_above_areoid.csv', 0.0]]
    storm = ['/gone/MCD6.2_0N0E_Ls270_clim_ave_solar_above_areoid.csv',
        '/gone/MCD6.2_0N0E_Ls270_dust_storm_ave_solar_above_areoid.csv', 0.0]
    with open(os.path.join(tmp, 'atmosphere_sources.json'), 'w') as f:
        json.dump({'seasons': seasons, 'local_times': local_times, 'dust_storm': storm, 'season_local_time_h': 0.0}, f)

    src = loadAtmosphereSources(tmp)
    paths = [src['seasons'][0][1], src['local_times'][0][1]] + list(src['dust_storm'][:2])
    for path, gone in zip(paths, (seasons[0][1], local_times[0][1], storm[0], storm[1])):
        assert os.path.isfile(path) and os.path.basename(path) == os.path.basename(gone)
    assert src['seasons'][0][0] == 0.0 and src['dust_storm'][2] == 0.0

    # A path that is still there is used as it is
    here = os.path.join(tmp, 'here.csv')
    open(here, 'w').close()
    assert findMarsInput(here) == here

    try:
        findMarsInput('/gone/not_a_profile.csv')
        assert False
    except FileNotFoundError as e:
        assert 'not_a_profile.csv' in str(e)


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
    """ Main fragment arriving above 1.2 km and ending its ablation at 1.2 km (dark flight below), a main fragment
    which ablated away, pieces counted, and a piece which crossed a level not counted as ending above it. """

    levels = np.array([2000.0, 1500.0, 1000.0, 500.0])

    def _rec(height, mass, main, n=1, velocity=3000.0, lowest=None):
        return {'height': height, 'mass': mass, 'main': main, 'n_grains': n, 'velocity': velocity,
            'zenith_angle_local': math.radians(40.0), 'lowest_height_crossed': lowest}

    const = SimpleNamespace(
        terminated_fragments=[dict(_rec(1200.0, 0.4, True, velocity=2490.0, lowest=1500.0), reason='v_kill'),
            dict(_rec(1800.0, 0.01, False, n=3, velocity=2490.0), reason='v_kill'),
            dict(_rec(2200.0, 0.02, False, velocity=2490.0, lowest=2000.0), reason='v_kill')],
        height_crossings=[_rec(2000.0, 0.5, True), _rec(1500.0, 0.45, True), _rec(2000.0, 0.02, False, n=3),
            _rec(2000.0, 0.0005, False, n=10)],
        )

    out = levelOutcomes(const, levels)
    assert [OUTCOMES[s] for s in out['state']] == ['arrives', 'arrives', 'dark', 'dark']
    assert out['main_reason'] == 'v_kill'
    assert abs(out['main_mass_kg'][3] - 0.4) < 1e-12 and abs(out['main_impact_angle_deg'][0] - 50) < 1e-9
    assert list(out['n_pieces_arrive']) == [4, 1, 0, 0]

    # Dark pieces (the main fragment among them): the piece which ended at 2.2 km had crossed 2 km (e.g. a grazing
    #   piece climbing back), so it is not one at 2 km, as it hit that ground, but it is at the lower elevations,
    #   which it never crossed
    assert list(out['n_pieces_dark']) == [0, 3 + 1, 3 + 1 + 1, 3 + 1 + 1]

    # A main fragment which ablated away has no record
    const.terminated_fragments = []
    const.height_crossings = [_rec(2000.0, 0.5, True)]
    out = levelOutcomes(const, levels)
    assert [OUTCOMES[s] for s in out['state']] == ['arrives', 'ablated', 'ablated', 'ablated']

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
    """ Deposited, impacting, dark flight and escaped mass and energy at every ground elevation, each with its
    expected value, and the untracked rest closing the budget of the initial mass and of the entry kinetic energy
    plus the work of gravity; the deposition below the ground is not counted as deposited, the grains in the
    erosion bins of a piece go with it, and a piece which crossed a ground elevation does not end above it. """

    levels = np.array([1000.0, 500.0, 0.0])
    bin_size = 250.0

    const = SimpleNamespace(m_init=2.0, v_init=10e3, deposition_bin=bin_size,
        deposition_mass={-1: 0.1, 0: 0.2, 1: 0.3, 2: 0.4, 3: 0.5, 40: 0.2},
        deposition_energy={-1: 1e6, 0: 2e6, 1: 3e6, 2: 4e6, 3: 5e6, 40: 80e6},
        deposition_gravity_work={0: 0.5e6, 2: 0.25e6, 40: 1e6},
        terminated_fragments=[
            {'reason': 'v_kill', 'height': 600.0, 'mass': 0.05, 'mass_total': 0.1, 'n_grains': 2, 'mass_bins': 0.05,
                'velocity': 2500.0, 'main': False},
            {'reason': 'v_kill', 'height': 1200.0, 'mass': 0.03, 'mass_total': 0.03, 'n_grains': 1, 'mass_bins': 0.0,
                'velocity': 2000.0, 'main': False, 'lowest_height_crossed': 1000.0}],
        height_crossings=[{'height': 1000.0, 'mass': 0.3, 'n_grains': 1, 'mass_bins': 0.1, 'velocity': 4000.0},
            {'height': 0.0, 'mass': 0.2, 'n_grains': 1, 'mass_bins': 0.0, 'velocity': 3000.0}])

    dep_mass, dep_energy, dep_gravity = depositionProfile(const, -500.0, 60, bin_size=bin_size)
    assert abs(np.sum(dep_mass) - 1.7) < 1e-12 and abs(np.sum(dep_gravity) - 1.75e6) < 1e-6

    out = fateBudget(const, levels, dep_mass, dep_energy, -500.0, bin_size=bin_size, dep_gravity=dep_gravity)

    # Above 1000 m: bins 4 and up; above 0 m: bins 0 and up
    assert np.allclose(out['mass_air_kg'], [0.2, 0.2 + 0.5 + 0.4, 1.6])
    assert np.allclose(out['energy_air_MJ'], [80.0, 89.0, 94.0])
    assert np.allclose(out['energy_gravity_MJ'], [1.0, 1.25, 1.75])
    assert np.allclose(out['mass_impact_kg'], [0.3 + 0.1, 0.0, 0.2])
    assert np.allclose(out['energy_impact_MJ'], [0.5*0.4*4000.0**2/1e6, 0.0, 0.5*0.2*3000.0**2/1e6])

    # The piece which ended at 1200 m had crossed 1000 m, so at 1000 m it hit the ground, it is not a dark piece
    assert np.allclose(out['mass_dark_kg'], [0.0, 0.15 + 0.03, 0.15 + 0.03])
    assert abs(out['energy_dark_MJ'][1] - (0.5*0.15*2500.0**2 + 0.5*0.03*2000.0**2)/1e6) < 1e-12
    assert np.allclose(out['mass_escaped_kg'], 0.0)

    e0 = 0.5*2.0*10e3**2/1e6
    for k in range(len(levels)):
        assert abs(sum(out['mass_{:s}_kg'.format(f)][k] for f in FATES) - 2.0) < 1e-12
        assert abs(sum(out['energy_{:s}_MJ'.format(f)][k] for f in FATES) - (e0 + out['energy_gravity_MJ'][k])) \
            < 1e-9


def test_encounters_are_drawn_by_their_rate():
    """ The candidate encounters are weighted by the rate of encounters: the relative speed times the focused cross
    section (1 + v_esc^2/v_inf^2) times the spatial density of the meteoroid at the distance (1/(r^2*|v_r|)). The
    weighted mean speed of the pool is computed here from the same candidate states. """

    planet = PLANETS['Mars']
    a, e, incl = 2.6, 0.62, math.radians(5.0)
    n_pool, h_ref = 20000, 140e3

    out = sampleEncounters(a, e, incl, planet, 10, np.random.default_rng(3), n_pool=n_pool, h_ref=h_ref)

    # The same candidates, drawn with the same generator
    rng = np.random.default_rng(3)
    states = encounterStates(a, e, incl, planet, rng.uniform(0, 2*np.pi, n_pool), rng.choice([-1.0, 1.0], n_pool),
        rng.choice([-1.0, 1.0], n_pool))
    v_esc2 = 2*planet['gm']/(planet['radius'] + h_ref)
    ok = states['reach'] & (states['vr'] > 0)
    v_inf, r, vr = states['v_inf'][ok], states['r_au'][ok], states['vr'][ok]
    rate = v_inf*(1 + v_esc2/v_inf**2)/(r**2*vr)

    assert abs(out['pool']['v_inf_mean_weighted_kms'] - np.sum(rate*v_inf)/np.sum(rate)/1000) < 1e-9
    assert abs(out['pool']['v_inf_mean_unweighted_kms'] - np.mean(v_inf)/1000) < 1e-9
    assert abs(out['pool']['v_inf_mean_weighted_kms'] - out['pool']['v_inf_mean_unweighted_kms']) > 0.01

def test_single_run_probability_over_the_surface():
    """ The probability that pieces reach the ground still ablating over the surface, for one run, is the area of
    the ground elevations which a piece reaches still ablating: the run records the arrival at all of them. """

    import wmpl.MetSim.MetSimErosion as MetSimErosion
    from wmpl.MetSim.GUI import FragmentationEntry
    from wmpl.Utils.AtmosphereDensity import fitAtmPoly
    from wmpl.Utils.TrajConversions import date2JD

    const = MetSimErosion.Constants()
    const.dt = 0.01
    const.h_init = 180000.0
    const.dens_co = fitAtmPoly(np.radians(45.3), np.radians(18.1), 15000, 180000.0, date2JD(2020, 4, 20, 16, 15, 0))
    const.atm_density_model = 'polynomial'
    const.P_0m = 1500
    const.m_init = 1.0
    const.rho = 2500
    const.v_init = 15000
    const.sigma = 0.005/1e6
    const.zenith_angle = math.radians(45)
    const.lum_eff_type = 7
    const.erosion_on = False
    const.disruption_on = False
    const.v_kill = 2500
    const.h_kill = 60000
    const.record_terminated = True
    const.fragmentation_on = False

    # The main fragment of this fireball stops ablating at about 28 km
    levels = np.array([70000.0, 45000.0, 30000.0, 20000.0])
    weights = np.array([0.1, 0.2, 0.3, 0.4])
    out = singleRunDeposition(const, ground=30000.0, levels=levels, level_weights=weights)

    assert abs(out['p_impact_over_surface'] - (0.1 + 0.2 + 0.3)) < 1e-12
    assert out['fate']['energy_impact_MJ'] > 0


def test_run_constants_carry_the_chosen_trigger():
    """ Every fragmentation entry of a Monte Carlo run is pinned to the Earth value of the chosen trigger quantity
    (dynamic pressure by default), and an entry not performed on Earth is never performed. """

    import wmpl.MetSim.MetSimErosion as MetSimErosion
    from wmpl.MetSim.GUI import FragmentationEntry

    def _entries():
        return [FragmentationEntry("EF", 50000, 1, 40.0, None, None, 1e-7, 1e-4, 1e-3, 2.0),
            FragmentationEntry("F", 40000, 3, 25.0, None, None, None, None, None, None)]

    const_earth = MetSimErosion.Constants()
    const_earth.fragmentation_on = True
    const_earth.fragmentation_entries = _entries()

    # The Earth run performed the first entry only
    entries_earth = _entries()
    entries_earth[0].done = True
    entries_earth[0].dyn_pressure = 2.2e5
    entries_earth[0].energy_per_mass = 3.1e6
    entries_earth[1].done = False

    study = SimpleNamespace(const_earth=const_earth, planet=PLANETS['Mars'], dens_co=const_earth.dens_co,
        results_earth=SimpleNamespace(const=SimpleNamespace(fragmentation_entries=entries_earth)))
    atm_ht = np.array([-5e3, 0.0, 50e3, 150e3])
    task = {'h_init': 140e3, 'v_init': 15e3, 'zenith': 0.8, 'log_rho': np.log10([2e-2, 1.5e-2, 1e-4, 1e-9])}
    levels = np.array([5e3, 0.0, -4e3])

    const = taskConstants(study, task, atm_ht, levels)
    assert [entry.trigger_quantity for entry in const.fragmentation_entries] == ['dyn_pressure', 'dyn_pressure']

    for trigger, value in (('dyn_pressure', 2.2e5), ('energy_per_mass', 3.1e6)):

        const = taskConstants(study, task, atm_ht, levels, trigger=trigger)

        assert [entry.trigger_quantity for entry in const.fragmentation_entries] == [trigger, trigger]
        assert const.fragmentation_entries[0].trigger_value == value
        assert const.fragmentation_entries[1].trigger_value == math.inf
        assert const.h_kill == -4e3
        assert const.record_heights == [5e3, 0.0, -4e3]
        assert const.atm_density_model == 'table'



from wmpl.MetSim.PlanetEntryMonteCarlo import radiantAzimuth


def test_radiant_azimuth_is_the_bearing_to_the_subradiant_point():
    """ The radiant azimuth at the impact point is the initial bearing of the great circle to the sub-radiant point,
    from the latitudes and local times of impactPoint (local time grows to the east) by spherical trigonometry. """

    rng = np.random.default_rng(11)
    for _ in range(40):
        ls = rng.uniform(0, 360)
        u_rtn = rng.normal(0, 1, 3)
        zs = math.radians(rng.uniform(5, 80))
        az = rng.uniform(0, 2*math.pi)
        lt, lat, lt_sub, lat_sub = impactPoint(ls, u_rtn, 25.19, zs, az)

        p1, p2 = math.radians(lat), math.radians(lat_sub)
        dlon = math.radians(15*(lt_sub - lt))
        bearing = math.degrees(math.atan2(math.sin(dlon)*math.cos(p2),
            math.cos(p1)*math.sin(p2) - math.sin(p1)*math.cos(p2)*math.cos(dlon)))%360

        diff = (radiantAzimuth(ls, u_rtn, 25.19, zs, az) - bearing + 180)%360 - 180
        assert abs(diff) < 1e-6


if __name__ == "__main__":

    test_subradiant_local_time_cardinal_directions()
    test_subsolar_latitude_follows_the_season()
    test_impact_point_at_the_zenith_distance()
    test_encounters_with_a_circular_planet_have_the_opik_speed()
    test_encounter_sampling_respects_season_range_and_reach()
    test_atmosphere_sources_of_a_moved_checkout_are_found()
    test_periodic_interpolation_wraps()
    test_terrain_levels_cover_the_surface()
    test_level_outcomes()
    test_weighted_quantiles()
    test_fate_budget_closes()
    test_encounters_are_drawn_by_their_rate()
    test_single_run_probability_over_the_surface()
    test_run_constants_carry_the_chosen_trigger()
    test_radiant_azimuth_is_the_bearing_to_the_subradiant_point()

    print("All PlanetEntryMonteCarlo tests passed.")




def _shareProfile(name):
    """ Path of an MCD profile in wmpl/share. """

    share = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'share')
    for root, _, files in os.walk(share):
        if name in files:
            return os.path.join(root, name)

    raise FileNotFoundError(name)



def testAtmosphereWithLatitudes():
    """ Without latitude profiles the density does not depend on the latitude. With them it is interpolated
    linearly in latitude between the two nearest latitudes and held beyond the last one; a dust storm ratio given
    per latitude is interpolated in the same way. """

    from wmpl.MetSim.PlanetEntryMonteCarlo import MarsAtmosphereModel

    planet = PLANETS['Mars']
    ls0 = _shareProfile('MCD6.2_0N0E_Ls0_clim_ave_solar_above_areoid.csv')
    ls90 = _shareProfile('MCD6.2_0N0E_Ls90_clim_ave_solar_above_areoid.csv')
    ls270 = _shareProfile('MCD6.2_0N0E_Ls270_clim_ave_solar_above_areoid.csv')
    storm = _shareProfile('MCD6.2_0N0E_Ls270_dust_storm_ave_solar_above_areoid.csv')
    lt00 = _shareProfile('MCD6.2_0N0E_Ls160_clim_ave_solar_LT00_above_areoid.csv')
    lt12 = _shareProfile('MCD6.2_0N0E_Ls160_clim_ave_solar_LT12_above_areoid.csv')

    seasons = [(0.0, ls0, 0.0)]
    local_times = [(0.0, lt00, 0.0), (12.0, lt12, 0.0)]

    # One location: the latitude is ignored
    one = MarsAtmosphereModel(planet, seasons, local_times, -6000.0, 0.0, dust_storm=(ls270, storm, 0.0))
    assert np.array_equal(one.logDensity(0.0, 6.0, latitude=50.0), one.logDensity(0.0, 6.0))

    # At 30 N the Ls 90 profile stands for every season: half way at 15 N, the same beyond 30 N
    lat = MarsAtmosphereModel(planet, seasons, local_times, -6000.0, 0.0, dust_storm=(ls270, storm, 0.0),
        latitude_seasons=[(30.0, 0.0, ls90, 0.0)], latitude_storms=[(30.0, ls270, ls270, 0.0)])
    eq = lat.logDensity(0.0, 0.0, latitude=0.0)
    north = MarsAtmosphereModel(planet, [(0.0, ls90, 0.0)], local_times, -6000.0, 0.0).logDensity(0.0, 0.0)
    assert np.allclose(eq, one.logDensity(0.0, 0.0))
    assert np.allclose(lat.logDensity(0.0, 0.0, latitude=15.0), 0.5*(eq + north))
    assert np.allclose(lat.logDensity(0.0, 0.0, latitude=60.0), north)
    assert np.allclose(lat.logDensity(0.0, 0.0, latitude=-20.0), eq)

    # The dust storm ratio is 0 at 30 N (the same profile twice) and that of the equator at 0
    ratio_eq = lat.logDensity(0.0, 0.0, dust_storm=True, latitude=0.0) - eq
    ratio_15 = lat.logDensity(0.0, 0.0, dust_storm=True, latitude=15.0) - lat.logDensity(0.0, 0.0, latitude=15.0)
    assert np.allclose(ratio_eq, one.storm_log_ratio)
    assert np.allclose(ratio_15, 0.5*one.storm_log_ratio)

    # The latitude profiles are kept in the sources
    assert lat.sources['latitude_seasons'] == [[30.0, 0.0, ls90, 0.0]]
