""" Tests of the crater clusters of PlanetEntryClusters: lateral separation, geometry, merging and properties of the
craters, wind model, and a synthetic run. """

from __future__ import print_function, division, absolute_import

import math
import os
import sys
import tempfile

import numpy as np

from wmpl.MetSim.PlanetEntryClusters import separationKicks, kickHistory, displacement, pieceOrdinals, \
    groundAlong, arrivalPosition, deflectedStart, deflectionResponse, darkPosition, mergeCraters, \
    clusterProperties, impactSites, MarsWindModel, runCraters, observedClusters, darkResponses, \
    assembleClusters, pieceDeflections, grainSeparations, casesDigest, darkFlightsToRun, WIND_FREE_ABOVE
from wmpl.MetSim.PlanetEntryDarkFlightODF import windSpeedDirection
from wmpl.MetSim.PlanetEntryCraters import craterDiameter


def _event(eid, ftype, number, length, rho_air, parent_mass, mass, time):
    return {'id': eid, 'type': ftype, 'number': number, 'time': time, 'length': length, 'height': 0.0,
        'height_track': 0.0, 'velocity': 15000.0, 'air_density': rho_air, 'parent_mass': parent_mass, 'mass': mass}


def test_separation_speed_follows_collins_equation_9():
    """ A split gives the pair the relative speed v sqrt(C_S 3/2 (r1/r2) rho_a/rho_m) (here C_S = 1, as angles),
    shared so that the momentum is kept. """

    rho_m, rho_a = 2100.0, 3e-3
    parent, child = 1.0, 0.3
    main_kicks, child_kicks = separationKicks([_event(4, 'EF', 1, 1e5, rho_a, parent, child, 1.0)], rho_m,
        np.random.default_rng(1))

    m_main = parent - child
    th_child = child_kicks[(4, 0)][2]
    th_main = main_kicks[0][2]
    rel = math.sqrt(1.5*(m_main/child)**(1/3)*rho_a/rho_m)

    assert abs(np.linalg.norm(th_child - th_main) - rel) < 1e-15
    assert np.allclose(child*th_child + m_main*th_main, 0, atol=1e-18)
    assert child_kicks[(4, 0)][1] == 1e5


def test_several_fragments_keep_the_momentum():
    """ The fragments of an entry with several of them separate one after the other; the momentum of all of them
    and of the main fragment stays zero. """

    parent, mass = 2.0, 0.6
    main_kicks, child_kicks = separationKicks([_event(12, 'F', 3, 2e5, 2e-3, parent, mass, 3.0)], 2100.0,
        np.random.default_rng(5))

    m_child = mass/3
    total = m_child*sum(child_kicks[(12, k)][2] for k in range(3)) + (parent - mass)*main_kicks[0][2]

    assert np.allclose(total, 0, atol=1e-17)
    assert np.linalg.norm(main_kicks[0][2]) > 0

    # Dust entries give no separation
    main_kicks, child_kicks = separationKicks([_event(3, 'D', 0, 1e5, 2e-3, 1.0, 0.2, 1.0)], 2100.0,
        np.random.default_rng(5))
    assert (not main_kicks) and (not child_kicks)


def test_kick_history_and_displacement():
    """ The main fragment has all its recoils; a new fragment inherits the recoils before its entry and has its
    own; a grain takes the history of its fragment; the offset grows linearly after each deflection. """

    events = [_event(1, 'EF', 1, 1000.0, 1e-3, 1.0, 0.2, 1.0), _event(5, 'F', 2, 3000.0, 2e-3, 0.8, 0.2, 2.0)]
    main_kicks, child_kicks = separationKicks(events, 2100.0, np.random.default_rng(2))

    main = kickHistory(True, -1, 0, events, main_kicks, child_kicks)
    assert [s for s, _ in main] == [1000.0, 3000.0]

    second = kickHistory(False, 5, 1, events, main_kicks, child_kicks)
    assert len(second) == 2 and second[0][0] == 1000.0 and np.allclose(second[0][1], main_kicks[0][2])
    assert np.allclose(second[1][1], child_kicks[(5, 1)][2])

    grain = kickHistory(False, 1, 0, events, main_kicks, child_kicks)
    assert len(grain) == 1 and np.allclose(grain[0][1], child_kicks[(1, 0)][2])

    offset, tilt = displacement(second, 5000.0)
    assert np.allclose(offset, second[0][1]*4000.0 + second[1][1]*2000.0)
    assert np.allclose(tilt, second[0][1] + second[1][1])
    assert np.allclose(displacement(second, 2000.0)[0], second[0][1]*1000.0)

    assert list(pieceOrdinals(np.array([5, 5, -1, 5, 1]), np.array([False, False, True, False, False]),
        np.array([False, False, False, False, True]))) == [0, 1, 0, 2, 0]


def test_ground_along_is_the_angle_at_the_centre():
    """ The ground distance under MetSim's straight path is the angle at the planet's centre (law of cosines with
    heightCurvature's geometry) times the radius of the ground elevation. """

    radius, h0, zc = 3389500.0, 140e3, math.radians(50.0)
    line = (h0, zc, radius)
    r0 = radius + h0
    for length in (1e3, 5e4, 1.6e5):
        r = math.sqrt(r0**2 - 2*r0*length*math.cos(zc) + length**2)
        phi = math.acos((r0**2 + r**2 - length**2)/(2*r0*r))
        for level in (-4000.0, 0.0, 6000.0):
            # acos loses ~1e-8 of the angle near 0
            assert abs(groundAlong(length, line, level)/(phi*(radius + level)) - 1) < 1e-7


def test_arrival_shift_is_a_line_plane_intersection():
    """ A straight path moved across itself in the vertical plane by d hits the ground d/cos(z) further along; a move
    to the side moves the impact to the side by the same amount. """

    z = math.radians(50.0)
    d = 25.0
    direction = np.array([math.sin(z), -math.cos(z)])
    normal = np.array([math.cos(z), math.sin(z)])
    start = np.array([0.0, 10000.0])

    def _hit(p0):
        t = p0[1]/math.cos(z)
        return (p0 + t*direction)[0]

    shift = _hit(start + d*normal) - _hit(start)
    line = (1000.0, 0.0, 1e12)
    x0, _ = arrivalPosition(500.0, z, 0.0, line, np.zeros(2))
    x1, y1 = arrivalPosition(500.0, z, 0.0, line, np.array([7.0, d]))

    assert abs((x1 - x0) - shift) < 1e-9
    assert y1 == 7.0


def test_deflected_start_round_trip():
    """ The deflected start moves the hand-over point forward and to the right as given, raises it, and turns the
    heading and the flight path angle; deflectionResponse gives the forward and right shifts back. """

    for azimuth in (0.0, 75.0, 230.0):
        offset, tilt = np.array([12.0, 30.0]), np.array([2e-3, 1e-3])
        path_angle = 35.0
        z = math.radians(90 - path_angle)
        lat, lon, ht, az, alt = deflectedStart(0.0, 0.0, 5000.0, azimuth, path_angle, offset, tilt)
        fwd, right = deflectionResponse(0.0, 0.0, lat, lon, azimuth)

        assert abs(fwd - offset[1]*math.cos(z)) < 1e-6
        assert abs(right - offset[0]) < 1e-6
        assert abs(ht - (5000.0 + offset[1]*math.sin(z))) < 1e-9
        assert abs(math.radians(az - azimuth) - tilt[0]/math.sin(z)) < 1e-12
        assert abs(math.radians(path_angle - alt) - tilt[1]) < 1e-12

    # The landing point is the undeflected one plus sqrt(C_S) times the shift for C_S = 1
    line = (1000.0, 0.0, 1e12)
    x0, y0 = darkPosition(300.0, 0.0, line, 1500.0, 20.0, 10.0, -4.0, 0.0)
    x1, y1 = darkPosition(300.0, 0.0, line, 1500.0, 20.0, 10.0, -4.0, 2.0)
    assert abs(x1 - x0 - 20.0) < 1e-9 and abs(y1 - y0 + 8.0) < 1e-9


def test_merging_follows_collins_equation_13():
    """ Two craters merge when their centres are closer than 0.75 max(R1, R2) + 0.25 (R1 + R2), into one of the
    summed volume at the volume-weighted centre. """

    d1, d2 = 2.0, 1.0
    limit = 0.75*1.0 + 0.25*1.5

    x, y, d = mergeCraters([0.0, limit*0.99], [0.0, 0.0], [d1, d2])
    assert len(d) == 1
    assert abs(d[0] - (d1**3 + d2**3)**(1/3)) < 1e-12
    assert abs(x[0] - limit*0.99*d2**3/(d1**3 + d2**3)) < 1e-12

    x, y, d = mergeCraters([0.0, limit*1.01], [0.0, 0.0], [d1, d2])
    assert len(d) == 2

    # A chain: the closest pair first (centre at 0.15, D 1.26 m, so a limit of 0.755 m), and the merged crater then
    #   takes in a third crater 0.65 m away, but not one 1.45 m away
    x, y, d = mergeCraters([0.0, 0.3, 0.8], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    assert len(d) == 1 and abs(d[0] - 3**(1/3)) < 1e-12
    x, y, d = mergeCraters([0.0, 0.3, 1.6], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    assert len(d) == 2


def _mergeAllPairs(x, y, diam):
    """ The crater merging by comparing every pair after each merge (the version before the priority queue). """

    x, y, diam = list(map(float, x)), list(map(float, y)), list(map(float, diam))
    while len(diam) > 1:
        best = None
        for i in range(len(diam)):
            for j in range(i + 1, len(diam)):
                r1, r2 = diam[i]/2, diam[j]/2
                limit = 0.75*max(r1, r2) + 0.25*(r1 + r2)
                ratio = math.hypot(x[i] - x[j], y[i] - y[j])/limit
                if (ratio < 1) and ((best is None) or (ratio < best[0])):
                    best = (ratio, i, j)
        if best is None:
            break
        _, i, j = best
        vi, vj = diam[i]**3, diam[j]**3
        x[i] = (x[i]*vi + x[j]*vj)/(vi + vj)
        y[i] = (y[i]*vi + y[j]*vj)/(vi + vj)
        diam[i] = (vi + vj)**(1.0/3)
        del x[j], y[j], diam[j]

    return np.array(x), np.array(y), np.array(diam)


def test_queue_merging_is_the_all_pairs_merging():
    """ The merging with the k-d tree and the priority queue gives, bit for bit, the craters of comparing every pair
    after each merge: scattered craters, groups of identical grains at one point (MetSim's grain groups), chains,
    exact ties on a grid and a large crater among small ones. """

    rng = np.random.default_rng(11)
    n_merges = 0
    for case in range(400):
        kind = case%5
        if kind == 0:
            n = rng.integers(2, 60)
            x, y = rng.uniform(0, 10, n), rng.uniform(0, 10, n)
            d = np.exp(rng.normal(np.log(0.4), 0.8, n))
        elif kind == 1:
            x, y, d = [], [], []
            for _ in range(rng.integers(1, 12)):
                gx, gy, gd, gn = rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(0.05, 0.6), rng.integers(1, 9)
                x += [gx]*gn
                y += [gy]*gn
                d += [gd]*gn
        elif kind == 2:
            n = rng.integers(2, 40)
            x, y, d = np.cumsum(rng.uniform(0.1, 0.6, n)), rng.normal(0, 0.05, n), rng.uniform(0.2, 0.8, n)
        elif kind == 3:
            side = rng.integers(2, 7)
            gx, gy = np.meshgrid(np.arange(side)*0.5, np.arange(side)*0.5)
            x, y = gx.ravel(), gy.ravel()
            d = np.full(len(x), rng.choice([0.4, 0.5, 0.6, 1.0]))
        else:
            n = rng.integers(10, 80)
            x, y = rng.normal(0, 3, n), rng.normal(0, 3, n)
            d = np.concatenate([[rng.uniform(1, 3)], rng.uniform(0.02, 0.3, n - 1)])

        ref, new = _mergeAllPairs(x, y, d), mergeCraters(x, y, d)
        n_merges += len(x) - len(ref[2])
        for a, b in zip(ref, new):
            assert a.shape == b.shape and np.array_equal(a, b), case

    # Most configurations merge
    assert n_merges > 2000


def test_coincident_craters_merge_set_by_set_only_when_it_is_the_same():
    """ Craters at exactly one place are merged set by set first; a crater at another place closer than the shifts
    of that merging could interleave with it, so then all are merged together (the same craters either way). """

    module = sys.modules['wmpl.MetSim.PlanetEntryClusters']
    x, y, d = [3.3, 3.3, 3.3, 5.0], [0.0]*4, [0.5]*4
    assert module._mergeCoincident(np.array(x), np.array(y), np.array(d)) is not None

    x[3] = np.nextafter(3.3, 0.0)
    assert module._mergeCoincident(np.array(x), np.array(y), np.array(d)) is None
    ref, new = _mergeAllPairs(x, y, d), mergeCraters(x, y, d)
    assert all(np.array_equal(a, b) for a, b in zip(ref, new))

    # The members of a set in between other craters: the merged crater keeps the place of the first
    x, y, d = [1.0, 5.0, 1.0, 9.0, 1.0], [0.0]*5, [0.4, 0.6, 0.4, 0.5, 0.4]
    ref, new = _mergeAllPairs(x, y, d), mergeCraters(x, y, d)
    assert all(np.array_equal(a, b) for a, b in zip(ref, new)) and new[0][0] == 1.0


def test_cluster_properties_definitions():
    """ Neidhart et al. (2023): craters of at least the limit, effective diameter (sum D^3)^(1/3), d_med the median
    distance of all pairs, f_L the share larger than D_max/2. """

    x = np.array([0.0, 30.0, 0.0, 100.0, 5.0])
    y = np.array([0.0, 0.0, 40.0, 0.0, 5.0])
    d = np.array([2.0, 1.2, 0.9, 1.0, 0.4])

    p = clusterProperties(x, y, d, min_diam=1.0)
    assert p['n'] == 3
    assert abs(p['d_eff'] - (8 + 1.2**3 + 1)**(1/3)) < 1e-12
    assert p['d_max'] == 2.0
    assert abs(p['d_med'] - 70.0) < 1e-12
    assert abs(p['f_l'] - 2/3) < 1e-12

    p = clusterProperties(x, y, d, min_diam=0.5)
    assert p['n'] == 4
    single = clusterProperties(x[:1], y[:1], d[:1])
    assert single['n'] == 1 and np.isnan(single['d_med'])
    assert clusterProperties(x, y, d, min_diam=5.0)['n'] == 0


def test_distant_craters_make_another_site():
    """ A crater farther than SITE_LINK from every crater of a site is another impact site; the properties are those
    of the site of the largest crater, chained craters stay one site. """

    x = np.array([0.0, 30.0, 5000.0, 6500.0])
    y = np.zeros(4)
    d = np.array([2.0, 1.2, 1.5, 1.1])

    assert list(impactSites(x, y, link=2000.0)) == [0, 0, 2, 2]
    p = clusterProperties(x, y, d, min_diam=1.0)
    assert p['n_sites'] == 2 and p['n'] == 2 and abs(p['d_med'] - 30.0) < 1e-12 and p['d_max'] == 2.0

    # The largest crater picks the site
    p = clusterProperties(x, y, np.array([1.0, 1.0, 3.0, 1.0]), min_diam=1.0)
    assert p['n'] == 2 and abs(p['d_med'] - 1500.0) < 1e-12

    # A chain of craters 1.5 km apart is one site
    assert len(set(impactSites(np.array([0.0, 1500.0, 3000.0]), np.zeros(3), link=2000.0))) == 1


def test_wind_direction_convention():
    """ OpenDarkflight's wind files give the direction the wind blows from, east of north. """

    speed, direction = windSpeedDirection([5.0, 0.0, -3.0, 0.0], [0.0, 5.0, 0.0, -2.0])

    assert np.allclose(speed, [5.0, 5.0, 3.0, 2.0])
    assert np.allclose(direction, [270.0, 180.0, 90.0, 0.0])


def _writeWind(path, ls, lt, ht, u, v, p):
    with open(path, 'w') as f:
        f.write("# test\n# Scenario: Ls {:g}; local time {:g}\nalt_m,u_m_s,v_m_s,p_Pa\n".format(ls, lt))
        for row in zip(ht, u, v, p):
            f.write("{:g},{:.6e},{:.6e},{:.6e}\n".format(*row))


def _writeDensity(path, ht, p):
    with open(path, 'w') as f:
        f.write("alt_m,rho_kg_m3,T_K,p_Pa\n")
        for h, pp in zip(ht, p):
            f.write("{:g},{:.6e},{:.6e},{:.6e}\n".format(h, pp/(191.0*210.0), 210.0, pp))


def test_wind_model_surface_height_and_free_atmosphere():
    """ The MCD surface height comes from the pressure of the density profiles; below WIND_FREE_ABOVE over it the wind
    of that height is kept; the diurnal change at the local-time season is added to the season profiles. """

    tmp = tempfile.mkdtemp()
    scale_h, ground = 11000.0, -1500.0
    ht_als = np.array([10.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0])
    ht_dens = np.arange(-1400.0, 30001.0, 100.0)

    def _p(h_areoid):
        return 600.0*np.exp(-(h_areoid - ground)/scale_h)

    winds, density = [], []
    for ls, lt, u0 in ((0.0, 0.0, 1.0), (180.0, 0.0, 3.0), (160.3, 0.0, 2.0), (160.3, 12.0, 6.0)):
        path = os.path.join(tmp, 'w_{:g}_{:g}.csv'.format(ls, lt))
        _writeWind(path, ls, lt, ht_als, u0 + ht_als/1000.0, -ht_als/2000.0, _p(ground + ht_als))
        winds.append((ls, lt, path))
        dpath = os.path.join(tmp, 'd_{:g}_{:g}.csv'.format(ls, lt))
        _writeDensity(dpath, ht_dens, _p(ht_dens))
        density.append((ls, lt, dpath, 0.0))

    model = MarsWindModel(winds, density, season_local_time=0.0, lt_season=160.3)
    assert abs(model.ground_areoid - ground) < 1.0

    u, v = model.wind(160.3, 0.0)
    at = lambda h_als, arr: float(np.interp(ground + h_als, model.ht, arr))
    assert abs(at(5000.0, u) - (2.0 + 5.0)) < 0.01
    assert abs(at(0.0, u) - at(WIND_FREE_ABOVE, u)) < 1e-9
    assert abs(at(-3000.0, v) - at(WIND_FREE_ABOVE, v)) < 1e-9

    # Midday: the diurnal change (+4 m/s) on top of the season profile; halfway between two seasons
    u12, _ = model.wind(160.3, 12.0)
    assert abs(at(5000.0, u12) - at(5000.0, u) - 4.0) < 0.01
    u90, _ = model.wind(90.0, 0.0)
    expect = 1.0 + (2.0 - 1.0)*90.0/160.3 + 5.0
    assert abs(at(5000.0, u90) - expect) < 0.01


def test_synthetic_run_craters():
    """ A run with the main fragment and three 30 g pieces of one F entry arriving still ablating: without
    separation they hit one point and merge into a single crater; with it they make a cluster of a 1.3 m crater
    and three 0.6 m ones some tens of metres away, so a single crater when counting craters of at least 1 m. """

    levels = np.array([0.0])
    line = (140e3, math.radians(45.0), 3389500.0)
    events = [_event(12, 'F', 3, 1.5e5, 3e-3, 0.42, 0.09, 10.0)]

    length = 1.75e5
    a = {'level': np.zeros(4, dtype=np.int16), 'cid': np.array([-1, 12, 12, 12], dtype=np.int16),
        'main': np.array([True, False, False, False]), 'grain': np.zeros(4, dtype=bool),
        'n_grains': np.ones(4, dtype=np.int32), 'mass': np.array([0.33, 0.03, 0.03, 0.03]),
        'velocity': np.full(4, 5000.0), 'zenith': np.full(4, math.radians(47.0)), 'length': np.full(4, length)}
    d = {key: np.array([]) for key in ('cid', 'main', 'grain', 'n_grains', 'mass', 'velocity', 'zenith', 'height',
        'length', 'lowest', 'gamma')}
    p = {'index': 0, 'events': events, 'line': line, 'rho': 2100.0, 'shape_factor': 1.21, 'arrive': a, 'dark': d}
    dark_res = {key: np.zeros((0, 1)) for key in ('vel_ms', 'angle_deg', 'along_m', 'cross_m', 'response_along_m',
        'response_right_m')}

    out = runCraters(p, dark_res, levels, [(0.0, 'collins2022'), (1.5, 'collins2022')], [1, 2, 3],
        map_level=0)

    none = out[(0.0, 'collins2022', 0.5)]
    assert none['n'][0] == 1
    assert abs(none['d_eff'][0] - (craterDiameter(0.33, 5000.0, 43.0, 2100.0, params='collins2022')**3
        + 3*craterDiameter(0.03, 5000.0, 43.0, 2100.0, params='collins2022')**3)**(1/3)) < 1e-9

    sep = out[(1.5, 'collins2022', 0.5)]
    assert sep['n'][0] == 4
    assert 5.0 < sep['d_med'][0] < 200.0
    assert out[(1.5, 'collins2022', 1.0)]['n'][0] == 1
    assert len(out['map']['d']) == 4

    # The offsets of the pieces grow with sqrt(C_S)
    sep2 = runCraters(p, dark_res, levels, [(6.0, 'collins2022')], [1, 2, 3])[(6.0, 'collins2022', 0.5)]
    assert abs(sep2['d_med'][0]/sep['d_med'][0] - 2.0) < 0.05


def _darkRun(index, response=0.0):
    """ The run of test_synthetic_run_craters with a 50 g piece of the F entry ending its ablation 2 km above the
    ground, and its dark flight (landing 900 + index m along; response: its shift for C_S = 1). """

    levels = np.array([0.0])
    line = (140e3, math.radians(45.0), 3389500.0)
    events = [_event(12, 'F', 3, 1.5e5, 3e-3, 0.42, 0.09, 10.0)]
    a = {'level': np.zeros(4, dtype=np.int16), 'cid': np.array([-1, 12, 12, 12], dtype=np.int16),
        'main': np.array([True, False, False, False]), 'grain': np.zeros(4, dtype=bool),
        'n_grains': np.ones(4, dtype=np.int32), 'mass': np.array([0.33, 0.03, 0.03, 0.03]),
        'velocity': np.full(4, 5000.0), 'zenith': np.full(4, math.radians(47.0)), 'length': np.full(4, 1.75e5)}
    d = {'cid': np.array([12], dtype=np.int16), 'main': np.array([False]), 'grain': np.array([False]),
        'n_grains': np.array([1], dtype=np.int32), 'mass': np.array([0.05]), 'velocity': np.array([3000.0]),
        'zenith': np.array([math.radians(47.0)]), 'height': np.array([2000.0]), 'length': np.array([1.72e5]),
        'lowest': np.array([np.nan]), 'gamma': np.array([0.8])}
    p = {'index': index, 'events': events, 'line': line, 'rho': 2100.0, 'shape_factor': 1.21, 'arrive': a, 'dark': d}
    dark_res = {'vel_ms': np.array([[1800.0]]), 'angle_deg': np.array([[60.0]]), 'along_m': np.array([[900.0 + index]]),
        'cross_m': np.array([[4.0]]), 'response_along_m': np.array([[response]]),
        'response_right_m': np.array([[response]])}

    return p, dark_res, levels


def test_dark_shift_between_the_two_hand_overs():
    """ Where the deflection moves the hand-over below a level that the undeflected piece reaches dark, the shift at
    that level is the offset of the ablating crossing (up-and-forward over cos(zenith) along, right across); the
    other levels keep the shift of OpenDarkflight, and the levels above both hand-overs stay without one. """

    azimuth, path_angle = 200.0, 30.0
    cases = {'azimuth_deg': np.array([azimuth]), 'path_angle_deg': np.array([path_angle]),
        'kick_offset_m': np.array([[3.0, -8.0]])}
    lat0, lon0 = np.array([[np.nan, 1e-4, 2e-4, 3e-4]]), np.array([[np.nan, 1e-4, 1e-4, 1e-4]])
    lat1, lon1 = np.array([[np.nan, np.nan, 2.5e-4, 3.6e-4]]), np.array([[np.nan, np.nan, 1.2e-4, 0.9e-4]])
    along, right = darkResponses(cases, {'lat_deg': lat0, 'lon_deg': lon0}, {'lat_deg': lat1, 'lon_deg': lon1})

    assert np.isnan(along[0, 0]) and np.isnan(right[0, 0])
    assert abs(along[0, 1] - (-8.0/math.cos(math.radians(90.0 - path_angle)))) < 1e-9
    assert abs(right[0, 1] - 3.0) < 1e-12
    ref = deflectionResponse(lat0[0, 2:], lon0[0, 2:], lat1[0, 2:], lon1[0, 2:], azimuth)
    assert np.allclose(along[0, 2:], ref[0], rtol=1e-12, atol=0) and np.allclose(right[0, 2:], ref[1], rtol=1e-12,
        atol=0)


def test_craters_need_a_position():
    """ A crater without a position (a dark piece without its shift) stops the run instead of being left out of the
    merging and of the impact site. """

    p, dark_res, levels = _darkRun(0)
    out = runCraters(p, dark_res, levels, [(1.5, 'collins2022')], [1, 2, 3])
    assert out[(1.5, 'collins2022', 0.5)]['n'][0] >= 4

    p, dark_res, levels = _darkRun(0, response=np.nan)
    try:
        runCraters(p, dark_res, levels, [(1.5, 'collins2022')], [1, 2, 3])
        assert False
    except ValueError as e:
        assert 'position' in str(e)


def test_assembly_in_several_processes():
    """ The runs assembled in two processes give what one process gives, in the order of the runs. """

    runs = [_darkRun(index) for index in (5, 6, 7)]
    pieces = [p for p, _, _ in runs]
    dark = {key: np.concatenate([res[key] for _, res, _ in runs]) for key in runs[0][1]}
    levels = runs[0][2]
    combos = [(0.6, 'collins2022'), (1.5, 'collins2022')]

    one = assembleClusters(pieces, dark, levels, 9, combos, map_level=0, n_workers=1)
    two = assembleClusters(pieces, dark, levels, 9, combos, map_level=0, n_workers=2)
    for key in one[0]:
        for q in one[0][key]:
            assert np.array_equal(one[0][key][q], two[0][key][q], equal_nan=True), (key, q)
    assert np.array_equal(one[1], two[1])
    assert all(np.array_equal(a['x'], b['x']) for a, b in zip(one[2], two[2]))

    # The runs differ (their own separation azimuths), so the order is tested
    d_med = one[0][(1.5, 'collins2022', 0.5)]['d_med'][:, 0]
    assert len(set(np.round(d_med, 6))) == 3

    # Each run has its own dark flight: its dark piece lands 900 + index m along the ground from its hand-over
    for p, crater_map in zip(pieces, one[2]):
        x_dark = crater_map['x'][crater_map['dark']]
        assert len(x_dark) == 1
        assert abs(x_dark[0] - groundAlong(p['dark']['length'][0], p['line'], 0.0) - (900.0 + p['index'])) < 1e-6


def _grainRun(events=(), parent_main=True, parent_cid=-1, parent_serial=-1, n_grains=8):
    """ A run with the main fragment and a group of n grains of 20 g arriving still ablating at the ground, released
    at 150 km along the path by a 0.5 kg fragment (the main one by default) where the air density was 1e-3 kg/m^3;
    the grain group is recorded at two levels. """

    levels = np.array([0.0, -1000.0])
    line = (140e3, math.radians(45.0), 3389500.0)
    nan, n = np.nan, 3
    a = {'level': np.array([0, 0, 1], dtype=np.int16), 'cid': np.array([-1, parent_cid, parent_cid], dtype=np.int16),
        'main': np.array([True, False, False]), 'grain': np.array([False, True, True]),
        'n_grains': np.array([1, n_grains, n_grains], dtype=np.int32), 'mass': np.array([0.33, 0.02, 0.02]),
        'velocity': np.full(n, 5000.0), 'zenith': np.full(n, math.radians(47.0)),
        'length': np.array([1.75e5, 1.75e5, 1.765e5]), 'id': np.array([0, 77, 77], dtype=np.int64),
        'birth_length': np.array([nan, 1.5e5, 1.5e5]), 'birth_mass': np.array([nan, 0.025, 0.025]),
        'birth_rho': np.array([nan, 3000.0, 3000.0]), 'birth_air_density': np.array([nan, 1e-3, 1e-3]),
        'birth_parent_main': np.array([False, parent_main, parent_main]),
        'birth_parent_cid': np.array([-1, parent_cid, parent_cid], dtype=np.int16),
        'birth_parent_serial': np.array([-1, parent_serial, parent_serial], dtype=np.int16),
        'birth_parent_mass': np.array([nan, 0.5, 0.5]), 'birth_parent_rho': np.array([nan, 2100.0, 2100.0])}
    d = {key: np.array([]) for key in ('cid', 'main', 'grain', 'n_grains', 'mass', 'velocity', 'zenith', 'height',
        'length', 'lowest', 'gamma', 'id', 'birth_length')}
    p = {'index': 0, 'events': list(events), 'line': line, 'rho': 2100.0, 'shape_factor': 1.21, 'arrive': a,
        'dark': d}
    dark_res = {key: np.zeros((0, len(levels))) for key in ('vel_ms', 'angle_deg', 'along_m', 'cross_m',
        'response_along_m', 'response_right_m')}

    return p, dark_res, levels


def test_grain_separation_follows_collins_equation_9():
    """ Every grain separates from the fragment that released it as Collins et al. (2022), equation 9, gives for the
    pair at the release (the radii of the masses and densities then), taking the share m_parent/(m_parent + m_grain),
    at its own azimuth, the same at every level; the offset grows from the release. """

    p, _, _ = _grainRun()
    own_a, _ = grainSeparations(p, [1, 0, 2026])
    assert own_a[0] is None and own_a[1].shape == (8, 2)

    r_ratio = ((0.5/2100.0)/(0.025/3000.0))**(1/3)
    v_rel = math.sqrt(1.5*r_ratio*1e-3/3000.0)*0.5/0.525
    assert np.allclose(np.hypot(own_a[1][:, 0], own_a[1][:, 1]), v_rel*(1.75e5 - 1.5e5), rtol=1e-12, atol=0)

    # Eight azimuths, the same at the other level (the offsets in proportion to the length since the release)
    phi = np.arctan2(own_a[1][:, 1], own_a[1][:, 0])
    assert len(np.unique(np.round(phi, 9))) == 8
    assert np.allclose(own_a[2], own_a[1]*(1.765e5 - 1.5e5)/(1.75e5 - 1.5e5), rtol=1e-12, atol=0)

    # The grains left in the bins of a fragment without mass left fly on with it
    p0, _, _ = _grainRun()
    p0['arrive']['birth_parent_mass'][1:] = 0.0
    own0 = grainSeparations(p0, [1, 0, 2026])[0]
    assert np.array_equal(own0[1], np.zeros((8, 2)))

    # Another grain group has other azimuths, another run too; the same run again the same ones
    p2, _, _ = _grainRun()
    p2['arrive']['id'][1:] = 78
    assert not np.allclose(grainSeparations(p2, [1, 0, 2026])[0][1], own_a[1])
    assert not np.allclose(grainSeparations(p, [1, 1, 2026])[0][1], own_a[1])
    assert np.array_equal(grainSeparations(p, [1, 0, 2026])[0][1], own_a[1])


def test_grain_takes_the_deflection_of_its_parent_until_its_release():
    """ A grain eroded by the main fragment has the main fragment's recoils from before its release, not those after
    it; a grain of the second new fragment of an F entry has that fragment's separation. """

    events = [_event(3, 'F', 2, 1.0e5, 3e-4, 1.0, 0.2, 5.0), _event(4, 'F', 1, 1.6e5, 1e-3, 0.7, 0.1, 8.0)]
    rng_seed = [1, 0, 2026]
    main_kicks, child_kicks = separationKicks(events, 2100.0, np.random.default_rng(rng_seed))

    p, _, _ = _grainRun(events)
    off_a, _ = pieceDeflections(p, rng_seed)
    recoil = [vec for _, s, vec in main_kicks if s == 1.0e5][0]
    assert np.allclose(off_a[1], recoil*(1.75e5 - 1.0e5), rtol=1e-12, atol=0)

    # The main fragment itself has both recoils
    later = [vec for _, s, vec in main_kicks if s == 1.6e5][0]
    assert np.allclose(off_a[0], recoil*(1.75e5 - 1.0e5) + later*(1.75e5 - 1.6e5), rtol=1e-12, atol=0)

    p, _, _ = _grainRun(events, parent_main=False, parent_cid=3, parent_serial=1)
    off_a, _ = pieceDeflections(p, rng_seed)
    assert np.allclose(off_a[1], child_kicks[(3, 1)][2]*(1.75e5 - 1.0e5), rtol=1e-12, atol=0)
    assert not np.allclose(child_kicks[(3, 1)][2], child_kicks[(3, 0)][2])


def test_grains_of_a_group_make_their_own_craters():
    """ The grains of a group hit the ground at their own places, around the place of the group, at distances that
    grow as sqrt(C_S); without separation they hit one place. """

    module = sys.modules['wmpl.MetSim.PlanetEntryClusters']
    p, dark_res, levels = _grainRun()
    captured = []
    merge = module.mergeCraters

    def _capture(x, y, diam):
        captured.append((np.array(x), np.array(y), np.array(diam)))
        return merge(x, y, diam)

    module.mergeCraters = _capture
    try:
        runCraters(p, dark_res, levels[:1], [(0.0, 'collins2022'), (1.5, 'collins2022'), (6.0, 'collins2022')],
            [1, 0, 2026])
    finally:
        module.mergeCraters = merge

    # The main crater and eight grain craters, for every C_S
    assert [len(c[0]) for c in captured] == [9, 9, 9]
    x0, y0 = captured[0][0][1:], captured[0][1][1:]
    assert np.all(x0 == x0[0]) and np.all(y0 == y0[0])
    d15 = np.hypot(captured[1][0][1:] - x0[0], captured[1][1][1:] - y0[0])
    d60 = np.hypot(captured[2][0][1:] - x0[0], captured[2][1][1:] - y0[0])
    assert np.all(d15 > 1.0) and len(np.unique(np.round(captured[1][0][1:], 6))) == 8
    assert np.allclose(d60, 2.0*d15, rtol=1e-9, atol=0)


def test_dark_grains_land_at_their_own_places():
    """ The grains of a dark group land around the landing of the group, shifted by the combination, by their
    azimuths, of the shifts that an own separation to the right and up-and-forward give (the flights of the basis),
    in proportion to sqrt(C_S); a piece climbing at the hand-over makes neither a crater nor a meteorite. """

    module = sys.modules['wmpl.MetSim.PlanetEntryClusters']
    p, _, levels = _grainRun(n_grains=1)
    nan = np.nan
    p['dark'] = {'cid': np.array([-1], dtype=np.int16), 'main': np.array([False]), 'grain': np.array([True]),
        'n_grains': np.array([6], dtype=np.int32), 'mass': np.array([0.05]), 'velocity': np.array([3000.0]),
        'zenith': np.array([math.radians(50.0)]), 'height': np.array([2000.0]), 'length': np.array([1.72e5]),
        'lowest': np.array([nan]), 'gamma': np.array([0.8]), 'id': np.array([91], dtype=np.int64),
        'birth_length': np.array([1.4e5]), 'birth_mass': np.array([0.06]), 'birth_rho': np.array([3000.0]),
        'birth_air_density': np.array([2e-3]), 'birth_parent_main': np.array([True]),
        'birth_parent_cid': np.array([-1], dtype=np.int16), 'birth_parent_serial': np.array([-1], dtype=np.int16),
        'birth_parent_mass': np.array([0.6]), 'birth_parent_rho': np.array([2100.0])}
    dark_res = {'vel_ms': np.array([[1800.0]]), 'angle_deg': np.array([[60.0]]), 'along_m': np.array([[900.0]]),
        'cross_m': np.array([[4.0]]), 'response_along_m': np.array([[3.0]]), 'response_right_m': np.array([[-2.0]]),
        'own_right_along_m': np.array([[0.5]]), 'own_right_right_m': np.array([[40.0]]),
        'own_up_along_m': np.array([[55.0]]), 'own_up_right_m': np.array([[1.5]]),
        'climbing': np.array([False])}

    _, own_d = grainSeparations(p, [1, 0, 2026])
    tilt = own_d[0][1]
    assert tilt.shape == (6, 2)
    cos_az, sin_az = tilt[:, 0]/np.hypot(tilt[0, 0], tilt[0, 1]), tilt[:, 1]/np.hypot(tilt[0, 0], tilt[0, 1])

    def _craters(res, combos):
        captured = []
        merge = module.mergeCraters

        def _capture(x, y, diam):
            captured.append((np.array(x), np.array(y)))
            return merge(x, y, diam)

        module.mergeCraters = _capture
        try:
            out = runCraters(p, res, levels[:1], combos, [1, 0, 2026])
        finally:
            module.mergeCraters = merge
        return captured, out

    captured, _ = _craters(dark_res, [(0.0, 'collins2022'), (1.5, 'collins2022')])

    # The main crater, the grain arrival, and the six dark grains
    for (x, y), c_s in zip(captured, (0.0, 1.5)):
        x_d, y_d = x[-6:], y[-6:]
        scale = math.sqrt(c_s)
        x_group = groundAlong(1.72e5, p['line'], 0.0) + 900.0 + scale*3.0
        assert np.allclose(x_d, x_group + scale*(cos_az*0.5 + sin_az*55.0), rtol=0, atol=1e-6)
        assert np.allclose(y_d, 4.0 - scale*2.0 + scale*(cos_az*40.0 + sin_az*1.5), rtol=0, atol=1e-6)

    # Climbing at the hand-over: no dark crater, and not a meteorite either (a slow landing would be one)
    climbing = dict(dark_res, climbing=np.array([True]), vel_ms=np.array([[300.0]]))
    captured, out = _craters(climbing, [(1.5, 'collins2022')])
    assert len(captured[0][0]) == 2 and out['n_meteorites'][0] == 0
    slow = dict(dark_res, vel_ms=np.array([[300.0]]))
    assert _craters(slow, [(1.5, 'collins2022')])[1]['n_meteorites'][0] == 6


def test_saved_dark_flights_are_used_only_for_their_cases():
    """ Dark flights saved for other cases are flown again; without a digest (an earlier version) they are used. """

    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, 'flights.npz')
    assert darkFlightsToRun(path, 'abc') == (True, None)

    open(path, 'w').close()
    fly, note = darkFlightsToRun(path, 'abc')
    assert (not fly) and ('earlier' in note)

    with open(path + '.sha256', 'w') as f:
        f.write('abc\n')
    assert darkFlightsToRun(path, 'abc') == (False, None)
    assert darkFlightsToRun(path, 'abc', rerun=True)[0]
    fly, note = darkFlightsToRun(path, 'abd')
    assert fly and ('other cases' in note)


def test_grain_pieces_need_their_birth():
    """ Grain pieces saved without their birth (before MetSim recorded it) stop the run. """

    p, _, _ = _grainRun()
    del p['arrive']['birth_length']
    try:
        pieceDeflections(p, [1, 0, 2026])
        assert False
    except ValueError as e:
        assert 'birth' in str(e)


def test_cases_digest_tells_other_cases():
    """ The digest of the dark flight cases changes with any value or setting, and not otherwise. """

    cases = {'ht_areoid_m': np.array([5000.0, 6000.0]), 'kick_offset_m': np.zeros((2, 2))}
    ref = casesDigest(cases, mode='k_matched', dh=50.0)
    assert casesDigest({key: val.copy() for key, val in cases.items()}, mode='k_matched', dh=50.0) == ref
    other = {key: val.copy() for key, val in cases.items()}
    other['kick_offset_m'][1, 0] = 1e-9
    assert casesDigest(other, mode='k_matched', dh=50.0) != ref
    assert casesDigest(cases, mode='k_matched', dh=10.0) != ref


def test_observed_clusters_summary():
    """ The observed catalogues are summarized per range of effective diameter. """

    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, 'clusters.csv')
    with open(path, 'w') as f:
        f.write("Nr,HiRiseID,UniqueSiteID,Latitude,Longitude,D_eff,N_c,d_med,e,f_L,D_max,Elevation\n")
        for k, (deff, nc, dmed) in enumerate(((1.5, 2, 10.0), (2.5, 3, 30.0), (2.8, 5, 50.0), (8.0, 20, 90.0))):
            f.write("{:d},ESP,1,0,0,{:g},{:d},{:g},,0.5,1.0,0\n".format(k, deff, nc, dmed))

    obs = observedClusters(path, None)
    assert obs['neidhart_deff_0_3']['n_clusters'] == 3
    assert abs(obs['neidhart_deff_0_3']['d_med_m'][2] - 30.0) < 1e-9
    assert abs(obs['neidhart_deff_0_2']['share_two_craters'] - 1.0) < 1e-12
    assert obs['neidhart_deff_0_100']['n_clusters'] == 4



if __name__ == "__main__":

    test_separation_speed_follows_collins_equation_9()
    test_several_fragments_keep_the_momentum()
    test_kick_history_and_displacement()
    test_ground_along_is_the_angle_at_the_centre()
    test_arrival_shift_is_a_line_plane_intersection()
    test_deflected_start_round_trip()
    test_merging_follows_collins_equation_13()
    test_queue_merging_is_the_all_pairs_merging()
    test_coincident_craters_merge_set_by_set_only_when_it_is_the_same()
    test_cluster_properties_definitions()
    test_distant_craters_make_another_site()
    test_wind_direction_convention()
    test_wind_model_surface_height_and_free_atmosphere()
    test_synthetic_run_craters()
    test_dark_shift_between_the_two_hand_overs()
    test_craters_need_a_position()
    test_assembly_in_several_processes()
    test_grain_separation_follows_collins_equation_9()
    test_grain_takes_the_deflection_of_its_parent_until_its_release()
    test_grains_of_a_group_make_their_own_craters()
    test_dark_grains_land_at_their_own_places()
    test_saved_dark_flights_are_used_only_for_their_cases()
    test_grain_pieces_need_their_birth()
    test_cases_digest_tells_other_cases()
    test_observed_clusters_summary()
