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
    assembleClusters, pieceDeflections, grainSeparations, casesDigest, darkFlightsToRun, runBlocks, joinBlocks, \
    runsWithPieces, WIND_FREE_ABOVE, FLIGHTS_SOURCE
from wmpl.MetSim.PlanetEntryClusters import levelParts
from wmpl.MetSim.PlanetEntryClusters import levelsDone, cellWeights, summarizeClusters
from wmpl.MetSim.PlanetEntryClusters import saveBlock, loadBlock, blockMap
from wmpl.MetSim.PlanetEntryMonteCarlo import weightedQuantiles
from wmpl.MetSim.PlanetEntryCratersCy import mergeOverlapping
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
    """ The crater merging by comparing every pair after each merge, once the craters at exactly the same place are one
    crater of their summed volume there. """

    x, y, diam = list(map(float, x)), list(map(float, y)), list(map(float, diam))

    k = 0
    while k < len(diam):
        same = [m for m in range(k + 1, len(diam)) if (x[m] == x[k]) and (y[m] == y[k])]
        if same:
            total = diam[k]**3
            for m in same:
                total = total + diam[m]**3
            diam[k] = total**(1.0/3)
            for m in same[::-1]:
                del x[m], y[m], diam[m]
        k += 1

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


def test_merging_is_the_all_pairs_merging():
    """ The merging (which keeps the closest partner of every crater) gives, bit for bit, the craters of comparing
    every pair after each merge: scattered craters, groups of identical grains at one point (MetSim's grain groups),
    chains, exact ties on a grid, a large crater among small ones, and many craters on top of each other with a large
    one anywhere in the order. """

    rng = np.random.default_rng(11)
    n_merges = 0
    for case in range(600):
        kind = case%6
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
        elif kind == 4:
            n = rng.integers(10, 80)
            x, y = rng.normal(0, 3, n), rng.normal(0, 3, n)
            d = np.concatenate([[rng.uniform(1, 3)], rng.uniform(0.02, 0.3, n - 1)])
        else:
            n = rng.integers(5, 50)
            x, y = rng.normal(0, 0.15, n), rng.normal(0, 0.15, n)
            d = np.exp(rng.normal(np.log(0.2), 0.7, n))
            d[rng.integers(n)] = rng.uniform(1, 3)

        # In any order
        if rng.random() < 0.5:
            order = rng.permutation(len(x))
            x, y, d = np.asarray(x)[order], np.asarray(y)[order], np.asarray(d)[order]

        ref, new = _mergeAllPairs(x, y, d), mergeCraters(x, y, d)
        n_merges += len(x) - len(ref[2])
        for a, b in zip(ref, new):
            assert a.shape == b.shape and np.array_equal(a, b), case

    # Most configurations merge
    assert n_merges > 4000


def test_merging_of_coincident_craters():
    """ Craters at exactly one place, at places a rounding apart, and between other craters: those of comparing every
    pair; the merged crater keeps the place of the first. """

    for x, y, d in (([3.3, 3.3, 3.3, 5.0], [0.0]*4, [0.5]*4),
        ([3.3, 3.3, 3.3, np.nextafter(3.3, 0.0)], [0.0]*4, [0.5]*4),
        ([1.0, 5.0, 1.0, 9.0, 1.0], [0.0]*5, [0.4, 0.6, 0.4, 0.5, 0.4])):
        ref, new = _mergeAllPairs(x, y, d), mergeCraters(x, y, d)
        assert all(np.array_equal(a, b) for a, b in zip(ref, new))
    assert new[0].tolist() == [1.0, 5.0, 9.0]

    # The place of each crater left in the input
    assert mergeOverlapping(x, y, d)[3].tolist() == [0, 1, 3]
    assert mergeOverlapping([2.0], [3.0], [0.5])[3].tolist() == [0] and len(mergeCraters([], [], [])[2]) == 0


def test_merging_limit_and_ties():
    """ Two craters exactly at the limit do not merge, a little closer they do; and of two partners equally close, one
    of them made by a merge, the first in the order is taken. """

    # The limit of two craters of 1 m: 0.75*0.5 + 0.25*1 m
    for dist, n in ((0.625, 2), (np.nextafter(0.625, 0.0), 1), (np.nextafter(0.625, 1.0), 2)):
        assert len(mergeCraters([0.0, dist], [0.0, 0.0], [1.0, 1.0])[2]) == n

    # Two craters of 1 m at -0.55 m merge first, into one as large as the fourth crater, at 0.55 m: the crater in the
    #   middle merges with the first of them in the order, and not with the other after that
    for order in ([0, 1, 2, 3], [3, 0, 1, 2], [1, 3, 0, 2], [0, 3, 1, 2]):
        x = np.array([0.0, -0.55, -0.55, 0.55])[order]
        d = np.array([1.0, 1.0, 1.0, 2.0**(1.0/3)])[order]
        ref, new = _mergeAllPairs(x, np.zeros(4), d), mergeCraters(x, np.zeros(4), d)
        assert len(new[2]) == 2 and all(np.array_equal(a, b) for a, b in zip(ref, new)), order


def test_merging_needs_positions_and_diameters():
    """ A crater without a position or a diameter, or lists of different lengths, stop the merging. """

    for x, y, d in (([0.0, np.nan], [0.0, 0.0], [1.0, 1.0]), ([0.0, 1.0], [0.0, np.inf], [1.0, 1.0]),
        ([0.0, 1.0], [0.0, 0.0], [1.0, 0.0]), ([0.0, 1.0], [0.0, 0.0], [1.0, np.nan]),
        ([0.0, 1.0, 2.0], [0.0, 0.0], [1.0, 1.0])):
        try:
            mergeCraters(x, y, d)
            assert False, (x, y, d)
        except ValueError:
            pass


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


def test_impact_sites_are_the_single_linkage():
    """ The sites are the groups of craters joined by steps of at most link, named after their first crater, whether
    or not the craters are all within link of each other. """

    rng = np.random.default_rng(3)
    n_sites = []
    for case in range(150):
        n = int(rng.integers(1, 30))
        spread = rng.choice([300.0, 1500.0, 6000.0, 20000.0])
        x, y = rng.uniform(0, spread, n), rng.uniform(0, spread, n)

        # A group takes in the craters within link of any of its craters until there is none left
        ref = np.full(n, -1)
        for first in range(n):
            if ref[first] >= 0:
                continue
            ref[first] = first
            grown = True
            while grown:
                near = np.array([np.min(np.hypot(x[ref == first] - x[k], y[ref == first] - y[k])) <= 2000.0
                    for k in range(n)])
                grown = bool(np.any(near & (ref < 0)))
                ref[near] = first
        assert np.array_equal(impactSites(x, y, link=2000.0), ref), case
        n_sites.append(len(np.unique(ref)))

    # One site, and several
    assert min(n_sites) == 1 and max(n_sites) > 5 and sum(n > 1 for n in n_sites) > 40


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
        assert 'position in run 0 at level 0 m' in str(e)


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

    # The runs in two blocks, joined: as in one
    parts = []
    for rows in (slice(0, 1), slice(1, 3)):
        props, n_meteorites, maps = assembleClusters(pieces[rows], {key: val[rows] for key, val in dark.items()},
            levels, 9, combos, map_level=0)
        parts.append({'props': props, 'n_meteorites': n_meteorites, 'maps': maps, 'n_dark': len(pieces[rows]),
            'n_grains': 2, 'n_climbing': 1, 'runs_climbing': 1, 'opendf_path': FLIGHTS_SOURCE if rows.start == 0
            else 'opendf'})
    joined = joinBlocks(parts)
    for key in one[0]:
        for q in one[0][key]:
            assert np.array_equal(one[0][key][q], joined['props'][key][q], equal_nan=True), (key, q)
    assert np.array_equal(one[1], joined['n_meteorites']) and ('maps' not in joined)
    assert [joined[key] for key in ('n_dark', 'n_grains', 'n_climbing', 'runs_climbing')] == [3, 4, 2, 2]
    assert joined['opendf_path'] == 'opendf'
    assert joinBlocks(parts[:1])['opendf_path'] == FLIGHTS_SOURCE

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


def test_runs_without_pieces():
    """ The runs without any piece at any ground elevation, neither ablating nor dark, are told from the others. """

    data = {'n_pieces_arrive': np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0], [2, 0, 0]]),
        'n_pieces_dark': np.array([[0, 0, 0], [0, 0, 0], [3, 0, 0], [0, 1, 0]])}
    assert runsWithPieces(data, np.arange(4)).tolist() == [False, True, True, True]
    assert runsWithPieces(data, np.array([2, 0])).tolist() == [True, False]


def test_runs_in_blocks():
    """ The blocks of runs are consecutive, take all the runs, and have at most the given number of dark pieces, unless
    a run alone has more; one block if all the pieces fit. """

    assert runBlocks([3, 4, 2], max_pieces=100) == [(0, 3)]
    assert runBlocks([3, 4, 2], max_pieces=9) == [(0, 3)]
    assert runBlocks([3, 4, 2, 8, 1, 1], max_pieces=8) == [(0, 2), (2, 3), (3, 4), (4, 6)]
    assert runBlocks([20, 1, 20], max_pieces=8) == [(0, 1), (1, 2), (2, 3)]
    assert runBlocks([0, 0, 0, 5, 0], max_pieces=4) == [(0, 3), (3, 4), (4, 5)]
    assert runBlocks([5], max_pieces=2) == [(0, 1)]

    rng = np.random.default_rng(2)
    n_dark = rng.integers(0, 3000, 500)
    blocks = runBlocks(n_dark, max_pieces=10000)
    assert [b[0] for b in blocks] == [0] + [b[1] for b in blocks[:-1]] and blocks[-1][1] == 500
    sizes = [int(np.sum(n_dark[a:b])) for a, b in blocks]
    assert max(sizes) <= 10000

    # No block could take the next run too
    assert all(size + n_dark[b] > 10000 for size, (_, b) in zip(sizes[:-1], blocks[:-1]))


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


def _everyKindOfPiece():
    """ A run with every kind of piece, at three ground elevations: the main fragment, new fragments of an F entry and
    grains which arrive ablating at some of them, one too slow for a crater, and dark fragments and grains (also a
    grain of a fragment without mass left, one climbing at the hand-over, one whose hand-over is below some of the
    levels, one that had reached a level before, a slow landing). """

    rng = np.random.default_rng(5)
    nan = np.nan
    levels = np.array([-2000.0, 0.0, 2500.0])
    events = [_event(12, 'F', 3, 1.5e5, 3e-3, 0.6, 0.09, 10.0), _event(13, 'EF', 1, 1.6e5, 5e-3, 0.5, 0.1, 11.0)]

    # (entry, main, grain, grains, mass, speed, ID, birth parent (main, entry, serial, mass)), at the levels
    kinds_a = [(-1, True, False, 1, 0.33, 5000.0, 0, None, (0, 1, 2)),
        (12, False, False, 1, 0.03, 4200.0, 1, None, (1, 2)), (12, False, False, 1, 0.03, 4100.0, 2, None, (1, 2)),
        (13, False, False, 1, 0.08, 4600.0, 3, None, (0, 1, 2)),
        (-1, False, True, 5, 0.004, 4400.0, 70, (True, -1, -1, 0.5), (0, 1, 2)),
        (12, False, True, 4, 0.006, 4300.0, 71, (False, 12, 1, 0.04), (1, 2)),
        (13, False, True, 3, 0.002, 450.0, 72, (False, 13, 0, 0.1), (2,)),
        (13, False, True, 2, 0.003, 3900.0, 73, (False, 13, 0, 0.0), (0, 1))]
    rows = [(k, kind) for k in range(3) for kind in kinds_a if k in kind[8]]
    a = {'level': np.array([k for k, _ in rows], dtype=np.int16),
        'length': np.array([1.70e5 + 1800.0*(2 - k) + 10.0*i for i, (k, _) in enumerate(rows)]),
        'zenith': np.radians(47.0 + rng.uniform(-1, 1, len(rows)))}
    kinds_d = [(-1, True, False, 1, 0.5, 2500.0, 10, None), (12, False, False, 1, 0.03, 2500.0, 11, None),
        (12, False, False, 1, 0.03, 2500.0, 12, None), (-1, False, True, 6, 0.02, 2500.0, 80, (True, -1, -1, 0.5)),
        (13, False, True, 4, 0.01, 2500.0, 81, (False, 13, 0, 0.0)), (13, False, False, 1, 0.06, 2500.0, 13, None),
        (12, False, True, 3, 0.01, 2500.0, 82, (False, 12, 2, 0.02)), (13, False, False, 1, 0.05, 2500.0, 14, None),
        (12, False, False, 1, 0.02, 2500.0, 15, None)]
    n_d = len(kinds_d)
    d = {'height': np.array([4000.0, 3000.0, 1000.0, 5000.0, 3500.0, 2600.0, 4100.0, 5200.0, 2700.0]),
        'length': 1.6e5 + 500.0*np.arange(n_d), 'zenith': np.full(n_d, math.radians(48.0)),
        'lowest': np.array([nan, nan, nan, nan, nan, nan, nan, 0.0, nan]), 'gamma': np.full(n_d, 0.8)}
    for group, kinds in ((a, [kind for _, kind in rows]), (d, kinds_d)):
        birth = [kind[7] for kind in kinds]
        group.update({'cid': np.array([kind[0] for kind in kinds], dtype=np.int16),
            'main': np.array([kind[1] for kind in kinds]), 'grain': np.array([kind[2] for kind in kinds]),
            'n_grains': np.array([kind[3] for kind in kinds], dtype=np.int32),
            'mass': np.array([kind[4] for kind in kinds]), 'velocity': np.array([kind[5] for kind in kinds]),
            'id': np.array([kind[6] for kind in kinds], dtype=np.int64),
            'birth_length': np.array([nan if b is None else 1.52e5 for b in birth]),
            'birth_mass': np.array([nan if b is None else 1.2*kind[4] for kind, b in zip(kinds, birth)]),
            'birth_rho': np.array([nan if b is None else 3000.0 for b in birth]),
            'birth_air_density': np.array([nan if b is None else 4e-3 for b in birth]),
            'birth_parent_main': np.array([b is not None and b[0] for b in birth]),
            'birth_parent_cid': np.array([-1 if b is None else b[1] for b in birth], dtype=np.int16),
            'birth_parent_serial': np.array([-1 if b is None else b[2] for b in birth], dtype=np.int16),
            'birth_parent_mass': np.array([nan if b is None else b[3] for b in birth]),
            'birth_parent_rho': np.array([nan if b is None else 2100.0 for b in birth])})
    p = {'index': 4, 'events': events, 'line': (140e3, math.radians(45.0), 3389500.0), 'rho': 2100.0,
        'shape_factor': 1.21, 'arrive': a, 'dark': d}

    # Flights: not a number above the hand-overs; the own separations only of the grains
    dark_res = {key: rng.uniform(low, high, (n_d, 3)) for key, low, high in (('vel_ms', 600.0, 2400.0),
        ('angle_deg', 20.0, 70.0), ('along_m', 100.0, 9000.0), ('cross_m', -50.0, 50.0),
        ('response_along_m', -30.0, 30.0), ('response_right_m', -30.0, 30.0), ('own_right_along_m', -2.0, 2.0),
        ('own_right_right_m', 20.0, 60.0), ('own_up_along_m', 20.0, 60.0), ('own_up_right_m', -2.0, 2.0))}
    dark_res['vel_ms'][5] = 300.0
    above = d['height'][:, None] <= levels[None, :]
    for key, val in dark_res.items():
        val[above] = nan
        if key.startswith('own_'):
            val[~d['grain']] = nan
    dark_res['climbing'] = np.array([False]*8 + [True])

    return p, dark_res, levels


def _cratersOneByOne(p, dark_res, levels, k, c_s, soil, rng_seed):
    """ The craters of a ground elevation, piece by piece and grain by grain: (x, y, D, dark flight or not), and the
    number of pieces landing below 0.5 km/s. """

    off_a, _ = pieceDeflections(p, rng_seed)
    own_a, own_d = grainSeparations(p, rng_seed)
    a, d, line, level, scale = p['arrive'], p['dark'], p['line'], levels[k], math.sqrt(c_s)
    out, n_slow = [], 0

    dia_a = craterDiameter(a['mass'], a['velocity'], 90 - np.degrees(a['zenith']), p['rho'], params=soil)
    for r in np.nonzero(a['level'] == k)[0]:
        dia = dia_a[r]
        if not np.isfinite(dia):
            continue
        x, y = arrivalPosition(a['length'][r], a['zenith'][r], level, line, scale*off_a[r])
        for g in range(a['n_grains'][r]):
            own = np.zeros(2) if own_a[r] is None else own_a[r][g]
            out.append((x + scale*own[1]/math.cos(a['zenith'][r]), y + scale*own[0], dia, False))

    for r in range(len(d['mass'])):
        if (d['height'][r] <= level) or (np.isfinite(d['lowest'][r]) and (d['lowest'][r] <= level)) \
                or dark_res['climbing'][r]:
            continue
        n_slow += d['n_grains'][r] if dark_res['vel_ms'][r, k] < 500.0 else 0
        dia = craterDiameter(np.full(len(levels), d['mass'][r]), dark_res['vel_ms'][r], dark_res['angle_deg'][r],
            p['rho'], params=soil)[k]
        if not np.isfinite(dia):
            continue
        x, y = darkPosition(d['length'][r], level, line, dark_res['along_m'][r, k], dark_res['cross_m'][r, k],
            dark_res['response_along_m'][r, k], dark_res['response_right_m'][r, k], scale)
        for g in range(d['n_grains'][r]):
            along = right = 0.0
            if own_d[r] is not None:
                tilt = own_d[r][1][g]
                size = math.hypot(*own_d[r][1][0])
                if size > 0:
                    cos_az, sin_az = tilt[0]/size, tilt[1]/size
                    along = cos_az*dark_res['own_right_along_m'][r, k] + sin_az*dark_res['own_up_along_m'][r, k]
                    right = cos_az*dark_res['own_right_right_m'][r, k] + sin_az*dark_res['own_up_right_m'][r, k]
            out.append((x + scale*along, y + scale*right, dia, True))

    return [np.array(v) for v in zip(*out)], n_slow


def test_craters_of_every_kind_of_piece():
    """ The craters of a run, all at once, are those of its pieces and grains one by one, in the same order, at every
    ground elevation, separation and soil: their places, diameters, properties, the map, and the meteorites. """

    module = sys.modules['wmpl.MetSim.PlanetEntryClusters']
    p, dark_res, levels = _everyKindOfPiece()
    rng_seed = [9, 4, 2026]
    combos = [(0.0, 'collins2022'), (1.5, 'collins2022'), (1.5, 'williams2014')]

    captured = []
    merge = module.mergeCraters

    def _capture(x, y, diam):
        captured.append((np.array(x), np.array(y), np.array(diam)))
        return merge(x, y, diam)

    module.mergeCraters = _capture
    try:
        out = runCraters(p, dark_res, levels, combos, rng_seed, map_level=1)
    finally:
        module.mergeCraters = merge

    n_craters = []
    for k in range(len(levels)):
        for j, (c_s, soil) in enumerate(combos):
            (x, y, dia, dark), n_slow = _cratersOneByOne(p, dark_res, levels, k, c_s, soil, rng_seed)
            got = captured[len(combos)*k + j]
            assert all(np.array_equal(u, v) for u, v in zip(got, (x, y, dia))), (k, c_s, soil)
            n_craters.append(len(x))
            for md in (1.0, 0.5):
                ref = clusterProperties(*_mergeAllPairs(x, y, dia), min_diam=md)
                for q, val in ref.items():
                    assert np.array_equal(out[(c_s, soil, md)][q][k], val, equal_nan=True), (k, c_s, soil, md, q)
            if (k == 1) and (c_s, soil) == (1.5, 'collins2022'):
                for key, val in zip(('x', 'y', 'd', 'dark'), (x, y, dia, dark)):
                    assert np.array_equal(out['map'][key], val), key
        assert out['n_meteorites'][k] == n_slow

    # Arrivals 9, 15 and 13 (the slow grains make none) and dark craters 17, 16 and 15 (one at -2 km of the piece that
    #   had reached 0 km, none of the climbing one nor of the slow landing, the meteorite)
    assert n_craters == [26, 26, 26, 31, 31, 31, 28, 28, 28] and out['n_meteorites'].tolist() == [1, 1, 1]


def test_levels_of_a_run_shared_among_processes():
    """ With fewer runs than twice the processes, the levels of each run are split among tasks, every n-th level in
    one (at most one task per level), and the runs assembled from these parts are those done whole: the properties,
    the meteorites and the map at its level. """

    assert levelParts(6, 120, 3) == [None] and levelParts(1, 120, 1) == [None]
    parts = levelParts(1, 120, 3)
    assert [part.tolist() for part in parts] == [list(range(c, 120, 6)) for c in range(6)]
    assert len(levelParts(5, 120, 3)) == 2 and len(levelParts(2, 120, 3)) == 3
    assert [part.tolist() for part in levelParts(1, 4, 3)] == [[0], [1], [2], [3]]

    p, dark_res, levels = _everyKindOfPiece()
    combos = [(0.0, 'collins2022'), (1.5, 'collins2022'), (1.5, 'williams2014')]
    whole = assembleClusters([p], dark_res, levels, 9, combos, map_level=1, n_workers=1)
    shared = assembleClusters([p], dark_res, levels, 9, combos, map_level=1, n_workers=3)
    for key in whole[0]:
        for q in whole[0][key]:
            assert np.array_equal(whole[0][key][q], shared[0][key][q], equal_nan=True), (key, q)
    assert np.array_equal(whole[1], shared[1]) and whole[1].tolist() == [[1, 1, 1]]
    assert all(np.array_equal(whole[2][0][key], shared[2][0][key]) for key in ('x', 'y', 'd', 'dark'))

    # Every level was done (the arrivals make craters at all of them), and a part does only its own
    assert np.all(np.isfinite(shared[0][(1.5, 'collins2022', 0.5)]['d_max']))
    part = runCraters(p, dark_res, levels, combos, [9, 4, 2026], map_level=1, level_index=np.array([1]))
    d_max = part[(1.5, 'collins2022', 0.5)]['d_max']
    assert np.isnan(d_max[0]) and np.isfinite(d_max[1]) and np.isnan(d_max[2])
    assert part['n_meteorites'].tolist() == [0, 1, 0] and part['map'] is not None


def test_highest_ground_done_in_one_run_in_k():
    """ With a height, the ground above it (not at it) is done only in the runs whose index is a multiple of K, and
    each elevation weighs its area over the share of the runs done there: its mean over the runs is its area. Ground
    of the surface done in no run is an error. """

    levels = np.array([-1000.0, 0.0, 8000.0, 9000.0, 12000.0])
    index = np.arange(20, 27)
    assert np.all(levelsDone(index, levels))
    done = levelsDone(index, levels, high_above=8000.0, high_every=3)
    assert np.all(done[:, :3]) and done[:, 3:].tolist() == [[i in (21, 24)]*2 for i in index]

    w = np.array([0.3, 0.4, 0.2, 0.06, 0.04])
    cell = cellWeights(done, w)
    assert np.allclose(np.mean(cell, axis=0), w, rtol=1e-14, atol=0)
    assert np.all(cell[~done] == 0) and np.allclose(cell[done[:, 3], 3], 0.06*7/2, rtol=1e-14, atol=0)
    assert np.array_equal(cellWeights(np.ones((7, 5), dtype=bool), w), np.tile(w, (7, 1)))

    # Ground without area may be done in no run
    cellWeights(levelsDone([1, 2], levels, high_above=8000.0, high_every=3), [0.5, 0.5, 0.0, 0.0, 0.0])
    try:
        cellWeights(levelsDone([1, 2], levels, high_above=8000.0, high_every=3), w)
        assert False
    except ValueError:
        pass


def _keyOf(key):
    """ Key of a combination (C_S, soil, smallest crater) in the summary. """

    return '{:g}|{:s}|{:g}'.format(*key)


def _summaryProps(rng, n_runs, n_levels, k):
    """ Cluster properties of a combination for runs that, from the level k up, repeat those of every third run (which
    the runs done there in one in three stand for). """

    n = rng.integers(0, 4, (n_runs, n_levels)).astype(np.float64)
    pr = {'n': n, 'n_sites': np.minimum(n, rng.integers(1, 3, n.shape)), 'd_max': np.where(n >= 1, rng.uniform(1, 9,
        n.shape), np.nan), 'd_med': np.where(n >= 2, rng.uniform(5, 500, n.shape), np.nan),
        'n_small': rng.integers(0, 50, n.shape).astype(np.float64), 'mass_small_kg': rng.uniform(0, 2, n.shape)}
    pr['d_eff'], pr['f_l'] = 1.1*pr['d_max'], np.where(n >= 1, 1.0/np.maximum(n, 1), np.nan)
    n_meteorites = rng.integers(0, 3, (n_runs, n_levels))
    for arr in list(pr.values()) + [n_meteorites]:
        arr[:, k:] = np.repeat(arr[::3, k:], 3, axis=0)

    return pr, n_meteorites


def test_summary_of_the_highest_ground_done_in_one_run_in_k():
    """ The outcomes with the highest ground done in one run in three are those of all the runs done everywhere if
    the others repeat them there, and the distributions are weighted by the share of the runs done; an outcome
    certain everywhere has no standard error (the runs done at the highest ground have larger sums over the surface,
    but all alike), and with every ground done in every run the error is the scatter of the runs. """

    rng = np.random.default_rng(12)
    levels = np.array([-1000.0, 0.0, 3000.0, 9000.0, 12000.0])
    w = np.array([0.3, 0.4, 0.2, 0.06, 0.04])
    key = (1.5, 'collins2022', 0.5)
    full, n_met_full = _summaryProps(rng, 12, 5, 3)
    done = levelsDone(np.arange(12), levels, high_above=8000.0, high_every=3)
    some = {q: np.where(done, arr, np.nan) for q, arr in full.items()}
    n_met_some = np.where(done, n_met_full, 0)

    ref = summarizeClusters({key: full}, n_met_full, w)
    out = summarizeClusters({key: some}, n_met_some, cellWeights(done, w))
    c_ref, c_out = ref['combos'][_keyOf(key)], out['combos'][_keyOf(key)]
    for name in ('none', 'single', 'cluster', 'several_sites'):
        assert abs(c_out[name]['p'] - c_ref[name]['p']) < 1e-14, name
    assert abs(sum(c_out[name]['p'] for name in ('none', 'single', 'cluster')) - 1.0) < 1e-14
    for name in ('small_craters_left_out', 'small_craters_mass_kg'):
        assert np.isclose(c_out[name], c_ref[name], rtol=1e-14, atol=0), name
    assert abs(out['meteorites']['at_least_one']['p'] - ref['meteorites']['at_least_one']['p']) < 1e-14

    cell = cellWeights(done, w)
    cluster = np.nan_to_num(some['n']) >= 2
    assert c_out['cluster_d_med_m'] == weightedQuantiles(some['d_med'][cluster], cell[cluster], out['quantiles'])
    assert c_out['cluster_d_med_m'] != weightedQuantiles(some['d_med'][cluster], np.tile(w, (12, 1))[cluster],
        out['quantiles'])

    certain = summarizeClusters({key: dict(some, n=np.where(done, 3.0, np.nan))}, n_met_some, cell)
    assert abs(certain['combos'][_keyOf(key)]['cluster']['p'] - 1.0) < 1e-14
    assert certain['combos'][_keyOf(key)]['cluster']['se'] == 0.0

    per_run = (np.nan_to_num(full['n']) >= 2).astype(np.float64).dot(w)
    assert np.isclose(c_ref['cluster']['se'], np.std(per_run, ddof=1)/math.sqrt(12), rtol=1e-12, atol=0)


def _threeRunsOfEveryKind():
    """ Three runs of _everyKindOfPiece (indices 4 to 6, so with their own separation azimuths), their dark flights
    one after the other, and the levels. """

    pieces, darks = [], []
    for index in (4, 5, 6):
        p, dark_res, levels = _everyKindOfPiece()
        p['index'] = index
        pieces.append(p)
        darks.append(dark_res)

    return pieces, {key: np.concatenate([res[key] for res in darks]) for key in darks[0]}, levels


def test_assembly_of_the_levels_done():
    """ The runs done at some ground elevations only: not a number and no meteorites at the others (no map if its
    level is not done), and at theirs what the runs done everywhere give, in the order of the runs, in one process
    or several (the runs done at the most elevations first, the levels shared among the tasks). """

    pieces, dark, levels = _threeRunsOfEveryKind()
    combos = [(0.0, 'collins2022'), (1.5, 'collins2022')]
    done = np.array([[True, True, False], [True, True, True], [False, False, True]])

    full = assembleClusters(pieces, dark, levels, 9, combos, map_level=1, n_workers=1)
    assert len(set(np.round(full[0][(1.5, 'collins2022', 0.5)]['d_med'][:, 2], 6))) == 3
    for n_workers in (1, 3):
        props, n_meteorites, maps = assembleClusters(pieces, dark, levels, 9, combos, map_level=1,
            n_workers=n_workers, done=done)
        for key in full[0]:
            for q in full[0][key]:
                assert np.array_equal(props[key][q][done], full[0][key][q][done], equal_nan=True), (key, q)
                assert np.all(np.isnan(props[key][q][~done])), (key, q)
        assert np.array_equal(n_meteorites[done], full[1][done]) and np.all(n_meteorites[~done] == 0)
        assert np.all(full[1] == 1)
        assert all(np.array_equal(maps[j][q], full[2][j][q]) for j in (0, 1) for q in ('x', 'y', 'd', 'dark'))
        assert maps[2] is None


def test_saved_block_of_runs():
    """ The results of a block of runs saved and read back: the same properties (of every combination, C_S of 0.13
    too), meteorites and counts, and the crater map of each run (none where its level was not done, also before
    others); nothing if not saved, or saved from something else. """

    pieces, dark, levels = _threeRunsOfEveryKind()
    done = np.array([[True, False, True], [True, True, True], [False, True, False]])
    props, n_meteorites, maps = assembleClusters(pieces, dark, levels, 9, [(0.13, 'collins2022'), (1.5, 'collins2022'),
        (1.5, 'kite2014')], map_level=1, done=done)
    assert (maps[0] is None) and (len(maps[1]['d']) > 1) and (len(maps[2]['d']) > 1)
    part = {'props': props, 'n_meteorites': n_meteorites, 'maps': maps, 'n_dark': 27, 'n_grains': 9, 'n_climbing': 3,
        'runs_climbing': 2, 'opendf_path': 'opendf'}

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'craters.npz')
        assert loadBlock(path, 'one') is None
        saveBlock(path, part, 'one')
        assert loadBlock(path, 'two') is None

        saved = loadBlock(path, 'one')
        assert set(saved['props']) == set(props) and (0.13, 'collins2022', 0.5) in saved['props']
        for key in props:
            assert set(saved['props'][key]) == set(props[key])
            for q in props[key]:
                assert np.array_equal(saved['props'][key][q], props[key][q], equal_nan=True), (key, q)
        assert np.array_equal(saved['n_meteorites'], n_meteorites) and ('maps' not in saved)
        assert [saved[key] for key in ('n_dark', 'n_grains', 'n_climbing', 'runs_climbing', 'opendf_path')] \
            == [27, 9, 3, 2, 'opendf']

        assert blockMap(path, 0) is None
        for j in (1, 2):
            crater_map = blockMap(path, j)
            assert all(np.array_equal(crater_map[q], maps[j][q]) and (crater_map[q].dtype == maps[j][q].dtype)
                for q in ('x', 'y', 'd', 'dark')), j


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
    test_merging_is_the_all_pairs_merging()
    test_merging_of_coincident_craters()
    test_merging_limit_and_ties()
    test_merging_needs_positions_and_diameters()
    test_cluster_properties_definitions()
    test_distant_craters_make_another_site()
    test_impact_sites_are_the_single_linkage()
    test_wind_direction_convention()
    test_wind_model_surface_height_and_free_atmosphere()
    test_synthetic_run_craters()
    test_dark_shift_between_the_two_hand_overs()
    test_craters_need_a_position()
    test_assembly_in_several_processes()
    test_runs_without_pieces()
    test_runs_in_blocks()
    test_grain_separation_follows_collins_equation_9()
    test_grain_takes_the_deflection_of_its_parent_until_its_release()
    test_grains_of_a_group_make_their_own_craters()
    test_dark_grains_land_at_their_own_places()
    test_craters_of_every_kind_of_piece()
    test_levels_of_a_run_shared_among_processes()
    test_highest_ground_done_in_one_run_in_k()
    test_summary_of_the_highest_ground_done_in_one_run_in_k()
    test_assembly_of_the_levels_done()
    test_saved_block_of_runs()
    test_saved_dark_flights_are_used_only_for_their_cases()
    test_grain_pieces_need_their_birth()
    test_cases_digest_tells_other_cases()
    test_observed_clusters_summary()
