""" Tests of the ground and orbital visibility geometry of wmpl.MetSim.PlanetEntryVisibility, against closed-form
spherical geometry.

Run under pytest, or directly:

    python -m wmpl.MetSim.Tests.test_PlanetEntryVisibility
"""

from __future__ import print_function, division, absolute_import

import math
from types import SimpleNamespace

import numpy as np

from wmpl.MetSim.MetSimErosion import heightCurvature
from wmpl.MetSim.PlanetEntry import PLANETS
from wmpl.MetSim.PlanetEntryVisibility import lightSource, trackPoints, groundObservers, peakApparentMagnitude, \
    detectionArea, orbitalView, runVisibility, M_LIMS, MIN_ELEVATION_DEG


RADIUS = PLANETS['Mars']['radius']
SCALE_HEIGHT = 11e3


def _rangeAndElevation(h, theta, radius=RADIUS):
    """ Range (m) and elevation (rad) of a point at height h seen from the ground at a central angle theta from the
    point under it. """

    up = (radius + h)*math.cos(theta) - radius
    across = (radius + h)*math.sin(theta)

    return math.hypot(up, across), math.atan2(up, across)


def _centralAngleAtElevation(h, elevation, radius=RADIUS):
    """ Central angle at which a point at height h is seen at the given elevation (rad). """

    return math.acos(radius*math.cos(elevation)/(radius + h)) - elevation


def _centralAngleAtRange(h, rng, radius=RADIUS):
    """ Central angle at which a point at height h is seen at the given range (m). """

    return math.acos((radius**2 + (radius + h)**2 - rng**2)/(2*radius*(radius + h)))


def _capArea(theta, radius=RADIUS):
    """ Area (km^2) of a spherical cap of central half-angle theta. """

    return 2*math.pi*radius**2*(1 - math.cos(theta))/1e6


def _singlePointRun(h_init, length, mag, zenith=0.0):
    """ A run whose only step brighter than the light source cut is at the given length along the track. """

    lengths = np.array([0.0, 0.5*length, length, length + 10e3])
    heights = np.array([heightCurvature(h_init, zenith, l, RADIUS) for l in lengths])
    mags = np.array([20.0, 20.0, mag, 20.0])

    return SimpleNamespace(time_arr=np.arange(4)*0.1, brightest_length_arr=lengths, brightest_height_arr=heights,
        abs_magnitude=mags, const=SimpleNamespace(dt=0.1))


def test_track_points_follow_the_simulated_heights():
    """ The track of the visibility geometry is the straight line along which the engine computes its heights. """

    h_init = 140e3
    zenith = math.radians(48.0)
    lengths = np.linspace(0.0, 250e3, 51)

    points = trackPoints(lengths, h_init, zenith, RADIUS)
    heights = np.linalg.norm(points, axis=1) - RADIUS
    heights_sim = np.array([heightCurvature(h_init, zenith, l, RADIUS) for l in lengths])

    assert np.max(np.abs(heights - heights_sim)) < 1e-6
    assert np.all(np.diff(points[:, 0]) > 0) and np.all(points[:, 1] == 0)


def test_ground_observers_tile_a_spherical_cap():
    """ The observers are on the surface at their great-circle distance from the centre, azimuth 0 points along
    the track (+x) and 90 deg to its left (+y), and their areas add up to the area of the cap. """

    center = trackPoints(np.array([40e3]), 100e3, math.radians(45.0), RADIUS)[0]
    s_max = 700e3
    pos, area, s, phi = groundObservers(RADIUS, center, s_max=s_max, ds=2.5e3, n_phi=72)

    assert np.max(np.abs(np.linalg.norm(pos, axis=1) - RADIUS)) < 1e-6

    u0 = center/np.linalg.norm(center)
    u = pos/RADIUS
    ang = np.arctan2(np.linalg.norm(np.cross(u, u0), axis=1), u @ u0)
    assert np.max(np.abs(ang*RADIUS - s)) < 1e-3

    ring = s == np.min(s)
    shift = u[ring] - u0
    clear = np.abs(np.cos(phi[ring])) > 0.1
    assert np.all(np.sign(shift[clear, 0]) == np.sign(np.cos(phi[ring][clear])))
    clear = np.abs(np.sin(phi[ring])) > 0.1
    assert np.all(np.sign(shift[clear, 1]) == np.sign(np.sin(phi[ring][clear])))

    assert abs(np.sum(area)/1e6/_capArea(s_max/RADIUS) - 1) < 1e-4


def test_apparent_magnitude_overhead_and_at_the_elevation_limit():
    """ Range, plane-parallel extinction and the minimum elevation, for one light source seen from the ground. """

    h = 35e3
    mag = -10.0
    k_zeniths = [0.0, 1.086, 3.258]
    point = np.array([[0.0, 0.0, RADIUS + h]])
    column = 1 - math.exp(-h/SCALE_HEIGHT)

    theta_lim = _centralAngleAtElevation(h, math.radians(MIN_ELEVATION_DEG))
    thetas = np.array([0.0, 0.3*theta_lim, 0.999*theta_lim, 1.001*theta_lim, 2*theta_lim])
    observers = RADIUS*np.c_[np.sin(thetas), np.zeros_like(thetas), np.cos(thetas)]

    out = peakApparentMagnitude(point, np.array([h]), np.array([mag]), observers, RADIUS, k_zeniths, SCALE_HEIGHT)

    for j, k in enumerate(k_zeniths):

        assert abs(out[j, 0] - (mag + 5*math.log10(h/1e5) + k*column)) < 1e-9

        for i in (1, 2):
            rng, el = _rangeAndElevation(h, thetas[i])
            assert abs(out[j, i] - (mag + 5*math.log10(rng/1e5) + k*column/math.sin(el))) < 1e-9

        assert np.isinf(out[j, 3]) and np.isinf(out[j, 4])


def test_apparent_magnitude_does_not_depend_on_the_chunk_size():
    """ The observers are processed in chunks; the chunk boundaries must not change any value. """

    lengths = np.linspace(0.0, 120e3, 25)
    points = trackPoints(lengths, 140e3, math.radians(48.0), RADIUS)
    heights = np.linalg.norm(points, axis=1) - RADIUS
    mags = np.linspace(0.0, -10.0, len(lengths))
    observers = groundObservers(RADIUS, points[-1], s_max=900e3, ds=10e3, n_phi=24)[0]

    one = peakApparentMagnitude(points, heights, mags, observers, RADIUS, [0.0, 1.086], SCALE_HEIGHT)
    many = peakApparentMagnitude(points, heights, mags, observers, RADIUS, [0.0, 1.086], SCALE_HEIGHT, chunk=7)

    assert np.array_equal(one, many)
    assert np.any(np.isfinite(one)) and np.any(np.isinf(one))


def test_detection_area_counts_the_observers_brighter_than_the_limit():
    """ Cumulative area (km^2) of the observers who see the fireball at or brighter than each limit. """

    peak = np.array([-3.0, 0.0, 2.0, np.inf, 5.0])
    area = np.array([1.0, 2.0, 3.0, 4.0, 5.0])*1e6

    assert np.allclose(detectionArea(peak, area, m_lims=np.array([-5.0, -3.0, 1.0, 2.0, 6.0])),
        [0.0, 1.0, 3.0, 6.0, 11.0])


def test_orbital_view_at_nadir():
    """ Peak magnitude from the range and the dust above the fireball, time brighter than each limit, and the
    angular speed of the horizontal motion. """

    height = 40e3
    source = {'height_all': np.full(20, height), 'mag_all': np.r_[np.zeros(5), np.full(10, -8.0), np.zeros(5)],
        'dt': 0.05}
    k = 1.086
    distance_km = 400.0

    out = orbitalView(source, 30.0, 12e3, distance_km, k, SCALE_HEIGHT)

    rng = distance_km*1000 - height
    extinction = k*math.exp(-height/SCALE_HEIGHT)
    assert abs(out['peak_apparent_mag'] - (-8.0 + 5*math.log10(rng/1e5) + extinction)) < 1e-9

    # The 0 mag steps appear at +2.8 mag: fainter than +2, brighter than +4
    assert 2.0 < 5*math.log10(rng/1e5) + extinction < 4.0
    assert abs(out['duration_brighter_than_+2_s'] - 10*0.05) < 1e-12
    assert abs(out['duration_brighter_than_+4_s'] - 20*0.05) < 1e-12

    assert abs(out['angular_speed_deg_s'] - math.degrees(12e3*math.sin(math.radians(30.0))/rng)) < 1e-12


def test_light_source_cuts_faint_steps_and_keeps_the_peak():
    """ Only finite steps brighter than the cut are kept, subsampled, always with the brightest one. """

    n = 1000
    time_arr = np.arange(n)*0.01
    mag = 12.0 - 22.0*np.exp(-((time_arr - 6.37)/1.5)**2)
    mag[[100, 500]] = np.nan
    lengths = 15e3*time_arr
    heights = np.array([heightCurvature(140e3, 0.8, l, RADIUS) for l in lengths])
    results = SimpleNamespace(time_arr=time_arr, brightest_length_arr=lengths, brightest_height_arr=heights,
        abs_magnitude=mag, const=SimpleNamespace(dt=0.01))

    src = lightSource(results, m_cut=10.0, max_points=50)
    bright = np.isfinite(mag) & (mag <= 10.0)

    assert len(src['mag']) <= 51
    assert np.all(src['mag'] <= 10.0) and np.all(np.isfinite(src['mag']))
    assert np.min(src['mag']) == np.min(mag[bright])
    assert np.all(np.diff(src['time']) > 0)
    assert len(src['mag_all']) == np.sum(bright) and src['dt'] == 0.01

    results.abs_magnitude = np.full(n, 15.0)
    assert lightSource(results) is None


def test_run_visibility_area_and_profile_of_a_point_source():
    """ For one light source on a vertical track the detection area is a spherical cap, bounded by the range at
    a bright limit and by the minimum elevation at a faint one, and the cross-track profile is the magnitude at
    each ground distance. """

    h_init = 100e3
    h = 60e3
    mag = -10.0
    k_zeniths = [0.0, 1.086]
    vis = runVisibility(_singlePointRun(h_init, h_init - h, mag), h_init, 0.0, RADIUS, k_zeniths, SCALE_HEIGHT,
        profile=True)

    ds = 2.5e3
    theta_el = _centralAngleAtElevation(h, math.radians(MIN_ELEVATION_DEG))

    # No extinction, limit -8: the range limit (251 km) binds before the elevation limit
    k_lim = int(np.argmin(np.abs(M_LIMS + 8.0)))
    rng_lim = 1e5*10**((M_LIMS[k_lim] - mag)/5)
    theta_rng = _centralAngleAtRange(h, rng_lim)
    assert theta_rng < theta_el
    assert abs(vis['areas'][0][k_lim]/_capArea(theta_rng) - 1) < 1.5*ds/(theta_rng*RADIUS)

    # Faint limit: the whole cap above the minimum elevation, with and without extinction
    for j in range(len(k_zeniths)):
        assert abs(vis['areas'][j][-1]/_capArea(theta_el) - 1) < 1.5*ds/(theta_el*RADIUS)

    assert np.all(np.diff(vis['areas'], axis=1) >= 0)
    assert np.all(vis['areas'][1] <= vis['areas'][0])

    # Cross-track profile against the closed form
    column = 1 - math.exp(-h/SCALE_HEIGHT)
    for j, k in enumerate(k_zeniths):
        for s_km, m in zip(vis['profile_s_km'], vis['profile_mag'][j]):
            theta = s_km*1000/RADIUS
            rng, el = _rangeAndElevation(h, theta)
            if el < math.radians(MIN_ELEVATION_DEG):
                assert np.isinf(m)
            else:
                assert abs(m - (mag + 5*math.log10(rng/1e5) + k*column/math.sin(el))) < 1e-9


def test_orbital_view_ignores_the_flight_below_the_ground():
    """ From orbit, the fireball is only seen above the ground: the steps below it (a run continued to the lowest
    ground elevation) do not count in the durations. """

    source = {'height_all': np.r_[np.full(10, 40e3), np.full(5, -1000.0)], 'mag_all': np.full(15, -8.0), 'dt': 0.05}

    out = orbitalView(source, 30.0, 12e3, 400.0, 1.086, SCALE_HEIGHT)
    assert abs(out['duration_brighter_than_+2_s'] - 10*0.05) < 1e-12

    out = orbitalView(source, 30.0, 12e3, 400.0, 1.086, SCALE_HEIGHT, ground=-2000.0)
    assert abs(out['duration_brighter_than_+2_s'] - 15*0.05) < 1e-12


def test_detection_area_covers_a_long_grazing_path():
    """ The ground observers reach as far as any light source is seen: two equal sources 1400 km apart on a grazing
    path, each seen over its own cap, give twice the area of one cap at a faint limit. """

    h_init = 250e3
    zenith = math.asin((RADIUS + 100e3)/(RADIUS + h_init))
    length_perigee = (RADIUS + h_init)*math.cos(zenith)

    lengths = np.array([0.0, length_perigee - 700e3, length_perigee, length_perigee + 700e3])
    heights = np.array([heightCurvature(h_init, zenith, l, RADIUS) for l in lengths])
    results = SimpleNamespace(time_arr=np.arange(4)*0.1, brightest_length_arr=lengths, brightest_height_arr=heights,
        abs_magnitude=np.array([20.0, -8.0, 20.0, -8.0]), const=SimpleNamespace(dt=0.1))

    vis = runVisibility(results, h_init, zenith, RADIUS, [0.0], SCALE_HEIGHT)

    theta = _centralAngleAtElevation(heights[1], math.radians(MIN_ELEVATION_DEG))
    points = trackPoints(lengths[[1, 3]], h_init, zenith, RADIUS)
    separation = math.acos(np.dot(points[0], points[1])/np.linalg.norm(points[0])/np.linalg.norm(points[1]))
    assert separation > 2*theta, "The caps of the two sources must not overlap"

    assert abs(vis['areas'][0][-1]/(2*_capArea(theta)) - 1) < 0.03



if __name__ == "__main__":

    test_track_points_follow_the_simulated_heights()
    test_ground_observers_tile_a_spherical_cap()
    test_apparent_magnitude_overhead_and_at_the_elevation_limit()
    test_apparent_magnitude_does_not_depend_on_the_chunk_size()
    test_detection_area_counts_the_observers_brighter_than_the_limit()
    test_orbital_view_at_nadir()
    test_light_source_cuts_faint_steps_and_keeps_the_peak()
    test_run_visibility_area_and_profile_of_a_point_source()
    test_orbital_view_ignores_the_flight_below_the_ground()
    test_detection_area_covers_a_long_grazing_path()

    print("All PlanetEntryVisibility tests passed.")
