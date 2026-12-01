""" Tests of PlanetEntryDarkFlightFast, the port of the dark flight of OpenDarkflight on Mars to C: it reproduces the
flights of OpenDarkflight (two cases flown with its planets branch, bdbc863, through PlanetEntryDarkFlightODF: a 4 g
grain and a 0.35 kg fragment, k_matched, in an exponential atmosphere with a temperature gradient and a turning wind,
from different places and azimuths), and it does not fly a case that climbs at the start or starts above the top of
the profile.

Run under pytest, or directly:

    python -m wmpl.MetSim.Tests.test_PlanetEntryDarkFlightFast
"""

from __future__ import print_function, division, absolute_import

import numpy as np

from wmpl.MetSim.PlanetEntryDarkFlightFast import flyCasesFast


NAN = np.nan

# The flights of OpenDarkflight at the levels 12, 6, 1 and -4 km
ODF = {
    'vel_ms': [[649.9523170621203, 154.91968655633355, 123.48626783894271, 103.17647730148707],
        [NAN, 1430.7973363475423, 514.2711266478709, 235.811688211758]],
    'angle_deg': [[35.902030218692445, 56.26974852696027, 78.41137887716812, 86.38642636665881],
        [NAN, 12.823803590490002, 18.621104448558228, 37.7183968586729]],
    'time_s': [[8.290049802007493, 42.23631413770215, 82.02314085379936, 126.58923174088542],
        [NAN, 7.572546904104816, 30.556387775267755, 64.50718067768192]],
    'along_m': [[8497.725658805257, 15125.421763665705, 17104.24009490402, 17530.737535206114],
        [NAN, 13712.494163787196, 32657.584797308802, 42906.6154349695]],
    'cross_m': [[18.623896521293627, 191.36598409915936, 453.71791643526916, 787.2954288023827],
        [NAN, -11.428127309999958, -120.57561189728087, -353.45517175434725]],
    'lat_deg': [[0.07163562524344111, 0.12990411988776085, 0.15040312842542639, 0.1588745260771478],
        [NAN, -0.11504613166025675, -0.2730820758755327, -0.35615142805509564]],
    'lon_deg': [[-0.1234521110872139, -0.21856626592439443, -0.24523301237077264, -0.2486503690040472],
        [NAN, 0.19989868427536958, 0.4773190432837747, 0.62908202363866]],
    }
ODF_DENSITY = [1306.4177731067323, 2597.358559845701]
ODF_STEPS = [442, 262]

# The same cases started at 18013.7 and 9026.3 m, so that the levels fall between the integration points
ODF_UNALIGNED = {
    'vel_ms': [[648.5024490575466, 154.8874187124956, 123.48911110572551, 103.17690058436905],
        [NAN, 1425.4389310395516, 513.0929717849835, 235.7328480646361]],
    'angle_deg': [[35.90719493709439, 56.298573080806065, 78.42035382256786, 86.3867226530539],
        [NAN, 12.834281237925685, 18.656913595367094, 37.76014153973798]],
    'time_s': [[8.318356418850167, 42.291938883779146, 82.07442010934484, 126.63951682256642],
        [NAN, 7.650981330107089, 30.67242570350854, 64.61229527393101]],
    'along_m': [[8516.793081837359, 15139.946447301507, 17116.8465998996, 17542.910457179925],
        [NAN, 13828.263222474454, 32746.149654967656, 42975.07554465841]],
    'cross_m': [[18.702138315716386, 191.58287315031657, 453.89757348055105, 787.4625931243277],
        [NAN, -11.614164186445315, -121.08758150528138, -353.9273292168349]],
    'lat_deg': [[0.07179674651939004, 0.13002903339801272, 0.15051133496065464, 0.15897888960822415],
        [NAN, -0.11601733502985824, -0.2738192317200161, -0.3567195021167705]],
    'lon_deg': [[-0.12372855936340862, -0.21877534283333333, -0.245414410478847, -0.2488255357765113],
        [NAN, 0.20158715696363544, 0.4786132028628074, 0.6300820240714465]],
    }



def _cases():
    """ The two cases of the fixture, in the input format of PlanetEntryDarkFlightODF. """

    ht = np.arange(-8000.0, 60001.0, 4000.0)
    return {
        'index': np.array([0, 1]), 'ht_areoid_m': np.array([18000.0, 9000.0]), 'vel_ms': np.array([2500.0, 2400.0]),
        'path_angle_deg': np.array([35.0, 12.0]), 'mass_kg': np.array([0.004, 0.35]),
        'k_metsim': np.array([0.8*1.21*3000.0**(-2/3), 0.55*1.21*3400.0**(-2/3)]),
        'density_kgm3': np.array([3000.0, 3400.0]), 'azimuth_deg': np.array([120.0, 300.0]),
        'lat_deg': np.array([0.0, 0.0002]), 'lon_deg': np.array([0.0, -0.0001]), 'case_run': np.array([0, 0]),
        'levels_areoid_m': np.array([12000.0, 6000.0, 1000.0, -4000.0]), 'atm_ht_areoid_m': ht,
        'log10_rho': np.log10(0.02*np.exp(-(ht + 1500.0)/11000.0))[None, :],
        'temp_K': 210.0 - 1.2e-3*(ht + 8000.0), 'wind_ht_areoid_m': np.array([-8000.0, 0.0, 20000.0, 60000.0]),
        'wind_u_ms': np.array([[3.0, 8.0, -15.0, 30.0]]), 'wind_v_ms': np.array([[-2.0, 5.0, 12.0, -20.0]])}


def test_flights_are_those_of_opendarkflight():
    """ The port gives the flights of OpenDarkflight to the rounding: speeds, angles, times, distances along and
    across, latitudes and longitudes at every level (on integration points and between them), the matched densities
    and the numbers of steps. """

    out = flyCasesFast(_cases(), mode='k_matched', dh=50.0)

    for key, expected in ODF.items():
        expected = np.array(expected)
        assert np.array_equal(np.isnan(out[key]), np.isnan(expected)), key
        ok = np.isfinite(expected)
        assert np.allclose(out[key][ok], expected[ok], rtol=1e-12, atol=0), key
    assert np.allclose(out['density_kgm3'], ODF_DENSITY, rtol=1e-12, atol=0)
    assert out['n_steps'].tolist() == ODF_STEPS
    assert not np.any(out['climbing']) and not np.any(out['above_top'])

    # The matched density gives MetSim's drag at the start
    assert np.allclose(out['decel_ratio0'], 1.0, rtol=1e-9, atol=0)

    # Levels between the integration points: interpolated in height as OpenDarkflight's track
    cases = _cases()
    cases['ht_areoid_m'] = np.array([18013.7, 9026.3])
    out = flyCasesFast(cases, mode='k_matched', dh=50.0)
    for key, expected in ODF_UNALIGNED.items():
        expected = np.array(expected)
        ok = np.isfinite(expected)
        assert np.array_equal(np.isnan(out[key]), ~ok), key
        assert np.allclose(out[key][ok], expected[ok], rtol=1e-12, atol=0), key


def test_flights_in_several_processes():
    """ Flown in blocks in several processes, the cases give the same flights in their order. """

    cases = _cases()
    many = {key: (np.tile(val, 150) if key in ('index', 'ht_areoid_m', 'vel_ms', 'path_angle_deg', 'mass_kg',
        'k_metsim', 'density_kgm3', 'azimuth_deg', 'lat_deg', 'lon_deg', 'case_run') else val)
        for key, val in cases.items()}
    many['ht_areoid_m'] = many['ht_areoid_m'] + np.repeat(np.arange(150)*7.0, 2)
    one = flyCasesFast(many, mode='k_matched', dh=50.0, nproc=1)
    two = flyCasesFast(many, mode='k_matched', dh=50.0, nproc=2)
    for key in ('vel_ms', 'along_m', 'cross_m', 'density_kgm3', 'n_steps'):
        assert np.array_equal(one[key], two[key], equal_nan=True), key


def test_climbing_and_too_high_starts_are_not_flown():
    """ A case climbing at the start (the integration in height diverges) and one above the top of the profile are
    flagged and not flown; the others are flown as alone. """

    cases = _cases()
    cases['path_angle_deg'] = np.array([-0.3, 12.0])
    out = flyCasesFast(cases, mode='k_matched', dh=50.0)
    assert out['climbing'].tolist() == [True, False] and np.all(np.isnan(out['vel_ms'][0]))
    assert np.allclose(out['vel_ms'][1, 1:], np.array(ODF['vel_ms'])[1, 1:], rtol=1e-12, atol=0)

    cases = _cases()
    cases['ht_areoid_m'] = np.array([70000.0, 9000.0])
    out = flyCasesFast(cases, mode='k_matched', dh=50.0)
    assert out['above_top'].tolist() == [True, False] and np.all(np.isnan(out['vel_ms'][0]))



if __name__ == "__main__":

    test_flights_are_those_of_opendarkflight()
    test_flights_in_several_processes()
    test_climbing_and_too_high_starts_are_not_flown()
