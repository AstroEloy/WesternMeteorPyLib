""" Tests of the dark flight hand-over (PlanetEntryDarkFlight, and the pure functions of PlanetEntryDarkFlightODF,
which run without OpenDarkflight). """

from __future__ import print_function, division, absolute_import

import math
import os
import shutil
import tempfile

import numpy as np

from wmpl.MetSim.PlanetEntryDarkFlightODF import matchedDensity, crossingStates, writeProfile, SPHERE_AREA_FACTOR
from wmpl.MetSim.PlanetEntryDarkFlight import gammaAfterEntries, groundFates, summarizeFates, FATES, \
    SURVIVAL_SPEED
from wmpl.MetSim.PlanetEntryMonteCarlo import OUTCOMES
from wmpl.MetSim.PlanetEntryCraters import MIN_CRATER_SPEED


def test_matched_density_gives_the_metsim_drag():
    """ The sphere of the matched density has OpenDarkflight's drag (Gamma pi r^2/m) equal to MetSim's
    (K m^(-1/3)) for any mass. """

    gamma_odf = 0.46
    k_metsim = 0.8*1.21*2100**(-2/3)
    rho = matchedDensity(k_metsim, gamma_odf)

    for mass in (0.01, 0.5, 3.0):
        radius = (3*mass/(4*math.pi*rho))**(1/3)
        drag_odf = gamma_odf*math.pi*radius**2/mass
        drag_metsim = k_metsim*mass**(-1/3)
        assert abs(drag_odf/drag_metsim - 1) < 1e-12

    # MetSim's own drag coefficient with its density is the same body
    assert abs(matchedDensity(0.8*1.21*2100**(-2/3), 0.8*1.21/SPHERE_AREA_FACTOR) - 2100) < 1e-6


def test_crossing_states_interpolate_in_height():
    """ Speeds and angles at the ground elevations are interpolated linearly in height along the falling track;
    elevations above the start or below the end are not crossed. """

    ht = np.array([3000.0, 2000.0, 1000.0, 0.0])
    vel = np.array([2500.0, 2000.0, 1200.0, 800.0])
    angle = np.array([30.0, 32.0, 36.0, 40.0])

    v, a = crossingStates(ht, vel, angle, np.array([3500.0, 2500.0, 1000.0, 250.0, -500.0]))

    assert np.isnan(v[0]) and np.isnan(v[-1])
    assert abs(v[1] - 2250.0) < 1e-9 and abs(a[1] - 31.0) < 1e-9
    assert abs(v[2] - 1200.0) < 1e-9
    assert abs(v[3] - 900.0) < 1e-9 and abs(a[3] - 39.0) < 1e-9


def test_profile_gives_back_the_density():
    """ The profile written for OpenDarkflight holds the pressure that gives back the density of the run at the
    temperature of the profile (rho = p M/(R T)). """

    ht = np.array([-5000.0, 0.0, 10000.0])
    rho = np.array([0.02, 0.015, 0.006])
    temp = np.array([215.0, 210.0, 200.0])
    molar_mass, gas_constant = 0.04334, 8.314462618

    dir_path = tempfile.mkdtemp()
    try:
        path = os.path.join(dir_path, 'profile.txt')
        writeProfile(path, ht, rho, temp, molar_mass, gas_constant)
        table = np.loadtxt(path)
    finally:
        shutil.rmtree(dir_path)

    assert np.allclose(table[:, 0], ht)
    assert np.allclose(table[:, 2], 0) and np.allclose(table[:, 3], 0)
    rho_back = table[:, 4]*100*molar_mass/(gas_constant*(table[:, 1] + 273.15))
    assert np.allclose(rho_back, rho, rtol=1e-6)


def test_gamma_follows_the_performed_entries():
    """ The drag coefficient of the main fragment is changed by the 'A' entries with a gamma, in the Earth order. """

    from types import SimpleNamespace

    entries = [SimpleNamespace(frag_type='A', gamma=0.8), SimpleNamespace(frag_type='EF', gamma=None),
        SimpleNamespace(frag_type='A', gamma=None), SimpleNamespace(frag_type='A', gamma=0.55)]
    const = SimpleNamespace(gamma=1.0, fragmentation_entries=entries)

    assert [gammaAfterEntries(const, n) for n in range(5)] == [1.0, 0.8, 0.8, 0.8, 0.55]


def _fatesData():
    """ Two runs over four ground elevations: the first arrives ablating at the top one and stops ablating above
    the three lower ones; the second leaves the atmosphere. """

    arrives, dark, escaped = (OUTCOMES.index(o) for o in ('arrives', 'dark', 'escaped'))
    data = {
        'state': np.array([[arrives, dark, dark, dark], [escaped]*4], dtype=np.int8),
        'main_velocity_kms': np.array([[3.0, 2.5, 2.5, 2.5], [np.nan]*4]),
        'main_impact_angle_deg': np.array([[40.0, 35.0, 35.0, 35.0], [np.nan]*4]),
        'main_mass_kg': np.array([[0.5, 0.6, 0.6, 0.6], [np.nan]*4]),
        }
    cases = {'mass_kg': np.array([0.6]), 'path_angle_deg': np.array([30.0])}
    dark_out = {'index': np.array([0]), 'vel_ms': np.array([[np.nan, 1600.0, 1000.0, 400.0]]),
        'angle_deg': np.array([[np.nan, 36.0, 37.0, 38.0]]), 'time_s': np.array([[np.nan, 2.0, 5.0, 9.0]]),
        'distance_m': np.array([[np.nan, 3000.0, 6000.0, 9000.0]])}

    return data, cases, dark_out


def test_ground_fates_from_the_landing_speed():
    """ Arrivals still ablating keep the MetSim state; dark flights are classified by their landing speed; the
    craters are computed for impacts of at least 0.5 km/s only. """

    data, cases, dark_out = _fatesData()
    fates = groundFates(data, cases, dark_out, 2100.0)

    assert [FATES[k] for k in fates['fate'][0]] == ['ablating', 'dark_fast', 'dark_crater', 'dark_soft']
    assert [FATES[k] for k in fates['fate'][1]] == ['escaped']*4
    assert fates['speed_ms'][0, 0] == 3000.0 and fates['speed_ms'][0, 1] == 1600.0
    assert fates['mass_kg'][0, 3] == 0.6

    for diam in fates['crater_m'].values():
        assert np.all(np.isfinite(diam[0, :3])) and np.isnan(diam[0, 3])
        assert np.all(np.isnan(diam[1]))

    assert SURVIVAL_SPEED > MIN_CRATER_SPEED


def test_climbing_hand_over_is_not_flown():
    """ A main fragment whose ablation ends while it climbs is not flown: the climbing fate at every lower elevation,
    no speed and no crater (the flight of OpenDarkflight in height diverges there). """

    data, cases, dark_out = _fatesData()
    cases['path_angle_deg'][0] = -0.2
    dark_out['vel_ms'][0, 1:] = [6800.0, 7000.0, 7300.0]
    fates = groundFates(data, cases, dark_out, 2100.0)

    assert [FATES[k] for k in fates['fate'][0]] == ['ablating', 'climbing', 'climbing', 'climbing']
    assert np.all(np.isnan(fates['speed_ms'][0, 1:]))
    for diam in fates['crater_m'].values():
        assert np.all(np.isnan(diam[0, 1:]))
    out = summarizeFates(fates, np.array([0.2, 0.3, 0.1, 0.4]))
    assert abs(out['fates']['climbing']['p'] - 0.8/2) < 1e-12 and out['fates']['crater']['p'] == 0.2/2


def test_fate_probabilities_over_the_surface():
    """ The probabilities average the area of the fates over the runs. """

    data, cases, dark_out = _fatesData()
    fates = groundFates(data, cases, dark_out, 2100.0)
    weights = np.array([0.2, 0.3, 0.1, 0.4])
    out = summarizeFates(fates, weights)

    assert abs(out['fates']['ablating']['p'] - 0.2/2) < 1e-12
    assert abs(out['fates']['dark_fast']['p'] - 0.3/2) < 1e-12
    assert abs(out['fates']['dark_crater']['p'] - 0.1/2) < 1e-12
    assert abs(out['fates']['dark_soft']['p'] - 0.4/2) < 1e-12
    assert abs(out['fates']['escaped']['p'] - 1.0/2) < 1e-12
    assert abs(out['fates']['crater']['p'] - 0.6/2) < 1e-12
    assert abs(sum(out['fates'][f]['p'] for f in FATES) - 1) < 1e-12



if __name__ == "__main__":

    test_matched_density_gives_the_metsim_drag()
    test_crossing_states_interpolate_in_height()
    test_profile_gives_back_the_density()
    test_gamma_follows_the_performed_entries()
    test_ground_fates_from_the_landing_speed()
    test_climbing_hand_over_is_not_flown()
    test_fate_probabilities_over_the_surface()

    print("All PlanetEntryDarkFlight tests passed.")
