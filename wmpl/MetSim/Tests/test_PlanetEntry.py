""" Tests for the orbital encounter, atmosphere and luminous-segment helpers of wmpl.MetSim.PlanetEntry.

Run under pytest, or directly:

    python -m wmpl.MetSim.Tests.test_PlanetEntry
"""

import math
from types import SimpleNamespace

import numpy as np

from wmpl.MetSim.PlanetEntry import encounterSpeedCircular, encounterSpeedOpik, encounterSpeedEnvelope, \
    fitDensityPoly, heightForDensity, luminousSegment, extendAtmosphereDown, areaFractionAbove


def test_circular_encounter_matches_planet_vel():
    """ The reimplementation must reproduce M. Vovk's Planet_Vel.py (values stored in his EN040326 Mars run). """

    v_out, v_in = encounterSpeedCircular(2.92692, 0.70795, math.radians(13.79), math.radians(228.164),
        math.radians(343.8933), 1.524)

    assert abs(v_out/1000 - 18.006272750387385) < 1e-9
    assert abs(v_in/1000 - 17.899116335803484) < 1e-9


def test_circular_encounter_equals_opik_in_the_plane():
    """ For a coplanar orbit the encounter at the radial crossing is at the node, so it is Opik's speed, and the
    inbound and outbound crossings are identical. """

    v_out, v_in = encounterSpeedCircular(2.6, 0.62, 0.0, math.radians(352.0), math.radians(160.0), 1.524)
    v_opik = encounterSpeedOpik(2.6, 0.62, 0.0, 1.524)

    assert abs(v_out - v_opik) < 1e-6
    assert abs(v_in - v_opik) < 1e-6


def test_circular_encounter_refuses_non_crossing_orbit():
    """ Planet_Vel silently clamped such orbits (verbose=False); here it must be an error. """

    try:
        encounterSpeedCircular(1.0, 0.3, math.radians(5.0), math.radians(10.0), math.radians(20.0), 1.524)
    except ValueError:
        return

    assert False, "An orbit with Q = 1.3 AU must not produce a Mars encounter speed"


def test_envelope_reduces_to_opik_for_circular_planet():
    """ With a circular planet orbit the envelope collapses to the Opik speed, for any inclination. """

    for incl_deg in (0.0, 13.8, 147.8):
        env = encounterSpeedEnvelope(2.9, 0.7, math.radians(incl_deg), 1.524, 0.0)
        v_opik = encounterSpeedOpik(2.9, 0.7, math.radians(incl_deg), 1.524)

        assert abs(env['v_inf_min'] - v_opik) < 1e-6
        assert abs(env['v_inf_max'] - v_opik) < 1e-6


def test_envelope_brackets_the_nominal_speed():
    """ The eccentric-orbit envelope must contain the circular-orbit speed. """

    v_opik = encounterSpeedOpik(2.649, 0.6274, math.radians(0.45), 1.523679)
    env = encounterSpeedEnvelope(2.649, 0.6274, math.radians(0.45), 1.523679, 0.0934)

    assert env['v_inf_min'] < v_opik < env['v_inf_max']


def test_atmosphere_helpers_exponential():
    """ An exponential profile is fitted exactly and inverted exactly. """

    ht = np.arange(0, 150001, 5000.0)
    rho = 0.015*np.exp(-ht/11000.0)

    _, fit_info = fitDensityPoly(ht, rho, 144000.0)
    assert fit_info['max_abs_log10'] < 1e-8
    assert fit_info['ht_max_km'] == 145.0

    assert abs(heightForDensity(ht, rho, 0.015*math.exp(-72300.0/11000.0)) - 72300.0) < 1e-6


def test_isothermal_extension_rebuilds_hydrostatic_atmosphere():
    """ Removing the bottom of an isothermal hydrostatic atmosphere and extending it back down must reproduce it. """

    r_gas, molar_mass, g0, temp = 8.314462618, 0.0434, 3.71, 220.0
    scale_ht = r_gas*temp/(molar_mass*g0)

    ht = np.arange(-2000.0, 60001.0, 250.0)
    press = 600.0*np.exp(-ht/scale_ht)
    profile = {'ht': ht, 'rho': press*molar_mass/(r_gas*temp), 'T': np.full_like(ht, temp), 'p': press}

    ht_ext, rho_ext, info = extendAtmosphereDown(profile, -6000.0, g0, free_above=600.0)

    assert info['isothermal']
    assert abs(info['molar_mass_g_mol'] - 43.4) < 1e-9
    assert ht_ext[0] <= -6000.0

    rho_true = 600.0*np.exp(-ht_ext/scale_ht)*molar_mass/(r_gas*temp)
    assert np.max(np.abs(rho_ext/rho_true - 1)) < 1e-9


def test_area_fraction_above():
    """ The fraction of the surface above an elevation follows the cumulative hypsometry, from the datum. """

    hyps = {'elevation_m': np.array([-1000.0, 0.0, 1000.0, 2000.0]) - 500.0,
        'cumulative_fraction': np.array([0.0, 0.4, 0.9, 1.0])}

    assert abs(areaFractionAbove(hyps, -500.0) - 0.6) < 1e-12
    assert abs(areaFractionAbove(hyps, 0.0) - 0.35) < 1e-12
    assert areaFractionAbove(hyps, 5000.0) == 0.0


def test_luminous_segment_end_is_lowest_bright_point():
    """ When the leading fragment hits the ground and the next leading fragment is higher up, the end is the
    lowest point reached while bright, not the last bright time step. """

    results = SimpleNamespace(
        time_arr=np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
        leading_frag_height_arr=np.array([100e3, 60e3, 30e3, 5.0, 3000.0, 2900.0]),
        leading_frag_vel_arr=np.array([15e3, 15e3, 12e3, 4e3, 2.6e3, 2.5e3]),
        abs_magnitude=np.array([2.0, -4.0, -9.0, -3.0, -1.5, 3.0]),
        const=SimpleNamespace(h_kill=0.0, dt=0.005),
        )

    segment = luminousSegment(results, -2.0, -1.0)

    # Begin interpolated between the first two steps: -2 is 4/6 of the way from +2 to -4
    assert abs(segment['begin_ht'] - (100e3 - (4/6)*40e3)) < 1e-6

    # End at the ground impact (5 m), not at the higher fragment that is bright later on
    assert segment['end_ht'] == 5.0
    assert segment['luminous_at_bottom']


if __name__ == "__main__":

    test_circular_encounter_matches_planet_vel()
    test_circular_encounter_equals_opik_in_the_plane()
    test_circular_encounter_refuses_non_crossing_orbit()
    test_envelope_reduces_to_opik_for_circular_planet()
    test_envelope_brackets_the_nominal_speed()
    test_atmosphere_helpers_exponential()
    test_isothermal_extension_rebuilds_hydrostatic_atmosphere()
    test_area_fraction_above()
    test_luminous_segment_end_is_lowest_bright_point()

    print("All PlanetEntry tests passed.")
