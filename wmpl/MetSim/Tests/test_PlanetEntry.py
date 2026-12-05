""" Tests for the orbital encounter, atmosphere and luminous-segment helpers of wmpl.MetSim.PlanetEntry.

Run under pytest, or directly:

    python -m wmpl.MetSim.Tests.test_PlanetEntry
"""

import math
from types import SimpleNamespace

import numpy as np

from wmpl.MetSim.PlanetEntry import encounterSpeedCircular, encounterSpeedOpik, encounterSpeedEnvelope, \
    fitDensityPoly, heightForDensity, luminousSegment, extendAtmosphereDown, areaFractionAbove
from wmpl.MetSim.PlanetEntry import magnitudeAtHeight, runSummary, entriesAfterDynPressurePeak, loadFitConstants, \
    saveRunConstants
from wmpl.MetSim.PlanetEntryFigures import mainEnd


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


def test_magnitude_at_height_stops_at_the_lowest_point():
    """ The magnitude at a height is interpolated on the track down to its lowest point: after the leading fragment
    ends, the next one is higher up, and the heights are no longer monotonic. """

    results = SimpleNamespace(
        time_arr=np.arange(6.0),
        leading_frag_height_arr=np.array([100e3, 60e3, 30e3, 20e3, 28e3, 27e3]),
        leading_frag_vel_arr=np.full(6, 10e3),
        abs_magnitude=np.array([2.0, -4.0, -9.0, -5.0, 1.0, 2.0]),
        const=SimpleNamespace(h_kill=0.0, dt=0.005, v_kill=3000.0),
        )

    # Between 30 km (-9) and 20 km (-5) on the way down, not on the higher fragment at 27-28 km
    assert abs(magnitudeAtHeight(results, 25e3) - (-7.0)) < 1e-12


def test_run_summary_without_an_end():
    """ A run brighter than the begin threshold but never brighter than the end threshold has a begin height, no
    end height and no luminous duration. """

    hts = np.array([100e3, 80e3, 60e3, 40e3, 20e3])
    results = SimpleNamespace(
        time_arr=np.arange(5.0),
        leading_frag_height_arr=hts,
        leading_frag_vel_arr=np.full(5, 12e3),
        abs_magnitude=np.array([0.0, -3.0, -6.0, -4.0, -1.0]),
        main_dyn_press_arr=np.array([1e3, 1e4, 1e5, 2e5, 1e5]),
        main_height_arr=hts,
        const=SimpleNamespace(h_kill=0.0, dt=0.005, h_init=120e3, v_init=12e3, zenith_angle=0.5),
        )

    summary = runSummary(results, -2.0, -8.0)

    assert summary['begin_ht_km'] is not None
    assert summary['end_ht_km'] is None
    assert summary['luminous_duration_s'] is None


def test_entries_after_the_dyn_pressure_peak():
    """ An entry performed while the dynamic pressure of the main fragment falls after its peak is flagged, one on
    the rising branch and one not performed are not. The time of an entry is the beginning of its step. """

    def _entry(time, dyn_pressure):
        return SimpleNamespace(done=True, time=time, dyn_pressure=dyn_pressure)

    results = SimpleNamespace(
        time_arr=np.arange(1.0, 7.0),
        main_dyn_press_arr=np.array([1.0, 3.0, 5.0, 4.0, 2.0, 1.0])*1e5,
        const=SimpleNamespace(fragmentation_entries=[_entry(1.0, 3e5), _entry(3.0, 4e5),
            SimpleNamespace(done=False)]),
        )

    assert entriesAfterDynPressurePeak(results) == [1]


def test_main_end_of_a_fragment_that_ablated_away():
    """ A main fragment which ablated away (no record) or stopped ablating ended in the air, where it ended; only one
    recorded at h_kill reached the bottom of the simulation. """

    frag_main = SimpleNamespace(h=20e3, m=1e-15, v=5e3)

    def _end(records):
        return mainEnd(SimpleNamespace(const=SimpleNamespace(terminated_fragments=records), frag_main=frag_main))

    assert _end([])['ablation_end_km'] == 20.0
    assert _end([{'main': True, 'reason': 'v_kill'}])['ablation_end_km'] == 20.0
    assert _end([{'main': True, 'reason': 'h_kill'}])['ablation_end_km'] is None


def test_planet_constants_reload_with_their_triggers():
    """ The constants of a planet run saved to JSON load back with the gravity of the planet and the triggers of
    their fragmentation entries. """

    import os
    import shutil
    import tempfile

    import wmpl.MetSim.MetSimErosion as MetSimErosion
    from wmpl.MetSim.GUI import FragmentationEntry

    const = MetSimErosion.Constants()
    const.erosion_on = False
    const.G0 = 3.71
    const.fragmentation_on = True
    const.fragmentation_entries = [FragmentationEntry("F", 40000, 3, 25.0, None, None, None, None, None, None),
        FragmentationEntry("EF", 50000, 1, 40.0, None, None, 1e-7, 1e-4, 1e-3, 2.0)]
    const.fragmentation_entries[0].trigger_quantity = 'dyn_pressure'
    const.fragmentation_entries[0].trigger_value = 5.6e5
    const.fragmentation_entries[1].trigger_quantity = 'energy_per_mass'
    const.fragmentation_entries[1].trigger_value = 2.5e6

    dir_path = tempfile.mkdtemp()
    try:
        saveRunConstants(const, dir_path, 'planet_run.json')
        const_loaded = loadFitConstants(os.path.join(dir_path, 'planet_run.json'))

    finally:
        shutil.rmtree(dir_path)

    assert const_loaded.G0 == 3.71
    assert const_loaded.fragmentation_entries[0].trigger_quantity == 'dyn_pressure'
    assert const_loaded.fragmentation_entries[0].trigger_value == 5.6e5
    assert const_loaded.fragmentation_entries[1].trigger_quantity == 'energy_per_mass'
    assert const_loaded.fragmentation_entries[1].trigger_value == 2.5e6

def test_planet_constants_drop_the_earth_rotation_and_path_limit():
    """ The planet run is relative to the planet: the rotation of the Earth of a fit made relative to the ground and
    the length limit of the Earth path are not kept. """

    import wmpl.MetSim.MetSimErosion as MetSimErosion
    from wmpl.MetSim.PlanetEntry import buildPlanetConstants, PLANETS

    const_earth = MetSimErosion.Constants()
    const_earth.v_rotation = 250.0
    const_earth.len_kill = 300e3
    results_earth = SimpleNamespace(const=SimpleNamespace(fragmentation_entries=[]))

    const = buildPlanetConstants(const_earth, results_earth, PLANETS['Mars'], const_earth.dens_co, 140e3, 15e3,
        0.8)

    assert const.v_rotation == 0.0
    assert const.len_kill <= 0
    assert abs(const.G0 - PLANETS['Mars']['gm']/PLANETS['Mars']['radius']**2) < 1e-12


def test_atmosphere_profile_columns_are_read_by_name():
    """ The density, temperature and pressure columns are found by their names, whatever their order; a pressure
    without a temperature stays a pressure; a file without data is refused. """

    import os
    import shutil
    import tempfile

    from wmpl.MetSim.PlanetEntry import loadAtmosphereTable

    dir_path = tempfile.mkdtemp()
    try:
        def _write(name, text):
            path = os.path.join(dir_path, name)
            with open(path, 'w') as f:
                f.write(text)
            return path

        prof = loadAtmosphereTable(_write('a.csv', "alt_m,T_K,rho_kg_m3,p_Pa\n0,210,0.015,600\n1000,209,0.014,550\n"),
            return_all=True)
        assert list(prof['rho']) == [0.015, 0.014] and list(prof['T']) == [210, 209] and list(prof['p']) == [600, 550]

        prof = loadAtmosphereTable(_write('b.csv', "alt_m,rho_kg_m3,p_Pa\n0,0.015,600\n1000,0.014,550\n"),
            return_all=True)
        assert ('T' not in prof) and list(prof['p']) == [600, 550]

        try:
            loadAtmosphereTable(_write('c.csv', "# nothing\nalt_m,rho_kg_m3\n"))
            assert False, "A profile without data must be refused"
        except ValueError:
            pass

    finally:
        shutil.rmtree(dir_path)


def test_height_for_density_refuses_values_outside_the_table():
    """ Within the profile the height is interpolated; above its top it is extrapolated with the top segment (exact
    for an exponential atmosphere) instead of being clamped to the top; a density above the bottom of the profile, or
    a profile whose density does not fall with height, is refused. """

    ht = np.array([0.0, 10e3, 20e3])
    rho = 0.015*np.exp(-ht/11e3)

    assert abs(heightForDensity(ht, rho, 0.015*math.exp(-1.5)) - 16.5e3) < 1e-6
    assert abs(heightForDensity(ht, rho, 0.015*math.exp(-25e3/11e3)) - 25e3) < 1e-6

    for target, profile in ((0.1, rho), (0.01, rho[[0, 2, 1]])):
        try:
            heightForDensity(ht, profile, target)
            assert False, "{:g} must be refused".format(target)
        except ValueError:
            pass


def test_lapse_rate_extension_is_continuous():
    """ With a lapse rate, the temperature of the extension starts from the temperature of the reference point, so
    that the density follows hydrostatic equilibrium across it, even when the free atmosphere is not exactly linear
    in temperature. """

    r_gas, molar_mass, g0 = 8.314462618, 0.0434, 3.7
    ht = np.arange(0.0, 12000.1, 500.0)
    temp = 230.0 - 2.5e-3*ht + 2e-7*(ht - 6000.0)**2

    # Hydrostatic pressure of that temperature profile
    press = [600.0]
    for k in range(1, len(ht)):
        t_mid = 0.5*(temp[k] + temp[k - 1])
        press.append(press[-1]*math.exp(-molar_mass*g0*(ht[k] - ht[k - 1])/(r_gas*t_mid)))
    press = np.array(press)
    rho = press*molar_mass/(r_gas*temp)

    profile = {'ht': ht, 'rho': rho, 'T': temp, 'p': press}
    ht_ext, rho_ext, info = extendAtmosphereDown(profile, -3000.0, g0, free_above=600.0, isothermal=False)

    # The first point below the reference point is one step of hydrostatic equilibrium away from it
    k_ref = int(np.argmin(np.abs(ht_ext - info['ht_free_start_m'])))
    k_ref_tab = int(np.argmin(np.abs(ht - info['ht_free_start_m'])))
    t_below = temp[k_ref_tab] + info['lapse_rate_K_per_km']/1000*(ht_ext[k_ref - 1] - ht_ext[k_ref])
    p_below = press[k_ref_tab]*math.exp(-molar_mass*g0*(ht_ext[k_ref - 1] - ht_ext[k_ref])
        /(r_gas*0.5*(temp[k_ref_tab] + t_below)))
    assert abs(rho_ext[k_ref - 1]/(p_below*molar_mass/(r_gas*t_below)) - 1) < 1e-3


def test_envelope_matches_the_speeds_from_the_true_anomaly():
    """ The envelope over an eccentric planet orbit: at every distance, its slowest and fastest encounters are the
    combinations of the radial and transverse velocities of the two orbits, here taken from the true anomaly
    (v_r = sqrt(mu/p)*e*sin(nu), v_t = sqrt(mu*p)/r) instead of the energy. """

    from wmpl.MetSim.PlanetEntry import MU_SUN, AU

    a, e, incl, a_p, e_p = 2.65, 0.63, math.radians(8.0), 1.523679, 0.0934
    env = encounterSpeedEnvelope(a, e, incl, a_p, e_p, n_points=9)

    def _velocities(a_au, ecc, r_au):
        p = a_au*AU*(1 - ecc**2)
        nu = math.acos(min(1.0, max(-1.0, (p/(r_au*AU) - 1)/ecc)))
        return math.sqrt(MU_SUN/p)*ecc*math.sin(nu), math.sqrt(MU_SUN*p)/(r_au*AU)

    for r_au, v_min, v_max in zip(env['r_au'], env['v_inf_min_arr'], env['v_inf_max_arr']):
        vr, vt = _velocities(a, e, r_au)
        vr_p, vt_p = _velocities(a_p, e_p, r_au)
        speeds = [math.sqrt((s_m*vr - s_p*vr_p)**2 + (vt*math.cos(incl) - vt_p)**2 + (vt*math.sin(incl))**2)
            for s_m in (1, -1) for s_p in (1, -1)]
        assert abs(min(speeds)/v_min - 1) < 1e-6 and abs(max(speeds)/v_max - 1) < 1e-6

    # The eccentricity of the planet matters: the envelope is wider than the Opik speed alone
    assert env['v_inf_max'] - env['v_inf_min'] > 2000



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
    test_magnitude_at_height_stops_at_the_lowest_point()
    test_run_summary_without_an_end()
    test_entries_after_the_dyn_pressure_peak()
    test_main_end_of_a_fragment_that_ablated_away()
    test_planet_constants_reload_with_their_triggers()
    test_planet_constants_drop_the_earth_rotation_and_path_limit()
    test_atmosphere_profile_columns_are_read_by_name()
    test_height_for_density_refuses_values_outside_the_table()
    test_lapse_rate_extension_is_continuous()
    test_envelope_matches_the_speeds_from_the_true_anomaly()

    print("All PlanetEntry tests passed.")
