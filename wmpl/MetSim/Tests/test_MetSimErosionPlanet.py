""" Tests for MetSimErosionPlanet, the planetary copy of the MetSimErosion engine.

Uses one synthetic fireball with A/EF/EF/D/F complex fragmentation entries (no erosion, no disruption,
like the Winchcombe fit) and checks that:

    - with none of the new options set, the results are identical to the MetSimErosion reference engine
    - triggering every entry at the dynamic pressure it had in the height-triggered run reproduces that run
      exactly (and the entry heights are ignored)
    - an entry whose dynamic pressure is never reached is never performed
    - the gravity drop uses const.G0
    - the tabulated atmosphere interpolates log-linearly and reproduces the polynomial it was sampled from
    - the local zenith angle follows the straight trajectory used for the heights
    - height crossings are recorded without changing the run, consistently with the main fragment's time series
    - fragments killed with mass left are recorded in const.terminated_fragments, and the same Constants
      object can be run repeatedly

Run under pytest, or directly:

    python -m wmpl.MetSim.Tests.test_MetSimErosionPlanet
"""

import copy
import math

import numpy as np

import wmpl.MetSim.MetSimErosion as MetSimErosion
import wmpl.MetSim.MetSimErosionPlanet as MetSimErosionPlanet
from wmpl.MetSim.GUI import FragmentationEntry
from wmpl.Utils.AtmosphereDensity import fitAtmPoly
from wmpl.Utils.TrajConversions import date2JD


# Earth atmosphere density polynomial covering the whole fireball descent - fit once, shared by all tests
H_INIT = 180000.0
DENS_CO = fitAtmPoly(np.radians(45.3), np.radians(18.1), 15000, H_INIT, date2JD(2020, 4, 20, 16, 15, 0))

# Column layout of each row in ablateAll()'s results list
COL_MAIN_MASS = 16
COL_MAIN_DYN_PRESS = 20


def _makeEntries():
    """ A fresh list of fragmentation entries (they are mutated during a run and must not be shared). Heights
    in meters, coefficients in s^2/m^2. """

    return [
        FragmentationEntry("A",  70000, None, None, 5e-9, 0.8, None, None, None, None),
        FragmentationEntry("EF", 60000, 1, 20.0, None, None, 1e-6, 1e-9, 1e-8, 2.0),
        FragmentationEntry("EF", 50000, 1, 40.0, None, None, 1e-7, 1e-4, 1e-3, 2.0),
        FragmentationEntry("D",  42000, None, 20.0, None, None, None, 1e-5, 1e-3, 2.0),
        FragmentationEntry("F",  40000, 3, 25.0, None, None, None, None, None, None),
        ]


def _makeConstants(engine=MetSimErosionPlanet):
    """ A 1 kg, 15 km/s fireball with complex fragmentation only. """

    const = engine.Constants()

    const.dt = 0.01
    const.h_init = H_INIT
    const.dens_co = DENS_CO
    const.P_0m = 1500
    const.m_init = 1.0
    const.rho = 2500
    const.rho_grain = 3000
    const.v_init = 15000
    const.sigma = 0.005/1e6
    const.zenith_angle = math.radians(45)
    const.lum_eff_type = 7
    const.erosion_bins_per_10mass = 2
    const.erosion_on = False
    const.disruption_on = False
    const.v_kill = 2500
    const.h_kill = 15000

    const.fragmentation_on = True
    const.fragmentation_entries = _makeEntries()

    return const


def _run(const, engine=MetSimErosionPlanet):
    frag_main, results_list, _ = engine.runSimulation(const, compute_wake=False)
    return frag_main, np.array(results_list, dtype=np.float64)


def test_identical_to_reference_engine():
    """ With no dynamic pressure triggers and the default gravity, the copy must reproduce the reference
    engine exactly. """

    _, results_ref = _run(_makeConstants(MetSimErosion), MetSimErosion)
    _, results = _run(_makeConstants())

    assert results.shape == results_ref.shape
    np.testing.assert_array_equal(results, results_ref)


def test_dyn_pressure_trigger_reproduces_height_trigger():
    """ Triggering every entry at the dynamic pressure it had in the height-triggered run must give the same
    run, with the entry heights ignored. """

    const_ht = _makeConstants()
    _, results_ht = _run(const_ht)

    assert all(entry.done for entry in const_ht.fragmentation_entries), \
        "All entries must fire in the height-triggered reference run"

    const_pd = _makeConstants()
    for entry, entry_ht in zip(const_pd.fragmentation_entries, const_ht.fragmentation_entries):
        entry.trigger_dyn_pressure = entry_ht.dyn_pressure

        # A height that would fire on the very first step if it were used
        entry.height = 1e7

    _, results_pd = _run(const_pd)

    np.testing.assert_array_equal(results_pd, results_ht)

    for entry, entry_ht in zip(const_pd.fragmentation_entries, const_ht.fragmentation_entries):
        assert entry.done
        assert entry.time == entry_ht.time
        assert entry.dyn_pressure == entry_ht.dyn_pressure
        assert entry.fragmentation_height == entry_ht.fragmentation_height


def test_unreached_dyn_pressure_never_fires():
    """ An entry whose dynamic pressure exceeds anything the main fragment experiences must never be
    performed - not forced at the dynamic pressure maximum. """

    const_ht = _makeConstants()
    frag_main_ht, results_ht = _run(const_ht)
    max_dyn_press = np.nanmax(results_ht[:, COL_MAIN_DYN_PRESS])

    const_pd = _makeConstants()
    for entry, entry_ht in zip(const_pd.fragmentation_entries, const_ht.fragmentation_entries):
        entry.trigger_dyn_pressure = entry_ht.dyn_pressure

    # The last entry (F, 3 x 25% of the main mass) can never be reached
    const_pd.fragmentation_entries[-1].trigger_dyn_pressure = 2*max_dyn_press

    frag_main_pd, _ = _run(const_pd)

    unreached = const_pd.fragmentation_entries[-1]
    assert not unreached.done
    assert unreached.time is None
    assert unreached.dyn_pressure is None
    assert unreached.fragmentation_height is None
    assert unreached.mass is None
    assert len(unreached.fragments) == 0

    # The entries before it fire exactly as in the height-triggered run
    for entry, entry_ht in zip(const_pd.fragmentation_entries[:-1], const_ht.fragmentation_entries[:-1]):
        assert entry.done
        assert entry.time == entry_ht.time

    # Without the F split, the main fragment keeps 75% more of its mass at that point, so it must end heavier
    assert frag_main_pd.m > frag_main_ht.m


def test_gravity_from_constants():
    """ The gravity drop must use const.G0 (here the Mars value) instead of the Earth constant. """

    frag_main_earth, _ = _run(_makeConstants())

    const_mars_g = _makeConstants()
    const_mars_g.G0 = 3.71
    frag_main_mars_g, _ = _run(const_mars_g)

    ratio = frag_main_mars_g.h_grav_drop_total/frag_main_earth.h_grav_drop_total

    # The drops differ by the gravity ratio, up to the slightly different number of steps flown
    assert abs(ratio - 3.71/MetSimErosionPlanet.G0) < 0.01*3.71/MetSimErosionPlanet.G0


def test_atm_density_table_exponential():
    """ Log-linear interpolation is exact for an exponential atmosphere, also when extrapolating. """

    rho_0, scale_ht = 0.015, 11000.0
    table_ht = [0.0, 5000.0, 10000.0, 20000.0]
    table_log10_rho = [math.log10(rho_0*math.exp(-h/scale_ht)) for h in table_ht]

    for ht in (-500.0, 0.0, 2500.0, 7300.0, 19999.0, 30000.0):
        rho = MetSimErosionPlanet.atmDensityTable(ht, table_ht, table_log10_rho)
        assert abs(rho/(rho_0*math.exp(-ht/scale_ht)) - 1) < 1e-12


def test_atm_table_matches_polynomial():
    """ A fine table sampled from the density polynomial must reproduce the polynomial run closely. """

    const_poly = _makeConstants()
    _, results_poly = _run(const_poly)

    const_table = _makeConstants()
    table_ht = np.arange(0, H_INIT + 1000.1, 100.0)
    const_table.atm_table_ht = table_ht.tolist()
    const_table.atm_table_log10_rho = [math.log10(MetSimErosionPlanet.atmDensityPoly(h, DENS_CO))
        for h in table_ht]
    _, results_table = _run(const_table)

    with np.errstate(divide='ignore'):
        mag_poly = -2.5*np.log10(results_poly[:, 1]/const_poly.P_0m)
        mag_table = -2.5*np.log10(results_table[:, 1]/const_table.P_0m)

    # Same peak within 0.01 mag, and every entry fired within one time step of the polynomial run
    assert abs(np.nanmin(mag_poly) - np.nanmin(mag_table)) < 0.01
    for entry_poly, entry_table in zip(const_poly.fragmentation_entries, const_table.fragmentation_entries):
        assert abs(entry_poly.time - entry_table.time) <= const_poly.dt + 1e-9


def test_local_zenith_angle_follows_the_straight_line():
    """ Along the straight trajectory of heightCurvature, (R + h)*sin(z) is conserved: the local zenith angle
    grows while descending, and exceeds 90 deg past the perigee of a grazing trajectory. """

    const = _makeConstants()
    const.r_earth = 3389.5e3
    const.zenith_angle = math.radians(80)

    z_start = MetSimErosionPlanet.localZenithAngle(const, 0.0, const.h_init)
    assert abs(z_start - const.zenith_angle) < 1e-12

    for length in (50e3, 200e3, 400e3, 900e3):
        ht = MetSimErosionPlanet.heightCurvature(const.h_init, const.zenith_angle, length, const.r_earth)
        zenith = MetSimErosionPlanet.localZenithAngle(const, length, ht)
        assert abs((const.r_earth + ht)*math.sin(zenith)
            - (const.r_earth + const.h_init)*math.sin(const.zenith_angle)) < 1e-6

    # Perigee of this grazing line is at L = (R + h0)*cos(z0) ~ 638 km: before it descending, after it ascending
    ht = MetSimErosionPlanet.heightCurvature(const.h_init, const.zenith_angle, 400e3, const.r_earth)
    assert MetSimErosionPlanet.localZenithAngle(const, 400e3, ht) < math.pi/2
    ht = MetSimErosionPlanet.heightCurvature(const.h_init, const.zenith_angle, 900e3, const.r_earth)
    assert MetSimErosionPlanet.localZenithAngle(const, 900e3, ht) > math.pi/2


def test_height_crossings_recorded_without_changing_the_run():
    """ Recording height crossings must not change the run, and the recorded state of the main fragment must
    match its own time series interpolated at the crossing height. """

    _, results_plain = _run(_makeConstants())

    const = _makeConstants()

    # The main fragment of this scenario stops ablating (v_kill) at about 28.6 km, so 25 km is never crossed
    const.record_heights = [70000.0, 45000.0, 30000.0, 25000.0]
    frag_main, results_rec = _run(const)

    np.testing.assert_array_equal(results_rec, results_plain)

    main_crossings = {rec['height']: rec for rec in const.height_crossings if rec['main']}
    assert sorted(main_crossings) == [30000.0, 45000.0, 70000.0]
    assert frag_main.h > 25000.0

    # Main fragment time series: height and speed after every step
    main_ht = results_plain[:, 17]
    main_vel = results_plain[:, 19]
    for ht, rec in main_crossings.items():
        vel_interp = np.interp(ht, main_ht[::-1], main_vel[::-1])
        assert abs(rec['velocity'] - vel_interp) < 1e-6*vel_interp
        assert rec['mass'] > 0
        assert 0 < rec['zenith_angle_local'] < math.pi/2

    # Crossings are recorded in time order for each fragment
    times = [main_crossings[ht]['time'] for ht in sorted(main_crossings, reverse=True)]
    assert times == sorted(times)


def test_terminated_fragments_recorded_and_runs_repeatable():
    """ Fragments killed with mass left are recorded with their final state and kill reason. Running the same
    Constants object twice gives the same results (entries and records are reset at the start). """

    const = _makeConstants()

    # Stop above where the main fragment would end on its own, so it is terminated by h_kill with mass left
    const.h_kill = 30000

    frag_main, results_first = _run(const)
    records_first = copy.deepcopy(const.terminated_fragments)

    assert len(records_first) > 0
    assert all(rec['reason'] in ('v_kill', 'h_kill', 'escaped', 'lum', 'len_kill') for rec in records_first)
    assert all(rec['mass'] > const.m_kill for rec in records_first)
    assert all(np.isclose(rec['mass_total'], rec['mass']*rec['n_grains']) for rec in records_first)

    main_records = [rec for rec in records_first if rec['main']]
    assert len(main_records) == 1
    main_record = main_records[0]
    assert main_record['reason'] == 'h_kill'
    assert main_record['height'] < const.h_kill
    assert main_record['mass'] == frag_main.m
    assert main_record['velocity'] == frag_main.v

    # Second run on the same object
    _, results_second = _run(const)
    np.testing.assert_array_equal(results_second, results_first)
    assert len(const.terminated_fragments) == len(records_first)
    assert all(entry.done for entry in const.fragmentation_entries)


def test_grazing_fragment_leaving_the_atmosphere_is_stopped():
    """ A grazing fragment whose straight-line track climbs back above the start height is killed and recorded as
    'escaped', instead of flying on forever. """

    const = _makeConstants()
    const.fragmentation_on = False
    const.fragmentation_entries = []

    # Perigee of the straight line well above the ground: (R + h_init)*sin(z) - R = 70 km
    const.zenith_angle = math.asin((const.r_earth + 70e3)/(const.r_earth + const.h_init))

    frag_main, _ = _run(const)

    records = [rec for rec in const.terminated_fragments if rec['main']]
    assert len(records) == 1
    assert records[0]['reason'] == 'escaped'
    assert records[0]['height'] > const.h_init
    assert frag_main.v > const.v_kill


def test_deposition_conserves_mass_and_energy():
    """ The mass and kinetic energy deposited in the atmosphere, plus what the fragments terminated with mass left
    carry (at h_kill or v_kill), add up to the initial mass and kinetic energy. The eroding fragment entries (EF)
    are left out: MetSim's discretisation of the eroded mass into grains loses part of it (0.5% of the initial
    mass with the entries of _makeEntries; 2e-7 for the dust entry), which is then neither deposited nor carried.
    The recording does not change the run. """

    def _const():
        const = _makeConstants()
        const.h_kill = 30000
        const.fragmentation_entries = [entry for entry in const.fragmentation_entries if entry.frag_type != 'EF']
        return const

    const = _const()
    _, results_ref = _run(const)

    const = _const()
    const.deposition_bin = 1000.0
    _, results = _run(const)
    np.testing.assert_array_equal(results, results_ref)

    mass_dep = sum(const.deposition_mass.values())
    energy_dep = sum(const.deposition_energy.values())
    mass_term = sum(rec['mass_total'] for rec in const.terminated_fragments)
    energy_term = sum(0.5*rec['mass_total']*rec['velocity']**2 for rec in const.terminated_fragments)

    assert mass_dep > 0 and mass_term > 0
    assert abs((mass_dep + mass_term)/const.m_init - 1) < 1e-6
    assert abs((energy_dep + energy_term)/(0.5*const.m_init*const.v_init**2) - 1) < 1e-6

    # Everything is deposited between the start height and h_kill
    bins = np.array(list(const.deposition_mass.keys()))*const.deposition_bin
    assert bins.max() < const.h_init and bins.min() >= const.h_kill - const.deposition_bin


def test_any_trigger_quantity_reproduces_height_trigger():
    """ Triggering every entry at the value that the dynamic pressure, the received energy per unit area or per
    unit mass, or the atmosphere density had when it fired in the height-triggered run must give the same run. """

    const_ht = _makeConstants()
    _, results_ht = _run(const_ht)

    # The recorded quantities increase from one entry to the next, as they should
    for quantity in ('dyn_pressure', 'energy_per_area', 'energy_per_mass', 'density'):
        values = [getattr(entry, quantity) for entry in const_ht.fragmentation_entries]
        assert all(v is not None and v > 0 for v in values)
        assert all(b >= a for a, b in zip(values, values[1:])), quantity

    for quantity in ('dyn_pressure', 'energy_per_area', 'energy_per_mass', 'density'):

        const_q = _makeConstants()
        for entry, entry_ht in zip(const_q.fragmentation_entries, const_ht.fragmentation_entries):
            entry.trigger_quantity = quantity
            entry.trigger_value = getattr(entry_ht, quantity)
            entry.height = 1e7

        _, results_q = _run(const_q)
        np.testing.assert_array_equal(results_q, results_ht)

        for entry, entry_ht in zip(const_q.fragmentation_entries, const_ht.fragmentation_entries):
            assert entry.time == entry_ht.time
            assert entry.energy_per_mass == entry_ht.energy_per_mass


def test_received_energy_matches_analytic_integral():
    """ Without deceleration and mass loss (a huge, slow-ablating body over a short path), the energy received per
    unit area is 0.5*v^2 times the air column crossed, as in energyReceivedBeforeErosion. """

    const = _makeConstants()
    const.fragmentation_on = False
    const.fragmentation_entries = []
    const.m_init = 1e6
    const.sigma = 1e-12
    const.h_kill = 90e3
    _run(const)

    ht = np.linspace(const.h_kill, const.h_init, 20001)
    rho = [MetSimErosionPlanet.atmDensity(h, const) for h in ht]
    column = np.trapz(rho, ht)/math.cos(const.zenith_angle)
    expected = 0.5*const.v_init**2*column

    assert abs(const.main_energy_per_area/expected - 1) < 0.02


if __name__ == "__main__":

    test_identical_to_reference_engine()
    test_dyn_pressure_trigger_reproduces_height_trigger()
    test_unreached_dyn_pressure_never_fires()
    test_gravity_from_constants()
    test_atm_density_table_exponential()
    test_atm_table_matches_polynomial()
    test_local_zenith_angle_follows_the_straight_line()
    test_height_crossings_recorded_without_changing_the_run()
    test_terminated_fragments_recorded_and_runs_repeatable()
    test_grazing_fragment_leaving_the_atmosphere_is_stopped()
    test_deposition_conserves_mass_and_energy()
    test_any_trigger_quantity_reproduces_height_trigger()
    test_received_energy_matches_analytic_integral()

    print("All MetSimErosionPlanet tests passed.")
