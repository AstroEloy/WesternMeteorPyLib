""" Tests for MetSimErosionPlanet, the planetary layer of the MetSimErosion engine.

Uses one synthetic fireball with A/EF/EF/D/F complex fragmentation entries (no erosion, no disruption, like the
Winchcombe fit), and a variant with erosion and disruption, and checks that:

    - with none of the options of the layer set, the runs are identical to MetSimErosion.runSimulation, also
      when the height crossings and the deposition are recorded
    - triggering every entry at the dynamic pressure, the received energy per unit area or per unit mass, or the
      atmosphere density it had in the height-triggered run reproduces that run exactly (the entry heights are
      ignored), and an entry whose value is never reached is never performed
    - the gravity of the loop is const.G0
    - the tabulated atmosphere interpolates log-linearly and reproduces the polynomial it was sampled from
    - the local zenith angle follows the straight path of the heights
    - the recorded height crossings follow the time series of the main fragment
    - fragments killed with mass left are recorded, and the same Constants object can be run repeatedly
    - a grazing fragment leaving the atmosphere is stopped
    - the deposited mass and energy and what the terminated fragments carry add up to the initial mass and
      energy (without gravity, which adds energy)
    - the received energy matches the analytic integral

Run under pytest, or directly:

    python -m wmpl.MetSim.Tests.test_MetSimErosionPlanet
"""

from __future__ import print_function, division, absolute_import

import copy
import math
import sys

import numpy as np

import wmpl.MetSim.MetSimErosion as MetSimErosion
import wmpl.MetSim.MetSimErosionPlanet as MetSimErosionPlanet
from wmpl.MetSim.GUI import FragmentationEntry
from wmpl.MetSim.MetSimErosionCyTools import atmDensityPoly
from wmpl.Utils.AtmosphereDensity import fitAtmPoly
from wmpl.Utils.TrajConversions import date2JD


# Earth atmosphere density polynomial covering the whole fireball descent - fit once, shared by all tests
H_INIT = 180000.0
DENS_CO = fitAtmPoly(np.radians(45.3), np.radians(18.1), 15000, H_INIT, date2JD(2020, 4, 20, 16, 15, 0))

# Columns of the rows of the results list of runSimulation()
COL_MAIN_MASS = 16
COL_MAIN_HEIGHT = 17
COL_MAIN_VEL = 19
COL_MAIN_DYN_PRESS = 20

TRIGGER_QUANTITIES = ('dyn_pressure', 'energy_per_area', 'energy_per_mass', 'density')


def _makeEntries():
    """ A fresh list of fragmentation entries (they are changed by a run and must not be shared). Heights in
    meters, coefficients in s^2/m^2. """

    return [
        FragmentationEntry("A",  70000, None, None, 5e-9, 0.8, None, None, None, None),
        FragmentationEntry("EF", 60000, 1, 20.0, None, None, 1e-6, 1e-9, 1e-8, 2.0),
        FragmentationEntry("EF", 50000, 1, 40.0, None, None, 1e-7, 1e-4, 1e-3, 2.0),
        FragmentationEntry("D",  42000, None, 20.0, None, None, None, 1e-5, 1e-3, 2.0),
        FragmentationEntry("F",  40000, 3, 25.0, None, None, None, None, None, None),
        ]


def _makeConstants(engine=MetSimErosionPlanet, erosion=False):
    """ A 1 kg, 15 km/s fireball with complex fragmentation, optionally eroding from 100 km and disrupting at
    200 kPa. """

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

    if erosion:
        const.erosion_on = True
        const.erosion_height_start = 100000
        const.erosion_coeff = 0.02/1e6
        const.erosion_height_change = 0
        const.erosion_mass_index = 2.0
        const.erosion_mass_min = 1e-6
        const.erosion_mass_max = 1e-4
        const.disruption_on = True
        const.compressive_strength = 200e3

    const.fragmentation_on = True
    const.fragmentation_entries = _makeEntries()

    return const


def _run(const, engine=MetSimErosionPlanet):
    frag_main, results_list, _ = engine.runSimulation(const, compute_wake=False)
    return frag_main, np.array(results_list, dtype=np.float64)


def test_identical_to_reference_engine():
    """ With none of the options of the layer, also when recording the height crossings and the deposition, a run
    must be identical to MetSimErosion's, with and without erosion and disruption. """

    for erosion in (False, True):

        const_ref = _makeConstants(MetSimErosion, erosion=erosion)
        _, results_ref = _run(const_ref, MetSimErosion)

        _, results = _run(_makeConstants(erosion=erosion))

        const_rec = _makeConstants(erosion=erosion)
        const_rec.record_heights = [70000.0, 45000.0, 30000.0]
        const_rec.deposition_bin = 1000.0
        _, results_rec = _run(const_rec)

        assert results.shape == results_ref.shape
        np.testing.assert_array_equal(results, results_ref)
        np.testing.assert_array_equal(results_rec, results_ref)

        for entry, entry_ref in zip(const_rec.fragmentation_entries, const_ref.fragmentation_entries):
            assert entry.done == entry_ref.done
            assert entry.time == entry_ref.time
            assert entry.dyn_pressure == entry_ref.dyn_pressure

    assert const_ref.disruption_height is not None, "The erosion variant must disrupt"


def test_dyn_pressure_trigger_reproduces_height_trigger():
    """ Triggering every entry at the dynamic pressure it had in the height-triggered run must give the same run,
    with the entry heights ignored. """

    const_ht = _makeConstants()
    _, results_ht = _run(const_ht)

    assert all(entry.done for entry in const_ht.fragmentation_entries), \
        "All entries must fire in the height-triggered reference run"

    # A height-triggered entry fires on the first step that ends below its height
    for entry in const_ht.fragmentation_entries:
        step_drop = entry.velocity*const_ht.dt*math.cos(const_ht.zenith_angle)
        assert entry.height - 2*step_drop < entry.fragmentation_height < entry.height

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
        assert entry.height == 1e7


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


def test_any_trigger_quantity_reproduces_height_trigger():
    """ Triggering every entry at the value that the dynamic pressure, the received energy per unit area or per
    unit mass, or the atmosphere density had when it fired in the height-triggered run must give the same run. """

    const_ht = _makeConstants()
    _, results_ht = _run(const_ht)

    # The recorded quantities grow from one entry to the next, as they should
    for quantity in TRIGGER_QUANTITIES:
        values = [getattr(entry, quantity) for entry in const_ht.fragmentation_entries]
        assert all(v is not None and v > 0 for v in values)
        assert all(b >= a for a, b in zip(values, values[1:])), quantity

    for quantity in TRIGGER_QUANTITIES:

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


def test_gravity_from_constants():
    """ The loop must take the gravity from const.G0: a run with the Mars gravity must be identical to a
    MetSimErosion run with its module gravity set to the same value. """

    module = sys.modules[MetSimErosion.__name__]
    g_earth = module.G0

    const_mars_g = _makeConstants()
    const_mars_g.G0 = 3.71
    frag_main_mars_g, results_mars_g = _run(const_mars_g)

    try:
        module.G0 = 3.71
        frag_main_ref, results_ref = _run(_makeConstants(MetSimErosion), MetSimErosion)

    finally:
        module.G0 = g_earth

    np.testing.assert_array_equal(results_mars_g, results_ref)

    # The drop is smaller than with the Earth gravity, close to the ratio of the gravities
    frag_main_earth, _ = _run(_makeConstants())
    ratio = frag_main_mars_g.h_grav_drop_total/frag_main_earth.h_grav_drop_total
    assert abs(ratio/(3.71/g_earth) - 1) < 0.05


def test_atm_density_table_exponential():
    """ Log-linear interpolation is exact for an exponential atmosphere, also when extrapolating. """

    rho_0, scale_ht = 0.015, 11000.0

    const = _makeConstants()
    const.atm_density_model = 'table'
    const.atm_table_ht = [0.0, 5000.0, 10000.0, 20000.0]
    const.atm_table_log10_rho = [math.log10(rho_0*math.exp(-h/scale_ht)) for h in const.atm_table_ht]

    for ht in (-500.0, 0.0, 2500.0, 7300.0, 19999.0, 30000.0):
        rho = MetSimErosionPlanet.atmDensity(ht, const)
        assert abs(rho/(rho_0*math.exp(-ht/scale_ht)) - 1) < 1e-12


def test_atm_table_matches_polynomial():
    """ A fine table sampled from the density polynomial must reproduce the polynomial run closely. """

    const_poly = _makeConstants()
    _, results_poly = _run(const_poly)

    const_table = _makeConstants()
    table_ht = np.arange(0, H_INIT + 1000.1, 100.0)
    const_table.atm_density_model = 'table'
    const_table.atm_table_ht = table_ht.tolist()
    const_table.atm_table_log10_rho = [math.log10(atmDensityPoly(h, DENS_CO)) for h in table_ht]
    _, results_table = _run(const_table)

    with np.errstate(divide='ignore'):
        mag_poly = -2.5*np.log10(results_poly[:, 1]/const_poly.P_0m)
        mag_table = -2.5*np.log10(results_table[:, 1]/const_table.P_0m)

    # Same peak within 0.01 mag, and every entry fired within one time step of the polynomial run
    assert abs(np.nanmin(mag_poly) - np.nanmin(mag_table)) < 0.01
    for entry_poly, entry_table in zip(const_poly.fragmentation_entries, const_table.fragmentation_entries):
        assert abs(entry_poly.time - entry_table.time) <= const_poly.dt + 1e-9


def test_local_zenith_angle_follows_the_straight_line():
    """ Along the straight path of heightCurvature, (R + h)*sin(z) is conserved: the local zenith angle grows
    while descending, and exceeds 90 deg past the perigee of a grazing path. The drop across the path turns the
    motion down. """

    const = _makeConstants()
    const.r_earth = 3389.5e3
    const.zenith_angle = math.radians(80)

    assert abs(MetSimErosionPlanet.localZenithAngle(const, 0.0) - const.zenith_angle) < 1e-12

    for length in (50e3, 200e3, 400e3, 900e3):
        ht = MetSimErosionPlanet.heightCurvature(const.h_init, const.zenith_angle, length, const.r_earth)
        zenith = MetSimErosionPlanet.localZenithAngle(const, length)
        assert abs((const.r_earth + ht)*math.sin(zenith)
            - (const.r_earth + const.h_init)*math.sin(const.zenith_angle)) < 1e-6

    # The perigee of this grazing line is at L = (R + h0)*cos(z0) ~ 619 km: descending before, ascending after
    assert abs(MetSimErosionPlanet.perigeeLength(const)
        - (const.r_earth + const.h_init)*math.cos(const.zenith_angle)) < 1e-9
    assert MetSimErosionPlanet.localZenithAngle(const, 400e3) < math.pi/2
    assert MetSimErosionPlanet.localZenithAngle(const, 900e3) > math.pi/2

    # A drop speed of 1% of the speed turns the motion down by atan(0.01)
    zenith_path = MetSimErosionPlanet.localZenithAngle(const, 200e3)
    zenith_drop = MetSimErosionPlanet.localZenithAngle(const, 200e3, 4000.0, 40.0)
    assert abs((zenith_path - zenith_drop) - math.atan(0.01)) < 1e-12


def test_height_crossings_follow_the_main_fragment():
    """ The recorded state of the main fragment at a crossing must match its own time series interpolated at the
    crossing height, and the crossings of a fragment come in time order. """

    _, results_plain = _run(_makeConstants())

    const = _makeConstants()

    # A height below the end of the main fragment is never crossed by it
    const.record_heights = [70000.0, 45000.0, 30000.0, 16000.0]
    frag_main, _ = _run(const)
    assert frag_main.h > 16000.0

    main_crossings = {rec['height']: rec for rec in const.height_crossings if rec['main']}
    assert sorted(main_crossings) == [30000.0, 45000.0, 70000.0]

    main_ht = results_plain[:, COL_MAIN_HEIGHT]
    main_vel = results_plain[:, COL_MAIN_VEL]
    time_arr = results_plain[:, 0]
    for ht, rec in main_crossings.items():
        assert abs(rec['velocity'] - np.interp(ht, main_ht[::-1], main_vel[::-1])) < 1e-6*rec['velocity']
        assert abs(rec['time'] - np.interp(ht, main_ht[::-1], time_arr[::-1])) < 1e-9
        assert rec['mass'] > 0
        assert 0 < rec['zenith_angle_local'] < math.pi/2

    times = [main_crossings[ht]['time'] for ht in sorted(main_crossings, reverse=True)]
    assert times == sorted(times)

    # Fragments other than the main one are recorded too
    assert any(not rec['main'] for rec in const.height_crossings)


def test_terminated_fragments_recorded_and_runs_repeatable():
    """ Fragments killed with mass left are recorded with their final state and kill reason. Running the same
    Constants object twice gives the same results (entries and records are reset at the start). """

    const = _makeConstants()

    # Stop above where the main fragment would end on its own, so it is terminated by h_kill with mass left
    const.h_kill = 30000

    frag_main, results_first = _run(const)
    records_first = copy.deepcopy(const.terminated_fragments)
    entries_first = [(entry.time, entry.energy_per_mass) for entry in const.fragmentation_entries]

    assert len(records_first) > 0
    assert all(rec['reason'] in ('v_kill', 'h_kill', 'lum', 'len_kill') for rec in records_first)
    assert all(rec['mass'] > const.m_kill for rec in records_first)
    assert all(np.isclose(rec['mass_total'], rec['mass']*rec['n_grains']) for rec in records_first)

    main_records = [rec for rec in records_first if rec['main']]
    assert len(main_records) == 1
    main_record = main_records[0]
    assert main_record['reason'] == 'h_kill'
    assert main_record['height'] < const.h_kill
    assert main_record['mass'] == frag_main.m
    assert main_record['velocity'] == frag_main.v
    assert abs(main_record['time'] - results_first[-1, 0]) < 1e-9

    # Second run on the same object
    _, results_second = _run(const)
    np.testing.assert_array_equal(results_second, results_first)
    assert len(const.terminated_fragments) == len(records_first)
    assert all(entry.done for entry in const.fragmentation_entries)
    assert [(entry.time, entry.energy_per_mass) for entry in const.fragmentation_entries] == entries_first


def test_grazing_fragment_leaving_the_atmosphere_is_stopped():
    """ A grazing fragment whose straight-line path climbs back above the start height is killed and recorded as
    'escaped', instead of flying on forever. """

    const = _makeConstants()
    const.fragmentation_on = False
    const.fragmentation_entries = []

    # Without gravity, whose drop across the path (27 km over this path) brings it down to where it stops
    const.G0 = 0.0

    # Perigee of the straight line well above the ground: (R + h_init)*sin(z) - R = 70 km
    const.zenith_angle = math.asin((const.r_earth + 70e3)/(const.r_earth + const.h_init))

    frag_main, _ = _run(const)

    records = [rec for rec in const.terminated_fragments if rec['main']]
    assert len(records) == 1
    assert records[0]['reason'] == 'escaped'
    assert records[0]['height'] > const.h_init
    assert records[0]['length'] > MetSimErosionPlanet.perigeeLength(const)
    assert frag_main.v > const.v_kill


def _budget(const):
    """ Run with the deposition recorded down to 30 km and without gravity, which adds energy along the path, and
    return the relative differences between the initial mass and kinetic energy and what is deposited in the
    atmosphere plus what the terminated fragments carry (with the grains which end with them, mass_bins). """

    const.h_kill = 30000
    const.G0 = 0.0
    const.deposition_bin = 1000.0
    _run(const)

    mass_dep = sum(const.deposition_mass.values())
    energy_dep = sum(const.deposition_energy.values())
    mass_term = sum(rec['mass_total'] + rec['mass_bins'] for rec in const.terminated_fragments)
    energy_term = sum(0.5*(rec['mass_total'] + rec['mass_bins'])*rec['velocity']**2
        for rec in const.terminated_fragments)

    assert mass_dep > 0 and mass_term > 0

    # Everything is deposited between the start height and h_kill
    bins = np.array(list(const.deposition_mass.keys()))*const.deposition_bin
    assert bins.max() < const.h_init and bins.min() >= const.h_kill - const.deposition_bin

    return (mass_dep + mass_term)/const.m_init - 1, \
        (energy_dep + energy_term)/(0.5*const.m_init*const.v_init**2) - 1


def test_deposition_conserves_mass_and_energy():
    """ The mass and kinetic energy deposited in the atmosphere, plus what the terminated fragments carry, add up
    to the initial mass and kinetic energy. Exactly (to rounding) for eroding fragments, which erode through their
    erosion bins (EF entries, and the erosion of the main fragment, also when its fragments run out of mass or are
    stopped). MetSimErosion makes the grains of the dust entries (D) and of the disruption without the bins, which
    loses about 1e-4 of their mass, so with them the budget closes to 2e-5. """

    const = _makeConstants()
    const.fragmentation_entries = [entry for entry in const.fragmentation_entries if entry.frag_type != 'D']
    mass_rel, energy_rel = _budget(const)
    assert abs(mass_rel) < 1e-12 and abs(energy_rel) < 1e-12, (mass_rel, energy_rel)

    const = _makeConstants(erosion=True)
    const.disruption_on = False
    const.fragmentation_on = False
    const.fragmentation_entries = []
    mass_rel, energy_rel = _budget(const)
    assert abs(mass_rel) < 1e-12 and abs(energy_rel) < 1e-12, (mass_rel, energy_rel)

    for erosion in (False, True):
        mass_rel, energy_rel = _budget(_makeConstants(erosion=erosion))
        assert abs(mass_rel) < 2e-5 and abs(energy_rel) < 2e-5, (erosion, mass_rel, energy_rel)


def test_received_energy_matches_analytic_integral():
    """ Without deceleration, mass loss and gravity (a huge, slow-ablating body over a short path), the energy
    received per unit area is 0.5*v^2 times the air column along the path flown, as in
    energyReceivedBeforeErosion, also without fragmentation entries, and the energy per unit mass is that times
    A/m. """

    const = _makeConstants()
    const.fragmentation_on = False
    const.fragmentation_entries = []
    const.m_init = 1e6
    const.sigma = 1e-12
    const.h_kill = 90e3
    const.G0 = 0.0

    # A short step, as the energy of a step is taken at its start (a bias of v*dt/(2*H) ~ 0.1%)
    const.dt = 0.001
    frag_main, _ = _run(const)

    lengths = np.linspace(0.0, frag_main.length, 20001)
    rho = [MetSimErosionPlanet.atmDensity(MetSimErosionPlanet.heightCurvature(const.h_init, const.zenith_angle,
        length, const.r_earth), const) for length in lengths]
    expected = 0.5*const.v_init**2*np.trapz(rho, lengths)

    assert abs(const.main_energy_per_area/expected - 1) < 0.003

    area_per_mass = const.shape_factor*const.rho**(-2/3.0)*const.m_init**(-1/3.0)
    assert abs(const.main_energy_per_mass/(const.main_energy_per_area*area_per_mass) - 1) < 1e-6



if __name__ == "__main__":

    test_identical_to_reference_engine()
    test_dyn_pressure_trigger_reproduces_height_trigger()
    test_unreached_dyn_pressure_never_fires()
    test_any_trigger_quantity_reproduces_height_trigger()
    test_gravity_from_constants()
    test_atm_density_table_exponential()
    test_atm_table_matches_polynomial()
    test_local_zenith_angle_follows_the_straight_line()
    test_height_crossings_follow_the_main_fragment()
    test_terminated_fragments_recorded_and_runs_repeatable()
    test_grazing_fragment_leaving_the_atmosphere_is_stopped()
    test_deposition_conserves_mass_and_energy()
    test_received_energy_matches_analytic_integral()

    print("All MetSimErosionPlanet tests passed.")
