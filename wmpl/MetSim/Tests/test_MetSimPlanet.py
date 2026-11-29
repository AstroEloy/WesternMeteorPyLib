""" Tests of the options of MetSimErosion for simulating a meteoroid on another planet (e.g. Mars): the gravity of
the planet, the fragmentation entries triggered by the dynamic pressure, the received energy or the density, the
fragments leaving the atmosphere, and the records of the fragments reaching the ground, of the crossings of the
ground elevations and of the deposition of mass and energy.

Uses one synthetic fireball with A/EF/EF/D/F complex fragmentation entries (no erosion, no disruption, like the
Winchcombe fit), and a variant with erosion and disruption, and checks that:

    - the records do not change the run, nor does stopping the fragments which leave the atmosphere on a path that
      does not graze
    - the gravity, the fragments leaving the atmosphere and the received energy of the loop in Cython are those of
      the Python reference of the loop (MetSimErosionReference) to the last bit
    - triggering every entry at the dynamic pressure, the received energy per unit area or per unit mass, or the
      atmosphere density it had in the height-triggered run reproduces that run exactly (the entry heights are
      ignored), and an entry whose value is never reached is never performed
    - the tabulated atmosphere interpolates log-linearly and reproduces the polynomial it was sampled from
    - the local zenith angle follows the straight path of the heights
    - the recorded height crossings follow the time series of the main fragment
    - the fragments stopped with mass left are recorded, and the same Constants object can be run repeatedly
    - the deposited mass and energy and what the terminated fragments carry add up to the initial mass and energy
    - the received energy matches the analytic integral
    - the constants of a planet run go through a JSON file (GUI.saveConstants, loadConstants) and reproduce the run

Run under pytest, or directly:

    python -m wmpl.MetSim.Tests.test_MetSimPlanet
"""

from __future__ import print_function, division, absolute_import

import contextlib
import copy
import io
import json
import math
import os
import shutil
import tempfile

import numpy as np

import wmpl.MetSim.MetSimErosion as MetSimErosion
import wmpl.MetSim.Tests.MetSimErosionReference as MetSimErosionReference
from wmpl.MetSim.GUI import FragmentationEntry, loadConstants, saveConstants
from wmpl.MetSim.MetSimErosionCyTools import atmDensityPoly
from wmpl.Utils.AtmosphereDensity import fitAtmPoly
from wmpl.Utils.TrajConversions import date2JD


# Earth atmosphere density polynomial covering the whole fireball descent - fit once, shared by all tests
H_INIT = 180000.0
DENS_CO = fitAtmPoly(np.radians(45.3), np.radians(18.1), 15000, H_INIT, date2JD(2020, 4, 20, 16, 15, 0))

# Columns of the rows of the results list of runSimulation()
COL_MAIN_HEIGHT = 17
COL_MAIN_VEL = 19
COL_MAIN_DYN_PRESS = 20

# Gravity of Mars (m/s^2)
G_MARS = 3.71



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


def _makeConstants(erosion=False):
    """ A 1 kg, 15 km/s fireball with complex fragmentation, optionally eroding from 100 km and disrupting at
    200 kPa. """

    const = MetSimErosion.Constants()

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


def _recordAll(const, deposition_bin=1000.0):
    """ Switch on all records of the run. """

    const.record_terminated = True
    const.record_heights = [70000.0, 45000.0, 30000.0]
    const.deposition_bin = deposition_bin

    return const


def _run(const, module=MetSimErosion):
    """ Run the simulation of the module (MetSimErosion or its Python reference) on the constants. """

    # Silence the printout of a disruption
    with contextlib.redirect_stdout(io.StringIO()):
        frag_main, results_list, _ = module.runSimulation(const, compute_wake=False)

    return frag_main, np.array(results_list, dtype=np.float64)



def test_records_do_not_change_the_run():
    """ Recording the terminated fragments, the height crossings and the deposition, and stopping the fragments
    which leave the atmosphere (none on this path), must not change the run, with and without erosion and
    disruption. """

    for erosion in (False, True):

        const_plain = _makeConstants(erosion=erosion)
        _, results_plain = _run(const_plain)

        const = _recordAll(_makeConstants(erosion=erosion))
        const.kill_escaped = True
        _, results = _run(const)

        np.testing.assert_array_equal(results, results_plain)

        for entry, entry_plain in zip(const.fragmentation_entries, const_plain.fragmentation_entries):
            assert entry.time == entry_plain.time
            assert entry.dyn_pressure == entry_plain.dyn_pressure

        assert len(const.terminated_fragments) > 0 and len(const.height_crossings) > 0
        assert len(const.deposition_mass) > 0

    assert const_plain.disruption_height is not None, "The erosion variant must disrupt"


def test_planet_physics_is_the_reference_loop():
    """ The gravity of the planet, the fragments leaving the atmosphere and the received energy in the Cython loop
    are those of the Python reference of the loop, to the last bit. """

    # Gravity of Mars, with all fragmentation entries
    const = _makeConstants()
    const.G0 = G_MARS
    const_ref = copy.deepcopy(const)
    _, results = _run(const)
    _, results_ref = _run(const_ref, MetSimErosionReference)

    np.testing.assert_array_equal(results, results_ref)
    assert const.main_energy_per_area == const_ref.main_energy_per_area
    assert const.main_energy_per_mass == const_ref.main_energy_per_mass

    # A grazing path which leaves the atmosphere
    const = _makeConstants()
    const.fragmentation_on = False
    const.fragmentation_entries = []
    const.G0 = 0.0
    const.kill_escaped = True
    const.zenith_angle = math.asin((const.r_earth + 70e3)/(const.r_earth + const.h_init))
    const_ref = copy.deepcopy(const)
    _, results = _run(const)
    _, results_ref = _run(const_ref, MetSimErosionReference)

    np.testing.assert_array_equal(results, results_ref)


def test_gravity_from_constants():
    """ The gravity of the run is const.G0: the drop across the path scales with it. """

    frag_main_earth, _ = _run(_makeConstants())

    const = _makeConstants()
    const.G0 = G_MARS
    frag_main_mars, _ = _run(const)

    ratio = frag_main_mars.h_grav_drop_total/frag_main_earth.h_grav_drop_total
    assert abs(ratio/(G_MARS/MetSimErosion.G0) - 1) < 0.05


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
        entry.trigger_quantity = 'dyn_pressure'
        entry.trigger_value = entry_ht.dyn_pressure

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


def test_unreached_trigger_never_fires():
    """ An entry whose dynamic pressure exceeds anything the main fragment experiences must never be performed -
    not forced at the dynamic pressure maximum - and keeps no output of a previous run. """

    const_ht = _makeConstants()
    frag_main_ht, results_ht = _run(const_ht)
    max_dyn_press = np.nanmax(results_ht[:, COL_MAIN_DYN_PRESS])

    # The last entry (F, 3 x 25% of the main mass) can never be reached; the constants were run once before
    const_pd = copy.deepcopy(const_ht)
    for entry, entry_ht in zip(const_pd.fragmentation_entries, const_ht.fragmentation_entries):
        entry.trigger_quantity = 'dyn_pressure'
        entry.trigger_value = entry_ht.dyn_pressure
    const_pd.fragmentation_entries[-1].trigger_value = 2*max_dyn_press

    frag_main_pd, _ = _run(const_pd)

    unreached = const_pd.fragmentation_entries[-1]
    assert not unreached.done
    for name in ('time', 'dyn_pressure', 'velocity', 'fragmentation_height', 'mass', 'energy_per_mass'):
        assert getattr(unreached, name) is None, name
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
    for quantity in MetSimErosion.TRIGGER_QUANTITIES:
        values = [getattr(entry, quantity) for entry in const_ht.fragmentation_entries]
        assert all(v is not None and v > 0 for v in values)
        assert all(b >= a for a, b in zip(values, values[1:])), quantity

    # The recorded density is the one of the atmosphere at the main fragment (at the beginning of the step, about
    #   100 m above the height after it)
    for entry in const_ht.fragmentation_entries:
        assert abs(entry.density/MetSimErosion.atmDensity(entry.fragmentation_height, const_ht) - 1) < 0.1

    for quantity in MetSimErosion.TRIGGER_QUANTITIES:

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


def test_atm_density_table_exponential():
    """ Log-linear interpolation is exact for an exponential atmosphere, also when extrapolating. """

    rho_0, scale_ht = 0.015, 11000.0

    const = _makeConstants()
    const.atm_density_model = 'table'
    const.atm_table_ht = [0.0, 5000.0, 10000.0, 20000.0]
    const.atm_table_log10_rho = [math.log10(rho_0*math.exp(-h/scale_ht)) for h in const.atm_table_ht]

    for ht in (-500.0, 0.0, 2500.0, 7300.0, 19999.0, 30000.0):
        rho = MetSimErosion.atmDensity(ht, const)
        assert abs(rho/(rho_0*math.exp(-ht/scale_ht)) - 1) < 1e-12


def test_atm_table_matches_polynomial():
    """ A fine table sampled from the density polynomial must reproduce the polynomial run closely. """

    const_poly = _makeConstants()
    const_poly.atm_density_model = 'polynomial'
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

    assert abs(MetSimErosion.localZenithAngle(const, 0.0) - const.zenith_angle) < 1e-12

    for length in (50e3, 200e3, 400e3, 900e3):
        ht = MetSimErosion.heightCurvature(const.h_init, const.zenith_angle, length, const.r_earth)
        zenith = MetSimErosion.localZenithAngle(const, length)
        assert abs((const.r_earth + ht)*math.sin(zenith)
            - (const.r_earth + const.h_init)*math.sin(const.zenith_angle)) < 1e-6

    # The perigee of this grazing line is at L = (R + h0)*cos(z0) ~ 619 km: descending before, ascending after
    assert MetSimErosion.localZenithAngle(const, 400e3) < math.pi/2
    assert MetSimErosion.localZenithAngle(const, 900e3) > math.pi/2

    # A drop speed of 1% of the speed turns the motion down by atan(0.01)
    zenith_path = MetSimErosion.localZenithAngle(const, 200e3)
    zenith_drop = MetSimErosion.localZenithAngle(const, 200e3, 4000.0, 40.0)
    assert abs((zenith_path - zenith_drop) - math.atan(0.01)) < 1e-12


def test_height_crossings_follow_the_main_fragment():
    """ The recorded state of the main fragment at a crossing must match its own time series interpolated at the
    crossing height, the crossings of a fragment come in time order, and other fragments are recorded too. """

    _, results_plain = _run(_makeConstants())

    # A height below the end of the main fragment is never crossed by it
    const = _makeConstants()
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

    assert any(not rec['main'] for rec in const.height_crossings)


def test_terminated_fragments_recorded_and_runs_repeatable():
    """ Fragments stopped with mass left are recorded with their final state and kill reason. Running the same
    Constants object twice gives the same results (entries and records are reset at the start). """

    const = _makeConstants()
    const.record_terminated = True

    # Stop above where the main fragment would end on its own, so it is stopped by h_kill with mass left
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
    """ A grazing fragment whose straight-line path climbs back above the start height is stopped and recorded as
    'escaped', instead of flying on. """

    const = _makeConstants()
    const.fragmentation_on = False
    const.fragmentation_entries = []
    const.kill_escaped = True
    const.record_terminated = True

    # Without gravity, whose drop across the path (27 km over this path) brings it down to where it stops
    const.G0 = 0.0

    # Perigee of the straight line well above the ground: (R + h_init)*sin(z) - R = 70 km
    const.zenith_angle = math.asin((const.r_earth + 70e3)/(const.r_earth + const.h_init))

    frag_main, _ = _run(const)

    records = [rec for rec in const.terminated_fragments if rec['main']]
    assert len(records) == 1
    assert records[0]['reason'] == 'escaped'
    assert records[0]['height'] > const.h_init
    assert records[0]['length'] > (const.r_earth + const.h_init)*math.cos(const.zenith_angle)
    assert frag_main.v > const.v_kill


def _budget(const, g0=MetSimErosion.G0):
    """ Run with the deposition recorded down to 30 km and return the relative differences between the initial mass
    and what is ablated plus what the terminated fragments carry (with the grains which end with them,
    mass_bins), and between the initial kinetic energy plus the work of gravity and the energy given to the air
    plus the kinetic energy of the terminated fragments, and the smallest energy given to the air in a bin. """

    const.h_kill = 30000
    const.G0 = g0
    const.record_terminated = True
    const.deposition_bin = 1000.0
    _run(const)

    mass_dep = sum(const.deposition_mass.values())
    energy_air = sum(const.deposition_energy.values())
    gravity_work = sum(const.deposition_gravity_work.values())
    mass_term = sum(rec['mass_total'] + rec['mass_bins'] for rec in const.terminated_fragments)
    energy_term = sum(0.5*(rec['mass_total'] + rec['mass_bins'])*rec['velocity']**2
        for rec in const.terminated_fragments)

    assert mass_dep > 0 and mass_term > 0

    # Everything is deposited between the start height and h_kill
    bins = np.array(list(const.deposition_mass.keys()))*const.deposition_bin
    assert bins.max() < const.h_init and bins.min() >= const.h_kill - const.deposition_bin

    energy_init = 0.5*const.m_init*const.v_init**2

    return (mass_dep + mass_term)/const.m_init - 1, (energy_air + energy_term)/(energy_init + gravity_work) - 1, \
        min(const.deposition_energy.values())/energy_init


def test_deposition_conserves_mass_and_energy():
    """ The ablated mass plus the mass of the terminated fragments is the initial mass, and the energy given to the
    air (never negative) plus the kinetic energy of the terminated fragments is the initial kinetic energy plus the
    work of gravity, with the gravity of the Earth, of Mars or none. Exactly (to rounding) for eroding fragments,
    which erode through their erosion bins (EF entries, and the erosion of the main fragment, also when its
    fragments run out of mass or are stopped). MetSimErosion makes the grains of the dust entries (D) and of the
    disruption without the bins, which loses about 1e-4 of their mass, so with them the budget closes to 2e-5. """

    for g0 in (MetSimErosion.G0, G_MARS, 0.0):

        const = _makeConstants()
        const.fragmentation_entries = [entry for entry in const.fragmentation_entries if entry.frag_type != 'D']
        mass_rel, energy_rel, air_min = _budget(const, g0)
        assert abs(mass_rel) < 1e-12 and abs(energy_rel) < 1e-12 and air_min >= 0, (g0, mass_rel, energy_rel)

        const = _makeConstants(erosion=True)
        const.disruption_on = False
        const.fragmentation_on = False
        const.fragmentation_entries = []
        mass_rel, energy_rel, air_min = _budget(const, g0)
        assert abs(mass_rel) < 1e-12 and abs(energy_rel) < 1e-12 and air_min >= 0, (g0, mass_rel, energy_rel)

        for erosion in (False, True):
            mass_rel, energy_rel, air_min = _budget(_makeConstants(erosion=erosion), g0)
            assert abs(mass_rel) < 2e-5 and abs(energy_rel) < 2e-5 and air_min >= 0, \
                (g0, erosion, mass_rel, energy_rel)

    # With gravity, the kinetic energy lost would be negative high up, where gravity speeds the fireball up more
    #   than the air slows it down: the energy given to the air is not
    const = _makeConstants()
    const.G0 = MetSimErosion.G0
    const.deposition_bin = 1000.0
    _run(const)
    kinetic_lost = {k: const.deposition_energy[k] - const.deposition_gravity_work[k]
        for k in const.deposition_energy}
    assert min(kinetic_lost.values()) < 0 <= min(const.deposition_energy.values())


def test_grains_dropped_by_a_vanishing_fragment_are_deposited():
    """ An eroding fragment which runs out of mass in the step in which it crosses h_kill drops the grains of its
    erosion bins and the mass it eroded in the step: they are deposited where it ended, with their kinetic
    energy (one time step of a 1 kg fragment, without gravity). """

    const = MetSimErosion.Constants()
    const.dt = 0.01
    const.h_init = H_INIT
    const.dens_co = DENS_CO
    const.atm_density_model = 'polynomial'
    const.zenith_angle = math.radians(45)
    const.v_kill = 2500.0
    const.h_kill = 30000.0
    const.erosion_bins_per_10mass = 2
    const.record_terminated = True
    const.deposition_bin = 1000.0
    const.G0 = 0.0
    MetSimErosion.prepareAtmDensityTable(const)

    frag = MetSimErosion.Fragment()
    frag.init(const, 1.0, 2500.0, 4000.0, 1e-8, 1.0, const.zenith_angle, 2.0, 1e-9, 1e-8)
    frag.disruption_enabled = False

    # 5 m above h_kill on the path, eroding fast enough to run out of mass in the step
    r_start = const.h_init + const.r_earth
    b = -2*r_start*math.cos(const.zenith_angle)
    c = r_start**2 - (const.r_earth + const.h_kill + 5.0)**2
    frag.length = (-b - math.sqrt(b*b - 4*c))/2
    frag.h = MetSimErosion.heightCurvature(const.h_init, const.zenith_angle, frag.length, const.r_earth)
    frag.erosion_enabled = True
    frag.erosion_coeff = 1e-4
    MetSimErosion.erodeIntoGrains(const, frag, 5e-9)

    mass_init = frag.m*frag.n_grains + MetSimErosion.erosionBinMass(frag)
    energy_init = 0.5*mass_init*frag.v**2
    const.n_active = 1
    const.deposition_grid = MetSimErosion.depositionGrid(const)

    fragments = MetSimErosion.ablateAll([frag], const)[0]

    assert (not frag.active) and (frag.m <= const.m_kill) and (frag.h < const.h_kill) and (frag.v >= const.v_kill)
    children = [f for f in fragments if f is not frag]
    _, deposition = const.deposition_grid
    mass_out = deposition[0].sum() + sum(f.m*f.n_grains for f in children)
    energy_out = deposition[1].sum() + sum(0.5*f.m*f.n_grains*f.v**2 for f in children)

    assert abs(mass_out/mass_init - 1) < 1e-12
    assert abs(energy_out/(energy_init + deposition[2].sum()) - 1) < 1e-12

def test_a_fragment_below_h_kill_reached_the_bottom():
    """ A fragment which crosses h_kill in the step in which it is also too slow is recorded as having reached the
    bottom (e.g. the ground), not as stopped in the air. """

    const = MetSimErosion.Constants()
    const.dt = 0.01
    const.h_init = H_INIT
    const.dens_co = DENS_CO
    const.atm_density_model = 'polynomial'
    const.zenith_angle = math.radians(45)
    const.h_kill = 30000.0
    const.v_kill = 5000.0
    const.record_terminated = True
    MetSimErosion.prepareAtmDensityTable(const)

    def _step(dh_above):
        frag = MetSimErosion.Fragment()
        frag.init(const, 1.0, 2500.0, 4000.0, 1e-8, 1.0, const.zenith_angle, 2.0, 1e-9, 1e-8)
        r_start = const.h_init + const.r_earth
        b = -2*r_start*math.cos(const.zenith_angle)
        c = r_start**2 - (const.r_earth + const.h_kill + dh_above)**2
        frag.length = (-b - math.sqrt(b*b - 4*c))/2
        frag.h = MetSimErosion.heightCurvature(const.h_init, const.zenith_angle, frag.length, const.r_earth)
        const.terminated_fragments = []
        const.n_active = 1
        MetSimErosion.ablateAll([frag], const)
        return const.terminated_fragments[0]['reason']

    # Too slow from the start (4 km/s below v_kill = 5 km/s): crossing h_kill in the step, or not
    assert _step(5.0) == 'h_kill'
    assert _step(5000.0) == 'v_kill'



def test_old_planet_constants_keep_their_triggers():
    """ The dynamic pressure triggers saved by earlier versions of the planetary simulation (trigger_dyn_pressure)
    are read as trigger_quantity 'dyn_pressure'. """

    const = _makeConstants()
    dir_path = tempfile.mkdtemp()
    try:
        saveConstants(const, dir_path, 'old.json')
        path = os.path.join(dir_path, 'old.json')
        with open(path) as f:
            const_json = json.load(f)
        for entry in const_json['fragmentation_entries']:
            del entry['trigger_quantity']
            del entry['trigger_value']
            entry['trigger_dyn_pressure'] = 5e5
        with open(path, 'w') as f:
            json.dump(const_json, f)

        const_loaded, _ = loadConstants(path)

    finally:
        shutil.rmtree(dir_path)

    for entry in const_loaded.fragmentation_entries:
        assert entry.trigger_quantity == 'dyn_pressure' and entry.trigger_value == 5e5


def test_inputs_of_the_options_are_checked():
    """ A trigger without its value or an unknown trigger is refused before the run; one height, or unsorted
    heights, can be recorded (in time order); numpy values are saved to JSON; the deposition grid stays finite with
    h_kill at minus infinity. """

    const = _makeConstants()
    const.fragmentation_entries[0].trigger_quantity = 'dyn_pressure'
    try:
        _run(const)
        assert False, "A trigger without a value must be refused"
    except ValueError:
        pass

    const = _makeConstants()
    const.fragmentation_entries[0].trigger_quantity = 'pressure'
    const.fragmentation_entries[0].trigger_value = 1e5
    try:
        _run(const)
        assert False, "An unknown trigger must be refused"
    except ValueError:
        pass

    const = _makeConstants()
    const.record_heights = 45000.0
    _run(const)
    assert [rec['height'] for rec in const.height_crossings if rec['main']] == [45000.0]

    const = _makeConstants()
    const.record_heights = np.array([30000.0, 70000.0, 45000.0])
    const.deposition_bin = np.int64(1000)
    _run(const)
    times = [rec['time'] for rec in const.height_crossings if rec['main']]
    assert times == sorted(times) and len(times) == 3

    dir_path = tempfile.mkdtemp()
    try:
        const.record_heights = np.array([30000.0, 70000.0])
        saveConstants(const, dir_path, 'numpy.json')
        const_loaded, _ = loadConstants(os.path.join(dir_path, 'numpy.json'))
    finally:
        shutil.rmtree(dir_path)
    assert const_loaded.record_heights == [30000.0, 70000.0] and const_loaded.deposition_bin == 1000

    const = _makeConstants()
    const.h_kill = -math.inf
    const.v_kill = 5000
    const.deposition_bin = 1000.0
    _run(const)
    assert len(const.deposition_mass) > 0


def test_pieces_made_below_a_crossed_height_carry_it():
    """ A fragment keeps the lowest recorded height it crossed, and the fragments made from it afterwards take it
    over (if the ground were at that height they would not exist): the records of the stopped fragments carry it,
    so that a study per ground elevation does not count them as ending above it. """

    const = _makeConstants()
    const.record_terminated = True
    const.record_heights = [45000.0]
    _run(const)

    # The F entry at 40 km splits the main fragment after it crossed 45 km
    pieces_f = [rec for rec in const.terminated_fragments if (not rec['main']) and (rec['complex_id'] == 4)]
    assert len(pieces_f) > 0
    assert all(rec['lowest_height_crossed'] == 45000.0 for rec in pieces_f)

    # The grains of the dust released at 42 km are made below 45 km too, the eroding fragments of 60 and 50 km
    #   above it
    main = [rec for rec in const.terminated_fragments if rec['main']]
    assert main[0]['lowest_height_crossed'] == 45000.0
    early = [rec for rec in const.terminated_fragments if rec['complex_id'] in (1, 2) and (not rec['grain'])]
    assert all(rec['lowest_height_crossed'] in (None, 45000.0) for rec in early)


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
    rho = [MetSimErosion.atmDensity(MetSimErosion.heightCurvature(const.h_init, const.zenith_angle, length,
        const.r_earth), const) for length in lengths]
    expected = 0.5*const.v_init**2*np.trapz(rho, lengths)

    assert abs(const.main_energy_per_area/expected - 1) < 0.003

    area_per_mass = const.shape_factor*const.rho**(-2/3.0)*const.m_init**(-1/3.0)
    assert abs(const.main_energy_per_mass/(const.main_energy_per_area*area_per_mass) - 1) < 1e-6


def test_planet_constants_round_trip_through_json():
    """ The constants of a planet run (gravity, records, triggers, also never reached ones) are kept by a JSON
    file of GUI.saveConstants loaded with loadConstants, without the records of the run, and reproduce the run. """

    const = _recordAll(_makeConstants())
    const.G0 = G_MARS
    const.kill_escaped = True
    for entry in const.fragmentation_entries:
        entry.trigger_quantity = 'energy_per_mass'
        entry.trigger_value = 2e6
    const.fragmentation_entries[-1].trigger_value = math.inf

    _, results = _run(const)
    assert len(const.terminated_fragments) > 0

    dir_path = tempfile.mkdtemp()
    try:
        saveConstants(const, dir_path, 'planet_run.json')
        const_loaded, const_json = loadConstants(os.path.join(dir_path, 'planet_run.json'))

    finally:
        shutil.rmtree(dir_path)

    assert const_json['terminated_fragments'] == [] and const_json['height_crossings'] == []
    assert const_loaded.G0 == G_MARS and const_loaded.kill_escaped and const_loaded.record_terminated
    assert [(e.trigger_quantity, e.trigger_value) for e in const_loaded.fragmentation_entries] \
        == [(e.trigger_quantity, e.trigger_value) for e in const.fragmentation_entries]

    const_loaded.dens_co = np.array(const_loaded.dens_co)
    _, results_loaded = _run(const_loaded)
    np.testing.assert_array_equal(results_loaded, results)



if __name__ == "__main__":

    test_records_do_not_change_the_run()
    test_planet_physics_is_the_reference_loop()
    test_gravity_from_constants()
    test_dyn_pressure_trigger_reproduces_height_trigger()
    test_unreached_trigger_never_fires()
    test_any_trigger_quantity_reproduces_height_trigger()
    test_atm_density_table_exponential()
    test_atm_table_matches_polynomial()
    test_local_zenith_angle_follows_the_straight_line()
    test_height_crossings_follow_the_main_fragment()
    test_terminated_fragments_recorded_and_runs_repeatable()
    test_grazing_fragment_leaving_the_atmosphere_is_stopped()
    test_deposition_conserves_mass_and_energy()
    test_grains_dropped_by_a_vanishing_fragment_are_deposited()
    test_a_fragment_below_h_kill_reached_the_bottom()
    test_old_planet_constants_keep_their_triggers()
    test_inputs_of_the_options_are_checked()
    test_pieces_made_below_a_crossed_height_carry_it()
    test_received_energy_matches_analytic_integral()
    test_planet_constants_round_trip_through_json()

    print("All MetSimPlanet tests passed.")
