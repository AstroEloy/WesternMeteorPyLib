""" Tests of the fragmentation entries with a parent (fragments fragmented again) in the planetary runs: the triggers
of such an entry are the quantities of the fragment it is applied to, the peak of the dynamic pressure is that of
the fragment, every application is recorded as an event of the crater clusters, and the deflections of a fragment
made from a fragment of another entry include those of that fragment.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_PlanetEntryFragmentTree.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np

import wmpl.MetSim.MetSimErosion as MetSimErosion
from wmpl.MetSim.GUI import FragmentationEntry, SimulationResults
from wmpl.MetSim.PlanetEntry import entriesAfterDynPressurePeak
from wmpl.MetSim.PlanetEntryClusters import entryEvents, separationKicks, kickHistory
from wmpl.Utils.AtmosphereDensity import getAtmDensityTable
from wmpl.Utils.TrajConversions import date2JD



def treeConstants(child_height, child_gamma=None):
    """ A 100 kg meteoroid at 15 km/s which gives up two fragments of 10 kg at 60 km, each of them losing 40 % of its
    mass as dust at child_height, with the records of the planetary runs on.

    Arguments:
        child_height: [float] Height of the dust entry of the fragments (m).

    Keyword arguments:
        child_gamma: [float] Drag coefficient of the two fragments, None to keep that of the meteoroid.

    Return:
        const: [Constants object]
    """

    const = MetSimErosion.Constants()
    const.erosion_on = False
    const.disruption_on = False
    const.fragmentation_on = True
    const.m_init = 100.0
    const.v_init = 15000.0
    const.rho = 3400.0
    const.sigma = 0.005e-6
    const.h_init = 100000.0
    const.h_kill = 15000.0
    const.v_kill = 3000.0
    const.zenith_angle = np.radians(30.0)
    const.record_terminated = True

    # MSIS atmosphere of the Earth
    const.atm_density_model = 'table'
    const.atm_table_ht, const.atm_table_log10_rho = getAtmDensityTable(np.radians(45.0), np.radians(0.0), 0.0, \
        180e3, date2JD(2020, 1, 1, 0, 0, 0))
    const.fragmentation_entries = [
        FragmentationEntry("F", 60000.0, 2, 20.0, None, child_gamma, None, None, None, None, name="G"),
        FragmentationEntry("D", child_height, None, 40.0, None, None, None, 1e-4, 1e-4, None, parent="G")]

    return const



def runResults(const):
    """ Run the simulation and return what the planetary analysis reads from a run. """

    frag_main, results_list, wake_results = MetSimErosion.runSimulation(const)

    return SimulationResults(const, frag_main, results_list, wake_results)



def testTriggersOfAnEntryWithAParentAreThoseOfItsFragment():
    """ Pinned to the dynamic pressure, the energy per unit mass or per unit area that its fragment had when it was
    performed at its height, an entry with a parent is performed again at the same height. The energy per unit mass
    of the fragments, a fifth of the main fragment's mass, is not that of the main fragment. """

    # An entry of the main fragment at the same height, which changes nothing, records the main fragment's energy
    const = treeConstants(40000.0)
    const.fragmentation_entries.append(FragmentationEntry("M", 40000.0, None, None, None, None, None, None, None, \
        None))
    MetSimErosion.runSimulation(const)
    entry = const.fragmentation_entries[1]
    assert entry.done

    # The fragments received more energy per unit mass than the main fragment by then
    assert entry.energy_per_mass > 1.3*const.fragmentation_entries[2].energy_per_mass

    for trigger in ('dyn_pressure', 'energy_per_mass', 'energy_per_area'):

        const_trigger = treeConstants(40000.0)
        const_trigger.fragmentation_entries[1].height = 1e6
        const_trigger.fragmentation_entries[1].trigger_quantity = trigger
        const_trigger.fragmentation_entries[1].trigger_value = getattr(entry, trigger)*(1 - 1e-12)

        MetSimErosion.runSimulation(const_trigger)
        entry_trigger = const_trigger.fragmentation_entries[1]

        assert entry_trigger.done
        assert entry_trigger.fragmentation_height == entry.fragmentation_height
        assert len(entry_trigger.applications) == 2



def testFragmentStartsWithTheEnergyOfItsParent():
    """ A fragment starts with the energy its parent received before it was made: pinned to a little more than the
    energy per unit area of the main fragment at the split, the dust entry of the fragments is performed right
    below it. """

    const = treeConstants(40000.0)
    MetSimErosion.runSimulation(const)
    energy_split = const.fragmentation_entries[0].energy_per_area

    const_trigger = treeConstants(40000.0)
    const_trigger.fragmentation_entries[1].height = 1e6
    const_trigger.fragmentation_entries[1].trigger_quantity = 'energy_per_area'
    const_trigger.fragmentation_entries[1].trigger_value = 1.001*energy_split

    MetSimErosion.runSimulation(const_trigger)
    entry = const_trigger.fragmentation_entries[1]

    assert entry.done
    assert 59500.0 < entry.fragmentation_height < 60000.0



def testFragmentsOfAllApplicationsAreNumberedInTurn():
    """ An F entry applied to the two fragments of its parent makes four fragments, numbered 0 to 3, the second
    application from 2. """

    const = treeConstants(40000.0)
    const.fragmentation_entries[1] = FragmentationEntry("F", 40000.0, 2, 40.0, None, None, None, None, None, None, \
        parent="G")
    MetSimErosion.runSimulation(const)
    entry = const.fragmentation_entries[1]

    assert sorted([frag.serial for frag in entry.fragments]) == [0, 1, 2, 3]
    assert [app['first_serial'] for app in entry.applications] == [0, 2]
    assert [app['parent_serial'] for app in entry.applications] == [0, 1]



def testDynamicPressurePeakOfTheFragment():
    """ A dust entry of the fragments performed while their dynamic pressure still rises is not after the peak; one
    performed low, after the fragments (of a high drag coefficient) slowed down, is. """

    for child_height, after_peak in ((40000.0, False), (29000.0, True)):

        results = runResults(treeConstants(child_height, child_gamma=3.0))
        entry = results.const.fragmentation_entries[1]
        assert entry.done

        assert entry.dyn_pressure_peak >= entry.dyn_pressure
        assert (1 in entriesAfterDynPressurePeak(results)) == after_peak



def testEveryApplicationIsAnEvent():
    """ The dust entry of the two fragments gives two events, at the places of the fragments, applied to the
    fragments 0 and 1 of the parent entry; the parent entry gives one event, applied to the main fragment. """

    results = runResults(treeConstants(40000.0))
    events = entryEvents(results)

    assert [ev['id'] for ev in events] == [0, 1, 1]
    assert [(ev['parent_cid'], ev['parent_serial'], ev['first_serial']) for ev in events] \
        == [(-1, -1, 0), (0, 0, 0), (0, 1, 1)]

    # Each application took 40 % of the mass of its fragment, at its height
    for ev, app in zip(events[1:], results.const.fragmentation_entries[1].applications):
        assert np.isclose(ev['mass'], 0.4*ev['parent_mass'], rtol=1e-12, atol=0)
        assert ev['height'] == app['height'] < 40000.0



def testDeflectionsOfAFragmentOfAFragment():
    """ A fragment made from the second fragment of another entry has the deflection of that fragment, its own, and
    nothing of the first fragment; the fragment it was made from recoils, the main fragment does not. """

    def _event(eid, number, length, parent_cid, parent_serial, first_serial, parent_mass, mass):
        return {'id': eid, 'type': 'F', 'number': number, 'time': length/1e4, 'length': length, 'height': 0.0,
            'height_track': 0.0, 'velocity': 15000.0, 'air_density': 1e-3, 'parent_mass': parent_mass, 'mass': mass,
            'parent_cid': parent_cid, 'parent_serial': parent_serial, 'first_serial': first_serial}

    events = [_event(0, 2, 1000.0, -1, -1, 0, 100.0, 20.0), _event(1, 1, 3000.0, 0, 1, 0, 10.0, 4.0)]
    main_kicks, child_kicks = separationKicks(events, 3400.0, np.random.default_rng(1))

    # The main fragment recoiled only from the first entry
    assert [s for _, s, _ in main_kicks] == [1000.0]

    grandchild = kickHistory(False, 1, 0, events, main_kicks, child_kicks)
    assert [s for s, _ in grandchild] == [1000.0, 3000.0]
    assert np.allclose(grandchild[0][1], child_kicks[(0, 1)][2])
    assert np.allclose(grandchild[1][1], child_kicks[(1, 0)][2])

    # The second fragment of the first entry recoiled from the split, the first one did not
    second = kickHistory(False, 0, 1, events, main_kicks, child_kicks)
    assert [s for s, _ in second] == [1000.0, 3000.0]
    assert np.allclose(second[1][1], child_kicks[(0, 1, 'recoil')][0][2])
    assert [s for s, _ in kickHistory(False, 0, 0, events, main_kicks, child_kicks)] == [1000.0]

    # Momentum: the pair of the second split separates from the motion of the fragment before it
    m_child, m_parent = 4.0, 6.0
    momentum = m_child*(grandchild[1][1]) + m_parent*(second[1][1])
    assert np.allclose(momentum, 0.0, atol=1e-15)



if __name__ == "__main__":

    testTriggersOfAnEntryWithAParentAreThoseOfItsFragment()
    testFragmentStartsWithTheEnergyOfItsParent()
    testFragmentsOfAllApplicationsAreNumberedInTurn()
    testDynamicPressurePeakOfTheFragment()
    testEveryApplicationIsAnEvent()
    testDeflectionsOfAFragmentOfAFragment()

    print("All tests passed")
