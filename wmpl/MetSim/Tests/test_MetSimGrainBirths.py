""" Tests of the birth of the grains in the records of MetSimErosion (Constants.record_terminated, record_heights):
where every grain group was released and by which fragment, kept for the lateral separation of the grains
(PlanetEntryClusters). Checks that:

    - with the records of a run, every grain group has its birth: the main fragment for the grains it erodes, the
      new fragment of an EF entry that erodes them (with which of the new fragments it is), and the auxiliary
      fragment of a dust entry; released before it is recorded, and as heavy then as it is later or heavier; the
      fragments that are not grains have none
    - without the records, no birth is kept

Run under pytest, or directly:

    python -m wmpl.MetSim.Tests.test_MetSimGrainBirths
"""

from __future__ import print_function, division, absolute_import

import contextlib
import io
import math

import numpy as np

import wmpl.MetSim.MetSimErosion as MetSimErosion
from wmpl.MetSim.GUI import FragmentationEntry
from wmpl.Utils.AtmosphereDensity import fitAtmPoly
from wmpl.Utils.TrajConversions import date2JD


H_INIT = 180000.0
DENS_CO = fitAtmPoly(np.radians(45.3), np.radians(18.1), 15000, H_INIT, date2JD(2020, 4, 20, 16, 15, 0))



def _makeConstants():
    """ A 2 kg, 15 km/s fireball eroding from 100 km into grains of 1 mg to 0.1 g, with an EF entry of two eroding
    fragments, a dust entry and an F entry of three fragments; every fragment crossing 60, 45 or 30 km recorded. """

    const = MetSimErosion.Constants()

    const.dt = 0.01
    const.h_init = H_INIT
    const.dens_co = DENS_CO
    const.P_0m = 1500
    const.m_init = 2.0
    const.rho = 2500
    const.rho_grain = 3000
    const.v_init = 15000
    const.sigma = 0.005/1e6
    const.zenith_angle = math.radians(45)
    const.lum_eff_type = 7
    const.erosion_bins_per_10mass = 2
    const.v_kill = 2500
    const.h_kill = 15000

    const.erosion_on = True
    const.erosion_height_start = 100000
    const.erosion_coeff = 0.02/1e6
    const.erosion_height_change = 0
    const.erosion_mass_index = 2.0
    const.erosion_mass_min = 1e-6
    const.erosion_mass_max = 1e-4
    const.disruption_on = False

    const.fragmentation_on = True
    const.fragmentation_entries = [
        FragmentationEntry("EF", 60000, 2, 20.0, None, None, 1e-7, 1e-6, 1e-4, 2.0),
        FragmentationEntry("D",  50000, None, 10.0, None, None, None, 1e-6, 1e-4, 2.0),
        FragmentationEntry("F",  40000, 3, 25.0, None, None, None, None, None, None),
        ]

    const.record_terminated = True
    const.record_heights = [60000.0, 45000.0, 30000.0]

    return const


def _run(const):

    with contextlib.redirect_stdout(io.StringIO()):
        MetSimErosion.runSimulation(const, compute_wake=False)

    return const


def test_grains_are_recorded_with_their_birth():
    """ Every grain group recorded has its birth, from the fragment that released it. """

    const = _run(_makeConstants())
    entries = {entry.frag_type: entry for entry in const.fragmentation_entries}
    ef_id, d_id = entries['EF'].id, entries['D'].id

    records = const.height_crossings + const.terminated_fragments
    grains = [rec for rec in records if rec['grain']]
    assert len(grains) > 100

    parents = set()
    for rec in grains:
        birth = rec['birth']
        assert birth is not None
        assert birth['length'] <= rec['length'] + 1e-6 and birth['height'] >= rec['height'] - 1e-6
        assert birth['mass'] >= rec['mass'] and birth['rho'] == const.rho_grain

        # (The parent can be lighter than the grain: an ending fragment releases the grains left in its bins)
        assert birth['parent_mass'] > 0

        if birth['parent_main']:
            parents.add('main')
            assert birth['parent_complex_id'] is None and birth['parent_serial'] is None
        elif birth['parent_complex_id'] == ef_id:
            parents.add(('EF', birth['parent_serial']))
        else:
            assert birth['parent_complex_id'] == d_id and birth['parent_serial'] is None
            parents.add('D')

    # The main fragment, both eroding fragments of the EF entry and the dust entry release grains
    assert parents == {'main', ('EF', 0), ('EF', 1), 'D'}

    # The fragments that are not grains (the main fragment, and the new fragments of the EF and F entries) have no
    #   birth (only what spawnGrains releases has one: grains, and the fragments of a disruption)
    others = [rec for rec in records if not rec['grain']]
    assert {rec['complex_id'] for rec in others} == {None, ef_id, entries['F'].id}
    assert all(rec['birth'] is None for rec in others)


def test_no_birth_without_records():
    """ A grain released in a run without records does not keep its birth. """

    const = _makeConstants()
    frag = MetSimErosion.Fragment()
    frag.init(const, 1.0, const.rho, const.v_init, const.sigma, const.gamma, const.zenith_angle,
        const.erosion_mass_index, const.erosion_mass_min, const.erosion_mass_max)
    frag.main = True

    const.record_terminated = False
    const.record_heights = None
    child = MetSimErosion.spawnGrains(const, frag, 1e-4, 3)
    assert getattr(child, 'birth', None) is None

    const.record_terminated = True
    child = MetSimErosion.spawnGrains(const, frag, 1e-4, 3)
    assert child.birth['mass'] == 1e-4 and child.birth['parent_mass'] == 1.0 and child.birth['parent_main']



if __name__ == "__main__":

    test_grains_are_recorded_with_their_birth()
    test_no_birth_without_records()
