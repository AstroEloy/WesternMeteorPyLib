""" Tests of the Earth against planet comparison of PlanetEntryTriggers. """

from __future__ import print_function, division, absolute_import

import numpy as np

from wmpl.MetSim.PlanetEntryTriggers import halfEnergyHeight
from wmpl.MetSim.PlanetEntryMonteCarlo import DEPOSITION_BIN


def test_half_energy_height():
    """ The height below which half of the entry energy has been given to the air, interpolated between the tops
    of the deposition bins. """

    # 100 MJ of entry energy; 10 MJ in each of the 4 lowest bins (0-1000 m), then 60 MJ in the 5th
    dep = {'dep_bottom_m': 0.0, 'entry_energy_MJ': 100.0,
        'dep_energy_MJ': np.array([10.0, 10.0, 10.0, 10.0, 60.0, 0.0])}

    # 40 MJ below 1000 m (top of the 4th bin), 100 MJ below 1250 m: half (50 MJ) at 1000 + 250*10/60 m
    assert abs(halfEnergyHeight(dep) - (1000.0 + DEPOSITION_BIN*10/60)/1000) < 1e-12
    assert abs(halfEnergyHeight(dep, fraction=0.2) - 0.5) < 1e-12



if __name__ == "__main__":

    test_half_energy_height()

    print("All PlanetEntryTriggers tests passed.")
