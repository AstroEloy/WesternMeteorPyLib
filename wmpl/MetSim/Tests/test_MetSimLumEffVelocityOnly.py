""" Tests of the luminous efficiency type 9 of MetSim: the velocity function of Revelle & Ceplecha (2001)
without the mass term, scaled to the given value at 15 km/s (the custom efficiency of Borovicka's fireball
model).

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_MetSimLumEffVelocityOnly.py -v
"""

from __future__ import print_function, division, absolute_import

import math
import os
import xml.etree.ElementTree as ET

import numpy as np

from wmpl.MetSim.MetSimErosionCyTools import luminousEfficiency

# Directory of the MetSim package
METSIM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPEEDS = (3000.0, 8000.0, 11000.0, 14035.0, 15000.0, 20000.0, 25371.0, 25373.0, 40000.0, 70000.0)
MASSES = (1e-6, 1e-3, 1.0, 650.0)


def testValueAtFifteenKilometresPerSecond():
    """ At 15 km/s the efficiency is the given one, whatever the mass. """

    for lum_eff in (0.7, 4.0):
        for mass in MASSES:
            assert math.isclose(luminousEfficiency(9, lum_eff, 15000.0, mass), lum_eff/100.0, rel_tol=1e-12)


def testVelocityDependenceIsThatOfRevelleCeplecha():
    """ The ratio between two speeds is that of the Revelle & Ceplecha (2001) types 1-3, on both branches
    (their mass term cancels), and there is no mass dependence. """

    for lum_type in (1, 2, 3):
        for v in SPEEDS:
            for mass in MASSES:
                ratio = luminousEfficiency(lum_type, 0.0, v, mass) \
                    /luminousEfficiency(lum_type, 0.0, 15000.0, mass)
                assert math.isclose(luminousEfficiency(9, 4.0, v, mass), 0.04*ratio, rel_tol=1e-12), \
                    (lum_type, v, mass)

    # 4 % at 15 km/s gives 3.66 % at the speed of 2023 CX1, 14.035 km/s, and 0.34 % at 5 km/s
    assert abs(luminousEfficiency(9, 4.0, 14035.0, 1.0) - 0.03661) < 5e-5
    assert abs(luminousEfficiency(9, 4.0, 5000.0, 1.0) - 0.00337) < 5e-5
    assert len(set(luminousEfficiency(9, 4.0, 13000.0, mass) for mass in MASSES)) == 1


def testGUIListsTheType():
    """ The tenth item of the list of luminous efficiencies of the GUI is type 9, whose value at 15 km/s is
    entered in the box of the constant efficiency. """

    tree = ET.parse(os.path.join(METSIM_DIR, 'GUI.ui'))
    combo = [w for w in tree.iter('widget') if w.get('name') == 'lumEffComboBox'][0]
    items = [item.find('property/string').text for item in combo.findall('item')]
    assert len(items) == 10
    assert items[9].startswith('R&C (2001) velocity')

    source = open(os.path.join(METSIM_DIR, 'GUI.py')).read()
    assert source.count("self.inputLumEff.setDisabled(self.const.lum_eff_type not in (0, 9))") == 2
    assert "if self.const.lum_eff_type in (0, 9):" in source


if __name__ == "__main__":

    testValueAtFifteenKilometresPerSecond()
    testVelocityDependenceIsThatOfRevelleCeplecha()
    testGUIListsTheType()

    print("All tests passed")
