""" Tests of the light of the iron fireball model of Borovicka et al. (2026): the luminous efficiency of irons
(MetSim type 10, their Eq. 1) and the light of the deceleration from the net loss of speed, the deceleration by
the air less the gain from gravity along the path (Constants.lum_net_deceleration).

Reference: Borovicka J., Spurny P., Shrbeny L., Zmija M. (2026), The 2026 iron meteorite fall near Zadzim
    (Poland) and atmospheric ablation of iron meteoroids, A&A, arXiv:2611.32268.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_MetSimIronLight.py -v
"""

from __future__ import print_function, division, absolute_import

import math
import os
import xml.etree.ElementTree as ET

import numpy as np

from wmpl.MetSim.MetSimErosion import Constants, runSimulation, atmDensityPoly, G0
from wmpl.MetSim.MetSimErosionCyTools import luminousEfficiency
from wmpl.Utils.AtmosphereDensity import fitAtmPoly
from wmpl.Utils.TrajConversions import date2JD


# Directory of the MetSim package
METSIM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MASSES = (1e-6, 1e-3, 1.0, 650.0)



def ironEfficiency(v):
    """ Eq. 1 of Borovicka et al. (2026), written out independently of MetSim.

    Arguments:
        v: [float] Speed (km/s).

    Return:
        [float] Luminous efficiency (percent).
    """

    if v < 6.0:
        return 2.12*(v/6.0)**6

    elif v < 12.0:
        return 12.0*(v/12.0)**2.5

    elif v < 20.0:
        return v

    return 20.0*(v/20.0)**0.5



def bodyConstants(net_deceleration):
    """ Constants of a large iron body which does not lose mass, so that all of its light comes from the
        deceleration, with the iron luminous efficiency.

    Arguments:
        net_deceleration: [bool] Radiate only the net loss of speed by the deceleration.

    Return:
        const: [Constants object] Constants of the body.
    """

    const = Constants()

    # Fit the atmosphere density over the whole flight
    const.h_init = 120000.0
    const.dens_co = fitAtmPoly(np.radians(52.0), np.radians(18.7), 10000, const.h_init, \
        date2JD(2026, 4, 17, 18, 54, 0))

    const.m_init = 20.0
    const.v_init = 13000.0
    const.zenith_angle = np.radians(21.0)
    const.sigma = 0.0
    const.rho = 7500.0
    const.rho_grain = 7500.0
    const.gamma = 0.7
    const.shape_factor = 1.0
    const.lum_eff_type = 10
    const.lum_net_deceleration = net_deceleration
    const.erosion_on = False
    const.disruption_on = False
    const.fragmentation_on = False
    const.h_kill = 30000.0
    const.v_kill = 2000.0

    return const



def runBody(const):
    """ Run the body and return its heights (m), speeds (m/s) and luminosities (W). """

    _, results_list, _ = runSimulation(const)
    results = np.array(results_list, dtype=float)

    return results[:, 17], results[:, 19], results[:, 1]



def testIronEfficiencyIsEquationOne():
    """ Type 10 is Eq. 1, 15 % at 15 km/s and 2 % at 6 km/s, continuous at 12 and 20 km/s and with no mass
    dependence. """

    for v in (2.38, 4.0, 5.99, 6.01, 9.0, 11.99, 12.01, 13.1, 15.0, 19.99, 20.01, 33.0, 70.0):
        for mass in MASSES:
            assert math.isclose(100*luminousEfficiency(10, 0.0, 1000*v, mass), ironEfficiency(v), \
                rel_tol=1e-12), (v, mass)

    assert math.isclose(luminousEfficiency(10, 0.0, 15000.0, 1.0), 0.15, rel_tol=1e-12)
    assert abs(luminousEfficiency(10, 0.0, 6000.0, 1.0) - 0.0212) < 1e-4

    # Eq. 1 is continuous at 12 and 20 km/s, and steps by 0.07 % of its value at 6 km/s (2.12 for 2.1213)
    for v_edge in (12000.0, 20000.0):
        assert math.isclose(luminousEfficiency(10, 0.0, v_edge - 1e-6, 1.0), \
            luminousEfficiency(10, 0.0, v_edge + 1e-6, 1.0), rel_tol=1e-9)
    assert abs(luminousEfficiency(10, 0.0, 6000.0 + 1e-6, 1.0)/luminousEfficiency(10, 0.0, 6000.0 - 1e-6, 1.0) \
        - 1) < 1e-3



def testGUIListsTheIronType():
    """ The eleventh item of the list of luminous efficiencies of the GUI is type 10. """

    tree = ET.parse(os.path.join(METSIM_DIR, 'GUI.ui'))
    combo = [w for w in tree.iter('widget') if w.get('name') == 'lumEffComboBox'][0]
    items = [item.find('property/string').text for item in combo.findall('item')]
    assert len(items) == 11
    assert items[10] == "Borovicka et al. (2026) irons"



def testNetDecelerationIsOffByDefault():
    """ Without the option, and with constants made before it existed, the light is that of the full
    deceleration. """

    assert Constants().lum_net_deceleration is False

    const_default = bodyConstants(False)
    const_old = bodyConstants(False)
    del const_old.lum_net_deceleration

    _, _, lum_default = runBody(const_default)
    _, _, lum_old = runBody(const_old)

    assert np.array_equal(lum_default, lum_old)
    assert np.all(lum_default[1:] > 0)



def testNetDecelerationRemovesTheGainFromGravity():
    """ A body which does not lose mass radiates only its deceleration: with the option, nothing while gravity
    along the path outweighs the drag, and below that the fraction of the light of the full deceleration which
    the drag less gravity leaves. """

    const_full = bodyConstants(False)
    const_net = bodyConstants(True)

    ht, vel, lum_full = runBody(const_full)
    ht_net, vel_net, lum_net = runBody(const_net)

    # The option changes only the light, not the motion
    assert np.array_equal(ht, ht_net)
    assert np.array_equal(vel, vel_net)

    # Deceleration by the air and gravity along the path, in the middle of the step of every point
    k_shape = const_full.gamma*const_full.shape_factor*const_full.rho**(-2/3.0)
    ht_mid = 0.5*(ht[1:] + ht[:-1])
    vel_mid = 0.5*(vel[1:] + vel[:-1])
    rho_atm = np.array([atmDensityPoly(h, const_full.dens_co) for h in ht_mid])
    drag = k_shape*rho_atm*vel_mid**2/const_full.m_init**(1/3.0)
    gravity = G0/(1 + ht_mid/const_full.r_earth)**2*np.cos(const_full.zenith_angle)

    # Above the height where the drag equals gravity along the path, no light
    above = drag < 0.9*gravity
    assert above.sum() > 100
    assert np.all(lum_net[1:][above] == 0)
    assert np.all(lum_full[1:][above] > 0)

    # Below it, the light of the drag less gravity
    below = drag > 1.5*gravity
    assert below.sum() > 100
    ratio = lum_net[1:][below]/lum_full[1:][below]
    assert np.allclose(ratio, 1 - gravity[below]/drag[below], atol=0.01)



if __name__ == "__main__":

    testIronEfficiencyIsEquationOne()
    testGUIListsTheIronType()
    testNetDecelerationIsOffByDefault()
    testNetDecelerationRemovesTheGainFromGravity()

    print("All tests passed")
