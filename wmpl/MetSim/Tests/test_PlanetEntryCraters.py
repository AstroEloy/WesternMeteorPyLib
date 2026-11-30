""" Tests of the crater scaling of PlanetEntryCraters. """

from __future__ import print_function, division, absolute_import

import math

import numpy as np

from wmpl.MetSim.PlanetEntryCraters import craterDiameter, MARS_REGOLITH, MIN_CRATER_SPEED


def test_perseverance_balance_mass_craters():
    """ The 77.5 kg tungsten cruise balance masses of Perseverance hit Mars at about 3.8 km/s, 10 deg from the
    horizontal, and made craters about 6 m across; the three parameter sets give 4.7-5.0 m, within 25%. """

    for params, expected in (('williams2014', 4.8), ('kite2014', 4.7), ('collins2022', 4.95)):
        diameter = craterDiameter(77.5, 3816.0, 10.0, 19250.0, params=params)
        assert abs(diameter - expected) < 0.05
        assert abs(diameter/6.0 - 1) < 0.25


def test_strength_regime_closed_form():
    """ With gravity negligible, the crater volume follows the strength-regime power law in the vertical speed
    (pi_V = K1 (K2 pi3 ratio^((6 nu - 2)/(3 mu)))^(-3 mu/2)), so D scales as (m/rho_t)^(1/3) (v sin a)^(mu). """

    p = dict(MARS_REGOLITH['williams2014'])
    p_no_gravity = dict(p)
    mass, rho_imp = 0.6, 2100.0

    d_full = craterDiameter(mass, 4000.0, 40.0, rho_imp, g=1e-9, params=p_no_gravity)

    u = 4000.0*math.sin(math.radians(40.0))
    ratio = p['rho_target']/rho_imp
    pi3 = p['Y']/(p['rho_target']*u**2)
    pi_v = p['K1']*(p['K2']*pi3*ratio**((6*p['nu'] - 2)/(3*p['mu'])))**(-3*p['mu']/2)
    d_closed = 2*p['rim_factor']*p['Kr']*(pi_v*mass/p['rho_target'])**(1/3)

    assert abs(d_full/d_closed - 1) < 1e-9

    # Only the vertical speed matters
    assert abs(craterDiameter(mass, 4000.0, 40.0, rho_imp) - craterDiameter(mass, u, 90.0, rho_imp)) < 1e-12


def test_no_crater_below_the_minimum_speed():
    """ Slow landings make no hypervelocity crater, and the size grows with the mass and the speed. """

    d = craterDiameter(np.array([0.6, 0.6, 0.6, 1.2]), np.array([MIN_CRATER_SPEED - 1, 1000.0, 3000.0, 3000.0]),
        45.0, 2100.0)

    assert np.isnan(d[0])
    assert d[1] < d[2] < d[3]
    assert np.isnan(craterDiameter(0.0, 3000.0, 45.0, 2100.0))



if __name__ == "__main__":

    test_perseverance_balance_mass_craters()
    test_strength_regime_closed_form()
    test_no_crater_below_the_minimum_speed()

    print("All PlanetEntryCraters tests passed.")
