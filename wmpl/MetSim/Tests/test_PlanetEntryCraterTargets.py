""" Tests of the targets of PlanetEntryCraters: the regolith (the default), the bedrock and a layer of
regolith over bedrock. """

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

from wmpl.MetSim.PlanetEntryCraters import craterDiameter, homogeneousDiameter, layeredDiameter, \
    targetKeywords, targetLabel, MARS_REGOLITH, MARS_ROCK, NOMINAL_ROCK, LAYER_REGOLITH, LAYER_WALL_ANGLE


# Main masses of the stored Monte Carlo of Zadzim and 2023 CX1 (dark flight stage, fates_k_matched.npz): mass
#   (kg), impact speed (m/s), angle from the horizontal (deg), impactor density (kg/m^3), and the rim
#   diameters (m) saved there for the soil of Collins et al. (2022) and the regolith of Williams et al. (2014)
STORED_CRATERS = (
    (17.77755813206389, 9361.196126404277, 39.7182298136754, 7500.0, 6.935752417616121, 6.6790712355531285),
    (3.956670123754129, 9065.402093647765, 22.728232510095694, 7500.0, 3.448855068159303, 3.3163795879774853),
    (649.9140950552087, 10655.962866380161, 39.67995623033512, 3300.0, 21.35109916232289, 20.639569444991686),
    (230.08943866525223, 8963.644262067444, 38.82060470367847, 3300.0, 14.424759188815642, \
        13.923180038089734),
    )


def _impactGrid():
    """ Masses of 1 g to 1 t, speeds of 0.5 to 15 km/s, angles of 10 to 90 deg and the densities of the four
    falls. """

    mass, speed, angle, rho = np.meshgrid(np.logspace(-3, 3, 13), np.linspace(500.0, 15000.0, 9),
        np.array([10.0, 30.0, 60.0, 90.0]), np.array([2100.0, 3300.0, 3400.0, 7500.0]), indexing='ij')

    return mass.ravel(), speed.ravel(), angle.ravel(), rho.ravel()


def testDefaultTargetReproducesStoredCraters():
    """ The default target, and the regolith target named by its key, give the rim diameters saved by the
    stored Monte Carlo to the last bit. """

    for mass, speed, angle, rho, d_collins, d_williams in STORED_CRATERS:
        assert craterDiameter(mass, speed, angle, rho, params='collins2022') == d_collins
        assert craterDiameter(mass, speed, angle, rho, **targetKeywords('collins2022')) == d_collins
        assert craterDiameter(mass, speed, angle, rho, target='regolith', params='collins2022') == d_collins
        assert craterDiameter(mass, speed, angle, rho) == d_williams


def testRockGivesSmallerCraters():
    """ For every impact of the grid, the crater in the nominal bedrock is smaller than the crater in each
    regolith. The soft rock, whose mu is larger than that of the regolith, makes smaller craters than the soil
    of Collins et al. (2022) except for the largest and fastest impacts (vertical speeds of 10 km/s or
    more). """

    mass, speed, angle, rho = _impactGrid()

    d_rock = craterDiameter(mass, speed, angle, rho, target='rock')
    assert np.all(np.isfinite(d_rock))
    for regolith in MARS_REGOLITH:
        assert np.all(d_rock < craterDiameter(mass, speed, angle, rho, params=regolith))

    d_soft = craterDiameter(mass, speed, angle, rho, target='rock', rock_params='soft_rock')
    slow = speed*np.sin(np.radians(angle)) < 10000.0
    assert np.all(d_soft[slow] < craterDiameter(mass, speed, angle, rho, params='collins2022')[slow])


def testLayeredTargetLimits():
    """ A layered target gives the regolith crater for a thick layer, the bedrock crater for no layer, and in
    between a crater that grows with the thickness and stays between the two. """

    mass, speed, angle, rho = _impactGrid()
    d_regolith = craterDiameter(mass, speed, angle, rho, params=LAYER_REGOLITH)
    d_rock = craterDiameter(mass, speed, angle, rho, target='rock')

    def _layered(thickness):
        return craterDiameter(mass, speed, angle, rho, params=LAYER_REGOLITH, target='layered',
            regolith_thickness=thickness)

    assert np.array_equal(_layered(1e4), d_regolith)
    assert np.allclose(_layered(0.0), d_rock, rtol=1e-12)

    previous = _layered(0.0)
    for thickness in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
        d = _layered(thickness)
        assert np.all(d >= previous)
        assert np.all((d >= d_rock) & (d <= d_regolith))
        previous = d

    # A crater whose regolith transient crater does not reach the bedrock is the regolith crater
    p = MARS_REGOLITH[LAYER_REGOLITH]
    depth = d_regolith/p['rim_factor']/(2*np.sqrt(2.0))
    assert np.array_equal(_layered(depth*1.0001)[depth > 0], d_regolith[depth > 0])

    # The named layered targets
    kw = targetKeywords('layered3m')
    assert kw == {'params': LAYER_REGOLITH, 'target': 'layered', 'regolith_thickness': 3.0}
    assert np.array_equal(craterDiameter(mass, speed, angle, rho, **kw), _layered(3.0))


def testLayeredWallGeometry():
    """ Where the transient crater of the regolith reaches the bedrock, the crater is the bedrock crater
    widened by the walls of the regolith above it, and no larger than the regolith crater; where it does not,
    it is the regolith crater. """

    wall = 2*1.0/np.tan(np.radians(LAYER_WALL_ANGLE))

    assert abs(layeredDiameter(20.0, 5.0, 1.0, 1.3) - (5.0 + wall)) < 1e-12
    assert layeredDiameter(6.0, 5.0, 1.0, 1.3) == 6.0

    # A transient crater 0.98 m deep in 1 m of regolith, over a bedrock that would make almost no crater
    assert 0.01 + wall < 3.6
    assert layeredDiameter(3.6, 0.01, 1.0, 1.3) == 3.6
    assert abs(layeredDiameter(3.7, 0.01, 1.0, 1.3) - (0.01 + wall)) < 1e-12


def testRockStrengthDependsOnTheCraterSize():
    """ The bedrock strength is that of the crater at the ground level, Y0 (10 cm/D)^(1/4) (Holsapple 2022):
    the crater equals the one of a constant strength set to that value. """

    p = dict(MARS_ROCK['hard_rock'])
    mass, speed, angle, rho = 2.0, 9000.0, 50.0, 3300.0
    d_rim = craterDiameter(mass, speed, angle, rho, target='rock')
    strength = p['Y']*(p['Y_size']/(d_rim/p['rim_factor']))**p['Y_exp']

    p_const = {key: val for key, val in p.items() if key not in ('Y_size', 'Y_exp')}
    p_const['Y'] = strength
    d_const = homogeneousDiameter(np.array(mass), np.array(speed), np.array(angle), np.array(rho), 3.728, \
        p_const)

    assert abs(d_const/d_rim - 1) < 1e-9
    assert 1e6 < strength < p['Y']


def testTargetNames():
    """ The target names map to the keyword arguments of craterDiameter, and unknown names are refused. """

    assert targetKeywords('rock') == {'target': 'rock'}
    assert targetKeywords(NOMINAL_ROCK) == {'target': 'rock', 'rock_params': NOMINAL_ROCK}
    assert targetKeywords('williams2014') == {'params': 'williams2014'}
    assert targetLabel('layered1m').startswith("1 m of regolith")

    for name in ('basalt', 'layered', 'layeredxm', 'layered-1m'):
        with pytest.raises(ValueError):
            targetKeywords(name)

    with pytest.raises(ValueError):
        craterDiameter(1.0, 5000.0, 45.0, 3000.0, target='layered')
    with pytest.raises(ValueError):
        craterDiameter(1.0, 5000.0, 45.0, 3000.0, target='ice')


def testNoCraterBelowTheMinimumSpeedOnEveryTarget():
    """ Slow landings make no crater on any target. """

    for kw in ({}, {'target': 'rock'}, {'target': 'layered', 'regolith_thickness': 2.0}):
        assert np.isnan(craterDiameter(1.0, 499.0, 45.0, 3000.0, **kw))
        assert np.isfinite(craterDiameter(1.0, 501.0, 45.0, 3000.0, **kw))



def testSpallCraters():
    """ The spall bedrocks follow IMPACTS v4.02: below the limit excavation diameter, 10 cm (0.1 Y0/(rho g
    10 cm))^(2/3) (11.8 m for the hard rock on Mars), the crater is min(3, 3 - 0.8 d/d_lim) times the
    excavation diameter d of the pit, and above it the crater is the rim of the pit. """

    g = 3.728
    mass, speed, angle, rho = _impactGrid()
    for name in ('hard_rock', 'soft_rock'):

        p = MARS_ROCK[name]
        d_lim = 0.1*(0.1*p['Y']/(p['rho_target']*g*0.1))**(2/3.0)
        pit = craterDiameter(mass, speed, angle, rho, target='rock', rock_params=name)
        spall = craterDiameter(mass, speed, angle, rho, target='rock', rock_params=name + '_spall')
        excavation = pit/p['rim_factor']

        ok = np.isfinite(pit)
        small = ok & (excavation < d_lim)
        large = ok & (excavation >= d_lim)
        expected = np.minimum(3.0, 3.0 - 0.8*excavation[small]/d_lim)*excavation[small]

        assert np.allclose(spall[small], expected, rtol=1e-12)
        assert np.all(spall[large] == pit[large])
        assert np.all(spall[small] > pit[small])
        assert np.any(small) and np.any(large)

    assert abs(0.1*(0.1*MARS_ROCK['hard_rock']['Y']/(3000.0*g*0.1))**(2/3.0) - 11.84) < 0.01



if __name__ == "__main__":

    testDefaultTargetReproducesStoredCraters()
    testRockGivesSmallerCraters()
    testLayeredTargetLimits()
    testLayeredWallGeometry()
    testRockStrengthDependsOnTheCraterSize()
    testTargetNames()
    testNoCraterBelowTheMinimumSpeedOnEveryTarget()
    testSpallCraters()

    print("All PlanetEntryCraters target tests passed.")
