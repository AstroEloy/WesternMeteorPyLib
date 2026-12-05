""" Tests of the magnitude at the end of the luminous flight, on which the end magnitude threshold of the
planet-entry study is calibrated: in the time step in which the leading fragment slows down below v_kill, it gives
light only until then, so that step is left out when the observed end is below the point before it.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_PlanetEntryEndThreshold.py -v
"""

from __future__ import print_function, division, absolute_import

from types import SimpleNamespace

import numpy as np

import wmpl.MetSim.MetSimErosion as MetSimErosion
from wmpl.MetSim.PlanetEntry import magnitudeAtHeight, runSim

V_KILL = 2500.0


def _results(vel_last):
    """ A track whose leading fragment ends at 18.85 km, with the given speed there (m/s). """

    return SimpleNamespace(
        time_arr=np.arange(5.0),
        leading_frag_height_arr=np.array([100e3, 60e3, 19.0e3, 18.9e3, 18.85e3]),
        leading_frag_vel_arr=np.array([15e3, 14e3, 2.6e3, 2.51e3, vel_last]),
        abs_magnitude=np.array([2.0, -4.0, -1.4, -1.3, 0.6]),
        const=SimpleNamespace(h_kill=0.0, dt=0.005, v_kill=V_KILL),
        )


def testStepBelowVKillIsLeftOut():
    """ When the leading fragment at the lowest point is slower than v_kill, the magnitude below the point before is
    that of this point, and higher up it does not change. """

    results = _results(2.49e3)

    assert magnitudeAtHeight(results, 18.80e3) == -1.3
    assert magnitudeAtHeight(results, 18.87e3) == -1.3
    assert abs(magnitudeAtHeight(results, 18.95e3) - (-1.35)) < 1e-12
    assert magnitudeAtHeight(results, 120e3) == 2.0


def testLowestPointKeptAboveVKill():
    """ A leading fragment still as fast as v_kill at the lowest point (it hit the ground, or ablated away) flew the
    whole step, which is kept. """

    for vel_last in (2.52e3, V_KILL):
        results = _results(vel_last)
        assert magnitudeAtHeight(results, 18.80e3) == 0.6
        assert abs(magnitudeAtHeight(results, 18.875e3) - (-0.35)) < 1e-12


def _stone(dh):
    """ A 1 kg stone at 15 km/s which slows down below v_kill near 44 km, started dh (m) above 100 km. """

    const = MetSimErosion.Constants()
    const.erosion_on = False
    const.disruption_on = False
    const.fragmentation_on = False
    const.m_init = 1.0
    const.v_init = 15000.0
    const.rho = 3400.0
    const.sigma = 0.005e-6
    const.h_init = 100000.0 + dh
    const.zenith_angle = np.radians(40.0)
    const.v_kill = 3000.0
    const.h_kill = 1000.0

    return runSim(const)


def testEndMagnitudeDoesNotDependOnTheStep():
    """ Started a few metres apart, the stone reaches v_kill at different places in its last step: the magnitude of
    that step changes by more than 1 mag, the magnitude at the end of the luminous flight by less than 0.05 mag. """

    fractions, mag_last, mag_end = [], [], []
    for dh in np.arange(0.0, 60.0, 6.0):
        results = _stone(dh)
        ht, vel = results.leading_frag_height_arr, results.leading_frag_vel_arr
        k = int(np.nanargmin(ht))
        assert vel[k] < 3000.0 <= vel[k - 1]

        fractions.append((vel[k - 1] - 3000.0)/(vel[k - 1] - vel[k]))
        mag_last.append(results.abs_magnitude[k])
        mag_end.append(magnitudeAtHeight(results, 0.0))

    # The places where v_kill is reached span the step
    assert (min(fractions) < 0.1) and (max(fractions) > 0.9)

    assert np.ptp(mag_last) > 1.0
    assert np.ptp(mag_end) < 0.05


if __name__ == "__main__":

    testStepBelowVKillIsLeftOut()
    testLowestPointKeptAboveVKill()
    testEndMagnitudeDoesNotDependOnTheStep()

    print("All tests passed")
