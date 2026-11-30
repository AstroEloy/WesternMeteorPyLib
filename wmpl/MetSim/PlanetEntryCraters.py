""" Size of the crater made by a piece that hits the ground of Mars, from the pi-group scaling of Holsapple (1993), in
the form of Holsapple and Housen (2007), with the parameters of the Martian regolith used for small primary craters
by Williams et al. (2014) and by Kite et al. (2014), and the weak granular soil that Collins et al. (2022) set from
the craters of the Perseverance balance masses and used to model the crater clusters of Mars. Only the vertical
component of the impact speed is used (the excavation efficiency of an oblique impact scales as v sin(angle), Kite
et al. 2014), and the rim diameter is 1.3 times the diameter of the transient crater at the ground level.

Below 0.5 km/s no hypervelocity crater forms (Popova et al. 2003; Williams et al. 2014): the piece lands, and the
crater diameter is not computed (NaN).

Check: the two 77.5 kg tungsten cruise balance masses of Perseverance hit Mars at about 3.8 km/s, 10 deg from the
horizontal, and made craters about 6 m across (Fernando et al., see the PlanetEntry literature review); this scaling
gives 4.8 m (Williams et al. 2014 parameters), 4.7 m (Kite et al. 2014) and 4.9 m (Collins et al. 2022), see
Tests/test_PlanetEntryCraters.py.

References:
    Holsapple, K. A. (1993). The scaling of impact processes in planetary sciences. Annual Review of Earth and
    Planetary Sciences, 21, 333-373.

    Holsapple, K. A., Housen, K. R. (2007). A crater and its ejecta: An interpretation of Deep Impact. Icarus, 187(1),
    345-356.

    Williams, J.-P., Pathare, A. V., Aharonson, O. (2014). The production of small primary craters on Mars and the
    Moon. Icarus, 235, 23-36.

    Kite, E. S., Williams, J.-P., Lucas, A., Aharonson, O. (2014). Low palaeopressure of the martian atmosphere
    estimated from the size distribution of ancient craters. Nature Geoscience, 7(5), 335-339.

    Collins, G. S., Newland, E. L., Schwarz, D., Coleman, M., McMullan, S., Daubar, I. J., Miljkovic, K., Neidhart,
    T., Sansom, E. (2022). Meteoroid fragmentation in the Martian atmosphere and the formation of crater clusters.
    Journal of Geophysical Research: Planets, 127(7), e2021JE007149.

    Popova, O., Nemtchinov, I., Hartmann, W. K. (2003). Bolides in the present and past martian atmosphere and effects
    on cratering processes. Meteoritics & Planetary Science, 38(6), 905-925.

"""

from __future__ import print_function, division, absolute_import

import math

import numpy as np


# Parameters of the Martian regolith: K1, K2 (multiplies pi3; 1 when the strength Y absorbs it), mu, nu, strength Y
#   (Pa), target density (kg/m^3), Kr (radius of the transient crater at the ground level = Kr V^(1/3)) and the rim to
#   transient diameter ratio
MARS_REGOLITH = {
    'williams2014': {'K1': 0.24, 'K2': 1.0, 'mu': 0.41, 'nu': 0.4, 'Y': 65e3, 'rho_target': 2000.0, 'Kr': 1.1,
        'rim_factor': 1.3},
    'kite2014': {'K1': 0.132, 'K2': 0.26, 'mu': 0.41, 'nu': 0.4, 'Y': 65e3, 'rho_target': 2000.0, 'Kr': 1.1,
        'rim_factor': 1.3},
    'collins2022': {'K1': 0.133, 'K2': 1.0, 'mu': 0.41, 'nu': 0.4, 'Y': 50e3, 'rho_target': 1500.0, 'Kr': 1.25,
        'rim_factor': 1.3},
    }

# Slowest impact which makes a hypervelocity crater (m/s)
MIN_CRATER_SPEED = 500.0


def craterDiameter(mass, speed, angle_deg, rho_impactor, g=3.728, params='williams2014',
    min_speed=MIN_CRATER_SPEED):
    """ Rim diameter of the crater of an impact on Mars.

    Arguments:
        mass: [float or ndarray] Impactor mass (kg).
        speed: [float or ndarray] Impact speed (m/s).
        angle_deg: [float or ndarray] Impact angle from the horizontal (deg).
        rho_impactor: [float or ndarray] Impactor density (kg/m^3).

    Keyword arguments:
        g: [float] Surface gravity (m/s^2).
        params: [str or dict] Target parameters, a key of MARS_REGOLITH or a dict with the same keys.
        min_speed: [float] Below this speed no crater is computed (NaN).

    Return:
        [float or ndarray] Rim diameter (m), NaN below min_speed or for a non-positive mass.

    """

    p = MARS_REGOLITH[params] if isinstance(params, str) else params

    mass = np.asarray(mass, dtype=np.float64)
    speed = np.asarray(speed, dtype=np.float64)
    angle = np.radians(np.asarray(angle_deg, dtype=np.float64))
    rho_imp = np.asarray(rho_impactor, dtype=np.float64)

    with np.errstate(all='ignore'):

        u = speed*np.sin(angle)
        radius = (3*mass/(4*math.pi*rho_imp))**(1/3)

        mu, nu, rho_t = p['mu'], p['nu'], p['rho_target']
        ratio = rho_t/rho_imp
        pi2 = g*radius/u**2
        pi3 = p['Y']/(rho_t*u**2)

        gravity_term = pi2*ratio**((6*nu - 2 - mu)/(3*mu))
        strength_term = (p['K2']*pi3*ratio**((6*nu - 2)/(3*mu)))**((2 + mu)/2)
        pi_v = p['K1']*(gravity_term + strength_term)**(-3*mu/(2 + mu))

        volume = pi_v*mass/rho_t
        diameter = 2*p['rim_factor']*p['Kr']*volume**(1/3)

    diameter = np.where((speed >= min_speed) & (mass > 0) & (u > 0), diameter, np.nan)

    return float(diameter) if diameter.ndim == 0 else diameter
