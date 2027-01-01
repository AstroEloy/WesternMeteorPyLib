""" Size of the crater made by a piece that hits the ground of Mars, from the pi-group scaling of Holsapple (1993), in
the form of Holsapple and Housen (2007), with the parameters of the Martian regolith used for small primary craters
by Williams et al. (2014) and by Kite et al. (2014), and the weak granular soil that Collins et al. (2022) set from
the craters of the Perseverance balance masses and used to model the crater clusters of Mars. Only the vertical
component of the impact speed is used (the excavation efficiency of an oblique impact scales as v sin(angle), Kite
et al. 2014), and the rim diameter is 1.3 times the diameter of the transient crater at the ground level.

Below 0.5 km/s no hypervelocity crater forms (Popova et al. 2003; Williams et al. 2014): the piece lands, and the
crater diameter is not computed (NaN).

Targets (keyword target of craterDiameter):
    - 'regolith' (the default): a homogeneous regolith of MARS_REGOLITH.
    - 'rock': a homogeneous bedrock of MARS_ROCK, the 'hard rock' (nominal) and the 'soft dry rock / hard
      soil' of the IMPACTS program of Holsapple (2022, Tables 1 and 2): K1 0.06 and 0.04, K2 1, mu 0.55, nu
      0.33, density 3000 and 2300 kg/m^3, Kr 1.1, and a strength that falls with the size of the crater, Y =
      Y0 (10 cm/D)^(1/4), D the diameter at the ground level 2 Kr V^(1/3) (Y0 14.4 and 1.3 MPa; for D of
      1-20 m, Y is 3.8-8.1 and 0.35-0.73 MPa). Pi-group parameters fitted to Martian bedrock have not been
      published; the hydrocode models of small Martian impacts take an intact cohesion of 10 MPa for
      non-porous basalt, and 0.2 MPa for fractured basalt (Rajsic et al. 2021), which the two sets bracket.
      IMPACTS treats craters in brittle rock as spall craters below an excavation diameter (2 Kr V^(1/3)) of
      10 cm (0.1 Y0/(rho g 10 cm))^(2/3), on Mars 11.8 m for the hard rock and 2.8 m for the soft rock. The
      diameter of a spall crater is min(3, 3 - 0.8 d/d_lim) times the excavation diameter d (2.2-3 times, against
      1.3 times for the rim of a simple crater), around a central pit of the simple crater. The keys of MARS_ROCK
      ending in '_spall' give the spall crater, the others the pit.
    - 'layered': a layer of regolith of thickness t over bedrock. While the transient crater of the regolith
      alone is not deeper than t (depth D_t/(2 sqrt(2)), Melosh 1989; a rim diameter below 3.7 t, close to the
      3.8-4.2 t under which Quaide and Oberbeck 1968 found normal craters in loose sand over a cohesive
      substrate), the crater is that of the regolith. Otherwise it is the crater of the bedrock widened by the
      walls of the regolith above it, which stand at the angle of repose (30 deg): D = D_rock + 2 t/tan(30
      deg), the geometry of the flat-floored and concentric craters of Quaide and Oberbeck (1968), and never
      larger than the regolith crater. The rule tends to the regolith crater for a thick layer and to the
      bedrock crater for no layer. No fitted relation for the diameter of craters in layered targets was
      found; numerical models (Prieur et al. 2018) give the morphology, and the rule may make the craters of
      thin layers too small.
    The InSight site has 3-5 m of fine regolith over coarse ejecta and fractured basalt (Golombek et al. 2020;
    Hobiger et al. 2021), and the new impact sites are found mainly in dusty regions (Daubar et al. 2013).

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

    Holsapple, K. A. (2022). Impacts: Theory and equations for the cratering and ejecta of impacts in
    planetary sciences (the IMPACTS program). arXiv:2203.07476 (version 3).

    Rajsic, A., Miljkovic, K., Collins, G. S., Wunnemann, K., Daubar, I. J., Wojcicka, N., Wieczorek, M. A.
    (2021). Seismic efficiency for simple crater formation in the martian top crust analog. Journal of
    Geophysical Research: Planets, 126(2), e2020JE006662.

    Quaide, W. L., Oberbeck, V. R. (1968). Thickness determinations of the lunar surface layer from lunar
    impact craters. Journal of Geophysical Research, 73(16), 5247-5270.

    Prieur, N. C., Rolf, T., Wunnemann, K., Werner, S. C. (2018). Formation of simple impact craters in
    layered targets: Implications for lunar crater morphology and regolith thickness. Journal of Geophysical
    Research: Planets, 123(6), 1555-1578.

    Melosh, H. J. (1989). Impact cratering: A geologic process. Oxford University Press.

    Golombek, M., et al. (2020). Geology of the InSight landing site on Mars. Nature Communications, 11, 1014.

    Hobiger, M., et al. (2021). The shallow structure of Mars at the InSight landing site from inversion of
    ambient vibrations. Nature Communications, 12, 6756.

    Daubar, I. J., McEwen, A. S., Byrne, S., Kennedy, M. R., Ivanov, B. (2013). The current martian cratering
    rate. Icarus, 225(1), 506-516.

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

# Parameters of the Martian bedrock (Holsapple 2022, see the module description) with the keys of
#   MARS_REGOLITH, and a strength Y of a crater of diameter Y_size (m) that scales as (Y_size/D)^Y_exp
MARS_ROCK = {
    'hard_rock': {'K1': 0.06, 'K2': 1.0, 'mu': 0.55, 'nu': 0.33, 'Y': 14.4e6, 'Y_size': 0.1, 'Y_exp': 0.25,
        'rho_target': 3000.0, 'Kr': 1.1, 'rim_factor': 1.3},
    'soft_rock': {'K1': 0.04, 'K2': 1.0, 'mu': 0.55, 'nu': 0.33, 'Y': 1.3e6, 'Y_size': 0.1, 'Y_exp': 0.25,
        'rho_target': 2300.0, 'Kr': 1.1, 'rim_factor': 1.3},
    }

# The same bedrocks with the spall craters of IMPACTS (see the module description)
MARS_ROCK['hard_rock_spall'] = dict(MARS_ROCK['hard_rock'], spall=True)
MARS_ROCK['soft_rock_spall'] = dict(MARS_ROCK['soft_rock'], spall=True)

# Spall craters (IMPACTS v4.02): exponent of the size dependence of the tensile strength (the limit diameter
#   scales as (0.1 Y0/(rho g d0))^(n/(n + 1))), and the largest and the smallest ratio of the spall diameter to
#   the excavation diameter
SPALL_SIZE_EXP = 2.0
SPALL_RATIO_MAX = 3.0
SPALL_RATIO_SLOPE = 0.8

# Bedrock of the 'rock' and 'layered' targets
NOMINAL_ROCK = 'hard_rock'

# Iterations of the strength that depends on the crater size (each divides the error by about 15)
STRENGTH_ITERATIONS = 20

# Regolith of the layered targets named by targetKeywords (the soil of the crater clusters)
LAYER_REGOLITH = 'collins2022'

# Slope of the crater wall in the regolith above the bedrock, the angle of repose (deg, from the horizontal)
LAYER_WALL_ANGLE = 30.0

# Kinds of target: a homogeneous regolith, a homogeneous bedrock, and a layer of regolith over bedrock
TARGETS = ('regolith', 'rock', 'layered')

# Slowest impact which makes a hypervelocity crater (m/s)
MIN_CRATER_SPEED = 500.0


def homogeneousDiameter(mass, speed, angle_deg, rho_impactor, g, p):
    """ Rim diameter of the crater in a homogeneous target, from the pi-group scaling (no speed limit).

    Arguments:
        mass: [ndarray] Impactor mass (kg).
        speed: [ndarray] Impact speed (m/s).
        angle_deg: [ndarray] Impact angle from the horizontal (deg).
        rho_impactor: [ndarray] Impactor density (kg/m^3).
        g: [float] Surface gravity (m/s^2).
        p: [dict] Target parameters, with the keys of MARS_REGOLITH, Y_size and Y_exp for a strength that
            depends on the crater size, and spall for the spall craters of brittle rock (MARS_ROCK).

    Return:
        [ndarray] Rim diameter (m), or the diameter of the spall crater, not a number or infinite where the speed
            or the mass is not positive.

    """

    with np.errstate(all='ignore'):

        # Vertical impact speed and impactor radius
        u = speed*np.sin(np.radians(angle_deg))
        radius = (3*mass/(4*math.pi*rho_impactor))**(1/3)

        # Gravity term of the pi-group scaling
        mu, nu, rho_t = p['mu'], p['nu'], p['rho_target']
        ratio = rho_t/rho_impactor
        pi2 = g*radius/u**2
        gravity_term = pi2*ratio**((6*nu - 2 - mu)/(3*mu))

        def _volume(strength):
            """ Crater volume for the given target strength (Pa). """

            pi3 = strength/(rho_t*u**2)
            strength_term = (p['K2']*pi3*ratio**((6*nu - 2)/(3*mu)))**((2 + mu)/2)
            pi_v = p['K1']*(gravity_term + strength_term)**(-3*mu/(2 + mu))

            return pi_v*mass/rho_t

        # Crater volume with the strength of the target parameters
        volume = _volume(p['Y'])

        # The strength of the size of the crater at the ground level (Holsapple 2022), by iteration
        if 'Y_exp' in p:
            for _ in range(STRENGTH_ITERATIONS):
                size = 2*p['Kr']*volume**(1/3)
                volume = _volume(p['Y']*(p['Y_size']/size)**p['Y_exp'])

        # Rim diameter
        diameter = 2*p['rim_factor']*p['Kr']*volume**(1/3)

        # Spall crater in brittle rock, below the limit excavation diameter
        if p.get('spall', False):
            excavation = 2*p['Kr']*volume**(1/3)
            d0 = p['Y_size']
            d_lim = d0*(0.1*p['Y']/(rho_t*g*d0))**(SPALL_SIZE_EXP/(SPALL_SIZE_EXP + 1))
            spall_ratio = np.minimum(SPALL_RATIO_MAX, SPALL_RATIO_MAX - SPALL_RATIO_SLOPE*excavation/d_lim)
            diameter = np.where(excavation < d_lim, spall_ratio*excavation, diameter)

    return diameter


def layeredDiameter(d_regolith, d_rock, thickness, rim_factor, wall_angle=LAYER_WALL_ANGLE):
    """ Rim diameter of the crater in a layer of regolith over bedrock: the crater in the regolith alone while
    its transient crater (depth D_t/(2 sqrt(2))) does not reach the bedrock, and otherwise the crater in the
    bedrock widened by the walls of the regolith above it, which stand at the slope wall_angle (the geometry
    of the flat-floored and concentric craters of Quaide and Oberbeck 1968, see the module description), never
    larger than the crater in the regolith alone.

    Arguments:
        d_regolith: [float or ndarray] Rim diameter of the crater in the regolith alone (m).
        d_rock: [float or ndarray] Rim diameter of the crater in the bedrock alone (m).
        thickness: [float or ndarray] Thickness of the regolith (m).
        rim_factor: [float] Rim to transient diameter ratio of the regolith crater.

    Keyword arguments:
        wall_angle: [float] Slope of the crater wall in the regolith (deg). LAYER_WALL_ANGLE by default.

    Return:
        [float or ndarray] Rim diameter (m).

    """

    d_regolith = np.asarray(d_regolith, dtype=np.float64)
    thickness = np.asarray(thickness, dtype=np.float64)

    # Depth of the transient crater in the regolith alone
    depth = d_regolith/rim_factor/(2*math.sqrt(2.0))

    # Crater in the bedrock widened by the walls of the regolith above it
    funnel = np.asarray(d_rock, dtype=np.float64) + 2*thickness/np.tan(np.radians(wall_angle))

    return np.where(depth <= thickness, d_regolith, np.minimum(d_regolith, funnel))


def craterDiameter(mass, speed, angle_deg, rho_impactor, g=3.728, params='williams2014',
    min_speed=MIN_CRATER_SPEED, target='regolith', rock_params=NOMINAL_ROCK, regolith_thickness=None,
    wall_angle=LAYER_WALL_ANGLE):
    """ Rim diameter of the crater of an impact on Mars.

    Arguments:
        mass: [float or ndarray] Impactor mass (kg).
        speed: [float or ndarray] Impact speed (m/s).
        angle_deg: [float or ndarray] Impact angle from the horizontal (deg).
        rho_impactor: [float or ndarray] Impactor density (kg/m^3).

    Keyword arguments:
        g: [float] Surface gravity (m/s^2).
        params: [str or dict] Regolith parameters, a key of MARS_REGOLITH or a dict with the same keys.
        min_speed: [float] Below this speed no crater is computed (NaN).
        target: [str] 'regolith' (params), 'rock' (rock_params) or 'layered' (params over rock_params, see
            layeredDiameter). 'regolith' by default.
        rock_params: [str or dict] Bedrock parameters, a key of MARS_ROCK or a dict with the same keys.
            NOMINAL_ROCK by default.
        regolith_thickness: [float or ndarray] Thickness of the regolith of the layered target (m).
        wall_angle: [float] Slope of the crater wall in the regolith of the layered target (deg).

    Return:
        [float or ndarray] Rim diameter (m), NaN below min_speed or for a non-positive mass.

    """

    # Check the target
    if target not in TARGETS:
        raise ValueError("Unknown target: {:s}".format(str(target)))
    if (target == 'layered') and (regolith_thickness is None):
        raise ValueError("The layered target needs the thickness of the regolith")

    # Parameters of the regolith and of the bedrock
    p = MARS_REGOLITH[params] if isinstance(params, str) else params
    p_rock = MARS_ROCK[rock_params] if isinstance(rock_params, str) else rock_params

    mass = np.asarray(mass, dtype=np.float64)
    speed = np.asarray(speed, dtype=np.float64)
    angle_deg = np.asarray(angle_deg, dtype=np.float64)
    rho_imp = np.asarray(rho_impactor, dtype=np.float64)

    # Rim diameter in the chosen target
    if target == 'regolith':
        diameter = homogeneousDiameter(mass, speed, angle_deg, rho_imp, g, p)
    elif target == 'rock':
        diameter = homogeneousDiameter(mass, speed, angle_deg, rho_imp, g, p_rock)
    else:
        with np.errstate(all='ignore'):
            diameter = layeredDiameter(homogeneousDiameter(mass, speed, angle_deg, rho_imp, g, p),
                homogeneousDiameter(mass, speed, angle_deg, rho_imp, g, p_rock), regolith_thickness,
                p['rim_factor'], wall_angle=wall_angle)

    # No crater below the minimum speed, or for a non-positive mass or vertical speed
    u = speed*np.sin(np.radians(angle_deg))
    diameter = np.where((speed >= min_speed) & (mass > 0) & (u > 0), diameter, np.nan)

    return float(diameter) if diameter.ndim == 0 else diameter


def targetKeywords(name):
    """ Keyword arguments of craterDiameter for a target named by one string: a key of MARS_REGOLITH (that
    regolith), a key of MARS_ROCK (that bedrock), 'rock' (NOMINAL_ROCK), or 'layered<t>m' (a layer of t metres
    of LAYER_REGOLITH over NOMINAL_ROCK, e.g. 'layered2.5m').

    Arguments:
        name: [str] Name of the target.

    Return:
        [dict] Keyword arguments of craterDiameter.

    """

    # A homogeneous regolith or bedrock
    if name in MARS_REGOLITH:
        return {'params': name}
    if name in MARS_ROCK:
        return {'target': 'rock', 'rock_params': name}
    if name == 'rock':
        return {'target': 'rock'}

    # A layer of regolith of the thickness given in the name
    if name.startswith('layered') and name.endswith('m'):
        try:
            thickness = float(name[len('layered'):-1])
        except ValueError:
            thickness = -1.0
        if thickness >= 0:
            return {'params': LAYER_REGOLITH, 'target': 'layered', 'regolith_thickness': thickness}

    raise ValueError("Unknown target: {:s}".format(name))


def targetLabel(name):
    """ Readable name of a target named as in targetKeywords. """

    kw = targetKeywords(name)
    if kw.get('target', 'regolith') == 'regolith':
        return "regolith {:s}".format(kw['params'])
    if kw['target'] == 'rock':
        return "bedrock {:s}".format(kw.get('rock_params', NOMINAL_ROCK))

    return "{:g} m of regolith {:s} over bedrock {:s}".format(kw['regolith_thickness'], kw['params'], \
        NOMINAL_ROCK)
