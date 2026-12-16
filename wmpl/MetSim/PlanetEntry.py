""" Re-simulate a meteoroid fitted with MetSim on Earth in the atmosphere of another planet (Mars by default),
keeping the fragmentation history pinned to the dynamic pressure.

Every complex fragmentation entry of the Earth fit is performed on the other planet when the dynamic pressure of
the fragment it applies to (rho_atm*v^2, Gamma = 1) reaches the value it had at that entry on Earth: the main
fragment, or for an entry with a parent the fragments made by the parent entry, each with its own dynamic pressure.
Entries whose dynamic pressure is never reached are not performed. The physical properties of the meteoroid (mass,
density, ablation and erosion coefficients, grain masses, luminous efficiency, P_0m) are the ones of the Earth fit;
only the atmosphere, the entry speed, the planet radius and gravity change. The simulation is done with the MetSim
erosion engine (wmpl.MetSim.MetSimErosion), with the gravity, the radius and the atmosphere table of the planet in
its constants and the entries triggered by the dynamic pressure (see MetSimErosion.applyFragmentationEntries).

Entry conditions:
    - Start height: the height at which the planet's atmosphere has the density of the Earth start height.
    - Entry speed: the heliocentric orbit of the meteoroid is intersected with the planet's orbit. The nominal
      speed assumes a circular planet orbit at the planet's semi-major axis (the approach of Vovk et al. 2026, the
      orbital routines are adapted from M. Vovk's Planet_Vel.py). The planet's orbital eccentricity is covered by an
      envelope: the encounter speed is computed at every heliocentric distance where both orbits can meet, with the
      planet's real radial and transverse velocity, and the slowest and fastest cases are simulated as well. The
      envelope takes the encounter at a node of the meteoroid orbit (as for random orientations of the orbit),
      while the nominal speed uses the real orientation, where the orbit crosses the planet's semi-major axis, off
      the node for an inclined orbit: for orbits inclined by more than a few degrees the nominal speed can fall
      outside the envelope, which is then reported.
    - Zenith angle: the apparent zenith angle of the radiant of the trajectory solution (orbit.zc) is kept at the
      begin height of the trajectory (traj.rbeg_ele) and carried to the planet start height along a straight path
      with the planet radius (zenithAngleAtSimulationBegin). It is not the zenith angle of the Earth fit at its own
      start height, which can differ from it by some tenths of a degree.
    - The atmosphere of the planet does not rotate with it: the speed is the one relative to the planet's centre.
      On Mars the rotation of the air (up to 0.24 km/s at the equator) would change the speed relative to the air
      by up to that much, depending on the direction (for Winchcombe +-0.25 km/s moves the surface reached still
      ablating by +-0.002, the arrival mass by +-2% and the peak by +-0.08 mag).

Heights and terrain: planet heights are measured from the planet's mean surface. The atmosphere is referenced to the
areoid (so it does not depend on the local ground), extended hydrostatically below its lowest point, and the
simulations run down to the lowest ground elevation of the band covering 95% of the surface (MOLA hypsometry for
Mars). The state of every fragment is recorded at a set of ground elevations across that band, so one run gives
where and how each piece arrives for any terrain.

Begin and end of the luminous flight: the absolute magnitude thresholds are calibrated on the Earth observation -
the Earth simulation's absolute magnitude at the observed begin and end heights - and the same thresholds are
applied to the planet simulations (i.e. what the same camera network would have recorded, in absolute
magnitudes). The terminal state of the main fragment (ground impact or end of ablation at v_kill) and the
fragments that reach the ground are reported separately.

Usage example:

    python -m wmpl.MetSim.PlanetEntry winchcombe/20210228_215416_sim_fit_latest.json \\
        --pickle winchcombe/20210228_215416_trajectory.pickle --lc winchcombe/light_curve.csv

References:
    Vovk, M., Brown, P. G., & Vida, D. (2026). From Earth meteors to Mars: predicting where to see the first
    Martian meteors. Advances in Space Research, 78, 8482-8493.

    Opik, E. J. (1951). Collision probabilities with the planets and the distribution of interplanetary matter.
    Proceedings of the Royal Irish Academy, 54A, 165-199.

"""

from __future__ import print_function, division, absolute_import

import argparse
import copy
import csv
import json
import math
import os
import shutil
import tempfile
from types import SimpleNamespace

import numpy as np

import wmpl.MetSim.MetSimErosion as MetSimErosion
from wmpl.MetSim.GUI import loadConstants, saveConstants, SimulationResults, LightCurveContainer
from wmpl.Utils.Pickling import loadPickle


# Gravitational parameter of the Sun (m^3/s^2) and the astronomical unit (m)
MU_SUN = 1.32712440018e20
AU = 1.495978707e11

# Directory with the atmosphere profiles
SHARE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'share')

# Planet definitions (NASA planetary fact sheets). Simulation heights are measured from the mean surface of the
#   planet (datum_elevation above the reference surface of the atmosphere table and the topography, the areoid for
#   Mars). The simulations run down to the bottom of terrain_band, the elevation range covering 95% of the surface,
#   and the arrival state is recorded at every ground elevation of the band.
PLANETS = {
    'Mars': {
        # Volumetric mean radius (m)
        'radius': 3389.5e3,

        # Gravitational parameter (m^3/s^2)
        'gm': 4.282837e13,

        # Surface gravity at the mean radius, GM/R^2 (m/s^2), as the simulation takes the gravity at a height
        #   from it and the radius
        'g0': 4.282837e13/3389.5e3**2,

        # Semi-major axis (AU) and eccentricity of the orbit
        'a': 1.523679,
        'e': 0.0934,

        # Obliquity (deg) and the solar longitude Ls at perihelion (deg), for the season and local time of an
        #   encounter
        'obliquity_deg': 25.19,
        'ls_perihelion_deg': 251.0,

        # Mars Climate Database v6.2 profile (density, temperature, pressure): Ls = 160.3 deg, 0 N 0 E, climatology
        #   average solar scenario, local time 0 h, heights above the areoid, 100 m steps near the surface (same
        #   scenario as the v6.1 profile of Vovk et al. 2026, also at local time 0 h: the MCD web point values
        #   labelled "diurnal mean" are at the requested local time, see wmpl.Utils.MarsClimateDatabaseWeb)
        'atm_csv': os.path.join(SHARE_DIR, 'Mars_MCD6.2_Ls160_lat0_lon0_LT00_above_areoid.csv'),

        # Height reference of the atmosphere table: 'areoid' (converted with datum_elevation) or 'surface' (heights
        #   above the local surface, ground at 0, no terrain band)
        'atm_reference': 'areoid',

        # Mean surface elevation above the areoid (m), area-weighted MOLA MEGDR (see Mars_MOLA_hypsometry.csv)
        'datum_elevation': -551.0,

        # Elevations above the areoid (m) covering the central 95% of the surface (2.5 and 97.5 percentiles), and the
        #   two modes of the elevation distribution (northern lowlands, southern highlands)
        'terrain_band': (-4967.0, 5027.0),
        'terrain_modes': (-4125.0, 1375.0),
        'hypsometry_csv': os.path.join(SHARE_DIR, 'Mars_MOLA_hypsometry.csv'),

        # Below the lowest point of the atmosphere table, a hydrostatic extension from the free atmosphere starting
        #   this high above the lowest point (m) replaces the near-surface layer of the table's own location
        'atm_free_above': 600.0,
        },
    }


# Plot colors: Earth blue, planet red (validated default palette), neutral ink for observations
COLOR_EARTH = '#2a78d6'
COLOR_PLANET = '#e34948'
COLOR_OBS = '#52514e'
COLOR_MUTED = '#8a8984'

# Line styles of the speed envelope runs (slowest, fastest), so they are not told apart by color alone
ENVELOPE_LINESTYLES = ['--', '-.']



### ORBITAL ENCOUNTER ###

def keplerianToStateVectors(a, e, incl, peri, node, nu, mu=MU_SUN):
    """ Heliocentric ecliptic position and velocity from Keplerian elements (adapted from M. Vovk's Planet_Vel.py).

    Arguments:
        a: [float] Semi-major axis (m), negative for hyperbolic orbits.
        e: [float] Eccentricity.
        incl: [float] Inclination (rad).
        peri: [float] Argument of perihelion (rad).
        node: [float] Longitude of the ascending node (rad).
        nu: [float] True anomaly (rad).

    Keyword arguments:
        mu: [float] Gravitational parameter of the central body (m^3/s^2).

    Return:
        (r_vec, v_vec): [tuple of ndarrays] Position (m) and velocity (m/s).

    """

    # Semi-latus rectum and heliocentric distance
    p = a*(1 - e**2)
    r = p/(1 + e*math.cos(nu))

    # Position and velocity in the perifocal frame
    r_pqw = np.array([r*math.cos(nu), r*math.sin(nu), 0.0])
    v_pqw = np.array([-math.sqrt(mu/p)*math.sin(nu), math.sqrt(mu/p)*(e + math.cos(nu)), 0.0])

    # Rotate to the ecliptic frame
    cp, sp = math.cos(peri), math.sin(peri)
    cn, sn = math.cos(node), math.sin(node)
    ci, si = math.cos(incl), math.sin(incl)
    rot = np.array([
        [cn*cp - sn*sp*ci, -cn*sp - sn*cp*ci,  sn*si],
        [sn*cp + cn*sp*ci, -sn*sp + cn*cp*ci, -cn*si],
        [sp*si,             cp*si,             ci   ]
        ])

    return rot.dot(r_pqw), rot.dot(v_pqw)


def circularPlanetVelocity(r_vec, mu=MU_SUN):
    """ Velocity of a planet on a circular, prograde orbit in the ecliptic, at the given heliocentric position
    (adapted from M. Vovk's Planet_Vel.py).

    Arguments:
        r_vec: [ndarray] Heliocentric position (m).

    Keyword arguments:
        mu: [float] Gravitational parameter of the Sun (m^3/s^2).

    Return:
        [ndarray] Velocity (m/s).

    """

    r_mag = np.linalg.norm(r_vec)
    r_xy = np.array([r_vec[0], r_vec[1], 0.0])

    # Prograde direction, perpendicular to the position projected on the ecliptic
    direction = np.cross(np.array([0.0, 0.0, 1.0]), r_xy/np.linalg.norm(r_xy))

    return direction*math.sqrt(mu/r_mag)


def orbitRadialRange(a, e):
    """ Perihelion and aphelion distance (same units as a). The aphelion is infinite for unbound orbits. """

    p = a*(1 - e**2)
    q = p/(1 + e)
    big_q = p/(1 - e) if e < 1 else np.inf

    return q, big_q


def encounterSpeedCircular(a_au, e, incl, peri, node, r_planet_au):
    """ Encounter speed (v_inf) with a planet on a circular orbit, at the two heliocentric distances where the
    meteoroid orbit crosses the planet's orbital radius (outbound and inbound). This is the nominal method of
    Vovk et al. (2026).

    Arguments:
        a_au: [float] Semi-major axis (AU).
        e: [float] Eccentricity.
        incl, peri, node: [float] Inclination, argument of perihelion, node (rad).
        r_planet_au: [float] Radius of the planet's circular orbit (AU).

    Return:
        (v_inf_outbound, v_inf_inbound): [tuple of floats] Encounter speeds (m/s).

    """

    q, big_q = orbitRadialRange(a_au, e)
    if not (q <= r_planet_au <= big_q):
        raise ValueError("The orbit (q = {:.4f} AU, Q = {:.4f} AU) does not cross {:.4f} AU, the circular planet "
            "orbit of the nominal speed; the planet can still meet it on its eccentric orbit (see "
            "encounterSpeedEnvelope)".format(q, big_q, r_planet_au))

    p = a_au*(1 - e**2)
    nu = math.acos(np.clip((p/r_planet_au - 1)/e, -1.0, 1.0))

    v_inf = []
    for nu_cross in (nu, -nu):
        r_vec, v_vec = keplerianToStateVectors(a_au*AU, e, incl, peri, node, nu_cross)
        v_inf.append(np.linalg.norm(v_vec - circularPlanetVelocity(r_vec)))

    return v_inf[0], v_inf[1]


def encounterSpeedOpik(a_au, e, incl, r_planet_au):
    """ Opik encounter speed with a planet on a circular orbit, for an encounter at the node (m/s).

    Arguments:
        a_au: [float] Semi-major axis (AU).
        e: [float] Eccentricity.
        incl: [float] Inclination (rad).
        r_planet_au: [float] Radius of the planet's circular orbit (AU).

    """

    a = a_au/r_planet_au
    tisserand = 1/a + 2*math.sqrt(a*(1 - e**2))*math.cos(incl)

    return math.sqrt(3 - tisserand)*math.sqrt(MU_SUN/(r_planet_au*AU))


def encounterSpeedEnvelope(a_au, e, incl, a_planet_au, e_planet, n_points=2001):
    """ Range of encounter speeds with a planet on its real eccentric orbit.

    The encounter is assumed at a node at heliocentric distance r, anywhere both orbits can be (between the larger
    of the two perihelia and the smaller of the two aphelia). The radial and transverse velocities of both bodies
    at r follow from their orbits, for both signs of the radial velocity of each (inbound/outbound), and the
    meteoroid's transverse velocity is tilted by its inclination. The planet's own inclination to the ecliptic is
    neglected. For a circular planet orbit this is the Opik encounter speed.

    Arguments:
        a_au: [float] Semi-major axis of the meteoroid (AU).
        e: [float] Eccentricity of the meteoroid.
        incl: [float] Inclination of the meteoroid (rad).
        a_planet_au: [float] Semi-major axis of the planet (AU).
        e_planet: [float] Eccentricity of the planet.

    Keyword arguments:
        n_points: [int] Number of heliocentric distances sampled.

    Return:
        [dict] r_au, v_inf_min, v_inf_max (arrays over the sampled distances, m/s), and the overall v_inf_min,
            v_inf_max with the distances r_min_au, r_max_au where they occur.

    """

    q, big_q = orbitRadialRange(a_au, e)
    q_p, big_q_p = orbitRadialRange(a_planet_au, e_planet)

    r_lo = max(q, q_p)
    r_hi = min(big_q, big_q_p)
    if r_lo > r_hi:
        raise ValueError("The meteoroid orbit never reaches the heliocentric distances of the planet")

    r_au = np.linspace(r_lo, r_hi, n_points)
    r = r_au*AU

    # Meteoroid radial and transverse speed at r
    vt = math.sqrt(MU_SUN*a_au*AU*(1 - e**2))/r
    vr = np.sqrt(np.maximum(MU_SUN*(2/r - 1/(a_au*AU)) - vt**2, 0))

    # Planet radial and transverse speed at r
    vt_p = math.sqrt(MU_SUN*a_planet_au*AU*(1 - e_planet**2))/r
    vr_p = np.sqrt(np.maximum(MU_SUN*(2/r - 1/(a_planet_au*AU)) - vt_p**2, 0))

    # All four sign combinations of the two radial velocities
    v_inf_all = np.array([
        np.sqrt((s_m*vr - s_p*vr_p)**2 + (vt*math.cos(incl) - vt_p)**2 + (vt*math.sin(incl))**2)
        for s_m in (1, -1) for s_p in (1, -1)
        ])

    v_inf_min = np.min(v_inf_all, axis=0)
    v_inf_max = np.max(v_inf_all, axis=0)

    return {
        'r_au': r_au,
        'v_inf_min_arr': v_inf_min,
        'v_inf_max_arr': v_inf_max,
        'v_inf_min': float(np.min(v_inf_min)),
        'r_min_au': float(r_au[np.argmin(v_inf_min)]),
        'v_inf_max': float(np.max(v_inf_max)),
        'r_max_au': float(r_au[np.argmax(v_inf_max)]),
        }


def entrySpeed(v_inf, gm, radius, ht):
    """ Speed at the given height of a body arriving with v_inf (m/s), from energy conservation. """

    return math.sqrt(v_inf**2 + 2*gm/(radius + ht))


def earthEncounterCheck(orbit):
    """ Encounter speed with Earth computed from the orbit with the same circular-planet method (at the node
    closest to 1 AU), to compare with the observed geocentric speed. Returns v_inf (m/s). """

    p = orbit.a*(1 - orbit.e**2)

    # Pick the node closest to 1 AU
    nodes = [-orbit.peri, math.pi - orbit.peri]
    nu = min(nodes, key=lambda f: abs(p/(1 + orbit.e*math.cos(f)) - 1.0))

    r_vec, v_vec = keplerianToStateVectors(orbit.a*AU, orbit.e, orbit.i, orbit.peri, orbit.node, nu)

    return float(np.linalg.norm(v_vec - circularPlanetVelocity(r_vec)))

### ###



### ATMOSPHERE ###

def loadAtmosphereTable(csv_path, return_all=False):
    """ Load a height - density profile from a CSV file: the first column is the height, the density in kg/m^3 is
    the column whose name starts with 'rho' (the second column if none does), and the temperature and the pressure
    are the columns named T_K and p_Pa, if present. Lines starting with '#' are comments. Heights are taken to be
    in km if the header says so or if they are all below 2000.

    Keyword arguments:
        return_all: [bool] Return a dict with 'ht', 'rho' and, if present, 'T' and 'p' instead of (ht, rho).

    Return:
        (ht, rho): [tuple of ndarrays] Heights (m, ascending) and densities (kg/m^3).

    """

    with open(csv_path) as f:
        lines = [line for line in f if not line.lstrip().startswith('#')]

    reader = csv.reader(lines)
    header = [name.strip() for name in next(reader)]

    # The height is the first column, the other quantities are found by their names. Other columns (e.g. the
    #   source URL of each point) are ignored
    col_rho = next((i for i, name in enumerate(header) if name.lower().startswith('rho')), 1)
    names = [('T', 'T_K'), ('p', 'p_Pa')]
    names = [(key, header.index(name)) for key, name in names if name in header]
    columns = [0, col_rho] + [i for _, i in names]

    rows = []
    for row in reader:
        try:
            rows.append([float(row[i]) for i in columns])
        except (ValueError, IndexError):
            continue

    if not rows:
        raise ValueError("The atmosphere profile {:s} has no data".format(csv_path))

    data = np.array(rows)

    ht = data[:, 0]
    if ('km' in header[0].lower()) or (np.max(np.abs(ht)) < 2000):
        ht = ht*1000

    order = np.argsort(ht)

    if not return_all:
        return ht[order], data[order, 1]

    profile = {'ht': ht[order], 'rho': data[order, 1]}
    for k, (key, _) in enumerate(names):
        profile[key] = data[order, 2 + k]

    return profile


def extendAtmosphereDown(profile, ht_bottom, g0, free_above=600.0, isothermal=True, fit_depth=5000.0, step=100.0):
    """ Extend a profile below its lowest point with a hydrostatic atmosphere, starting in the free atmosphere.

    The points less than free_above above the lowest point (the near-surface layer of the table's own location)
    are replaced. From there down to ht_bottom the pressure is integrated hydrostatically and the density follows
    from the ideal gas law with the mean molar mass of the table (rho*R*T/p). The temperature is kept constant
    (isothermal, default) or follows the linear fit to the free atmosphere over fit_depth.

    For Mars (MCD 6.2, Ls 160, 0 N 0 E extended down, against the MCD profile of a site on the equator whose ground
    is at -4.85 km on the areoid), the isothermal extension matches the free atmosphere of the low site (-4.3 to
    -1.0 km) within -1.3 to +0.3%, the extrapolated lapse rate (-2.3 K/km) only within -4.3 to -1.3%. The
    near-surface layer of a site (its lowest ~500 m, at the ground +8% denser at the low site and +19% at a
    Tharsis site whose ground is at +4.40 km) is not represented, as for any other ground elevation.

    Arguments:
        profile: [dict] From loadAtmosphereTable(..., return_all=True), with 'T' and 'p'.
        ht_bottom: [float] Lowest height to reach (m).
        g0: [float] Surface gravity (m/s^2).

    Keyword arguments:
        free_above: [float] Start of the free atmosphere above the lowest point (m).
        isothermal: [bool] Constant temperature below the free-atmosphere start (True) or the fitted lapse rate.
        fit_depth: [float] Height range of the temperature fit (m), if not isothermal.
        step: [float] Height step of the extension (m).

    Return:
        (ht, rho, info): [ndarrays] Heights (m, ascending), densities (kg/m^3), and [dict] the extension parameters.

    """

    r_gas = 8.314462618

    ht, rho = profile['ht'], profile['rho']

    ht_free = ht[0] + free_above
    free = ht >= ht_free
    fit = free & (ht <= ht_free + fit_depth)

    # Without temperature and pressure, extend the density exponentially with the scale height of the free
    #   atmosphere (the isothermal case)
    if ('T' not in profile) or ('p' not in profile):

        # Scale height from the free atmosphere, starting at its first point, with at least two points
        k = np.argmax(free)
        fit = (ht >= ht[k]) & (ht <= ht[k] + fit_depth)
        if np.count_nonzero(fit) < 2:
            fit = np.zeros_like(fit)
            fit[k:k + 2] = True
        slope = np.polyfit(ht[fit], np.log(rho[fit]), 1)[0]
        ht_ext = np.arange(ht[k], ht_bottom - step, -step)[1:]
        rho_ext = rho[k]*np.exp(slope*(ht_ext - ht[k]))

        info = {
            'ht_free_start_m': float(ht[k]),
            'ht_bottom_m': float(ht_ext[-1]) if len(ht_ext) else float(ht[k]),
            'isothermal': True,
            'scale_height_km': float(-1/slope/1000),
            }

        return np.r_[ht_ext[::-1], ht[k:]], np.r_[rho_ext[::-1], rho[k:]], info

    temp, press = profile['T'], profile['p']

    # Reference point: the lowest free-atmosphere point of the table
    k = np.argmax(free)
    molar_mass = rho[k]*r_gas*temp[k]/press[k]

    # Temperature: constant, or with the lapse rate of the linear fit to the free atmosphere, through the reference
    #   point so that the density is continuous there
    if isothermal:
        lapse = 0.0
    else:
        lapse = np.polyfit(ht[fit], temp[fit], 1)[0]
    t_intercept = temp[k] - lapse*ht[k]

    # Integrate the pressure downwards (dp/dz = -p*M*g/(R*T))
    ht_ext = np.arange(ht[k], ht_bottom - step, -step)[1:]
    p_ext = []
    p_curr, z_curr = press[k], ht[k]
    for z in ht_ext:
        t_mid = t_intercept + lapse*0.5*(z + z_curr)
        p_curr *= math.exp(-molar_mass*g0*(z - z_curr)/(r_gas*t_mid))
        z_curr = z
        p_ext.append(p_curr)

    t_ext = t_intercept + lapse*ht_ext
    rho_ext = np.array(p_ext)*molar_mass/(r_gas*t_ext)

    ht_new = np.r_[ht_ext[::-1], ht[k:]]
    rho_new = np.r_[rho_ext[::-1], rho[k:]]

    info = {
        'ht_free_start_m': float(ht[k]),
        'ht_bottom_m': float(ht_ext[-1]) if len(ht_ext) else float(ht[k]),
        'isothermal': bool(isothermal),
        'lapse_rate_K_per_km': float(lapse*1000),
        'T_free_start_K': float(temp[k]),
        'molar_mass_g_mol': float(molar_mass*1000),
        }

    return ht_new, rho_new, info


def fitDensityPoly(ht, rho, ht_top):
    """ Fit the MetSim density polynomial (log10 rho as a 6th order polynomial of ht/1e6) to the profile, up to
    the first tabulated height above ht_top.

    Arguments:
        ht: [ndarray] Heights (m, ascending).
        rho: [ndarray] Densities (kg/m^3).
        ht_top: [float] Top height the fit has to cover (m), e.g. the simulation start height.

    Return:
        (dens_co, fit_info): [ndarray] Polynomial coefficients, [dict] fit range and residuals.

    """

    # Include the first table point above the top height
    n_fit = min(np.searchsorted(ht, ht_top, side='right') + 1, len(ht))
    ht_fit = ht[:n_fit]
    log_rho = np.log10(rho[:n_fit])

    dens_co = np.polynomial.polynomial.polyfit(ht_fit/1e6, log_rho, 6)
    resid = np.polynomial.polynomial.polyval(ht_fit/1e6, dens_co) - log_rho

    fit_info = {
        'ht_min_km': float(ht_fit[0]/1000),
        'ht_max_km': float(ht_fit[-1]/1000),
        'n_points': int(n_fit),
        'rms_log10': float(np.sqrt(np.mean(resid**2))),
        'max_abs_log10': float(np.max(np.abs(resid))),
        'max_density_error_percent': float(100*(10**np.max(np.abs(resid)) - 1)),
        }

    return dens_co, fit_info


def loadHypsometry(csv_path, datum_elevation):
    """ Load a hypsometry table (elevation bins and cumulative area fraction).

    Arguments:
        csv_path: [str] Hypsometry CSV (see Mars_MOLA_hypsometry.csv).
        datum_elevation: [float] Elevation of the height datum (m), subtracted from the elevations.

    Return:
        [dict] 'elevation_m' (upper bin edges from the datum) and 'cumulative_fraction' (area fraction below).

    """

    with open(csv_path) as f:
        rows = [line for line in f if not line.lstrip().startswith('#')]

    data = np.genfromtxt(rows[1:], delimiter=',')

    return {'elevation_m': data[:, 1] - datum_elevation, 'cumulative_fraction': data[:, 3]}


def areaFractionAbove(hypsometry, ht):
    """ Fraction of the surface higher than the given elevation (m from the datum). """

    return 1.0 - float(np.interp(ht, hypsometry['elevation_m'], hypsometry['cumulative_fraction']))


def heightForDensity(ht, rho, rho_target):
    """ Height at which the tabulated profile has the given density (log-linear interpolation). The density must
    fall with height. Above the top of the table, the top segment is extrapolated (an exponential atmosphere, as
    the simulation does), with a note; a density above the bottom of the table is refused. """

    if not np.all(np.diff(rho) < 0):
        raise ValueError("The density of the atmosphere profile does not fall with height everywhere")

    if rho_target > rho[0]:
        raise ValueError("The density {:.3e} kg/m^3 is above the bottom of the atmosphere profile ({:.3e} kg/m^3 at "
            "{:.1f} km)".format(rho_target, rho[0], ht[0]/1000))

    if rho_target < rho[-1]:
        slope = (ht[-1] - ht[-2])/(math.log10(rho[-1]) - math.log10(rho[-2]))
        ht_target = float(ht[-1] + slope*(math.log10(rho_target) - math.log10(rho[-1])))
        print("NOTE: the density {:.3e} kg/m^3 is above the top of the atmosphere profile ({:.1f} km), its height is "
            "extrapolated exponentially to {:.1f} km".format(rho_target, ht[-1]/1000, ht_target/1000))
        return ht_target

    # Density decreases with height, so interpolate on the reversed arrays
    return float(np.interp(np.log10(rho_target), np.log10(rho[::-1]), ht[::-1]))

### ###



### SIMULATION ###

def loadFitConstants(json_path):
    """ Load MetSim constants (a fit, or a planet run saved by runPlanetEntry, with its triggers) and check that
    they can be pinned to the dynamic pressure.

    Arguments:
        json_path: [str] Path to the MetSim sim_fit JSON file.

    Return:
        const: [MetSimErosion.Constants]

    """

    const, _ = loadConstants(json_path)
    const.dens_co = np.array(const.dens_co, dtype=np.float64)

    # Erosion onset is height-triggered in the engine - a dynamic pressure version is not implemented yet
    if const.erosion_on:
        raise NotImplementedError("The fit uses erosion (erosion_on = True); pinning the erosion onset to the "
            "dynamic pressure is not implemented yet, only complex fragmentation entries are")

    if const.fragmentation_on:
        for frag_entry in const.fragmentation_entries:
            if frag_entry.upward_only:
                raise NotImplementedError("Upward-only fragmentation entries (Earth grazers) are not supported")

    return const


def entriesAfterDynPressurePeak(results):
    """ Fragmentation entries performed after the dynamic pressure of the main fragment had peaked, i.e. at a lower
    dynamic pressure than before. Triggered by the dynamic pressure on the planet, such an entry fires when the
    rising dynamic pressure first reaches its value, if it does, before the peak and possibly before the entries
    that preceded it on Earth. An entry with a parent (applied to the fragments of another entry) is compared with
    the highest dynamic pressure of the fragment it was first applied to, since the fragment was made.

    Arguments:
        results: [SimulationResults] Earth run.

    Return:
        [list] Indices of the entries.

    """

    dyn = np.asarray(results.main_dyn_press_arr, dtype=np.float64)
    time_arr = np.asarray(results.time_arr, dtype=np.float64)

    out = []
    for i, frag_entry in enumerate(results.const.fragmentation_entries):

        if not frag_entry.done:
            continue

        # An entry with a parent: the highest dynamic pressure of its fragment
        if getattr(frag_entry, 'parent', None) is not None:
            peak = getattr(frag_entry, 'dyn_pressure_peak', None)
            if (peak is not None) and (frag_entry.dyn_pressure < peak*(1 - 1e-9)):
                out.append(i)
            continue

        # The dynamic pressure of the steps before the one in which the entry fired
        before = dyn[(time_arr <= frag_entry.time + 1e-9) & np.isfinite(dyn)]
        if len(before) and (frag_entry.dyn_pressure < np.max(before)*(1 - 1e-9)):
            out.append(i)

    return out


def runSim(const):
    """ Run MetSimErosion on a copy of the constants and return the SimulationResults. The constants used in the
    run (with the fragmentation outputs and the records of the run) are in results.const. """

    const = copy.deepcopy(const)
    frag_main, results_list, wake_results = MetSimErosion.runSimulation(const, compute_wake=False)

    with np.errstate(divide='ignore', invalid='ignore'):
        results = SimulationResults(const, frag_main, results_list, wake_results)

    return results


# Quantities of the fragment an entry applies to that can trigger the fragmentation entries (see
#   MetSimErosion.applyFragmentationEntries)
TRIGGERS = ('dyn_pressure', 'energy_per_mass', 'energy_per_area', 'density')


def buildPlanetConstants(const_earth, results_earth, planet, dens_co, h_init, v_init, zenith_angle,
    atm_table=None, h_kill=0.0, record_heights=None, trigger='dyn_pressure'):
    """ Constants of the planet simulation: the Earth fit with the planet's atmosphere, geometry and entry
    conditions, and every fragmentation entry triggered by the dynamic pressure it had in the Earth run.

    The simulation ends at h_kill (the lowest ground elevation considered). The time step, P_0m,
    v_kill (end of ablation) and m_kill of the Earth fit are kept.

    Arguments:
        const_earth: [Constants] Earth fit.
        results_earth: [SimulationResults] Earth run of the fit.
        planet: [dict] Planet definition (see PLANETS).
        dens_co: [ndarray] Planet atmosphere density polynomial (used by the engine only if no table is given,
            and by the MetSim GUI).
        h_init: [float] Start height (m).
        v_init: [float] Speed at the start height (m/s).
        zenith_angle: [float] Zenith angle at the start height (rad).

    Keyword arguments:
        atm_table: [tuple] (heights in m, densities in kg/m^3) of the tabulated atmosphere used by the engine
            (log-linear interpolation). None to use the polynomial.
        h_kill: [float] Bottom of the simulation (m): the lowest ground elevation considered.
        record_heights: [list] Ground elevations (m) at which the arrival state of every fragment is recorded.
        trigger: [str] Quantity that triggers every entry at its Earth value (see TRIGGERS), of the fragment the
            entry applies to (the main fragment, or the fragments made by its parent entry): the dynamic pressure
            (default), the aerodynamic energy received per unit mass or per unit area, or the atmosphere density.

    Return:
        const: [MetSimErosion.Constants]

    """

    const = copy.deepcopy(const_earth)

    const.dens_co = np.array(dens_co, dtype=np.float64)
    if atm_table is None:
        const.atm_density_model = 'polynomial'
        const.atm_table_ht = None
        const.atm_table_log10_rho = None
    else:
        const.atm_density_model = 'table'
        const.atm_table_ht = [float(h) for h in atm_table[0]]
        const.atm_table_log10_rho = [float(np.log10(rho)) for rho in atm_table[1]]
    const.atm_density_info = None
    const.h_init = h_init
    const.v_init = v_init
    const.zenith_angle = zenith_angle
    const.r_earth = planet['radius']
    const.G0 = planet['g0']
    const.h_kill = h_kill
    const.record_heights = None if record_heights is None else [float(ht) for ht in record_heights]
    const.record_min_mass = 1e-4

    # Record the fragments which reach the ground or stop ablating, and stop those which leave the atmosphere
    const.record_terminated = True
    const.kill_escaped = True

    # The motion is relative to the planet, without the rotation of the Earth of a fit made relative to the ground
    #   (which SimulationResults would add to the speeds and lengths), and without the length limit of the Earth
    #   path
    const.v_rotation = 0.0
    const.len_kill = -1.0

    # Clear the outputs of the Earth fit
    for attr in ('erosion_beg_vel', 'erosion_beg_mass', 'erosion_beg_dyn_press', 'mass_at_erosion_change',
        'energy_per_cs_before_erosion', 'energy_per_mass_before_erosion', 'main_mass_exhaustion_ht'):
        setattr(const, attr, None)
    const.main_bottom_ht = h_init
    const.terminated_fragments = []

    if trigger not in TRIGGERS:
        raise ValueError("Unknown trigger '{:s}', use one of {:s}".format(trigger, ', '.join(TRIGGERS)))

    # Pin every entry to the value the trigger quantity of its fragment had when it was performed on Earth.
    #   An entry that was not performed on Earth is not performed on the planet either.
    for frag_entry, frag_entry_earth in zip(const.fragmentation_entries,
        results_earth.const.fragmentation_entries):

        frag_entry.trigger_quantity = trigger
        frag_entry.trigger_value = float(getattr(frag_entry_earth, trigger)) if frag_entry_earth.done else math.inf

        frag_entry.fragments = []

    return const


def saveRunConstants(const, dir_path, file_name):
    """ Save the constants of a run to JSON (GUI.saveConstants), with all its arrays as lists. """

    const = copy.deepcopy(const)
    for key, value in const.__dict__.items():
        if isinstance(value, np.ndarray):
            setattr(const, key, value.tolist())

    saveConstants(const, dir_path, file_name)


def reloadedConstants(const):
    """ The constants of a run after saving them to JSON and loading them back with GUI.loadConstants. """

    dir_path = tempfile.mkdtemp()
    try:
        saveRunConstants(const, dir_path, 'constants.json')
        return loadFitConstants(os.path.join(dir_path, 'constants.json'))

    finally:
        shutil.rmtree(dir_path)


def sameRun(results_a, results_b):
    """ True if two runs have identical light curves, leading-fragment heights and main-fragment masses. """

    return bool(np.array_equal(results_a.abs_magnitude, results_b.abs_magnitude)
        and np.array_equal(results_a.leading_frag_height_arr, results_b.leading_frag_height_arr, equal_nan=True)
        and np.array_equal(results_a.main_mass_arr, results_b.main_mass_arr, equal_nan=True))


def heightEquivalentConstants(results_planet):
    """ Standard MetSim constants (height-triggered entries, loadable in the MetSim GUI) that reproduce a dynamic
    pressure pinned run: every performed entry gets the height at which it fired (+1 mm, so it fires on the same
    time step), entries that were not performed are removed. """

    const = copy.deepcopy(results_planet.const)
    const.terminated_fragments = []

    frag_entries = []
    for frag_entry in const.fragmentation_entries:
        if frag_entry.done:
            frag_entry.height = frag_entry.fragmentation_height + 0.001
            frag_entry.trigger_quantity = None
            frag_entry.trigger_value = None
            frag_entry.fragments = []
            frag_entry.done = False

            frag_entries.append(frag_entry)

    const.fragmentation_entries = frag_entries
    const.fragmentation_on = len(frag_entries) > 0

    return const

### ###



### ANALYSIS ###

def _finiteTrack(results):
    """ Time, leading fragment height, speed and absolute magnitude, only where the height is defined. """

    ht = results.leading_frag_height_arr
    mask = np.isfinite(ht)

    return results.time_arr[mask], ht[mask], results.leading_frag_vel_arr[mask], results.abs_magnitude[mask]


def trackToLowest(results):
    """ Time, leading fragment height, speed and absolute magnitude up to the first contact of the leading fragment
    with the bottom of the simulation (h_kill), or to its lowest point if it does not get there. After a fragment
    reaches the bottom the leading fragment is another one higher up, which would draw the track backwards; the
    light of the fragments left in the air at that point is negligible. """

    time_arr, ht, vel, mag = _finiteTrack(results)
    bottom = np.flatnonzero(ht <= results.const.h_kill)
    k = (int(bottom[0]) if len(bottom) else int(np.argmin(ht))) + 1

    return time_arr[:k], ht[:k], vel[:k], mag[:k]


def luminousSegment(results, mag_beg, mag_end):
    """ Begin and end of the luminous flight for absolute magnitude thresholds (total luminosity, heights of the
    leading fragment): the begin is the first time the meteor is brighter than mag_beg, the end is the lowest
    point reached while it is brighter than mag_end (both linearly interpolated to the threshold between steps).

    Return:
        [dict] begin_ht, end_ht (m), begin_time, end_time (s), luminous_at_bottom [bool] (still brighter than
            mag_end within one step of h_kill - the lowest ground elevation considered on the planet). None values
            if never brighter.

    """

    time_arr, ht, vel, mag = _finiteTrack(results)

    out = {'begin_ht': None, 'begin_time': None, 'end_ht': None, 'end_time': None, 'luminous_at_bottom': False}

    bright = np.where(mag <= mag_beg)[0]
    if len(bright):
        k = bright[0]
        if k > 0:
            frac = (mag_beg - mag[k - 1])/(mag[k] - mag[k - 1])
            out['begin_ht'] = float(ht[k - 1] + frac*(ht[k] - ht[k - 1]))
            out['begin_time'] = float(time_arr[k - 1] + frac*(time_arr[k] - time_arr[k - 1]))
        else:
            out['begin_ht'], out['begin_time'] = float(ht[k]), float(time_arr[k])

    bright = np.where(mag <= mag_end)[0]
    if len(bright):

        # Lowest bright point. The leading fragment height is not monotonic when fragments are killed (after one
        #   hits the ground, the next leading fragment is higher up), so the last bright step is not necessarily
        #   the lowest one
        k = bright[np.argmin(ht[bright])]
        out['end_ht'], out['end_time'] = float(ht[k]), float(time_arr[k])

        # Interpolate to the threshold if the same descent continues below it
        if (k < len(mag) - 1) and (ht[k + 1] < ht[k]) and (mag[k + 1] > mag_end):
            frac = (mag_end - mag[k])/(mag[k + 1] - mag[k])
            out['end_ht'] = float(ht[k] + frac*(ht[k + 1] - ht[k]))
            out['end_time'] = float(time_arr[k] + frac*(time_arr[k + 1] - time_arr[k]))

        out['luminous_at_bottom'] = bool(ht[k] <= results.const.h_kill + vel[k]*results.const.dt)

    return out


def _descendingTrack(results):
    """ The track of _finiteTrack down to its lowest point. When a leading fragment ends, the next one is higher up,
    so after the lowest point the heights are not monotonic and cannot be interpolated. """

    time_arr, ht, vel, mag = _finiteTrack(results)
    k = int(np.argmin(ht)) + 1

    return time_arr[:k], ht[:k], vel[:k], mag[:k]


def magnitudeAtHeight(results, ht_query):
    """ Absolute magnitude of the simulation at the given leading fragment height (first passage). In the time step
    in which the leading fragment at the lowest point slows down below v_kill, it gives light only until then, and
    its magnitude, averaged over the step, depends on where in the step this happens: below the point before, the
    magnitude is that of this point. """

    _, ht, vel, mag = _descendingTrack(results)

    # Leave out the step in which the leading fragment at the lowest point slowed down below v_kill
    if (len(ht) > 1) and (vel[-1] < results.const.v_kill):
        ht, mag = ht[:-1], mag[:-1]

    return float(np.interp(ht_query, ht[::-1], mag[::-1]))


def lightCurveResiduals(results, lc_data):
    """ Observed minus simulated absolute magnitude for every station of a light curve file.

    Return:
        [dict] Per station: number of points, mean and RMS residual (mag).

    """

    _, ht, _, mag = _descendingTrack(results)

    out = {}
    for site in lc_data.sites:

        ht_obs = np.array(lc_data.height_data[site])
        mag_obs = np.array(lc_data.abs_mag_data[site])

        within = (ht_obs >= np.min(ht)) & (ht_obs <= np.max(ht))
        if not np.any(within):
            continue

        resid = mag_obs[within] - np.interp(ht_obs[within], ht[::-1], mag[::-1])
        out[site.strip()] = {
            'n': int(np.sum(within)),
            'mean': float(np.mean(resid)),
            'rms': float(np.sqrt(np.mean(resid**2))),
            }

    return out


def dynamicsResiduals(results, traj):
    """ Along-track residuals of the simulated dynamics against the trajectory observations: the simulated time at
    every observed height is compared with the observed time (one common time offset), and converted to distance
    with the simulated speed.

    Return:
        [dict] Per station and 'all': number of points and RMS along-track residual (m).

    """

    time_arr, ht, vel, _ = _descendingTrack(results)

    per_station = []
    for obs in traj.observations:

        if getattr(obs, 'ignore_station', False):
            continue

        mask = np.array(obs.ignore_list) == 0
        ht_obs = np.array(obs.model_ht)[mask]
        time_obs = np.array(obs.time_data)[mask]

        within = (ht_obs >= np.min(ht)) & (ht_obs <= np.max(ht))
        time_sim = np.interp(ht_obs[within], ht[::-1], time_arr[::-1])
        vel_sim = np.interp(ht_obs[within], ht[::-1], vel[::-1])

        per_station.append((str(obs.station_id), time_obs[within] - time_sim, vel_sim))

    # One common time offset between the simulation and the observations
    offset = np.median(np.concatenate([dt for _, dt, _ in per_station]))

    out = {}
    resid_all = []
    for station_id, dt, vel_sim in per_station:
        resid = (dt - offset)*vel_sim
        resid_all.append(resid)
        out[station_id] = {'n': int(len(resid)), 'rms_m': float(np.sqrt(np.mean(resid**2)))}

    resid_all = np.concatenate(resid_all)
    out['all'] = {'n': int(len(resid_all)), 'rms_m': float(np.sqrt(np.mean(resid_all**2)))}

    return out


def fragmentationTable(results_earth, results_planet):
    """ Earth vs planet summary of every fragmentation entry. """

    table = []
    for entry_e, entry_p in zip(results_earth.const.fragmentation_entries,
        results_planet.const.fragmentation_entries):

        row = {
            'type': entry_e.frag_type,
            'mass_percent': entry_e.mass_percent,
            'number': entry_e.number,
            'earth_entry_ht_km': entry_e.height/1000,
            'earth_ht_km': entry_e.fragmentation_height/1000 if entry_e.done else None,
            'earth_dyn_pressure_kPa': entry_e.dyn_pressure/1000 if entry_e.done else None,
            'earth_velocity_kms': entry_e.velocity/1000 if entry_e.done else None,
            'earth_parent_mass_kg': entry_e.parent_mass,
            'planet_performed': bool(entry_p.done),
            }

        if entry_p.done:
            row.update({
                'planet_ht_km': entry_p.fragmentation_height/1000,
                'planet_dyn_pressure_kPa': entry_p.dyn_pressure/1000,
                'planet_velocity_kms': entry_p.velocity/1000,
                'planet_parent_mass_kg': entry_p.parent_mass,
                'planet_time_s': entry_p.time,
                })

        table.append(row)

    return table


def terminalSummary(results, min_piece_mass=1e-3):
    """ Final state of the main fragment and of all fragments terminated with mass left, grouped by the reason
    (h_kill: reached the bottom of the simulation - the lowest ground elevation on the planet; v_kill: ablation
    stopped in the air,
    dark flight follows).

    Keyword arguments:
        min_piece_mass: [float] Pieces at least this massive (kg) are listed individually.

    """

    const = results.const
    frag_main = results.frag_main

    out = {
        'main': {
            'mass_kg': float(frag_main.m),
            'velocity_kms': float(frag_main.v/1000),
            'height_km': float(frag_main.h/1000),
            },
        }

    for reason in ('h_kill', 'v_kill'):

        records = [rec for rec in const.terminated_fragments if rec['reason'] == reason]

        pieces = [rec for rec in records if rec['mass'] >= min_piece_mass]
        pieces.sort(key=lambda rec: rec['mass'], reverse=True)

        out[reason] = {
            'n_objects': int(sum(rec['n_grains'] for rec in records)),
            'total_mass_kg': float(sum(rec['mass_total'] for rec in records)),
            'pieces_above_min_mass': [
                {
                    'mass_kg': float(rec['mass']),
                    'number': int(rec['n_grains']),
                    'velocity_kms': float(rec['velocity']/1000),
                    'height_km': float(rec['height']/1000),
                    'zenith_angle_deg': float(math.degrees(rec['zenith_angle_local'])),
                    'kinetic_energy_MJ': float(0.5*rec['mass']*rec['velocity']**2/1e6),
                    'main': bool(rec['main']),
                    'origin': 'main' if rec['main'] else (
                        const.fragmentation_entries[rec['complex_id']].frag_type
                        + '#{:d}'.format(rec['complex_id']) if rec['complex_id'] is not None else 'erosion')
                        + (' grains' if rec['grain'] else ''),
                    }
                for rec in pieces
                ],
            }

    return out


def _pieceState(rec):
    """ Arrival or end-of-ablation state of one recorded fragment, in the terms used for impact modelling. """

    mass = float(rec['mass'])
    diameter = (6*mass/(math.pi*rec['rho']))**(1/3.0)

    return {
        'mass_kg': mass,
        'number': int(rec['n_grains']),
        'bulk_density_kg_m3': float(rec['rho']),
        'diameter_m': float(diameter),
        'velocity_kms': float(rec['velocity']/1000),
        'impact_angle_deg': float(90 - math.degrees(rec['zenith_angle_local'])),
        'kinetic_energy_MJ': float(0.5*mass*rec['velocity']**2/1e6),
        'height_km': float(rec['height']/1000),
        'main': bool(rec['main']),
        }


def arrivalStates(results, min_piece_mass=1e-3):
    """ For every recorded ground elevation, the fragments that reach it still ablating (arrival state) and those
    whose ablation ended above it (state at the end of ablation; the dark flight is not computed).

    Keyword arguments:
        min_piece_mass: [float] Only fragments at least this massive (kg) are listed.

    Return:
        [list of dict] One entry per ground elevation, from the highest down.

    """

    const = results.const

    # Fragments which ended above the ground: stopped (v_kill), or ended by another limit of MetSim
    ended = [rec for rec in const.terminated_fragments
        if (rec['reason'] not in ('h_kill', 'escaped')) and (rec['mass'] >= min_piece_mass)]
    main_escaped = any(rec['main'] and (rec['reason'] == 'escaped') for rec in const.terminated_fragments)

    out = []
    for level in const.record_heights:

        arriving = [rec for rec in const.height_crossings
            if (rec['height'] == level) and (rec['mass'] >= min_piece_mass)]
        ended_above = [rec for rec in ended if rec['height'] > level]

        main_arrival = next((rec for rec in arriving if rec['main']), None)
        main_ended = next((rec for rec in ended_above if rec['main']), None)

        if main_arrival is not None:
            main = dict(_pieceState(main_arrival), fate='arrives ablating')
        elif main_ended is not None:
            main = dict(_pieceState(main_ended), fate='ablation ended above')
        elif main_escaped:
            main = {'fate': 'left the atmosphere'}
        else:
            main = {'fate': 'ablated away'}

        out.append({
            'ground_m': float(level),
            'main': main,
            'pieces_arriving': [_pieceState(rec) for rec in arriving],
            'pieces_ended_above': [_pieceState(rec) for rec in ended_above],
            })

    return out


def runSummary(results, mag_beg, mag_end):
    """ Main numbers of a run. """

    time_arr, ht, vel, mag = _finiteTrack(results)
    k_peak = int(np.argmin(mag))

    segment = luminousSegment(results, mag_beg, mag_end)
    segment_rel = luminousSegment(results, mag[k_peak] + 2.5, mag[k_peak] + 2.5)

    main_dyn = results.main_dyn_press_arr
    k_dyn = int(np.nanargmax(main_dyn))

    return {
        'h_init_km': results.const.h_init/1000,
        'v_init_kms': results.const.v_init/1000,
        'zenith_angle_deg': math.degrees(results.const.zenith_angle),
        'peak_abs_mag': float(mag[k_peak]),
        'peak_ht_km': float(ht[k_peak]/1000),
        'peak_velocity_kms': float(vel[k_peak]/1000),
        'begin_ht_km': None if segment['begin_ht'] is None else segment['begin_ht']/1000,
        'end_ht_km': None if segment['end_ht'] is None else segment['end_ht']/1000,
        'luminous_duration_s': None if (segment['begin_time'] is None) or (segment['end_time'] is None)
            else segment['end_time'] - segment['begin_time'],
        'luminous_at_bottom': segment['luminous_at_bottom'],
        'begin_ht_km_dM2.5': None if segment_rel['begin_ht'] is None else segment_rel['begin_ht']/1000,
        'end_ht_km_dM2.5': None if segment_rel['end_ht'] is None else segment_rel['end_ht']/1000,
        'max_main_dyn_pressure_kPa': float(main_dyn[k_dyn]/1000),
        'max_main_dyn_pressure_ht_km': float(results.main_height_arr[k_dyn]/1000),
        'last_step_ht_km': float(ht[-1]/1000),
        'last_step_velocity_kms': float(vel[-1]/1000),
        'last_step_abs_mag': float(mag[-1]),
        }

### ###



### PLOTS ###

def _styleAxes(ax):
    """ Recessive grid and spines. """

    ax.grid(color='#e4e3df', linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    for spine in ('left', 'bottom'):
        ax.spines[spine].set_color(COLOR_MUTED)


def coverLimits(default, values=(), margin=0.0, scale='linear'):
    """ Limits of an axis that keep a default range and widen a side only where the given values go past it, then
    with a margin beyond them (in the units of the axis, or in decades on a log axis). The figures of a fireball
    whose data fit in the default range stay the same, those of another one are not cut. A default with lo > hi (an
    inverted axis, e.g. magnitudes) stays inverted. To widen one side only, give the values of that side (e.g. the
    brightest magnitude).

    Arguments:
        default: [tuple] (lo, hi) default limits.

    Keyword arguments:
        values: [array_like] Values to cover (non-finite ones, and non-positive ones on a log axis, are ignored).
        margin: [float] Margin beyond the values.
        scale: [str] 'linear' or 'log'.

    Return:
        (lo, hi): [tuple of floats]

    """

    lo, hi = default
    vals = np.asarray(values, dtype=np.float64).ravel()
    vals = vals[np.isfinite(vals)]
    if scale == 'log':
        vals = vals[vals > 0]
    if len(vals) == 0:
        return lo, hi

    v_min, v_max = np.min(vals), np.max(vals)
    if scale == 'log':
        below, above = v_min/10**margin, v_max*10**margin
    else:
        below, above = v_min - margin, v_max + margin

    low, high = min(lo, hi), max(lo, hi)
    low = below if v_min < low else low
    high = above if v_max > high else high

    return (low, high) if lo <= hi else (high, low)


def visibleHeights(results, faint=4.0):
    """ Heights (km) of a run where it is at least as bright as the absolute magnitude faint. """

    _, ht, _, mag = _finiteTrack(results)

    return ht[mag <= faint]/1000


def pressureHeights(results, min_kpa=1.0):
    """ Highest height (km) where the dynamic pressure on the main fragment is at least min_kpa. """

    dyn, ht = results.main_dyn_press_arr, results.main_height_arr
    ok = np.isfinite(dyn) & np.isfinite(ht) & (dyn >= 1000*min_kpa)

    return float(np.max(ht[ok], initial=0))/1000


def limitingMagnitudes(*thresholds):
    """ Limiting magnitudes (every 0.25 mag) of the figures of the begin and end heights: from -9 to 4, or from
    brighter or to fainter ones if the thresholds of the observations are beyond them. """

    bright, faint = coverLimits((-9, 4), thresholds, margin=0.5)

    return np.arange(math.floor(4*bright)/4, math.ceil(4*faint)/4 + 0.01, 0.25)


def entryMarker(color, child, size=24):
    """ Marker of a fragmentation entry in the plots (keyword arguments of scatter): a dot for an entry applied to
    the main fragment, an open diamond for an entry with a parent (applied to the fragments made by another entry,
    and triggered by their own values, not by those of the main fragment). """

    if child:
        return dict(marker='D', s=0.8*size, facecolor='white', edgecolor=color, linewidths=1.0)

    return dict(s=size, color=color)


def brightestMagnitude(*runs):
    """ Brightest absolute magnitude of the runs. """

    return min(float(np.min(_finiteTrack(res)[3])) for res in runs)


# Legend positions inside an axes, in the order they are tried by keepLegendsOffData
LEGEND_LOCS = ('upper right', 'upper left', 'lower left', 'lower right', 'center right', 'center left',
    'upper center', 'lower center', 'center')


def _densify(xy, step_px=2.0):
    """ Points along a polyline in display coordinates, at most step_px apart (non-finite points break it). """

    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    out = []
    good = np.all(np.isfinite(xy), axis=1)
    for start, stop in _runs(good):
        part = xy[start:stop]
        if len(part) < 2:
            out.append(part)
            continue
        seg = np.diff(part, axis=0)
        n = np.clip(np.ceil(np.hypot(seg[:, 0], seg[:, 1])/step_px).astype(int), 1, 5000)
        idx = np.repeat(np.arange(len(seg)), n)
        first = np.repeat(np.cumsum(n) - n, n)
        frac = (np.arange(len(idx)) - first)/n[idx]
        out.append(np.vstack([part[idx] + seg[idx]*frac[:, None], part[-1:]]))

    return np.vstack(out) if out else np.zeros((0, 2))


def _runs(mask):
    """ (start, stop) of the runs of True in a boolean array. """

    edges = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0])


def _drawnData(ax, skip=None, bars=True):
    """ What a legend must not cover in an axes, in display coordinates: points along the lines (also reference lines,
    step histograms and the edges of the shaded areas between curves) and the markers, and the boxes of the bars,
    other filled shapes and the texts (but the text skip; without the bars if not bars). Spans across the whole axes
    (background bands) are not counted. """

    from matplotlib.collections import LineCollection, PathCollection, PolyCollection
    import matplotlib.patches as mpatches

    points, boxes = [], []

    renderer = ax.figure.canvas.get_renderer()
    for text in ax.texts:
        if text.get_visible() and text.get_text().strip() and (text is not skip):
            boxes.append(text.get_window_extent(renderer))

    for line in ax.get_lines():
        if not line.get_visible():
            continue
        xy = line.get_transform().transform(np.asarray(line.get_xydata(), dtype=np.float64))
        if (line.get_linestyle() not in ('None', 'none', '', ' ')) and (line.get_linewidth() > 0):
            points.append(_densify(xy))
        else:
            points.append(xy[np.all(np.isfinite(xy), axis=1)])

    for coll in ax.collections:
        if not coll.get_visible():
            continue
        if isinstance(coll, LineCollection):
            for seg in coll.get_segments():
                points.append(_densify(coll.get_transform().transform(seg)))
        elif isinstance(coll, PathCollection) and len(coll.get_offsets()):
            xy = coll.get_offset_transform().transform(np.asarray(coll.get_offsets(), dtype=np.float64))
            points.append(xy[np.all(np.isfinite(xy), axis=1)])
        elif isinstance(coll, PolyCollection):
            for path in coll.get_paths():
                for poly in path.to_polygons(closed_only=False):
                    points.append(_densify(coll.get_transform().transform(poly)))

    for patch in ax.patches:
        if (not patch.get_visible()) or (patch.get_data_transform() in (ax.get_xaxis_transform(),
                ax.get_yaxis_transform())):
            continue
        if isinstance(patch, mpatches.StepPatch) or (not patch.get_fill()):
            for poly in patch.get_path().to_polygons(closed_only=False):
                points.append(_densify(patch.get_transform().transform(poly)))
        elif bars:
            boxes.append(patch.get_window_extent())

    pts = np.vstack(points) if points else np.zeros((0, 2))

    # Only what is drawn: the data are clipped to the axes
    area = ax.bbox
    pts = pts[(pts[:, 0] >= area.x0) & (pts[:, 0] <= area.x1) & (pts[:, 1] >= area.y0) & (pts[:, 1] <= area.y1)]
    from matplotlib.transforms import Bbox
    boxes = [box for box in (Bbox.intersection(b, area) for b in boxes) if box is not None]

    return pts, boxes


def _legendOverlap(fig, legend, renderer, clearance=3.0, bars=True):
    """ Number of drawn points and boxes of every axes of the figure under the legend (or a text), or closer to it than
    clearance (display pixels). """

    box = legend.get_window_extent(renderer)
    x0, y0, x1, y1 = box.x0 - clearance, box.y0 - clearance, box.x1 + clearance, box.y1 + clearance

    count = 0
    for ax in fig.axes:
        pts, boxes = _drawnData(ax, skip=legend, bars=bars)
        if len(pts):
            count += int(np.sum((pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)))
        for b in boxes:
            if (min(b.x1, x1) - max(b.x0, x0) > 1) and (min(b.y1, y1) - max(b.y0, y0) > 1):
                count += 1

    return count


def movableText(ax, places, text, **kwargs):
    """ A text of an axes with the places where it can be, in order of preference: keepTextsOffData leaves it in the
    first one where it covers no drawn data and no other text.

    Arguments:
        ax: [Axes]
        places: [list] (x, y, horizontal alignment, vertical alignment), in the coordinates of the transform given.
        text: [str]

    Keyword arguments: those of ax.text, and
        bars: [bool] Whether the bars count as data (not for their labels; True by default).
        clearance: [float] Margin around the text that has to be free too (display pixels, 0 by default).

    Return:
        [Text]

    """

    bars, clearance = kwargs.pop('bars', True), kwargs.pop('clearance', 0.0)
    x, y, ha, va = places[0]
    artist = ax.text(x, y, text, ha=ha, va=va, **kwargs)
    artist.places, artist.bars, artist.clearance = list(places), bars, clearance

    return artist


def keepTextsOffData(fig):
    """ Move every text made with movableText that covers drawn data (lines, markers, bars) or another text to the
    first of its places where it does not; if there is none, to the place where it covers the least. Call it on the
    finished figure, before keepLegendsOffData (the legends keep off the texts).

    Return:
        [list] (axes index, text) of every text moved from its first place.

    """

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    moved = []

    for k, ax in enumerate(fig.axes):
        for text in ax.texts:
            if (not hasattr(text, 'places')) or (not text.get_visible()):
                continue

            covered = []
            for x, y, ha, va in text.places:
                text.set_position((x, y))
                text.set_ha(ha)
                text.set_va(va)
                covered.append(_legendOverlap(fig, text, renderer, clearance=text.clearance, bars=text.bars))
                if covered[-1] == 0:
                    break

            best = int(np.argmin(covered))
            x, y, ha, va = text.places[best]
            text.set_position((x, y))
            text.set_ha(ha)
            text.set_va(va)
            if best > 0:
                moved.append((k, text.get_text()))

    return moved


def keepLegendsOffData(fig, verbose=True):
    """ Move every legend of the figure that covers drawn data (lines, markers, histograms, bars) of any of its axes:
    first to the free places inside its axes (LEGEND_LOCS), then, with more room above the data (the upper limit of a
    linear y axis raised), to the upper places, and if nothing works, below its axes. Call it on the finished figure
    (after tight_layout), just before saving.

    Return:
        [list] (axes index, what was done) for every legend moved.

    """

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    moved = []

    for k, ax in enumerate(fig.axes):

        legend = ax.get_legend()
        if (legend is None) or (not legend.get_visible()):
            continue
        if _legendOverlap(fig, legend, renderer) == 0:
            continue

        legend.set_bbox_to_anchor(None)
        done = None
        for loc in LEGEND_LOCS:
            legend.set_loc(loc)
            if _legendOverlap(fig, legend, renderer) == 0:
                done = loc
                break

        if (done is None) and (ax.get_yscale() == 'linear') and (not ax.yaxis_inverted()):
            y0, y1 = ax.get_ylim()
            # The ticks stay those of the data range (no tick in the room made for the legend)
            ticks = [t for t in ax.get_yticks() if y0 - 1e-9*abs(y1 - y0) <= t <= y1 + 1e-9*abs(y1 - y0)]
            for extra in (0.15, 0.3, 0.5, 0.8):
                ax.set_ylim(y0, y1 + extra*(y1 - y0))
                ax.set_yticks(ticks)
                for loc in ('upper right', 'upper left', 'upper center'):
                    legend.set_loc(loc)
                    if _legendOverlap(fig, legend, renderer) == 0:
                        done = '{:s}, y axis {:.0f}% higher'.format(loc, 100*extra)
                        break
                if done:
                    break
            if done is None:
                ax.set_ylim(y0, y1)

        # Below the axes, under its tick labels and x label (their height in axes units changes with the layout)
        if done is None:
            legend.set_loc('upper center')
            for _ in range(3):
                fig.canvas.draw()
                y_below = ax.transAxes.inverted().transform((0, ax.xaxis.get_tightbbox(renderer).y0))[1]
                legend.set_bbox_to_anchor((0.5, y_below - 0.02), transform=ax.transAxes)
                fig.tight_layout()
            fig.canvas.draw()
            done = 'below the axes' + ('' if _legendOverlap(fig, legend, renderer) == 0 else ' (STILL COVERS DATA)')

        moved.append((k, done))
        if verbose:
            print("  Legend of axes {:d} moved: {:s}".format(k, done))

    return moved


def plotLightCurve(results_earth, results_planet, envelope_runs, lc_data, mag_beg, mag_end, obs_heights, planet_name,
    file_path):
    """ Absolute magnitude vs height: Earth observations and simulation, planet simulation (nominal and speed
    envelope), and the begin/end thresholds (obs_heights: the observed begin and end heights in m). """

    import matplotlib
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 7))

    # Observed light curves (neutral ink, one marker per station)
    if lc_data is not None:
        for site, marker in zip(lc_data.sites, ['o', 's', '^', 'D', 'v', 'P']):
            ax.scatter(lc_data.abs_mag_data[site], np.array(lc_data.height_data[site])/1000, s=14, marker=marker,
                facecolors='none', edgecolors=COLOR_OBS, linewidths=0.8, label='Observed, ' + site.strip(),
                zorder=2)

    # Earth simulation (every light curve down to where its leading fragment reaches the bottom, see trackToLowest)
    _, ht, _, mag = trackToLowest(results_earth)
    ax.plot(mag, ht/1000, color=COLOR_EARTH, linewidth=1.8, label='Earth, fit', zorder=4)

    # Planet speed envelope
    for (label, results_env), linestyle in zip(envelope_runs, ENVELOPE_LINESTYLES):
        _, ht, _, mag = trackToLowest(results_env)
        ax.plot(mag, ht/1000, color=COLOR_PLANET, linewidth=1.0, linestyle=linestyle, zorder=3,
            label='{:s}, {:s}'.format(planet_name, label))

    # Planet nominal
    _, ht, _, mag = trackToLowest(results_planet)
    ax.plot(mag, ht/1000, color=COLOR_PLANET, linewidth=1.8, zorder=5,
        label='{:s}, nominal ({:.1f} km/s)'.format(planet_name, results_planet.const.v_init/1000))

    # Thresholds
    ax.axvline(mag_beg, color=COLOR_MUTED, linewidth=0.9, linestyle=':', zorder=1)
    ax.axvline(mag_end, color=COLOR_MUTED, linewidth=0.9, linestyle=':', zorder=1)
    # Threshold labels above the plot area (x in data, y in axes coordinates), each on the outer side of its line so
    # that close thresholds do not run into each other (the axis is inverted: the brighter one is on the right)
    trans = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(mag_beg, 1.01, 'begin', color=COLOR_OBS, fontsize=8, ha=('left' if mag_beg < mag_end else 'right'),
        va='bottom', transform=trans)
    ax.text(mag_end, 1.01, 'end', color=COLOR_OBS, fontsize=8, ha=('right' if mag_beg < mag_end else 'left'),
        va='bottom', transform=trans)

    # Observed Earth begin and end
    ax.scatter([mag_beg, mag_end], [obs_heights[0]/1000, obs_heights[1]/1000], marker='x', s=40,
        color=COLOR_EARTH, zorder=6, label='Earth, observed begin/end')

    runs = [results_earth, results_planet] + [res for _, res in envelope_runs]
    obs_mag = [] if lc_data is None else [m for site in lc_data.sites for m in lc_data.abs_mag_data[site]]
    ax.set_xlim(*coverLimits((4, -13), [brightestMagnitude(*runs)] + ([min(obs_mag)] if obs_mag else []),
        margin=0.5))
    ax.set_ylim(*coverLimits((min(0, results_planet.const.h_kill/1000 - 0.5), 108),
        [max(np.max(visibleHeights(res, faint=mag_beg), initial=0) for res in runs)], margin=3))
    ax.set_xlabel('Absolute magnitude')
    ax.set_ylabel('Height (km)')
    _styleAxes(ax)
    ax.legend(fontsize=8, loc='upper right', frameon=False)

    fig.tight_layout()
    keepLegendsOffData(fig)
    fig.savefig(file_path, dpi=200)
    plt.close(fig)


def plotDynamicPressure(results_earth, results_planet, envelope_runs, planet_name, file_path):
    """ Main fragment dynamic pressure vs height, with the fragmentation entries on both planets (an entry with a
    parent at the dynamic pressure of its own fragment). """

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 7))

    def _curve(results, **kwargs):
        dyn = results.main_dyn_press_arr
        mask = np.isfinite(dyn) & (dyn > 0) & (results.main_mass_arr > 0)
        ax.plot(dyn[mask]/1000, results.main_height_arr[mask]/1000, **kwargs)

    _curve(results_earth, color=COLOR_EARTH, linewidth=1.8, label='Earth, fit')
    for (label, results_env), linestyle in zip(envelope_runs, ENVELOPE_LINESTYLES):
        _curve(results_env, color=COLOR_PLANET, linewidth=1.0, linestyle=linestyle,
            label='{:s}, {:s}'.format(planet_name, label))
    _curve(results_planet, color=COLOR_PLANET, linewidth=1.8, label='{:s}, nominal'.format(planet_name))

    # Fragmentation entries: performed ones as markers on each curve, the ones never reached on the planet as
    #   dotted lines at their Earth dynamic pressure. An entry with a parent is triggered by the dynamic pressure
    #   of its own fragment, off the curves of the main fragment
    unreached_labelled = False
    for entry_e, entry_p in zip(results_earth.const.fragmentation_entries,
        results_planet.const.fragmentation_entries):

        if not entry_e.done:
            continue

        child = getattr(entry_e, 'parent', None) is not None
        ax.scatter(entry_e.dyn_pressure/1000, entry_e.fragmentation_height/1000, zorder=5,
            **entryMarker(COLOR_EARTH, child, size=22))

        if entry_p.done:
            ax.scatter(entry_p.dyn_pressure/1000, entry_p.fragmentation_height/1000, zorder=5,
                **entryMarker(COLOR_PLANET, child, size=22))
        else:
            ax.axvline(entry_e.dyn_pressure/1000, color=COLOR_MUTED, linewidth=0.9, linestyle=':',
                label=None if unreached_labelled else 'Not reached on {:s}'.format(planet_name))
            unreached_labelled = True

    if any(getattr(entry, 'parent', None) is not None for entry in results_earth.const.fragmentation_entries
        if entry.done):
        ax.scatter([], [], label='Fragmentation of a fragment (at its own pressure)',
            **entryMarker(COLOR_OBS, True, size=22))

    ax.set_xscale('log')
    runs = [results_earth, results_planet] + [res for _, res in envelope_runs]
    ax.set_xlim(*coverLimits((1, 2e3), [np.nanmax(res.main_dyn_press_arr)/1000 for res in runs], margin=0.2,
        scale='log'))
    ax.set_ylim(*coverLimits((min(0, results_planet.const.h_kill/1000 - 0.5), 100),
        [max(pressureHeights(res) for res in runs)], margin=3))
    ax.set_xlabel('Dynamic pressure (kPa), lines: main fragment')
    ax.set_ylabel('Height (km)')
    _styleAxes(ax)
    ax.legend(fontsize=8, loc='upper right', frameon=False)

    fig.tight_layout()
    keepLegendsOffData(fig)
    fig.savefig(file_path, dpi=200)
    plt.close(fig)


def plotSpeedMass(results_earth, results_planet, envelope_runs, planet_name, file_path):
    """ Main fragment speed and mass vs height, in two panels. """

    import matplotlib.pyplot as plt

    fig, (ax_v, ax_m) = plt.subplots(1, 2, figsize=(10, 6), sharey=True)

    runs = [(results_earth, dict(color=COLOR_EARTH, linewidth=1.8, label='Earth, fit'))]
    runs += [(res, dict(color=COLOR_PLANET, linewidth=1.0, linestyle=linestyle,
        label='{:s}, {:s}'.format(planet_name, label)))
        for (label, res), linestyle in zip(envelope_runs, ENVELOPE_LINESTYLES)]
    runs += [(results_planet, dict(color=COLOR_PLANET, linewidth=1.8, label='{:s}, nominal'.format(planet_name)))]

    for results, style in runs:
        mask = (results.main_mass_arr > 0) & np.isfinite(results.main_height_arr)
        ax_v.plot(results.main_vel_arr[mask]/1000, results.main_height_arr[mask]/1000, **style)
        ax_m.plot(results.main_mass_arr[mask], results.main_height_arr[mask]/1000, **style)

    ax_v.set_xlabel('Main fragment speed (km/s)')
    ax_v.set_ylabel('Height (km)')
    ax_m.set_xlabel('Main fragment mass (kg)')
    ax_m.set_xscale('log')
    ax_v.set_ylim(*coverLimits((min(0, results_planet.const.h_kill/1000 - 0.5), 100),
        [max(pressureHeights(res) for res, _ in runs)], margin=3))
    for ax in (ax_v, ax_m):
        _styleAxes(ax)
    # The legend goes in the mass panel, empty above the fragmentations (the slow runs can cross it in the other)
    ax_m.legend(fontsize=8, loc='upper left', frameon=False)

    fig.tight_layout()
    keepLegendsOffData(fig)
    fig.savefig(file_path, dpi=200)
    plt.close(fig)


def plotBeginEndVsLimit(results_earth, results_planet, mag_beg, mag_end, obs_heights, planet_name, file_path):
    """ Begin and end heights as a function of the absolute limiting magnitude, for Earth and the planet
    (obs_heights: the observed begin and end heights in m). """

    import matplotlib.pyplot as plt

    mag_lims = limitingMagnitudes(mag_beg, mag_end)

    fig, ax = plt.subplots(figsize=(7, 6))

    for results, color, name in ((results_earth, COLOR_EARTH, 'Earth'),
        (results_planet, COLOR_PLANET, planet_name)):

        segments = [luminousSegment(results, m, m) for m in mag_lims]
        beg = np.array([np.nan if s['begin_ht'] is None else s['begin_ht']/1000 for s in segments])
        end = np.array([np.nan if s['end_ht'] is None else s['end_ht']/1000 for s in segments])

        ax.plot(mag_lims, beg, color=color, linewidth=1.8, label='{:s}, begin'.format(name))
        ax.plot(mag_lims, end, color=color, linewidth=1.8, linestyle='--', label='{:s}, end'.format(name))

    ax.scatter([mag_beg, mag_end], [obs_heights[0]/1000, obs_heights[1]/1000], marker='x', s=40,
        color=COLOR_EARTH, zorder=5, label='Earth, observed begin/end')
    ax.axvline(mag_beg, color=COLOR_MUTED, linewidth=0.9, linestyle=':')
    ax.axvline(mag_end, color=COLOR_MUTED, linewidth=0.9, linestyle=':')

    ax.set_xlim(mag_lims[-1], mag_lims[0])
    ax.set_ylim(*coverLimits((min(0, results_planet.const.h_kill/1000 - 0.5), 110),
        [max(np.max(visibleHeights(res, faint=mag_beg), initial=0) for res in (results_earth,
        results_planet))], margin=3))
    ax.set_xlabel('Absolute limiting magnitude')
    ax.set_ylabel('Height (km)')
    _styleAxes(ax)
    ax.legend(fontsize=8, loc='center left', frameon=False)

    fig.tight_layout()
    keepLegendsOffData(fig)
    fig.savefig(file_path, dpi=200)
    plt.close(fig)

### ###



# Help of the --ht-beg option of the study modules
HT_BEG_HELP = ("Observed begin height (km) on which the begin magnitude threshold is calibrated, when it is not the "
    "begin of the trajectory: e.g. the meteor entered the field of view of the camera there and a light curve "
    "starts higher. The begin of the trajectory by default.")


def setupStudy(json_path, pickle_path, lc_path=None, planet_name='Mars', atm_csv=None, atm_to_areoid=0.0,
    ht_beg=None):
    """ Load the Earth fit and the event data, run and validate the Earth reference, and set up the planet:
    atmosphere, start height, encounter speeds and zenith angle.

    Arguments:
        json_path: [str] MetSim fit (sim_fit JSON).
        pickle_path: [str] Trajectory pickle (orbit, observed begin/end, dynamics).

    Keyword arguments:
        lc_path: [str] Light curve CSV used for the fit (optional, for validation and plots).
        planet_name: [str] Key in PLANETS.
        atm_csv: [str] Atmosphere profile, overrides the planet default.
        atm_to_areoid: [float] Added to the heights of the atmosphere table to get heights above the areoid (m),
            e.g. the ground elevation for a table of heights above the local surface.
        ht_beg: [float] Observed begin height (m) on which the begin magnitude threshold is calibrated, when it is
            not the begin of the trajectory (e.g. the meteor entered the field of view of the camera there, and a
            light curve starts higher). The begin of the trajectory by default.

    Return:
        study: [SimpleNamespace] Everything the planet runs and the outputs need (see the end of the function).

    """

    planet = dict(PLANETS[planet_name])
    planet['name'] = planet_name
    if atm_csv is not None:
        planet['atm_csv'] = atm_csv

    base_name = os.path.basename(json_path).replace('.json', '')
    for suffix in ('_sim_fit_latest', '_sim_fit'):
        if base_name.endswith(suffix):
            base_name = base_name[:-len(suffix)]
            break

    traj = loadPickle(*os.path.split(os.path.abspath(pickle_path)))
    lc_data = LightCurveContainer(*os.path.split(os.path.abspath(lc_path))) if lc_path else None


    ### Earth ###

    const_earth = loadFitConstants(json_path)

    # Record the fragments which stop ablating, for the fate of the mass and the energy on Earth (the record does
    #   not change the run)
    const_earth.record_terminated = True
    results_earth = runSim(const_earth)

    # The dynamic pressures stored in the fit must be reproduced by the run (loadConstants drops the output
    #   fields of the entries, so read them from the JSON file)
    with open(json_path) as f:
        fit_json = json.load(f)
    dyn_json = [entry.get('dyn_pressure') for entry in fit_json.get('fragmentation_entries', [])]
    dyn_run = [entry.dyn_pressure for entry in results_earth.const.fragmentation_entries]
    dyn_check = [abs(a/b - 1) for a, b in zip(dyn_json, dyn_run) if (a is not None) and (b is not None)]

    # Absolute magnitude thresholds calibrated on the observed begin and end heights
    ht_beg = traj.rbeg_ele if ht_beg is None else float(ht_beg)
    ht_end = traj.rend_ele
    mag_beg = magnitudeAtHeight(results_earth, ht_beg)
    mag_end = magnitudeAtHeight(results_earth, ht_end)

    validation = {
        'dyn_pressure_json_vs_run_max_rel_diff': max(dyn_check) if dyn_check else None,
        'entries_after_dyn_pressure_peak': entriesAfterDynPressurePeak(results_earth),
        'dynamics_along_track_residuals': dynamicsResiduals(results_earth, traj),
        'light_curve_residuals': lightCurveResiduals(results_earth, lc_data) if lc_data else None,
        }

    ### ###


    ### Planet setup ###

    terrain = None
    if planet.get('atm_reference', 'surface') == 'areoid':

        # Heights from the mean surface
        datum = planet['datum_elevation']
        band = (planet['terrain_band'][0] - datum, planet['terrain_band'][1] - datum)

        profile = loadAtmosphereTable(planet['atm_csv'], return_all=True)
        profile['ht'] = profile['ht'] + atm_to_areoid - datum

        # Hydrostatic extension below the table, to 500 m under the lowest ground elevation of the band
        ht_tab, rho_tab, atm_extension = extendAtmosphereDown(profile, band[0] - 500.0, planet['g0'],
            free_above=planet['atm_free_above'])

        # Ground elevations at which the arrival state is recorded: every 500 m, the band edges and the mean surface
        levels = np.unique(np.r_[np.arange(math.ceil(band[0]/500.0)*500.0, band[1], 500.0), band[0], 0.0,
            band[1]])

        terrain = {
            'datum_elevation_m': datum,
            'band_m': band,
            'modes_m': tuple(m - datum for m in planet['terrain_modes']),
            'levels_m': [float(level) for level in levels[::-1]],
            'hypsometry': loadHypsometry(planet['hypsometry_csv'], datum),
            'atm_extension': atm_extension,
            }

    else:
        raise NotImplementedError("Only planets with a terrain model are supported (an atmosphere referenced to the "
            "areoid and the hypsometry of the surface): the runs record the arrival at every ground elevation")

    # Start height with the density of the Earth start height, in the atmosphere of the Earth run (the density
    #   table of the fit if it has one, otherwise its polynomial)
    rho_start = MetSimErosion.atmDensity(const_earth.h_init, const_earth)
    h_init = heightForDensity(ht_tab, rho_tab, rho_start)

    dens_co, atm_fit = fitDensityPoly(ht_tab, rho_tab, h_init)

    # Encounter speed
    orbit = traj.orbit
    v_inf_out, v_inf_in = encounterSpeedCircular(orbit.a, orbit.e, orbit.i, orbit.peri, orbit.node, planet['a'])
    v_inf_nominal = 0.5*(v_inf_out + v_inf_in)
    env = encounterSpeedEnvelope(orbit.a, orbit.e, orbit.i, planet['a'], planet['e'])

    def _vEntry(v_inf):
        return entrySpeed(v_inf, planet['gm'], planet['radius'], h_init)

    zenith_angle = float(MetSimErosion.zenithAngleAtSimulationBegin(h_init, traj.rbeg_ele, orbit.zc,
        planet['radius']))

    kinematics = {
        'earth_check_v_inf_method_kms': earthEncounterCheck(orbit)/1000,
        'earth_observed_v_g_kms': orbit.v_g/1000,
        'v_inf_outbound_kms': v_inf_out/1000,
        'v_inf_inbound_kms': v_inf_in/1000,
        'v_inf_opik_kms': encounterSpeedOpik(orbit.a, orbit.e, orbit.i, planet['a'])/1000,
        'v_entry_nominal_kms': _vEntry(v_inf_nominal)/1000,
        'v_inf_envelope_kms': [env['v_inf_min']/1000, env['v_inf_max']/1000],
        'envelope_r_au': [env['r_min_au'], env['r_max_au']],
        'v_entry_envelope_kms': [_vEntry(env['v_inf_min'])/1000, _vEntry(env['v_inf_max'])/1000],
        'zenith_angle_deg': math.degrees(zenith_angle),
        'h_init_km': h_init/1000,
        'nominal_inside_envelope': bool(env['v_inf_min'] <= v_inf_nominal <= env['v_inf_max']),
        }

    if not kinematics['nominal_inside_envelope']:
        print("WARNING: the nominal encounter speed ({:.2f} km/s, at the crossing of the semi-major axis of the planet)"
            " is outside the envelope of the encounters at a node ({:.2f}-{:.2f} km/s): the orbit is inclined".format(
            v_inf_nominal/1000, env['v_inf_min']/1000, env['v_inf_max']/1000))

    ### ###

    return SimpleNamespace(json_path=json_path, pickle_path=pickle_path, lc_path=lc_path, base_name=base_name,
        planet=planet, traj=traj, lc_data=lc_data, const_earth=const_earth, results_earth=results_earth,
        mag_beg=mag_beg, mag_end=mag_end, ht_beg=ht_beg, ht_end=ht_end, validation=validation, ht_tab=ht_tab,
        rho_tab=rho_tab, h_init=h_init,
        dens_co=dens_co, atm_fit=atm_fit, v_inf_nominal=v_inf_nominal, env=env, zenith_angle=zenith_angle,
        kinematics=kinematics, terrain=terrain)


def planetConstants(study, v_inf=None, zenith_angle=None, atm_table=True, trigger='dyn_pressure'):
    """ Constants of a planet run of the study.

    Arguments:
        study: [SimpleNamespace] From setupStudy.

    Keyword arguments:
        v_inf: [float] Encounter speed (m/s), the nominal one by default.
        zenith_angle: [float] Zenith angle at the start height (rad), the one from the Earth observation by default.
        atm_table: [bool] Use the tabulated atmosphere (True) or the density polynomial (False).
        trigger: [str] Trigger quantity of the fragmentation entries (see TRIGGERS).

    Return:
        const: [MetSimErosion.Constants]

    """

    if v_inf is None:
        v_inf = study.v_inf_nominal

    if zenith_angle is None:
        zenith_angle = study.zenith_angle

    v_init = entrySpeed(v_inf, study.planet['gm'], study.planet['radius'], study.h_init)

    if study.terrain is not None:
        h_kill = study.terrain['levels_m'][-1]
        record_heights = study.terrain['levels_m']
    else:
        h_kill = 0.0
        record_heights = None

    return buildPlanetConstants(study.const_earth, study.results_earth, study.planet, study.dens_co,
        study.h_init, v_init, zenith_angle, atm_table=(study.ht_tab, study.rho_tab) if atm_table else None,
        h_kill=h_kill, record_heights=record_heights, trigger=trigger)


def htBeg(ht_beg_km):
    """ The --ht-beg option of the study modules in m (None if not given). """

    return None if ht_beg_km is None else 1000*ht_beg_km



def runPlanetEntry(json_path, pickle_path, lc_path=None, planet_name='Mars', atm_csv=None, output_dir=None,
    envelope=True, atm_to_areoid=0.0, ht_beg=None):
    """ Earth run and validation, planet runs (nominal and speed envelope), outputs.

    Arguments:
        json_path: [str] MetSim fit (sim_fit JSON).
        pickle_path: [str] Trajectory pickle (orbit, observed begin/end, dynamics).

    Keyword arguments:
        lc_path: [str] Light curve CSV used for the fit (optional, for validation and plots).
        planet_name: [str] Key in PLANETS.
        atm_csv: [str] Atmosphere profile, overrides the planet default.
        output_dir: [str] Output directory, <json dir>/<planet>_entry by default.
        envelope: [bool] Also simulate the slowest and fastest encounter speeds.
        atm_to_areoid: [float] Added to the heights of the atmosphere profile to get heights above the areoid (m),
            e.g. the ground elevation of its location for a profile of heights above the local surface.
        ht_beg: [float] Observed begin height (m) of the begin magnitude threshold, see setupStudy.

    Return:
        summary: [dict]

    """

    import matplotlib
    matplotlib.use('Agg')

    study = setupStudy(json_path, pickle_path, lc_path=lc_path, planet_name=planet_name, atm_csv=atm_csv,
        atm_to_areoid=atm_to_areoid, ht_beg=ht_beg)

    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.abspath(json_path)), planet_name.lower() + '_entry')
    os.makedirs(output_dir, exist_ok=True)

    # Unpack what the outputs below use
    planet, traj, lc_data = study.planet, study.traj, study.lc_data
    const_earth, results_earth = study.const_earth, study.results_earth
    mag_beg, mag_end, validation = study.mag_beg, study.mag_end, study.validation
    atm_fit, env, kinematics, base_name = study.atm_fit, study.env, study.kinematics, study.base_name

    def _vEntry(v_inf):
        return entrySpeed(v_inf, planet['gm'], planet['radius'], study.h_init)


    ### Planet runs ###

    const_planet = planetConstants(study)
    results_planet = runSim(const_planet)

    # Same run with the density polynomial instead of the table, to quantify the polynomial error
    const_poly = copy.deepcopy(const_planet)
    const_poly.atm_density_model = 'polynomial'
    const_poly.atm_table_ht = None
    const_poly.atm_table_log10_rho = None
    results_poly = runSim(const_poly)

    envelope_runs = []
    if envelope:
        for label, v_inf in (('slowest', env['v_inf_min']), ('fastest', env['v_inf_max'])):
            const_env = copy.deepcopy(const_planet)
            const_env.v_init = _vEntry(v_inf)
            envelope_runs.append(('{:s} ({:.1f} km/s)'.format(label, const_env.v_init/1000), runSim(const_env)))

    # The constants of the run, saved to JSON and loaded back with GUI.loadConstants, must reproduce it exactly,
    #   and so must the height-equivalent constants (every entry at the height at which it was performed), which
    #   versions of MetSim without the triggers can run. NOTE: the MetSim GUI itself, when it opens constants with
    #   a trajectory, refits the atmosphere from MSIS and converts them to the ground of the Earth trajectory
    reload_identical = sameRun(runSim(reloadedConstants(const_planet)), results_planet)
    const_equiv = heightEquivalentConstants(results_planet)
    equiv_identical = sameRun(runSim(const_equiv), results_planet)

    ### ###


    ### Outputs ###

    summary = {
        'input': {'json': os.path.abspath(json_path), 'pickle': os.path.abspath(pickle_path),
            'light_curve': os.path.abspath(lc_path) if lc_path else None, 'planet': planet_name,
            'atmosphere_csv': os.path.abspath(planet['atm_csv'])},
        'rules': {
            'fragmentation': 'entries fire when the fragment they apply to (the main fragment, or the fragments '
                'made by their parent entry) reaches their Earth dynamic pressure; entries never reached are not '
                'performed',
            'begin_end': 'absolute magnitude thresholds calibrated on the observed Earth begin/end heights',
            'mag_threshold_begin': mag_beg,
            'mag_threshold_end': mag_end,
            'observed_begin_end_ht_km': [study.ht_beg/1000, study.ht_end/1000],
            'kept_from_earth_fit': {'dt': const_earth.dt, 'P_0m': const_earth.P_0m, 'v_kill': const_earth.v_kill,
                'm_kill': const_earth.m_kill, 'lum_eff_type': const_earth.lum_eff_type},
            },
        'earth_validation': validation,
        'atmosphere': {
            'engine': 'tabulated profile, log-linear interpolation',
            'polynomial_fit': atm_fit,
            'polynomial_run': runSummary(results_poly, mag_beg, mag_end),
            'polynomial_run_fragmentation_performed': [bool(entry.done)
                for entry in results_poly.const.fragmentation_entries],
            },
        'kinematics': kinematics,
        'saved_constants_reproduce_run': reload_identical,
        'height_equivalent_constants_reproduce_run': equiv_identical,
        'earth': runSummary(results_earth, mag_beg, mag_end),
        'planet_nominal': runSummary(results_planet, mag_beg, mag_end),
        'planet_envelope': {label: runSummary(res, mag_beg, mag_end) for label, res in envelope_runs},
        'fragmentation': fragmentationTable(results_earth, results_planet),
        'fragmentation_envelope': {label: [bool(entry.done) for entry in res.const.fragmentation_entries]
            for label, res in envelope_runs},
        'terminal_earth': terminalSummary(results_earth),
        'terminal_planet_nominal': terminalSummary(results_planet),
        'terminal_planet_envelope': {label: terminalSummary(res) for label, res in envelope_runs},
        }

    prefix = os.path.join(output_dir, '{:s}_{:s}'.format(base_name, planet_name.lower()))

    with open(prefix + '_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=float)

    with np.errstate(divide='ignore'):
        results_earth.writeCSV(output_dir, '{:s}_earth_metsim_results.csv'.format(base_name))
        results_planet.writeCSV(output_dir, '{:s}_{:s}_metsim_results.csv'.format(base_name,
            planet_name.lower()))

    # Planet constants: with the triggers (loadable in the MetSim GUI), and the height-equivalent version
    for const_save, suffix in ((const_planet, 'dyn_pressure'), (const_equiv, 'height_equivalent')):
        saveRunConstants(const_save, output_dir, '{:s}_{:s}_sim_fit_{:s}.json'.format(base_name,
            planet_name.lower(), suffix))

    plotLightCurve(results_earth, results_planet, envelope_runs, lc_data, mag_beg, mag_end,
        (study.ht_beg, study.ht_end), planet_name, prefix + '_lightcurve.png')
    plotDynamicPressure(results_earth, results_planet, envelope_runs, planet_name,
        prefix + '_dyn_pressure.png')
    plotSpeedMass(results_earth, results_planet, envelope_runs, planet_name, prefix + '_speed_mass.png')
    plotBeginEndVsLimit(results_earth, results_planet, mag_beg, mag_end, (study.ht_beg, study.ht_end),
        planet_name, prefix + '_begin_end_vs_limit.png')

    summary['output_prefix'] = prefix

    return summary


def _formatKm(value):
    """ A height in km for the printout, '-' if there is none. """

    return '-' if value is None else '{:.2f}'.format(value)


def printSummary(summary):
    """ Console report. """

    planet = summary['input']['planet']
    rules = summary['rules']
    kin = summary['kinematics']
    val = summary['earth_validation']

    print()
    print("EARTH VALIDATION")
    print("  Stored vs recomputed fragmentation dynamic pressures: max rel. diff = {:s}".format(
        '-' if val['dyn_pressure_json_vs_run_max_rel_diff'] is None
        else '{:.2e}'.format(val['dyn_pressure_json_vs_run_max_rel_diff'])))
    if val['entries_after_dyn_pressure_peak']:
        late = val['entries_after_dyn_pressure_peak']
        reached = [i for i in late if summary['fragmentation'][i]['planet_performed']]
        print("  WARNING: entries {:s} were performed after the dynamic pressure peak on Earth: triggered by the "
            "dynamic pressure, they would fire on its rising branch on the planet, if that pressure is reached "
            "(in the nominal run: {:s})".format(', '.join(str(i) for i in late),
            'entries {:s} reached'.format(', '.join(str(i) for i in reached)) if reached else 'not reached'))
    print("  Dynamics, along-track RMS: {:.0f} m ({:d} points)".format(
        val['dynamics_along_track_residuals']['all']['rms_m'], val['dynamics_along_track_residuals']['all']['n']))
    if val['light_curve_residuals']:
        for site, res in val['light_curve_residuals'].items():
            print("  Light curve {:12s}: mean O-C = {:+.2f} mag, RMS = {:.2f} mag ({:d} points)".format(site,
                res['mean'], res['rms'], res['n']))
    print("  Begin/end thresholds (Earth sim at observed begin/end): M = {:+.2f} / {:+.2f}".format(
        rules['mag_threshold_begin'], rules['mag_threshold_end']))

    print()
    print("{:s} SETUP".format(planet.upper()))
    atm = summary['atmosphere']
    print("  Atmosphere: {:s}. Polynomial alternative ({:.0f}-{:.0f} km): max density error {:.1f}%".format(
        atm['engine'], atm['polynomial_fit']['ht_min_km'], atm['polynomial_fit']['ht_max_km'],
        atm['polynomial_fit']['max_density_error_percent']))
    print("    polynomial run: peak {:+.2f} at {:.2f} km, {:d}/{:d} entries performed".format(
        atm['polynomial_run']['peak_abs_mag'], atm['polynomial_run']['peak_ht_km'],
        sum(atm['polynomial_run_fragmentation_performed']), len(atm['polynomial_run_fragmentation_performed'])))
    print("  Method check on Earth: v_inf = {:.3f} km/s vs observed v_g = {:.3f} km/s".format(
        kin['earth_check_v_inf_method_kms'], kin['earth_observed_v_g_kms']))
    print("  v_inf out/in = {:.3f}/{:.3f} km/s (Opik {:.3f}); envelope {:.2f}-{:.2f} km/s at r = {:.3f}/{:.3f} AU"
        .format(kin['v_inf_outbound_kms'], kin['v_inf_inbound_kms'], kin['v_inf_opik_kms'],
            *kin['v_inf_envelope_kms'], *kin['envelope_r_au']))
    print("  Start {:.2f} km, v_entry nominal {:.3f} km/s (envelope {:.2f}-{:.2f}), zenith {:.2f} deg".format(
        kin['h_init_km'], kin['v_entry_nominal_kms'], *kin['v_entry_envelope_kms'], kin['zenith_angle_deg']))
    print("  The saved constants, loaded back with GUI.loadConstants, reproduce the run exactly: {}; the "
        "height-equivalent constants too: {}".format(summary['saved_constants_reproduce_run'],
        summary['height_equivalent_constants_reproduce_run']))

    print()
    print("FRAGMENTATION (Earth -> {:s} nominal)".format(planet))
    for row in summary['fragmentation']:
        if row['earth_dyn_pressure_kPa'] is None:
            earth = "{:6.2f} km (not performed on Earth)".format(row['earth_entry_ht_km'])
        else:
            earth = "{:6.2f} km {:7.1f} kPa".format(row['earth_ht_km'], row['earth_dyn_pressure_kPa'])
        if row['planet_performed']:
            plan = "{:6.2f} km {:7.1f} kPa  v {:5.2f} km/s  parent {:.3g} kg".format(row['planet_ht_km'],
                row['planet_dyn_pressure_kPa'], row['planet_velocity_kms'], row['planet_parent_mass_kg'])
        else:
            plan = "NOT REACHED"
        print("  {:2s} {:>5s}%  {:s}  ->  {:s}".format(row['type'],
            '' if row['mass_percent'] is None else '{:.1f}'.format(row['mass_percent']), earth, plan))
    for label, done in summary['fragmentation_envelope'].items():
        print("  {:s}: {:d}/{:d} entries performed".format(label, sum(done), len(done)))

    print()
    print("RUNS            v_init  peak M   h_peak  begin    end   (dM=2.5: begin  end)  max p_dyn        last step")
    runs = [('Earth', summary['earth']), (planet + ' nominal', summary['planet_nominal'])]
    runs += [(planet + ' ' + label.split(' ')[0], res) for label, res in summary['planet_envelope'].items()]
    for name, res in runs:
        print("  {:14s} {:5.2f}  {:6.2f}  {:6.2f}  {:>6s}  {:>6s}   ({:>6s} {:>6s})  {:6.1f} kPa@{:5.2f}  "
            "{:5.2f} km {:4.2f} km/s M={:+.2f}{:s}".format(
            name, res['v_init_kms'], res['peak_abs_mag'], res['peak_ht_km'], _formatKm(res['begin_ht_km']),
            _formatKm(res['end_ht_km']), _formatKm(res['begin_ht_km_dM2.5']), _formatKm(res['end_ht_km_dM2.5']),
            res['max_main_dyn_pressure_kPa'],
            res['max_main_dyn_pressure_ht_km'], res['last_step_ht_km'], res['last_step_velocity_kms'],
            res['last_step_abs_mag'], '  (luminous down to the lowest ground)' if res['luminous_at_bottom'] else ''))

    print()
    for name, key in (('Earth', 'terminal_earth'), (planet + ' nominal', 'terminal_planet_nominal')):
        term = summary[key]
        print("TERMINAL {:s}: main {:.3f} kg at {:.2f} km, {:.2f} km/s".format(name, term['main']['mass_kg'],
            term['main']['height_km'], term['main']['velocity_kms']))
        for reason, label in (('h_kill', 'reached h_kill'), ('v_kill', 'ablation ended (v_kill)')):
            grp = term[reason]
            print("  {:24s}: {:d} objects, {:.3f} kg total; pieces >= 1 g:".format(label, grp['n_objects'],
                grp['total_mass_kg']))
            for piece in grp['pieces_above_min_mass']:
                print("      {:3d} x {:8.4f} kg  {:5.2f} km/s  at {:6.2f} km  z = {:5.2f} deg  E = {:7.3f} MJ each  "
                    "({:s})".format(piece['number'], piece['mass_kg'], piece['velocity_kms'], piece['height_km'],
                    piece['zenith_angle_deg'], piece['kinetic_energy_MJ'], piece['origin']))

    print()
    print("Outputs: {:s}_*".format(summary['output_prefix']))



if __name__ == "__main__":

    arg_parser = argparse.ArgumentParser(description="Re-simulate a MetSim fit on another planet with the "
        "fragmentation history pinned to the dynamic pressure.")

    arg_parser.add_argument('json', metavar='SIM_FIT_JSON', help="MetSim fit (sim_fit JSON).")
    arg_parser.add_argument('--pickle', required=True, help="Trajectory pickle of the event.")
    arg_parser.add_argument('--lc', default=None, help="Light curve CSV used for the fit (optional).")
    arg_parser.add_argument('--planet', default='Mars', choices=sorted(PLANETS.keys()))
    arg_parser.add_argument('--atm', default=None, help="Atmosphere profile CSV (height, density), overrides the "
        "planet default. Its heights are taken as heights above the areoid, see --atm-to-areoid.")
    arg_parser.add_argument('--atm-to-areoid', type=float, default=0.0, help="Added to the heights of the --atm "
        "profile to get heights above the areoid (m), e.g. the ground elevation of its location for heights above "
        "the local surface. 0 by default.")
    arg_parser.add_argument('--out', default=None, help="Output directory.")
    arg_parser.add_argument('--no-envelope', action='store_true', help="Skip the speed envelope runs.")
    arg_parser.add_argument('--ht-beg', type=float, default=None, help=HT_BEG_HELP)

    cml_args = arg_parser.parse_args()

    summary = runPlanetEntry(cml_args.json, cml_args.pickle, lc_path=cml_args.lc, planet_name=cml_args.planet,
        atm_csv=cml_args.atm, output_dir=cml_args.out, envelope=not cml_args.no_envelope,
        atm_to_areoid=cml_args.atm_to_areoid, ht_beg=htBeg(cml_args.ht_beg))

    printSummary(summary)
