""" Monte Carlo of the entry of a fitted fireball into Mars. The encounter geometry, entry angle, season, local time
and ground elevation are sampled together; every run keeps the fragmentation history pinned to the Earth dynamic
pressures (see PlanetEntry), or to the Earth values of another trigger quantity (--trigger, e.g. the aerodynamic
energy received per unit mass), and the outcomes are given as probabilities.

Sampled quantities:
    - Encounter: Mars's mean anomaly uniform in time (heliocentric distance and season Ls of the encounter), the
      meteoroid inbound or outbound and at either node, with equal odds. Each state is weighted by the encounter
      rate: the meteoroid's spatial density for a random argument of perihelion and node, proportional to
      1/(r^2 |v_r|) (Kessler 1981), times the relative speed and the gravitational focusing factor. The encounters
      are drawn in proportion to that weight. The meteoroid's inclination is taken relative to Mars's orbital
      plane (Mars's 1.85 deg inclination to the ecliptic is neglected).
    - Entry angle: for a parallel stream the impact parameters are uniform over the capture disk, so sin^2 z is
      uniform at the start height (with gravitational focusing too, by the conservation of angular momentum).
      Grazing paths that leave the atmosphere again are kept, as their own outcome.
    - Local time: the impact point is at the angular distance z (the zenith angle at the surface) from the
      sub-radiant point, at a uniformly random azimuth. Its local solar time follows from the radiant direction,
      the Sun and Mars's rotation axis, and so does the azimuth of the radiant seen from the impact point
      (radiant_azimuth_deg, used by the crater clusters of PlanetEntryClusters to put the wind of their dark
      flights in the frame of the trajectory; the dark flight of PlanetEntryDarkFlight has no wind).
    - Atmosphere: MCD profiles at 0 N 0 E, climatology. The seasons (Ls) are interpolated in log density, and the
      diurnal variation at Ls 160 is applied on top: the ratio of the profile at the local time to the profile at
      the local time of the season profiles. The point values of the MCD web interface labelled "diurnal mean"
      are the values at the requested local time (0 h by default; the diurnal averaging only applies to its 2D
      maps), so the season profiles are local time 0 profiles. The profile is the equatorial one unless profiles
      at other latitudes are given (--latitude-season, --latitude-storm): the log density is then interpolated
      linearly in the latitude of the impact point, held beyond the last latitude given, with the equatorial
      diurnal variation at every latitude.
      Optionally, the global dust storm scenario (the ratio of the dust storm to the climatology profile at the
      same season) is applied to every run, with the encounters restricted to the dust storm season, Ls 180-360.
    - Ground elevation: every run records the arrival state at ground elevations every 250 m over the whole range
      of the surface (MOLA). The outcomes are then averaged over the surface area (hypsometry) run by run, instead
      of sampling one elevation per run. The elevation is taken as independent of the other quantities.

Outcomes of the main fragment at each ground elevation:
    - 'arrives': it reaches the ground still ablating (above v_kill);
    - 'dark': its ablation ends above the ground (dark flight follows, a possible meteorite);
    - 'escaped': a grazing path takes it out of the atmosphere again;
    - 'ablated': it is fully ablated in the air.
Pieces of at least 1 g that reach the ground still ablating, or end their ablation above it, are counted too.

References:
    Kessler, D. J. (1981). Derivation of the collision probability between orbiting objects: the lifetimes of
    Jupiter's outer moons. Icarus, 48(1), 39-48.

Usage example (see winchcombe/mars_entry/make_monte_carlo.sh):

    python -m wmpl.MetSim.PlanetEntryMonteCarlo winchcombe/20210228_215416_sim_fit_latest.json \\
        --pickle winchcombe/20210228_215416_trajectory.pickle \\
        --season "0|atm_Ls0.csv|0" --season "90|atm_Ls90.csv|0" ... \\
        --local-time "0|atm_Ls160_LT00.csv|0" --local-time "3|atm_Ls160_LT03.csv|0" ... \\
        --dust-storm "atm_Ls270_clim.csv|atm_Ls270_storm.csv|0" \\
        --n 4000 --n-storm 1500 --out winchcombe/mars_entry/monte_carlo --figures winchcombe/mars_entry/figures

    The same runs with the events triggered by the received energy (same seed, so the same sampled conditions):
    add --trigger energy_per_mass, with other --out and --figures directories.

"""

from __future__ import print_function, division, absolute_import

import argparse
import copy
import csv
import json
import math
import multiprocessing
import os
import time
import warnings

import numpy as np

from wmpl.MetSim.PlanetEntry import PLANETS, MU_SUN, AU, setupStudy, planetConstants, buildPlanetConstants, runSim, \
    runSummary, entrySpeed, loadAtmosphereTable, extendAtmosphereDown, heightForDensity, TRIGGERS
from wmpl.MetSim.PlanetEntry import coverLimits
from wmpl.MetSim.PlanetEntry import HT_BEG_HELP, htBeg
import wmpl.MetSim.MetSimErosion as MetSimErosion
from wmpl.Utils.Plotting import histogramEdges


# Outcomes of the main fragment at a ground elevation
OUTCOMES = ('arrives', 'dark', 'escaped', 'ablated')

# Pieces at least this massive (kg) are counted
MIN_PIECE_MASS = 1e-3

# Height bin of the mass and energy deposition (m), aligned with the ground elevation levels
DEPOSITION_BIN = 250.0

# Fates of the mass and kinetic energy at a ground elevation (see fateBudget)
FATES = ('air', 'impact', 'dark', 'escaped', 'untracked')

# TNT equivalent (J/kg)
TNT_J_KG = 4.184e6

# Season of the global dust storms (Ls range, deg): the encounters of the dust storm runs are restricted to it
DUST_STORM_LS = (180.0, 360.0)



### ENCOUNTER GEOMETRY ###

def solveKepler(mean_anomaly, e, n_iter=12):
    """ Eccentric anomaly (rad) for the given mean anomaly (rad, array) and eccentricity (e < 1). """

    ecc_anomaly = mean_anomaly + e*np.sin(mean_anomaly)
    for _ in range(n_iter):
        ecc_anomaly = ecc_anomaly - (ecc_anomaly - e*np.sin(ecc_anomaly) - mean_anomaly)/(1 - e*np.cos(ecc_anomaly))

    return ecc_anomaly


def encounterStates(a_au, e, incl, planet, mean_anomaly, s_m, s_n):
    """ Encounter velocity with the planet at the given mean anomalies of the planet.

    The meteoroid is at the planet's heliocentric distance, on its inbound (s_m = -1) or outbound (s_m = +1) leg,
    at the ascending (s_n = +1) or descending (s_n = -1) node relative to the planet's orbital plane.

    Arguments:
        a_au, e, incl: [float] Semi-major axis (AU), eccentricity and inclination (rad) of the meteoroid.
        planet: [dict] Planet definition (see PlanetEntry.PLANETS).
        mean_anomaly: [ndarray] Mean anomalies of the planet (rad).
        s_m, s_n: [ndarray] Signs (+1/-1) of the meteoroid's radial and normal velocity.

    Return:
        [dict] Arrays: 'ls' (season, deg), 'r_au', 'vr' (meteoroid radial speed, m/s), 'reach' (the meteoroid
            reaches the distance), 'u_rtn' (encounter velocity in the planet's radial, transverse and normal
            directions, m/s, shape (n, 3)) and 'v_inf' (m/s).

    """

    a_p, e_p = planet['a'], planet['e']

    ecc_anomaly = solveKepler(mean_anomaly, e_p)
    nu = 2*np.arctan2(np.sqrt(1 + e_p)*np.sin(ecc_anomaly/2), np.sqrt(1 - e_p)*np.cos(ecc_anomaly/2))
    r_au = a_p*(1 - e_p*np.cos(ecc_anomaly))
    r = r_au*AU

    ls = np.degrees(nu + math.radians(planet['ls_perihelion_deg']))%360

    # Meteoroid radial and transverse speed at r
    vt = math.sqrt(MU_SUN*a_au*AU*(1 - e**2))/r
    vr2 = MU_SUN*(2/r - 1/(a_au*AU)) - vt**2
    vr = np.sqrt(np.maximum(vr2, 0))

    # Planet transverse and (signed) radial velocity
    vt_p = math.sqrt(MU_SUN*a_p*AU*(1 - e_p**2))/r
    vr_p = math.sqrt(MU_SUN/(a_p*AU*(1 - e_p**2)))*e_p*np.sin(nu)

    u_rtn = np.c_[s_m*vr - vr_p, vt*math.cos(incl) - vt_p, s_n*vt*math.sin(incl)]

    return {
        'ls': ls,
        'r_au': r_au,
        'vr': vr,
        'reach': vr2 > 0,
        'u_rtn': u_rtn,
        'v_inf': np.linalg.norm(u_rtn, axis=1),
        }


def sampleEncounters(a_au, e, incl, planet, n, rng, n_pool=400000, ls_range=None, h_ref=140e3):
    """ Draw encounters in proportion to their rate (see the module description).

    Arguments:
        a_au, e, incl: [float] Meteoroid orbit (AU, -, rad).
        planet: [dict] Planet definition.
        n: [int] Number of encounters.
        rng: [np.random.Generator]

    Keyword arguments:
        n_pool: [int] Number of candidate states drawn uniformly before the weighting.
        ls_range: [tuple] Only keep encounters with Ls in [ls_min, ls_max) (deg), e.g. a dust storm season.
        h_ref: [float] Height of the capture sphere for the gravitational focusing (m).

    Return:
        [dict] The encounterStates arrays for the n encounters, and 'pool' with the unweighted and weighted mean
            encounter speeds of the candidates.

    """

    mean_anomaly = rng.uniform(0, 2*np.pi, n_pool)
    s_m = rng.choice([-1.0, 1.0], n_pool)
    s_n = rng.choice([-1.0, 1.0], n_pool)

    states = encounterStates(a_au, e, incl, planet, mean_anomaly, s_m, s_n)

    v_esc2 = 2*planet['gm']/(planet['radius'] + h_ref)
    v_inf = states['v_inf']

    weight = np.zeros(n_pool)
    ok = states['reach'] & (states['vr'] > 0)
    weight[ok] = v_inf[ok]*(1 + v_esc2/v_inf[ok]**2)/(states['r_au'][ok]**2*states['vr'][ok])

    if ls_range is not None:
        weight[(states['ls'] < ls_range[0]) | (states['ls'] >= ls_range[1])] = 0

    if not np.any(weight > 0):
        raise ValueError("The meteoroid orbit never reaches the planet's heliocentric distances")

    idx = rng.choice(n_pool, size=n, replace=True, p=weight/np.sum(weight))

    out = {key: val[idx] for key, val in states.items()}
    out['pool'] = {
        'v_inf_mean_unweighted_kms': float(np.mean(v_inf[ok])/1000),
        'v_inf_mean_weighted_kms': float(np.sum(weight*v_inf)/np.sum(weight)/1000),
        'v_inf_min_kms': float(np.min(v_inf[ok])/1000),
        'v_inf_max_kms': float(np.max(v_inf[ok])/1000),
        }

    return out


def _impactVectors(ls_deg, u_rtn, obliquity_deg, zenith_surface, azimuth):
    """ Unit vectors of the impact geometry (see impactPoint): the Sun, the rotation pole, the planet's equatorial
    x and y axes, the sub-radiant point and the impact point. """

    ls = math.radians(ls_deg)
    eps = math.radians(obliquity_deg)

    sun = np.array([math.cos(ls), math.sin(ls), 0.0])
    r_hat = -sun
    t_hat = np.array([math.sin(ls), -math.cos(ls), 0.0])
    n_hat = np.array([0.0, 0.0, 1.0])

    pole = np.array([0.0, math.sin(eps), math.cos(eps)])
    x_eq = np.array([1.0, 0.0, 0.0])
    y_eq = np.array([0.0, math.cos(eps), -math.sin(eps)])

    # The meteoroid comes from the radiant, opposite to its velocity relative to the planet
    u_vec = u_rtn[0]*r_hat + u_rtn[1]*t_hat + u_rtn[2]*n_hat
    p0 = -u_vec/np.linalg.norm(u_vec)

    ref = pole if abs(np.dot(p0, pole)) < 0.9 else x_eq
    e1 = np.cross(p0, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(p0, e1)

    p = math.cos(zenith_surface)*p0 + math.sin(zenith_surface)*(math.cos(azimuth)*e1 + math.sin(azimuth)*e2)

    return sun, pole, x_eq, y_eq, p0, p


def radiantAzimuth(ls_deg, u_rtn, obliquity_deg, zenith_surface, azimuth):
    """ Azimuth of the radiant at the impact point (deg, east of north): the direction of the great circle from the
    impact point to the sub-radiant point, where the radiant is at the zenith. The meteoroid flies towards the
    opposite azimuth. Arguments as in impactPoint; at the sub-radiant point itself (a vertical entry) it is 0. """

    _, pole, _, _, p0, p = _impactVectors(ls_deg, u_rtn, obliquity_deg, zenith_surface, azimuth)

    towards = p0 - np.dot(p0, p)*p
    if np.linalg.norm(towards) < 1e-12:
        return 0.0

    north = pole - np.dot(pole, p)*p
    north /= np.linalg.norm(north)
    east = np.cross(pole, p)
    east /= np.linalg.norm(east)

    return math.degrees(math.atan2(np.dot(towards, east), np.dot(towards, north)))%360.0


def impactPoint(ls_deg, u_rtn, obliquity_deg, zenith_surface, azimuth):
    """ Local solar time and latitude of an impact point, and of the sub-radiant point.

    The frame is the planet's orbital plane with x towards the planet's vernal equinox (the direction of the Sun at
    Ls = 0) and z along the orbit normal; the rotation axis is tilted by the obliquity towards the direction of the
    Sun at Ls = 90 (northern summer solstice).

    Arguments:
        ls_deg: [float] Season (deg).
        u_rtn: [ndarray] Encounter velocity in the planet's radial, transverse and normal directions (m/s).
        obliquity_deg: [float] Obliquity (deg).
        zenith_surface: [float] Zenith angle at the surface (rad), the angular distance from the sub-radiant point.
        azimuth: [float] Direction from the sub-radiant point to the impact point (rad, arbitrary origin).

    Return:
        (local_time_h, latitude_deg, subradiant_local_time_h, subradiant_latitude_deg): [tuple of floats]

    """

    sun, pole, x_eq, y_eq, p0, p = _impactVectors(ls_deg, u_rtn, obliquity_deg, zenith_surface, azimuth)

    alpha_sun = math.atan2(np.dot(sun, y_eq), np.dot(sun, x_eq))

    def _localTime(v):
        return (12 + math.degrees(math.atan2(np.dot(v, y_eq), np.dot(v, x_eq)) - alpha_sun)/15)%24

    def _latitude(v):
        return math.degrees(math.asin(np.clip(np.dot(v, pole), -1, 1)))

    return _localTime(p), _latitude(p), _localTime(p0), _latitude(p0)

### ###



### ATMOSPHERE ###

def periodicInterp(x, nodes, values, period):
    """ Linear interpolation over a periodic coordinate.

    Arguments:
        x: [float] Coordinate.
        nodes: [ndarray] Node coordinates (any order, within one period).
        values: [ndarray] Values at the nodes, shape (n_nodes, ...).
        period: [float]

    """

    nodes = np.asarray(nodes, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(nodes)
    xs = nodes[order]
    vs = values[order]

    xs_ext = np.r_[xs[-1] - period, xs, xs[0] + period]
    vs_ext = np.concatenate([vs[-1:], vs, vs[:1]])

    x = x%period
    if x < xs_ext[0]:
        x += period

    k = int(np.clip(np.searchsorted(xs_ext, x, side='right') - 1, 0, len(xs_ext) - 2))
    f = (x - xs_ext[k])/(xs_ext[k + 1] - xs_ext[k])

    return (1 - f)*vs_ext[k] + f*vs_ext[k + 1]


class MarsAtmosphereModel(object):
    """ Density profiles for any season and local time from a set of MCD profiles at one location (see the module
    description). Heights are from the planet's mean surface, on a common grid, with every profile extended down
    hydrostatically from its free atmosphere as in PlanetEntry.setupStudy.

    Arguments:
        planet: [dict] Planet definition.
        seasons: [list] (Ls in deg, csv path, to_areoid in m) of the season profiles, all at season_local_time.
        local_times: [list] (local time in h, csv path, to_areoid in m) of the profiles at one season.
        ht_bottom: [float] Lowest height of the grid (m from the mean surface).
        season_local_time: [float] Local time of the season profiles (h).

    Keyword arguments:
        dust_storm: [tuple] (climatology csv, dust storm csv, to_areoid) at the same season.
        step: [float] Height step of the grid (m).
        ht_top: [float] Top of the grid (m); profiles are extended exponentially above their top.
        latitude_seasons: [list] (latitude in deg, Ls in deg, csv path, to_areoid in m) of season profiles at other
            latitudes, at season_local_time. The profiles of seasons are those of latitude 0. With them the density
            is interpolated linearly in latitude between the two nearest latitudes, and held at the last latitude
            beyond it. None by default (one location).
        latitude_storms: [list] (latitude in deg, climatology csv, dust storm csv, to_areoid) of dust storm
            profiles at other latitudes, at the season of dust_storm. None by default.

    The diurnal cycle (local_times) is the one of the location of seasons at every latitude.

    """

    def __init__(self, planet, seasons, local_times, ht_bottom, season_local_time, dust_storm=None, step=100.0,
        ht_top=250e3, latitude_seasons=None, latitude_storms=None):

        self.planet = planet
        self.ht_bottom = ht_bottom
        self.ht_top = ht_top

        profiles = {}
        latitude_seasons = [] if latitude_seasons is None else list(latitude_seasons)
        latitude_storms = [] if latitude_storms is None else list(latitude_storms)

        paths = [(path, to_areoid) for _, path, to_areoid in list(seasons) + list(local_times)]
        if dust_storm is not None:
            paths += [(dust_storm[0], dust_storm[2]), (dust_storm[1], dust_storm[2])]
        paths += [(path, to_areoid) for _, _, path, to_areoid in latitude_seasons]
        for _, clim_path, storm_path, to_areoid in latitude_storms:
            paths += [(clim_path, to_areoid), (storm_path, to_areoid)]
        for path, to_areoid in paths:
            profiles[(path, to_areoid)] = self._load(path, to_areoid)

        top = min(ht[-1] for ht, _ in profiles.values())
        self.ht = np.r_[np.arange(ht_bottom, top, step), top]

        def _log(path, to_areoid):
            ht, rho = profiles[(path, to_areoid)]
            return np.interp(self.ht, ht, np.log10(rho))

        self.season_ls = np.array([ls for ls, _, _ in seasons], dtype=np.float64)
        self.season_log = np.array([_log(path, to_areoid) for _, path, to_areoid in seasons])

        self.lt_h = np.array([lt for lt, _, _ in local_times], dtype=np.float64)
        lt_rho = np.array([10**_log(path, to_areoid) for _, path, to_areoid in local_times])
        self.lt_mean_log = np.log10(np.mean(lt_rho, axis=0))
        self.season_local_time = season_local_time
        self.lt_ref_log = periodicInterp(season_local_time, self.lt_h, np.log10(lt_rho), 24.0)
        self.lt_log_ratio = np.log10(lt_rho) - self.lt_ref_log

        self.storm_log_ratio = None
        if dust_storm is not None:
            self.storm_log_ratio = _log(dust_storm[1], dust_storm[2]) - _log(dust_storm[0], dust_storm[2])

        # Season profiles at each latitude (latitude 0 from seasons)
        self.lat_seasons = {}
        if latitude_seasons:
            self.lat_seasons[0.0] = (self.season_ls, self.season_log)
            for lat in sorted(set(float(x[0]) for x in latitude_seasons)):
                rows = sorted((float(ls), path, float(dz)) for la, ls, path, dz in latitude_seasons
                    if float(la) == lat)
                self.lat_seasons[lat] = (np.array([ls for ls, _, _ in rows]),
                    np.array([_log(path, dz) for _, path, dz in rows]))
        self.lat_nodes = np.array(sorted(self.lat_seasons), dtype=np.float64)

        # Dust storm to climatology ratio at each latitude (latitude 0 from dust_storm)
        self.lat_storms = {}
        if latitude_storms:
            if self.storm_log_ratio is not None:
                self.lat_storms[0.0] = self.storm_log_ratio
            for lat, clim_path, storm_path, dz in latitude_storms:
                self.lat_storms[float(lat)] = _log(storm_path, float(dz)) - _log(clim_path, float(dz))
        self.lat_storm_nodes = np.array(sorted(self.lat_storms), dtype=np.float64)

        self.sources = {
            'seasons': [[float(ls), path, float(to_areoid)] for ls, path, to_areoid in seasons],
            'local_times': [[float(lt), path, float(to_areoid)] for lt, path, to_areoid in local_times],
            'season_local_time_h': float(season_local_time),
            'dust_storm': None if dust_storm is None else list(dust_storm),
            'latitude_seasons': [[float(la), float(ls), path, float(dz)] for la, ls, path, dz in latitude_seasons],
            'latitude_storms': [[float(la), clim_path, storm_path, float(dz)]
                for la, clim_path, storm_path, dz in latitude_storms],
            }


    def _load(self, path, to_areoid):
        profile = loadAtmosphereTable(path, return_all=True)
        profile['ht'] = profile['ht'] + to_areoid - self.planet['datum_elevation']
        ht, rho, _ = extendAtmosphereDown(profile, self.ht_bottom, self.planet['g0'],
            free_above=self.planet['atm_free_above'])

        # Above the table, an exponential with the scale height of its top 20 km (the start height of a run can be
        #   above the table in a denser upper atmosphere, e.g. a dust storm; nothing happens that high)
        if ht[-1] < self.ht_top:
            top = ht >= ht[-1] - 20e3
            slope = np.polyfit(ht[top], np.log10(rho[top]), 1)[0]
            ht_up = np.arange(ht[-1] + 1000.0, self.ht_top + 1, 1000.0)
            rho = np.r_[rho, 10**(np.log10(rho[-1]) + slope*(ht_up - ht[-1]))]
            ht = np.r_[ht, ht_up]

        return ht, rho


    def _latitudeInterp(self, latitude, nodes, value):
        """ Linear interpolation in latitude of value(node), held at the first and last node beyond them. """

        lat = float(np.clip(latitude, nodes[0], nodes[-1]))
        k = int(np.clip(np.searchsorted(nodes, lat, side='right') - 1, 0, len(nodes) - 1))
        if (k == len(nodes) - 1) or (nodes[k] == lat):
            return value(nodes[k])
        f = (lat - nodes[k])/(nodes[k + 1] - nodes[k])

        return (1 - f)*value(nodes[k]) + f*value(nodes[k + 1])


    def logDensity(self, ls, local_time=None, dust_storm=False, latitude=None):
        """ log10 density (kg/m^3) on the height grid, for the season (deg), local time (h, None for the local
        time of the season profiles), optionally the global dust storm scenario, and the latitude (deg; used only
        with latitude_seasons, None for latitude 0). """

        if (latitude is None) or (len(self.lat_nodes) == 0):
            log_rho = periodicInterp(ls, self.season_ls, self.season_log, 360.0)
        else:
            log_rho = self._latitudeInterp(latitude, self.lat_nodes,
                lambda lat: periodicInterp(ls, self.lat_seasons[lat][0], self.lat_seasons[lat][1], 360.0))

        if local_time is not None:
            log_rho = log_rho + periodicInterp(local_time, self.lt_h, self.lt_log_ratio, 24.0)

        if dust_storm:
            if (latitude is not None) and (len(self.lat_storm_nodes) > 0):
                log_rho = log_rho + self._latitudeInterp(latitude, self.lat_storm_nodes,
                    lambda lat: self.lat_storms[lat])
            elif self.storm_log_ratio is None:
                raise ValueError("No dust storm profiles given")
            else:
                log_rho = log_rho + self.storm_log_ratio

        return log_rho


    def localTimeCheck(self, season_ls, ht_min=0.0):
        """ Largest relative difference, above ht_min, between the season profile at the season of the local-time
        profiles and their profile at the local time of the season profiles (both should be the same MCD values). """

        profile = periodicInterp(season_ls, self.season_ls, self.season_log, 360.0)
        mask = self.ht >= ht_min

        return float(np.max(np.abs(10**(self.lt_ref_log[mask] - profile[mask]) - 1)))


    def diurnalMean(self, ls, n=96):
        """ log10 of the true diurnal mean density at the season (mean over n local times). """

        return np.log10(np.mean([10**self.logDensity(ls, lt) for lt in np.arange(n)*24.0/n], axis=0))

### ###



### TERRAIN ###

def terrainLevels(hypsometry, step=250.0):
    """ Ground elevations every step over the whole elevation range of the surface, and the fraction of the surface
    area each one stands for (the elevations within half a step).

    Arguments:
        hypsometry: [dict] From PlanetEntry.loadHypsometry (elevations from the mean surface).

    Return:
        (levels, weights): [ndarrays] Elevations (m, descending, as record_heights) and area fractions (sum 1).

    """

    elev = hypsometry['elevation_m']
    cum = hypsometry['cumulative_fraction']

    def _cdf(x):
        return np.interp(x, elev, cum, left=0.0, right=1.0)

    e_min = elev[np.argmax(cum > 0)] - (elev[1] - elev[0])
    e_max = elev[np.argmax(cum >= 1.0)]

    levels = np.arange(math.floor(e_min/step)*step, math.ceil(e_max/step)*step + step/2, step)
    weights = _cdf(levels + step/2) - _cdf(levels - step/2)
    weights = weights/np.sum(weights)

    return levels[::-1], weights[::-1]

### ###



### OUTCOMES ###

def crossedLevel(rec, level):
    """ True if the fragment of a record (or the fragment it was made from) crossed the ground elevation level: if
    the ground were there, it would have hit it, so it does not end above it nor leave the atmosphere. """

    lowest = rec.get('lowest_height_crossed')

    return (lowest is not None) and (lowest <= level)


def levelOutcomes(const, levels, min_piece_mass=MIN_PIECE_MASS):
    """ Outcome of the main fragment and the pieces at every ground elevation, from the records of a run.

    Arguments:
        const: [Constants] Constants of the run (terminated_fragments and height_crossings).
        levels: [ndarray] Ground elevations (m), as recorded in the run.

    Return:
        [dict] Arrays over the levels: 'state' (index in OUTCOMES), the main fragment's 'main_mass_kg',
            'main_velocity_kms', 'main_impact_angle_deg' (at the ground if it arrives, at the end of the ablation
            if dark), and the number and total mass of the pieces of at least min_piece_mass that arrive ablating
            ('n_pieces_arrive', 'mass_pieces_arrive_kg') or whose ablation ended above ('n_pieces_dark',
            'mass_pieces_dark_kg'). Plus the main fragment's termination 'main_reason', 'main_end_ht_m',
            'main_end_mass_kg' and 'main_end_velocity_kms' (for 'escaped', the speed leaving the atmosphere).

    """

    n_lev = len(levels)
    out = {
        'state': np.full(n_lev, OUTCOMES.index('ablated'), dtype=np.int8),
        'main_mass_kg': np.full(n_lev, np.nan),
        'main_velocity_kms': np.full(n_lev, np.nan),
        'main_impact_angle_deg': np.full(n_lev, np.nan),
        'n_pieces_arrive': np.zeros(n_lev, dtype=np.int32),
        'mass_pieces_arrive_kg': np.zeros(n_lev),
        'n_pieces_dark': np.zeros(n_lev, dtype=np.int32),
        'mass_pieces_dark_kg': np.zeros(n_lev),
        }

    main_term = next((rec for rec in const.terminated_fragments if rec['main']), None)
    out['main_reason'] = None if main_term is None else main_term['reason']
    out['main_end_ht_m'] = np.nan if main_term is None else float(main_term['height'])
    out['main_end_mass_kg'] = np.nan if main_term is None else float(main_term['mass'])
    out['main_end_velocity_kms'] = np.nan if main_term is None else float(main_term['velocity']/1000)

    dark_pieces = [rec for rec in const.terminated_fragments
        if (rec['reason'] == 'v_kill') and (rec['mass'] >= min_piece_mass)]

    crossings = {}
    for rec in const.height_crossings:
        crossings.setdefault(rec['height'], []).append(rec)

    def _setMain(k, rec):
        out['main_mass_kg'][k] = rec['mass']
        out['main_velocity_kms'][k] = rec['velocity']/1000
        out['main_impact_angle_deg'][k] = 90 - math.degrees(rec['zenith_angle_local'])

    for k, level in enumerate(levels):

        recs = crossings.get(level, [])
        main_rec = next((rec for rec in recs if rec['main']), None)

        if main_rec is not None:
            out['state'][k] = OUTCOMES.index('arrives')
            _setMain(k, main_rec)

        elif (out['main_reason'] == 'v_kill') and (main_term['height'] > level):
            out['state'][k] = OUTCOMES.index('dark')
            _setMain(k, main_term)

        elif out['main_reason'] == 'escaped':
            out['state'][k] = OUTCOMES.index('escaped')

        pieces = [rec for rec in recs if rec['mass'] >= min_piece_mass]
        out['n_pieces_arrive'][k] = sum(rec['n_grains'] for rec in pieces)
        out['mass_pieces_arrive_kg'][k] = sum(rec['mass']*rec['n_grains'] for rec in pieces)

        dark = [rec for rec in dark_pieces if (rec['height'] > level) and (not crossedLevel(rec, level))]
        out['n_pieces_dark'][k] = sum(rec['n_grains'] for rec in dark)
        out['mass_pieces_dark_kg'][k] = sum(rec['mass']*rec['n_grains'] for rec in dark)

    return out


def depositionProfile(const, ht_bottom, n_bins, bin_size=DEPOSITION_BIN):
    """ Ablated mass (kg), energy given to the air (J) and work of gravity on the fragments (J) per height bin of a
    run recorded with const.deposition_bin (see MetSimErosion.Constants), on the grid of n_bins bins starting at
    ht_bottom (a multiple of bin_size). Deposition outside the grid is added to the first or last bin. """

    if abs(const.deposition_bin - bin_size) > 1e-9:
        raise ValueError("The run was recorded with a different deposition bin")

    k0 = int(round(ht_bottom/bin_size))
    profiles = []
    for record in (const.deposition_mass, const.deposition_energy, const.deposition_gravity_work):
        profile = np.zeros(n_bins)
        for k, val in record.items():
            profile[min(max(k - k0, 0), n_bins - 1)] += val
        profiles.append(profile)

    return tuple(profiles)


def fateBudget(const, levels, dep_mass, dep_energy, ht_bottom, bin_size=DEPOSITION_BIN, dep_gravity=None):
    """ Where the initial mass and kinetic energy end up, for every ground elevation.

    Fates: 'air' (deposited in the atmosphere above the ground), 'impact' (carried to the ground by the pieces that
    reach it still ablating), 'dark' (left in the pieces whose ablation ended above the ground: they reach it in
    dark flight, their kinetic energy then being mostly deposited in the air), 'escaped' (carried out of the
    atmosphere by grazing pieces), 'untracked' (the rest: pieces lighter than const.record_min_mass reaching the
    ground, and the part of the mass of the dust entries and of the disruptions which MetSim's grain discretisation
    leaves out, about 1e-4 of it). The grains still in the erosion bins of a piece go with it. A piece which
    crossed the ground elevation (or comes from one which did) hit the ground there, and is not counted as ending
    above it or leaving the atmosphere. The energy is the entry kinetic energy plus the work of gravity above the
    ground (energy_gravity_MJ, from dep_gravity), which the air also receives.

    Arguments:
        const: [Constants] Constants of the run.
        levels: [ndarray] Ground elevations (m), multiples of bin_size.
        dep_mass, dep_energy: [ndarray] From depositionProfile.
        ht_bottom: [float] Bottom of the deposition grid (m).

    Keyword arguments:
        bin_size: [float] Height bin of the deposition grid (m).
        dep_gravity: [ndarray] Work of gravity per bin, from depositionProfile. None for none.

    Return:
        [dict] 'mass_<fate>_kg' and 'energy_<fate>_MJ' arrays over the levels.

    """

    mass_above = np.cumsum(dep_mass[::-1])[::-1]
    energy_above = np.cumsum(dep_energy[::-1])[::-1]
    gravity_above = np.zeros(len(dep_mass)) if dep_gravity is None else np.cumsum(dep_gravity[::-1])[::-1]

    crossings = {}
    for rec in const.height_crossings:
        crossings.setdefault(rec['height'], []).append(rec)

    term = const.terminated_fragments
    m0 = const.m_init
    e0 = 0.5*const.m_init*const.v_init**2

    def _mass(rec):
        return rec['mass']*rec['n_grains'] + rec['mass_bins']

    def _ke(rec):
        return 0.5*_mass(rec)*rec['velocity']**2

    out = {'{:s}_{:s}_{:s}'.format(q, f, u): np.zeros(len(levels)) for f in FATES
        for q, u in (('mass', 'kg'), ('energy', 'MJ'))}
    out['energy_gravity_MJ'] = np.zeros(len(levels))

    for k, level in enumerate(levels):

        kb = int(round((level - ht_bottom)/bin_size))
        m_air = mass_above[kb] if kb < len(mass_above) else 0.0
        e_air = energy_above[kb] if kb < len(energy_above) else 0.0
        e_gravity = gravity_above[kb] if kb < len(gravity_above) else 0.0

        escaped = [rec for rec in term if (rec['reason'] == 'escaped') and (not crossedLevel(rec, level))]
        m_esc = sum(_mass(rec) for rec in escaped)
        e_esc = sum(_ke(rec) for rec in escaped)

        recs = crossings.get(level, [])
        m_imp = sum(_mass(rec) for rec in recs)
        e_imp = sum(_ke(rec) for rec in recs)

        dark = [rec for rec in term if (rec['reason'] == 'v_kill') and (rec['height'] > level)
            and (not crossedLevel(rec, level))]
        m_dark = sum(_mass(rec) for rec in dark)
        e_dark = sum(_ke(rec) for rec in dark)

        for fate, m, e in (('air', m_air, e_air), ('impact', m_imp, e_imp), ('dark', m_dark, e_dark),
            ('escaped', m_esc, e_esc)):
            out['mass_{:s}_kg'.format(fate)][k] = m
            out['energy_{:s}_MJ'.format(fate)][k] = e/1e6

        out['mass_untracked_kg'][k] = m0 - (m_air + m_imp + m_dark + m_esc)
        out['energy_untracked_MJ'][k] = (e0 + e_gravity - (e_air + e_imp + e_dark + e_esc))/1e6
        out['energy_gravity_MJ'][k] = e_gravity/1e6

    return out


def singleRunDeposition(const, ground=0.0, levels=None, level_weights=None):
    """ Run one simulation with the deposition recorded, and return its deposition profile and the fates of the mass
    and energy at one ground elevation (e.g. the Earth reference or the nominal planet run).

    Arguments:
        const: [Constants] Constants of the run (not modified).

    Keyword arguments:
        ground: [float] Ground elevation (m, a multiple of DEPOSITION_BIN).
        levels, level_weights: [ndarray] Ground elevations recorded in the run and their area fractions (see
            terrainLevels), for the probability that pieces reach the ground still ablating over the surface. None
            for none.

    Return:
        [dict] 'dep_bottom_m', 'dep_mass_kg', 'dep_energy_MJ', 'dep_gravity_MJ' (per bin), 'fate' (fateBudget
            values at the ground, scalars), 'm_init_kg', 'entry_energy_MJ', 'p_impact_over_surface' (None without the
            levels).

    """

    const = copy.deepcopy(const)
    const.deposition_bin = DEPOSITION_BIN

    # Record the arrival at every ground elevation, down to the lowest one, as the Monte Carlo runs do
    if levels is not None:
        const.record_heights = [float(level) for level in levels]
        const.h_kill = min(const.h_kill, float(np.min(levels)))

    with np.errstate(all='ignore'):
        results = runSim(const)

    bottom = math.floor(min(const.h_kill, ground)/DEPOSITION_BIN)*DEPOSITION_BIN
    n_bins = int(math.ceil((const.h_init - bottom)/DEPOSITION_BIN)) + 1
    dep_mass, dep_energy, dep_gravity = depositionProfile(results.const, bottom, n_bins)
    fate = fateBudget(results.const, np.array([float(ground)]), dep_mass, dep_energy, bottom,
        dep_gravity=dep_gravity)

    p_impact = None
    if levels is not None:
        fate_levels = fateBudget(results.const, np.asarray(levels), dep_mass, dep_energy, bottom,
            dep_gravity=dep_gravity)
        p_impact = float(np.sum(np.asarray(level_weights)[fate_levels['energy_impact_MJ'] > 0]))

    return {
        'dep_bottom_m': bottom,
        'dep_mass_kg': dep_mass,
        'dep_energy_MJ': dep_energy/1e6,
        'dep_gravity_MJ': dep_gravity/1e6,
        'fate': {key: float(val[0]) for key, val in fate.items()},
        'm_init_kg': float(const.m_init),
        'entry_energy_MJ': float(0.5*const.m_init*const.v_init**2/1e6),
        'p_impact_over_surface': p_impact,
        }


def energyNumbers(dep_bottom, dep_energy, entry_energy, ground=0.0, low_ht=20e3):
    """ Peak energy deposition per unit height (MJ/km) and its height (km), and the energy deposited between the
    ground and low_ht (MJ), from a deposition profile (arrays can be 2D, runs x bins). """

    dep_energy = np.atleast_2d(dep_energy)
    centers = dep_bottom + (np.arange(dep_energy.shape[1]) + 0.5)*DEPOSITION_BIN
    k_peak = np.argmax(dep_energy, axis=1)
    low = (centers >= ground) & (centers < low_ht)

    return {
        'peak_dEdh_MJ_km': np.max(dep_energy, axis=1)/(DEPOSITION_BIN/1000),
        'peak_dEdh_ht_km': centers[k_peak]/1000,
        'energy_below_{:.0f}km_MJ'.format(low_ht/1000): np.sum(dep_energy[:, low], axis=1),
        'energy_air_fraction': np.sum(dep_energy[:, centers >= ground], axis=1)/np.atleast_1d(entry_energy),
        }


def weightedQuantiles(values, weights, quantiles):
    """ Quantiles of weighted samples (NaN values are left out). """

    values = np.asarray(values, dtype=np.float64).ravel()
    weights = np.asarray(weights, dtype=np.float64).ravel()
    ok = np.isfinite(values) & (weights > 0)
    if not np.any(ok):
        return [None for _ in quantiles]

    order = np.argsort(values[ok])
    v = values[ok][order]
    cw = np.cumsum(weights[ok][order])
    cw = (cw - 0.5*weights[ok][order])/cw[-1]

    return [float(np.interp(q, cw, v)) for q in quantiles]

### ###



### RUNS ###

_WORKER = {}

def taskConstants(study, task, atm_ht, levels, trigger='dyn_pressure'):
    """ Constants of one Monte Carlo run: the planet constants at the sampled entry conditions and atmosphere, run
    down to the lowest ground elevation, recording the arrival at every elevation and the deposition.

    Arguments:
        study: [Study] See PlanetEntry.setupStudy.
        task: [dict] Sampled run: 'h_init' (m), 'v_init' (m/s), 'zenith' (rad) and 'log_rho' (log10 density on the
            heights atm_ht).
        atm_ht: [ndarray] Heights of the atmosphere profile (m).
        levels: [ndarray] Ground elevations (m), from the highest to the lowest.

    Keyword arguments:
        trigger: [str] Quantity of the main fragment that triggers every fragmentation entry at its Earth value
            (see PlanetEntry.TRIGGERS).

    Return:
        const: [MetSimErosion.Constants]

    """

    const = buildPlanetConstants(study.const_earth, study.results_earth, study.planet, study.dens_co,
        task['h_init'], task['v_init'], task['zenith'], atm_table=(atm_ht, 10**task['log_rho']),
        h_kill=float(levels[-1]), record_heights=levels, trigger=trigger)
    const.deposition_bin = DEPOSITION_BIN

    return const


def _initWorker(json_path, pickle_path, atm_ht, levels, dep_bottom, dep_n, trigger, ht_beg=None):
    warnings.filterwarnings('ignore')
    _WORKER['study'] = setupStudy(json_path, pickle_path, ht_beg=ht_beg)
    _WORKER['atm_ht'] = atm_ht
    _WORKER['levels'] = levels
    _WORKER['dep_grid'] = (dep_bottom, dep_n)
    _WORKER['trigger'] = trigger


def _runTask(task):

    study = _WORKER['study']
    levels = _WORKER['levels']

    const = taskConstants(study, task, _WORKER['atm_ht'], levels, trigger=_WORKER['trigger'])

    with np.errstate(all='ignore'):
        results = runSim(const)
        summ = runSummary(results, study.mag_beg, study.mag_end)

    out = levelOutcomes(results.const, levels)

    dep_bottom, dep_n = _WORKER['dep_grid']
    dep_mass, dep_energy, dep_gravity = depositionProfile(results.const, dep_bottom, dep_n)
    out.update(fateBudget(results.const, levels, dep_mass, dep_energy, dep_bottom, dep_gravity=dep_gravity))
    out['dep_mass_kg'] = dep_mass.astype(np.float32)
    out['dep_energy_MJ'] = (dep_energy/1e6).astype(np.float32)

    out.update({
        'index': task['index'],
        'begin_ht_km': np.nan if summ['begin_ht_km'] is None else summ['begin_ht_km'],
        'peak_abs_mag': summ['peak_abs_mag'],
        'peak_ht_km': summ['peak_ht_km'],
        'max_main_dyn_pressure_kPa': summ['max_main_dyn_pressure_kPa'],
        'n_fragmentations': int(sum(entry.done for entry in results.const.fragmentation_entries)),
        })

    return out


def sampleInputs(study, atm_model, n, rng, dust_storm=False):
    """ Sample the entry conditions of n runs (see the module description).

    Return:
        (inputs, log_rho, encounter_pool): [dict of ndarrays] per-run inputs, [ndarray] log10 density profiles
            (n, n_heights), [dict] encounter speed statistics of the candidate pool.

    """

    planet = study.planet
    orbit = study.traj.orbit
    radius = planet['radius']

    enc = sampleEncounters(orbit.a, orbit.e, orbit.i, planet, n, rng,
        ls_range=DUST_STORM_LS if dust_storm else None, h_ref=study.h_init)

    zenith = np.arcsin(np.sqrt(rng.uniform(0, 1, n)))
    azimuth = rng.uniform(0, 2*np.pi, n)

    rho_start = MetSimErosion.atmDensity(study.const_earth.h_init, study.const_earth)

    inputs = {key: np.zeros(n) for key in ('ls', 'r_au', 'v_inf_kms', 'h_init_km', 'v_init_kms', 'zenith_deg',
        'zenith_surface_deg', 'local_time_h', 'latitude_deg', 'subradiant_local_time_h', 'subradiant_latitude_deg',
        'radiant_azimuth_deg')}
    log_rho = np.zeros((n, len(atm_model.ht)))

    for i in range(n):

        # The local time needs the zenith angle at the surface; it is taken with the nominal start height (the
        #   start height of the run depends on the atmosphere, which depends on the local time)
        sin_zs = (radius + study.h_init)/radius*math.sin(zenith[i])
        zenith_surface = math.asin(min(sin_zs, 1.0))

        lt, lat, lt_sub, lat_sub = impactPoint(enc['ls'][i], enc['u_rtn'][i], planet['obliquity_deg'],
            zenith_surface, azimuth[i])
        inputs['radiant_azimuth_deg'][i] = radiantAzimuth(enc['ls'][i], enc['u_rtn'][i], planet['obliquity_deg'],
            zenith_surface, azimuth[i])

        log_rho[i] = atm_model.logDensity(enc['ls'][i], lt, dust_storm=dust_storm, latitude=lat)

        h_init = heightForDensity(atm_model.ht, 10**log_rho[i], rho_start)
        if h_init >= atm_model.ht[-1] - 1:
            raise ValueError("The start height is above the top of the atmosphere profiles")

        v_init = entrySpeed(enc['v_inf'][i], planet['gm'], radius, h_init)

        for key, val in (('ls', enc['ls'][i]), ('r_au', enc['r_au'][i]), ('v_inf_kms', enc['v_inf'][i]/1000),
            ('h_init_km', h_init/1000), ('v_init_kms', v_init/1000), ('zenith_deg', math.degrees(zenith[i])),
            ('zenith_surface_deg', math.degrees(zenith_surface)), ('local_time_h', lt), ('latitude_deg', lat),
            ('subradiant_local_time_h', lt_sub), ('subradiant_latitude_deg', lat_sub)):
            inputs[key][i] = val

    return inputs, log_rho, enc['pool']


def runMonteCarlo(study, atm_model, n, seed, dust_storm=False, n_workers=None, levels=None, weights=None,
    trigger='dyn_pressure', run_first=None):
    """ Sample n runs and run them in parallel. The sampled conditions depend only on the seed (and dust_storm),
    not on the trigger, so two triggers run with the same seed are compared run by run. With run_first, only the
    first run_first of the n sampled runs are run (the same conditions as in the full Monte Carlo).

    Return:
        [dict] Per-run inputs and scalar outputs (arrays of length n), per-level outputs (arrays (n, n_levels)),
            the levels and their area weights, and the encounter pool statistics.

    """

    rng = np.random.default_rng(seed)
    inputs, log_rho, pool = sampleInputs(study, atm_model, n, rng, dust_storm=dust_storm)

    # Keep the first runs only, with the conditions they have in the full sample
    if run_first is not None:
        n = min(n, int(run_first))
        inputs = {key: val[:n] for key, val in inputs.items()}
        log_rho = log_rho[:n]

    if levels is None:
        levels, weights = terrainLevels(study.terrain['hypsometry'])

    if atm_model.ht[0] > levels[-1] - 100:
        raise ValueError("The atmosphere grid does not reach below the lowest ground elevation")

    tasks = [{'index': i, 'h_init': inputs['h_init_km'][i]*1000, 'v_init': inputs['v_init_kms'][i]*1000,
        'zenith': math.radians(inputs['zenith_deg'][i]), 'log_rho': log_rho[i]} for i in range(n)]

    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 2) - 2)

    # Deposition grid: from the lowest ground elevation to the top of the atmosphere grid
    dep_bottom = float(levels[-1])
    dep_n = int(math.ceil((atm_model.ht[-1] - dep_bottom)/DEPOSITION_BIN))

    ctx = multiprocessing.get_context('spawn')
    outputs = [None]*n
    t0 = time.time()
    with ctx.Pool(n_workers, initializer=_initWorker,
        initargs=(study.json_path, study.pickle_path, atm_model.ht, levels, dep_bottom, dep_n, trigger,
        study.ht_beg)) \
        as pool_exec:

        for k, out in enumerate(pool_exec.imap_unordered(_runTask, tasks, chunksize=2)):
            outputs[out['index']] = out
            if (k + 1)%200 == 0 or (k + 1) == n:
                print("  Monte Carlo: {:d}/{:d} runs, {:.0f} s".format(k + 1, n, time.time() - t0), flush=True)

    data = dict(inputs)
    for key in ('begin_ht_km', 'peak_abs_mag', 'peak_ht_km', 'max_main_dyn_pressure_kPa', 'n_fragmentations',
        'main_end_ht_m', 'main_end_mass_kg', 'main_end_velocity_kms'):
        data[key] = np.array([out[key] for out in outputs], dtype=np.float64)
    data['main_reason'] = np.array([str(out['main_reason']) for out in outputs])
    for key in ('state', 'main_mass_kg', 'main_velocity_kms', 'main_impact_angle_deg', 'n_pieces_arrive',
        'mass_pieces_arrive_kg', 'n_pieces_dark', 'mass_pieces_dark_kg', 'dep_mass_kg', 'dep_energy_MJ',
        'energy_gravity_MJ') \
        + tuple('{:s}_{:s}_{:s}'.format(q, f, u) for f in FATES for q, u in (('mass', 'kg'), ('energy', 'MJ'))):
        data[key] = np.array([out[key] for out in outputs])
    data['dep_bottom_m'] = dep_bottom
    data['dep_bin_m'] = DEPOSITION_BIN
    data['m_init_kg'] = float(study.const_earth.m_init)
    data['gm'] = float(study.planet['gm'])
    data['radius'] = float(study.planet['radius'])
    data['levels_m'] = np.asarray(levels)
    data['level_weights'] = np.asarray(weights)
    data['pool'] = pool
    data['seed'] = seed
    data['dust_storm'] = dust_storm
    data['trigger'] = trigger

    return data


def saveMonteCarlo(data, out_dir, name):
    """ Save the runs (NPZ with everything, CSV with the per-run values). """

    os.makedirs(out_dir, exist_ok=True)

    arrays = {key: val for key, val in data.items() if isinstance(val, np.ndarray)}
    meta = {key: val for key, val in data.items() if not isinstance(val, np.ndarray)}
    np.savez_compressed(os.path.join(out_dir, name + '.npz'), meta=json.dumps(meta), **arrays)

    # Per-run CSV: inputs, luminous path, and the outcome averaged over the surface
    w = data['level_weights']
    frac = {o: (data['state'] == k).astype(np.float64).dot(w) for k, o in enumerate(OUTCOMES)}
    k0 = int(np.argmin(np.abs(data['levels_m'])))

    cols = ['ls', 'r_au', 'v_inf_kms', 'h_init_km', 'v_init_kms', 'zenith_deg', 'zenith_surface_deg',
        'local_time_h', 'latitude_deg', 'begin_ht_km', 'peak_abs_mag', 'peak_ht_km', 'max_main_dyn_pressure_kPa',
        'n_fragmentations', 'main_reason', 'main_end_ht_m', 'main_end_mass_kg', 'main_end_velocity_kms']
    with open(os.path.join(out_dir, name + '_runs.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(cols + ['surface_fraction_' + o for o in OUTCOMES]
            + ['mean_surface_state', 'mean_surface_main_velocity_kms', 'mean_surface_main_mass_kg'])
        for i in range(len(data['ls'])):
            writer.writerow([data[c][i] for c in cols] + ['{:.4f}'.format(frac[o][i]) for o in OUTCOMES]
                + [OUTCOMES[data['state'][i, k0]], data['main_velocity_kms'][i, k0], data['main_mass_kg'][i, k0]])


def findMarsInput(path):
    """ The path of an input profile of the Monte Carlo, or, if it is not there (the checkout it was given from was
    moved or removed), the file of the same name in wmpl/share. Raise FileNotFoundError if it is in neither. """

    if os.path.isfile(path):
        return path

    name = os.path.basename(path)
    share = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'share')
    for root, _, files in sorted(os.walk(share)):
        if name in files:
            return os.path.join(root, name)

    raise FileNotFoundError("The profile {:s} is not at {:s} nor in {:s}".format(name, path, share))


def loadAtmosphereSources(mc_dir):
    """ The atmosphere_sources.json of a Monte Carlo (the seasons, local times, dust storm and their settings), with
    the paths of the profiles (see findMarsInput). """

    with open(os.path.join(mc_dir, 'atmosphere_sources.json')) as f:
        src = json.load(f)

    src['seasons'] = [[ls, findMarsInput(path), dz] for ls, path, dz in src['seasons']]
    src['local_times'] = [[lt, findMarsInput(path), dz] for lt, path, dz in src['local_times']]
    if src['dust_storm'] is not None:
        src['dust_storm'] = [findMarsInput(src['dust_storm'][0]), findMarsInput(src['dust_storm'][1]),
            src['dust_storm'][2]]
    src['latitude_seasons'] = [[la, ls, findMarsInput(path), dz]
        for la, ls, path, dz in src.get('latitude_seasons', [])]
    src['latitude_storms'] = [[la, findMarsInput(clim_path), findMarsInput(storm_path), dz]
        for la, clim_path, storm_path, dz in src.get('latitude_storms', [])]

    return src


def loadMonteCarlo(path):
    """ Load a Monte Carlo saved with saveMonteCarlo. """

    with np.load(path, allow_pickle=False) as npz:
        data = {key: npz[key] for key in npz.files if key != 'meta'}
        data.update(json.loads(str(npz['meta'])))

    return data

### ###



### SUMMARY ###

def summarizeMonteCarlo(data):
    """ Probabilities of the outcomes (averaged over the surface area) and distributions of the main numbers. """

    w_lev = data['level_weights']
    n = len(data['ls'])
    state = data['state']
    quants = (0.05, 0.16, 0.5, 0.84, 0.95)

    def _prob(per_run):
        return {'p': float(np.mean(per_run)), 'se': float(np.std(per_run, ddof=1)/math.sqrt(n))}

    # Runs saved before the trigger option were all triggered by the dynamic pressure
    out = {'n_runs': n, 'dust_storm': bool(data['dust_storm']), 'trigger': str(data.get('trigger', 'dyn_pressure')),
        'encounter_pool': data['pool'], 'outcomes': {}}
    for k, o in enumerate(OUTCOMES):
        out['outcomes'][o] = _prob((state == k).astype(np.float64).dot(w_lev))

    out['outcomes']['any_piece_arrives'] = _prob((data['n_pieces_arrive'] > 0).astype(np.float64).dot(w_lev))
    out['outcomes']['any_piece_dark'] = _prob((data['n_pieces_dark'] > 0).astype(np.float64).dot(w_lev))
    out['outcomes']['crater_cluster'] = _prob((data['n_pieces_arrive'] > 1).astype(np.float64).dot(w_lev))

    # Main fragments leaving the atmosphere slower than the escape speed at the start height stay bound to the planet
    #   and enter again later (not simulated)
    if 'main_end_velocity_kms' in data:
        gm = data.get('gm', PLANETS['Mars']['gm'])
        radius = data.get('radius', PLANETS['Mars']['radius'])
        v_esc = np.sqrt(2*gm/(radius + data['h_init_km']*1000))/1000
        escaped = data['main_reason'] == 'escaped'
        bound = escaped & (data['main_end_velocity_kms'] < v_esc)
        out['outcomes']['escaped_bound'] = _prob(bound.astype(np.float64))
        out['escaped_exit_velocity_kms'] = dict(zip(('p05', 'p50', 'p95'), weightedQuantiles(
            data['main_end_velocity_kms'][escaped], np.ones(int(np.sum(escaped))), (0.05, 0.5, 0.95))))

    # The same at the mean surface only
    k0 = int(np.argmin(np.abs(data['levels_m'])))
    out['outcomes_mean_surface'] = {o: float(np.mean(state[:, k0] == k)) for k, o in enumerate(OUTCOMES)}

    weights = np.broadcast_to(w_lev, state.shape)

    def _dist(values, mask):
        return dict(zip(('p05', 'p16', 'p50', 'p84', 'p95'), weightedQuantiles(values[mask], weights[mask], quants)))

    arrives = state == OUTCOMES.index('arrives')
    dark = state == OUTCOMES.index('dark')
    energy = 0.5*data['main_mass_kg']*(data['main_velocity_kms']*1000)**2/1e6
    end_above_ground = (data['main_end_ht_m'][:, None] - data['levels_m'][None, :])/1000

    out['arrives'] = {
        'velocity_kms': _dist(data['main_velocity_kms'], arrives),
        'mass_kg': _dist(data['main_mass_kg'], arrives),
        'kinetic_energy_MJ': _dist(energy, arrives),
        'impact_angle_deg': _dist(data['main_impact_angle_deg'], arrives),
        'n_pieces': _dist(data['n_pieces_arrive'].astype(np.float64), arrives),
        }
    out['dark'] = {
        'mass_kg': _dist(data['main_mass_kg'], dark),
        'end_height_above_ground_km': _dist(end_above_ground, dark),
        'n_pieces': _dist(data['n_pieces_dark'].astype(np.float64), dark),
        }

    lum = np.ones(n)
    out['luminous'] = {key: dict(zip(('p05', 'p16', 'p50', 'p84', 'p95'),
        weightedQuantiles(data[key], lum, quants))) for key in ('begin_ht_km', 'peak_abs_mag', 'peak_ht_km',
        'max_main_dyn_pressure_kPa', 'h_init_km', 'v_init_kms')}
    out['luminous']['never_bright_fraction'] = float(np.mean(~np.isfinite(data['begin_ht_km'])))
    out['luminous']['never_bright_runs'] = int(np.sum(~np.isfinite(data['begin_ht_km'])))

    n_frag = data['n_fragmentations'].astype(int)
    out['n_fragmentations'] = {str(k): float(np.mean(n_frag == k)) for k in range(int(n_frag.max()) + 1)}

    # Fates of the mass and energy, averaged over the surface and the runs
    if 'dep_energy_MJ' in data:

        m_init = data['m_init_kg']
        entry_energy = 0.5*m_init*(data['v_init_kms']*1000)**2/1e6
        out['fates'] = {fate: {
            'mass_fraction': float(np.mean(data['mass_{:s}_kg'.format(fate)].dot(w_lev))/m_init),
            'energy_fraction': float(np.mean(data['energy_{:s}_MJ'.format(fate)].dot(w_lev)/entry_energy)),
            } for fate in FATES}

        # The work of gravity adds to the entry kinetic energy (the energy fractions add up to 1 plus it)
        if 'energy_gravity_MJ' in data:
            out['gravity_work_fraction'] = float(np.mean(data['energy_gravity_MJ'].dot(w_lev)/entry_energy))

        nums = energyNumbers(data['dep_bottom_m'], data['dep_energy_MJ'], entry_energy)
        nums['entry_energy_MJ'] = entry_energy
        out['energy'] = {key: dict(zip(('p05', 'p16', 'p50', 'p84', 'p95'), weightedQuantiles(val, lum, quants)))
            for key, val in nums.items()}

        e_imp = data['energy_impact_MJ']
        hit = e_imp > 0
        out['energy']['p_impact_over_surface'] = float(np.mean(hit.astype(np.float64).dot(w_lev)))
        out['energy']['impact_energy_MJ'] = _dist(e_imp, hit)

    return out

def runSubset(data, mask):
    """ The runs of a Monte Carlo (runMonteCarlo or loadMonteCarlo) selected by a boolean mask over the runs. """

    n = len(data['ls'])
    out = {}
    for key, val in data.items():
        per_run = isinstance(val, np.ndarray) and (val.ndim > 0) and (len(val) == n) \
            and (key not in ('levels_m', 'level_weights'))
        out[key] = val[mask] if per_run else val

    return out

### ###



### FIGURES ###

FATE_LABELS = {
    'air': 'Deposited in the atmosphere',
    'impact': 'Reaches the ground still ablating',
    'dark': 'Left at the end of the ablation (dark flight)',
    'escaped': 'Leaves the atmosphere',
    'untracked': 'Not tracked',
    }
FATE_COLORS = {'air': '#f4b6b5', 'impact': '#e34948', 'dark': '#7d1f1e', 'escaped': '#b9b8b3',
    'untracked': '#e4e3df'}


def _figDeposition(study, data, data_storm, nominal, summary, summary_storm, out_dir, plt, _panelLabel, _save,
    color_earth, color_planet, color_obs, color_muted):
    """ 15. Mass and energy deposition per km of height (Earth, planet nominal, Monte Carlo band), and the fates of
    the mass and kinetic energy; table 7 with the energy numbers for impact hazard studies. """

    planet = study.planet['name']
    earth = nominal['earth_deposition']
    nom = nominal['deposition']
    bin_km = DEPOSITION_BIN/1000

    def _centers(bottom, n):
        return (bottom + (np.arange(n) + 0.5)*DEPOSITION_BIN)/1000

    # Running mean over 2 km of the deposition of a single run: its time steps alias with the bins, which then get
    #   one step fewer every few bins (the mean over the bins at the ends of the profile)
    n_mean = max(int(round(2000/DEPOSITION_BIN)), 1)

    def _smooth(dep):
        kernel = np.ones(n_mean)
        return np.convolve(dep, kernel, mode='same')/np.convolve(np.ones(len(dep)), kernel, mode='same')

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), gridspec_kw={'height_ratios': [1.6, 1]})
    y_lims = []

    for col, (key, xlabel) in enumerate((('dep_mass_kg', 'Mass ablated per km of height (kg/km)'),
        ('dep_energy_MJ', 'Energy given to the air per km of height (MJ/km)'))):

        ax = axes[0, col]

        mc = data[key]/bin_km
        ht_mc = _centers(data['dep_bottom_m'], mc.shape[1])
        p16, p50, p84 = np.percentile(mc, [16, 50, 84], axis=0)
        ax.fill_betweenx(ht_mc, np.maximum(p16, 1e-12), np.maximum(p84, 1e-12), color=color_planet, alpha=0.18,
            linewidth=0, label=planet + ' Monte Carlo, 16-84%')
        ax.plot(np.where(p50 > 0, p50, np.nan), ht_mc, color=color_planet, linestyle='--', linewidth=1.2,
            label=planet + ' Monte Carlo, median')
        for dep, color, label in ((nom, color_planet, planet + ' nominal'), (earth, color_earth, 'Earth')):
            vals = _smooth(dep[key])/bin_km
            ax.plot(np.where(vals > 0, vals, np.nan), _centers(dep['dep_bottom_m'], len(dep[key])), color=color,
                linewidth=1.8, label='{:s} (2 km running mean)'.format(label))

        ax.axhline(0, color=color_obs, linewidth=1.0)
        ax.set_xscale('log')
        lo = 1e-4*max(np.nanmax(nom[key]), np.nanmax(earth[key]))/bin_km
        # The heights where the Earth or nominal deposition is above 1% of its largest value
        tops = [np.max(_centers(dep['dep_bottom_m'], len(dep[key]))[dep[key] > 0.01*np.nanmax(dep[key])], initial=0)
            for dep in (nom, earth)]
        # Down to the lowest ground, if the median or the nominal run still deposit there
        bottoms = [np.min(ht[np.nan_to_num(dep) > 0.01*np.nanmax(dep)], initial=0)
            for ht, dep in ((ht_mc, p50), (_centers(nom['dep_bottom_m'], len(nom[key])), nom[key]))]
        y_lims.append(coverLimits(coverLimits((-5, 110), [max(tops)], margin=5), [min(bottoms)], margin=0.5))
        ax.set_xlim(lo, None)
        ax.set_xlabel(xlabel)
        if col == 0:
            ax.set_ylabel('Height (km): Earth above sea level, {:s} above the mean surface'.format(planet))
            ax.legend(loc='upper right')
        _panelLabel(ax, 'ab'[col])

    # The same heights in both panels
    for ax in axes[0]:
        ax.set_ylim(min(lim[0] for lim in y_lims), max(lim[1] for lim in y_lims))

    # Fates: Earth, nominal, Monte Carlo (climatology, dust storm)
    rows = [('Earth', {f: (earth['fate']['mass_{:s}_kg'.format(f)]/earth['m_init_kg'],
        earth['fate']['energy_{:s}_MJ'.format(f)]/earth['entry_energy_MJ']) for f in FATES})]
    rows.append((planet + ' nominal\n(mean surface)', {f: (nom['fate']['mass_{:s}_kg'.format(f)]/nom['m_init_kg'],
        nom['fate']['energy_{:s}_MJ'.format(f)]/nom['entry_energy_MJ']) for f in FATES}))
    rows.append((planet + ' Monte Carlo\n(whole surface)', {f: (summary['fates'][f]['mass_fraction'],
        summary['fates'][f]['energy_fraction']) for f in FATES}))
    if summary_storm is not None and 'fates' in summary_storm:
        rows.append((planet + ', global\ndust storm', {f: (summary_storm['fates'][f]['mass_fraction'],
            summary_storm['fates'][f]['energy_fraction']) for f in FATES}))

    ax = axes[1, 0]
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for f in FATES:
        vals = np.array([max(r[1][f][0], 0.0) for r in rows])
        ax.barh(y, vals, left=left, color=FATE_COLORS[f], edgecolor='white', linewidth=0.8, label=FATE_LABELS[f])
        for yi, v, l0 in zip(y, vals, left):
            if v >= 0.06:
                ax.text(l0 + v/2, yi, '{:.0f}%'.format(100*v), ha='center', va='center', fontsize=8,
                    color='white' if f in ('impact', 'dark') else '#2b2a27')
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: '{:.0f}%'.format(100*v)))
    ax.grid(axis='y', visible=False)
    ax.set_title('Fate of the initial mass', loc='left', x=0.04)
    _panelLabel(ax, 'c')

    # Fraction of the entry kinetic energy deposited below each height
    ax = axes[1, 1]

    def _below(dep_energy, entry):
        return np.cumsum(dep_energy, axis=-1)/np.atleast_1d(entry)[..., None] if np.ndim(dep_energy) > 1 \
            else np.cumsum(dep_energy)/entry

    entry_mc = 0.5*data['m_init_kg']*(data['v_init_kms']*1000)**2/1e6
    below_mc = _below(data['dep_energy_MJ'].astype(np.float64), entry_mc)
    edges_mc = (data['dep_bottom_m'] + (np.arange(below_mc.shape[1]) + 1)*DEPOSITION_BIN)/1000
    p16, p50, p84 = np.percentile(below_mc, [16, 50, 84], axis=0)
    ax.fill_betweenx(edges_mc, p16, p84, color=color_planet, alpha=0.18, linewidth=0)
    ax.plot(p50, edges_mc, color=color_planet, linestyle='--', linewidth=1.2)
    for dep, color, style in ((nom, color_planet, '-'), (earth, color_earth, '-')):
        below = _below(dep['dep_energy_MJ'], dep['entry_energy_MJ'])
        ax.plot(below, (dep['dep_bottom_m'] + (np.arange(len(below)) + 1)*DEPOSITION_BIN)/1000, color=color,
            linestyle=style, linewidth=1.8)
    ax.axhline(0, color=color_obs, linewidth=1.0)
    # Up to where the Earth or nominal deposition reaches 99% of what it deposits in all
    top_99 = []
    for dep in (nom, earth):
        below = _below(dep['dep_energy_MJ'], dep['entry_energy_MJ'])
        heights = (dep['dep_bottom_m'] + (np.arange(len(below)) + 1)*DEPOSITION_BIN)/1000
        top_99.append(heights[np.argmax(below >= 0.99*below[-1])])
    ax.set_ylim(*coverLimits((-5, 70), [max(top_99)], margin=5))
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: '{:.0f}%'.format(100*v)))
    ax.set_xlabel('Energy given to the air below the height,\nas a fraction of the entry kinetic energy')
    ax.set_ylabel('Height (km)')
    _panelLabel(ax, 'd')

    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, out_dir, 'fig15_mc_deposition')


    ### Table 7: energy numbers for impact hazard studies ###
    def _single(dep):
        nums = energyNumbers(dep['dep_bottom_m'], dep['dep_energy_MJ'], dep['entry_energy_MJ'])
        return {
            'entry_energy_MJ': dep['entry_energy_MJ'],
            'peak_dEdh_MJ_km': float(nums['peak_dEdh_MJ_km'][0]),
            'peak_dEdh_ht_km': float(nums['peak_dEdh_ht_km'][0]),
            'energy_below_20km_MJ': float(nums['energy_below_20km_MJ'][0]),
            'energy_air_fraction': float(nums['energy_air_fraction'][0]),
            'impact_energy_MJ': dep['fate']['energy_impact_MJ'],
            }

    single_e = _single(earth)
    single_n = _single(nom)

    def _q(summ, key):
        if summ is None:
            return ''
        d = summ['energy'][key]
        return '/'.join('-' if d[q] is None else '{:.3g}'.format(d[q]) for q in ('p05', 'p50', 'p95'))

    quantities = [
        ('entry_energy_MJ', 'Entry kinetic energy (MJ)'),
        ('peak_dEdh_MJ_km', 'Peak energy deposition (MJ/km)'),
        ('peak_dEdh_ht_km', 'Height of the peak energy deposition (km)'),
        ('energy_below_20km_MJ', 'Energy deposited between the mean surface (Earth: sea level) and 20 km (MJ)'),
        ('energy_air_fraction', 'Energy given to the air above the mean surface (Earth: sea level), as a fraction of '
            'the entry kinetic energy (the work of gravity adds to it)'),
        ('impact_energy_MJ', 'Kinetic energy reaching the ground in pieces still ablating (MJ)'),
        ]
    with open(os.path.join(out_dir, 'table7_energy_deposition.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['quantity', 'Earth', planet + ' nominal (mean surface)',
            planet + ' Monte Carlo p05/p50/p95', planet + ' dust storm p05/p50/p95'])
        for key, label in quantities:
            mc_key = key
            writer.writerow([label, '{:.4g}'.format(single_e[key]), '{:.4g}'.format(single_n[key]),
                _q(summary, mc_key), _q(summary_storm, mc_key)])
        writer.writerow(['Probability that pieces reach the ground still ablating (whole surface)', '0',
            '-' if nom.get('p_impact_over_surface') is None else '{:.3f}'.format(nom['p_impact_over_surface']),
            '{:.3f}'.format(summary['energy']['p_impact_over_surface']),
            '' if summary_storm is None else '{:.3f}'.format(summary_storm['energy']['p_impact_over_surface'])])
        writer.writerow(['TNT equivalent: 1 kg TNT = {:.3f} MJ'.format(TNT_J_KG/1e6), '', '', '', ''])
        writer.writerow(['Monte Carlo quantiles over the runs (energy deposition) and over the runs and the surface '
            '(impact energy, when pieces reach the ground); the lowest quantiles of the deposition include the '
            'grazing entries that leave the atmosphere', '', '', '', ''])


def _hist(ax, values, bins, weights=None, color=None, label=None, filled=True, density=True):
    values = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(values)
    w = None if weights is None else np.asarray(weights)[ok]
    hist, edges = np.histogram(values[ok], bins=bins, weights=w, density=density)
    if filled:
        ax.stairs(hist, edges, fill=True, color=color, alpha=0.35, linewidth=0)
    ax.stairs(hist, edges, color=color, linewidth=1.4, label=label)
    return hist, edges


def makeMonteCarloFigures(study, data, out_dir, data_storm=None, nominal=None):
    """ Figures 11-14 and table 6 of the Monte Carlo.

    Arguments:
        study: [SimpleNamespace] From setupStudy.
        data: [dict] Climatology Monte Carlo (runMonteCarlo or loadMonteCarlo).
        out_dir: [str] Output directory.

    Keyword arguments:
        data_storm: [dict] Dust storm Monte Carlo, for table 6 and the outcome figure.
        nominal: [dict] Nominal run numbers (begin_ht_km, peak_abs_mag, peak_ht_km, n_fragmentations,
            v_init_kms, zenith_deg), drawn as reference lines.

    Return:
        [dict] The summaries.

    """

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.transforms
    import matplotlib.ticker
    from wmpl.MetSim.PlanetEntryFigures import _setStyle, _panelLabel, _save, COLOR_EARTH, COLOR_PLANET, \
        COLOR_MUTED, COLOR_OBS

    _setStyle()
    os.makedirs(out_dir, exist_ok=True)
    planet = study.planet['name']

    summary = summarizeMonteCarlo(data)
    summary_storm = summarizeMonteCarlo(data_storm) if data_storm is not None else None

    w_lev = data['level_weights']
    levels_km = data['levels_m']/1000
    state = data['state']
    n = len(data['ls'])

    outcome_labels = {
        'arrives': 'Reaches the ground still ablating',
        'dark': 'Ablation ends above the ground (dark flight)',
        'escaped': 'Grazes and leaves the atmosphere',
        'ablated': 'Fully ablated in the air',
        }
    outcome_colors = {'arrives': COLOR_PLANET, 'dark': '#7d1f1e', 'escaped': '#b9b8b3', 'ablated': '#e4e3df'}

    def _refLine(ax, x, color, style, label=None):
        if x is not None:
            ax.axvline(x, color=color, linestyle=style, linewidth=1.3, label=label)


    ### 11. Sampled entry conditions ###
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))

    # Densities per degree shown in percent (labels with few decimals and no offset text over the panel letter)
    percent = matplotlib.ticker.FuncFormatter(lambda y, _: '{:g}'.format(round(100*y, 6)))

    ax = axes[0]
    _hist(ax, data['v_init_kms'], 30, color=COLOR_PLANET)
    env = study.kinematics['v_entry_envelope_kms']
    ax.axvspan(env[0], env[1], color=COLOR_MUTED, alpha=0.12, linewidth=0, label='Speed envelope')
    _refLine(ax, None if nominal is None else nominal['v_init_kms'], COLOR_PLANET, '--', 'Nominal')
    ax.set_xlabel('Entry speed at the start height (km/s)')
    ax.set_ylabel('Probability density (s/km)')
    ax.legend(loc='upper left')
    _panelLabel(ax, 'a')

    ax = axes[1]
    _hist(ax, data['zenith_deg'], np.arange(0, 91, 3), color=COLOR_PLANET)
    z = np.linspace(0, 90, 181)
    ax.plot(z, np.sin(2*np.radians(z))*np.pi/180, color=COLOR_OBS, linewidth=1.0, label=r'sin 2z (isotropic)')
    _refLine(ax, None if nominal is None else nominal['zenith_deg'], COLOR_PLANET, '--', 'Nominal')
    ax.set_xlabel('Zenith angle at the start height (deg)')
    ax.set_ylabel('Probability density (%/deg)')
    ax.yaxis.set_major_formatter(percent)
    ax.set_xlim(0, 90)
    ax.legend(loc='upper left')
    _panelLabel(ax, 'b')

    ax = axes[2]
    _hist(ax, data['ls'], np.arange(0, 361, 15), color=COLOR_PLANET)
    ax.set_xlabel('Season of the encounter, Ls (deg)')
    ax.set_ylabel('Probability density (%/deg)')
    ax.yaxis.set_major_formatter(percent)
    ax.set_xlim(0, 360)
    ax.set_xticks(np.arange(0, 361, 90))
    _panelLabel(ax, 'c')

    ax = axes[3]
    _hist(ax, data['local_time_h'], np.arange(0, 24.1, 1), color=COLOR_PLANET, label='Impact point')
    _hist(ax, data['subradiant_local_time_h'], np.arange(0, 24.1, 1), color=COLOR_OBS, filled=False,
        label='Sub-radiant point')
    ax.set_xlabel('Local solar time (h)')
    ax.set_ylabel('Probability density (1/h)')
    ax.set_xlim(0, 24)
    ax.set_xticks(np.arange(0, 25, 6))
    ax.legend(loc='upper left')
    _panelLabel(ax, 'd')

    fig.tight_layout()
    _save(fig, out_dir, 'fig11_mc_entry_conditions')


    ### 12. Outcome probabilities ###
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={'width_ratios': [1.25, 1]})

    # a) vs the zenith angle at the start height, averaged over the surface
    ax = axes[0]
    bins = np.arange(0, 91, 3)
    centers = 0.5*(bins[1:] + bins[:-1])
    per_run = np.array([(state == k).astype(np.float64).dot(w_lev) for k in range(len(OUTCOMES))])
    idx = np.digitize(data['zenith_deg'], bins) - 1
    frac = np.array([[np.mean(per_run[k, idx == b]) if np.any(idx == b) else np.nan for b in range(len(centers))]
        for k in range(len(OUTCOMES))])
    ax.stackplot(bins, np.c_[frac, frac[:, -1]], colors=[outcome_colors[o] for o in OUTCOMES], step='post',
        labels=['{:s} ({:.1f}%)'.format(outcome_labels[o], 100*summary['outcomes'][o]['p']) for o in OUTCOMES],
        edgecolor='white', linewidth=0.6)
    _refLine(ax, None if nominal is None else nominal['zenith_deg'], COLOR_OBS, '--')
    ax.set_xlim(0, 90)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Zenith angle at the start height (deg)')
    ax.set_ylabel('Fraction of the runs, over the whole surface')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, title='Main fragment (overall probability)',
        title_fontsize=8.5)
    _panelLabel(ax, 'a')

    # b) vs the ground elevation, over all runs
    ax = axes[1]
    frac_lev = np.array([np.mean(state == k, axis=0) for k in range(len(OUTCOMES))])
    keep = w_lev > 0
    ax.stackplot(levels_km[keep][::-1], frac_lev[:, keep][:, ::-1], colors=[outcome_colors[o] for o in OUTCOMES],
        edgecolor='white', linewidth=0.3)
    band = [ht/1000 for ht in study.terrain['band_m']]
    for x in band:
        ax.axvline(x, color=COLOR_OBS, linestyle=':', linewidth=1.0)
    ax.axvline(0, color=COLOR_OBS, linestyle='-', linewidth=1.0)
    top = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(0.5*(band[0] + band[1]), 1.06, 'central 95% of the surface', va='bottom', ha='center', fontsize=8,
        color=COLOR_OBS, transform=top)
    ax.annotate('', xy=(band[0], 1.05), xytext=(band[1], 1.05), xycoords=top, textcoords=top,
        arrowprops=dict(arrowstyle='<->', color=COLOR_OBS, linewidth=0.8))
    if summary_storm is not None:
        frac_storm = np.array([np.mean(data_storm['state'] == k, axis=0) for k in range(len(OUTCOMES))])
        ax.plot(levels_km[keep], frac_storm[0, keep], color='black', linestyle='--', linewidth=1.2,
            label='Reaches the ground still ablating,\nduring a global dust storm')
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16))
    ax.set_xlim(levels_km[keep].min(), levels_km[keep].max())
    ax.set_ylim(0, 1)
    ax.set_xlabel('Local ground elevation from the mean surface (km)')
    ax.set_ylabel('Fraction of the runs')
    _panelLabel(ax, 'b')

    fig.tight_layout()
    _save(fig, out_dir, 'fig12_mc_outcomes')


    ### 13. Arrival and end-of-ablation states of the main fragment ###
    weights = np.broadcast_to(w_lev, state.shape)
    arrives = state == OUTCOMES.index('arrives')
    dark = state == OUTCOMES.index('dark')
    energy = 0.5*data['main_mass_kg']*(data['main_velocity_kms']*1000)**2/1e6

    fig, axes = plt.subplots(2, 3, figsize=(14, 6.8))

    def _histMasked(ax, values, mask, bins, color, label=None, filled=True):
        if not np.any(mask):
            return None
        vals = np.where(mask, values, np.nan)
        wts = np.where(mask, weights, 0.0)
        return _hist(ax, vals, bins, weights=wts/np.sum(wts), color=color, label=label, filled=filled,
            density=False)

    def _noCases(ax, mask, text):
        if not np.any(mask):
            ax.text(0.5, 0.5, text, transform=ax.transAxes, ha='center', va='center', fontsize=9, color=COLOR_OBS)
            ax.set_xticks([])
            ax.set_yticks([])

    # Log x axis (call it after drawing the data): below two decades the minor ticks at 3 times the powers of ten
    #   are labelled too, below one decade those at 2, 3, 4 and 6 times them, so that there are several labels
    #   that do not overlap
    def _logX(ax):
        ax.set_xscale('log')
        decades = np.log10(ax.get_xlim()[1]/ax.get_xlim()[0])
        if decades < 2:
            subs = (3,) if decades > 1 else (2, 3, 4, 6)
            sci = matplotlib.ticker.LogFormatterSciNotation(labelOnlyBase=False)
            ax.xaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda x, pos: sci(x, pos)
                if round(x/10**np.floor(np.log10(x) + 1e-9)) in subs else ''))

    # The bins cover all the cases, so the fractions of every panel add up to 1
    ax = axes[0, 0]
    _histMasked(ax, data['main_velocity_kms'], arrives, histogramEdges(data['main_velocity_kms'][arrives], 40),
        COLOR_PLANET)
    _noCases(ax, arrives, 'The main fragment never reaches\nthe ground still ablating')
    ax.set_xlabel('Arrival speed (km/s)')
    ax.set_ylabel('Fraction of the arrivals')
    ax.text(0.06, 1.02, 'Main fragment reaching the ground still ablating', transform=ax.transAxes, va='bottom')
    _panelLabel(ax, 'a')

    ax = axes[0, 1]
    _histMasked(ax, data['main_impact_angle_deg'], arrives, np.arange(0, 91, 3), COLOR_PLANET)
    ax.set_xlabel('Impact angle above the horizon (deg)')
    ax.set_xlim(0, 90)
    _panelLabel(ax, 'b')

    ax = axes[0, 2]
    _histMasked(ax, energy, arrives, histogramEdges(energy[arrives], 40, log=True), COLOR_PLANET)
    _logX(ax)
    ax.set_xlabel('Kinetic energy (MJ)')
    _panelLabel(ax, 'c')

    ax = axes[1, 0]
    mass_bins = histogramEdges(data['main_mass_kg'][arrives | dark], 40, log=True)
    _histMasked(ax, data['main_mass_kg'], arrives, mass_bins, COLOR_PLANET, label='Reaches the ground ablating')
    _histMasked(ax, data['main_mass_kg'], dark, mass_bins, outcome_colors['dark'], label='Ablation ends above',
        filled=False)
    _logX(ax)
    ax.set_xlabel('Main fragment mass (kg), at the ground or at the end of the ablation')
    ax.set_ylabel('Fraction of the cases')
    ax.legend(loc='upper right')
    _panelLabel(ax, 'd')

    ax = axes[1, 1]
    end_above = (data['main_end_ht_m'][:, None] - data['levels_m'][None, :])/1000
    _histMasked(ax, end_above, dark, histogramEdges(np.r_[0.0, end_above[dark]], 40), outcome_colors['dark'])
    _noCases(ax, dark, 'The ablation of the main fragment\nnever ends in the air')
    ax.set_xlabel('Height of the end of the ablation above the ground (km)')
    ax.text(0.06, 1.02, 'Main fragment ending its ablation in the air', transform=ax.transAxes, va='bottom')
    _panelLabel(ax, 'e')

    # Pieces per run: a bar per number, or bins equal in log (at whole numbers) for many pieces
    ax = axes[1, 2]
    n_max = int(max(np.max(data['n_pieces_arrive']), np.max(data['n_pieces_dark']), 1))
    series = (('n_pieces_arrive', COLOR_PLANET, 'Reach the ground ablating'),
        ('n_pieces_dark', outcome_colors['dark'], 'Ablation ends above'))
    if n_max <= 30:
        counts = np.arange(0, n_max + 1)
        for k, (key, color, label) in enumerate(series):
            p_count = [float(np.sum(weights[data[key] == c])/n) for c in counts]
            ax.bar(counts + (0.4*k - 0.2), p_count, width=0.38, color=color, label=label)
        ax.set_xticks(np.arange(0, n_max + 1, 1 if n_max < 12 else 2))
    else:
        edges = histogramEdges(np.r_[data['n_pieces_arrive'].ravel(), data['n_pieces_dark'].ravel()], 30, log=True)
        edges = np.r_[0.5, np.unique(np.floor(edges) + 0.5)]
        for key, color, label in series:
            hist, _ = np.histogram(data[key], bins=edges, weights=weights)
            p_none = float(np.sum(weights[data[key] == 0])/n)
            ax.stairs(hist/n, edges, color=color, linewidth=1.4,
                label='{:s} (none: {:.0f}%)'.format(label, 100*p_none))
        ax.set_xscale('log')
    ax.set_xlabel('Pieces of at least 1 g (main fragment included)')
    ax.set_ylabel('Fraction of the runs')
    ax.legend(loc='upper right')
    _panelLabel(ax, 'f')

    fig.tight_layout()
    _save(fig, out_dir, 'fig13_mc_arrival')


    ### 14. Luminous path ###
    res_e = study.results_earth
    from wmpl.MetSim.PlanetEntry import runSummary as _runSummary
    summ_e = _runSummary(res_e, study.mag_beg, study.mag_end)
    n_frag_e = int(sum(entry.done for entry in res_e.const.fragmentation_entries))

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))

    specs = [
        ('begin_ht_km', 'Begin height (km)', study.ht_beg/1000),
        ('peak_abs_mag', 'Peak absolute magnitude', summ_e['peak_abs_mag']),
        ('peak_ht_km', 'Height of the peak (km)', summ_e['peak_ht_km']),
        ]
    for k, (key, xlabel, earth_val) in enumerate(specs):
        ax = axes[k]

        # Bins over all the runs, and the reference values
        refs = [earth_val] + ([] if nominal is None else [nominal[key]])
        _hist(ax, data[key], histogramEdges(np.r_[data[key], refs], 40), color=COLOR_PLANET)
        _refLine(ax, earth_val, COLOR_EARTH, '-', 'Earth')
        _refLine(ax, None if nominal is None else nominal[key], COLOR_PLANET, '--', planet + ' nominal')
        ax.set_xlabel(xlabel)
        if k == 0:
            ax.set_ylabel('Probability density')
        if key == 'peak_abs_mag':
            ax.invert_xaxis()
        _panelLabel(ax, 'abc'[k])

    # The runs never brighter than the begin threshold have no begin height
    n_dark = int(np.sum(~np.isfinite(data['begin_ht_km'])))
    if n_dark:
        axes[0].text(0.06, 1.02, '{:d} of {:d} runs left out: never brighter\nthan the begin threshold'.format(
            n_dark, n), transform=axes[0].transAxes, va='bottom', fontsize=7.5, color=COLOR_OBS)

    ax = axes[3]
    n_entries = len(study.const_earth.fragmentation_entries)
    counts = np.arange(0, n_entries + 1)
    p_frag = [np.mean(data['n_fragmentations'] == c) for c in counts]
    ax.bar(counts, p_frag, width=0.7, color=COLOR_PLANET)
    ax.axvline(n_frag_e, color=COLOR_EARTH, linewidth=1.3)
    if nominal is not None:
        ax.axvline(nominal['n_fragmentations'], color=COLOR_PLANET, linestyle='--', linewidth=1.3)
    ax.set_xlabel('Fragmentation entries performed (of {:d}),\ndown to the lowest ground'.format(n_entries))
    ax.set_ylabel('Fraction of the runs')
    ax.set_xticks(np.arange(0, n_entries + 1, 2))
    _panelLabel(ax, 'd')

    # One legend for the vertical lines of all the panels, below them (a legend inside would cover the lines)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, out_dir, 'fig14_mc_luminous')


    ### 15. Mass and energy deposition, and their fates ###
    if ('dep_energy_MJ' in data) and (nominal is not None) and ('earth_deposition' in nominal):
        _figDeposition(study, data, data_storm, nominal, summary, summary_storm, out_dir, plt, _panelLabel, _save,
            COLOR_EARTH, COLOR_PLANET, COLOR_OBS, COLOR_MUTED)


    ### Table 6 ###
    def _rows(summ):
        rows = [('Runs', summ['n_runs'])]
        for o in OUTCOMES + ('any_piece_arrives', 'crater_cluster', 'any_piece_dark'):
            val = summ['outcomes'][o]
            rows.append(('P(' + o + ') over the surface', '{:.3f} +- {:.3f}'.format(val['p'], val['se'])))
        for group in ('arrives', 'dark', 'luminous'):
            for key, dist in summ[group].items():
                if isinstance(dist, dict):
                    rows.append((group + ': ' + key + ' p05/p50/p95', '/'.join(
                        '-' if dist[q] is None else '{:.3g}'.format(dist[q]) for q in ('p05', 'p50', 'p95'))))

                # The begin height leaves out the runs never brighter than the begin threshold
                if (group == 'luminous') and (key == 'begin_ht_km'):
                    rows.append(('luminous: begin_ht_km, runs left out (never brighter than the begin threshold)',
                        '{:d}'.format(summ['luminous']['never_bright_runs'])))
        return rows

    # The climatology runs of the dust storm season, to compare the dust storm with the same season
    summary_season = None
    if summary_storm is not None:
        season = (data['ls'] >= DUST_STORM_LS[0]) & (data['ls'] < DUST_STORM_LS[1])
        summary_season = summarizeMonteCarlo(runSubset(data, season))

    rows_c = _rows(summary)
    rows_s = _rows(summary_storm) if summary_storm is not None else None
    rows_l = _rows(summary_season) if summary_season is not None else None
    with open(os.path.join(out_dir, 'table6_monte_carlo.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['quantity', 'climatology']
        if rows_s is not None:
            header.append('global dust storm (Ls {:.0f}-{:.0f})'.format(*DUST_STORM_LS))
            header.append('climatology runs at Ls {:.0f}-{:.0f} (the season of the dust storm)'.format(
                *DUST_STORM_LS))
        writer.writerow(header)
        for k, (name, val) in enumerate(rows_c):
            writer.writerow([name, val] + ([rows_s[k][1], rows_l[k][1]] if rows_s is not None else []))

    out = {'climatology': summary, 'dust_storm': summary_storm, 'climatology_dust_storm_season': summary_season}
    with open(os.path.join(out_dir, 'monte_carlo_summary.json'), 'w') as f:
        json.dump(out, f, indent=2)

    return out

### ###



def _parseSpec(spec, n_parts):
    parts = spec.split('|')
    if len(parts) != n_parts:
        raise ValueError("Expected {:d} '|'-separated fields: {:s}".format(n_parts, spec))
    return parts


if __name__ == "__main__":

    arg_parser = argparse.ArgumentParser(description="Monte Carlo of the entry of a fitted fireball into Mars.")
    arg_parser.add_argument('json_path', help="MetSim fit (sim_fit JSON).")
    arg_parser.add_argument('--pickle', required=True, help="Trajectory pickle.")
    arg_parser.add_argument('--ht-beg', type=float, default=None, help=HT_BEG_HELP)
    arg_parser.add_argument('--season', action='append', default=[],
        help="'Ls|path|to_areoid': profile of a season at the local time --season-local-time (repeat).")
    arg_parser.add_argument('--local-time', action='append', default=[],
        help="'LT|path|to_areoid': profile at a local time (h), all at one season (repeat).")
    arg_parser.add_argument('--lt-season', type=float, default=160.3,
        help="Season of the local-time profiles (deg), for the consistency check.")
    arg_parser.add_argument('--season-local-time', type=float, default=0.0,
        help="Local time of the season profiles (h); 0 for the MCD web point values labelled diurnal mean.")
    arg_parser.add_argument('--dust-storm', help="'climatology path|dust storm path|to_areoid' at the same season.")
    arg_parser.add_argument('--latitude-season', action='append', default=[],
        help="'latitude|Ls|path|to_areoid': season profile at another latitude, at --season-local-time (repeat).")
    arg_parser.add_argument('--latitude-storm', action='append', default=[],
        help="'latitude|climatology path|dust storm path|to_areoid': dust storm at another latitude (repeat).")
    arg_parser.add_argument('--n', type=int, default=4000, help="Runs of the climatology Monte Carlo.")
    arg_parser.add_argument('--n-storm', type=int, default=1500, help="Runs of the dust storm Monte Carlo.")
    arg_parser.add_argument('--run-first', type=int, default=None,
        help="Run only the first runs of each sample (the same conditions as in the full Monte Carlo).")
    arg_parser.add_argument('--seed', type=int, default=20260925)
    arg_parser.add_argument('--trigger', default='dyn_pressure', choices=TRIGGERS,
        help="Quantity of the fragment they apply to that triggers the fragmentation events at their Earth values "
        "(default: dyn_pressure).")
    arg_parser.add_argument('--workers', type=int, default=None)
    arg_parser.add_argument('--out', required=True, help="Directory of the Monte Carlo runs.")
    arg_parser.add_argument('--figures', required=True, help="Directory of the figures and tables.")
    arg_parser.add_argument('--figures-only', action='store_true',
        help="Only redo the figures from the saved runs.")
    args = arg_parser.parse_args()

    warnings.filterwarnings('ignore')

    study = setupStudy(args.json_path, args.pickle, ht_beg=htBeg(args.ht_beg))

    # Nominal run, for the reference lines
    with np.errstate(all='ignore'):
        res_nom = runSim(planetConstants(study, trigger=args.trigger))
        summ_nom = runSummary(res_nom, study.mag_beg, study.mag_end)
    earth_dep = singleRunDeposition(study.const_earth, ground=0.0)
    levels_nom, weights_nom = terrainLevels(study.terrain['hypsometry'])
    nominal_dep = singleRunDeposition(planetConstants(study, trigger=args.trigger), ground=0.0, levels=levels_nom,
        level_weights=weights_nom)
    nominal = {
        'earth_deposition': earth_dep,
        'deposition': nominal_dep,
        'begin_ht_km': summ_nom['begin_ht_km'],
        'peak_abs_mag': summ_nom['peak_abs_mag'],
        'peak_ht_km': summ_nom['peak_ht_km'],
        'n_fragmentations': int(sum(entry.done for entry in res_nom.const.fragmentation_entries)),
        'v_init_kms': study.kinematics['v_entry_nominal_kms'],
        'zenith_deg': study.kinematics['zenith_angle_deg'],
        }

    path_c = os.path.join(args.out, 'mc_climatology.npz')
    path_s = os.path.join(args.out, 'mc_dust_storm.npz')

    if not args.figures_only:

        levels, weights = terrainLevels(study.terrain['hypsometry'])

        seasons = [(float(ls), path, float(dz)) for ls, path, dz in (_parseSpec(s, 3) for s in args.season)]
        local_times = [(float(lt), path, float(dz)) for lt, path, dz in
            (_parseSpec(s, 3) for s in args.local_time)]
        storm = None
        if args.dust_storm:
            clim_path, storm_path, dz = _parseSpec(args.dust_storm, 3)
            storm = (clim_path, storm_path, float(dz))

        lat_seasons = [(float(la), float(ls), path, float(dz)) for la, ls, path, dz in
            (_parseSpec(s, 4) for s in args.latitude_season)]
        lat_storms = [(float(la), clim_path, storm_path, float(dz)) for la, clim_path, storm_path, dz in
            (_parseSpec(s, 4) for s in args.latitude_storm)]

        atm_model = MarsAtmosphereModel(study.planet, seasons, local_times, levels[-1] - 500.0,
            args.season_local_time, dust_storm=storm, latitude_seasons=lat_seasons, latitude_storms=lat_storms)
        print("Season profile vs the local-time profile at the same season and local time, above the mean "
            "surface: max {:.2f}%".format(100*atm_model.localTimeCheck(args.lt_season)))

        print("Climatology Monte Carlo, {:d} runs, trigger {:s}".format(args.n, args.trigger))
        data = runMonteCarlo(study, atm_model, args.n, args.seed, n_workers=args.workers, levels=levels,
            weights=weights, trigger=args.trigger, run_first=args.run_first)
        saveMonteCarlo(data, args.out, 'mc_climatology')

        if storm is not None and args.n_storm > 0:
            print("Dust storm Monte Carlo, {:d} runs, trigger {:s}".format(args.n_storm, args.trigger))
            data_s = runMonteCarlo(study, atm_model, args.n_storm, args.seed + 1, dust_storm=True,
                n_workers=args.workers, levels=levels, weights=weights, trigger=args.trigger,
                run_first=args.run_first)
            saveMonteCarlo(data_s, args.out, 'mc_dust_storm')

        with open(os.path.join(args.out, 'atmosphere_sources.json'), 'w') as f:
            json.dump(atm_model.sources, f, indent=2)

    data = loadMonteCarlo(path_c)
    data_s = loadMonteCarlo(path_s) if os.path.exists(path_s) else None

    out = makeMonteCarloFigures(study, data, args.figures, data_storm=data_s, nominal=nominal)
    print(json.dumps({key: (val['outcomes'] if val else None) for key, val in out.items()}, indent=2))
