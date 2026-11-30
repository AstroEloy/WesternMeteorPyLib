""" Dark flight of planet-entry cases with OpenDarkflight (its planets branch, [Planet] name = mars). This file only
needs numpy and the opendf package, so it runs in the OpenDarkflight environment; PlanetEntryDarkFlight prepares its
input and reads its output.

Input (NPZ, one row per case): the state of the main fragment where its ablation ends in a MetSim run (height above
the areoid, speed, flight path angle below the horizontal, mass), MetSim's shape-density coefficient there
(K = Gamma A rho^(-2/3), so that the deceleration is K m^(-1/3) rho_air v^2), the atmosphere of the run (density on a
grid of heights above the areoid, with a temperature profile), and the ground elevations above the areoid at which
the arrival is recorded.

The body is a sphere of the fragment's mass. In the 'k_matched' mode (default) its density is set so that the drag
of OpenDarkflight at the hand-over equals MetSim's (Gamma_odf pi r^2/m = K m^(-1/3)): the dark flight starts with the
ballistic coefficient of the luminous flight, and the drag coefficient then follows the OpenDarkflight model (dfn on
Mars) with the Mach and Reynolds numbers. In the 'physical' mode the sphere has the density given in the input, with
OpenDarkflight's drag from the start.

Optional input: the start of each case ('lat_deg', 'lon_deg'; 0 N 0 E if not given; the latitude and longitude where
each case crosses every level are given in the output), the radiant azimuth of each case ('azimuth_deg', east of
north; 90 if not given), and a wind
('wind_ht_areoid_m', with 'wind_u_ms' and 'wind_v_ms', the wind towards the east and towards the north, one row
per case). Without a wind there is none. The rows of the density and the wind can also be per run instead of per
case, with 'case_run' giving the row of each case. The output gives, at every level, the distance flown along the
initial direction of motion and to its right ('along_m', 'cross_m', on the ground, from the hand-over point), besides
the speed, the flight path angle, the time and the ground distance.

Usage (in the OpenDarkflight environment, with the planets branch of opendf importable):

    python PlanetEntryDarkFlightODF.py cases.npz out.npz --mode k_matched --dh 10 --nproc 3

"""

from __future__ import print_function, division, absolute_import

import argparse
import math
import os
import shutil
import tempfile
import time

import numpy as np


# pi r^2 of a sphere of unit mass and density: pi r^2 = SPHERE_AREA_FACTOR (m/rho)^(2/3)
SPHERE_AREA_FACTOR = math.pi*(3.0/(4.0*math.pi))**(2.0/3.0)

# Arrays of the input file
CASE_KEYS = ('index', 'ht_areoid_m', 'vel_ms', 'path_angle_deg', 'mass_kg', 'k_metsim', 'density_kgm3')


def matchedDensity(k_metsim, gamma_odf, area_factor=SPHERE_AREA_FACTOR):
    """ Density of the sphere whose drag in OpenDarkflight equals MetSim's.

    OpenDarkflight decelerates a sphere by Gamma_odf (pi r^2/m) rho_air v^2, with pi r^2/m = area_factor
    rho^(-2/3) m^(-1/3); MetSim by K m^(-1/3) rho_air v^2. They are equal when rho = (Gamma_odf area_factor/K)^(3/2).

    Arguments:
        k_metsim: [float] MetSim's shape-density coefficient Gamma A rho^(-2/3) (m^2 kg^(-2/3)).
        gamma_odf: [float] OpenDarkflight's drag coefficient Gamma = Cd/2 at the hand-over.

    Keyword arguments:
        area_factor: [float] pi r^2 of the body for unit mass and density.

    Return:
        [float] Density (kg/m^3).

    """

    return (gamma_odf*area_factor/k_metsim)**1.5


def crossingStates(ht, vel, angle, levels):
    """ Speed and flight path angle where a falling track crosses each ground elevation, interpolated linearly in
    height between the integration points.

    Arguments:
        ht: [ndarray] Heights of the track (m), decreasing.
        vel: [ndarray] Speeds (m/s).
        angle: [ndarray] Flight path angles below the horizontal (deg).
        levels: [ndarray] Ground elevations (m).

    Return:
        (vel_cross, angle_cross): [ndarray] At each level, NaN where the track does not cross it.

    """

    ht = np.asarray(ht, dtype=np.float64)
    levels = np.asarray(levels, dtype=np.float64)
    vel_cross = np.full(len(levels), np.nan)
    angle_cross = np.full(len(levels), np.nan)

    if len(ht) < 2:
        return vel_cross, angle_cross

    # np.interp needs increasing abscissae
    ht_inc, vel_inc, ang_inc = ht[::-1], np.asarray(vel)[::-1], np.asarray(angle)[::-1]
    inside = (levels <= ht[0]) & (levels >= ht[-1])
    vel_cross[inside] = np.interp(levels[inside], ht_inc, vel_inc)
    angle_cross[inside] = np.interp(levels[inside], ht_inc, ang_inc)

    return vel_cross, angle_cross


def windSpeedDirection(wind_u, wind_v):
    """ Wind speed (m/s) and direction in the convention of OpenDarkflight's wind files: the direction the wind blows
    from, in degrees east of north (a wind towards the east, wind_u > 0, blows from 270 deg). """

    wind_u = np.asarray(wind_u, dtype=np.float64)
    wind_v = np.asarray(wind_v, dtype=np.float64)

    return np.hypot(wind_u, wind_v), np.degrees(np.arctan2(-wind_u, -wind_v))%360.0


def writeProfile(path, ht_areoid, rho, temp, molar_mass, gas_constant, wind_speed=None, wind_dir=None):
    """ Write an atmosphere profile in the OpenDarkflight 'supracenter' format (height above the areoid in m,
    temperature in deg C, wind speed in m/s, wind direction in deg, pressure in hPa), with the pressure that gives
    back exactly the density rho at the temperature temp (rho = p M/(R T)), and the wind given (speed and direction
    as from windSpeedDirection), none by default. """

    pressure_hpa = np.asarray(rho)*gas_constant*np.asarray(temp)/molar_mass/100.0
    n = len(pressure_hpa)
    speed = np.zeros(n) if wind_speed is None else np.asarray(wind_speed, dtype=np.float64)
    direction = np.zeros(n) if wind_dir is None else np.asarray(wind_dir, dtype=np.float64)
    with open(path, 'w') as f:
        for h, t, s, d, p in zip(ht_areoid, temp, speed, direction, pressure_hpa):
            f.write('{:10.1f} {:9.3f} {:7.3f} {:8.3f} {:.9e}\n'.format(h, t - 273.15, s, d, p))


def _template(path, end_ht_km):
    """ Minimal OpenDarkflight input file for a dark flight on Mars (the state is given per case). """

    with open(path, 'w') as f:
        f.write("[Planet]\nname = mars\n\n[Atmosphere]\nwinds_file = profile.txt\nwinds_type = supracenter\n"
            "extend_profile =\nextend_profile_type = wrf\nauto_extend_profile = False\n\n"
            "[Ejection]\nlat = 0.0\nlon = 0.0\nht = 10.0\nend_ht = {:.4f}\nvel = 2.5\naz = 90.0\nalt = 45.0\n"
            "ref_time =\nref_time_ds = 0.0\n\n[Meteorite]\nmass_min = 1.0\nmass_max = 1.0\ndensity = 2000\n"
            "shape = sphere\ndrag_model = dfn\nsphericity =\n\n[Deviating Fragments]\nv_perp = 0.0\n"
            "v_perp_sigma = 0.0\n\n[Monte Carlo]\nmc_enable = False\nmc_runs = 0\n\n[Debug]\ndebug = False\n"
            .format(end_ht_km))


def openDarkflightParameters(levels, work_dir):
    """ OpenDarkflight parameters of a dark flight on Mars down to just below the lowest ground elevation. """

    from opendf.Routines.InputParams import DarkflightParameters

    template = os.path.join(work_dir, 'params.txt')
    _template(template, (float(np.min(levels)) - 10.0)/1000)

    return DarkflightParameters(template)


def runCase(case, profile, levels, mode, dh, work_dir, params=None, wind=None):
    """ Dark flight of one case.

    Arguments:
        case: [dict] One row of the input (see CASE_KEYS), with the optional 'azimuth_deg'.
        profile: [tuple] (heights above the areoid in m, density in kg/m^3, temperature in K) of the run.
        levels: [ndarray] Ground elevations above the areoid (m).
        mode: [str] 'k_matched' or 'physical' (see the module description).
        dh: [float] Height step of the integration (m).
        work_dir: [str] Directory for the profile file of the case.

    Keyword arguments:
        params: [DarkflightParameters] From openDarkflightParameters(levels, ...); made here if None.
        wind: [tuple] (wind towards the east, wind towards the north) in m/s at the heights of the profile; no wind
            if None.

    Return:
        [dict] Speed and flight path angle at each level, flight time, ground distance and the distances along and
            to the right of the initial direction of motion from the hand-over to each level, the density used, and
            OpenDarkflight's drag coefficient and deceleration at the hand-over relative to MetSim's.

    """

    from opendf.Routines.Atmosphere import (WindMeasurements, AtmosphereModel, DragCoefficients, RO,
        planetAtmosphere, reynoldsNumber, knudsenNumber)
    from opendf.Routines.MeteoriteShapes import computeShapeFactor, volumeEquivalentDiameter
    from opendf.Routines.Engine import Meteoroid

    ht_atm, rho_atm, temp_atm = profile
    gas = planetAtmosphere('mars')
    prof_path = os.path.join(work_dir, 'profile.txt')
    wind_speed, wind_dir = (None, None) if wind is None else windSpeedDirection(*wind)
    writeProfile(prof_path, ht_atm, rho_atm, temp_atm, gas['molar_mass'], RO, wind_speed=wind_speed,
        wind_dir=wind_dir)

    if params is None:
        params = openDarkflightParameters(levels, work_dir)

    winds = WindMeasurements(prof_path, wind_data_file_type='supracenter', planet='mars')
    atm = AtmosphereModel(winds)

    h0, v0, mass = float(case['ht_areoid_m']), float(case['vel_ms']), float(case['mass_kg'])
    drag_model = DragCoefficients(model_type=params.drag_model, shape='sphere', sphericity=None)

    def _gammaOdf(density):
        radius, _, _ = computeShapeFactor(density, mass, shape='sphere')
        rho_a, c, temp = atm.model(h0)
        reynolds = reynoldsNumber(rho_a, v0, volumeEquivalentDiameter(radius, 'sphere'), temp, planet='mars')
        knudsen = knudsenNumber(v0/c, reynolds, planet='mars', temp=temp)
        return drag_model.computeDragCoeff(v0/c, reynolds=reynolds, knudsen=knudsen, vel=v0)

    # Density of the body: matched to MetSim's drag at the hand-over (the drag coefficient depends weakly on the
    #   density through the Reynolds number, so iterate), or the given one
    density = float(case['density_kgm3'])
    if mode == 'k_matched':
        for _ in range(20):
            density_new = matchedDensity(float(case['k_metsim']), _gammaOdf(density))
            converged = abs(density_new/density - 1) < 1e-9
            density = density_new
            if converged:
                break

    elif mode != 'physical':
        raise ValueError("Unknown mode '{:s}'".format(mode))

    gamma0 = _gammaOdf(density)
    decel_ratio = gamma0*SPHERE_AREA_FACTOR*density**(-2.0/3)/float(case['k_metsim'])

    azimuth = float(case.get('azimuth_deg', 90.0))
    lat0, lon0 = float(case.get('lat_deg', 0.0)), float(case.get('lon_deg', 0.0))
    met = Meteoroid(params, lat0, lon0, h0, v0, azimuth, float(case['path_angle_deg']), mass, density, 'sphere')
    met.integrate(atm, dh, False)

    ht = np.array(met.ht_data)
    vel_cross, angle_cross = crossingStates(ht, met.vel_data, met.alt_data, levels)
    time_cross, _ = crossingStates(ht, met.time_data, met.alt_data, levels)
    dist_cross, _ = crossingStates(ht, np.hypot(met.len_l_data, met.len_x_data), met.alt_data, levels)
    along_cross, _ = crossingStates(ht, met.len_l_data, met.alt_data, levels)
    right_cross, _ = crossingStates(ht, met.len_x_data, met.alt_data, levels)
    lat_cross, _ = crossingStates(ht, met.lat_data, met.alt_data, levels)
    lon_cross, _ = crossingStates(ht, met.lon_data, met.alt_data, levels)

    return {'vel_ms': vel_cross, 'angle_deg': angle_cross, 'time_s': time_cross, 'distance_m': dist_cross,
        'along_m': along_cross, 'cross_m': right_cross, 'lat_deg': lat_cross, 'lon_deg': lon_cross,
        'density_kgm3': density, 'gamma_odf0': gamma0, 'decel_ratio0': decel_ratio, 'n_steps': len(ht)}


def _runChunk(args):
    cases, profiles, winds, temp, ht_atm, levels, mode, dh = args
    work_dir = tempfile.mkdtemp(prefix='odf_case_')
    out = []
    try:
        params = openDarkflightParameters(levels, work_dir)
        for k in range(len(cases['index'])):
            case = {key: cases[key][k] for key in cases}
            wind = None if winds is None else (winds[0][k], winds[1][k])
            out.append(runCase(case, (ht_atm, 10**profiles[k], temp), levels, mode, dh, work_dir, params=params,
                wind=wind))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return out


def caseRows(data, a, b):
    """ Density profiles and winds (on the heights of the density profiles) of the cases a to b of an input (see the
    module description): (log10 density, (wind towards the east, towards the north) or None). """

    rows = data['case_run'][a:b] if 'case_run' in data else np.arange(a, b)
    log_rho = data['log10_rho'][rows]

    if 'wind_u_ms' not in data:
        return log_rho, None

    # The wind components are interpolated to the heights of the density profile (constant beyond their ends)
    ht_wind, ht_atm = data['wind_ht_areoid_m'], data['atm_ht_areoid_m']
    wind_u = np.array([np.interp(ht_atm, ht_wind, data['wind_u_ms'][r]) for r in rows])
    wind_v = np.array([np.interp(ht_atm, ht_wind, data['wind_v_ms'][r]) for r in rows])

    return log_rho, (wind_u, wind_v)


def runCases(cases_path, out_path, mode='k_matched', dh=10.0, nproc=3):
    """ Run every case of an input NPZ (see the module description) and save the results to out_path. """

    import multiprocessing

    with np.load(cases_path, allow_pickle=False) as npz:
        data = {key: npz[key] for key in npz.files}

    n = len(data['index'])
    levels = data['levels_areoid_m']
    keys = CASE_KEYS + tuple(key for key in ('azimuth_deg', 'lat_deg', 'lon_deg') if key in data)
    chunks = []
    bounds = np.linspace(0, n, max(1, min(n, 4*nproc)) + 1).astype(int)
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b > a:
            log_rho, winds = caseRows(data, a, b)
            chunks.append(({key: data[key][a:b] for key in keys}, log_rho, winds, data['temp_K'],
                data['atm_ht_areoid_m'], levels, mode, dh))

    t0 = time.time()
    if nproc > 1:
        with multiprocessing.get_context('spawn').Pool(nproc) as pool:
            results = [res for chunk in pool.map(_runChunk, chunks) for res in chunk]
    else:
        results = [res for chunk in map(_runChunk, chunks) for res in chunk]

    out = {'index': data['index'], 'levels_areoid_m': levels, 'mode': np.array(mode), 'dh_m': np.array(dh)}
    for key in ('vel_ms', 'angle_deg', 'time_s', 'distance_m', 'along_m', 'cross_m', 'lat_deg', 'lon_deg'):
        out[key] = np.array([res[key] for res in results])
    for key in ('density_kgm3', 'gamma_odf0', 'decel_ratio0', 'n_steps'):
        out[key] = np.array([res[key] for res in results])

    import opendf
    out['opendf_path'] = np.array(os.path.dirname(os.path.abspath(opendf.__file__)))
    np.savez_compressed(out_path, **out)
    print("Dark flight ({:s}): {:d} cases in {:.0f} s".format(mode, n, time.time() - t0))


if __name__ == '__main__':

    arg_parser = argparse.ArgumentParser(description="Dark flight of planet-entry cases with OpenDarkflight.")
    arg_parser.add_argument('cases', help="Input NPZ written by PlanetEntryDarkFlight.")
    arg_parser.add_argument('out', help="Output NPZ.")
    arg_parser.add_argument('--mode', default='k_matched', choices=('k_matched', 'physical'))
    arg_parser.add_argument('--dh', type=float, default=10.0, help="Height step (m).")
    arg_parser.add_argument('--nproc', type=int, default=3)
    args = arg_parser.parse_args()

    runCases(args.cases, args.out, mode=args.mode, dh=args.dh, nproc=args.nproc)
