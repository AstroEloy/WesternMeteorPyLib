""" Dark flight of many pieces at once with the integration of OpenDarkflight on Mars ported to C
(PlanetEntryDarkFlightCy): the same cases as PlanetEntryDarkFlightODF.runCases (a sphere with the 'dfn' drag, its
density matched to MetSim's drag at the hand-over or given, the density profile and the wind of every run), the same
outputs, without starting OpenDarkflight for every case. PlanetEntryClusters flies the thousands of dark grains of
a fit with grains of grams this way; OpenDarkflight itself flies the main fragment and the other fragments.

The atmosphere of every run is the one OpenDarkflight reads from the profile file of the runner (writeProfile: the
heights to 0.1 m, the temperatures to 1 mK, the wind speeds and directions to 1e-3, the pressure that gives the
density to 10 digits), and the integration, the drag, the gas, the gravity, the rotation and the ellipsoid follow the
source of opendf (AstroEloy/OpenDarkflight, feat-planets-mars, bdbc863) expression by expression. Not ported: other
shapes and drag models, the hydrostatic extension of the profile above its top (a case starting there is flagged in
'above_top' and not flown), the perturbations of the Monte Carlo of OpenDarkflight.

"""

from __future__ import print_function, division, absolute_import

import multiprocessing
import time

import numpy as np
import scipy.interpolate

from wmpl.Utils.CythonBuild import installPyximport
installPyximport()
from wmpl.MetSim.PlanetEntryDarkFlightCy import RunAtmosphere, flyCases, airDensity
from wmpl.MetSim.PlanetEntryDarkFlightODF import windSpeedDirection, caseRows


# Gas constant (J/mol/K) and molar mass of the gas of Mars (kg/mol) of OpenDarkflight, with which the runner writes
#   the pressure of its profile file
ODF_RO = 8.314472
ODF_MARS_MOLAR_MASS = 0.04334

# What the output says made the flights
FLIGHTS_SOURCE = 'PlanetEntryDarkFlightCy (OpenDarkflight feat-planets-mars bdbc863, ported)'



def odfAtmosphere(ht_atm, rho, temp, wind_u=None, wind_v=None):
    """ The atmosphere of a run as OpenDarkflight reads it from the profile file of the runner (writeProfile, then
    WindMeasurements.loadSupracenterData and interpolateData, and AtmosphereModel).

    Arguments:
        ht_atm: [ndarray] Heights of the profile above the areoid (m).
        rho: [ndarray] Air density (kg/m^3).
        temp: [ndarray] Temperature (K).

    Keyword arguments:
        wind_u, wind_v: [ndarray] Wind towards the east and towards the north (m/s) at the heights of the profile;
            no wind if None.

    Return:
        [RunAtmosphere]

    """

    n = len(ht_atm)
    pressure_hpa = np.asarray(rho)*ODF_RO*np.asarray(temp)/ODF_MARS_MOLAR_MASS/100.0
    if wind_u is None:
        speed, direction = np.zeros(n), np.zeros(n)
    else:
        speed, direction = windSpeedDirection(wind_u, wind_v)

    # The lines of the file, read back
    height, temperature, wind_speed, wind_dir, pressure = [], [], [], [], []
    for h, t, s, d, p in zip(ht_atm, temp, speed, direction, pressure_hpa):
        fields = '{:10.1f} {:9.3f} {:7.3f} {:8.3f} {:.9e}'.format(h, t - 273.15, s, d, p).split()
        height.append(float(fields[0]))
        temperature.append(float(fields[1]) + 273.15)
        wind_speed.append(float(fields[2]))
        wind_dir.append(float(fields[3]))
        pressure.append(float(fields[4]))
    density = [airDensity(p, t) for p, t in zip(pressure, temperature)]

    # Sorted by height, the wind as components interpolated with PCHIP
    height, index = np.unique(height, return_index=True)
    temperature = np.array(temperature)[index]
    wind_speed = np.array(wind_speed)[index]
    wind_dir = np.array(wind_dir)[index]
    density = np.array(density)[index]
    merid = wind_speed*np.sin(np.radians(wind_dir))
    zonal = wind_speed*np.cos(np.radians(wind_dir))
    merid_c = scipy.interpolate.PchipInterpolator(height, merid).c
    zonal_c = scipy.interpolate.PchipInterpolator(height, zonal).c

    return RunAtmosphere(height, np.log(density), temperature, density[0], temperature[0], merid_c, zonal_c)


# Arrays of the input with one value per case, and of the output with one row per case
CASE_ARRAYS = ('index', 'ht_areoid_m', 'vel_ms', 'path_angle_deg', 'mass_kg', 'k_metsim', 'density_kgm3',
    'azimuth_deg', 'lat_deg', 'lon_deg', 'case_run', 'piece_run', 'piece_row', 'kick_offset_m', 'kick_tilt_rad')
OUTPUT_ARRAYS = ('vel_ms', 'angle_deg', 'time_s', 'distance_m', 'along_m', 'cross_m', 'lat_deg', 'lon_deg',
    'density_kgm3', 'gamma_odf0', 'decel_ratio0', 'n_steps', 'above_top', 'climbing')


def _flyChunk(args):
    cases, mode, dh = args
    return flyCasesFast(cases, mode=mode, dh=dh, nproc=1)


def flyCasesFast(cases, mode='k_matched', dh=10.0, nproc=1):
    """ Fly the cases of an input of PlanetEntryDarkFlightODF (the arrays of its NPZ, see its module description).

    Keyword arguments:
        mode: [str] 'k_matched' or 'physical' (see PlanetEntryDarkFlightODF).
        dh: [float] Height step of the integration (m).
        nproc: [int] Processes (the cases are split into blocks, the results joined in their order).

    Return:
        [dict] As the output NPZ of PlanetEntryDarkFlightODF.runCases, with 'above_top' (cases starting above the top
            of the profile, not flown), 'climbing' (cases climbing at the start, not flown) and the time taken
            ('seconds').

    """

    if mode not in ('k_matched', 'physical'):
        raise ValueError("Unknown mode '{:s}'".format(mode))

    t0 = time.time()
    n = len(cases['index'])

    # In blocks, in several processes
    if (nproc > 1) and (n > 200):
        bounds = np.linspace(0, n, min(n, 4*nproc) + 1).astype(int)
        chunks = [({key: (np.asarray(val)[a:b] if key in CASE_ARRAYS else val) for key, val in cases.items()},
            mode, dh) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
        with multiprocessing.get_context('spawn').Pool(nproc) as pool:
            parts = pool.map(_flyChunk, chunks)
        out = {key: np.concatenate([part[key] for part in parts]) for key in OUTPUT_ARRAYS}
        out.update({'index': np.asarray(cases['index']), 'levels_areoid_m': parts[0]['levels_areoid_m'],
            'mode': np.array(mode), 'dh_m': np.array(dh), 'opendf_path': np.array(FLIGHTS_SOURCE),
            'seconds': time.time() - t0})
        return out
    levels = np.asarray(cases['levels_areoid_m'], dtype=np.float64)

    # The atmospheres of the runs (or of the cases, without 'case_run')
    rows = np.asarray(cases['case_run'], dtype=np.int64) if 'case_run' in cases else np.arange(n, dtype=np.int64)
    used = np.unique(rows)
    data = dict(cases)
    data['case_run'] = used
    log_rho, winds = caseRows(data, 0, len(used))
    atmospheres = [None]*(int(used.max()) + 1 if len(used) else 0)
    for k, r in enumerate(used):
        wind_u, wind_v = (None, None) if winds is None else (winds[0][k], winds[1][k])
        atmospheres[int(r)] = odfAtmosphere(cases['atm_ht_areoid_m'], 10**log_rho[k], cases['temp_K'], wind_u,
            wind_v)

    # The end of the integration, as the input file of the runner gives it (km to 4 decimals)
    end_ht = 1000*float('{:.4f}'.format((float(np.min(levels)) - 10.0)/1000))

    def _col(key, default):
        if key in cases:
            return np.ascontiguousarray(cases[key], dtype=np.float64)
        return np.full(n, default, dtype=np.float64)

    out = flyCases(atmospheres, rows, _col('ht_areoid_m', np.nan), _col('vel_ms', np.nan),
        _col('path_angle_deg', np.nan), _col('mass_kg', np.nan), _col('k_metsim', np.nan),
        _col('density_kgm3', np.nan), _col('azimuth_deg', 90.0), _col('lat_deg', 0.0), _col('lon_deg', 0.0), levels,
        end_ht, float(abs(dh)), mode == 'k_matched')

    out.update({'index': np.asarray(cases['index']), 'levels_areoid_m': levels, 'mode': np.array(mode),
        'dh_m': np.array(dh), 'opendf_path': np.array(FLIGHTS_SOURCE), 'seconds': time.time() - t0})

    return out
