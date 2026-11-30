""" Point and vertical profile queries to the Mars Climate Database (MCD) web interface.

The web interface (LMD/IPSL, https://www-mars.lmd.jussieu.fr/mcd_python/) returns one point per request, so a
profile is a sequence of requests. They are sent one at a time with a pause in between, to keep the load on the
server low. Every profile is saved with its provenance (MCD version, scenario, location, height reference, date).

Local time: the point values are at a local true solar time at the point (0 h by default). The web interface's
diurnal averaging only applies to its 2D maps: requested for a point (averaging=loct, as in earlier versions of
this module and in the MCD 6.1 profile of Vovk et al. 2026), it returns the value at the local time given, 0 h,
not a diurnal mean. A diurnal mean needs profiles at several local times.

Heights: zkey = 2 is the height above the areoid (MOLA zero datum), zkey = 3 the height above the local surface.
Below the local surface the MCD returns no value (NaN). The dust storm scenarios (4-6) are only defined in the
dust storm season, Ls 180-360; outside it the interface refuses the request (queryPoint raises ValueError).

References:
    Forget, F., et al. (1999). Improved general circulation models of the Martian atmosphere from the surface to
    above 80 km. Journal of Geophysical Research: Planets, 104(E10), 24155-24175.

    Millour, E., et al. The Mars Climate Database (version 6).

"""

from __future__ import print_function, division, absolute_import

import csv
import datetime
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request


MCD_URL = 'https://www-mars.lmd.jussieu.fr/mcd_python/cgi-bin/mcdcgi.py'

# Dust/EUV scenarios of the web interface
SCENARIOS = {
    1: 'climatology ave solar',
    2: 'climatology min solar',
    3: 'climatology max solar',
    4: 'dust storm min solar',
    5: 'dust storm ave solar',
    6: 'dust storm max solar',
    7: 'warm (dusty, max solar)',
    8: 'cold (low dust, min solar)',
    }

# Height references of the web interface
ZKEYS = {
    1: 'm from Mars center',
    2: 'm above the areoid (MOLA zero datum)',
    3: 'm above the local surface',
    4: 'Pa (pressure level)',
    5: 'm above 3396 km from Mars center',
    }

# Variables parsed from the point output (u: wind towards the east, v: wind towards the north)
VARIABLES = {
    'rho': 'Density (kg/m3)',
    't': 'Temperature (K)',
    'p': 'Pressure (Pa)',
    'u': 'W-E wind component (m/s)',
    'v': 'S-N wind component (m/s)',
    }

# Columns of the saved profiles
CSV_COLUMNS = {'rho': 'rho_kg_m3', 't': 'T_K', 'p': 'p_Pa', 'u': 'u_m_s', 'v': 'v_m_s'}


def queryPoint(lat, lon, alt, zkey=2, ls=160.3, scenario=1, variables=('rho', 't', 'p'), local_time=0.0,
    timeout=180):
    """ One MCD point at a given local time (see the module description: the web interface does not average
    point values over the local times).

    Arguments:
        lat: [float] Latitude (deg, +N).
        lon: [float] Longitude (deg, +E).
        alt: [float] Height in the reference given by zkey.

    Keyword arguments:
        zkey: [int] Height reference (see ZKEYS).
        ls: [float] Solar longitude (deg).
        scenario: [int] Dust/EUV scenario (see SCENARIOS).
        variables: [tuple] Up to four of the keys of VARIABLES.
        local_time: [float] Local true solar time at the point (h).
        timeout: [float] Request timeout (s).

    Return:
        [dict] The variables (NaN if the MCD gives no value, e.g. below the surface) and 'mcd_version'.

    """

    var_slots = list(variables) + ['none']*(4 - len(variables))

    params = {
        'var1': var_slots[0], 'var2': var_slots[1], 'var3': var_slots[2], 'var4': var_slots[3],
        'datekeyhtml': 1, 'ls': ls, 'localtime': float(local_time), 'year': 2025, 'month': 10, 'day': 24, 'hours': 18,
        'minutes': 41, 'seconds': 6, 'julian': 2460973.278541667, 'martianyear': 38, 'sol': 337,
        'latitude': lat, 'longitude': lon, 'altitude': alt, 'zkey': zkey, 'spacecraft': 'equator',
        'isfixedlt': 'on', 'dust': scenario, 'hrkey': 1,
        'averaging': 'off', 'dpi': 80, 'islog': 'off',
        'colorm': 'jet', 'minval': '', 'maxval': '', 'proj': 'cyl', 'palt': '', 'plon': '', 'plat': '',
        'trans': '', 'iswind': 'off', 'latpoint': '', 'lonpoint': '',
        }

    url = MCD_URL + '?' + urllib.parse.urlencode(params)

    # Retry with an increasing wait if the server refuses or drops the connection
    for wait in (10, 30, 90, None):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                text = response.read().decode('utf-8', errors='replace')
            break
        except (urllib.error.URLError, OSError):
            if wait is None:
                raise
            time.sleep(wait)

    # The interface answers some invalid requests with a message instead of values (e.g. a dust storm scenario
    #   outside the dust storm season, Ls 180-360)
    if 'must be within' in text:
        message = re.sub(r'<[^>]*>', ' ', text)
        message = message[message.find('When'):][:200] if 'When' in message else 'invalid request'
        raise ValueError("MCD web interface: " + ' '.join(message.split()))

    out = {}
    for var in variables:
        match = re.search(re.escape(VARIABLES[var]) + r'\s*\.+\s*([-+0-9.eEnaN]+)', text)
        try:
            out[var] = float(match.group(1)) if match else math.nan
        except ValueError:
            out[var] = math.nan

    version = re.search(r'(MCD_v[0-9.]+)', text)
    out['mcd_version'] = version.group(1) if version else None

    return out


def queryProfile(lat, lon, alts, zkey=2, ls=160.3, scenario=1, variables=('rho', 't', 'p'), local_time=0.0,
    pause=0.5, verbose=True):
    """ A vertical profile, one point per request.

    Arguments:
        lat, lon: [float] Location (deg).
        alts: [list] Heights in the reference given by zkey.

    Keyword arguments:
        zkey, ls, scenario, variables, local_time: see queryPoint.
        pause: [float] Pause between requests (s).
        verbose: [bool] Print progress.

    Return:
        [list of dict] One entry per height, with 'alt' and the variables.

    """

    rows = []
    for i, alt in enumerate(alts):

        point = queryPoint(lat, lon, alt, zkey=zkey, ls=ls, scenario=scenario, variables=variables,
            local_time=local_time)
        point['alt'] = alt
        rows.append(point)

        if verbose:
            print("  MCD {:3d}/{:d}: {:9.1f} m  {:s}".format(i + 1, len(alts), alt,
                "  ".join("{:s}={:.5g}".format(v, point[v]) for v in variables)))

        time.sleep(pause)

    return rows


def saveProfileCsv(file_path, rows, lat, lon, zkey=2, ls=160.3, scenario=1, variables=('rho', 't', 'p'),
    local_time=0.0):
    """ Save a profile to CSV (height in m, density in kg/m^3, temperature in K, pressure in Pa, wind components in
    m/s; see CSV_COLUMNS), with the provenance as '#' comment lines. Points without a value (below the surface) are
    left out. """

    names = CSV_COLUMNS
    version = next((row['mcd_version'] for row in rows if row.get('mcd_version')), 'unknown')

    with open(file_path, 'w', newline='') as f:

        f.write("# Mars Climate Database web interface ({:s}), (c) LMD/OU/IAA/ESA/CNES\n".format(version))
        f.write("# Scenario: {:s}; Ls {:.1f} deg; local time {:.1f} h (true solar time at the point)\n".format(
            SCENARIOS[scenario], ls, local_time))
        f.write("# Location: {:.3f} N, {:.3f} E; heights: {:s}\n".format(lat, lon, ZKEYS[zkey]))
        f.write("# Retrieved: {:s}\n".format(datetime.datetime.now(datetime.timezone.utc).isoformat()))

        writer = csv.writer(f)
        writer.writerow(['alt_m'] + [names[v] for v in variables])
        for row in rows:
            if all(math.isfinite(row[v]) for v in variables):
                writer.writerow([row['alt']] + ['{:.6e}'.format(row[v]) for v in variables])
