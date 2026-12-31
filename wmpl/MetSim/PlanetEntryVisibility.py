""" How a fireball re-simulated on another planet (PlanetEntry) would look to cameras on the ground and in orbit,
compared with the same fireball on Earth.

Geometry: the fireball follows the straight track of the simulation (MetSimErosion's heightCurvature) and its light
comes from the brightest fragment, with the total absolute magnitude of the run (at 100 km). The apparent magnitude
for an observer at range r is M + 5 log10(r/100 km) plus the extinction between the observer and the fireball.

Extinction: a layer with an exponential scale height H and a zenith extinction k (mag) at the surface; along the
line of sight to a fireball at height h and elevation el, the extinction is k (1 - exp(-h/H))/sin(el) (plane
parallel, used above a minimum elevation). On Mars the extinction is the dust: k = 1.086 tau, tau the visible dust
optical depth (about 0.3-0.6 in the clear season, about 1 in the dusty season, 3 and more in a global dust storm),
H = 11 km. On Earth k = 0.25 mag (V band, a clear low-altitude site), H = 8 km. From orbit, the extinction is the
dust above the fireball, k exp(-h/H) at nadir.

Outputs, for the nominal run and a subset of the Monte Carlo runs (PlanetEntryMonteCarlo):
    - peak apparent magnitude for ground observers vs their distance from the point under the peak brightness;
    - detection area of a ground camera: the ground area from which the peak brightness is seen above a minimum
      elevation and brighter than the camera's limiting magnitude;
    - peak apparent magnitude, duration and angular speed seen from orbit, vs the distance, with examples of the
      orbits of current and proposed spacecraft.

The luminous efficiency is calibrated in air. In a CO2 atmosphere the atmospheric emission lines differ (no N2/O
lines), while the metal lines of the meteoroid vapour, which dominate, do not. A change of the luminous efficiency
by a factor 2.5 changes all magnitudes by 1 mag: the detection area curves shift by 1 mag in limiting magnitude.

Usage example (after the Monte Carlo):

    python -m wmpl.MetSim.PlanetEntryVisibility winchcombe/20210228_215416_sim_fit_latest.json \\
        --pickle winchcombe/20210228_215416_trajectory.pickle --mc winchcombe/mars_entry/monte_carlo \\
        --figures winchcombe/mars_entry/figures

"""

from __future__ import print_function, division, absolute_import

import argparse
import csv
import math
import multiprocessing
import os
import warnings

import numpy as np

from wmpl.MetSim.PlanetEntry import setupStudy, planetConstants, buildPlanetConstants, runSim, movableText
from wmpl.MetSim.PlanetEntry import HT_BEG_HELP, htBeg
from wmpl.MetSim.PlanetEntryMonteCarlo import MarsAtmosphereModel, loadMonteCarlo, loadAtmosphereSources, \
    terrainLevels


# Extinction (zenith extinction in mag per unit tau or per airmass, scale height in m)
MARS_DUST_SCALE_HEIGHT = 11e3
EARTH_EXTINCTION_K = 0.25
EARTH_EXTINCTION_SCALE_HEIGHT = 8e3

# Dust optical depths of the scenarios
DUST_TAUS = (0.3, 1.0, 3.0)

# Minimum elevation of the fireball seen from the ground (deg)
MIN_ELEVATION_DEG = 10.0

# Camera limiting magnitudes of the detection area curves
M_LIMS = np.arange(-8.0, 6.01, 0.5)

# Spacecraft altitudes of the orbital vantage points (km): (label, min, max)
ORBIT_CLASSES = [
    ('Low orbit (MRO, TGO, MAVEN periapsis)', 250.0, 400.0),
    ('MAVEN and Mars Express apoapsis', 6000.0, 10000.0),
    ('Areostationary (proposed monitors, relays)', 17000.0, 17000.0),
    ('Emirates Mars Mission (Hope)', 20000.0, 43000.0),
    ]


### GEOMETRY ###

def lightSource(results, m_cut=10.0, max_points=400):
    """ Time (s), length along the track (m), height (m) and absolute magnitude of the light source (the brightest
    fragment), for the steps brighter than m_cut, subsampled to at most max_points (keeping the peak). """

    time_arr = np.asarray(results.time_arr, dtype=np.float64)
    length = np.asarray(results.brightest_length_arr, dtype=np.float64)
    height = np.asarray(results.brightest_height_arr, dtype=np.float64)
    mag = np.asarray(results.abs_magnitude, dtype=np.float64)

    ok = np.isfinite(length) & np.isfinite(height) & np.isfinite(mag) & (mag <= m_cut)
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return None

    step = max(1, int(math.ceil(len(idx)/max_points)))
    keep = np.unique(np.r_[idx[::step], idx[np.argmin(mag[idx])]])

    return {'time': time_arr[keep], 'length': length[keep], 'height': height[keep], 'mag': mag[keep],
        'dt': float(results.const.dt), 'time_all': time_arr[ok], 'mag_all': mag[ok], 'height_all': height[ok]}


def trackPoints(length, h_init, zenith, radius):
    """ Positions (m, planet-centred) along the straight track: the start is on the +z axis and the track heads
    towards +x. """

    start = np.array([0.0, 0.0, radius + h_init])
    direction = np.array([math.sin(zenith), 0.0, -math.cos(zenith)])

    return start[None, :] + np.asarray(length)[:, None]*direction[None, :]


def groundObservers(radius, center, s_max=700e3, ds=2.5e3, n_phi=72):
    """ Observers on the surface on a polar grid of great-circle distances s around the point under 'center' (a
    planet-centred position), with the area each one stands for.

    Return:
        (positions, area, s, phi): [ndarray (n, 3)] positions (m), [ndarray] areas (m^2), [ndarray] distances (m)
            and azimuths (rad, 0 along the track).

    """

    u0 = center/np.linalg.norm(center)
    e_along = np.array([1.0, 0.0, 0.0]) - np.dot([1.0, 0.0, 0.0], u0)*u0
    e_along /= np.linalg.norm(e_along)
    e_cross = np.cross(u0, e_along)

    s = np.arange(0.5*ds, s_max, ds)
    phi = (np.arange(n_phi) + 0.5)*2*np.pi/n_phi
    s_g, phi_g = np.meshgrid(s, phi, indexing='ij')
    s_g = s_g.ravel()
    phi_g = phi_g.ravel()

    ang = s_g/radius
    dirs = np.cos(ang)[:, None]*u0[None, :] + np.sin(ang)[:, None]*(np.cos(phi_g)[:, None]*e_along[None, :]
        + np.sin(phi_g)[:, None]*e_cross[None, :])

    area = radius**2*np.sin(ang)*(ds/radius)*(2*np.pi/n_phi)

    return radius*dirs, area, s_g, phi_g


def peakApparentMagnitude(points, heights, mags, observers, radius, k_zeniths, scale_height,
    min_elevation_deg=MIN_ELEVATION_DEG, chunk=4000):
    """ Brightest apparent magnitude seen by every observer (inf if the fireball is never above the minimum
    elevation), for several zenith extinctions.

    Arguments:
        points: [ndarray (n_t, 3)] Light source positions (m).
        heights, mags: [ndarray (n_t,)] Heights (m) and absolute magnitudes.
        observers: [ndarray (n_o, 3)] Observer positions (m, on the surface).
        radius: [float] Planet radius (m).
        k_zeniths: [list] Zenith extinctions (mag).
        scale_height: [float] Scale height of the extinction (m).

    Return:
        [ndarray (n_k, n_o)]

    """

    sin_min = math.sin(math.radians(min_elevation_deg))
    column = 1 - np.exp(-np.maximum(heights, 0)/scale_height)
    out = np.full((len(k_zeniths), len(observers)), np.inf)

    for i0 in range(0, len(observers), chunk):
        obs = observers[i0:i0 + chunk]
        up = obs/radius
        vec = points[None, :, :] - obs[:, None, :]
        rng = np.linalg.norm(vec, axis=2)
        sin_el = np.einsum('otk,ok->ot', vec, up)/rng
        visible = sin_el >= sin_min
        base = mags[None, :] + 5*np.log10(rng/1e5)
        airmass = column[None, :]/np.maximum(sin_el, sin_min)
        for j, k in enumerate(k_zeniths):
            m = np.where(visible, base + k*airmass, np.inf)
            out[j, i0:i0 + chunk] = np.min(m, axis=1)

    return out


def detectionArea(peak_mag, area, m_lims=M_LIMS):
    """ Ground area (km^2) from which the fireball is seen brighter than each limiting magnitude. """

    return np.array([np.sum(area[peak_mag <= m])/1e6 for m in m_lims])


def orbitalView(source, zenith_local_deg, velocity, distance_km, k_zenith, scale_height, m_lims=(2.0, 4.0),
    ground=0.0):
    """ Peak apparent magnitude, duration brighter than the limiting magnitudes, and angular speed at the peak,
    seen from a spacecraft at the given distance from the fireball (nadir view), while the fireball is above the
    ground.

    Arguments:
        source: [dict] From lightSource.
        zenith_local_deg: [float] Zenith angle of the track at the peak (deg).
        velocity: [float] Speed at the peak (m/s).
        distance_km: [float] Distance from the spacecraft to the surface point under the fireball (km).

    Keyword arguments:
        m_lims: [tuple] Limiting magnitudes of the durations.
        ground: [float] Height of the ground (m), the mean surface by default: the flight below it is not seen.

    """

    above = source['height_all'] >= ground
    height = source['height_all'][above]
    rng = distance_km*1000 - height
    m_app = source['mag_all'][above] + 5*np.log10(rng/1e5) + k_zenith*np.exp(-np.maximum(height, 0)/scale_height)
    k_peak = int(np.argmin(m_app))

    out = {'peak_apparent_mag': float(m_app[k_peak])}
    for m_lim in m_lims:
        out['duration_brighter_than_{:+.0f}_s'.format(m_lim)] = float(np.sum(m_app <= m_lim)*source['dt'])
    out['angular_speed_deg_s'] = float(math.degrees(velocity*math.sin(math.radians(zenith_local_deg))
        /rng[k_peak]))

    return out

### ###



### RUNS ###

def runVisibility(results, h_init, zenith, radius, k_zeniths, scale_height, profile=False):
    """ Detection areas (km^2, per zenith extinction and limiting magnitude) of a run, and optionally the peak
    apparent magnitude vs the cross-track distance from the point under the peak. """

    source = lightSource(results)
    if source is None:
        return {'areas': np.zeros((len(k_zeniths), len(M_LIMS)))}

    points = trackPoints(source['length'], h_init, zenith, radius)
    k_peak = int(np.argmin(source['mag']))

    # Observers as far from the point under the peak as any light source can be seen above the minimum elevation
    #   (at least the default 700 km, with 50 km to spare): the distance along the ground to the point under each
    #   source, plus the distance at which a source at its height is at the minimum elevation
    elev = math.radians(MIN_ELEVATION_DEG)
    r_points = np.linalg.norm(points, axis=1)
    u_peak = points[k_peak]/r_points[k_peak]
    ang_under = np.arccos(np.clip(points @ u_peak/r_points, -1.0, 1.0))
    ang_seen = np.arccos(np.clip(radius*math.cos(elev)/r_points, -1.0, 1.0)) - elev
    s_max = max(700e3, radius*float(np.max(ang_under + np.maximum(ang_seen, 0.0))) + 50e3)

    observers, area, s, phi = groundObservers(radius, points[k_peak], s_max=s_max)

    peak = peakApparentMagnitude(points, source['height'], source['mag'], observers, radius, k_zeniths,
        scale_height)
    out = {'areas': np.array([detectionArea(p, area) for p in peak]), 'source': source}

    if profile:

        # Cross-track profile: the observers closest to either side of the track, the brighter of the two sides
        n_phi = len(np.unique(phi))
        side = np.argmin(np.abs(np.unique(phi) - np.pi/2)), np.argmin(np.abs(np.unique(phi) - 3*np.pi/2))
        s_u = np.unique(s)
        prof = peak.reshape(len(k_zeniths), len(s_u), n_phi)
        out['profile_s_km'] = s_u/1000
        out['profile_mag'] = np.minimum(prof[:, :, side[0]], prof[:, :, side[1]])

    return out


_WORKER = {}

def _initWorker(json_path, pickle_path, atm_ht, levels, ht_beg=None):
    warnings.filterwarnings('ignore')
    _WORKER['study'] = setupStudy(json_path, pickle_path, ht_beg=ht_beg)
    _WORKER['atm_ht'] = atm_ht
    _WORKER['levels'] = levels


def _runTask(task):

    study = _WORKER['study']
    const = buildPlanetConstants(study.const_earth, study.results_earth, study.planet, study.dens_co,
        task['h_init'], task['v_init'], task['zenith'], atm_table=(_WORKER['atm_ht'], 10**task['log_rho']),
        h_kill=float(_WORKER['levels'][-1]))

    with np.errstate(all='ignore'):
        results = runSim(const)
        vis = runVisibility(results, task['h_init'], task['zenith'], study.planet['radius'],
            [1.086*tau for tau in DUST_TAUS], MARS_DUST_SCALE_HEIGHT)

    return task['index'], vis['areas']


def monteCarloAreas(study, mc_dir, n_sub, seed=1, n_workers=None):
    """ Detection areas for a random subset of the climatology Monte Carlo runs, rerun from their saved inputs.

    Return:
        [ndarray (n_sub, n_tau, n_mlim)] areas (km^2), [ndarray] indices of the runs.

    """

    data = loadMonteCarlo(os.path.join(mc_dir, 'mc_climatology.npz'))
    src = loadAtmosphereSources(mc_dir)

    levels, _ = terrainLevels(study.terrain['hypsometry'])
    atm_model = MarsAtmosphereModel(study.planet, [tuple(x) for x in src['seasons']],
        [tuple(x) for x in src['local_times']], levels[-1] - 500.0, src['season_local_time_h'],
        latitude_seasons=src['latitude_seasons'])

    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(data['ls']), size=min(n_sub, len(data['ls'])), replace=False))

    tasks = []
    for k, i in enumerate(idx):
        log_rho = atm_model.logDensity(float(data['ls'][i]), float(data['local_time_h'][i]),
            latitude=float(data['latitude_deg'][i]))
        tasks.append({'index': k, 'h_init': float(data['h_init_km'][i])*1000,
            'v_init': float(data['v_init_kms'][i])*1000, 'zenith': math.radians(float(data['zenith_deg'][i])),
            'log_rho': log_rho})

    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 2) - 2)

    areas = np.zeros((len(idx), len(DUST_TAUS), len(M_LIMS)))
    ctx = multiprocessing.get_context('spawn')
    with ctx.Pool(n_workers, initializer=_initWorker,
        initargs=(study.json_path, study.pickle_path, atm_model.ht, levels, study.ht_beg)) as pool:
        for k, a in pool.imap_unordered(_runTask, tasks, chunksize=2):
            areas[k] = a

    return areas, idx, data

### ###



### FIGURE ###

def makeVisibilityFigure(study, out_dir, mc_dir=None, n_sub=300, n_workers=None):
    """ Figure 16 and table 8. """

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from wmpl.MetSim.PlanetEntryFigures import _setStyle, _panelLabel, _save, COLOR_EARTH, COLOR_PLANET, \
        COLOR_OBS, COLOR_MUTED

    _setStyle()
    os.makedirs(out_dir, exist_ok=True)
    planet = study.planet['name']
    radius = study.planet['radius']
    tau_styles = ['-', '--', '-.']

    # Nominal planet run and Earth run
    with np.errstate(all='ignore'):
        const_p = planetConstants(study)
        res_p = runSim(const_p)
        res_e = study.results_earth
        const_e = study.const_earth

        vis_p = runVisibility(res_p, const_p.h_init, const_p.zenith_angle, radius,
            [1.086*tau for tau in DUST_TAUS], MARS_DUST_SCALE_HEIGHT, profile=True)
        vis_e = runVisibility(res_e, const_e.h_init, const_e.zenith_angle, const_e.r_earth, [EARTH_EXTINCTION_K],
            EARTH_EXTINCTION_SCALE_HEIGHT, profile=True)

    mc_areas = None
    if mc_dir is not None:
        mc_areas, mc_idx, data = monteCarloAreas(study, mc_dir, n_sub, n_workers=n_workers)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # a) Peak apparent magnitude vs the ground distance from the point under the peak (across the track)
    ax = axes[0]
    for j, tau in enumerate(DUST_TAUS):
        m = vis_p['profile_mag'][j]
        ax.plot(vis_p['profile_s_km'][np.isfinite(m)], m[np.isfinite(m)], color=COLOR_PLANET,
            linestyle=tau_styles[j], linewidth=1.6, label='{:s} nominal, dust optical depth {:g}'.format(planet,
            tau))
    m = vis_e['profile_mag'][0]
    ax.plot(vis_e['profile_s_km'][np.isfinite(m)], m[np.isfinite(m)], color=COLOR_EARTH, linewidth=1.6,
        label='Earth')
    ax.invert_yaxis()
    ax.set_xlim(0, 700)
    ax.set_xlabel('Ground distance from the point under the peak,\nacross the track (km)')
    ax.set_ylabel('Peak apparent magnitude')
    ax.legend(loc='center right')
    ax.text(0.98, 0.98, 'Fireball above {:.0f} deg elevation'.format(MIN_ELEVATION_DEG), transform=ax.transAxes,
        ha='right', va='top', fontsize=8, color=COLOR_OBS)
    _panelLabel(ax, 'a')

    # b) Detection area of a ground camera vs its limiting magnitude
    ax = axes[1]
    for j, tau in enumerate(DUST_TAUS):
        if mc_areas is not None:
            p16, p50, p84 = np.percentile(mc_areas[:, j, :], [16, 50, 84], axis=0)
            ax.fill_between(M_LIMS, np.maximum(p16, 1), np.maximum(p84, 1), color=COLOR_PLANET, alpha=0.12,
                linewidth=0)
            ax.plot(M_LIMS, np.where(p50 > 0, p50, np.nan), color=COLOR_PLANET, linestyle=tau_styles[j],
                linewidth=1.6, label='{:s} Monte Carlo median (16-84%),\ndust optical depth {:g}'.format(planet,
                tau))
        else:
            a = vis_p['areas'][j]
            ax.plot(M_LIMS, np.where(a > 0, a, np.nan), color=COLOR_PLANET, linestyle=tau_styles[j], linewidth=1.6,
                label='{:s}, dust optical depth {:g}'.format(planet, tau))
    a = vis_e['areas'][0]
    ax.plot(M_LIMS, np.where(a > 0, a, np.nan), color=COLOR_EARTH, linewidth=1.6, label='Earth')
    ax.set_yscale('log')
    ax.yaxis.set_minor_formatter(matplotlib.ticker.LogFormatterSciNotation(labelOnlyBase=False,
        minor_thresholds=(2, 0.5)))
    ax.set_xlabel('Camera limiting magnitude')
    ax.set_ylabel('Detection area (km$^2$)')
    ax.legend(loc='upper left')
    low, high = ax.get_ylim()
    area = max(2e3, low*(high/low)**0.05)
    ax.annotate('', xy=(M_LIMS[-1] - 1.0, area), xytext=(M_LIMS[-1], area),
        arrowprops=dict(arrowstyle='<->', color=COLOR_OBS, linewidth=0.8))
    ax.text(M_LIMS[-1] - 0.5, 1.2*area, 'luminous efficiency\nx2.5', ha='center', va='bottom', fontsize=7.5,
        color=COLOR_OBS)
    _panelLabel(ax, 'b')

    # c) From orbit: peak apparent magnitude vs the distance
    ax = axes[2]
    dist = np.logspace(np.log10(200), np.log10(50000), 120)

    def _orbitPeak(peak_mag, peak_ht_km, k_zenith, scale_height):
        return peak_mag + 5*np.log10((dist - peak_ht_km)/100) + k_zenith*math.exp(-peak_ht_km*1000/scale_height)

    if mc_areas is not None:
        mags = np.array([_orbitPeak(m, h, 1.086*DUST_TAUS[1], MARS_DUST_SCALE_HEIGHT) for m, h in
            zip(data['peak_abs_mag'], data['peak_ht_km'])])
        p16, p50, p84 = np.percentile(mags, [16, 50, 84], axis=0)
        ax.fill_between(dist, p16, p84, color=COLOR_PLANET, alpha=0.18, linewidth=0,
            label=planet + ' Monte Carlo, 16-84%')
        ax.plot(dist, p50, color=COLOR_PLANET, linestyle='--', linewidth=1.2, label=planet + ' Monte Carlo, median')
    src_p = vis_p['source']
    kp = int(np.argmin(src_p['mag']))
    ax.plot(dist, _orbitPeak(src_p['mag'][kp], src_p['height'][kp]/1000, 1.086*DUST_TAUS[1],
        MARS_DUST_SCALE_HEIGHT), color=COLOR_PLANET, linewidth=1.8, label=planet + ' nominal')
    src_e = vis_e['source']
    ke = int(np.argmin(src_e['mag']))
    ax.plot(dist, _orbitPeak(src_e['mag'][ke], src_e['height'][ke]/1000, EARTH_EXTINCTION_K,
        EARTH_EXTINCTION_SCALE_HEIGHT), color=COLOR_EARTH, linewidth=1.6, label='Earth')

    # The orbit classes: a band, or a line labelled at its right
    for k, (label, d0, d1) in enumerate(ORBIT_CLASSES):
        if d1 > d0:
            ax.axvspan(d0, d1, color=COLOR_MUTED, alpha=0.12, linewidth=0)
            x, ha = math.sqrt(d0*d1), 'center'
        else:
            ax.axvline(d0, color=COLOR_MUTED, linewidth=1.0)
            x, ha = 1.08*d0, 'left'
        movableText(ax, [(x, 0.02 + 0.07*(k%2), ha, 'bottom'), (x, 0.98 - 0.07*(k%2), ha, 'top')],
            '{:d}'.format(k + 1), transform=ax.get_xaxis_transform(), fontsize=8, color=COLOR_OBS)
    ax.set_xscale('log')
    ax.invert_yaxis()
    ax.set_xlabel('Spacecraft altitude above the point under the fireball (km)')
    ax.set_ylabel('Peak apparent magnitude (nadir view)')
    # The key of the orbit classes goes in the legend (inside the axes it would cross the bands or the data)
    for k, c in enumerate(ORBIT_CLASSES):
        ax.plot([], [], linestyle='none', label='{:d} {:s}'.format(k + 1, c[0]))
    ax.legend(loc='upper right')
    _panelLabel(ax, 'c')

    fig.tight_layout()
    _save(fig, out_dir, 'fig16_visibility')


    ### Table 8 ###
    def _velZenithAtPeak(results, const, r):
        k = int(np.nanargmin(results.abs_magnitude))
        v = float(results.brightest_vel_arr[k])
        ht = float(results.brightest_height_arr[k])
        sin_z = min(1.0, (r + const.h_init)/(r + ht)*math.sin(const.zenith_angle))
        return v, math.degrees(math.asin(sin_z))

    v_p, z_p = _velZenithAtPeak(res_p, const_p, radius)
    v_e, z_e = _velZenithAtPeak(res_e, const_e, const_e.r_earth)

    rows = []
    for label, d0, d1 in ORBIT_CLASSES:
        for d in sorted({d0, d1}):
            op = orbitalView(src_p, z_p, v_p, d, 1.086*DUST_TAUS[1], MARS_DUST_SCALE_HEIGHT)
            oe = orbitalView(src_e, z_e, v_e, d, EARTH_EXTINCTION_K, EARTH_EXTINCTION_SCALE_HEIGHT)
            rows.append(['Orbit: ' + label, d, '{:.1f}'.format(op['peak_apparent_mag']),
                '{:.1f}'.format(op['duration_brighter_than_+2_s']), '{:.1f}'.format(op['duration_brighter_than_+4_s']),
                '{:.2f}'.format(op['angular_speed_deg_s']), '{:.1f}'.format(oe['peak_apparent_mag']),
                '{:.1f}'.format(oe['duration_brighter_than_+2_s']), '{:.2f}'.format(oe['angular_speed_deg_s'])])

    k_lim = [int(np.argmin(np.abs(M_LIMS - m))) for m in (0.0, 2.0, 4.0)]
    ground_rows = []
    for j, tau in enumerate(DUST_TAUS):
        for m, k in zip((0.0, 2.0, 4.0), k_lim):
            a_nom = vis_p['areas'][j][k]
            a_mc = '' if mc_areas is None else '/'.join('{:.3g}'.format(v) for v in
                np.percentile(mc_areas[:, j, k], [16, 50, 84]))
            ground_rows.append(['Ground camera, limiting magnitude {:+.0f}'.format(m), tau,
                '{:.3g}'.format(a_nom), '{:.0f}'.format(math.sqrt(a_nom/math.pi)), a_mc,
                '{:.3g}'.format(vis_e['areas'][0][k]) if j == 0 else ''])

    with open(os.path.join(out_dir, 'table8_visibility.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['vantage', 'altitude_km', planet + ' peak apparent mag (dust tau 1)',
            planet + ' duration brighter than +2 (s)', planet + ' duration brighter than +4 (s)',
            planet + ' angular speed at peak (deg/s)', 'Earth peak apparent mag',
            'Earth duration brighter than +2 (s)', 'Earth angular speed at peak (deg/s)'])
        writer.writerows(rows)
        writer.writerow([])
        n_mc = '' if mc_areas is None else ', {:d} runs drawn from the {:d}'.format(len(mc_idx), len(data['ls']))
        writer.writerow(['vantage', 'dust optical depth', planet + ' nominal detection area (km2)',
            planet + ' nominal equivalent radius (km)',
            planet + ' Monte Carlo detection area p16/p50/p84 (km2{:s})'.format(n_mc),
            'Earth detection area (km2)'])
        writer.writerows(ground_rows)
        writer.writerow(['Fireball above {:.0f} deg elevation; Earth extinction {:.2f} mag/airmass; the magnitudes '
            'scale with the luminous efficiency (a factor 2.5 = 1 mag)'.format(MIN_ELEVATION_DEG,
            EARTH_EXTINCTION_K)])

    return {'orbit_rows': rows, 'ground_rows': ground_rows}

### ###



if __name__ == "__main__":

    arg_parser = argparse.ArgumentParser(description="Visibility of a planet-entry fireball from the ground and "
        "from orbit.")
    arg_parser.add_argument('json_path', help="MetSim fit (sim_fit JSON).")
    arg_parser.add_argument('--pickle', required=True, help="Trajectory pickle.")
    arg_parser.add_argument('--ht-beg', type=float, default=None, help=HT_BEG_HELP)
    arg_parser.add_argument('--mc', help="Monte Carlo directory (PlanetEntryMonteCarlo --out).")
    arg_parser.add_argument('--n-sub', type=int, default=300, help="Monte Carlo runs rerun for the areas.")
    arg_parser.add_argument('--workers', type=int, default=None)
    arg_parser.add_argument('--figures', required=True, help="Directory of the figures and tables.")
    args = arg_parser.parse_args()

    warnings.filterwarnings('ignore')

    study = setupStudy(args.json_path, args.pickle, ht_beg=htBeg(args.ht_beg))
    out = makeVisibilityFigure(study, args.figures, mc_dir=args.mc, n_sub=args.n_sub, n_workers=args.workers)
    for row in out['orbit_rows'] + out['ground_rows']:
        print(row)
