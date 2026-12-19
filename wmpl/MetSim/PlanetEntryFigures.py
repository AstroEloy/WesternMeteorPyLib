""" Figure set of a PlanetEntry study, for sharing: the Earth reference fit and its re-simulation on another planet
with the fragmentation history pinned to the dynamic pressure.

Figures (PNG and PDF, Earth in blue and the planet in red; planet runs: nominal solid, slowest encounter dashed,
fastest encounter dash-dot). Planet heights are measured from the planet's mean surface; the grey band marks the
ground elevations of the central 95% of the surface and the grey line the mean surface:
    1. Earth reference: light curve and lag against the observations, lag residuals.
    2. Atmospheres: Earth and planet density profiles, and the differences to the profile used.
    3. Planet entry speed vs the heliocentric distance of the encounter (planet orbital eccentricity).
    4. Light curves, Earth vs planet.
    5. Dynamic pressure pinning: every fragmentation from its Earth height to its planet height.
    6. Speed and main fragment mass vs height.
    7. Begin and end heights vs the absolute limiting magnitude.
    8. Entry angle: fragmentation, where the ablation of the main fragment ends, and the fraction of the surface
       it reaches while still ablating.
    9. Entry angle: arrival mass, speed and impact angle of the main fragment across the ground elevations.
   10. Sensitivity to the Mars atmosphere: model version and representation, dust and solar scenarios, season and
       local time, against the nominal run (optional, with --atm-variant).

Tables (CSV): fragmentation mapping, run summary, entry angle sweep, the impact conditions of every piece of at
least 1 g at every ground elevation, and the atmosphere sensitivity. A JSON file collects the numbers.

Usage example:

    python -m wmpl.MetSim.PlanetEntryFigures winchcombe/20210228_215416_sim_fit_latest.json \\
        --pickle winchcombe/20210228_215416_trajectory.pickle --lc winchcombe/light_curve.csv \\
        --compare "MCD 6.1 (Vovk et al. 2026)|wmpl/share/Mars_MCD6.1_density_Ls160_lat0_lon0_diurnal_mean.csv|-949" \\
        --out winchcombe/mars_entry/figures

"""

from __future__ import print_function, division, absolute_import

import argparse
import csv
import json
import math
import os

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.transforms

from wmpl.MetSim.PlanetEntry import PLANETS, setupStudy, planetConstants, runSim, runSummary, luminousSegment, \
    entrySpeed, arrivalStates, areaFractionAbove, loadAtmosphereTable, _finiteTrack, trackToLowest
import wmpl.MetSim.MetSimErosion as MetSimErosion
from wmpl.MetSim.PlanetEntry import keepLegendsOffData, keepTextsOffData, movableText, coverLimits, \
    visibleHeights, pressureHeights, limitingMagnitudes, entryMarker
from wmpl.MetSim.PlanetEntry import HT_BEG_HELP, htBeg


# Colors (validated default palette: blue and red slots), neutral inks for observations and guides
COLOR_EARTH = '#2a78d6'
COLOR_PLANET = '#e34948'
COLOR_OBS = '#52514e'
COLOR_MUTED = '#8a8984'
COLOR_GRID = '#e4e3df'

# Planet run styles: the encounter speed is told apart by the line style, never by color alone
RUN_STYLES = {
    'nominal': dict(linestyle='-', linewidth=1.8),
    'slowest': dict(linestyle='--', linewidth=1.2),
    'fastest': dict(linestyle='-.', linewidth=1.2),
    }
RUN_KEYS = ('slowest', 'fastest', 'nominal')

# Observation markers per light curve station
OBS_MARKERS = ['o', 's', '^', 'D', 'v', 'P']

# Line styles of the comparison atmosphere profiles
COMPARE_STYLES = [':', (0, (5, 2, 1, 2)), (0, (1, 3)), (0, (6, 3))]


def _setStyle():
    plt.rcParams.update({
        'font.size': 10,
        'axes.labelsize': 10,
        'axes.titlesize': 10,
        'legend.fontsize': 8.5,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'axes.edgecolor': COLOR_MUTED,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.color': COLOR_GRID,
        'grid.linewidth': 0.8,
        'axes.axisbelow': True,
        'legend.frameon': False,
        'savefig.dpi': 300,
        })


def _panelLabel(ax, label, title=None, y=1.02):
    """ Panel label: a bold letter above the top left corner (at the height y in axes units), and an optional
    title after it. """

    ax.text(0.0, y, label, transform=ax.transAxes, fontsize=11, fontweight='bold', ha='left', va='bottom')
    if title:
        ax.annotate(title, xy=(0.0, y), xycoords='axes fraction', xytext=(14, 0), textcoords='offset points',
            ha='left', va='bottom')


def _save(fig, out_dir, name):
    """ Save the figure as PNG and PDF, with no legend or movable text covering the data (PlanetEntry.keepTextsOffData
    and keepLegendsOffData). """

    for k, text in keepTextsOffData(fig):
        print("  {:s}: text of axes {:d} moved: {:s}".format(name, k, text.split('\n')[0]))
    for k, done in keepLegendsOffData(fig, verbose=False):
        print("  {:s}: legend of axes {:d} moved {:s}".format(name, k, done))
    paths = []
    for ext in ('png', 'pdf'):
        path = os.path.join(out_dir, '{:s}.{:s}'.format(name, ext))
        fig.savefig(path, bbox_inches='tight')
        paths.append(path)
    plt.close(fig)
    return paths


def _bottomKm(study, default=0.0):
    """ Lower limit of the height axes (km): just under the lowest ground elevation considered. """

    if study.terrain is None:
        return default

    return study.terrain['band_m'][0]/1000 - 0.5


def _terrainBand(ax, study, labels=True):
    """ Grey band of the ground elevations of the central 95% of the surface and the mean surface line, on a
    height (y) axis in km. """

    if study.terrain is None:
        return

    band = [b/1000 for b in study.terrain['band_m']]
    ax.axhspan(band[0], band[1], color=COLOR_MUTED, alpha=0.16, linewidth=0, zorder=0)
    ax.axhline(0, color=COLOR_MUTED, linewidth=0.9, zorder=1)

    if labels:
        trans = matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData)
        for ht, label in ((band[1], '95% of the surface'), (0, 'mean surface')):
            movableText(ax, [(0.01, ht, 'left', 'bottom'), (0.99, ht, 'right', 'bottom'),
                (0.5, ht, 'center', 'bottom')], label, color=COLOR_OBS, fontsize=7.5, transform=trans)


def loadCompareProfile(spec):
    """ Comparison atmosphere profile from 'label|path|offset_m': heights of the file (CSV table, or ASCII from
    the MCD web interface) plus offset_m give the heights from the mean surface. """

    label, path, offset = spec.split('|')

    if path.endswith('.csv'):
        ht, rho = loadAtmosphereTable(path)
    else:
        data = np.loadtxt(path, comments='#')
        ht, rho = data[:, 0], data[:, 1]

    return label, ht + float(offset), rho


def heightTimeLag(results, traj):
    """ Lag of the simulation and of the observations from the times at which they reach each height, as
    dynamicsResiduals compares them. Heights and times are the same in the inertial frame of the observations
    and in the frame of the ground in which MetSim flies, so the comparison holds whether a fit was made relative
    to the ground or not, with or without gravity. The length at a height is taken along the straight line of the
    trajectory from its begin point, and the lag is that length less the observed initial speed times the time.
    The simulated times are shifted by the median difference to the observed times.

    Arguments:
        results: [SimulationResults object] Simulation of the Earth fit.
        traj: [Trajectory object] Trajectory with the observations.

    Return:
        (ht_sim, lag_sim, obs_lags):
            - ht_sim: [ndarray] Heights of the leading fragment down to its lowest point (m, descending).
            - lag_sim: [ndarray] Simulated lag at those heights (m).
            - obs_lags: [list] Per station, the heights of its used points within the simulation (m), their lags
                (m) and their lag residuals, observed - simulated (m).
    """

    time_arr, ht, vel, _ = trackToLowest(results)

    # Length along the straight line of the trajectory from its begin point down to a height
    r_beg = results.const.r_earth + traj.rbeg_ele
    sin_zc, cos_zc = np.sin(traj.orbit.zc), np.cos(traj.orbit.zc)

    def _lineLength(ht_query):
        r_query = results.const.r_earth + np.asarray(ht_query)
        return r_beg*cos_zc - np.sqrt(np.maximum(r_query**2 - (r_beg*sin_zc)**2, 0.0))

    # Times at which the simulation reaches the observed heights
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

        per_station.append((ht_obs[within], time_obs[within], time_obs[within] - time_sim, vel_sim))

    # One common time offset between the simulation and the observations
    offset = np.median(np.concatenate([dt for _, _, dt, _ in per_station]))

    # The simulated lag, and the observed lags with their residuals in time converted to distance
    v_ref = traj.orbit.v_init
    lag_sim = _lineLength(ht) - v_ref*(time_arr + offset)

    obs_lags = []
    for ht_obs, time_obs, dt, vel_sim in per_station:
        lag_obs = _lineLength(ht_obs) - v_ref*time_obs
        obs_lags.append((ht_obs, lag_obs, -(dt - offset)*vel_sim))


    return ht, lag_sim, obs_lags


def mainEnd(results):
    """ Where the ablation of the main fragment ends: its height and state if it ended in the air (it stopped
    ablating at v_kill, ablated away or was disrupted), or None for the height if it reached the bottom of the
    simulation still ablating. """

    rec = next((r for r in results.const.terminated_fragments if r['main']), None)
    frag_main = results.frag_main

    # A grazing entry whose main fragment leaves the atmosphere has no ablation end nor arrival
    if (rec is not None) and (rec['reason'] == 'escaped'):
        raise ValueError("The main fragment leaves the atmosphere (grazing entry): reduce the zenith angles")

    # Only a main fragment recorded at h_kill reached the bottom: one which ablated away or was disrupted leaves no
    #   record, and ended where it vanished
    ended = (rec is None) or (rec['reason'] != 'h_kill')

    return {
        'ablation_end_km': float(frag_main.h/1000) if ended else None,
        'mass_kg': float(frag_main.m),
        'velocity_kms': float(frag_main.v/1000),
        }


def entriesPerformed(results):
    """ Numbers of fragmentation entries performed (the M entries, changes of parameters, included): down to the
    lowest ground simulated, and above the mean surface (the ones below it are only performed over lower terrain).
    """

    done = [entry for entry in results.const.fragmentation_entries if entry.done]

    return len(done), int(sum(entry.fragmentation_height >= 0 for entry in done))



### FIGURES ###

def figEarthReference(study, out_dir):
    """ 1. Earth reference fit against the observations. """

    res = study.results_earth
    traj = study.traj
    lc = study.lc_data

    fig, (ax_mag, ax_lag, ax_res) = plt.subplots(1, 3, figsize=(12, 5.5), sharey=True,
        gridspec_kw={'width_ratios': [1.2, 1, 0.8]})

    # (a) Light curve
    if lc is not None:
        for site, marker in zip(lc.sites, OBS_MARKERS):
            ax_mag.scatter(lc.abs_mag_data[site], np.array(lc.height_data[site])/1000, s=13, marker=marker,
                facecolors='none', edgecolors=COLOR_OBS, linewidths=0.7, label='Observed, ' + site.strip())

    _, ht, _, mag = _finiteTrack(res)
    ax_mag.plot(mag, ht/1000, color=COLOR_EARTH, linewidth=1.8, label='MetSim fit (reference)')
    ax_mag.scatter([study.mag_beg, study.mag_end], [study.ht_beg/1000, study.ht_end/1000], marker='x', s=45,
        color=COLOR_EARTH, zorder=5, label='Observed begin / end')
    obs_mag = [] if lc is None else [m for site in lc.sites for m in lc.abs_mag_data[site]]
    ax_mag.set_xlim(*coverLimits((2, -11.5), [np.min(mag)] + ([min(obs_mag)] if obs_mag else []), margin=0.5))
    ax_mag.set_xlabel('Absolute magnitude')
    ax_mag.set_ylabel('Height (km)')
    ax_mag.legend(loc='upper right')
    _panelLabel(ax_mag, 'a', 'Light curve')

    # (b) Lag and (c) residuals, all trajectory stations
    ht_sim, lag_sim, obs_lags = heightTimeLag(res, traj)
    first = True
    max_resid = 0.0
    obs_ht = [] if lc is None else [h/1000 for site in lc.sites for h in lc.height_data[site]]
    for h, lag, resid in obs_lags:

        ax_lag.scatter(lag/1000, h/1000, s=8, marker='x', color=COLOR_OBS, linewidths=0.6,
            label='Observed ({:d} stations)'.format(len(obs_lags)) if first else None)
        ax_res.scatter(resid/1000, h/1000, s=8, marker='x', color=COLOR_OBS, linewidths=0.6)
        max_resid = max(max_resid, float(np.max(np.abs(resid), initial=0))/1000)
        obs_ht += list(h/1000)
        first = False

    # The simulated lag over the heights of the observations
    ht_obs_all = np.concatenate([h for h, _, _ in obs_lags])
    in_obs = (ht_sim <= np.max(ht_obs_all)) & (ht_sim >= np.min(ht_obs_all))
    ht_sim, lag_sim = ht_sim[in_obs], lag_sim[in_obs]

    ax_lag.plot(lag_sim/1000, ht_sim/1000, color=COLOR_EARTH, linewidth=1.8, label='MetSim fit (reference)')
    ax_lag.set_xlabel('Lag (km)')
    ax_lag.legend(loc='upper left')
    _panelLabel(ax_lag, 'b', 'Lag')

    ax_res.axvline(0, color=COLOR_EARTH, linewidth=1.2)
    ax_res.set_xlim(*coverLimits((-1.6, 1.6), [-max_resid, max_resid], margin=0.2))
    ax_res.set_xlabel('Lag, observed - model (km)')
    _panelLabel(ax_res, 'c', 'Lag residuals')

    ax_mag.set_ylim(*coverLimits((24, 93), obs_ht, margin=3))

    fig.tight_layout()
    return _save(fig, out_dir, 'fig01_earth_reference_fit')


def figAtmospheres(study, out_dir, compare=()):
    """ 2. Density profiles and the differences to the planet profile used by the simulations. """

    planet = study.planet['name']
    ht_tab, rho_tab = study.ht_tab, study.rho_tab
    bottom = _bottomKm(study)

    fig, (ax_rho, ax_diff, ax_zoom) = plt.subplots(1, 3, figsize=(15, 6),
        gridspec_kw={'width_ratios': [1.15, 1, 0.9]})

    # Earth: the atmosphere of the fit (its density table, or its polynomial), over the heights the fit simulates
    ht_e = np.linspace(20e3, study.const_earth.h_init, 400)
    rho_e = np.array([MetSimErosion.atmDensity(h, study.const_earth) for h in ht_e])
    earth_atm = 'MSIS table' if MetSimErosion.usesAtmDensityTable(study.const_earth) \
        else 'NRLMSISE-00 polynomial'
    ax_rho.plot(rho_e, ht_e/1000, color=COLOR_EARTH, linewidth=1.8, label='Earth ({:s} of the fit)'.format(earth_atm))

    # Planet profile used, with the hydrostatic extension marked
    ht_ext_top = study.terrain['atm_extension']['ht_free_start_m'] if study.terrain else -np.inf
    mcd = ht_tab >= ht_ext_top
    ax_rho.plot(rho_tab[mcd], ht_tab[mcd]/1000, color=COLOR_PLANET, linewidth=1.8,
        label='{:s}, {:s} (used)'.format(planet, 'MCD 6.2 at 0 N 0 E'
            if study.planet.get('atm_csv') == PLANETS.get(planet, {}).get('atm_csv')
            else os.path.splitext(os.path.basename(study.planet['atm_csv']))[0]))
    if study.terrain:
        ext = ht_tab <= ht_ext_top
        ax_rho.plot(rho_tab[ext], ht_tab[ext]/1000, color=COLOR_PLANET, linewidth=1.8, linestyle=(0, (2, 1.5)),
            label='{:s}, hydrostatic extension (used)'.format(planet))

    ht_p = np.linspace(ht_tab[0], study.h_init, 400)
    rho_poly = 10**np.polynomial.polynomial.polyval(ht_p/1e6, study.dens_co)
    ax_rho.plot(rho_poly, ht_p/1000, color=COLOR_PLANET, linewidth=1.0, linestyle='--',
        label='{:s}, 6th order polynomial fit'.format(planet))

    for (label, ht_c, rho_c), style in zip(compare, COMPARE_STYLES):
        sel = ht_c <= 185e3
        ax_rho.plot(rho_c[sel], ht_c[sel]/1000, color=COLOR_PLANET, linewidth=1.0, linestyle=style, marker='.',
            markersize=3, label='{:s}, {:s}'.format(planet, label))

    # The start height labelled at the right, at the high densities the profiles reach only lower down
    ax_rho.axhline(study.h_init/1000, color=COLOR_MUTED, linewidth=0.8, linestyle=':')
    ax_rho.text(0.98, study.h_init/1000 + 1.5, '{:s} start height ({:.0f} km,\ndensity of Earth at {:.0f} '
        'km)'.format(planet, study.h_init/1000, study.const_earth.h_init/1000), fontsize=8, color=COLOR_OBS,
        va='bottom', ha='right',
        transform=matplotlib.transforms.blended_transform_factory(ax_rho.transAxes, ax_rho.transData))
    _terrainBand(ax_rho, study, labels=False)
    ax_rho.set_xscale('log')
    ax_rho.set_xlim(1e-12, 1e-1)
    ax_rho.set_ylim(*coverLimits((bottom, 185), [study.const_earth.h_init/1000, study.h_init/1000], margin=5))
    ax_rho.set_xlabel('Atmosphere density (kg m$^{-3}$)')
    ax_rho.set_ylabel('Height above the mean surface (km)')
    ax_rho.legend(loc='lower left', fontsize=7.5)
    _panelLabel(ax_rho, 'a', 'Density profiles')

    # Differences relative to the profile used, over the whole height range (b) and in the lowest 15 km (c)
    log_tab = np.log10(rho_tab)
    ht_d = np.linspace(ht_tab[0], study.h_init, 1600)
    ref = 10**np.interp(ht_d, ht_tab, log_tab)
    poly = 10**np.polynomial.polynomial.polyval(ht_d/1e6, study.dens_co)

    for ax in (ax_diff, ax_zoom):

        ax.plot(100*(poly/ref - 1), ht_d/1000, color=COLOR_PLANET, linewidth=1.2, linestyle='--',
            label='6th order polynomial fit')

        for (label, ht_c, rho_c), style in zip(compare, COMPARE_STYLES):
            sel = (ht_c <= study.h_init + 5e3) & (ht_c >= ht_tab[0])
            ref_c = 10**np.interp(ht_c[sel], ht_tab, log_tab)
            ax.plot(100*(rho_c[sel]/ref_c - 1), ht_c[sel]/1000, color=COLOR_PLANET, linewidth=1.2,
                linestyle=style, marker='.', markersize=3, label=label)

        ax.axvline(0, color=COLOR_MUTED, linewidth=0.8)
        ax.set_xlabel('Density difference to the profile used (%)')

    _terrainBand(ax_diff, study, labels=False)
    ax_diff.set_ylim(*coverLimits((bottom, 185), [study.const_earth.h_init/1000, study.h_init/1000], margin=5))
    ax_diff.legend(loc='upper right', fontsize=7.5)
    _panelLabel(ax_diff, 'b', '{:s}: differences to the profile used'.format(planet))

    _terrainBand(ax_zoom, study)
    ax_zoom.set_ylim(bottom, 15)
    ax_zoom.set_xlim(-10, 25)
    _panelLabel(ax_zoom, 'c', 'Lowest 15 km')

    fig.tight_layout()
    return _save(fig, out_dir, 'fig02_atmospheres')


def figEntrySpeed(study, out_dir):
    """ 3. Entry speed on the planet vs the heliocentric distance of the encounter. """

    planet = study.planet
    env = study.env

    def _v(v_inf):
        return np.array([entrySpeed(v, planet['gm'], planet['radius'], study.h_init) for v in np.atleast_1d(v_inf)])

    v_lo = _v(env['v_inf_min_arr'])/1000
    v_hi = _v(env['v_inf_max_arr'])/1000
    v_nom = _v(study.v_inf_nominal)[0]/1000

    fig, ax = plt.subplots(figsize=(7, 4.8))

    ax.fill_between(env['r_au'], v_lo, v_hi, color=COLOR_PLANET, alpha=0.15, linewidth=0,
        label='{:s} on its eccentric orbit (range)'.format(planet['name']))
    ax.plot(env['r_au'], v_lo, color=COLOR_PLANET, linewidth=1.0)
    ax.plot(env['r_au'], v_hi, color=COLOR_PLANET, linewidth=1.0)

    ax.scatter([planet['a']], [v_nom], color=COLOR_PLANET, s=40, zorder=5,
        label='Nominal: circular orbit at {:.3f} AU ({:.2f} km/s)'.format(planet['a'], v_nom))
    ax.scatter([env['r_min_au']], [v_lo.min()], marker='v', color=COLOR_PLANET, s=40, zorder=5,
        label='Slowest ({:.2f} km/s)'.format(v_lo.min()))
    ax.scatter([env['r_max_au']], [v_hi.max()], marker='^', color=COLOR_PLANET, s=40, zorder=5,
        label='Fastest ({:.2f} km/s)'.format(v_hi.max()))

    ax.axhline(study.const_earth.v_init/1000, color=COLOR_EARTH, linewidth=1.8,
        label='Earth, fit ({:.2f} km/s at {:.0f} km)'.format(study.const_earth.v_init/1000,
            study.const_earth.h_init/1000))

    q_p = planet['a']*(1 - planet['e'])
    big_q_p = planet['a']*(1 + planet['e'])
    apsides = []
    for r, label in ((q_p, 'perihelion'), (big_q_p, 'aphelion')):
        ax.axvline(r, color=COLOR_MUTED, linewidth=0.8, linestyle=':')
        apsides.append((r, label))

    ax.set_xlabel('Heliocentric distance of the encounter (AU)')
    ax.set_ylabel('Entry speed at {:.0f} km (km/s)'.format(study.h_init/1000))
    ax.set_ylim(*coverLimits((12, 19), [np.nanmin(v_lo), np.nanmax(v_hi), study.const_earth.v_init/1000],
        margin=0.5))
    for r, label in apsides:
        ax.text(r, ax.get_ylim()[0] + 0.2, ' ' + label, fontsize=8, color=COLOR_OBS, rotation=90, va='bottom')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=2)

    fig.tight_layout()
    return _save(fig, out_dir, 'fig03_entry_speed')


def figLightCurves(study, runs, out_dir):
    """ 4. Light curves, Earth vs planet. """

    planet = study.planet['name']
    traj = study.traj
    lc = study.lc_data

    fig, ax = plt.subplots(figsize=(7, 7.3))

    if lc is not None:
        for site, marker in zip(lc.sites, OBS_MARKERS):
            ax.scatter(lc.abs_mag_data[site], np.array(lc.height_data[site])/1000, s=12, marker=marker,
                facecolors='none', edgecolors=COLOR_OBS, linewidths=0.7, label='Earth observed, ' + site.strip())

    _, ht, _, mag = _finiteTrack(study.results_earth)
    ax.plot(mag, ht/1000, color=COLOR_EARTH, linewidth=1.8, label='Earth, reference fit')

    for key in RUN_KEYS:
        res = runs[key]
        _, ht, _, mag = trackToLowest(res)
        ax.plot(mag, ht/1000, color=COLOR_PLANET, **RUN_STYLES[key],
            label='{:s}, {:s} ({:.1f} km/s)'.format(planet, key, res.const.v_init/1000))

    trans = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    for mag_thr, label in ((study.mag_beg, 'begin'), (study.mag_end, 'end')):
        ax.axvline(mag_thr, color=COLOR_MUTED, linewidth=0.9, linestyle=':')
        ax.text(mag_thr, 1.01, label, color=COLOR_OBS, fontsize=8, ha='center', va='bottom', transform=trans)

    ax.scatter([study.mag_beg, study.mag_end], [study.ht_beg/1000, study.ht_end/1000], marker='x', s=45,
        color=COLOR_EARTH, zorder=6, label='Earth, observed begin / end')

    _terrainBand(ax, study)
    obs_mag = [] if lc is None else [m for site in lc.sites for m in lc.abs_mag_data[site]]
    bright = [np.min(_finiteTrack(study.results_earth)[3])] + [np.min(trackToLowest(runs[key])[3])
        for key in RUN_KEYS] + ([min(obs_mag)] if obs_mag else [])
    ax.set_xlim(*coverLimits((4, -13), [min(bright)], margin=0.5))
    ax.set_ylim(*coverLimits((_bottomKm(study), 108), [max(np.max(visibleHeights(res, faint=study.mag_beg),
        initial=0) for res in [study.results_earth] + [runs[key] for key in RUN_KEYS])], margin=3))
    ax.set_xlabel('Absolute magnitude')
    ax.set_ylabel('Height above the mean surface (km)')
    ax.legend(loc='upper right')

    fig.tight_layout()
    return _save(fig, out_dir, 'fig04_lightcurves_earth_vs_{:s}'.format(planet.lower()))


def figDynamicPressure(study, runs, out_dir):
    """ 5. Main fragment dynamic pressure vs height, with every fragmentation mapped from Earth to the planet. An
    entry with a parent fragments the fragments made by another entry, and is triggered by their own dynamic
    pressure: it is drawn at that pressure, off the curves of the main fragment. """

    planet = study.planet['name']
    res_e = study.results_earth
    res_p = runs['nominal']

    fig, ax = plt.subplots(figsize=(7.5, 7.3))

    def _curve(res, color, **kwargs):
        dyn = res.main_dyn_press_arr
        mask = np.isfinite(dyn) & (dyn > 0) & (res.main_mass_arr > 0)
        ax.plot(dyn[mask]/1000, res.main_height_arr[mask]/1000, color=color, **kwargs)

    _curve(res_e, COLOR_EARTH, linewidth=1.8, label='Earth, reference fit')
    for key in RUN_KEYS:
        _curve(runs[key], COLOR_PLANET, **RUN_STYLES[key], label='{:s}, {:s}'.format(planet, key))

    unreached = []
    for entry_e, entry_p in zip(res_e.const.fragmentation_entries, res_p.const.fragmentation_entries):

        if not entry_e.done:
            continue

        # An entry with a parent is drawn as an open diamond, at the dynamic pressure of its own fragment
        child = getattr(entry_e, 'parent', None) is not None

        q = entry_e.dyn_pressure/1000
        ax.scatter(q, entry_e.fragmentation_height/1000, zorder=5, **entryMarker(COLOR_EARTH, child))

        if entry_p.done:
            ax.plot([q, entry_p.dyn_pressure/1000], [entry_e.fragmentation_height/1000,
                entry_p.fragmentation_height/1000], color=COLOR_MUTED, linewidth=0.6, zorder=2)
            ax.scatter(entry_p.dyn_pressure/1000, entry_p.fragmentation_height/1000, zorder=5,
                **entryMarker(COLOR_PLANET, child))
        else:
            unreached.append((entry_e.fragmentation_height/1000, q))

    # The entries not reached, by their Earth heights
    if unreached:
        q_min = min(q for _, q in unreached)
        ax.axvspan(q_min, max(q for _, q in unreached)*1.02, color=COLOR_MUTED, alpha=0.18, linewidth=0)
        heights = list(dict.fromkeys('{:.1f}'.format(ht) for ht, _ in unreached))
        ax.text(q_min*0.97, 70, 'Not reached on {:s} (nominal): the\nfragmentations at {:s} km on Earth'.format(
            planet, ', '.join(heights)), fontsize=8, color=COLOR_OBS, ha='right')

    ax.scatter([], [], s=24, color=COLOR_EARTH, label='Fragmentation on Earth')
    ax.scatter([], [], s=24, color=COLOR_PLANET, label='Same fragmentation on {:s}'.format(planet))
    if any(getattr(entry, 'parent', None) is not None for entry in res_e.const.fragmentation_entries if entry.done):
        ax.scatter([], [], label='Fragmentation of a fragment\n(at its own pressure)', **entryMarker(COLOR_OBS,
            True))

    _terrainBand(ax, study)
    ax.set_xscale('log')
    all_runs = [res_e] + [runs[key] for key in RUN_KEYS]
    ax.set_xlim(*coverLimits((1, 2e3), [np.nanmax(res.main_dyn_press_arr)/1000 for res in all_runs]
        + [entry.dyn_pressure/1000 for entry in res_e.const.fragmentation_entries if entry.done], margin=0.2,
        scale='log'))
    ax.set_ylim(*coverLimits((_bottomKm(study), 100), [max(pressureHeights(res) for res in all_runs)], margin=3))
    ax.set_xlabel('Dynamic pressure (kPa), lines: main fragment')
    ax.set_ylabel('Height above the mean surface (km)')
    ax.legend(loc='upper right')

    fig.tight_layout()
    return _save(fig, out_dir, 'fig05_dynamic_pressure_pinning')


def figSpeedMass(study, runs, out_dir):
    """ 6. Main fragment speed and mass vs height. """

    planet = study.planet['name']

    fig, (ax_v, ax_m) = plt.subplots(1, 2, figsize=(11, 5.8), sharey=True)

    series = [(study.results_earth, COLOR_EARTH, dict(linewidth=1.8), 'Earth, reference fit')]
    series += [(runs[key], COLOR_PLANET, RUN_STYLES[key], '{:s}, {:s}'.format(planet, key)) for key in RUN_KEYS]

    for res, color, style, label in series:
        mask = (res.main_mass_arr > 0) & np.isfinite(res.main_height_arr)
        ax_v.plot(res.main_vel_arr[mask]/1000, res.main_height_arr[mask]/1000, color=color, label=label, **style)
        ax_m.plot(res.main_mass_arr[mask], res.main_height_arr[mask]/1000, color=color, label=label, **style)

    for ax in (ax_v, ax_m):
        _terrainBand(ax, study, labels=(ax is ax_m))

    ax_v.set_xlabel('Main fragment speed (km/s)')
    ax_v.set_ylabel('Height above the mean surface (km)')
    ax_v.set_ylim(*coverLimits((_bottomKm(study), 100), [max(pressureHeights(res) for res, _, _, _ in series)],
        margin=3))
    _panelLabel(ax_v, 'a', 'Main fragment speed')

    # The legend goes in the mass panel, whose upper left is empty (the speeds of the main fragment fill panel a)
    ax_m.set_xscale('log')
    ax_m.set_xlabel('Main fragment mass (kg)')
    ax_m.legend(loc='upper left')
    _panelLabel(ax_m, 'b', 'Main fragment mass')

    fig.tight_layout()
    return _save(fig, out_dir, 'fig06_speed_and_mass')


def figBeginEnd(study, runs, out_dir):
    """ 7. Begin and end heights vs the absolute limiting magnitude. An end still luminous at the lowest ground is
    an upper bound (a triangle down: the end is lower over lower terrain). """

    planet = study.planet['name']
    traj = study.traj
    mag_lims = limitingMagnitudes(study.mag_beg, study.mag_end)

    fig, ax = plt.subplots(figsize=(7, 5.8))

    for res, color, name in ((study.results_earth, COLOR_EARTH, 'Earth'), (runs['nominal'], COLOR_PLANET,
        planet + ', nominal')):

        segments = [luminousSegment(res, m, m) for m in mag_lims]
        beg = np.array([np.nan if s['begin_ht'] is None else s['begin_ht']/1000 for s in segments])
        end = np.array([np.nan if s['end_ht'] is None else s['end_ht']/1000 for s in segments])

        ax.plot(mag_lims, beg, color=color, linewidth=1.8, label='{:s}, begin'.format(name))
        ax.plot(mag_lims, end, color=color, linewidth=1.8, linestyle='--', label='{:s}, end'.format(name))

        bound = np.array([bool(s['luminous_at_bottom']) for s in segments])
        if np.any(bound):
            ax.scatter(mag_lims[bound][::4], end[bound][::4], marker='v', s=22, color=color, zorder=5,
                label='{:s}, end at the lowest ground\n(still luminous: it ends lower)'.format(name))

    ax.scatter([study.mag_beg, study.mag_end], [study.ht_beg/1000, study.ht_end/1000], marker='x', s=45,
        color=COLOR_EARTH, zorder=5, label='Earth, observed begin / end')

    trans = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    for mag_thr, label in ((study.mag_beg, 'begin'), (study.mag_end, 'end')):
        ax.axvline(mag_thr, color=COLOR_MUTED, linewidth=0.9, linestyle=':')
        ax.text(mag_thr, 1.01, label, color=COLOR_OBS, fontsize=8, ha='center', va='bottom', transform=trans)

    _terrainBand(ax, study)
    ax.set_xlim(mag_lims[-1], mag_lims[0])
    ax.set_ylim(*coverLimits((_bottomKm(study) - 2, 110), [max(np.max(visibleHeights(res, faint=study.mag_beg),
        initial=0) for res in (study.results_earth, runs['nominal']))], margin=3))
    ax.set_xlabel('Absolute limiting magnitude')
    ax.set_ylabel('Height above the mean surface (km)')
    ax.legend(loc='center left')

    fig.tight_layout()
    return _save(fig, out_dir, 'fig07_begin_end_vs_limiting_magnitude')


def figOutcome(study, sweep, out_dir):
    """ 8. Entry angle: fragmentation entries performed above the mean surface, where the ablation of the main
    fragment ends, and the fraction of the surface it reaches while still ablating (a lower bound, the surface above
    the lowest ground simulated, where it is still ablating there). """

    planet = study.planet['name']
    n_entries = len(study.const_earth.fragmentation_entries)
    z_nominal = math.degrees(study.zenith_angle)
    bottom = _bottomKm(study)

    fig, (ax_n, ax_h, ax_f) = plt.subplots(1, 3, figsize=(14, 4.9), sharex=True)

    for key in RUN_KEYS:
        rows = sweep[key]
        z = np.array([r['zenith_deg'] for r in rows])
        style = dict(color=COLOR_PLANET, **RUN_STYLES[key])
        label = '{:s}, {:s} ({:.1f} km/s)'.format(planet, key, rows[0]['v_entry_kms'])

        ax_n.plot(z, [r['n_entries_performed_above_mean_surface'] for r in rows], drawstyle='steps-mid',
            label=label, **style)

        # End of ablation of the main fragment: a line only where it ends in the air, a triangle at the lowest
        #   ground if it reaches it still ablating
        h_end = np.array([np.nan if r['main_ablation_end_km'] is None else r['main_ablation_end_km'] for r in rows])
        reaches = np.isnan(h_end)
        ax_h.plot(z, h_end, **style)
        ax_h.scatter(z[~reaches], h_end[~reaches], s=14, color='white', edgecolors=COLOR_PLANET, linewidths=0.9,
            zorder=5)
        ax_h.scatter(z[reaches], np.full(reaches.sum(), study.terrain['band_m'][0]/1000), s=22, marker='v',
            color=COLOR_PLANET, zorder=5)

        # The fraction of the surface, an arrow up where it is a lower bound
        frac = np.array([r['surface_fraction_arrives_ablating'] for r in rows])
        bound = np.array([r['surface_fraction_is_lower_bound'] for r in rows], dtype=bool)
        ax_f.plot(z, 100*frac, **style)
        ax_f.scatter(z[bound], 100*frac[bound], s=22, marker='^', color=COLOR_PLANET, zorder=5)

    n_earth = entriesPerformed(study.results_earth)[1]
    ax_n.axhline(n_earth, color=COLOR_EARTH, linewidth=1.8, label='Earth, reference ({:.1f} deg)'.format(
        math.degrees(study.const_earth.zenith_angle)))

    _terrainBand(ax_h, study)
    ax_h.scatter([], [], s=14, color='white', edgecolors=COLOR_PLANET, label='Ablation ends here')
    ax_h.scatter([], [], s=22, marker='v', color=COLOR_PLANET, label='Still ablating at the lowest ground\n'
        '({:.2f} km): it ends lower'.format(study.terrain['band_m'][0]/1000))

    # The share of the surface above the lowest ground, the largest value of panel c
    cap = 100*areaFractionAbove(study.terrain['hypsometry'], study.terrain['band_m'][0])
    ax_f.axhline(cap, color=COLOR_MUTED, linewidth=0.9, linestyle='--')
    ax_f.scatter([], [], s=22, marker='^', color=COLOR_PLANET,
        label='At least (still ablating\nat the lowest ground)')
    ax_f.plot([], [], color=COLOR_MUTED, linewidth=0.9, linestyle='--',
        label='Surface above the lowest ground ({:.1f}%)'.format(cap))

    for ax in (ax_n, ax_h, ax_f):
        ax.axvline(z_nominal, color=COLOR_MUTED, linewidth=0.9, linestyle=':')
        ax.set_xlabel('Zenith angle at {:.0f} km (deg)'.format(study.h_init/1000))

    ax_n.set_ylabel('Entries performed above the mean surface (of {:d})'.format(n_entries))
    ax_n.set_ylim(0, n_entries + 1)
    ax_n.legend(loc='lower left', fontsize=7.5)
    _panelLabel(ax_n, 'a', 'Fragmentation')

    ax_h.set_ylabel('End of ablation of the main fragment (km)')
    ax_h.set_ylim(*coverLimits((bottom - 0.5, 11), [np.nanmax([np.nan if r['main_ablation_end_km'] is None
        else r['main_ablation_end_km'] for key in RUN_KEYS for r in sweep[key]] + [bottom])], margin=1))
    ax_h.legend(loc='upper left', fontsize=7.5)
    _panelLabel(ax_h, 'b', 'Where ablation ends')

    ax_f.set_ylabel('Surface where it arrives still ablating (%)')
    ax_f.set_ylim(0, 102)
    ax_f.legend(loc='lower left', fontsize=7.5)
    _panelLabel(ax_f, 'c', 'Fraction of {:s}\'s surface'.format(planet))

    fig.tight_layout()
    return _save(fig, out_dir, 'fig08_entry_angle_outcome')


def figArrival(study, sweep, out_dir):
    """ 9. Entry angle: arrival mass, speed and kinetic energy of the main fragment across the ground elevations.
    Lines: arrival at the mean surface. Band (nominal speed only): range over the ground elevations of the central
    95% of the surface where the main fragment still arrives ablating, split at the mean surface - darker for the
    terrain above it (up to the top of the band), lighter for the terrain below it (down to the lowest ground it
    still reaches ablating), so the mean-surface line is the boundary between the two tones. At large zenith
    angles only the darker tone remains: the ablation ends above the mean surface and only higher terrain is
    reached still ablating. The top axis gives the impact angle from the horizontal at the mean surface, which
    only depends on the geometry (it is the same for every speed, and changes by less than a degree across the
    band). """

    planet = study.planet['name']
    z_nominal = math.degrees(study.zenith_angle)
    radius = study.planet['radius']
    h_init = study.h_init

    def _impactAngle(zenith_deg):
        sin_z = np.clip((radius + h_init)/radius*np.sin(np.radians(zenith_deg)), -1, 1)
        return 90 - np.degrees(np.arcsin(sin_z))

    def _zenithFromImpactAngle(angle_deg):
        sin_z = np.clip(np.sin(np.radians(90 - angle_deg))*radius/(radius + h_init), -1, 1)
        return np.degrees(np.arcsin(sin_z))

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), sharex=True)
    fields = ('mass_kg', 'velocity_kms', 'kinetic_energy_MJ')

    for key in RUN_KEYS:
        rows = sweep[key]
        z = np.array([r['zenith_deg'] for r in rows])
        style = dict(color=COLOR_PLANET, **RUN_STYLES[key])
        label = '{:s}, {:s} ({:.1f} km/s), at the mean surface'.format(planet, key, rows[0]['v_entry_kms'])

        for ax, field in zip(axes, fields):

            at_mean = np.array([np.nan if r['arrival_mean'] is None else r['arrival_mean'][field] for r in rows])
            ax.plot(z, at_mean, label=label, **style)

            if key == 'nominal':

                for range_key, alpha, label_band in (
                    ('arrival_range_above', 0.32, 'terrain above the mean surface'),
                    ('arrival_range_below', 0.12, 'terrain below the mean surface')):

                    lo = np.array([np.nan if r[range_key] is None else r[range_key][field][0] for r in rows])
                    hi = np.array([np.nan if r[range_key] is None else r[range_key][field][1] for r in rows])
                    ax.fill_between(z, lo, hi, color=COLOR_PLANET, alpha=alpha, linewidth=0,
                        label='{:s}, nominal, {:s}'.format(planet, label_band))

    for ax in axes:
        ax.axvline(z_nominal, color=COLOR_MUTED, linewidth=0.9, linestyle=':')
        ax.set_xlabel('Zenith angle at {:.0f} km (deg)'.format(study.h_init/1000))
        top = ax.secondary_xaxis('top', functions=(_impactAngle, _zenithFromImpactAngle))
        top.set_xlabel('Impact angle from the horizontal at the mean surface (deg)', fontsize=8.5)

    axes[0].set_ylabel('Main fragment arrival mass (kg)')
    axes[1].set_ylabel('Main fragment arrival speed (km/s)')
    axes[2].set_ylabel('Main fragment kinetic energy at arrival (MJ)')
    axes[1].legend(loc='upper right', fontsize=7.5)
    for ax, label, title in zip(axes, 'abc', ('Mass', 'Speed', 'Kinetic energy')):
        _panelLabel(ax, label, title, y=1.16)

    fig.tight_layout()
    return _save(fig, out_dir, 'fig09_arrival_conditions')

### ###



def parseAtmosphereVariant(spec):
    """ Atmosphere variant from 'group|label|path|to_areoid[|poly]': path 'nominal' is the planet default table,
    to_areoid is added to the table heights to get heights above the areoid (m), and 'poly' runs the variant with
    its 6th order density polynomial instead of the table. """

    parts = spec.split('|')
    mode = parts[4] if len(parts) > 4 else 'table'

    return parts[0], parts[1], parts[2], float(parts[3]), mode


def atmosphereVariantRows(study, variants):
    """ Nominal-speed, nominal-geometry run for every atmosphere variant, and its key numbers.

    Arguments:
        study: [SimpleNamespace] Nominal study (from setupStudy).
        variants: [list] (group, label, path, to_areoid, mode) tuples, see parseAtmosphereVariant.

    Return:
        [list of dict] One row per variant.

    """

    def _density(vstudy, ht, table):
        if table:
            return 10**np.interp(ht, vstudy.ht_tab, np.log10(vstudy.rho_tab))
        return 10**np.polynomial.polynomial.polyval(ht/1e6, vstudy.dens_co)

    rows = []
    profiles = []
    for group, label, path, to_areoid, mode in variants:

        if path == 'nominal':
            vstudy = study
        else:
            vstudy = setupStudy(study.json_path, study.pickle_path, planet_name=study.planet['name'], atm_csv=path,
                atm_to_areoid=to_areoid, ht_beg=study.ht_beg)

        table = (mode != 'poly')
        res = runSim(planetConstants(vstudy, atm_table=table))

        summ = runSummary(res, study.mag_beg, study.mag_end)
        end = mainEnd(res)
        n_lowest, n_mean = entriesPerformed(res)
        at_mean = next(a for a in arrivalStates(res) if a['ground_m'] == 0.0)['main']
        arrives = (at_mean['fate'] == 'arrives ablating')
        ht_end = vstudy.terrain['band_m'][0] if end['ablation_end_km'] is None else end['ablation_end_km']*1000
        ht_grid = np.linspace(vstudy.terrain['band_m'][0], vstudy.h_init, 400)
        profiles.append((summ['h_init_km'], _density(vstudy, ht_grid, table)))

        row = {'group': group, 'label': label}
        for ht in (10e3, 60e3):
            row['density_vs_nominal_{:.0f}km_percent'.format(ht/1000)] = float(100*(_density(vstudy, ht, table)
                /_density(study, ht, True) - 1))
        row.update({
            'start_ht_km': summ['h_init_km'],
            'begin_ht_km': summ['begin_ht_km'],
            'peak_abs_mag': summ['peak_abs_mag'],
            'peak_ht_km': summ['peak_ht_km'],
            'n_entries_performed_to_lowest_ground': n_lowest,
            'n_entries_performed_above_mean_surface': n_mean,
            'main_ablation_end_km': end['ablation_end_km'],
            'main_ablation_end_mass_kg': None if end['ablation_end_km'] is None else end['mass_kg'],
            'main_mean_surface_velocity_kms': at_mean['velocity_kms'] if arrives else None,
            'main_mean_surface_mass_kg': at_mean['mass_kg'] if arrives else None,
            'surface_fraction_arrives_ablating': areaFractionAbove(study.terrain['hypsometry'], ht_end),
            'surface_fraction_is_lower_bound': end['ablation_end_km'] is None,
            })
        rows.append(row)

        print("Atmosphere variant done: {:s} / {:s}".format(group, label))

    # Variants with the same numbers as an earlier one: by how much their profiles differ below the start height
    numbers = [tuple(v for k, v in row.items() if k not in ('group', 'label')) for row in rows]
    for i, row in enumerate(rows):
        row['note'] = ''
        j = next((j for j in range(i) if numbers[j] == numbers[i]), None)
        if j is not None:
            diff = 100*np.max(np.abs(profiles[i][1]/profiles[j][1] - 1))
            how = 'are the same' if diff == 0 else 'differ by at most {:.2g}%'.format(diff)
            row['note'] = "same numbers as '{:s}': the profiles {:s} below the start height ({:.1f} km)".format(
                rows[j]['label'], how, profiles[i][0])

    return rows


def figAtmosphereSensitivity(study, rows, out_dir):
    """ 10. Sensitivity of the planet results to the atmosphere: one row per variant, grouped, one panel per
    quantity, with the nominal value as a vertical line. """

    planet = study.planet['name']
    n_entries = len(study.const_earth.fragmentation_entries)

    # (key, title, scale, x range): a number is the minimum span centred on the nominal value, so that small
    #   differences also look small; a tuple is a fixed range (beyond 100% so that markers there are whole)
    columns = [
        ('density_vs_nominal_10km_percent', 'Density at 10 km\nvs nominal (%)', 1, 20.0),
        ('density_vs_nominal_60km_percent', 'Density at 60 km\nvs nominal (%)', 1, 40.0),
        ('begin_ht_km', 'Begin height\n(km)', 1, 6.0),
        ('peak_abs_mag', 'Peak absolute\nmagnitude', 1, 1.0),
        ('peak_ht_km', 'Peak height\n(km)', 1, 6.0),
        ('n_entries_performed_above_mean_surface', 'Entries performed above\nthe mean surface (of {:d})'.format(
            n_entries), 1, (-0.5, n_entries + 0.5)),
        ('main_mean_surface_mass_kg', 'Main fragment mass at the\nmean surface (kg)', 1, 0.2),
        ('main_mean_surface_velocity_kms', 'Arrival speed at the\nmean surface (km/s)', 1, 1.5),
        ('surface_fraction_arrives_ablating', 'Surface reached still\nablating (%; >: at least)', 100,
            (0.0, 104.0)),
        ]

    # Row positions: a header per group, then its variants
    y_pos, y_labels, bold = [], [], []
    positions = {}
    y = 0.0
    for group in dict.fromkeys(r['group'] for r in rows):
        y_pos.append(y)
        y_labels.append(group)
        bold.append(True)
        y += 1.0
        for i, r in enumerate(rows):
            if r['group'] == group:
                positions[i] = y
                y_pos.append(y)
                y_labels.append(r['label'])
                bold.append(False)
                y += 1.0
        y += 0.4

    nominal = rows[0]

    fig, axes = plt.subplots(1, len(columns), figsize=(19, 0.33*y + 1.6), sharey=True)

    for ax, (key, title, scale, x_range) in zip(axes, columns):

        if nominal[key] is not None:
            ax.axvline(scale*nominal[key], color=COLOR_PLANET, linewidth=1.0, alpha=0.6, zorder=1)

        # A lower bound of the surface fraction as a '>' marker
        for i, r in enumerate(rows):
            if r[key] is None:
                continue
            is_nominal = (i == 0)
            bound = (key == 'surface_fraction_arrives_ablating') and r['surface_fraction_is_lower_bound']
            ax.scatter(scale*r[key], positions[i], s=46 if is_nominal else 24, color=COLOR_PLANET, zorder=3,
                edgecolors='black' if is_nominal else 'none', linewidths=0.8, marker='>' if bound else 'o')

        # A density cannot be lower by more than 100%
        if isinstance(x_range, tuple):
            ax.set_xlim(*x_range)
        else:
            values = [scale*r[key] for r in rows if r[key] is not None]
            centre = scale*nominal[key]
            half = max(x_range/2, max(abs(v - centre) for v in values)*1.1)
            lo = centre - half
            if key.startswith('density_vs_nominal'):
                lo = max(lo, -100.0 - 0.05*half)
            ax.set_xlim(lo, centre + half)

        ax.set_title(title, fontsize=9)
        ax.tick_params(axis='x', labelsize=8)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3))
        # Brighter to the right, as in the other figures of magnitudes
        if key == 'peak_abs_mag':
            ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.1f'))
            ax.invert_xaxis()
        ax.grid(axis='y', visible=False)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(y_labels, fontsize=8.5)
    for tick, is_bold in zip(axes[0].get_yticklabels(), bold):
        if is_bold:
            tick.set_fontweight('bold')
    axes[0].invert_yaxis()
    axes[0].tick_params(axis='y', length=0)

    fig.suptitle('{:s} atmosphere: effect on the results (nominal speed and zenith angle; the circled point and '
        'the vertical line are the nominal atmosphere)'.format(planet), fontsize=10, x=0.01, ha='left')

    fig.tight_layout()
    return _save(fig, out_dir, 'fig10_atmosphere_sensitivity')


def _sweepRow(study, res, zenith, v_entry, run_key):
    """ Numbers of one entry angle sweep run, and the impact condition rows of its pieces. """

    summ = runSummary(res, study.mag_beg, study.mag_end)
    end = mainEnd(res)
    arrivals = arrivalStates(res)

    band = study.terrain['band_m']
    datum = study.terrain['datum_elevation_m']
    hyps = study.terrain['hypsometry']

    # Fraction of the surface higher than where the main fragment stops ablating, i.e. reached still ablating: a
    #   lower bound (the surface above the lowest ground) if it is still ablating there
    if end['ablation_end_km'] is None:
        surface_fraction = areaFractionAbove(hyps, band[0])
    else:
        surface_fraction = areaFractionAbove(hyps, end['ablation_end_km']*1000)

    # Arrival of the main fragment at the mean surface and its range over the band
    at_mean = next(a for a in arrivals if a['ground_m'] == 0.0)
    arrival_mean = at_mean['main'] if at_mean['main']['fate'] == 'arrives ablating' else None

    def _arrivalRange(ground_lo, ground_hi):
        mains = [a['main'] for a in arrivals if (ground_lo <= a['ground_m'] <= ground_hi)
            and (a['main']['fate'] == 'arrives ablating')]
        if not mains:
            return None
        return {field: (min(m[field] for m in mains), max(m[field] for m in mains))
            for field in ('mass_kg', 'velocity_kms', 'impact_angle_deg', 'kinetic_energy_MJ')}

    # Over the whole band, and split at the mean surface (higher and lower terrain)
    arrival_range = _arrivalRange(band[0], band[1])
    arrival_range_above = _arrivalRange(0.0, band[1])
    arrival_range_below = _arrivalRange(band[0], 0.0)

    others_mean = [p for p in at_mean['pieces_arriving'] if not p['main']]
    others_ended = [p for p in at_mean['pieces_ended_above'] if not p['main']]

    n_lowest, n_mean = entriesPerformed(res)
    row = {
        'zenith_deg': math.degrees(zenith),
        'v_entry_kms': v_entry/1000,
        'n_entries_performed_to_lowest_ground': n_lowest,
        'n_entries_performed_above_mean_surface': n_mean,
        'peak_abs_mag': summ['peak_abs_mag'],
        'peak_ht_km': summ['peak_ht_km'],
        'begin_ht_km': summ['begin_ht_km'],
        'max_main_dyn_pressure_kPa': summ['max_main_dyn_pressure_kPa'],
        'main_ablation_end_km': end['ablation_end_km'],
        'surface_fraction_arrives_ablating': surface_fraction,
        'surface_fraction_is_lower_bound': end['ablation_end_km'] is None,
        'arrival_mean': arrival_mean,
        'arrival_range': arrival_range,
        'arrival_range_above': arrival_range_above,
        'arrival_range_below': arrival_range_below,
        'other_pieces_arriving_mean_surface': int(sum(p['number'] for p in others_mean)),
        'other_pieces_arriving_mean_surface_kg': float(sum(p['number']*p['mass_kg'] for p in others_mean)),
        'other_pieces_ended_above_mean_surface': int(sum(p['number'] for p in others_ended)),
        }

    impact_rows = []
    for a in arrivals:
        for p in a['pieces_arriving']:
            impact_rows.append({
                'run': run_key,
                'v_entry_kms': round(v_entry/1000, 3),
                'zenith_start_deg': round(math.degrees(zenith), 2),
                'ground_elevation_km': a['ground_m']/1000,
                'ground_elevation_above_areoid_km': (a['ground_m'] + datum)/1000,
                'piece': 'main' if p['main'] else 'fragment',
                'number': p['number'],
                'mass_kg': p['mass_kg'],
                'bulk_density_kg_m3': p['bulk_density_kg_m3'],
                'diameter_m': p['diameter_m'],
                'impact_speed_kms': p['velocity_kms'],
                'impact_angle_deg': p['impact_angle_deg'],
                'kinetic_energy_MJ': p['kinetic_energy_MJ'],
                })

    return row, impact_rows


def _flatRow(row):
    """ Sweep row for the CSV table: the arrival dictionaries flattened. """

    flat = {k: v for k, v in row.items() if k not in ('arrival_mean', 'arrival_range', 'arrival_range_above',
        'arrival_range_below')}
    for field in ('mass_kg', 'velocity_kms', 'impact_angle_deg', 'kinetic_energy_MJ'):
        flat['main_arrival_mean_surface_' + field] = None if row['arrival_mean'] is None \
            else row['arrival_mean'][field]
        flat['main_arrival_band_min_' + field] = None if row['arrival_range'] is None \
            else row['arrival_range'][field][0]
        flat['main_arrival_band_max_' + field] = None if row['arrival_range'] is None \
            else row['arrival_range'][field][1]

    return flat


def _writeCsv(path, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()})


def makeFigureSet(study, out_dir, compare=(), zenith_grid=None, atm_variants=None):
    """ Run the planet simulations of the study and write the figures, tables and a JSON with the numbers.

    Arguments:
        study: [SimpleNamespace] From PlanetEntry.setupStudy (with a terrain band).
        out_dir: [str] Output directory.

    Keyword arguments:
        compare: [list] (label, heights from the mean surface in m, densities) of other atmosphere profiles to
            compare with in figure 2.
        zenith_grid: [ndarray] Zenith angles at the start height (deg) for the entry angle sweep.
        atm_variants: [list] Atmosphere variants for figure 10 (see parseAtmosphereVariant); the first one should
            be the nominal atmosphere.

    Return:
        [dict] Numbers and output paths.

    """

    _setStyle()
    os.makedirs(out_dir, exist_ok=True)

    if study.terrain is None:
        raise ValueError("The figure set needs a planet with a terrain band (atmosphere referenced to the areoid)")

    if zenith_grid is None:
        zenith_grid = np.arange(15, 72.1, 3.0)

    planet = study.planet
    env = study.env
    speeds = {'nominal': study.v_inf_nominal, 'slowest': env['v_inf_min'], 'fastest': env['v_inf_max']}

    # Runs at the observed zenith angle
    runs = {key: runSim(planetConstants(study, v_inf=v_inf)) for key, v_inf in speeds.items()}

    # Entry angle sweep (the observed zenith angle included, grid points closer than 0.5 deg to it left out)
    z_nominal = math.degrees(study.zenith_angle)
    zenith_grid = np.asarray(zenith_grid, dtype=float)
    zeniths = np.sort(np.r_[zenith_grid[np.abs(zenith_grid - z_nominal) >= 0.5], z_nominal])
    sweep = {}
    impact_rows = []
    for key, v_inf in speeds.items():
        v_entry = entrySpeed(v_inf, planet['gm'], planet['radius'], study.h_init)
        sweep[key] = []
        for z in zeniths:
            res = runSim(planetConstants(study, v_inf=v_inf, zenith_angle=math.radians(z)))
            row, rows_impact = _sweepRow(study, res, math.radians(z), v_entry, key)
            sweep[key].append(row)
            impact_rows += rows_impact
        print("Entry angle sweep done: {:s}".format(key))


    ### Tables ###

    frag_rows = []
    for i, entry_e in enumerate(study.results_earth.const.fragmentation_entries):
        row = {
            'entry': i,
            'type': entry_e.frag_type,
            'name': getattr(entry_e, 'name', None),
            'parent': getattr(entry_e, 'parent', None),
            'mass_percent': entry_e.mass_percent,
            'number': entry_e.number,
            'earth_ht_km': entry_e.fragmentation_height/1000 if entry_e.done else None,
            'dyn_pressure_kPa': entry_e.dyn_pressure/1000 if entry_e.done else None,
            'earth_velocity_kms': entry_e.velocity/1000 if entry_e.done else None,
            }
        for key in ('nominal', 'slowest', 'fastest'):
            entry_p = runs[key].const.fragmentation_entries[i]
            row['{:s}_{:s}_ht_km'.format(planet['name'].lower(), key)] = \
                entry_p.fragmentation_height/1000 if entry_p.done else None
        frag_rows.append(row)

    run_rows = []
    for name, res in [('Earth', study.results_earth)] + [(planet['name'] + ' ' + key, runs[key])
        for key in ('nominal', 'slowest', 'fastest')]:

        summ = runSummary(res, study.mag_beg, study.mag_end)
        end = mainEnd(res)
        n_lowest, n_mean = entriesPerformed(res)

        # Still luminous at the lowest ground: the end height is an upper bound and the duration a lower bound. The
        #   final state of the main fragment is where its ablation ends, or at the lowest ground
        row = {
            'run': name,
            'v_entry_kms': summ['v_init_kms'],
            'start_ht_km': summ['h_init_km'],
            'zenith_start_deg': summ['zenith_angle_deg'],
            'begin_ht_km': summ['begin_ht_km'],
            'end_ht_km': summ['end_ht_km'],
            'luminous_duration_s': summ['luminous_duration_s'],
            'luminous_at_lowest_ground': bool(summ['luminous_at_bottom']),
            'peak_abs_mag': summ['peak_abs_mag'],
            'peak_ht_km': summ['peak_ht_km'],
            'max_main_dyn_pressure_kPa': summ['max_main_dyn_pressure_kPa'],
            'max_main_dyn_pressure_ht_km': summ['max_main_dyn_pressure_ht_km'],
            'n_entries_performed_to_lowest_ground': n_lowest,
            'n_entries_performed_above_mean_surface': n_mean,
            'main_ablation_end_km': end['ablation_end_km'],
            'main_ablation_end_or_lowest_ground_mass_kg': end['mass_kg'],
            'main_ablation_end_or_lowest_ground_velocity_kms': end['velocity_kms'],
            }

        # The Earth main fragment stops ablating in the air: its final state is in the ablation end columns
        if name == 'Earth':
            row.update({'main_mean_surface_fate': 'ablation ended above', 'main_mean_surface_mass_kg': None,
                'main_mean_surface_velocity_kms': None, 'main_mean_surface_impact_angle_deg': None})
        else:
            at_mean = next(a for a in arrivalStates(res) if a['ground_m'] == 0.0)['main']
            row.update({
                'main_mean_surface_fate': at_mean['fate'],
                'main_mean_surface_mass_kg': at_mean.get('mass_kg'),
                'main_mean_surface_velocity_kms': at_mean.get('velocity_kms'),
                'main_mean_surface_impact_angle_deg': at_mean.get('impact_angle_deg'),
                })

        run_rows.append(row)

    sweep_rows = [dict(run=key, **_flatRow(row)) for key in ('nominal', 'slowest', 'fastest') for row in sweep[key]]

    _writeCsv(os.path.join(out_dir, 'table1_fragmentation_mapping.csv'), frag_rows)
    _writeCsv(os.path.join(out_dir, 'table2_run_summary.csv'), run_rows)
    _writeCsv(os.path.join(out_dir, 'table3_entry_angle_sweep.csv'), sweep_rows)
    _writeCsv(os.path.join(out_dir, 'table4_impact_conditions.csv'), impact_rows)

    ### ###


    ### Figures ###

    figures = {
        'fig01': figEarthReference(study, out_dir),
        'fig02': figAtmospheres(study, out_dir, compare=compare),
        'fig03': figEntrySpeed(study, out_dir),
        'fig04': figLightCurves(study, runs, out_dir),
        'fig05': figDynamicPressure(study, runs, out_dir),
        'fig06': figSpeedMass(study, runs, out_dir),
        'fig07': figBeginEnd(study, runs, out_dir),
        'fig08': figOutcome(study, sweep, out_dir),
        'fig09': figArrival(study, sweep, out_dir),
        }

    atm_rows = None
    if atm_variants:
        atm_rows = atmosphereVariantRows(study, atm_variants)
        _writeCsv(os.path.join(out_dir, 'table5_atmosphere_sensitivity.csv'), atm_rows)
        figures['fig10'] = figAtmosphereSensitivity(study, atm_rows, out_dir)

    ### ###


    terrain = {k: v for k, v in study.terrain.items() if k != 'hypsometry'}
    numbers = {
        'kinematics': study.kinematics,
        'validation': study.validation,
        'terrain': terrain,
        'mag_threshold_begin': study.mag_beg,
        'mag_threshold_end': study.mag_end,
        'fragmentation_mapping': frag_rows,
        'runs': run_rows,
        'entry_angle_sweep': sweep_rows,
        'atmosphere_sensitivity': atm_rows,
        'figures': figures,
        }

    with open(os.path.join(out_dir, 'numbers.json'), 'w') as f:
        json.dump(numbers, f, indent=2, default=float)

    return numbers



if __name__ == "__main__":

    arg_parser = argparse.ArgumentParser(description="Figure set of a PlanetEntry study.")

    arg_parser.add_argument('json', metavar='SIM_FIT_JSON', help="MetSim fit (sim_fit JSON).")
    arg_parser.add_argument('--pickle', required=True, help="Trajectory pickle of the event.")
    arg_parser.add_argument('--ht-beg', type=float, default=None, help=HT_BEG_HELP)
    arg_parser.add_argument('--lc', default=None, help="Light curve CSV used for the fit.")
    arg_parser.add_argument('--planet', default='Mars')
    arg_parser.add_argument('--atm', default=None, help="Atmosphere profile CSV, overrides the planet default.")
    arg_parser.add_argument('--compare', action='append', default=[], help="Another atmosphere profile to compare "
        "with, as 'label|path|offset_m' (offset added to the file heights to get heights from the mean surface). "
        "Can be repeated.")
    arg_parser.add_argument('--atm-variant', action='append', default=[], help="Atmosphere variant for figure 10, "
        "as 'group|label|path|to_areoid[|poly]' (path 'nominal' for the planet default; to_areoid is added to the "
        "table heights to get heights above the areoid). The first one should be the nominal. Can be repeated.")
    arg_parser.add_argument('--out', required=True, help="Output directory.")

    cml_args = arg_parser.parse_args()

    study = setupStudy(cml_args.json, cml_args.pickle, lc_path=cml_args.lc, planet_name=cml_args.planet,
        atm_csv=cml_args.atm, ht_beg=htBeg(cml_args.ht_beg))

    compare = [loadCompareProfile(spec) for spec in cml_args.compare]

    atm_variants = [parseAtmosphereVariant(spec) for spec in cml_args.atm_variant]

    numbers = makeFigureSet(study, cml_args.out, compare=compare, atm_variants=atm_variants)

    print("Figures and tables written to {:s}".format(os.path.abspath(cml_args.out)))
