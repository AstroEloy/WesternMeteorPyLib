""" Dark flight and craters of the runs of a PlanetEntryMonteCarlo study. Where the ablation of the main fragment ends
above the ground, its dark flight down to every lower ground elevation is integrated with OpenDarkflight (planets
branch, run in its own environment by PlanetEntryDarkFlightODF), from the state where MetSim stops: height, speed,
flight path angle, mass, and the drag of MetSim there (the dark flight starts with the same ballistic coefficient;
see PlanetEntryDarkFlightODF). Each run keeps its own atmosphere (season and local time, rebuilt from the Monte Carlo's
atmosphere_sources.json and seed), with the temperature of the nominal profile. There is no wind (the dark flights
of the crater clusters, PlanetEntryClusters, have the wind of the Mars Climate Database).

Every ground elevation of every run then has one of these fates for the main fragment:
    - 'ablating': it reaches the ground still ablating (at least the end-of-ablation speed, 2.5 km/s);
    - 'dark_fast': ablation ended above, it lands at 1.5 km/s or faster (above the survival speed of stones,
      Chappelow & Sharpton 2006: the impactor is destroyed);
    - 'dark_crater': ablation ended above, it lands at 0.5-1.5 km/s (still a hypervelocity crater, Popova et al. 2003);
    - 'dark_soft': ablation ended above, it lands slower than 0.5 km/s (no crater: a meteorite on the ground);
    - 'escaped': it leaves the atmosphere;
    - 'ablated': it is fully ablated;
    - 'climbing': ablation ended above while the fragment was climbing (a grazing path past its lowest point): it is
      not flown, as OpenDarkflight integrates in height downwards and its speed grows without limit.
The crater of every impact of at least 0.5 km/s is computed with PlanetEntryCraters (main fragment only).

Outputs (in --out, per Monte Carlo label): darkflight_cases.npz (hand-over states), darkflight_<mode>.npz
(OpenDarkflight results) and fates_<mode>.npz (per run and elevation); and table11_darkflight_craters.csv / .json
with the probabilities (averaged over the surface) and the distributions, and figure 20.

References:
    Chappelow, J. E., Sharpton, V. L. (2006). Atmospheric variations and meteorite production on Mars. Icarus,
    184(2), 424-435.

    Popova, O., Nemtchinov, I., Hartmann, W. K. (2003). Bolides in the present and past martian atmosphere and effects
    on cratering processes. Meteoritics & Planetary Science, 38(6), 905-925.

Usage example:

    python -m wmpl.MetSim.PlanetEntryDarkFlight winchcombe/20210228_215416_sim_fit_latest.json \\
        --pickle winchcombe/20210228_215416_trajectory.pickle --mc winchcombe/mars_entry_newMetSim/monte_carlo \\
        --odf-python /opt/miniconda3/envs/opendf/bin/python --odf-path ../OpenDarkflight \\
        --out winchcombe/mars_entry_newMetSim/darkflight/dyn_pressure

"""

from __future__ import print_function, division, absolute_import

import argparse
import csv
import json
import math
import os
import subprocess
import sys

import numpy as np

from wmpl.MetSim.PlanetEntry import setupStudy, loadAtmosphereTable
from wmpl.MetSim.PlanetEntry import HT_BEG_HELP, htBeg
from wmpl.MetSim.PlanetEntryMonteCarlo import loadMonteCarlo, loadAtmosphereSources, MarsAtmosphereModel, \
    sampleInputs, terrainLevels, OUTCOMES, MIN_PIECE_MASS, weightedQuantiles
from wmpl.MetSim.PlanetEntryCraters import craterDiameter, MARS_REGOLITH, MIN_CRATER_SPEED
from wmpl.Utils.Plotting import histogramEdges


# Fates of the main fragment at a ground elevation (see the module description)
FATES = ('ablating', 'dark_fast', 'dark_crater', 'dark_soft', 'escaped', 'ablated', 'climbing')

# Landing speeds separating the dark-flight fates (m/s): stony impactors are destroyed above 1.5 km/s
#   (Chappelow & Sharpton 2006), and no hypervelocity crater forms below 0.5 km/s (Popova et al. 2003)
SURVIVAL_SPEED = 1500.0

# The dark flight is integrated in an atmosphere grid up to this height above the mean surface (m)
DARK_TOP = 60e3

# The runner (it needs only numpy and opendf)
RUNNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'PlanetEntryDarkFlightODF.py')


def gammaAfterEntries(const, n_done):
    """ Drag coefficient Gamma of the main fragment after the first n_done fragmentation entries (in the Earth order,
    which is also the order in which every trigger performs them): the 'A' entries and the 'M' entries of the main
    fragment (without a parent) with a gamma change it. """

    gamma = const.gamma
    for entry in const.fragmentation_entries[:int(n_done)]:
        if (entry.gamma is not None) and ((entry.frag_type == 'A') \
            or ((entry.frag_type == 'M') and (getattr(entry, 'parent', None) is None))):
            gamma = entry.gamma

    return gamma


def nominalTemperature(planet, atm_ht):
    """ Temperature of the nominal atmosphere profile (K) on a grid of heights from the mean surface, constant below
    and above the table. """

    profile = loadAtmosphereTable(planet['atm_csv'], return_all=True)
    ht = profile['ht'] - planet['datum_elevation']
    order = np.argsort(ht)

    return np.interp(atm_ht, ht[order], profile['T'][order])


def rebuildAtmosphere(study, mc_dir, levels):
    """ The atmosphere model of a Monte Carlo, from its atmosphere_sources.json (as in PlanetEntryMonteCarlo). """

    src = loadAtmosphereSources(mc_dir)

    seasons = [(float(ls), path, float(dz)) for ls, path, dz in src['seasons']]
    local_times = [(float(lt), path, float(dz)) for lt, path, dz in src['local_times']]
    storm = None if src['dust_storm'] is None else (src['dust_storm'][0], src['dust_storm'][1],
        float(src['dust_storm'][2]))

    return MarsAtmosphereModel(study.planet, seasons, local_times, levels[-1] - 500.0, src['season_local_time_h'],
        dust_storm=storm, latitude_seasons=src['latitude_seasons'], latitude_storms=src['latitude_storms'])


def handoverCases(study, data, log_rho, atm_ht):
    """ Input of the dark flight: one case per run whose main fragment ends its ablation above the lowest ground
    elevation (see PlanetEntryDarkFlightODF.CASE_KEYS), with heights converted to the areoid.

    Arguments:
        study: [Study] See PlanetEntry.setupStudy.
        data: [dict] Monte Carlo runs (loadMonteCarlo).
        log_rho: [ndarray] (n_runs, len(atm_ht)) log10 density of every run (sampleInputs with the same seed).
        atm_ht: [ndarray] Heights of the atmosphere grid from the mean surface (m).

    Return:
        [dict] Arrays of the cases and the common grids.

    """

    levels = data['levels_m']
    datum = study.planet['datum_elevation']
    const = study.const_earth

    dark = (data['main_reason'] == 'v_kill') & (data['main_end_ht_m'] > levels[-1])
    idx = np.nonzero(dark)[0]

    angle = np.full(len(idx), np.nan)
    for j, i in enumerate(idx):
        k = np.nonzero(data['state'][i] == OUTCOMES.index('dark'))[0]
        angle[j] = data['main_impact_angle_deg'][i, k[0]]

    gamma = np.array([gammaAfterEntries(const, n) for n in data['n_fragmentations'][idx]])
    k_metsim = gamma*const.shape_factor*const.rho**(-2/3)

    grid = atm_ht <= DARK_TOP

    return {
        'index': idx,
        'ht_areoid_m': data['main_end_ht_m'][idx] + datum,
        'vel_ms': data['main_end_velocity_kms'][idx]*1000,
        'path_angle_deg': angle,
        'mass_kg': data['main_end_mass_kg'][idx],
        'gamma_metsim': gamma,
        'k_metsim': k_metsim,
        'density_kgm3': np.full(len(idx), float(const.rho)),
        'levels_areoid_m': levels + datum,
        'atm_ht_areoid_m': atm_ht[grid] + datum,
        'log10_rho': log_rho[idx][:, grid],
        'temp_K': nominalTemperature(study.planet, atm_ht[grid]),
        }


def runOpenDarkflight(cases_path, out_path, odf_python, odf_path=None, mode='k_matched', dh=10.0, nproc=3):
    """ Run PlanetEntryDarkFlightODF in the OpenDarkflight environment (odf_python), with odf_path (the directory
    holding the opendf package of the planets branch) first on its path. """

    env = dict(os.environ)
    if odf_path:
        env['PYTHONPATH'] = os.path.abspath(odf_path) + ((os.pathsep + env['PYTHONPATH'])
            if env.get('PYTHONPATH') else '')
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env.setdefault(var, '1')

    subprocess.run([odf_python, RUNNER, cases_path, out_path, '--mode', mode, '--dh', str(dh), '--nproc',
        str(nproc)], env=env, check=True)


def groundFates(data, cases, dark, rho_impactor):
    """ Fate, landing speed, angle and mass of the main fragment, and its crater, at every ground elevation of every
    run (arrays (n_runs, n_levels)); see the module description. """

    n, n_lev = data['state'].shape
    fate = np.full((n, n_lev), FATES.index('ablated'), dtype=np.int8)
    speed = np.full((n, n_lev), np.nan)
    angle = np.full((n, n_lev), np.nan)
    mass = np.full((n, n_lev), np.nan)
    time_s = np.full((n, n_lev), np.nan)
    distance = np.full((n, n_lev), np.nan)

    state = data['state']
    arrives = state == OUTCOMES.index('arrives')
    fate[arrives] = FATES.index('ablating')
    speed[arrives] = data['main_velocity_kms'][arrives]*1000
    angle[arrives] = data['main_impact_angle_deg'][arrives]
    mass[arrives] = data['main_mass_kg'][arrives]
    fate[state == OUTCOMES.index('escaped')] = FATES.index('escaped')

    row = {int(i): j for j, i in enumerate(dark['index'])}
    for i in np.nonzero(np.any(state == OUTCOMES.index('dark'), axis=1))[0]:
        j = row[int(i)]
        k = state[i] == OUTCOMES.index('dark')

        # Climbing at the hand-over: not flown (the flight in height diverges)
        if cases['path_angle_deg'][j] <= 0:
            fate[i, k] = FATES.index('climbing')
            continue

        speed[i, k] = dark['vel_ms'][j][k]
        angle[i, k] = dark['angle_deg'][j][k]
        mass[i, k] = cases['mass_kg'][j]
        time_s[i, k] = dark['time_s'][j][k]
        distance[i, k] = dark['distance_m'][j][k]

        v = speed[i, k]
        if np.any(~np.isfinite(v)):
            raise ValueError("The dark flight of run {:d} does not reach every lower ground elevation".format(i))
        fate[i, k] = np.where(v >= SURVIVAL_SPEED, FATES.index('dark_fast'),
            np.where(v >= MIN_CRATER_SPEED, FATES.index('dark_crater'), FATES.index('dark_soft')))

    craters = {name: craterDiameter(mass, speed, angle, rho_impactor, params=name) for name in MARS_REGOLITH}

    return {'fate': fate, 'speed_ms': speed, 'angle_deg': angle, 'mass_kg': mass, 'time_s': time_s,
        'distance_m': distance, 'crater_m': craters}


def summarizeFates(fates, weights):
    """ Probabilities of the fates averaged over the surface (mean and standard error over the runs) and the
    distributions (5/16/50/84/95 %, weighted by the surface area) of the landing speed, crater diameter, flight
    time and distance from the end of the ablation. """

    n = fates['fate'].shape[0]
    quants = (0.05, 0.16, 0.5, 0.84, 0.95)
    w = np.broadcast_to(weights, fates['fate'].shape)

    def _prob(mask):
        per_run = mask.astype(np.float64).dot(weights)
        return {'p': float(np.mean(per_run)), 'se': float(np.std(per_run, ddof=1)/math.sqrt(n))}

    def _dist(values, mask):
        ok = mask & np.isfinite(values)
        return weightedQuantiles(values[ok], w[ok], quants) if np.any(ok) else [None]*len(quants)

    fate = fates['fate']
    out = {'fates': {name: _prob(fate == k) for k, name in enumerate(FATES)}}
    out['fates']['dark_any'] = _prob(np.isin(fate, [FATES.index(f) for f in ('dark_fast', 'dark_crater',
        'dark_soft')]))
    out['fates']['crater'] = _prob(fates['speed_ms'] >= MIN_CRATER_SPEED)
    out['quantiles'] = list(quants)

    dark = np.isin(fate, [FATES.index(f) for f in ('dark_fast', 'dark_crater', 'dark_soft')])
    impact = fates['speed_ms'] >= MIN_CRATER_SPEED
    out['dark_landing_speed_kms'] = _dist(fates['speed_ms']/1000, dark)
    out['dark_landing_angle_deg'] = _dist(fates['angle_deg'], dark)
    out['dark_flight_time_s'] = _dist(fates['time_s'], dark)
    out['dark_flight_distance_km'] = _dist(fates['distance_m']/1000, dark)
    out['impact_speed_kms'] = _dist(fates['speed_ms']/1000, impact)
    for name, diam in fates['crater_m'].items():
        out['crater_m_' + name] = _dist(diam, impact)
        out['fates']['crater_1m_' + name] = _prob(diam >= 1.0)

    return out


def otherDarkPieces(data):
    """ Pieces of at least 1 g of the fragments other than the main one whose ablation ends in the air, at every
    ground elevation of every run of a Monte Carlo (which counts them together with the main fragment): the share of
    the runs and of the surface with at least one (mean and standard error over the runs), and the distributions
    (5/16/50/84/95 %, weighted by the surface area) of their number and total mass where there is one.

    Arguments:
        data: [dict] Monte Carlo runs (loadMonteCarlo).

    Return:
        [dict] 'any' (p, se), 'number' and 'mass_kg' (quantiles).

    """

    weights = data['level_weights']
    n = len(data['ls'])
    quants = (0.05, 0.16, 0.5, 0.84, 0.95)

    # The main fragment is one of the pieces whose ablation ends above the ground where its state is dark
    main = (data['state'] == OUTCOMES.index('dark')) & (data['main_mass_kg'] >= MIN_PIECE_MASS)
    number = data['n_pieces_dark'] - main.astype(np.int64)
    mass = data['mass_pieces_dark_kg'] - np.where(main, data['main_mass_kg'], 0.0)

    per_run = (number > 0).astype(np.float64).dot(weights)
    some = number > 0
    w = np.broadcast_to(weights, some.shape)[some]

    return {
        'any': {'p': float(np.mean(per_run)), 'se': float(np.std(per_run, ddof=1)/math.sqrt(n))},
        'number': weightedQuantiles(number[some], w, quants) if np.any(some) else [None]*len(quants),
        'mass_kg': weightedQuantiles(mass[some], w, quants) if np.any(some) else [None]*len(quants),
        }


def writeSummary(summaries, out_dir):
    """ Table 11 (CSV and JSON): one column per Monte Carlo. """

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'table11_darkflight_craters.json'), 'w') as f:
        json.dump(summaries, f, indent=2)

    labels = list(summaries.keys())
    rows = [('Runs', [summaries[lab]['n_runs'] for lab in labels])]
    names = {'ablating': 'Main mass reaches the ground still ablating (%)',
        'dark_any': 'Main mass: ablation ends in the air, dark flight to the ground (%)',
        'dark_fast': '  ... main mass landing at 1.5 km/s or faster, impactor destroyed (%)',
        'dark_crater': '  ... main mass landing at 0.5-1.5 km/s, hypervelocity crater (%)',
        'dark_soft': '  ... main mass landing slower than 0.5 km/s, no crater: a meteorite (%)',
        'escaped': 'Main mass leaves the atmosphere (%)',
        'climbing': 'Main mass: ablation ends while climbing, not flown (%)',
        'crater': 'Main mass: impact of at least 0.5 km/s, a crater (%)'}
    for key, label in names.items():
        rows.append((label, ['{:.1f} +- {:.1f}'.format(100*summaries[lab]['fates'][key]['p'],
            100*summaries[lab]['fates'][key]['se']) for lab in labels]))

    def _q(values, fmt):
        return ' / '.join('-' if v is None else fmt.format(v) for v in (values[0], values[2], values[4]))

    for key, label, fmt in (('dark_landing_speed_kms', 'Main mass: dark-flight landing speed (km/s)', '{:.2f}'),
        ('dark_landing_angle_deg', 'Main mass: dark-flight landing angle from the horizontal (deg)', '{:.0f}'),
        ('dark_flight_time_s', 'Main mass: dark-flight duration (s)', '{:.0f}'),
        ('dark_flight_distance_km', 'Main mass: dark-flight ground distance (km)', '{:.1f}'),
        ('impact_speed_kms', 'Main mass: impact speed of its craters (km/s)', '{:.2f}')) \
        + tuple(('crater_m_' + name, 'Crater rim diameter of the main mass, {:s} (m)'.format(REGOLITH_NAMES[name]),
            '{:.2f}') for name in TABLE11_REGOLITH):
        rows.append((label + ' 5/50/95%', [_q(summaries[lab][key], fmt) for lab in labels]))

    for name in TABLE11_REGOLITH:
        rows.append(('Crater of the main mass of at least 1 m, {:s} (% of the runs and of the surface)'.format(
            REGOLITH_NAMES[name]), ['{:.1f}'.format(100*summaries[lab]['fates']['crater_1m_' + name]['p'])
            for lab in labels]))

    # The pieces of the other fragments whose ablation ends in the air (not flown)
    if all('other_pieces_dark' in summaries[lab] for lab in labels):
        others = [summaries[lab]['other_pieces_dark'] for lab in labels]
        rows.append(('Other pieces of at least 1 g ending their ablation in the air, at least one (% of the runs '
            'and of the surface)', ['{:.1f} +- {:.1f}'.format(100*o['any']['p'], 100*o['any']['se'])
            for o in others]))
        rows.append(('  ... their number, where there is one, 5/50/95%', [_q(o['number'], '{:.3g}')
            for o in others]))
        rows.append(('  ... their total mass (kg), where there is one, 5/50/95%', [_q(o['mass_kg'], '{:.3g}')
            for o in others]))

    with open(os.path.join(out_dir, 'table11_darkflight_craters.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Quantity'] + labels)
        for label, vals in rows:
            writer.writerow([label] + vals)


# Readable names of the target parameter sets (PlanetEntryCraters.MARS_REGOLITH)
REGOLITH_NAMES = {'williams2014': 'Williams et al. 2014 regolith', 'kite2014': 'Kite et al. 2014 regolith',
    'collins2022': 'Collins et al. 2022 soil'}

# Target parameter sets of table 11 (the crater clusters, PlanetEntryClusters, use the soil of Collins et al. 2022)
TABLE11_REGOLITH = ('williams2014', 'kite2014', 'collins2022')

# Colors of the fates in figure 20
FATE_COLORS ={'ablating': '#e34948', 'dark_fast': '#f0875a', 'dark_crater': '#f5c08a', 'dark_soft': '#2a78d6',
    'escaped': '#8a8984', 'ablated': '#d9d8d3', 'climbing': '#5c5b57'}

FATE_LABELS = {'ablating': 'Arrives still ablating', 'dark_fast': 'Dark flight, lands at 1.5 km/s or faster',
    'dark_crater': 'Dark flight, lands at 0.5-1.5 km/s', 'dark_soft': 'Dark flight, lands below 0.5 km/s (meteorite)',
    'escaped': 'Leaves the atmosphere', 'ablated': 'Fully ablated',
    'climbing': 'Ablation ends while climbing (not flown)'}


def makeDarkFlightFigure(results, out_dir):
    """ Figure 20: (a) landing speed of the main fragment after its dark flight, (b) fates over the surface, (c) rim
    diameter of the craters, for every Monte Carlo and dark flight mode (results[label] = (summary, fates,
    weights)). """

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from wmpl.MetSim.PlanetEntryFigures import _setStyle, _panelLabel, _save, COLOR_PLANET, COLOR_MUTED, COLOR_OBS

    _setStyle()
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={'width_ratios': [1, 1.25, 1]})
    styles = {'dyn_pressure': '-', 'energy_per_mass': '--', 'energy_per_area': ':'}
    colors = {'k_matched': COLOR_PLANET, 'physical': COLOR_MUTED}

    ax = axes[0]
    bins = np.linspace(0, 2.5, 26)
    for label, (summ, fates, weights) in results.items():
        dark = np.isin(fates['fate'], [FATES.index(f) for f in ('dark_fast', 'dark_crater', 'dark_soft')])
        w = np.broadcast_to(weights, dark.shape)[dark]
        hist, edges = np.histogram(fates['speed_ms'][dark]/1000, bins=bins, weights=w)
        hist = hist/len(fates['fate'])/np.diff(edges)
        ax.stairs(hist, edges, color=colors.get(summ['mode'], COLOR_OBS), linestyle=styles.get(summ['trigger'], '-'),
            linewidth=1.6, label=label)
    for v in (MIN_CRATER_SPEED, SURVIVAL_SPEED):
        ax.axvline(v/1000, color=COLOR_OBS, linewidth=0.8, linestyle=':')
    ax.set_xlabel('Landing speed after the dark flight (km/s)')
    ax.set_ylabel('Probability per km/s (over runs and surface)')
    ax.legend(fontsize=8, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=1)
    _panelLabel(ax, 'a')

    ax = axes[1]
    names = list(results.keys())
    for row, label in enumerate(names):
        left = 0.0
        for fate in ('ablating', 'dark_fast', 'dark_crater', 'dark_soft', 'escaped', 'climbing'):
            p = 100*results[label][0]['fates'][fate]['p']
            ax.barh(row, p, left=left, color=FATE_COLORS[fate], edgecolor='white', linewidth=0.6,
                label=FATE_LABELS[fate] if row == 0 else None)
            if p >= 4:
                ax.text(left + p/2, row, '{:.0f}'.format(p), ha='center', va='center', fontsize=8,
                    color='white' if fate in ('ablating', 'dark_soft', 'escaped', 'climbing') else COLOR_OBS)
            left += p
    ax.set_yticks(range(len(names)))
    # Two lines per label: tight_layout gives every gap between the panels the width this one needs
    ax.set_yticklabels([name.replace(', ', ',\n', 1) for name in names], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel('Share of the runs and of the surface (%)')
    ax.legend(fontsize=7.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=1)
    _panelLabel(ax, 'b')

    # Bins over all the craters of every Monte Carlo and mode
    ax = axes[2]
    bins = histogramEdges(np.concatenate([fates['crater_m']['williams2014'].ravel()
        for _, fates, _ in results.values()]), 40)
    for label, (summ, fates, weights) in results.items():
        diam = fates['crater_m']['williams2014']
        ok = np.isfinite(diam)
        w = np.broadcast_to(weights, diam.shape)[ok]
        hist, edges = np.histogram(diam[ok], bins=bins, weights=w)
        hist = hist/len(diam)/np.diff(edges)
        ax.stairs(hist, edges, color=colors.get(summ['mode'], COLOR_OBS), linestyle=styles.get(summ['trigger'], '-'),
            linewidth=1.6, label=label)
    ax.set_xlabel('Crater rim diameter (m), main fragment')
    ax.set_ylabel('Probability per m (over runs and surface)')
    ax.set_ylim(0, 1.3*ax.get_ylim()[1])
    ax.text(0.98, 0.97, 'Lines as in a\n' + REGOLITH_NAMES['williams2014'], transform=ax.transAxes, ha='right',
        va='top', fontsize=8, color=COLOR_OBS)
    _panelLabel(ax, 'c')

    fig.tight_layout()

    return _save(fig, out_dir, 'fig20_darkflight_craters')


def darkFlightStudy(study, mc_dir, out_dir, odf_python, odf_path=None, mode='k_matched', dh=10.0, nproc=3,
    rerun=False):
    """ Dark flight and craters of the climatology Monte Carlo saved in mc_dir.

    Return:
        (summary, fates, weights): [dict] see summarizeFates, [dict] see groundFates, [ndarray] area weights of the
            ground elevations.

    """

    data = loadMonteCarlo(os.path.join(mc_dir, 'mc_climatology.npz'))
    levels, weights = data['levels_m'], data['level_weights']

    atm_model = rebuildAtmosphere(study, mc_dir, levels)
    inputs, log_rho, _ = sampleInputs(study, atm_model, len(data['ls']), np.random.default_rng(int(data['seed'])),
        dust_storm=bool(data['dust_storm']))
    if not (np.array_equal(inputs['zenith_deg'], data['zenith_deg']) and np.array_equal(inputs['ls'], data['ls'])):
        raise ValueError("The resampled entry conditions differ from the saved runs")

    os.makedirs(out_dir, exist_ok=True)
    cases = handoverCases(study, data, log_rho, atm_model.ht)
    cases_path = os.path.join(out_dir, 'darkflight_cases.npz')
    np.savez_compressed(cases_path, **cases)

    dark_path = os.path.join(out_dir, 'darkflight_{:s}.npz'.format(mode))
    if rerun or not os.path.exists(dark_path):
        runOpenDarkflight(cases_path, dark_path, odf_python, odf_path=odf_path, mode=mode, dh=dh, nproc=nproc)

    with np.load(dark_path, allow_pickle=False) as npz:
        dark = {key: npz[key] for key in npz.files}
    if not np.array_equal(dark['index'], cases['index']):
        raise ValueError("The dark flight results are not those of the cases")

    fates = groundFates(data, cases, dark, float(study.const_earth.rho))
    np.savez_compressed(os.path.join(out_dir, 'fates_{:s}.npz'.format(mode)), fate=fates['fate'],
        speed_ms=fates['speed_ms'], angle_deg=fates['angle_deg'], mass_kg=fates['mass_kg'],
        time_s=fates['time_s'], distance_m=fates['distance_m'],
        **{'crater_m_' + name: d for name, d in fates['crater_m'].items()})

    # The hand-over of the main fragments (none if the main fragment never stops ablating above the ground)
    n_dark = len(cases['index'])
    summary = summarizeFates(fates, weights)
    summary.update({'n_runs': int(len(data['ls'])), 'trigger': str(data.get('trigger', 'dyn_pressure')),
        'mode': mode, 'n_dark_cases': int(n_dark),
        'handover_density_kgm3': [float(q) for q in np.percentile(dark['density_kgm3'], [5, 50, 95])] if n_dark
            else None,
        'handover_decel_ratio_max_dev': float(np.max(np.abs(dark['decel_ratio0'] - 1))) if n_dark else None,
        'opendf_path': str(dark['opendf_path'])})
    summary['other_pieces_dark'] = otherDarkPieces(data)

    return summary, fates, weights


if __name__ == "__main__":

    arg_parser = argparse.ArgumentParser(description="Dark flight (OpenDarkflight) and craters of a Mars entry "
        "Monte Carlo.")
    arg_parser.add_argument('json_path', help="MetSim fit (sim_fit JSON).")
    arg_parser.add_argument('--pickle', required=True, help="Trajectory pickle.")
    arg_parser.add_argument('--ht-beg', type=float, default=None, help=HT_BEG_HELP)
    arg_parser.add_argument('--mc', action='append', required=True,
        help="'label|directory' of a Monte Carlo (repeat), with mc_climatology.npz and atmosphere_sources.json.")
    arg_parser.add_argument('--odf-python', required=True, help="Python of the OpenDarkflight environment.")
    arg_parser.add_argument('--odf-path', help="Directory holding the opendf package (planets branch).")
    arg_parser.add_argument('--mode', action='append', default=[],
        help="k_matched (default) and/or physical, see PlanetEntryDarkFlightODF (repeat).")
    arg_parser.add_argument('--dh', type=float, default=10.0, help="Height step of the dark flight (m).")
    arg_parser.add_argument('--nproc', type=int, default=3)
    arg_parser.add_argument('--rerun', action='store_true', help="Run the dark flight again even if saved.")
    arg_parser.add_argument('--out', required=True, help="Output directory.")
    args = arg_parser.parse_args()

    study = setupStudy(args.json_path, args.pickle, ht_beg=htBeg(args.ht_beg))
    modes = args.mode or ['k_matched']

    names = {'dyn_pressure': 'Dynamic pressure', 'energy_per_mass': 'Received energy',
        'energy_per_area': 'Received energy per area', 'k_matched': 'K of MetSim', 'physical': 'sphere of the fit density'}

    summaries = {}
    results = {}
    for spec in args.mc:
        label, mc_dir = spec.split('|')
        for mode in modes:
            key = names.get(label, label) if len(modes) == 1 else '{:s}, {:s}'.format(names.get(label, label),
                names.get(mode, mode))
            results[key] = darkFlightStudy(study, mc_dir, os.path.join(args.out, label), args.odf_python,
                odf_path=args.odf_path, mode=mode, dh=args.dh, nproc=args.nproc, rerun=args.rerun)
            summaries[key] = results[key][0]
            print(key, json.dumps(summaries[key]['fates'], indent=1))

    writeSummary(summaries, args.out)
    makeDarkFlightFigure(results, args.out)
