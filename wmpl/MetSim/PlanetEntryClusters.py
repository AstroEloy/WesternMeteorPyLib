""" Crater clusters of the runs of a PlanetEntryMonteCarlo study: every piece of at least 1 g that reaches the ground
makes its own crater, at its own place, and the craters are counted as they are mapped on HiRISE images.

Steps, for every run of the Monte Carlo (rerun with the same sampled conditions, so with the same fragmentation):
    - Pieces: the main fragment and every piece of at least 1 g that crosses a ground elevation still ablating, or
      ends its ablation above it, with the fragmentation entry it was made by (MetSim's complex_id).
    - Lateral separation: MetSim moves every fragment along the same path. Each new fragment of an F or EF entry is
      given a speed across the path at the entry, separating it from the main fragment at a random azimuth, of
      magnitude (Collins et al. 2022, equation 9, after Passey & Melosh 1980)
          v_S = v sqrt(C_S (3/2) (r1/r2) (rho_air/rho_m)),
      the relative speed of the pair (r1/r2 the ratio of the larger to the smaller radius), shared so that the
      momentum is kept: the main fragment recoils. The pieces of an entry with several fragments separate from the
      main fragment one after the other (each from the main fragment's motion after the earlier ones). A fragment
      keeps the deflection of the main fragment before it was made.
      Every grain (eroded, of a dust entry, or left in the bins of an ending fragment) separates in the same way
      from the fragment that released it, at its release (MetSim records the birth of every grain group): r1/r2
      the ratio of the radii of the parent and the grain then, rho_m the density of the grain, the grain taking
      the share m_parent/(m_parent + m_grain) of the relative speed; the recoil of the parent is neglected. It
      keeps the deflection of its parent up to the release, and each grain of a group has its own azimuth.
      While a piece still ablates, its path stays straight (drag only), so its offset across the original path
      grows as the deflection angle times the length flown. C_S is not known: 0.13 from the theory of the bow shocks
      of two fragments (Artemieva & Shuvalov, as quoted by Collins et al. 2022), 0.6-2.2 calibrated by Collins et
      al. (2022) on the crater clusters of Mars (1.5 nominal here), and 0 for no separation. The aerodynamic lift
      of their model (C_L ~ 0.02), which elongates the clusters, is not in MetSim and not included.
    - Dark flight: every piece whose ablation ends above a ground elevation is flown down to all of them with
      OpenDarkflight (as in PlanetEntryDarkFlight, mode k_matched), now with the wind of the Mars Climate Database
      (at 0 N 0 E, for the season and local time of the run: the season profiles at local time 0 h plus the
      diurnal change at Ls 160.3, as for the density; the free atmosphere from 1 km above the MCD surface upwards,
      kept constant below), in the azimuth of the run's radiant (PlanetEntryMonteCarlo.radiantAzimuth). Every
      piece is flown twice: as MetSim leaves it, and from its deflected state for C_S = 1 (offset across the
      path, heading and flight path angle turned). The deflection is small, so the landing point moves linearly
      with it, and for any C_S the landing point is the undeflected one plus sqrt(C_S) times the shift of the
      second flight. (A first-order formula for straight paths was off by up to ~100 m for long dark flights,
      against < 1 m for most fast landings.) The height step is 50 m (against 10 m, landing speeds change by
      < 0.1 m/s and distances by ~1 m). The grains are flown with the integration of OpenDarkflight ported to C
      (PlanetEntryDarkFlightFast: the same results to the rounding, ~200 times faster), each group four times: as
      MetSim leaves it, with the deflection it inherited, and with that plus an own separation of the size of its
      grains to the right, or up-and-forward; the shift of the landing of each grain is the combination of the
      last two by its azimuth (linear, as for C_S). (Leaving out the turn of the velocity, i.e. shifting the
      landing by the offset at the hand-over, was off by 9% of the shift in the median, 20% at the 95th
      percentile, for dark grains of a fit with grains of grams, which make craters a median 1.8 km below the
      hand-over.) A piece whose ablation ends while it climbs (a grazing path past its lowest point), in any of
      its passes, is not flown and makes neither a crater nor a meteorite: OpenDarkflight integrates in height
      downwards and its speed grows without limit; they are counted in the summary.
    - Craters: PlanetEntryCraters at every impact of at least 0.5 km/s, with the weak soil of Collins et al.
      (2022) (nominal; also the regolith of Williams et al. 2014 and Kite et al. 2014, and with --targets the
      bedrock or a layer of regolith over it, see PlanetEntryCraters.targetKeywords). Craters that overlap are
      merged into one of the summed volume when their centres are closer than 0.75 max(R1, R2) + 0.25 (R1 +
      R2) (Collins et al. 2022, equation 13), and only craters of at least 1 m are counted, as in the HiRISE
      mapping of the new crater clusters (Neidhart et al. 2023); a 0.5 m limit is also given, for the
      sub-metre craters mapped by Podobnaya et al. (2026). With --min-crater, the craters smaller than it
      (e.g. the 10^5 craters of 0.2 m of the gram grains of an eroding fragment, which cannot reach the
      counted sizes) are neither merged nor counted, and their number and mass are given apart. Craters
      farther than 2 km from every other crater of the impact are a separate impact site (the largest
      dispersion of the observed clusters is 1.9 km); the properties are those of the site of the largest
      crater.
    - Cluster properties (Neidhart et al. 2023, Table 1): number of craters N_c, largest crater D_max, effective
      diameter D_eff = (sum D^3)^(1/3), dispersion d_med (median distance between all pairs of craters) and f_L, the
      fraction of craters larger than D_max/2. Every ground elevation of every run is one impact: none (no crater),
      a single crater, or a cluster (two craters or more); the outcomes are averaged over the surface (hypsometry).
    - Highest ground (--high-above, --high-every): the ground elevations above a height can be done in one run in K
      only (every K-th run; the runs are independent draws, so these are a random sample of them), each elevation
      counting as the mean over the runs done there. For a fit with grains of grams, the merging of the 10^5 craters
      of the grains still ablating at the highest ground, a fraction of a percent of the surface, takes most of the
      time (Kosice, run 0: 96.5% of it above 8 km, 0.44% of the surface).

The observed new impacts of Mars are summarized from the catalogues for comparison: Neidhart et al. (2021,
Zenodo 10.5281/zenodo.5760176; 634 clusters, craters of at least 1 m) and Podobnaya et al. (2026, Zenodo
10.5281/zenodo.18728234; 1335 sites, single craters too).

Outputs (in --out): pieces_<label>.npz (pieces of every run), clusters_cases_<label>.npz and
clusters_darkflight_<label>.npz (the dark flights of the fragments; those of the grains, flown in minutes, are not
saved), craters_<label>.npz (the crater results of the runs and their crater maps at the mean surface, used again
when the study is run again from the same pieces and settings), clusters_<label>.npz (cluster properties per run
and ground elevation, nominal C_S and soil), table12_crater_clusters.csv / .json and figure 21. A fit with grains of
grams has thousands of dark pieces per run, which do not fit in memory together for thousands of runs: the runs are
then done in blocks of at most --max-pieces of them (MAX_BLOCK_PIECES by default; every grain counts, while the
memory goes with the records of the pieces, of up to hundreds of grains each), with the number of the block in the
names of the first four files.

References:
    Collins, G. S., Newland, E. L., Schwarz, D., Coleman, M., McMullan, S., Daubar, I. J., Miljkovic, K., Neidhart,
    T., Sansom, E. (2022). Meteoroid fragmentation in the Martian atmosphere and the formation of crater clusters.
    Journal of Geophysical Research: Planets, 127(7), e2021JE007149.

    Passey, Q. R., Melosh, H. J. (1980). Effects of atmospheric breakup on crater field formation. Icarus, 42(2),
    211-233.

    Neidhart, T., Sansom, E. K., Miljkovic, K., Collins, G. S., Eschenfelder, J., Daubar, I. J. (2023). Diversity of
    new Martian crater clusters informs meteoroid atmospheric interactions. Journal of Geophysical Research:
    Planets, 128(4), e2022JE007611. Data: Neidhart et al. (2021), New crater clusters on Mars, Zenodo,
    10.5281/zenodo.5760176.

    Podobnaya, E. D., Popova, O. P., Glazachev, D. O. (2026). An extended catalog of recent impact sites on Mars.
    Zenodo, 10.5281/zenodo.18728234.

    Daubar, I. J., et al. (2022). New craters on Mars: An updated catalog. Journal of Geophysical Research: Planets,
    127(7), e2021JE007145.

    Forget, F., et al. (1999), Millour, E., et al.: the Mars Climate Database (see MarsClimateDatabaseWeb).

Usage example (see winchcombe/mars_entry_newMetSim/make_clusters.sh):

    python -m wmpl.MetSim.PlanetEntryClusters winchcombe/20210228_215416_sim_fit_latest.json \\
        --pickle winchcombe/20210228_215416_trajectory.pickle \\
        --mc "dyn_pressure|winchcombe/mars_entry_newMetSim/monte_carlo" \\
        --winds winchcombe/mars_entry_newMetSim/winds --odf-python /opt/miniconda3/envs/opendf/bin/python \\
        --odf-path ../OpenDarkflight --neidhart cluster_data/crater_clusters.csv \\
        --podobnaya "Extended Catalog_Summary.xlsx" --out winchcombe/mars_entry_newMetSim/clusters

"""

from __future__ import print_function, division, absolute_import

import argparse
import csv
import glob
import hashlib
import json
import math
import multiprocessing
import os
import time
import warnings

import numpy as np
from scipy.spatial import cKDTree

from wmpl.Utils.CythonBuild import installPyximport
installPyximport()
from wmpl.MetSim.PlanetEntryCratersCy import mergeOverlapping, medianPairDistance
from wmpl.MetSim.MetSimErosion import atmDensity
from wmpl.MetSim.PlanetEntry import setupStudy, runSim, loadAtmosphereTable, movableText
from wmpl.MetSim.PlanetEntry import HT_BEG_HELP, htBeg
from wmpl.MetSim.PlanetEntryMonteCarlo import loadMonteCarlo, loadAtmosphereSources, sampleInputs, taskConstants, \
    levelOutcomes, crossedLevel, weightedQuantiles, MIN_PIECE_MASS
from wmpl.MetSim.PlanetEntryDarkFlight import rebuildAtmosphere, nominalTemperature, runOpenDarkflight, DARK_TOP, \
    REGOLITH_NAMES
from wmpl.MetSim.PlanetEntryCraters import craterDiameter, targetKeywords, targetLabel, MIN_CRATER_SPEED
from wmpl.MetSim.PlanetEntryDarkFlightFast import flyCasesFast, FLIGHTS_SOURCE
from wmpl.MetSim.PlanetEntryStudy import fileDigest


# Separation coefficients C_S (Collins et al. 2022, equation 9) and the nominal one
SEPARATION_COEFFS = (0.0, 0.13, 0.6, 1.5, 2.2)
NOMINAL_COEFF = 1.5

# Soils: the nominal one, and the others given at the nominal C_S
NOMINAL_SOIL = 'collins2022'
OTHER_SOILS = ('williams2014', 'kite2014')

# Seed of the azimuths of the separations of the grains, after the run's seed and index (those of the fragments use
#   2026, see runSeed)
GRAIN_SEED = 2027

# Smallest craters counted (rim diameter, m): the HiRISE mapping of the new clusters, and the sub-metre limit
MIN_CRATER_MAPPED = 1.0
MIN_CRATER_SUBMETRE = 0.5

# Height step of the dark flights (m)
DARK_DH = 50.0

# Dark pieces (grains counted one by one) done at once: the runs are taken in blocks of at most this number. A fit with
#   grains of grams has ~1800 per run, and the flights of a block of this size take ~4 GB of memory
MAX_BLOCK_PIECES = 200000

# Craters farther than this from every crater of an impact site make another site (m): just above the largest
#   dispersion of the observed clusters, 1.9 km (Neidhart et al. 2021)
SITE_LINK = 2000.0

# Wind: heights above the MCD surface below which the wind of this height is kept (m)
WIND_FREE_ABOVE = 1000.0

# Radius of OpenDarkflight's Mars ellipsoid at the equator (IAU 2000, m), for small shifts near 0 N 0 E
ODF_RADIUS = 3396190.0



### PIECES ###

_WORKER = {}

def _initWorker(json_path, pickle_path, atm_ht, levels, trigger, ht_beg=None):
    warnings.filterwarnings('ignore')
    _WORKER['study'] = setupStudy(json_path, pickle_path, ht_beg=ht_beg)
    _WORKER['atm_ht'] = atm_ht
    _WORKER['levels'] = levels
    _WORKER['trigger'] = trigger


def entryEvents(results):
    """ The fragmentation entries of a run that made new fragments (F, EF) or released dust (D), in the order in
    which they were performed, with the main fragment's length along the path then (interpolated in time on its
    track, at the end of the time step of the entry). An entry with a parent (MetSim's FragmentationEntry.parent)
    is applied to each fragment of the parent: every application is an event, at the place of that fragment, with
    the fragment it was applied to (parent_cid, parent_serial; -1 for the main fragment) and the serial of the first
    fragment it made (first_serial; the fragments of all the applications of an entry are numbered in turn). """

    const = results.const
    v_rot = getattr(results, 'v_rotation', 0.0) or 0.0
    length_arr = results.main_length_arr - v_rot*results.time_arr

    events = []
    for entry in const.fragmentation_entries:

        # An entry with a parent: every application, to each fragment of the parent
        if entry.done and (entry.frag_type in ('F', 'EF', 'D')) and (getattr(entry, 'parent', None) is not None):
            for app in (getattr(entry, 'applications', None) or []):
                events.append({
                    'id': int(entry.id),
                    'type': entry.frag_type,
                    'number': int(app['number']) if entry.frag_type in ('F', 'EF') else 0,
                    'time': float(app['time']),
                    'length': float(app['length']),
                    'height': float(app['height']),
                    'height_track': float(app['height']),
                    'velocity': float(app['velocity']),
                    'air_density': float(app['density']),
                    'parent_mass': float(app['parent_mass']),
                    'mass': float(app['mass']),
                    'parent_cid': int(app['parent_complex_id']),
                    'parent_serial': -1 if app['parent_serial'] is None else int(app['parent_serial']),
                    'first_serial': int(app['first_serial']),
                    })

        elif entry.done and (entry.frag_type in ('F', 'EF', 'D')):
            t = entry.time + const.dt
            events.append({
                'id': int(entry.id),
                'type': entry.frag_type,
                'number': int(entry.number) if entry.frag_type in ('F', 'EF') else 0,
                'time': float(entry.time),
                'length': float(np.interp(t, results.time_arr, length_arr)),
                'height': float(entry.fragmentation_height),
                'height_track': float(np.interp(t, results.time_arr, results.main_height_arr)),
                'velocity': float(entry.velocity),
                'air_density': float(entry.density),
                'parent_mass': float(entry.parent_mass),
                'mass': float(entry.mass),
                'parent_cid': -1,
                'parent_serial': -1,
                'first_serial': 0,
                })

    return sorted(events, key=lambda ev: ev['time'])


def gammaAt(const, time):
    """ Drag coefficient of the fragments at a time of a run: the 'A' entries with a gamma performed by then change it
    (for every fragment, so the new fragments too). """

    gamma = const.gamma
    for entry in sorted((e for e in const.fragmentation_entries if e.done and (e.frag_type == 'A')
            and (e.gamma is not None)), key=lambda e: e.time):
        if entry.time <= time:
            gamma = entry.gamma

    return gamma


def runPieces(task):
    """ Rerun one Monte Carlo run and return its pieces (see the module description). A run without pieces (its task
    has 'pieces' False, see rerunPieces) is not run. """

    study = _WORKER['study']
    levels = _WORKER['levels']

    const = taskConstants(study, task, _WORKER['atm_ht'], levels, trigger=_WORKER['trigger'])
    const.deposition_bin = None

    if task.get('pieces', True):
        with np.errstate(all='ignore'):
            results = runSim(const)
        rc = results.const
        out, events = levelOutcomes(rc, levels), entryEvents(results)
        crossings, terminated = rc.height_crossings, rc.terminated_fragments
    else:
        rc, events, crossings, terminated = const, [], [], []
        out = {key: np.zeros(len(levels), dtype=np.int32) for key in ('n_pieces_arrive', 'n_pieces_dark')}
    level_index = {float(lev): k for k, lev in enumerate(levels)}

    def _cid(rec):
        return -1 if rec.get('complex_id') is None else int(rec['complex_id'])

    arrive = [rec for rec in crossings if rec['mass'] >= MIN_PIECE_MASS]
    dark = [rec for rec in terminated if (rec['reason'] == 'v_kill') and (rec['mass'] >= MIN_PIECE_MASS)]

    # Where every grain group was released (MetSim's birth of the grains), with the air density there (once per
    #   group, which is recorded at every level it crosses)
    air_density = {}

    def _births(recs):
        births = [rec.get('birth') or {} for rec in recs]
        for rec, birth in zip(recs, births):
            if ('height' in birth) and (rec['id'] not in air_density):
                air_density[rec['id']] = atmDensity(birth['height'], rc)
        return {
            'id': np.array([rec['id'] for rec in recs], dtype=np.int64),
            'birth_length': np.array([b.get('length', np.nan) for b in births], dtype=np.float64),
            'birth_mass': np.array([b.get('mass', np.nan) for b in births], dtype=np.float64),
            'birth_rho': np.array([b.get('rho', np.nan) for b in births], dtype=np.float64),
            'birth_air_density': np.array([air_density.get(rec['id'], np.nan) if b else np.nan
                for rec, b in zip(recs, births)], dtype=np.float64),
            'birth_parent_main': np.array([bool(b.get('parent_main', False)) for b in births], dtype=bool),
            'birth_parent_cid': np.array([-1 if b.get('parent_complex_id') is None else int(b['parent_complex_id'])
                for b in births], dtype=np.int16),
            'birth_parent_serial': np.array([-1 if b.get('parent_serial') is None else int(b['parent_serial'])
                for b in births], dtype=np.int32),
            'birth_parent_mass': np.array([b.get('parent_mass', np.nan) for b in births], dtype=np.float64),
            'birth_parent_rho': np.array([b.get('parent_rho', np.nan) for b in births], dtype=np.float64),
            }

    return {
        'index': task['index'],
        'n_pieces_arrive': out['n_pieces_arrive'],
        'n_pieces_dark': out['n_pieces_dark'],
        'events': events,
        'line': (float(rc.h_init), float(rc.zenith_angle), float(rc.r_earth)),
        'rho': float(rc.rho), 'shape_factor': float(rc.shape_factor),
        'arrive': {
            'level': np.array([level_index[float(rec['height'])] for rec in arrive], dtype=np.int16),
            'cid': np.array([_cid(rec) for rec in arrive], dtype=np.int16),
            'main': np.array([bool(rec['main']) for rec in arrive], dtype=bool),
            'grain': np.array([bool(rec['grain']) for rec in arrive], dtype=bool),
            'n_grains': np.array([int(rec['n_grains']) for rec in arrive], dtype=np.int32),
            'mass': np.array([rec['mass'] for rec in arrive], dtype=np.float64),
            'velocity': np.array([rec['velocity'] for rec in arrive], dtype=np.float64),
            'zenith': np.array([rec['zenith_angle_local'] for rec in arrive], dtype=np.float64),
            'length': np.array([rec['length'] for rec in arrive], dtype=np.float64),
            'serial': np.array([-1 if rec.get('serial') is None else int(rec['serial']) for rec in arrive],
                dtype=np.int32),
            **_births(arrive),
            },
        'dark': {
            'cid': np.array([_cid(rec) for rec in dark], dtype=np.int16),
            'main': np.array([bool(rec['main']) for rec in dark], dtype=bool),
            'grain': np.array([bool(rec['grain']) for rec in dark], dtype=bool),
            'n_grains': np.array([int(rec['n_grains']) for rec in dark], dtype=np.int32),
            'mass': np.array([rec['mass'] for rec in dark], dtype=np.float64),
            'velocity': np.array([rec['velocity'] for rec in dark], dtype=np.float64),
            'zenith': np.array([rec['zenith_angle_local'] for rec in dark], dtype=np.float64),
            'height': np.array([rec['height'] for rec in dark], dtype=np.float64),
            'length': np.array([rec['length'] for rec in dark], dtype=np.float64),
            'lowest': np.array([np.nan if rec['lowest_height_crossed'] is None else rec['lowest_height_crossed']
                for rec in dark], dtype=np.float64),
            'gamma': np.array([gammaAt(rc, rec['time']) if rec.get('gamma') is None else rec['gamma']
                for rec in dark], dtype=np.float64),
            'serial': np.array([-1 if rec.get('serial') is None else int(rec['serial']) for rec in dark],
                dtype=np.int32),
            **_births(dark),
            },
        }


def runsWithPieces(data, runs):
    """ Which of the runs of a Monte Carlo have a piece of at least MIN_PIECE_MASS, arriving ablating or in its dark
    flight, at some ground elevation. """

    return np.any(data['n_pieces_arrive'][runs] > 0, axis=1) | np.any(data['n_pieces_dark'][runs] > 0, axis=1)


def rerunPieces(study, data, inputs, log_rho, atm_ht, n_workers=3, runs=None):
    """ Rerun the runs of a Monte Carlo (all, or the given indices) in parallel and return their pieces, checking
    that the numbers of pieces at every ground elevation are those of the saved Monte Carlo. The runs without any
    piece (those that leave the atmosphere; the slowest ones for a fit with many grains, as they cross the upper
    atmosphere for minutes) are not run again. """

    levels = data['levels_m']
    trigger = str(data.get('trigger', 'dyn_pressure'))
    runs = np.arange(len(data['ls'])) if runs is None else np.asarray(runs)

    tasks = [{'index': int(i), 'h_init': inputs['h_init_km'][i]*1000, 'v_init': inputs['v_init_kms'][i]*1000,
        'zenith': math.radians(inputs['zenith_deg'][i]), 'log_rho': log_rho[i], 'pieces': bool(has)}
        for i, has in zip(runs, runsWithPieces(data, runs))]

    ctx = multiprocessing.get_context('spawn')
    pieces = {}
    t0 = time.time()
    with ctx.Pool(n_workers, initializer=_initWorker, initargs=(study.json_path, study.pickle_path, atm_ht, levels,
            trigger, study.ht_beg)) as pool:
        for k, out in enumerate(pool.imap_unordered(runPieces, tasks, chunksize=2)):
            pieces[out['index']] = out
            if (k + 1)%200 == 0 or (k + 1) == len(tasks):
                print("  Pieces: {:d}/{:d} runs, {:.0f} s".format(k + 1, len(tasks), time.time() - t0), flush=True)

    mismatch = [i for i in runs if not (np.array_equal(pieces[i]['n_pieces_arrive'], data['n_pieces_arrive'][i])
        and np.array_equal(pieces[i]['n_pieces_dark'], data['n_pieces_dark'][i]))]
    if mismatch:
        raise ValueError("The rerun runs {:s} do not give the pieces of the saved Monte Carlo".format(
            str(mismatch[:10])))

    return [pieces[i] for i in runs]


def savePieces(path, pieces):
    """ Save the pieces of the runs (rerunPieces) to an NPZ: per-run arrays, and the records of all runs one after
    the other with the offsets of each run. """

    out = {'index': np.array([p['index'] for p in pieces]),
        'line': np.array([p['line'] for p in pieces]),
        'rho': np.array([p['rho'] for p in pieces]),
        'shape_factor': np.array([p['shape_factor'] for p in pieces])}

    for group in ('arrive', 'dark'):
        counts = np.array([len(p[group]['mass']) for p in pieces])
        out[group + '_offset'] = np.r_[0, np.cumsum(counts)]
        for key in pieces[0][group]:
            out[group + '_' + key] = np.concatenate([p[group][key] for p in pieces]) if len(pieces) else []

    ev_keys = ('id', 'number', 'time', 'length', 'height', 'height_track', 'velocity', 'air_density', 'parent_mass',
        'mass', 'parent_cid', 'parent_serial', 'first_serial')
    counts = np.array([len(p['events']) for p in pieces])
    out['event_offset'] = np.r_[0, np.cumsum(counts)]
    out['event_type'] = np.array([ev['type'] for p in pieces for ev in p['events']])
    for key in ev_keys:
        out['event_' + key] = np.array([ev[key] for p in pieces for ev in p['events']])

    np.savez_compressed(path, **out)


def loadPieces(path):
    """ The pieces saved by savePieces, as a list of per-run dicts like those of runPieces. """

    with np.load(path, allow_pickle=False) as npz:
        d = {key: npz[key] for key in npz.files}

    pieces = []
    for j, idx in enumerate(d['index']):
        p = {'index': int(idx), 'line': tuple(d['line'][j]), 'rho': float(d['rho'][j]),
            'shape_factor': float(d['shape_factor'][j])}
        for group in ('arrive', 'dark'):
            a, b = d[group + '_offset'][j], d[group + '_offset'][j + 1]
            p[group] = {key[len(group) + 1:]: d[key][a:b] for key in d if key.startswith(group + '_')
                and key != group + '_offset'}
        a, b = d['event_offset'][j], d['event_offset'][j + 1]
        p['events'] = [{'type': str(d['event_type'][k]), **{key[6:]: d[key][k].item() for key in d
            if key.startswith('event_') and key not in ('event_offset', 'event_type')}} for k in range(a, b)]
        pieces.append(p)

    return pieces

### ###



### LATERAL SEPARATION ###

def separationKicks(events, rho_m, rng):
    """ Deflection angles (rad, across the path and in the vertical plane, i.e. towards the right of the motion and
    up-and-forward) given at the F and EF entries, for C_S = 1 (they scale as sqrt(C_S)).

    Arguments:
        events: [list] From entryEvents, in time order.
        rho_m: [float] Meteoroid density (kg/m^3).
        rng: [Generator] For the azimuths of the separations.

    Return:
        (main_kicks, child_kicks): [list] (event order, length, angle vector) of the main fragment's recoils,
            [dict] (event id, k) -> (event order, length, angle vector) of the k-th new fragment of each entry
            (numbered over all the applications of an entry with a parent), and (event id, k, 'recoil') -> [list]
            of (event order, length, angle vector) of the recoils of that fragment, if it was fragmented again.

    """

    main_kicks = []
    child_kicks = {}

    for order, ev in enumerate(events):

        if ev['type'] not in ('F', 'EF'):
            continue

        n = max(int(ev['number']), 1)
        m_child = ev['mass']/n
        m_main = ev['parent_mass']
        recoil = np.zeros(2)
        first = int(ev.get('first_serial', 0))

        for k in range(n):

            # As in MetSim, the main fragment gives up each new fragment in turn
            m_main -= m_child
            m_big, m_small = max(m_main, m_child), min(m_main, m_child)
            if m_small <= 0:
                continue

            ratio_r = (m_big/m_small)**(1.0/3)
            v_rel = math.sqrt(1.5*ratio_r*ev['air_density']/rho_m)

            phi = rng.uniform(0, 2*math.pi)
            direction = np.array([math.cos(phi), math.sin(phi)])

            # The pair (new fragment, main fragment) separates from the main fragment's motion so far, which
            #   includes the recoils from the fragments it gave up before in this entry: the momentum is kept
            child_kicks[(int(ev['id']), first + k)] = (order, ev['length'],
                recoil + v_rel*m_main/(m_main + m_child)*direction)
            recoil = recoil - v_rel*m_child/(m_main + m_child)*direction

        # The recoil of the fragment the entry was applied to: the main fragment, or a fragment of another entry
        parent = _parentNode(ev)
        if parent is None:
            main_kicks.append((order, ev['length'], recoil))
        else:
            child_kicks.setdefault(parent + ('recoil',), []).append((order, ev['length'], recoil))

    return main_kicks, child_kicks


def _parentNode(ev):
    """ The fragment an event was applied to: None for the main fragment, or (complex_id, serial) of a fragment made
    by another entry. """

    if int(ev.get('parent_cid', -1)) < 0:
        return None

    return (int(ev['parent_cid']), max(int(ev.get('parent_serial', -1)), 0))


def _eventOf(cid, k, events):
    """ Index of the event which made the k-th fragment of the entry cid (an entry with a parent has an event for
    every fragment of the parent), or of the first event of the entry if none has k. """

    first_event = None
    for j, ev in enumerate(events):
        if int(ev['id']) != cid:
            continue
        if first_event is None:
            first_event = j
        first = int(ev.get('first_serial', 0))
        if first <= k < first + max(int(ev['number']), 1):
            return j

    return first_event


def _fragmentKicks(cid, k, events, main_kicks, child_kicks):
    """ (event order, length, angle vector) of the deflections of the k-th fragment of the entry cid: those of the
    fragment it was made from before it was made (the main fragment's recoils, or the history of a fragment of
    another entry), its own separation, and its recoils if it was fragmented again. """

    order = _eventOf(cid, k, events)
    if order is None:
        return []

    parent = _parentNode(events[order])
    if parent is None:
        before = main_kicks
    else:
        before = _fragmentKicks(parent[0], parent[1], events, main_kicks, child_kicks)

    hist = [kick for kick in before if kick[0] < order]

    first = int(events[order].get('first_serial', 0))
    if (cid, k) in child_kicks:
        hist.append(child_kicks[(cid, k)])
    elif (cid, first) in child_kicks:
        hist.append(child_kicks[(cid, first)])

    return hist + child_kicks.get((cid, k, 'recoil'), [])


def kickHistory(main, cid, k, events, main_kicks, child_kicks):
    """ The deflections a piece took: (length, angle vector) of the main fragment's recoils before it was made, and its
    own. The main fragment has all the recoils; a grain or a piece of a dust entry takes the history of the fragment
    it comes from (no deflection of its own). A fragment made by an entry with a parent takes the history of the
    fragment of the parent it was made from, up to then. """

    if main:
        return [(length, vec) for _, length, vec in main_kicks]

    return [(length, vec) for _, length, vec in _fragmentKicks(cid, k, events, main_kicks, child_kicks)]


def displacement(hist, length):
    """ Offset across the original path (m, two components as the angles) at a length along it, and the total
    deflection angle, of a piece with the deflection history hist. """

    offset = np.zeros(2)
    tilt = np.zeros(2)
    for s, vec in hist:
        if s < length:
            offset += vec*(length - s)
            tilt += vec

    return offset, tilt


def grainHistory(group, r, events, main_kicks, child_kicks):
    """ The deflections a grain group (record r of the arrivals or the dark pieces) took before it was released:
    those of the fragment that released it, up to the release. The main fragment has its recoils; a new fragment of
    an F or EF entry has the recoils of the main fragment before the entry and its own separation at the entry (the
    one of its serial); the auxiliary fragment of a dust entry, the recoils before the entry. """

    if group['birth_parent_main'][r]:
        hist = [(length, vec) for _, length, vec in main_kicks]
    else:
        hist = kickHistory(False, int(group['birth_parent_cid'][r]), max(int(group['birth_parent_serial'][r]), 0),
            events, main_kicks, child_kicks)

    return [(s, vec) for s, vec in hist if s < group['birth_length'][r]]


def _hasBirths(group, r):
    """ Whether record r of a group of pieces is a grain released with a recorded birth; raise for a grain without
    one (pieces saved before MetSim recorded the births of the grains). """

    if not group['grain'][r]:
        return False
    if ('birth_length' not in group) or not np.isfinite(group['birth_length'][r]):
        raise ValueError("A grain piece has no birth (pieces saved before MetSim recorded the release of the grains): "
            "rerun the pieces (delete pieces_<label>.npz)")

    return True


def pieceDeflections(p, rng_seed):
    """ Deflections of the pieces of a run for C_S = 1 (the azimuths drawn with rng_seed): the offset of every
    arrival record at its length, and the (offset, tilt) of every dark piece at its hand-over. A grain has the
    deflections of the fragment that released it, up to the release (grainHistory); its own separation is given by
    grainSeparations. """

    events = p['events']
    main_kicks, child_kicks = separationKicks(events, p['rho'], np.random.default_rng(rng_seed))
    a, d = p['arrive'], p['dark']

    # The arrivals are recorded at every level, so their order is taken level by level; each dark piece once
    ord_a = np.zeros(len(a['mass']), dtype=np.int32)
    for k in np.unique(a['level']):
        rows = np.nonzero(a['level'] == k)[0]
        ord_a[rows] = pieceOrdinals(a['cid'][rows], a['main'][rows], a['grain'][rows])
    ord_d = pieceOrdinals(d['cid'], d['main'], d['grain'])

    # The entries with a parent, whose fragments are told apart by their serial (the fragments of the other entries
    #   are identical, and are told apart by their order)
    parent_ids = set([int(ev['id']) for ev in events if int(ev.get('parent_cid', -1)) >= 0])

    def _hist(group, r, ordinal):
        if _hasBirths(group, r):
            return grainHistory(group, r, events, main_kicks, child_kicks)
        if (int(group['cid'][r]) in parent_ids) and ('serial' in group) and (group['serial'][r] >= 0):
            ordinal = int(group['serial'][r])
        return kickHistory(bool(group['main'][r]), int(group['cid'][r]), ordinal, events, main_kicks, child_kicks)

    off_a = [displacement(_hist(a, r, int(ord_a[r])), a['length'][r])[0] for r in range(len(a['mass']))]
    kick_d = [displacement(_hist(d, r, int(ord_d[r])), d['length'][r]) for r in range(len(d['mass']))]

    return off_a, kick_d


def grainSeparations(p, rng_seed, arrivals=True):
    """ The separation of every grain from the fragment that released it, for C_S = 1: Collins et al. (2022),
    equation 9, for the pair at the release, v_S/v = sqrt(1.5 (r_parent/r_grain) rho_air/rho_grain), of which the
    grain takes the share m_parent/(m_parent + m_grain) (the recoil of the parent is neglected: the grains are much
    lighter, and those of a group recoil in all directions). Each of the n grains of a group has its own azimuth,
    drawn from the run's seed and the group's ID, so the same at every level the group crosses.

    Keyword arguments:
        arrivals: [bool] Also the arrival records (None otherwise).

    Return:
        (own_a, own_d): [list] for every arrival record, None (not a grain) or the offsets (n, 2) of its grains at
            the record's length; [list] for every dark piece, None or the (offsets (n, 2), tilts (n, 2)) of its
            grains at the hand-over. Components to the right and up-and-forward, as the deflections.

    """

    vectors = {}

    def _vectors(group, r):
        fid = int(group['id'][r])
        if fid not in vectors:
            m_g, m_p = group['birth_mass'][r], group['birth_parent_mass'][r]
            n = int(group['n_grains'][r])
            phi = np.random.default_rng(list(rng_seed[:2]) + [GRAIN_SEED, fid]).uniform(0, 2*math.pi, n)

            # A fragment without mass left releases the grains left in its bins as it ends: they fly on with it (the
            #   share of the grain, m_parent/(m_parent + m_grain), goes to 0 faster than the ratio of the radii grows)
            if m_p > 0:
                r_ratio = ((m_p/group['birth_parent_rho'][r])/(m_g/group['birth_rho'][r]))**(1.0/3)
                v_rel = math.sqrt(1.5*max(r_ratio, 1.0/r_ratio)*group['birth_air_density'][r]
                    /group['birth_rho'][r])*m_p/(m_p + m_g)
            else:
                v_rel = 0.0
            vectors[fid] = v_rel*np.column_stack([np.cos(phi), np.sin(phi)])
        return vectors[fid]

    a, d = p['arrive'], p['dark']
    own_a = None
    if arrivals:
        own_a = [_vectors(a, r)*max(a['length'][r] - a['birth_length'][r], 0.0) if _hasBirths(a, r) else None
            for r in range(len(a['mass']))]
    own_d = []
    for r in range(len(d['mass'])):
        if _hasBirths(d, r):
            vec = _vectors(d, r)
            own_d.append((vec*max(d['length'][r] - d['birth_length'][r], 0.0), vec))
        else:
            own_d.append(None)

    return own_a, own_d


def runSeed(seed, index):
    """ Seed of the separation azimuths of a run. """

    return [int(seed), int(index), 2026]


def pieceOrdinals(cid, main, grain):
    """ Index of each record among the records of the same entry (complex_id) that are separate fragments (not the
    main fragment, nor grains); identical fragments of one entry are told apart by their order. Grains get 0. """

    ordinal = np.zeros(len(cid), dtype=np.int32)
    seen = {}
    for j in range(len(cid)):
        if main[j] or grain[j]:
            continue
        ordinal[j] = seen.get(int(cid[j]), 0)
        seen[int(cid[j])] = ordinal[j] + 1

    return ordinal

### ###



### GEOMETRY ###

def groundAlong(length, line, level):
    """ Distance along the ground (m), at the radius of the ground elevation level, from the start of MetSim's
    straight path to the point under the path at the given length (the gravity drop of MetSim lowers the height
    without moving the point sideways). line = (start height, zenith angle at the start, planet radius). """

    h0, zc, radius = line
    r0 = radius + h0
    phi = np.arctan2(np.asarray(length)*math.sin(zc), r0 - np.asarray(length)*math.cos(zc))

    return phi*(radius + level)


def arrivalPosition(length, zenith, level, line, offset):
    """ Ground position (along the path, to its right) of a piece crossing a ground elevation still ablating, with
    its offset across the original path (to the right, up-and-forward): the offset in the vertical plane moves the
    crossing along the ground by offset/cos(zenith). Arrays of pieces too (offset of shape (2, n)). """

    return groundAlong(length, line, level) + offset[1]/np.cos(zenith), offset[0]


def deflectedStart(lat, lon, height, azimuth, path_angle, offset, tilt):
    """ Start of the dark flight of a deflected piece (OpenDarkflight's inputs): its hand-over point moved by the
    offset across the original path (to the right of the motion, and up-and-forward in the vertical plane: forward
    on the ground and up), and its velocity turned by the tilt (the heading by tilt_right/sin(zenith), the flight
    path angle up by tilt_up).

    Arguments:
        lat, lon: [float] Start of the undeflected piece (deg).
        height: [float] Its height (m).
        azimuth: [float] Radiant azimuth (deg, east of north; the motion is towards azimuth + 180).
        path_angle: [float] Flight path angle below the horizontal (deg).
        offset, tilt: [ndarray] Deflection (m, rad), components to the right and up-and-forward.

    Return:
        (lat, lon, height, azimuth, path_angle) of the deflected piece.

    """

    zenith = math.radians(90.0 - path_angle)
    heading = math.radians(azimuth + 180.0)
    forward, right = offset[1]*math.cos(zenith), offset[0]
    north = forward*math.cos(heading) - right*math.sin(heading)
    east = forward*math.sin(heading) + right*math.cos(heading)

    return (lat + math.degrees(north/ODF_RADIUS), lon + math.degrees(east/(ODF_RADIUS*math.cos(math.radians(lat)))),
        height + offset[1]*math.sin(zenith), azimuth + math.degrees(tilt[0]/max(math.sin(zenith), 0.05)),
        path_angle - math.degrees(tilt[1]))


def deflectionResponse(lat0, lon0, lat1, lon1, azimuth):
    """ Shift (m, along the motion and to its right) of the landing point of a deflected piece (lat1, lon1) from that
    of the undeflected one (lat0, lon0), near the start of OpenDarkflight's flights (0 N 0 E). """

    heading = math.radians(azimuth + 180.0)
    north = np.radians(np.asarray(lat1) - np.asarray(lat0))*ODF_RADIUS
    east = np.radians(np.asarray(lon1) - np.asarray(lon0))*ODF_RADIUS

    return north*math.cos(heading) + east*math.sin(heading), -north*math.sin(heading) + east*math.cos(heading)


def darkPosition(length, level, line, along, right, response_along, response_right, scale):
    """ Ground position of a piece after its dark flight: the ground point of its hand-over plus the flight of the
    undeflected piece (along and to the right, OpenDarkflight), plus scale (sqrt(C_S)) times the shift that the
    deflection for C_S = 1 gives (deflectionResponse; the deflection is small, so the shift is linear in it). """

    return groundAlong(length, line, level) + along + scale*response_along, right + scale*response_right

### ###



### CRATERS AND CLUSTERS ###

def mergeCraters(x, y, diam):
    """ Merge overlapping craters into one of the summed volume, at the volume-weighted centre, while two centres are
    closer than 0.75 max(R1, R2) + 0.25 (R1 + R2) (Collins et al. 2022, equation 13), the closest pair (relative to
    that distance) first, and of pairs equally close the first in the order of the craters. The merged crater takes
    the place of the first of the two. Craters at exactly the same place are first one crater of their summed volume
    there (in the place of the first of them).

    The merges, their order and their arithmetic are those of comparing every pair after each merge, but every crater
    keeps its closest overlapping one, and only the craters near a merge are looked at again, so the work grows with
    the number of craters and of their neighbours (10^5 craters per impact for a fit with grains of grams; see
    PlanetEntryCratersCy).

    """

    return mergeOverlapping(x, y, diam)[:3]


def impactSites(x, y, link=SITE_LINK):
    """ Group craters into impact sites: craters not farther than link (m) from any crater of a site belong to it
    (single linkage). Return the site of every crater (the index of its first crater).

    The craters are put in square cells of side link/2, whose craters are closer than link to each other; craters not
    farther than link are then at most two cells apart (three, with the rounding of the cells), and two such cells are
    joined if any two of their craters are not farther than link. No list of the pairs is made (10^8 pairs of craters
    within link for 10^4 craters at one site).

    """

    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    n = len(x)

    # All of them are closer than link to each other (the usual case)
    if (n < 2) or (math.hypot(np.ptp(x), np.ptp(y)) <= link):
        return np.zeros(n, dtype=np.int64)

    side = link/2
    cxy = np.column_stack([np.floor((x - np.min(x))/side), np.floor((y - np.min(y))/side)]).astype(np.int64)
    cells, cell = np.unique(cxy, axis=0, return_inverse=True)
    cell = np.asarray(cell).ravel()
    order = np.argsort(cell, kind='stable')
    bounds = np.searchsorted(cell[order], np.arange(len(cells) + 1))
    trees = [cKDTree(np.column_stack([x[order[a:b]], y[order[a:b]]])) for a, b in zip(bounds[:-1], bounds[1:])]
    where = {(int(cx), int(cy)): c for c, (cx, cy) in enumerate(cells)}

    # Cells joined into sites (union-find)
    root = np.arange(len(cells))

    def _find(c):
        while root[c] != c:
            root[c] = root[root[c]]
            c = root[c]
        return c

    for c, (cx, cy) in enumerate(cells):
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                other = where.get((int(cx) + dx, int(cy) + dy))
                if (other is None) or (other <= c):
                    continue
                a, b = _find(c), _find(other)
                if (a != b) and (trees[c].count_neighbors(trees[other], link) > 0):
                    root[max(a, b)] = min(a, b)

    label = np.array([_find(c) for c in range(len(cells))])[cell]
    first = np.full(len(cells), n)
    np.minimum.at(first, label, np.arange(n))

    return first[label]


def clusterProperties(x, y, diam, min_diam=MIN_CRATER_MAPPED, link=SITE_LINK):
    """ Properties of the craters of at least min_diam (after merging) at the impact site of the largest one (craters
    farther than link from every crater of a site make another site, see impactSites): N_c, D_max, D_eff, d_med and
    f_L (Neidhart et al. 2023; NaN where undefined: no crater, or d_med of a single crater), and the number of sites
    n_sites. """

    keep = np.asarray(diam) >= min_diam
    x, y, diam = np.asarray(x)[keep], np.asarray(y)[keep], np.asarray(diam)[keep]

    if len(diam) == 0:
        return {'n': 0, 'd_max': np.nan, 'd_eff': np.nan, 'd_med': np.nan, 'f_l': np.nan, 'n_sites': 0}

    site = impactSites(x, y, link=link)
    n_sites = len(np.unique(site))
    main = site == site[np.argmax(diam)]
    x, y, diam = x[main], y[main], diam[main]
    n = len(diam)

    d_max = float(np.max(diam))
    d_med = medianPairDistance(x, y)

    return {'n': n, 'd_max': d_max, 'd_eff': float(np.sum(diam**3)**(1.0/3)), 'd_med': d_med,
        'f_l': float(np.sum(diam > d_max/2))/n, 'n_sites': n_sites}

### ###



### WIND ###

class MarsWindModel(object):
    """ Wind of the Mars Climate Database at one place for any season and local time, as MarsAtmosphereModel does
    for the density: the season profiles (at season_local_time) interpolated in Ls, plus the change from
    season_local_time to the local time at the season of the local-time profiles. The profiles are heights above
    the MCD surface; the height of that surface above the areoid is found from the pressure, by matching the
    density profiles of the same seasons and local times (height above the areoid). Below WIND_FREE_ABOVE over the
    surface the wind of that height is kept (the near-surface layer of one place is not that of the others).

    Arguments:
        wind_profiles: [list] (Ls, local time, csv path) of the wind profiles (MarsClimateDatabaseWeb CSV with
            u_m_s, v_m_s, p_Pa).
        density_profiles: [list] (Ls, local time, csv path, to_areoid) of density profiles with the pressure, at
            least one of each wind profile's (Ls, local time).
        season_local_time: [float] Local time of the season profiles (h).
        lt_season: [float] Season of the local-time profiles (deg).

    """

    def __init__(self, wind_profiles, density_profiles, season_local_time=0.0, lt_season=160.3, ht_bottom=-10e3):

        self.sources = {'winds': [[float(ls), float(lt), path] for ls, lt, path in wind_profiles]}

        rows = {}
        for ls, lt, path in wind_profiles:
            rows[(round(float(ls), 1), round(float(lt), 1))] = self._loadWind(path)

        # Height of the MCD surface above the areoid from each profile's pressure, matched to the density profile
        dens = {(round(float(ls), 1), round(float(lt), 1)): (path, float(dz)) for ls, lt, path, dz in density_profiles}
        grounds = []
        for key, prof in rows.items():
            if key not in dens:
                continue
            path, dz = dens[key]
            table = loadAtmosphereTable(path, return_all=True)
            ht = table['ht'] + dz
            log_p = np.log(table['p'])
            order = np.argsort(log_p)
            for h_als, p in zip(prof['ht'], prof['p']):
                if 500.0 <= h_als <= 10e3:
                    grounds.append(float(np.interp(math.log(p), log_p[order], ht[order])) - h_als)
        if not grounds:
            raise ValueError("No density profile matches the seasons and local times of the wind profiles")
        self.ground_areoid = float(np.median(grounds))
        self.ground_spread = float(np.max(grounds) - np.min(grounds))

        # Common heights above the areoid: the free atmosphere, kept constant below
        ht_als = rows[next(iter(rows))]['ht']
        free = ht_als >= WIND_FREE_ABOVE
        self.ht = np.r_[ht_bottom, self.ground_areoid + ht_als[free]]

        def _profile(key, comp):
            prof = rows[key]
            vals = np.interp(ht_als[free], prof['ht'], prof[comp])
            return np.r_[vals[0], vals]

        self.season_keys = sorted(k for k in rows if k[1] == round(season_local_time, 1))
        self.season_ls = np.array([k[0] for k in self.season_keys])
        self.season_u = np.array([_profile(k, 'u') for k in self.season_keys])
        self.season_v = np.array([_profile(k, 'v') for k in self.season_keys])

        lt_keys = sorted(k for k in rows if k[0] == round(lt_season, 1))
        self.lt_h = np.array([k[1] for k in lt_keys])
        lt_u = np.array([_profile(k, 'u') for k in lt_keys])
        lt_v = np.array([_profile(k, 'v') for k in lt_keys])
        ref = int(np.argmin(np.abs(self.lt_h - season_local_time)))
        self.lt_du = lt_u - lt_u[ref]
        self.lt_dv = lt_v - lt_v[ref]

        self.sources.update({'ground_areoid_m': self.ground_areoid, 'ground_spread_m': self.ground_spread,
            'season_local_time_h': float(season_local_time), 'lt_season_deg': float(lt_season),
            'free_above_surface_m': WIND_FREE_ABOVE})


    @staticmethod
    def _loadWind(path):
        cols = {}
        with open(path) as f:
            reader = csv.DictReader(line for line in f if not line.startswith('#'))
            for row in reader:
                for key, val in row.items():
                    cols.setdefault(key, []).append(float(val))

        return {'ht': np.array(cols['alt_m']), 'u': np.array(cols['u_m_s']), 'v': np.array(cols['v_m_s']),
            'p': np.array(cols['p_Pa'])}


    def wind(self, ls, local_time):
        """ (u, v) wind (m/s, towards the east and the north) on the heights self.ht (m above the areoid). """

        from wmpl.MetSim.PlanetEntryMonteCarlo import periodicInterp

        u = periodicInterp(ls, self.season_ls, self.season_u, 360.0) \
            + periodicInterp(local_time, self.lt_h, self.lt_du, 24.0)
        v = periodicInterp(ls, self.season_ls, self.season_v, 360.0) \
            + periodicInterp(local_time, self.lt_h, self.lt_dv, 24.0)

        return u, v


def windModelFromDirectory(wind_dir, atm_sources):
    """ The MarsWindModel of the profiles in wind_dir (fetch_mcd_winds.py), with the density profiles of a Monte
    Carlo (atmosphere_sources.json) for the height of the surface. """

    profiles = []
    for path in sorted(glob.glob(os.path.join(wind_dir, 'MCD6.2_0N0E_Ls*_LT*_winds_above_surface.csv'))):
        name = os.path.basename(path)
        ls = float(name.split('_Ls')[1].split('_')[0])
        lt = float(name.split('_LT')[1].split('_')[0])
        profiles.append((ls, lt, path))

    season_lt = float(atm_sources['season_local_time_h'])
    density = [(float(ls), season_lt, path, float(dz)) for ls, path, dz in atm_sources['seasons']]
    lt_season = 160.3
    density += [(lt_season, float(lt), path, float(dz)) for lt, path, dz in atm_sources['local_times']]

    return MarsWindModel(profiles, density, season_local_time=season_lt, lt_season=lt_season)

### ###



### DARK FLIGHTS ###

def darkCases(study, pieces, inputs, log_rho, atm_ht, wind_model, levels, seed):
    """ Input of OpenDarkflight (PlanetEntryDarkFlightODF) for every piece of every run whose ablation ends in the
    air, with per-run density and wind rows ('case_run'), the map from the cases to the pieces, and the deflection
    of each piece at its hand-over for C_S = 1 ('kick_offset_m', 'kick_tilt_rad'; see deflectedCases). """

    datum = study.planet['datum_elevation']
    grid = atm_ht <= DARK_TOP

    cols = {key: [] for key in ('index', 'ht_areoid_m', 'vel_ms', 'path_angle_deg', 'mass_kg', 'k_metsim',
        'density_kgm3', 'azimuth_deg', 'case_run', 'piece_run', 'piece_row', 'kick_offset_m', 'kick_tilt_rad')}
    wind_u, wind_v = [], []

    for j, p in enumerate(pieces):
        i = p['index']
        u, v = wind_model.wind(inputs['ls'][i], inputs['local_time_h'][i])
        wind_u.append(u)
        wind_v.append(v)
        d = p['dark']
        _, kick_d = pieceDeflections(p, runSeed(seed, i))
        for r in range(len(d['mass'])):
            cols['kick_offset_m'].append(kick_d[r][0])
            cols['kick_tilt_rad'].append(kick_d[r][1])
            cols['index'].append(len(cols['index']))
            cols['ht_areoid_m'].append(d['height'][r] + datum)
            cols['vel_ms'].append(d['velocity'][r])
            cols['path_angle_deg'].append(90.0 - math.degrees(d['zenith'][r]))
            cols['mass_kg'].append(d['mass'][r])
            cols['k_metsim'].append(d['gamma'][r]*p['shape_factor']*p['rho']**(-2.0/3))
            cols['density_kgm3'].append(p['rho'])
            cols['azimuth_deg'].append(inputs['radiant_azimuth_deg'][i])
            cols['case_run'].append(j)
            cols['piece_run'].append(j)
            cols['piece_row'].append(r)

    cases = {key: np.array(val) for key, val in cols.items()}
    cases['index'] = cases['index'].astype(np.int64)
    cases['case_run'] = cases['case_run'].astype(np.int64)
    for key in ('kick_offset_m', 'kick_tilt_rad'):
        cases[key] = cases[key].reshape(-1, 2)
    cases.update({
        'levels_areoid_m': levels + datum,
        'atm_ht_areoid_m': atm_ht[grid] + datum,
        'log10_rho': np.array([log_rho[p['index']][grid] for p in pieces]),
        'temp_K': nominalTemperature(study.planet, atm_ht[grid]),
        'wind_ht_areoid_m': wind_model.ht,
        'wind_u_ms': np.array(wind_u),
        'wind_v_ms': np.array(wind_v),
        })

    return cases


def deflectedCases(cases):
    """ The dark flight cases started from the deflected state of every piece for C_S = 1 (deflectedStart). """

    out = dict(cases)
    n = len(cases['index'])
    starts = [deflectedStart(0.0, 0.0, cases['ht_areoid_m'][c], cases['azimuth_deg'][c], cases['path_angle_deg'][c],
        cases['kick_offset_m'][c], cases['kick_tilt_rad'][c]) for c in range(n)]
    for k, key in enumerate(('lat_deg', 'lon_deg', 'ht_areoid_m', 'azimuth_deg', 'path_angle_deg')):
        out[key] = np.array([s[k] for s in starts], dtype=np.float64).reshape(n)

    return out


def casesDigest(cases, **settings):
    """ SHA-256 of the dark flight cases (every array, with its name, type and shape) and of the settings of the
    flights, to tell whether saved flights were made from them. (clusterStudy leaves out the deflections, which
    only make the starts of the deflected pass, already in its cases.) """

    sha = hashlib.sha256()
    for key in sorted(cases):
        arr = np.ascontiguousarray(np.asarray(cases[key]))
        sha.update('{:s}|{:s}|{:s}|'.format(key, str(arr.dtype), str(arr.shape)).encode())
        sha.update(arr.tobytes())
    sha.update(json.dumps(settings, sort_keys=True).encode())

    return sha.hexdigest()


# Arrays of the dark flight cases with one value per case (the others are per run or per level)
CASE_KEYS = ('index', 'ht_areoid_m', 'vel_ms', 'path_angle_deg', 'mass_kg', 'k_metsim', 'density_kgm3', 'azimuth_deg',
    'case_run', 'piece_run', 'piece_row', 'kick_offset_m', 'kick_tilt_rad', 'lat_deg', 'lon_deg')

# Results of a dark flight at every level (those which are used)
FLIGHT_KEYS = ('vel_ms', 'angle_deg', 'along_m', 'cross_m', 'lat_deg', 'lon_deg')


def subsetCases(cases, mask):
    """ The dark flight cases of a mask, with the arrays of the runs and of the levels. """

    return {key: (np.asarray(val)[mask] if key in CASE_KEYS else val) for key, val in cases.items()}


def grainBasisKicks(pieces, cases, seed):
    """ The size of the own separation of the grains of every dark grain case for C_S = 1 (rad; 0 for the other
    cases) and the length flown since the release (m), for the flights of the basis of the own separation: the
    inherited deflection plus an own separation of that size to the right, or up-and-forward. """

    n = len(cases['index'])
    size = np.zeros(n)
    flown = np.zeros(n)
    own = {}
    for c in range(n):
        j, r = int(cases['piece_run'][c]), int(cases['piece_row'][c])
        p = pieces[j]
        if not p['dark']['grain'][r]:
            continue
        if j not in own:
            own[j] = grainSeparations(p, runSeed(seed, p['index']), arrivals=False)[1]
        if (own[j][r] is None) or (len(own[j][r][1]) == 0):
            continue
        size[c] = math.hypot(own[j][r][1][0, 0], own[j][r][1][0, 1])
        flown[c] = max(p['dark']['length'][r] - p['dark']['birth_length'][r], 0.0)

    return size, flown


def withKick(cases, offset, tilt):
    """ The cases with another deflection at the hand-over (added to theirs). """

    out = dict(cases)
    out['kick_offset_m'] = np.asarray(cases['kick_offset_m']) + offset
    out['kick_tilt_rad'] = np.asarray(cases['kick_tilt_rad']) + tilt

    return out


def passFlights(pass_cases, grain, out_dir, tag, odf_python, odf_path=None, nproc=3, rerun=False, grains_only=False):
    """ The dark flights of a pass: OpenDarkflight for the pieces that are not grains (saved as tag, and used again if
    they were made from the same cases), the port of its integration (PlanetEntryDarkFlightFast) for the grains (not
    saved: a fit with grains of grams has millions of them, flown in minutes).

    Arguments:
        pass_cases: [dict] The cases of the pass (deflected starts already in them).
        grain: [ndarray] Which cases are grains.
        out_dir, tag: [str] Where to save, and the tag of the files (e.g. '_deflected_dyn_pressure').

    Keyword arguments:
        grains_only: [bool] Fly only the grains (the passes of the basis of their own separation).

    Return:
        [dict] FLIGHT_KEYS (n_cases, n_levels, NaN for the cases not flown), 'index', 'opendf_path'.

    """

    n, n_lev = len(pass_cases['index']), len(pass_cases['levels_areoid_m'])
    out = {key: np.full((n, n_lev), np.nan) for key in FLIGHT_KEYS}
    out['index'] = np.asarray(pass_cases['index'])
    out['opendf_path'] = np.array(FLIGHTS_SOURCE)

    others = ~grain
    if np.any(others) and not grains_only:
        sub = subsetCases(pass_cases, others)
        cases_path = os.path.join(out_dir, 'clusters_cases{:s}.npz'.format(tag))
        np.savez_compressed(cases_path, **sub)
        dark_path = os.path.join(out_dir, 'clusters_darkflight{:s}.npz'.format(tag))
        digest = casesDigest({key: val for key, val in sub.items() if key not in ('kick_offset_m', 'kick_tilt_rad')},
            mode='k_matched', dh=DARK_DH)
        fly, note = darkFlightsToRun(dark_path, digest, rerun=rerun)
        if note:
            print("  {:s}: {:s}".format(os.path.basename(dark_path), note), flush=True)
        if fly:
            runOpenDarkflight(cases_path, dark_path, odf_python, odf_path=odf_path, mode='k_matched', dh=DARK_DH,
                nproc=nproc)
        with open(dark_path + '.sha256', 'w') as f:
            f.write(digest + '\n')
        with np.load(dark_path, allow_pickle=False) as npz:
            res = {key: npz[key] for key in npz.files}
        if not np.array_equal(res['index'], sub['index']):
            raise ValueError("The dark flight results are not those of the cases")
        for key in FLIGHT_KEYS:
            out[key][others] = res[key]
        out['opendf_path'] = res['opendf_path']

    if np.any(grain):
        t0 = time.time()
        res = flyCasesFast(subsetCases(pass_cases, grain), mode='k_matched', dh=DARK_DH, nproc=nproc)
        for key in FLIGHT_KEYS:
            out[key][grain] = res[key]
        print("  Dark flight of {:d} grains ({:s}): {:.0f} s".format(int(np.sum(grain)), tag.lstrip('_'),
            time.time() - t0), flush=True)

    return out


def darkFlightsToRun(dark_path, digest, rerun=False):
    """ Whether the dark flights of the cases of the given digest (casesDigest) have to be flown, or those saved in
    dark_path can be used: they are flown if there are none, if asked (rerun), or if the saved ones were made from
    other cases (the digest saved next to them, dark_path + '.sha256'); saved flights without a digest (an earlier
    version) are used as they are.

    Return:
        (fly, note): [bool] Whether to fly them, [str] what was found (None if nothing to say).

    """

    if not os.path.exists(dark_path):
        return True, None

    saved = None
    if os.path.exists(dark_path + '.sha256'):
        with open(dark_path + '.sha256') as f:
            saved = f.read().strip()

    if saved is None:
        return bool(rerun), "no digest of its cases (an earlier version), used as it is"
    if saved != digest:
        return True, "made from other cases, flown again"

    return bool(rerun), None


def darkResponses(cases, dark, dark_deflected):
    """ Shift of the landing point at every level (m, along the motion and to its right) that the deflection for
    C_S = 1 gives, from the two passes of OpenDarkflight.

    The deflection moves the hand-over point up or down (deflectedStart), so a level just below the hand-over of the
    undeflected piece can be above that of the deflected one: there the deflected piece still ablates, and it
    crosses the level on its straight path, shifted as the ablating pieces are (arrivalPosition): by the offset
    up-and-forward over cos(zenith) along the path, and by the offset to the right across it. (Within 250 m below
    both hand-overs, this differs from the shift of OpenDarkflight by 0.2-0.4 m (median) for shifts of 40-50 m in the
    Winchcombe Monte Carlos.)

    """

    azimuth = np.asarray(cases['azimuth_deg'], dtype=np.float64)[:, None]
    heading = np.radians(azimuth + 180.0)
    north = np.radians(dark_deflected['lat_deg'] - dark['lat_deg'])*ODF_RADIUS
    east = np.radians(dark_deflected['lon_deg'] - dark['lon_deg'])*ODF_RADIUS
    along = north*np.cos(heading) + east*np.sin(heading)
    right = -north*np.sin(heading) + east*np.cos(heading)

    # Levels between the two hand-overs: the deflected piece crosses them still ablating
    above = np.isfinite(dark['lat_deg']) & ~np.isfinite(dark_deflected['lat_deg'])
    rows, cols = np.nonzero(above)
    zenith = np.radians(90.0 - np.asarray(cases['path_angle_deg'], dtype=np.float64)[rows])
    along[rows, cols] = cases['kick_offset_m'][rows, 1]/np.cos(zenith)
    right[rows, cols] = cases['kick_offset_m'][rows, 0]

    return along, right

### ###



### ASSEMBLY ###

def _unitVectors(vectors):
    """ The directions of vectors (n, 2) of the same length (0 if they have none). """

    size = math.hypot(vectors[0, 0], vectors[0, 1])

    return vectors/size if size > 0 else np.zeros_like(vectors)


def _joinGrains(vectors, record):
    """ The vectors of the grains of every record (arrays (n, 2), None where a record has none), one row per crater
    (record: the record of each crater; 0 for the craters of a record without). """

    joined = np.zeros((len(record), 2))
    for r, start in zip(*np.unique(record, return_index=True)):
        if vectors[r] is not None:
            joined[start:start + len(vectors[r])] = vectors[r]

    return joined


def runCraters(p, dark_res, levels, soils, rng_seed, min_diams=(MIN_CRATER_MAPPED, MIN_CRATER_SUBMETRE),
    map_level=None, min_crater=None, level_index=None):
    """ Cluster properties of one run at every ground elevation, for every separation coefficient and soil.

    Arguments:
        p: [dict] Pieces of the run (runPieces).
        dark_res: [dict] OpenDarkflight results of its dark pieces, arrays (n_dark, n_levels): 'vel_ms', 'angle_deg',
            'along_m', 'cross_m'.
        levels: [ndarray] Ground elevations (m).
        soils: [list] (C_S, soil) combinations to evaluate, the soil a target name of
            PlanetEntryCraters.targetKeywords.
        rng_seed: [list] Seed of the separation azimuths of the run.

    Keyword arguments:
        min_diams: [tuple] Smallest crater counted, for each set of properties.
        map_level: [int] Also return the craters (x, y, D, dark flight or not; before merging) at this level for the
            nominal combination.
        min_crater: [float] Craters smaller than this (m) are neither merged nor counted; their number and the
            mass of their pieces are given per level ('n_small', 'mass_small_kg'). All craters if None.
        level_index: [ndarray] Indices of the levels done, all if None (the others are left not a number, without
            meteorites).

    Return:
        [dict] (C_S, soil, min_diam) -> dict of arrays over the levels (n, d_max, d_eff, d_med, f_l, and n_small,
            mass_small_kg with min_crater), and 'n_meteorites' (pieces landing below 0.5 km/s), 'map' if asked.

    """

    off_a, _ = pieceDeflections(p, rng_seed)
    own_a, own_d = grainSeparations(p, rng_seed)
    line = p['line']

    a, d = p['arrive'], p['dark']
    n_lev = len(levels)

    # Dark pieces climbing at the hand-over are not flown (see clusterStudy): no crater, no meteorite
    climbing = np.asarray(dark_res['climbing'] if 'climbing' in dark_res else np.zeros(len(d['mass'])), dtype=bool)

    # Craters of the arrivals and of the dark flights, per soil (independent of C_S)
    soil_names = sorted(set(s for _, s in soils))
    crat_a = {s: craterDiameter(a['mass'], a['velocity'], 90 - np.degrees(a['zenith']), p['rho'],
        **targetKeywords(s)) for s in soil_names}
    crat_d = {s: craterDiameter(np.asarray(d['mass'], dtype=np.float64)[:, None], dark_res['vel_ms'],
        dark_res['angle_deg'], p['rho'], **targetKeywords(s)) for s in soil_names}

    # The craters (one per fragment and per grain) of the arrival records and of the dark pieces: the record of each,
    #   and the separation of each grain (of a dark grain, the azimuth of its own separation)
    crater_a = np.repeat(np.arange(len(a['mass'])), [int(n) if own is None else len(own)
        for n, own in zip(a['n_grains'], own_a)]).astype(np.int64)
    own_a_xy = _joinGrains(own_a, crater_a)
    crater_d = np.repeat(np.arange(len(d['mass'])), [int(n) if own is None else len(own[1])
        for n, own in zip(d['n_grains'], own_d)]).astype(np.int64)
    azimuth_d = _joinGrains([None if own is None else _unitVectors(own[1]) for own in own_d], crater_d)
    grain_d = np.array([own is not None for own in own_d], dtype=bool)[crater_d]

    off_a = np.array(off_a, dtype=np.float64).reshape(-1, 2)
    length_a, zenith_a = np.asarray(a['length']), np.asarray(a['zenith'])
    length_d, n_grains_d = np.asarray(d['length']), np.asarray(d['n_grains'])
    level_of_crater = np.asarray(a['level'])[crater_a]

    out = {}
    quantities = ('n', 'd_max', 'd_eff', 'd_med', 'f_l', 'n_sites')
    if min_crater is not None:
        quantities += ('n_small', 'mass_small_kg')
    for key in soils:
        for md in min_diams:
            out[tuple(key) + (md,)] = {q: np.full(n_lev, np.nan) for q in quantities}
    mass_a, mass_d = np.asarray(a['mass'], dtype=np.float64), np.asarray(d['mass'], dtype=np.float64)
    crater_map = None
    n_meteorites = np.zeros(n_lev, dtype=np.int32)

    for k in (range(n_lev) if level_index is None else level_index):
        level = levels[k]

        # The pieces in their dark flight at this level
        dark = (np.asarray(d['height']) > level) & ~climbing
        dark &= ~(np.isfinite(d['lowest']) & (np.asarray(d['lowest']) <= level))
        n_meteorites[k] = int(np.sum(n_grains_d[dark & ~(dark_res['vel_ms'][:, k] >= MIN_CRATER_SPEED)]))

        here_a = np.nonzero(level_of_crater == k)[0]
        here_d = np.nonzero(dark[crater_d])[0]

        for soil in soil_names:

            # The pieces which make a crater, the arrivals first
            in_a = here_a[np.isfinite(crat_a[soil][crater_a[here_a]])]
            in_d = here_d[np.isfinite(crat_d[soil][crater_d[here_d], k])]

            # The craters smaller than min_crater are left out, counted apart
            if min_crater is not None:
                small_a = crat_a[soil][crater_a[in_a]] < min_crater
                small_d = crat_d[soil][crater_d[in_d], k] < min_crater
                n_small = int(np.sum(small_a) + np.sum(small_d))
                mass_small = float(np.sum(mass_a[crater_a[in_a[small_a]]]) + np.sum(mass_d[crater_d[in_d[small_d]]]))
                for key in [key for key in out if key[1] == soil]:
                    out[key]['n_small'][k], out[key]['mass_small_kg'][k] = n_small, mass_small
                in_a, in_d = in_a[~small_a], in_d[~small_d]

            r_a, r_d = crater_a[in_a], crater_d[in_d]
            diam = np.concatenate([crat_a[soil][r_a], crat_d[soil][r_d, k]])
            is_dark = np.concatenate([np.zeros(len(r_a), dtype=bool), np.ones(len(r_d), dtype=bool)])

            # The landing of a dark grain is shifted by its own separation as the flights of its basis (to the right
            #   and up-and-forward) tell, combined by the azimuth of the grain
            shift_along, shift_right = np.zeros(len(in_d)), np.zeros(len(in_d))
            g = np.nonzero(grain_d[in_d])[0]
            if len(g):
                cos_az, sin_az = azimuth_d[in_d[g], 0], azimuth_d[in_d[g], 1]
                shift_along[g] = cos_az*dark_res['own_right_along_m'][r_d[g], k] \
                    + sin_az*dark_res['own_up_along_m'][r_d[g], k]
                shift_right[g] = cos_az*dark_res['own_right_right_m'][r_d[g], k] \
                    + sin_az*dark_res['own_up_right_m'][r_d[g], k]

            for c_s in [c for c, s in soils if s == soil]:
                scale = math.sqrt(c_s)

                x_a, y_a = arrivalPosition(length_a[r_a], zenith_a[r_a], level, line, scale*off_a[r_a].T)
                x_a = x_a + scale*own_a_xy[in_a, 1]/np.cos(zenith_a[r_a])
                y_a = y_a + scale*own_a_xy[in_a, 0]
                x_d, y_d = darkPosition(length_d[r_d], level, line, dark_res['along_m'][r_d, k],
                    dark_res['cross_m'][r_d, k], dark_res['response_along_m'][r_d, k],
                    dark_res['response_right_m'][r_d, k], scale)
                x_d, y_d = x_d + scale*shift_along, y_d + scale*shift_right
                x, y = np.concatenate([x_a, x_d]), np.concatenate([y_a, y_d])

                if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
                    raise ValueError("Craters without a position in run {:d} at level {:.0f} m".format(
                        int(p['index']), level))
                merged = mergeCraters(x, y, diam)

                for md in min_diams:
                    for q, val in clusterProperties(*merged, min_diam=md).items():
                        out[(c_s, soil, md)][q][k] = val

                if (map_level == k) and (c_s == NOMINAL_COEFF) and (soil == NOMINAL_SOIL):
                    crater_map = {'x': x, 'y': y, 'd': diam, 'dark': is_dark}

    out['n_meteorites'] = n_meteorites
    if map_level is not None:
        out['map'] = crater_map

    return out


def _darkRows(dark, index, offset, count):
    """ OpenDarkflight results of the dark pieces of one run (rows offset to offset + count). """

    rows = slice(offset, offset + count)
    keys = ('vel_ms', 'angle_deg', 'along_m', 'cross_m', 'response_along_m', 'response_right_m', 'own_right_along_m',
        'own_right_right_m', 'own_up_along_m', 'own_up_right_m', 'climbing')
    return {key: dark[key][rows] for key in keys if key in dark}


def _runCratersTask(task):
    """ runCraters of one run, at all its levels or some (a task of assembleClusters). """

    p, dark_rows, levels, combos, seed, map_level, min_crater, level_index = task

    return runCraters(p, dark_rows, levels, combos, [int(seed), int(p['index']), 2026], map_level=map_level,
        min_crater=min_crater, level_index=level_index)


def levelParts(n_runs, n_levels, n_workers):
    """ The levels of a run done in one task of assembleClusters: all of them (None) for at least twice as many runs
    as processes; otherwise each run is split into as many tasks as it takes to have twice as many tasks as processes
    (at most one per level), every n-th level in one, which spreads the levels where the merging takes long (those
    of the highest ground, where grains still ablating arrive by the hundred thousand) over the tasks. A fit with
    grains of grams has one run per block with MAX_BLOCK_PIECES. """

    if (n_workers <= 1) or (n_runs >= 2*n_workers):
        return [None]

    n_parts = min(n_levels, -(-2*n_workers//max(n_runs, 1)))

    return [np.arange(c, n_levels, n_parts) for c in range(n_parts)]


def levelsDone(index, levels, high_above=None, high_every=None):
    """ The ground elevations done in each run: all of them, or with high_above (m) those above it only in the runs
    whose index is a multiple of high_every (cellWeights then counts each of them as the mean over those runs). For a
    fit with grains of grams, the merging takes most of the time at the highest ground, where grains still ablating
    arrive by the hundred thousand, a fraction of a percent of the surface.

    Arguments:
        index: [ndarray] Indices of the runs in the Monte Carlo.
        levels: [ndarray] Ground elevations (m).

    Return:
        [ndarray] bool (n_runs, n_levels).

    """

    done = np.ones((len(index), len(levels)), dtype=bool)
    if high_above is not None:
        done[:, np.asarray(levels) > high_above] = (np.asarray(index)%int(high_every) == 0)[:, None]

    return done


def assembleClusters(pieces, dark, levels, seed, combos, map_level=None, n_workers=1, min_crater=None, done=None):
    """ runCraters for every run (smallest crater kept min_crater, m) at its ground elevations done (done: bool,
    n_runs x n_levels, all if None; not a number and no meteorites at the others), in n_workers processes (whole
    runs, or parts of their levels, see levelParts; one task at a time, the runs done at the most elevations first,
    as the tasks take very different times); arrays (n_runs, n_levels) of the properties of every combination. """

    n, n_lev = len(pieces), len(levels)
    done = np.ones((n, n_lev), dtype=bool) if done is None else np.asarray(done, dtype=bool)
    props = {}
    maps = [None]*n if map_level is not None else []
    n_meteorites = np.zeros((n, n_lev), dtype=np.int32)

    offsets = np.concatenate([[0], np.cumsum([len(p['dark']['mass']) for p in pieces])]).astype(np.int64)
    if offsets[-1] != len(dark['vel_ms']):
        raise ValueError("The dark flight results do not match the pieces")
    parts = levelParts(n, n_lev, n_workers)
    jobs = [(j, ks) for j in np.argsort(-np.sum(done, axis=1), kind='stable') for ks in (
        [np.nonzero(done[j])[0]] if parts[0] is None else [part[done[j, part]] for part in parts]) if len(ks)]
    tasks = ((pieces[j], _darkRows(dark, j, offsets[j], offsets[j + 1] - offsets[j]), levels, combos, seed,
        map_level, min_crater, ks) for j, ks in jobs)
    left = np.bincount([j for j, _ in jobs], minlength=n)
    n_runs = int(np.count_nonzero(left))

    pool = multiprocessing.get_context('spawn').Pool(n_workers) if n_workers > 1 else None
    try:
        results = pool.imap(_runCratersTask, tasks) if pool else map(_runCratersTask, tasks)
        t0 = time.time()
        finished = 0
        for (j, ks), res in zip(jobs, results):

            for key, vals in res.items():
                if key in ('n_meteorites', 'map'):
                    continue
                if key not in props:
                    props[key] = {q: np.full((n, n_lev), np.nan) for q in vals}
                for q, arr in vals.items():
                    props[key][q][j, ks] = arr[ks]
            n_meteorites[j, ks] = res['n_meteorites'][ks]
            if (map_level is not None) and np.any(ks == map_level):
                maps[j] = res['map']

            left[j] -= 1
            if left[j] == 0:
                finished += 1
                if (finished%500 == 0) or (finished == n_runs):
                    print("  Craters: {:d}/{:d} runs, {:.0f} s".format(finished, n_runs, time.time() - t0),
                        flush=True)

    finally:
        if pool:
            pool.terminate()
            pool.join()

    return props, n_meteorites, maps

### ###



### SUMMARY ###

def cellWeights(done, level_weights):
    """ Weight of every run at every ground elevation in the averages over the runs and the surface: the area weight
    of the elevation over the share of the runs done there, so that each elevation counts as the mean over its runs
    (an elevation done in one run in K counts K times in those runs), and 0 where not done.

    Arguments:
        done: [ndarray] Elevations done in each run (bool, n_runs x n_levels; levelsDone).
        level_weights: [ndarray] Area weight of each elevation (hypsometry).

    Return:
        [ndarray] (n_runs, n_levels).

    """

    done = np.asarray(done, dtype=bool)
    level_weights = np.asarray(level_weights, dtype=np.float64)
    share = np.mean(done, axis=0)
    if np.any((share == 0) & (level_weights > 0)):
        raise ValueError("A ground elevation of the surface is done in no run")

    return np.where(done, level_weights/np.where(share > 0, share, 1.0), 0.0)


def summarizeClusters(props, n_meteorites, weights):
    """ Outcomes averaged over the surface (mean and standard error over the runs) and distributions (5/16/50/84/95 %,
    weighted by the surface area) of the cluster properties, for every combination (C_S, soil, smallest crater).
    weights: area weights of the ground elevations, or of every run at every elevation (cellWeights). """

    quants = (0.05, 0.16, 0.5, 0.84, 0.95)
    out = {'quantiles': list(quants), 'combos': {}}
    weights = np.broadcast_to(np.asarray(weights, dtype=np.float64), np.shape(n_meteorites))

    # The runs done at the same elevations are alike, but not those done at others (their sums over the surface have
    #   another mean): the standard error is that of the scatter of each group of runs about its own mean
    group = np.unique(weights > 0, axis=0, return_inverse=True)[1].reshape(-1)
    groups = [np.nonzero(group == g)[0] for g in np.unique(group)]

    def _prob(mask):
        per_run = np.sum(np.where(mask, weights, 0.0), axis=1)
        var = sum(len(g)*np.var(per_run[g], ddof=1) for g in groups if len(g) > 1)
        return {'p': float(np.mean(per_run)), 'se': float(math.sqrt(var)/len(per_run))}

    def _dist(values, mask):
        w = np.broadcast_to(weights, values.shape)
        ok = mask & np.isfinite(values)
        return weightedQuantiles(values[ok], w[ok], quants) if np.any(ok) else [None]*len(quants)

    for key, pr in props.items():
        c_s, soil, md = key
        n = np.nan_to_num(pr['n'], nan=0.0)
        single, cluster, any_ = n == 1, n >= 2, n >= 1
        p_single, p_cluster = _prob(single), _prob(cluster)
        share = p_cluster['p']/(p_single['p'] + p_cluster['p']) if (p_single['p'] + p_cluster['p']) > 0 else None
        out['combos']['{:g}|{:s}|{:g}'.format(c_s, soil, md)] = {
            'c_s': c_s, 'soil': soil, 'min_diam_m': md,
            'none': _prob(n == 0), 'single': p_single, 'cluster': p_cluster, 'cluster_share': share,
            'd_eff_m': _dist(pr['d_eff'], any_),
            'single_d_m': _dist(pr['d_max'], single),
            'cluster_n_c': _dist(pr['n'], cluster),
            'cluster_d_eff_m': _dist(pr['d_eff'], cluster),
            'cluster_d_med_m': _dist(pr['d_med'], cluster),
            'cluster_f_l': _dist(pr['f_l'], cluster),
            'several_sites': _prob(np.nan_to_num(pr['n_sites'], nan=0.0) >= 2),
            }
        if 'n_small' in pr:
            out['combos']['{:g}|{:s}|{:g}'.format(c_s, soil, md)].update({
                'small_craters_left_out': float(np.mean(np.sum(np.nan_to_num(pr['n_small'], nan=0.0)*weights,
                    axis=1))),
                'small_craters_mass_kg': float(np.mean(np.sum(np.nan_to_num(pr['mass_small_kg'], nan=0.0)*weights,
                    axis=1)))})

    out['meteorites'] = {'at_least_one': _prob(n_meteorites >= 1),
        'number': _dist(n_meteorites.astype(np.float64), n_meteorites >= 1)}

    return out


def _key(c_s, soil, md):
    return '{:g}|{:s}|{:g}'.format(c_s, soil, md)


def writeTable(summaries, observed, out_dir):
    """ Table 12 (CSV and JSON): one column per Monte Carlo, and the observed new impacts of Mars. """

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'table12_crater_clusters.json'), 'w') as f:
        json.dump({'model': summaries, 'observed': observed}, f, indent=2)

    labels = list(summaries.keys())
    rows = [('Runs', [summaries[lab]['n_runs'] for lab in labels], '')]
    if any(summaries[lab].get('high_above_m') is not None for lab in labels):
        rows.append(('Runs done at the highest ground (each elevation the mean over them)', ['all'
            if summaries[lab].get('high_above_m') is None else '{:d}, above {:g} km (one in {:d})'.format(
            summaries[lab]['n_runs_high'], summaries[lab]['high_above_m']/1000, summaries[lab]['high_every'])
            for lab in labels], ''))

    def _pct(entry):
        return '{:.1f} +- {:.1f}'.format(100*entry['p'], 100*entry['se'])

    def _q(values, fmt, idx=(0, 2, 4)):
        return ' / '.join('-' if values[i] is None else fmt.format(values[i]) for i in idx)

    obs_small = observed.get('neidhart_deff_0_3', {})
    pod = {k: observed.get('podobnaya_deff_{:s}'.format(k), {}) for k in ('0_2', '0_3', '0_100')}

    for md, title in ((MIN_CRATER_MAPPED, 'craters of at least 1 m (HiRISE mapping)'),
            (MIN_CRATER_SUBMETRE, 'craters of at least 0.5 m')):
        k = _key(NOMINAL_COEFF, NOMINAL_SOIL, md)
        c = {lab: summaries[lab]['combos'][k] for lab in labels}
        rows.append(('Counting {:s}, C_S = {:g}, soil of Collins et al. 2022'.format(title, NOMINAL_COEFF),
            ['']*len(labels), ''))
        rows.append(('  No crater (%)', [_pct(c[lab]['none']) for lab in labels], ''))
        rows.append(('  A single crater (%)', [_pct(c[lab]['single']) for lab in labels], ''))
        rows.append(('  A cluster, two craters or more (%)', [_pct(c[lab]['cluster']) for lab in labels], ''))
        obs = ''
        if md == MIN_CRATER_MAPPED and pod['0_2']:
            obs = '{:.0f} (D_eff < 2 m), {:.0f} (< 3 m), {:.0f} (all)'.format(100*pod['0_2']['cluster_share'],
                100*pod['0_3']['cluster_share'], 100*pod['0_100']['cluster_share'])
        rows.append(('  Clusters among the impacts with a crater (%)', ['-' if c[lab]['cluster_share'] is None
            else '{:.1f}'.format(100*c[lab]['cluster_share']) for lab in labels], obs))
        rows.append(('  Effective diameter D_eff (m) 5/50/95%', [_q(c[lab]['d_eff_m'], '{:.2f}') for lab in labels],
            ''))
        rows.append(('  Clusters: number of craters N_c 50/95%', [_q(c[lab]['cluster_n_c'], '{:.0f}', (2, 4))
            for lab in labels], '' if md != MIN_CRATER_MAPPED or not obs_small else _q(obs_small['n_c'], '{:.0f}',
            (2, 4)) + ' (D_eff < 3 m)'))
        rows.append(('  Clusters: dispersion d_med (m) 5/50/95%', [_q(c[lab]['cluster_d_med_m'], '{:.0f}')
            for lab in labels], '' if md != MIN_CRATER_MAPPED or not obs_small else _q(obs_small['d_med_m'],
            '{:.0f}') + ' (D_eff < 3 m)'))
        rows.append(('  Clusters: f_L, craters larger than D_max/2, 50%', [_q(c[lab]['cluster_f_l'], '{:.2f}', (2,))
            for lab in labels], '' if md != MIN_CRATER_MAPPED or not obs_small else _q(obs_small['f_l'], '{:.2f}',
            (2,)) + ' (D_eff < 3 m)'))
        rows.append(('  Craters at two sites more than {:.0f} km apart (%; the properties are those of the site of '
            'the largest crater)'.format(SITE_LINK/1000), [_pct(c[lab]['several_sites']) for lab in labels], ''))

    rows.append(('Dispersion d_med (m, 50%) of the clusters of craters of at least 0.5 m, by C_S', ['']*len(labels),
        ''))
    for c_s in SEPARATION_COEFFS:
        k = _key(c_s, NOMINAL_SOIL, MIN_CRATER_SUBMETRE)
        rows.append(('  C_S = {:g}{:s}'.format(c_s, {0.0: ' (no separation)', 0.13: ' (theory)',
            NOMINAL_COEFF: ' (nominal)'}.get(c_s, '')), [_q(summaries[lab]['combos'][k]['cluster_d_med_m'], '{:.0f}',
            (2,)) for lab in labels], ''))

    rows.append(('Other soils (craters of at least 1 m, C_S = {:g}): clusters, single craters (%)'.format(
        NOMINAL_COEFF), ['']*len(labels), ''))
    extra = sorted(set(c['soil'] for lab in labels for c in summaries[lab]['combos'].values()) \
        - set(OTHER_SOILS + (NOMINAL_SOIL,)))
    for soil in OTHER_SOILS + tuple(extra):
        k = _key(NOMINAL_COEFF, soil, MIN_CRATER_MAPPED)
        rows.append(('  ' + REGOLITH_NAMES.get(soil, targetLabel(soil)), ['{:.1f}, {:.1f}'.format(
            100*summaries[lab]['combos'][k]['cluster']['p'], 100*summaries[lab]['combos'][k]['single']['p'])
            for lab in labels], ''))

    rows.append(('Meteorites: pieces landing slower than 0.5 km/s, at least one (%)',
        [_pct(summaries[lab]['meteorites']['at_least_one']) for lab in labels], ''))

    with open(os.path.join(out_dir, 'table12_crater_clusters.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Quantity'] + labels + ['Observed new impacts of Mars'])
        for label, vals, obs in rows:
            writer.writerow([label] + list(vals) + [obs])

### ###



### FIGURE ###

def _exampleRun(props, n_meteorites, maps, weights, k0):
    """ Index of a typical cluster at level k0 for the map of figure 21: among the runs whose craters of at least
    0.5 m make a cluster there, the one with the median number of craters and, among those, the median d_med. """

    pr = props[(NOMINAL_COEFF, NOMINAL_SOIL, MIN_CRATER_SUBMETRE)]
    n = np.nan_to_num(pr['n'][:, k0])
    cand = np.nonzero(n >= 2)[0]
    if not len(cand):
        cand = np.nonzero(n >= 1)[0]
    if not len(cand):
        return None
    n_med = np.median(n[cand])
    cand = cand[n[cand] == n[cand][np.argmin(np.abs(n[cand] - n_med))]]
    d = pr['d_med'][cand, k0]
    if np.all(~np.isfinite(d)):
        return int(cand[0])
    d_ok = np.where(np.isfinite(d), d, np.inf)
    return int(cand[np.argmin(np.abs(d_ok - np.nanmedian(d)))])


def makeClusterFigure(results, observed, out_dir, neidhart_csv=None):
    """ Figure 21: (a, b) a typical crater field at the mean surface for the first two Monte Carlos, (c) outcome of
    the impacts (no crater, single crater, cluster) counting craters of at least 1 m and 0.5 m, with the observed
    share of clusters, (d) dispersion of the clusters against the observed small clusters. """

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from wmpl.MetSim.PlanetEntryFigures import _setStyle, _panelLabel, _save, COLOR_PLANET, COLOR_MUTED, COLOR_OBS

    _setStyle()
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    labels = list(results.keys())

    # (a, b) Maps
    for ax, label in zip(axes[0], labels[:2] + [None]*(2 - len(labels[:2]))):
        if label is None:
            ax.axis('off')
            continue
        res = results[label]
        j = res['example']
        cmap = res['maps'][j] if j is not None else None
        if not cmap or not len(cmap['d']):
            ax.text(0.5, 0.5, 'no crater', transform=ax.transAxes, ha='center')
            continue
        x0 = float(np.average(cmap['x'], weights=cmap['d']**3))
        y0 = float(np.average(cmap['y'], weights=cmap['d']**3))
        mag = 10.0
        for x, y, d, dk in zip(cmap['x'], cmap['y'], cmap['d'], cmap['dark']):
            color = COLOR_MUTED if dk else COLOR_PLANET
            face = color if d >= MIN_CRATER_MAPPED else 'none'
            ax.add_patch(Circle((y - y0, x - x0), mag*d/2, facecolor=face, edgecolor=color, linewidth=1.2))
        span = max(30.0, 1.25*np.max(np.hypot(cmap['x'] - x0, cmap['y'] - y0)) + mag*np.max(cmap['d']))
        ax.set_xlim(-span, span)
        ax.set_ylim(-span, span)
        ax.set_aspect('equal')
        ax.set_xlabel('Across the path (m)')
        ax.set_ylabel('Along the path (m), motion upwards')
        pr = res['props'][(NOMINAL_COEFF, NOMINAL_SOIL, MIN_CRATER_SUBMETRE)]
        k0 = res['k0']
        ax.set_title('{:s}: run {:d}, mean surface\n{:d} craters of 0.5 m or more, d_med {:.0f} m'.format(label,
            int(res['index'][j]), int(np.nan_to_num(pr['n'][j, k0])), pr['d_med'][j, k0]), fontsize=10)
        ax.text(0.02, 0.02, 'Circles 10x the rim diameter; filled: 1 m or more\nred: still ablating, grey: after '
            'a dark flight', transform=ax.transAxes, fontsize=8, va='bottom', color=COLOR_OBS)
        _panelLabel(ax, 'ab'[labels.index(label)])

    # (c) Single craters and clusters among the impacts that make a crater (as the observed share), with the share
    #   of the impacts that make none in the label
    ax = axes[1][0]
    bar_labels = []
    row = 0
    for label in labels:
        for md in (MIN_CRATER_MAPPED, MIN_CRATER_SUBMETRE):
            c = results[label]['summary']['combos'][_key(NOMINAL_COEFF, NOMINAL_SOIL, md)]
            with_crater = c['single']['p'] + c['cluster']['p']
            left = 0.0
            for name, color in (('cluster', COLOR_PLANET), ('single', '#f5c08a')):
                p = 100*c[name]['p']/with_crater if with_crater > 0 else 0.0
                ax.barh(row, p, left=left, color=color, edgecolor='white', linewidth=0.6,
                    label={'cluster': 'Cluster (2 craters or more)', 'single': 'Single crater'}[name]
                    if row == 0 else None)
                if p >= 5:

                    # The label in the middle of the bar, or to a side of it if a line of the observed share is there
                    places = [(left + p/2 + dx, row, 'center', 'center') for dx in (0, -4, 4, -8, 8)
                        if abs(dx) <= max(p/2 - 3, 0)]
                    movableText(ax, places, '{:.0f}'.format(p), fontsize=8, bars=False, clearance=4.0)
                left += p
            bar_labels.append('{:s}\ncraters >= {:g} m\n(no crater: {:.0f}%)'.format(label, md,
                100*c['none']['p']))
            row += 1
    for key, style in (('podobnaya_deff_0_2', ':'), ('podobnaya_deff_0_3', '-.')):
        pod = observed.get(key)
        if pod:
            ax.axvline(100*pod['cluster_share'], color=COLOR_OBS, linestyle=style, linewidth=1.2,
                label='Observed clusters, sites of D_eff < {:s} m ({:.0f}%)'.format(key.split('_')[-1],
                100*pod['cluster_share']))
    ax.set_yticks(range(len(bar_labels)))
    ax.set_yticklabels(bar_labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel('Share of the impacts that make a crater (%)')
    ax.legend(fontsize=8, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2)
    _panelLabel(ax, 'c')

    # (d) Dispersion
    ax = axes[1][1]
    styles = ['-', '--', ':']
    for s, label in zip(styles, labels):
        res = results[label]
        for c_s, color in ((NOMINAL_COEFF, COLOR_PLANET), (0.13, COLOR_MUTED)):
            pr = res['props'][(c_s, NOMINAL_SOIL, MIN_CRATER_SUBMETRE)]
            mask = np.nan_to_num(pr['n']) >= 2
            vals = pr['d_med'][mask]
            w = np.broadcast_to(res['weights'], mask.shape)[mask]
            ok = np.isfinite(vals)
            if not np.any(ok):
                continue
            order = np.argsort(vals[ok])
            cum = np.cumsum(w[ok][order])
            ax.plot(vals[ok][order], cum/cum[-1], color=color, linestyle=s, linewidth=1.6,
                label='{:s}, C_S = {:g} (craters >= 0.5 m)'.format(label, c_s))
    if neidhart_csv:
        d_med, d_eff = [], []
        with open(neidhart_csv) as f:
            for row in csv.DictReader(f):
                d_eff.append(float(row['D_eff']))
                d_med.append(float(row['d_med']))
        d_med, d_eff = np.array(d_med), np.array(d_eff)
        obs = np.sort(d_med[d_eff < 3])
        if len(obs):
            ax.step(obs, np.arange(1, len(obs) + 1)/len(obs), where='post', color=COLOR_OBS, linewidth=1.6,
                label='Observed clusters, D_eff < 3 m ({:d}, craters >= 1 m)'.format(len(obs)))
    ax.set_xscale('log')
    ax.set_xlabel('Dispersion d_med (m)')
    ax.set_ylabel('Cumulative share of the clusters')
    ax.legend(fontsize=7.5, frameon=False, loc='lower right')
    _panelLabel(ax, 'd')

    fig.tight_layout()

    return _save(fig, out_dir, 'fig21_crater_clusters')

### ###



### STUDY ###

def runBlocks(n_dark, max_pieces=MAX_BLOCK_PIECES):
    """ Consecutive blocks of runs with at most max_pieces dark pieces each (at least one run).

    Arguments:
        n_dark: [ndarray] Dark pieces of every run.

    Return:
        [list] (first, last + 1) of every block.

    """

    blocks = []
    first, total = 0, 0
    for j, n in enumerate(n_dark):
        if (j > first) and (total + n > max_pieces):
            blocks.append((first, j))
            first, total = j, 0
        total += int(n)
    blocks.append((first, len(n_dark)))

    return blocks


# Counts of a block of runs (clusterBlock), and the arrays of a crater map
BLOCK_COUNTS = ('n_dark', 'n_grains', 'n_climbing', 'runs_climbing')
MAP_KEYS = ('x', 'y', 'd', 'dark')


def saveBlock(path, part, digest):
    """ The results of a block of runs (clusterBlock: properties, meteorites, counts, and the crater maps of the runs
    one after the other) with the digest of what they were made from (see loadBlock, blockMap). """

    maps = part['maps']
    arrays = {'digest': np.array(digest), 'n_meteorites': part['n_meteorites'],
        'counts': np.array([part[key] for key in BLOCK_COUNTS], dtype=np.int64),
        'opendf_path': np.array(part['opendf_path']),
        'map_sizes': np.array([-1 if m is None else len(m['d']) for m in maps], dtype=np.int64)}
    for q in MAP_KEYS:
        arrays['map_' + q] = np.concatenate([np.asarray(m[q]) for m in maps if m is not None]
            or [np.zeros(0, dtype=bool if q == 'dark' else np.float64)])
    for key, pr in part['props'].items():
        for q, arr in pr.items():
            arrays['props|{:s}|{:s}'.format(_key(*key), q)] = arr
    np.savez_compressed(path, **arrays)


def loadBlock(path, digest):
    """ The results of a block of runs saved by saveBlock, without the maps (blockMap), or None if there are none or
    they were made from something else. """

    if not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=False) as npz:
        if str(npz['digest']) != digest:
            return None
        part = {'props': {}, 'n_meteorites': npz['n_meteorites'], 'opendf_path': str(npz['opendf_path'])}
        part.update(zip(BLOCK_COUNTS, (int(c) for c in npz['counts'])))
        for name in npz.files:
            if name.startswith('props|'):
                _, c_s, soil, md, q = name.split('|')
                part['props'].setdefault((float(c_s), soil, float(md)), {})[q] = npz[name]

    return part


def blockMap(path, j):
    """ The crater map of the j-th run of a block saved by saveBlock (None if it has none). """

    with np.load(path, allow_pickle=False) as npz:
        sizes = npz['map_sizes']
        if sizes[j] < 0:
            return None
        start = int(np.sum(np.maximum(sizes[:j], 0)))

        return {q: npz['map_' + q][start:start + sizes[j]] for q in MAP_KEYS}


def defaultCombos(targets=()):
    """ The (C_S, soil) combinations of the crater stage: every C_S with the nominal soil, the other soils at
    the nominal C_S, and the targets (names of PlanetEntryCraters.targetKeywords) at the nominal C_S. """

    return [(c_s, NOMINAL_SOIL) for c_s in SEPARATION_COEFFS] + [(NOMINAL_COEFF, s) for s in OTHER_SOILS] \
        + [(NOMINAL_COEFF, s) for s in targets if s not in OTHER_SOILS + (NOMINAL_SOIL,)]


def clusterBlock(study, label, tag, runs, data, inputs, log_rho, atm_ht, wind_model, out_dir, odf_python,
    odf_path=None, n_workers=3, nproc=3, rerun=False, min_crater=None, done=None, combos=None):
    """ The crater clusters of some runs of a Monte Carlo: their pieces (rerun, or those saved), dark flights and
    craters. The results are saved in craters_<label><tag>.npz (saveBlock), and used again if made from the same
    pieces file and settings (a long study can be stopped and run again).

    Arguments:
        label, tag: [str] Monte Carlo, and what is added to the names of the files (pieces_<label><tag>.npz, ...).
        runs: [ndarray] Indices of the runs.
        data: [dict] The saved Monte Carlo (loadMonteCarlo).
        inputs, log_rho, atm_ht: Its entry conditions and atmospheres (sampleInputs), and the heights of the latter.
        wind_model: [MarsWindModel]

    Keyword arguments:
        done: [ndarray] Ground elevations done in each run (levelsDone), all if None.
        combos: [list] (C_S, soil) combinations of the craters, defaultCombos() if None.

    Return:
        [dict] 'props' and 'n_meteorites' of assembleClusters, 'n_dark', 'n_grains', 'n_climbing' (dark pieces,
            those that are grains, those climbing at the hand-over), 'runs_climbing' (runs with some of the latter),
            'opendf_path', 'craters_path' (the saved results, with the crater maps, see blockMap).

    """

    levels, seed = data['levels_m'], int(data['seed'])
    k0 = int(np.argmin(np.abs(levels)))
    combos = defaultCombos() if combos is None else [(float(c_s), str(soil)) for c_s, soil in combos]
    done = np.ones((len(runs), len(levels)), dtype=bool) if done is None else np.asarray(done, dtype=bool)

    pieces_path = os.path.join(out_dir, 'pieces_{:s}{:s}.npz'.format(label, tag))
    craters_path = os.path.join(out_dir, 'craters_{:s}{:s}.npz'.format(label, tag))

    def _digest():
        return casesDigest({'runs': np.asarray(runs, dtype=np.int64), 'done': done, 'levels': levels},
            pieces=fileDigest(pieces_path), combos=combos, min_crater=min_crater, seed=seed, map_level=k0)

    if (not rerun) and os.path.exists(pieces_path):
        saved = loadBlock(craters_path, _digest())
        if saved is not None:
            print("  Craters of runs {:d} to {:d}: saved".format(int(runs[0]), int(runs[-1])), flush=True)
            saved['craters_path'] = craters_path
            return saved

    if rerun or not os.path.exists(pieces_path):
        pieces = rerunPieces(study, data, inputs, log_rho, atm_ht, n_workers=n_workers, runs=runs)
        savePieces(pieces_path, pieces)
    pieces = loadPieces(pieces_path)
    if [p['index'] for p in pieces] != list(runs):
        raise ValueError("The saved pieces are not those of the runs")

    cases = darkCases(study, pieces, inputs, log_rho, atm_ht, wind_model, levels, seed)
    grain = np.array([bool(pieces[int(j)]['dark']['grain'][int(r)]) for j, r in zip(cases['piece_run'],
        cases['piece_row'])], dtype=bool)

    # The passes of the dark flights: the pieces as MetSim leaves them, and deflected for C_S = 1 (OpenDarkflight for
    #   the fragments, its port for the grains)
    deflected = deflectedCases(cases)
    dark = passFlights(cases, grain, out_dir, '_{:s}{:s}'.format(label, tag), odf_python, odf_path=odf_path,
        nproc=nproc, rerun=rerun)
    dark_deflected = passFlights(deflected, grain, out_dir, '_deflected_{:s}{:s}'.format(label, tag), odf_python,
        odf_path=odf_path, nproc=nproc, rerun=rerun)
    dark['response_along_m'], dark['response_right_m'] = darkResponses(cases, dark, dark_deflected)
    del dark_deflected

    # A piece climbing at the hand-over in a pass is not flown: OpenDarkflight integrates in height downwards, and its
    #   flight diverges
    climbing = (cases['path_angle_deg'] <= 0) | (deflected['path_angle_deg'] <= 0)

    # The basis of the own separation of the dark grains: the shift of the landing that an own separation to the
    #   right, or up-and-forward, of the size of theirs gives, on top of the inherited deflection
    if np.any(grain):
        size, flown = grainBasisKicks(pieces, cases, seed)
        for name, unit in (('right', (1.0, 0.0)), ('up', (0.0, 1.0))):
            tilt = np.column_stack([size*unit[0], size*unit[1]])
            basis = withKick(cases, np.column_stack([size*flown*unit[0], size*flown*unit[1]]), tilt)
            basis_deflected = deflectedCases(basis)
            flights = passFlights(basis_deflected, grain, out_dir, '_own_{:s}_{:s}{:s}'.format(name, label, tag),
                odf_python, nproc=nproc, grains_only=True)
            along, right = darkResponses(basis, dark, flights)
            dark['own_{:s}_along_m'.format(name)] = along - dark['response_along_m']
            dark['own_{:s}_right_m'.format(name)] = right - dark['response_right_m']
            climbing |= grain & (basis_deflected['path_angle_deg'] <= 0)
            del flights
    dark['climbing'] = climbing

    props, n_meteorites, maps = assembleClusters(pieces, dark, levels, seed, combos, map_level=k0,
        n_workers=n_workers, min_crater=min_crater, done=done)

    part = {'props': props, 'n_meteorites': n_meteorites, 'maps': maps, 'n_dark': len(cases['index']),
        'n_grains': int(np.sum(grain)), 'n_climbing': int(np.sum(climbing)),
        'runs_climbing': len(np.unique(np.asarray(cases['piece_run'])[climbing])),
        'opendf_path': str(dark['opendf_path'])}
    saveBlock(craters_path, part, _digest())
    del part['maps']
    part['craters_path'] = craters_path

    return part


def joinBlocks(parts):
    """ The results of the blocks of runs (clusterBlock) together, as those of one block (without the maps). """

    out = {'props': {key: {q: np.concatenate([part['props'][key][q] for part in parts]) for q in pr}
        for key, pr in parts[0]['props'].items()},
        'n_meteorites': np.concatenate([part['n_meteorites'] for part in parts])}
    for key in BLOCK_COUNTS:
        out[key] = sum(part[key] for part in parts)

    # The flights of the fragments, if a block has any
    paths = [part['opendf_path'] for part in parts]
    out['opendf_path'] = next((path for path in paths if path != FLIGHTS_SOURCE), paths[0])

    return out


def clusterStudy(study, label, mc_dir, wind_dir, out_dir, odf_python, odf_path=None, n_workers=3, nproc=3,
    n_runs=None, rerun=False, max_pieces=MAX_BLOCK_PIECES, min_crater=None, high_above=None, high_every=None,
    combos=None):
    """ Crater clusters of the climatology Monte Carlo saved in mc_dir (see the module description). The runs are done
    in blocks of at most max_pieces dark pieces (one block for a fit with few of them, whose files have no block in
    their names). The craters smaller than min_crater (m) are neither merged nor counted (runCraters). With
    high_above (m), the ground above it is done in one run in high_every only (levelsDone), each elevation there
    counting as the mean over those runs (cellWeights). combos: the (C_S, soil) combinations of the craters
    (defaultCombos() if None).

    Return:
        [dict] 'summary' (summarizeClusters), 'props' (arrays per combination), 'weights' (of every run at every
            elevation, cellWeights), 'index' (run indices), 'example' (the run of the map of figure 21) and 'maps'
            ({example: its crater map}; those of all the runs are in the craters_<label><tag>.npz of their block),
            'k0' (index of the mean surface level), 'n_meteorites'.

    """

    data = loadMonteCarlo(os.path.join(mc_dir, 'mc_climatology.npz'))
    levels, weights = data['levels_m'], data['level_weights']
    n_all = len(data['ls'])

    atm_model = rebuildAtmosphere(study, mc_dir, levels)
    inputs, log_rho, _ = sampleInputs(study, atm_model, n_all, np.random.default_rng(int(data['seed'])),
        dust_storm=bool(data['dust_storm']))
    if not (np.array_equal(inputs['zenith_deg'], data['zenith_deg']) and np.array_equal(inputs['ls'], data['ls'])):
        raise ValueError("The resampled entry conditions differ from the saved runs")

    os.makedirs(out_dir, exist_ok=True)
    runs = np.arange(n_all if n_runs is None else min(int(n_runs), n_all))
    tag = '' if n_runs is None else '_first{:d}'.format(len(runs))
    wind_model = windModelFromDirectory(wind_dir, loadAtmosphereSources(mc_dir))
    done = levelsDone(runs, levels, high_above=high_above, high_every=high_every)

    blocks = runBlocks(np.max(data['n_pieces_dark'][runs], axis=1), max_pieces=max_pieces)
    parts = []
    for k, (first, stop) in enumerate(blocks):
        block_tag = tag
        if len(blocks) > 1:
            block_tag = '{:s}_block{:03d}'.format(tag, k)
            print("  Block {:d}/{:d} of {:s}: runs {:d} to {:d}".format(k + 1, len(blocks), label, first, stop - 1),
                flush=True)
        parts.append(clusterBlock(study, label, block_tag, runs[first:stop], data, inputs, log_rho, atm_model.ht,
            wind_model, out_dir, odf_python, odf_path=odf_path, n_workers=n_workers, nproc=nproc, rerun=rerun,
            min_crater=min_crater, done=done[first:stop], combos=combos))
    res = joinBlocks(parts)
    props, n_meteorites = res['props'], res['n_meteorites']
    cell_weights = cellWeights(done, weights)

    np.savez_compressed(os.path.join(out_dir, 'clusters_{:s}{:s}.npz'.format(label, tag)), index=runs,
        levels_m=levels, level_weights=weights, done=done, cell_weights=cell_weights, n_meteorites=n_meteorites,
        **{'{:s}_{:s}'.format(q, _key(*key).replace('|', '_')): arr for key, pr in props.items()
            for q, arr in pr.items() if key[:2] == (NOMINAL_COEFF, NOMINAL_SOIL)})

    k0 = int(np.argmin(np.abs(levels)))
    summary = summarizeClusters(props, n_meteorites, cell_weights)
    summary.update({'n_runs': int(len(runs)), 'trigger': str(data.get('trigger', 'dyn_pressure')),
        'n_dark_pieces': res['n_dark'], 'n_dark_grain_pieces': res['n_grains'], 'n_dark_climbing': res['n_climbing'],
        'n_runs_dark_climbing': res['runs_climbing'], 'wind': wind_model.sources, 'dark_dh_m': DARK_DH,
        'opendf_path': res['opendf_path'], 'grain_flights': FLIGHTS_SOURCE if res['n_grains'] else None,
        'min_crater_m': min_crater, 'high_above_m': high_above, 'high_every': high_every,
        'n_runs_high': int(np.sum(np.all(done, axis=1)))})

    # The crater map of the example run, from the saved results of its block
    example = _exampleRun(props, n_meteorites, None, cell_weights, k0)
    maps = {}
    if example is not None:
        b = next(b for b, (first, stop) in enumerate(blocks) if first <= example < stop)
        maps[example] = blockMap(parts[b]['craters_path'], example - blocks[b][0])

    return {'summary': summary, 'props': props, 'weights': cell_weights, 'index': runs, 'maps': maps,
        'example': example, 'k0': k0, 'n_meteorites': n_meteorites}

### ###



### OBSERVATIONS ###

def observedClusters(neidhart_csv=None, podobnaya_xlsx=None, d_eff_bins=((0, 2), (0, 3), (2, 4), (0, 100))):
    """ Properties of the observed new impacts of Mars (see the module description), per range of effective
    diameter: from Neidhart et al. (2021) the clusters (N_c, d_med, f_L), from Podobnaya et al. (2026) the share
    of clusters among all impact sites. """

    out = {}
    q = (0.05, 0.16, 0.5, 0.84, 0.95)

    if neidhart_csv:
        rows = []
        with open(neidhart_csv) as f:
            for row in csv.DictReader(f):
                rows.append({k: float(row[k]) for k in ('D_eff', 'N_c', 'd_med', 'f_L', 'D_max')})
        d_eff = np.array([r['D_eff'] for r in rows])
        for lo, hi in d_eff_bins:
            sel = [r for r, de in zip(rows, d_eff) if lo <= de < hi]
            if not sel:
                continue
            out['neidhart_deff_{:g}_{:g}'.format(lo, hi)] = {
                'n_clusters': len(sel),
                'quantiles': list(q),
                'n_c': [float(v) for v in np.quantile([r['N_c'] for r in sel], q)],
                'd_med_m': [float(v) for v in np.quantile([r['d_med'] for r in sel], q)],
                'f_l': [float(v) for v in np.quantile([r['f_L'] for r in sel], q)],
                'share_two_craters': float(np.mean([r['N_c'] == 2 for r in sel])),
                }

    if podobnaya_xlsx:
        # The summary table of the catalogue (Extended Catalog_Summary.xlsx, or the same as CSV as in wmpl/share):
        #   the number of craters and the effective diameter are its 5th and 7th columns
        if podobnaya_xlsx.lower().endswith('.csv'):
            with open(podobnaya_xlsx, encoding='utf-8') as f:
                table = list(csv.reader(f))[1:]
            n_cr = np.array([float(r[4]) if r[4].strip() else np.nan for r in table])
            d_eff = np.array([float(r[6]) if r[6].strip() else np.nan for r in table])
        else:
            import pandas
            df = pandas.read_excel(podobnaya_xlsx)
            n_cr = df.iloc[:, 4].to_numpy(dtype=np.float64)
            d_eff = df.iloc[:, 6].to_numpy(dtype=np.float64)
        for lo, hi in d_eff_bins:
            sel = (d_eff >= lo) & (d_eff < hi) & np.isfinite(n_cr)
            if not np.any(sel):
                continue
            out['podobnaya_deff_{:g}_{:g}'.format(lo, hi)] = {'n_sites': int(np.sum(sel)),
                'cluster_share': float(np.mean(n_cr[sel] >= 2))}

    return out

### ###



if __name__ == "__main__":

    arg_parser = argparse.ArgumentParser(description="Crater clusters of a Mars entry Monte Carlo.")
    arg_parser.add_argument('json_path', help="MetSim fit (sim_fit JSON).")
    arg_parser.add_argument('--pickle', required=True, help="Trajectory pickle.")
    arg_parser.add_argument('--ht-beg', type=float, default=None, help=HT_BEG_HELP)
    arg_parser.add_argument('--mc', action='append', required=True,
        help="'label|directory' of a Monte Carlo (repeat), with mc_climatology.npz and atmosphere_sources.json.")
    arg_parser.add_argument('--winds', required=True, help="Directory of the MCD wind profiles.")
    arg_parser.add_argument('--odf-python', required=True, help="Python of the OpenDarkflight environment.")
    arg_parser.add_argument('--odf-path', help="Directory holding the opendf package (planets branch).")
    arg_parser.add_argument('--neidhart', help="crater_clusters.csv of Neidhart et al. (2021, Zenodo 5760176).")
    arg_parser.add_argument('--podobnaya', help="Extended Catalog_Summary.xlsx of Podobnaya et al. (2026, Zenodo "
        "18728234).")
    arg_parser.add_argument('--workers', type=int, default=3, help="Processes of the MetSim reruns.")
    arg_parser.add_argument('--nproc', type=int, default=3, help="Processes of the dark flights.")
    arg_parser.add_argument('--n-runs', type=int, help="Only the first n runs (tests).")
    arg_parser.add_argument('--rerun', action='store_true', help="Run again even if saved.")
    arg_parser.add_argument('--min-crater', type=float, default=None, help="Craters smaller than this (m) are neither "
        "merged nor counted, their number and mass given apart (for a fit with 10^5 gram grains per run). All by "
        "default.")
    arg_parser.add_argument('--high-above', type=float, default=None, help="Ground elevations above this (m) are done "
        "in one run in --high-every only, each counting as the mean over those runs (for a fit with grains of grams, "
        "the merging takes most of the time at the highest ground, a fraction of a percent of the surface). All the "
        "runs everywhere by default.")
    arg_parser.add_argument('--high-every', type=int, default=None, help="See --high-above.")
    arg_parser.add_argument('--max-pieces', type=int, default=MAX_BLOCK_PIECES, help="Most dark pieces of the runs of "
        "a block, every grain counted (default %(default)s); the memory goes with the records of the pieces, of up "
        "to hundreds of grains each for a fit with grains of grams.")
    arg_parser.add_argument('--targets', nargs='+', default=[], help="Other crater targets at the nominal "
        "C_S: 'rock', a bedrock of PlanetEntryCraters.MARS_ROCK, or 'layered<t>m' (t metres of regolith over "
        "bedrock).")
    arg_parser.add_argument('--out', required=True, help="Output directory.")
    args = arg_parser.parse_args()
    if ((args.high_above is None) != (args.high_every is None)) or ((args.high_every is not None)
            and (args.high_every < 1)):
        arg_parser.error("--high-above and --high-every go together, --high-every at least 1")

    study = setupStudy(args.json_path, args.pickle, ht_beg=htBeg(args.ht_beg))
    names = {'dyn_pressure': 'Dynamic pressure', 'energy_per_mass': 'Received energy',
        'energy_per_area': 'Received energy per area'}

    results = {}
    for spec in args.mc:
        label, mc_dir = spec.split('|')
        results[names.get(label, label)] = clusterStudy(study, label, mc_dir, args.winds, args.out,
            args.odf_python, odf_path=args.odf_path, n_workers=args.workers, nproc=args.nproc, n_runs=args.n_runs,
            rerun=args.rerun, max_pieces=args.max_pieces, min_crater=args.min_crater, high_above=args.high_above,
            high_every=args.high_every, combos=defaultCombos(args.targets))

    observed = observedClusters(args.neidhart, args.podobnaya)
    summaries = {label: res['summary'] for label, res in results.items()}
    writeTable(summaries, observed, args.out)
    makeClusterFigure(results, observed, args.out, neidhart_csv=args.neidhart)
    for label, s in summaries.items():
        c = s['combos'][_key(NOMINAL_COEFF, NOMINAL_SOIL, MIN_CRATER_MAPPED)]
        c05 = s['combos'][_key(NOMINAL_COEFF, NOMINAL_SOIL, MIN_CRATER_SUBMETRE)]
        print("{:s}: >= 1 m: none {:.3f} single {:.3f} cluster {:.3f} | >= 0.5 m: single {:.3f} cluster {:.3f}, "
            "d_med 50% {}".format(label, c['none']['p'], c['single']['p'], c['cluster']['p'], c05['single']['p'],
            c05['cluster']['p'], c05['cluster_d_med_m'][2]))
