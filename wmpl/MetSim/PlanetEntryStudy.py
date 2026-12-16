""" The whole planet-entry study of one fitted fireball, from its MetSim fit, its trajectory and (optionally) its light
curve, in one command: the steps of the Winchcombe-on-Mars study (winchcombe/mars_entry_newMetSim/make_*.sh), run
one after the other, each in its own process, with the Mars inputs kept in wmpl/share.

Steps (all by default, always in this order):
    nominal             PlanetEntry: the Earth reference and the nominal and envelope runs on Mars.
    figures             PlanetEntryFigures: figures 1-10, tables 1-5 (with the MCD sites and atmosphere variants).
    triggers            PlanetEntryTriggers: figures 17-19, tables 9-10 (the fragmentation triggers).
    monte_carlo         PlanetEntryMonteCarlo, dynamic-pressure trigger: figures 11-15, tables 6-7.
    visibility          PlanetEntryVisibility: figure 16, table 8.
    monte_carlo_energy  PlanetEntryMonteCarlo, received-energy trigger (same sampled entries).
    darkflight          PlanetEntryDarkFlight: figure 20, table 11 (OpenDarkflight, planets branch).
    clusters            PlanetEntryClusters: figure 21, table 12 (OpenDarkflight, the MCD winds, the catalogues).

The Mars inputs, which do not depend on the fireball, are in wmpl/share: the MCD 6.2 profiles at 0 N 0 E (season,
local time, dust storm and other scenarios, wmpl/share/mars_mcd/atmospheres), the two MCD sites of the comparison
(sites), the MCD winds (winds), the MCD 6.1 profile of Vovk et al. (2026), the MOLA hypsometry and the catalogues of
new crater clusters (wmpl/share/mars_crater_catalogs). See their README files.

Every step writes its log to <out>/logs/<step>.log. <out>/study_manifest.json records the inputs with their SHA-256,
the code (path and git commit), the settings, and for every step its command, code, times and exit status. The study
stops at the first step that fails. A step whose inputs come from earlier steps (visibility, dark flight, clusters)
can be run alone on the outputs of a previous study in the same <out>.

The orbit must cross the orbit of Mars (PlanetEntry raises otherwise). The fit can use any of MetSim's fragmentation
entries; the figures widen their axes where the fireball goes past the ranges set for Winchcombe
(PlanetEntry.coverLimits), and keep them otherwise.

Usage example:

    python -m wmpl.MetSim.PlanetEntryStudy golden_sim_fit.json --pickle golden_trajectory.pickle \\
        --lc golden_light_curve.csv --out studies/golden_mars \\
        --odf-python /opt/miniconda3/envs/opendf/bin/python --odf-path ../OpenDarkflight --workers 3 --nproc 3

    (--dry-run prints the commands; --steps nominal,figures runs only those steps; --ht-beg 74.9 calibrates the
    begin magnitude threshold at that observed height instead of the begin of the trajectory)

"""

from __future__ import print_function, division, absolute_import

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time


# Steps, in the order they run
STEPS = ('nominal', 'figures', 'triggers', 'monte_carlo', 'visibility', 'monte_carlo_energy', 'darkflight',
    'clusters')

# Steps that need OpenDarkflight
ODF_STEPS = ('darkflight', 'clusters')

# Outputs of earlier steps that a step needs: step -> list of paths relative to the output directory
NEEDS = {
    'visibility': ['monte_carlo/mc_climatology.npz'],
    'darkflight': ['monte_carlo/mc_climatology.npz', 'monte_carlo_energy/mc_climatology.npz'],
    'clusters': ['monte_carlo/mc_climatology.npz', 'monte_carlo_energy/mc_climatology.npz'],
    }

# Step that makes each of those outputs
MAKES = {'monte_carlo/mc_climatology.npz': 'monte_carlo', 'monte_carlo_energy/mc_climatology.npz':
    'monte_carlo_energy'}

# Season profiles (Ls in deg, file in the atmospheres directory; Ls 160.3 is the nominal profile), local-time profiles
#   at Ls 160.3, and the dust storm scenario (climatology and storm at the same season)
SEASONS = ((0.0, 'MCD6.2_0N0E_Ls0_clim_ave_solar_above_areoid.csv'),
    (90.0, 'MCD6.2_0N0E_Ls90_clim_ave_solar_above_areoid.csv'), (160.3, None),
    (180.0, 'MCD6.2_0N0E_Ls180_clim_ave_solar_above_areoid.csv'),
    (270.0, 'MCD6.2_0N0E_Ls270_clim_ave_solar_above_areoid.csv'))
LOCAL_TIMES = tuple(('{:02d}'.format(lt), 'MCD6.2_0N0E_Ls160_clim_ave_solar_LT{:02d}_above_areoid.csv'.format(lt))
    for lt in range(0, 24, 3))
DUST_STORM = ('MCD6.2_0N0E_Ls270_clim_ave_solar_above_areoid.csv',
    'MCD6.2_0N0E_Ls270_dust_storm_ave_solar_above_areoid.csv')

# Atmosphere variants of figure 10: (group, label, file in the atmospheres directory, or 'nominal'/'mcd61', the
#   offset to the areoid in m, and 'poly' for the polynomial representation)
ATM_VARIANTS = (
    ('Nominal', 'MCD 6.2, Ls 160, climatology, local time 0 h', 'nominal', 0, ''),
    ('Model version and representation', 'MCD 6.2, 6th order polynomial', 'nominal', 0, 'poly'),
    ('Model version and representation', 'MCD 6.1 (Vovk et al. 2026)', 'mcd61', -1500, ''),
    ('Model version and representation', 'MCD 6.1, 6th order polynomial', 'mcd61', -1500, 'poly'),
    ('Season (climatology, local time 0 h)', 'Ls 0', 'MCD6.2_0N0E_Ls0_clim_ave_solar_above_areoid.csv', 0, ''),
    ('Season (climatology, local time 0 h)', 'Ls 90', 'MCD6.2_0N0E_Ls90_clim_ave_solar_above_areoid.csv', 0, ''),
    ('Season (climatology, local time 0 h)', 'Ls 180', 'MCD6.2_0N0E_Ls180_clim_ave_solar_above_areoid.csv', 0, ''),
    ('Season (climatology, local time 0 h)', 'Ls 270', 'MCD6.2_0N0E_Ls270_clim_ave_solar_above_areoid.csv', 0, ''),
    ('Dust and solar activity', 'Ls 160, solar minimum', 'MCD6.2_0N0E_Ls160_clim_min_solar_above_areoid.csv', 0, ''),
    ('Dust and solar activity', 'Ls 160, solar maximum', 'MCD6.2_0N0E_Ls160_clim_max_solar_above_areoid.csv', 0, ''),
    ('Dust and solar activity', 'Ls 160, warm (dusty, solar maximum)', 'MCD6.2_0N0E_Ls160_warm_above_areoid.csv', 0,
        ''),
    ('Dust and solar activity', 'Ls 160, cold (low dust, solar minimum)', 'MCD6.2_0N0E_Ls160_cold_above_areoid.csv',
        0, ''),
    ('Dust and solar activity', 'Ls 270, dust storm', 'MCD6.2_0N0E_Ls270_dust_storm_ave_solar_above_areoid.csv', 0,
        ''),
    ('Local time (Ls 160, climatology)', '03 h', 'MCD6.2_0N0E_Ls160_clim_ave_solar_LT03_above_areoid.csv', 0, ''),
    ('Local time (Ls 160, climatology)', '15 h', 'MCD6.2_0N0E_Ls160_clim_ave_solar_LT15_above_areoid.csv', 0, ''),
    )

# Other profiles compared with the nominal one in figure 2: (label, key or file in the sites directory, offset).
#   The ground of a site in its label is above the mean surface, as the heights of the figure (the ground above the
#   areoid, -4.85 and +4.40 km, plus the offset)
COMPARE = (('MCD 6.1 at 0 N 0 E (Vovk et al. 2026)', 'mcd61', -949),
    ('MCD 6.2, low site (ground -4.30 km)', 'MCD6.2_low_0.1N_326.4E_Ls160_LT00_above_areoid.csv', 551),
    ('MCD 6.2, high site (ground +4.95 km)', 'MCD6.2_high_5.4N_238.9E_Ls160_LT00_above_areoid.csv', 551))


def shareDir():
    """ wmpl/share of this checkout. """

    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'share')


def marsInputs(share=None):
    """ Paths of the Mars inputs in wmpl/share (see the module description), checked to exist.

    Return:
        [dict] 'nominal', 'mcd61', 'atmospheres', 'sites', 'winds', 'neidhart', 'podobnaya' (directories or files).

    """

    share = share or shareDir()
    inputs = {
        'nominal': os.path.join(share, 'Mars_MCD6.2_Ls160_lat0_lon0_LT00_above_areoid.csv'),
        'mcd61': os.path.join(share, 'Mars_MCD6.1_density_Ls160_lat0_lon0_diurnal_mean.csv'),
        'atmospheres': os.path.join(share, 'mars_mcd', 'atmospheres'),
        'sites': os.path.join(share, 'mars_mcd', 'sites'),
        'winds': os.path.join(share, 'mars_mcd', 'winds'),
        'neidhart': os.path.join(share, 'mars_crater_catalogs', 'neidhart2021_crater_clusters.csv'),
        'podobnaya': os.path.join(share, 'mars_crater_catalogs', 'podobnaya2026_extended_catalog_summary.csv'),
        }

    files = [inputs['nominal'], inputs['mcd61'], inputs['neidhart'], inputs['podobnaya']]
    files += [os.path.join(inputs['atmospheres'], name) for _, name in SEASONS if name]
    files += [os.path.join(inputs['atmospheres'], name) for _, name in LOCAL_TIMES]
    files += [os.path.join(inputs['atmospheres'], name) for name in DUST_STORM]
    files += [os.path.join(inputs['atmospheres'], v[2]) for v in ATM_VARIANTS if v[2] not in ('nominal', 'mcd61')]
    files += [os.path.join(inputs['sites'], c[1]) for c in COMPARE if c[1] != 'mcd61']
    missing = [path for path in files if not os.path.isfile(path)]
    if not os.path.isdir(inputs['winds']) or not any(name.endswith('_winds_above_surface.csv')
            for name in os.listdir(inputs['winds'])):
        missing.append(os.path.join(inputs['winds'], '*_winds_above_surface.csv'))
    if missing:
        raise FileNotFoundError("Mars inputs missing: " + ', '.join(missing))

    return inputs


def parseSteps(spec):
    """ The steps of a comma-separated list ('all' for every step), in the order they run. """

    if spec in (None, '', 'all'):
        return list(STEPS)

    names = [s.strip() for s in spec.split(',') if s.strip()]
    unknown = [s for s in names if s not in STEPS]
    if unknown:
        raise ValueError("Unknown steps {:s}; the steps are: {:s}".format(', '.join(unknown), ', '.join(STEPS)))

    return [s for s in STEPS if s in names]


def _mcArgs(inputs):
    """ Atmosphere arguments of PlanetEntryMonteCarlo. """

    atm = inputs['atmospheres']
    args = []
    for ls, name in SEASONS:
        args += ['--season', '{:g}|{:s}|0'.format(ls, inputs['nominal'] if name is None
            else os.path.join(atm, name))]
    for lt, name in LOCAL_TIMES:
        args += ['--local-time', '{:s}|{:s}|0'.format(lt, os.path.join(atm, name))]
    args += ['--dust-storm', '{:s}|{:s}|0'.format(os.path.join(atm, DUST_STORM[0]), os.path.join(atm, DUST_STORM[1]))]

    return args


def stepCommands(fit, pickle, out, inputs, lc=None, n=4000, n_storm=1500, workers=3, nproc=3, odf_python=None,
    odf_path=None, python=None, ht_beg=None, min_crater=None):
    """ The command of every step (see the module description), all paths absolute.

    Arguments:
        fit: [str] MetSim fit (sim_fit JSON).
        pickle: [str] Trajectory pickle.
        out: [str] Output directory of the study.
        inputs: [dict] From marsInputs.

    Keyword arguments:
        lc: [str] Light curve CSV of the fit (optional).
        n, n_storm: [int] Runs of the climatology and dust storm Monte Carlos.
        workers, nproc: [int] Processes of the MetSim runs and of the dark flights.
        odf_python, odf_path: [str] Python of the OpenDarkflight environment and the directory of its opendf package
            (planets branch), for the dark flight and the clusters.
        python: [str] Python of the other steps (this one by default).
        ht_beg: [float] Observed begin height (km) of the begin magnitude threshold, the begin of the trajectory
            if None (PlanetEntry.setupStudy).
        min_crater: [float] Smallest crater (m) merged and counted in the clusters, all if None.

    Return:
        [dict] step -> command (list of arguments).

    """

    python = python or sys.executable
    fit, pickle, out = os.path.abspath(fit), os.path.abspath(pickle), os.path.abspath(out)
    base = [fit, '--pickle', pickle] + ([] if ht_beg is None else ['--ht-beg', repr(float(ht_beg))])
    lc_args = ['--lc', os.path.abspath(lc)] if lc else []
    figures = os.path.join(out, 'figures')

    def _module(name):
        return [python, '-m', 'wmpl.MetSim.' + name]

    compare = []
    for label, key, offset in COMPARE:
        path = inputs['mcd61'] if key == 'mcd61' else os.path.join(inputs['sites'], key)
        compare += ['--compare', '{:s}|{:s}|{:d}'.format(label, path, offset)]

    variants = []
    for group, label, key, offset, rep in ATM_VARIANTS:
        path = key if key == 'nominal' else (inputs['mcd61'] if key == 'mcd61'
            else os.path.join(inputs['atmospheres'], key))
        variants += ['--atm-variant', '|'.join([group, label, path, str(offset)] + ([rep] if rep else []))]

    mc = _mcArgs(inputs) + ['--n', str(n), '--n-storm', str(n_storm), '--workers', str(workers)]
    mc_dirs = ['--mc', 'dyn_pressure|' + os.path.join(out, 'monte_carlo'),
        '--mc', 'energy_per_mass|' + os.path.join(out, 'monte_carlo_energy')]
    odf = ['--odf-python', str(odf_python), '--odf-path', str(odf_path)]

    return {
        'nominal': _module('PlanetEntry') + base + lc_args + ['--out', out],
        'figures': _module('PlanetEntryFigures') + base + lc_args + compare + variants + ['--out', figures],
        'triggers': _module('PlanetEntryTriggers') + base + ['--out', figures],
        'monte_carlo': _module('PlanetEntryMonteCarlo') + base + mc + ['--out', os.path.join(out, 'monte_carlo'),
            '--figures', figures],
        'visibility': _module('PlanetEntryVisibility') + base + ['--mc', os.path.join(out, 'monte_carlo'),
            '--workers', str(workers), '--figures', figures],
        'monte_carlo_energy': _module('PlanetEntryMonteCarlo') + base + ['--trigger', 'energy_per_mass'] + mc
            + ['--out', os.path.join(out, 'monte_carlo_energy'), '--figures',
            os.path.join(out, 'figures_energy_trigger')],
        'darkflight': _module('PlanetEntryDarkFlight') + base + mc_dirs + odf + ['--mode', 'k_matched', '--mode',
            'physical', '--nproc', str(nproc), '--out', os.path.join(out, 'darkflight')],
        'clusters': _module('PlanetEntryClusters') + base + mc_dirs + ['--winds', inputs['winds']] + odf
            + ['--neidhart', inputs['neidhart'], '--podobnaya', inputs['podobnaya'], '--workers', str(workers),
            '--nproc', str(nproc), '--out', os.path.join(out, 'clusters')]
            + ([] if min_crater is None else ['--min-crater', repr(float(min_crater))]),
        }


def checkPlan(steps, out, odf_python=None, odf_path=None):
    """ Raise if a step cannot run: OpenDarkflight not given for the dark flight or the clusters, or outputs of an
    earlier step that is neither selected nor already in out. """

    problems = []
    if any(s in ODF_STEPS for s in steps) and not (odf_python and odf_path):
        problems.append("the steps {:s} need --odf-python and --odf-path (or ODF_PYTHON and ODF_PATH)".format(
            ', '.join(s for s in steps if s in ODF_STEPS)))

    for step in steps:
        for need in NEEDS.get(step, []):
            if (MAKES[need] not in steps) and not os.path.isfile(os.path.join(out, need)):
                problems.append("{:s} needs {:s}: run the step {:s} first".format(step, need, MAKES[need]))

    if problems:
        raise ValueError("Cannot run the study: " + '; '.join(problems))


def fileDigest(path):
    """ SHA-256 of a file. """

    sha = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            sha.update(block)

    return sha.hexdigest()


def codeVersion():
    """ Path of the wmpl package and its git commit ('+dirty' with uncommitted changes), if it is a git checkout. """

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    version = {'wmpl': os.path.join(root, 'wmpl'), 'commit': None}
    try:
        commit = subprocess.run(['git', '-C', root, 'rev-parse', 'HEAD'], capture_output=True, text=True,
            timeout=30).stdout.strip()
        dirty = subprocess.run(['git', '-C', root, 'status', '--porcelain', '--', 'wmpl'], capture_output=True,
            text=True, timeout=60).stdout.strip()
        version['commit'] = (commit + ('+dirty' if dirty else '')) if commit else None
    except (OSError, subprocess.SubprocessError):
        pass

    return version


def subprocessRunner(niceness=10):
    """ Runner of runStudy: runner(command, log_path, env) runs the command with its output in the log file, at the
    given niceness (added to that of this process), and returns its exit status. """

    def runner(command, log_path, env):
        with open(log_path, 'w') as log:
            return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                preexec_fn=(lambda: os.nice(niceness)) if (niceness and hasattr(os, 'nice')) else None).returncode

    return runner


def runStudy(fit, pickle, out, lc=None, steps=None, n=4000, n_storm=1500, workers=3, nproc=3, odf_python=None,
    odf_path=None, niceness=10, dry_run=False, runner=None, ht_beg=None, min_crater=None):
    """ Run the steps of the study (see the module description).

    Keyword arguments:
        steps: [list] Steps to run (parseSteps), all by default.
        niceness: [int] Niceness of the step processes (the machine may be shared).
        dry_run: [bool] Only print the commands.
        runner: [callable] runner(command, log_path, env) -> exit status; subprocess by default (for tests).
        ht_beg: [float] Observed begin height (km) of the begin magnitude threshold (stepCommands).
        min_crater: [float] Smallest crater (m) merged and counted in the clusters (stepCommands).

    Return:
        [dict] The manifest (also written to <out>/study_manifest.json unless dry_run).

    """

    steps = parseSteps(','.join(steps) if isinstance(steps, (list, tuple)) else steps)
    inputs = marsInputs()
    out = os.path.abspath(out)
    commands = stepCommands(fit, pickle, out, inputs, lc=lc, n=n, n_storm=n_storm, workers=workers, nproc=nproc,
        odf_python=odf_python, odf_path=odf_path, ht_beg=ht_beg, min_crater=min_crater)

    manifest = {
        'created': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'inputs': {name: {'path': os.path.abspath(path), 'sha256': fileDigest(path)}
            for name, path in (('fit', fit), ('pickle', pickle), ('light_curve', lc)) if path},
        'mars_inputs': inputs,
        'code': codeVersion(),
        'settings': {'n': n, 'n_storm': n_storm, 'workers': workers, 'nproc': nproc, 'odf_python': odf_python,
            'odf_path': odf_path, 'niceness': niceness, 'ht_beg_km': ht_beg, 'min_crater_m': min_crater},
        'steps': {},
        }

    if dry_run:
        for step in steps:
            print(' '.join("'{:s}'".format(a) if (' ' in a or '|' in a) else a for a in commands[step]))
        return manifest

    checkPlan(steps, out, odf_python=odf_python, odf_path=odf_path)
    os.makedirs(os.path.join(out, 'logs'), exist_ok=True)
    manifest_path = os.path.join(out, 'study_manifest.json')

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = dict(os.environ)
    env['PYTHONPATH'] = root + ((os.pathsep + env['PYTHONPATH']) if env.get('PYTHONPATH') else '')
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env.setdefault(var, '1')

    runner = runner or subprocessRunner(niceness)

    # Every step records the code it ran with (the steps of a study can be run at different times)
    for step in steps:
        log_path = os.path.join(out, 'logs', step + '.log')
        start = time.time()
        code = codeVersion()
        print("=== {:s} ({:s})".format(step, datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')), flush=True)
        status = runner(commands[step], log_path, env)
        manifest['steps'][step] = {'command': commands[step], 'log': log_path, 'exit_status': status,
            'code': code, 'started': datetime.datetime.fromtimestamp(start, datetime.timezone.utc).isoformat(),
            'seconds': round(time.time() - start, 1)}
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        if status != 0:
            print("Step {:s} failed (exit status {}), see {:s}".format(step, status, log_path), flush=True)
            break

    return manifest


if __name__ == "__main__":

    arg_parser = argparse.ArgumentParser(description="The whole planet-entry study of one fitted fireball.")
    arg_parser.add_argument('json_path', help="MetSim fit (sim_fit JSON).")
    arg_parser.add_argument('--pickle', required=True, help="Trajectory pickle.")
    arg_parser.add_argument('--lc', default=None, help="Light curve CSV of the fit (optional).")
    arg_parser.add_argument('--out', required=True, help="Output directory of the study.")
    arg_parser.add_argument('--steps', default='all', help="Comma-separated steps ({:s}), all by default.".format(
        ', '.join(STEPS)))
    arg_parser.add_argument('--n', type=int, default=4000, help="Runs of the climatology Monte Carlos.")
    arg_parser.add_argument('--n-storm', type=int, default=1500, help="Runs of the dust storm Monte Carlo.")
    arg_parser.add_argument('--workers', type=int, default=3, help="Processes of the MetSim runs.")
    arg_parser.add_argument('--nproc', type=int, default=3, help="Processes of the dark flights.")
    arg_parser.add_argument('--odf-python', default=os.environ.get('ODF_PYTHON'),
        help="Python of the OpenDarkflight environment (or ODF_PYTHON).")
    arg_parser.add_argument('--odf-path', default=os.environ.get('ODF_PATH'),
        help="Directory of the opendf package of the planets branch (or ODF_PATH).")
    arg_parser.add_argument('--nice', type=int, default=10, help="Niceness of the step processes.")
    arg_parser.add_argument('--dry-run', action='store_true', help="Only print the commands.")
    arg_parser.add_argument('--ht-beg', type=float, default=None, help="Observed begin height (km) on which the "
        "begin magnitude threshold is calibrated, when it is not the begin of the trajectory (e.g. the meteor entered "
        "the field of view of the camera there and a light curve starts higher). Passed to every step.")
    arg_parser.add_argument('--min-crater', type=float, default=None, help="Craters smaller than this (m) are "
        "neither merged nor counted in the clusters, for a fit with 10^5 gram grains per run. All by default.")
    args = arg_parser.parse_args()

    manifest = runStudy(args.json_path, args.pickle, args.out, lc=args.lc, steps=args.steps, n=args.n,
        n_storm=args.n_storm, workers=args.workers, nproc=args.nproc, odf_python=args.odf_python,
        odf_path=args.odf_path, niceness=args.nice, dry_run=args.dry_run, ht_beg=args.ht_beg,
        min_crater=args.min_crater)

    failed = [s for s, info in manifest['steps'].items() if info['exit_status'] != 0]
    sys.exit(1 if failed else 0)
