""" Tests of PlanetEntryStudy (the whole study of one fireball) and of the axis limits of the planet-entry figures
(PlanetEntry.coverLimits). """

from __future__ import print_function, division, absolute_import

import hashlib
import json
import os
import sys
import tempfile

import numpy as np

from wmpl.MetSim.PlanetEntry import coverLimits
from wmpl.MetSim.PlanetEntryStudy import marsInputs, stepCommands, parseSteps, checkPlan, runStudy, \
    subprocessRunner, STEPS

# Root of the checkout (the directory that holds the wmpl package)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _fakeEvent():
    tmp = tempfile.mkdtemp()
    paths = {}
    for name in ('fit.json', 'traj.pickle', 'lc.csv'):
        paths[name] = os.path.join(tmp, name)
        with open(paths[name], 'w') as f:
            f.write(name)
    return tmp, paths


def test_mars_inputs_are_in_share():
    """ Every Mars input of the study is in wmpl/share. """

    inputs = marsInputs()
    for key in ('nominal', 'mcd61', 'neidhart', 'podobnaya'):
        assert os.path.isfile(inputs[key])
    for key in ('atmospheres', 'sites', 'winds'):
        assert os.path.isdir(inputs[key])


def test_step_commands():
    """ Each step calls its module with the fireball's files (absolute), the Mars inputs that exist, and the outputs
    of the earlier steps; the two Monte Carlos differ only in the trigger and their directories. """

    tmp, p = _fakeEvent()
    inputs = marsInputs()
    out = os.path.join(tmp, 'study')
    cmds = stepCommands(p['fit.json'], p['traj.pickle'], out, inputs, lc=p['lc.csv'], n=50, n_storm=10, workers=2,
        nproc=2, odf_python='/odf/python', odf_path='/odf/path')

    assert list(cmds) == list(STEPS)
    modules = {step: cmd[cmd.index('-m') + 1] for step, cmd in cmds.items()}
    assert modules == {'nominal': 'wmpl.MetSim.PlanetEntry', 'figures': 'wmpl.MetSim.PlanetEntryFigures',
        'triggers': 'wmpl.MetSim.PlanetEntryTriggers', 'monte_carlo': 'wmpl.MetSim.PlanetEntryMonteCarlo',
        'visibility': 'wmpl.MetSim.PlanetEntryVisibility', 'monte_carlo_energy': 'wmpl.MetSim.PlanetEntryMonteCarlo',
        'darkflight': 'wmpl.MetSim.PlanetEntryDarkFlight', 'clusters': 'wmpl.MetSim.PlanetEntryClusters'}

    for step, cmd in cmds.items():
        assert cmd[cmd.index('-m') + 2] == p['fit.json']
        assert cmd[cmd.index('--pickle') + 1] == p['traj.pickle']
        assert ('--lc' in cmd) == (step in ('nominal', 'figures'))

    # The two Monte Carlos
    mc, mce = cmds['monte_carlo'], cmds['monte_carlo_energy']
    assert mce[mce.index('--trigger') + 1] == 'energy_per_mass' and '--trigger' not in mc
    strip = lambda c: [a for a in c if a not in ('--trigger', 'energy_per_mass')][:-4]
    assert strip(mc) == strip(mce)
    assert mc[mc.index('--n') + 1] == '50' and mc[mc.index('--n-storm') + 1] == '10'
    assert mc[-3] == os.path.join(out, 'monte_carlo') and mce[-3] == os.path.join(out, 'monte_carlo_energy')

    # Every file given to the Monte Carlo exists
    for flag in ('--season', '--local-time', '--dust-storm'):
        for k, arg in enumerate(mc):
            if arg == flag:
                for part in mc[k + 1].split('|')[1:-1]:
                    assert os.path.isfile(part), part

    # Figure 2 compares the nominal profile with these three, figure 10 and table 5 run 15 variants of the atmosphere
    #   (as the Winchcombe study)
    fig = cmds['figures']
    compare = [fig[k + 1].split('|') for k, arg in enumerate(fig) if arg == '--compare']
    assert [(c[0], c[2]) for c in compare] == [('MCD 6.1 at 0 N 0 E (Vovk et al. 2026)', '-949'),
        ('MCD 6.2, low site (ground -4.30 km)', '551'), ('MCD 6.2, high site (ground +4.95 km)', '551')]
    variants = [fig[k + 1].split('|') for k, arg in enumerate(fig) if arg == '--atm-variant']
    assert len(variants) == 15 and variants[0][2] == 'nominal'
    assert [v[1] for v in variants if v[-1] == 'poly'] == ['MCD 6.2, 6th order polynomial',
        'MCD 6.1, 6th order polynomial']
    for path in [c[1] for c in compare] + [v[2] for v in variants if v[2] != 'nominal']:
        assert os.path.isfile(path), path

    # Dark flight and clusters: both Monte Carlos and OpenDarkflight
    for step in ('darkflight', 'clusters'):
        cmd = cmds[step]
        assert cmd.count('--mc') == 2 and '/odf/python' in cmd and '/odf/path' in cmd
    assert cmds['clusters'][cmds['clusters'].index('--winds') + 1] == inputs['winds']


def test_parse_steps_and_plan():
    """ Steps run in their order; unknown steps, a missing OpenDarkflight or missing Monte Carlo runs stop the
    study before it starts. """

    assert parseSteps('all') == list(STEPS)
    assert parseSteps('clusters, nominal') == ['nominal', 'clusters']
    try:
        parseSteps('nominal,craters')
        assert False
    except ValueError as e:
        assert 'craters' in str(e)

    tmp = tempfile.mkdtemp()
    for steps in (['darkflight'], ['monte_carlo', 'monte_carlo_energy', 'clusters']):
        try:
            checkPlan(steps, tmp)
            assert False
        except ValueError as e:
            assert 'odf' in str(e)

    try:
        checkPlan(['clusters'], tmp, odf_python='x', odf_path='y')
        assert False
    except ValueError as e:
        assert 'monte_carlo' in str(e)

    # With the Monte Carlo runs of an earlier study in the directory, the clusters can run alone
    for sub in ('monte_carlo', 'monte_carlo_energy'):
        os.makedirs(os.path.join(tmp, sub))
        open(os.path.join(tmp, sub, 'mc_climatology.npz'), 'w').close()
    checkPlan(['clusters'], tmp, odf_python='x', odf_path='y')


def test_run_study_records_and_stops():
    """ The study runs the selected steps in order with the runner, with this checkout first in PYTHONPATH, records
    each one in the manifest with the inputs and their SHA-256, and stops at the first failure. """

    tmp, p = _fakeEvent()
    out = os.path.join(tmp, 'study')
    called = []

    def _runner(cmd, log_path, env):
        step = os.path.basename(log_path)[:-4]
        called.append(step)
        assert env['PYTHONPATH'].split(os.pathsep) == [ROOT, '/somewhere/else']
        assert env['OMP_NUM_THREADS'] == '1'
        return 3 if step == 'triggers' else 0

    saved_env = {var: os.environ.get(var) for var in ('PYTHONPATH', 'OMP_NUM_THREADS')}
    os.environ['PYTHONPATH'] = '/somewhere/else'
    os.environ.pop('OMP_NUM_THREADS', None)
    try:
        manifest = runStudy(p['fit.json'], p['traj.pickle'], out, lc=p['lc.csv'], steps='nominal,figures,'
            'triggers,monte_carlo', runner=_runner)
        assert called == ['nominal', 'figures', 'triggers']
        assert [manifest['steps'][s]['exit_status'] for s in called] == [0, 0, 3]
        saved = json.load(open(os.path.join(out, 'study_manifest.json')))
        assert saved['steps']['triggers']['exit_status'] == 3 and 'monte_carlo' not in saved['steps']
        assert all(saved['steps'][s]['code'] == saved['code'] for s in called)
        assert saved['inputs']['fit']['sha256'] == _sha('fit.json')
        assert saved['inputs']['light_curve']['sha256'] == _sha('lc.csv')

        # Only the selected steps run
        del called[:]
        manifest = runStudy(p['fit.json'], p['traj.pickle'], out, steps='monte_carlo,figures', runner=_runner)
        assert called == ['figures', 'monte_carlo'] and list(manifest['steps']) == called
        assert 'light_curve' not in manifest['inputs']
    finally:
        for var, value in saved_env.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value


def test_dry_run_runs_nothing():
    """ A dry run prints the commands and neither runs a step nor writes anything. """

    tmp, p = _fakeEvent()
    out = os.path.join(tmp, 'study')

    def _runner(cmd, log_path, env):
        raise AssertionError("a dry run ran a step")

    manifest = runStudy(p['fit.json'], p['traj.pickle'], out, dry_run=True, runner=_runner)
    assert manifest['steps'] == {} and not os.path.exists(out)


def test_subprocess_runner_niceness():
    """ The default runner writes the output of the step to its log, returns its exit status and runs it at the
    given niceness. """

    tmp = tempfile.mkdtemp()
    log = os.path.join(tmp, 'step.log')
    code = "import os, sys; print(os.nice(0)); sys.exit(4)"
    status = subprocessRunner(5)([sys.executable, '-c', code], log, dict(os.environ))
    assert status == 4
    assert int(open(log).read()) == min(os.nice(0) + 5, 19)


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def test_cover_limits():
    """ The default range is kept while the values are inside it; a side is widened only past it, then with the
    margin; inverted and log axes. """

    assert coverLimits((0, 100), [5, 99.5], margin=3) == (0, 100)
    assert coverLimits((0, 100), [5, 120], margin=3) == (0, 123)
    assert coverLimits((0, 100), [-10, 50], margin=3) == (-13, 100)
    assert coverLimits((4, -13), [-11.5], margin=0.5) == (4, -13)
    assert coverLimits((4, -13), [-16], margin=0.5) == (4, -16.5)
    assert coverLimits((4, -13), [6], margin=0.5) == (6.5, -13)
    lo, hi = coverLimits((1, 2e3), [3300.0], margin=0.2, scale='log')
    assert lo == 1 and abs(hi/(3300*10**0.2) - 1) < 1e-12
    assert coverLimits((1, 2e3), [-5, 0, np.nan], scale='log') == (1, 2e3)
    assert coverLimits((0, 1), []) == (0, 1)


if __name__ == "__main__":

    test_mars_inputs_are_in_share()
    test_step_commands()
    test_parse_steps_and_plan()
    test_run_study_records_and_stops()
    test_dry_run_runs_nothing()
    test_subprocess_runner_niceness()
    test_cover_limits()
