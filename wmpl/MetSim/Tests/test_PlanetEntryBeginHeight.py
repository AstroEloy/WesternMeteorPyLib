""" Tests of the observed begin height of the planet-entry study (--ht-beg): when the trajectory begins where the
meteor entered the field of view of a camera, the begin magnitude threshold is calibrated at another observed
height, in the study, in the processes of the Monte Carlo, the clusters and the visibility, and in every step of the
driver.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_PlanetEntryBeginHeight.py -v
"""

from __future__ import print_function, division, absolute_import

import ast
import inspect
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

import wmpl.MetSim.MetSimErosion as MetSimErosion
from wmpl.MetSim.GUI import FragmentationEntry, saveConstants
from wmpl.MetSim.PlanetEntry import setupStudy, magnitudeAtHeight
import wmpl.MetSim.PlanetEntryMonteCarlo as PlanetEntryMonteCarlo
import wmpl.MetSim.PlanetEntryClusters as PlanetEntryClusters
import wmpl.MetSim.PlanetEntryVisibility as PlanetEntryVisibility
from wmpl.MetSim.PlanetEntryStudy import marsInputs, stepCommands
from wmpl.Trajectory.Orbit import Orbit
from wmpl.Trajectory.Trajectory import Trajectory
from wmpl.Utils.AtmosphereDensity import getAtmDensityTable
from wmpl.Utils.Pickling import savePickle
from wmpl.Utils.TrajConversions import date2JD

# Root of the checkout (the directory that holds the wmpl package)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Begin and end of the trajectory, and the begin height given apart (m)
HT_TRAJ_BEG, HT_TRAJ_END, HT_BEG = 70000.0, 40000.0, 78000.0


def _event():
    """ A 100 kg fireball at 15 km/s on an orbit that crosses the orbit of Mars: its fit and its trajectory. """

    tmp = tempfile.mkdtemp()

    const = MetSimErosion.Constants()
    const.erosion_on = False
    const.disruption_on = False
    const.fragmentation_on = True
    const.m_init = 100.0
    const.v_init = 15000.0
    const.rho = 3400.0
    const.sigma = 0.005e-6
    const.h_init = 100000.0
    const.zenith_angle = np.radians(30.0)
    const.atm_density_model = 'table'
    const.atm_table_ht, const.atm_table_log10_rho = getAtmDensityTable(np.radians(45.0), np.radians(0.0), 0.0,
        180e3, date2JD(2020, 1, 1, 0, 0, 0))
    const.fragmentation_entries = [FragmentationEntry("F", 50000.0, 2, 20.0, None, None, None, None, None, None)]
    MetSimErosion.runSimulation(const)
    saveConstants(const, tmp, 'event_sim_fit.json')

    orbit = Orbit()
    orbit.a, orbit.e, orbit.i, orbit.peri, orbit.node = 2.7, 0.65, np.radians(2.0), np.radians(204.0), \
        np.radians(340.0)
    orbit.v_g, orbit.v_init, orbit.zc = 10300.0, 15000.0, np.radians(30.0)
    obs = SimpleNamespace(station_id='A', ignore_station=False, ignore_list=np.zeros(5, dtype=int),
        model_ht=np.linspace(HT_TRAJ_BEG, 50000.0, 5), time_data=np.linspace(0.0, 1.6, 5), lag=np.zeros(5))
    traj = Trajectory(date2JD(2020, 1, 1, 0, 0, 0), output_dir=tmp, verbose=False, show_plots=False,
        save_results=False)
    traj.orbit, traj.rbeg_ele, traj.rend_ele, traj.observations = orbit, HT_TRAJ_BEG, HT_TRAJ_END, [obs]
    savePickle(traj, tmp, 'event_trajectory.pickle')

    return os.path.join(tmp, 'event_sim_fit.json'), os.path.join(tmp, 'event_trajectory.pickle')


JSON_PATH, PICKLE_PATH = _event()


def testBeginThresholdAtTheGivenHeight():
    """ By default the begin threshold is the magnitude of the Earth run at the begin of the trajectory; with a
    begin height given, it is the magnitude at that height, and the end threshold does not change. """

    study = setupStudy(JSON_PATH, PICKLE_PATH)
    assert study.ht_beg == HT_TRAJ_BEG and study.ht_end == HT_TRAJ_END
    assert study.mag_beg == magnitudeAtHeight(study.results_earth, HT_TRAJ_BEG)

    study_beg = setupStudy(JSON_PATH, PICKLE_PATH, ht_beg=HT_BEG)
    assert study_beg.ht_beg == HT_BEG
    assert study_beg.mag_beg == magnitudeAtHeight(study_beg.results_earth, HT_BEG)
    assert study_beg.mag_end == study.mag_end

    # Higher up the fireball is fainter
    assert study_beg.mag_beg > study.mag_beg + 0.1


def testWorkersUseTheGivenHeight():
    """ The processes of the Monte Carlo, the clusters and the visibility set up the study with the begin height of
    the main process, which their pools pass them. """

    mag_beg = setupStudy(JSON_PATH, PICKLE_PATH, ht_beg=HT_BEG).mag_beg

    for module, args in ((PlanetEntryMonteCarlo, (None, None, None, None, 'dyn_pressure')),
            (PlanetEntryClusters, (None, None, 'dyn_pressure')), (PlanetEntryVisibility, (None, None))):
        module._WORKER.clear()
        module._initWorker(JSON_PATH, PICKLE_PATH, *args, ht_beg=HT_BEG)
        assert module._WORKER['study'].mag_beg == mag_beg

        # Every pool of the module that sets up the study in its processes passes them the begin height of the
        #   study (the last argument of _initWorker)
        pools = [node for node in ast.walk(ast.parse(inspect.getsource(module))) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute) and (node.func.attr == 'Pool')
            and any((kw.arg == 'initializer') and (ast.dump(kw.value) == ast.dump(ast.Name(id='_initWorker',
                ctx=ast.Load()))) for kw in node.keywords)]
        assert len(pools) >= 1, module
        for node in pools:
            initargs = [kw.value for kw in node.keywords if kw.arg == 'initargs'][0]
            assert ast.dump(initargs.elts[-1]) == ast.dump(ast.parse('study.ht_beg', mode='eval').body), module


def testEveryStepTakesTheGivenHeight():
    """ The driver passes the begin height (km) to every step, whose command line takes it; without it, no step
    gets it. """

    out = tempfile.mkdtemp()
    inputs = marsInputs()
    commands = stepCommands(JSON_PATH, PICKLE_PATH, out, inputs, ht_beg=HT_BEG/1000, odf_python='python',
        odf_path=out)
    for step, cmd in commands.items():
        assert cmd[cmd.index('--ht-beg') + 1] == repr(HT_BEG/1000), step

    commands_default = stepCommands(JSON_PATH, PICKLE_PATH, out, inputs, odf_python='python', odf_path=out)
    assert not any('--ht-beg' in cmd for cmd in commands_default.values())

    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get('PYTHONPATH', ''), MPLBACKEND='Agg')
    for module in sorted(set(cmd[2] for cmd in commands.values())):
        out_help = subprocess.run([sys.executable, '-m', module, '--help'], cwd=out, env=env, capture_output=True,
            text=True)
        assert out_help.returncode == 0, module
        assert '--ht-beg' in out_help.stdout, module


if __name__ == "__main__":

    testBeginThresholdAtTheGivenHeight()
    testWorkersUseTheGivenHeight()
    testEveryStepTakesTheGivenHeight()

    print("All tests passed")
