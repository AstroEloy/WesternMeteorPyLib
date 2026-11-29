""" Sensitivity of a PlanetEntry study to what triggers the fragmentation events. Every event of the Earth fit is
performed on the planet when a quantity of the main fragment reaches the value it had on Earth when the event
happened. The quantities (see MetSimErosion.applyFragmentationEntries):

    - dyn_pressure: the dynamic pressure rho_atm*v^2 (the nominal choice). It peaks and then falls as the body
      slows down, so events whose value is above the peak never happen;
    - energy_per_mass, energy_per_area: the aerodynamic energy received since the start, per unit mass (as in
      Vovk et al. 2026) or per unit cross-section. They only grow, so every event happens as long as the main
      fragment keeps flying, in the same order as on Earth. With the ablation of MetSim (dm/dt = -K*sigma*m^(2/3)*
      rho*v^3 at constant shape and density, so m^(1/3) falls linearly with the energy received per unit area),
      the energy received per unit mass depends only on the energy received per unit area and on the mass given
      away at the earlier events, which are the same on Earth and on the planet: the two triggers perform every
      event at the same received energy (within a time step), so they are one trigger, shown twice;

The engine can also trigger on the atmosphere density ('density'), but that is a height mapping that ignores the
speed and the state of the body, not a physical mechanism, so it is not compared here.

Figures (Earth in blue, planet in red, one line style and marker per trigger):
    17. Heights of the events on Earth and on the planet for every trigger, and the received energy per unit mass
        against height.
    18. Light curves, main-fragment mass and speed against height for every trigger (nominal speed and angle).
    19. Entry angle sweep for every trigger: events performed, surface reached still ablating, arrival speed and
        mass at the mean surface.
Table 9 (CSV): every trigger at the three encounter speeds.

Usage example:

    python -m wmpl.MetSim.PlanetEntryTriggers winchcombe/20210228_215416_sim_fit_latest.json \\
        --pickle winchcombe/20210228_215416_trajectory.pickle --out winchcombe/mars_entry/figures

"""

from __future__ import print_function, division, absolute_import

import argparse
import csv
import json
import math
import os
import warnings

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import wmpl.MetSim.MetSimErosion as MetSimErosion
from wmpl.MetSim.PlanetEntry import setupStudy, planetConstants, runSim, entrySpeed

# Triggers compared
TRIGGERS = ('dyn_pressure', 'energy_per_mass', 'energy_per_area')
from wmpl.MetSim.PlanetEntryFigures import _setStyle, _panelLabel, _save, _bottomKm, _sweepRow, \
    COLOR_EARTH, COLOR_PLANET, COLOR_OBS, COLOR_MUTED


TRIGGER_LABELS = {
    'dyn_pressure': 'Dynamic pressure',
    'energy_per_mass': 'Received energy per unit mass',
    'energy_per_area': 'Received energy per unit area',
    }

TRIGGER_STYLES = {
    'dyn_pressure': dict(linestyle='-', marker='o'),
    'energy_per_mass': dict(linestyle='--', marker='s'),
    'energy_per_area': dict(linestyle=':', marker='^'),
    }


def receivedEnergy(results):
    """ Aerodynamic energy received by the main fragment since the start, per unit area (J/m^2) and per unit mass
    (J/kg), against its height, recomputed from the run arrays (for plotting; the triggers use the values
    accumulated in the engine). """

    const = results.const
    ht = np.asarray(results.main_height_arr, dtype=np.float64)
    vel = np.asarray(results.main_vel_arr, dtype=np.float64)
    mass = np.asarray(results.main_mass_arr, dtype=np.float64)

    ok = np.isfinite(ht) & np.isfinite(vel) & np.isfinite(mass) & (mass > 0) & (vel > 0)
    ht, vel, mass = ht[ok], vel[ok], mass[ok]

    rho = np.array([MetSimErosion.atmDensity(h, const) for h in ht])
    step = 0.5*rho*vel**3*const.dt
    energy_area = np.cumsum(step)
    energy_mass = np.cumsum(step*const.shape_factor*const.rho**(-2/3.0)*mass**(-1/3.0))

    return ht, energy_area, energy_mass


def triggerRuns(study, zenith_grid):
    """ Runs of every trigger: the three encounter speeds at the observed angle, and the entry angle sweep at the
    nominal speed.

    Return:
        (runs, sweep): [dict] runs[trigger][speed key] = SimulationResults; [dict] sweep[trigger] = list of
            _sweepRow rows.

    """

    speeds = {
        'nominal': study.v_inf_nominal,
        'slowest': study.env['v_inf_min'],
        'fastest': study.env['v_inf_max'],
        }

    runs = {}
    sweep = {}
    for trigger in TRIGGERS:

        runs[trigger] = {key: runSim(planetConstants(study, v_inf=v_inf, trigger=trigger))
            for key, v_inf in speeds.items()}

        v_entry = entrySpeed(study.v_inf_nominal, study.planet['gm'], study.planet['radius'], study.h_init)
        sweep[trigger] = []
        for z in zenith_grid:
            res = runSim(planetConstants(study, zenith_angle=math.radians(z), trigger=trigger))
            row, _ = _sweepRow(study, res, math.radians(z), v_entry, trigger)
            sweep[trigger].append(row)

        print("Trigger done: " + trigger)

    return runs, sweep


def makeTriggerFigures(study, out_dir, zenith_grid=None):
    """ Figures 17-19 and table 9. """

    _setStyle()
    os.makedirs(out_dir, exist_ok=True)
    planet = study.planet['name']

    if zenith_grid is None:
        zenith_grid = np.arange(15, 72.1, 3.0)

    with np.errstate(all='ignore'):
        runs, sweep = triggerRuns(study, zenith_grid)

    res_e = study.results_earth
    entries_e = res_e.const.fragmentation_entries
    n_entries = len(entries_e)
    bottom = _bottomKm(study)


    ### 17. Event heights, and the received energy ###
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={'width_ratios': [1.15, 1]})

    ax = axes[0]
    y = np.arange(n_entries)
    ax.scatter([e.fragmentation_height/1000 if e.done else np.nan for e in entries_e], y, color=COLOR_EARTH, s=36,
        zorder=3, label='Earth')
    offsets = np.linspace(-0.27, 0.27, len(TRIGGERS))
    for k, trigger in enumerate(TRIGGERS):
        entries_p = runs[trigger]['nominal'].const.fragmentation_entries
        hts = np.array([e.fragmentation_height/1000 if e.done else np.nan for e in entries_p])
        ax.scatter(hts, y + offsets[k], color=COLOR_PLANET, marker=TRIGGER_STYLES[trigger]['marker'], s=30,
            facecolor='white' if k%2 else COLOR_PLANET, linewidth=1.2, zorder=3,
            label='{:s}: {:s}'.format(planet, TRIGGER_LABELS[trigger].lower()))
        for j in np.where(~np.isfinite(hts))[0]:
            ax.text(bottom + 1.0, y[j] + offsets[k], 'not reached', fontsize=7, va='center', color=COLOR_OBS)
    ax.axvspan(study.terrain['band_m'][0]/1000, study.terrain['band_m'][1]/1000, color=COLOR_MUTED, alpha=0.15,
        linewidth=0)
    ax.axvline(0, color=COLOR_OBS, linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(['{:d} {:s}'.format(i, e.frag_type) for i, e in enumerate(entries_e)])
    ax.invert_yaxis()
    ax.set_xlim(bottom, 70)
    ax.set_xlabel('Height of the fragmentation event (km)')
    ax.set_ylabel('Fragmentation event')
    ax.legend(loc='lower right', fontsize=7.5)
    _panelLabel(ax, 'a')

    ax = axes[1]
    ht_e, _, em_e = receivedEnergy(res_e)
    ax.plot(em_e/1e6, ht_e/1000, color=COLOR_EARTH, linewidth=1.8, label='Earth')
    done_e = [e for e in entries_e if e.done]
    ax.scatter([e.energy_per_mass/1e6 for e in done_e], [e.fragmentation_height/1000 for e in done_e],
        color=COLOR_EARTH, s=22, zorder=3)
    for trigger in ('dyn_pressure', 'energy_per_mass'):
        res = runs[trigger]['nominal']
        ht_p, _, em_p = receivedEnergy(res)
        ax.plot(em_p/1e6, ht_p/1000, color=COLOR_PLANET, linestyle=TRIGGER_STYLES[trigger]['linestyle'],
            linewidth=1.6, label='{:s}, {:s} trigger'.format(planet, TRIGGER_LABELS[trigger].lower()))
        done = [e for e in res.const.fragmentation_entries if e.done]
        ax.scatter([e.energy_per_mass/1e6 for e in done], [e.fragmentation_height/1000 for e in done],
            color=COLOR_PLANET, marker=TRIGGER_STYLES[trigger]['marker'], s=22, zorder=3,
            facecolor='white' if trigger != 'dyn_pressure' else COLOR_PLANET)
    ax.axhspan(study.terrain['band_m'][0]/1000, study.terrain['band_m'][1]/1000, color=COLOR_MUTED, alpha=0.15,
        linewidth=0)
    ax.axhline(0, color=COLOR_OBS, linewidth=1.0)
    ax.set_xscale('log')
    ax.set_xlim(0.1, None)
    ax.set_ylim(bottom, 80)
    ax.set_xlabel('Aerodynamic energy received per unit mass (MJ/kg)')
    ax.set_ylabel('Height (km)')
    ax.legend(loc='upper right', fontsize=8)
    _panelLabel(ax, 'b')

    fig.tight_layout()
    _save(fig, out_dir, 'fig17_trigger_events')


    ### 18. Nominal runs for every trigger ###
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))

    def _track(res, attr):
        ht = np.asarray(res.leading_frag_height_arr if attr != 'main_mass_arr' else res.main_height_arr,
            dtype=np.float64)
        val = np.asarray(getattr(res, attr), dtype=np.float64)
        ok = np.isfinite(ht) & np.isfinite(val)
        return ht[ok]/1000, val[ok]

    panels = [
        ('abs_magnitude', 'Absolute magnitude', lambda v: v),
        ('main_mass_arr', 'Main fragment mass (kg)', lambda v: v),
        ('leading_frag_vel_arr', 'Leading fragment speed (km/s)', lambda v: v/1000),
        ]
    for k, (attr, xlabel, conv) in enumerate(panels):
        ax = axes[k]
        ht, val = _track(res_e, attr)
        ax.plot(conv(val), ht, color=COLOR_EARTH, linewidth=1.6, label='Earth')
        for trigger in TRIGGERS:
            ht, val = _track(runs[trigger]['nominal'], attr)
            ax.plot(conv(val), ht, color=COLOR_PLANET, linestyle=TRIGGER_STYLES[trigger]['linestyle'],
                linewidth=1.5, label='{:s}: {:s}'.format(planet, TRIGGER_LABELS[trigger].lower()))
        ax.axhspan(study.terrain['band_m'][0]/1000, study.terrain['band_m'][1]/1000, color=COLOR_MUTED,
            alpha=0.15, linewidth=0)
        ax.axhline(0, color=COLOR_OBS, linewidth=1.0)
        ax.set_ylim(bottom, 100)
        ax.set_xlabel(xlabel)
        if attr == 'abs_magnitude':
            ax.set_xlim(2, -13)
            ax.set_ylabel('Height (km)')
            ax.legend(loc='upper left', fontsize=7.5)
        if attr == 'main_mass_arr':
            ax.set_xscale('log')
        _panelLabel(ax, 'abc'[k])

    fig.tight_layout()
    _save(fig, out_dir, 'fig18_trigger_runs')


    ### 19. Entry angle sweep for every trigger ###
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
    z_nom = math.degrees(study.zenith_angle)

    def _series(trigger, key):
        out = []
        for row in sweep[trigger]:
            if key == 'surface':
                out.append(100*row['surface_fraction_arrives_ablating'])
            elif key in ('velocity_kms', 'mass_kg'):
                out.append(np.nan if row['arrival_mean'] is None else row['arrival_mean'][key])
            else:
                out.append(row[key])
        return np.array(out, dtype=np.float64)

    specs = [
        ('n_fragmentations', 'Fragmentation events performed'),
        ('surface', 'Surface reached still ablating (%)'),
        ('velocity_kms', 'Arrival speed at the mean surface (km/s)'),
        ('mass_kg', 'Arrival mass at the mean surface (kg)'),
        ]
    for k, (key, ylabel) in enumerate(specs):
        ax = axes[k]
        for trigger in TRIGGERS:
            ax.plot(zenith_grid, _series(trigger, key), color=COLOR_PLANET,
                linestyle=TRIGGER_STYLES[trigger]['linestyle'], marker=TRIGGER_STYLES[trigger]['marker'],
                markersize=4, markerfacecolor='white', linewidth=1.4, label=TRIGGER_LABELS[trigger])
        ax.axvline(z_nom, color=COLOR_OBS, linestyle=':', linewidth=1.0)
        ax.set_xlabel('Zenith angle at {:.0f} km (deg)'.format(study.h_init/1000))
        ax.set_ylabel(ylabel)
        if key == 'n_fragmentations':
            ax.set_ylim(-0.5, n_entries + 0.5)
            ax.legend(loc='lower left', fontsize=7.5)
        if key == 'surface':
            ax.set_ylim(0, 100)
        _panelLabel(ax, 'abcd'[k])

    fig.tight_layout()
    _save(fig, out_dir, 'fig19_trigger_zenith_sweep')


    ### Table 9 ###
    from wmpl.MetSim.PlanetEntry import runSummary, arrivalStates, areaFractionAbove
    from wmpl.MetSim.PlanetEntryFigures import mainEnd

    rows = []
    for trigger in TRIGGERS:
        for key in ('nominal', 'slowest', 'fastest'):
            res = runs[trigger][key]
            summ = runSummary(res, study.mag_beg, study.mag_end)
            end = mainEnd(res)
            at_mean = next(a for a in arrivalStates(res) if a['ground_m'] == 0.0)['main']
            arrives = at_mean['fate'] == 'arrives ablating'
            ht_end = study.terrain['band_m'][0] if end['ablation_end_km'] is None else end['ablation_end_km']*1000
            entries = res.const.fragmentation_entries
            rows.append({
                'trigger': trigger,
                'speed': key,
                'v_entry_kms': round(res.const.v_init/1000, 2),
                'n_fragmentations': int(sum(e.done for e in entries)),
                'event_heights_km': ' '.join('{:.1f}'.format(e.fragmentation_height/1000) if e.done else '-'
                    for e in entries),
                'begin_ht_km': round(summ['begin_ht_km'], 2),
                'peak_abs_mag': round(summ['peak_abs_mag'], 2),
                'peak_ht_km': round(summ['peak_ht_km'], 2),
                'main_mass_mean_surface_kg': round(at_mean['mass_kg'], 3) if arrives else None,
                'main_velocity_mean_surface_kms': round(at_mean['velocity_kms'], 2) if arrives else None,
                'main_ablation_end_km': None if end['ablation_end_km'] is None else round(end['ablation_end_km'], 2),
                'main_final_mass_kg': round(at_mean['mass_kg'] if arrives else end['mass_kg'], 3),
                'surface_fraction_arrives_ablating': round(areaFractionAbove(study.terrain['hypsometry'], ht_end), 3),
                })

    with open(os.path.join(out_dir, 'table9_trigger_comparison.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    sweep_out = {trigger: [{k: v for k, v in row.items() if not isinstance(v, dict)} for row in sweep[trigger]]
        for trigger in TRIGGERS}
    with open(os.path.join(out_dir, 'trigger_comparison.json'), 'w') as f:
        json.dump({'table9': rows, 'zenith_sweep': sweep_out}, f, indent=2, default=float)

    return rows


if __name__ == "__main__":

    arg_parser = argparse.ArgumentParser(description="Sensitivity of a planet entry to the fragmentation trigger.")
    arg_parser.add_argument('json_path', help="MetSim fit (sim_fit JSON).")
    arg_parser.add_argument('--pickle', required=True, help="Trajectory pickle.")
    arg_parser.add_argument('--out', required=True, help="Directory of the figures and tables.")
    args = arg_parser.parse_args()

    warnings.filterwarnings('ignore')

    study = setupStudy(args.json_path, args.pickle)
    for row in makeTriggerFigures(study, args.out):
        print(row)
