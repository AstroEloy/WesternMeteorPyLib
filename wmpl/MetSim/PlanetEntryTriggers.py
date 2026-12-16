""" Sensitivity of a PlanetEntry study to what triggers the fragmentation events. Every event of the Earth fit is
performed on the planet when a quantity of the fragment it applies to (the main fragment, or for an event with a
parent the fragments made by the parent event) reaches the value it had on Earth when the event happened. The
quantities (see MetSimErosion.applyFragmentationEntries):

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

Figures (Earth in blue, planet in red, one line style and marker per trigger; the dynamic pressure and the
received energy per unit mass, the energy per unit area giving the same events):
    17. Heights of the events on Earth and on the planet for every trigger, and the received energy per unit mass
        against height.
    18. Light curves, main-fragment mass and speed against height for every trigger (nominal speed and angle).
    19. Entry angle sweep for every trigger: entries performed above the mean surface, surface reached still
        ablating, arrival speed and mass at the mean surface.
Table 9 (CSV): the triggers of the figures at the three encounter speeds (all the triggers in its JSON).
Table 10 (CSV, JSON): the nominal run for each trigger against the Earth reference, with the change relative to
the Earth (percent; magnitudes and event counts as differences); --table10-only makes only this table.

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
from wmpl.MetSim.PlanetEntry import setupStudy, planetConstants, runSim, entrySpeed, coverLimits, visibleHeights, \
    movableText, areaFractionAbove
from wmpl.MetSim.PlanetEntry import HT_BEG_HELP, htBeg

# Triggers compared, and those of the figures and tables (the energy per unit area performs every event where the
#   energy per unit mass does, see the module description)
TRIGGERS = ('dyn_pressure', 'energy_per_mass', 'energy_per_area')
TRIGGERS_SHOWN = ('dyn_pressure', 'energy_per_mass')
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
    top_event = max([e.fragmentation_height/1000 for e in entries_e if e.done], default=0.0)
    nominal_runs = [res_e] + [runs[trigger]['nominal'] for trigger in TRIGGERS_SHOWN]
    top_visible = max(np.max(visibleHeights(res, faint=study.mag_beg), initial=0) for res in nominal_runs)


    ### 17. Event heights, and the received energy ###
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={'width_ratios': [1.15, 1]})

    ax = axes[0]
    y = np.arange(n_entries)
    ax.scatter([e.fragmentation_height/1000 if e.done else np.nan for e in entries_e], y, color=COLOR_EARTH, s=36,
        zorder=3, label='Earth')
    offsets = np.linspace(-0.2, 0.2, len(TRIGGERS_SHOWN))
    hts = np.zeros((len(TRIGGERS_SHOWN), n_entries))
    for k, trigger in enumerate(TRIGGERS_SHOWN):
        entries_p = runs[trigger]['nominal'].const.fragmentation_entries
        hts[k] = [e.fragmentation_height/1000 if e.done else np.nan for e in entries_p]
        ax.scatter(hts[k], y + offsets[k], color=COLOR_PLANET, marker=TRIGGER_STYLES[trigger]['marker'], s=30,
            facecolor='white' if k%2 else COLOR_PLANET, linewidth=1.2, zorder=3,
            label='{:s}: {:s}'.format(planet, TRIGGER_LABELS[trigger].lower()))
    not_reached = ~np.isfinite(hts)
    ax.axvspan(study.terrain['band_m'][0]/1000, study.terrain['band_m'][1]/1000, color=COLOR_MUTED, alpha=0.15,
        linewidth=0)
    ax.axvline(0, color=COLOR_OBS, linewidth=1.0)

    # The events not reached, labelled right of the markers of the triggers which reach them
    for j in range(n_entries):
        rows = [0.0] if np.all(not_reached[:, j]) else offsets[not_reached[:, j]]
        right = np.nanmax(np.r_[hts[:, j], bottom])
        for dy in rows:
            movableText(ax, [(max(0.6, right + 1.2), y[j] + dy, 'left', 'center'), (0.6, y[j] + dy, 'left',
                'center'), (bottom + 1.0, y[j] + dy, 'left', 'center')], 'not reached', fontsize=7, color=COLOR_OBS)
    ax.set_yticks(y)
    ax.set_yticklabels(['{:d} {:s}'.format(i, e.frag_type) for i, e in enumerate(entries_e)])
    ax.set_ylim(*coverLimits(ax.get_ylim(), [-0.5, n_entries - 0.5]))
    ax.invert_yaxis()
    ax.set_xlim(*coverLimits((bottom, 70), [top_event], margin=3))
    ax.set_xlabel('Height of the fragmentation event (km)')
    ax.set_ylabel('Fragmentation event')
    ax.legend(loc='lower right', fontsize=7.5)
    _panelLabel(ax, 'a')

    # The events at the received energy of their own fragment: an event with a parent (a diamond) is off the
    #   curve of the main fragment
    def _events(entries, color, marker, filled):
        done = [e for e in entries if e.done]
        child = np.array([getattr(e, 'parent', None) is not None for e in done], dtype=bool)
        energy = np.array([e.energy_per_mass/1e6 for e in done])
        ht = np.array([e.fragmentation_height/1000 for e in done])
        for sel, mark in ((~child, marker), (child, 'D')):
            ax.scatter(energy[sel], ht[sel], color=color, marker=mark, s=22 if mark != 'D' else 18, zorder=3,
                facecolor=color if filled else 'white', linewidth=1.0)
        return list(energy)

    ax = axes[1]
    ht_e, _, em_e = receivedEnergy(res_e)
    ax.plot(em_e/1e6, ht_e/1000, color=COLOR_EARTH, linewidth=1.8, label='Earth')
    energies = _events(entries_e, COLOR_EARTH, 'o', True)
    for trigger in TRIGGERS_SHOWN:
        res = runs[trigger]['nominal']
        ht_p, _, em_p = receivedEnergy(res)
        ax.plot(em_p/1e6, ht_p/1000, color=COLOR_PLANET, linestyle=TRIGGER_STYLES[trigger]['linestyle'],
            linewidth=1.6, label='{:s}, {:s} trigger'.format(planet, TRIGGER_LABELS[trigger].lower()))
        energies += _events(res.const.fragmentation_entries, COLOR_PLANET, TRIGGER_STYLES[trigger]['marker'],
            trigger == 'dyn_pressure')
    if any(getattr(e, 'parent', None) is not None for e in entries_e if e.done):
        ax.scatter([], [], marker='D', s=18, color=COLOR_OBS, facecolor='white', linewidth=1.0,
            label='Fragmentation of a fragment (its own energy)')
    ax.axhspan(study.terrain['band_m'][0]/1000, study.terrain['band_m'][1]/1000, color=COLOR_MUTED, alpha=0.15,
        linewidth=0)
    ax.axhline(0, color=COLOR_OBS, linewidth=1.0)
    ax.set_xscale('log')
    # From 0.1 MJ/kg, or lower so that no event sits on the axis
    positive = [energy for energy in energies if energy > 0] or [0.1]
    ax.set_xlim(min(0.1, min(positive)/3), None)
    ax.set_ylim(*coverLimits((bottom, 80), [top_event], margin=5))
    ax.set_xlabel('Aerodynamic energy received per unit mass (MJ/kg), lines: main fragment')
    ax.set_ylabel('Height (km)')
    ax.legend(loc='upper right', fontsize=8)
    _panelLabel(ax, 'b')

    fig.tight_layout()
    _save(fig, out_dir, 'fig17_trigger_events')


    ### 18. Nominal runs for every trigger ###
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))

    # The leading fragment down to its first contact with the bottom, as in PlanetEntry.trackToLowest (the next
    #   leading fragment is higher up, which would draw the track backwards)
    def _track(res, attr):
        ht = np.asarray(res.leading_frag_height_arr if attr != 'main_mass_arr' else res.main_height_arr,
            dtype=np.float64)
        val = np.asarray(getattr(res, attr), dtype=np.float64)
        ok = np.isfinite(ht) & np.isfinite(val)
        ht, val = ht[ok], val[ok]
        if attr != 'main_mass_arr':
            bottom = np.flatnonzero(ht <= res.const.h_kill)
            k = (int(bottom[0]) if len(bottom) else int(np.argmin(ht))) + 1
            ht, val = ht[:k], val[:k]
        return ht/1000, val

    panels = [
        ('abs_magnitude', 'Absolute magnitude', lambda v: v),
        ('main_mass_arr', 'Main fragment mass (kg)', lambda v: v),
        ('leading_frag_vel_arr', 'Leading fragment speed (km/s)', lambda v: v/1000),
        ]
    for k, (attr, xlabel, conv) in enumerate(panels):
        ax = axes[k]
        ht, val = _track(res_e, attr)
        ax.plot(conv(val), ht, color=COLOR_EARTH, linewidth=1.6, label='Earth')
        for trigger in TRIGGERS_SHOWN:
            ht, val = _track(runs[trigger]['nominal'], attr)
            ax.plot(conv(val), ht, color=COLOR_PLANET, linestyle=TRIGGER_STYLES[trigger]['linestyle'],
                linewidth=1.5, label='{:s}: {:s}'.format(planet, TRIGGER_LABELS[trigger].lower()))
        ax.axhspan(study.terrain['band_m'][0]/1000, study.terrain['band_m'][1]/1000, color=COLOR_MUTED,
            alpha=0.15, linewidth=0)
        ax.axhline(0, color=COLOR_OBS, linewidth=1.0)
        ax.set_ylim(*coverLimits((bottom, 100), [top_visible], margin=3))
        ax.set_xlabel(xlabel)
        if attr == 'abs_magnitude':
            ax.set_xlim(*coverLimits((2, -13), [min(np.nanmin(res.abs_magnitude) for res in nominal_runs)],
                margin=0.5))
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
            elif key == 'bound':
                out.append(row['surface_fraction_is_lower_bound'])
            elif key in ('velocity_kms', 'mass_kg'):
                out.append(np.nan if row['arrival_mean'] is None else row['arrival_mean'][key])
            else:
                out.append(row[key])
        return np.array(out, dtype=np.float64)

    specs = [
        ('n_entries_performed_above_mean_surface', 'Entries performed above the mean surface'),
        ('surface', 'Surface reached still ablating (%)'),
        ('velocity_kms', 'Arrival speed at the mean surface (km/s)'),
        ('mass_kg', 'Arrival mass at the mean surface (kg)'),
        ]
    for k, (key, ylabel) in enumerate(specs):
        ax = axes[k]
        for trigger in TRIGGERS_SHOWN:
            ax.plot(zenith_grid, _series(trigger, key), color=COLOR_PLANET,
                linestyle=TRIGGER_STYLES[trigger]['linestyle'], marker=TRIGGER_STYLES[trigger]['marker'],
                markersize=4, markerfacecolor='white', linewidth=1.4, label=TRIGGER_LABELS[trigger])
        ax.axvline(z_nom, color=COLOR_OBS, linestyle=':', linewidth=1.0)
        ax.set_xlabel('Zenith angle at {:.0f} km (deg)'.format(study.h_init/1000))
        ax.set_ylabel(ylabel)
        if key == 'n_entries_performed_above_mean_surface':
            ax.set_ylim(-0.5, n_entries + 0.5)
            ax.legend(loc='lower left', fontsize=7.5)

        # The surface fraction is a lower bound (an arrow up) where the main fragment is still ablating at the
        #   lowest ground: at most the surface above it
        if key == 'surface':
            for trigger in TRIGGERS_SHOWN:
                bound = _series(trigger, 'bound').astype(bool)
                ax.scatter(zenith_grid[bound], _series(trigger, key)[bound], marker='^', s=26, color=COLOR_PLANET,
                    zorder=4)
            cap = 100*areaFractionAbove(study.terrain['hypsometry'], study.terrain['band_m'][0])
            ax.axhline(cap, color=COLOR_MUTED, linewidth=0.9, linestyle='--',
                label='Surface above the lowest ground ({:.1f}%)'.format(cap))
            ax.scatter([], [], marker='^', s=26, color=COLOR_PLANET, label='At least (still ablating\nat the '
                'lowest ground)')
            ax.legend(loc='lower left', fontsize=7.5)
            ax.set_ylim(0, 102)
        _panelLabel(ax, 'abcd'[k])

    fig.tight_layout()
    _save(fig, out_dir, 'fig19_trigger_zenith_sweep')


    ### Table 9 ###
    from wmpl.MetSim.PlanetEntry import runSummary, arrivalStates
    from wmpl.MetSim.PlanetEntryFigures import mainEnd, entriesPerformed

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
            n_lowest, n_mean = entriesPerformed(res)
            rows.append({
                'trigger': trigger,
                'speed': key,
                'v_entry_kms': round(res.const.v_init/1000, 2),
                'n_entries_performed_to_lowest_ground': n_lowest,
                'n_entries_performed_above_mean_surface': n_mean,
                'event_heights_km': ' '.join('{:.1f}'.format(e.fragmentation_height/1000) if e.done else '-'
                    for e in entries),
                'begin_ht_km': round(summ['begin_ht_km'], 2),
                'peak_abs_mag': round(summ['peak_abs_mag'], 2),
                'peak_ht_km': round(summ['peak_ht_km'], 2),
                'main_mass_mean_surface_kg': round(at_mean['mass_kg'], 3) if arrives else None,
                'main_velocity_mean_surface_kms': round(at_mean['velocity_kms'], 2) if arrives else None,
                'main_ablation_end_km': None if end['ablation_end_km'] is None else round(end['ablation_end_km'], 2),
                'main_ablation_end_mass_kg': None if end['ablation_end_km'] is None else round(end['mass_kg'], 3),
                'surface_fraction_arrives_ablating': round(areaFractionAbove(study.terrain['hypsometry'], ht_end), 3),
                'surface_fraction_is_lower_bound': end['ablation_end_km'] is None,
                })

    with open(os.path.join(out_dir, 'table9_trigger_comparison.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows([row for row in rows if row['trigger'] in TRIGGERS_SHOWN])

    sweep_out = {trigger: [{k: v for k, v in row.items() if not isinstance(v, dict)} for row in sweep[trigger]]
        for trigger in TRIGGERS}
    with open(os.path.join(out_dir, 'trigger_comparison.json'), 'w') as f:
        json.dump({'table9': rows, 'zenith_sweep': sweep_out}, f, indent=2, default=float)

    return rows


def halfEnergyHeight(dep, fraction=0.5):
    """ Height (km) below which the given fraction of the entry energy has been given to the air, from a deposition
    profile of PlanetEntryMonteCarlo.singleRunDeposition (the energy below the bin tops, as in figure 15d). """

    from wmpl.MetSim.PlanetEntryMonteCarlo import DEPOSITION_BIN

    below = np.cumsum(dep['dep_energy_MJ'])/dep['entry_energy_MJ']
    tops = dep['dep_bottom_m'] + (np.arange(len(below)) + 1)*DEPOSITION_BIN

    return float(np.interp(fraction, below, tops)/1000)


def earthMarsChanges(study, out_dir, triggers=('dyn_pressure', 'energy_per_mass')):
    """ Table 10: the nominal run on the planet (observed zenith angle, nominal speed) for each trigger against the
    Earth reference, with the change relative to the Earth. The main mass is taken where its luminous flight ends:
    on Earth where its ablation ends, on the planet at the mean surface if it arrives still ablating (else where its
    ablation ends). Magnitudes change in magnitudes, counts in entries, the heights that can be below the mean
    surface in km, the rest in percent (and as a ratio above +1000%). A value which is a bound, or a caveat, is in
    the note column, with '<=' or '>=' before the value and its change for a bound. """

    from wmpl.MetSim.PlanetEntry import runSummary, arrivalStates
    from wmpl.MetSim.PlanetEntryFigures import mainEnd, entriesPerformed
    from wmpl.MetSim.PlanetEntryMonteCarlo import singleRunDeposition, energyNumbers, terrainLevels

    def _numbers(res, const, levels=None, weights=None):
        summ = runSummary(res, study.mag_beg, study.mag_end)
        end = mainEnd(res)
        main = end
        if levels is not None:
            at_mean = next(a for a in arrivalStates(res) if a['ground_m'] == 0.0)['main']
            if at_mean['fate'] == 'arrives ablating':
                main = at_mean
        dep = singleRunDeposition(const, ground=0.0, levels=levels, level_weights=weights)
        low = energyNumbers(dep['dep_bottom_m'], dep['dep_energy_MJ'], dep['entry_energy_MJ'])
        ht_end = study.terrain['band_m'][0] if end['ablation_end_km'] is None else end['ablation_end_km']*1000
        n_lowest, n_mean = entriesPerformed(res)
        bottom = res.const.h_kill/1000
        return {
            'v_entry_kms': const.v_init/1000,
            'entry_energy_MJ': dep['entry_energy_MJ'],
            'begin_ht_km': summ['begin_ht_km'],
            'peak_abs_mag': summ['peak_abs_mag'],
            'peak_ht_km': summ['peak_ht_km'],
            'end_ht_km': summ['end_ht_km'],
            'luminous_duration_s': summ['luminous_duration_s'],
            'max_main_dyn_pressure_kPa': summ['max_main_dyn_pressure_kPa'],
            'n_fragmentations': n_lowest,
            'n_entries_above_mean_surface': n_mean,
            'main_ablation_end_km': None if end['ablation_end_km'] is None else end['ablation_end_km'],
            'main_mass_kg': main['mass_kg'],
            'main_velocity_kms': main['velocity_kms'],
            'main_energy_MJ': 0.5*main['mass_kg']*(main['velocity_kms']*1000)**2/1e6,
            'half_energy_ht_km': halfEnergyHeight(dep),
            'energy_below_20km_MJ': float(low['energy_below_20km_MJ'][0]),
            'surface_arrives_ablating_pct': None if levels is None else
                100*areaFractionAbove(study.terrain['hypsometry'], ht_end),

            # The values that are bounds, at the bottom of the simulation (the lowest ground on the planet)
            'luminous_at_lowest_ground': bool(summ['luminous_at_bottom']),
            'peak_at_lowest_ground': bool(summ['peak_ht_km'] < bottom + 0.05),
            'max_main_dyn_pressure_ht_km': summ['max_main_dyn_pressure_ht_km'],
            'max_main_dyn_pressure_at_lowest_ground': bool(summ['max_main_dyn_pressure_ht_km'] < bottom + 0.05),
            'main_at_mean_surface': main is not end,
            'surface_arrives_ablating_is_lower_bound': (levels is not None) and (end['ablation_end_km'] is None),
            'half_energy_reached': bool(np.sum(dep['dep_energy_MJ']) >= 0.5*dep['entry_energy_MJ']),
            }

    earth = _numbers(study.results_earth, study.const_earth)
    levels, weights = terrainLevels(study.terrain['hypsometry'])
    planet = {}
    for trigger in triggers:
        const = planetConstants(study, trigger=trigger)
        with np.errstate(all='ignore'):
            res = runSim(const)
        planet[trigger] = _numbers(res, const, levels=levels, weights=weights)

    # Where the main mass is taken on the planet
    name = study.planet['name']
    if all(planet[trigger]['main_at_mean_surface'] for trigger in triggers):
        where = 'at the mean surface'
    else:
        where = 'at the mean surface, or where its ablation ends above it'

    labels = [
        ('v_entry_kms', 'Entry speed (km/s)', 'pct'),
        ('entry_energy_MJ', 'Entry kinetic energy (MJ)', 'pct'),
        ('begin_ht_km', 'Begin height (km)', 'pct'),
        ('peak_abs_mag', 'Peak absolute magnitude', 'mag'),
        ('peak_ht_km', 'Height of the peak (km)', 'pct'),
        ('end_ht_km', 'End of the luminous path (km)', 'km'),
        ('luminous_duration_s', 'Luminous duration (s)', 'pct'),
        ('max_main_dyn_pressure_kPa', 'Maximum dynamic pressure of the main fragment (kPa)', 'pct'),
        ('n_fragmentations', 'Fragmentation entries performed (M entries included), down to the lowest ground',
            'count'),
        ('n_entries_above_mean_surface', 'Fragmentation entries performed above the mean surface', 'count'),
        ('main_ablation_end_km', 'Height where the main fragment stops ablating (km)', 'km'),
        ('main_mass_kg', 'Main mass (kg): on Earth where its ablation ends, on {:s} {:s}'.format(name, where),
            'pct'),
        ('main_velocity_kms', 'Its speed there (km/s)', 'pct'),
        ('main_energy_MJ', 'Its kinetic energy there (MJ)', 'pct'),
        ('half_energy_ht_km', 'Height below which half the entry energy goes to the air (km)', 'pct'),
        ('energy_below_20km_MJ', 'Energy given to the air below 20 km (MJ)', 'pct'),
        ('surface_arrives_ablating_pct', 'Share of the surface reached still ablating (%)', 'none'),
        ]

    # Bounds and caveats of a value: (prefix of the value and its change, note), for the Earth or a trigger
    bottom_note = 'at the lowest ground simulated ({:.2f} km)'.format(study.terrain['band_m'][0]/1000)

    def _bound(key, num):
        if key in ('peak_abs_mag', 'peak_ht_km') and num['peak_at_lowest_ground']:
            return '', 'peak ' + bottom_note + ': it can be brighter and lower over lower terrain'
        if key == 'end_ht_km' and num['luminous_at_lowest_ground']:
            return '<=', 'still luminous ' + bottom_note
        if key == 'luminous_duration_s' and num['luminous_at_lowest_ground']:
            return '>=', 'still luminous ' + bottom_note
        if key == 'max_main_dyn_pressure_kPa' and num['max_main_dyn_pressure_at_lowest_ground']:
            return '', 'reached ' + bottom_note
        if key == 'main_ablation_end_km' and num['surface_arrives_ablating_is_lower_bound']:
            return '', 'none: still ablating ' + bottom_note
        if key == 'surface_arrives_ablating_pct' and num['surface_arrives_ablating_is_lower_bound']:
            return '>=', 'still ablating ' + bottom_note + ', the surface above it'
        if key == 'half_energy_ht_km' and not num['half_energy_reached']:
            return '', 'not reached: less than half the entry energy goes to the air (the value is the top of ' \
                'the deposition profile)'
        return '', ''

    def _change(e, p, kind):
        if (e is None) or (p is None) or (kind == 'none'):
            return None
        if kind == 'mag':
            return p - e
        if kind in ('count', 'km'):
            return p - e
        return None if e == 0 else 100*(p - e)/abs(e)

    rows = []
    prefixes = []
    for key, label, kind in labels:
        row = {'quantity': label, 'earth': earth[key]}
        prefix = {'earth': _bound(key, earth)[0]}
        notes = ['Earth: ' + _bound(key, earth)[1]] if _bound(key, earth)[1] else []
        for trigger in triggers:
            row[trigger] = planet[trigger][key]
            row[trigger + '_change'] = _change(earth[key], planet[trigger][key], kind)

            # A change of more than +1000% also as a ratio
            ratio = None
            if (kind == 'pct') and (row[trigger + '_change'] is not None) and (row[trigger + '_change'] > 1000):
                ratio = planet[trigger][key]/earth[key]
            row[trigger + '_ratio'] = ratio

            pre, note = _bound(key, planet[trigger])
            prefix[trigger] = prefix[trigger + '_change'] = prefix[trigger + '_ratio'] = pre
            if note:
                notes.append('{:s} {:s}: {:s}'.format(name, trigger, note))
        row['change_unit'] = {'pct': '%', 'mag': 'mag', 'count': 'entries', 'km': 'km', 'none': ''}[kind]
        row['note'] = '; '.join(notes)
        rows.append(row)
        prefixes.append(prefix)

    # Changes of more than +1000% are also given as ratios ('x times' the Earth value)
    def _format(v, pre, ratio=False):
        if not isinstance(v, float):
            return v
        return pre + (('{:.0f}x' if v >= 100 else '{:.3g}x').format(v) if ratio else '{:.4g}'.format(v))

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'table10_earth_vs_mars.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row, prefix in zip(rows, prefixes):
            writer.writerow({k: _format(v, prefix.get(k, ''), k.endswith('_ratio')) for k, v in row.items()})
    with open(os.path.join(out_dir, 'table10_earth_vs_mars.json'), 'w') as f:
        json.dump({'earth': earth, 'planet': planet, 'rows': rows}, f, indent=2, default=float)

    return rows


if __name__ == "__main__":

    arg_parser = argparse.ArgumentParser(description="Sensitivity of a planet entry to the fragmentation trigger.")
    arg_parser.add_argument('json_path', help="MetSim fit (sim_fit JSON).")
    arg_parser.add_argument('--pickle', required=True, help="Trajectory pickle.")
    arg_parser.add_argument('--ht-beg', type=float, default=None, help=HT_BEG_HELP)
    arg_parser.add_argument('--out', required=True, help="Directory of the figures and tables.")
    arg_parser.add_argument('--table10-only', action='store_true',
        help="Only make table 10 (Earth against the planet for each trigger).")
    args = arg_parser.parse_args()

    warnings.filterwarnings('ignore')

    study = setupStudy(args.json_path, args.pickle, ht_beg=htBeg(args.ht_beg))
    if not args.table10_only:
        for row in makeTriggerFigures(study, args.out):
            print(row)
    for row in earthMarsChanges(study, args.out):
        print(row)
