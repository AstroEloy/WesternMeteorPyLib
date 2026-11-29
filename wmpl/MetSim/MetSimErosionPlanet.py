""" Planetary layer of the MetSim erosion engine (wmpl.MetSim.MetSimErosion), used to re-simulate a meteoroid
fitted on Earth in the atmosphere of another planet (e.g. Mars).

The simulation is the one of MetSimErosion. Its loop over the fragments (ablateAllCy in MetSimErosionCyTools)
takes the surface gravity and the functions of the rare events (the erosion into grains, the disruption, the
fragmentation entries, the end of a fragment and the wake) from a 'hooks' object, which MetSimErosion.ablateAll
sets to the module MetSimErosion. runSimulation() of this module runs the same loop with the hooks of this module,
which call the functions of MetSimErosion and add to them, and records what the planetary study needs between the
time steps. With none of the options below set, a run is identical to MetSimErosion.runSimulation(). The additions:

    - A fragmentation entry can be triggered by a quantity of the main fragment instead of the height. An entry
      with the attributes 'trigger_quantity' and 'trigger_value' fires on the first time step at which the
      quantity reaches the value: 'dyn_pressure' (Pa, Gamma = 1, i.e. rho_atm*v^2 of the main fragment, the
      quantity MetSimErosion stores in frag_entry.dyn_pressure), 'energy_per_area' (J/m^2) or 'energy_per_mass'
      (J/kg), the aerodynamic energy received since the start (0.5*Lambda*rho_atm*v^3 per unit cross-section and
      time, Lambda = 1, times A/m = shape_factor*rho^(-2/3)*m^(-1/3) per unit mass, as in
      energyReceivedBeforeErosion but along the actual flight), or 'density' (kg/m^3, the atmosphere density at
      the main fragment). An entry with the attribute 'trigger_dyn_pressure' (Pa) is triggered by the dynamic
      pressure. An entry whose value is never reached is never performed (it is NOT forced at the maximum). Every
      entry that fires stores the height in frag_entry.fragmentation_height, and the values of the four
      quantities in frag_entry.dyn_pressure, energy_per_area, energy_per_mass and density, so that a run can be
      triggered again with any of them.
    - The surface gravity is taken from const.G0 (by default the Earth value of MetSimErosion).
    - Every fragment killed with mass left (below v_kill, below h_kill, beyond len_kill, with a negative
      luminosity, or leaving the atmosphere) is recorded in const.terminated_fragments, e.g. to get the masses,
      speeds and local zenith angles that reach the ground when h_kill is the planet surface. Fragments that
      ablate away (m_kill) are not recorded.
    - A fragment on a grazing path which passed the perigee of its straight-line path and climbed back above the
      start height has left the atmosphere, and is killed (recorded as 'escaped'). MetSimErosion keeps it flying.
    - The state of every fragment crossing any of the heights in const.record_heights (e.g. a range of ground
      elevations) is recorded in const.height_crossings, interpolated to the crossing height, so that one run down
      to the lowest elevation gives the arrival state at every elevation. The recording does not change the run.
    - The mass ablated and the kinetic energy lost by all fragments can be recorded in height bins
      (const.deposition_bin), e.g. for the energy deposition curve of an airburst.

The atmosphere of the planet is given to MetSimErosion as a table (const.atm_density_model = 'table' with
const.atm_table_ht and const.atm_table_log10_rho), which MetSimErosion interpolates log-linearly in height.

References:
    Borovička, J., Spurný, P., & Koten, P. (2007). Atmospheric deceleration and light curves of Draconid
    meteors and implications for the structure of cometary dust. Astronomy & Astrophysics, 473(2), 661-672.

    Vovk, M., Brown, P. G., & Vida, D. (2026). From Earth meteors to Mars: predicting where to see the first
    Martian meteors. Advances in Space Research, 78, 8482-8493.

"""

from __future__ import print_function, division, absolute_import


import math

import numpy as np

import wmpl.MetSim.MetSimErosion as MetSimErosion
from wmpl.MetSim.MetSimErosion import atmDensity, atmDensityTableCy, erosionBinMass, heightCurvature, \
    prepareAtmDensityTable, zenithAngleAtSimulationBegin
from wmpl.MetSim.MetSimErosionCyTools import Fragment, ablateAllCy, atmDensityPoly


# Quantities of the main fragment that can trigger a fragmentation entry
TRIGGER_QUANTITIES = ('dyn_pressure', 'energy_per_area', 'energy_per_mass', 'density')

# Output parameters of a fragmentation entry added by this module, reset at the start of every run
ENTRY_OUTPUTS = ('fragmentation_height', 'energy_per_area', 'energy_per_mass', 'density')


class Constants(MetSimErosion.Constants):
    def __init__(self):
        """ Constants of MetSimErosion, with the options of the planetary layer (see the module description). """

        super(Constants, self).__init__()

        # Surface gravity (m/s^2), set to the gravity of the simulated planet for other bodies
        self.G0 = MetSimErosion.G0

        # Fragments terminated with mass still left (see recordTerminatedFragment)
        self.terminated_fragments = []

        # Heights (m) at which the state of every fragment crossing them is recorded (e.g. a range of ground
        #   elevations), fragments lighter than record_min_mass (kg, per grain) are skipped. None disables the
        #   recording
        self.record_heights = None
        self.record_min_mass = 0.0

        # Recorded crossings (see recordHeightCrossing)
        self.height_crossings = []

        # Height bin (m) of the recorded mass and energy deposition, None disables it. The deposition is kept in
        #   dicts keyed by the bin index floor(height/deposition_bin)
        self.deposition_bin = None
        self.deposition_mass = {}
        self.deposition_energy = {}

        # Aerodynamic energy received by the main fragment since the start, per unit cross-section (J/m^2) and
        #   per unit mass (J/kg), for the energy triggers of the fragmentation entries
        self.main_energy_per_area = 0.0
        self.main_energy_per_mass = 0.0



### GEOMETRY ###

def perigeeLength(const):
    """ Length along the straight path of the simulation at which the path is closest to the centre of the
        planet (m). A grazing path climbs back up after it.

    Arguments:
        const: [Constants object] Simulation constants.

    Return:
        [float] Length (m), negative for a path which starts going up.
    """

    return (const.r_earth + const.h_init)*math.cos(const.zenith_angle)


def localZenithAngle(const, length, velocity=None, v_grav_drop=0.0):
    """ Local zenith angle of the direction of motion at the given length along the path.

    The path is the straight line of heightCurvature, along which the local zenith angle grows as the meteoroid
    descends, and goes past 90 deg after the perigee of a grazing path (the same angle as the one of the
    gravity terms of the fragment loop). The drop across the path due to gravity, at the speed v_grav_drop
    towards the ground, turns the motion down by atan(v_grav_drop/velocity).

    Arguments:
        const: [Constants object] Simulation constants.
        length: [float] Length along the path from the start (m).

    Keyword arguments:
        velocity: [float] Speed along the path (m/s). None to give the angle of the path itself.
        v_grav_drop: [float] Speed of the drop across the path (m/s).

    Return:
        [float] Local zenith angle (rad).
    """

    r_start = const.r_earth + const.h_init
    r_cos_zc = r_start*math.cos(const.zenith_angle)

    # Distance of the point on the path from the centre of the planet
    r_path = math.sqrt(r_start**2 - 2*length*r_cos_zc + length**2)

    zenith = math.acos(min(1.0, max(-1.0, (r_cos_zc - length)/r_path)))

    if velocity:
        zenith -= math.atan2(v_grav_drop, velocity)

    return zenith

### ###



### RECORDS ###

def killReason(const, frag):
    """ Reason why the fragment loop kills a fragment with mass left: the first one in the order 'v_kill',
        'h_kill', 'lum', 'len_kill'. With h_kill at the planet surface, the 'h_kill' fragments hit the ground.

    Arguments:
        const: [Constants object] Simulation constants.
        frag: [Fragment object] Fragment killed at this time step.

    Return:
        [str] The reason.
    """

    if frag.v < const.v_kill:
        return 'v_kill'

    if frag.h < const.h_kill:
        return 'h_kill'

    if frag.lum < 0:
        return 'lum'

    return 'len_kill'


def recordTerminatedFragment(const, frag, reason, time):
    """ Record the state of a fragment which is killed with mass left in const.terminated_fragments.

    Arguments:
        const: [Constants object] Simulation constants.
        frag: [Fragment object] Fragment, after its last time step.
        reason: [str] Reason (see killReason), or 'escaped' for a fragment which left the atmosphere.
        time: [float] Time of the state (s).

    Return:
        None
    """

    # Constants objects loaded from older files may not have the list
    if not hasattr(const, 'terminated_fragments'):
        const.terminated_fragments = []

    const.terminated_fragments.append({
        'reason': reason,
        'time': time,
        'id': frag.id,
        'main': frag.main,
        'grain': frag.grain,
        'complex_id': frag.complex_id,
        'n_grains': frag.n_grains,
        'mass': frag.m,
        'mass_total': frag.m*frag.n_grains,
        'mass_bins': erosionBinMass(frag),
        'rho': frag.rho,
        'velocity': frag.v,
        'v_grav_drop': frag.v_grav_drop,
        'zenith_angle_local': localZenithAngle(const, frag.length, frag.v, frag.v_grav_drop),
        'height': frag.h,
        'length': frag.length,
        'dyn_press': frag.dyn_press,
        })


def recordHeightCrossing(const, frag, state_before, mass_after, time_before):
    """ Record the state of a fragment at every height in const.record_heights which it crossed downwards in the
        last time step, interpolated linearly between the states before and after the step.

    Arguments:
        const: [Constants object] Simulation constants.
        frag: [Fragment object] Fragment after the step.
        state_before: [tuple] (height, speed, mass, length) before the step.
        mass_after: [float] Mass after the integration of the step, before the fragmentation entries and the
            disruption of the step took mass away (kg).
        time_before: [float] Time at the beginning of the step (s).

    Return:
        None
    """

    ht_before, vel_before, mass_before, length_before = state_before

    for ht in const.record_heights:

        if not (ht_before > ht >= frag.h):
            continue

        frac = (ht_before - ht)/(ht_before - frag.h)
        length = length_before + frac*(frag.length - length_before)
        velocity = vel_before + frac*(frag.v - vel_before)

        const.height_crossings.append({
            'height': ht,
            'time': time_before + frac*const.dt,
            'id': frag.id,
            'main': frag.main,
            'grain': frag.grain,
            'complex_id': frag.complex_id,
            'n_grains': frag.n_grains,
            'mass': mass_before + frac*(mass_after - mass_before),
            'mass_bins': erosionBinMass(frag),
            'velocity': velocity,
            'length': length,
            'zenith_angle_local': localZenithAngle(const, length, velocity, frag.v_grav_drop),
            'rho': frag.rho,
            })


def recordDeposition(const, ht_mid, mass_ablated, energy):
    """ Add the mass ablated and the kinetic energy lost in a time step to the height bin of the middle of the
        step (const.deposition_mass, const.deposition_energy, by bin index).

    Arguments:
        const: [Constants object] Simulation constants.
        ht_mid: [float] Height in the middle of the step (m).
        mass_ablated: [float] Ablated mass (kg).
        energy: [float] Kinetic energy lost (J).

    Return:
        None
    """

    k = int(math.floor(ht_mid/const.deposition_bin))
    const.deposition_mass[k] = const.deposition_mass.get(k, 0.0) + mass_ablated
    const.deposition_energy[k] = const.deposition_energy.get(k, 0.0) + energy

### ###



### HOOKS OF THE FRAGMENT LOOP ###

def entryTrigger(frag_entry):
    """ Quantity and value which trigger a fragmentation entry, (None, None) for an entry triggered by the height.

    Arguments:
        frag_entry: [FragmentationEntry object] Fragmentation entry.

    Return:
        (quantity, value): [tuple] Name in TRIGGER_QUANTITIES and its value.
    """

    quantity = getattr(frag_entry, 'trigger_quantity', None)
    if quantity is not None:

        if quantity not in TRIGGER_QUANTITIES:
            raise ValueError("Unknown trigger quantity '{:s}', use one of {:s}".format(quantity,
                ', '.join(TRIGGER_QUANTITIES)))

        return quantity, frag_entry.trigger_value

    trigger_dyn_pressure = getattr(frag_entry, 'trigger_dyn_pressure', None)
    if trigger_dyn_pressure is not None:
        return 'dyn_pressure', trigger_dyn_pressure

    return None, None


class PlanetHooks(object):
    def __init__(self, const):
        """ The surface gravity and the functions of the rare events which the fragment loop (ablateAllCy) takes
            from its 'hooks' argument: the functions of MetSimErosion, with the fragmentation entries triggered by
            the quantities of the main fragment, the record of the fragments terminated with mass left, and the
            mass which the entries and the disruptions take from the fragments in a time step.

        Arguments:
            const: [Constants object] Simulation constants.
        """

        self.G0 = getattr(const, 'G0', MetSimErosion.G0)

        # Atmosphere density at the main fragment at the beginning of the time step (kg/m^3), the one the loop
        #   takes for its dynamic pressure, set before every step by runSimulation
        self.main_density = None

        # Mass which the fragmentation entries and the disruptions took from the fragments in the time step (kg,
        #   by the id() of the fragment), reset before every step
        self.mass_taken = {}

        # Mass of the grains in the erosion bins which MetSimErosion drops with a fragment that ran out of mass and
        #   ended too slow, too low or too far in the time step (kg, by the id() of the fragment), reset before
        #   every step
        self.bins_dropped = {}

        # Records of the fragments terminated by the loop in the time step (by the id() of the fragment), reset
        #   before every step
        self.terminated = {}


    def __getattr__(self, name):
        """ All other functions of the rare events are those of MetSimErosion. """

        return getattr(MetSimErosion, name)


    def applyFragmentationEntries(self, const, frag, fragments, frag_children_all, dyn_press):
        """ Apply the fragmentation entries (see MetSimErosion.applyFragmentationEntries), triggering those with
            a trigger quantity when the main fragment reaches its value, whatever their height.

            The entries are performed by MetSimErosion: an entry due by its trigger is given an infinite height
            for the call, and an entry not due yet is marked as done for the call, so that only the due ones are
            performed, in their order. The received energy includes the time step (see runSimulation).
        """

        trigger_values = {
            'dyn_pressure': dyn_press,
            'energy_per_area': const.main_energy_per_area,
            'energy_per_mass': const.main_energy_per_mass,
            'density': self.main_density,
            }

        # Hide the triggered entries which are not due, and make the due ones fire at any height
        not_due = []
        due = []
        for frag_entry in const.fragmentation_entries:

            if frag_entry.done:
                continue

            quantity, value = entryTrigger(frag_entry)
            if quantity is None:
                continue

            if trigger_values[quantity] >= value:
                due.append((frag_entry, frag_entry.height, frag_entry.upward_only))
                frag_entry.height = math.inf
                frag_entry.upward_only = False

            else:
                not_due.append(frag_entry)
                frag_entry.done = True

        pending = [frag_entry for frag_entry in const.fragmentation_entries if not frag_entry.done]
        mass_parent = frag.m

        try:
            MetSimErosion.applyFragmentationEntries(const, frag, fragments, frag_children_all, dyn_press)

        finally:
            for frag_entry in not_due:
                frag_entry.done = False
            for frag_entry, height, upward_only in due:
                frag_entry.height = height
                frag_entry.upward_only = upward_only

        # Record the conditions of the entries performed in this call
        for frag_entry in pending:
            if frag_entry.done:
                frag_entry.fragmentation_height = frag.h
                frag_entry.energy_per_area = const.main_energy_per_area
                frag_entry.energy_per_mass = const.main_energy_per_mass
                frag_entry.density = self.main_density

        # Mass given to the new fragments and the dust
        self.mass_taken[id(frag)] = self.mass_taken.get(id(frag), 0.0) + (mass_parent - frag.m)


    def disruptFragment(self, const, frag):
        """ Disrupt a fragment (see MetSimErosion.disruptFragment), keeping the mass it had. """

        self.mass_taken[id(frag)] = self.mass_taken.get(id(frag), 0.0) + frag.m

        return MetSimErosion.disruptFragment(const, frag)


    def killFragment(self, const, frag, release_grains=True, reason=None):
        """ Deactivate a fragment (see MetSimErosion.killFragment), recording it in const.terminated_fragments
            if it has mass left.

        Keyword arguments:
            release_grains: [bool] See MetSimErosion.killFragment.
            reason: [str] Reason of the kill, None for a kill by the fragment loop (see killReason), which
                happens before the time of the step is added.
        """

        if frag.active and (frag.m > const.m_kill):

            if reason is None:
                recordTerminatedFragment(const, frag, killReason(const, frag), const.total_time + const.dt)
                self.terminated[id(frag)] = const.terminated_fragments[-1]
            else:
                recordTerminatedFragment(const, frag, reason, const.total_time)

        # A fragment which ran out of mass in a step in which its speed fell below v_kill (the speed of a vanishing
        #   remnant collapses) drops the grains of its bins
        elif frag.active and (not release_grains):
            self.bins_dropped[id(frag)] = erosionBinMass(frag)

        return MetSimErosion.killFragment(const, frag, release_grains=release_grains)

### ###



### SIMULATION ###

def _fragmentState(frag):
    """ State of a fragment at the beginning of a time step, for the records between the steps. """

    if frag.erosion_enabled and (frag.erosion_coeff > 0):
        erosion_coeff = frag.erosion_coeff
    else:
        erosion_coeff = 0.0

    return (frag, frag.h, frag.v, frag.m, frag.length, frag.n_grains, frag.sigma, erosion_coeff,
        erosionBinMass(frag))


def recordStep(const, hooks, states, time_before):
    """ Record the height crossings and the deposition of a time step, from the states of the fragments at its
        beginning.

    The mass which a fragment ablated in the step is the ablation part (sigma/(sigma + erosion_coeff)) of what
    the integration took from it, i.e. of its mass loss without the mass which the fragmentation entries and the
    disruption took. The kinetic energy lost is the one of the fragment with the mass in its erosion bins, of
    which the ablated mass leaves at the start speed and everything else (the fragment, its bins, and the grains
    and the fragments made from it in the step) goes on at the speed after the step. MetSimErosion drops the
    grains in the bins of a fragment which ends too slow, too low or too far, and the mass it eroded in that last
    step: for a fragment terminated with mass left, both are added to its record (mass_bins), as they end with it.
    The grains dropped with a fragment that ran out of mass while its speed collapsed below v_kill are counted as
    ablated where the fragment ended (they would ablate there), and their kinetic energy is lost with the speed of
    the fragment.

    Arguments:
        const: [Constants object] Simulation constants.
        hooks: [PlanetHooks object] Hooks of the step, with the mass taken from the fragments.
        states: [list] States of the fragments at the beginning of the step (see _fragmentState).
        time_before: [float] Time at the beginning of the step (s).

    Return:
        None
    """

    record_heights = getattr(const, 'record_heights', None)
    deposition_bin = getattr(const, 'deposition_bin', None)

    for frag, ht_before, vel_before, mass_before, length_before, n_grains, sigma, erosion_coeff, bin_mass \
        in states:

        # Mass after the integration of the step, and the mass the integration took per grain
        mass_after = frag.m + hooks.mass_taken.get(id(frag), 0.0)
        mass_loss = mass_before - mass_after

        if record_heights and (mass_before >= const.record_min_mass):
            recordHeightCrossing(const, frag, (ht_before, vel_before, mass_before, length_before), mass_after,
                time_before)

        if deposition_bin:

            if (sigma + erosion_coeff) > 0:
                mass_ablated = n_grains*mass_loss*sigma/(sigma + erosion_coeff)
            else:
                mass_ablated = n_grains*mass_loss

            mass_family = n_grains*mass_before + bin_mass
            energy = 0.5*(mass_family*vel_before**2 - (mass_family - mass_ablated)*frag.v**2)

            recordDeposition(const, 0.5*(ht_before + frag.h), mass_ablated + hooks.bins_dropped.get(id(frag), 0.0),
                energy)

        # The mass eroded in the last step of a fragment stopped too slow, too low or too far ends with it
        record = hooks.terminated.get(id(frag))
        if (record is not None) and (record['reason'] in ('v_kill', 'h_kill', 'len_kill')) and (erosion_coeff > 0):
            record['mass_bins'] += n_grains*mass_loss*erosion_coeff/(sigma + erosion_coeff)


def runSimulation(const, compute_wake=False):
    """ Run the ablation simulation of MetSimErosion with the additions of this module (see the module
        description).

    Arguments:
        const: [Constants object] Simulation constants.

    Keyword arguments:
        compute_wake: [bool] If True, the wake profile will be computed. False by default.

    Return:
        (frag_main, results_list, wake_results): [tuple] As MetSimErosion.runSimulation().
    """

    # Ensure that the grain mass min is smaller than the grain mass max
    if const.erosion_mass_min > const.erosion_mass_max:
        const.erosion_mass_min, const.erosion_mass_max = const.erosion_mass_max, const.erosion_mass_min

    # Check the atmosphere density table, and convert it once to the arrays of the Cython interpolator
    prepareAtmDensityTable(const)
    atm_table = atmDensityTableCy(const)

    # Take the density polynomial as a contiguous array of its 7 coefficients, used without the table (as
    #   MetSimErosion.ablateAll)
    if atm_table is None:
        dens_co = np.ascontiguousarray(const.dens_co, dtype=np.float64)
        if len(dens_co) != 7:
            raise ValueError("The density polynomial needs 7 coefficients, got {:d}".format(len(dens_co)))

    else:
        dens_co = np.zeros(7)


    if const.fragmentation_on:

        # Assign unique IDs to complex fragmentation entries
        for i, frag_entry in enumerate(const.fragmentation_entries):
            frag_entry.id = i

            # Reset output parameters for every fragmentation entry
            frag_entry.resetOutputParameters()

            # Perform every fragmentation again, as the entries keep their status from the previous run
            frag_entry.done = False

            # Clear the outputs of the previous run, so that an entry which is not triggered (e.g. by a dynamic
            #   pressure which is not reached) does not keep them
            for attr in ('time', 'dyn_pressure', 'velocity', 'parent_mass', 'mass', 'final_mass') + ENTRY_OUTPUTS:
                setattr(frag_entry, attr, None)

    # Reset the records of this module
    const.main_energy_per_area = 0.0
    const.main_energy_per_mass = 0.0
    const.terminated_fragments = []
    const.height_crossings = []
    const.deposition_mass = {}
    const.deposition_energy = {}
    if not hasattr(const, 'record_min_mass'):
        const.record_min_mass = 0.0


    fragments = []

    # Init the main fragment
    frag = Fragment()
    frag.init(const, const.m_init, const.rho, const.v_init, const.sigma, const.gamma, const.zenith_angle, \
        const.erosion_mass_index, const.erosion_mass_min, const.erosion_mass_max)
    frag.main = True

    # Erode the main fragment
    frag.erosion_enabled = True

    # Disrupt the main fragment
    frag.disruption_enabled = True

    fragments.append(frag)
    frag_main = frag


    # Reset simulation parameters
    const.total_time = 0
    const.n_active = 1
    const.total_fragments = 1
    const.main_bottom_ht = const.h_init


    # Check that the grain density is larger than the bulk density, and if not, set the grain density
    #   to be the same as the bulk density
    if const.rho > const.rho_grain:
        const.rho_grain = const.rho


    # If the wake heights are given, sort them by height descending
    wake_heights_queue = None
    if (const.wake_heights is not None) and compute_wake:
        wake_heights_queue = sorted(const.wake_heights, reverse=True)


    hooks = PlanetHooks(const)
    record_steps = bool(getattr(const, 'record_heights', None)) or bool(getattr(const, 'deposition_bin', None))
    length_perigee = perigeeLength(const)

    # Run the simulation until all fragments stop ablating
    results_list = []
    wake_results = []
    while const.n_active > 0:

        # Add the aerodynamic energy which the main fragment receives in the step (Lambda = 1), per unit
        #   cross-section and per unit mass, with the density (the one the loop takes, at the height at the
        #   beginning of the step) and the speed at the beginning of the step
        if frag_main.active:

            if atm_table is None:
                hooks.main_density = atmDensityPoly(frag_main.h, const.dens_co)
            else:
                hooks.main_density = atm_table.density(frag_main.h)

            energy_per_area_step = 0.5*hooks.main_density*frag_main.v**3*const.dt
            const.main_energy_per_area += energy_per_area_step
            if frag_main.m > 0:
                const.main_energy_per_mass += energy_per_area_step*const.shape_factor \
                    *frag_main.rho**(-2/3.0)*frag_main.m**(-1/3.0)

        # Keep the state of all fragments if the step is recorded
        hooks.mass_taken = {}
        hooks.bins_dropped = {}
        hooks.terminated = {}
        time_before = const.total_time
        if record_steps:
            states = [_fragmentState(frag) for frag in fragments if frag.active]

        # Ablate the fragments
        fragments, const, luminosity_total, luminosity_main, luminosity_eroded, electron_density_total, \
            tau_total, tau_main, tau_eroded, brightest_height, brightest_length, brightest_vel, \
            leading_frag_height, leading_frag_length, leading_frag_vel, leading_frag_dyn_press, \
            mass_total_active, main_mass, main_height, main_length, main_vel, main_dyn_press, \
            wake = ablateAllCy(fragments, const, compute_wake, wake_heights_queue, atm_table, dens_co, hooks)

        if record_steps:
            recordStep(const, hooks, states, time_before)

        # Stop the fragments of a grazing path which have climbed back above the start height (they do not take
        #   the grains of their bins with them)
        if (leading_frag_length is not None) and (leading_frag_length > length_perigee):
            for frag in list(fragments):
                if frag.active and (frag.length > length_perigee) and (frag.h > const.h_init):
                    fragments += hooks.killFragment(const, frag, release_grains=False, reason='escaped')

        # Track the bottom height of the main fragment
        if main_height > 0:
            const.main_bottom_ht = min(main_height, const.main_bottom_ht)

        # Store wake estimation results
        wake_results.append(wake)

        # Stack results list
        results_list.append([const.total_time, luminosity_total, luminosity_main, luminosity_eroded, \
            electron_density_total, tau_total, tau_main, tau_eroded, brightest_height, brightest_length, \
            brightest_vel, leading_frag_height, leading_frag_length, leading_frag_vel, \
            leading_frag_dyn_press, mass_total_active, main_mass, main_height, main_length, main_vel, \
            main_dyn_press])


    ### Find the fragments born out of complex fragmentations and assign them to the fragmentation entries ###

    # Reset all fragment lists for entries
    for frag_entry in const.fragmentation_entries:
        frag_entry.fragments = []

    # Find fragments for every fragmentation
    for frag_entry in const.fragmentation_entries:
        for frag in fragments:
            if not frag.grain:
                if frag.complex_id is not None:
                    if frag_entry.id == frag.complex_id:

                        # Add fragment
                        frag_entry.fragments.append(frag)

                        # Compute the final mass of all fragments in this fragmentation after ablation stopped
                        final_mass = frag_entry.number*frag.m

                        # If the final mass is below a gram, assume it's zero
                        if final_mass < 1e-3:
                            final_mass = None

                        # Assign the final mass to the fragmentation entry
                        frag_entry.final_mass = final_mass

    ### ###


    return frag_main, results_list, wake_results

### ###
