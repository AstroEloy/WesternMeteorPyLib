""" Implementation of the Borovicka (2007) meteor erosion model with added disruption.

References:
    Borovička, J., Spurný, P., & Koten, P. (2007). Atmospheric deceleration and light curves of Draconid 
    meteors and implications for the structure of cometary dust. Astronomy & Astrophysics, 473(2), 661-672.

    Campbell-Brown, M. D., Borovička, J., Brown, P. G., & Stokan, E. (2013). High-resolution modelling of 
    meteoroid ablation. Astronomy & Astrophysics, 557, A41.

"""

from __future__ import print_function, division, absolute_import


import math
import numbers
import sys

import numpy as np
import scipy.stats
import scipy.integrate

from wmpl.Utils.AtmosphereDensity import atmColumnTable
from wmpl.Utils.Physics import earthRotationSpeed


# Cython init
from wmpl.Utils.CythonBuild import installPyximport
installPyximport()
from wmpl.MetSim.MetSimErosionCyTools import luminousEfficiency, \
    ionizationEfficiency, atmDensityPoly, atmDensityTable, AtmDensityTableCy, ablationStepRK4, Fragment, \
    ablateAllCy


### DEFINE CONSTANTS

# Earth acceleration in m/s^2 on the surface
G0 = 9.81

###


class Constants(object):
    def __init__(self):
        """ Constant parameters for the ablation modelling. """

        ### Simulation parameters ###

        # Time step
        self.dt = 0.005

        # Time elapsed since the beginning
        self.total_time = 0

        # Number of active fragments
        self.n_active = 0

        # Minimum possible mass for ablation (kg)
        self.m_kill = 1e-14

        # Minimum ablation velocity (m/s)
        self.v_kill = 3000

        # Minimum height (m)
        self.h_kill = 60000

        # Maximum length along the trajectory (m) after which the simulation will stop
        # -1 means no limit
        self.len_kill = -1000

        # Initial meteoroid height (m)
        self.h_init = 180000

        # Power of a 0 magnitude meteor
        self.P_0m = 840

        # Atmosphere density coefficients of the 6th degree polynomial, used only without the density table
        self.dens_co = np.array([6.96795507e+01, -4.14779163e+03, 9.64506379e+04, -1.16695944e+06, \
            7.62346229e+06, -2.55529460e+07, 3.45163318e+07])

        # Atmosphere density model, 'table' or the legacy 'polynomial' of constants saved without this flag,
        #   which is inaccurate by up to tens of percent at 80 to 120 km
        self.atm_density_model = 'table'

        # Tabulated atmosphere density, heights (m) and log10 of the density (kg/m^3), and its provenance
        self.atm_table_ht = None
        self.atm_table_log10_rho = None
        self.atm_density_info = None
        
        # Radius of the Earth (m), set to the radius of the planet to simulate another one
        self.r_earth = 6_371_008.7714

        # Surface gravity (m/s^2), set to the gravity of the planet to simulate another one
        self.G0 = G0

        self.total_fragments = 0

        ### ###


        ### Wake parameters ###

        # PSF stddev (m)
        self.wake_psf_weights = [0.9, 0.1]
        self.wake_psf = [3.0, 20]

        # Wake extension from the leading fragment (m)
        self.wake_extension = 200

        # Specific heights at which the wake should be simulated (m)
        self.wake_heights = None

        ### ###



        ### Main meteoroid properties ###

        # Meteoroid bulk density (kg/m^3)
        self.rho = 1000

        # Initial meteoroid mass (kg)
        self.m_init = 2e-5

        # Initial meteoroid veocity (m/s)
        self.v_init = 23570

        # Shape factor (1.21 is sphere)
        self.shape_factor = 1.21

        # Main fragment ablation coefficient (s^2/km^2)
        self.sigma = 0.023/1e6

        # Zenith angle (radians)
        self.zenith_angle = math.radians(45)

        # Drag coefficient
        self.gamma = 1.0

        # Grain bulk density (kg/m^3)
        self.rho_grain = 3000


        # Luminous efficiency type (1 - 10, see luminousEfficiency function)
        self.lum_eff_type = 0

        # Constant luminous efficiency (percent), or that of type 9 at 15 km/s
        self.lum_eff = 0.7

        # Radiate the deceleration term of the light only for the net loss of speed, the deceleration by the
        #   air less the gain from gravity along the path, as in the iron model of Borovicka et al. (2026)
        self.lum_net_deceleration = False

        # Mean atomic mass of a meteor atom, kg (Jones 1997)
        self.mu = 23*1.66*1e-27

        ### ###


        ### Erosion properties ###

        # Toggle erosion on/off
        self.erosion_on = True


        # Bins per order of magnitude mass
        self.erosion_bins_per_10mass = 10
        
        # Height at which the erosion starts (meters)
        self.erosion_height_start = 102000

        # Erosion coefficient (s^2/m^2)
        self.erosion_coeff = 0.33/1e6

        
        # Height at which the erosion coefficient changes (meters)
        self.erosion_height_change = 90000

        # Erosion coefficient after the change (s^2/m^2)
        self.erosion_coeff_change = 0.33/1e6

        # Density after erosion change (density of small chondrules by default)
        self.erosion_rho_change = 3700

        # Ablation coeff after erosion change
        self.erosion_sigma_change = self.sigma

        # Grain distribution model ('powerlaw' mass or 'gamma' diameters)
        self.erosion_grain_distribution = 'powerlaw'

        # Grain mass distribution index
        self.erosion_mass_index = 2.5

        # Mass range for grains (kg)
        self.erosion_mass_min = 1.0e-11
        self.erosion_mass_max = 5.0e-10

        ###


        ### Disruption properties ###

        # Toggle disruption on/off
        self.disruption_on = True

        # Meteoroid compressive strength (Pa)
        self.compressive_strength = 2000

        # Height of disruption (will be assigned when the disruption occurs)
        self.disruption_height = None

        # Erosion coefficient to use after disruption
        self.disruption_erosion_coeff = self.erosion_coeff

        # Disruption mass distribution index
        self.disruption_mass_index = 2.0


        # Mass ratio for disrupted fragments as the ratio of the disrupted mass
        self.disruption_mass_min_ratio = 1.0/100
        self.disruption_mass_max_ratio = 10.0/100

        # Ratio of mass that will disrupt into grains
        self.disruption_mass_grain_ratio = 0.25

        ### ###


        ### Complex fragmentation behaviour ###

        # Indicate if the complex fragmentation is used
        self.fragmentation_on = False

        # Track light curves of individual fragments
        self.fragmentation_show_individual_lcs = False

        # A list of fragmentation entries
        self.fragmentation_entries = []

        # Name of the fragmentation file
        self.fragmentation_file_name = "metsim_fragmentation.txt"

        ### ###


        ### Radar measurements ###

        # Height at which the electron line density is measured (m)
        self.electron_density_meas_ht = -1000

        # Measured electron line density (e-/m)
        self.electron_density_meas_q = -1

        ### ###


        ### Comparison with the observed lengths ###

        # Fit the time at which the simulation passes the height of the first observed point, instead of
        #   fixing it to the time of that point
        self.fit_lag_time_offset = True

        # Fitted time at which the simulation passes the height of the first observed point (s)
        self.lag_time_offset = 0.0

        ### ###


        
        ### Paths reaching the ground or leaving the atmosphere, and records of the run ###

        # Stop the fragments of a grazing path which climbed back above the start height after the perigee of
        #   the straight path, i.e. which left the atmosphere (without this they fly on). This changes the run,
        #   the records below do not
        self.kill_escaped = False

        # Record the fragments stopped with mass left (below v_kill, below h_kill, beyond len_kill, with a
        #   negative luminosity, or leaving the atmosphere) in terminated_fragments, e.g. the ones which reach the
        #   ground when h_kill is the ground
        self.record_terminated = False

        # Heights (m) at which the state of every fragment crossing them is recorded in height_crossings (e.g. the
        #   elevations of the ground), skipping fragments lighter than record_min_mass (kg, per grain). None for no
        #   record. The run sorts them from the highest down
        self.record_heights = None
        self.record_min_mass = 0.0

        # Height bin (m) of the record of the mass ablated by all fragments, the energy they gave to the air, and
        #   the work of gravity on them (deposition_mass, deposition_energy, deposition_gravity_work), None for no
        #   record. The grid of the record goes from one bin and one step of the initial speed below h_kill (or the
        #   centre of the planet) to as much above the start height, and what falls outside goes to its end bins
        self.deposition_bin = None

        ### ###



        ### OUTPUT PARAMETERS ###

        # Records of the run (see the options above): the fragments stopped with mass left, the crossings of
        #   the recorded heights, and in every height bin (by the bin index floor(height/deposition_bin)) the
        #   ablated mass (kg), the energy given to the air (J: the kinetic energy which the drag and the ablation
        #   take from the fragments, with that of the vapour) and the work of gravity on the fragments (J). The
        #   initial kinetic energy plus the work of gravity is the energy given to the air plus the kinetic energy
        #   which the stopped fragments keep
        self.terminated_fragments = []
        self.height_crossings = []
        self.deposition_mass = {}
        self.deposition_energy = {}
        self.deposition_gravity_work = {}

        # Aerodynamic energy received by the main fragment since the beginning (Lambda = 1), per unit
        #   cross-section (J/m^2) and per unit mass (J/kg), which can trigger the fragmentation entries
        self.main_energy_per_area = 0.0
        self.main_energy_per_mass = 0.0

        # Velocity at the beginning of erosion
        self.erosion_beg_vel = None

        # Mass at the beginning of erosion
        self.erosion_beg_mass = None

        # Dynamic pressure at the beginning of erosion
        self.erosion_beg_dyn_press = None

        # Mass of main fragment at erosion change
        self.mass_at_erosion_change = None

        # Energy received per unit cross section prior to to erosion begin
        # NOTE: never populated by runSimulation()/ablateAll() - always stays None here. The value this
        #   is meant to hold IS computed, by energyReceivedBeforeErosion() (this module, "es" return
        #   value), but that function is never called anywhere in this codebase to assign it back here.
        self.energy_per_cs_before_erosion = None

        # Energy received per unit mass prior to to erosion begin
        # NOTE: same as energy_per_cs_before_erosion above (see energyReceivedBeforeErosion()'s "ev")
        self.energy_per_mass_before_erosion = None

        # Height at which the main mass was depleeted
        self.main_mass_exhaustion_ht = None

        # Bottom height that the main fragment reached
        self.main_bottom_ht = self.h_init

        ### ###


class Wake(object):
    def __init__(self, const, frag_list, leading_frag_length, length_array):
        """ Container for the evaluated wake. 
        
        Arguments:
            const: [Constants]
            frag_list: [list of Fragment object] A list of active fragments visible in the wake.
            leading_frag_length: [float] Length from the beginning of the simulation of the leading fragment.
            length_array: [ndarray] An array of lengths (zero centered to the leading fragment) over which 
                the lag will be evaluated.
        """

        # Constants
        self.const = const

        # List of active fragments within the window
        self.frag_list = frag_list

        # Length of the leading fragment
        self.leading_frag_length = leading_frag_length

        # Array of lengths for plotting (independent variable)
        self.length_array = length_array

        # Length of visible fragments
        self.length_points = np.array([frag.length - self.leading_frag_length for frag in self.frag_list])

        # Luminosity of visible fragments
        self.luminosity_points = np.array([frag.lum for frag in self.frag_list])


        # Evaluate the Gaussian at every fragment an add to the estimated wake
        self.wake_luminosity_profile = np.zeros_like(length_array)

        # Take the weights of the wake PSFs, equal if not given, normalized so they sum to 1, without changing
        #   the constants, which are saved to JSON
        psf_weights = np.array(getattr(self.const, 'wake_psf_weights', np.ones(len(self.const.wake_psf))), \
            dtype=np.float64)
        psf_weights = psf_weights/np.sum(psf_weights)

        for frag_lum, frag_len in zip(self.luminosity_points, self.length_points):

            for psf_m, psf_weight in zip(self.const.wake_psf, psf_weights):
                self.wake_luminosity_profile += psf_weight*frag_lum*scipy.stats.norm.pdf(self.length_array, loc=frag_len, \
                    scale=psf_m)


def zenithAngleAtSimulationBegin(h0_sim, hb, zc, r_earth):
    """ Compute the meteor zenith angle at the beginning of the simulation, given the observed begin height
        and the observed zenith angle.

    Arguments:
        h0_sim: [float] Initial height of the simulation (m).
        hb: [float] Observed begin height (m).
        zc: [float] Observed zenith angle (radians).

    Returns:
        beta: [float] Zenith angle at the beginning of the simulation (radians).
        
    """

    beta = np.arcsin((hb + r_earth)/(h0_sim + r_earth)*np.sin(zc))

    return beta


def heightCurvature(h0, zc, l, r_earth):
    """ Compute the height at a given distance l from the origin, assuming a curved Earth.
    
    Arguments:
        h0: [float] Initial height (m).
        zc: [float] Zenith angle (radians).
        l: [float] Distance from the origin (m).
        r_earth: [float] Earth radius (m).

    Returns:
        h: [float] Height at distance l from the origin (m).
    """

    # Scalar inputs in the per-fragment hot path - math.sqrt/math.cos avoid numpy scalar overhead
    return math.sqrt((h0 + r_earth)**2 - 2*l*math.cos(zc)*(h0 + r_earth) + l**2) - r_earth



def constantsRelativeToGround(const, v_rotation):
    """ Convert the initial speed and the zenith angle of the constants from the inertial frame of the
        trajectory solver to the ground, as MetSim simulates the motion relative to the air.

    The Earth's rotation is horizontal, so the zenith angle is converted keeping the vertical speed.
    v_rotation is kept in the constants, and SimulationResults adds it back to the simulated lengths and
    speeds to compare them with the observations.

    Arguments:
        const: [Constants object] Constants with the inertial v_init and zenith_angle, changed in place.
        v_rotation: [float] Speed of the Earth's rotation along the path, see Physics.earthRotationSpeed()
            (m/s).

    Return:
        const: [Constants object] Constants relative to the ground.
    """

    v_ground = const.v_init - v_rotation
    const.zenith_angle = np.arccos(np.clip(const.v_init*np.cos(const.zenith_angle)/v_ground, -1.0, 1.0))
    const.v_init = v_ground
    const.v_rotation = v_rotation

    return const



def constantsToInertial(const):
    """ Convert the initial speed and the zenith angle of constants relative to the ground back to the
        inertial frame of the trajectory solver, the inverse of constantsRelativeToGround().

    Arguments:
        const: [Constants object] Constants relative to the ground with their v_rotation, changed in place.

    Return:
        const: [Constants object] Constants with the inertial v_init and zenith_angle, and v_rotation 0.
    """

    v_rotation = getattr(const, 'v_rotation', 0.0)
    v_inertial = const.v_init + v_rotation
    const.zenith_angle = np.arccos(np.clip(const.v_init*np.cos(const.zenith_angle)/v_inertial, -1.0, 1.0))
    const.v_init = v_inertial
    const.v_rotation = 0.0

    return const



def loadedConstantsRelativeToGround(const, const_json, traj):
    """ Convert constants loaded from a JSON file to the ground of the given trajectory.

    Files without v_rotation were saved before MetSim was run relative to the ground, with the inertial
    v_init and zenith angle of the trajectory, and are converted. Files with v_rotation keep their ground
    values and take the rotation of the given trajectory.

    Arguments:
        const: [Constants object] Loaded constants, changed in place.
        const_json: [dict] Loaded JSON file.
        traj: [Trajectory object] Trajectory the constants were fitted to.

    Return:
        const: [Constants object] Constants relative to the ground.
    """

    v_rotation = earthRotationSpeed(traj)

    # Keep the ground values of constants already relative to the ground, with the rotation of this trajectory
    if ('v_rotation' in const_json) or ('v_rotation' in const_json.get('const', {})):
        const.v_rotation = v_rotation
        return const

    if v_rotation:
        print("NOTE: The constants file has no v_rotation, so its v_init and zenith angle are taken as " \
            "inertial and converted to the ground (v_rotation = {:.2f} m/s).".format(v_rotation))

    return constantsRelativeToGround(const, v_rotation)



def generateFragments(const, frag_parent, eroded_mass, mass_index, mass_min, mass_max, 
                      keep_eroding=False, disruption=False, mass_model='powerlaw', bin_counts=None):
    """ Given the parent fragment, fragment it into daughter fragments using either:
        - a power law mass distribution - appropriate for fragmentation of rock;
        - a gamma distribution - appropriate for spraying of droplets (iron meteoroids).

    Masses are binned and one daughter fragment may represent several fragments/grains, which is specified 
    with the n_grains attribute.

    Arguments:
        const: [object] Constants instance.
        frag_parent: [object] Fragment instance, the parent fragment.
        eroded_mass: [float] Mass to be distributed into daughter fragments. 
        mass_index: [float] Mass index to use to distribute the mass.
        mass_min: [float] Minimum mass bin (kg).
        mass_max: [float] Maximum mass bin (kg).

    Keyword arguments:
        keep_eroding: [bool] Whether the daughter fragments should keep eroding.
        disruption: [bool] Indicates that the disruption occurred, uses a separate erosion parameter for
            disrupted daughter fragments.
        mass_model: [bool] Fragment mass distribution model to use. Options: 
            - 'powerlaw' (default) - a power law mass distribution, appropriate for fragmentation of rock.
            - 'gamma' - a gamma size distribution, appropriate for spraying of droplets (iron meteoroids).
        bin_counts: [list] Fractions of a grain in every mass bin, kept from the previous calls of an eroding
            fragment and updated in place, so that a bin releases a grain once it has gathered a whole one.
            None by default, when the fraction left in a bin goes to the next smaller bin and what is left
            after the smallest bin is not released.

    Return:
        frag_children: [list] A list of Fragment instances - these are the generated daughter fragments.

    """

    # Compute the mass bin coefficient
    mass_bin_coeff = 10**(-1.0/const.erosion_bins_per_10mass)

    # Compute the total number of mass bins across the specified mass range
    k = int(1 + math.log10(mass_min/mass_max)/math.log10(mass_bin_coeff))

    # Use the gamma distribution if specified (e.g. for iron meteoroids which spray droplets)
    if mass_model == 'gamma':

        # Compute the number of needed bins for the gamma distribution
        mass_bins = np.array([mass_max*(mass_bin_coeff**i) for i in range(k)])
        bin_widths = mass_bins*(1 - mass_bin_coeff)        

        # Compute the expected value from the mass power-law distribution 
        log_range = math.log(mass_max/mass_min)

        # The mass index has been adjusted to compute the peak of the gamma distribution
        # - For s = 1, the peak mass is the arithmetic mean of the min and max masses.
        # - For s = 2, the peak mass is the harmonic mean of the min and max masses.
        # - For other s, the peak mass is computed using the formula below
        if mass_index == 1.0:
            
            # For mass_index = 1, the peak is the arithmetic mean
            m_mean = (mass_max - mass_min)/log_range

        elif mass_index == 2.0:
            
            # For mass_index = 2, the peak is the harmonic mean
            m_mean = log_range/(1.0/mass_min - 1.0/mass_max)

        else:
            # For other mass indices, compute the mean using the formula, computing each step separately to save time
            a = 2 - mass_index
            b = 1 - mass_index
            m_max_a = mass_max**a
            m_min_a = mass_min**a
            m_max_b = mass_max**b
            m_min_b = mass_min**b

            num = (m_max_a - m_min_a)/a
            den = (m_max_b - m_min_b)/b
            m_mean = num/den

        # Convert mean mass to mean diameter using the formula for spherical grains
        D_mean = (6*m_mean/(math.pi*const.rho_grain))**(1/3)
        # print(f"Mean mass (kg): {m_mean:.4g}")
        # print(f"Mean diameter (µm): { D_mean*1e6:.4g}")

        # The gamma function value for 5/3, used in the gamma distribution
        gamma_5_3 = 0.90274529295093375313996375552960671484470367431640625  # gamma(5/3)
        s = (D_mean*gamma_5_3)**3

        # Compute the grain diameter and convert it to mass
        grain_diameter = (6*mass_bins/(math.pi*const.rho_grain))**(1/3)

        # Compute the number of grains in the bin for diameter distribution
        n_D = (3*grain_diameter **2/s)*np.exp(-grain_diameter **3/s)

        # Compute the derivative of the diameter with respect to mass
        dD_dm = (1/3)*(6/(math.pi*const.rho_grain))**(1/3)*mass_bins**(-2/3)

        # Compute the number of grains in the bin for unit mass distribution
        n_m_raw = n_D*np.abs(dD_dm)

        # Compute the mass per bin from the unit mass distribution
        mass_per_bin_raw = n_m_raw*bin_widths*mass_bins

        # Scale the number of grains in the bin to match the eroded mass
        scaling = eroded_mass/np.sum(mass_per_bin_raw)
        n_m_scaled = n_m_raw*scaling


    # Use the power-law mass distribution by default
    else:
        # Compute the number of the largest grains
        if mass_index == 2:
            n0 = eroded_mass/(mass_max*k)
        else:
            n0 = abs((eroded_mass/mass_max)*(1 - mass_bin_coeff**(2 - mass_index))/(1 - mass_bin_coeff**((2 - mass_index)*k)))


    # Go though every mass bin
    frag_children = []
    leftover_mass = 0
    for i in range(0, k):

        # Gamma size distribution (droplets)
        if mass_model == 'gamma':

            # Extract the mass of the grain in the bin
            m_grain = mass_bins[i]

            # Compute the number of grains in the bin
            n_grains_bin = n_m_scaled[i]*bin_widths[i]

        # Power-law mass distribution
        else:
            # Compute the mass of all grains in the bin (per grain)
            m_grain = mass_max*mass_bin_coeff**i

            # Compute the number of grains in the bin
            n_grains_bin = n0*(mass_max/m_grain)**(mass_index - 1)

        # Keep the fraction of a grain in the bin for the next call of an eroding fragment, as the eroded mass
        #   of one time step can be smaller than one grain
        if bin_counts is not None:
            n_grains_bin += bin_counts[i]
            n_grains_bin_round = int(math.floor(n_grains_bin))
            bin_counts[i] = n_grains_bin - n_grains_bin_round

        # Otherwise move the fraction of a grain to the next smaller bin
        else:
            n_grains_bin += leftover_mass/m_grain
            n_grains_bin_round = int(math.floor(n_grains_bin))
            leftover_mass = (n_grains_bin - n_grains_bin_round)*m_grain

        # If there are any grains to erode, erode them
        if n_grains_bin_round > 0:
            frag_children.append(spawnGrains(const, frag_parent, m_grain, n_grains_bin_round, \
                keep_eroding=keep_eroding, disruption=disruption))


    return frag_children, const



def spawnGrains(const, frag_parent, m_grain, n_grains, keep_eroding=False, disruption=False):
    """ Make a daughter fragment of the parent, which stands for a number of grains of the same mass.

    Arguments:
        const: [object] Constants instance.
        frag_parent: [object] Fragment instance, the parent fragment.
        m_grain: [float] Mass of one grain (kg).
        n_grains: [float] Number of grains the daughter stands for, which can be a fraction.

    Keyword arguments:
        keep_eroding: [bool] Whether the daughter fragment should keep eroding.
        disruption: [bool] Indicates that the disruption occurred, uses a separate erosion parameter for
            disrupted daughter fragments.

    Return:
        frag_child: [object] Fragment instance, the daughter fragment.
    """

    # Init the new fragment with params of the parent
    frag_child = frag_parent.spawn_child()

    # Assign the number of grains this fragment stands for (make sure to preserve the previous value
    #   if erosion is done for more fragments)
    frag_child.n_grains *= n_grains

    # Assign the grain mass
    frag_child.m = m_grain
    frag_child.m_init = m_grain

    frag_child.active = True
    frag_child.main = False
    frag_child.disruption_enabled = False

    # Indicate that the fragment is a grain
    if (not keep_eroding) and (not disruption):
        frag_child.grain = True

    # Set the erosion coefficient value (disable in grain, only larger fragments)
    if keep_eroding:
        frag_child.erosion_enabled = True

        # If the disruption occurred, use a different erosion coefficient for daughter fragments
        if disruption:
            frag_child.erosion_coeff = const.disruption_erosion_coeff
            frag_child.disruption_child = True
        else:
            frag_child.erosion_coeff = getErosionCoeff(const, frag_parent.h)

    else:
        # Compute the grain density and shape-density coeff
        frag_child.rho = const.rho_grain
        frag_child.updateShapeDensityCoeff()

        frag_child.erosion_enabled = False
        frag_child.erosion_coeff = 0


    # Give every fragment a unique ID
    frag_child.id = const.total_fragments
    const.total_fragments += 1

    # Where the grains are released and by which fragment, kept with the records of the run (e.g. for the lateral
    #   separation of every grain from the fragment it comes from, PlanetEntryClusters): the time, length along
    #   the path and height of the release, the mass and density of one grain then, whether the parent is the main
    #   fragment, its complex_id and, for a new fragment of an F or EF entry, which of them it is (serial), and its
    #   mass and density
    if recordsOn(const):
        frag_child.birth = {'time': const.total_time, 'length': frag_parent.length, 'height': frag_parent.h,
            'mass': m_grain, 'rho': frag_child.rho, 'parent_main': bool(frag_parent.main),
            'parent_complex_id': frag_parent.complex_id, 'parent_serial': getattr(frag_parent, 'serial', None),
            'parent_mass': frag_parent.m, 'parent_rho': frag_parent.rho}


    return frag_child



def erosionBinParams(const, frag):
    """ Return the parameters which set the mass bins of the grains an eroding fragment releases. """

    return (frag.erosion_mass_index, frag.erosion_mass_min, frag.erosion_mass_max, \
        const.erosion_grain_distribution, const.erosion_bins_per_10mass)



def erodeIntoGrains(const, frag, eroded_mass):
    """ Erode the given mass of a fragment into grains. Each mass bin of the fragment gathers fractions of a
        grain over the time steps and releases a grain once it has a whole one, so that the distribution of
        the grains does not depend on the time step.

    Arguments:
        const: [object] Constants instance.
        frag: [object] Fragment instance, the eroding fragment.
        eroded_mass: [float] Eroded mass (kg).

    Return:
        frag_children: [list] Released grains.
    """

    frag_children = []

    # Release what is left in the bins if the bins have changed, e.g. with a new mass index
    if (frag.erosion_bin_counts is not None) and (frag.erosion_bin_params != erosionBinParams(const, frag)):
        frag_children += releaseGrainRemainder(const, frag)

    # Start the bins of the fragment
    if frag.erosion_bin_counts is None:
        frag.erosion_bin_params = erosionBinParams(const, frag)
        n_bins = int(1 + math.log10(frag.erosion_mass_min/frag.erosion_mass_max) \
            /math.log10(10**(-1.0/const.erosion_bins_per_10mass)))
        frag.erosion_bin_counts = [0.0]*n_bins

    grain_children, const = generateFragments(const, frag, eroded_mass, frag.erosion_mass_index, \
        frag.erosion_mass_min, frag.erosion_mass_max, keep_eroding=False, \
        mass_model=const.erosion_grain_distribution, bin_counts=frag.erosion_bin_counts)

    return frag_children + grain_children



def releaseGrainRemainder(const, frag):
    """ Release the fractions of a grain left in the mass bins of an eroding fragment as whole grains, so that
        all of the eroded mass is released. The fraction of a grain in a bin is moved to the next smaller bin,
        going from the largest grains to the smallest, and the grains are counted for all of the fragments
        the eroding fragment stands for. What is left after the smallest bin, less than one smallest grain,
        is released as a daughter which stands for a fraction of the smallest grain.

    Arguments:
        const: [object] Constants instance.
        frag: [object] Fragment instance, the eroding fragment.

    Return:
        frag_children: [list] Released grains.
    """

    frag_children = []

    if frag.erosion_bin_counts is not None:

        _, _, mass_max, _, bins_per_10mass = frag.erosion_bin_params
        mass_bin_coeff = 10**(-1.0/bins_per_10mass)

        leftover_mass = 0.0
        for i, n_grains in enumerate(frag.erosion_bin_counts):

            # Count the grains in the bin for all of the fragments, with the mass moved from the larger bin
            m_grain = mass_max*mass_bin_coeff**i
            n_grains_bin = frag.n_grains*n_grains + leftover_mass/m_grain

            # Move the fraction of a grain to the next smaller bin
            n_grains_bin_round = int(math.floor(n_grains_bin))
            leftover_mass = (n_grains_bin - n_grains_bin_round)*m_grain

            # Release the whole grains, which are already counted for all of the fragments
            if n_grains_bin_round > 0:
                frag_child = spawnGrains(const, frag, m_grain, 1)
                frag_child.n_grains = n_grains_bin_round
                frag_children.append(frag_child)

        # Release the mass left after the smallest bin as a fraction of the smallest grain
        if leftover_mass > 0:
            frag_child = spawnGrains(const, frag, m_grain, 1)
            frag_child.n_grains = leftover_mass/m_grain
            frag_children.append(frag_child)

        frag.erosion_bin_counts = None
        frag.erosion_bin_params = None


    return frag_children


def getErosionCoeff(const, h):
    """ Return the erosion coeff for the given height. """

    # Return the changed erosion coefficient
    if const.erosion_height_change >= h:
        return const.erosion_coeff_change

    # Return the starting erosion coeff
    elif const.erosion_height_start >= h:
        return const.erosion_coeff

    # If the height is above the erosion start height, return 0
    else:
        return 0


def usesAtmDensityTable(const):
    """ Check whether the simulation takes the atmosphere density from the table of the constants, which it
        does if the density model is 'table' and the table is given. Constants without the model are legacy
        ones and use the polynomial.

    Arguments:
        const: [Constants object] Simulation constants.

    Return:
        [bool] True if the table is used.
    """

    return (getattr(const, 'atm_density_model', 'polynomial') == 'table') \
        and (getattr(const, 'atm_table_ht', None) is not None)



def atmDensity(ht, const):
    """ Compute the atmosphere density from the tabulated profile of the constants if they use it, or from
        the density polynomial otherwise (see usesAtmDensityTable()).

    Arguments:
        ht: [float] Height (m).
        const: [Constants object] Simulation constants.

    Return:
        [float] Atmosphere density (kg/m^3).
    """

    if not usesAtmDensityTable(const):
        return atmDensityPoly(ht, const.dens_co)

    return atmDensityTable(ht, *atmDensityTableArrays(const))



def atmDensityDescription(const):
    """ Describe the atmosphere density model of the constants for the terminal.

    Arguments:
        const: [Constants object] Simulation constants.

    Return:
        [str] Description of the model, with its inputs for a table.
    """

    if not usesAtmDensityTable(const):
        return "Atmosphere density: legacy 6th degree polynomial, inaccurate by up to tens of percent at " \
            "80 to 120 km"

    info = getattr(const, 'atm_density_info', None)
    if not info:
        return "Atmosphere density: table of {:d} points, {:.1f} to {:.1f} km".format( \
            len(const.atm_table_ht), const.atm_table_ht[0]/1000, const.atm_table_ht[-1]/1000)

    return "Atmosphere density: {:s} table, {:.1f} to {:.1f} km every {:.0f} m, lat {:.4f} deg, " \
        "lon {:.4f} deg, JD {:.6f}, F10.7 {:g}, F10.7A {:g}, Ap {:g} ({:s} space weather)".format( \
        info['model'], info['ht_min']/1000, info['ht_max']/1000, info['step'], info['lat'], info['lon'], \
        info['jd'], info['f107'], info['f107a'], info['ap'], info.get('space_weather', 'constant'))



def atmDensityTableArrays(const):
    """ Convert the atmosphere density table of the constants to the contiguous arrays of the Cython
        interpolator (MetSimErosionCyTools.atmDensityTable()).

    Arguments:
        const: [Constants object] Simulation constants.

    Return:
        (table_ht, table_log10_rho): [tuple] Arrays of the heights (m) and log10 of the densities, or None if
            the constants do not use the table.
    """

    if not usesAtmDensityTable(const):
        return None

    return np.ascontiguousarray(const.atm_table_ht, dtype=np.float64), \
        np.ascontiguousarray(const.atm_table_log10_rho, dtype=np.float64)



def atmDensityTableCy(const):
    """ Make the Cython density table of the constants for the simulation loop (AtmDensityTableCy).

    Arguments:
        const: [Constants object] Simulation constants.

    Return:
        [AtmDensityTableCy object] Density table, or None if the constants do not use the table.
    """

    atm_table = atmDensityTableArrays(const)
    if atm_table is None:
        return None

    return AtmDensityTableCy(*atm_table)


def prepareAtmDensityTable(const):
    """ Check the atmosphere density model and the tabulated profile of the constants, if any, and store the
        table as lists of floats, which can be saved to JSON. Constants without a table get the 'polynomial'
        model, which they run on.

    Arguments:
        const: [Constants object] Simulation constants, changed in place.

    Return:
        None
    """

    atm_density_model = getattr(const, 'atm_density_model', 'polynomial')
    if atm_density_model not in ('table', 'polynomial'):
        raise ValueError("atm_density_model must be 'table' or 'polynomial', not {:s}".format( \
            repr(atm_density_model)))

    # Record the polynomial as the model of constants without a table, which run on it
    if getattr(const, 'atm_table_ht', None) is None:
        const.atm_density_model = 'polynomial'

    if not usesAtmDensityTable(const):
        return

    if getattr(const, 'atm_table_log10_rho', None) is None:
        raise ValueError("atm_table_ht is given without atm_table_log10_rho")

    table_ht = [float(ht) for ht in const.atm_table_ht]
    table_log10_rho = [float(lr) for lr in const.atm_table_log10_rho]

    if not (np.all(np.isfinite(table_ht)) and np.all(np.isfinite(table_log10_rho))):
        raise ValueError("The atmosphere density table has non-finite values")

    if len(table_ht) < 2:
        raise ValueError("The atmosphere density table needs at least 2 points, got {:d}".format( \
            len(table_ht)))

    if len(table_ht) != len(table_log10_rho):
        raise ValueError("atm_table_ht and atm_table_log10_rho have different lengths ({:d} vs {:d})" \
            "".format(len(table_ht), len(table_log10_rho)))

    if any(ht_next <= ht_prev for ht_prev, ht_next in zip(table_ht[:-1], table_ht[1:])):
        raise ValueError("atm_table_ht must be strictly ascending")

    const.atm_table_ht = table_ht
    const.atm_table_log10_rho = table_log10_rho


def erosionBinMass(frag):
    """ Compute the mass which an eroding fragment has eroded into its mass bins but not released as grains
        yet, for all of the grains the fragment stands for.

    Arguments:
        frag: [object] Fragment instance.

    Return:
        [float] Mass in the mass bins (kg).
    """

    if frag.erosion_bin_counts is None:
        return 0.0

    _, _, mass_max, _, bins_per_10mass = frag.erosion_bin_params
    mass_bin_coeff = 10**(-1.0/bins_per_10mass)

    bin_mass = sum([n_grains*mass_max*mass_bin_coeff**i for i, n_grains \
        in enumerate(frag.erosion_bin_counts)])


    return frag.n_grains*bin_mass



def killFragment(const, frag, release_grains=True):
    """ Deactivate the given fragment and keep track of the stats.

    Arguments:
        const: [object] Constants instance.
        frag: [object] Fragment instance.

    Keyword arguments:
        release_grains: [bool] Release the fractions of grains left in the mass bins of the fragment. True by
            default. If False, they are dropped with the fragment.

    Return:
        frag_children: [list] Grains released from what the fragment eroded but did not release yet.
    """

    # A fragment which is already deactivated, e.g. a disrupted one, is not counted again
    if not frag.active:
        return []

    frag.active = False
    const.n_active -= 1

    # Set the height when the main fragment was exhausted
    if frag.main:
        const.main_mass_exhaustion_ht = frag.h

    # Release the fractions of grains left in the mass bins
    if release_grains:
        frag_children = releaseGrainRemainder(const, frag)
        const.n_active += len(frag_children)

    else:
        frag_children = []
        frag.erosion_bin_counts = None
        frag.erosion_bin_params = None


    return frag_children



def localZenithAngle(const, length, velocity=None, v_grav_drop=0.0):
    """ Compute the local zenith angle of the direction of motion at the given length along the path.

    The path is the straight line of heightCurvature(), along which the local zenith angle grows as the meteoroid
    descends, and goes past 90 deg after the perigee of a grazing path (the angle of the gravity terms of the
    fragment loop). The drop across the path due to gravity, at the speed v_grav_drop towards the ground, turns
    the motion down by atan(v_grav_drop/velocity).

    Arguments:
        const: [Constants object] Simulation constants.
        length: [float] Length along the path from the beginning of the simulation (m).

    Keyword arguments:
        velocity: [float] Speed along the path (m/s). None by default, to give the angle of the path itself.
        v_grav_drop: [float] Speed of the drop across the path (m/s). 0 by default.

    Return:
        [float] Local zenith angle (radians).
    """

    r_start = const.r_earth + const.h_init
    r_cos_zc = r_start*math.cos(const.zenith_angle)

    # Distance of the point on the path from the centre of the planet
    r_path = math.sqrt(r_start**2 - 2*length*r_cos_zc + length**2)

    zenith = math.acos(min(1.0, max(-1.0, (r_cos_zc - length)/r_path)))

    if velocity:
        zenith -= math.atan2(v_grav_drop, velocity)

    return zenith



def recordsOn(const):
    """ Whether the run keeps records of its fragments (const.record_terminated or const.record_heights). """

    return bool(getattr(const, 'record_terminated', False)) or (getattr(const, 'record_heights', None) is not None)



def recordTerminatedFragment(const, frag, reason, time, mass_dropped):
    """ Record a fragment which is stopped with mass left in const.terminated_fragments (see
        Constants.record_terminated).

    Arguments:
        const: [Constants object] Simulation constants.
        frag: [Fragment object] Fragment after its last time step.
        reason: [str] Why it is stopped, the first of: 'h_kill' (below h_kill, e.g. it hit the ground), 'v_kill'
            (too slow), 'escaped' (it left the atmosphere), 'lum' (negative luminosity) or 'len_kill'.
        time: [float] Time of the state (s).
        mass_dropped: [float] Mass of the grains which end with the fragment (kg): the grains in its erosion bins
            and the mass it eroded in its last step, which are not released when a fragment is stopped.

    Return:
        None
    """

    const.terminated_fragments.append({
        'reason': reason,
        'time': time,
        'id': frag.id,
        'main': frag.main,
        'grain': frag.grain,
        'complex_id': frag.complex_id,
        'serial': getattr(frag, 'serial', None),
        'n_grains': frag.n_grains,
        'mass': frag.m,
        'mass_total': frag.m*frag.n_grains,
        'mass_bins': mass_dropped,
        'rho': frag.rho,
        'velocity': frag.v,
        'v_grav_drop': frag.v_grav_drop,
        'zenith_angle_local': localZenithAngle(const, frag.length, frag.v, frag.v_grav_drop),
        'height': frag.h,
        'length': frag.length,
        'dyn_press': frag.dyn_press,
        'gamma': frag.gamma,
        'lowest_height_crossed': getattr(frag, 'lowest_height_crossed', None),
        'birth': getattr(frag, 'birth', None),
        })



def recordHeightCrossing(const, frag, ht, h_start, v_start, m_start, length_start):
    """ Record the state of a fragment at a height of const.record_heights which it crossed downwards in the time
        step, interpolated linearly between the states at the beginning and after the integration of the step.
        The mass is that of one grain the fragment stands for, mass_total that of all of them, and mass_bins that of
        the grains in its erosion bins. The fragment keeps the lowest height it crossed (lowest_height_crossed),
        which the fragments made from it later take over: if the ground were at a height the fragment crossed,
        they would not exist.

    Arguments:
        const: [Constants object] Simulation constants, before the time of the step is added.
        frag: [Fragment object] Fragment after the integration of the step.
        ht: [float] Crossed height (m).
        h_start, v_start, m_start, length_start: [float] Height (m), speed (m/s), mass (kg) and length along the
            path (m) at the beginning of the step.

    Return:
        None
    """

    frac = (h_start - ht)/(h_start - frag.h)
    length = length_start + frac*(frag.length - length_start)
    velocity = v_start + frac*(frag.v - v_start)

    mass = m_start + frac*(frag.m - m_start)

    lowest = getattr(frag, 'lowest_height_crossed', None)
    if (lowest is None) or (ht < lowest):
        frag.lowest_height_crossed = ht

    const.height_crossings.append({
        'height': ht,
        'time': const.total_time + frac*const.dt,
        'id': frag.id,
        'main': frag.main,
        'grain': frag.grain,
        'complex_id': frag.complex_id,
        'serial': getattr(frag, 'serial', None),
        'n_grains': frag.n_grains,
        'mass': mass,
        'mass_total': mass*frag.n_grains,
        'mass_bins': erosionBinMass(frag),
        'velocity': velocity,
        'length': length,
        'zenith_angle_local': localZenithAngle(const, length, velocity, frag.v_grav_drop),
        'rho': frag.rho,
        'birth': getattr(frag, 'birth', None),
        })



def depositionGrid(const):
    """ Make the grid of the record of the deposition (see Constants.deposition_bin): the index of the bin of its
        first element, and the ablated mass (kg), the energy given to the air (J) and the work of gravity (J) of
        every bin, from below h_kill (but not below the centre of the planet) to above the start height, by one time
        step of the initial speed and one bin. The fragment loop puts what falls outside into the end bins.

    Arguments:
        const: [Constants object] Simulation constants.

    Return:
        (k_first, deposition):
            - k_first: [int] Bin index floor(height/deposition_bin) of the first bin.
            - deposition: [ndarray] Mass (row 0), energy given to the air (row 1) and work of gravity (row 2) of the
                bins.
    """

    margin = const.v_init*const.dt + const.deposition_bin
    ht_bottom = max(const.h_kill, -const.r_earth) - margin
    k_first = int(math.floor(ht_bottom/const.deposition_bin))
    k_last = int(math.floor((const.h_init + margin)/const.deposition_bin))

    return k_first, np.zeros((3, k_last - k_first + 1))



def disruptFragment(const, frag):
    """ Disrupt a fragment whose dynamic pressure exceeds its strength into fragments and grains, and
        deactivate it.

    Arguments:
        const: [Constants object] Simulation constants.
        frag: [Fragment object] Fragment to disrupt.

    Return:
        frag_children_all: [list] Fragments and grains made by the disruption.
    """

    # Fragments and grains made by the disruption
    frag_children_all = []

    # Compute the mass that should be disrupted into fragments
    mass_frag_disruption = frag.m*(1 - const.disruption_mass_grain_ratio)

    fragments_total_mass = 0
    if mass_frag_disruption > 0:

        # Disrupt the meteoroid into fragments
        disruption_mass_min = const.disruption_mass_min_ratio*mass_frag_disruption
        disruption_mass_max = const.disruption_mass_max_ratio*mass_frag_disruption

        # Generate larger fragments, possibly assign them a separate erosion coefficient
        frag_children, const = generateFragments(const, frag, mass_frag_disruption, \
            const.disruption_mass_index, disruption_mass_min, disruption_mass_max, \
            keep_eroding=const.erosion_on, disruption=True, \
            mass_model=const.erosion_grain_distribution)

        frag_children_all += frag_children
        const.n_active += len(frag_children)

        # Compute the mass that went into fragments
        fragments_total_mass = sum([f.n_grains*f.m for f in frag_children])

        # Assign the height of disruption
        const.disruption_height = frag.h

        # Print the masses of the fragments made by the disruption
        print('Disrupting id', frag.id)
        print('Height: {:.3f} km'.format(const.disruption_height/1000))
        print('Disrupted mass: {:e}'.format(mass_frag_disruption))
        print('Mass distribution:')
        for f in frag_children:
            print('{:4d}: {:e} kg'.format(f.n_grains, f.m))
        print('Disrupted total mass: {:e}'.format(fragments_total_mass))

    # Disrupt a portion of the leftover mass into grains
    mass_grain_disruption = frag.m - fragments_total_mass
    if mass_grain_disruption > 0:
        grain_children, const = generateFragments(const, frag, mass_grain_disruption, \
            frag.erosion_mass_index, frag.erosion_mass_min, frag.erosion_mass_max, \
            keep_eroding=False, mass_model=const.erosion_grain_distribution)

        frag_children_all += grain_children
        const.n_active += len(grain_children)

    # Deactivate the disrupted fragment, which releases the grains it has not released yet
    frag.m = 0
    frag_children_all += killFragment(const, frag)


    return frag_children_all



# Quantities of the main fragment which can trigger a fragmentation entry instead of the height (see
#   applyFragmentationEntries)
TRIGGER_QUANTITIES = ('dyn_pressure', 'energy_per_area', 'energy_per_mass', 'density')



def fragmentedEntryIds(const):
    """ Find the fragmentation entries whose fragments are fragmented again by other entries.

    Arguments:
        const: [Constants object] Simulation constants.

    Return:
        [set] IDs of the entries whose name is the parent of another entry.
    """

    # Names of the fragments which the entries are applied to
    parent_names = set([getattr(frag_entry, 'parent', None) for frag_entry in const.fragmentation_entries])

    return set([frag_entry.id for frag_entry in const.fragmentation_entries \
        if (getattr(frag_entry, 'name', None) is not None) and (frag_entry.name in parent_names)])



def applyFragmentationEntries(const, frag, fragments, frag_children_all, dyn_press):
    """ Apply the fragmentation entries whose height the fragment has passed, or whose trigger it has reached.
        The entries without a parent are applied to the main fragment, and the entries with a parent to the
        fragments made by the entry of that name.

    An entry with a trigger_quantity is performed, whatever its height, on the first time step at which that
    quantity of the fragment reaches its trigger_value: 'dyn_pressure' (Pa, Gamma = 1, as stored in
    frag_entry.dyn_pressure), 'energy_per_area' (J/m^2) or 'energy_per_mass' (J/kg), the aerodynamic energy
    received since the beginning (Constants.main_energy_per_area and main_energy_per_mass for the main fragment,
    and the energy_per_area and energy_per_mass of a fragment which is fragmented again, which include the
    energy received by its parent before it was made), or 'density' (kg/m^3, the atmosphere density of the
    dynamic pressure). An entry whose value is never reached is never performed, e.g. an entry pinned to the
    dynamic pressure it had on Earth, on another planet. Every entry performed records the height and the four
    quantities when it was performed, of the first fragment it was applied to, so that a run can be triggered
    again by any of them; except by the dynamic pressure for an entry performed after the peak of the dynamic
    pressure, which the trigger performs as soon as the rising dynamic pressure reaches its value. The time of
    an entry (frag_entry.time) is the beginning of the time step in which it was performed, its height, speed
    and the quantities are those after the step.

    Arguments:
        const: [Constants object] Simulation constants.
        frag: [Fragment object] Main fragment, or a fragment made by an entry with a name.
        fragments: [list] Fragments at the beginning of the time step.
        frag_children_all: [list] Fragments made in this time step, to which the fragments made by the entries
            are added.
        dyn_press: [float] Dynamic pressure on the fragment in this time step (Pa).

    Return:
        None
    """

    # Get a list of complex fragmentations of the main fragment that are still to do
    if frag.main:
        frags_to_do = [frag_entry for frag_entry in const.fragmentation_entries if (not frag_entry.done) \
            and (getattr(frag_entry, 'parent', None) is None)]

    else:

        # Find the name of the entry which made the fragment
        frag_name = None
        for frag_entry in const.fragmentation_entries:
            if frag_entry.id == frag.complex_id:
                frag_name = frag_entry.name

        # Get a list of the entries of this fragment which were not applied to it yet
        entries_done = getattr(frag, 'entries_done', ())
        frags_to_do = [frag_entry for frag_entry in const.fragmentation_entries if (frag_name is not None) \
            and (getattr(frag_entry, 'parent', None) == frag_name) and (frag_entry.id not in entries_done)]

    if len(frags_to_do):

        # Quantities of the fragment which can trigger the entries
        trigger_values = {
            'dyn_pressure': dyn_press,
            'energy_per_area': const.main_energy_per_area,
            'energy_per_mass': const.main_energy_per_mass,
            'density': dyn_press/frag.v**2,
            }
        if not frag.main:
            trigger_values['energy_per_area'] = getattr(frag, 'energy_per_area', 0.0)
            trigger_values['energy_per_mass'] = getattr(frag, 'energy_per_mass', 0.0)

            # Highest dynamic pressure of the fragment since it was made, which tells whether an entry is performed
            #   after the peak of its dynamic pressure (PlanetEntry.entriesAfterDynPressurePeak)
            frag.dyn_press_peak = max(getattr(frag, 'dyn_press_peak', dyn_press), dyn_press)

        # Go through all fragmentations that needs to be performed
        for frag_entry in frags_to_do:

            # Run an entry with a trigger when the quantity of the fragment reaches its value
            trigger_quantity = getattr(frag_entry, 'trigger_quantity', None)
            if trigger_quantity is not None:

                if trigger_quantity not in trigger_values:
                    raise ValueError("Unknown trigger quantity {:s}, use one of {:s}".format(repr(trigger_quantity),
                        ', '.join(TRIGGER_QUANTITIES)))

                fragmentation_triggered = trigger_values[trigger_quantity] >= frag_entry.trigger_value

            # Otherwise, check if the height of the fragment is right to perform the operation.
            # Run if:
            # (a) If the fireball is going down and the fragmentation is for the downward direction
            # (b) If the fireball is going up and the fragmentation is for the upward direction
            #     And the fireball started going up
            else:
                fragmentation_triggered = ( (not frag_entry.upward_only) and (frag.h < frag_entry.height) ) \
                    or (
                        frag_entry.upward_only
                        and (frag.h > frag_entry.height)
                        and (frag.h > const.main_bottom_ht)
                        )

            if fragmentation_triggered:

                parent_initial_mass = frag.m

                # The new fragments of all the applications of an entry with a parent (one for every fragment of the
                #   parent) are numbered in turn
                first_serial = 0
                if recordsOn(const):
                    first_serial = sum([application['number'] for application in \
                        (getattr(frag_entry, 'applications', None) or [])])

                # Change parameters of all fragments
                if frag_entry.frag_type == "A":

                    for frag_tmp in (fragments + frag_children_all + [frag]):

                        # Update the ablation coefficient
                        if frag_entry.sigma is not None:
                            frag_tmp.sigma = frag_entry.sigma

                        # Update the drag coefficient
                        if frag_entry.gamma is not None:
                            frag_tmp.gamma = frag_entry.gamma
                            frag_tmp.updateShapeDensityCoeff()

                # Change the parameters of the main fragment
                if frag_entry.frag_type == "M":

                    if frag_entry.sigma is not None:
                        frag.sigma = frag_entry.sigma

                    # Update the drag coefficient
                    if frag_entry.gamma is not None:
                        frag.gamma = frag_entry.gamma
                        frag.updateShapeDensityCoeff()

                    # Keep the erosion coefficient of the entry, which the height no longer changes
                    if frag_entry.erosion_coeff is not None:
                        frag.erosion_coeff = frag_entry.erosion_coeff
                        frag.erosion_coeff_fixed = True

                    if frag_entry.mass_index is not None:
                        frag.erosion_mass_index = frag_entry.mass_index

                    if frag_entry.grain_mass_min is not None:
                        frag.erosion_mass_min = frag_entry.grain_mass_min

                    if frag_entry.grain_mass_max is not None:
                        frag.erosion_mass_max = frag_entry.grain_mass_max

                # Create a new single-body or eroding fragment
                if (frag_entry.frag_type == "F") or (frag_entry.frag_type == "EF"):

                    # Go through all new fragments
                    for frag_num in range(frag_entry.number):

                        # Mass of the new fragment
                        new_frag_mass = parent_initial_mass*(frag_entry.mass_percent/100.0)/frag_entry.number
                        frag_entry.mass = new_frag_mass*frag_entry.number

                        # Decrease the parent mass
                        frag.m -= new_frag_mass

                        # Create the new fragment
                        frag_new = frag.spawn_child()
                        frag_new.active = True
                        frag_new.main = False
                        frag_new.disruption_enabled = False

                        # Indicate that the fragments are born out of complex fragmentation
                        frag_new.complex = True

                        # Assign the complex fragmentation ID
                        frag_new.complex_id = frag_entry.id

                        # A fragment which is fragmented again starts with the energy received by its parent,
                        #   which can trigger its entries
                        if getattr(frag_entry, 'name', None) is not None:
                            frag_new.energy_per_area = trigger_values['energy_per_area']
                            frag_new.energy_per_mass = trigger_values['energy_per_mass']
                            frag_new.dyn_press_peak = dyn_press

                        # Which of the new fragments of the entry it is (they share the ID of the parent), for the
                        #   grains it releases (see spawnGrains)
                        if recordsOn(const):
                            frag_new.serial = first_serial + frag_num

                        # Assign the mass to the new fragment
                        frag_new.m = new_frag_mass

                        # Assign possible new ablation coeff to this fragment
                        if frag_entry.sigma is not None:
                            frag_new.sigma = frag_entry.sigma

                        # Assign possible new drag coeff to this fragment
                        if frag_entry.gamma is not None:
                            frag_new.gamma = frag_entry.gamma
                            frag_new.updateShapeDensityCoeff()

                        # If the fragment is eroding, set erosion parameters
                        if frag_entry.frag_type == "EF":
                            frag_new.erosion_enabled = True

                            frag_new.erosion_coeff = frag_entry.erosion_coeff

                            frag_new.erosion_mass_index = frag_entry.mass_index
                            frag_new.erosion_mass_min = frag_entry.grain_mass_min
                            frag_new.erosion_mass_max = frag_entry.grain_mass_max

                        else:
                            # Disable erosion for single-body fragments
                            frag_new.erosion_enabled = False

                        # Add the new fragment to the list of children
                        frag_children_all.append(frag_new)
                        const.n_active += 1

                # Release dust
                if frag_entry.frag_type == "D":

                    # Compute the mass of the dust
                    dust_mass = frag.m*(frag_entry.mass_percent/100.0)
                    frag_entry.mass = dust_mass

                    # Subtract from the parent mass
                    frag.m -= dust_mass

                    # Create the new fragment
                    frag_new = frag.spawn_child()
                    frag_new.active = True
                    frag_new.main = False
                    frag_new.disruption_enabled = False

                    # Indicate that the fragments are born out of complex fragmentation
                    frag_new.complex = True

                    # Assign the complex fragmentation ID
                    frag_new.complex_id = frag_entry.id

                    # The fragment of the parent the dust comes from, for the grains it releases (see spawnGrains)
                    if recordsOn(const) and (getattr(frag_entry, 'parent', None) is not None):
                        frag_new.serial = first_serial

                    # Assign possible new drag coeff to the dust grains
                    if frag_entry.gamma is not None:
                        frag_new.gamma = frag_entry.gamma

                    # Generate dust grains
                    grain_children, const = generateFragments(const, frag_new, dust_mass, \
                        frag_entry.mass_index, frag_entry.grain_mass_min, frag_entry.grain_mass_max, \
                        keep_eroding=False, mass_model=const.erosion_grain_distribution)

                    # Add fragments to the list
                    frag_children_all += grain_children
                    const.n_active += len(grain_children)

                # Set physical conditions at the moment of fragmentation, of the first fragment the entry is
                #   applied to
                if not frag_entry.done:
                    frag_entry.time = const.total_time
                    frag_entry.dyn_pressure = dyn_press
                    frag_entry.velocity = frag.v
                    frag_entry.parent_mass = parent_initial_mass
                    frag_entry.fragmentation_height = frag.h
                    frag_entry.energy_per_area = trigger_values['energy_per_area']
                    frag_entry.energy_per_mass = trigger_values['energy_per_mass']
                    frag_entry.density = trigger_values['density']
                    frag_entry.dyn_pressure_peak = getattr(frag, 'dyn_press_peak', None)

                # Record every application of the entry, to the main fragment or to each fragment of the parent:
                #   where and when, the fragment it was applied to and its mass, the mass it took and the serials of
                #   the fragments it made (see PlanetEntryClusters.entryEvents)
                if recordsOn(const):
                    if not getattr(frag_entry, 'applications', None):
                        frag_entry.applications = []
                    frag_entry.applications.append({'time': const.total_time, 'length': frag.length, 'height': frag.h,
                        'velocity': frag.v, 'density': trigger_values['density'], 'dyn_pressure': dyn_press,
                        'parent_main': bool(frag.main), 'parent_complex_id': frag.complex_id,
                        'parent_serial': getattr(frag, 'serial', None), 'parent_mass': parent_initial_mass,
                        'mass': parent_initial_mass - frag.m, 'first_serial': first_serial,
                        'number': {'F': frag_entry.number, 'EF': frag_entry.number, 'D': 1}.get(frag_entry.frag_type,
                            0)})

                # Set the fragmentation as finished
                frag_entry.done = True

                # Keep the entries which were applied to a fragment other than the main one
                if not frag.main:
                    entries_done += (frag_entry.id,)
                    frag.entries_done = entries_done



def computeWake(const, fragments, leading_frag_length, leading_frag_height, compute_wake, \
    wake_heights_queue):
    """ Compute the wake of the active fragments around the leading fragment, at every time step or when the
        leading fragment passes one of the given heights.

    Arguments:
        const: [Constants object] Simulation constants.
        fragments: [list] Fragments.
        leading_frag_length: [float] Length of the leading fragment (m), None if no fragment is active.
        leading_frag_height: [float] Height of the leading fragment (m), None if no fragment is active.
        compute_wake: [bool] Compute the wake at every time step.
        wake_heights_queue: [list] Heights at which the wake is computed, descending (m). The heights the
            leading fragment has passed are removed from it. None to use compute_wake.

    Return:
        wake: [Wake object] The wake, None if it is not computed in this time step.
    """

    # If the specific wake heights are given, check if the current height is below the next wake height
    if (wake_heights_queue is not None) and (leading_frag_height is not None):

        # If there are any heights left in the queue
        if len(wake_heights_queue):

            # If the current height is below the next wake height, compute the wake
            if leading_frag_height <= wake_heights_queue[0]:
                compute_wake = True

                # Pop all heights that are above the current height (including the one we just passed)
                while len(wake_heights_queue) and (leading_frag_height <= wake_heights_queue[0]):
                    wake_heights_queue.pop(0)

            else:
                compute_wake = False

        else:
            compute_wake = False


    # Compute the wake at this time step
    if compute_wake and (leading_frag_length is not None):

        # Evaluate the Gaussian from +3 sigma in front of the leading fragment to behind
        front_len = leading_frag_length + 3*const.wake_psf[0]
        back_len = leading_frag_length - const.wake_extension

        ### Compute the wake as convoluted luminosities with the PSF ###

        length_array = np.linspace(back_len, front_len, 500) - leading_frag_length

        frag_list = []

        for frag in fragments:

            # Take only those lengths inside the wake window
            if frag.active:
                if (frag.length > back_len) and (frag.length < front_len):
                    frag_list.append(frag.spawn_child())

        # Store evaluated wake
        wake = Wake(const, frag_list, leading_frag_length, length_array)

        ### ###

    else:
        wake = None


    return wake



def ablateAll(fragments, const, compute_wake=False, wake_heights_queue=None, atm_table=None):
    """ Perform single body ablation of all fragments using the 4th order Runge-Kutta method. 

    Arguments:
        fragments: [list] A list of Fragment instances.
        const: [object] Constants instance.

    Keyword arguments:
        compute_wake: [bool] If True, the wake profile will be computed. False by default.
        wake_heights_queue: [list] A list of heights at which the wake should be computed. None by default.
        atm_table: [AtmDensityTableCy object] Atmosphere density table from atmDensityTableCy(), to avoid
            converting the table on every time step. None by default, in which case it is made from the
            constants.

    Return:
        (fragments, const, luminosity_total, luminosity_main, luminosity_eroded, electron_density_total,
            tau_total, tau_main, tau_eroded, brightest_height, brightest_length, brightest_vel,
            leading_frag_height, leading_frag_length, leading_frag_vel, leading_frag_dyn_press,
            mass_total_active, main_mass, main_height, main_length, main_vel, main_dyn_press, wake):
            - fragments: [list] Fragments after the step, with the new ones and without the dead grains.
            - const: [Constants object] Simulation constants, with the time of the step added.
            - luminosity_total: [float] Luminosity of all fragments (W).
            - luminosity_main: [float] Luminosity of the main fragment (W).
            - luminosity_eroded: [float] Luminosity of the eroded and disrupted fragments (W).
            - electron_density_total: [float] Electron line density of all fragments (1/m).
            - tau_total: [float] Luminous efficiency of all fragments, weighted by their luminosity.
            - tau_main: [float] Luminous efficiency of the main fragment.
            - tau_eroded: [float] Luminous efficiency of the eroded and disrupted fragments, weighted by their
                luminosity.
            - brightest_height: [float] Height of the brightest fragment (m).
            - brightest_length: [float] Length of the brightest fragment along the path (m).
            - brightest_vel: [float] Velocity of the brightest fragment (m/s).
            - leading_frag_height: [float] Height of the leading fragment, the front-most of the fragments
                which stand for at least one whole grain, or of all fragments if none does (m), None if no
                fragment was active.
            - leading_frag_length: [float] Length of the leading fragment along the path (m), None if no
                fragment was active.
            - leading_frag_vel: [float] Velocity of the leading fragment (m/s), None if no fragment was
                active.
            - leading_frag_dyn_press: [float] Dynamic pressure on the leading fragment (Pa), None if no
                fragment was active.
            - mass_total_active: [float] Mass of all active fragments, also in their mass bins (kg).
            - main_mass: [float] Mass of the main fragment (kg).
            - main_height: [float] Height of the main fragment (m).
            - main_length: [float] Length of the main fragment along the path (m).
            - main_vel: [float] Velocity of the main fragment (m/s).
            - main_dyn_press: [float] Dynamic pressure on the main fragment (Pa).
            - wake: [Wake object] The wake, None if it was not computed in this step.

    Note:
        const.dt is fixed for every fragment, including grains. A small grain deep in the atmosphere whose
        mass or speed changes within a fraction of a step is integrated in substeps (see ablationStepRK4).

        The loop over the fragments is ablateAllCy() in MetSimErosionCyTools.pyx. It calls the functions of
        this module for the rare events: the erosion into grains, the disruption, the fragmentation entries,
        the end of a fragment and the wake.
    """

    # Take the atmosphere density table once, not for every fragment
    if atm_table is None:
        atm_table = atmDensityTableCy(const)

    # Take the density polynomial as a contiguous array of its 7 coefficients, used without the table
    if atm_table is None:
        dens_co = np.ascontiguousarray(const.dens_co, dtype=np.float64)
        if len(dens_co) != 7:
            raise ValueError("The density polynomial needs 7 coefficients, got {:d}".format(len(dens_co)))

    else:
        dens_co = np.zeros(7)

    # Ablate all fragments over the step in the loop in Cython, which takes the functions of the rare events
    #   from this module
    return ablateAllCy(fragments, const, compute_wake, wake_heights_queue, atm_table, dens_co, \
        sys.modules[__name__])



def runSimulation(const, compute_wake=False):
    """ Run the ablation simulation. """

    # Ensure that the grain mass min is smaller than the grain mass max
    if const.erosion_mass_min > const.erosion_mass_max:
        const.erosion_mass_min, const.erosion_mass_max = const.erosion_mass_max, const.erosion_mass_min

    # Check the atmosphere density table, and convert it once to the arrays of the Cython interpolator
    prepareAtmDensityTable(const)
    atm_table = atmDensityTableCy(const)

    ###


    if const.fragmentation_on:

        # Assign unique IDs to complex fragmentation entries
        for i, frag_entry in enumerate(const.fragmentation_entries):
            frag_entry.id = i

            # Reset output parameters for every fragmentation entry
            frag_entry.resetOutputParameters()

            # Perform every fragmentation again, as the entries keep their status from the previous run
            frag_entry.done = False

            # Clear the conditions of the fragmentation of the previous run, which an entry not performed in this
            #   one (e.g. one whose trigger is not reached) would keep
            for name in ('time', 'dyn_pressure', 'velocity', 'parent_mass', 'mass', 'final_mass', \
                'fragmentation_height', 'energy_per_area', 'energy_per_mass', 'density', 'dyn_pressure_peak', \
                'applications'):
                setattr(frag_entry, name, None)


    # Check the triggers of the fragmentation entries before the run
    for frag_entry in const.fragmentation_entries:
        trigger_quantity = getattr(frag_entry, 'trigger_quantity', None)
        if trigger_quantity is not None:

            if trigger_quantity not in TRIGGER_QUANTITIES:
                raise ValueError("Unknown trigger quantity {:s}, use one of {:s}".format(repr(trigger_quantity), \
                    ', '.join(TRIGGER_QUANTITIES)))

            if not isinstance(getattr(frag_entry, 'trigger_value', None), numbers.Real):
                raise ValueError("The fragmentation entry triggered by {:s} has no trigger_value".format( \
                    trigger_quantity))

    # Record the crossings of the heights from the highest down, so that a step which crosses several records
    #   them in time order
    if getattr(const, 'record_heights', None) is not None:
        const.record_heights = sorted([float(ht) for ht in np.atleast_1d(const.record_heights)], reverse=True)

    # Reset the energy received by the main fragment and the records of the run
    const.main_energy_per_area = 0.0
    const.main_energy_per_mass = 0.0
    const.terminated_fragments = []
    const.height_crossings = []
    const.deposition_mass = {}
    const.deposition_energy = {}
    const.deposition_gravity_work = {}

    # Make the grid of the record of the deposition, which the fragment loop fills
    if getattr(const, 'deposition_bin', None):
        const.deposition_grid = depositionGrid(const)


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



    # Reset simulation parameters
    const.total_time = 0
    const.n_active = 1
    const.total_fragments = 1
    const.main_bottom_ht = const.h_init


    ###



    # Check that the grain density is larger than the bulk density, and if not, set the grain density
    #   to be the same as the bulk density
    if const.rho > const.rho_grain:
        const.rho_grain = const.rho


    # If the wake heights are given, sort them by height descending
    wake_heights_queue = None
    if (const.wake_heights is not None) and compute_wake:
        wake_heights_queue = sorted(const.wake_heights, reverse=True)


    # Run the simulation until all fragments stop ablating
    results_list = []
    wake_results = []
    while const.n_active > 0:

        # Ablate the fragments
        fragments, const, luminosity_total, luminosity_main, luminosity_eroded, electron_density_total, \
            tau_total, tau_main, tau_eroded, brightest_height, brightest_length, brightest_vel, \
            leading_frag_height, leading_frag_length, leading_frag_vel, leading_frag_dyn_press, \
            mass_total_active, main_mass, main_height, main_length, main_vel, main_dyn_press, \
            wake = ablateAll(fragments, const, compute_wake=compute_wake, \
            wake_heights_queue=wake_heights_queue, atm_table=atm_table)
        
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



    # Find the main fragment and return it with results
    frag_main = None
    for frag in fragments:
        if frag.main:
            frag_main = frag
            break


    # Keep the bins of the record of the deposition which have a deposition, by bin index
    if getattr(const, 'deposition_grid', None) is not None:

        k_first, deposition = const.deposition_grid
        for i in np.nonzero(np.any(deposition != 0, axis=0))[0]:
            const.deposition_mass[k_first + int(i)] = float(deposition[0, i])
            const.deposition_energy[k_first + int(i)] = float(deposition[1, i])
            const.deposition_gravity_work[k_first + int(i)] = float(deposition[2, i])

        const.deposition_grid = None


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


def energyReceivedBeforeErosion(const, lam=1.0):
    """ Compute the energy the meteoroid receive prior to erosion, assuming no major mass loss occurred.
    
    Arguments:
        const: [Constants]

    Keyword arguments:
        lam: [float] Heat transfter coeff. 1.0 by default.

    Return:
        (es, ev):
            - es: [float] Energy received per unit cross-section (J/m^2)
            - ev: [float] Energy received per unit mass (J/kg).

    """

    # Integrate atmosphere density from the beginning of simulation to beginning of erosion, exactly with the
    #   table
    prepareAtmDensityTable(const)
    if usesAtmDensityTable(const):
        dens_integ = float(atmColumnTable(const.erosion_height_start, const.h_init, const.atm_table_ht, \
            const.atm_table_log10_rho))

    else:
        dens_integ = scipy.integrate.quad(atmDensityPoly, const.erosion_height_start, const.h_init, \
            args=(const.dens_co,))[0]

    # Compute the energy per unit cross-section
    es = 1/2*lam*(const.v_init**2)*dens_integ/np.cos(const.zenith_angle)

    # Compute initial shape-density coefficient
    k = const.gamma*const.shape_factor*const.rho**(-2/3.0)

    # Compute the energy per unit mass
    ev = es*k/(const.gamma*const.m_init**(1/3.0))

    return es, ev


if __name__ == "__main__":

    import argparse

    import matplotlib.pyplot as plt


    from wmpl.Utils.AtmosphereDensity import fitAtmPoly, getAtmDensityTable, addAtmosphereArguments, \
        setAtmosphere
    from wmpl.Utils.TrajConversions import date2JD


    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Run the ablation simulation using the meteoroid " \
        "parameters hardcoded in this file.")

    # Add the atmosphere model options
    addAtmosphereArguments(arg_parser)

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    # Apply the atmosphere model options
    setAtmosphere(cml_args)

    #########################


    # Show wake
    show_wake = False


    # Init the constants
    const = Constants()

    # Fit atmosphere density polynomial for the given location and time on Earth, and the range of simulation 
    # heights
    const.dens_co = fitAtmPoly(
        np.radians(45.3), # lat +N
        np.radians(18.1), # lon +E
         70000, # height_min in m
        180000, # height_max in m (this needs to be the same as the beginning of simulation)
        date2JD(2020, 4, 20, 16, 15, 0) # Julian date
        )

    # Tabulate the atmosphere density for the same location, time and heights
    const.atm_table_ht, const.atm_table_log10_rho = getAtmDensityTable(np.radians(45.3), np.radians(18.1), \
        70000, 180000, date2JD(2020, 4, 20, 16, 15, 0))


    ### Set some physical parameters of the meteoroid ###

    # Set the power of a zero magnitude meteor for silicon sensors (W)
    const.P_0m = 1210

    # Initial mass (kg)
    const.m_init = 1e-5

    # Bulk density (kg/m^3)
    const.rho = 300

    # Grain density (kg/m^3)
    const.rho_grain = 3000

    # Initial velocity (m/s)
    const.v_init = 45000

    # Ablation coefficient (kg/MJ or s^2/km^2)
    const.sigma = 0.023/1e6

    # Zenith angle = 90 - elevation angle
    const.zenith_angle = math.radians(45)

    # Grain bulk density (kg/m^3) - used for erosion, 3000 is used for faint meteors and 3500 for fireballs
    const.rho_grain = 3000

    # Luminous efficiency type (5 for faint meteors, 7 for fireballs)
    const.lum_eff_type = 5



    # Toggle erosion on/off
    const.erosion_on = True

    # Bins per order of magnitude mass (2 is enough for firebals and a large range of masses, 
    # 5 for fainter meteors)
    const.erosion_bins_per_10mass = 5
    
    # Height at which the erosion starts (meters)
    const.erosion_height_start = 102000

    # Erosion coefficient (kg/MJ or s^2/km^2)
    const.erosion_coeff = 0.33/1e6

   
    # Height at which the erosion coefficient changes - for no change is should be below the end height 
    # (meters)
    const.erosion_height_change = 0


    # Grain mass distribution index
    const.erosion_mass_index = 2.0

    # Mass range for grains (kg)
    const.erosion_mass_min = 1.0e-11
    const.erosion_mass_max = 5.0e-10

    # Disable disruption
    const.disruption_on = False

    ### ###



    # Run the ablation simulation
    frag_main, results_list, wake_results = runSimulation(const, compute_wake=show_wake)



    ### ANALYZE RESULTS ###


    # System limiting magnitude (used for plotting the wake)
    lim_mag = 6.0

    # Unpack the results
    results_list = np.array(results_list).astype(np.float64)
    time_arr, luminosity_arr, luminosity_main_arr, luminosity_eroded_arr, electron_density_total_arr, \
        tau_total_arr, tau_main_arr, tau_eroded_arr, brightest_height_arr, brightest_length_arr, \
        brightest_vel_arr, leading_frag_height_arr, leading_frag_length_arr, leading_frag_vel_arr, \
        leading_frag_dyn_press_arr, mass_total_active_arr, main_mass_arr, main_height_arr, main_length_arr, \
        main_vel_arr, main_dyn_press_arr = results_list.T


    # Calculate absolute magnitude (apparent @100km) from given luminous intensity
    abs_magnitude = -2.5*np.log10(luminosity_arr/const.P_0m)

    # plt.plot(abs_magnitude, brightest_height_arr/1000)
    # plt.gca().invert_xaxis()
    # plt.show()

    plt.plot(time_arr, abs_magnitude)
    plt.gca().invert_yaxis()

    plt.xlabel("Time (s)")
    plt.ylabel("Absolute magnitude")

    plt.show()



    # Plot mass loss
    plt.plot(time_arr, 1000*mass_total_active_arr)
    plt.xlabel("Time (s)")
    plt.ylabel("Mass (g)")
    plt.show()



    # Plot length vs time
    plt.plot(brightest_length_arr[:-1]/1000, brightest_height_arr[:-1]/1000, label='Brightest bin')
    plt.plot(leading_frag_length_arr[:-1]/1000, leading_frag_height_arr[:-1]/1000, label='Leading fragment')

    plt.ylabel("Height (km)")
    plt.xlabel("Length (km)")

    plt.legend()


    plt.show()


    # Plot the wake animation
    if show_wake and wake_results:
        
        plt.ion()
        fig, ax = plt.subplots(1,1)

        # Determine the plot upper limit
        max_lum_wake = max([max(wake.wake_luminosity_profile) for wake in wake_results if wake is not None])

        

        for wake, abs_mag in zip(wake_results, abs_magnitude):

            if wake is None:
                continue

            # Skip points below the limiting magnitude
            if (abs_mag > lim_mag) or np.isnan(abs_mag):
                continue

            plt.cla()
                
            # Plot the wake profile
            ax.plot(wake.length_array, wake.wake_luminosity_profile)

            # Plot the location of grains
            ax.scatter(wake.length_points, wake.luminosity_points/10, c='k', s=10*wake.luminosity_points/np.max(wake.luminosity_points))

            plt.ylim([0, max_lum_wake])

            plt.pause(2*const.dt)

            fig.canvas.draw()

        plt.ioff()
        plt.clf()
        plt.close()
