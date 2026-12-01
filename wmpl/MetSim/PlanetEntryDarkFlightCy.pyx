# Compute the powers of doubles with pow() of C, without the check of Python for a complex result
# cython: cpow=True
""" The dark flight of OpenDarkflight on Mars, for a sphere with the 'dfn' drag model, in C, for many pieces at once
(see PlanetEntryDarkFlightFast). Every expression follows the source of opendf (AstroEloy/OpenDarkflight, branch
feat-planets-mars, bdbc863: Engine.integrationStep, Meteoroid.integrate, the atmosphere and drag of
Routines/Atmosphere.py, the shapes of Routines/MeteoriteShapes.py), so the results are those of OpenDarkflight to the
rounding. """

import numpy as np

cimport cython
cimport numpy as np
from libc.math cimport sqrt, exp, sin, cos, atan, atan2, fmod, hypot, pow, M_PI



### CONSTANTS (opendf.Routines.Atmosphere, Engine, MeteoriteShapes) ###

# Gas constant (J/mol/K) and the gas of Mars: molar mass (kg/mol) and Sutherland's viscosity of CO2 (Pa s, K, K)
cdef double RO = 8.314472
cdef double MOLAR_MASS = 0.04334
cdef double VISC_REF = 14.8e-6
cdef double VISC_TEMP_REF = 293.15
cdef double VISC_SUTHERLAND = 240.0

# Ellipsoid (m), sidereal day (s) and normal gravity of Mars
cdef double ELL_A = 3396190.0
cdef double ELL_B = 3376200.0
cdef double SIDEREAL_DAY = 88642.663
cdef double G_EQUATOR = 3.707028
cdef double G_BETA = 0.0075397
cdef double G_BETA1 = 0.0000124750

# Sphere of the 'dfn' model: subsonic and hypersonic drag coefficients, reference Reynolds number, sphericity
cdef double CD_SUB = 0.46
cdef double CD_HYPER = 0.92
cdef double REYNOLDS_REF = 1e5
cdef double SPHERICITY = 1.0

# pi r^2 of a sphere of unit mass and density (PlanetEntryDarkFlightODF.SPHERE_AREA_FACTOR)
cdef double SPHERE_AREA_FACTOR = M_PI*pow(3.0/(4.0*M_PI), 2.0/3.0)

### ###



### GAS AND DRAG ###

cdef double heatCapacityRatio(double temp):
    """ Cp/Cv of the gas of Mars (molarHeatCapacity with MARS_COMPOSITION: CO2 with its vibrational modes, and N2,
    Ar, O2, CO as rigid molecules). """

    cdef double cp_total = 0.0
    cdef double fraction_total = 0.0
    cdef double cp, x, ex
    cdef int k
    cdef double thetas[4]

    thetas[0] = 960.3
    thetas[1] = 960.3
    thetas[2] = 1917.9
    thetas[3] = 3379.7

    cp = 3.5
    for k in range(4):
        x = thetas[k]/temp
        ex = exp(-x)
        cp = cp + x**2*ex/(1.0 - ex)**2
    cp_total += 0.951*cp
    fraction_total += 0.951

    cp_total += 0.0259*3.5
    fraction_total += 0.0259
    cp_total += 0.0194*2.5
    fraction_total += 0.0194
    cp_total += 0.00161*3.5
    fraction_total += 0.00161
    cp_total += 0.00058*3.5
    fraction_total += 0.00058

    cp = cp_total/fraction_total

    return cp/(cp - 1.0)


cpdef double soundSpeed(double temp):
    """ Speed of sound (m/s) at a temperature (K). """

    return sqrt(heatCapacityRatio(temp)*RO/MOLAR_MASS*temp)


cpdef double airDensity(double air_press, double temp):
    """ Air density (kg/m^3) of a pressure (hPa) and a temperature (K), as computeAirDensity. """

    cdef double sound_speed = soundSpeed(temp)

    return heatCapacityRatio(temp)*(air_press*100)/sound_speed**2


cdef double dynamicViscosity(double temp):

    return VISC_REF*(VISC_TEMP_REF + VISC_SUTHERLAND)/(temp + VISC_SUTHERLAND)*(temp/VISC_TEMP_REF)**1.5


cdef double reynoldsNumber(double rho, double vel, double diameter, double temp):

    cdef double re = rho*vel*diameter/dynamicViscosity(temp)

    return re if re > 1e-6 else 1e-6


cdef double knudsenNumber(double mach, double reynolds, double temp):

    return mach/reynolds*sqrt(M_PI*heatCapacityRatio(temp)/2.0)


cdef double cdHaiderLevenspiel(double reynolds):

    cdef double phi = SPHERICITY
    cdef double a, b, c, d

    if reynolds < 1e-6:
        reynolds = 1e-6

    a = exp(2.3288 - 6.4581*phi + 2.4486*phi**2)
    b = 0.0964 + 0.5565*phi
    c = exp(4.905 - 13.8944*phi + 18.4222*phi**2 - 10.2599*phi**3)
    d = exp(1.4681 + 12.2584*phi - 20.7322*phi**2 + 15.8855*phi**3)

    return 24.0/reynolds*(1 + a*reynolds**b) + c/(1 + d/reynolds)


cdef double carterSupersonic(double m):

    return (2.1*exp(-1.2*(m + 0.35)) - 8.9*exp(-2.2*(m + 0.35)) + 0.92)


cdef double cdCarterSphere(double mach):

    cdef double mach_join = 0.722
    cdef double offset

    if mach <= mach_join:
        return 0.45*mach**2 + 0.424

    offset = (0.45*mach_join**2 + 0.424) - carterSupersonic(mach_join)

    return carterSupersonic(mach) + offset*exp(-(mach - mach_join)/0.5)


cdef double cdFreeMolecular(double vel):

    cdef double v = vel/1000.0

    if v < 1e-6:
        v = 1e-6

    return 2.0 + sqrt(1.2)/(2.0*v)*(1.0 + v**2/16.0 + 30.0)


cpdef double dragGamma(double mach, double reynolds, double knudsen, double vel):
    """ Gamma = Cd/2 of a sphere in the 'dfn' model (DragCoefficients.computeDragCoeff): the continuum drag from the
    Haider & Levenspiel subsonic branch pinned to Cd 0.46 at Re 1e5 and the Mach profile of Carter, Jandir & Kress,
    bridged towards free molecular flow above a Knudsen number of 0.01. """

    cdef double cd_sub, cd, cd_fm, low, re_cap

    if knudsen > 10.0:
        return 0.5*cdFreeMolecular(vel)

    cd_sub = CD_SUB*cdHaiderLevenspiel(reynolds)/cdHaiderLevenspiel(REYNOLDS_REF)
    cd = cd_sub + (CD_HYPER - cd_sub)*((cdCarterSphere(mach) - 0.424)/(0.92 - 0.424))
    low = cd_sub if cd_sub < CD_HYPER else CD_HYPER
    if low > cd:
        cd = low

    if knudsen > 0.01:
        cd_fm = cdFreeMolecular(vel)
        re_cap = reynolds if reynolds < 1e3 else 1e3
        cd = cd + (cd_fm - cd)*exp(-0.001*re_cap**2)

    return 0.5*cd

### ###



### PLANET ###

cdef double gravity(double lat, double h):

    cdef double g, r, alat

    g = G_EQUATOR*(1.0 + G_BETA*sin(lat)**2 - G_BETA1*sin(2.0*lat)**2)
    alat = lat if lat >= 0 else -lat
    r = ELL_B/sqrt(1 - (1 - (ELL_B/ELL_A)**2)*cos(alat)**2)
    g *= (r/(r + h))**2

    return g


cdef double planetocentricLatitude(double lat, double ht):

    cdef double e2 = 1 - (ELL_B/ELL_A)**2
    cdef double prime_vert = ELL_A/sqrt(1 - e2*sin(lat)**2)

    return atan2((prime_vert*(1 - e2) + ht)*sin(lat), (prime_vert + ht)*cos(lat))


cdef double mapToGeodeticLatitude(double lat, double ht):

    cdef double lat_geo = lat
    cdef int k

    for k in range(10):
        lat_geo += lat - planetocentricLatitude(lat_geo, ht)

    return lat_geo


cdef double pyMod(double a, double b):
    """ a % b of Python and numpy for floats (the sign of b). """

    cdef double m = fmod(a, b)

    if (m != 0) and ((b < 0) != (m < 0)):
        m += b

    return m

### ###



### ATMOSPHERE OF A RUN ###

cdef int searchLeft(double[::1] x, double value):
    """ numpy.searchsorted(x, value) (side 'left') on increasing x. """

    cdef int lo = 0
    cdef int hi = x.shape[0]
    cdef int mid

    while lo < hi:
        mid = (lo + hi)//2
        if x[mid] < value:
            lo = mid + 1
        else:
            hi = mid

    return lo


cdef double linearInterp(double[::1] x, double[::1] y, double value):
    """ scipy.interpolate.interp1d(x, y, kind='linear') inside the range of x. """

    cdef int n = x.shape[0]
    cdef int hi = searchLeft(x, value)
    cdef double slope

    if hi < 1:
        hi = 1
    if hi > n - 1:
        hi = n - 1

    slope = (y[hi] - y[hi - 1])/(x[hi] - x[hi - 1])

    return slope*(value - x[hi - 1]) + y[hi - 1]


cdef double pchipEval(double[::1] x, double[:, :] c, double value):
    """ A PchipInterpolator (coefficients c[4, n - 1], as scipy's PPoly) at value, held at the ends of x. """

    cdef int n = x.shape[0]
    cdef int lo, hi, mid, interval, kp
    cdef double s, res, z

    if value < x[0]:
        value = x[0]
    elif value > x[n - 1]:
        value = x[n - 1]

    # The interval as scipy's find_interval
    if value == x[n - 1]:
        interval = n - 2
    else:
        lo = 0
        hi = n - 2
        while lo < hi:
            mid = (hi + lo)//2
            if value < x[mid]:
                hi = mid
            elif value >= x[mid + 1]:
                lo = mid + 1
            else:
                lo = mid
                break
        interval = lo

    # As scipy's evaluate_poly1
    s = value - x[interval]
    res = 0.0
    z = 1.0
    for kp in range(4):
        res = res + c[3 - kp, interval]*z*1.0
        if kp < 3:
            z *= s

    return res


cdef class RunAtmosphere:
    """ The atmosphere of one run as OpenDarkflight's AtmosphereModel reads it from the profile file. """

    cdef double[::1] ht
    cdef double[::1] log_rho
    cdef double[::1] temp
    cdef double rho_min, temp_min, ht_min, ht_max
    cdef double[:, :] merid_c
    cdef double[:, :] zonal_c

    def __init__(self, ht, log_rho, temp, rho_min, temp_min, merid_c, zonal_c):
        self.ht = np.ascontiguousarray(ht, dtype=np.float64)
        self.log_rho = np.ascontiguousarray(log_rho, dtype=np.float64)
        self.temp = np.ascontiguousarray(temp, dtype=np.float64)
        self.rho_min = rho_min
        self.temp_min = temp_min
        self.ht_min = self.ht[0]
        self.ht_max = self.ht[self.ht.shape[0] - 1]
        self.merid_c = np.ascontiguousarray(merid_c, dtype=np.float64)
        self.zonal_c = np.ascontiguousarray(zonal_c, dtype=np.float64)

    cdef int model(self, double ht, double *rho, double *c, double *temp):
        """ AtmosphereModel.model: density, speed of sound and temperature; -1 above the top of the profile (the
        hydrostatic extension of OpenDarkflight is not ported). """

        if ht < self.ht_min:
            rho[0] = self.rho_min
            temp[0] = self.temp_min
        elif ht > self.ht_max:
            return -1
        else:
            rho[0] = exp(linearInterp(self.ht, self.log_rho, ht))
            temp[0] = linearInterp(self.ht, self.temp, ht)

        c[0] = soundSpeed(temp[0])

        return 0

    cdef void wind(self, double azim, double ht, double *wind_l, double *wind_x):
        """ windComponents: the wind (speed and direction from the components interpolated with PCHIP) along the
        motion and to its right, as OpenDarkflight adds it to the velocity (minus the wind velocity). """

        cdef double merid = pchipEval(self.ht, self.merid_c, ht)
        cdef double zonal = pchipEval(self.ht, self.zonal_c, ht)
        cdef double wind_speed = sqrt(merid**2 + zonal**2)
        cdef double wind_dir = pyMod((M_PI/2 - atan2(zonal, merid))*(180.0/M_PI), 360.0)
        cdef double azim_deg = azim*(180.0/M_PI)

        wind_l[0] = wind_speed*cos((wind_dir - azim_deg)*(M_PI/180.0))
        wind_x[0] = wind_speed*sin((wind_dir - azim_deg)*(M_PI/180.0))

### ###



### INTEGRATION ###

cdef int integrationStep(RunAtmosphere atm, double dh, double lat, double ht, double azim, double vl, double vh,
    double vx, double radius, double mass, double *out):
    """ Engine.integrationStep for a sphere with the 'dfn' drag. out: dvl, dvx, dvh, dl, dlx, dlat, dlon, dt, dlatl,
    dlonl. Return -1 above the top of the profile. """

    cdef double omega = 2.0*M_PI/SIDEREAL_DAY
    cdef double g = gravity(lat, ht)
    cdef double ax = azim + M_PI/2.0
    cdef double s, wind_l, wind_x, v, rho, c, temp, mach, reynolds, knudsen, gamma
    cdef double dvldh, dvhdh, dvxdh, dl, dlx, e2, w, r_merid, r_prime, dlatl, dlonl, dlatx, dlonx

    s = M_PI*(radius**2)/mass

    atm.wind(azim, ht, &wind_l, &wind_x)
    v = sqrt(vh**2 + (vl + wind_l)**2 + (vx + wind_x)**2)

    if atm.model(ht, &rho, &c, &temp) < 0:
        return -1

    mach = v/c
    reynolds = reynoldsNumber(rho, v, 2.000000*radius, temp)
    knudsen = knudsenNumber(mach, reynolds, temp)
    gamma = dragGamma(mach, reynolds, knudsen, v)

    dvldh = (-gamma*s*rho*v*(vl + wind_l) - 2.0*omega*(vx*sin(lat) + vh*cos(lat)*sin(azim)))/vh
    dvhdh = (-gamma*s*rho*v*vh - g        + 2.0*omega*cos(lat)*(vl*sin(azim) + vx*cos(azim)))/vh
    dvxdh = (-gamma*s*rho*v*(vx + wind_x) + 2.0*omega*(vl*sin(lat) - vh*cos(lat)*cos(azim)))/vh

    dl = (vl/vh)*dh
    dlx = (vx/vh)*dh

    e2 = 1 - (ELL_B/ELL_A)**2
    w = 1 - e2*sin(lat)**2
    r_merid = ELL_A*(1 - e2)/w**1.5
    r_prime = ELL_A/sqrt(w)

    dlatl = cos(azim)/(r_merid + ht)*dl
    dlonl = sin(azim)/((r_prime + ht)*cos(lat))*dl
    dlatx = cos(ax)/(r_merid + ht)*dlx
    dlonx = sin(ax)/((r_prime + ht)*cos(lat))*dlx

    out[0] = dvldh*dh
    out[1] = dvxdh*dh
    out[2] = dvhdh*dh
    out[3] = dl
    out[4] = dlx
    out[5] = dlatl + dlatx
    out[6] = dlonl + dlonx
    out[7] = dh/vh
    out[8] = dlatl
    out[9] = dlonl

    return 0


cdef double gammaAtStart(RunAtmosphere atm, double h0, double v0, double mass, double density):
    """ OpenDarkflight's Gamma at the hand-over of a sphere of the given density (as runCase's _gammaOdf). """

    cdef double radius = (3*mass/(4*M_PI*density))**(1.0/3)
    cdef double rho_a, c, temp, reynolds, knudsen

    atm.model(h0, &rho_a, &c, &temp)
    reynolds = reynoldsNumber(rho_a, v0, 2.000000*radius, temp)
    knudsen = knudsenNumber(v0/c, reynolds, temp)

    return dragGamma(v0/c, reynolds, knudsen, v0)


@cython.boundscheck(False)
@cython.wraparound(False)
def flyCases(list atmospheres, np.int64_t[:] case_run, double[:] h0, double[:] v0, double[:] path_angle, double[:] mass,
    double[:] k_metsim, double[:] density_in, double[:] azimuth, double[:] lat0, double[:] lon0, double[:] levels,
    double end_ht, double dh_abs, bint k_matched):
    """ Fly every case down to end_ht, as PlanetEntryDarkFlightODF.runCase with OpenDarkflight (see the module
    description of PlanetEntryDarkFlightFast for the arguments).

    Return:
        [dict] At every level (n_cases, n_levels; NaN where the case does not cross it): 'vel_ms', 'angle_deg',
            'time_s', 'distance_m', 'along_m', 'cross_m', 'lat_deg', 'lon_deg'; per case 'density_kgm3',
            'gamma_odf0', 'decel_ratio0', 'n_steps', 'above_top' (cases started above the top of the profile, not
            flown) and 'climbing' (cases climbing at the start, not flown: the integration in height of
            OpenDarkflight diverges for them).

    """

    cdef int n_cases = h0.shape[0]
    cdef int n_lev = levels.shape[0]
    cdef int k, j, ptr, n_steps, it
    cdef RunAtmosphere atm
    cdef double density, density_new, gamma0, radius, znth0
    cdef double ctime, cl, cx, clat, clon, cht, cazim, cvl, cvh, cvx, dh, azim_out, znth
    cdef double lat2, ht2, vl2, vx2, vh2, lat3, ht3, vl3, vx3, vh3, lat4, ht4, vl4, vx4, vh4, dlat, dlon
    cdef double prev[9]
    cdef double cur[9]
    cdef double df1[10]
    cdef double df2[10]
    cdef double df3[10]
    cdef double df4[10]
    cdef double slope, lev
    cdef bint final_step, failed, converged
    cdef int q

    vel = np.full((n_cases, n_lev), np.nan)
    angle = np.full((n_cases, n_lev), np.nan)
    time_ = np.full((n_cases, n_lev), np.nan)
    dist = np.full((n_cases, n_lev), np.nan)
    along = np.full((n_cases, n_lev), np.nan)
    cross = np.full((n_cases, n_lev), np.nan)
    lat_out = np.full((n_cases, n_lev), np.nan)
    lon_out = np.full((n_cases, n_lev), np.nan)
    dens_out = np.full(n_cases, np.nan)
    gamma_out = np.full(n_cases, np.nan)
    decel_out = np.full(n_cases, np.nan)
    steps_out = np.zeros(n_cases, dtype=np.int64)
    above_top = np.zeros(n_cases, dtype=bool)
    climbing = np.zeros(n_cases, dtype=bool)

    cdef double[:, ::1] o_vel = vel
    cdef double[:, ::1] o_angle = angle
    cdef double[:, ::1] o_time = time_
    cdef double[:, ::1] o_dist = dist
    cdef double[:, ::1] o_along = along
    cdef double[:, ::1] o_cross = cross
    cdef double[:, ::1] o_lat = lat_out
    cdef double[:, ::1] o_lon = lon_out
    cdef double[::1] o_dens = dens_out
    cdef double[::1] o_gamma = gamma_out
    cdef double[::1] o_decel = decel_out
    cdef np.int64_t[::1] o_steps = steps_out

    for k in range(n_cases):

        atm = atmospheres[case_run[k]]
        if h0[k] > atm.ht_max:
            above_top[k] = True
            continue
        if path_angle[k] <= 0:
            climbing[k] = True
            continue

        # Density of the sphere: matched to MetSim's drag at the hand-over (iterated), or the given one
        density = density_in[k]
        if k_matched:
            for it in range(20):
                density_new = (gammaAtStart(atm, h0[k], v0[k], mass[k], density)*SPHERE_AREA_FACTOR
                    /k_metsim[k])**1.5
                converged = ((density_new/density - 1) < 1e-9) and ((density_new/density - 1) > -1e-9)
                density = density_new
                if converged:
                    break

        gamma0 = gammaAtStart(atm, h0[k], v0[k], mass[k], density)
        o_dens[k] = density
        o_gamma[k] = gamma0
        o_decel[k] = gamma0*SPHERE_AREA_FACTOR*density**(-2.0/3)/k_metsim[k]
        radius = (3*mass[k]/(4*M_PI*density))**(1.0/3)

        # Initial state (Meteoroid.__init__, initVelComponents): the azimuth of the motion, east of north
        znth0 = (90 - path_angle[k])*(M_PI/180.0)
        cvl = v0[k]*sin(znth0)
        cvh = -v0[k]*cos(znth0)
        cvx = 0.0
        cazim = pyMod(180 + azimuth[k], 360)*(M_PI/180.0)
        clat = mapToGeodeticLatitude(lat0[k]*(M_PI/180.0), h0[k])
        clon = lon0[k]*(M_PI/180.0)
        cht = h0[k]
        ctime = 0
        cl = 0
        cx = 0

        # The recorded entry: time, map latitude, longitude (deg), height, speed, flight path angle, along, right,
        #   ground distance
        cur[0] = ctime
        cur[1] = planetocentricLatitude(clat, cht)*(180.0/M_PI)
        cur[2] = clon*(180.0/M_PI)
        cur[3] = cht
        cur[4] = sqrt(cvl**2 + cvh**2 + cvx**2)
        cur[5] = 90 - atan(sqrt((cvl**2 + cvx**2)/(cvh**2)))*(180.0/M_PI)
        cur[6] = cl
        cur[7] = cx
        cur[8] = hypot(cl, cx)

        # The levels below the start; one at the start height takes the first entry (as numpy.interp)
        ptr = 0
        while (ptr < n_lev) and (levels[ptr] > cht):
            ptr += 1
        if (ptr < n_lev) and (levels[ptr] == cht):
            o_time[k, ptr] = cur[0]
            o_lat[k, ptr] = cur[1]
            o_lon[k, ptr] = cur[2]
            o_vel[k, ptr] = cur[4]
            o_angle[k, ptr] = cur[5]
            o_along[k, ptr] = cur[6]
            o_cross[k, ptr] = cur[7]
            o_dist[k, ptr] = cur[8]
            ptr += 1

        n_steps = 1
        failed = False
        while cht > end_ht:

            dh = -dh_abs
            final_step = (cht + dh) <= end_ht
            if final_step:
                dh = end_ht - cht

            # Runge-Kutta, as Meteoroid.integrate
            if integrationStep(atm, dh, clat, cht, cazim, cvl, cvh, cvx, radius, mass[k], df1) < 0:
                failed = True
                break
            lat2 = clat + df1[5]/2.0
            ht2 = cht + dh/2.0
            vl2 = cvl + df1[0]/2.0
            vx2 = cvx + df1[1]/2.0
            vh2 = cvh + df1[2]/2.0
            integrationStep(atm, dh, lat2, ht2, cazim, vl2, vh2, vx2, radius, mass[k], df2)
            lat3 = clat + df2[5]/2.0
            ht3 = cht + dh/2.0
            vl3 = cvl + df2[0]/2.0
            vx3 = cvx + df2[1]/2.0
            vh3 = cvh + df2[2]/2.0
            integrationStep(atm, dh, lat3, ht3, cazim, vl3, vh3, vx3, radius, mass[k], df3)
            lat4 = clat + df3[5]
            ht4 = cht + dh
            vl4 = cvl + df3[0]
            vx4 = cvx + df3[1]
            vh4 = cvh + df3[2]
            integrationStep(atm, dh, lat4, ht4, cazim, vl4, vh4, vx4, radius, mass[k], df4)

            cvl += (df1[0] + 2.0*df2[0] + 2.0*df3[0] + df4[0])/6.0
            cvx += (df1[1] + 2.0*df2[1] + 2.0*df3[1] + df4[1])/6.0
            cvh += (df1[2] + 2.0*df2[2] + 2.0*df3[2] + df4[2])/6.0

            znth = atan(sqrt((cvl**2 + cvx**2)/(cvh**2)))

            dlat = (df1[8] + 2.0*df2[8] + 2.0*df3[8] + df4[8])/6.0
            dlon = (df1[9] + 2.0*df2[9] + 2.0*df3[9] + df4[9])/6.0
            cazim += sin(clat + dlat/2.0)*dlon

            clat += (df1[5] + 2.0*df2[5] + 2.0*df3[5] + df4[5])/6.0
            clon += (df1[6] + 2.0*df2[6] + 2.0*df3[6] + df4[6])/6.0
            cl += (df1[3] + 2.0*df2[3] + 2.0*df3[3] + df4[3])/6.0
            cx += (df1[4] + 2.0*df2[4] + 2.0*df3[4] + df4[4])/6.0
            ctime += (df1[7] + 2.0*df2[7] + 2.0*df3[7] + df4[7])/6.0

            if final_step:
                cht = end_ht
            else:
                cht += dh

            for q in range(9):
                prev[q] = cur[q]
            cur[0] = ctime
            cur[1] = planetocentricLatitude(clat, cht)*(180.0/M_PI)
            cur[2] = clon*(180.0/M_PI)
            cur[3] = cht
            cur[4] = sqrt(cvl**2 + cvh**2 + cvx**2)
            cur[5] = 90 - znth*(180.0/M_PI)
            cur[6] = cl
            cur[7] = cx
            cur[8] = hypot(cl, cx)
            n_steps += 1

            # The levels crossed in the step, interpolated linearly in height as numpy.interp on the track
            while (ptr < n_lev) and (levels[ptr] >= cht):
                lev = levels[ptr]
                if lev == cht:
                    o_time[k, ptr] = cur[0]
                    o_lat[k, ptr] = cur[1]
                    o_lon[k, ptr] = cur[2]
                    o_vel[k, ptr] = cur[4]
                    o_angle[k, ptr] = cur[5]
                    o_along[k, ptr] = cur[6]
                    o_cross[k, ptr] = cur[7]
                    o_dist[k, ptr] = cur[8]
                else:
                    o_time[k, ptr] = (prev[0] - cur[0])/(prev[3] - cur[3])*(lev - cur[3]) + cur[0]
                    o_lat[k, ptr] = (prev[1] - cur[1])/(prev[3] - cur[3])*(lev - cur[3]) + cur[1]
                    o_lon[k, ptr] = (prev[2] - cur[2])/(prev[3] - cur[3])*(lev - cur[3]) + cur[2]
                    o_vel[k, ptr] = (prev[4] - cur[4])/(prev[3] - cur[3])*(lev - cur[3]) + cur[4]
                    o_angle[k, ptr] = (prev[5] - cur[5])/(prev[3] - cur[3])*(lev - cur[3]) + cur[5]
                    o_along[k, ptr] = (prev[6] - cur[6])/(prev[3] - cur[3])*(lev - cur[3]) + cur[6]
                    o_cross[k, ptr] = (prev[7] - cur[7])/(prev[3] - cur[3])*(lev - cur[3]) + cur[7]
                    o_dist[k, ptr] = (prev[8] - cur[8])/(prev[3] - cur[3])*(lev - cur[3]) + cur[8]
                ptr += 1

        o_steps[k] = n_steps
        if failed:
            above_top[k] = True

    return {'vel_ms': vel, 'angle_deg': angle, 'time_s': time_, 'distance_m': dist, 'along_m': along,
        'cross_m': cross, 'lat_deg': lat_out, 'lon_deg': lon_out, 'density_kgm3': dens_out, 'gamma_odf0': gamma_out,
        'decel_ratio0': decel_out, 'n_steps': steps_out, 'above_top': above_top, 'climbing': climbing}
