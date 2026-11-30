# Mars Climate Database profiles for the planet-entry studies

Inputs of `wmpl.MetSim.PlanetEntryStudy` (and of the Winchcombe-on-Mars study) that do not depend on the meteoroid.
All are from the web interface of the Mars Climate Database, version 6.2 (LMD/IPSL, OU, IAA, ESA, CNES), fetched with
`wmpl.Utils.MarsClimateDatabaseWeb` in September and November 2026; each file keeps its provenance (scenario, season,
local time, place, height reference, retrieval date) in its `#` header lines.

- `atmospheres/`: density, temperature and pressure at 0° N 0° E, heights above the areoid.
  - `MCD6.2_0N0E_Ls{0,90,180,270}_clim_ave_solar_above_areoid.csv`: the seasons (climatology, average solar EUV, local
    time 0 h). The season Ls 160.3 is `../Mars_MCD6.2_Ls160_lat0_lon0_LT00_above_areoid.csv`.
  - `MCD6.2_0N0E_Ls160_clim_ave_solar_LT{00,03,...,21}_above_areoid.csv`: the diurnal cycle at Ls 160.3.
  - `MCD6.2_0N0E_Ls270_dust_storm_ave_solar_above_areoid.csv`: the global dust storm scenario (defined only for
    Ls 180-360).
  - `MCD6.2_0N0E_Ls160_clim_{min,max}_solar`, `_warm`, `_cold`: the other dust and solar scenarios (sensitivity).
- `sites/`: two other places at Ls 160.3, local time 0 h, heights above the areoid, to check the use of the 0° N 0° E
  profile over other ground: a low site (0.1° N 326.4° E, ground −4.85 km) and a high site in Tharsis (5.4° N
  238.9° E, ground +4.40 km).
- `winds/`: wind towards the east (u) and the north (v) and the pressure at 0° N 0° E, heights above the local
  surface (10 m to 60 km), for the seasons at local time 0 h and the local times at Ls 160.3, as the density.

The MCD 6.1 profile of Vovk et al. (2026) is `../Mars_MCD6.1_density_Ls160_lat0_lon0_diurnal_mean.csv` and the MOLA
hypsometry `../Mars_MOLA_hypsometry.csv`.

References: Forget, F., et al. (1999), Improved general circulation models of the Martian atmosphere from the surface
to above 80 km, J. Geophys. Res. Planets 104, 24155-24175; Millour, E., et al., The Mars Climate Database (version 6),
https://www-mars.lmd.jussieu.fr.
