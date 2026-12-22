# Data

## Sources

| Data | Provider | Version used | Identifier | Terms |
|---|---|---|---|---|
| OMNI 1-min, time-shifted to the bow shock nose (King & Papitashvili, 2005) | NASA/GSFC Space Physics Data Facility | downloaded December 2026, 1981–2026 | https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/ | public |
| OMNI2 hourly (Kyoto Dst; polar cap index PCN, to 2024) | NASA/GSFC SPDF | downloaded December 2026 | https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/ | public |
| SuperMAG SMR, local-time SMR, SME, SML (Newell & Gjerloev, 2012; Gjerloev, 2012) | SuperMAG, JHU/APL | downloaded December 2026, default baseline | https://supermag.jhuapl.edu | free registered user; acknowledgment required |
| SYM-H | WDC for Geomagnetism, Kyoto (via OMNI) | as distributed in OMNI, December 2026 | doi:10.14989/267216 | scientific use; no commercial use; acknowledgment and DOI citation required |
| Dst | WDC for Geomagnetism, Kyoto (via OMNI2) | as distributed in OMNI2, December 2026 | doi:10.17593/14515-74000 | as SYM-H |
| Near-Earth ICME list (Richardson & Cane, 2010) | ACE Science Center | revision of July 2026 | doi:10.7910/DVN/C2MHTH | public; citation |
| Large-scale solar wind types (Yermolaev et al., 2009) | IKI RAS | files 1976–2024, December 2026 | http://www.iki.rssi.ru/pub/omni/catalog/ | public; citation |
| Daily F10.7 flux (SW-All.csv; Penticton/NRCan observations) | CelesTrak | copy of 18 December 2026 | https://celestrak.org/SpaceData/SW-All.csv | public |
| Composite solar Lyman-α irradiance (Machol et al., 2019) | LASP LISIRD | downloaded December 2026 | https://lasp.colorado.edu/lisird/data/composite_lyman_alpha | public; citation |

`make data` downloads all of them (`scripts/prepare/fetch_omni.py`, `fetch_smr.py`, `fetch_catalogs.py`, `add_dst.py`, `fetch_pcn.py`, `fetch_lyman_alpha.py`). The OMNI files keep only the columns the analysis uses, in float32, about 17 MB per year.

## Single SuperMAG stations (Figure 6, Table S9, Text S8)

5-min means of the northward component in local magnetic coordinates (NEZ) from the SuperMAG data API (Gjerloev, 2012), with the default baseline at 45 stations and the yearly baseline at 10 of them; only event and quiet days are fetched (about 290,000 station-days, downloaded in December 2026). SuperMAG data need a free registered user and are used under the SuperMAG rules of the road and acknowledgment (https://supermag.jhuapl.edu/info/?page=rulesoftheroad); they are not redistributed. With the user name in the environment variable `SUPERMAG_USER` (or `--logon`; it is never written to disk or printed), `make stations_data` runs:

1. `scripts/stations/fetch.py inventory` and `geometry`: stations and their magnetic and dip latitudes per year;
2. `plan.py`: the days needed (events ±72 h and quiet days);
3. `select_stations.py`: 45 stations within ±55° magnetic latitude (12 within 10° of the dip equator, 15 at 10–30°, 18 at 30–55°), filling hemisphere × 90° longitude cells round-robin with the longest records first, and the 10 yearly-baseline stations;
4. `fetch.py download --baseline default` and `--baseline yearly`: `data/supermag_stations/{default,yearly}/<IAGA>_<YYYY>.parquet` (about 1.9 GB).

Magnetic local time and solar zenith angle come from a centred dipole (`src/rc/geo.py`).

## Measurements in space (Texts S9 and S11)

These data are public and are not redistributed; `make insitu_data goes_data` downloads them.

**Ions at L = 3–6 (Van Allen Probes and Arase).** Daily CDF files from NASA SPDF (https://spdf.gsfc.nasa.gov/pub/data/), listed through CDAWeb (`scripts/insitu/fetch.py lists`, then `files`). Only the days of the events ±72 h and the five quietest days of each month are fetched, and each file is reduced on arrival to the variables used (`data/insitu/raw/<DATASET>/`; about 100 GB transferred and 15 GB kept).

| Dataset | Content | File versions used |
|---|---|---|
| `RBSP-{A,B}-RBSPICE_LEV-3-PAP_TOFXEH` | RBSPICE Level 3 H⁺ | mostly v1.2.4 |
| `RBSP-{A,B}-RBSPICE_LEV-3-PAP_TOFXEO`, `..._TOFXEO-0` | RBSPICE O⁺ | mostly v2.2.4, v4.2.4 |
| `RBSP-{A,B}-RBSPICE_LEV-3-PAP_TOFXPHOHELT` | RBSPICE low-energy ions | mostly v1.2.4 |
| `RBSP{A,B}_REL04_ECT-HOPE-MOM-L3` | HOPE Level 3 moments | v7.1–7.4 |
| `ERG_MEPI_L2_OMNIFLUX` | Arase MEP-i Level 2 | v02 |
| `ERG_LEPI_L2_OMNIFLUX` | Arase LEP-i Level 2 | v03–v05 |
| `ERG_ORB_L2` | Arase orbit | v05 |

Van Allen Probes data are public under the NASA open data policy; acknowledge the RBSPICE and ECT/HOPE teams. Arase data come from the ERG Science Center (ISAS/JAXA and ISEE, Nagoya University), mirrored at SPDF; their rules of the road ask for acknowledgment of the instrument PIs and citation of the dataset DOIs. The quiet days of the in situ reference are the five quietest days of each month ranked from Kp (`SW-All.csv`).

**Magnetic field at geosynchronous orbit (GOES 8–18).** NOAA NCEI, public domain (acknowledge NOAA NCEI); `scripts/goes/fetch.py all`, then `merge`, writes `data/goes/hp5_<satellite>.parquet` (5-min Hp, the component perpendicular to the orbit plane, and longitude; about 0.3 GB). GOES 8–15: monthly CSV files of the Space Environment Monitor archive (https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/avg/; 5-min averages for GOES 8–12, 1-min values for GOES 13–15). GOES 16–18: 1-min Level 2 magnetometer files (`b_epn`, whose P component is Hp) from the NOAA archive, reduced to 5-min means (`h5py` is needed). The quiet-day reference of each event uses the five days of lowest mean SME in the 27 days before it.

## Archived data package (Zenodo, doi:10.5281/zenodo.25537172)

The package is assembled by `tools/build_data_package.py` and carries a SHA-256 manifest. It lets the event catalog and the solar wind forcing be used without rebuilding them. It contains:

| File | Content |
|---|---|
| `solar_wind_5min/omni_5min_YYYY.parquet` | 5-min solar wind base, 1981–2026: the coupling functions of Equation 1 (`VBs`, `EKL`, `dPhi`, `dPhiP`), `sqrtP`, the Alfvénic term `QA` and its inputs, plasma and field parameters, `MA`, `Mms`, `beta`, spacecraft identifiers and the interpolated fraction |
| `events/events_thr{0.5,1,2}.parquet` | forcing-selected events for each threshold (mV/m): forcing and window times, forcing statistics, data coverage per index, per-event index minimum and pre-event level, cycle, driver labels from each catalog and the classifier, and the solar wind features used by the classifier |
| `catalogs/*.parquet` | the Richardson–Cane and IKI catalogs converted to intervals, as used |
| `solar_activity/SW-All.csv` | the CelesTrak F10.7 file as used (copy of 18 December 2026); place it in `data/ext/` |
| `README.md` | column descriptions and units |

**The geomagnetic indices are not redistributed.** The WDC Kyoto does not allow commercial use of its indices, which a CC BY deposit would permit, and SuperMAG data are distributed through its own service. The event tables keep only per-event summaries of the indices (minimum and pre-event level). To rerun the fits, download the indices with `make data`.

## Using the data package

To reproduce the published event set exactly, unpack the package into the repository's `data/` folder (`solar_wind_5min/*.parquet` and `events/*.parquet` into `data/proc/`, `catalogs/*.parquet` into `data/catalogs/`), skip `make events`, and add the indices to the 5-min base with the scripts in `scripts/prepare/`: `fetch_smr.py` and `add_smr.py` for SMR, `add_dst.py` for Dst. SYM-H comes with the 1-min OMNI files, so it needs `fetch_omni.py` and `build_5min.py`, which rebuild the solar wind columns from the current OMNI release.

## Units

V in km/s, B in nT, N in cm⁻³, P in nPa, VBs and E_KL in mV/m, dΦ/dt in the units of Newell et al. (2007) divided by 10³, indices in nT, times in UTC. Each 5-min value is the mean of the 1-min values in [t, t + 5 min) when at least 3 of the 5 are valid.

## Solar wind speed across data gaps

`build_5min.py` interpolates the solar wind speed V linearly across gaps of up to 3 h before computing the coupling functions (V varies slowly; most gaps in VBs in Cycles 24 and 25 are plasma gaps with the magnetic field present). Bz, N and P are not filled. `RC_VFILL_MIN=0` builds the base without this step; `make nofill sensitivity` does so in `data/proc_nofill` and reruns the main SMR results into `results/no_v_interpolation/`, as a sensitivity check.
