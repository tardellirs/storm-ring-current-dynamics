<div align="center">

# Storm-time ring current recovery and solar activity

**Code, results and figures for**<br>
*Ring Current Indices Recover for Longer at High Solar Activity: A Data-Driven Dynamical Analysis of Solar Wind Forcing Events, 1996–2026*<br>
T. R. C. Stekel · submitted to *Journal of Geophysical Research: Space Physics*

[![tests](https://github.com/tardellirs/storm-ring-current-dynamics/actions/workflows/tests.yml/badge.svg)](https://github.com/tardellirs/storm-ring-current-dynamics/actions/workflows/tests.yml)
[![Python 3.14](https://img.shields.io/badge/python-3.14-3776AB.svg)](https://www.python.org/)
[![uv](https://img.shields.io/badge/env-uv%20locked-DE5FE9.svg)](https://docs.astral.sh/uv/)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Results: CC BY 4.0](https://img.shields.io/badge/results-CC%20BY%204.0-lightgrey.svg)](results/LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--3135--3656-A6CE39.svg)](https://orcid.org/0000-0002-3135-3656)

</div>

---

## Summary

The recovery of the ring current indices from the same solar wind driving depends on solar activity. Matched in driving, events recover alike for about 10 h after the index minimum; afterwards the index recovers far less when the Sun is quiet and keeps recovering through the next day when it is active.

<p align="center">
  <img src="figs/fig3_epoch.png" width="560" alt="Median SMR relative to the pre-event level for 141 pairs of events matched in solar wind driving: the curves for the lowest and highest F10.7 terciles coincide for about 10 h after the minimum and then separate.">
</p>
<p align="center"><sub><b>Figure 3 of the paper.</b> SMR minus its pre-event level, medians over 141 pairs of events matched in solar wind driving, lowest against highest tercile of 81-day F10.7. Bands: 95% bootstrap intervals.</sub></p>

## Main results

| | Result |
|---|---|
| **Late rise** | In events free of further forcing, SMR 24–48 h after forcing, relative to its pre-event level, is **3.8 nT (95% CI 2.1–5.4) higher** at high than at low solar activity. |
| **Recovery time** | A Burton-type model fitted to more than 6,000 forcing-selected events gives a recovery time at low activity that is **0.77 (0.71–0.83)** of that at high activity, within each of Cycles 23, 24 and 25. |
| **Charge exchange** | With ion spectra measured by the Van Allen Probes and Arase, charge exchange predicts the **opposite** change in recovery time and at most 1 nT of the late rise. |
| **Where** | The late rise is the same from the magnetic equator to 55° and in both seasons (45 SuperMAG stations), and is not seen at geosynchronous orbit (GOES 8–18). |

## Method in one paragraph

Events are selected by **solar wind forcing**, not by storm outcome, from OMNI 1-min data (1996–2026). Each event is fitted by **output error** with

$$\frac{dX^{\ast}}{dt} = \alpha\,Q(t) - \frac{X^{\ast}}{\tau}, \qquad Y = X^{\ast} + u_e + b\left(\sqrt{P} - \sqrt{P_0}\right),$$

where $Q$ is the solar wind coupling function, $u_e$ a free end level per event and $P$ the solar wind dynamic pressure. Parameters are estimated by group (terciles of 81-day F10.7, solar cycles, driver types), with **event-bootstrap** intervals whose coverage is calibrated on synthetic indices built on the real forcing. SuperMAG SMR is the primary index; SYM-H and Dst are checks, and Cycle 22 is an independent sample.

## Repository layout

```
src/rc/              the core package
  data.py              paths, the 5-min analysis base, F10.7, equation-error tools used for term selection
  events.py            forcing-selected event tables and the common forcing range
  estimator.py         output-error estimator (variable projection, numba kernels)
  inference.py         event bootstrap, decision rule, out-of-event RMSE
  synthetic.py         synthetic indices on the real forcing
  analysis.py          helpers shared by the analysis scripts
  geo.py               dipole magnetic local time, SME quiet days, circular smoothing
scripts/
  prepare/             downloads and the analysis base (OMNI, SuperMAG, Kyoto Dst, PCN, Lyman-α, catalogs, events)
  main_fits.py         cycle, moderator, driver, decay-form and Alfvénic-term fits for one index
  per_event_fits.py    decay by storm intensity and event-by-event fits
  robustness.py        alternative selections, thresholds and lags
  solar_activity.py    recovery time, efficiency and gain against F10.7, and their controls; Table 1 and
                       Figure 1 data (subcommands)
  mechanism.py         averaging scale, local time, electrojet and polar cap signatures (subcommands)
  cycle_comparison.py  cycle comparison of efficiency, decay and storm gain (subcommands)
  moderators.py        solar wind moderators of the efficiency (subcommands)
  decay_form.py        decay form and intensity-dependent decay (subcommands)
  selection.py         selection on outcome and per-event fits (subcommands)
  calibration.py       synthetic calibration of the cycle, activity and driver tests (subcommands)
  source_terms.py      post-forcing solar wind controls, injection terms, a loss rate linear in the driving, and
                       noise-free emulations of the fitted ratios (subcommands)
  activity_clock.py    daily against 81-day F10.7, prior geomagnetic activity and Lyman-α (subcommands)
  stations/            single SuperMAG magnetometer stations: download, station choice, rebuilt indices, late
                       level and recovery time by latitude, local time, season, illumination and baseline
  insitu/              ion energy at L = 3-6 from the Van Allen Probes and Arase: download, passes,
                       cross-calibration, contrasts by F10.7 tercile
  charge_exchange/     charge-exchange and Coulomb loss of the measured ion spectra
  goes/                northward field at geosynchronous orbit (GOES 8-18): download, event extraction, contrasts
  coverage_*.py        additional calibrations
  figures.py           all paper figures from results/
  tables_supplement.py Supporting Information Tables S1-S17 and the Data Sets
  sensitivity_vfill.py same-events check for the interpolation of solar wind speed
  term_selection.py, estimator_recovery.py  term selection and a recovery test on the real forcing
tests/               estimator recovery tests on synthetic data (no download needed)
results/             every number in the paper, as JSON summaries and bootstrap tables
figs/                Figures 1-6 and S1-S6 (PNG and PDF)
docs/
  data.md              data sources, versions, terms of use and the Zenodo data package
  paper_map.md         where each figure, table and quoted number comes from
tools/               build_data_package.py assembles the Zenodo data package
Makefile             reproduction targets
```

Each analysis script lists its subcommands in its docstring (`uv run python scripts/<script>.py --help`).


## Installation

The environment is locked with [uv](https://docs.astral.sh/uv/) (Python 3.14):

```bash
git clone https://github.com/tardellirs/storm-ring-current-dynamics.git
cd storm-ring-current-dynamics
uv sync --locked
```

## Reproducing the paper

There are three levels, from minutes on a laptop to the full computation.

**Level 1: figures and tables from the stored results (minutes, no download).**

```bash
make test       # the estimator recovers known parameters on synthetic data
make figures    # regenerates Figures 1-6 and S1-S6 from results/
make tables     # prints Tables S1-S17; writes the full tables as Data Sets to results/data_sets/
```

Every number quoted in the paper and its Supporting Information is in `results/`. [`docs/paper_map.md`](docs/paper_map.md) gives, for each figure and table, the file and key that holds it and the command that produced it.

**Level 2: rebuild the analysis base (about 4-6 hours, ~2 GB of downloads).**

```bash
make data SUPERMAG_USER=<your SuperMAG user name>
make events
```

The SuperMAG API needs a free registered user name (https://supermag.jhuapl.edu). The solar wind part of the analysis base, the event catalog and the F10.7 file are also archived on Zenodo (see [`docs/data.md`](docs/data.md)); the geomagnetic indices are not redistributed and must be downloaded from their providers.

**Level 3: rerun the analyses.**

```bash
make results WORKERS=<number of cores>
```

`make results` runs every analysis with the arguments of the paper and writes into `results/`. On 16 vCPUs it takes about two days of wall time; on 170 cores, about three hours. The targets can be run one at a time (`make main`, `make cycle_comparison`, `make solar_activity`, ...). `make nofill sensitivity` rebuilds the base without interpolation of solar wind speed and reruns the main results on it (a sensitivity check of that interpolation).

Bootstrap and synthetic-realization seeds are fixed in the code and do not depend on the number of workers, so a rerun reproduces the stored numbers given the same input data. The driver catalogs and OMNI are revised over time, so to reproduce the event set exactly, start from the snapshot in the Zenodo data package. On a different CPU architecture the last digits of optimizer output can differ (below 10⁻⁴ between x86-64 and ARM64).

For a quick check of any analysis on a random subset of events, pass `--frac` (for example `uv run python scripts/solar_activity.py f107_bins --frac 0.1 --B 20`); results go to the same folder, so run quick checks on a copy of the repository.


## Data and acknowledgments

All inputs are public; sources, versions and terms of use are listed in [`docs/data.md`](docs/data.md). The geomagnetic indices and the SuperMAG station data are **not redistributed**, following the SuperMAG and Kyoto data policies; the scripts download them. The solar wind analysis base, the forcing-selected event tables and the driver labels are archived on Zenodo with the release.

We gratefully acknowledge the SuperMAG collaborators (https://supermag.jhuapl.edu/info/?page=acknowledgement) and the ground magnetometer networks listed in the paper; NASA/GSFC's Space Physics Data Facility for OMNIWeb and OMNI data; the WDC for Geomagnetism, Kyoto, for SYM-H and Dst; I. G. Richardson and H. V. Cane for the ICME list; Yu. I. Yermolaev and colleagues (IKI) for the solar wind type catalog; CelesTrak for F10.7; the Van Allen Probes RBSPICE and ECT teams; the ERG (Arase) Science Center; NOAA NCEI for GOES magnetometer data; and LASP LISIRD for the Lyman-α composite.

## Citation

If you use this code or its results, please cite the paper and the archived software ([`CITATION.cff`](CITATION.cff); GitHub's *Cite this repository* button gives the formatted entry).

```bibtex
@article{Stekel_ring_current_recovery,
  author  = {Stekel, Tardelli Ronan Coelho},
  title   = {Ring Current Indices Recover for Longer at High Solar Activity:
             A Data-Driven Dynamical Analysis of Solar Wind Forcing Events, 1996--2026},
  journal = {Journal of Geophysical Research: Space Physics},
  note    = {Submitted}
}
```

## License

Code: [MIT](LICENSE). Results, figures and the archived data package: [CC BY 4.0](results/LICENSE).

## Author

**Tardelli Ronan Coelho Stekel** · Federal Institute of São Paulo (IFSP), Campus Jacareí, Brazil · [ORCID 0000-0002-3135-3656](https://orcid.org/0000-0002-3135-3656)

Questions and issues: please open a [GitHub issue](https://github.com/tardellirs/storm-ring-current-dynamics/issues).
