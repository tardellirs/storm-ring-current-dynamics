# Reproduction targets. See README.md for what each level needs and how long it takes.
# B = bootstrap replicates, R = synthetic realizations; the values below are those of the paper.
# Run `uv sync --locked` once first. WORKERS sets the number of worker processes.

PY := uv run python
WORKERS ?= 15
W := --workers $(WORKERS)
Y0 ?= 1981
Y1 ?= 2026

.PHONY: test figures data events results main per_event overview robustness coverage \
        cycle_comparison solar_activity mechanism moderators decay_form selection calibration tables nofill \
        sensitivity recovery source_terms activity_clock insitu goes charge_exchange insitu_data goes_data stations stations_data

## Level 1: minutes, no download -------------------------------------------------------------
test:
	uv run --with pytest python -m pytest -q tests

figures:
	$(PY) scripts/figures.py
	$(PY) scripts/insitu/figure.py
	$(PY) scripts/goes/figure.py
	$(PY) scripts/stations/figure.py

tables:
	$(PY) scripts/tables_supplement.py

## Level 2: download and rebuild the analysis base --------------------------------------------
data:
	test -n "$(SUPERMAG_USER)" || (echo "set SUPERMAG_USER=<your SuperMAG user name>"; exit 1)
	$(PY) scripts/prepare/fetch_omni.py $(Y0) $(Y1)
	$(PY) scripts/prepare/fetch_smr.py $(SUPERMAG_USER) $(Y0) $(Y1)
	$(PY) scripts/prepare/fetch_catalogs.py 1976 2024
	$(PY) scripts/prepare/catalogs.py
	$(PY) scripts/prepare/build_5min.py $(Y0) $(Y1)
	$(PY) scripts/prepare/add_smr.py $(Y0) $(Y1)
	$(PY) scripts/prepare/add_dst.py $(Y0) $(Y1)
	$(PY) scripts/prepare/fetch_pcn.py 1996 $(Y1)
	$(PY) scripts/prepare/fetch_lyman_alpha.py

# In situ ions (Van Allen Probes, Arase; ~100 GB transferred, ~15 GB kept) and GOES magnetometers (~0.3 GB)
insitu_data:
	$(PY) scripts/insitu/fetch.py lists
	$(PY) scripts/insitu/fetch.py files --nconn 4

# Single SuperMAG stations (~290,000 station-days, about 9 h at 4 connections); needs SUPERMAG_USER
stations_data:
	test -n "$(SUPERMAG_USER)" || (echo "set SUPERMAG_USER to your SuperMAG user name"; exit 1)
	$(PY) scripts/stations/fetch.py inventory
	$(PY) scripts/stations/fetch.py geometry
	$(PY) scripts/stations/plan.py
	$(PY) scripts/stations/select_stations.py
	$(PY) scripts/stations/fetch.py download --baseline default --workers 4
	$(PY) scripts/stations/fetch.py download --baseline yearly --workers 4

goes_data:
	$(PY) scripts/goes/fetch.py all 4
	$(PY) scripts/goes/fetch.py merge

events:
	for t in 1 0.5 2; do $(PY) scripts/prepare/events.py $$t && $(PY) scripts/prepare/sir_hss.py $$t || exit 1; done

## Level 3: the analyses (multi-core) ---------------------------------------------------------
results: recovery main per_event overview robustness coverage cycle_comparison solar_activity mechanism \
         moderators decay_form selection calibration source_terms activity_clock stations insitu charge_exchange goes

main:
	for ix in SMR SYM_H Dst; do $(PY) scripts/main_fits.py $$ix 1000 $(WORKERS) || exit 1; done

per_event: main
	for ix in SMR SYM_H; do $(PY) scripts/per_event_fits.py $$ix 1000 $(WORKERS) || exit 1; done

overview:
	$(PY) scripts/solar_activity.py overview

robustness:
	$(PY) scripts/robustness.py SMR 1000 $(WORKERS)
	$(PY) scripts/robustness.py SMR 1000 $(WORKERS) thr0.5 thr2 sir_only cme_only sir_pre2025

coverage:
	$(PY) scripts/coverage_cycles.py SYM_H 32 150 $(WORKERS)
	$(PY) scripts/coverage_drivers.py SMR 32 150 $(WORKERS)

CC := $(PY) scripts/cycle_comparison.py
cycle_comparison: main
	$(CC) joint --B 1000 $(W)
	$(CC) storm_gain
	for c in matched_forcing common_window threshold monitor_boot; do $(CC) $$c --B 500 $(W) || exit 1; done
	for ix in SYM_H Dst; do $(CC) common_window --index $$ix --B 500 $(W) || exit 1; done
	for ix in SMR SYM_H; do $(CC) cycle_by_forcing --index $$ix --B 1000 $(W) || exit 1; done
	$(CC) by_forcing_bin --B 500 $(W)
	$(CC) block --B 1000 $(W)
	$(CC) block_long --B 500 $(W)
	$(CC) index_paired --B 1000 $(W)
	$(CC) monitor --index SYM_H --B 300 $(W)
	for c in isolated storm_subsets storm_subsets_common data_gaps shared_b explained_variance published_models; do \
	  $(CC) $$c --B 500 --R 100 $(W) || exit 1; done
	$(CC) descriptive --index SMR
	$(CC) matched_conditions
	$(CC) driver_mix
	$(CC) observed_storms --B 1000 $(W)
	$(CC) coupling_gaps --B 1000 $(W)
	$(CC) nonlinear_coupling --B 500 $(W)

SA := $(PY) scripts/solar_activity.py
solar_activity: per_event
	for ix in SMR SYM_H Dst; do $(SA) f107_tercile --index $$ix --B 500 $(W) && $(SA) f107_cycle --index $$ix --B 500 $(W) || exit 1; done
	$(SA) f107_moderator --B 500 $(W)
	for ix in SMR SYM_H Dst; do $(SA) f107_bins --index $$ix --B 1000 $(W) || exit 1; done
	$(SA) f107_strata --B 1000 $(W)
	$(SA) cycle22 --B 1000 $(W)
	for ix in SMR SYM_H Dst; do \
	  $(SA) epoch --index $$ix --B 2000 $(W) && $(SA) epoch_window --index $$ix --B 2000 $(W) && \
	  $(SA) exp_recovery --index $$ix --B 2000 $(W) && $(SA) diagnostics --index $$ix $(W) || exit 1; done
	$(SA) nested $(W)
	$(SA) identification --R 100 $(W)
	for ix in SMR SYM_H; do $(SA) storms --index $$ix --B 1000 $(W) && $(SA) cross_cycle --index $$ix --B 2000 $(W) || exit 1; done
	$(SA) event_regression --B 2000 $(W)
	$(SA) misspecified_decay --B 500 --R 100 $(W)
	for c in prior_activity local_time_sectors cycle_phase f107_cycle_window cycle22_complete rest_level_trend activity_vs_cycle; do \
	  $(SA) $$c --B 1000 $(W) || exit 1; done
	$(SA) cycle22_data
	$(SA) parameters --B 1000 $(W)
	for ix in SMR SYM_H; do $(SA) activity_controls --index $$ix --B 1000 $(W) || exit 1; done
	$(SA) rest_level --B 1000 $(W)
	$(SA) activity_balance --B 1000 $(W)
	$(SA) recovery_components --B 1000 $(W)
	$(SA) pre_event_level --B 1000 $(W)

ME := $(PY) scripts/mechanism.py
mechanism:
	for ix in SMR SYM_H; do $(ME) climate_scale --index $$ix --B 1000 $(W) || exit 1; done
	for c in electrojet_sectors electrojet_matched electrojet_controls polar_cap; do $(ME) $$c --B 1000 $(W) || exit 1; done
	$(ME) joint_sectors --B 500 $(W)
	$(ME) quiet_reference --B 500 $(W)

ST := $(PY) scripts/source_terms.py
source_terms:
	$(ST) post_forcing --B 500
	$(ST) injection_terms --B 500
	$(ST) loss_rate --index SMR --B 500
	$(ST) emulation --index SMR
	$(ST) merge
	$(ST) emulation_night

activity_clock:
	$(PY) scripts/activity_clock.py clock --B 500
	$(PY) scripts/activity_clock.py clock_bins --B 500

# Ion energy at L = 3-6 (needs insitu_data), charge exchange of the measured spectra, field at geosynchronous orbit
insitu:
	$(PY) scripts/insitu/passes.py data/insitu/passes --mepi-emax 110 --nproc $(WORKERS)
	$(PY) scripts/insitu/passes.py data/insitu/passes_mlat10 --missions arase --mepi-emax 110 --arase-mlat-max 10 --nproc $(WORKERS)
	$(PY) scripts/insitu/passes.py data/insitu/passes_full184 --missions arase --nproc $(WORKERS)
	for v in mlat10 full184; do mkdir -p data/insitu/passes_$${v}_all && cp -n data/insitu/passes/rbsp*.parquet data/insitu/passes_$${v}/*.parquet data/insitu/passes_$${v}_all/ || exit 1; done
	$(PY) scripts/insitu/crosscal.py --mepi-emax 110 --nproc $(WORKERS)
	$(PY) scripts/insitu/analyze.py --tag main --B 2000 --nproc $(WORKERS)
	$(PY) scripts/insitu/analyze.py --tag sens_notrendnorm --no-trendnorm --B 2000 --nproc $(WORKERS)
	for v in "--tag sens_preref --ref pre --no-k2" "--tag sens_night --night" "--tag sens_match11 --match11 --no-k2" \
	         "--tag sens_cefree --ce-free" "--tag sens_mlat10 --passes data/insitu/passes_mlat10_all --no-k2"; do \
	  $(PY) scripts/insitu/analyze.py $$v --B 1000 --nproc $(WORKERS) || exit 1; done
	$(PY) scripts/insitu/crosscal.py --mepi-emax inf --suffix _full184 --nproc $(WORKERS)
	$(PY) scripts/insitu/analyze.py --tag sens_arase184 --passes data/insitu/passes_full184_all --cal crosscal_full184.json --no-k2 --B 1000 --nproc $(WORKERS)
	$(PY) scripts/insitu/summarize.py

# Station test: rebuilt indices, late level, recovery time by latitude, local time, season and illumination
STN := $(PY) scripts/stations
stations:
	for s in main sectors bands; do $(STN)/build.py $$s || exit 1; done
	$(STN)/analyze.py --B 1000
	for s in all solstice bands; do $(STN)/fit_checks.py $$s --B 500 || exit 1; done

charge_exchange:
	$(PY) scripts/charge_exchange/loss_model.py --n 3000
	$(PY) scripts/charge_exchange/spectra.py
	$(PY) scripts/charge_exchange/measured.py --n 500

goes:
	$(PY) scripts/goes/extract.py
	$(PY) scripts/goes/analyze.py --B 500

MO := $(PY) scripts/moderators.py
moderators: main
	$(MO) moderators --B 500 $(W)
	$(MO) pressure_tercile --B 500 $(W)
	$(MO) density_speed --B 500 $(W)

DF := $(PY) scripts/decay_form.py
decay_form: per_event
	$(DF) decay_paired --B 2000 $(W)
	$(DF) tau_by_forcing --B 1000 $(W)
	$(DF) tau_tercile_null --index SYM_H --R 15 $(W)
	for ix in SYM_H SMR; do $(DF) intensity_null --index $$ix --R 50 $(W) || exit 1; done

SE := $(PY) scripts/selection.py
selection: per_event
	$(SE) ashna --B 1000 $(W)
	for ix in SMR SYM_H; do $(SE) selection_null --index $$ix --R 200 $(W) || exit 1; done
	$(SE) per_event_null --R 200 $(W)
	$(SE) heterogeneity --B 1000 --R 100 $(W)

CA := $(PY) scripts/calibration.py
calibration: per_event
	$(CA) cycle_calib_gauss --B 150 --R 200 $(W)
	$(CA) cycle_calib_resid --B 150 --R 200 $(W)
	$(CA) driver_calib --B 150 --R 500 $(W)
	$(CA) activity_coverage --B 200 --R 100 $(W)

## Sensitivity to the interpolation of solar wind speed (Table S20) -----------------------------
# Builds a second analysis base without V interpolation in data/proc_nofill and reruns the
# main SMR results on it into results/no_v_interpolation/.
NOFILL := RC_PROC=data/proc_nofill RC_RESULTS=results/no_v_interpolation RC_VFILL_MIN=0
nofill:
	mkdir -p data/proc_nofill
	$(NOFILL) $(PY) scripts/prepare/build_5min.py $(Y0) $(Y1)
	$(NOFILL) $(PY) scripts/prepare/add_smr.py $(Y0) $(Y1)
	$(NOFILL) $(PY) scripts/prepare/add_dst.py $(Y0) $(Y1)
	for t in 1; do $(NOFILL) $(PY) scripts/prepare/events.py $$t && $(NOFILL) $(PY) scripts/prepare/sir_hss.py $$t || exit 1; done

sensitivity:
	$(NOFILL) $(PY) scripts/main_fits.py SMR 1000 $(WORKERS)
	$(NOFILL) $(PY) scripts/per_event_fits.py SMR 1000 $(WORKERS)
	$(NOFILL) $(CC) joint --B 1000 $(W)
	$(NOFILL) $(CC) storm_gain
	$(NOFILL) $(CC) common_window --B 500 $(W)
	$(NOFILL) $(SA) f107_tercile --B 500 $(W)
	$(NOFILL) $(SE) selection_null --R 200 $(W)
	$(NOFILL) $(PY) scripts/sensitivity_vfill.py same_events --B 500 $(W)

recovery:
	$(PY) scripts/estimator_recovery.py
