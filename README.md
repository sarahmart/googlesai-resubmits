# epihub-resubmits

An external rebuild of the weekly pipeline behind the `Google_SAI` influenza and
RSV ensemble submissions to CDC's [FluSight](https://github.com/cdcepi/FluSight-forecast-hub)
and [RSVHub](https://github.com/CDCgov/rsv-forecast-hub), reproducing Martinson
et al. (2026), [arXiv:2605.16238](https://arxiv.org/abs/2605.16238).

Built from public sources only. The published GoogleHub archive supplies the forecasting models.

COVIDHub is out of scope: `Google_SAI-Ensemble` is still submitting and is
not included here.

## Status

| Pathogen | Hub model | State |
|---|---|---|
| Influenza | `Google_SAI-FluEns` | **Submitting.** First submission of 2026-27 pushed for reference date 2026-11-21. |
| RSV | `Google_SAI-RSVEns` | **Submitting.** First submission of 2026-27 pushed for reference date 2026-11-28. |

Hospital-admission targets only (`wk inc flu hosp`, `wk inc rsv hosp`). 

## Layout

| Path | Purpose |
|---|---|
| `run_week.py` | **For weekly submissions** |
| `models/upstream/` | Pinned, unmodified copy of the ERA model archive (`models/UPSTREAM_SHA`, hashes in `models/UPSTREAM_SHA_LST.txt`) |
| `models/patched/` | Generated runnable models — gitignored, never hand-edit |
| `pipeline/` | Submission steps |
| `config/` | Per-hub settings and the ensemble component lists (`flu.yaml`, `rsv.yaml`) |
| `tests/` | Regression tests |
| `data/` | Generated inputs, forecasts and ensembles — gitignored |

## Setup

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python pipeline/patch_models.py
```

`requirements.txt` pins every dependency exactly, including `pandas==2.3.3`, which is needed to run the ERA generated model codes from GoogleHub (not compatible with pandas 3 as is).

`patch_models.py` regenerates `models/patched/` and must be re-run after any change to the patcher or to `pipeline/epi_runtime.py`. 

## Automated weekly run

GitHub Actions starts both forecasts on **Wednesdays at 13:15 New York time**.
The flu phase comes from `config/flu.yaml`.

### One-time setup

1. Use existing GitHub forks of `cdcepi/FluSight-forecast-hub` and `CDCgov/rsv-forecast-hub`, keeping the original repo names.
2. Create a fine-grained personal access token for the two fork repos. Grant **Contents → Read and write**. In the **pipeline repository**, save it under **Settings → Secrets and variables → Actions → New repository secret** as `FORECAST_FORK_TOKEN`.

### Weekly approval

The workflow waits for NHSN observations through the Saturday **before** the reference date. It checks every 15 minutes for up to three hours. Flu and RSV then run independently.

1. For each forecast, download the review bundle and open the PNG. The bundle also contains the validated CSV and its NHSN provenance.
2. If the plot looks right, follow **Review and create pull request** for that hub.

## Manual weekly run

Deadline is **23:00 ET on the Wednesday before the reference date** for both hubs. The NHSN release lands that same Wednesday, usually around midday ET. The reference date is always the **upcoming Saturday**.

Check that data has been released before launching runs: https://data.cdc.gov/Public-Health-Surveillance/Weekly-Hospital-Respiratory-Data-HRD-Metrics-by-Ju/mpgq-jmmr/about_data. 

Run for both flu and RSV:

```bash
./.venv/bin/python run_week.py --pathogen flu --reference_date 2026-12-05
./.venv/bin/python run_week.py --pathogen rsv --reference_date 2026-12-05
```

This will:
* build the target inputs
* build the ILINet extracts
* run every component named in `config/<pathogen>.yaml` concurrently
* ensemble their outputs 
* validate the result
* plot forecasts for visual checking
* print the filename for CDC hub submission
* fail loudly on any anomaly before ensembling remaining models -- this would require a manual fix

Roughly 10-15 minutes on a standard laptop. 
`--skip_inputs` reuses what is on disk for re-running after a failure; `--jobs` caps concurrency.

### Reviewing the check plot

`plot_forecasts.py` draws one panel per jurisdiction: the observed series since August, the ensemble median, and the 50% and 95% intervals. **Look at it before pushing to the CDC hubs.** 

What to look for:
- The fan should continue the observed trend (median should not collapse to zero). 
- The latest observed point is drawn as an open circle because it is provisional. Apparent sharp drops are usually incomplete reporting. The latest observed date printed at the top of the plot should be LAST Saturday (the last reporting week), and the first horizon (horizon 0) should be the UPCOMING Saturday.
- Intervals should widen with horizon.
- The dashed line is the previous season's peak for that jurisdiction, for scale; `↑ n` means that peak is above the panel.

### Submitting

For a local run, add the current week's CSV directly under `model-output/<model_id>/` to the relevant fork. Open a pull request against the hub's `main`.

## Component selection

`pipeline/select_components.py` does greedy forward selection on log WIS against the archived 2025-26 forecasts, with three temporally ordered blocks: one orders components, one chooses how many, one reports and is never consulted until the set is fixed.

Influenza carries **two phase-specific sets** and a `phase:` key in
`config/flu.yaml`. **This switch is manual.** Nothing detects the peak; the phase must be manually changed from `phase: ascent` to `phase: decline` once the season has turned.
Timing is forgiving — on 2025-26 every switch lag from 0 to 8 weeks after the peak beat a single broad ensemble, and the best was a 3 week lag.

## Data sources

| Source | Used for |
|---|---|
| NHSN Weekly Hospital Respiratory Data, Socrata `mpgq-jmmr` (**preliminary**) | Weekly admissions, all pathogens |
| NSSP ED Visit Trajectories, Socrata `rdmq-nq56` | `percent_visits_rsv`, RSV only |
| Delphi Epidata `fluview` | ILINet extracts, both pathogens |
| Hub `auxiliary-data/locations.csv` | Jurisdictions and populations |
