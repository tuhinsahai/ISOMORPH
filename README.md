# ISOMORPH

A digital twin of a multi-echelon logistics network, plus a zero-shot
foundation-model evaluation pipeline. This repository accompanies the
paper [ISOMORPH: A Supply Chain Digital Twin for Simulation, Dataset Generation, and Forecasting Benchmarks](https://arxiv.org/pdf/2605.12768),
accepted to ICLR 2027.

<a href="https://huggingface.co/spaces/HyeminGu/ISOMORPH-demo"><font color="red"><strong>Interactive simulation environment</strong></font> for stress-testing supply chains under demand shocks, disruptions, and cascading transport congestion</a>

[![ISOMORPH demo](figure/isomorph_uad_jukj.gif)](https://huggingface.co/spaces/HyeminGu/ISOMORPH-demo)

---

## Updates

**12/20/2026** — Released the code for the revised paper: new forecast targets
and baselines, a new forward-UQ evaluation, calibration to real-world data, and
multivariate forecasting. The datasets are now distributed as a separate data
package (`ISOMORPH_data/`), hosted on Zenodo at [10.5281/zenodo.25464934](https://doi.org/10.5281/zenodo.25464934); see
[*Data layout*](#data-layout).

| Component | What changed | Where |
|-----------|--------------|-------|
| Network-state forecast targets | Besides demand, every rollout can be forecast on backlog, fill rate and edge utilization | `eval/extract_target.py`, `eval/data_utils.py` ([§8](#8-network-state-forecast-targets)) |
| Classical and in-domain baselines | SARIMA, ETS, PatchTST (trained per rollout) and seasonal naive, with the same interface as the foundation-model drivers | `eval/{arima,ets,patchtst,snaive}_run.py` ([§7](#7-classical-and-in-domain-baselines)) |
| MASE and confidence intervals | MASE at seasonal lags m ∈ {1, 7, 30} from saved forecasts; mean ± 95% CI over the 29-rollout cohort; MASE on ETTh1, Electricity and Weather | `eval/recompute_mase.py`, `eval/aggregate_ci.py`, `eval/benchmark_mase.py` ([§3](#3-foundation-model-zero-shot-evaluation), [§9](#9-mase-recomputation-and-ci-aggregation)) |
| Forward UQ | Replaced the Latin-hypercube forecast envelopes with coverage and weighted CRPS of each model's own predictive distribution on a K=20 subset of the cohort | `uq/compute_uq_metrics.py`, `uq/build_uq_tables.py` ([§4](#4-forward-uq-predictive-samples-on-the-k20-ensemble), [§10](#10-forward-uq-calibration-tables)) |
| Calibration to SupplyGraph | Simulator variant with replaceable demand, replenishment and dispatch modules; four calibration levels; 39 statistics compared against SupplyGraph | `simulator/Supplychaingeo_item50_calibrated.py`, `simulator/calibration_configs/`, `analysis/supplygraph_*.py` ([§11](#11-calibration-to-supplygraph)) |
| Multivariate forecasting | Moirai forecasts of each item's demand, on-hand inventory and backlog, separately and jointly | `eval/mv_*.py` ([§12](#12-multivariate-forecasting)) |
| Validation | Bullwhip tables for the cohort; ripple timing and bottleneck-migration tables for the edge-cut rollouts | `analysis/bullwhip_release.py`, `analysis/disruption_tables.py` ([§5](#5-validation)) |
| Results | Outputs of the scripts as reported in the paper | `results/` |

Other changes:

- `simulator/Supplychaingeo_item50_v2.py` is renamed `simulator/Supplychaingeo_item50_extended.py`. It keeps all of its options and adds `--demand_horizon`.
- The baseline and the 27 sweep rollouts are generated with `--demand_horizon 52560` and written under `data/output_mixture/<scenario>/seed2025/`, followed by `derive_edge_files.py` for the edge files ([§1](#1-generate-the-baseline-datasets), [§2](#2-generate-the-scenario-sweeps)).
- Lag-Llama, the LHS scripts (`uq/sample_lhs.py`, `uq/plot_uq_envelope.py`) and the figure scripts (`analysis/make_baseline_overview.py`, `analysis/make_scenario_family.py`, `analysis/bullwhip_analysis.py`) are removed. They are still in the history of this repository.
- `requirements.txt` adds `statsmodels` and `pyarrow` and drops Lag-Llama.

**08/05/2026** — Extended `simulator/Supplychaingeo_item50_v2.py` with three
scenario-control knobs and two new reproducible edge-cut example datasets.

| Extension | What it adds | Key knobs |
|-----------|--------------|-----------|
| Targeted edge cut | Zero the capacity of a chosen set of directed edges during a fixed day window, with an optional linear post-cut restore ramp | `--disable_edges`, `--disable_from_day`, `--disable_days`, `--restore_ramp_days` |
| Per-tier (s,S) overrides | Independent (s,S) scale per network tier (source, hub, T2–T5), layered on top of the global `--ss_scale` | `--ss_src`, `--ss_hub`, `--ss_tier2`, `--ss_tier3`, `--ss_tier4`, `--ss_tier5` |
| Configurable SKU count | Trim the active catalog to the first N of 50 SKUs for small-catalog experiments | `--n_items` |

The reservoir extension is now opt-in: omitting `--prod_rate_per_item` keeps plain
base-simulator source semantics (no RNG drift). A `--source_production` shortcut
sets the pure-faucet model (unlimited reservoir cap). Two edge-cut scenario
datasets — ripple disruption and bottleneck migration — are reproducible with
the commands in [§6](#6-extended-simulation-physical-realism-extensions).

**08/05/2026** — Added `simulator/Supplychaingeo_item50_v2.py`: an extended C=50
simulator with four physical-realism knobs on top of the baseline logic.

| Extension | What it adds | Key knobs |
|-----------|--------------|-----------|
| Supplier disruption | Bernoulli-onset outages of fixed length at each source node; disrupted sources skip replenishment and reservoir refill | `--disruption_p_onset`, `--disruption_length_days` |
| Finite source supply | Per-source raw-material reservoir that refills at a production rate and caps at a maximum level; outbound orders are capped at available reservoir units | `--prod_rate_per_item`, `--reservoir_cap_per_item`, `--init_frac` |
| Finite warehouse capacity | Each intermediate node has a total volumetric cap; replenishment orders are capped to remaining headroom | `--warehouse_cap_scale` |
| Stochastic edge transit | Per-shipment multiplicative Gaussian noise on the deterministic transit-time sum; clipped to ≥ 1 day | `--edge_tt_std_frac` |

Setting all extension knobs to their defaults (disruption off, reservoir off, no
warehouse cap, zero noise) exactly reproduces the base simulator.
Two additional output files are written: `reservoir_history.csv` and `source_availability.csv`.
See [§6](#6-extended-simulation-physical-realism-extensions) for usage.

---

The release contains six components:

1. The simulator that produces every released dataset
   (`simulator/`).
2. Zero-shot rolling-origin inference and metric scripts for three TSF
   foundation models: Chronos, Moirai, TimesFM (`eval/`).
3. The forward-UQ calibration pipeline: per-sample coverage and weighted
   CRPS of each model's own predictive distribution on the K=20 ensemble
   (`uq/`).
4. Validation scripts (bullwhip ratios, ripple and bottleneck tables)
   (`analysis/`).
5. The calibration of the simulator to SupplyGraph: a simulator variant with
   replaced modules (`simulator/`), the statistics and the scoring
   (`analysis/`) (§11).
6. The multivariate (joint versus separate) Moirai forecasting comparison
   (`eval/`) (§12).

The released datasets are distributed as a separate data package
(`ISOMORPH_data/`), hosted on Zenodo at [10.5281/zenodo.25464934](https://doi.org/10.5281/zenodo.25464934); see *Data layout*
below for where to place it.

## Layout

```
ISOMORPH/
├── README.md
├── requirements.txt
├── simulator/
│   ├── Supplychaingeo_item50.py             # canonical simulator, C=50 catalog
│   ├── Supplychaingeo_item50_extended.py    # extended: disruption + reservoir + warehouse cap + tt noise + edge cut + per-tier ss + n_items
│   ├── Supplychaingeo_item200.py            # same logic, C=200 catalog
│   ├── derive_edge_files.py                 # post-process: edge_list + edge_utilisation.npy + edge_saturation.npy
│   ├── Supplychaingeo_item50_calibrated.py  # C=50 simulator with replaced demand / replenishment / dispatch modules (§11)
│   └── calibration_configs/                 # the four calibration-ladder configurations, level_*.json (§11)
├── eval/
│   ├── {chronos,moirai,timesfm}_runner.py   # model wrappers
│   ├── {chronos,moirai,timesfm}_run.py      # CLI driver per model
│   ├── {arima,ets,patchtst,snaive}_run.py   # classical + in-domain + SN baselines (§7)
│   ├── {arima,ets}_runner.py                # ARIMA / ETS wrappers
│   ├── patchtst_model.py                    # PatchTST architecture + train loop
│   ├── snaive.py                            # seasonal-naive helpers (seasonal_denom, seasonal_naive_mae)
│   ├── extract_target.py                    # rollout -> per-target dataset dir; load_dataset(target=) supports 4 targets (§8)
│   ├── recompute_mase.py                    # per-cell tensors -> mase_multi.csv (§9)
│   ├── aggregate_ci.py                      # mase_multi.csv -> four-target CI tables (§9)
│   ├── benchmark_mase.py                    # MASE on ETTh1, Electricity and Weather from the shipped forecasts (§3)
│   ├── mv_build_channels.py                 # rollout -> multivariate channel tensor (§12)
│   ├── mv_moirai_run.py                     # Moirai under one channel grouping: separate or joint (§12)
│   ├── mv_summarize_mase.py                 # multivariate forecasts -> per-rollout and cohort tables (§12)
│   ├── data_utils.py                        # load_dataset, iter_test_windows
│   ├── metrics.py                           # per-channel MAE/RMSE at horizons
│   └── gift_style_mase.py                   # GIFT-Eval-style MASE aggregator
├── uq/
│   ├── compute_uq_metrics.py                # per-sample coverage + wCRPS on the K=20 ensemble (§4, §10)
│   └── build_uq_tables.py                   # -> tab_uq_coverage.tex, tab_uq_wcrps.tex (paper tables) (§10)
├── analysis/
│   ├── bullwhip_release.py                  # bullwhip tables (per tier, per node) (§5)
│   ├── disruption_tables.py                 # ripple timing + bottleneck share tables (§5)
│   ├── supplygraph_stats.py                 # the 39 per-item statistics of the SupplyGraph calibration (§11)
│   ├── supplygraph_targets.py               # SupplyGraph -> reference medians and interquartile bands (§11)
│   └── supplygraph_calibration.py           # rollouts -> properties in band per 221-day window (§11)
└── results/                                 # outputs of the scripts as reported in the paper
```

## Data layout

The datasets are shipped separately from the code, as the `ISOMORPH_data/`
package, which carries its own README. Download it from Zenodo,
[10.5281/zenodo.25464934](https://doi.org/10.5281/zenodo.25464934). Every script expects it at `data/`
in the root of this package, so place (or symlink) it there before running
anything:

```bash
ln -s /path/to/ISOMORPH_data data          # or: mv /path/to/ISOMORPH_data data
```

```
data/                                  (= ISOMORPH_data/)
├── output_mixture/<scenario>/         # 33 rollouts at C=50, T=7,300 daily steps, seed 2025:
│                                      #   27 sweep scenarios, static rollouts in <scenario>/seed2025/
│                                      #     (baseline + drift/shock/burst/cap/buffer/lt x4 + chaos_compound, chaos_burst)
│                                      #   + 2 dynamic edge-cut scenarios: ripple_scenario, bottleneck_scenario (§6)
│                                      #   + 4 extension examples: disruption_mid, reservoir_tight,
│                                      #     warehouse_cap2x, tt_noise10 (§6)
├── output_calibration/<level>/seed2025/   # calibration to SupplyGraph (§11), same schema, seed 2025:
│                                      #   level_I_prime_tuned, level_II_demand, level_III_replenishment,
│                                      #   level_IV_calibrated: the four ladder rollouts, 2,225 days
│                                      #   level_IV_calibrated_T7300: the calibrated configuration, 7,300 days
└── predictions/
    ├── network_state_forecast/        # forecast tensors and per-window summaries
    │                                  #   for the network-state benchmark (§9)
    ├── benchmarks/                    # forecast tensors and per-window seasonal errors on ETTh1,
    │                                  #   Electricity and Weather (§3)
    └── multivariate_forecast/<rollout>/   # channel tensors and Moirai forecasts, separate and joint (§12),
                                       #   for the 29 cohort rollouts and `calibrated`
```

The baseline rollout is `data/output_mixture/baseline/seed2025/`; every CLI
driver defaults `--dataset` to it. The 29-rollout forecasting cohort is the 27
sweep scenarios plus the two edge-cut scenarios; the four extension examples
are demonstrations of §6 and are outside the cohort.

Each rollout directory contains `daily_records`, `shipments`,
`service_summary`, `inventory_history`, `backlog_history`,
`intransit_history` (parquet), `demand_signals.npy` with
`demand_signals_cols.txt`, and `scenario.json` (the exact simulator knobs
used); the 29 cohort rollouts also carry `edge_list`, `edge_utilisation.npy`
and `edge_saturation.npy`. The simulator itself writes the tables as CSV
(§1, §2, §6) and `derive_edge_files.py` adds the three edge files; every
loader in this package accepts either CSV or parquet. Edge utilization
`U[t, e]` is the container volume the simulator consumed on edge `e` on day
`t` (units x per-item volume, charged to every edge of a shipment's path on
the dispatch day) divided by the edge's daily volume capacity `K_e V_e`, so it
lies in [0, 1]; the two last-mile capacities are back-solved per rollout from
the demand tensor the run was built with (§1). Extension rollouts additionally
carry `reservoir_history` and `source_availability`.

Three directories are created locally and are not part of the data package:

```
data/network_state_forecast_datasets/<rollout>_<target>/   # target-recast copies written by eval/extract_target.py (§8)
results/eval/network_state_forecast/predictions_samples/   # predictive-sample tensors for the K=20 forward-UQ ensemble (§4)
data/real_world/Dataset_of_supplyGraph/                    # SupplyGraph (Wasi et al., 2024), for §11 only; download it yourself
```

To reuse the shipped forecast tensors instead of running inference, link
them to the location the aggregation scripts read from:

```bash
mkdir -p results/eval/network_state_forecast
ln -s "$(pwd)/data/predictions/network_state_forecast" results/eval/network_state_forecast/predictions
```

## Conventions

- One step is one day. The released horizon is `T = 7,300`.
- All released runs use seed `2025`.

---

## 1. Generate the baseline datasets

C = 50 items:
```bash
python simulator/Supplychaingeo_item50.py \
    --days 7300 --demand_horizon 52560 --seed 2025 \
    --pipeline_mult 7 \
    --out_dir data/output_mixture/baseline/seed2025 \
    --scenario_name baseline
python simulator/derive_edge_files.py --scenario_dir data/output_mixture/baseline/seed2025
```

`--demand_horizon 52560` builds the demand-intensity tensor over 52,560
steps and truncates it to `--days`; the released baseline and the 27 sweep
rollouts were generated this way (the macro-shock start times and the
last-mile capacity back-solve depend on the tensor length), and the stored
`demand_signals.npy` is the 7,300-step prefix. Omit the flag to build the
tensor over `--days` only, as the two edge-cut rollouts of §6 do.
`derive_edge_files.py` builds the tensor with the same generator to obtain
the run's capacities, so it needs no extra argument.

C = 200 items (not part of the data package):
```bash
python simulator/Supplychaingeo_item200.py \
    --days 7300 --seed 2025 \
    --pipeline_mult 7 \
    --out_dir data/output_item200
```

Both use horizon `T = 7,300` and pipeline multiplier `m = 7`. The
released datasets ship with `m = 7`; the simulator's built-in default
is `m = 0`.

## 2. Generate the scenario sweeps

The mixture set covers the six one-at-a-time sweeps of the paper plus
two compound scenarios. All sweeps run on the C=50 simulator. Each
named scenario is reproduced by overriding the corresponding knobs
below; the remaining knobs stay at their baseline.

| Sweep      | Knobs perturbed                              | Settings                                              |
|------------|----------------------------------------------|-------------------------------------------------------|
| Drift      | `--phi_lo`, `--phi_hi`                       | `0.71, 0.86, 0.96, 0.99, 0.9993`                      |
| Shock      | `--shock_count_scale`, `--shock_height_scale`| `(0,1), (0.5,0.7), (1,1), (2,2), (3,4)`               |
| Burst      | `--burst_rate_scale`, `--burst_height_scale` | `(1,1), (1.5,2), (2,3), (3,4), (5,8)`                 |
| Edge cap   | `--containers_scale`                         | `0.3, 0.6, 1.0, 1.5, 2.5`                             |
| Buffer     | `--ss_scale`                                 | `0.1, 0.2, 0.5, 0.75, 1.0`                            |
| Lead time  | `--leadtime_scale`                           | `1.0, 2.0, 5.0, 10.0, 20.0`                           |

Two compound scenarios used in the foundation-model evaluation:

| Scenario        | Overrides                                                              |
|-----------------|------------------------------------------------------------------------|
| `chaos_compound`| `phi_lo=0.96, phi_hi=0.98, shock_count_scale=3, shock_height_scale=4`  |
| `chaos_burst`   | `phi_lo=0.96, phi_hi=0.98, burst_rate_scale=3, burst_height_scale=4`   |

Example (drift_mid):
```bash
python simulator/Supplychaingeo_item50.py \
    --days 7300 --demand_horizon 52560 --seed 2025 --pipeline_mult 7 \
    --phi_lo 0.95 --phi_hi 0.97 \
    --out_dir data/output_mixture/drift_mid/seed2025 \
    --scenario_name drift_mid
python simulator/derive_edge_files.py --scenario_dir data/output_mixture/drift_mid/seed2025
```

## 3. Foundation-model zero-shot evaluation

Each model has a thin wrapper (`*_runner.py`) and a CLI driver
(`*_run.py`) that performs rolling-origin inference and writes
per-channel metrics. All three models share `L=512`, `H=30`,
`stride=30`, `num_samples=20` (TimesFM uses its deterministic quantile
head).

Run one model on one dataset:
```bash
python eval/chronos_run.py \
    --root data \
    --dataset output_mixture/baseline/seed2025 \
    --model_id amazon/chronos-t5-base \
    --L 512 --H 30 --stride 30 \
    --num_samples 20 --channel_batch 16 \
    --out results/eval/baseline_and_scenarios
```

Substitute `chronos_run.py` with `moirai_run.py` or `timesfm_run.py`, and the corresponding `--model_id`:

| Driver           | `--model_id`                                       |
|------------------|----------------------------------------------------|
| `chronos_run.py` | `amazon/chronos-t5-base`                           |
| `moirai_run.py`  | `Salesforce/moirai-1.1-R-base`                     |
| `timesfm_run.py` | `google/timesfm-2.0-500m-pytorch`                  |

To run on a scenario rollout, point
`--dataset output_mixture/<scenario>` and pass
`--label <scenario>`.

The paper's MASE tables come from the per-rollout pipeline of §9.
`eval/gift_style_mase.py` is a convenience aggregator (geometric mean over
channels of MAE relative to seasonal naive on the baseline rollout).

**Standard TSF benchmarks (ETTh1, Electricity, Weather).** The benchmark
rows of the main results table are reproduced from the shipped forecasts
(CPU, a few seconds):

```bash
python eval/benchmark_mase.py        # -> results/eval/benchmarks/benchmark_mase.csv
```

`data/predictions/benchmarks/` holds, per dataset and model, the forecast
tensors of the three foundation models (same drivers and settings as above,
at the native frequency: hourly for ETTh1 and Electricity, 10-minute for
Weather; test split = last 15%), and per dataset the seasonal error of each
window: the mean absolute lag-`m` difference over the 512-step context before
the window, with `m = 24` (ETTh1, Electricity) and `m = 144` (Weather).
MASE at horizon `h` is the MAE over the first `h` steps divided by that
seasonal error, averaged over all (window, channel) cells; `agg` is the
geometric mean over the four horizons. The benchmark datasets themselves are
third-party and not redistributed.

## 4. Forward UQ: predictive samples on the K=20 ensemble

Forward UQ propagates parameter uncertainty through the simulator and the
forecaster: each of K=20 scenario rollouts of the cohort is forecast
zero-shot, and the model's *own* predictive distribution at every (rollout,
window, channel) cell is scored against that rollout's truth. No extra
rollouts are simulated; the ensemble is a subset of the 29-rollout cohort,
chosen so that every knob family stays represented:

| Group | Rollouts |
|-------|----------|
| eleven strongest | `shock_hi shock_xhi burst_xhi burst_extreme cap_0.3 inv_0.1 lt_20.0 chaos_compound chaos_burst ripple_scenario bottleneck_scenario` |
| nine mid-strength | `drift_mid drift_hi burst_mid cap_0.6 cap_1.5 inv_0.2 inv_0.5 lt_5.0 lt_10.0` |

The membership is the `K20` constant in `uq/compute_uq_metrics.py`.

The three foundation-model drivers accept `--save_samples`, which stores the
predictive atoms next to the point forecast in the tensor file: Chronos and
Moirai save their sample paths as `y_pred_samples` (W, S, H, C); TimesFM has
a deterministic quantile head and saves its nine deciles as
`y_pred_quantiles` (W, H, C, 9). Run every (model, rollout, target) cell of
the ensemble once with the same settings as §3 and §8 (recast directories
for the three network-state targets):

```bash
K20="shock_hi shock_xhi burst_xhi burst_extreme cap_0.3 inv_0.1 lt_20.0 chaos_compound chaos_burst \
     ripple_scenario bottleneck_scenario drift_mid drift_hi burst_mid cap_0.6 cap_1.5 inv_0.2 inv_0.5 lt_5.0 lt_10.0"
OUT=results/eval/network_state_forecast/predictions_samples
for r in $K20; do
    for target in demand backlog fill_rate edge_util; do
        src=data/network_state_forecast_datasets/${r}_${target}
        python eval/chronos_run.py --scenario_path $src --label ${r}_${target} \
            --L 512 --H 30 --stride 30 --num_samples 20 --channel_batch 16 --save_samples --out $OUT
        python eval/moirai_run.py  --scenario_path $src --label ${r}_${target} \
            --L 512 --H 30 --stride 30 --num_samples 100 --batch_size 4 --patch_size 32 --save_samples --out $OUT
        python eval/timesfm_run.py --scenario_path $src --label ${r}_${target} \
            --L 512 --H 30 --stride 30 --save_samples --out $OUT
    done
done
```

These 240 sample-tensor files are large and are not part of the data package;
the tables computed from them (§10) are in `results/eval/forward_uq/`.

## 5. Validation

Bullwhip ratios per node and per tier:
```bash
python analysis/bullwhip_release.py                     # default: 29-rollout cohort
python analysis/bullwhip_release.py --roots DIR [DIR ...] # any set of rollout dirs
```

Ripple timing and bottleneck-migration tables from the two edge-cut rollouts
(written to `results/disruption/`):
```bash
python analysis/disruption_tables.py
```

## 6. Extended simulation (physical-realism extensions)

`Supplychaingeo_item50_extended.py` wraps the C=50 network with seven additional
knobs — four physical-realism extensions and three scenario-control extensions.
All baseline scenario knobs (`--phi_lo`, `--phi_hi`, etc.) are preserved unchanged.

Run the baseline with all extensions disabled (reproduces base output):
```bash
python simulator/Supplychaingeo_item50_extended.py \
    --days 7300 --seed 2025 \
    --pipeline_mult 7 \
    --out_dir data/output_mixture/baseline_ext \
    --scenario_name baseline_ext
```

Enable supplier disruptions (each source goes down for 30 days with prob 0.001/day):
```bash
python simulator/Supplychaingeo_item50_extended.py \
    --days 7300 --seed 2025 --pipeline_mult 7 \
    --disruption_p_onset 0.001 --disruption_length_days 30 \
    --out_dir data/output_mixture/disruption_mid \
    --scenario_name disruption_mid
```

Enable finite source supply (production rate 75 units/item/day, reservoir capped at 2000):
```bash
python simulator/Supplychaingeo_item50_extended.py \
    --days 7300 --seed 2025 --pipeline_mult 7 \
    --prod_rate_per_item 75.0 --reservoir_cap_per_item 2000.0 \
    --out_dir data/output_mixture/reservoir_tight \
    --scenario_name reservoir_tight
```

Enable finite warehouse capacity (cap each intermediate node at 2× target-inventory volume):
```bash
python simulator/Supplychaingeo_item50_extended.py \
    --days 7300 --seed 2025 --pipeline_mult 7 \
    --warehouse_cap_scale 2.0 \
    --out_dir data/output_mixture/warehouse_cap2x \
    --scenario_name warehouse_cap2x
```

Enable stochastic transit times (10 % coefficient of variation on each shipment):
```bash
python simulator/Supplychaingeo_item50_extended.py \
    --days 7300 --seed 2025 --pipeline_mult 7 \
    --edge_tt_std_frac 0.1 \
    --out_dir data/output_mixture/tt_noise10 \
    --scenario_name tt_noise10
```

### Edge-cut scenarios (ripple disruption and bottleneck migration)

Use `--disable_edges` to zero the capacity of one or more directed edges during
a fixed day window. An optional `--restore_ramp_days` linearly restores capacity
after the cut ends. The two canonical edge-cut datasets:

Ripple disruption — Nashville→Atlanta link cut for 60 days starting on day 6500:
```bash
python simulator/Supplychaingeo_item50_extended.py \
    --days 7300 --seed 2025 --pipeline_mult 7.0 \
    --phi_lo 0.999 --phi_hi 0.9996 \
    --base_lambda_lo 80.0 --base_lambda_hi 250.0 \
    --containers_scale 1.0 --ss_scale 1.0 --leadtime_scale 1.0 \
    --shock_count_scale 1.0 --shock_height_scale 1.0 \
    --burst_rate_scale 1.0 --burst_height_scale 1.0 \
    --scenario_name ripple_scenario \
    --disable_edges "Nashville,Atlanta" \
    --disable_from_day 6500 --disable_days 60 \
    --out_dir data/output_mixture/ripple_scenario
```

Bottleneck migration — Atlanta→Memphis link cut for 60 days starting on day 6500:
```bash
python simulator/Supplychaingeo_item50_extended.py \
    --days 7300 --seed 2025 --pipeline_mult 7.0 \
    --phi_lo 0.999 --phi_hi 0.9996 \
    --base_lambda_lo 80.0 --base_lambda_hi 250.0 \
    --containers_scale 1.0 --ss_scale 1.0 --leadtime_scale 1.0 \
    --shock_count_scale 1.0 --shock_height_scale 1.0 \
    --burst_rate_scale 1.0 --burst_height_scale 1.0 \
    --scenario_name bottleneck_scenario \
    --disable_edges "Atlanta,Memphis" \
    --disable_from_day 6500 --disable_days 60 \
    --out_dir data/output_mixture/bottleneck_scenario
```

### Per-tier (s,S) overrides

Use `--ss_src`, `--ss_hub`, `--ss_tier2`–`--ss_tier5` to set independent
safety-stock scales per network tier, layered on top of the global `--ss_scale`:

```bash
python simulator/Supplychaingeo_item50_extended.py \
    --days 7300 --seed 2025 --pipeline_mult 7 \
    --ss_scale 1.0 --ss_hub 0.5 --ss_tier2 0.3 \
    --out_dir data/output_mixture/ss_staircase \
    --scenario_name ss_staircase
```

All seven extensions can be combined freely. Every active knob is recorded
in `scenario.json` alongside the baseline knobs for full provenance.

## 7. Classical and in-domain baselines

Drop-in substitutes for the foundation-model runners of §3, sharing the
same CLI contract (`--root`, `--dataset`, `--out`, `--L`, `--H`,
`--stride`) and per-channel MAE CSV schema
(`model, dataset, channel, metric, h, value`).

```bash
python eval/arima_run.py    --root data --dataset output_mixture/baseline/seed2025   # SARIMA(1,1,1)(1,0,1)_7
python eval/ets_run.py      --root data --dataset output_mixture/baseline/seed2025   # ETS(A,A,A)_7
python eval/patchtst_run.py --root data --dataset output_mixture/baseline/seed2025   # trained on rollout's train slice
python eval/snaive_run.py   --root data --dataset output_mixture/baseline/seed2025 --m 7   # also --m 1 or --m 30
```

Seasonal-naive helpers used by both `snaive_run.py` and
`gift_style_mase.py` live in `eval/snaive.py` (`seasonal_denom`,
`seasonal_naive_mae`) so any downstream aggregator can `import` them
and evaluate at arbitrary `m ∈ {1, 7, 30}` without duplicating logic.

## 8. Network-state forecast targets

The forecasting runners default to `demand`. The three other
network-state targets (`backlog`, `fill_rate`, `edge_util`) are
available in two ways.

Programmatic (pass `target=` to `data_utils.load_dataset`):
```python
from data_utils import load_dataset
split = load_dataset("data/output_mixture/baseline/seed2025", target="backlog")
```

Preprocessing (for use with the CLI runners unchanged). Materialize a
target-recast dataset directory with `extract_target.py`, then point
any runner at it:
```bash
python eval/extract_target.py --src data/output_mixture/baseline/seed2025 \
    --dst data/network_state_forecast_datasets/baseline_backlog --target backlog
python eval/chronos_run.py --root data --dataset network_state_forecast_datasets/baseline_backlog
```

Supported targets: `demand`, `backlog`, `fill_rate`, `edge_util`. Both
paths delegate to the same four loader functions in `data_utils.py`,
so the extracted directory and the direct load return the same
`(T, n_channels)` matrix.

## 9. MASE recomputation and CI aggregation

Post-hoc MASE is computed from saved prediction tensors at three
seasonal lags (`m ∈ {1, 7, 30}`) and four horizons
(`h ∈ {1, 7, 14, 30}`):

```bash
python eval/recompute_mase.py   # per-cell tensors + datasets -> mase_multi.csv
python eval/aggregate_ci.py     # mase_multi.csv -> tab_combined_ci_*.tex
```

`recompute_mase.py` walks every `(model, rollout, target)` triple
present under `results/eval/network_state_forecast/predictions/` —
a **flat** directory (all four targets' `*_tensors.npz`/`*_summary.csv`
files together, distinguished only by the `_<target>_` segment of the
filename, e.g. `chronos_t5_base_burst_extreme_fill_rate_summary.csv`)
— loads each tensor file plus the matching target-recast dataset from
`data/network_state_forecast_datasets/<rollout>_<target>/`, and writes
a single long-form CSV (`mase_multi.csv`) with one row per
`(model, rollout, target, h, m)` cell. (`--pred`/`--datasets`/`--out`
default to this in-repo layout; override them if you're pointing at a
different working directory.)

For edge utilization, `recompute_mase.py` also masks cells whose in-context
seasonal error is below 0.01 (`--se_tol edge_util=0.01`, the default):
these are windows on saturated edges where the series sits at capacity, so
MASE is undefined in practice; 11% of edge-utilization cells. The other
targets keep the exact-zero rule.

`aggregate_ci.py` reads that CSV and emits, per target, a LaTeX
snippet with mean ± 95% Student-t CI across the 29-rollout cohort
(1 baseline + 24 one-knob variants + 2 compound stress + 2
dynamic-disruption scenarios). Cohort composition is baked into every
caption. The `Agg.` column is the geometric mean of a rollout's MASE over
the four horizons, reported like every other column as mean ± 95%
Student-t CI across rollouts (the SN MAE reference row uses the arithmetic
mean of its per-horizon values).

## 10. Forward-UQ calibration tables

From the sample tensors of §4:

```bash
python uq/compute_uq_metrics.py     # coverage_persample*.csv + crps_persample*.csv
python uq/build_uq_tables.py        # tab_uq_coverage.tex + tab_uq_wcrps.tex
```

Per cell (window, horizon, channel) of one rollout, `compute_uq_metrics.py`
checks whether the truth lies inside the model's own `[P10, P90]` interval
(nominal 80%; 90% and 95% are also written for the sample-based models) and
computes the sample CRPS `mean|s - y| - 0.5 mean|s_i - s_j|`, treating
TimesFM's nine deciles as nine equal-weight atoms. Coverage is averaged per
rollout and reported as mean +/- 95% Student-t CI across the K=20 rollouts;
weighted CRPS is `sum CRPS / sum |y|` pooled over every cell of the ensemble
at each horizon. Coverage uses the raw predictive interval; for CRPS the
fill-rate atoms are first clipped to `[0, 1]` (`--clip` selects the policy).
The two `.tex` files are the paper's forward-UQ tables verbatim; the
shipped copies are in `results/eval/forward_uq/`.

## 11. Calibration to SupplyGraph

Reproduces the appendix section *Calibrating ISOMORPH to SupplyGraph*: the
calibration ladder, the parameters of the replaced modules, and the
property-by-property comparison of the calibrated configuration.

```bash
python analysis/supplygraph_calibration.py | tee results/supplygraph_calibration/score_rollouts.txt
```

CPU, about 2 minutes. The script scores the 29 library rollouts and the four
ladder rollouts against the SupplyGraph interquartile bands
(`results/supplygraph_calibration/supplygraph_targets.json`). It prints the
number of properties in band per rollout as `median (min-max)` over 221-day
windows, then every property of the calibrated configuration next to its band,
and writes `results/supplygraph_calibration/score_rollouts.json`.

| Level (paper) | Rollout | What changes |
|---|---|---|
| Library | the 29 cohort rollouts in `data/output_mixture/` | scenario knobs only |
| I | `data/output_mixture/baseline/seed2025` | released configuration |
| I' | `data/output_calibration/level_I_prime_tuned/seed2025` | released mechanisms, parameters tuned |
| II | `data/output_calibration/level_II_demand/seed2025` | demand module replaced |
| III | `data/output_calibration/level_III_replenishment/seed2025` | + base-stock replenishment at the nine intermediate nodes |
| IV | `data/output_calibration/level_IV_calibrated/seed2025` | + order-based dispatch: the calibrated configuration |

| Paper table | Output |
|---|---|
| Calibration ladder, column *Matched (of 39)* | the `median (min-max)` lines; the *Library* row is the range of the 29 `lib_*` medians, level I is `lib_baseline` |
| Calibrated parameters of the three replaced modules | `simulator/calibration_configs/level_IV_calibrated.json`; formulas in `simulator/Supplychaingeo_item50_calibrated.py` (`build_nb_weekly`, `make_base_stock_replenish`, dispatch rule `ma_fulfill`) |
| Calibrated configuration vs. SupplyGraph; cross-stage statistics | the per-property block printed for `level_IV_calibrated` |

The ladder rollouts are shipped (2,225 days, seed 2025). To generate them
(CPU, 1-2 minutes each; the 7,300-day run of the calibrated configuration,
used in §12, takes about 5 minutes):

```bash
for L in level_I_prime_tuned level_II_demand level_III_replenishment level_IV_calibrated; do
  python simulator/Supplychaingeo_item50_calibrated.py --config simulator/calibration_configs/$L.json \
         --write_rollout data/output_calibration/$L/seed2025
done
python simulator/Supplychaingeo_item50_calibrated.py --config simulator/calibration_configs/level_IV_calibrated.json \
       --days 7300 --write_rollout data/output_calibration/level_IV_calibrated_T7300/seed2025
```

`Supplychaingeo_item50_calibrated.py` imports `Supplychaingeo_item50.py` and
replaces the demand process, the replenishment policy and the dispatch rule at
run time. It writes CSV tables; the shipped rollouts are the same tables
stored as parquet. The script also offers module variants that the four
configurations do not select (for example other dispatch rules).

To compute the SupplyGraph reference values, copy the folder
`Raw Dataset/Homogenoeus/` of the SupplyGraph repository
(https://github.com/shashankwasi/SupplyGraph; Wasi et al., 2024; not
redistributed here) to `data/real_world/Dataset_of_supplyGraph/` and run
`python analysis/supplygraph_targets.py`.

**Definitions.**
- *Statistics* (`analysis/supplygraph_stats.py`): 39 properties, 11 per stage
  for Sales Order, Delivery and Factory Issue, 4 bullwhip ratios and 2
  lead-lags. The same functions are applied to SupplyGraph and to ISOMORPH.
- *Stage mapping*: Sales Order = destination demand; Delivery = shipments
  dispatched from the two last-mile nodes to the destination; Factory Issue =
  shipments dispatched from the three source nodes.
- *Window*: after a 400-day warm-up, a rollout is cut into consecutive 221-day
  windows (the length of SupplyGraph): 8 windows for the ladder rollouts, 31
  for the library rollouts.
- *In band*: a property is in band on a window when the rollout's median
  across items lies within SupplyGraph's interquartile range across SKUs; a
  lead-lag is in band when it equals the SupplyGraph value.
- *SupplyGraph SKUs*: a SKU enters a stage when it has at least 60 non-zero
  days in that stage (29 SKUs for Sales Order and Delivery, 28 for Factory
  Issue).

**How the parameters were obtained.** The parameter values in
`simulator/calibration_configs/` were selected, separately for each level,
within the ranges listed in `Supplychaingeo_item50_calibrated.py`
(`BOUNDS`, `CHOICES`). Configurations were compared on a single 221-day window
(seed 2025, after a 400-day warm-up) by the share of properties in band,
minus half the mean normalized distance of the properties to their bands,
minus a penalty when the fill rate fell below 0.85. The reported numbers are
computed by `analysis/supplygraph_calibration.py` on eight consecutive windows
of a separate 2,225-day run of each configuration.

## 12. Multivariate forecasting

Reproduces the appendix section *Multivariate forecasting*: Moirai forecasts
each item's demand, on-hand inventory and backlog either separately (`uni`)
or jointly as one three-variate series (`item3`), and the table reports the
change in MASE.

```bash
# CPU, about 1 minute each
python eval/mv_summarize_mase.py --configs item3
python eval/mv_summarize_mase.py --configs item3 --rollouts calibrated \
       --out results/eval/multivariate_forecast/calibrated
```

The first command reads the shipped forecasts of the 29 cohort rollouts in
`data/predictions/multivariate_forecast/<rollout>/` (`channels.npz`,
`pred_uni.npz`, `pred_item3.npz`) and writes
`results/eval/multivariate_forecast/cohort/`; the second does the same for the
calibrated configuration of §11.

| Paper table row | Output |
|---|---|
| *Cohort* rows | `cohort/cohort.csv`, column `mean_change_pct` (`n_live` = rollouts included) |
| *cap_0.3* row | `cohort/per_rollout.csv`, rollout `cap_0.3`, target `backlog`, column `change_pct` |
| *Calibrated* rows | `calibrated/per_rollout.csv`, column `change_pct` |

To run the forecasts (one 2080 Ti, about 5 minutes per rollout for both
groupings):

```bash
R=data/output_mixture/cap_0.3/seed2025                       # any cohort rollout
O=data/predictions/multivariate_forecast/cap_0.3
python eval/mv_build_channels.py --rollout $R --edge_dir $R --out $O/channels.npz
python eval/mv_moirai_run.py --channels $O/channels.npz --config uni   --out $O/pred_uni.npz   --seed 0
python eval/mv_moirai_run.py --channels $O/channels.npz --config item3 --out $O/pred_item3.npz --seed 0

# calibrated configuration (edge utilization is derived from the shipments)
R=data/output_calibration/level_IV_calibrated_T7300/seed2025
O=data/predictions/multivariate_forecast/calibrated
python eval/mv_build_channels.py --rollout $R --out $O/channels.npz
```

`mv_moirai_run.py` uses Moirai-1.1-R-base with the protocol of §3:
chronological 70/15/15 split, context 512, horizon 30, 36 rolling windows, 20
samples, point forecast = median. The cohort forecasts were sampled with
`--seed 0`. The calibrated forecasts were sampled without a fixed seed, so
running them again reproduces the shipped values up to sampling noise.

**Definitions.**
- *Statistic*: per rollout, target and horizon `h`,
  `100 * (mean MASE_joint - mean MASE_separate) / mean MASE_separate`, with
  MASE = MAE over the first `h` steps divided by the lag-1 in-context error
  (`--m 1`). Both forecasts are compared on the same (window, item) cells;
  cells with zero in-context error are dropped. Negative means the joint
  forecast is better.
- *Inclusion*: a target enters a rollout's statistics only if it is not
  constant over the 30-day horizon in at least half of the (window, item)
  cells (`--rule frac50`). This keeps demand in 29 rollouts, on-hand in 25 and
  backlog in 5.
- *Cohort*: mean of the per-rollout change over the included rollouts.

## Environment

The runs in the paper used Python 3.12, PyTorch with CUDA, and a single
NVIDIA RTX 2080 Ti. Install dependencies with:

```bash
pip install -r requirements.txt
```

A single 2080 Ti is sufficient for every run in the paper: about 22 GPU
hours for the forecasting evaluation and 7 for the forward-UQ scoring.


## Acknowledgements

This material is based upon work of the authors supported by the Defense
Advanced Research Projects Agency (DARPA) under Agreement No.
HR00112590112. Approved for public release; distribution is unlimited.


## Citation

If you use this repository or dataset, please cite:

```bibtex
@inproceedings{zhang2026isomorph,
      title={ISOMORPH: A Supply Chain Digital Twin for Simulation, Dataset Generation, and Forecasting Benchmarks},
      author={Zhizhen Zhang and Hyemin Gu and Benjamin J. Zhang and Daniel Elenius and Michael Tyrrell and Theo J. Bourdais and Houman Owhadi and Markos A. Katsoulakis and Tuhin Sahai},
      booktitle={International Conference on Learning Representations},
      year={2027},
      url={https://arxiv.org/abs/2605.12768},
      note={Accepted at ICLR 2027}
}
```

## Licence

- Code: MIT.
- Outputs generated by running the scripts (datasets, tables): CC-BY-4.0.
