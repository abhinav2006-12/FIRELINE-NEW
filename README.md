# Fireline

## Team
- **Team Name**: ETERNALS
- **Team ID**: OTY057
- **Members**: ABHINAV P R, ANFAS K

## Overview
Fireline is an offline wildfire spread simulator, ignition-risk predictor, and suppression tasking benchmark built to [SPEC.md](SPEC.md). On a 64×64 grid (100 m cells, 1 cell = 1 ha, 10-minute steps), a Numba-accelerated probabilistic cellular automaton simulates wind-, slope-, moisture-, and fuel-driven fire propagation. Ground suppression units with finite speed, charges, radius, and cooldown operate under a hard invariant forbidding entry into burning cells. A baseline nearest-burning policy is compared over 30 paired seeds against a front/flank perimeter scorer augmented by a LightGBM risk model and solved with the Hungarian algorithm, with an interactive Streamlit + Plotly dashboard for inspection.

## Setup and Run
Verified environment: **Python 3.12.10** on Windows (`pyproject.toml` declares `>=3.10`).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Windows note:** Where Application Control blocks pip-generated `.exe` shims (e.g., `pytest.exe`), invoke tools via `.venv\Scripts\python.exe -m ...`.

### Commands
- **Run unit tests**:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```
- **One-command pipeline (train LightGBM risk model + run 30-seed paired evaluation)**:
  ```powershell
  .\.venv\Scripts\python.exe -m fireline.evaluate --train-model
  ```
- **Individual steps**:
  ```powershell
  .\.venv\Scripts\python.exe -m fireline.risk_model     # train & save artifacts/risk_model.txt
  .\.venv\Scripts\python.exe -m fireline.evaluate       # run 30-seed evaluation -> outputs/
  .\.venv\Scripts\python.exe src\make_briefings.py      # regenerate data/briefings.csv (seeds 0-49)
  .\.venv\Scripts\python.exe src\briefing.py            # smoke-test briefing lookup / template fallback
  ```
- **Launch the Streamlit + Plotly dashboard**:
  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run fireline\app.py --server.headless true --server.port 8501
  ```
  Open `http://localhost:8501`.

## Methodology

### Preprocessing (`fireline/preprocess.py`)
Generates reproducible offline 64×64 landscapes from `config.yaml` and `np.random.default_rng(seed)` (with optional `.npz` save/load). Elevation (100–650 m) combines multi-scale Gaussian-smoothed noise (`elevation_sigma=7.5`) with a directional ridge; slopes are computed with `np.gradient` scaled by `cell_size_m=100.0`. Fuel classes (`0=non_burnable`, `1=grass`, `2=shrub`, `3=timber`, `4=dense_brush`) are quantile-binned from a smoothed bio-field (`fuel_sigma=3.2`) with ~6% spatially coherent non-burnable barriers. Moisture combines `moisture_base=0.24`, elevation effect (`0.08`), smoothed noise (`std=0.07`), and a wetness bonus near non-burnable barriers, clipped to `[0.05, 0.90]`. Three high-value asset clusters (`asset_radius=4.0`), a connected 3-cell burnable ignition cluster (margin `12`, upwind-biased when `downwind_bias=true`), and safe unit spawns (distance `8–16` cells around ignition in `perimeter` mode) complete each scenario.

### Cellular-Automaton Spread Model (`fireline/simulator.py`)
Implemented as a Numba `@njit(cache=True)` 8-neighbour Moore kernel driven by explicit uniform draws from `np.random.default_rng` (ensuring exact reproducibility and paired common random numbers across policies). For each burning cell spreading to an unburned neighbour at cell distance `d` (`1.0` cardinal, `√2` diagonal):

$$p = \mathrm{clip}\!\left(\frac{p_{\text{base}}(\text{fuel}) \cdot f_{\text{wind}} \cdot f_{\text{slope}} \cdot f_{\text{moisture}}}{d},\; 0,\; 1\right)$$

- `f_wind = exp(0.14 * wind_speed_mps * cos_align)` (`wind_dir_deg` is the compass bearing the wind blows **to**; base `6.5 m/s` at `65°`, dynamic random-walk jitter `0.8 m/s` and `4.0°` per step, clipped to `[0, 16] m/s`).
- `f_slope = exp(3.0 * clip((elev_dst - elev_src) / (d * 100.0), -1.0, 1.0))`.
- `f_moisture = exp(-1.8 * moisture_dst)`.
- Fuel `p_base` and burn durations (steps): `non_burnable` (`0.0`, `0`), `grass` (`0.28`, `2`), `shrub` (`0.22`, `3`), `timber` (`0.16`, `5`), `dense_brush` (`0.30`, `4`).

### LightGBM Risk Model (`fireline/risk_model.py`)
Uses LightGBM's native `lgb.Dataset` + `lgb.train` binary classifier (no `scikit-learn` dependency) to predict whether an unburned burnable cell ignites within `horizon_steps = 6` (1 hour). Training data is generated offline from `18` varied simulator rollouts sampled at steps `[6, 12, 18, 24, 32, 40]` (up to `900` samples/snapshot), split by **run ID** (`train_fraction = 0.8` → `14` train runs / `75,600` samples, positive rate `0.1215`; `4` val runs / `21,600` samples, positive rate `0.1116`) with early stopping (`25` rounds). The `15` vectorized features are: `p_base`, `moisture`, `elevation_m`, `slope_mag`, `slope_along_wind`, `fuel`, `asset_value`, `dist_to_burning` (top gain importance: `0.6539`), `burning_nbrs_1`, `burning_nbrs_2` (`0.0362`), `upwind_burning_score` (`0.1501`, via `scipy.ndimage.correlate`), `wind_speed_mps`, `wind_dr`, `wind_dc`, and `analytic_local_p`. Validation metrics stored in [artifacts/risk_model_meta.json](artifacts/risk_model_meta.json): **ROC-AUC `0.9774`**, **Log-Loss `0.119`**, **Brier `0.0384`**, **F1@0.5 `0.745`**.

### Agents (`fireline/agents.py`)
Default fleet from `config.yaml`: `6` units, `speed = 2` cells/step (`200 m / 10 min`), `charges = 14` per unit, `radius = 1.5` cells (3×3 Moore neighbourhood), `cooldown = 1` step, `avoid_non_burnable = true`, `suppress_unburned_line = true`. Movement uses BFS over passable non-`BURNING` cells; if fire overtakes a unit's cell between steps, `evacuate_if_burning` moves it to the nearest safe cell before routing. Ready units (`charges > 0` and `cooldown_remaining == 0`) extinguish `BURNING` cells and build retardant line (`UNBURNED → SUPPRESSED`) on burning-adjacent unburned cells within `radius`, spending 1 charge only when at least one cell is treated. `burning_violations` counts any unit remaining on a `BURNING` cell after movement.

### Optimiser (`fireline/optimizer.py`)
- **`no_intervention`**: units stay idle (control run).
- **`baseline`**: each unit with remaining charges independently targets its nearest `BURNING` cell by Euclidean distance (uncoordinated; dogpiling allowed).
- **`optimized`**: collects safe `UNBURNED` cells 8-adjacent to `BURNING` cells (capped at `max_candidates = 40` with light spatial diversity), classifies each relative to fire centroid vs. wind as `front` (`cos_align >= 0.35`), `flank` (`|cos_align| <= 0.65`), or `rear`, and scores each candidate using configured weights: `weight_wind_front=3.0`, `weight_flank=1.8`, `weight_fuel=1.6`, `weight_slope=1.2`, `weight_spread_neighbors=1.4`, `weight_asset=1.5`, `weight_risk_model=2.2` (LightGBM forecast), `standoff_bonus=0.35`, and dryness bonus `0.35 * (1 - moisture)`. One-to-one assignment solves `cost[u, j] = -score[j] + dist_penalty * dist(u, j) - proximity_bonus` (`distance_penalty=0.18`, `cooldown_distance_penalty=0.10`) via `scipy.optimize.linear_sum_assignment` (Hungarian algorithm).

## Results
Measured from [outputs/evaluation_summary.json](outputs/evaluation_summary.json) and [outputs/evaluation_runs.csv](outputs/evaluation_runs.csv) (`30` paired seeds: **`42–71`**, common random numbers, `max_steps = 90` / `900 min`, `risk_model_used = true`):

| Policy | Burned Area (ha) | Containment Time (min) | Containment Rate | Charges Used | Total Travel Distance (cells) | Burning Violations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_intervention` | 2172.9 ± 466.5 | 889.3 ± 28.0 | 26.7% (8/30) | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.00 |
| `baseline` | 71.4 ± 242.5 | 129.3 ± 185.5 | 96.7% (29/30) | 17.6 ± 19.0 | 99.0 ± 67.9 (9.9 ± 6.8 km) | 0.00 |
| `optimized` | **10.5 ± 6.1** | **72.0 ± 15.4** | **100.0% (30/30)** | **9.7 ± 3.1** | **87.6 ± 18.0 (8.8 ± 1.8 km)** | **0.00** |

*Travel distance (`total_distance_cells`, 1 cell = 100 m) is computed directly from `outputs/evaluation_runs.csv` using sample std (`ddof=1`).*

- **Paired `optimized` vs `baseline` tests** (from `evaluation_summary.json`):
  - `burned_ha`: `-60.9 ± 240.1 ha` (`-85.3%`), paired t-test `p = 0.175`, Wilcoxon `p = 0.045`.
  - `containment_min`: `-57.3 ± 177.0 min` (`-44.3%`), paired t-test `p = 0.087`, Wilcoxon `p = 0.012`.
  - `peak_active_ha`: `-5.5 ± 25.1 ha` (`-30.4%`), paired t-test `p = 0.236`, Wilcoxon `p = 0.954`.
  - `assets_burned`: `-6.1 ± 25.7` (`-93.3%`), paired t-test `p = 0.204`, Wilcoxon `p = 0.181`.
- **Distribution note**: `baseline` has a median burned area of `7.0 ha`, but two escape runs dominate its mean and variance (`seed 69`: `1009 ha`, `690 min`, `84` charges; `seed 64`: `915 ha`, `900 min` uncontained, `83` charges). `optimized` ranged from `2.0` to `30.0 ha` (median `9.0 ha`) across all 30 seeds.
- **Stress tests (wind shift / dry fuel)**: **not implemented** — no stress-test results file exists in `outputs/`.

## Adaption Integration
- **Purpose**: the simulator, risk model and optimiser run fully offline. Adaption Adaptive Data is used only in the decision-explanation layer, the "Operational Briefing" panel in the Live Simulation tab.
- **Pipeline**: [src/make_briefings.py](src/make_briefings.py) logs decision points from real simulation runs (seeds `0–49`, `baseline` and `optimized`, every 3rd step + containment step) → [data/briefings.csv](data/briefings.csv) (`488` unique rows, `prompt`/`completion`; original 12 starter rows kept as a smoke test in [data/briefings_smoke.csv](data/briefings_smoke.csv)) → [src/adaption_step.py](src/adaption_step.py) uploaded, mapped `prompt`/`completion`, ran `adapt` with `deduplication=true`, and downloaded [data/adapted/briefings_adapted.csv](data/adapted/briefings_adapted.csv) (`488` rows, `1.34 MB`) and [data/adapted/evaluation.json](data/adapted/evaluation.json) (`3,568` bytes) → [src/briefing.py](src/briefing.py) matches the closest row via offline TF-IDF cosine similarity and validates it against prompt facts before displaying it.
- **Status & evaluation (`2026-12-22`)**: the Adaption job for dataset `70c15915-c709-4db6-83bb-10a148c1f67b` **completed** (`status: succeeded`). Adaption's quality score **did not go up** (`grade B -> B`, `score 9 -> 8.7` on `0–10`, relative change **`-3.3%`**, percentile after **`33`**; sub-scores in `evaluation.json`: `message_quality 8.36 -> 8.09`, `completion_quality 9.37 -> 9.4`) because the original simulation-generated briefing data was already high quality and consistent. Full timeline, IDs, and JSON are recorded in [docs/adaption_eval.md](docs/adaption_eval.md).
- **Fact-consistency gate & drift check**: all **`488`** rewritten rows in `data/adapted/briefings_adapted.csv` (stored in the `enhanced_completion` column; `completion` matches the original `488/488`) were checked programmatically by `src/briefing.py` without hand-editing any row. **`192 / 488` (`39.3%`)** passed all checks; **`296 / 488` (`60.7%`)** drifted (`missing_units: 155`, `reversed_wind_from_vs_toward: 85`, `invented_ha: 72`, `missing_wind_dir: 60`, `invented_deg: 14`, `invented_ms: 11`, `missing_or_altered_wind_dir: 5`, `missing_or_altered_burned: 1`, `missing_or_altered_suppressed: 1`, `invented_units: 1`).
- **Panel source behavior**: the Operational Briefing panel now serves **`source=adapted`** when a matched row passes the consistency check, falls back to **`source=original`** (the matching row's original briefing) when the rewritten row drifts, and uses **`source=template_fallback`** if `data/adapted/` is absent or no row meets the similarity threshold.
- **Scope & future work**: the Adaption integration ran end to end offline-safe (no API calls at dashboard runtime). Adaption targets text/LLM datasets rather than gridded spatial inputs (terrain, fuel, moisture); testing additional recipes or prompt constraints to reduce factual drift is left as future work.

## AI Chat (Optional)
- **What it does**: adds a floating **AI Commander** button (`src/chat.py`, `@st.dialog` popup) available across all dashboard tabs for concise Q&A grounded strictly in the selected simulation step's context (burned area, active cells, wind, unit positions/charges/targets, top 5 risk cells, Operational Briefing, and baseline vs. optimised summary). Includes 3 suggested question buttons, session chat history, and a visible source label (**Gemini** vs. **built-in answer**).
- **Requirements**: Gemini mode needs `GEMINI_API_KEY`, the optional SDK (`pip install -r requirements-optional.txt`, which installs `google-genai`), and internet access. It defaults to model `gemini-3.5-flash-lite` (overridable via `GEMINI_MODEL`).
- **Offline fallback**: the core pipeline, tests, and dashboard work fully without `GEMINI_API_KEY`, `google-genai`, or internet — questions are answered by a rule-based offline fallback labeled **built-in answer**.
- **How to set the key**:
  ```powershell
  $env:GEMINI_API_KEY = "<YOUR_GEMINI_API_KEY>"
  ```
  or add `GEMINI_API_KEY = "<YOUR_GEMINI_API_KEY>"` to `.streamlit/secrets.toml` (git-ignored).
- **Separate from Adaption**: this optional Gemini chat popup is independent of the Adaption Labs dataset integration above and does **not** satisfy the Adaption requirement.

## Assumptions
- **Grid & time**: `64 × 64` cells, `100 m` cell size (`1 cell = 1 ha`), `10 min` per step, `max_steps = 90` (`15 hours`).
- **Fuel & ignition**: five discrete integer fuel classes (`0–4`) with static `p_base` and burn durations; cells transition `UNBURNED → BURNING → BURNED` (or `→ SUPPRESSED` via intervention). `NON_BURNABLE` (`0`) cells never ignite.
- **Moisture & weather**: moisture is static during a run; wind follows a bounded random walk (`dynamic_wind = true`) and is shared identically across paired policies for each seed.
- **Unit movement & suppression**: ground units route via 8-neighbour BFS avoiding `BURNING` and `NON_BURNABLE` cells; units can never occupy a `BURNING` cell after movement; each charge suppresses all `BURNING` cells and burning-adjacent `UNBURNED` cells within Euclidean radius `1.5` cells. Units start on a ring `8–16` cells around ignition (`spawn_mode = perimeter`).

## Limitations
- **Simplified spread model**: probabilistic 8-neighbour CA approximates wind, slope, and moisture multiplicatively; it does not model spotting/embers, crown-fire transitions, canopy effects, diurnal moisture changes, or real GIS/DEM/weather feeds.
- **Risk model labels come from simulator runs**: the LightGBM classifier (`ROC-AUC = 0.9774`) is trained and validated on synthetic rollouts from the same CA simulator (`14` train runs / `4` validation runs), so it measures surrogate predictability rather than real-world wildfire accuracy. **No simple-baseline AUC comparison** (e.g., distance-only or analytic-probability AUC) is currently computed or stored alongside it.
- **Small paired sample & outlier skew**: the 30-seed benchmark uses fixed base weather (`6.5 m/s @ 65°`) and `6` perimeter-spawned units; `burned_ha` paired t-test is not significant at `p < 0.05` (`p = 0.175`) due to two `baseline` escape outliers (Wilcoxon `p = 0.045`). Stress tests (wind shifts, dry fuels, base-camp spawns, ablations without the risk model) are not yet run/saved.
- **Offline-only core**: no live telemetry, external GIS data, or online replanning APIs.
- **Adaption status**: as documented above, dataset `70c15915-c709-4db6-83bb-10a148c1f67b` completed (`grade B -> B`, `score 9 -> 8.7`, `-3.3%`, percentile after `33`); `296/488` rewritten rows drifted from prompt/unit facts and are automatically gated to `source=original` (`192/488` pass as `source=adapted`).

## Blackout Mission (Bonus — Partial Observability)

> **Submitted blind output schema & assumptions (no template in organizer materials):**
> Neither `PS1_THE_BLACKOUT_Participant_Release.pdf` (1 page) nor `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` (10 CSVs, zero sample/template/README files) specifies a submission filename, directory, or exact column headers. Outputs use:
> - Files: `outputs/blackout_BLIND01_submission.csv` and `outputs/blackout_BLIND02_submission.csv`
> - Rows: `20,480` per file (`5` checkpoints `[18, 30, 42, 54, 66]` × `4,096` cells `C0000`–`C4095`)
> - Exact columns: `scenario_id, cutoff_step, cell_id, p_burning_now, p_affected_now, p_burning_3, p_affected_3, p_new_affected_3, p_burning_6, p_affected_6, p_new_affected_6`
> - Key convention mirrors `calibration_truth.csv` (`cell_id = C{iy*64 + ix:04d}`, mapped to Fireline grid via `r = 63 - iy, c = ix`).

**Plain summary of the submitted model & findings:**
- **Submitted variant:** **`no_assimilation`** (selected strictly on `CAL01` mean primary Brier = **`0.04958`**). It uses the **cleaned and causally interpolated weather packets** (`available_step <= T`, mixed-unit normalized, sentinel/OOR filtered) and **does NOT use thermal packets**. **No Platt calibration** was applied to the submitted `no_assimilation` forecasts.
- **Why thermal assimilation was not submitted:** On `CAL01`, neither unweighted nor reliability-weighted particle-filter assimilation beat `no_assimilation` (all 5 leave-one-checkpoint-out blend folds selected `alpha_pf = 0.0`). In the blackout stress test, removing noisy sensors moved particle-filter Brier monotonically closer to `no_assimilation`, indicating that the current global-likelihood thermal observation model suffers from the **`8–14%` sensor false-positive rate** and finite-ensemble weight collapse.
- **In-sample caveat:** `no_assimilation`'s `CAL01` advantage is **in-sample** because the CA spread defaults (`p_base_scale=0.58`, `wind_speed_coeff=0.10`, `slope_coeff=1.80`, `moisture_coeff=2.80`, burn durations `0/3/5/6`) and wind handling were fitted/selected on `CAL01`, and wind shifts in `BLIND01` and `BLIND02` differ from `CAL01`.
- **Wind-misspecification result:** When wind was deliberately corrupted/delayed (`wind_from_deg +60°`, `wind_speed -2.5 m/s`, `weather available_step +12`), the reliability-weighted particle filter beat `no_assimilation` on Brier and PR-AUC for **3 of 4 targets** by small Brier margins (`p_burning_now`: `0.06109` vs `0.06378`, `p_new_affected_3`: `0.04164` vs `0.04223`, `p_new_affected_6`: `0.07278` vs `0.07405`; `no_assimilation` stayed better on `p_affected_now`: `0.09053` vs `0.11270`).
- **Blind runs disclosure:** The pipeline was executed on `BLIND01` and `BLIND02` during development runs and in the final full `N=100` run; **no parameters, weights, thresholds, or variant choices were ever tuned on `BLIND01` or `BLIND02`**.

Offline wildfire reconstruction, reliability-weighted forecasting, and uncertainty-aware suppression planning under delayed, conflicting, and missing observations (`PS1_THE_BLACKOUT`). Existing `fireline/` simulator, optimizer, and benchmark logic were left untouched; all Blackout modules live under `src/blackout/` and reuse `fireline.simulator._step_ca_kernel` and `fireline.agents`. Full data audit: [`docs/blackout_data_audit.md`](docs/blackout_data_audit.md).

### Approach
- **Causal packet loader ([`src/blackout/packets.py`](src/blackout/packets.py))**: at checkpoint step `T`, strictly filters `available_step <= T` (never `event_step`). Late-arriving packets are placed at their physical `event_step`, and wind series are estimated causally with mixed-unit normalization (`km/h → m/s`, `wind_from_deg → wind_dir_deg = (wind_from_deg + 180) % 360`).
- **Reliability & anomaly handling ([`src/blackout/reliability.py`](src/blackout/reliability.py))**: per-source accuracy, FPR, FNR, bias, dropout, and reliability weights fitted on **`CAL01` only** (`GROUND_A`: `0.924`, `DRONE_A`: `0.893`, `SAT_A`: `0.835`, `DRONE_B`: `0.778`). Detects/logs duplicates, `-999` sentinels, `NaN`s, out-of-range values, stuck readings, sudden-bias / quality-drop windows, lost coverage, and multi-source contradictions (`14,783` logged thermal events, `56` flagged windows across scenarios in `outputs/blackout_reliability_report.json`).
- **Seeded particle-filter estimator ([`src/blackout/estimator.py`](src/blackout/estimator.py))**: ensembles over perturbed wind speed/direction, fuel moisture, and ignition delay; steps via `fireline.simulator._step_ca_kernel`; importance-weights by CAL01 reliability-weighted thermal likelihood with systematic resampling and snapshot-based replay for late-arriving packets. Default `local_assimilate=False` avoids spawning fake spot fires from sensor FPR noise.
- **Forecast & calibration ([`src/blackout/forecast.py`](src/blackout/forecast.py))**: rolls particles forward `+3` (+30 min) and `+6` (+60 min) steps; enforces `[0, 1]`, non-burnable `= 0`, `p_affected_6 >= p_affected_3 >= p_affected_now >= p_burning_now`, and `p_new_affected_h = 0` for already-affected cells (and `<= min(p_affected_h, 1 - p_affected_now)`). Pure NumPy Platt scaling (with ridge + Brier-improvement guard) fitted strictly on `CAL01`.
- **Probabilistic optimizer ([`src/blackout/optimizer.py`](src/blackout/optimizer.py))**: uses the heterogeneous `U1`–`U6` fleet from `data/blackout/core_reference/resources.csv` with existing unit constraints (cannot enter burning cells, safe BFS routing, speed/capacity/cooldown). Scores safe cells by expected `P(newly affected) * asset_risk_value` plus an uncertainty scout/pre-position bonus minus travel/cooldown cost via Hungarian assignment.
- **Dashboard tab**: `Blackout` tab added to `fireline/app.py` (backed by [`src/blackout/ui.py`](src/blackout/ui.py)) displaying scenario/checkpoint selectors, probability & uncertainty maps, `+30`/`+60` min forecasts, unit moves, sensor reliability flags, and `CAL01` metrics.

### How to Run (Offline)
```powershell
python run_blackout.py           # Full run (ensemble_size=100, stress + wind-misspecification tests)
python run_blackout.py --quick   # Fast run (ensemble_size=12, skips stress & wind-misspec tests)
python -m pytest -v
```
For the main FIRELINE pipeline (separate from Blackout):
```powershell
python -m fireline.risk_model    # Train offline LightGBM risk model
python -m fireline.evaluate      # Run 30-seed paired benchmark
python -m streamlit run fireline/app.py
```
`run_blackout.py` fits reliability, CA spread parameters (`p_base_scale=0.58`, `wind_speed_coeff=0.10`, `slope_coeff=1.80`, `moisture_coeff=2.80`), Platt calibration, and blend weight strictly on `CAL01`, selects the best variant by `CAL01` mean Brier score across the 4 primary targets, and processes `BLIND01` and `BLIND02` **once** at checkpoints `[18, 30, 42, 54, 66]`.

### Verified `CAL01` Metrics (`outputs/blackout_results.json`, FULL run, `ensemble_size=100`, `seed=42`, `133.04 s`)

| Method | Target | Brier | Log-loss | ROC-AUC | PR-AUC | ECE |
|---|---|---:|---:|---:|---:|---:|
| `persistence` | `p_burning_now` | 0.07522 | 0.59333 | 0.54344 | 0.11310 | 0.07141 |
| `no_assimilation` *(submitted)* | `p_burning_now` | 0.05343 | 0.16857 | 0.91682 | 0.39875 | 0.01498 |
| `unweighted_assimilation` | `p_burning_now` | 0.05542 | 0.20033 | 0.90879 | 0.42326 | 0.03393 |
| `blackout_pf_raw` | `p_burning_now` | 0.05891 | 0.23978 | 0.87997 | 0.38174 | 0.04128 |
| `blackout_pf_calibrated_loco_cv` | `p_burning_now` | 0.05794 | 0.22859 | 0.68969 | 0.33447 | 0.00627 |
| `blend_pf_no_assim_loco_cv` | `p_burning_now` | 0.05343 | 0.16857 | 0.91682 | 0.39875 | 0.01498 |
| `persistence` | `p_affected_now` | 0.22210 | 1.38208 | 0.72314 | 0.59097 | 0.15739 |
| `no_assimilation` *(submitted)* | `p_affected_now` | 0.04697 | 0.15740 | 0.98762 | 0.97795 | 0.03931 |
| `unweighted_assimilation` | `p_affected_now` | 0.16284 | 0.50432 | 0.96038 | 0.91866 | 0.18987 |
| `blackout_pf_raw` | `p_affected_now` | 0.20637 | 0.74198 | 0.93634 | 0.87574 | 0.23207 |
| `blackout_pf_calibrated_loco_cv` | `p_affected_now` | 0.18677 | 0.81251 | 0.58600 | 0.68341 | 0.18164 |
| `blend_pf_no_assim_loco_cv` | `p_affected_now` | 0.04697 | 0.15740 | 0.98762 | 0.97795 | 0.03931 |
| `persistence` | `p_new_affected_3` | 0.04612 | 0.63715 | 0.50000 | 0.03490 | 0.04612 |
| `no_assimilation` *(submitted)* | `p_new_affected_3` | 0.03800 | 0.13100 | 0.90303 | 0.25005 | 0.00794 |
| `unweighted_assimilation` | `p_new_affected_3` | 0.03841 | 0.15293 | 0.88323 | 0.28511 | 0.01828 |
| `blackout_pf_raw` | `p_new_affected_3` | 0.03991 | 0.18142 | 0.84933 | 0.25205 | 0.02268 |
| `blackout_pf_calibrated_loco_cv` | `p_new_affected_3` | 0.03978 | 0.16579 | 0.67705 | 0.21000 | 0.00491 |
| `blend_pf_no_assim_loco_cv` | `p_new_affected_3` | 0.03800 | 0.13100 | 0.90303 | 0.25005 | 0.00794 |
| `persistence` | `p_new_affected_6` | 0.08704 | 1.20255 | 0.50000 | 0.06920 | 0.08704 |
| `no_assimilation` *(submitted)* | `p_new_affected_6` | 0.05994 | 0.18806 | 0.91262 | 0.42837 | 0.01642 |
| `unweighted_assimilation` | `p_new_affected_6` | 0.06202 | 0.22453 | 0.89169 | 0.45257 | 0.02893 |
| `blackout_pf_raw` | `p_new_affected_6` | 0.06613 | 0.26916 | 0.85959 | 0.41941 | 0.03795 |
| `blackout_pf_calibrated_loco_cv` | `p_new_affected_6` | 0.06674 | 0.25465 | 0.72166 | 0.34616 | 0.01226 |
| `blend_pf_no_assim_loco_cv` | `p_new_affected_6` | 0.05994 | 0.18806 | 0.91262 | 0.42837 | 0.01642 |

**Variant submitted for `BLIND01` and `BLIND02` (selected on `CAL01` only):**
- **Winner:** **`no_assimilation`** (mean primary Brier **`0.04958`** vs `unweighted_assimilation`: `0.07967`, `blackout_pf_calibrated_loco_cv`: `0.08781`, `blackout_pf_raw`: `0.09283`, `persistence`: `0.10762`).
- **LOCO blend (`alpha * PF + (1 - alpha) * no_assimilation`):** all 5 leave-one-checkpoint-out folds independently selected **`alpha_pf = 0.0`**, confirming that thermal assimilation did **not** improve accuracy over `no_assimilation` on `CAL01` when the cleaned causal wind field is available.

**Submitted `no_assimilation` reliability summary on `CAL01` (`N=100`, uncalibrated — no calibration applied to blind submissions):**

| Target | ECE | ROC-AUC | Calibration summary (10 equal-width bins) |
|---|---:|---:|---|
| `p_burning_now` | 0.01498 | 0.91682 | `[0.0,0.1]` `pred=0.0143` vs `obs=0.0142` (`n=15,360`); slightly under-confident above `0.1` (`[0.1,0.2]`: `0.1468` vs `0.2176`, `[0.4,0.5]`: `0.4374` vs `0.5022`). |
| `p_affected_now` | 0.03931 | 0.98762 | `[0.0,0.1]` `pred=0.0071` vs `obs=0.0045` (`n=10,593`); under-confident above `0.4` (`[0.7,0.8]`: `0.7468` vs `0.9209`, `[0.8,0.9]`: `0.8504` vs `0.9785`, `[0.9,1.0]`: `0.9516` vs `0.9977`). |
| `p_new_affected_3` | 0.00794 | 0.90303 | Tight across `[0.0,0.4]` (`[0.0,0.1]`: `0.0164` vs `0.0174`, `n=16,701`; `[0.3,0.4]`: `0.3154` vs `0.3158`, `n=76`). |
| `p_new_affected_6` | 0.01642 | 0.91262 | `[0.0,0.1]` `pred=0.0158` vs `obs=0.0113` (`n=14,253`); slightly under-confident in `[0.1,0.5]` (`[0.4,0.5]`: `0.4372` vs `0.5347`). |

**Why `blackout_pf_calibrated_loco_cv` ROC-AUC dropped (not applied to submissions):**
Calibration did **not** improve the particle filter's ranking: pooled OOF ROC-AUC fell from `0.87997 → 0.68969` (`p_burning_now`) and `0.93634 → 0.58600` (`p_affected_now`). Two verified causes produced this drop:
1. **`_logit(p, eps=0.02)` clipping ties:** `PlattCalibrator` clips all `p <= 0.02` to the same logit value (`77.5%` of `p_burning_now` cells and `57.2%` of `p_affected_now` cells fall in `<= 0.02`). At `T=66`, particle-filter weight collapse lowers mean raw probabilities to `0.0030` (`p_burning_now`) and `0.0237` (`p_affected_now`), causing within-fold AUC at `T=66` to collapse (`0.8435 → 0.5227` and `0.9671 → 0.5008`).
2. **Cross-fold `(a, b)` shift when pooled:** leave-one-checkpoint-out folds fit different Platt parameters (e.g., `p_burning_now`: `a=0.969..1.385`, `b=0.493..1.117`; `p_affected_now`: `a=0.883..1.860`, `b=1.800` at clip bound). Pooling predictions across folds pushes `T=66`'s many positives (`75.1%`, mean calibrated `0.0147`) below `T=18`'s mostly-negative cells (mean calibrated `0.1750`).

**Wind-misspecification test (`CAL01`, `wind_from_deg +60°`, `wind_speed -2.5 m/s`, `weather available_step +12`):**

| Target | `no_assimilation` Brier / PR-AUC / ROC-AUC | `blackout_pf_raw` Brier / PR-AUC / ROC-AUC |
|---|---:|---:|
| `p_burning_now` | 0.06378 / 0.21134 / 0.78811 | **0.06109** / **0.27484** / 0.77349 |
| `p_affected_now` | **0.09053** / **0.91453** / **0.94217** | 0.11270 / 0.91036 / 0.93251 |
| `p_new_affected_3` | 0.04223 / 0.12449 / 0.77981 | **0.04164** / **0.14955** / 0.75283 |
| `p_new_affected_6` | 0.07405 / 0.22113 / 0.77675 | **0.07278** / **0.26272** / 0.74669 |

When wind telemetry is deliberately corrupted/delayed, the reliability-weighted particle filter outperformed `no_assimilation` on Brier score and PR-AUC for 3 of 4 targets (`p_burning_now`, `p_new_affected_3`, `p_new_affected_6`).

**Blackout stress test (`CAL01`, `blackout_pf_raw`, `ensemble_size=100`):**

| Condition | `burning_now` Brier / AUC | `affected_now` Brier / AUC | `new_3` Brier / AUC | `new_6` Brier / AUC |
|---|---:|---:|---:|---:|
| `full_network` | 0.0589 / 0.880 | 0.2064 / 0.936 | 0.0399 / 0.849 | 0.0661 / 0.860 |
| `drop_SAT_A` | 0.0586 / 0.861 | 0.1919 / 0.941 | 0.0398 / 0.830 | 0.0654 / 0.852 |
| `drop_DRONE_B` | 0.0588 / 0.882 | 0.2028 / 0.938 | 0.0400 / 0.854 | 0.0660 / 0.864 |
| `drop_DRONE_A_SAT_A` | 0.0566 / 0.899 | 0.1465 / 0.964 | 0.0392 / 0.871 | 0.0638 / 0.882 |
| `GROUND_A_only` | 0.0554 / 0.910 | 0.1133 / 0.975 | 0.0389 / 0.883 | 0.0626 / 0.894 |

Removing noisy mobile/remote observations moved the particle filter monotonically closer to `no_assimilation`, consistent with finite-ensemble weight variance when wind packets are already accurate.

**Containment comparison (`CAL01`-matched simulation):**
- `no_intervention`: **`3,080 ha`** burned, assets **`1,738.80`**, charges `0`, violations `0`.
- `blackout_prob` (blind until `T=18`, acting on selected `no_assimilation` probability maps): **`1,958 ha`** burned (**−1,122 ha / −36.4%** vs `no_intervention`), assets **`1,110.24`**, charges `43`, violations `0`.
- `baseline` (**oracle upper bound** — observes the true fire state from step 1 and extinguishes `C2015` before spread): `0 ha` burned, assets `0.00`, charges `6`, violations `0`.

**Blind submission checks (`BLIND01` and `BLIND02` regenerated in final full run):**
- `outputs/blackout_BLIND01_submission.csv`: `20,480` rows, `5` cutoffs (`[18, 30, 42, 54, 66]`) × `4,096` cells, `0` duplicate keys, `0` non-burnable nonzero, `0` NaN, `0` out-of-bounds, `0` consistency violations (`passed_all_checks=True`).
- `outputs/blackout_BLIND02_submission.csv`: `20,480` rows, `5` cutoffs (`[18, 30, 42, 54, 66]`) × `4,096` cells, `0` duplicate keys, `0` non-burnable nonzero, `0` NaN, `0` out-of-bounds, `0` consistency violations (`passed_all_checks=True`).

### Assumptions, Limitations & What Is Not Implemented
- **Submission schema assumptions (no template in PDF/ZIP)**: neither `PS1_THE_BLACKOUT_Participant_Release.pdf` (1 page) nor `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` (10 CSVs, zero sample/template files) specifies a submission filename, directory, or exact column headers. Outputs assume `outputs/blackout_BLIND01_submission.csv` and `outputs/blackout_BLIND02_submission.csv` with `20,480` rows each (`5 checkpoints × 4,096 cells`) and columns `scenario_id, cutoff_step, cell_id, p_burning_now, p_affected_now, p_burning_3, p_affected_3, p_new_affected_3, p_burning_6, p_affected_6, p_new_affected_6` matching `calibration_truth.csv` keys (`C0000`–`C4095`).
- **No separate asset layer**: `core_reference/terrain.csv` has no asset-value column, so `fuel_density` on burnable cells is used as a proxy risk/value weight.
- **Assimilation trade-off**: at `ensemble_size=100` with clean wind packets, open-loop `no_assimilation` strictly beat both unweighted and reliability-weighted particle filters on `CAL01` Brier and ROC-AUC, and was therefore submitted. Thermal assimilation only helped Brier/PR-AUC under the wind-misspecification test.
- **Containment upper bound caveat**: `baseline` is an oracle upper bound (true state visible from step `1`), whereas `blackout_prob` receives its first forecast at `T=18`.
- **Isotonic calibration**: not implemented (pure NumPy regularized Platt scaling with a Brier-improvement guard is used only in evaluation; it was not applied to the submitted `no_assimilation` CSVs).
- **Main pipeline commands**: use `python -m fireline.risk_model`, `python -m fireline.evaluate`, and `python -m streamlit run fireline/app.py` (no wrapper script is included).

## Project Structure
```text
.
├── .gitattributes
├── .gitignore
├── config.yaml                       # Single config for grid, fuel, spread, units, optimizer, model, evaluation
├── pyproject.toml
├── requirements.txt
├── requirements-optional.txt         # Optional google-genai dependency for "AI Commander" chat popup
├── SPEC.md
├── README.md
├── artifacts/
│   ├── risk_model.txt                # Saved native LightGBM booster
│   └── risk_model_meta.json          # Feature list, sample counts, validation metrics, gain importances
├── data/
│   ├── briefings.csv                 # 488 unique prompt/completion rows from seeds 0-49
│   └── briefings_smoke.csv           # Original 12 starter rows (smoke test only)
├── docs/
│   ├── adaption_eval.md              # Adaption job IDs, timeline, validation evidence, resume command
│   └── blackout_data_audit.md        # Full audit of PDF + 10 Blackout CSVs, anomalies, wind shifts, schema gap
├── fireline/
│   ├── __init__.py
│   ├── preprocess.py                 # Config loader, offline landscape generator, .npz save/load
│   ├── simulator.py                  # Numba @njit 8-neighbour CA simulator & wind series generator
│   ├── risk_model.py                 # Native LightGBM burn-risk classifier & spatial feature extractor
│   ├── agents.py                     # Suppression units, BFS safe movement, suppression & cooldown logic
│   ├── optimizer.py                  # no_intervention, baseline nearest, optimized front/flank + Hungarian
│   ├── evaluate.py                   # 30-seed paired benchmark harness (CSV + JSON + mean ± std table)
│   └── app.py                        # Cached Streamlit + Plotly dashboard, briefing panel & floating AI Commander
├── outputs/
│   ├── evaluation_runs.csv           # Per-seed raw metrics (90 rows = 30 seeds x 3 policies)
│   ├── evaluation_summary.json       # Aggregated mean ± std stats & paired significance tests
│   ├── blackout_BLIND01_submission.csv
│   ├── blackout_BLIND02_submission.csv
│   ├── blackout_results.json
│   ├── blackout_reliability_report.json
│   ├── blackout_reliability_log.csv
│   ├── blackout_viz_cache.npz
│   └── blackout_viz_meta.json
├── run_blackout.py                   # Offline Blackout runner (--quick supported)
├── src/
│   ├── __init__.py
│   ├── make_briefings.py             # Generates data/briefings.csv from real simulation logs (seeds 0-49)
│   ├── adaption_step.py              # Adaption upload/adapt/poll/eval/download CLI (--resume-dataset-id)
│   ├── briefing.py                   # Loads data/adapted/ via TF-IDF match with template_fallback
│   ├── chat.py                       # Optional Gemini / built-in fallback helper for floating AI Commander popup
│   └── blackout/                     # Blackout mission modules (data, packets, reliability, estimator, forecast, optimizer, evaluate, ui)
└── tests/
    ├── test_fireline.py              # Physics, determinism, unit safety, Hungarian, feature & eval tests
    ├── test_adaption_and_briefing.py # Adaption validation/mocked REST & briefing fallback/matching tests
    ├── test_chat.py                  # Offline fallback & mocked google-genai tests for src/chat.py
    └── test_blackout.py              # Cutoff causality, reliability, consistency, determinism & fallback tests
```
