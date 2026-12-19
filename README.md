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
- **Pipeline**: [src/make_briefings.py](src/make_briefings.py) logs decision points from real simulation runs (seeds `0–49`, `baseline` and `optimized`, every 3rd step + containment step) → [data/briefings.csv](data/briefings.csv) (`488` unique rows, `prompt`/`completion`; original 12 starter rows kept as a smoke test in [data/briefings_smoke.csv](data/briefings_smoke.csv)) → [src/adaption_step.py](src/adaption_step.py) uploads to Adaption, maps `prompt`/`completion`, runs `adapt` with `deduplication=true`, polls → `data/adapted/briefings_adapted.csv` → [src/briefing.py](src/briefing.py) returns the closest-matching briefing via offline TF-IDF cosine similarity, with a template fallback if the adapted file is missing.
- **Current status**: the upload succeeded and was parsed (`488` rows, columns mapped, `error_data` `null`). The adapt job (dataset ID `70c15915-c709-4db6-83bb-10a148c1f67b`) has been stuck at `"running"`, `0%` progress, since `2026-12-19 18:10 UTC`, in both the API and the Adaption web app. An earlier 12-row test job (`543ec4cc-21a3-48ca-9d57-1b25adc29ec1`) is stuck the same way. It was reported to Adaption support and the organizers. Until it completes the panel shows `source=template_fallback`, and it switches to `source=adapted` automatically when `data/adapted/briefings_adapted.csv` exists (tested with a sample file). See [docs/adaption_eval.md](docs/adaption_eval.md) for IDs, timestamps, validation evidence, and evaluation JSON *(no status screenshot currently exists in `docs/`)*.
- **How to finish once the job completes**: set `ADAPTION_API_KEY` as an environment variable and run:
  ```powershell
  .\.venv\Scripts\python.exe src\adaption_step.py --resume-dataset-id 70c15915-c709-4db6-83bb-10a148c1f67b
  ```
- **Limitations**: Adaption targets text/LLM datasets, so it does not apply to the gridded spatial data (terrain, fuel, moisture); adapted briefings can drift from simulation facts, so rows are spot-checked; no before/after Adaption evaluation yet because the job has not finished.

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
- **Adaption status**: as documented above, dataset `70c15915-c709-4db6-83bb-10a148c1f67b` remains stuck at `running (0%)` with no before/after evaluation yet; `data/adapted/` is absent so briefings run on `template_fallback`.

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
│   └── adaption_eval.md              # Adaption job IDs, timeline, validation evidence, resume command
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
│   └── evaluation_summary.json       # Aggregated mean ± std stats & paired significance tests
├── src/
│   ├── __init__.py
│   ├── make_briefings.py             # Generates data/briefings.csv from real simulation logs (seeds 0-49)
│   ├── adaption_step.py              # Adaption upload/adapt/poll/eval/download CLI (--resume-dataset-id)
│   ├── briefing.py                   # Loads data/adapted/ via TF-IDF match with template_fallback
│   └── chat.py                       # Optional Gemini / built-in fallback helper for floating AI Commander popup
└── tests/
    ├── test_fireline.py              # Physics, determinism, unit safety, Hungarian, feature & eval tests
    ├── test_adaption_and_briefing.py # Adaption validation/mocked REST & briefing fallback/matching tests
    └── test_chat.py                  # Offline fallback & mocked google-genai tests for src/chat.py
```
