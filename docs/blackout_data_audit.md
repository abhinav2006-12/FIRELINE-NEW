# Blackout Mission — Data Audit (`PS1_THE_BLACKOUT`)

Audit of `PS1_THE_BLACKOUT_Participant_Release.pdf` (1 page) and all 10 CSV files extracted from `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` into `data/blackout/`.

> **Stop-gate status**
> - **Checkpoint list:** **Clear.** `data/blackout/checkpoints.csv` explicitly specifies `cutoff_step` ∈ `{18, 30, 42, 54, 66}` (minutes `180, 300, 420, 540, 660`) and horizons `3` (+30 min) and `6` (+60 min) for `CAL01`, `BLIND01`, and `BLIND02`.
> - **Exact submission output format:** **Unclear / unspecified.** Neither the 1-page PDF nor the ZIP archive includes a submission template, exact filename, directory path, or exact CSV column headers. See [Section 6](#6-required-submission-output-format).

---

## 1. Mission Brief Summary (from PDF)

- **Grid & interval:** `64 × 64` cells (`C0000`–`C4095`), `100 m` cell resolution (`1 cell = 1 ha`), `10-minute` simulation interval.
- **Scenarios:** Labelled `CAL01` for development/calibration; unlabelled `BLIND01` and `BLIND02` processed once at supplied checkpoints.
- **Causality rule:** At checkpoint step `T`, only packets with `available_step <= T` may be used.
  - **`event_step`:** simulation step when the physical measurement occurred (where the observation belongs on the fire timeline).
  - **`available_step`:** simulation step when the packet arrived at the receiver (strict cutoff filter; never filter by `event_step`).
- **Constraints:** Existing firefighting units and operational constraints remain unchanged. Core execution must run offline. Synthetic benchmark only.
- **Forecast targets (PDF text):** For each cell and blind checkpoint, estimate the probability of:
  1. active burning,
  2. cumulative affected state, and
  3. new spread (`newly affected` = unaffected at the checkpoint and affected within the forecast horizon) within **30 min (3 steps)** and **60 min (6 steps)**.

---

## 2. File Inventory & Schemas

All files live under `data/blackout/`.

| File | Size | Rows | Columns | Exact Duplicates | Nulls |
|---|---:|---:|---|---:|---|
| `scenario_catalog.csv` | 148 B | 3 | `scenario_id`, `split`, `initial_step`, `last_truth_step`, `initial_ignition_cell` | 0 | None |
| `checkpoints.csv` | 363 B | 15 | `scenario_id`, `cutoff_step`, `cutoff_minute`, `forecast_horizon_steps_1`, `forecast_horizon_steps_2` | 0 | None |
| `sensor_sources.csv` | 409 B | 4 | `source_id`, `sensor_type`, `thermal_units`, `description` | 0 | None |
| `calibration_truth.csv` | 512 KB | 20,480 | `scenario_id`, `cutoff_step`, `cell_id`, `burning_now`, `affected_now`, `new_affected_3`, `new_affected_6`, `burnable` | 0 | None |
| `thermal_packets.csv` | 3.69 MB | 60,533 | `scenario_id`, `packet_id`, `source_id`, `cell_id`, `event_step`, `available_step`, `thermal_value`, `thermal_unit`, `quality_hint` | 1,354 | `thermal_value`: 1,977 |
| `weather_packets.csv` | 299 KB | 4,087 | `scenario_id`, `packet_id`, `station_id`, `event_step`, `available_step`, `x_m`, `y_m`, `wind_speed`, `speed_unit`, `wind_from_deg`, `temp_c`, `humidity_pct` | 171 | `wind_speed`: 189, `wind_from_deg`: 166, `temp_c`: 202, `humidity_pct`: 164 |
| `core_reference/terrain.csv` | 184 KB | 4,186 | `cell_id`, `x_m`, `y_m`, `elevation`, `elevation_unit`, `fuel_density`, `fuel_moisture`, `land_cover` | 90 | `fuel_moisture`: 134 |
| `core_reference/resources.csv` | 169 B | 6 | `unit_id`, `start_cell`, `speed_m_per_min`, `capacity_cells`, `cooldown_min` | 0 | None |
| `core_reference/weather.csv` | 71 KB | 1,571 | `station_id`, `hour`, `x_m`, `y_m`, `wind_speed`, `speed_unit`, `wind_from_deg`, `temp_c`, `humidity_pct` | 35 | `wind_speed`: 75 |
| `core_reference/historical_transitions.csv` | 423 KB | 12,120 | `scenario_id`, `fuel_density`, `moisture`, `slope_deg`, `wind_toward_target_ms`, `distance_m`, `ignited_next_step` | 120 | `moisture`: 303 |

### Key Metadata Contents

- **`scenario_catalog.csv`**: `CAL01` (`calibration`), `BLIND01` (`blind`), `BLIND02` (`blind`). All have `initial_step=0`, `last_truth_step=72`, `initial_ignition_cell=C2015` (`x_m=3100, y_m=3100` → row `31`, col `31`).
- **`checkpoints.csv`**: For all 3 scenarios, `cutoff_step` ∈ `{18, 30, 42, 54, 66}` (`cutoff_minute` ∈ `{180, 300, 420, 540, 660}`), `forecast_horizon_steps_1 = 3`, `forecast_horizon_steps_2 = 6`.
- **`sensor_sources.csv`**:
  - `DRONE_A` (`mobile infrared`, `fraction or pct`) — mobile regional sampling; gaps and artifacts possible
  - `DRONE_B` (`mobile infrared`, `fraction or pct`) — independent mobile sampler; can conflict with `DRONE_A`
  - `SAT_A` (`remote infrared`, `fraction or pct`) — broad-area sampling, variable latency
  - `GROUND_A` (`fixed heat nodes`, `fraction or pct`) — 256 fixed grid anchors (`16 × 16` lattice at `x_m, y_m ∈ {100, 500, ..., 6100}`)
- **`core_reference/resources.csv`**: 6 units (`U1`–`U6`):
  - `U1` (`C0000`, 90 m/min, cap 8, cd 30 min)
  - `U2` (`C0063`, 80 m/min, cap 10, cd 40 min)
  - `U3` (`C4032`, 70 m/min, cap 12, cd 45 min)
  - `U4` (`C4095`, 100 m/min, cap 6, cd 25 min)
  - `U5` (`C0032`, 60 m/min, cap 14, cd 50 min)
  - `U6` (`C2048`, 85 m/min, cap 9, cd 35 min)
  *(Note: these differ slightly from `config.yaml`'s default homogeneous `6 × (speed=2, charges=14, cooldown=1)`. The Blackout optimizer should read `core_reference/resources.csv` when operating on Blackout scenarios while leaving `config.yaml` and existing FIRELINE untouched.)*

---

## 3. Units & Coordinate Conventions

- **Cell indexing:** `C{row*64 + col:04d}`, verified via `C0000=(0,0)`, `C0001=(100,0)`, `C0064=(0,100)`, `C2015=(3100,3100)`, `C4095=(6300,6300)`. Here `x_m = col * 100` (East) and `y_m = row * 100` (North).
- **Wind direction convention:** `weather_packets.csv` and `core_reference/weather.csv` report **`wind_from_deg`** (direction wind blows **FROM**). Converting to direction wind blows **TO**: `(wind_from_deg + 180) % 360`, so `to_x = -sin(from_rad)` and `to_y = -cos(from_rad)`.
  - Verified directly against `CAL01` truth centroid progression:
    - Steps `0–17`: `wind_from_deg ≈ 71°` (blows WSW) → at `T=18`, affected centroid moved from `(3100, 3100)` to `(2788, 2907)` (`dx=-312 m, dy=-193 m`).
    - Steps `24–42`: `wind_from_deg ≈ 195°` (blows NNE) → `T=30→42` burning centroid jumped North (`y: 3234 → 3972 m`).
    - Steps `48–66`: `wind_from_deg ≈ 27°` (blows SSW) → `T=54→66` burning centroid shifted South (`y: 3136 → 2282 m`).
- **Mixed units requiring normalization:**
  - `thermal_packets.csv`: `fraction` (`32,755` rows, nominal `[0, 1]`) and `pct` (`27,778` rows, nominal `[0, 100]`). Normalize `pct / 100.0`.
  - `weather_packets.csv`: `m/s` (`2,024` rows) and `km/h` (`2,063` rows). Normalize `km/h / 3.6`.
  - `core_reference/weather.csv`: `m/s` (`756` rows) and `km/h` (`815` rows). Normalize `km/h / 3.6`.
  - `core_reference/terrain.csv`: `m` (`3,916` unique cells) and `ft` (`180` unique cells). Normalize `ft * 0.3048` → `1482.14–2343.32 m`.
- **`land_cover` vs `burnable`:** Exact match on `CAL01`: `forest` (`1,870`), `grass` (`1,015`), and `shrub` (`1,005`) are all `burnable=1` (`3,890` total); `rock` (`206`) is `burnable=0`.

---

## 4. Data Quality Issues, Missing Values, Duplicates & Contradictions

### 4.1 `thermal_packets.csv` (60,533 rows; 59,179 unique `packet_id`)
- **Duplicates:** `1,354` exact full-row duplicate rows (0 differing payloads for the same `packet_id`).
- **Invalid cell IDs:** `0` (all in `C0000`–`C4095`).
- **Missing / sentinel / out-of-range `thermal_value`:**
  - `NaN`: `1,977` rows (`1,100` fraction, `877` pct).
  - Sentinel `-999`: `2,102` rows (`1,166` fraction, `936` pct).
  - Other `< 0`: `364` rows (`206` fraction, `158` pct).
  - `> 1.0` (fraction) or `> 100.0` (pct): `702` rows (`349` fraction, `353` pct; max `1.9` / `190.0`).
- **Late arrivals (`available_step > event_step`):**
  - `46,716 / 60,533` packets arrive late; `13,817` on time; `0` negative delays.
  - Delay quantiles (steps): min `0`, p25 `1`, median `2`, p75 `3`, p90 `6`, p95 `9`, max `12` (`event_step ∈ [0, 72]`, `available_step ∈ [0, 84]`).
  - Packets with `event_step <= 66` that arrive **after** `T=66`: `CAL01: 869`, `BLIND01: 879`, `BLIND02: 890` (`8,014` total with `available_step > 66`).
- **Per-source blackout / lost-coverage windows** (observed in 6-step `event_step` bins across all scenarios):
  - `DRONE_A`: drops from ~`425` to ~`240–270` packets/bin during `event_step 18–35`.
  - `SAT_A`: drops from ~`430` to ~`109–138` packets/bin during `event_step 24–35`.
  - `DRONE_B`: drops from ~`425` to ~`234–259` packets/bin during `event_step 42–59`.
  - `GROUND_A`: steady ~`505–537` packets/bin (`event_step 0–71`).
- **Per-source sudden bias & `quality_hint` drops:**
  - `DRONE_B`: mean normalized thermal jumps from `~0.19` to `0.35–0.49` during `event_step 24–48` while `quality_hint` drops from `~0.80` to `~0.64`. Confirmed against `CAL01` truth at `T=42` (`mean(y_burn=0) = 0.383`, FPR `0.142` overall vs `0.076–0.113` for others).
  - `GROUND_A`: mean normalized thermal dips to `~0.15–0.19` during `event_step 36–54` while `quality_hint` drops from `~0.79` to `~0.71`.
- **Contradictions** (same `(scenario_id, event_step, cell_id)`, valid clean packets, spread `> 0.5`):
  - `200 / 1,620` multi-source cell-steps (`12.3%` overall): `CAL01: 60/539 (11.1%)`, `BLIND01: 71/522 (13.6%)`, `BLIND02: 69/559 (12.3%)`.
- **Repeated / stuck thermal values:** Only `2` consecutive identical non-clipped (`0 < v < 1`) readings on the same `(scenario, source, cell)` across all 60k rows (`0` within a source's overall timeline). Values `0.0` and `1.0` occur frequently due to clamping.
- **CAL01 accuracy vs truth at exact checkpoint `event_step` (`n = 2,277` clean matched packets):**
  - `DRONE_A` (`n=544`): `burning_now` mean0=`0.245`, mean1=`0.764`, acc@0.5=`0.914`, FPR=`0.086`, FNR=`0.087`.
  - `DRONE_B` (`n=529`): `burning_now` mean0=`0.263`, mean1=`0.783`, acc@0.5=`0.860`, FPR=`0.142`, FNR=`0.119`.
  - `GROUND_A` (`n=379`): `burning_now` mean0=`0.198`, mean1=`0.786`, acc@0.5=`0.929`, FPR=`0.076`, FNR=`0.000`.
  - `SAT_A` (`n=825`): `burning_now` mean0=`0.235`, mean1=`0.738`, acc@0.5=`0.888`, FPR=`0.113`, FNR=`0.089`.
  *(Note: thermal intensity primarily tracks **`burning_now`**, NOT `affected_now`, because burned-out cells cool back down.)*

### 4.2 `weather_packets.csv` (4,087 rows; 3,916 unique `packet_id`)
- **Duplicates:** `171` exact full-row duplicate `packet_id`s (`CAL01: 55`, `BLIND01: 56`, `BLIND02: 60`). In addition, ~`103–106` pairs of distinct `packet_id`s report the exact same `(scenario, station_id, event_step)` with identical `wind_speed`/`temp_c`/`humidity_pct` (some with one field `NaN`).
- **Missing / sentinel / out-of-range values:**
  - `wind_speed`: `189` null, `54` `-999`, `127` out-of-range (`-8, 95 m/s`; `-28.8, 198, 342 km/h`).
  - `wind_from_deg`: `166` null, `58` `-999`, `136` out-of-range (`-45.0, 400.0, 721.0`).
  - `temp_c`: `202` null, `59` `-999`, `0` other out-of-range (valid range up to `33.9 °C`).
  - `humidity_pct`: `164` null, `63` `-999`, `97` out-of-range (`-17.0, 145.0`).
- **Late arrivals:** `2,791 / 4,087` arrive late (`0` negative delays; median delay `1`, p90 `5`, max `12`).
- **Major wind shifts (huge finding — all 3 scenarios differ!):**
  - `CAL01`: `wind_from_deg` `~71–75°` (steps `0–17`, `6.5–7.3 m/s`) → **`~190–199°`** (steps `24–42`, `~10.3 m/s`) → **`~25–31°`** (steps `48–72`, `7.1–9.7 m/s`).
  - `BLIND01`: `~72–82°` (`0–23`, `6.5–7.8 m/s`) → **`~241–251°`** (`30–47`, `~10.3 m/s`) → **`~146–151°`** (`54–72`, `6.9–8.3 m/s`).
  - `BLIND02`: `~70–80°` (`0–17`, `6.7–7.6 m/s`) → **`~320–327°`** (`24–41`, `~10.3 m/s`) → **`~170–183°`** (`48–72`, `7.0–9.5 m/s`).
- **Coverage drop:** Weather packet counts dip from ~`115–122` to ~`79–95` per 6-step bin during `event_step 18–47` in all 3 scenarios.

### 4.3 `core_reference/*`
- `terrain.csv`: `4,186` rows → `4,096` unique cells (`90` exact duplicates, 0 conflicting duplicates); `180` rows in `ft`; `70` unique cells with `fuel_density == -999`; `130` unique cells with `NaN` `fuel_moisture` (need spatial/median imputation).
- `weather.csv`: `1,571` rows across `64` stations & `24` hours; `35` exact duplicates; `75` `NaN` `wind_speed`; mixed `m/s` / `km/h` (`3.01–9.87 m/s`, `14.85–29.44 °C`, `15.4–69.9%` RH).
- `historical_transitions.csv`: `12,120` rows across `120` historical scenarios; `120` exact duplicates; `303` `NaN` `moisture`; positive rate `0.1969`. Logistic fit confirms strong physical dependence:
  - `intercept=-1.153`, `fuel_density=+3.105`, `moisture=-5.176`, `slope_deg=+0.046`, `wind_toward_ms=+0.123`, `dist_cells=-0.885` (`train logloss=0.3704`).

---

## 5. `calibration_truth.csv` Consistency Check (`CAL01`)

| `cutoff_step` | Cells | `burning_now` | `affected_now` | `new_affected_3` | `new_affected_6` | `burnable` | Violations (`new` on `affected` or `new3 > new6`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 18 | 4,096 | 94 | 170 | 73 | 172 | 3,890 | 0 |
| 30 | 4,096 | 209 | 569 | 127 | 275 | 3,890 | 0 |
| 42 | 4,096 | 338 | 1,211 | 229 | 415 | 3,890 | 0 |
| 54 | 4,096 | 404 | 2,060 | 226 | 422 | 3,890 | 0 |
| 66 | 4,096 | 398 | 2,920 | 242 | 409 | 3,890 | 0 |

Notice: `calibration_truth.csv` gives `burning_now`, `affected_now`, `new_affected_3`, and `new_affected_6` — it does **not** separately include `burning_3`, `burning_6`, `affected_3`, or `affected_6` (though note `affected_3 = affected_now + new_affected_3` and `affected_6 = affected_now + new_affected_6` identically by definition!).

---

## 6. Required Submission Output Format

**Gap / ambiguity flagged:** Neither `PS1_THE_BLACKOUT_Participant_Release.pdf` nor any file in `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` specifies:
- exact output filename(s) or directory,
- exact CSV column names, or
- whether `CAL01` rows should be included alongside `BLIND01` and `BLIND02` (or separate files per blind scenario).

**Proposed default schema (if no separate organizer template exists):**
- One CSV per blind scenario (plus a combined file if preferred): `outputs/blackout_BLIND01_submission.csv`, `outputs/blackout_BLIND02_submission.csv` (`20,480` rows each = `5 checkpoints × 4,096 cells`, ordered by `cutoff_step`, `cell_id`):
  ```text
  scenario_id,cutoff_step,cell_id,p_burning_now,p_affected_now,p_burning_3,p_affected_3,p_new_affected_3,p_burning_6,p_affected_6,p_new_affected_6
  ```
  - Matches `calibration_truth.csv` key columns (`scenario_id,cutoff_step,cell_id`).
  - Covers every target described in the PDF and in Step 5 of the mission brief (`P(active burning)`, `P(affected, cumulative)`, and `P(newly affected)` at checkpoint `T`, `+30 min / 3 steps`, and `+60 min / 6 steps`).
  - Consistency enforced: all values in `[0, 1]`, `p_affected_6 >= p_affected_3 >= p_affected_now >= p_burning_now`, `p_new_affected_h <= p_affected_h`, and `p_new_affected_h = 0` when cell is already affected (in expectation: `p_new_affected_h <= 1 - p_affected_now` and `p_new_affected_h == 0` when `p_affected_now == 1`).
