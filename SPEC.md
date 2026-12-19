# Fireline spec
- Grid 64x64, 100 m cells, 10-min steps, 1 cell = 1 ha
- Python, numpy, pandas, scipy, lightgbm, numba, streamlit, plotly
- Fully offline core; one config.yaml for all parameters; seeded RNG
- Simulator: probabilistic cellular automaton (8 neighbours)
  p = p_base(fuel) * f_wind * f_slope * f_moisture / distance
- Units: speed, charges, radius, cooldown; cannot enter burning cells
- Baseline policy: nearest burning cell
- Optimised policy: front/flank scoring + Hungarian assignment
- Evaluate over 30 seeds, report mean ± std
- Modules: preprocess, simulator, risk_model, agents, optimizer, evaluate, app