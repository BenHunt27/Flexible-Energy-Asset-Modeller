# GB Grid-Scale Flexibility Simulator (`gb-flex-sim`)

An open-data, strictly causal Great Britain (GB) grid-scale energy flexibility simulator built around late-2026 NESO/Elexon market rules, supporting **Li-Ion BESS** (LFP/NMC with Xu et al. piecewise wear & ASTM E1049-85 rainflow), **3-Mode PEM/Alkaline Electrolysers** (UK LCHS v4 & HAR LCHA), and **Long-Duration H2-Mn Flow Storage** (Ofgem LDES Cap-and-Floor Window 2).

## Quickstart

```powershell
# 1. Create & activate Python 3.13 virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install editable package (core physics + keyless open data lake)
pip install -e .

# 3. Validate all 9 YAML configs & run all 23 offline-safe pytest invariants
python config.py --validate
pytest -v

# 4. Run the 14-day synthetic GB multi-asset benchmark suite
python gb_flex_sim.py

# 5. Pull live keyless GB market data (Elexon SIP/NIV/MID + NESO EAC + Carbon Intensity) & backtest
python scripts/ingest_gb_data.py --live-demo --days 3
```

## Architecture Overview
- **`gb_flex_sim.py`**: Core Layer 2 physics, DST-safe UK calendar (`46/48/50` SPs), Option B+ probabilistic BM MILP solvers (HiGHS), and CRN benchmark scorecard.
- **`stage2_data_pipeline.py` & `src/gbflex/`**: Keyless Elexon BMRS v1, UK Carbon Intensity, and NESO CKAN EAC clients, Parquet/DuckDB lake builder, and zero-lookahead `HistoricalCausalView`.
- **`configs/`**: Pydantic v2 validated YAML profiles for 4 asset classes and 5 GB TNUoS/boundary regions (`B4`, `B6`, `EC5`, `Zone 21`, `Nursling`).
