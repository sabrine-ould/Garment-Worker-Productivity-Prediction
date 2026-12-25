# Project 8 — Manufacturing Productivity and Target Attainment

**Dataset:** Productivity Prediction of Garment Employees (UCI #597 — 1,197 samples, 14 original features)  
**Group Members:** OULD AROUSSI Sabrine, MESSAOUDI Assia Maroua, LAKHDARI Islam  
**Fixed Random Seed:** `RANDOM_STATE = 42` (defined in `notebooks/shared_methodology.py`)

## Structure
- `data/garments_worker_productivity.csv` — Original UCI dataset
- `data/Garment_Productivity_Clean.csv` — Cleaned shared dataset exported by `data_preprocessing.ipynb`
- `notebooks/shared_methodology.py` — Single shared source of truth: chronological 80/20 split, 5-fold expanding `TimeSeriesSplit`, leakage-free preprocessing (`ColumnTransformer` with `wip_strategy` in `{'median', 'zero', 'drop'}`), and PCA builder
- `notebooks/data_preprocessing.ipynb` — Shared EDA, cleaning, target derivation (`below_target`), and row-wise feature engineering
- `notebooks/Regression_Modeling.ipynb` — Regression modeling (`actual_productivity`): Dummy Baseline, Decision Tree, and SVR (kernel selection `linear` vs. `rbf` on CV → `rbf` selected), 3-way WIP CV decision (`drop` selected), PCA comparison, `RandomizedSearchCV` tuning, single held-out test evaluation, and NumPy CART Decision Tree from scratch
- `requirements.txt` — Python dependencies for reproducibility

## Execution Order
1. Install dependencies: `pip install -r requirements.txt`
2. Run `notebooks/data_preprocessing.ipynb` (**Kernel → Restart & Run All**)
3. Run `notebooks/Regression_Modeling.ipynb` (**Kernel → Restart & Run All**)
