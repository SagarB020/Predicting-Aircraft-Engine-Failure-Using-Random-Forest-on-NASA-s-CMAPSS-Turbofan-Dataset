# Predicting-Aircraft-Engine-Failure-Using-Random-Forest-on-NASA-s-CMAPSS-Turbofan-Dataset
## Predictive Aircraft Engine Failure — Random Forest on NASA CMAPSS (FD001)

A predictive maintenance project that estimates Remaining Useful Life (RUL) of aircraft engines using the NASA CMAPSS Turbofan dataset (FD001) and a Random Forest regressor. The goal is to detect equipment degradation early and enable data-driven maintenance scheduling to reduce downtime and costs.

## Key highlights
- Model: RandomForestRegressor (n_estimators=200, max_depth=12, random_state=42)
- Dataset: NASA CMAPSS Turbofan Dataset — FD001 (train set)
- Evaluation on held-out test split:
  - R2: 0.9947
  - RMSE: 2.988 cycles
- Clean, reproducible notebook: `Predictive_maintenance.ipynb`
- Focus areas: data cleaning, feature engineering, scaling, modeling, evaluation, and EDA

## Project Summary (elevator pitch)
I built a predictive maintenance pipeline to predict engine Remaining Useful Life (RUL). After cleaning and preprocessing telemetry and operational settings, I trained a Random Forest regressor that achieves strong predictive performance (R2 ≈ 0.995). This project demonstrates the ability to turn noisy time-series telemetry into actionable predictions to support maintenance decisions.

## Why this matters
Predicting failures before they occur:
- Reduces unplanned downtime and maintenance costs
- Enables proactive component replacement
- Improves safety and operational efficiency for airlines and fleet operators

## Dataset
- Source: NASA CMAPSS Turbofan Simulation Data (FD001)
- Data used: `train.csv` (unit_number, time_in_cycles, operational settings, sensor readings)
- RUL clipping: RUL values clipped at 125 cycles to reduce extreme targets and improve model stability (as used in the notebook)

## What I did (methodology)
1. Exploratory Data Analysis (EDA)
   - Visualized engine lifespan distribution to inspect failure patterns and class imbalance.
2. Data cleaning & feature selection
   - Identified and removed constant features.
   - Handled non-numeric columns via conversion/factorization and filled missing values with medians.
3. Feature scaling
   - Applied MinMaxScaler before modeling to ensure consistent ranges across features.
4. Modeling
   - Split data into train/test (80/20).
   - Trained RandomForestRegressor (n_estimators=200, max_depth=12, n_jobs=-1).
5. Evaluation
   - Reported R2 and RMSE on test set.
   - Visualized distribution and inspected residuals (notebook contains plots).

## Results
- R2: 0.9947388599649534
- RMSE: 2.987593721585564

These results indicate the model predicts RUL with high accuracy on the held-out split. Note: further validation on the official CMAPSS test/RUL targets and cross-validation should be done for production-ready assessment.

## What recruiters / hiring managers should look for
- Strong end-to-end pipeline: EDA → cleaning → preprocessing → modeling → evaluation
- Practical handling of real-world dataset issues (constant features, non-numeric values, missing data)
- Good model selection and tuning (Random Forest with sensible hyperparameters)
- Reproducibility (notebook includes exact steps and parameters)
- Visualization skills that help communicate model behavior and data characteristics

## Files in this repo
- `Predictive_maintenance.ipynb` — Jupyter notebook with all code, EDA, model training, and evaluation
- (Optional) `requirements.txt` — list of Python packages used (see below for suggested contents)

## How to run / reproduce
1. Clone the repository:
   git clone <your-repo-url>
2. Install dependencies (recommended in a venv):
   pip install -r requirements.txt
   Suggested requirements:
   - numpy
   - pandas
   - matplotlib
   - seaborn
   - scikit-learn
   - jupyterlab / notebook
3. Place the CMAPSS FD001 `train.csv` in the path expected by the notebook or update the path in the notebook:
   Example:
   - C:/.../Aircraft_Engine_Dataset/FD001/train.csv
4. Launch the notebook:
   jupyter lab
5. Run cells top-to-bottom. The notebook includes:
   - Data loading & preprocessing
   - EDA (engine lifespan histogram, other visuals)
   - Model training and evaluation (R2, RMSE)
   - Model inference on test split

## Potential improvements / next steps
- Use time-series aware features: rolling statistics, trend/seasonality, and lag features per unit.
- Use sequence models (LSTM, GRU) or temporal convolution for per-unit time-series modeling.
- Use cross-validation grouped by `unit_number` to avoid leakage and better estimate generalization.
- Hyperparameter optimization (Grid Search / Randomized Search / Bayesian Optimization).
- Train and evaluate on the official CMAPSS test set and RUL targets to compute challenge metrics.
- Deploy the model with an API and monitoring for concept drift.

## Business impact & deployment considerations
- Integrate predictions into maintenance planning dashboards (alerts for low RUL).
- Combine with cost models to optimize maintenance scheduling vs. replacement decisions.
- Monitor model drift and sensor health; incorporate feedback loops for continuous learning.

## Skills demonstrated
- Python, Pandas, NumPy
- Data cleaning & feature engineering
- Visualization (matplotlib, seaborn)
- Machine learning (scikit-learn, Random Forest)
- Model evaluation and interpretation
- Reproducible data science workflows (Jupyter)


