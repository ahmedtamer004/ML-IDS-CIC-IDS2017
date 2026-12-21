# Network Intrusion Detection System (ML-IDS)

A desktop Machine Learning application built in Python to classify network traffic and detect cyber attacks using the **CIC-IDS2017** dataset. The app features a dark-mode GUI built with CustomTkinter and separates data cleaning, preprocessing, modeling, and evaluation into modular files.

## Project Structure

```text
Code/
├── data_handler.py       # Loads raw CSVs, drops leakage columns, fixes Inf/NaN & duplicates
├── preprocessing.py      # Stratified splitting, train-only MinMaxScaler & benign undersampling
├── stats_helper.py       # Mean, deviations (x - mean), linear trend & residual helpers
├── proposal_models.py    # Trains & evaluates the 5 supervised models + feature importance
├── metrics_helper.py     # Computes Macro-F1, Micro-F1, Precision, Recall & Accuracy
├── gui.py                # CustomTkinter dashboard and Matplotlib visualizations
├── main.py               # Entry point to launch the application
└── requirements.txt      # Required Python packages
```

## How to Run & Launch the App

1. Make sure **Python 3.10+** is installed on your machine.
2. Open a terminal inside the `Code/` folder:
   ```bash
   cd "Code"
   ```
3. (Optional) Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```
4. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
5. Launch the desktop app:
   ```bash
   python main.py
   ```

## Workflow (Inside the App)

1. **Overview (Raw Data):** Displays raw class distribution and dataset quality metrics after loading CSV files.
2. **Import & Clean Data:** Select one or more CIC-IDS2017 CSV files, remove leakage columns (IPs, IDs, timestamps), fix `Inf`/`NaN` values, drop duplicates, and export `clean_csv/updated.csv`.
3. **Load Cleaned Dataset:** Inspect the cleaned dataset table and confirm there are no missing values.
4. **Train Models:** Choose a split (`70/15/15 Stratified`, `70/30 Stratified`, `Friday Holdout`, or `80/20`), classification mode (Binary or 6-Class), sample size, and train 5 models alongside a `Majority Baseline`:
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - Gradient Boosting (`HistGradientBoostingClassifier`)
   - MLP (Neural Network)
5. **Evaluation & Diagnostics:** View per-class metrics, statistical summaries (`X̄`, `X - X̄`), decision boundaries, feature importance, and the binary confusion matrix.
6. **Final Results Dashboard:** Inspect the traffic breakdown donut chart, top 10 attack-detecting features, and the ranked model leaderboard.

## Key Results Summary

On a **50,000-row sample** using a **70/15/15 Stratified split** (7,500 test flows) with **6-class grouping** and **train-only benign undersampling**:
- **Best Model:** Gradient Boosting (`HistGradientBoostingClassifier`)
- **Macro-F1:** `86.58%`
- **Benign False Positive Rate (FPR):** `0.43%`
- **Test Traffic Breakdown:** 6,209 Normal (`82.8%`) | 1,291 Attacks (`17.2%`)
- **Top Features:** `Fwd IAT Min` (15.1%), `Flow IAT Mean` (15.0%), `PSH Flag Count` (13.4%), `Destination Port` (12.7%)