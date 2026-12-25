# Credit Risk Analysis System

A beginner-friendly educational capstone starter project built with Python, Pandas,
Scikit-learn, Plotly and Streamlit.

## Important note about the included data
`data/credit_risk_sample.csv` is a **synthetic teaching dataset** generated for this
starter project. It is not real banking data and does not represent a validated credit
risk model. The displayed probabilities and recommendations are demonstrations only.
Do not use this application to approve or reject real loan applicants.

Your assignment suggests using a Kaggle Credit Risk Dataset, Loan Prediction Dataset,
or Banking Customer Dataset. Before final submission, discuss with your instructor
which real/public dataset and target label you should use, then replace the sample
data and adapt the target/feature columns in `train_model.py` and `app.py`.

## 1. Install Python
Install Python 3.10 or newer from https://www.python.org/downloads/
During installation on Windows, select **Add Python to PATH**.

## 2. Open the folder in VS Code
1. Extract the ZIP file.
2. Open VS Code.
3. Select File -> Open Folder.
4. Choose the `Credit_Risk_Analysis` folder.

## 3. Create a virtual environment (Windows PowerShell)
Open Terminal -> New Terminal in VS Code and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt terminal and run:
```bat
.venv\Scripts\activate.bat
```

## 4. Install packages
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Train the model
```bash
python train_model.py
```
This creates `models/credit_risk_pipeline.pkl` and `models/model_metrics.txt`.
The Streamlit app can also train the model automatically the first time it runs.

## 6. Run the dashboard
```bash
streamlit run app.py
```
Open the local address printed in the terminal (usually http://localhost:8501).

## Project pages
- Overview Dashboard: summary metrics and visualizations
- Applicant Risk Prediction: enter applicant details and estimate default risk
- Dataset Explorer: inspect and download the included CSV
- Model Information: algorithm, evaluation metrics and limitations

## Google Colab
You can upload `data/credit_risk_sample.csv` to Colab and explore it there.
For a simple start:
```python
import pandas as pd
df = pd.read_csv("credit_risk_sample.csv")
df.head()
df.info()
df.describe()
```
The final interactive dashboard is intended to run locally using Streamlit.

## Folder structure
```text
Credit_Risk_Analysis/
├── app.py
├── train_model.py
├── generate_dataset.py
├── requirements.txt
├── README.md
├── data/
│   └── credit_risk_sample.csv
└── models/
    └── (model files created after training)
```

## Before submission
- Replace synthetic data with an instructor-approved public dataset.
- Re-run preprocessing, training, testing and evaluation.
- Capture genuine screenshots of your working dashboard.
- Write your report based on the actual dataset, model results and work completed.
- Add your own GitHub repository and deployment link.
- Do not claim deployment or testing until you have completed it.
