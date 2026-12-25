"""Regenerate the educational synthetic credit-risk dataset."""
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUT = BASE_DIR / "data" / "credit_risk_sample.csv"

def main():
    rng = np.random.default_rng(42)
    n = 1200
    age = rng.integers(21, 66, n)
    income = np.clip(rng.lognormal(np.log(52000), .48, n), 12000, 250000).round()
    loan = np.clip(rng.lognormal(np.log(350000), .65, n), 30000, 2500000).round()
    term = rng.choice([12, 24, 36, 48, 60], n, p=[.08,.16,.32,.18,.26])
    credit = rng.choice(["Good", "Average", "Poor"], n, p=[.52,.32,.16])
    employment = np.minimum(rng.gamma(2.2, 3, n), 35).round(1)
    debt = np.clip(rng.lognormal(np.log(45000), .8, n), 0, 600000).round()
    savings = np.clip(rng.lognormal(np.log(80000), .9, n), 0, 1200000).round()
    dependents = rng.integers(0, 5, n)
    penalty = pd.Series(credit).map({"Good": -1.0, "Average": .15, "Poor": 1.25}).to_numpy()
    dti = loan / np.maximum(income * (term/12), 1)
    debt_ratio = debt / np.maximum(income * 12, 1)
    logit = -2.15 + 1.6*penalty + 2.1*np.clip(dti,0,3) + np.clip(debt_ratio,0,2) - .035*employment - .0000012*savings + .12*dependents + .012*(age<25)
    probability = 1/(1+np.exp(-logit))
    defaulted = rng.binomial(1, np.clip(probability, .02, .92))
    frame = pd.DataFrame({
        "age": age, "monthly_income": income.astype(int), "loan_amount": loan.astype(int),
        "loan_term_months": term, "credit_history": credit, "employment_years": employment,
        "existing_debt": debt.astype(int), "savings": savings.astype(int),
        "dependents": dependents, "defaulted": defaulted
    })
    OUT.parent.mkdir(exist_ok=True)
    frame.to_csv(OUT, index=False)
    print(f"Saved {len(frame)} synthetic records to {OUT}")

if __name__ == "__main__":
    main()
