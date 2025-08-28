#!/usr/bin/env python3
"""Generate synthetic customer churn dataset (classification)."""
import argparse
import pandas as pd
import numpy as np

def generate(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    # Simple synthetic features
    tenure = rng.integers(0, 72, size=n)            # months
    monthly_charges = rng.normal(70, 30, size=n).clip(10, 200)
    total_charges = (tenure * monthly_charges) + rng.normal(0, 100, size=n)
    contract = rng.choice(['month-to-month','one-year','two-year'], size=n, p=[0.6,0.25,0.15])
    internet = rng.choice(['DSL','Fiber optic','No'], size=n, p=[0.3,0.5,0.2])
    tech_support = rng.choice(['Yes','No'], size=n, p=[0.2,0.8])
    # churn probability increases with month-to-month, high monthly charges, short tenure, and fiber
    churn_prob = (
        0.35*(contract == 'month-to-month').astype(float) +
        0.25*(internet == 'Fiber optic').astype(float) +
        0.25*(monthly_charges / monthly_charges.max()) +
        0.15*(1 - (tenure / (tenure.max()+1)))
    )
    churn = (rng.random(n) < churn_prob).astype(int)
    df = pd.DataFrame({
        'tenure': tenure,
        'monthly_charges': monthly_charges.round(2),
        'total_charges': total_charges.round(2),
        'contract': contract,
        'internet': internet,
        'tech_support': tech_support,
        'churn': churn
    })
    return df

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', type=int, default=1000)
    p.add_argument('--out', type=str, default='data/churn_data.csv')
    args = p.parse_args()
    df = generate(args.rows)
    out_dir = os.path.dirname(args.out) or '.'
    import os
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")

if __name__=='__main__':
    main()
