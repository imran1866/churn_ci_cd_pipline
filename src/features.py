"""Feature engineering utilities."""
import pandas as pd

def preprocess(df):
    df = df.copy()
    # Simple encoding and filling
    df['contract_m2m'] = (df['contract'] == 'month-to-month').astype(int)
    df['internet_fiber'] = (df['internet'] == 'Fiber optic').astype(int)
    df['tech_support_yes'] = (df['tech_support'] == 'Yes').astype(int)
    features = df[['tenure','monthly_charges','total_charges','contract_m2m','internet_fiber','tech_support_yes']]
    return features
