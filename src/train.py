#!/usr/bin/env python3
"""Train the churn model from CSV data."""
import argparse
import pandas as pd
from src.features import preprocess
from src.model import train as train_model
import json

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-path', required=True)
    p.add_argument('--output', default='models/model.joblib')
    args = p.parse_args()
    df = pd.read_csv(args.data_path)
    X = preprocess(df)
    y = df['churn']
    result = train_model(X, y, output_path=args.output)
    print(json.dumps(result, indent=2))

if __name__=='__main__':
    main()
