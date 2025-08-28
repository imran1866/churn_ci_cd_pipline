def test_training_runs(tmp_path):
    # Ensure train script runs and writes model file
    import pandas as pd
    from src.features import preprocess
    from src.model import train as train_model
    # create tiny dataset
    df = pd.DataFrame({
        'tenure':[1,2,3,4],
        'monthly_charges':[10,20,30,40],
        'total_charges':[10,40,90,160],
        'contract':['month-to-month','one-year','month-to-month','two-year'],
        'internet':['No','DSL','Fiber optic','DSL'],
        'tech_support':['No','Yes','No','Yes'],
        'churn':[0,0,1,0]
    })
    X = preprocess(df)
    y = df['churn']
    out = train_model(X, y, output_path=str(tmp_path/'model.joblib'))
    assert 'model_path' in out
    assert out['accuracy'] >= 0.0
