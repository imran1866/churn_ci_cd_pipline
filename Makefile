.PHONY: gen-data train run test

gen-data:
	python tools/generate_synthetic_data.py --rows 1000 --out data/churn_data.csv

train:
	python src/train.py --data-path data/churn_data.csv --output models/model.joblib

run:
	python src/app.py

test:
	pytest -q
