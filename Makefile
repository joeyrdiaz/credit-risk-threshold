PY ?= python

.PHONY: setup data features train report ablation app test fixture all clean

setup:
	$(PY) -m pip install -r requirements.txt

data:            ## download the public CC0 mirror (about 1.7 GB) and verify its checksum
	$(PY) -m src.download_data

features:
	$(PY) -m src.data

train:           ## fit, calibrate, choose threshold, write reports/metrics.json and charts
	$(PY) -m src.train

report:
	$(PY) -m src.report

ablation:        ## refit the champion without grade, sub grade, rate, installment; writes reports/ablation/
	$(PY) -m src.ablation

app:
	streamlit run app/streamlit_app.py

fixture:         ## regenerate the small synthetic test fixture
	$(PY) -m src.make_fixture

test:
	$(PY) -m pytest -q

all: data features train report

clean:
	rm -rf data/processed reports/fixture
