# Convenience targets. Scripts resolve data and model paths from the
# repository root, so these targets work from anywhere; make still assumes
# the root for its own relative paths.

PY     ?= .venv/bin/python
PIP    ?= .venv/bin/pip
PYTHON ?= python3.14

.DEFAULT_GOAL := help

.PHONY: help venv install install-lock lock augment test-split train test app clean-runtime

help:
	@echo "make install        Create .venv and install requirements.txt"
	@echo "make install-lock   Install the exact versions from requirements.lock.txt"
	@echo "make lock           Re-freeze the exact environment into requirements.lock.txt"
	@echo "make augment        Generate _aug copies of training images and labels"
	@echo "make test-split     Move one third of the validation set into images/test"
	@echo "make train          Fine-tune yolo26s.pt on data.yaml"
	@echo "make test           Evaluate the trained checkpoint on the test split"
	@echo "make app            Launch the Streamlit lecture dashboard"
	@echo "make clean-runtime  Delete snapshots, transcript and topics from a previous run"

venv:
	$(PYTHON) -m venv .venv

install: venv
	$(PIP) install -r requirements.txt

install-lock: venv
	$(PIP) install -r requirements.lock.txt

lock:
	$(PIP) freeze > requirements.lock.txt

augment:
	$(PY) augment.py

test-split:
	$(PY) scripts/make_test_split.py

train:
	$(PY) train.py

test:
	$(PY) test.py

app:
	$(PY) -m streamlit run app.py

clean-runtime:
	rm -f snapshot.jpg snapshot_temp.jpg transcript.txt topics.jsonl
	rm -rf snapshots
