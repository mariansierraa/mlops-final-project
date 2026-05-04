.PHONY: install lint test train

install:
	pip install --upgrade pip && pip install -r requirements.txt

lint:
	flake8 src/ tests/ --max-line-length=100

test:
	pytest tests/ -v

train:
	python -m src.train