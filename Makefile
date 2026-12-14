.PHONY: actidvideo test

PYTHON ?= python3

actidvideo:
	$(PYTHON) -m pytest tests/test_actid_video.py -v

test:
	$(PYTHON) -m pytest tests/ -v
