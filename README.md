# ReworkVision

Sanitized development source based on 3.6.4.5 Experimental. For offline development only. Do not use for production decisions.

Use Python 3.12 or 3.13 in a clean virtual environment. Install dependencies with `python -m pip install -r requirements.txt` and launch with `python gui.py`. The optional deep learning dependencies belong in a separate environment.

The original model, factory recipe, reference manifest, calibration thresholds, inspection records, site notes, Windows packaging and binary assets are excluded. The original frozen validation and reference-model workflows are unavailable. Use synthetic inputs for development. Keep local datasets, models and outputs outside the repository.
The hybrid simulator displays 0.5 as an uncalibrated example. Supply your own validated thresholds before running a simulation.
