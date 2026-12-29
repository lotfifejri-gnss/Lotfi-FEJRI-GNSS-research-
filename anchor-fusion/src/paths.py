"""Folders. Set GNSS_WORK to keep large files elsewhere."""
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
WORK = pathlib.Path(os.environ.get('GNSS_WORK', ROOT / 'work'))
WORK.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(exist_ok=True)
