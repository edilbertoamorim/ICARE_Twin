"""Score an external test set with the frozen models (inference only).

    python scripts/run_external_eval.py                         # data/external -> outputs/external/external
    python scripts/run_external_eval.py --external /path/siteX  # any folder with the same layout
    python scripts/run_external_eval.py --bundle /path/bundle --name siteX

Input layout and file formats: examples/README.md. Nothing is fit on the
external patients; everything comes from the inference bundle.
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import EXTERNAL_DIR, BUNDLE_DIR
from external_eval import score

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--external', default=str(EXTERNAL_DIR), help='external data folder (default: config.EXTERNAL_DIR)')
    ap.add_argument('--bundle', default=str(BUNDLE_DIR), help='inference bundle folder (default: config.BUNDLE_DIR)')
    ap.add_argument('--name', default=None, help='output subfolder under outputs/external (default: external folder name)')
    ap.add_argument('--device', default=None, help='cuda / cpu (default: cuda if available)')
    a = ap.parse_args()
    score(a.external, a.bundle, a.name, a.device)
