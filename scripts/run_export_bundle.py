"""Optional - write the self-contained inference bundle (outputs/inference_bundle/).

Needs the train-twin, baselines and retrieval-ablation outputs. The bundle is
what scripts/run_external_eval.py reads to score an external test set.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inference_bundle import export

if __name__ == '__main__':
    export()
