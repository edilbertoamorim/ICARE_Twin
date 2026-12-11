"""
inference_bundle.py — everything needed to score NEW patients, in one folder.

Collects the trained models and every transform fitted on the training
patients, so an external test set can be scored without the training data:

    <bundle>/bundle.pkl              fitted transforms, frozen settings, provenance
    <bundle>/cebra_model.pt          CEBRA encoder
    <bundle>/twin_models.pt          digital-twin seed ensemble
    <bundle>/reference_models.pt     reference-transformer seed ensemble
    <bundle>/retrieval_library.npz   development patients' retrieval streams (the analog library)
    <bundle>/internal/*.csv          internal test-set results, for the internal-vs-external table
    <bundle>/README.md               what each file is

Frozen settings (nothing is re-chosen on external data): the temperature T,
the decision thresholds chosen on the internal test set, the retrieval k*
chosen on development patients, the HMM parameters and the clinical
logistic regression.

Contains trained weights and development-patient summary features (no raw
EEG, no identifiers beyond the I-CARE patient ids). Check the data use
agreement before sharing it outside the lab.
"""
import json
import pickle
import shutil
import subprocess
import time

import numpy as np
import pandas as pd

from config import (BUNDLE_DIR, MODELS_DIR, METRICS_DIR, PPNET_TRAIN, HANDOFF_STEP4, HANDOFF_MATCH,
                    TRAIN as CEBRA_TRAIN, FIG, ROOT)
from progress import log, step, done

FEATURE_STREAMS = ['cebra', 'protopnet', 'proto_acts', 'labelfreq', 'qeeg']   # = twin.FEATURE_STREAMS
INTERNAL = {'twin': ['metrics_A_headline.csv', 'metrics_B3_bootstrap_CI_all_models.csv',
                     'metrics_C_clinical_operating_points.csv', 'metrics_D_thresholds.csv',
                     'metrics_E_hourly_twin.csv', 'metrics_M_fixed_cohort_anytime.csv'],
            'baselines': ['baselines_hourly.csv'],
            'retrieval': ['retrieval_topk_sweep.csv', 'retrieval_calibration_bins.csv']}


def _need(p, what):
    if not p.exists():
        raise SystemExit(f'missing {p}\n  ({what})')
    return p


def nan_fill_medians(npz_path, keys, chunk=128):
    """Train column medians of the finite values: preprocess.py's NaN/inf fill, recomputed
    column by column (order-invariant, so identical to the value preprocess.py used)."""
    d = np.load(npz_path, allow_pickle=True)
    out = {}
    for key in keys:
        A = d[key]
        med = np.empty(A.shape[1], np.float64)
        for c0 in range(0, A.shape[1], chunk):
            B = A[:, c0:c0 + chunk].astype(np.float32).astype(np.float64)
            m = np.nanmedian(np.where(np.isfinite(B), B, np.nan), axis=0)
            med[c0:c0 + chunk] = np.where(np.isfinite(m), m, 0.0)
        out[key] = med
    return out


def _git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True,
                              text=True, timeout=10).stdout.strip() or 'unknown'
    except Exception:
        return 'unknown'


def export():
    log(f'inference bundle -> {BUNDLE_DIR}')
    state_p = _need(MODELS_DIR / 'twin_inference_state.pkl', 'rerun the train-twin step; it writes this file')
    for f in ('twin_models.pt', 'reference_models.pt', 'cebra_model.pt', 'cebra_scaler.pkl'):
        _need(MODELS_DIR / f, 'rerun the pipeline up to train twin')
    hmm_p = _need(METRICS_DIR / 'baselines' / 'hmm_params.npz', 'run the baselines step first')
    topk_p = _need(METRICS_DIR / 'retrieval' / 'retrieval_topk_sweep.csv', 'run the retrieval-ablation step first')
    _need(METRICS_DIR / 'twin' / 'metrics_D_thresholds.csv', 'train twin writes it')
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    (BUNDLE_DIR / 'bundle.pkl').unlink(missing_ok=True)       # written last: its presence means complete

    step('CEBRA preprocessing: PCA, scalers and NaN-fill medians (from the training split)')
    cs = pickle.load(open(MODELS_DIR / 'cebra_scaler.pkl', 'rb'))
    cebra = dict(pca=cs['pca'], scalers=cs['scalers'], feature_keys=list(cs['feature_keys']),
                 pca_key=cs['pca_key'], bin_sec=cs['bin_sec'],
                 nan_fill=nan_fill_medians(PPNET_TRAIN, cs['feature_keys']),
                 num_units=int(CEBRA_TRAIN['NUM_UNITS']), output_dim=int(CEBRA_TRAIN['OUTPUT_DIM']),
                 temperature=float(CEBRA_TRAIN['TEMPERATURE']))

    step('twin, reference and clinical transforms')
    state = pickle.load(open(state_p, 'rb'))

    step('frozen thresholds from the internal test set')
    D = pd.read_csv(METRICS_DIR / 'twin' / 'metrics_D_thresholds.csv', index_col=0)
    C = pd.read_csv(METRICS_DIR / 'twin' / 'metrics_C_clinical_operating_points.csv')
    thresholds = {name: float(D.loc[name, 'threshold']) for name in D.index}
    for _, r in C[C.direction == 'poor'].iterrows():
        if str(r.operating_point).startswith('TPR @ FPR') and np.isfinite(r.P_good_thresh):
            thresholds[f'poor: {r.operating_point}'] = float(r.P_good_thresh)
    unreachable = [k for k, v in thresholds.items() if not np.isfinite(v)]
    thresholds = {k: v for k, v in thresholds.items() if np.isfinite(v)}
    for k, v in thresholds.items():
        step(f'  {k:38s} P(good) threshold {v:.4f}')
    if unreachable:
        step(f'  left out (not reachable on the internal test set): {", ".join(unreachable)}')

    step('retrieval library (development patients) and k*')
    t4 = np.load(HANDOFF_STEP4, allow_pickle=True)
    tm = np.load(HANDOFF_MATCH, allow_pickle=True)
    tk = pd.read_csv(topk_p)
    k_star = int(tk.loc[tk.chosen_on_train, 'k'].iloc[0])
    lib = dict(train_pids=t4['train_pids'], y_train=t4['y_train'], hidden_train=t4['hidden_train'],
               current_hours=tm['current_hours'], clin_train=tm['clin_train'])
    for s in FEATURE_STREAMS:
        lib[f'{s}_train'] = tm[f'{s}_train']
    np.savez_compressed(BUNDLE_DIR / 'retrieval_library.npz', **lib)
    step(f'  {len(lib["y_train"])} library patients, k* = {k_star}, alpha = {FIG["ALPHA"]}')

    step('HMM baseline parameters')
    h = np.load(hmm_p)
    y_tr = t4['y_train'].astype(float)
    hmm = {w: tuple(h[f'{w}_{k}'] for k in ('pi', 'A', 'B')) for w in ('good', 'poor')}
    hmm['prior_logodds'] = float(np.log(y_tr.mean()) - np.log(1 - y_tr.mean()))

    step('copying models and internal results')
    for f in ('cebra_model.pt', 'twin_models.pt', 'reference_models.pt'):
        shutil.copy2(MODELS_DIR / f, BUNDLE_DIR / f)
    (BUNDLE_DIR / 'internal').mkdir(exist_ok=True)
    copied = []
    for sub, files in INTERNAL.items():
        for f in files:
            if (METRICS_DIR / sub / f).exists():
                shutil.copy2(METRICS_DIR / sub / f, BUNDLE_DIR / 'internal' / f); copied.append(f)

    meta = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), git_commit=_git_commit(),
                n_library=int(len(lib['y_train'])), k_star=k_star, alpha=float(FIG['ALPHA']),
                temperature=state['temperature'], thresholds=thresholds,
                cebra=dict(temperature=cebra['temperature'], num_units=cebra['num_units']),
                internal_tables=copied)
    (BUNDLE_DIR / 'README.md').write_text(README.format(meta=json.dumps(meta, indent=2)))
    tmp = BUNDLE_DIR / 'bundle.pkl.tmp'
    pickle.dump(dict(version=1, meta=meta, cebra=cebra, twin=state, thresholds=thresholds,
                     retrieval=dict(k_star=k_star, alpha=float(FIG['ALPHA']), streams=FEATURE_STREAMS),
                     hmm=hmm), open(tmp, 'wb'))
    tmp.replace(BUNDLE_DIR / 'bundle.pkl')
    size = sum(p.stat().st_size for p in BUNDLE_DIR.rglob('*') if p.is_file()) / 1e6
    done(f'bundle written ({size:.0f} MB, commit {meta["git_commit"]})', BUNDLE_DIR)


README = """# EEG-Twin inference bundle

Everything needed to score new patients with `scripts/run_external_eval.py`,
without the training data. Nothing in here is refit on new data.

| File | What it is |
|---|---|
| `bundle.pkl` | fitted transforms (CEBRA PCA/scalers/NaN fill, multistream scaler, clinical median + scaler, twin block-feature pipeline), temperature T, frozen thresholds, k*, HMM parameters, clinical logistic regression |
| `cebra_model.pt` | CEBRA encoder (63 inputs -> 3-D) |
| `twin_models.pt` | digital-twin seed ensemble |
| `reference_models.pt` | reference-transformer seed ensemble |
| `retrieval_library.npz` | development patients' retrieval streams and twin hidden states (the analog library) |
| `internal/` | internal test-set result tables, for the internal-vs-external comparison |

Contains trained weights and development-patient summary features (no raw EEG).
Check the data use agreement before sharing outside the lab.

Provenance:

```json
{meta}
```
"""
