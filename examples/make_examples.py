"""
Write the example input files (1-2 FAKE rows each) under examples/data and examples/external.

    python examples/make_examples.py

Every value is made up; only names, columns, keys, shapes, dtypes and units
match the real inputs. examples/README.md documents each file.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
QEEG_COLS = ['corrmean', 'meanskewamp', 'sdspectent', 'shanavg', 'thetaalphamean', 'BCI', 'SIQ',
             'SIQ_delta', 'SIQ_beta', 'SIQ_alpha', 'SIQ_theta', 'lv_l5', 'spike_count_of_SSD']
# two fake patients, one recording each
PATIENTS = [('ICARE_9001', 'ICARE_9001_20200101_120000', 1, 'SITE_A'),
            ('ICARE_9002', 'ICARE_9002_20200102_080000', 5, 'SITE_B')]


def clinical(path, pids):
    rows = {'ICARE_9001': dict(cpc=1, cpc_bin='good', ROSC=18.0, age=54.0, sex='M', vfib=1.0, tCA=43200),
            'ICARE_9002': dict(cpc=5, cpc_bin='poor', ROSC=float('nan'), age=71.0, sex='F', vfib=0.0, tCA=7200)}
    pd.DataFrame([{'pat_ICARE': p, 'cpc': rows[p]['cpc'], 'cpc_bin': rows[p]['cpc_bin'],
                   'ROSC(minutes)': rows[p]['ROSC'], 'age': rows[p]['age'], 'sex': rows[p]['sex'],
                   'vfib': rows[p]['vfib'], 'time_to_CA(seconds)': rows[p]['tCA']} for p in pids]
                 ).to_csv(path, index=False)


def raw(root, rng):
    for pid, rec, _, site in PATIENTS:
        d = root / 'raw' / 'protopnet' / site
        d.mkdir(parents=True, exist_ok=True)
        n = 2                                                   # two 50-s epochs
        np.savez(d / f'{rec}.npz',
                 extracted_features=rng.normal(size=(n, 1275)).astype(np.float32),
                 predictions=np.array([0, 3], dtype=np.int64),
                 activations=rng.random((n, 45)).astype(np.float32),
                 logits_marginlesses=rng.normal(size=(n, 6)).astype(np.float32))
        q = root / 'raw' / 'qeeg'
        q.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame({c: np.round(rng.normal(size=2), 4) for c in QEEG_COLS})
        df['BCI'] = [0.92, 0.88]
        df['spike_count_of_SSD'] = [0, 1]
        df.insert(0, 'file', f'{rec}.mat')
        df.insert(1, 'rel_sec', [0, 10])
        df.to_csv(q / f'{pid}_rel10s_with_spike.csv', index=False)
    pd.DataFrame({'ICARE_files': [f'{rec}.mat' for _, rec, _, _ in PATIENTS],
                  'time_from_rosc': [21600, 54000]}).to_csv(root / 'raw' / 'offsets.csv', index=False)


def dataset(path, rng, pid='ICARE_9001', cpc=1):
    n = 2                                                       # two 5-min segments
    times = np.array([21600, 21900], dtype=np.int64)            # seconds after ROSC (6 h, 6 h 5 min)
    path.parent.mkdir(parents=True, exist_ok=True)
    logits = rng.normal(size=(n, 6)).astype(np.float32)
    np.savez_compressed(path,
                        features=rng.normal(size=(n, 1275)).astype(np.float32),
                        predictions=np.array([6, 3], dtype=np.int64),
                        activations=rng.random((n, 45)).astype(np.float32),
                        logits=logits,
                        probabilities=(np.exp(logits) / np.exp(logits).sum(1, keepdims=True)).astype(np.float32),
                        cebra_features=rng.normal(size=(n, 13)),
                        chunks=times // 21600,
                        times=times,
                        resolutions=np.full(n, 300.0),
                        patient_ids=np.array([pid] * n),
                        cpc_scores=np.full(n, cpc, dtype=np.int64))


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    # pipeline inputs (examples/data mirrors data/)
    D = HERE / 'data'
    (D / 'tables').mkdir(parents=True, exist_ok=True)
    clinical(D / 'tables' / 'ICARE_clinical.csv', ['ICARE_9001', 'ICARE_9002'])
    pd.DataFrame({'patient_id': ['ICARE_9001']}).to_csv(D / 'tables' / 'split_train.csv', index=False)
    pd.DataFrame({'patient_id': ['ICARE_9002']}).to_csv(D / 'tables' / 'split_test.csv', index=False)
    raw(D, rng)
    dataset(D / 'dataset' / 'PPNet_data_train.npz', rng, 'ICARE_9001', 1)
    dataset(D / 'dataset' / 'PPNet_data_test.npz', rng, 'ICARE_9002', 5)
    # external test set (examples/external mirrors data/external/)
    E = HERE / 'external'
    (E / 'tables').mkdir(parents=True, exist_ok=True)
    clinical(E / 'tables' / 'ICARE_clinical.csv', ['ICARE_9001', 'ICARE_9002'])
    pd.DataFrame({'patient_id': ['ICARE_9001', 'ICARE_9002']}).to_csv(E / 'tables' / 'external_ids.csv', index=False)
    raw(E, rng)
    dataset(E / 'dataset' / 'PPNet_data_external.npz', rng, 'ICARE_9001', 1)
    print('wrote', sorted(str(p.relative_to(HERE)) for p in HERE.rglob('*') if p.is_file() and p.name != 'make_examples.py'))
