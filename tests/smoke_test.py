"""
Full-pipeline smoke test.

Builds synthetic preprocessing inputs in a temp directory, runs run_all.py
against them, then asserts every artifact exists in the place the layout says
it should. Nothing in the real data/ or outputs/ is touched.

    python tests/smoke_test.py            # ~10 min
    python tests/smoke_test.py --keep     # leave the temp dir for inspection

The numbers it produces are meaningless — 10 synthetic patients, a 200-iteration
CEBRA run and a 1-epoch twin. This checks wiring, not science.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from make_synthetic_inputs import build   # noqa: E402

# (label, path relative to the temp root)
EXPECTED = [
    ('dataset (train)',      'data/dataset/PPNet_data_train.npz'),
    ('dataset (test)',       'data/dataset/PPNet_data_test.npz'),
    ('cebra prep',           'data/cebra/prep_train.npz'),
    ('cebra embeddings',     'data/cebra/embeddings_train.npz'),
    ('twin input npz',       'data/twin/input/PPNet Data Train with CEBRA COMBO V.npz'),
    ('twin handoff (step4)', 'data/twin/handoffs/twin_step4_handoff.npz'),
    ('twin handoff (match)', 'data/twin/handoffs/twin_matching_handoff.npz'),
    ('cebra model',          'outputs/models/cebra_model.pt'),
    ('cebra scaler',         'outputs/models/cebra_scaler.pkl'),
    ('twin weights',         'outputs/models/twin_models.pt'),
    ('twin pipeline',        'outputs/models/twin_feature_pipeline.pkl'),
    ('reference weights',    'outputs/models/reference_models.pt'),
    ('twin inference state', 'outputs/models/twin_inference_state.pkl'),
    ('inference bundle',     'outputs/inference_bundle/bundle.pkl'),
    ('Fig 3 globes',         'outputs/figures/cebra/Fig3_cebra_globes.png'),
    ('Fig 2 twin',           'outputs/figures/cebra/__FIG2__'),
    ('prototype figure',     'outputs/figures/cebra/__PROTO__'),
    ('twin fig1',            'outputs/figures/twin/fig1.png'),
    ('twin fig7',            'outputs/figures/twin/fig7.png'),
    ('twin metrics',         'outputs/metrics/twin/all_metrics.json'),
]
# nothing generated may sit outside these two roots
ROOTS = ('data', 'outputs')


def external_checks(tmp, env):
    """Score the internal test split as if it were an external set. The models and
    transforms are frozen, so every deterministic number must equal the internal one."""
    import numpy as np
    import pandas as pd
    bad = []
    run = lambda *args: subprocess.run([sys.executable, str(ROOT / 'scripts' / 'run_external_eval.py'), *args],
                                       cwd=ROOT, env=env, capture_output=True, text=True)
    D, O = tmp / 'data', tmp / 'outputs'
    # route B: the built dataset
    eb = D / 'external'
    (eb / 'dataset').mkdir(parents=True); (eb / 'tables').mkdir()
    shutil.copy(D / 'dataset' / 'PPNet_data_test.npz', eb / 'dataset' / 'PPNet_data_external.npz')
    shutil.copy(D / 'tables' / 'ICARE_clinical.csv', eb / 'tables' / 'ICARE_clinical.csv')
    q = run()
    if q.returncode:
        return [f'external eval (route B) failed:\n{q.stdout[-1500:]}{q.stderr[-1500:]}']
    xo = O / 'external' / 'external'
    head = pd.read_csv(xo / 'headline.csv')
    A = pd.read_csv(O / 'metrics' / 'twin' / 'metrics_A_headline.csv', index_col=0)
    for mn, met in (('digital twin (raw)', 'AUROC'), ('digital twin (raw)', 'Brier'), ('digital twin (temp-scaled)', 'Brier')):
        e = head[(head.model == mn) & (head.metric == met)].estimate.iloc[0]
        if abs(e - A.loc[mn, met]) > 1e-4:
            bad.append(f'{mn} {met}: external {e:.4f} != internal {A.loc[mn, met]:.4f}')
    hour = pd.read_csv(xo / 'hourly.csv'); bh = pd.read_csv(O / 'metrics' / 'baselines' / 'baselines_hourly.csv')
    for r in bh.itertuples():
        e = hour[(hour.hours == r.hours) & (hour.model == r.model)]
        if e.empty or abs(e.AUROC.iloc[0] - r.AUROC) > 1e-4 or abs(e.CI95_low.iloc[0] - r.CI95_low) > 1e-4:
            bad.append(f'{r.model} at {r.hours} h: external {None if e.empty else round(e.AUROC.iloc[0], 4)} != internal {r.AUROC}')
    ret = pd.read_csv(xo / 'retrieval.csv'); tk = pd.read_csv(O / 'metrics' / 'retrieval' / 'retrieval_topk_sweep.csv')
    for r in tk[tk.chosen_on_train].itertuples():
        e = ret[ret.hours == r.hours].AUROC
        if e.empty or abs(e.iloc[0] - r.test_AUROC) > 1e-4:
            bad.append(f'analog vote at {r.hours} h: external {None if e.empty else round(e.iloc[0], 4)} != internal {r.test_AUROC}')
    xe = np.load(xo / 'cebra_embedding.npz', allow_pickle=True)
    o = np.lexsort((xe['times'].astype(float), xe['patient_ids']))
    diff = np.abs(xe['embedding'][o] - np.load(D / 'cebra' / 'embeddings_test.npz')['embedding']).max()
    if diff > 1e-4:
        bad.append(f'CEBRA embedding differs from the internal one (max |diff| {diff:.2e})')
    print(f'external, route B: twin/baselines/retrieval reproduce internal; CEBRA max |diff| {diff:.1e}'
          if not bad else 'external, route B: MISMATCH')
    # route A: build from the raw ProtoPNet / qEEG / offsets files
    ea = D / 'external_a'
    (ea / 'tables').mkdir(parents=True)
    (ea / 'raw').symlink_to(D / 'raw', target_is_directory=True)
    shutil.copy(D / 'tables' / 'ICARE_clinical.csv', ea / 'tables' / 'ICARE_clinical.csv')
    shutil.copy(D / 'tables' / 'split_test.csv', ea / 'tables' / 'external_ids.csv')
    q = run('--external', str(ea), '--name', 'route_a')
    if q.returncode:
        return bad + [f'external eval (route A) failed:\n{q.stdout[-1500:]}{q.stderr[-1500:]}']
    a, b = np.load(ea / 'dataset' / 'PPNet_data_external.npz', allow_pickle=True), np.load(D / 'dataset' / 'PPNet_data_test.npz', allow_pickle=True)
    neq = [k for k in b.files if k not in a.files or not np.array_equal(a[k], b[k])]
    if neq:
        bad.append(f'route A dataset differs from the internal test split in {neq}')
    ha = pd.read_csv(O / 'external' / 'route_a' / 'headline.csv')
    if not np.allclose(ha.estimate.values[:12], head.estimate.values[:12], atol=1e-6, equal_nan=True):
        bad.append('route A headline differs from route B')
    print('external, route A: built dataset identical to the internal test split' if not neq else 'external, route A: MISMATCH')
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keep', action='store_true', help='keep the temp dir')
    a = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix='eegtwin_smoke_'))
    print(f'workspace: {tmp}\n')
    print('building synthetic inputs ...', build(tmp), '\n')

    env = {**os.environ,
           'CEBRA_DATA': str(tmp / 'data'),
           'CEBRA_OUT': str(tmp / 'outputs'),
           'CEBRA_SMOKE': '1',
           'CEBRA_TWIN_SMOKE': '1'}

    t0 = time.time()
    r = subprocess.run([sys.executable, str(ROOT / 'run_all.py')],
                       cwd=ROOT, env=env)
    dt = time.time() - t0
    print(f'\nrun_all.py exited {r.returncode} after {dt:.0f}s\n')

    print('artifact                   where')
    print('-' * 72)
    # patient ids are cohort-dependent, so match those two by prefix
    globs = {'__FIG2__': 'Fig2_twin_cebra_*.png',
             '__PROTO__': 'Fig_prototypes_*.png'}
    bad = []
    for label, rel in EXPECTED:
        if rel.split('/')[-1] in globs:
            hits = list((tmp / rel).parent.glob(globs[rel.split('/')[-1]]))
            ok = bool(hits)
            print(f'  {"OK " if ok else "MISS"}  {label:22s} '
                  f'{hits[0].relative_to(tmp) if ok else rel}')
            if not ok:
                bad.append(rel)
            continue
        p = tmp / rel
        ok = p.exists() and p.stat().st_size > 0
        print(f'  {"OK " if ok else "MISS"}  {label:22s} {rel}')
        if not ok:
            bad.append(rel)

    stray = [p for p in tmp.rglob('*')
             if p.is_file() and p.relative_to(tmp).parts[0] not in ROOTS]
    if stray:
        print('\nfiles written outside data/ and outputs/:')
        for p in stray[:10]:
            print(f'   {p.relative_to(tmp)}')

    # ── resume: what a Colab disconnect needs ─────────────────────────
    # (1) a second run must skip every finished step; (2) with the twin step's
    # marker and one trained seed removed, only that seed may be retrained.
    def rerun():
        q = subprocess.run([sys.executable, str(ROOT / 'run_all.py')], cwd=ROOT, env=env,
                           capture_output=True, text=True)
        return q.returncode, q.stdout + q.stderr
    resume_bad = []
    if r.returncode == 0:
        code, out = rerun()
        # the expensive steps; the two patient-specific figure steps name real cohort ids in
        # their outputs, so on synthetic ids they always rerun (about a minute, by design)
        heavy = ('build dataset', 'CEBRA features', 'train CEBRA', 'export for twin', 'train twin')
        reran = [l for l in out.splitlines() if l.startswith('--- ') and 'running' in l
                 and l[4:].split(':')[0] in heavy]
        print('\nresume 1 (nothing changed):', 'every step skipped' if not reran else reran)
        if code or reran:
            resume_bad.append('second run did not skip finished steps')
        (tmp / 'outputs/.done/run_train_twin.json').unlink()
        twin_ck = sorted((tmp / 'outputs/models/checkpoints').glob('twin-*/seed*.pt'))
        twin_ck[0].unlink()
        code, out = rerun()
        summary = [l for l in out.splitlines() if 'trained this run' in l]
        print('resume 2 (twin marker + one twin seed deleted):', summary[-1].strip() if summary else 'no summary line')
        if code or not summary or ' 1 trained this run' not in summary[-1] or ' 0 loaded' in summary[-1]:
            resume_bad.append('twin rerun did not load the surviving seeds and retrain only the lost one')
        for m in resume_bad:
            print('  FAIL', m)

    ext_bad = external_checks(tmp, env) if r.returncode == 0 and not bad else ['skipped: pipeline failed']
    for m in ext_bad:
        print('  FAIL', m)

    ok = r.returncode == 0 and not bad and not stray and not resume_bad and not ext_bad
    print('\n' + ('PASS — full pipeline ran, every artifact in place, resume works, external scoring reproduces internal'
                  if ok else 'FAIL'))
    if bad:
        print(f'  {len(bad)} missing artifact(s)')

    if a.keep:
        print(f'\nkept: {tmp}')
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
