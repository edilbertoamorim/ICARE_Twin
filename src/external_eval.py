"""
external_eval.py — score an external (third-party) test set with the frozen models.

Inference only. Nothing is fit on the external patients: every scaler, PCA,
imputation value, the temperature T, the decision thresholds, the retrieval
k* and the baselines come from the inference bundle (inference_bundle.py).

Input (config.EXTERNAL_DIR, same layout as data/; formats in examples/README.md):
    tables/ICARE_clinical.csv           clinical covariates + CPC (outcome) per patient
    tables/external_ids.csv             which patients to score (optional: default = all in the clinical table)
    and either
    dataset/PPNet_data_external.npz     route B: the built dataset
    or
    raw/protopnet/<site>/*.npz, raw/qeeg/*.csv, raw/offsets.csv   route A: built here first

Output (config.EXTERNAL_OUT/<name>/): every table as CSV, predictions per
patient, and report.md with the internal-vs-external comparison.

The twin/reference code is taken from twin_model.py's source (the listed
definitions only, never the training script itself), so there is one copy of
the model and feature code.
"""
import ast
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import EXTERNAL_DIR, EXTERNAL_OUT, BUNDLE_DIR, ROOT
from progress import log, step, done, bar

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'scripts'))           # run_baselines / run_retrieval_ablation helpers

# definitions reused verbatim from twin_model.py
TWIN_DEFS = ['DropPath', 'CrossAttnBlock', 'OutcomeTransformer', 'TwinTransformer',
             'build_row_index', '_enc', 'build_multistream', 'slice_streams', 'h2slot', 'temp_feats_torch',
             'build_input', '_tt', '_dev', 'predict_tta', 'predict_hourly', '_bmean', '_btemporal',
             '_prefix_temporal', '_stats', '_roll', 'make_features', 'last_block', 'predict_twin', '_cum',
             '_sig', '_auroc', '_auprc', '_brier', '_logloss', 'thr_metrics', 'tpr_at_fpr', 'ece',
             'cal_slope_intercept', 'boot_ci', 'boot_diff', 'core_metrics', '_nb']
NPZ_KEYS = {'features': 1275, 'activations': 45, 'probabilities': 6, 'cebra_features': 13,
            'predictions': None, 'times': None, 'patient_ids': None, 'cpc_scores': None}
HOURS = (6, 12, 18, 24, 36, 48, 72, 84)
RET_HOURS = (12, 24, 48, 84)


# ── inputs ──────────────────────────────────────────────────────────
def build_route_a(ext):
    """Run the build-dataset step on the external raw files, in a scratch workspace."""
    ids = ext / 'tables' / 'external_ids.csv'
    ws = Path(tempfile.mkdtemp(prefix='eegtwin_ext_build_'))
    (ws / 'tables').mkdir()
    (ws / 'raw').symlink_to((ext / 'raw').resolve(), target_is_directory=True)
    shutil.copy(ext / 'tables' / 'ICARE_clinical.csv', ws / 'tables' / 'ICARE_clinical.csv')
    pd.DataFrame({'patient_id': []}).to_csv(ws / 'tables' / 'split_train.csv', index=False)
    if ids.exists():
        shutil.copy(ids, ws / 'tables' / 'split_test.csv')
    else:
        pd.DataFrame({'patient_id': pd.read_csv(ext / 'tables' / 'ICARE_clinical.csv').iloc[:, 0]}
                     ).to_csv(ws / 'tables' / 'split_test.csv', index=False)
    env = {**os.environ, 'CEBRA_DATA': str(ws), 'CEBRA_OUT': str(ws / 'outputs')}
    r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'run_build_dataset.py')], env=env)
    if r.returncode:
        raise SystemExit(f'building the external dataset failed (exit {r.returncode}); see the log above')
    dst = ext / 'dataset' / 'PPNet_data_external.npz'
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(ws / 'dataset' / 'PPNet_data_test.npz'), str(dst))     # CEBRA_DATA=ws -> ws/dataset
    shutil.rmtree(ws, ignore_errors=True)
    return dst


def load_external(ext):
    npz_p = ext / 'dataset' / 'PPNet_data_external.npz'
    raw_ok = all((ext / 'raw' / p).exists() for p in ('protopnet', 'qeeg', 'offsets.csv'))
    if not (ext / 'tables' / 'ICARE_clinical.csv').exists():
        raise SystemExit(f'missing {ext}/tables/ICARE_clinical.csv (outcome + covariates; see examples/README.md)')
    if npz_p.exists():
        step(f'route B: built dataset {npz_p.name}')
    elif raw_ok:
        step('route A: building the dataset from raw/ (ProtoPNet npz + qEEG csv + offsets)')
        npz_p = build_route_a(ext)
    else:
        raise SystemExit(f'no input in {ext}: need dataset/PPNet_data_external.npz (route B) or '
                         f'raw/protopnet/, raw/qeeg/, raw/offsets.csv (route A). See examples/README.md')
    d = {k: v for k, v in np.load(npz_p, allow_pickle=True).items()}
    bad = [f'{k} (missing)' for k in NPZ_KEYS if k not in d]
    bad += [f'{k} has {d[k].shape[1]} columns, expected {n}' for k, n in NPZ_KEYS.items()
            if n and k in d and (d[k].ndim != 2 or d[k].shape[1] != n)]
    if bad:
        raise SystemExit('external dataset does not match the expected format:\n  ' + '\n  '.join(bad))
    if len(d['patient_ids']) == 0:
        raise SystemExit('external dataset has 0 segments')
    p = d['predictions'].astype(int)
    if p.min() < 0 or p.max() > 7:
        raise SystemExit(f'predictions must be the 8-class labels 0..7, found {p.min()}..{p.max()}')
    return d, npz_p


# ── model code, loaded from twin_model.py without running it ────────
def twin_namespace(st, device):
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss, log_loss,
                                 roc_curve, confusion_matrix, matthews_corrcoef)
    sl = st['stream_slices']
    ch = lambda k: np.arange(sl[k].start, sl[k].stop)
    seq_len = st['seq_len']; blk = 84
    ns = dict(np=np, pd=pd, torch=torch, nn=nn, F=F, _LR=LogisticRegression, DEVICE=device,
              roc_auc_score=roc_auc_score, average_precision_score=average_precision_score,
              brier_score_loss=brier_score_loss, log_loss=log_loss, roc_curve=roc_curve,
              confusion_matrix=confusion_matrix, matthews_corrcoef=matthews_corrcoef,
              SEQ_LEN=seq_len, MS_DIM=st['ms_dim'], STREAM_SLICES=sl, BLK=blk, BSZ=seq_len // blk,
              SLOTS_PER_HOUR=12, EEG0=st['eeg0'], PROBS_CH=ch('probs'), EEG_CH=ch('eeg'),
              ACTS_CH=ch('acts'), PPNET_CH=ch('ppnet'), CEB_CH=ch('cebra'),
              current_hours=list(range(6, 85, 6)))
    tree = ast.parse((SRC / 'twin_model.py').read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in TWIN_DEFS]
    missing_defs = set(TWIN_DEFS) - {n.name for n in nodes}
    if missing_defs:
        raise SystemExit(f'twin_model.py no longer defines {sorted(missing_defs)}')
    exec(compile(ast.Module(nodes, []), str(SRC / 'twin_model.py'), 'exec'), ns)
    return ns


def cebra_embed(d, cb, model_path, device):
    """preprocess.py's transform (frozen) + the trained encoder; returns rows in the npz order."""
    import cebra
    import cebra.models
    import train_cebra as tc
    order = np.lexsort((d['times'].astype(float), d['patient_ids']))
    blocks = []
    for key in cb['feature_keys']:
        A = d[key][order].astype(np.float32).astype(np.float64)
        r, c = np.where(~np.isfinite(A))
        A[r, c] = cb['nan_fill'][key][c]
        A = A.astype(np.float32)
        if key == cb['pca_key'] and cb['pca'] is not None:
            A = cb['pca'].transform(A)
        blocks.append(cb['scalers'][key].transform(A).astype(np.float32))
    X = np.concatenate(blocks, 1)
    pid = d['patient_ids'][order]
    _, first, counts = np.unique(pid, return_index=True, return_counts=True)
    starts = np.repeat(first, counts); ends = starts + np.repeat(counts, counts)
    model = cebra.models.init('offset10-model', num_neurons=X.shape[1], num_units=cb['num_units'],
                              num_output=cb['output_dim']).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    emb = tc.embed(model, model.get_offset(), X, starts, ends, device)
    return emb[np.argsort(order)].astype(np.float32), int(len(np.unique(pid)))


# ── scoring ─────────────────────────────────────────────────────────
def score(ext=EXTERNAL_DIR, bundle_dir=BUNDLE_DIR, name=None, device=None):
    t0 = time.time()
    ext, bundle_dir = Path(ext), Path(bundle_dir)
    name = name or ext.name
    out = EXTERNAL_OUT / name
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    log(f'external evaluation: {ext}  ->  {out}  (device {device})')

    if not (bundle_dir / 'bundle.pkl').exists():
        raise SystemExit(f'no inference bundle at {bundle_dir} (run the pipeline, or scripts/run_export_bundle.py)')
    B = pickle.load(open(bundle_dir / 'bundle.pkl', 'rb'))
    st, cb = B['twin'], B['cebra']
    step(f'bundle: commit {B["meta"]["git_commit"]}, created {B["meta"]["created"]}, '
         f'T = {st["temperature"]:.3f}, k* = {B["retrieval"]["k_star"]}')

    step('loading the external data')
    d, npz_p = load_external(ext)

    step('CEBRA: frozen preprocessing + trained encoder')
    import train_cebra as tc
    cebra_dev = tc.default_device()          # the device rule train CEBRA used (cuda / mps / cpu)
    d['cebra_embedding'], n_pat = cebra_embed(d, cb, bundle_dir / 'cebra_model.pt', cebra_dev)
    np.savez_compressed(out / 'cebra_embedding.npz', embedding=d['cebra_embedding'],
                        patient_ids=d['patient_ids'], times=d['times'])

    ns = twin_namespace(st, device)
    step('multistream arrays and twin block features (frozen scalers)')
    rows = ns['build_row_index'](d)
    pids = sorted(rows.keys())
    cpc = np.array([d['cpc_scores'][rows[p][0]] for p in pids], dtype=float)
    if np.isnan(cpc).any():
        raise SystemExit(f'{int(np.isnan(cpc).sum())} patients have no CPC: '
                         f'{[p for p, c in zip(pids, cpc) if np.isnan(c)][:10]}')
    y = (cpc <= 2).astype(int)
    clin = pd.read_csv(ext / 'tables' / 'ICARE_clinical.csv', index_col=0)
    clin['sex_M'] = clin['sex'].apply(ns['_enc'])
    cols = st['clin_cols']
    C_raw = np.stack([clin.loc[p, cols].astype(np.float32).values if p in clin.index
                      else np.full(len(cols), np.nan, np.float32) for p in pids]).astype(np.float32)
    clin_missing = pd.Series(np.isnan(C_raw).sum(0), index=cols)
    C = C_raw.copy(); ix = np.isnan(C); C[ix] = np.take(st['clin_median'], np.where(ix)[1])
    Cs = st['clin_scaler'].transform(C).astype(np.float32)
    X_ms, M = ns['build_multistream'](pids, d, rows)
    sc = st['ms_scaler']
    X_ms_s = sc.transform(X_ms.transpose(0, 2, 1).reshape(-1, st['ms_dim'])
                          ).reshape(X_ms.transpose(0, 2, 1).shape).transpose(0, 2, 1).astype(np.float32)
    XB = ns['slice_streams'](X_ms_s, ['ppnet', 'eeg']).copy(); del X_ms_s
    Xf, FT, bm = ns['make_features'](st['BREF'], X_ms, M, Cs)
    first_h = np.where(bm.any(1), bm.argmax(1), -1)
    step(f'{len(pids)} patients ({int(y.sum())} good outcome), {len(d["patient_ids"]):,} segments; '
         f'clinical values missing: {", ".join(f"{k} {v}" for k, v in clin_missing.items() if v) or "none"}')

    step('digital twin (frozen ensemble)')
    tw = torch.load(bundle_dir / 'twin_models.pt', map_location=device, weights_only=False)
    TW = []
    for sd in tw['state_dicts']:
        m = ns['TwinTransformer'](tw['in_dim'], tw['roll_dim'], 256, tw['cfg']['nlayers'], tw['cfg']['nheads'],
                                  tw['cfg']['dropout']).to(device)
        m.load_state_dict(sd); m.eval(); TW.append(m)
    outs = [ns['predict_twin'](m, Xf, bm) for m in bar(TW, 'twin seeds', total=len(TW), unit='seed')]
    logit = np.mean([o[0] for o in outs], 0); hidden = outs[0][2]
    lb = ns['last_block'](bm); sig = ns['_sig']; T = st['temperature']

    def twin_at(h, scaled=False):
        cap = min(h, 84); obs = bm[:, :cap]
        k = np.where(obs > 0, np.arange(cap)[None, :], -1).max(1)
        z = logit[np.arange(len(y)), k.clip(0)]
        return sig(z / T if scaled else z), obs.sum(1) > 0

    p_twin, p_twin_cal = twin_at(84)[0], twin_at(84, True)[0]

    step('reference transformer (frozen ensemble, test-time augmentation)')
    rf = torch.load(bundle_dir / 'reference_models.pt', map_location=device, weights_only=False)
    torch.manual_seed(0); np.random.seed(0)
    XB_d, Cs_d = ns['_dev'](XB), ns['_dev'](Cs)
    ref_h = []
    for sdict in bar(rf['state_dicts'], 'reference seeds', total=len(rf['state_dicts']), unit='seed'):
        m = ns['OutcomeTransformer'](rf['cfg'], rf['n_feat']).to(device); m.load_state_dict(sdict); m.eval()
        ref_h.append(ns['predict_hourly'](m, XB_d, M, Cs_d, list(HOURS), st['tf_mean'], st['tf_std']))
    del XB_d
    ref = {h: np.nanmean([r[h] for r in ref_h], 0) for h in HOURS}
    cov = {h: M[:, :ns['h2slot'](h)].sum(1) > 0 for h in HOURS}
    p_ref, m_ref = ref[84], cov[84]

    step('baselines: clinical-only logistic regression and HMM (frozen)')
    import run_baselines as rb
    p_clin = st['clin_logreg'].predict_proba(Cs)[:, 1]
    freq, bmk = ns['_bmean'](X_ms, M, ns['PROBS_CH'])
    seq = np.where(bmk > 0, freq.argmax(-1), -1).astype(np.int64)
    Xal, first = rb.align(seq)
    hm = B['hmm']

    def p_hmm_at(h):
        z = rb.loglik_upto(hm['good'], Xal, first, h) - rb.loglik_upto(hm['poor'], Xal, first, h) + hm['prior_logodds']
        return 1 / (1 + np.exp(-z))

    step(f'retrieval: analog vote over {B["meta"]["n_library"]} development patients, k* = {B["retrieval"]["k_star"]}')
    import run_retrieval_ablation as ra
    lib = dict(np.load(bundle_dir / 'retrieval_library.npz', allow_pickle=True))
    match = {'current_hours': lib['current_hours'], 'clin_train': lib['clin_train'], 'clin_ext': C}
    for s in B['retrieval']['streams']:
        match[f'{s}_train'] = lib[f'{s}_train']
        match[f'{s}_ext'] = ns['_cum'](X_ms, M, ns[{'cebra': 'CEB_CH', 'protopnet': 'PPNET_CH', 'proto_acts': 'ACTS_CH',
                                                     'labelfreq': 'PROBS_CH', 'qeeg': 'EEG_CH'}[s]])
    twin_lib = {'step4': {'hidden_train': lib['hidden_train'], 'hidden_ext': hidden}, 'match': match}
    k_star, alpha, y_lib = B['retrieval']['k_star'], B['retrieval']['alpha'], lib['y_train']
    vote = {}
    for H in RET_HOURS:
        s, ok, qok = ra.streams_at(twin_lib, H, q='ext')
        S = alpha * s['traj'] + (1 - alpha) * np.mean([s[k] for k in B['retrieval']['streams'] + ['clin']], axis=0)
        S[:, ~ok] = -np.inf
        k = max(1, min(k_star, int(ok.sum()) - 1))
        vote[H] = (y_lib[np.argpartition(-S, k, axis=1)[:, :k]].mean(axis=1), qok)

    # ── tables ──────────────────────────────────────────────────────
    step('metrics (2,000-resample patient bootstrap)')
    auroc, auprc, brier, ece, boot_ci, boot_diff = (ns[k] for k in ('_auroc', '_auprc', '_brier', 'ece', 'boot_ci', 'boot_diff'))
    slope = lambda a, b: ns['cal_slope_intercept'](a, b)[0]
    icpt = lambda a, b: ns['cal_slope_intercept'](a, b)[1]
    models = {'digital twin (raw)': (y, p_twin), 'digital twin (temp-scaled)': (y, p_twin_cal),
              'reference transformer': (y[m_ref], p_ref[m_ref]), 'clinical only (logistic)': (y, p_clin)}
    rows_h = []
    for mn, (yy, pp) in bar(list(models.items()), 'headline CIs', total=len(models), unit='model'):
        for met, fn in (('AUROC', auroc), ('AUPRC', auprc), ('Brier', brier), ('ECE', ece),
                        ('cal_slope', slope), ('cal_intercept', icpt)):
            _, lo, hi = boot_ci(yy, pp, fn)
            rows_h.append(dict(model=mn, metric=met, N=len(yy), N_good=int(yy.sum()), estimate=fn(yy, pp),
                               CI95_low=lo, CI95_high=hi))
    tbl_head = pd.DataFrame(rows_h)

    rows_p = []
    for other, po in (('reference transformer', p_ref), ('clinical only (logistic)', p_clin)):
        mm = m_ref if other.startswith('reference') else np.ones(len(y), bool)
        for met, fn in (('AUROC', auroc), ('AUPRC', auprc), ('Brier', brier)):
            _, lo, hi = boot_diff(y[mm], p_twin[mm], po[mm], fn)
            rows_p.append(dict(comparison=f'twin minus {other}', metric=met,
                               diff=fn(y[mm], p_twin[mm]) - fn(y[mm], po[mm]), CI95_low=lo, CI95_high=hi))
    tbl_pair = pd.DataFrame(rows_p)

    rows_hr = []
    for h in bar(HOURS, 'hourly baselines', total=len(HOURS), unit='hour'):
        pt, v = twin_at(h); ph = p_hmm_at(h); v = v & np.isfinite(ph)
        if v.sum() < 2 or len(np.unique(y[v])) < 2:
            continue
        for mn, pp in (('digital twin', pt), ('reference transformer', ref[h]), ('HMM (EEG states)', ph),
                       ('clinical only', p_clin)):
            vv = v & cov[h] if mn.startswith('reference') else v
            lo, hi = rb.boot(y[vv], pp[vv])
            dlo, dhi = rb.boot(y[vv], pt[vv], pp[vv]) if mn != 'digital twin' else (np.nan, np.nan)
            rows_hr.append(dict(hours=h, N=int(vv.sum()), model=mn, AUROC=auroc(y[vv], pp[vv]), CI95_low=lo,
                                CI95_high=hi, twin_minus_model=(auroc(y[vv], pt[vv]) - auroc(y[vv], pp[vv]))
                                if mn != 'digital twin' else np.nan, diff_CI95_low=dlo, diff_CI95_high=dhi,
                                Brier=brier(y[vv], pp[vv])))
    tbl_hour = pd.DataFrame(rows_hr)

    rows_f = []
    for c in (6, 12, 24):
        coh = twin_at(c)[1]
        if coh.sum() < 2 or len(np.unique(y[coh])) < 2:
            continue
        for h in [h for h in HOURS if h >= c]:
            pp = twin_at(h)[0][coh]; yy = y[coh]
            _, lo, hi = boot_ci(yy, pp, auroc)
            rows_f.append(dict(cohort=f'EEG by {c}h', hours=h, N=int(coh.sum()), N_good=int(yy.sum()),
                               AUROC=auroc(yy, pp), AUROC_CI95_low=lo, AUROC_CI95_high=hi, Brier=brier(yy, pp)))
    tbl_fix = pd.DataFrame(rows_f)

    rows_t = []
    for tn, thr in B['thresholds'].items():
        r = ns['thr_metrics'](y, p_twin, thr)
        rows_t.append(dict(threshold_name=f'{tn} (frozen from internal test)', P_good_threshold=thr,
                           sensitivity_good=r['sensitivity'], specificity_good=r['specificity'], ppv=r['ppv'],
                           npv=r['npv'], poor_outcome_TPR=r['specificity'], poor_outcome_FPR=1 - r['sensitivity'],
                           TP=r['TP'], FP=r['FP'], TN=r['TN'], FN=r['FN']))
    tbl_thr = pd.DataFrame(rows_t)

    nb = ns['_nb']; PT = np.round(np.arange(0.05, 0.951, 0.05), 2)
    p24, v24 = twin_at(24); p24c = twin_at(24, True)[0]
    rows_n = []
    for win, (msk, mods) in {'full recording': (np.ones(len(y), bool), {'digital twin (temp-scaled)': p_twin_cal,
                                                                       'digital twin (raw)': p_twin,
                                                                       'clinical only (logistic)': p_clin}),
                             '24 h': (v24, {'digital twin (temp-scaled)': p24c, 'digital twin (raw)': p24,
                                            'clinical only (logistic)': p_clin})}.items():
        for dr in ('poor', 'good'):
            ev = (1 - y[msk]) if dr == 'poor' else y[msk]
            for pt in PT:
                r = dict(window=win, act_on=f'predicted {dr}', threshold=pt, N=int(msk.sum()),
                         treat_all=nb(ev, np.ones(len(ev)), pt), treat_none=0.0)
                for mn, pg in mods.items():
                    r[mn] = nb(ev, (1 - pg[msk]) if dr == 'poor' else pg[msk], pt)
                rows_n.append(r)
    tbl_dca = pd.DataFrame(rows_n)

    EDGES = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0001])
    rows_r, rows_c = [], []
    for H, (pv, qok) in vote.items():
        yy, pp = y[qok], pv[qok]
        _, lo, hi = boot_ci(yy, pp, auroc)
        rows_r.append(dict(k=k_star, hours=H, N=int(qok.sum()), AUROC=auroc(yy, pp), CI95_low=lo, CI95_high=hi))
        b = np.clip(np.digitize(pp, EDGES) - 1, 0, len(EDGES) - 2)
        for j in range(len(EDGES) - 1):
            mk = b == j; n = int(mk.sum()); x = int(yy[mk].sum())
            if n:
                ph_ = x / n; z = 1.96; dd = 1 + z * z / n
                cc = (ph_ + z * z / (2 * n)) / dd; hw = z * np.sqrt(ph_ * (1 - ph_) / n + z * z / (4 * n * n)) / dd
            rows_c.append(dict(k=k_star, hours=H, bin=f'[{EDGES[j]:.1f}, {min(EDGES[j + 1], 1):.1f}]', n=n,
                               mean_neighbour_good_fraction=pp[mk].mean() if n else np.nan,
                               observed_good_rate=yy[mk].mean() if n else np.nan,
                               observed_CI95_low=cc - hw if n else np.nan, observed_CI95_high=cc + hw if n else np.nan))
    tbl_ret, tbl_retc = pd.DataFrame(rows_r), pd.DataFrame(rows_c)

    cmp = compare_internal(bundle_dir / 'internal', tbl_head, tbl_hour, tbl_ret, k_star)
    cohort = pd.DataFrame([dict(patients=len(pids), good=int(y.sum()), prevalence_good=float(y.mean()),
                                segments=int(len(d['patient_ids'])),
                                first_eeg_hour_median=float(np.median(first_h[first_h >= 0])) if (first_h >= 0).any() else np.nan,
                                with_eeg_by_12h=int(twin_at(12)[1].sum()), with_eeg_by_24h=int(twin_at(24)[1].sum()),
                                **{f'missing_{k}': int(v) for k, v in clin_missing.items()})])
    pred = pd.DataFrame(dict(patient_id=pids, cpc=cpc.astype(int), good_outcome=y, first_eeg_hour=first_h,
                             p_good_twin_raw=p_twin, p_good_twin_scaled=p_twin_cal,
                             p_good_reference=np.where(m_ref, p_ref, np.nan), p_good_clinical=p_clin,
                             p_good_hmm_84h=p_hmm_at(84), analog_good_fraction_24h=vote[24][0]))

    tables = {'cohort': cohort, 'predictions': pred, 'headline': tbl_head, 'paired_differences': tbl_pair,
              'hourly': tbl_hour, 'fixed_cohort': tbl_fix, 'thresholds_frozen': tbl_thr, 'decision_curve': tbl_dca,
              'retrieval': tbl_ret, 'retrieval_calibration': tbl_retc, 'internal_vs_external': cmp}
    for k, t in tables.items():
        t.round(4).to_csv(out / f'{k}.csv', index=False)
    (out / 'report.md').write_text(report(name, npz_p, B, cohort, tbl_head, tbl_pair, tbl_hour, tbl_ret, tbl_thr, cmp))
    (out / 'run.json').write_text(json.dumps(dict(external_dir=str(ext), dataset=str(npz_p), bundle=str(bundle_dir),
                                                  bundle_meta=B['meta'], device=str(device),
                                                  seconds=round(time.time() - t0)), indent=2, default=str))
    print(cmp.to_string(index=False))
    done(f'{len(tables)} tables + report.md in {time.time() - t0:.0f}s', out)
    return out


def compare_internal(idir, head, hour, ret, k_star):
    """Internal test (from the bundle) next to external, for the headline numbers."""
    rows = []
    def add(what, internal, ext_row):
        e = ext_row.iloc[0] if len(ext_row) else None
        rows.append(dict(metric=what, internal=internal,
                         external=None if e is None else e.get('estimate', e.get('AUROC')),
                         external_CI95_low=None if e is None else e.get('CI95_low'),
                         external_CI95_high=None if e is None else e.get('CI95_high')))
    b3 = pd.read_csv(idir / 'metrics_B3_bootstrap_CI_all_models.csv') if (idir / 'metrics_B3_bootstrap_CI_all_models.csv').exists() else None
    for mn in ('digital twin (raw)', 'digital twin (temp-scaled)', 'reference transformer'):
        for met in ('AUROC', 'AUPRC', 'Brier', 'ECE', 'cal_slope'):
            iv = b3[(b3.model == mn) & (b3.metric == met)].estimate.iloc[0] if b3 is not None and \
                ((b3.model == mn) & (b3.metric == met)).any() else np.nan
            add(f'{mn} {met}', iv, head[(head.model == mn) & (head.metric == met)])
    bh = pd.read_csv(idir / 'baselines_hourly.csv') if (idir / 'baselines_hourly.csv').exists() else None
    for h in (24, 48, 84):
        for mn in ('digital twin', 'HMM (EEG states)', 'clinical only'):
            iv = bh[(bh.hours == h) & (bh.model == mn)].AUROC.iloc[0] if bh is not None and \
                ((bh.hours == h) & (bh.model == mn)).any() else np.nan
            add(f'{mn} AUROC at {h} h', iv, hour[(hour.hours == h) & (hour.model == mn)])
    tk = pd.read_csv(idir / 'retrieval_topk_sweep.csv') if (idir / 'retrieval_topk_sweep.csv').exists() else None
    for h in RET_HOURS:
        iv = tk[(tk.k == k_star) & (tk.hours == h)].test_AUROC.iloc[0] if tk is not None and \
            ((tk.k == k_star) & (tk.hours == h)).any() else np.nan
        add(f'analog vote (k={k_star}) AUROC at {h} h', iv, ret[ret.hours == h])
    t = pd.DataFrame(rows)
    t['external_minus_internal'] = pd.to_numeric(t.external) - pd.to_numeric(t.internal)
    return t


def report(name, npz_p, B, cohort, head, pair, hour, ret, thr, cmp):
    c = cohort.iloc[0]
    f = lambda r: f'{r.estimate:.3f} ({r.CI95_low:.3f}–{r.CI95_high:.3f})'
    lines = [f'# External evaluation: {name}', '',
             f'- Data: `{npz_p.name}`; {int(c.patients)} patients ({int(c.good)} good outcome, '
             f'{c.prevalence_good:.1%}), {int(c.segments):,} segments.',
             f'- Models: inference bundle from commit {B["meta"]["git_commit"]} ({B["meta"]["created"]}). '
             f'Nothing was refit on these patients; T = {B["twin"]["temperature"]:.3f}, k* = {B["retrieval"]["k_star"]}, '
             'thresholds from the internal test set.', '', '## Full recording', '',
             '| Model | AUROC | AUPRC | Brier | ECE | Slope |', '|---|---|---|---|---|---|']
    for mn in head.model.unique():
        g = head[head.model == mn].set_index('metric')
        lines.append(f'| {mn} | ' + ' | '.join(f(g.loc[m]) for m in ('AUROC', 'AUPRC', 'Brier', 'ECE', 'cal_slope')) + ' |')
    lines += ['', '## Paired differences (twin minus model)', '', '| Comparison | Metric | Difference (95% CI) |', '|---|---|---|']
    for r in pair.itertuples():
        lines.append(f'| {r.comparison} | {r.metric} | {r.diff:+.3f} ({r.CI95_low:+.3f} to {r.CI95_high:+.3f}) |')
    lines += ['', '## AUROC by hour (available cases)', '']
    if len(hour):
        lines.append(_md(hour.pivot(index='hours', columns='model', values='AUROC').round(3).reset_index()))
    lines += ['', f'## Analog retrieval (k = {B["retrieval"]["k_star"]})', '', '| Hours | N | AUROC (95% CI) |', '|---|---|---|']
    for r in ret.itertuples():
        lines.append(f'| {r.hours} | {r.N} | {r.AUROC:.3f} ({r.CI95_low:.3f}–{r.CI95_high:.3f}) |')
    lines += ['', '## Frozen thresholds (digital twin, raw)', '', _md(thr.round(3)),
              '', '## Internal vs external', '', _md(cmp.round(4)), '']
    return '\n'.join(lines)


def _md(t):
    """A DataFrame as a markdown table (no extra dependency)."""
    cell = lambda v: '' if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
    return '\n'.join(['| ' + ' | '.join(map(str, t.columns)) + ' |', '|' + '---|' * len(t.columns)] +
                     ['| ' + ' | '.join(cell(v) for v in r) + ' |' for r in t.itertuples(index=False)])
