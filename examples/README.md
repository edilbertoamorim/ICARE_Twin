# Input files, with fake examples

Every file the pipeline or the external evaluation reads, with 1–2 rows of
**fake** data in the same folders the real files go in. Values are made up;
names, columns, keys, shapes, dtypes and units are real.
`python examples/make_examples.py` rewrites them.

```
examples/data/       mirrors data/            (training the models)
examples/external/   mirrors data/external/   (scoring an external test set)
```

Two ways in, for both. **Route A** starts from the per-recording files under
`raw/`. **Route B** starts from the built dataset (`dataset/*.npz`) and skips
the build. Both always need the clinical table.

| File | Training | External test set |
|---|---|---|
| `tables/ICARE_clinical.csv` | always | always |
| `tables/split_train.csv`, `tables/split_test.csv` | route A | — |
| `tables/external_ids.csv` | — | route A (optional) |
| `raw/protopnet/<site>/<recording>.npz` | route A | route A |
| `raw/qeeg/<patient>_rel10s_with_spike.csv` | route A | route A |
| `raw/offsets.csv` | route A | route A |
| `dataset/PPNet_data_train.npz`, `PPNet_data_test.npz` | route B | — |
| `dataset/PPNet_data_external.npz` | — | route B |

## Rules that apply everywhere

- **Patient id** = the first two `_`-separated parts of a recording name:
  `ICARE_9001_20200101_120000` → `ICARE_9001`. Every file uses this id.
- **Outcome**: CPC 1–5; good = CPC 1–2, poor = CPC 3–5. External patients need
  a CPC to be scored.
- **Time** is seconds after ROSC (return of spontaneous circulation). Only the
  first 84 h are used.
- The ProtoPNet and qEEG values come from the upstream SPaRCNet → ProtoPNet
  and qEEG code, which is **not in this repo**. An external site must run that
  same code on its raw EEG first.

## `tables/ICARE_clinical.csv` — one row per patient

| Column | Type | Meaning |
|---|---|---|
| `pat_ICARE` | text | patient id (must be the **first** column) |
| `cpc` | int 1–5 | outcome, Cerebral Performance Category |
| `cpc_bin` | `good`/`poor` | not read by the code; kept for people |
| `ROSC(minutes)` | float | time from arrest to ROSC; blank if unknown |
| `age` | float | years |
| `sex` | `M`/`F` | anything else counts as missing |
| `vfib` | 0/1 | shockable initial rhythm (VF) |
| `time_to_CA(seconds)` | int | the I-CARE time-to-cardiac-arrest variable, seconds |

Missing covariates are filled with the **training** median (never the external one).

```
pat_ICARE,cpc,cpc_bin,ROSC(minutes),age,sex,vfib,time_to_CA(seconds)
ICARE_9001,1,good,18.0,54.0,M,1.0,43200
ICARE_9002,5,poor,,71.0,F,0.0,7200
```

## `tables/split_train.csv`, `split_test.csv`, `external_ids.csv` — one patient id per row

Column `patient_id`. `external_ids.csv` lists which external patients to score;
without it every patient in the clinical table is scored.

```
patient_id
ICARE_9001
```

## `raw/protopnet/<site>/<recording>.npz` — one file per EEG recording

One folder per recording site (any names). One row per **50-second** EEG epoch.

| Key | Shape | Type | Meaning |
|---|---|---|---|
| `extracted_features` (or `proto_features`) | (n, 1275) | float32 | ProtoPNet latent features |
| `predictions` | (n,) | int | 6-class label: 0 Other, 1 Seizure, 2 LPD, 3 GPD, 4 LRDA, 5 GRDA |
| `activations` | (n, 45) | float32 | prototype activations |
| `logits_marginlesses` | (n, 6) | float32 | class logits (softmaxed into probabilities by the build) |

## `raw/qeeg/<patient>_rel10s_with_spike.csv` — one file per patient

One row per **10-second** window, so 5 rows per ProtoPNet epoch, time-aligned
with it. The two example rows show the format only; a real file needs at least
5 rows per epoch to produce a segment.

| Column | Meaning |
|---|---|
| `file` | recording name (contains the ProtoPNet file stem) |
| `rel_sec` | seconds from the start of that recording |
| `BCI` | burst-suppression index (splits class "Other" into BurstSupp < 0.5, Discontinuous 0.5–0.9, Continuous ≥ 0.9) |
| `corrmean`, `meanskewamp`, `sdspectent`, `shanavg`, `thetaalphamean`, `SIQ`, `SIQ_delta`, `SIQ_beta`, `SIQ_alpha`, `SIQ_theta`, `lv_l5`, `spike_count_of_SSD` | the other 12 qEEG features; a missing column becomes NaN |

```
file,rel_sec,corrmean,meanskewamp,sdspectent,shanavg,thetaalphamean,BCI,SIQ,SIQ_delta,SIQ_beta,SIQ_alpha,SIQ_theta,lv_l5,spike_count_of_SSD
ICARE_9001_20200101_120000.mat,0,-0.8094,0.0365,0.6033,-0.5391,-0.35,0.92,0.132,-1.5005,-0.4173,1.357,-0.6846,-0.4357,0
ICARE_9001_20200101_120000.mat,10,0.4091,1.6555,-0.5951,-0.173,0.0037,0.88,-1.1916,-0.1356,0.2017,-0.5105,0.9785,0.0575,1
```

## `raw/offsets.csv` — one row per recording

When each recording starts, so every segment can be placed on the hours-after-ROSC
timeline. A recording with no row here is left out.

| Column | Meaning |
|---|---|
| `ICARE_files` | recording name with a 4-character extension (`.mat`); the stem must match the ProtoPNet file name |
| `time_from_rosc` | seconds from ROSC to the start of the recording |

```
ICARE_files,time_from_rosc
ICARE_9001_20200101_120000.mat,21600
ICARE_9002_20200102_080000.mat,54000
```

## `dataset/PPNet_data_{train,test,external}.npz` — the built dataset (route B)

What route A's build writes: one row per **5-minute** segment (6 epochs
averaged), all patients in one file.

| Key | Shape | Type | Meaning |
|---|---|---|---|
| `features` | (n, 1275) | float32 | ProtoPNet features, segment mean |
| `predictions` | (n,) | int64 | 8-class label 0–7: BurstSupp, Seizure, LPD, GPD, LRDA, GRDA, Continuous, Discontinuous |
| `activations` | (n, 45) | float32 | prototype activations, segment mean |
| `logits` | (n, 6) | float32 | class logits, segment mean |
| `probabilities` | (n, 6) | float32 | class probabilities, segment mean |
| `cebra_features` | (n, 13) | float64 | the 13 qEEG features, in the column order above (`corrmean` … `spike_count_of_SSD`) |
| `times` | (n,) | int64 | segment start, seconds after ROSC |
| `chunks` | (n,) | int64 | `times // 21600` (6-h block); blocks ≥ 14 (past 84 h) are dropped |
| `resolutions` | (n,) | float64 | seconds of EEG in the segment (300 when complete) |
| `patient_ids` | (n,) | text | patient id |
| `cpc_scores` | (n,) | int64 | the patient's CPC, repeated on every row |

## Scoring an external set

Put the files in `data/external/` (or any folder; pass `--external`) and run
`python scripts/run_external_eval.py`, or the external cell of the Colab
notebook. It needs the inference bundle (`outputs/inference_bundle/`, written
by the pipeline). Results land in `outputs/external/<name>/`. See the main
README, "External test set".
