# Robust Matrix Factorization with User-Adaptive Huber Loss for Noisy Recommendation Data

Research prototype (project 04, "Algorithmes des systèmes de recommandation").

Authors: Abdelkrim El Ayachi and Othmane El Khassouani (ISGA, 5th year).

One-page summary (French): `reports/Resume_1_page.pdf` · Slides: `reports/Presentation.pdf`

## Main results (MovieLens 1M test, NDCG@10, uniform noise)
| Model | No noise | 20% noise | Loss |
| --- | --- | --- | --- |
| Item-Based | 0.221 | 0.212 | 4% |
| Popularity | 0.208 | 0.207 | 1% |
| MF, squared loss | 0.158 | 0.118 | 26% |
| MF, Huber, one threshold | 0.155 | 0.139 | 10% |
| MF, Huber, one threshold per user | 0.153 | 0.141 | 8% |

Huber makes MF more robust. The threshold per user adds little over one threshold (clearly better in
1 of 6 noisy cases), and the simple baselines still rank better than MF.

## Setup
```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Download `ml-latest-small.zip` and `ml-1m.zip` from https://grouplens.org/datasets/movielens/
and unzip them into `data/raw/` (giving `data/raw/ml-latest-small/` and `data/raw/ml-1m/`).

## Run
```
python -m pytest -q                                   # unit tests
python -m scripts.make_noise --dataset ml-1m           # noisy training ratings, 5 seeds
python -m scripts.run_baseline --dataset ml-latest-small
python -m scripts.run_baseline --dataset ml-1m
python -m scripts.tune_baselines --model item_knn --dataset ml-1m   # validation only
python -m scripts.tune_baselines --model mf --dataset ml-1m         # --jobs N: parallel runs
python -m scripts.tune_huber --dataset ml-1m                       # choose δ, validation only
python -m scripts.tune_adaptive --dataset ml-1m                    # one δ per user, after tune_huber
python -m scripts.run_experiment --dataset ml-1m                   # full experiment, can be restarted
python -m scripts.analyze_experiment --dataset ml-1m               # tables and confidence intervals
python -m scripts.export_results --dataset ml-1m                   # all averages in reports/
python -m scripts.run_ablations --dataset ml-1m                    # delta limits and L2, validation
python -m scripts.analyze_users --dataset ml-1m                    # who gains, unusual tastes
python -m scripts.measure_time --dataset ml-1m                     # training times
python -m scripts.run_experiment --dataset ml-1m --on test         # final run, once, settings fixed
python -m scripts.save_demo                                        # recommendations for the app
python -m streamlit run app.py                                     # demo in the browser
```
The app needs `data/processed/demo_ml-1m.npz` (not in Git): run `make_noise`, then `save_demo`, first.

## Protocol (implemented in `src/data.py` and `src/evaluate.py`)
- Global chronological split: oldest 80% of ratings = train, next 10% = validation, last 10% = test.
- Validation/test keep only users and items known in train; they are never perturbed.
- Relevant item: rating >= 4. Full ranking over all train items; already-seen items excluded
  (train items, plus validation items when evaluating on test).
- Metrics: NDCG / Recall / Precision @ 5, 10, 20; RMSE / MAE for rating-predicting models.

## Noise (implemented in `src/noise.py`)
0 / 5 / 10 / 20% of the training ratings are replaced by another valid rating, chosen uniformly.
Seeds 0-4; for one seed, all models get the same noisy ratings and the rates are nested.
The files are written to `data/processed/` (not in Git) and can be rebuilt from the seeds.

## Layout
`app.py` Streamlit demo · `src/` library code · `src/models/` recommenders · `scripts/` experiment entry points ·
`tests/` unit tests · `configs/` experiment configs · `results/` saved raw results.
