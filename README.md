# Fraud detection with a full model lifecycle

Bank account fraud detection with XGBoost and LightGBM, and the parts around the model that keep it working:
data checks, a model registry, a release gate, drift and performance alarms, retraining, rollback and an API.

One million applications are replayed month by month. Fraud labels arrive one month late, as they would in real life.

**The data is synthetic** (a public research dataset), and money figures are estimates based on two assumptions listed below.

## Results

### Which model?

Trained on months 0-4, calibrated on month 5, tested on months 6-7. Five seeds.

| Model | Fraud caught at 5% false alarms | Average precision | Estimated saving per 1,000 applications | Training time |
|---|---|---|---|---|
| XGBoost | 55.3% | 0.200 | 3,850 ± 8 | 35 s |
| LightGBM | 55.3% | 0.200 | 3,865 ± 33 | 23 s |
| Logistic regression | 50.4% | 0.164 | 3,458 ± 4 | 8 s |

The two boosted-tree libraries are equally good, and save about 11% more than logistic regression.

### When is retraining worth it?

Estimated saving per 1,000 applications, months 4-7, five seeds:

| Retraining policy | XGBoost, real data | LightGBM, real data | XGBoost, simulated attack | LightGBM, simulated attack |
|---|---|---|---|---|
| Never | 3,368 ± 59 | 3,391 ± 24 | -55 ± 70 | -119 ± 49 |
| When scores drift | 3,368 ± 59 | 3,391 ± 24 | -55 ± 70 | -119 ± 49 |
| When measured performance drops | 3,368 ± 59 | 3,391 ± 24 | 1,583 ± 471 | 1,803 ± 239 |
| Every month | 3,347 ± 64 | 3,324 ± 72 | 1,879 ± 250 | 1,950 ± 186 |

"Real data" means the dataset as published. In the simulated attack, fraudsters start imitating honest customers in month 4
([attack.py](fraudops/attack.py)). The dataset contains no such event; it was added to test the system.

![Savings by month for each policy](figures/retraining.png)

Lines are averages over both libraries and five seeds; shading shows the lowest and highest run.

- **On the published data, retraining did not help.** The model stayed good for all the months tested.
- **Under the attack, a model that is never retrained stops being useful.** Fraud caught falls from about 56% to 12%.
- **Watching the score distribution missed the attack completely.** Fraud is about 1% of applications, so the overall distribution hardly moves.
- **Watching performance on labelled data caught it** in month 6, the first month it could, with one retraining instead of four.
- **Late labels are the main cost.** With instant labels, monthly retraining under attack would save about 3,000 instead of 1,900.

All tables: [results/tables.md](results/tables.md).

### Predictions made beforehand

Written down in [PREDICTIONS.md](PREDICTIONS.md) before each run.

| Prediction | Outcome |
|---|---|
| R1. Monthly retraining gains at least 3% | Wrong: no gain |
| R2. Retraining on drift trains less and keeps half the gain | Not met: it never retrained, and there was no gain to keep |
| R3. The release gate changes savings by less than 1% | Supported |
| R4. Late labels cost less than 2% | Supported on the published data (not under the attack) |
| R5. The two libraries end within 1% of each other | Supported |
| S1. On the published data, monthly retraining still gains under 3% | Supported |
| S2. The score-drift alarm misses the attack | Supported |
| S3. The performance trigger fires in month 6 and recovers half the loss by month 7 | Supported on average (93% XGBoost, 110% LightGBM); one XGBoost run reached only 47% |
| S4. On the published data, the performance trigger rarely fires | Supported: it never fired |

R1-R5 are scored on a first round whose design was flawed: retrained models never learned from the newest month.
The second round (S1-S4, and the table above) fixes that. First-round data is kept in `results/retraining_v1.jsonl`.

## How it works

```
monthly batch -> data checks -> performance check on last month's labels -> score -> drift report
                 (refuse bad      (roll back a bad model, or retrain)
                  files)                      |
                                              v
                      train challenger -> release gate -> registry -> API
```

| Part | File |
|---|---|
| Data checks and features | [data.py](fraudops/data.py) |
| Training and probability calibration | [models.py](fraudops/models.py) |
| Block or allow, based on expected cost | [decisions.py](fraudops/decisions.py) |
| Drift monitoring | [monitoring.py](fraudops/monitoring.py) |
| Release gate: new model must have an 80% chance of saving more | [gate.py](fraudops/gate.py) |
| Model versions, promotion and rollback (MLflow) | [registry.py](fraudops/registry.py) |
| Performance trigger, challenger training | [lifecycle.py](fraudops/lifecycle.py) |
| Monthly pipeline (Prefect) | [pipeline.py](fraudops/pipeline.py) |
| API with Prometheus metrics (FastAPI) | [service.py](fraudops/service.py) |

[drills.py](scripts/drills.py) breaks things on purpose: bad files, a sudden data shift, a broken model, a bad live model, a registry outage.
All 11 checks pass ([results/drills.json](results/drills.json)).

## Run it

Needs Python 3.12. A GPU is not needed. On Linux or macOS:

```bash
git clone https://github.com/vanivamshi/fraud-detection-mlops
cd fraud-detection-mlops
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q                       # uses invented data, no download needed
python scripts/get_data.py                # downloads about 86 MB
python -m fraudops.pipeline --replay      # replay months 3-7
python -m uvicorn fraudops.service:app    # then open http://localhost:8000/docs
```

Run the pipeline before the API: the API needs a live model.

## Reproduce the results

```bash
python scripts/tune.py                    # 30 trials per model, months 0-1 only
python scripts/compare_models.py
python scripts/retraining_experiment.py   # about 17 minutes on 8 CPU cores
python scripts/drills.py
python scripts/analyze.py                 # rebuilds the tables and figures
```

Run these one at a time. The raw results are included, so `analyze.py` also works on its own.

## Assumptions and limits

- A missed fraud costs 75% of the credit limit; wrongly blocking an honest customer costs 50. Both are my choices, not bank data.
- **Unequal errors by age.** With XGBoost, honest customers aged 50 or more are wrongly blocked 7.7% of the time, against 2.2% for younger ones. This is measured, not fixed, and would have to be before real use.
- The attack is one invented scenario. Real attacks will differ.
- Testing on later months did not give a lower fraud-caught rate than a random split (55.3% against 55.6%), so this dataset does not show the usual penalty of time-based testing.
- The sudden-shift drill only just crosses the drift alarm limit (0.1002 against 0.10).
- The API's speed has not been measured. `scripts/load_test.py` is there to do it.

## Data and credit

Bank Account Fraud dataset, Base variant: Jesus et al., *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation*, NeurIPS 2022.
Licence CC BY-NC-SA 4.0. It is not included here; `get_data.py` downloads it.
