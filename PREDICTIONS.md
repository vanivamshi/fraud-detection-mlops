# Predictions for the retraining experiment

Written before `retraining_experiment.py` ran, and not edited afterwards. The model comparison's first
runs and the monthly fraud rates had been seen.

- **R1.** Monthly retraining saves more money than never retraining, by at least 3% over months 4-7.
- **R2.** Retraining on drift trains less often than monthly and keeps at least half of its gain.
- **R3.** The release gate changes total savings by less than 1% (retrained models are rarely worse).
- **R4.** The one-month label delay costs less than 2% of savings.
- **R5.** XGBoost and LightGBM end within 1% of each other.

## Second round

Added after the first round (kept in `results/retraining_v1.jsonl`), which showed no gain from retraining.
Its design never let a model learn from the newest labelled month. The second round fixes that, adds a
trigger based on labelled performance, and adds a simulated attack from month 4. Written before it ran.

- **S1.** On the real data, monthly retraining still gains less than 3% over never retraining.
- **S2.** Under the attack, the score-drift alarm stays silent, because fraud is only 1% of applications.
- **S3.** Under the attack, the performance trigger fires in month 6, the first month it can, and by month 7
  recovers at least half of the savings lost.
- **S4.** On the real data, the performance trigger fires in fewer than 1 in 10 decisions.
