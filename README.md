# OUD Model Trainer

Training code for predicting opioid use disorder (OUD) from electronic health records (EHR). It trains and compares ten models on the same patient data, from logistic regression to graph neural networks.

This repository contains code only. **No patient data is included.**

## Related paper

Sun, A., Ding, Z., and Wang, F. "Predicting Opioid Use Disorder Using Machine Learning and Electronic Health Records." IEEE International Conference on Bioinformatics and Biomedicine (BIBM), Undergraduate and High School Symposium, December 2026.

## Models

| Type | Models |
|---|---|
| Tabular | Logistic regression, random forest, XGBoost |
| Sequence | RNN, LSTM, GRU, attention LSTM, time-aware LSTM (T-LSTM) |
| Graph + sequence | GNN + LSTM, GNN + T-LSTM |

## What is notable

- **Handles very large files.** Feature engineering streams the raw CSV through DuckDB, so a file of 100 GB or more never has to fit in memory.
- **Guards against label leakage.** Diagnosis rows that directly record opioid use disorder (ICD-10 `F11`) are removed before any feature is built.
- **Splits by patient.** Train, validation and test sets never share a patient, and all vocabulary and scaling statistics come from training patients only.
- **Reports six metrics per model:** AUROC, AUPRC, accuracy, precision, recall and F1.

## Get started

```bash
cd oud_prediction_pipeline
pip install -r requirements.txt
python3 feature_engineering.py
python3 train_models.py
```

The full guide, including the expected data format and design notes, is in [`oud_prediction_pipeline/README.md`](oud_prediction_pipeline/README.md).

## Related repositories

- [OUD-Prediction-App](https://github.com/CODEMANisgood/OUD-Prediction-App): a web tool that serves a trained model
- [EHR-Model-Training](https://github.com/CODEMANisgood/EHR-Model-Training): a smaller, general-purpose EHR training script

## License

MIT. See [LICENSE](LICENSE).
