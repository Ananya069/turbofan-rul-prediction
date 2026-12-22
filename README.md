# Turbofan engine Remaining Useful Life (RUL) prediction

Predicts how many cycles a turbofan engine has left before failure, using NASA's C-MAPSS simulated data (FD001-FD004).

**Start here:** [notebooks/turbofan_rul.ipynb](notebooks/turbofan_rul.ipynb) has the full analysis with all graphs and outputs.

## Contents
| Folder | What is in it |
|---|---|
| `data/` | Train, test and true-RUL files for all four subsets, plus the dataset's readme |
| `src/pipeline.py` | Preprocessing, feature selection, models and metrics |
| `notebooks/` | The executed notebook |
| `models/` | Trained models for each subset, with their scalers and feature lists |
| `results/` | Metrics (CSV) and figures (PNG) |

## Method
- RUL = last cycle minus current cycle, capped at 125.
- Sensors are standardised within each operating condition, using training data only.
- Sensors with absolute correlation to RUL above 0.6 are kept (top nine if fewer than five pass).
- XGBoost is tuned with Optuna using engine-grouped cross-validation. The neural networks use 30-cycle windows and early stopping on held-out engines. Other models use fixed settings.
- Test scores use one prediction per engine at its last recorded cycle. True values are also capped at 125.

## Results
Test RMSE in cycles (lower is better):

| model            |   FD001 |   FD002 |   FD003 |   FD004 |
|:-----------------|--------:|--------:|--------:|--------:|
| Transformer-LSTM |   13.97 |   15.9  |   13.57 |   17.5  |
| LSTM             |   15.79 |   15.59 |   15.6  |   16.59 |
| CNN-LSTM         |   15.25 |   17.33 |   17.12 |   17.59 |
| XGBoost          |   18.54 |   20.4  |   21.43 |   22.05 |
| RandomForest     |   18.88 |   20.9  |   21.16 |   22.27 |
| SVM              |   20.61 |   21.38 |   21.97 |   23.21 |
| LinearRegression |   21.32 |   21.88 |   21.43 |   26.04 |
| Ridge            |   21.32 |   21.88 |   21.43 |   26.04 |
| Lasso            |   21.3  |   21.9  |   21.46 |   26.07 |
| ElasticNet       |   21.34 |   21.97 |   21.59 |   26.15 |

Test R2 (higher is better):

| model            |   FD001 |   FD002 |   FD003 |   FD004 |
|:-----------------|--------:|--------:|--------:|--------:|
| Transformer-LSTM |   0.879 |   0.863 |   0.88  |   0.834 |
| LSTM             |   0.845 |   0.868 |   0.841 |   0.851 |
| CNN-LSTM         |   0.855 |   0.837 |   0.809 |   0.833 |
| XGBoost          |   0.786 |   0.774 |   0.701 |   0.737 |
| RandomForest     |   0.778 |   0.763 |   0.708 |   0.732 |
| SVM              |   0.736 |   0.752 |   0.685 |   0.708 |
| LinearRegression |   0.717 |   0.74  |   0.701 |   0.633 |
| Ridge            |   0.717 |   0.74  |   0.701 |   0.633 |
| Lasso            |   0.717 |   0.74  |   0.7   |   0.632 |
| ElasticNet       |   0.717 |   0.738 |   0.696 |   0.63  |

These are single runs with one random seed, so small gaps between models may not be meaningful.

The notebook also tests causal smoothing applied to both train and test (`results/smoothing.csv`).

## Run it
```
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 turbofan_rul.ipynb
```
Training all models on a CPU takes roughly 20-30 minutes.

## Credits
- Data: A. Saxena, K. Goebel, D. Simon and N. Eklund, *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*, PHM 2008. NASA Prognostics Center of Excellence. Also on [Kaggle](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps).
- Data files copied from the public mirror [edwardzjl/CMAPSSData](https://github.com/edwardzjl/CMAPSSData).
- Project outline based on [this blog post by jhleeatl](https://junhyundata.tistory.com/102). The code, graphs and results here were produced independently, so numbers differ from the post.
