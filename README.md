# Irrigation Need Prediction

A supervised machine learning pipeline that predicts crop irrigation requirements (Low / Medium / High) from agricultural and environmental data. Built on the Kaggle Playground Series S6E4 dataset (630,000 training rows, 270,000 test rows, 20 features).

## Problem

Over- or under-irrigating crops wastes water and reduces yield. This project frames irrigation planning as a three-class classification problem: given soil, weather, and crop data for a field, predict whether it needs Low, Medium, or High irrigation.

## Dataset

| | Rows | Columns |
|---|---|---|
| Train | 630,000 | 20 features + target |
| Test | 270,000 | 20 features |

Features include soil type, crop type and growth stage, season, irrigation type, water source, mulching use, region, temperature, rainfall, humidity, soil moisture, wind speed, sunlight hours, organic carbon, field area, and prior irrigation amount.

## Pipeline

1. **Data understanding** - shape, types, missing values, duplicates, and a per-feature quality report.
2. **Preprocessing** - target/categorical encoding, IQR and z-score outlier detection, feature scaling.
3. **Exploratory data analysis** - target distribution, univariate and bivariate plots, correlation analysis.
4. **Feature engineering** - seven derived features, including a water-stress index, an evapotranspiration proxy, and an irrigation gap metric, followed by random-forest-based feature selection.
5. **Modeling** - SMOTE for class imbalance, four classifiers trained and compared (Logistic Regression, Random Forest, XGBoost, LightGBM), with randomized search hyperparameter tuning on XGBoost.
6. **Evaluation** - accuracy, macro F1, precision, recall, ROC-AUC, and confusion matrices on a held-out split.
7. **Insights** - feature importance and class-level summary statistics translated into practical irrigation recommendations.

## Results

| Model | Accuracy | F1-Macro | ROC-AUC |
|---|---|---|---|
| XGBoost (tuned) | 0.982 | 0.982 | 0.999 |
| LightGBM | 0.979 | 0.979 | 0.999 |
| Random Forest | 0.979 | 0.979 | 0.998 |
| Logistic Regression | 0.739 | 0.738 | 0.894 |

Temperature, rainfall, and soil moisture were the strongest predictors. Fields combining high temperature, low rainfall, and sandy soil consistently required the most irrigation, while drip-irrigated fields were strongly associated with lower irrigation needs.

## Project structure

```
.
├── data/                          # train.csv, test.csv, sample_submission.csv (not included)
├── notebooks/
│   └── irrigation_pipeline.ipynb  # full pipeline
├── requirements.txt
└── README.md
```

## Running it

1. Place `train.csv`, `test.csv`, and `sample_submission.csv` in `data/`.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Run the notebook:
   ```
   jupyter notebook notebooks/irrigation_pipeline.ipynb
   ```

The notebook writes two submission files, `submission_ensemble.csv` (majority vote across all models) and `submission_best.csv` (tuned XGBoost), to the working directory.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, imbalanced-learn, Matplotlib, Seaborn.

## License

MIT
