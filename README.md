# Football match outcome prediction

> Source code accompanying my bachelor's thesis *"Application of Machine Learning Methods in Football Match Outcome Prediction"* (Polish: *"Zastosowanie metod uczenia maszynowego w predykcji wyników meczów piłkarskich"*)
>
> Faculty of Management, AGH University of Krakow, 2026

## Overview

The aim of this work was to develop and compare machine learning models for the classification of football match outcomes, considering three possible results: H (Home win), D (Draw), A (Away win). The comparison simultaneously considered both overall prediction accuracy and the ability to recognize all possible classes.

## Data

Data for this work came from *football-data.co.uk* and *understat.com*. The dataset covers English Premier League statistics from the 2014/15 to 2024/25 seasons. It includes match stats such as shots, corners, fouls etc.

The raw source files are not included, as their redistribution terms are unclear. Additionally, the source dataset was preprocessed in Excel by merging all seasons and removing variables unrelated to the aim of the thesis. Only after this preprocessing was the dataset used in the Python pipeline.

The final processed dataset used to train and evaluate models is available in the `data/processed/` folder.

## Methods

Machine learning approaches were compared against each other and against baselines, which helped to verify the true value of the advanced algorithms in football prediction problem.

ML methods used:

1. Multinomial logistic regression
2. Random Forest
3. XGBoost

Baseline methods used:
1. Dummy classifier - random and majority (always predicting home win, reflecting home advantage)
2. Favourite method - always predicts a win for team with higher Elo rating
3. Poisson model - home/away goals modeled as independent Poisson distributions based on attack/defence strength

## Metrics

To evaluate and compare models, the following metrics were used: accuracy, precision, recall, F1-score, and log loss.

## Feature engineering

Feature engineering prevented data leakage by ensuring that features for each match were computed only from data available prior to that match. In this section rolling features were created using both short-term and long-term windows. Moreover context variables were built such as mentioned Elo rating, collected points during season, head-to-head ratio and newly promoted team status.

## Feature Analysis

The next step was selecting only those features that were statistically significant for classification. Several methods were used to identify the relevant and final feature set: variance thresholding, pairwise Pearson correlation, VIF scores, and the F-test.

The `images` folder contains the Pearson correlation matrix for feature pairs.

## Model evaluation

For machine learning models, hyperparameter tuning was performed using `TimeSeriesSplit` (5 folds, walk-forward). Model evaluation was then conducted in two different ways, depending on whether the model is deterministic or non-deterministic. For non-deterministic models, evaluation was repeated 50 times, and the average and standard deviation of each metric were calculated. ML models were tuned to maximize F1-score (macro), as it better reflects performance across all three classes compared to accuracy alone.

## Results and discussion

The results were reasonably good especially considering the dataset was based almost purely on sporting factors. ML models achieved over 50% accuracy, with recall for draws around 19-22% which is an OK result taking into account the difficulty of predicting draws.

It is important to mention that the bookmakers' odds were not considered in this work - the aim of the thesis was to compare ML models, not to evaluate the effectiveness of analysis already performed by bookmakers. Features based on those odds would likely be the most predictive for the models. This is left as a potential direction for future work.

The table below shows the overall performance metrics (macro) for the ML and baseline models:
| Model | Accuracy | Precision (macro) | Recall (macro)  | F1 (macro) | Log Loss |
|-----------|-----------|-----------|-----------|-----------|-----------|
| Multinomial Logistic Regression | 50.26% | 45.05% | 45.87% | 45.42% | 0.99 |
| Random Forest | 50.09% ± 0.54% | 46.00% ± 0.53% | 46.40% ± 0.54% | 46.06% ± 0.52% | 1.00 ± 0.0009 |
| XGBoost | 50.05% ± 0.46% | 46.45% ± 0.45% | 46.59% ± 0.45% | 46.38% ± 0.44% | 1.02 ± 0.0007 |
| Dummy (random) | 35.59% ± 1.50% | 33.46% ± 1.61% | 33.46% ± 1.60% | 33.42% ± 1.60% | — |
| Dummy (majority, home win) | 43.42% | 14.47% | 33.33% | 20.18% | 1.07 |
| Favourite (Elo) | 54.61% | 36.39% | 47.50% | 41.05% | — |
| Poisson  | 54.47% | 36.26% | 47.31% | 40.93% | 0.98 |

Even though some baseline methods achieved higher accuracy than ML models, their F1-scores were a few percentage points lower. The models analysis per class confirmed that Favourite and Poisson models hit 0% recall for draws. That can be explained by the nature of algorithms: Favourite never predicts a draw, while Poisson always assigned the lowest probability to a draw across all matches.

The baseline methods were bulit in the simplest possible way so their ability to recognize all three classes was limited. This suggests potential for developing more advanced baseline variants in future work.

Overall, the ML models offered a more balanced trade-off: they achieved relatively high accuracy while maintaining the ability to recognize all three classes, unlike the baseline methods.

Additionally, the `images` folder contains feature importance  plots for Random Forest and XGBoost, as well as coefficient values for the logistic regression model. Analysis showed that Elo rating is the most important feature having the highest impact in every ML model.

## Reproducibility

Model training and evaluation (`modeling.py`, `poisson_model.py`) can be run directly using the dataset provided in `data/processed/`.

Feature engineering (`feature_engineering.py`) cannot be run directly from this repository, as it requires the raw source files, which are not included (see Data section).

## How to run

1. Clone repository

    ```bash
    git clone https://github.com/KapiB9/football-match-outcome-prediction.git
    cd football-match-outcome-prediction
    ```
2. Create and activate a virtual environment

   ```bash
   python -m venv .venv
   ```

   ```bash
   .venv\Scripts\activate
   ```
3. Install dependencies

   ```bash
   pip install -r requirements.txt
   ```

4. Run project
   
   For feature analysis:
   ```bash
   python feature_analysis.py
   ```

   For poisson_model:
   ```bash
   python poisson_model.py
   ```

   For other models:
   ```bash
   python modeling.py
   ```

   You can also run file `prepare_poisson_data.py` as above ones, but it does not have any output.

   You cannot run file `feature_engineering.py` what was mentioned in section **Reproducibility**.