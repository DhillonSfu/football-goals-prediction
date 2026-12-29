# Football Goals Prediction — Over/Under 2.5

**CMPT 455 · Data Mining · Simon Fraser University**

A team machine-learning study of whether pre-match football data can predict at least three goals in a match. We analyzed 112,305 club matches using team ratings, recent form and betting odds.

[Open the original analysis notebook](football_goals.ipynb) · [Data source](https://github.com/xgabora/Club-Football-Match-Data)

## Results

The team used a stratified random 80/20 split (22,461 held-out matches). The table summarizes the saved course notebook's results; the notebook outputs were cleared for publication.

| Model | Test ROC-AUC | Test accuracy |
| :--- | ---: | ---: |
| Random forest, baseline | 0.5709 | 55.20% |
| Random forest, tuned | 0.5936 | 56.87% |
| Logistic regression, baseline | 0.5933 | 56.92% |
| Logistic regression, 15 selected features | 0.5933 | 56.94% |
| Logistic regression, tuned | 0.5936 | 56.66% |
| K-nearest neighbors, baseline | 0.5535 | 54.32% |
| K-nearest neighbors, tuned | 0.5836 | 56.23% |

- **Feature selection:** Reducing 35 features to 15 with mutual information reduced logistic regression fit time by approximately **57.6%**, from 0.2896 s to 0.1227 s in the saved run, with almost unchanged test accuracy.
- **Clustering:** The selected two-component Gaussian mixture achieved a silhouette score of **0.2611** on a 5,000-row sample.
- **Outliers:** Isolation Forest flagged roughly 2% of training examples. The flagged group had an over-2.5-goals rate of 68.9%, compared with 48.7% among other examples.

## Methodology

1. Load and clean data; impute missing Elo ratings by division.
2. Define the target and pre-match feature set; split into training and test data.
3. Compare K-means, agglomerative clustering and Gaussian mixtures.
4. Explore unusual observations using Local Outlier Factor, Isolation Forest and Elliptic Envelope.
5. Select features using mutual information.
6. Evaluate random forest, logistic regression and K-nearest neighbors; tune hyperparameters using stratified cross-validation.

## Run the notebook

```bash
git clone https://github.com/DhillonSfu/football-goals-prediction.git
cd football-goals-prediction
python -m venv .venv
# Activate .venv using the command appropriate for your operating system.
pip install -r requirements.txt
jupyter notebook football_goals.ipynb
```

Run the notebook cells in order. If `Matches.csv` is not available locally, the notebook attempts to download the dataset from a pinned revision of the source repository. The dataset itself is not redistributed here. Hyperparameter tuning may take substantial time.

## Limitations

- The random split is not chronological; a time-based split would better represent forecasting future matches.
- Model performance is modest and should not be interpreted as evidence of profitable betting.
- Results are from the team's saved course run. The published notebook has been checked for Python syntax, but the full training and tuning workflow has not been independently rerun after publication. Results may differ with library versions or hardware.

## Credits

**Dylan Young, Michael Duong and Parmvir Singh Dhillon** — course team, CMPT 455, Simon Fraser University, Fall 2026.

My contributions included Gaussian mixture clustering, Isolation Forest and random forest analysis. This is our original course notebook with execution outputs and metadata removed; public publication was authorized by the team/course as confirmed by the repository owner.

Data: [Club Football Match Data](https://github.com/xgabora/Club-Football-Match-Data). Data rights remain with their respective owners.
