# Predicting over/under 2.5 goals in football

Can you tell before kick-off whether a match will have at least three goals? We trained three classifiers on 112,305 club matches from 2006 onwards, using team ratings, recent form and betting odds.

**Short answer: only slightly better than chance, and no better than using the bookmakers' odds alone.** A logistic regression using just the two over/under odds scores the same as one using all 35 features.

## Results

Test set of 22,461 matches (random 80/20 split, stratified by outcome):

| Model | ROC-AUC | Accuracy |
| :--- | ---: | ---: |
| Always predict "under" | 0.500 | 50.9% |
| Over/under odds only (logistic regression) | 0.593 | 57.0% |
| Random forest, tuned | 0.594 | 56.9% |
| Logistic regression, tuned | 0.594 | 56.7% |
| k-nearest neighbours, tuned | 0.584 | 56.2% |

- **Tuning helped two of the three models.** AUC rose from 0.554 to 0.584 for k-nearest neighbours and from 0.571 to 0.594 for the random forest. Logistic regression barely moved.
- **Most features added little.** Keeping 15 of 35 features cut logistic regression training time by more than half, with test accuracy at 56.9% either way.
- **The odds carry the signal.** The four over/under odds columns had the highest mutual information with the result.

![Mutual information score for each feature](images/feature_scores.png)

![Confusion matrix and ROC curves for the random forest](images/random_forest_results.png)

## What's in the notebook

1. Cleaning, and filling missing Elo ratings by division
2. Clustering: k-means, agglomerative, Gaussian mixture
3. Outlier detection: local outlier factor, isolation forest, elliptic envelope
4. Feature selection with mutual information
5. Classification and tuning: random forest, logistic regression, k-nearest neighbours

## Run it

```bash
pip install -r requirements.txt
jupyter notebook football_goals.ipynb
```

The dataset (45 MB) downloads by itself on the first run.

- `football_goals.ipynb`: the full version with saved outputs. Tuning can take hours on free Google Colab.
- `football_goals_quick.ipynb`: the same steps using the best settings already found, plus the odds-only comparison. Took about 8 minutes on two CPU cores.

## Limits

The split is random, so the models train on some matches played after the ones they are tested on. Splitting by date would be a stricter test.

## Credits

Final project for Data Mining at Simon Fraser University, built by a team of three. I worked on the Gaussian mixture clustering, isolation forest and random forest sections.

Data: [Club Football Match Data](https://github.com/xgabora/Club-Football-Match-Data).
