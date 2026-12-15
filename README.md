# Session-Based Recommendation with a GRU

Completed as part of the **Deep Learning coursework for an MSc in Statistics**, this project exploring next-item prediction from retail browsing sessions. A GRU recommender is implemented in Keras, trained with a custom loop and evaluated using ranking metrics.

## Coursework context

The coursework specified the recommendation task, preprocessing rules, baseline architecture, embedding sharing, in-batch training procedure and evaluation metrics. The project implements these components and explores hyperparameter choices through additional experiments.

The baseline uses 64-dimensional item embeddings, dropout of 0.1 and a GRU with 64 hidden units. Input embeddings are reused to compute output scores. Training considers items present in each batch, while evaluation scores the full model vocabulary.

## Dataset

The analysis uses a coursework-provided subset of the **YOOCHOOSE** retail clickstream dataset from the [2015 RecSys Challenge](https://recsys.acm.org/recsys15/challenge/). Sessions provide click sequences without persistent user IDs.

Preprocessing reserves sessions ending in the final 24 hours for testing, removes test items unseen in training and retains sessions containing 2 to 10 clicks. The processed notebook records 16,597,747 training clicks and 33,414 test clicks.

## Project guide

The [notebook](code/session_based_recommender.ipynb) follows four stages:

1. **Data preparation:** explore sessions and items, construct a temporal split and prepare padded next-item sequences.
2. **Baseline modelling:** implement the specified GRU, train with shared embeddings and evaluate full-vocabulary rankings.
3. **Hyperparameter experiments:** investigate batch size, embedding and GRU dimensions, dropout and L2 regularisation, then evaluate a selected configuration.
4. **Experiment report:** discuss the wider experiments, choices and limitations in the [PDF report](report/report.pdf).

The selected configuration uses batch size 1024, 64-dimensional embeddings, 64 GRU units, dropout of 0.3 and an L2 penalty of 1e-5, trained for five epochs.

## Saved notebook results

| Metric | Baseline | Selected configuration |
| --- | --- | --- |
| Recall@5 | 0.2746 | 0.4535 |
| Recall@20 | 0.5100 | 0.6583 |
| MRR@5 | 0.1579 | 0.2741 |
| MRR@20 | 0.1813 | 0.2958 |
| NDCG@5 | 0.1867 | 0.3187 |
| NDCG@20 | 0.2539 | 0.3787 |

These values are transcribed from the saved notebook outputs and have not been rerun. The report records different measurements, including a selected Recall@20 of 0.6660. Both original records are retained; the results above refer specifically to the notebook run.

## Files and environment

```text
README.md
code/
    session_based_recommender.ipynb
report/
    report.pdf
```

The implementation uses Python, Keras, TensorFlow, NumPy, pandas and Matplotlib. It retains the original Google Colab and Drive paths. The coursework subset and trained model checkpoints are not included. The [full YOOCHOOSE dataset](https://www.kaggle.com/datasets/chadgostopp/recsys-challenge-2015) is available separately, but differs from the subset used here.
