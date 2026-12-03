# Predicting Movie Ratings with Low-Rank Matrices

![Test error of every model we built](figures/hero.png)

**Our rank-15 model achieved a test RMSE of 0.925 stars on 9,968 hidden ratings, about 3% lower than the best baseline, showing that patterns in users’ preferences can improve predictions beyond averages alone.**

## The question
Can you predict what someone will like from what everyone else
likes? We explored whether patterns in existing movie ratings could help predict ratings that users had not provided. We compared simple averages with models that use low-rank matrices to capture shared preferences.

## The idea
Put the ratings in a matrix: one row per user, one column per
movie. 94% of it is empty. If tastes depend on a few hidden
factors, the full matrix should be close to low rank. We predict
the baseline (average + user effect + movie effect), then let the
SVD fill in the personal part with its best rank-k approximation.
We hid 10% of the ratings as a test set and never used them to
build any model.

## Results
1. **Accounting for user and movie effects helps the low-rank model make better predictions.** On the validation set, filling missing ratings with movie averages produced a best RMSE of 0.9934, while applying SVD to deviations from the baseline reduced it to 0.9492; after refitting on all training ratings, the latter model achieved a test RMSE of 0.925.
![Test error against k](figures/validation_rmse_vs_k.png)

2. **The model picked up on preferences without being given movie genres.** Although the model shared 6 of its top 10 recommendations with the baseline, it picked up on the example user’s preferences from just 10 ratings, increasing Return of the Jedi’s predicted score by 0.34 stars and decreasing The English Patient’s by 0.36 stars.

## Limitations
- A lower rating prediction error does not guarantee that someone will enjoy every recommended movie.
- With only 10 example ratings, 6 of the model’s top 10 recommendations still matched the baseline’s list, suggesting that personalization was limited.

## How to run it
Open any notebook in `notebooks/`, click "Open in Colab", then
Runtime -> Run all. Each notebook downloads the data itself.
Our functions are in `src/evaluate.py` and `src/models.py`.

## Data and references
- MovieLens 100K, GroupLens Research
(https://grouplens.org/datasets/movielens/100k/). Not included
here, as required by its license.
- F. M. Harper and J. A. Konstan (2015), The MovieLens Datasets:
History and Context, ACM TiiS 5(4).
- C. Eckart and G. Young (1936), The approximation of one matrix
by another of lower rank, Psychometrika 1, 211-218.

## Use of AI tools
ChatGPT was used to help interpret project instructions, describe python code and linear algebra concepts, as well as formatting and drafting written explanations.

## About
Jasmine Lee, Pierson Roby-Mayner, Matthew Gonzalez, Christopher Chua, Everlast Chigoba, Talithea Concepcion, and Julio Reyes, MATH 344L, University of South Carolina, Fall 2026.