# Original Flask version

The first version of this project, kept for reference: a Flask and Dash app, and a small neural network trained on the
first 20,000 rows of `dataset.csv` (now in the top-level folder). To re-run `project.ipynb`, copy `dataset.csv` here.

`app.py` never loads `model.h5` or `cv.pkl`. `predict_wrapper.py` finds no real predictor, so its answers come from a
short list of positive and negative words.
