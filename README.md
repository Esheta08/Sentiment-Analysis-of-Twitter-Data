# Sentiment Analysis of Twitter Data

Paste a tweet or short English text and get **negative**, **neutral** or **positive**. The model is trained from scratch
in this project, with no pre-trained parts. FastAPI serves both the web page and the API.

**[Try it live](https://sentiment-analysis-of-twitter-data.onrender.com)** (the first visit can take about a minute
while the free server wakes up)

<img src="docs/screenshot.png" width="600" alt="The page classifying &quot;Just got my results and I passed everything, so happy!&quot; as positive, 99% confident">

## How it works

```text
text -> clean -> mark negation -> word features ---------+
             \-> character chunks -----------------------+-> logistic regression -> label + confidence
              \-> polarity model (from dataset.csv) -----+
```

- **Negation:** in "isn't good", `good` becomes `good_neg`, so it is learned as a different word.
- **Polarity model:** learns positive and negative words from 99,989 tweets in `dataset.csv` and passes hints to the
  main classifier, which is trained on 45,583 tweets with three labels.

[`notebooks/pipeline.ipynb`](notebooks/pipeline.ipynb) walks through every step.

## Results

| Test split (12,284 tweets) | Macro recall | Macro F1 | Accuracy |
|---|---|---|---|
| Always "neutral" | 0.333 | 0.217 | 0.483 |
| v1: words + character chunks | 0.634 | 0.623 | 0.625 |
| **v2: + negation + polarity** | **0.640** | **0.633** | **0.638** |

What each part adds, from 3-fold cross-validation on the training split:

| Features | Macro recall | Macro F1 |
|---|---|---|
| Words + character chunks | 0.666 | 0.651 |
| + negation | 0.667 | 0.653 |
| + negation + polarity | 0.672 | 0.659 |

Known limits: the training tweets are several years old. The model learns from words, not from knowledge of the world,
so it misreads sarcasm ("great, another delay...") and phrases such as "not bad at all".

### Tried and left out

- **Style features, self-trained word vectors, a small neural network and an SVM:** no better in cross-validation.
- **A sarcasm warning:** a detector trained on 2,862 tweets from TweetEval's irony set. With false alarms held to about
  5% of genuinely positive tweets, it caught only 28% (90 of 319) of the ironic tweets that the model calls positive.
  The bar set beforehand was 30%, and it also flagged "I love this!", so it is not in the app.

## Run with Docker

```bash
docker compose up --build
```

Then open <http://localhost:8501> for the page, or <http://localhost:8000/docs> for the API. Stop it with
`docker compose down`. If the ports are in use, run `API_PORT=8080 UI_PORT=8601 docker compose up`.

## Host on Render

Create a Python web service from this repository with these settings:

| Setting | Value |
|---|---|
| Build command | `pip install -r requirements.txt` |
| Start command | `python -m uvicorn app.api:app --app-dir src --host 0.0.0.0 --port $PORT` |
| Health check path | `/health` |

One service runs the page (`/`) and the API (`/docs`). Each visitor can classify 200 texts a minute.

## Setup without Docker

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

If Python reports `No module named 'sentiment'`, macOS has marked the install file as hidden, and Python 3.13 skips
hidden files. Link the code directly instead:

```bash
ln -s "$PWD/src/sentiment" .venv/lib/python3*/site-packages/sentiment
```

| Task | Command |
|---|---|
| Classify text | `.venv/bin/python -m sentiment.predict "I don't like this"` |
| Start the API and its page (<http://localhost:8000>) | `.venv/bin/python -m uvicorn app.api:app --port 8000` |
| Start the Streamlit page (API must be running) | `.venv/bin/python -m streamlit run app/ui.py` |
| Train and save the model | `.venv/bin/python -m sentiment.train` |
| Score it | `.venv/bin/python -m sentiment.evaluate --split test` |
| Measure what each part adds | `.venv/bin/python -m sentiment.tune` |
| Label recent posts and score the model on them | `.venv/bin/python -m streamlit run app/label.py --server.address localhost` |
| Run the tests | `.venv/bin/python -m pytest` |

The trained model is included in `models/v2/`, so you only need the data below to retrain or score it. Settings are in
`configs/model.yaml`.

## Data

- **TweetEval (sentiment)**, from <https://huggingface.co/datasets/cardiffnlp/tweet_eval>. Save the three files in its
  `sentiment/` folder as `data/raw/tweet_eval/{train,validation,test}.parquet`. The dataset page lists the sentiment
  data as CC BY 3.0; use must also follow Twitter's terms.
- **`dataset.csv`**: positive and negative tweets from the original version of this project.

## Earlier versions

`legacy/` holds the original Flask app and neural network. `Untitled.ipynb` is a later two-class experiment.
