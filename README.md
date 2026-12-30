# Sentiment Analysis of Twitter Data

Labels short English text as **negative**, **neutral** or **positive**. Served by
FastAPI, with a Streamlit page that calls the API.

Two models are available. Choose one with `model:` in `configs/baseline.yaml`, then restart the API:

- `roberta` (default): Twitter-RoBERTa, more accurate, about 500 MB.
- `baseline`: TF-IDF with logistic regression, about 3 MB and much faster.

## Run with Docker

```bash
docker compose up --build
```

Then open <http://localhost:8501> for the page, or <http://localhost:8000/docs> for the API. The first build downloads
Twitter-RoBERTa and PyTorch, so it takes a few minutes. Stop it with `docker compose down`.

- **Ports in use?** Run `API_PORT=8080 UI_PORT=8601 docker compose up`.
- **Change the model:** edit `configs/baseline.yaml`, then run `docker compose restart api`. The baseline has to be
  trained first (see "Use" below), followed by a rebuild.
- The labelling page is not included, because its posts stay on your computer. Run it as shown under "Use".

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

## Data

TweetEval (sentiment), from <https://huggingface.co/datasets/cardiffnlp/tweet_eval>. Save the three files in
its `sentiment/` folder as `data/raw/tweet_eval/{train,validation,test}.parquet`.
The dataset page lists the sentiment data as CC BY 3.0; use must also follow Twitter's terms.

## Model files

Twitter-RoBERTa is <https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest> (revision `3216a57`,
CC BY 4.0). Save its `config.json`, `merges.txt`, `vocab.json`, `special_tokens_map.json` and `pytorch_model.bin` in
`models/pretrained/twitter-roberta/`. The baseline is made by the train command below.

## Use

Each command runs from the project folder.

| Task | Command |
|---|---|
| Compare settings (validation split only) | `.venv/bin/python -m sentiment.tune` |
| Train and save the baseline | `.venv/bin/python -m sentiment.train` |
| Score the baseline | `.venv/bin/python -m sentiment.evaluate --split test` |
| Classify text | `.venv/bin/python -m sentiment.predict "I don't like this"` |
| Start the API (docs at `/docs`) | `.venv/bin/python -m uvicorn app.api:app --port 8000` |
| Start the page (API must be running) | `.venv/bin/python -m streamlit run app/ui.py` |
| Label recent posts and score both models | `.venv/bin/python -m streamlit run app/label.py --server.address localhost` |
| Run the tests | `.venv/bin/python -m pytest` |

Settings are in `configs/baseline.yaml`. The model, its metrics and its most confident mistakes are saved in
`models/v1/`. Choose settings with the validation split and keep the test split for final scores.

## Baseline results (v1)

| Split | Macro recall | Macro F1 | Accuracy |
|---|---|---|---|
| Validation (2,000) | 0.693 | 0.676 | 0.698 |
| Test (12,284) | 0.634 | 0.623 | 0.625 |

Always answering "neutral" would score 0.483 accuracy on the test split.

## Twitter-RoBERTa comparison

Test split, same 12,284 tweets.

| Model | Macro recall | Macro F1 | Accuracy | One text (median) |
|---|---|---|---|---|
| Baseline v1 | 0.634 | 0.623 | 0.625 | about 1 ms |
| Twitter-RoBERTa | 0.735 | 0.724 | 0.722 | about 10 ms GPU, 42 ms CPU |

To repeat it, run `.venv/bin/python -m sentiment.compare --split test`.

Known limits: the tweets are several years old, and the baseline misreads sarcasm and phrases such as
"not bad at all". 

## Earlier versions

`legacy/` holds the original Flask app and neural network. `Untitled.ipynb` is a later two-class experiment. Both used
`dataset.csv`, which the current models do not.
