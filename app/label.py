"""Run with: streamlit run app/label.py --server.address localhost"""
import io
import os
from dataclasses import replace

import pandas as pd
import streamlit as st

from sentiment import LABELS
from sentiment.config import load_config
from sentiment.labelling import DB_PATH, MAX_CHARS, LabelStore, accuracy_interval, score_models
from sentiment.predict import load_predictor

NAMES = {"baseline": "Baseline", "roberta": "Twitter-RoBERTa"}

st.set_page_config(page_title="Label recent posts")
store = LabelStore(os.environ.get("SENTIMENT_LABELS_DB", DB_PATH))


@st.cache_resource(show_spinner="Loading both models...")
def predictors():
    return {name: load_predictor(replace(load_config(), model=name)) for name in NAMES}


def read_upload(upload) -> list[str]:
    content = upload.getvalue().decode("utf-8-sig")
    if upload.name.lower().endswith(".txt"):
        return content.splitlines()
    table = pd.read_csv(io.StringIO(content), dtype=str, keep_default_na=False)
    columns = list(table.columns)
    default = next((i for i, c in enumerate(columns) if c.strip().lower() == "text"), 0)
    return table[st.selectbox("Column that holds the post", columns, index=default)].tolist()


def save_posts(texts) -> None:
    result = store.add(texts)
    message = f"Added {result['added']} posts."
    if result["repeated"]:
        message += f" Ignored {result['repeated']} already in the list."
    if result["too_long"]:
        message += f" Ignored {result['too_long']} longer than {MAX_CHARS} characters."
    st.session_state.added = message


def save_pasted() -> None:
    save_posts(st.session_state.pasted.splitlines())
    st.session_state.pasted = ""


def add_page() -> None:
    st.write("Posts are saved only on this computer. Choose them without looking for easy or hard ones.")
    st.text_area("Paste posts, one per line", key="pasted", height=200)
    st.button("Add pasted posts", on_click=save_pasted)
    upload = st.file_uploader("Or upload a CSV, or a TXT file with one post per line", type=["csv", "txt"])
    if upload:
        try:
            texts = read_upload(upload)
        except (UnicodeDecodeError, ValueError) as error:
            st.error(f"Could not read this file. Save it as UTF-8 CSV or TXT and try again. ({error})")
        else:
            st.button(f"Add {len(texts)} rows from {upload.name}", on_click=save_posts, args=(texts,))
    if message := st.session_state.pop("added", None):
        st.success(message)


def label_page() -> None:
    counts = store.counts()
    if not counts["total"]:
        st.info("Add some posts first.")
        return
    done = counts["total"] - counts["remaining"]
    st.progress(done / counts["total"],
                text=f"{counts['labelled']} labelled, {counts['skipped']} skipped, {counts['remaining']} left")
    post = store.next_post()
    if post:
        post_id, text = post
        with st.container(border=True):
            st.text(text)  # plain text, so "#topic" is not shown as a heading
        st.write("What feeling does the writer express?")
        choices = [(name.capitalize(), i, str(i + 1)) for i, name in enumerate(LABELS)] + [("Skip", None, "s")]
        for column, (title, value, key) in zip(st.columns(4), choices):
            column.button(title, key=f"choice_{title}", shortcut=key, width="stretch",
                          on_click=store.answer, args=(post_id, value))
        st.caption("Neutral means no clear feeling, such as news or a plain question. "
                   "Skip posts that are not in English or that you cannot judge.")
    else:
        st.success("Every post is done. Open Results to score the models.")
    st.button("Undo last answer", shortcut="u", on_click=store.undo, disabled=done == 0)


def results_page() -> None:
    df = store.labelled()
    if df.empty:
        st.info("Label some posts first.")
        return
    per_label = {name: int((df["label"] == i).sum()) for i, name in enumerate(LABELS)}
    st.write(f"{len(df)} labelled posts: " + ", ".join(f"{n} {name}" for name, n in per_label.items()))
    if len(df) < 100:
        st.warning("With fewer than 100 posts, these numbers are only a rough guide.")
    st.download_button("Download labels as CSV",
                       df.assign(label=df["label"].map(dict(enumerate(LABELS)))).to_csv(index=False),
                       "recent_labels.csv", "text/csv")
    if not st.button("Score both models", type="primary"):
        st.caption("Finish labelling first, so the models' answers do not influence yours.")
        return
    models = predictors()
    results, answers = score_models(df, models)
    complete = all(per_label.values())
    rows = []
    for name, result in results.items():
        low, high = accuracy_interval(result["accuracy"], len(df))
        old = models[name].metrics
        rows.append({
            "Model": NAMES[name],
            "Accuracy": f"{result['accuracy']:.1%}",
            "Likely range": f"{low:.0%} to {high:.0%}",
            "Macro recall": f"{result['macro_recall']:.1%}" if complete else "needs all 3 labels",
            "TweetEval accuracy": f"{old['accuracy']:.1%}" if old else "not available",
            "TweetEval macro recall": f"{old['macro_recall']:.1%}" if old else "not available",
        })
    st.table(pd.DataFrame(rows).set_index("Model"))
    st.caption("Compare macro recall with TweetEval: accuracy also depends on how many posts of each kind you chose.")
    wrong = answers[answers["roberta"] != answers["label"]]
    st.subheader(f"Twitter-RoBERTa disagreed with you on {len(wrong)} of {len(df)} posts")
    if not wrong.empty:
        st.dataframe(wrong.rename(columns={"text": "Post", "label": "Your label", **NAMES}), hide_index=True)


st.title("Label recent posts")
page = st.segmented_control("Step", ["Add posts", "Label", "Results"], default="Add posts",
                            required=True, label_visibility="collapsed", key="page")
{"Add posts": add_page, "Label": label_page, "Results": results_page}[page]()
