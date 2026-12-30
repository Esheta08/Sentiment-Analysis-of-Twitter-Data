"""Text cleaning. It runs inside the saved model, so training and serving always match."""
import html
import re

_UNICODE_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
_URL = re.compile(r"https?://\S+|www\.\S+")
_USER = re.compile(r"@\w+")
_REPEAT = re.compile(r"(.)\1{2,}")
_SPACE = re.compile(r"\s+")


def decode(text: str) -> str:
    """Undo storage artefacts without changing what was written."""
    # TweetEval stores some characters as literal codes, e.g. "don\\u2019t".
    text = _UNICODE_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), text)
    # Rejoin emoji that were stored as two halves; drop any half left on its own.
    text = text.encode("utf-16", "surrogatepass").decode("utf-16", "ignore")
    text = html.unescape(text).replace("\u2019", "'").replace("\u2018", "'")
    return text.replace('\\"', '"')


def clean(text: str) -> str:
    text = decode(text).lower()
    text = _URL.sub(" urltoken ", text)
    text = _USER.sub(" usertoken ", text)
    text = _REPEAT.sub(r"\1\1", text)  # "soooo" -> "soo"
    return _SPACE.sub(" ", text).strip()
