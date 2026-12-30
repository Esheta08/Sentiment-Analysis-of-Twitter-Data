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


# Words (with apostrophes, so "don't" survives) or runs of punctuation such as ":(" and "!!".
_TOKEN = re.compile(r"[\w']+|[^\w\s]+")
_NEGATION = re.compile(r"not|no|never|nothing|nobody|cannot|cant|dont|wont|isnt|didnt|doesnt|.*n't")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(clean(text))


def mark_negation(tokens: list[str], reach: int = 3) -> list[str]:
    """Tag the words after a negation, up to the next punctuation: "not bad" -> "not", "bad_neg"."""
    result, left = [], 0
    for token in tokens:
        if _NEGATION.fullmatch(token):
            result.append(token)
            left = reach
            continue
        if not (token[0].isalnum() or token[0] in "_'"):
            left = 0
        result.append(token + "_neg" if left else token)
        left = max(0, left - 1)
    return result


def words(text: str) -> list[str]:
    return mark_negation(tokenize(text))


def with_pairs(tokens: list[str]) -> list[str]:
    return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]


def word_features(text: str) -> list[str]:
    return with_pairs(words(text))


def plain_word_features(text: str) -> list[str]:
    """Without negation marking; used only to measure how much the marking helps."""
    return with_pairs(tokenize(text))
