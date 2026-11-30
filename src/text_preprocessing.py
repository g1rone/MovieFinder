"""Text preprocessing for the MovieFinder BM25 index and its queries"""

import re
import unicodedata
from functools import lru_cache
from html import unescape
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

_HTML_TAG = re.compile(r"</?[a-z][a-z0-9]*(?:\s+[^<>]*?)?\s*/?>", re.IGNORECASE)
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
_ENGLISH_WORD = re.compile(r"[a-z]+")
_APOSTROPHES = str.maketrans("‘’ʼ", "'''")
_NEGATIVE_FORMS = {
    "n't": ("not",),
    "ain't": ("not",),
    "can't": ("can", "not"),
    "cannot": ("can", "not"),
    "shan't": ("shall", "not"),
    "won't": ("will", "not"),
}
_NOUN_CUES = frozenset(
    "a an the this that these those my your his her its our their".split()
)
_VERB_CUES = frozenset(
    "i you he she it we they to am is are was were be been being "
    "can could may might must shall should will would".split()
)
_LEMMATIZER = WordNetLemmatizer()


def normalize_text(text: str) -> str:
    """Canonicalize search text while keeping its original words and numbers."""
    text = unicodedata.normalize("NFKC", unescape(text))
    text = _HTML_TAG.sub(" ", text).translate(_APOSTROPHES).casefold()
    return " ".join(text.split())


def tokenize_words(text: str) -> list[str]:
    """Split on punctuation and handle English negations and possessives."""
    tokens = []
    for word in _WORD.findall(normalize_text(text)):
        if word in _NEGATIVE_FORMS:
            tokens.extend(_NEGATIVE_FORMS[word])
        elif word.endswith("n't"):
            tokens.extend((word[:-3], "not"))
        elif word.endswith("'s"):
            base = word[:-2]
            tokens.append(base + "s" if base.isdecimal() else base)
        else:
            tokens.append(word)
    return tokens


@lru_cache(maxsize=65_536)
def _wordnet_forms(word: str) -> tuple[str | None, ...]:
    return tuple(_LEMMATIZER.morphy(word, pos) for pos in ("n", "v", "a", "r"))


def _lemma(word: str, previous: str) -> str:
    if not _ENGLISH_WORD.fullmatch(word):
        return word

    noun, verb, adjective, adverb = _wordnet_forms(word)
    if previous in _NOUN_CUES and noun:
        return noun
    if verb and (previous in _VERB_CUES or word.endswith(("ed", "ing"))):
        return verb

    # Prefer a shared dictionary form. Keep genuinely ambiguous terms intact.
    candidates = {form for form in (noun, verb, adjective, adverb) if form}
    return candidates.pop() if len(candidates) == 1 else word


@lru_cache(maxsize=1)
def _english_stop_words() -> frozenset[str]:
    return frozenset(stopwords.words("english")).difference(("no", "nor", "not"))


def lemmatize_words(words: list[str]) -> list[str]:
    """Lemmatize content words with the original preceding word as context."""
    excluded = _english_stop_words()
    previous_words = ["", *words]
    return [
        word if word in excluded else _lemma(word, previous)
        for word, previous in zip(words, previous_words)
    ]


def tokenize(text: str) -> list[str]:
    """Return BM25 terms. Use the same function for documents and queries."""
    lemmas = lemmatize_words(tokenize_words(text))
    excluded = _english_stop_words()
    return [lemma for lemma in lemmas if lemma not in excluded]
