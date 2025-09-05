import re
import html
from typing import Iterable, List, Optional

import pandas as pd
from tqdm import tqdm

# Optional deps (only used in Rich mode)
try:
    import spacy
    from spacy.lang.en.stop_words import STOP_WORDS as SPACY_STOP_WORDS
except Exception:
    spacy = None
try:
    import emoji
except Exception:
    emoji = None
try:
    import contractions
except Exception:
    contractions = None


# -----------------------------
# Helpers (dependency-light)
# -----------------------------
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
NUM_RE = re.compile(r"\b\d+(?:[\.,]\d+)?\b")
MULTI_SPACE_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"[^\w\s]")  # remove punctuation except underscores
HTML_TAG_RE = re.compile(r"<.*?>")

# Basic english stopwords (fallback if spaCy not installed)
FALLBACK_STOPWORDS = {
    "a","an","the","and","or","but","if","while","of","at","by","for","with","about","against",
    "between","into","through","during","before","after","above","below","to","from","up","down",
    "in","out","on","off","over","under","again","further","then","once","here","there","when",
    "where","why","how","all","any","both","each","few","more","most","other","some","such","no",
    "nor","not","only","own","same","so","than","too","very","can","will","just","don","should",
    "now","is","am","are","was","were","be","been","being","do","does","did","doing","have","has",
    "had","having","i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "yourself","yourselves","he","him","his","himself","she","her","hers","herself","it","its",
    "itself","they","them","their","theirs","themselves","what","which","who","whom","this","that",
    "these","those"
}

def safe_demojize(text: str) -> str:
    if emoji is None:
        return text
    return emoji.demojize(text, language="en")

def expand_contractions(text: str) -> str:
    if contractions is None:
        return text
    return contractions.fix(text)

def strip_html(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(HTML_TAG_RE, " ", text)
    return text

def normalize_text_basic(text: str) -> str:
    """Fast, regex-based normalization."""
    text = text.lower()
    text = strip_html(text)
    text = re.sub(URL_RE, " ", text)
    text = re.sub(EMAIL_RE, " ", text)
    text = re.sub(NUM_RE, " ", text)          # remove numbers (optional)
    text = re.sub(r"[_]", " ", text)          # convert underscores to spaces
    text = re.sub(PUNCT_RE, " ", text)        # drop punctuation
    text = re.sub(MULTI_SPACE_RE, " ", text).strip()
    return text

def remove_stopwords(tokens: List[str], custom_stopwords: Optional[set]=None) -> List[str]:
    sw = custom_stopwords or FALLBACK_STOPWORDS
    return [t for t in tokens if t not in sw and len(t) > 1]

# -----------------------------
# Fast Mode (no spaCy)
# -----------------------------
def clean_text_fast(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = safe_demojize(text)           # ":thumbs_up:" etc.
    text = expand_contractions(text)     # "don't" -> "do not"
    text = normalize_text_basic(text)
    tokens = text.split()
    tokens = remove_stopwords(tokens)
    return " ".join(tokens)

# -----------------------------
# Rich Mode (spaCy lemmatization)
# -----------------------------
class SpacyCleaner:
    def __init__(self, model: str = "en_core_web_sm", disable: Optional[Iterable[str]] = None,
                 keep_negations: bool = True, extra_stopwords: Optional[Iterable[str]] = None):
        if spacy is None:
            raise ImportError("spaCy not installed. Run `pip install spacy` and download a model.")
        disable = disable or ["parser","ner","textcat"]
        self.nlp = spacy.load(model, disable=list(disable))
        self.keep_negations = keep_negations
        # assemble stopwords
        self.stopwords = set(SPACY_STOP_WORDS)
        if extra_stopwords:
            self.stopwords |= set(extra_stopwords)
        # optionally keep 'not', 'no', "n't" to preserve sentiment cues
        if keep_negations:
            self.stopwords -= {"no","not","n't","never"}

    def __call__(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        text = safe_demojize(text)
        text = expand_contractions(text)
        text = normalize_text_basic(text)
        doc = self.nlp(text)
        lemmas = []
        for tok in doc:
            if tok.is_space or tok.is_punct:
                continue
            lemma = tok.lemma_.lower().strip()
            if not lemma or lemma in self.stopwords:
                continue
            # keep alphabetic tokens only (optional; relax if needed)
            if not lemma.isalpha():
                continue
            lemmas.append(lemma)
        return " ".join(lemmas)


# -----------------------------
# Batch apply to a DataFrame
# -----------------------------
def apply_cleaning(
    df: pd.DataFrame,
    text_col: str = "review",
    out_col: str = "clean_text",
    mode: str = "rich",  # "fast" or "rich"
    spacy_model: str = "en_core_web_sm",
    sample: Optional[int] = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """
    Cleans the text column and returns a new DataFrame with `out_col`.
    - mode="fast": regex + simple stopwords (no lemmatization)
      mode="rich": spaCy lemmatization (better quality)
    - sample: if set, takes a random sample of rows (useful for prototyping)
    """
    work_df = df
    if sample is not None and sample < len(df):
        work_df = df.sample(sample, random_state=42).copy()

    if mode == "fast":
        cleaner = clean_text_fast
    elif mode == "rich":
        cleaner = SpacyCleaner(model=spacy_model)
    else:
        raise ValueError("mode must be 'fast' or 'rich'")

    iterator = work_df[text_col].fillna("").astype(str)
    if show_progress:
        iterator = tqdm(iterator, desc=f"Cleaning ({mode})", unit="rows")

    work_df[out_col] = [cleaner(x) for x in iterator]
    return work_df
