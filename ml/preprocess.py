"""Text cleaning (DFD process 3.0)."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"(https?://\S+|www\.\S+)", " ", text)   # URLs
    text = re.sub(r"[^a-z\s]", " ", text)                  # digits, punctuation, symbols
    words = [w for w in text.split() if len(w) >= 3 and w not in ENGLISH_STOP_WORDS]
    return " ".join(words)
