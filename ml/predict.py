"""Prediction (Algorithm 1, DFD process 4.0)."""
import os

import joblib

from ml.preprocess import clean_text

_cache = {}


class ModelNotTrained(Exception):
    pass


def load_model(path):
    if not os.path.exists(path):
        raise ModelNotTrained()
    mtime = os.path.getmtime(path)
    if _cache.get(path, (None, None))[0] != mtime:
        _cache[path] = (mtime, joblib.load(path))
    return _cache[path][1]


def predict(text, model_path):
    model = load_model(model_path)
    cleaned = clean_text(text)
    # If no word is known to the model, any score would be meaningless.
    if not cleaned or model.named_steps["tfidf"].transform([cleaned]).nnz == 0:
        raise ValueError("Not enough recognisable English words to analyse this text.")
    p_fake = float(model.predict_proba([cleaned])[0][list(model.classes_).index(1)])
    if p_fake >= 0.5:
        return "FAKE", round(p_fake * 100, 2)
    return "REAL", round((1 - p_fake) * 100, 2)
