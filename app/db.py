"""SQLite database (schema of section 3.2)."""
import sqlite3

from flask import current_app, g

SCHEMA = """
CREATE TABLE IF NOT EXISTS Users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    is_admin INTEGER NOT NULL DEFAULT 0 CHECK (is_admin IN (0,1)),
    created_at TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS News_Checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES Users(id),
    news_text TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS Model_Versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    rows_used INTEGER NOT NULL,
    accuracy REAL NOT NULL,
    precision_s REAL NOT NULL,
    recall_s REAL NOT NULL,
    f1 REAL NOT NULL,
    trained_at TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS Predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    check_id INTEGER NOT NULL UNIQUE REFERENCES News_Checks(id),
    label TEXT NOT NULL CHECK (label IN ('FAKE','REAL')),
    confidence REAL NOT NULL,
    model_version_id INTEGER REFERENCES Model_Versions(id)
);
CREATE TABLE IF NOT EXISTS Feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    check_id INTEGER NOT NULL REFERENCES News_Checks(id),
    user_id INTEGER NOT NULL REFERENCES Users(id),
    is_correct INTEGER NOT NULL CHECK (is_correct IN (0,1)),
    comment TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);
"""


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(current_app.config["DATABASE"])
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


def close_db(_error=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    get_db().executescript(SCHEMA)


def save_model_version(m):
    db = get_db()
    db.execute(
        "INSERT INTO Model_Versions (model_name, rows_used, accuracy, precision_s, recall_s, f1) "
        "VALUES (:model_name, :rows_used, :accuracy, :precision_s, :recall_s, :f1)", m)
    db.commit()
