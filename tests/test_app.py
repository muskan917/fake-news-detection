"""Test cases T1-T12 of the synopsis."""
import io
import os

import pytest

from app import create_app
from app.db import get_db
from ml.preprocess import clean_text
from ml.train import train

DEMO = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "demo_dataset.csv")
NEWS = "SHOCKING!!! The health ministry secretly BANS vaccination, share now!"


@pytest.fixture
def app(tmp_path):
    return create_app({"TESTING": True, "DATABASE": str(tmp_path / "t.db"),
                       "MODEL_PATH": str(tmp_path / "model.joblib"),
                       "UPLOAD_FOLDER": str(tmp_path / "up")})


@pytest.fixture
def client(app):
    return app.test_client()


def post(client, url, data=None, **kw):
    client.get("/login")
    with client.session_transaction() as s:
        token = s.get("csrf")
    if not token:
        with client.session_transaction() as s:
            token = s["csrf"] = "test-token"
    return client.post(url, data={**(data or {}), "csrf_token": token}, **kw)


def signup(client, name="ravi", password="secret123"):
    return post(client, "/register", {"username": name, "email": f"{name}@example.com",
                                      "password": password}, follow_redirects=True)


def login(client, name="ravi"):
    return post(client, "/login", {"username": name, "password": "secret123"})


def rows(app, table):
    with app.app_context():
        return get_db().execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def make_admin(app):
    with app.app_context():
        get_db().execute("UPDATE Users SET is_admin=1")
        get_db().commit()


def upload(client, content):
    return post(client, "/admin/train", {"dataset": (io.BytesIO(content), "d.csv")},
                content_type="multipart/form-data", follow_redirects=True)


def test_t1_clean_text():
    out = clean_text("Visit http://x.com NOW!!! 100%")
    assert "http" not in out and "100" not in out and "!" not in out and out == out.lower()


def test_t2_short_password(app, client):
    assert b"at least 6" in signup(client, password="abc").data
    assert rows(app, "Users") == 0


def test_t3_duplicate_user(app, client):
    signup(client)
    assert b"already exists" in signup(client).data


def test_t4_short_news(app, client):
    signup(client)
    login(client)
    assert b"Enter between" in post(client, "/check", {"news_text": "too short"}).data
    assert rows(app, "News_Checks") == 0


def test_t5_prediction(app, client):
    train(DEMO, app.config["MODEL_PATH"])
    signup(client)
    login(client)
    assert b"Confidence" in post(client, "/check", {"news_text": NEWS}).data
    assert rows(app, "News_Checks") == rows(app, "Predictions") == 1


def test_t6_no_model(client):
    signup(client)
    login(client)
    assert b"train the model" in post(client, "/check", {"news_text": NEWS}).data


def test_t7_admin_train(app, client):
    signup(client)
    make_admin(app)
    login(client)
    with open(DEMO, "rb") as f:
        assert b"Training complete" in upload(client, f.read()).data
    assert rows(app, "Model_Versions") == 1 and os.path.exists(app.config["MODEL_PATH"])


def test_t8_bad_csv(app, client):
    signup(client)
    make_admin(app)
    login(client)
    assert b"Training failed" in upload(client, b"title,label\na,FAKE\n").data
    assert rows(app, "Model_Versions") == 0


def test_t9_admin_forbidden(client):
    signup(client)
    login(client)
    assert client.get("/admin").status_code == 403


def test_t10_missing_csrf(client):
    assert client.post("/login", data={"username": "a", "password": "b"}).status_code == 400


def test_t11_full_flow(app, client):
    train(DEMO, app.config["MODEL_PATH"])
    signup(client)
    login(client)
    post(client, "/check", {"news_text": NEWS})
    post(client, "/feedback/1", {"is_correct": "1", "comment": "ok"})
    assert b"vaccination" in client.get("/history").data
    assert rows(app, "Feedback") == 1
    post(client, "/logout")
    assert client.get("/history").status_code == 302


def test_t12_metrics(tmp_path):
    best, results = train(DEMO, str(tmp_path / "m.joblib"))
    assert len(results) == 3 and 0 <= best["f1"] <= 1 and len(best["confusion"]) == 2
