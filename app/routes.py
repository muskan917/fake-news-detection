"""Web routes (DFD processes 1.0, 2.0, 5.0 and 6.0)."""
import functools
import getpass
import os
import re
import sqlite3
import uuid

from flask import (Blueprint, abort, current_app, flash, g, redirect,
                   render_template, request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from app.db import get_db, save_model_version
from ml.predict import ModelNotTrained, predict
from ml.train import train

bp = Blueprint("main", __name__)
MIN_TEXT, MAX_TEXT = 20, 50000


@bp.before_app_request
def load_user():
    uid = session.get("user_id")
    g.user = get_db().execute("SELECT * FROM Users WHERE id=?", (uid,)).fetchone() if uid else None


def login_required(view):
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if g.user is None:
            return redirect(url_for("main.login"))
        return view(*args, **kwargs)
    return wrapped


def admin_required(view):
    @functools.wraps(view)
    @login_required
    def wrapped(*args, **kwargs):
        if not g.user["is_admin"]:
            abort(403)
        return view(*args, **kwargs)
    return wrapped


def validate_user(username, email, password):
    if not re.fullmatch(r"\w{3,30}", username):
        return "Username must be 3-30 letters, digits or underscores."
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return "Enter a valid e-mail address."
    if len(password) < 6:
        return "Password must be at least 6 characters."
    return None


def create_admin():
    username = input("Admin username: ").strip()
    db = get_db()
    if db.execute("SELECT 1 FROM Users WHERE username=?", (username,)).fetchone():
        db.execute("UPDATE Users SET is_admin=1 WHERE username=?", (username,))
    else:
        email = input("E-mail: ").strip().lower()
        password = getpass.getpass("Password: ")
        error = validate_user(username, email, password)
        if error:
            print(error)
            return
        db.execute("INSERT INTO Users (username, email, password_hash, is_admin) VALUES (?,?,?,1)",
                   (username, email, generate_password_hash(password)))
    db.commit()
    print(username, "is now an administrator.")


@bp.route("/")
def index():
    return redirect(url_for("main.check" if g.user else "main.login"))


@bp.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        error = validate_user(username, email, password)
        if not error:
            try:
                db = get_db()
                db.execute("INSERT INTO Users (username, email, password_hash) VALUES (?,?,?)",
                           (username, email, generate_password_hash(password)))
                db.commit()
                flash("Registration successful. Please log in.", "ok")
                return redirect(url_for("main.login"))
            except sqlite3.IntegrityError:
                error = "Username or e-mail already exists."
        flash(error, "error")
    return render_template("register.html")


@bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = get_db().execute("SELECT * FROM Users WHERE username=?",
                                (request.form.get("username", "").strip(),)).fetchone()
        if user and check_password_hash(user["password_hash"], request.form.get("password", "")):
            session.clear()
            session["user_id"] = user["id"]
            return redirect(url_for("main.check"))
        flash("Invalid username or password.", "error")
    return render_template("login.html")


@bp.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("main.login"))


@bp.route("/check", methods=["GET", "POST"])
@login_required
def check():
    result, text = None, ""
    if request.method == "POST":
        text = request.form.get("news_text", "").strip()
        if not MIN_TEXT <= len(text) <= MAX_TEXT:
            flash(f"Enter between {MIN_TEXT} and {MAX_TEXT} characters.", "error")
        else:
            try:
                label, confidence = predict(text, current_app.config["MODEL_PATH"])
            except ModelNotTrained:
                flash("No model yet. Please ask the administrator to train the model.", "error")
            except ValueError as e:
                flash(str(e), "error")
            else:
                db = get_db()
                version = db.execute("SELECT MAX(id) FROM Model_Versions").fetchone()[0]
                check_id = db.execute("INSERT INTO News_Checks (user_id, news_text) VALUES (?,?)",
                                      (g.user["id"], text)).lastrowid
                db.execute("INSERT INTO Predictions (check_id, label, confidence, model_version_id) "
                           "VALUES (?,?,?,?)", (check_id, label, confidence, version))
                db.commit()
                result = {"label": label, "confidence": confidence}
    return render_template("check.html", result=result, text=text)


@bp.route("/history")
@login_required
def history():
    rows = get_db().execute(
        "SELECT c.id, c.news_text, c.created_at, p.label, p.confidence, f.is_correct, f.comment "
        "FROM News_Checks c JOIN Predictions p ON p.check_id=c.id "
        "LEFT JOIN Feedback f ON f.check_id=c.id WHERE c.user_id=? ORDER BY c.id DESC",
        (g.user["id"],)).fetchall()
    return render_template("history.html", rows=rows)


@bp.route("/feedback/<int:check_id>", methods=["POST"])
@login_required
def feedback(check_id):
    db = get_db()
    if not db.execute("SELECT 1 FROM News_Checks WHERE id=? AND user_id=?",
                      (check_id, g.user["id"])).fetchone():
        abort(404)
    is_correct = request.form.get("is_correct")
    if is_correct not in ("0", "1"):
        abort(400)
    db.execute("DELETE FROM Feedback WHERE check_id=?", (check_id,))
    db.execute("INSERT INTO Feedback (check_id, user_id, is_correct, comment) VALUES (?,?,?,?)",
               (check_id, g.user["id"], int(is_correct), request.form.get("comment", "")[:500]))
    db.commit()
    flash("Feedback saved.", "ok")
    return redirect(url_for("main.history"))


@bp.route("/admin")
@admin_required
def admin():
    db = get_db()

    def count(sql):
        return db.execute(sql).fetchone()[0]

    stats = {
        "Users": count("SELECT COUNT(*) FROM Users"),
        "Checks": count("SELECT COUNT(*) FROM News_Checks"),
        "Predicted FAKE": count("SELECT COUNT(*) FROM Predictions WHERE label='FAKE'"),
        "Predicted REAL": count("SELECT COUNT(*) FROM Predictions WHERE label='REAL'"),
        "Marked wrong": count("SELECT COUNT(*) FROM Feedback WHERE is_correct=0"),
    }
    versions = db.execute("SELECT * FROM Model_Versions ORDER BY id DESC").fetchall()
    return render_template("admin.html", stats=stats, versions=versions,
                           comparison=session.pop("comparison", None))


@bp.route("/admin/train", methods=["POST"])
@admin_required
def admin_train():
    file = request.files.get("dataset")
    if not file or not file.filename.lower().endswith(".csv"):
        flash("Please choose a .csv file.", "error")
        return redirect(url_for("main.admin"))
    path = os.path.join(current_app.config["UPLOAD_FOLDER"], uuid.uuid4().hex + ".csv")
    file.save(path)
    try:
        best, results = train(path, current_app.config["MODEL_PATH"])
    except Exception as e:  # bad file: report it and keep the old model
        flash(f"Training failed: {e}", "error")
    else:
        save_model_version(best)
        session["comparison"] = results
        flash(f"Training complete. Best model: {best['model_name']}", "ok")
    finally:
        os.remove(path)
    return redirect(url_for("main.admin"))
