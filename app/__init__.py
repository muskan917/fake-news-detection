import os
import secrets

from flask import Flask, abort, render_template, request, session

from app import db

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _secret_key():
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    path = os.path.join(BASE_DIR, ".secret_key")
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(secrets.token_hex(32))
    with open(path) as f:
        return f.read()


def csrf_token():
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(16)
    return session["csrf"]


def create_app(test_config=None):
    app = Flask(__name__,
                template_folder=os.path.join(BASE_DIR, "templates"),
                static_folder=os.path.join(BASE_DIR, "static"),
                instance_path=os.path.join(BASE_DIR, "instance"))
    app.config.update(
        SECRET_KEY=_secret_key(),
        DATABASE=os.path.join(BASE_DIR, "instance", "fakenews.db"),
        MODEL_PATH=os.path.join(BASE_DIR, "models", "model.joblib"),
        UPLOAD_FOLDER=os.path.join(BASE_DIR, "uploads"),
        MAX_CONTENT_LENGTH=20 * 1024 * 1024,
        MAX_FORM_MEMORY_SIZE=1024 * 1024,
        SESSION_COOKIE_SAMESITE="Lax",
    )
    app.config.update(test_config or {})
    os.makedirs(os.path.dirname(app.config["DATABASE"]), exist_ok=True)
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    app.teardown_appcontext(db.close_db)
    with app.app_context():
        db.init_db()

    @app.before_request
    def csrf_protect():
        if request.method == "POST":
            sent = request.form.get("csrf_token", "")
            if not sent or not secrets.compare_digest(sent, session.get("csrf", "")):
                abort(400)

    app.jinja_env.globals["csrf_token"] = csrf_token

    for code, message in [(400, "Bad request. Refresh the page and try again."),
                          (403, "Access denied."), (404, "Page not found."),
                          (413, "File is too large (limit 20 MB).")]:
        app.register_error_handler(
            code, lambda e, c=code, m=message: (render_template("error.html", code=c, message=m), c))

    from app.routes import bp
    app.register_blueprint(bp)

    @app.cli.command("make-admin")
    def make_admin():
        """Create or promote an administrator."""
        from app.routes import create_admin
        create_admin()

    return app
