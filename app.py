import csv
import io
import math
import os
import secrets
import sqlite3
from collections.abc import Callable, Mapping
from datetime import date, datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Protocol, cast

import joblib
import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import wavfile
from sklearn.pipeline import Pipeline
from flask import (
    Flask,
    abort,
    current_app,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename
from werkzeug.wrappers import Response


PROJECT_ROOT: Path = Path(__file__).resolve().parent
VOICE_FEATURES: list[str] = [
    "MDVP:Fo(Hz)",
    "MDVP:Fhi(Hz)",
    "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)",
    "MDVP:Jitter(Abs)",
    "MDVP:RAP",
    "MDVP:PPQ",
    "Jitter:DDP",
    "MDVP:Shimmer",
    "MDVP:Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "MDVP:APQ",
    "Shimmer:DDA",
    "NHR",
    "HNR",
    "RPDE",
    "DFA",
    "spread1",
    "spread2",
    "D2",
    "PPE",
]
VOICE_MODEL_FEATURES: list[str] = [
    "MDVP:Fo(Hz)",
    "MDVP:Jitter(%)",
    "MDVP:Shimmer",
]
SAMPLE_FEATURE_VALUES: dict[str, list[float]] = {
    "healthy": [
        203.184, 211.526, 196.16, 0.00178, 0.000009, 0.00094, 0.00106, 0.00283,
        0.00958, 0.085, 0.00468, 0.0061, 0.00726, 0.01403, 0.00065, 33.047,
        0.340068, 0.741899, -7.964984, 0.163519, 1.423287, 0.044539,
    ],
    "parkinsons": [
        192.818, 224.429, 168.793, 0.03107, 0.00016, 0.018, 0.01958, 0.05401,
        0.11908, 1.302, 0.05647, 0.0794, 0.13778, 0.16942, 0.21713, 8.441,
        0.625866, 0.76832, -2.434031, 0.450493, 3.079221, 0.527367,
    ],
}


def extract_voice_metrics(wav_bytes: bytes) -> dict[str, float]:
    try:
        sample_rate, raw_audio = wavfile.read(io.BytesIO(wav_bytes))
    except (EOFError, OSError, ValueError) as error:
        raise ValueError("The uploaded file is not a readable WAV recording.") from error

    sample_rate = int(sample_rate)
    if sample_rate < 8000 or sample_rate > 192000:
        raise ValueError("Use a WAV recording sampled between 8 kHz and 192 kHz.")

    samples = np.asarray(raw_audio)
    if samples.ndim not in (1, 2) or samples.size == 0:
        raise ValueError("The WAV recording must contain mono or stereo audio.")
    if np.issubdtype(samples.dtype, np.integer):
        sample_limits = np.iinfo(samples.dtype)
        if np.issubdtype(samples.dtype, np.unsignedinteger):
            midpoint = (sample_limits.max + 1) / 2
            audio = (samples.astype(np.float64) - midpoint) / midpoint
        else:
            scale = max(abs(sample_limits.min), sample_limits.max)
            audio = samples.astype(np.float64) / scale
    elif np.issubdtype(samples.dtype, np.floating):
        audio = samples.astype(np.float64)
    else:
        raise ValueError("The WAV file must use integer or floating-point PCM audio.")

    if not np.isfinite(audio).all():
        raise ValueError("The WAV recording contains invalid sample values.")
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    duration_seconds = float(audio.size / sample_rate)
    if duration_seconds < 1.0 or duration_seconds > 25.0:
        raise ValueError("Use a clear voice recording between 1 and 25 seconds.")

    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-8:
        raise ValueError("The WAV recording is silent.")
    audio /= peak

    analysis_rate = 16000
    divisor = math.gcd(sample_rate, analysis_rate)
    audio = signal.resample_poly(
        audio,
        analysis_rate // divisor,
        sample_rate // divisor,
    )
    bandpass = signal.butter(
        4, (60, 500), btype="bandpass", fs=analysis_rate, output="sos"
    )
    filtered_audio = signal.sosfiltfilt(bandpass, audio)

    frame_size = int(0.04 * analysis_rate)
    hop_size = int(0.02 * analysis_rate)
    window = np.hanning(frame_size)
    minimum_lag = int(analysis_rate / 500)
    maximum_lag = min(frame_size - 2, int(analysis_rate / 60))
    global_rms = float(np.sqrt(np.mean(filtered_audio**2)))
    pitches: list[float] = []
    for start in range(0, filtered_audio.size - frame_size + 1, hop_size):
        frame = filtered_audio[start : start + frame_size]
        frame = (frame - np.mean(frame)) * window
        if float(np.sqrt(np.mean(frame**2))) < global_rms * 0.08:
            continue
        autocorrelation = signal.correlate(
            frame, frame, mode="full", method="fft"
        )[frame_size - 1 :]
        if autocorrelation[0] <= 1e-12:
            continue
        autocorrelation /= autocorrelation[0]
        pitch_window = autocorrelation[minimum_lag : maximum_lag + 1]
        local_peaks, _ = signal.find_peaks(pitch_window)
        peak_index = (
            int(local_peaks[np.argmax(pitch_window[local_peaks])])
            if local_peaks.size
            else int(np.argmax(pitch_window))
        )
        if pitch_window[peak_index] < 0.25:
            continue
        lag = float(minimum_lag + peak_index)
        if 0 < peak_index < pitch_window.size - 1:
            left, center, right = pitch_window[
                peak_index - 1 : peak_index + 2
            ]
            denominator = float(left - 2 * center + right)
            if abs(denominator) > 1e-12:
                lag += 0.5 * float(left - right) / denominator
        pitches.append(analysis_rate / lag)

    if len(pitches) < 5:
        raise ValueError(
            "Could not detect enough voiced audio. Try a clear, sustained voice sample."
        )

    mean_pitch = float(np.mean(pitches))
    expected_period = analysis_rate / mean_pitch
    cycle_peaks, _ = signal.find_peaks(
        filtered_audio,
        distance=minimum_lag,
        prominence=max(float(np.std(filtered_audio)) * 0.03, 1e-8),
    )
    peak_locations = cycle_peaks.astype(np.float64)
    for index, peak in enumerate(cycle_peaks):
        if peak == 0 or peak >= filtered_audio.size - 1:
            continue
        left, center, right = filtered_audio[peak - 1 : peak + 2]
        denominator = float(left - 2 * center + right)
        if abs(denominator) > 1e-12:
            peak_locations[index] += 0.5 * float(left - right) / denominator
    cycle_intervals = np.diff(peak_locations)
    valid_cycles = np.flatnonzero(
        (cycle_intervals >= expected_period * 0.65)
        & (cycle_intervals <= expected_period * 1.35)
    )
    periods = cycle_intervals[valid_cycles].astype(np.float64) / analysis_rate
    cycle_amplitudes = np.asarray(
        [
            np.ptp(filtered_audio[cycle_peaks[index] : cycle_peaks[index + 1]])
            for index in valid_cycles
        ],
        dtype=np.float64,
    )
    if periods.size < 3 or cycle_amplitudes.size < 3:
        raise ValueError(
            "Could not estimate stable voice cycles. Try a clearer sustained recording."
        )

    jitter_ratio = float(np.mean(np.abs(np.diff(periods))) / np.mean(periods))
    shimmer_ratio = float(
        np.mean(np.abs(np.diff(cycle_amplitudes))) / np.mean(cycle_amplitudes)
    )
    if not np.isfinite([mean_pitch, jitter_ratio, shimmer_ratio]).all():
        raise ValueError("Could not calculate reliable voice metrics from this WAV.")

    return {
        "mean_pitch_hz": mean_pitch,
        "min_pitch_hz": float(np.min(pitches)),
        "max_pitch_hz": float(np.max(pitches)),
        "jitter_ratio": jitter_ratio,
        "shimmer_ratio": shimmer_ratio,
        "duration_seconds": duration_seconds,
    }


def json_error_response(message: str, status_code: int) -> Response:
    response = jsonify(error=message)
    response.status_code = status_code
    return response


class _VoicePredictionModel(Protocol):
    classes_: object

    def predict(self, features: pd.DataFrame) -> object: ...

    def predict_proba(self, features: pd.DataFrame) -> object: ...


def create_app(test_config: Mapping[str, object] | None = None) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.from_mapping(
        SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
        DATABASE=str(Path(app.instance_path) / "parkinsoncare.sqlite3"),
        MODEL_PATH=str(PROJECT_ROOT / "model" / "parkinson_model.pkl"),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("APP_ENV") == "production",
        MAX_CONTENT_LENGTH=1024 * 1024,
    )
    if test_config:
        app.config.from_mapping(test_config)
    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    app.teardown_appcontext(close_db)

    with app.app_context():
        init_db()

    @app.before_request
    def protect_forms() -> None:
        if request.method == "POST":
            expected = session.get("csrf_token", "")
            supplied = request.form.get("csrf_token", "")
            if not expected or not supplied or not secrets.compare_digest(
                expected, supplied
            ):
                abort(400, description="Form expired. Reload the page and try again.")

    @app.context_processor
    def template_context() -> dict[str, object]:
        user_id = session.get("user_id")
        user = None
        if user_id:
            user = get_db().execute(
                "SELECT id, name, email FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            if user is None:
                session.clear()
        if "csrf_token" not in session:
            session["csrf_token"] = secrets.token_urlsafe(32)
        return {
            "current_user": user,
            "csrf_token": session["csrf_token"],
            "sample_feature_values": SAMPLE_FEATURE_VALUES,
        }

    @app.route("/")
    def home() -> str:
        return render_template("index.html")

    @app.route("/register", methods=("GET", "POST"))
    def register() -> Response | str:
        if request.method == "POST":
            name = request.form.get("name", "").strip()
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            error = None
            if not name or len(name) > 80:
                error = "Enter a name between 1 and 80 characters."
            elif "@" not in email or len(email) > 254:
                error = "Enter a valid email address."
            elif len(password) < 10:
                error = "Use a password with at least 10 characters."
            if error is None:
                try:
                    get_db().execute(
                        "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
                        (name, email, generate_password_hash(password)),
                    )
                    get_db().commit()
                except sqlite3.IntegrityError:
                    error = "An account with that email already exists."
                else:
                    user = get_db().execute(
                        "SELECT id FROM users WHERE email = ?", (email,)
                    ).fetchone()
                    session.clear()
                    session["user_id"] = user["id"]
                    flash("Your account is ready. This demo is for educational use only.")
                    return redirect(url_for("dashboard"))
            flash(error, "error")
        return render_template("auth.html", mode="register")

    @app.route("/login", methods=("GET", "POST"))
    def login() -> Response | str:
        if request.method == "POST":
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            user = get_db().execute(
                "SELECT id, password_hash FROM users WHERE email = ?", (email,)
            ).fetchone()
            if user is None or not check_password_hash(user["password_hash"], password):
                flash("Email or password was not recognized.", "error")
            else:
                session.clear()
                session["user_id"] = user["id"]
                flash("You are signed in.")
                return redirect(url_for("dashboard"))
        return render_template("auth.html", mode="login")

    @app.post("/logout")
    def logout() -> Response:
        session.clear()
        flash("You have been signed out.")
        return redirect(url_for("home"))

    @app.route("/dashboard")
    @login_required
    def dashboard() -> str:
        db = get_db()
        user_id = g.user["id"]
        symptom_count = db.execute(
            "SELECT COUNT(*) AS count FROM symptoms WHERE user_id = ?", (user_id,)
        ).fetchone()["count"]
        recent_symptoms = db.execute(
            "SELECT * FROM symptoms WHERE user_id = ? ORDER BY entry_date DESC LIMIT 5",
            (user_id,),
        ).fetchall()
        latest_screening = db.execute(
            "SELECT * FROM screenings WHERE user_id = ? ORDER BY created_at DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        trend_rows = db.execute(
            """SELECT entry_date, tremor, speech, movement
               FROM symptoms WHERE user_id = ?
               ORDER BY entry_date DESC LIMIT 14""",
            (user_id,),
        ).fetchall()
        trend = [dict(row) for row in reversed(trend_rows)]
        return render_template(
            "dashboard.html",
            symptom_count=symptom_count,
            recent_symptoms=recent_symptoms,
            latest_screening=latest_screening,
            trend=trend,
            today=date.today().isoformat(),
        )

    @app.route("/symptoms", methods=("GET", "POST"))
    @login_required
    def symptoms() -> Response | str:
        if request.method == "POST":
            entry_date = request.form.get("entry_date", "")
            try:
                parsed_date = date.fromisoformat(entry_date)
            except ValueError:
                parsed_date = None
            scores: list[int] = []
            for key in ("tremor", "speech", "movement"):
                try:
                    value = int(request.form.get(key, ""))
                except ValueError:
                    value = -1
                scores.append(value)
            notes = request.form.get("notes", "").strip()
            if parsed_date is None or parsed_date > date.today():
                flash("Choose a valid date that is not in the future.", "error")
            elif any(score < 0 or score > 5 for score in scores):
                flash("Rate each observation from 0 to 5.", "error")
            elif len(notes) > 500:
                flash("Notes must be 500 characters or fewer.", "error")
            else:
                get_db().execute(
                    """INSERT INTO symptoms
                       (user_id, entry_date, tremor, speech, movement, notes)
                       VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT(user_id, entry_date) DO UPDATE SET
                         tremor = excluded.tremor,
                         speech = excluded.speech,
                         movement = excluded.movement,
                         notes = excluded.notes""",
                    (g.user["id"], entry_date, *scores, notes),
                )
                get_db().commit()
                flash("Your check-in was saved.")
                return redirect(url_for("symptoms"))
        entries = get_db().execute(
            "SELECT * FROM symptoms WHERE user_id = ? ORDER BY entry_date DESC LIMIT 60",
            (g.user["id"],),
        ).fetchall()
        return render_template(
            "symptoms.html", entries=entries, today=date.today().isoformat()
        )

    @app.get("/screening/template.csv")
    @login_required
    def screening_template() -> Response:
        template = io.StringIO(newline="")
        csv.writer(template).writerow(VOICE_FEATURES)
        response = Response(template.getvalue(), mimetype="text/csv")
        response.headers["Content-Disposition"] = (
            'attachment; filename="parkinsoncare-screening-template.csv"'
        )
        return response

    @app.route("/screening", methods=("GET", "POST"))
    @login_required
    def screening() -> Response | str:
        if not isinstance(app.config["MODEL_PATH"], str):
            raise TypeError("MODEL_PATH must be a string path.")
        model_path = Path(cast(str, app.config["MODEL_PATH"]))
        model_ready = model_path.is_file()
        if request.method == "POST":
            if not model_ready:
                flash(
                    "The educational model is not trained yet. Follow the setup "
                    "instructions below before running a model demonstration.",
                    "error",
                )
                return redirect(url_for("screening"))
            bundle = joblib.load(model_path)
            columns = bundle.get("feature_columns")
            if (
                not bundle.get("educational_use_only")
                or not isinstance(columns, list)
                or not all(
                    isinstance(column, str)
                    for column in cast(list[object], columns)
                )
                or set(cast(list[str], columns)) != set(VOICE_FEATURES)
            ):
                raise RuntimeError("The model artifact is missing expected metadata.")
            columns = cast(list[str], columns)
            source_filename = None
            if request.form.get("screening_mode") == "csv":
                csv_file = request.files.get("csv_file")
                if csv_file is None or not csv_file.filename:
                    flash("Choose a CSV file to upload.", "error")
                    return render_template(
                        "screening.html",
                        model_ready=True,
                        features=VOICE_FEATURES,
                    )
                source_filename = secure_filename(csv_file.filename)
                if Path(source_filename).suffix.lower() != ".csv":
                    flash("Upload a file with the .csv extension.", "error")
                    return render_template(
                        "screening.html",
                        model_ready=True,
                        features=VOICE_FEATURES,
                    )
                try:
                    uploaded_data = pd.read_csv(csv_file.stream)
                except (
                    UnicodeDecodeError,
                    pd.errors.EmptyDataError,
                    pd.errors.ParserError,
                ):
                    flash("The uploaded file is not a readable CSV.", "error")
                    return render_template(
                        "screening.html",
                        model_ready=True,
                        features=VOICE_FEATURES,
                    )
                missing_columns = [
                    column for column in columns if column not in uploaded_data.columns
                ]
                if missing_columns:
                    flash(
                        "CSV is missing required feature columns: "
                        + ", ".join(missing_columns),
                        "error",
                    )
                    return render_template(
                        "screening.html",
                        model_ready=True,
                        features=VOICE_FEATURES,
                    )
                if uploaded_data.empty:
                    flash("The CSV must contain at least one data row.", "error")
                    return render_template(
                        "screening.html",
                        model_ready=True,
                        features=VOICE_FEATURES,
                    )
                try:
                    feature_data = uploaded_data.loc[:, columns].apply(
                        pd.to_numeric, errors="raise"
                    )
                except (TypeError, ValueError):
                    flash("CSV feature values must all be numeric.", "error")
                    return render_template(
                        "screening.html",
                        model_ready=True,
                        features=VOICE_FEATURES,
                    )
                if not np.isfinite(feature_data.to_numpy(dtype=np.float64)).all():
                    flash("CSV feature values must all be finite numbers.", "error")
                    return render_template(
                        "screening.html",
                        model_ready=True,
                        features=VOICE_FEATURES,
                    )
            else:
                values: dict[str, float] = {}
                for column in columns:
                    try:
                        value = float(request.form.get(column, ""))
                    except ValueError:
                        value = float("nan")
                    if not pd.notna(value) or not abs(value) < float("inf"):
                        flash(
                            "Enter a finite numeric value for every feature.", "error"
                        )
                        return render_template(
                            "screening.html",
                            model_ready=True,
                            features=VOICE_FEATURES,
                        )
                    values[column] = value
                feature_data = pd.DataFrame([values], columns=columns)

            model = bundle["model"]
            predictions = model.predict(feature_data)
            probabilities = model.predict_proba(feature_data)
            model_classes = [int(model_class) for model_class in model.classes_]
            if set(model_classes) != {0, 1}:
                raise RuntimeError("The model artifact must contain both model classes.")
            class_positions = {
                model_class: position
                for position, model_class in enumerate(model_classes)
            }
            model_steps = model.named_steps
            standardized_features = model_steps["scaler"].transform(feature_data)
            coefficients = model_steps["classifier"].coef_[0]
            contributions = standardized_features * coefficients
            results: list[dict[str, object]] = []
            database = get_db()
            for row_number, prediction in enumerate(predictions, start=1):
                result_class = int(prediction)
                if result_class not in class_positions:
                    raise RuntimeError("The model returned an unsupported class.")
                confidence = float(
                    probabilities[row_number - 1][class_positions[result_class]]
                )
                feature_scores = [
                    (column, float(contributions[row_number - 1][feature_index]))
                    for feature_index, column in enumerate(columns)
                ]
                top_features = [
                    {
                        "name": name,
                        "direction": (
                            "toward class 1"
                            if effect > 0
                            else "toward class 0" if effect < 0 else "neutral"
                        ),
                    }
                    for name, effect in sorted(
                        feature_scores,
                        key=lambda item: abs(item[1]),
                        reverse=True,
                    )[:3]
                ]
                results.append(
                    {
                        "row_number": row_number,
                        "model_class": result_class,
                        "confidence": confidence,
                        "top_features": top_features,
                    }
                )
                database.execute(
                    """INSERT INTO screenings
                       (user_id, model_class, dataset_sha256, source_filename, confidence)
                       VALUES (?, ?, ?, ?, ?)""",
                    (
                        g.user["id"],
                        result_class,
                        bundle.get("dataset_sha256", ""),
                        source_filename,
                        confidence,
                    ),
                )
            database.commit()
            if source_filename:
                return render_template(
                    "screening_result.html",
                    uploaded_filename=source_filename,
                    results=results,
                    dataset_source=bundle.get(
                        "dataset_source", "UCI Parkinsons dataset"
                    ),
                )
            result = results[0]
            return render_template(
                "screening_result.html",
                result_class=result["model_class"],
                confidence=result["confidence"],
                top_features=result["top_features"],
                dataset_source=bundle.get("dataset_source", "UCI Parkinsons dataset"),
            )
        return render_template(
            "screening.html", model_ready=model_ready, features=VOICE_FEATURES
        )

    @app.route("/voice")
    @login_required
    def voice() -> str:
        return render_template("voice.html")

    @app.post("/voice/analyze")
    @login_required
    def analyze_voice() -> Response:
        audio_file = request.files.get("audio_file")
        if audio_file is None or not audio_file.filename:
            return json_error_response(
                "Choose or record a WAV file before analysis.", 400
            )

        source_filename = secure_filename(audio_file.filename)
        if Path(source_filename).suffix.lower() != ".wav":
            return json_error_response(
                "Upload audio as a standard .wav file.", 400
            )

        try:
            metrics = extract_voice_metrics(audio_file.read())
        except ValueError as error:
            return json_error_response(str(error), 400)

        if not isinstance(app.config["MODEL_PATH"], str):
            raise TypeError("MODEL_PATH must be a string path.")
        model_path = Path(cast(str, app.config["MODEL_PATH"]))
        if not model_path.is_file():
            return json_error_response(
                "The voice model is not trained. Run "
                "`python model\\train_model.py` first.",
                503,
            )

        loaded_bundle = joblib.load(model_path)
        if not isinstance(loaded_bundle, dict):
            return json_error_response(
                "The trained model artifact has an invalid format.", 503
            )
        bundle = cast(dict[str, object], loaded_bundle)
        candidate_bundle = bundle.get("voice_model")
        if not isinstance(candidate_bundle, dict):
            return json_error_response(
                "This model artifact has no compatible experimental voice "
                "model. Retrain it with `python model\\train_model.py`.",
                503,
            )
        voice_bundle = cast(dict[str, object], candidate_bundle)
        if (
            voice_bundle.get("educational_use_only") is not True
            or voice_bundle.get("feature_columns") != VOICE_MODEL_FEATURES
        ):
            return json_error_response(
                "This model artifact has no compatible experimental voice "
                "model. Retrain it with `python model\\train_model.py`.",
                503,
            )

        candidate_model = voice_bundle.get("model")
        if not isinstance(candidate_model, Pipeline):
            return json_error_response(
                "The trained voice model artifact is invalid.", 503
            )
        model = cast(_VoicePredictionModel, candidate_model)
        feature_data = pd.DataFrame(
            [
                [
                    metrics["mean_pitch_hz"],
                    metrics["jitter_ratio"],
                    metrics["shimmer_ratio"],
                ]
            ],
            columns=VOICE_MODEL_FEATURES,
        )
        predictions = np.asarray(model.predict(feature_data), dtype=np.int64)
        probabilities = np.asarray(
            model.predict_proba(feature_data), dtype=np.float64
        )
        model_classes = np.asarray(model.classes_, dtype=np.int64)
        if (
            predictions.shape != (1,)
            or probabilities.shape != (1, 2)
            or model_classes.shape != (2,)
        ):
            raise RuntimeError("The voice model returned an invalid output shape.")
        prediction = int(predictions[0])
        class_values = [int(model_class) for model_class in model_classes]
        if set(class_values) != {0, 1} or prediction not in class_values:
            raise RuntimeError(
                "The voice model artifact must contain both model classes."
            )
        class_position = class_values.index(prediction)
        confidence = float(probabilities[0][class_position])
        dataset_sha256 = voice_bundle.get("dataset_sha256", "")
        if not isinstance(dataset_sha256, str):
            dataset_sha256 = ""
        feature_note = voice_bundle.get("feature_note", "")
        if not isinstance(feature_note, str):
            feature_note = ""

        get_db().execute(
            """INSERT INTO screenings
               (user_id, model_class, dataset_sha256, source_filename, confidence)
               VALUES (?, ?, ?, ?, ?)""",
            (
                g.user["id"],
                prediction,
                dataset_sha256,
                "Voice analysis",
                confidence,
            ),
        )
        get_db().commit()

        return jsonify(
            metrics={
                "mean_pitch_hz": metrics["mean_pitch_hz"],
                "min_pitch_hz": metrics["min_pitch_hz"],
                "max_pitch_hz": metrics["max_pitch_hz"],
                "jitter_percent": metrics["jitter_ratio"] * 100,
                "shimmer_percent": metrics["shimmer_ratio"] * 100,
                "duration_seconds": metrics["duration_seconds"],
            },
            prediction={
                "model_class": prediction,
                "confidence": confidence,
            },
            feature_note=feature_note,
        )

    @app.route("/report")
    @login_required
    def report() -> str:
        db = get_db()
        symptom_metrics = db.execute(
            """SELECT COUNT(*) AS total_checkins,
                      AVG((tremor + speech + movement) / 3.0) AS average_score
               FROM symptoms WHERE user_id = ?""",
            (g.user["id"],),
        ).fetchone()
        latest_screening = db.execute(
            """SELECT model_class, confidence, created_at FROM screenings
               WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT 1""",
            (g.user["id"],),
        ).fetchone()
        symptoms_history = db.execute(
            "SELECT * FROM symptoms WHERE user_id = ? ORDER BY entry_date DESC LIMIT 30",
            (g.user["id"],),
        ).fetchall()
        screenings_history = db.execute(
            """SELECT * FROM screenings WHERE user_id = ?
               ORDER BY created_at DESC, id DESC""",
            (g.user["id"],),
        ).fetchall()
        return render_template(
            "report.html",
            symptoms_history=symptoms_history,
            screenings_history=screenings_history,
            total_checkins=symptom_metrics["total_checkins"],
            average_score=symptom_metrics["average_score"],
            latest_screening=latest_screening,
            generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        )

    return app


def login_required(
    view: Callable[..., Response | str],
) -> Callable[..., Response | str]:
    @wraps(view)
    def wrapped_view(**kwargs: object) -> Response | str:
        user_id = session.get("user_id")
        if user_id is None:
            flash("Sign in to open your private dashboard.", "error")
            return redirect(url_for("login"))
        user = get_db().execute(
            "SELECT id, name, email FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        if user is None:
            session.clear()
            flash("Your session has expired. Please sign in again.", "error")
            return redirect(url_for("login"))
        g.user = user
        return view(**kwargs)

    return wrapped_view


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        if not isinstance(current_app.config["DATABASE"], str):
            raise TypeError("DATABASE must be a string path.")
        g.db = sqlite3.connect(cast(str, current_app.config["DATABASE"]))
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


def close_db(_error: BaseException | None = None) -> None:
    del _error
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db() -> None:
    if not isinstance(current_app.config["DATABASE"], str):
        raise TypeError("DATABASE must be a string path.")
    database_path = Path(cast(str, current_app.config["DATABASE"]))
    database_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(database_path)
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS symptoms (
            id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            entry_date TEXT NOT NULL,
            tremor INTEGER NOT NULL CHECK (tremor BETWEEN 0 AND 5),
            speech INTEGER NOT NULL CHECK (speech BETWEEN 0 AND 5),
            movement INTEGER NOT NULL CHECK (movement BETWEEN 0 AND 5),
            notes TEXT NOT NULL DEFAULT '',
            UNIQUE (user_id, entry_date)
        );
        CREATE TABLE IF NOT EXISTS screenings (
            id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            model_class INTEGER NOT NULL CHECK (model_class IN (0, 1)),
            dataset_sha256 TEXT NOT NULL DEFAULT '',
            source_filename TEXT,
            confidence REAL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    screening_columns = {
        row[1] for row in db.execute("PRAGMA table_info(screenings)")
    }
    if "source_filename" not in screening_columns:
        db.execute("ALTER TABLE screenings ADD COLUMN source_filename TEXT")
    if "confidence" not in screening_columns:
        db.execute("ALTER TABLE screenings ADD COLUMN confidence REAL")
    db.commit()
    db.close()


app: Flask = create_app()


if __name__ == "__main__":
    app.run(debug=os.environ.get("APP_ENV") != "production")
