import csv
import io
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.io import wavfile
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from app import VOICE_FEATURES, VOICE_MODEL_FEATURES, create_app


class AppTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.app = create_app(
            {
                "TESTING": True,
                "SECRET_KEY": "test-secret",
                "DATABASE": str(Path(self.temp_dir.name) / "test.sqlite3"),
                "MODEL_PATH": str(Path(self.temp_dir.name) / "missing-model.pkl"),
            }
        )
        self.client = self.app.test_client()

    def tearDown(self):
        self.temp_dir.cleanup()

    def csrf_token(self, response):
        match = re.search(
            rb'name="csrf_token" value="([^"]+)"', response.get_data()
        )
        self.assertIsNotNone(match)
        return match.group(1).decode()

    def register(self):
        response = self.client.get("/register")
        return self.client.post(
            "/register",
            data={
                "csrf_token": self.csrf_token(response),
                "name": "Demo Patient",
                "email": "demo@example.test",
                "password": "a-secure-demo-password",
            },
            follow_redirects=True,
        )

    def test_registration_and_private_dashboard(self):
        response = self.register()
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Hello, Demo Patient", response.data)
        self.assertIn(b"Use fictional data only", response.data)

    def test_dashboard_shows_title_case_name_and_symptom_chart_data(self):
        self.register()
        with self.app.app_context():
            from app import get_db

            database = get_db()
            user_id = database.execute(
                "SELECT id FROM users WHERE email = ?",
                ("demo@example.test",),
            ).fetchone()["id"]
            database.execute(
                "UPDATE users SET name = ? WHERE id = ?", ("jANE doe", user_id)
            )
            database.executemany(
                """INSERT INTO symptoms
                   (user_id, entry_date, tremor, speech, movement)
                   VALUES (?, ?, ?, ?, ?)""",
                [
                    (user_id, "2026-11-26", 1, 2, 3),
                    (user_id, "2026-11-27", 2, 3, 4),
                ],
            )
            database.commit()

        response = self.client.get("/dashboard")
        self.assertIn(b"Hello, Jane Doe", response.data)
        self.assertIn(b"symptom-trend-chart", response.data)
        self.assertIn(b"chart.js@4.6.2", response.data)
        self.assertIn(b'"tremor": 1', response.data)
        self.assertIn(b'"movement": 4', response.data)

    def test_forms_reject_missing_csrf_token(self):
        response = self.client.post(
            "/register",
            data={"name": "Demo", "email": "demo@example.test", "password": "long-password"},
        )
        self.assertEqual(response.status_code, 400)

    def test_symptom_checkin_is_saved_and_updates_same_date(self):
        self.register()
        page = self.client.get("/symptoms")
        token = self.csrf_token(page)
        payload = {
            "csrf_token": token,
            "entry_date": "2026-01-03",
            "tremor": "1",
            "speech": "2",
            "movement": "3",
            "notes": "First note",
        }
        response = self.client.post("/symptoms", data=payload, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        payload.update({"tremor": "4", "notes": "Updated note"})
        response = self.client.post("/symptoms", data=payload, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Updated note", response.data)
        self.assertNotIn(b"First note", response.data)
        with self.app.app_context():
            from app import get_db

            count = get_db().execute("SELECT COUNT(*) FROM symptoms").fetchone()[0]
            self.assertEqual(count, 1)

    def test_screening_does_not_fake_a_result_without_a_model(self):
        self.register()
        response = self.client.get("/screening")
        self.assertIn(b"Model is not configured yet", response.data)
        self.assertIn(b"does not generate a mock result", response.data)

    def test_voice_analysis_extracts_wav_metrics_and_saves_screening(self):
        self.register()
        Path(self.app.config["MODEL_PATH"]).touch()
        voice_page = self.client.get("/voice")
        self.assertIn(b"Analyze Voice", voice_page.data)
        self.assertIn(b"not a diagnosis", voice_page.data)

        sample_rate = 16000
        time = np.arange(sample_rate * 2, dtype=np.float64) / sample_rate
        samples = (np.sin(2 * np.pi * 220 * time) * 0.6 * 32767).astype(
            np.int16
        )
        wav_bytes = io.BytesIO()
        wavfile.write(wav_bytes, sample_rate, samples)

        voice_model = Pipeline([("classifier", DummyClassifier(strategy="prior"))])
        training_features = pd.DataFrame(
            np.tile([220.0, 0.01, 0.07], (5, 1)),
            columns=VOICE_MODEL_FEATURES,
        )
        voice_model.fit(training_features, [0, 0, 0, 0, 1])

        voice_bundle = {
            "model": voice_model,
            "feature_columns": list(VOICE_MODEL_FEATURES),
            "educational_use_only": True,
            "dataset_sha256": "test-audio-dataset-hash",
            "feature_note": "Experimental test model.",
        }
        with patch(
            "app.joblib.load",
            return_value={"voice_model": voice_bundle},
        ):
            response = self.client.post(
                "/voice/analyze",
                data={
                    "csrf_token": self.csrf_token(voice_page),
                    "audio_file": (io.BytesIO(wav_bytes.getvalue()), "sample.wav"),
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertAlmostEqual(result["metrics"]["mean_pitch_hz"], 220, delta=2)
        self.assertAlmostEqual(result["metrics"]["duration_seconds"], 2, places=2)
        self.assertGreaterEqual(result["metrics"]["jitter_percent"], 0)
        self.assertGreaterEqual(result["metrics"]["shimmer_percent"], 0)
        self.assertEqual(result["prediction"]["model_class"], 0)
        self.assertAlmostEqual(result["prediction"]["confidence"], 0.8)

        with self.app.app_context():
            from app import get_db

            saved = get_db().execute(
                """SELECT source_filename, model_class, confidence
                   FROM screenings"""
            ).fetchone()
            self.assertEqual(saved["source_filename"], "Voice analysis")
            self.assertEqual(saved["model_class"], 0)
            self.assertAlmostEqual(saved["confidence"], 0.8)

        report = self.client.get("/report")
        self.assertIn(b"Voice analysis", report.data)
        self.assertIn(b"Class 0", report.data)

    def test_csv_screening_saves_batch_results_and_shows_them_in_report(self):
        self.register()
        Path(self.app.config["MODEL_PATH"]).touch()

        class DemoScaler:
            def transform(self, features):
                return features.to_numpy()

        class DemoClassifier:
            coef_ = [[index + 1 for index in range(len(VOICE_FEATURES))]]

        class DemoModel:
            classes_ = [0, 1]
            named_steps = {
                "scaler": DemoScaler(),
                "classifier": DemoClassifier(),
            }

            def predict(self, features):
                return [
                    int(value > 0.5)
                    for value in features[VOICE_FEATURES[0]]
                ]

            def predict_proba(self, features):
                return [
                    [0.8, 0.2] if value <= 0.5 else [0.25, 0.75]
                    for value in features[VOICE_FEATURES[0]]
                ]

        model_bundle = {
            "model": DemoModel(),
            "feature_columns": list(VOICE_FEATURES),
            "educational_use_only": True,
            "dataset_sha256": "test-dataset-hash",
            "dataset_source": "test dataset",
        }
        csv_content = io.StringIO()
        csv_writer = csv.writer(csv_content)
        csv_writer.writerow(VOICE_FEATURES)
        csv_writer.writerow([0.1] * len(VOICE_FEATURES))
        csv_writer.writerow([0.9] * len(VOICE_FEATURES))

        screening_page = self.client.get("/screening")
        self.assertIn(b'enctype="multipart/form-data"', screening_page.data)
        self.assertIn(b'accept=".csv,text/csv"', screening_page.data)
        self.assertIn(b"Fill Sample Healthy", screening_page.data)
        self.assertIn(b"Fill Sample Parkinson's", screening_page.data)
        self.assertIn(b"203.184", screening_page.data)
        self.assertIn(b"192.818", screening_page.data)
        with patch("app.joblib.load", return_value=model_bundle):
            response = self.client.post(
                "/screening",
                data={
                    "csrf_token": self.csrf_token(screening_page),
                    "screening_mode": "csv",
                    "csv_file": (
                        io.BytesIO(csv_content.getvalue().encode("utf-8")),
                        "batch.csv",
                    ),
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"batch.csv", response.data)
        self.assertIn(b"80.0%", response.data)
        self.assertIn(b"75.0%", response.data)
        self.assertIn(b"Top contributing voice features", response.data)
        self.assertIn(b"PPE", response.data)

        with self.app.app_context():
            from app import get_db

            saved_results = get_db().execute(
                """SELECT source_filename, model_class, confidence, created_at
                   FROM screenings ORDER BY id"""
            ).fetchall()
            self.assertEqual(len(saved_results), 2)
            self.assertEqual(saved_results[0]["source_filename"], "batch.csv")
            self.assertEqual(saved_results[0]["model_class"], 0)
            self.assertAlmostEqual(saved_results[0]["confidence"], 0.8)
            self.assertTrue(saved_results[0]["created_at"])
            self.assertEqual(saved_results[1]["model_class"], 1)
            self.assertAlmostEqual(saved_results[1]["confidence"], 0.75)

        report = self.client.get("/report")
        self.assertIn(b"batch.csv", report.data)
        self.assertIn(b"80.0%", report.data)
        self.assertIn(b"75.0%", report.data)
        self.assertIn(b"Total Check-ins", report.data)
        self.assertIn(b"Avg Score", report.data)
        self.assertIn(b"Latest Screening", report.data)
        self.assertIn(b"Class 1", report.data)

        template_response = self.client.get("/screening/template.csv")
        self.assertEqual(template_response.status_code, 200)
        template_columns = next(
            csv.reader(io.StringIO(template_response.get_data(as_text=True)))
        )
        self.assertEqual(template_columns, VOICE_FEATURES)

    def test_csv_screening_rejects_missing_required_feature_column(self):
        self.register()
        Path(self.app.config["MODEL_PATH"]).touch()
        model_bundle = {
            "model": object(),
            "feature_columns": list(VOICE_FEATURES),
            "educational_use_only": True,
        }
        csv_content = io.StringIO()
        csv_writer = csv.writer(csv_content)
        csv_writer.writerow(VOICE_FEATURES[:-1])
        csv_writer.writerow([0.1] * (len(VOICE_FEATURES) - 1))
        screening_page = self.client.get("/screening")

        with patch("app.joblib.load", return_value=model_bundle):
            response = self.client.post(
                "/screening",
                data={
                    "csrf_token": self.csrf_token(screening_page),
                    "screening_mode": "csv",
                    "csv_file": (
                        io.BytesIO(csv_content.getvalue().encode("utf-8")),
                        "missing-column.csv",
                    ),
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"CSV is missing required feature columns", response.data)
        with self.app.app_context():
            from app import get_db

            count = get_db().execute("SELECT COUNT(*) FROM screenings").fetchone()[0]
            self.assertEqual(count, 0)

    def test_existing_screening_table_gets_csv_result_columns(self):
        database_path = Path(self.temp_dir.name) / "legacy.sqlite3"
        legacy_database = sqlite3.connect(database_path)
        legacy_database.executescript(
            """CREATE TABLE screenings (
                id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL,
                model_class INTEGER NOT NULL,
                dataset_sha256 TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        legacy_database.close()

        migrated_app = create_app(
            {
                "TESTING": True,
                "SECRET_KEY": "test-secret",
                "DATABASE": str(database_path),
                "MODEL_PATH": str(Path(self.temp_dir.name) / "missing-model.pkl"),
            }
        )
        with migrated_app.app_context():
            from app import get_db

            columns = {
                row["name"] for row in get_db().execute("PRAGMA table_info(screenings)")
            }
        self.assertIn("source_filename", columns)
        self.assertIn("confidence", columns)

    def test_private_pages_redirect_signed_out_visitors(self):
        response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login", response.location)

    def test_stale_session_does_not_break_public_homepage(self):
        with self.client.session_transaction() as browser_session:
            browser_session["user_id"] = 999
            browser_session["csrf_token"] = "stale-token"

        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)

        with self.client.session_transaction() as browser_session:
            self.assertNotIn("user_id", browser_session)
            self.assertTrue(browser_session.get("csrf_token"))

    def test_homepage_exposes_sign_in_navigation(self):
        response = self.client.get("/")
        self.assertIn(b"Sign in", response.data)
        self.assertIn(b"/register", response.data)

    def test_appearance_preferences_are_available_on_public_and_private_pages(self):
        response = self.client.get("/")
        self.assertIn(b'id="theme-choice"', response.data)
        self.assertIn(b'id="font-choice"', response.data)
        self.assertIn(b"js/appearance.js", response.data)

        self.register()
        response = self.client.get("/dashboard")
        self.assertIn(b'id="theme-choice"', response.data)
        self.assertIn(b'id="font-choice"', response.data)
        self.assertIn(b"js/appearance.js", response.data)

    def test_signed_in_pages_render_and_login_works(self):
        self.register()
        dashboard = self.client.get("/dashboard")
        self.client.post(
            "/logout", data={"csrf_token": self.csrf_token(dashboard)}
        )
        for path in ("/dashboard", "/symptoms", "/screening", "/voice", "/report"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 302)
            self.assertIn("/login", response.location)

        page = self.client.get("/login")
        response = self.client.post(
            "/login",
            data={
                "csrf_token": self.csrf_token(page),
                "email": "demo@example.test",
                "password": "a-secure-demo-password",
            },
            follow_redirects=True,
        )
        self.assertEqual(response.status_code, 200)
        for path in ("/dashboard", "/symptoms", "/screening", "/voice", "/report"):
            page = self.client.get(path)
            self.assertEqual(page.status_code, 200)


if __name__ == "__main__":
    unittest.main()
