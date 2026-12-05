from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier
from streamlit.testing.v1 import AppTest


def test_dashboard_clears_report_on_upload_change_and_explains_abstention(
    tmp_path, monkeypatch, png_bytes
):
    model = tmp_path / "fusion.joblib"
    # The classifier is never called when its required detector is unavailable.
    joblib.dump(
        {"feature_names": ["probability_real"], "classifier": DummyClassifier()}, model
    )
    monkeypatch.setenv("CLAIMGUARD_DB", str(tmp_path / "dashboard.sqlite3"))
    monkeypatch.setenv("CLAIMGUARD_IMAGE_MODEL", "")
    monkeypatch.setenv("CLAIMGUARD_FUSION_MODEL", str(model))

    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(app_path, default_timeout=15).run()
    app.file_uploader[0].upload("first.png", png_bytes).run()
    app.button[0].click().run()
    assert not app.exception
    assert "requires unavailable agent(s): ai_detector" in app.info[0].value
    app.file_uploader[0].upload("second.png", png_bytes).run()
    assert not app.exception
    assert not any(element.value == "Decision" for element in app.subheader)
