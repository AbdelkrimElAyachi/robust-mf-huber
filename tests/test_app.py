"""The demo opens and reacts to every choice (skipped if its files are not built)."""
import itertools

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

import app as demo_paths  # noqa: E402  (only used for the paths)

ROOT = demo_paths.ROOT


@pytest.mark.skipif(not demo_paths.DEMO.exists(), reason="run scripts.save_demo first")
def test_every_choice_works():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    for model, kind, rate in itertools.product(demo_paths.NAMES, demo_paths.KINDS, demo_paths.RATES):
        at.selectbox[0].set_value(model)
        at.sidebar.radio[0].set_value(kind)
        at.select_slider[0].set_value(rate)
        at.run()
        assert not at.exception, (model, kind, rate)
        if rate == 0:
            assert at.metric[0].value == "10 sur 10"
