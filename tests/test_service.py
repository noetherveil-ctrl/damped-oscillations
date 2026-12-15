from contextlib import closing
import json
from pathlib import Path
import sqlite3
from unittest.mock import Mock

import pytest
from prometheus_client import REGISTRY

from oscfit import service
from oscfit.cli import main


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "demo.csv"
DEMO = EXAMPLE.read_bytes()


def run_batch(folder):
    return main(["--once", str(folder), "-o", str(folder / "out"), "--interval", "0.01"])


def results(folder):
    with closing(sqlite3.connect(folder / "out" / "results.sqlite3")) as db:
        rows = db.execute("SELECT path, report, error FROM results")
        return {Path(path).name: (json.loads(report) if report else None, error)
                for path, report, error in rows}


def test_invalid_file_and_correction(tmp_path):
    bad = tmp_path / "01.csv"
    bad.write_text("invalid")
    (tmp_path / "02.CSV").write_bytes(DEMO)
    (tmp_path / "03.part").write_bytes(DEMO)
    assert run_batch(tmp_path) == 1
    rows = results(tmp_path)
    assert set(rows) == {"01.csv", "02.CSV"}
    assert rows["01.csv"][1]
    assert rows["02.CSV"][0]["period_s"] == pytest.approx(1.25, rel=0.01)

    bad.write_bytes(DEMO)
    assert run_batch(tmp_path) == 0
    rows = results(tmp_path)
    assert rows["01.csv"] == rows["02.CSV"]


def test_metrics_after_correction(tmp_path):
    sample = REGISTRY.get_sample_value
    errors = sample("oscfit_files_total", {"status": "error"})
    path = tmp_path / "signal.csv"
    path.write_text("invalid")
    assert run_batch(tmp_path) == 1
    assert sample("oscfit_saved_files", {"status": "error"}) == 1

    path.write_bytes(DEMO)
    assert run_batch(tmp_path) == 0
    assert sample("oscfit_files_total", {"status": "error"}) == errors + 1
    assert sample("oscfit_saved_files", {"status": "error"}) == 0
    assert sample("oscfit_saved_files", {"status": "ok"}) == 1
    assert sample("oscfit_pending_files") == 0
    assert sample("oscfit_period_seconds") == pytest.approx(1.25, rel=0.01)


def test_restart_after_interruption(tmp_path, monkeypatch):
    for name in ["01.csv", "02.csv"]:
        (tmp_path / name).write_bytes(DEMO)
    read = service.read_csv

    def interrupt(path):
        if path.name == "02.csv":
            raise KeyboardInterrupt
        return read(path)

    monkeypatch.setattr(service, "read_csv", interrupt)
    run_batch(tmp_path)
    assert list(results(tmp_path)) == ["01.csv"]

    reader = Mock(wraps=read)
    monkeypatch.setattr(service, "read_csv", reader)
    assert run_batch(tmp_path) == 0
    reader.assert_called_once_with(tmp_path.resolve() / "02.csv")
    assert len(results(tmp_path)) == 2


def test_change_during_fit(tmp_path, monkeypatch):
    source = tmp_path / "signal.csv"
    source.write_bytes(DEMO)
    fit = service.fit_signal

    def append_data(t, x):
        with source.open("a") as file:
            file.write("20.05,0.2\n")
        return fit(t, x)

    with monkeypatch.context() as patch:
        patch.setattr(service, "fit_signal", append_data)
        assert run_batch(tmp_path) == 1
    assert results(tmp_path) == {}
    assert run_batch(tmp_path) == 0
    assert results(tmp_path)["signal.csv"][1] is None


def test_watch_retries_read_error(tmp_path, monkeypatch):
    source = tmp_path / "signal.csv"
    reader = Mock(side_effect=[PermissionError("busy"), service.read_csv(EXAMPLE)])
    monkeypatch.setattr(service, "read_csv", reader)
    source.write_bytes(DEMO)
    monkeypatch.setattr(service.time, "sleep", Mock(side_effect=[None, None, KeyboardInterrupt]))
    assert main(["--watch", str(tmp_path), "-o", str(tmp_path / "out")]) == 0
    assert reader.call_count == 2
    assert results(tmp_path)["signal.csv"][0]["period_s"] == pytest.approx(1.25, rel=0.01)
