import json
from pathlib import Path

import numpy as np
import pytest

from oscfit import fit_signal, read_csv
from oscfit.cli import main


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "demo.csv"


@pytest.mark.parametrize("frequency,damping", [(0.8, 0.15), (3.2, 0.7), (0.25, 0.0)])
def test_recovers_exact_signal(frequency, damping):
    elapsed = np.linspace(0, 20, 401)
    time = 1700 + elapsed
    signal = 0.3 + 2.0 * np.exp(-damping * elapsed) * np.cos(2 * np.pi * frequency * elapsed + 0.4)

    fit = fit_signal(time, signal)

    assert fit.period_s == pytest.approx(1 / frequency, rel=1e-5)
    assert fit.damping_per_s == pytest.approx(damping, abs=1e-6)
    assert fit.phase_rad == pytest.approx(0.4, abs=1e-5)
    assert fit.amplitude == pytest.approx(2, rel=1e-5)
    assert fit.offset == pytest.approx(0.3, abs=1e-5)
    assert fit.rmse < 1e-6
    np.testing.assert_allclose(fit.predict(time), signal, atol=1e-6)
    if damping == 0:
        assert fit.quality_factor is None
        assert fit.period_std_s is None
        assert fit.warnings
    else:
        assert fit.quality_factor == pytest.approx(np.hypot(2 * np.pi * frequency, damping) / (2 * damping))


def test_demo_with_noise():
    time, signal = read_csv(EXAMPLE)
    fit = fit_signal(time, signal)
    assert fit.period_s == pytest.approx(1.25, rel=0.01)
    assert fit.damping_per_s == pytest.approx(0.15, rel=0.10)
    assert 0.03 < fit.rmse < 0.07
    assert fit.period_std_s > 0
    assert fit.damping_std_per_s > 0


@pytest.mark.parametrize("case,error", [
    ("short", "32 пар"),
    ("constant", "одинаковые"),
    ("duplicate", "возрастать"),
    ("uneven", "Шаг времени"),
    ("nan", "NaN"),
])
def test_invalid_measurements(case, error):
    time = np.arange(40, dtype=float)
    signal = np.sin(time)
    if case == "short":
        time, signal = time[:10], signal[:10]
    elif case == "constant":
        signal[:] = 1
    elif case == "duplicate":
        time[2] = time[1]
    elif case == "uneven":
        time[2] += 0.5
    elif case == "nan":
        signal[3] = np.nan
    with pytest.raises(ValueError, match=error):
        fit_signal(time, signal)


def test_csv_error_names_row(tmp_path):
    csv = tmp_path / "bad.csv"
    csv.write_text("time_s,displacement\n0,1\n1,abc\n", encoding="utf-8")
    with pytest.raises(ValueError, match="строке 3"):
        read_csv(csv)


def test_cli_saves_plot_and_result(tmp_path):
    assert main([str(EXAMPLE), "-o", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "fit.json").read_text(encoding="utf-8"))
    assert report["period_s"] == pytest.approx(1.25, rel=0.01)
    assert report["damping_per_s"] == pytest.approx(0.15, rel=0.10)
    assert (tmp_path / "fit.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
