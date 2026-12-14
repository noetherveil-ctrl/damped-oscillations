import argparse
from dataclasses import asdict
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from .files import read_csv
from .fit import fit_signal


def save_plot(path, time, signal, fit):
    figure = Figure(figsize=(8, 5.5), layout="constrained")
    FigureCanvasAgg(figure)
    curve, residuals = figure.subplots(2, 1, sharex=True, height_ratios=(3, 1))
    dense_time = np.linspace(time[0], time[-1], 1600)
    curve.scatter(time, signal, s=12, color="#37546f", alpha=0.65, label="Измерения")
    curve.plot(dense_time, fit.predict(dense_time), color="#c24b25", label="Модель")
    curve.set_ylabel("Отклонение, ед. измерения")
    curve.legend()
    residuals.axhline(0, color="0.5", linewidth=1)
    residuals.scatter(time, signal - fit.predict(time), s=10, color="#37546f", alpha=0.65)
    residuals.set_ylabel("Остаток")
    residuals.set_xlabel("Время, с")
    for axes in (curve, residuals):
        axes.grid(alpha=0.22)
    figure.savefig(path, dpi=160)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Найти период и затухание по измерениям из CSV.")
    parser.add_argument("csv", type=Path, help="CSV со столбцами time_s и displacement")
    parser.add_argument("-o", "--output", type=Path, default=Path("result"),
                        help="папка для графика и параметров (по умолчанию result)")
    args = parser.parse_args(argv)
    try:
        time, signal = read_csv(args.csv)
        fit = fit_signal(time, signal)
        args.output.mkdir(parents=True, exist_ok=True)
        save_plot(args.output / "fit.png", time, signal, fit)
        report = asdict(fit) | {"period_s": fit.period_s, "quality_factor": fit.quality_factor}
        (args.output / "fit.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, UnicodeError) as exc:
        parser.exit(2, f"Ошибка: {exc}\n")
    print(f"Период: {fit.period_s:.5g} с")
    print(f"Коэффициент затухания: {fit.damping_per_s:.5g} 1/с")
    print(f"Среднеквадратичный остаток: {fit.rmse:.5g}")
    for warning in fit.warnings:
        print(warning)
    print(f"Папка с результатами: {args.output}")
    return 0
