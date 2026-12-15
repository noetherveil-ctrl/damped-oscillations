import argparse
import logging
import math
from pathlib import Path
import sqlite3

import numpy as np
from prometheus_client import start_http_server

from .files import read_csv, report_json
from .fit import fit_signal
from .service import watch


def save_plot(path, time, signal, fit):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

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
    parser.add_argument("source", type=Path, help="файл CSV или папка с измерениями")
    parser.add_argument("-o", "--output", type=Path, default=Path("result"),
                        help="папка для результатов (по умолчанию result)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--watch", action="store_true", help="следить за папкой с CSV")
    modes.add_argument("--once", action="store_true", help="обработать одну партию CSV и выйти")
    parser.add_argument("--interval", type=float, default=2, help="пауза между проверками папки в секундах")
    parser.add_argument("--metrics-port", type=int, help="порт для метрик Prometheus в режиме --watch")
    args = parser.parse_args(argv)
    if args.metrics_port is not None:
        if not args.watch or not 1 <= args.metrics_port <= 65535:
            parser.error("Для --metrics-port нужен режим --watch и порт от 1 до 65535.")
    if args.watch or args.once:
        if not math.isfinite(args.interval) or args.interval <= 0:
            parser.error("Интервал должен быть положительным числом.")
        if not args.source.is_dir():
            parser.error(f"Нет папки с измерениями: {args.source}")
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        server = None
        try:
            if args.metrics_port:
                server, _ = start_http_server(args.metrics_port)
            return watch(args.source, args.output, args.interval, once=args.once)
        except KeyboardInterrupt:
            return 0
        except (OSError, sqlite3.Error) as exc:
            parser.exit(2, f"Ошибка: {exc}\n")
        finally:
            if server:
                server.shutdown()
                server.server_close()

    try:
        time, signal = read_csv(args.source)
        fit = fit_signal(time, signal)
        args.output.mkdir(parents=True, exist_ok=True)
        save_plot(args.output / "fit.png", time, signal, fit)
        (args.output / "fit.json").write_text(report_json(fit), encoding="utf-8")
    except (OSError, ValueError, UnicodeError) as exc:
        parser.exit(2, f"Ошибка: {exc}\n")
    print(f"Период: {fit.period_s:.5g} с")
    print(f"Коэффициент затухания: {fit.damping_per_s:.5g} 1/с")
    print(f"Среднеквадратичный остаток: {fit.rmse:.5g}")
    for warning in fit.warnings:
        print(warning)
    print(f"Папка с результатами: {args.output}")
    return 0
