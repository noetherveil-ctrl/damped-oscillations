from contextlib import closing
import csv
import logging
import os
from pathlib import Path
import sqlite3
import time

import numpy as np

from . import metrics
from .files import read_csv, report_json
from .fit import fit_signal


log = logging.getLogger(__name__)


def version(stat: os.stat_result) -> tuple[int, int]:
    return stat.st_size, stat.st_mtime_ns


def scan(folder: Path) -> tuple[dict[Path, tuple[int, int]], bool]:
    files = {}
    complete = True
    with os.scandir(folder) as entries:
        for entry in entries:
            if not entry.name.lower().endswith(".csv"):
                continue
            try:
                if entry.is_file():
                    files[Path(entry.path)] = version(entry.stat())
            except OSError as exc:
                metrics.retries.inc()
                log.warning("%s: %s", entry.name, exc)
                complete = False
    return files, complete


def process(db: sqlite3.Connection, path: Path, expected: tuple[int, int], record) -> bool:
    if version(path.stat()) != expected:
        return False
    try:
        fit = fit_signal(*read_csv(path))
        report = report_json(fit)
        error = None
    except (ValueError, csv.Error, ArithmeticError, np.linalg.LinAlgError) as exc:
        report = None
        error = str(exc)

    # Запись результата и отметка об обработке — одна транзакция.
    with db:
        db.execute("BEGIN IMMEDIATE")
        if version(path.stat()) != expected:
            return False
        change = db.execute("""
            INSERT INTO results (path, size, mtime_ns, report, error, processed_at)
            VALUES (?, ?, ?, ?, ?, strftime('%Y-%m-%d %H:%M:%f', 'now'))
            ON CONFLICT(path) DO UPDATE SET
                size = excluded.size, mtime_ns = excluded.mtime_ns,
                report = excluded.report, error = excluded.error,
                processed_at = excluded.processed_at
            WHERE size != excluded.size OR mtime_ns != excluded.mtime_ns
        """, (str(path), *expected, report, error))
    if not change.rowcount:
        return error is None
    metrics.pending.dec()
    if record:
        metrics.saved.labels("ok" if record[2] is None else "error").dec()
    metrics.saved.labels("ok" if error is None else "error").inc()
    if error is not None:
        metrics.errors.inc()
        log.warning("%s: %s", path.name, error)
    else:
        metrics.successes.inc()
        metrics.period.set(fit.period_s)
        metrics.damping.set(fit.damping_per_s)
        metrics.rmse.set(fit.rmse)
        metrics.last_success.set_to_current_time()
        log.info("%s: период %.5g с, затухание %.5g 1/с", path.name, fit.period_s, fit.damping_per_s)
    return error is None


def watch(folder: Path, output: Path, interval: float, *, once: bool = False) -> int:
    folder = folder.resolve()
    output.mkdir(parents=True, exist_ok=True)
    database = output / "results.sqlite3"
    log.info("Папка измерений: %s. База: %s", folder, database)
    with closing(sqlite3.connect(database)) as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS results (
                path TEXT PRIMARY KEY,
                size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                processed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                report TEXT,
                error TEXT,
                CHECK ((report IS NULL) != (error IS NULL))
            )
        """)
        metrics.update_database_metrics(db)
        previous = None
        while True:
            try:
                current, complete = scan(folder)
                if previous is not None:
                    success = process_batch(db, previous, current)
                    if once:
                        return 0 if complete and success and current == previous else 1
                previous = current
            except (OSError, sqlite3.Error) as exc:
                if once:
                    raise
                metrics.retries.inc()
                log.error("Не удалось проверить папку или базу: %s", exc)
                previous = None
            time.sleep(interval)


def process_batch(db, previous, current) -> bool:
    saved = {
        Path(path): (size, modified, error)
        for path, size, modified, error in db.execute(
            "SELECT path, size, mtime_ns, error FROM results"
        )
    }
    success = True
    pending = sum(path not in saved or saved[path][:2] != stamp
                  for path, stamp in current.items())
    metrics.pending.set(pending)
    for path, stamp in sorted(current.items()):
        record = saved.get(path)
        if record and record[:2] == stamp:
            if record[2] is not None:
                success = False
            continue
        # Файл должен оставаться неизменным между двумя проверками.
        if previous.get(path) != stamp:
            continue
        try:
            with metrics.duration.time():
                if not process(db, path, stamp, record):
                    success = False
        except (OSError, sqlite3.Error) as exc:
            metrics.retries.inc()
            log.error("%s: %s", path.name, exc)
            success = False
    if pending:
        metrics.update_database_metrics(db)
    return success
