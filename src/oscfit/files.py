import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .fit import Fit


def report_json(fit: Fit) -> str:
    report = asdict(fit) | {"period_s": fit.period_s, "quality_factor": fit.quality_factor}
    return json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def read_csv(path: str | Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Прочитать столбцы time_s и displacement из CSV."""
    time, displacement = [], []
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        if next(reader, None) != ["time_s", "displacement"]:
            raise ValueError("Первая строка CSV должна быть time_s,displacement.")
        for row in reader:
            if not row:
                continue
            try:
                moment, value = map(float, row)
            except ValueError as exc:
                raise ValueError(f"В строке {reader.line_num} нужны два числа через запятую.") from exc
            time.append(moment)
            displacement.append(value)
    return np.array(time), np.array(displacement)
