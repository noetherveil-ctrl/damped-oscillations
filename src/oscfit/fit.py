from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.fft import next_fast_len, rfft, rfftfreq
from scipy.optimize import least_squares
from scipy.signal import find_peaks


@dataclass(frozen=True)
class Fit:
    start_s: float
    amplitude: float
    damping_per_s: float
    frequency_hz: float
    phase_rad: float
    offset: float
    rmse: float
    r_squared: float
    period_std_s: float | None
    damping_std_per_s: float | None
    warnings: tuple[str, ...]

    @property
    def period_s(self) -> float:
        return 1 / self.frequency_hz

    @property
    def quality_factor(self) -> float | None:
        if self.damping_per_s == 0:
            return None
        omega = 2 * np.pi * self.frequency_hz
        return float(np.hypot(omega, self.damping_per_s) / (2 * self.damping_per_s))

    def predict(self, time_s: ArrayLike) -> NDArray[np.float64]:
        elapsed = np.asarray(time_s, dtype=float) - self.start_s
        return (self.offset + self.amplitude * np.exp(-self.damping_per_s * elapsed)
                * np.cos(2 * np.pi * self.frequency_hz * elapsed + self.phase_rad))


def _validate(time, signal):
    if time.ndim != 1 or signal.shape != time.shape or time.size < 32:
        raise ValueError("Нужно хотя бы 32 пары значений (время и отклонение).")
    if not (np.isfinite(time).all() and np.isfinite(signal).all()):
        raise ValueError("В измерениях есть NaN или бесконечность.")

    steps = np.diff(time)
    if np.any(steps <= 0):
        raise ValueError("Время должно строго возрастать.")
    step = (time[-1] - time[0]) / (time.size - 1)
    if not np.isfinite(step) or np.any(np.abs(steps / step - 1) > 0.01):
        raise ValueError("Шаг времени должен быть постоянным с точностью до 1%.")
    if np.ptp(signal) == 0:
        raise ValueError("Все отклонения одинаковые. Определить частоту нельзя.")


def _starting_frequencies(signal):
    # Частота здесь равна числу колебаний за всю запись.
    size = next_fast_len(4 * signal.size, real=True)
    spectrum = np.abs(rfft(signal * np.hanning(signal.size), n=size))
    cycles = rfftfreq(size, d=1 / (signal.size - 1))
    allowed = np.flatnonzero((cycles >= 2) & (cycles <= 0.45 * (signal.size - 1)))
    peaks = np.r_[allowed[0], find_peaks(spectrum[allowed])[0] + allowed[0], allowed[-1]]
    best = peaks[np.argsort(spectrum[peaks])[-3:]]
    return cycles[best]


def _fit_scaled(time, signal):
    def basis(damping, cycles):
        angle = 2 * np.pi * cycles * time
        envelope = np.exp(-damping * time)
        return np.column_stack((envelope * np.cos(angle),
                                envelope * np.sin(angle), np.ones_like(time)))

    def residual(params):
        damping, cycles, *coefficients = params
        return basis(damping, cycles) @ coefficients - signal

    lower = [0, 2, -np.inf, -np.inf, -np.inf]
    upper = [0.25 * (signal.size - 1), 0.45 * (signal.size - 1), np.inf, np.inf, np.inf]
    best = None
    for cycles in _starting_frequencies(signal):
        # Для каждой частоты нужны две начальные оценки затухания.
        for damping in (0.1, 3.0):
            coefficients = np.linalg.lstsq(basis(damping, cycles), signal, rcond=None)[0]
            result = least_squares(residual, [damping, cycles, *coefficients],
                                   bounds=(lower, upper), x_scale="jac", gtol=1e-13, max_nfev=250)
            if result.success and (best is None or result.cost < best.cost):
                best = result
    if best is None:
        raise ValueError("Подбор параметров не сошёлся.")
    return best


def _standard_errors(result, count):
    """Оценить погрешности параметров при независимых ошибках измерения."""
    _, singular, vectors = np.linalg.svd(result.jac, full_matrices=False)
    if singular[-1] <= singular[0] * 1e-10:
        return None
    variance = 2 * result.cost / (count - result.x.size)
    return np.sqrt(variance * np.sum((vectors.T / singular) ** 2, axis=1))


def fit_signal(time_s: ArrayLike, displacement: ArrayLike) -> Fit:
    """Подобрать затухающий косинус по времени и отклонению."""
    time = np.asarray(time_s, dtype=float)
    signal = np.asarray(displacement, dtype=float)
    _validate(time, signal)

    start = float(time[0])
    duration = float(time[-1] - start)
    centered = signal - signal[0]
    mean = float(centered.mean())
    centered -= mean
    scale = float(np.max(np.abs(centered)))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("Не удалось нормировать отклонения. Проверьте значения в столбце displacement.")
    normalized = centered / scale
    elapsed = (time - start) / duration
    result = _fit_scaled(elapsed, normalized)
    damping, cycles, cosine, sine, offset = result.x
    if damping < 1e-6:
        damping = 0.0
    angle = 2 * np.pi * cycles * elapsed
    predicted = offset + np.exp(-damping * elapsed) * (cosine * np.cos(angle) + sine * np.sin(angle))
    residuals = normalized - predicted
    squared_error = float(np.dot(residuals, residuals))
    r_squared = float(1 - squared_error / np.dot(normalized, normalized))

    warnings = []
    boundary = bool(np.any(result.active_mask)) or damping == 0
    if boundary:
        warnings.append("Один из параметров достиг границы диапазона. Проверьте длительность записи и шаг измерений.")
    if r_squared < 0.5:
        warnings.append("Модель плохо описывает измерения (R² < 0,5). Проверьте график остатков.")
    errors = None if boundary else _standard_errors(result, signal.size)
    if errors is None:
        warnings.append("Не удалось надёжно оценить погрешности.")

    return Fit(
        start_s=start,
        amplitude=float(scale * np.hypot(cosine, sine)),
        damping_per_s=float(damping / duration),
        frequency_hz=float(cycles / duration),
        phase_rad=float(np.arctan2(-sine, cosine)),
        offset=float(signal[0] + mean + scale * offset),
        rmse=float(scale * np.sqrt(squared_error / signal.size)),
        r_squared=r_squared,
        period_std_s=None if errors is None else float(duration * errors[1] / cycles**2),
        damping_std_per_s=None if errors is None else float(errors[0] / duration),
        warnings=tuple(warnings),
    )
