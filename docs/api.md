# Пример на Python

```python
from oscfit import fit_signal, read_csv

t, x = read_csv("examples/demo.csv")
fit = fit_signal(t, x)
print(fit.period_s, fit.damping_per_s)
curve = fit.predict(t)
```

`read_csv` возвращает два массива NumPy — время и отклонение.
`fit_signal` принимает два одномерных массива одинаковой длины и возвращает результат подбора `fit`.
`fit.predict(t)` вычисляет отклонение по модели в моменты времени `t`.

При запуске из терминала программа сохраняет значения полей `fit` в `fit.json`.

| Поле | Что означает |
|---|---|
| `period_s`, `frequency_hz` | Период в секундах и частота в герцах |
| `damping_per_s` | Коэффициент затухания, с⁻¹ |
| `amplitude`, `offset` | Начальная амплитуда и положение равновесия |
| `start_s`, `phase_rad` | Время первого замера в секундах и фаза в этот момент в радианах |
| `quality_factor` | Добротность |
| `period_std_s`, `damping_std_per_s` | Погрешности периода и затухания |
| `rmse`, `r_squared` | Среднеквадратичная ошибка и коэффициент определения R² |
| `warnings` | Предупреждения при подборе |

При нулевом затухании `quality_factor` равен `None`. Погрешности тоже принимают значение `None`, если их не удалось надёжно оценить. В JSON этим значениям соответствует `null`.

Если файл не открывается, `read_csv` выдаёт `OSError`. При неверном формате, неподходящих данных или неудачном подборе возникает `ValueError`.

## Сборка и тесты

После установки пакета сборку и тесты можно запустить из папки проекта.

```bash
python -m pip wheel --no-deps . -w dist
python -m pip install pytest
python -m pytest
```
