# Пример на Python

```python
from oscfit import fit_signal, read_csv

t, x = read_csv("examples/demo.csv")
fit = fit_signal(t, x)
print(fit.period_s, fit.damping_per_s)
curve = fit.predict(t)
```

`read_csv` возвращает два массива NumPy — время и отклонение.
`fit_signal` подбирает кривую по этим массивам, а `fit.predict(t)` даёт её значения в точках `t`.

Для одного CSV программа записывает поля `fit` в `fit.json`.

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

При нулевом затухании вместо добротности стоит `None`. Так же отмечены погрешности, которые не удалось оценить. В JSON это `null`.

Если файл не открывается, возникает `OSError`. При ошибке в данных или подборе — `ValueError`.

## Обработка папки

Для разовой проверки подойдёт папка `examples` из проекта.

```bash
python -m oscfit --once examples -o result
```

`--once` проверяет папку дважды и завершает работу. Код выхода 0 означает успех, 1 — ошибку обработки или изменение файлов между проверками.

С `--watch` программа ждёт новые файлы до нажатия Ctrl+C. По умолчанию пауза между проверками — 2 секунды. Для паузы в 5 секунд достаточно добавить `--interval 5`.

Если добавить `--metrics-port 8000`, метрики будут доступны на `http://localhost:8000/metrics`.
После перезапуска счётчики начнутся с нуля, а число записей и последний удачный расчёт программа возьмёт из базы.

В таблице `results` хранятся путь к файлу, время обработки в UTC (`processed_at`) и результат или ошибка. Так можно вывести период и затухание для всей серии.

```python
import json
import sqlite3

db = sqlite3.connect("result/results.sqlite3")
for path, report, error in db.execute("SELECT path, report, error FROM results ORDER BY path"):
    if error is not None:
        print(path, error)
    else:
        fit = json.loads(report)
        print(path, fit["period_s"], fit["damping_per_s"])
db.close()
```

График можно построить отдельно для нужного файла, например `python -m oscfit examples/demo.csv`.

### Перезапуск на Linux

Для автоматического перезапуска подойдёт systemd. В файле `/etc/systemd/system/oscfit.service` нужно указать свои пути и пользователя с правом читать данные и сохранять результаты.

```ini
[Unit]
Description=Oscilloscope data processing
After=local-fs.target

[Service]
User=experiment
ExecStart=/opt/oscfit/.venv/bin/python -m oscfit --watch /data/input -o /data/result
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
```

### Запуск службы и просмотр журнала

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now oscfit
journalctl -u oscfit
```

## Сборка и тесты

```bash
python -m pip wheel --no-deps . -w dist
python -m pip install pytest
python -m pytest
```
