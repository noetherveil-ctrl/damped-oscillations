import json

from prometheus_client import Counter, Gauge, Histogram


processed = Counter("oscfit_files", "Files processed since startup", ["status"])
successes = processed.labels("ok")
errors = processed.labels("error")
retries = Counter("oscfit_retries", "Temporary read or database errors")
pending = Gauge("oscfit_pending_files", "Files waiting for a result")
duration = Histogram("oscfit_processing_seconds", "Time to process one file")

saved = Gauge("oscfit_saved_files", "Files in SQLite", ["status"])
period = Gauge("oscfit_period_seconds", "Last fitted period")
damping = Gauge("oscfit_damping_per_second", "Last fitted damping coefficient")
rmse = Gauge("oscfit_rmse", "Last root mean square error")
last_success = Gauge("oscfit_last_success_timestamp_seconds", "Time of the last successful fit")


def update_database_metrics(db):
    total, failed = db.execute("SELECT COUNT(*), COUNT(error) FROM results").fetchone()
    saved.labels("ok").set(total - failed)
    saved.labels("error").set(failed)
    row = db.execute("""
        SELECT report, strftime('%s', processed_at) FROM results
        WHERE report IS NOT NULL ORDER BY processed_at DESC, rowid DESC LIMIT 1
    """).fetchone()
    if row:
        report = json.loads(row[0])
        period.set(report["period_s"])
        damping.set(report["damping_per_s"])
        rmse.set(report["rmse"])
        last_success.set(float(row[1]))
    else:
        for metric in (period, damping, rmse, last_success):
            metric.set(float("nan"))
