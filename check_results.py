"""Проверка тестов и сохранённых результатов без вызовов внешних API."""
import os
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def results():
    records = (ROOT / "results/runs.jsonl").read_text("utf8")
    runs = list(map(json.loads, records.splitlines()))
    print("Число ответов:", len(runs))
    for row in runs:
        if row["id"] == "q10":
            ids = [item["chunk_id"] for item in row["retrieved"]]
            print("k =", row["k"], "  источники:", *ids)
    sample = next(r for r in runs if r["id"] == "q01" and r["k"] == 4)
    print("Вопрос q01:", sample["question"])
    print(sample["answer"])
    print("Источник S1:", sample["retrieved"][0]["chunk_id"])


def check():
    run = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=ROOT, capture_output=True, encoding="utf8", errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    print(run.stderr.strip())
    run.check_returncode()
    print("\nПроверка по сохранённым файлам")
    results()


def save_report(number):
    import contextlib
    import io
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        print(f"ЛР {number}  |  python main.py --check")
        check()
    print(output.getvalue(), end="")
    (ROOT / f"LLM{number}_check.txt").write_text(output.getvalue(), encoding="utf8")
