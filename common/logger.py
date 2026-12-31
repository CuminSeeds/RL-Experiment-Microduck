"""Structured CSV + JSONL experiment telemetry logger."""

from __future__ import annotations

import csv
import json
import os
import time
from typing import Any, Dict


class MetricsLogger:
    """Append-only JSONL + normalized CSV logger for training & debugging diagnostics."""

    def __init__(self, log_dir: str, filename: str = "metrics") -> None:
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.jsonl_path = os.path.join(self.log_dir, f"{filename}.jsonl")
        self.csv_path = os.path.join(self.log_dir, f"{filename}.csv")
        self._records: list[dict[str, Any]] = []
        self._start_time = time.perf_counter()

        # Truncate fresh files on init
        open(self.jsonl_path, "w", encoding="utf-8").close()

    def log(self, row: Dict[str, Any]) -> None:
        record = {"wall_time_s": round(time.perf_counter() - self._start_time, 3)}
        for k, v in row.items():
            if hasattr(v, "item"):
                v = v.item()
            record[k] = v
        self._records.append(record)
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def flush_csv(self) -> None:
        if not self._records:
            return
        keys: list[str] = []
        seen = set()
        for r in self._records:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        with open(self.csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self._records)
