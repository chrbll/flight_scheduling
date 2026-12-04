"""Shared test helpers (paths, flight factory, temporary CSV files)."""

# os.path builds paths that work on every operating system.
import os
# tempfile creates throw-away files for CSV tests.
import tempfile
# datetime builds timestamps for hand-made flights.
from datetime import datetime

# Flight class used by the factory below.
from flightsched.models import CSV_FIELDS, Flight

# Folder that contains this file (tests/).
HERE = os.path.dirname(os.path.abspath(__file__))
# Project root (one level up).
ROOT = os.path.dirname(HERE)
# The official data file copied unchanged into data/.
OFFICIAL_CSV = os.path.join(ROOT, "data", "airport_flights.csv")
# Date of the official scenarios.
DAY = "2026-11-27"


def ts(hhmm, day=DAY):
    """'09:00' -> datetime(2026, 11, 27, 9, 0)."""
    # Parse the full text with the standard library (independent of models.parse_ts).
    return datetime.strptime(f"{day} {hhmm}", "%Y-%m-%d %H:%M")


def make_flight(fid, start, end, runway="R1", priority=2, status="SCHEDULED"):
    """Hand-made Flight with times given as 'HH:MM'."""
    # Airline = first two characters of the id; fixed airports.
    return Flight(fid, fid[:2], "AAA", "BBB", runway, ts(start), ts(end), priority, status)


def write_csv(rows, header=None):
    """Write a temporary CSV (header + rows as lists of strings) and return its path."""
    # Create a named file that survives closing (delete=False); the caller removes it.
    handle = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8", newline="")
    # Header line (the official one unless the test wants a broken header).
    handle.write(",".join(header or CSV_FIELDS) + "\n")
    # Data lines.
    for row in rows:
        # Join fields with commas.
        handle.write(",".join(row) + "\n")
    # Flush and close the file.
    handle.close()
    # Path for load_csv / AirportSystem.load.
    return handle.name


def row(fid, start, end, runway="R1", priority="2", status="SCHEDULED"):
    """One CSV data row with times 'HH:MM' on the official day."""
    # Nine fields in schema order.
    return [fid, fid[:2], "AAA", "BBB", runway, f"{DAY} {start}", f"{DAY} {end}", priority, status]
