"""Flight record, timestamp helpers and the validating CSV loader.

Nothing in this module implements a graded algorithm; it turns raw text into
validated Flight objects so every other module can trust its input.
"""

# csv: the standard-library CSV reader. It only splits lines into fields;
# no graded algorithm depends on it.
import csv
# re: regular expressions, used for strict format checks of timestamps and codes.
import re
# datetime holds a point in time; timedelta holds a duration (end - start).
from datetime import datetime, timedelta

# The one accepted timestamp format: YYYY-MM-DD HH:MM (24-hour clock).
TS_FORMAT = "%Y-%m-%d %H:%M"
# strptime alone would accept "2026-11-27 9:5"; this regex demands exactly
# 4-2-2 digits, one space, then 2:2 digits, so malformed text is rejected.
_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
# flight_id / airline / airport codes: one or more ASCII letters or digits only.
_CODE_RE = re.compile(r"^[A-Za-z0-9]+$")

# The five legal runway names, in order.
VALID_RUNWAYS = ("R1", "R2", "R3", "R4", "R5")
# The three legal status values.
VALID_STATUSES = ("SCHEDULED", "DELAYED", "CANCELLED")
# The exact header the official CSV must have, in this order.
CSV_FIELDS = ["flight_id", "airline", "origin", "destination", "runway",
              "start_time", "end_time", "priority", "status"]

# Recovery and slot searches advance in 5-minute steps.
SLOT = timedelta(minutes=5)
# A recovered flight may start at most 120 minutes after its original start.
MAX_DELAY = timedelta(minutes=120)


class FlightError(ValueError):
    """Raised for any invalid flight field (bad timestamp, runway, priority...)."""


def parse_ts(text):
    """Convert 'YYYY-MM-DD HH:MM' into a datetime, or raise FlightError."""
    # Remove surrounding spaces/quotes a user may have typed around the value.
    text = text.strip().strip('"').strip("'")
    # Reject anything whose shape is not exactly YYYY-MM-DD HH:MM.
    if not _TS_RE.match(text):
        # Explain the expected format in the error so the user can fix it.
        raise FlightError(f"malformed timestamp {text!r}; expected YYYY-MM-DD HH:MM")
    # The shape is right; strptime now checks the values themselves.
    try:
        # Build the datetime (fails for month 13, hour 25, Feb 30, ...).
        return datetime.strptime(text, TS_FORMAT)
    # strptime signals impossible values with ValueError.
    except ValueError:
        # Re-raise as our own error type; 'from None' hides the noisy original.
        raise FlightError(f"invalid date/time value {text!r}") from None


def fmt_ts(dt):
    """Format a datetime back into 'YYYY-MM-DD HH:MM' (None prints as '-')."""
    # Cancelled flights have no new time, so None is shown as a dash.
    return "-" if dt is None else dt.strftime(TS_FORMAT)


def minutes(delta):
    """Whole minutes in a timedelta (e.g. a delay or a duration)."""
    # total_seconds() covers days too; // 60 turns seconds into whole minutes.
    return int(delta.total_seconds() // 60)


class Flight:
    """One flight. The registry and the runway BST both point to the SAME object."""

    # __slots__ fixes the attribute set: less memory, and typos raise errors.
    __slots__ = ("flight_id", "airline", "origin", "destination", "runway",
                 "start", "end", "priority", "status",
                 "original_start", "original_end")

    def __init__(self, flight_id, airline, origin, destination, runway,
                 start, end, priority, status="SCHEDULED"):
        # Unique, case-sensitive identifier such as 'B610505'.
        self.flight_id = flight_id
        # Airline code such as 'B6'.
        self.airline = airline
        # Origin airport code such as 'ATL'.
        self.origin = origin
        # Destination airport code such as 'DEN'.
        self.destination = destination
        # Runway name, one of R1..R5.
        self.runway = runway
        # Current start of runway occupancy (changes when the flight is delayed).
        self.start = start
        # Current end of occupancy; the interval is half-open [start, end).
        self.end = end
        # 1 = highest priority, 3 = lowest.
        self.priority = priority
        # SCHEDULED, DELAYED or CANCELLED.
        self.status = status
        # Start as loaded from the CSV; never changes. Used for delay limits,
        # recovery ordering and the disruption analysis.
        self.original_start = start
        # End as loaded from the CSV; kept for reports.
        self.original_end = end

    @property
    def duration(self):
        """Occupancy length computed from the row itself (never hard-coded)."""
        # end - start is a timedelta, e.g. 5 minutes for the official file.
        return self.end - self.start

    @property
    def key(self):
        """BST key: (start_time, flight_id). The id breaks ties between equal starts."""
        # Tuples compare element by element, so this orders by time then by id.
        return (self.start, self.flight_id)

    @property
    def active(self):
        """True if the flight still occupies its runway (not cancelled)."""
        # Only cancelled flights are absent from the runway BSTs.
        return self.status != "CANCELLED"

    def delay_minutes(self):
        """Minutes between the original start and the current start."""
        # Positive when the flight was moved later.
        return minutes(self.start - self.original_start)

    def describe(self):
        """One-line human-readable summary used by FIND and LIST_RUNWAY."""
        # f-string with fixed widths so listings line up in columns.
        return (f"{self.flight_id:<8} {self.airline:<3} {self.origin}->{self.destination} "
                f"{self.runway} [{fmt_ts(self.start)}, {fmt_ts(self.end)}) "
                f"pri={self.priority} {self.status}")

    def __repr__(self):
        """Short representation used when debugging."""
        # Shows the id, runway and start so lists of flights are readable.
        return f"Flight({self.flight_id}, {self.runway}, {fmt_ts(self.start)})"


def _check_code(value, field):
    """Validate an alphanumeric code field and return it."""
    # Trim spaces the CSV or the user may have left around the value.
    value = value.strip()
    # Empty strings and characters like '-', ' ' or '#' are rejected.
    if not _CODE_RE.match(value):
        # Name the field so the user knows which column is wrong.
        raise FlightError(f"{field} must be a non-empty alphanumeric code, got {value!r}")
    # Hand back the cleaned value.
    return value


def build_flight(flight_id, airline, origin, destination, runway,
                 start_text, end_text, priority_text, status_text="SCHEDULED"):
    """Validate raw text fields and build a Flight. Raises FlightError on any problem."""
    # flight_id must be alphanumeric; it stays case-sensitive (no upper()).
    flight_id = _check_code(flight_id, "flight_id")
    # airline code check.
    airline = _check_code(airline, "airline")
    # origin airport check.
    origin = _check_code(origin, "origin")
    # destination airport check.
    destination = _check_code(destination, "destination")
    # Runway names are matched case-insensitively ('r1' -> 'R1').
    runway = runway.strip().upper()
    # Only R1..R5 exist.
    if runway not in VALID_RUNWAYS:
        # Report the bad value and the legal ones.
        raise FlightError(f"runway must be one of {', '.join(VALID_RUNWAYS)}, got {runway!r}")
    # Parse the start timestamp strictly.
    start = parse_ts(start_text)
    # Parse the end timestamp strictly.
    end = parse_ts(end_text)
    # Intervals must have positive length: start < end.
    if not start < end:
        # Equal or reversed times are rejected.
        raise FlightError(f"start_time must be before end_time ({start_text} >= {end_text})")
    # Priority must be the integer text '1', '2' or '3'.
    priority_text = str(priority_text).strip()
    # Exact membership test rejects '1.0', '-1', '01', 'high' before int() is called.
    if priority_text not in ("1", "2", "3"):
        # Report the bad value.
        raise FlightError(f"priority must be 1, 2 or 3, got {priority_text!r}")
    # Convert the validated text to an int.
    priority = int(priority_text)
    # Status is matched case-insensitively.
    status = status_text.strip().upper()
    # Only the three documented statuses are allowed.
    if status not in VALID_STATUSES:
        # Report the bad value.
        raise FlightError(f"status must be one of {', '.join(VALID_STATUSES)}, got {status!r}")
    # Every field is valid: build and return the Flight object.
    return Flight(flight_id, airline, origin, destination, runway, start, end, priority, status)


def load_csv(path):
    """Read and validate a flight CSV.

    Returns (rows, errors):
      rows   - list of (line_number, Flight) for every row that passed field validation
      errors - list of 'line N: reason' strings for rows that failed
    Duplicate ids and runway overlaps are detected later by the engine, because
    they depend on the other rows, not on one row alone. The file is only read,
    never written, so the official CSV stays unchanged.
    """
    # Valid rows collected here.
    rows = []
    # Error messages collected here.
    errors = []
    # newline='' is what the csv module requires; utf-8-sig drops a BOM if present.
    with open(path, newline="", encoding="utf-8-sig") as handle:
        # csv.reader yields each line as a list of strings.
        reader = csv.reader(handle)
        # The first line must be the header; None means the file is empty.
        header = next(reader, None)
        # An empty file cannot be loaded at all.
        if header is None:
            # Raise instead of returning: nothing can be recovered.
            raise FlightError(f"{path}: file is empty")
        # Compare the header (spaces trimmed) with the fixed schema.
        if [h.strip() for h in header] != CSV_FIELDS:
            # A wrong header means the columns cannot be trusted.
            raise FlightError(f"{path}: header must be {','.join(CSV_FIELDS)}")
        # Data starts on line 2 of the file; enumerate counts lines for us.
        for line_no, row in enumerate(reader, start=2):
            # Skip completely blank lines (e.g. a trailing newline).
            if not row or all(not cell.strip() for cell in row):
                # Nothing to validate on this line.
                continue
            # Each row must have exactly nine fields.
            if len(row) != len(CSV_FIELDS):
                # Record the problem and move on to the next line.
                errors.append(f"line {line_no}: expected {len(CSV_FIELDS)} fields, got {len(row)}")
                # Skip this row.
                continue
            # Validate the nine fields.
            try:
                # *row unpacks the list into the nine arguments of build_flight.
                rows.append((line_no, build_flight(*row)))
            # Any validation failure becomes a line-numbered error message.
            except FlightError as exc:
                # Keep loading the rest of the file.
                errors.append(f"line {line_no}: {exc}")
    # Return both lists to the caller (the engine).
    return rows, errors
