#!/usr/bin/env python3
"""Entry point.

  python main.py                         interactive numbered menu
  python main.py scenarios/scenario_a.txt   batch mode (runs a command file)
  python main.py --load data/airport_flights.csv   menu with data pre-loaded
  python main.py --trace FILE            batch mode with TRACE ON from the start
"""

# argparse: command-line options.
import argparse
# sys.exit: return the exit status to the shell.
import sys

# The command processor and the menu loop.
from flightsched.cli import CommandProcessor, run_interactive


def main(argv=None):
    """Parse options, then run batch or interactive mode. Returns the exit status."""
    # Describe the options.
    parser = argparse.ArgumentParser(description="Flight Scheduling & Crisis Recovery Engine")
    # Optional command file -> batch mode.
    parser.add_argument("batch", nargs="?", help="command file to run (batch mode)")
    # Optional CSV to load first.
    parser.add_argument("--load", help="CSV file to LOAD before anything else")
    # TRACE from the start.
    parser.add_argument("--trace", action="store_true", help="start with TRACE ON")
    # Parse sys.argv (or the given list in tests).
    args = parser.parse_args(argv)
    # One processor for the whole session.
    processor = CommandProcessor()
    # Switch tracing on if requested.
    if args.trace:
        # Same as typing TRACE ON.
        processor.execute("TRACE ON")
    # Pre-load data if requested.
    if args.load:
        # Same as typing LOAD; quoted so paths with spaces work.
        processor.execute(f'LOAD "{args.load}"')
    # Batch mode.
    if args.batch:
        # Run every command in the file.
        processor.run_file(args.batch)
        # Non-zero exit status if any command failed.
        return 1 if processor.errors else 0
    # Interactive mode.
    run_interactive(processor)
    # Normal exit.
    return 0


# Run only when executed as a script, not when imported by tests.
if __name__ == "__main__":
    # Hand the status to the shell.
    sys.exit(main())
