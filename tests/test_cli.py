"""Command parser, batch mode and interactive menu (end-to-end)."""

# os.path for the scenario files.
import os
# Unit-test framework.
import unittest

# Code under test.
# The program entry point (main.main).
import main
# Command processor, menu loop and tokenizer.
from flightsched.cli import CommandProcessor, run_interactive, tokenize
# Helpers.
# Official CSV path and project root.
from tests.helpers import OFFICIAL_CSV, ROOT


def processor():
    """CommandProcessor whose output is collected in a list."""
    # Collected lines.
    lines = []
    # Processor writing into the list.
    proc = CommandProcessor(out=lines.append)
    # Both.
    return proc, lines


class TestCli(unittest.TestCase):
    """Commands produce the expected text and readable errors."""

    def test_tokenize_quoted_and_unquoted_timestamps(self):
        # Quoted and unquoted forms give the same tokens.
        self.assertEqual(tokenize('MASS_CANCEL "2026-11-27 14:00" 2026-11-27 15:00'),
                         ["MASS_CANCEL", "2026-11-27 14:00", "2026-11-27 15:00"])
        # Comments after # are ignored.
        self.assertEqual(tokenize("STATS  # show numbers"), ["STATS"])

    def test_closure_report_text(self):
        # Fresh processor.
        proc, lines = processor()
        # Load and run scenario A.
        proc.execute(f'LOAD "{OFFICIAL_CSV}"')
        # Scenario A.
        proc.execute('RUNWAY_CLOSURE R1 "2026-11-27 09:00" "2026-11-27 11:00"')
        # Totals line printed exactly.
        self.assertIn("Totals: affected=18 delayed=1 cancelled=17 total_delay_minutes=114", lines)
        # STATS ends with a consistency verdict.
        proc.execute("STATS")
        # Verdict.
        self.assertEqual(lines[-1], "Consistency: OK")
        # No errors.
        self.assertEqual(proc.errors, 0)

    def test_errors_are_meaningful(self):
        # Fresh processor.
        proc, lines = processor()
        # Several invalid commands.
        for cmd in ("FLY ME", "FIND", "LIST_RUNWAY R9", 'CHECK_CONFLICT R1 "2026-11-27 9:00" "2026-11-27 09:05"',
                    'CHECK_CONFLICT R1 "2026-11-27 10:00" "2026-11-27 09:00"', 'MASS_CANCEL "unclosed',
                    "LOAD no_such_file.csv", "TRACE MAYBE"):
            # Each must fail politely.
            proc.execute(cmd)
        # Eight errors counted.
        self.assertEqual(proc.errors, 8)
        # Every printed line is an ERROR line with a reason.
        self.assertTrue(all(line.startswith("ERROR: ") and len(line) > 10 for line in lines))
        # Specific messages.
        text = "\n".join(lines)
        # Unknown command, usage, runway, timestamp format, interval order.
        for fragment in ("unknown command", "usage: FIND", "unknown runway", "malformed timestamp",
                         "start must be before end"):
            # Present.
            self.assertIn(fragment, text)

    def test_batch_scenario_files_run_cleanly(self):
        # Scenario files are written relative to the project root.
        cwd = os.getcwd()
        # Run from the root.
        os.chdir(ROOT)
        # Restore afterwards.
        self.addCleanup(os.chdir, cwd)
        # Each official scenario file.
        for name in ("scenario_a.txt", "scenario_b.txt", "scenario_c.txt", "demo_all.txt"):
            # Collect output to keep the test log clean.
            proc, lines = processor()
            # Run the file.
            proc.run_file(os.path.join("scenarios", name))
            # demo_all.txt deliberately contains 3 failing commands (missing id, conflict, removed id).
            self.assertEqual(proc.errors, 3 if name == "demo_all.txt" else 0, name)

    def test_main_batch_exit_status(self):
        # Run from the root.
        cwd = os.getcwd()
        # Change directory.
        os.chdir(ROOT)
        # Restore afterwards.
        self.addCleanup(os.chdir, cwd)
        # Silence stdout during the run.
        import contextlib, io
        # Capture output.
        with contextlib.redirect_stdout(io.StringIO()):
            # Clean scenario -> 0.
            self.assertEqual(main.main([os.path.join("scenarios", "scenario_c.txt")]), 0)

    def test_interactive_menu_emergency_accept(self):
        # Scripted answers: load (default path), scenario B with defaults, accept, exit.
        answers = iter(["1", OFFICIAL_CSV, "10", "", "", "", "", "", "", "", "", "y", "0"])
        # Fresh processor.
        proc, lines = processor()
        # Run the menu with fake input.
        run_interactive(proc, read=lambda prompt: next(answers))
        # EM90001 was inserted at the offered slot.
        self.assertEqual(proc.system.find("EM90001").start.strftime("%H:%M"), "23:20")
        # The executed command line was echoed for learning the batch syntax.
        self.assertTrue(any(line.startswith("> EMERGENCY_INSERT EM90001") for line in lines))


# Allow running this file directly.
if __name__ == "__main__":
    # Run.
    unittest.main()
