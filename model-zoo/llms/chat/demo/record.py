"""Runs the chat bot in a pseudo terminal, types a scenario and records the
output as an asciicast v2 file (also playable with `asciinema play`).

POSIX only (pty); on Windows run it with Cygwin's python3:

    python3 record.py demo.cast --scenario scenario.txt -- ./chat --seed 7

Scenario lines (# starts a comment):
    wait            until the chat reads input again (after an answer, ...)
    type TEXT       types TEXT like a person
    key NAME        enter, alt-enter, ctrl-c, ctrl-d, ctrl-l, up, down, left,
                    right, tab, backspace
    sleep SECONDS
"""

from __future__ import annotations

import argparse
import codecs
import fcntl
import json
import os
import pty
import random
import select
import struct
import sys
import tempfile
import termios
import time

KEYS = {
    "enter": "\r",
    "alt-enter": "\x1b\r",
    "ctrl-c": "\x03",
    "ctrl-d": "\x04",
    "ctrl-l": "\x0c",
    "up": "\x1b[A",
    "down": "\x1b[B",
    "left": "\x1b[D",
    "right": "\x1b[C",
    "tab": "\t",
    "backspace": "\x7f",
}
# The chat's line editor switches bracketed paste on when it starts reading.
READY = b"\x1b[?2004h"


class Session:
    def __init__(self, command: list[str], cols: int, rows: int) -> None:
        pid, fd = pty.fork()
        if pid == 0:
            fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
            os.environ["TERM"] = "xterm-256color"
            os.environ["HOME"] = tempfile.mkdtemp()  # keep the user's input history out
            os.environ.pop("NO_COLOR", None)
            os.execvp(command[0], command)
        self.pid, self.fd = pid, fd
        self.start = time.monotonic()
        self.events: list[list[object]] = []
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.tail = b""
        self.ready_seen = 0
        self.ready_used = 0
        self.closed = False

    def pump(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while not self.closed:
            left = end - time.monotonic()
            if left <= 0:
                return
            readable, _, _ = select.select([self.fd], [], [], left)
            if not readable:
                return
            try:
                data = os.read(self.fd, 65536)
            except OSError:
                data = b""
            if not data:
                self.closed = True
                return
            self.events.append(
                [
                    round(time.monotonic() - self.start, 4),
                    "o",
                    self.decoder.decode(data),
                ]
            )
            window = self.tail + data
            self.ready_seen += window.count(READY) - self.tail.count(READY)
            self.tail = window[-(len(READY) - 1) :]

    def wait_ready(self, timeout: float) -> None:
        end = time.monotonic() + timeout
        while self.ready_seen <= self.ready_used and not self.closed:
            if time.monotonic() > end:
                sys.exit(f"timeout: the chat did not ask for input within {timeout} s")
            self.pump(0.1)
        self.ready_used = self.ready_seen
        self.pump(0.05)

    def send(self, text: str, pause: float) -> None:
        os.write(self.fd, text.encode())
        self.pump(pause)


def run(session: Session, scenario: list[str], timeout: float) -> None:
    for raw in scenario:
        if raw.startswith("type "):  # typed text may contain "#"
            verb, arg = "type", raw[5:].rstrip("\n")
        else:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            verb, _, arg = line.partition(" ")
        if verb == "wait":
            session.wait_ready(timeout)
        elif verb == "type":
            for char in arg:
                session.send(
                    char, random.uniform(0.03, 0.09) + (0.15 if char in ".,?!" else 0)
                )
        elif verb == "key":
            session.send(KEYS[arg], 0.15)
        elif verb == "sleep":
            session.pump(float(arg))
        else:
            sys.exit(f"unknown scenario line: {raw!r}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cast", help="output .cast file")
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--cols", type=int, default=100)
    parser.add_argument("--rows", type=int, default=30)
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="seconds a 'wait' may take (default 300)",
    )
    parser.add_argument("--title", default="chat")
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()
    random.seed(1)
    with open(args.scenario, encoding="utf-8") as f:
        scenario = f.readlines()
    session = Session(args.command, args.cols, args.rows)
    run(session, scenario, args.timeout)
    session.pump(10.0)
    os.waitpid(session.pid, 0)
    with open(args.cast, "w", encoding="utf-8") as f:
        header = {
            "version": 2,
            "width": args.cols,
            "height": args.rows,
            "timestamp": int(time.time()),
            "title": args.title,
            "env": {"TERM": "xterm-256color"},
        }
        f.write(json.dumps(header) + "\n")
        for event in session.events:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    print(f"{args.cast}: {len(session.events)} events, {session.events[-1][0]:.1f} s")


if __name__ == "__main__":
    main()
