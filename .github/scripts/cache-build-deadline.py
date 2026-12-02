#!/usr/bin/env python3
"""Run one compilation slice, stopping all writers before a ccache checkpoint."""

import argparse
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


CHECKPOINT_SECONDS = 110 * 60


def set_checkpoint(value: bool) -> None:
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.write(f"checkpoint={'true' if value else 'false'}\n")


def signal_process_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def wait_for_macos_group(pgid: int, seconds: float) -> list[str]:
    deadline = time.monotonic() + seconds
    while True:
        processes = subprocess.check_output(
            ["/bin/ps", "-ax", "-o", "pgid=", "-o", "pid=", "-o", "state="], text=True, timeout=5,
        )
        remaining = []
        for row in processes.splitlines():
            group, pid, state = row.split()
            if int(group) == pgid and not state.startswith("Z"):
                remaining.append(f"{pid}/{state}")
        if not remaining:
            return remaining
        delay = deadline - time.monotonic()
        if delay <= 0:
            return remaining
        time.sleep(min(0.1, delay))


def stop_macos_group(pgid: int) -> None:
    for sig, seconds in ((signal.SIGTERM, 2), (signal.SIGKILL, 5)):
        denied = None
        try:
            signal_process_group(pgid, sig)
        except PermissionError as error:
            # XNU can deny a group signal while members are exiting. Wait for
            # those processes to disappear or become zombies before saving.
            denied = error
        remaining = wait_for_macos_group(pgid, seconds)
        if not remaining:
            return
    raise RuntimeError(f"Compiler process group {pgid} did not stop (PID/state: {', '.join(remaining)})") from denied


def stop_tree(process) -> None:
    if os.name == "nt":
        process.stop_tree()
    elif sys.platform == "darwin":
        # Keep the leader unreaped until the group is drained so its PID cannot
        # be reused while we are still signalling the group it created.
        stop_macos_group(process.pid)
        process.wait(timeout=5)
        return
    else:
        signal_process_group(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        # The leader may exit before compiler children, including children that
        # ignore SIGTERM. Always terminate the remaining process group as well.
        signal_process_group(process.pid, signal.SIGKILL)
    process.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=CHECKPOINT_SECONDS)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("expected a build command after --")
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")

    if os.name == "nt":
        from windows_build_process import WindowsBuildProcess
        process = WindowsBuildProcess(command)
    else:
        process = subprocess.Popen(command, start_new_session=True)
    checkpoint = False
    try:
        try:
            result = process.wait(timeout=args.seconds)
        except subprocess.TimeoutExpired:
            # A naturally failing build at the interval boundary is still a failure,
            # not permission to replace a healthy cache.
            result = process.poll()
            if result is None:
                stop_tree(process)
                checkpoint = True
                result = 0
        except BaseException:
            stop_tree(process)
            raise
    finally:
        if os.name == "nt":
            process.close()
    # Windows close also confirms that normal/failed builds left no writers.
    # No output is published when shutdown or handle cleanup fails.
    set_checkpoint(checkpoint)
    if checkpoint:
        print("Compilation slice ended; compiler tree stopped for ccache checkpoint.", flush=True)
    return result


if __name__ == "__main__":
    sys.exit(main())
