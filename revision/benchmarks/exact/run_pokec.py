"""Run Pokec's KLU benchmark with a deadline starting at operator assembly."""
import argparse
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Thread
import time

BUDGET_SECONDS = 3600.0


def read_output(pipe, records):
    with pipe:
        for line in pipe:
            records.put((time.monotonic(), line.rstrip("\n")))
    records.put((time.monotonic(), None))


def stop_child(child):
    if child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=3)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def run_pokec(julia, data_dir):
    script = Path(__file__).with_name("pokec.jl")
    command = [julia, "--startup-file=no", "--history-file=no", "-t", "10",
               str(script), str(data_dir)]
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    records = Queue()
    Thread(target=read_output, args=(child.stdout, records), daemon=True).start()
    started = None
    deadline = None
    phase = "startup"
    timed = None
    try:
        while True:
            timeout = None if deadline is None else max(0, deadline - time.monotonic())
            try:
                observed, line = records.get(timeout=timeout)
            except Empty:
                print(f"STATUS\tPokec\tbudget_exhausted\t{phase}\t{BUDGET_SECONDS:g}\t"
                      f"{time.monotonic() - started:.9f}", flush=True)
                return 0
            if line is None:
                return child.wait()
            print(line, flush=True)
            fields = line.split("\t")
            if fields[0] == "PHASE":
                phase = fields[1]
                if phase == "build":
                    started = observed
                    deadline = started + BUDGET_SECONDS
            elif fields[0] == "TIMED":
                timed = float(fields[1])
                if timed > BUDGET_SECONDS:
                    print(f"STATUS\tPokec\tbudget_exhausted\t{phase}\t{BUDGET_SECONDS:g}\t{timed:.9f}",
                          flush=True)
                    return 0
                deadline = None  # Residual verification is outside the timing.
    finally:
        stop_child(child)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--julia", default="julia")
    args = parser.parse_args()
    return run_pokec(args.julia, args.data_dir)


if __name__ == "__main__":
    raise SystemExit(main())
