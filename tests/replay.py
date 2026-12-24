"""Replay the 85 synthetic pairs locally: python tests/replay.py [--limit 1].

replay.tsv is UTF-8, wrong<TAB>right, first 55 development pairs then 30
held-out pairs. Timings cover Suspects through applying included changes,
one composition at a time. Candidate counts include the original
character on each synthetic page. MISS/BROKE are evaluation results;
invalid data, missing scores and infrastructure failures exit nonzero.

Use --live instead to run the existing JevEval suite on a private scorer.
Use --staged to measure screening separately, including over-budget calls.
Both modes require the repo's local model, reading table, Python scorer
dependencies and the Windows x64 .NET Framework compiler.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import runpy
import threading
import time
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor, TimeoutError as StartupTimeout
from contextlib import contextmanager
from pathlib import Path

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
SERVER = ROOT / "server/bert_server.py"
MODEL = ROOT / "local/models/bert-base-int8"
TABLE = ROOT / "local/bpmf/BPMFBase.txt"
DATA = TESTS / "replay.tsv"


@contextmanager
def private_server(directory):
    # Port 0 lets the OS allocate a port. Only trust our child's startup message.
    with ThreadPoolExecutor(max_workers=1) as reader, subprocess.Popen(
        [sys.executable, "-B", SERVER, MODEL, "0", "--with-parent"],
        cwd=directory, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW,
    ) as child:
        try:
            try:
                line = reader.submit(child.stdout.readline).result(timeout=60)
            except StartupTimeout as exc:
                raise RuntimeError("Private BERT scorer did not announce a port") from exc
            if not line.strip().isdigit() or child.poll() is not None:
                raise RuntimeError("Private BERT scorer failed to start")
            port = int(line)
            if not 0 < port <= 65535 or port == 8012:
                raise RuntimeError("Invalid replay port")
            yield str(port)
            if child.poll() is not None:
                raise RuntimeError("Private BERT scorer exited during replay")
        finally:
            child.stdin.close()  # --with-parent also handles loss of this process.
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


@contextmanager
def staged_server(limit):
    """Time every synthetic input before C# replay, without the 5 s UI deadline."""
    with patch.object(sys, "argv", [str(SERVER), str(MODEL), "0"]):
        scorer = runpy.run_path(str(SERVER))
    pages, times = {}, []
    for pair in DATA.read_text(encoding="utf-8").splitlines()[:limit]:
        for sentence in pair.split("\t"):
            start = time.perf_counter()
            pages[sentence] = scorer["suspects"]("", sentence)
            times.append((time.perf_counter() - start) * 1000)
    if len(times) != 2 * limit:
        raise ValueError("Incomplete screening inputs")
    times.sort()
    print(f"Screening n={len(times)} p50={times[(len(times)-1)//2]:.1f} ms "
          f"over 5s={sum(t > 5000 for t in times)}. Replay times below exclude screening.",
          flush=True)

    def recorded(context, current):
        if context:
            raise ValueError("Replay expects empty context")
        return pages[current]

    # Patch the isolated test module only. Candidate scoring still runs live.
    handler = scorer["Handler"]
    with patch.dict(handler.do_POST.__globals__, suspects=recorded):
        with scorer["ThreadingHTTPServer"](("127.0.0.1", 0), handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield str(server.server_port)
            finally:
                server.shutdown()
                thread.join()


def compile_replay(directory):
    # Match run-tests.ps1. REPLAY supplies the private LocalServer in Replay.cs.
    fw = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319"
    refs = (
        "System", "System.Core", "System.Drawing", "System.Windows.Forms",
        "System.Security", "System.Web.Extensions", "WPF/UIAutomationClient",
        "WPF/UIAutomationTypes", "WPF/WindowsBase",
    )
    sources = [p for p in (ROOT / "src").glob("*.cs") if p.name != "LocalServer.cs"]
    exe = directory / "Replay.exe"
    subprocess.run(
        [fw / "csc.exe", "/nologo", "/target:exe", "/platform:x64", "/codepage:65001",
         "/define:REPLAY", "/main:Jevboard.Tests.Replay", f"/out:{exe}",
         *(f"/reference:{fw / name}.dll" for name in refs),
         *sources, TESTS / "JevboardTests.cs", TESTS / "Replay.cs"],
        cwd=directory, check=True, timeout=60,
    )
    return exe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--limit", type=int, default=85, help="first N pairs (1-85)")
    mode.add_argument("--live", action="store_true", help="run JevEval instead of the 85 pairs")
    parser.add_argument("--staged", action="store_true", help="separate screening from candidate replay")
    args = parser.parse_args()
    if args.staged and args.live:
        parser.error("--staged is for replay pairs only")
    if not 1 <= args.limit <= 85:
        parser.error("--limit must be between 1 and 85")
    for path in (TABLE, MODEL / "vocab.txt", SERVER):
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty: {path}")

    with tempfile.TemporaryDirectory(prefix="jevboard-replay-") as temp:
        directory = Path(temp)
        exe = compile_replay(directory)
        service = staged_server(args.limit) if args.staged else private_server(directory)
        with service as port:
            inputs = ["--live"] if args.live else [TABLE, DATA, str(args.limit)]
            run = subprocess.run(
                [exe, port, *inputs], cwd=directory, check=True, timeout=60 + 30 * args.limit,
                stdout=subprocess.PIPE, encoding="utf-8-sig",
            )
            print(run.stdout, end="")
            # JevEval can report a skipped evaluation or failed request and still return 0.
            if args.live:
                if "錯字起跑會修正" not in run.stdout or "請求失敗" in run.stdout or "request failed:" in run.stdout:
                    raise RuntimeError("Incomplete JevEval run")
            elif "wrong fixed=" not in run.stdout or "right kept=" not in run.stdout:
                raise RuntimeError("Incomplete replay")


if __name__ == "__main__":
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Replay failed: {exc}")
