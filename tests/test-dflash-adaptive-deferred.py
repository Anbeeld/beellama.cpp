"""Opt-in single-device DFlash1 device-feature and catch-up regression."""

import argparse
import os
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.request import Request, urlopen


def request(port, route, data=None):
    body = json.dumps(data).encode() if data is not None else None
    req = Request(f"http://127.0.0.1:{port}/{route}", body, {"Content-Type": "application/json"})
    with urlopen(req, timeout=20) as response:
        return json.load(response)


def exercise(args, adaptive, cpu_verify=False):
    name = "adaptive" if adaptive else "eager"
    command = [
        str(args.server.resolve()), "-m", str(args.target), "-md", str(args.draft),
        "--spec-type", "draft-dflash", "--load-mode", "none",
        "-ngl", "99", "-c", "16384", "-b", "512", "-ub", "512", "-fa", "on", "-np", "1",
        "-t", str(args.threads), "-tb", str(args.threads),
        "-td", str(args.threads), "-tbd", str(args.threads),
        "--host", "127.0.0.1", "--port", str(args.port), "-lv", "5",
        "--spec-dm-controller", "profit" if adaptive else "off",
    ]
    if adaptive:
        command += ["--spec-dm-profit-min-samples", "64"]
    else:
        command += ["--spec-draft-n-max", "0"]

    log_path = args.output / f"{name}{'-cpu-verify' if cpu_verify else ''}.log"
    env = dict(os.environ)
    env.pop("LLAMA_DFLASH_GREEDY_CPU", None)
    if cpu_verify:
        env["LLAMA_DFLASH_GREEDY_CPU"] = "1"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 45
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    if request(args.port, "health")["status"] == "ok":
                        break
                except OSError:
                    time.sleep(0.25)
            else:
                raise RuntimeError(f"server failed to start, see {log_path}")

            content = args.prompt.read_text(encoding="utf-8-sig")
            tokens = request(args.port, "tokenize", {"content": content, "add_special": False})["tokens"]
            assert len(tokens) >= 8192
            request_options = {
                "temperature": 0, "seed": 19500, "ignore_eos": True,
                "return_tokens": True, "cache_prompt": True,
            }
            baseline = request(args.port, "completion", {
                **request_options, "prompt": tokens[:8064], "n_predict": 48,
            })
            assert baseline["timings"]["predicted_n"] == 48
            assert baseline["timings"].get("draft_n", 0) == 0
            wake_tokens = []
            if adaptive:
                wake = request(args.port, "completion", {
                    **request_options, "prompt": tokens[:8192], "n_predict": 128,
                })
                assert wake["timings"]["predicted_n"] == 128
                assert wake["timings"]["draft_n"] > 0
                wake_tokens = wake["tokens"]
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)

    if adaptive:
        text = log_path.read_text(encoding="utf-8", errors="replace")
        counts = [int(value) for value in re.findall(r"DFlash flushed (\d+) deferred target rows", text)]
        assert counts and max(counts) == 32, counts
        assert any(int(n) < int(total) for n, total in re.findall(
            r"DFlash injected (\d+) of (\d+) verified target rows", text))
        assert "process() did not run on every prefill ubatch" not in text
        if args.require_compact:
            assert ("DFlash compact greedy verification used" in text) != cpu_verify
    return baseline["tokens"], wake_tokens


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "target", "draft", "prompt", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--port", type=int, default=19495)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--require-compact", action="store_true")
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    adaptive = exercise(options, adaptive=True)
    eager = exercise(options, adaptive=False)
    assert adaptive[0] == eager[0]
    if options.require_compact:
        assert adaptive == exercise(options, adaptive=True, cpu_verify=True)
    print("Batched off cycles match eager output, and wake verifies with deferred draft features.")
