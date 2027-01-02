"""Verify the published record offline, or explicitly run the four-turn Vulkan check."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import threading
import time

HERE = Path(__file__).resolve().parent
MODEL = "0e26a377746201374fb4be9c3d8c2824159357722762931f2a9d2c02cf8d71d2"
PROMPTS = "fc44eebbbaa3b578499567b97d7d50c96673e21eeaa8babe44f7c61e75e6d621"
REFERENCE = "f223b30f6d01bdceeb0c70b2b1c02f2802184a0517290ed25ada6f98630b7ee1"
PREFIXES = ("BURN_", "Burn VRAM policy:", "verified GPU routes=", "Burn live cache:",
            "Burn split:", "Burn VRAM finish:")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prompts():
    raw = (HERE / "prompts.txt").read_text(encoding="utf-8").encode()
    require(hashlib.sha256(raw).hexdigest() == PROMPTS, "changed prompt set")
    return raw


def verify(events, cap_mib=5400, *, require_process_budget=False):
    prompts()
    replies = [(t, line) for t, stream, line in events if stream == "out"]
    require(len(replies) == 4, "expected four complete replies")
    framed = b"> " + b"".join(line.encode() + b"\n> " for _, line in replies)
    require(hashlib.sha256(framed).hexdigest() == REFERENCE, "reply mismatch")

    def rows(prefix, count=1):
        result = []
        for seconds, stream, line in events:
            if stream == "err" and line.startswith(prefix):
                fields = dict(re.findall(r"(\w+)(?:=|: )(-?[\d.]+)", line))
                result.append((seconds, {k: float(v) if "." in v else int(v) for k, v in fields.items()}))
        require(len(result) == count, f"expected {count} {prefix} records")
        return result

    _, policy = rows("Burn VRAM policy:")[0]
    # Only archived single-card traces used available bytes as the baseline.
    modern = "process_budget" in policy
    require(modern or not require_process_budget, "missing reported process budget")
    opening = policy["process_budget"] if modern else policy["available"]
    used_at_open = policy.get("opening_usage", -1) if modern else 0
    floor = (opening + 9) // 10
    require(opening > used_at_open >= 0 and floor == policy["reserve"]
            and policy["limit"] == opening - used_at_open - floor >= 0,
            "invalid opening reserve")
    ready, start = rows("BURN_READY ")[0]
    turns = rows("BURN_TURN ", 4)
    end, final = rows("BURN_FINAL ")[0]
    require(0 < ready <= replies[0][0] <= replies[-1][0] <= end, "invalid elapsed time")
    previous = 0
    for _, stats in [(ready, start), *turns, (end, final)]:
        require(stats["checks"] > previous and stats["opening_floor"] == floor,
                "missing budget observations")
        require(stats["min_free"] >= floor and stats["min_margin"] >= 0
                and stats["below_reserve"] == 0, "reserve breach")
        if modern:
            budget = stats.get("process_budget", 0)
            require(budget > 0 and stats.get("reserve") == max(floor, (budget + 9) // 10),
                    "mismatched process budget sample")
        require(0 <= stats["cache_bytes"] <= cap_mib << 20, "cache cap exceeded")
        previous = stats["checks"]
    prefill = steps = 0
    duration = 0.0
    for (_, turn), expected in zip(turns, [(27, 1), (62, 6), (26, 29), (64, 49)]):
        require((turn["prefill_tokens"], turn["decode_steps"]) == expected, "token mismatch")
        prefill += turn["prefill_tokens"]
        steps += turn["decode_steps"]
        require(turn["processed_tokens"] == prefill + steps, "bad history")
        require(turn["decode_seconds"] > 0 and turn["prefill_seconds"] > 0, "invalid timing")
        duration += turn["decode_seconds"]
    _, routes = rows("verified GPU routes=")[0]
    require(routes["routes"] == (prefill + steps) * 27 * 16
            and routes["prompt_tokens"] == prefill and routes["decode_steps"] == steps
            and routes["recordings"] == 1 and routes["replays"] == steps, "GPU route mismatch")
    _, live = rows("Burn live cache:")[0]
    require(live["decode_checks"] >= steps and live["below_reserve"] == 0, "missing decode checks")
    _, finish = rows("Burn VRAM finish:")[0]
    capacity = finish.get("process_budget", 0) if modern else finish["free"] + finish["used"]
    require(capacity > 0 and capacity == finish["free"] + finish["used"], "invalid final process budget")
    reserve = max(floor, (capacity + 9) // 10)
    room = capacity - max(used_at_open + finish["allocated"], finish["used"]) - reserve
    require(finish["reserve"] == reserve and finish["remaining"] == room and room >= 0,
            "incorrect live reserve")
    require(final["processed_tokens"] == prefill + steps and math.isfinite(duration), "bad total")
    return dict(ready_s=ready, first_complete_s=replies[0][0], prompt_tokens=prefill,
                decode_steps=steps, decode_s=duration, tokens_per_s=steps / duration,
                matched_replies=len(replies), gpu_routes=routes["routes"], samples=final["checks"],
                opening_floor_bytes=floor, min_free_bytes=final["min_free"],
                min_margin_bytes=final["min_margin"], below_reserve=final["below_reserve"])


def run_gpu(args):
    require(args.index >= 0 and re.fullmatch("[0-9a-fA-F]{32}", args.uuid), "invalid GPU selection")
    # Do not scan a multi-GiB checkpoint on a host that already fails preflight.
    probe = subprocess.run([str(args.exe.resolve(strict=True)), str(args.model.resolve()), "preflight"],
                           capture_output=True, text=True, timeout=60, check=False)
    require(probe.returncode == 0 and re.fullmatch(r"BURN_HOST_OK weights=[1-9][0-9]*", probe.stdout.strip()),
            f"protected host preflight failed: {probe.stderr.strip()}")
    with args.model.open("rb") as source:
        require(hashlib.file_digest(source, "sha256").hexdigest() == MODEL, "different BPK")
    data = prompts() + b"/exit\n"
    events = []

    def read(pipe, stream):
        for line in pipe:
            t = time.perf_counter() - begin
            line = line.removesuffix(b"\n").removesuffix(b"\r").decode("utf-8")
            if stream == "out" or line.startswith(PREFIXES):
                events.append([t, stream, line])

    begin = time.perf_counter()
    with subprocess.Popen([str(args.exe.resolve(strict=True)), str(args.model.resolve()),
                           "chat", str(args.index), args.uuid, "3072"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as p:
        threads = [threading.Thread(target=read, args=(pipe, kind))
                   for pipe, kind in [(p.stdout, "out"), (p.stderr, "err")]]
        for thread in threads:
            thread.start()
        p.stdin.write(data)
        p.stdin.close()
        for thread in threads:
            thread.join()
        require(p.wait() == 0, "Vulkan runner failed. Check the selected GPU, driver and memory.")
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="mode")
    commands.add_parser("verify", help="read the committed record without invoking the model")
    run = commands.add_parser("run", help="run the specified Polaris executable on the selected GPU")
    for key, kind in [("exe", Path), ("model", Path), ("index", int), ("uuid", str)]:
        run.add_argument("--" + key, type=kind, required=True)
    args = parser.parse_args()
    if args.mode == "verify":
        events = json.loads((HERE / "record.json").read_text(encoding="utf-8"))
    else:
        events = run_gpu(args)
    print(json.dumps(verify(events, 5400 if args.mode == "verify" else 3072,
                            require_process_budget=args.mode == "run"), indent=2))


if __name__ == "__main__":
    main()
