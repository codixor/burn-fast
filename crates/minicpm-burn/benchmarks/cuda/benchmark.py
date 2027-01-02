"""Opt-in, UUID-pinned CUDA run or offline trace verification. Python 3.11+."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "rx580"
MODEL = "0e26a377746201374fb4be9c3d8c2824159357722762931f2a9d2c02cf8d71d2"
PROMPTS = "fc44eebbbaa3b578499567b97d7d50c96673e21eeaa8babe44f7c61e75e6d621"
REFERENCE = "f223b30f6d01bdceeb0c70b2b1c02f2802184a0517290ed25ada6f98630b7ee1"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def hash_file(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prompts():
    data = (BASE / "prompts.txt").read_text("utf8").encode()
    check(hashlib.sha256(data).hexdigest() == PROMPTS, "prompt digest changed")
    return data


def framed_hash(answers):
    framed = b"> " + b"".join(v.encode() + b"\n> " for v in answers)
    return hashlib.sha256(framed).hexdigest()


def verify(trace):
    prompts()
    check(trace["model_sha256"] == MODEL and trace["prompts_sha256"] == PROMPTS, "wrong inputs")
    check(trace["returncode"] == 0, "process failed, inspect saved events")
    events = trace["events"]

    def stats(tag, count):
        matches = [(t, dict(re.findall(r"(\w+)=([^\s]+)", line)))
                   for t, channel, line in events if channel == "err" and line.startswith(tag+" ")]
        check(len(matches) == count, f"missing or duplicate {tag}")
        return matches

    _, device = stats("BURN_CUDA", 1)[0]
    ready, start = stats("BURN_READY", 1)[0]
    turns = stats("BURN_TURN", 4)
    total, reserve = int(device["total"]), int(device["reserve"])
    check(total > 0 and (total+9)//10 == reserve, "reserve is below policy or inconsistent")
    check(device["uuid"] == trace["uuid"], "wrong CUDA GPU")
    mapped = int(start["mapped"])
    resident = int(device["weights"]) + int(device["working"]) - mapped
    check(0 <= mapped <= int(device["weights"]) and 0 < resident < total, "memory split invalid")
    check(int(device["slack"]) >= 128*1024**2, "guard band missing")
    count, low = 0, total
    for record in [start] + [s for t, s in turns]:
        check(record["backend"] == "cuda" and int(record["resident"]) == resident and int(record["mapped"]) == mapped, "wrong backend or residency")
        check(int(record["reserve"]) == reserve and reserve+int(device["slack"]) <= int(record["minimum_free"]) <= low,
              "inconsistent memory observation")
        check(int(record["samples"]) > count, "no fresh observations")
        count, low = int(record["samples"]), int(record["minimum_free"])
    replies = [(t, v) for t, c, v in events if c == "out"]
    answers = [v for t, v in replies]
    reference = [v for t, c, v in json.loads((BASE / "record.json").read_text("utf8")) if c == "out"]
    check(len(answers) == len(reference) == 4 and framed_hash(reference) == REFERENCE, "incomplete answers or reference")
    correct = [a == b for a, b in zip(answers, reference)]
    steps = sum(int(s["decode_steps"]) for _, s in turns)
    duration = sum(float(s["decode_seconds"]) for _, s in turns)
    prefill = sum(int(s["prefill_tokens"]) for _, s in turns)
    check(all(0 < int(s["decode_steps"]) <= 128 and 0 < float(s["decode_seconds"]) and
              0 < float(s["prefill_seconds"]) and int(s["prefill_tokens"]) > 0 for _, s in turns)
          and math.isfinite(duration), "invalid timings")
    prompt_s = sum(float(s["prefill_seconds"]) for _, s in turns)
    check(math.isfinite(prompt_s), "invalid prompt time")
    check(0 < ready <= replies[0][0], "bad timing order")
    if all(correct):
        boundaries = [(int(s["prefill_tokens"]), int(s["decode_steps"])) for _, s in turns]
        check(boundaries == [(27, 1), (62, 6), (26, 29), (64, 49)], "unexpected per-turn token boundaries")
        check(framed_hash(answers) == REFERENCE and (prefill, steps) == (179, 85), "token count or digest mismatch")
    return dict(ready_s=ready, first_complete_s=replies[0][0], prefill_tokens=prefill, decode_steps=steps,
                prefill_s=prompt_s, prefill_tokens_per_s=prefill/prompt_s,
                decode_s=duration, tokens_per_s=steps/duration, exact_replies=correct, total=total, reserve=reserve,
                resident=resident, mapped=mapped, minimum_free=low, samples=count, minimum_margin=low-reserve)


def run(exe, model, ordinal, pin):
    raw = prompts()
    sha = hash_file(model)
    check(sha == MODEL, "unexpected checkpoint")
    uid = pin.removeprefix("GPU-").replace("-", "").lower()
    check(re.fullmatch(r"[a-f0-9]{32}", uid), "full CUDA GPU UUID required")
    trace = dict(model_sha256=sha, prompts_sha256=PROMPTS, executable_sha256=hash_file(exe), uuid=uid)
    events = []
    now = time.perf_counter()
    proc = subprocess.Popen([str(exe.resolve()), str(model.resolve()), "cuda-chat", str(ordinal), uid, "128"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env={**os.environ, "TOKENIZERS_PARALLELISM": "false"})

    def drain(pipe, label):
        for raw_line in pipe:
            stamp = time.perf_counter()-now
            line = raw_line.decode("utf8", errors="replace").rstrip("\r\n")
            events.append([stamp, label, line])
            print(label, line.replace(uid, "pinned-device") if label == "err" else line, flush=True)

    threads = [threading.Thread(target=drain, args=pair) for pair in ((proc.stderr, "err"), (proc.stdout, "out"))]
    for t in threads:
        t.start()
    try:
        proc.stdin.write(raw+b"\n/exit\n")
        proc.stdin.close()
        proc.wait(timeout=300)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        for t in threads:
            t.join()
    # Verify the actual GPU before replacing its persistent hardware ID in saved logs.
    for _, channel, line in events:
        if channel == "err" and line.startswith("BURN_CUDA "):
            check(f" uuid={uid} " in line, "execution device differs from pin")
    trace.update(returncode=proc.returncode, events=sorted(events))
    alias = "pinned-device"
    for item in trace["events"]:
        if item[1] == "err":
            item[2] = item[2].replace(uid, alias)
    trace["uuid"] = alias
    return trace


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("--run", nargs=4, metavar=("EXE", "BPK", "INDEX", "UUID"))
    a = p.parse_args()
    if a.run:
        check(not a.trace.exists(), "refusing to overwrite a trace")
        path, bpk, idx, gpu = a.run
        result = run(Path(path), Path(bpk), int(idx), gpu)
        with a.trace.open("x", encoding="utf8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")
    stats = verify(json.loads(a.trace.read_text("utf8")))
    print(json.dumps(stats, indent=2))
    if not all(stats["exact_replies"]):
        raise SystemExit("Output differs from the archived Vulkan trace.")
