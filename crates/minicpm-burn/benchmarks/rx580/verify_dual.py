"""Check the historical pinned two-GPU record offline. No model or Vulkan needed."""
import json
import math
import re
from benchmark import HERE, MODEL, require, verify


def check(record):
    baseline = json.loads((HERE / "record.json").read_text(encoding="utf-8"))
    single = verify(baseline)
    require(record["mode"] == "dual-chat pinned" and record["model_sha256"] == MODEL, "unexpected model or mode")
    events = record["events"]
    require(events[-1][1:] == ["exit", 0], "incomplete run")
    replies = [(t, s) for t, kind, s in events if kind == "out"]
    require(len(replies) == 5 and [s for t, s in replies[:4]] == [s for t, k, s in baseline if k == "out"],
            "four-turn reply mismatch")
    reset, = [t for t, kind, s in events if kind == "control" and s == "clear and send longer prompt"]
    require(replies[3][0] <= reset < replies[4][0] and record["after_clear"], "missing fifth prompt reset")

    def rows(prefix, count=1):
        result = []
        for seconds, stream, line in events:
            if stream == "err" and line.startswith(prefix):
                fields = re.findall(r"(\w+)(?:=|: )(-?\d+(?:\.\d+)?)", line)
                result.append((seconds, {k: float(v) if "." in v else int(v) for k, v in fields}))
        require(len(result) == count, f"expected {count} {prefix} rows")
        return result

    ready, start = rows("BURN_READY ")[0]
    turns = rows("BURN_TURN ", 5)
    end, final = rows("BURN_FINAL ")[0]
    require(0 < ready <= replies[0][0] <= replies[-1][0] <= end, "invalid elapsed time")
    policy = rows("Burn VRAM policy:", 2)
    require(policy[0][1]["index"] != policy[1][1]["index"], "same GPU twice")
    prefill = steps = 0
    for (_, turn), spec in zip(turns, [(27, 1), (62, 6), (26, 29), (64, 49), (48, 78)]):
        require((turn["prefill_tokens"], turn["decode_steps"]) == spec, "invalid token counts")
        prefill += spec[0]
        steps += spec[1]
        require(turn["processed_tokens"] == prefill + steps, "history mismatch")
        require(0 < turn["decode_seconds"] < math.inf, "invalid duration")
    routes = rows("verified GPU routes=", 2)
    live = rows("Burn live cache:", 2)
    partition = []
    for i, (prefix, role, cap, layers, blocks) in enumerate([
        ("", "secondary_", 3072, 17, "0..18"), ("main_", "main_", 2048, 10, "18..28")
    ]):
        opening = policy[i][1]
        _, part = rows(f"Burn dual MiniCpmVulkan({opening['index']}) blocks={blocks} ")[0]
        require(part["cache_ceiling"] == cap << 20 and part["weights"] > part["mapped"] > 0, "wrong partition")
        partition.append(part["weights"])
        floor = (opening["process_budget"] + 9) // 10
        require(0 < floor == opening["reserve"] and
                opening["limit"] == opening["process_budget"] - floor - opening["opening_usage"], "opening floor")
        previous = 0
        for _, stats in [(ready, start), *turns, (end, final)]:
            budget = stats[role + "process_budget"]
            require(budget > 0 and stats[role + "reserve"] == max(floor, (budget + 9) // 10), "live floor")
            require(stats[prefix + "opening_floor"] == floor and stats[prefix + "checks"] > previous, "samples")
            require(stats[prefix + "min_free"] >= floor and stats[prefix + "min_margin"] >= 0
                    and stats[prefix + "below_reserve"] == 0, "reserve breach")
            require(0 <= stats[prefix + "cache_bytes"] <= cap << 20, "over cache ceiling")
            previous = stats[prefix + "checks"]
        require(routes[i][1]["routes"] == (prefill + steps) * layers * 16 and
                routes[i][1]["replays"] == steps, "GPU routes")
        require(live[i][1]["decode_checks"] >= steps and live[i][1]["below_reserve"] == 0, "missing checks")
    require(partition == [5619845760, 3490887936], "unexpected split weights")
    rate = single["decode_steps"] / sum(t["decode_seconds"] for _, t in turns[:4])
    return dict(single_tps=single["tokens_per_s"], dual_tps=rate, ready_s=ready,
                first_complete_s=replies[0][0], identical_replies=4,
                fifth_tps=turns[-1][1]["decode_steps"] / turns[-1][1]["decode_seconds"],
                reserve_checks=final["checks"] + final["main_checks"])


if __name__ == "__main__":
    print(json.dumps(check(json.loads((HERE / "dual-rx580.json").read_text(encoding="utf-8"))), indent=2))
