"""Exact finite-horizon integer DP under E0, not a transferred theoretical OPT."""

from functools import lru_cache
from itertools import product, combinations
import time


class StateLimit(RuntimeError):
    pass


def actions(k, domain):
    if domain not in {"one-flush", "native-multi-flush"}:
        raise ValueError("Oracle domain")
    flushes = [()] + [(i,) for i in range(k)]
    if domain == "native-multi-flush":
        flushes += [v for n in range(2, k + 1) for v in combinations(range(k), n)]
    return [(s, f) for s in range(k + 1) for f in flushes]


def integer_step(balances, timers, request, action, w, F, objective):
    """Independent integer kernel: timers are remaining offline decisions."""
    b, d = list(balances), list(timers)
    s, flush = action
    nflush = 0
    for i in flush:
        if d[i] == 0:
            b[i], d[i] = 0, F
            nflush += 1
    gain = 0
    if s < len(b) and d[s] == 0 and b[s] >= request and request <= w:
        b[s] -= request
        gain = request
    for i in range(len(b)):
        if d[i]:
            d[i] -= 1
            if d[i] == 0:
                b[i] = w
    return tuple(b), tuple(d), gain - (10 * nflush if objective == "Money" else 0)


def solve(
    requests, w, F, *, objective="Money", domain="one-flush", state_limit=100000, seconds_limit=20
):
    if (
        type(w) is not int
        or not 1 <= w <= 20
        or F not in {1, 3}
        or not 1 <= len(requests) <= 40
        or any(type(v) is not int or v < 1 for v in requests)
        or objective not in {"Money", "settled"}
        or state_limit < 1
        or seconds_limit <= 0
    ):
        raise ValueError("Oracle restricted to k2, integer w<=20, H<=40, F1/3")
    started, count = time.perf_counter(), 0
    moves = actions(2, domain)

    @lru_cache(None)
    def dp(t, b, d):
        nonlocal count
        count += 1
        if count > state_limit or time.perf_counter() - started > seconds_limit:
            raise StateLimit("Exact search cap reached; no approximate answer returned")
        if t == len(requests):
            return 0
        return max(
            gain + dp(t + 1, nb, nd)
            for nb, nd, gain in (integer_step(b, d, requests[t], a, w, F, objective) for a in moves)
        )

    value = dp(0, (w, w), (0, 0))
    return {
        "exact": True,
        "objective": objective,
        "domain": domain,
        "k": 2,
        "w": w,
        "F": F,
        "horizon": len(requests),
        "requests": list(requests),
        "optimum": value,
        "states": count,
        "state_limit": state_limit,
        "seconds_limit": seconds_limit,
        "elapsed_seconds": time.perf_counter() - started,
    }


def brute_force(requests, w, F, *, objective="Money", domain="one-flush"):
    """Exhaustive action sequences using production transition, not the DP kernel."""
    from .env import Config, Action, accounting, initial, transition

    if len(requests) > 4:
        raise ValueError("Exhaustive cross-check limited to H<=4")
    c, best = Config(2, 2 * w, F, len(requests)), -float("inf")
    for seq in product(actions(2, domain), repeat=len(requests)):
        state = initial(c)
        for request, (s, f) in zip(requests, seq):
            state, _, _ = transition(c, state, request, Action(s, f), domain=domain)
        score = accounting(c, state)[objective]
        best = max(best, score)
    return best
