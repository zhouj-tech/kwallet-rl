"""Hand-expected deterministic traces and independent exact oracle checks."""

from dataclasses import asdict
from .env import Action, Config, accounting, initial, transition
from .rules import Rule
from .oracle import solve, brute_force, StateLimit


def conformance_traces():
    output = []

    def record(name, c, requests, moves, expected, rule=None):
        state, rows = initial(c), []
        for t, request in enumerate(requests):
            action = rule.act(c, state, request) if rule else moves[t]
            domain = (
                rule.domain
                if rule
                else ("native-multi-flush" if len(action.flush) > 1 else "one-flush")
            )
            state, _, row = transition(c, state, request, action, domain=domain)
            rows.append(row)
        last = rows[-1]
        actual = {
            "settled": state.settled,
            "flushes": state.flushes,
            "balances": list(state.balances),
            "rejection": last["rejection_category"],
            "last_settled": last["settle_result"],
            "last_flush": last["executed_action"]["flush"],
            "Money": accounting(c, state)["Money"],
            "pending": accounting(c, state)["pending_count"],
            "pending_value": accounting(c, state)["pending_value"],
        }
        for key, value in expected.items():
            if actual[key] != value:
                raise AssertionError((name, key, actual[key], value))
        if any(abs(r["terminal_accounting"]["balance_identity_error"]) > 1e-8 for r in rows):
            raise AssertionError(name + " accounting")
        output.append(
            {
                "name": name,
                "config": asdict(c),
                "expected": expected,
                "actual": actual,
                "passed": True,
                "steps": rows,
                "technical_fixture_only": True,
            }
        )

    a = Action
    record(
        "F1_restore_before_next_decision",
        Config(2, 20, 1, 2),
        [1, 10],
        [a(2, (0,)), a(0)],
        {"last_settled": 10, "pending": 0, "flushes": 1},
    )
    record(
        "F3_closed_boundary",
        Config(2, 20, 3, 4),
        [1, 1, 1, 10],
        [a(2, (0,)), a(0), a(0), a(0)],
        {"settled": 10, "pending": 0, "last_settled": 10},
    )
    record(
        "same_wallet_flush_before_settle",
        Config(2, 20, 3, 1),
        [2],
        [a(0, (0,))],
        {"rejection": "unavailable", "settled": 0, "flushes": 1, "Money": -10},
    )
    record(
        "oversize_precedence",
        Config(2, 20, 3, 1),
        [11],
        [a(2, (0,))],
        {"rejection": "oversize", "flushes": 1, "settled": 0},
    )
    record(
        "all_wallets_frozen",
        Config(2, 20, 3, 2),
        [1, 1],
        [a(2, (0, 1)), a(0)],
        {"rejection": "unavailable", "pending": 2},
    )
    record("exact_balance", Config(2, 20, 3, 1), [10], [a(0)], {"settled": 10, "balances": [0, 10]})
    record(
        "BF_strict_threshold_equality",
        Config(2, 20, 3, 2),
        [5, 6],
        [],
        {"last_flush": [], "balances": [5, 4]},
        Rule("BF-T0.5"),
    )
    record(
        "BF_lowest_index_settle_tie",
        Config(2, 20, 3, 1),
        [3],
        [],
        {"balances": [7, 10]},
        Rule("BF-T0.5"),
    )
    record(
        "invalid_flush_free",
        Config(2, 20, 3, 2),
        [1, 1],
        [a(2, (0,)), a(2, (0,))],
        {"flushes": 1, "last_flush": [], "Money": -10},
    )
    record(
        "native_multi_flush_per_wallet_fee",
        Config(2, 20, 3, 1),
        [1],
        [a(2, (0, 1))],
        {"flushes": 2, "Money": -20, "pending_value": 20},
    )
    record(
        "terminal_pending_no_bonus",
        Config(2, 20, 3, 1),
        [3],
        [a(1, (0,))],
        {"settled": 3, "Money": -7, "pending": 1, "pending_value": 10},
    )
    # Preludes construct a frozen current pointer and an available other wallet.
    for mode, expected in (("wait", 0), ("skip", 2)):
        rule = Rule("FWF-E0-adapted", fwf_mode=mode)
        c = Config(2, 20, 3, 2)
        state, _, before = transition(c, initial(c), 1, a(2, (0,)))
        state, _, after = transition(c, state, 2, rule.act(c, state, 2))
        assert after["settle_result"] == expected
        output.append(
            {
                "name": "FWF_" + mode,
                "config": asdict(c),
                "expected": {"last_settled": expected},
                "actual": {"last_settled": after["settle_result"]},
                "passed": True,
                "steps": [before, after],
                "technical_fixture_only": True,
            }
        )
    record(
        "FA_native",
        Config(2, 20, 3, 3),
        [10, 10, 1],
        [],
        {"flushes": 2, "Money": 0, "pending": 2},
        Rule("FA-E0-native"),
    )
    record(
        "FA_one_flush",
        Config(2, 20, 3, 3),
        [10, 10, 1],
        [],
        {"flushes": 1, "Money": 10, "pending": 1},
        Rule("FA-E0-one-flush"),
    )
    record(
        "insufficient_distinct",
        Config(2, 20, 3, 2),
        [7, 4],
        [a(0), a(0)],
        {"rejection": "insufficient", "settled": 7},
    )
    record(
        "voluntary_NOOP_distinct",
        Config(2, 20, 3, 1),
        [2],
        [a(2)],
        {"rejection": "noop", "settled": 0},
    )
    return output


def oracle_checks():
    results = []
    for F in (1, 3):
        for objective in ("Money", "settled"):
            for domain in ("one-flush", "native-multi-flush"):
                row = solve([2, 3, 2], 3, F, objective=objective, domain=domain)
                row["brute_force"] = brute_force(
                    [2, 3, 2], 3, F, objective=objective, domain=domain
                )
                assert row["optimum"] == row["brute_force"]
                row["crosscheck_passed"] = True
                results.append(row)
    for w, H in ((1, 40), (2, 20), (20, 6)):
        for F in (1, 3):
            results.append(solve([min(w, (i % 3) + 1) for i in range(H)], w, F))
    try:
        solve([1, 2, 3], 3, 3, state_limit=1)
    except StateLimit:
        cap = {"cap_enforced": True, "approximation_returned": False}
    else:
        raise AssertionError("State cap did not stop exact search")
    return {
        "instances": results,
        "cap_check": cap,
        "all_passed": True,
        "scope": "exact small E0 k2 instances only; no asymptotic competitive-ratio measurement",
    }
