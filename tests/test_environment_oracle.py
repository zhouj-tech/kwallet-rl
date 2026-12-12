import unittest
from dataclasses import replace
from kwallet.env import (
    Config,
    Action,
    accounting,
    decode,
    encode,
    initial,
    legal_masks,
    theory_offline_slots,
    transition,
)
from kwallet.m0 import conformance_traces, oracle_checks
from kwallet.oracle import StateLimit, solve
from kwallet.rules import Rule


class EnvironmentTests(unittest.TestCase):
    def test_action_codec_bijection(self):
        for k in (1, 2, 12, 24, 48):
            for code in range((k + 1) ** 2):
                self.assertEqual(encode(*decode(code, k), k), code)

    def test_invalid_codec(self):
        for code in (-1, 9, 1.5, True):
            with self.assertRaises(ValueError):
                decode(code, 2)
        with self.assertRaises(ValueError):
            encode(-1, 0, 2)

    def test_freeze_boundary_exact(self):
        for F in (1, 3):
            c = Config(2, 20, F, F + 1)
            s, _, _ = transition(c, initial(c), 1, Action(2, (0,)))
            for t in range(1, F):
                self.assertEqual(s.due[0], F)
                s, _, r = transition(c, s, 1, Action(0))
                self.assertEqual(r["rejection_category"], "unavailable")
            self.assertEqual(s.t, F)
            self.assertEqual(s.due[0], 0)
            self.assertEqual(s.balances[0], 10)

    def test_rejection_categories_partition(self):
        c, s = Config(2, 20, 3, 4), initial(Config(2, 20, 3, 4))
        for req, action in [(11, Action(2)), (2, Action(0, (0,))), (2, Action(2)), (10, Action(1))]:
            s, _, _ = transition(c, s, req, action)
        a = accounting(c, s)
        self.assertEqual(a["drops"], 3)
        self.assertEqual(sum(a["rejection_counts"].values()), 3)
        self.assertEqual(s.settled, 10)

    def test_masks_have_noop_and_independent_cartesian_support(self):
        c = Config(2, 20, 3, 2)
        s = initial(c)
        sm, fm = legal_masks(c, s, 11)
        self.assertEqual(sm, [False, False, True])
        self.assertEqual(fm, [True, True, True])
        s, _, _ = transition(c, s, 1, Action(2, (0,)))
        self.assertEqual(legal_masks(c, s, 2)[1], [False, True, True])

    def test_reward_and_money_are_distinct(self):
        c = Config(2, 20, 3, 1)
        _, reward, r = transition(c, initial(c), 3, Action(1, (0,)))
        self.assertAlmostEqual(reward, -0.007)
        self.assertEqual(r["Money_increment"], -7)

    def test_native_domain_cannot_leak_to_learning(self):
        c = Config(2, 20, 3, 1)
        with self.assertRaises(ValueError):
            transition(c, initial(c), 1, Action(2, (0, 1)))

    def test_invalid_action_and_terminal(self):
        c = Config(2, 20, 3, 1)
        for a in (Action(-1), Action(0, (0, 0)), Action(0, (2,))):
            with self.assertRaises(ValueError):
                transition(c, initial(c), 1, a)
        s, _, _ = transition(c, initial(c), 1, Action(0))
        with self.assertRaises(ValueError):
            transition(c, s, 1, Action(0))

    def test_balance_identity_detects_invalid_fixture(self):
        c = Config(2, 20, 3, 1)
        with self.assertRaises(ValueError):
            transition(c, replace(initial(c), balances=(1, 10)), 1, Action(0))

    def test_theory_and_e0_timing_not_aliased(self):
        self.assertEqual(theory_offline_slots(0, 3), (1, 2, 3))
        c = Config(2, 20, 3, 4)
        _, _, row = transition(c, initial(c), 1, Action(0, (0,)))
        self.assertEqual(row["rejection_category"], "unavailable")

    def test_rule_oversize_does_not_trigger_pointless_refresh(self):
        c = Config(2, 20, 3, 1)
        for name in ("FA-E0-native", "FA-E0-one-flush", "FWF-E0-adapted"):
            self.assertEqual(Rule(name).act(c, initial(c), 11), Action(2))


for trace_name in [t["name"] for t in conformance_traces()]:

    def check(self, name=trace_name):
        trace = next(t for t in conformance_traces() if t["name"] == name)
        self.assertTrue(trace["passed"])
        self.assertTrue(
            all(
                abs(s["terminal_accounting"]["balance_identity_error"]) < 1e-8
                for s in trace["steps"]
            )
        )

    setattr(EnvironmentTests, "test_trace_" + trace_name, check)


class OracleTests(unittest.TestCase):
    def test_full_m0_oracle_crosschecks(self):
        r = oracle_checks()
        self.assertTrue(r["all_passed"])
        self.assertEqual(sum(x.get("crosscheck_passed", False) for x in r["instances"]), 8)

    def test_cap_never_returns_approximation(self):
        with self.assertRaises(StateLimit):
            solve([1, 2, 1], 3, 3, state_limit=1)

    def test_supported_scope_rejects_unsupported(self):
        for kw in ({"w": 21, "F": 3}, {"w": 3, "F": 2}):
            with self.assertRaises(ValueError):
                solve([1], **kw)
        with self.assertRaises(ValueError):
            solve([1] * 41, 2, 3)

    def test_hand_optima(self):
        self.assertEqual(solve([10, 10, 10], 10, 1, objective="settled")["optimum"], 30)
        self.assertEqual(solve([10, 10, 10], 10, 1, objective="Money")["optimum"], 20)
