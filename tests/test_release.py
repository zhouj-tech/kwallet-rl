import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.rq1.conditional import ConditionalFactorizedActorCritic
from experiments.rq1.independent import FactorizedActorCritic
from experiments.rq1.joint import BasicPPOActorCritic
from experiments.rq2.train import schedule, seed
from kwallet.env import Config
from kwallet.figure import draw
from kwallet.models import make_model, parameter_count
from kwallet.replay import scalar, batched, load_policy
from kwallet.report import (
    ROOT,
    PANELS,
    check_selection,
    flat_tables,
    holm,
    matches,
    outcomes,
    paired,
    regenerate,
    render,
    transfer_tables,
    verify_files,
)
from kwallet.streams import REGIMES, generate_stream


class ResearchTables(unittest.TestCase):
    def test_hashes_and_validation(self):
        verify_files()
        check_selection()

    def test_all_panels(self):
        for panel, (_, blocks, n) in PANELS.items():
            self.assertEqual(regenerate(panel).shape, (n, 1000))
            self.assertEqual(outcomes(panel).shape, (blocks, 2, 4, n, 2))

    def test_known_means(self):
        flat = flat_tables()
        self.assertAlmostEqual(flat["rq1_means"][1]["Flat-SC-PPO"], 6627.979375)
        significant = [
            r for r in flat["rq1_contrasts"] if r["panel"] == "all12" and r["holm"] < 0.05
        ]
        self.assertEqual(len(significant), 4)
        rows = transfer_tables()["rq2_summary"]
        lookup = {(r["panel"], r["target"]): r for r in rows}
        self.assertAlmostEqual(lookup["w1", "outer"]["mean"], 4.4255, places=4)
        self.assertIsNone(lookup["w1", "outer"]["p"])
        for panel, mean, n in [("w2", 5.1560799924, 40), ("c", 10.7317910634, 50)]:
            self.assertEqual(lookup[panel, "equal"]["n"], n)
            self.assertAlmostEqual(lookup[panel, "equal"]["mean"], mean)
            self.assertEqual(
                [
                    r["target"]
                    for r in rows
                    if r["panel"] == panel and r["holm"] is not None and r["holm"] < 0.05
                ],
                ["8", "18"],
            )
        self.assertAlmostEqual(lookup["w2", "30"]["holm"], 0.06720474048)

    def test_public_outputs(self):
        tables = {**flat_tables(), **transfer_tables()}
        for name, rows in tables.items():
            reference = (ROOT / "results" / (name + ".csv")).read_text(encoding="utf-8")
            self.assertTrue(matches(reference, render(rows)), name)
        self.assertEqual(draw(), (ROOT / "docs" / "transfer.svg").read_text(encoding="utf-8"))

    def test_odd_cases(self):
        self.assertFalse(matches("a,b\n1,2", "a,b\n1,3"))
        self.assertFalse(matches("a,b\n1,2", "a,b\n1,2\n1,2"))
        with self.assertRaises(ValueError):
            paired([1.0, 1.0])
        rows = [{"p": p} for p in (0.04, 0.03, 0.7, 0.001)]
        holm(rows)
        np.testing.assert_allclose([r["holm"] for r in rows], [0.09, 0.09, 0.7, 0.004])


class PolicyChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_rq1_counts(self):
        nets = [
            BasicPPOActorCritic(74, 24),
            FactorizedActorCritic("factorized_ac", 74, 74, 50, 24),
            ConditionalFactorizedActorCritic(74, 74, 24, conditional_hidden_size=256),
        ]
        self.assertEqual(list(map(parameter_count, nets)), [106866, 32691, 77907])

    def test_pair_design(self):
        self.assertEqual(seed("init|Set-SC-PPO|block|46"), 16404107453509170137)
        for i in range(960):
            k, r = schedule("multi", i)
            self.assertEqual((k, r), ((12, 24, 36)[i % 3], REGIMES[i % 4]))
            self.assertEqual(schedule("single", i), (24, r))

    def test_scalar_matches_batch(self):
        torch.manual_seed(13)
        model = make_model("Set-SC-PPO", 24)
        self.assertEqual(parameter_count(model), 43525)
        for k in [8, 18, 30, 48]:
            cfg = Config(k, 1200, 3, 35)
            streams = np.stack([generate_stream(r, 35, 10 + i) for i, r in enumerate(REGIMES)])
            grouped = batched(model, cfg, streams)
            individual = [scalar(model, cfg, stream)[0] for stream in streams]
            expected = [[r["settled"], r["executed_flushes"], 35 - r["drops"]] for r in individual]
            np.testing.assert_array_equal(grouped, expected)

    def test_wrong_digest_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "wrong.npz"
            p.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "digest"):
                load_policy(p, hashlib.sha256(b"different").hexdigest())
