import copy
import unittest
import torch
from kwallet.env import Config, Action, initial, transition
from kwallet.features import observe, stack
from kwallet.learning import DQNTrainer, Replay, double_targets, gae, ppo_update
from kwallet.models import LEARNERS, PPO_METHODS, Policy, make_model
from kwallet.runtime import configure


def observation(k=3):
    c = Config(k, k * 10, 3, 10)
    s, _, _ = transition(c, initial(c), 3, Action(0))
    return observe(c, s, 4)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure()

    def test_cpu_device_rejected(self):
        for device in ("cuda", "mps"):
            with self.assertRaises(ValueError):
                configure(device)
            with self.assertRaises(ValueError):
                Policy("Set-SC-PPO").to(device)
        for args in (("cpu", 2, 1), ("cpu", 1, 2)):
            with self.assertRaises(ValueError):
                configure(*args)

    def test_set_parameter_shape_independent_of_k(self):
        for method in ("Set-SC-PPO", "Set-Independent-PPO"):
            m = make_model(method, 12)
            shape = [(n, tuple(p.shape)) for n, p in m.named_parameters()]
            for k in (8, 12, 18, 24, 30, 36, 48):
                m.sample(observation(k))
                self.assertEqual(shape, [(n, tuple(p.shape)) for n, p in m.named_parameters()])

    def test_set_independent_has_no_selected_path(self):
        m, o = Policy("Set-Independent-PPO"), stack([observation(), observation()])
        reference = m.flush_logits(o, torch.tensor([0, 0]))
        for selected in (torch.tensor([1, 2]), torch.tensor([3, 0]), torch.tensor([3, 3])):
            self.assertTrue(torch.equal(reference, m.flush_logits(o, selected)))
        self.assertFalse(any("null" in n or "selected" in n for n, _ in m.named_parameters()))
        self.assertEqual(m.flush_wallet[0].in_features, 132)
        self.assertEqual(m.flush_noop[0].in_features, 68)

    def test_conditional_signal_is_connected(self):
        for method in ("Flat-SC-PPO", "Set-SC-PPO"):
            torch.manual_seed(31)
            m, o = Policy(method, 3), observation()
            self.assertFalse(
                torch.equal(
                    m.flush_logits(o, torch.tensor([0])), m.flush_logits(o, torch.tensor([3]))
                )
            )
            m.flush_logits(o, torch.tensor([0])).sum().backward()
            self.assertGreater(
                sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None), 0
            )

    def test_set_permutation_joint_probability_and_value(self):
        for method in ("Set-SC-PPO", "Set-Independent-PPO"):
            torch.manual_seed(5)
            m, o = Policy(method), observation()
            perm = torch.tensor([2, 0, 1])
            cols = torch.tensor([2, 0, 1, 3])
            po = {k: v.clone() for k, v in o.items()}
            po["tokens"] = o["tokens"][:, perm]
            for key in ("settle_mask", "flush_mask"):
                po[key] = o[key][:, cols]
            torch.testing.assert_close(
                m.joint_probabilities(po), m.joint_probabilities(o)[:, cols][:, :, cols]
            )
            torch.testing.assert_close(m.value(po), m.value(o))

    def test_argmax_tie_is_not_equivariance_guarantee(self):
        old = torch.tensor([1.0, 1.0, 0.0])
        perm = torch.tensor([1, 0, 2])
        self.assertNotEqual(int(perm[old[perm].argmax()]), int(old.argmax()))

    def test_condition_batch_shape_rejects_joint_enumeration_axis(self):
        m, o = Policy("Set-SC-PPO"), observation()
        with self.assertRaises(ValueError):
            m.flush_logits(o, torch.zeros((1, 4), dtype=torch.long))

    def test_conditional_entropy_estimator_gradient_matches_exact_expectation(self):
        for method in ("Flat-SC-PPO", "Set-SC-PPO"):
            m, o = Policy(method, 3), observation()
            probabilities = m.settle_logits(o).softmax(-1).detach()[0]
            estimator = sum(
                probabilities[i] * m.entropy_estimate(o, torch.tensor([i])).sum() for i in range(4)
            )
            joint = m.joint_probabilities(o)
            exact = -(joint * joint.clamp_min(1e-30).log()).sum()
            parameters = [p for n, p in m.named_parameters() if "critic" not in n]
            estimated_grads = torch.autograd.grad(
                estimator, parameters, allow_unused=True, retain_graph=True
            )
            exact_grads = torch.autograd.grad(exact, parameters, allow_unused=True)
            for p, a, b in zip(parameters, estimated_grads, exact_grads):
                torch.testing.assert_close(
                    torch.zeros_like(p) if a is None else a,
                    torch.zeros_like(p) if b is None else b,
                    atol=2e-6,
                    rtol=1e-4,
                )


for method in LEARNERS:

    def dimension_test(self, method=method):
        for k in (12, 24, 48):
            m, o = make_model(method, k), observation(k)
            if method == "Joint-Double-DQN":
                self.assertEqual(m(o).shape, (1, (k + 1) ** 2))
            else:
                acts, lp, val = m.sample(o)
                self.assertEqual(acts.shape, (1, 2))
                self.assertEqual(lp.shape, (1,))
                self.assertEqual(val.shape, (1,))

    setattr(ModelTests, "test_dimensions_" + method.replace("-", "_"), dimension_test)

for method in PPO_METHODS:

    def probability_test(self, method=method):
        m, o = make_model(method, 3), stack([observation(), observation()])
        p = m.joint_probabilities(o)
        torch.testing.assert_close(p.sum((1, 2)), torch.ones(2))
        acts, lp, _ = m.sample(o)
        direct = p[torch.arange(2), acts[:, 0], acts[:, 1]].log()
        torch.testing.assert_close(lp, direct)
        newlp, _, _ = m.evaluate(o, acts)
        torch.testing.assert_close((newlp - lp).exp(), torch.ones(2))

    setattr(
        ModelTests, "test_probability_and_logprob_" + method.replace("-", "_"), probability_test
    )

    def mask_test(self, method=method):
        m, o = make_model(method, 3), observation()
        o["settle_mask"][:] = False
        o["settle_mask"][:, -1] = True
        o["flush_mask"][:, 0] = False
        p = m.joint_probabilities(o)
        self.assertEqual(float(p[:, :-1].sum()), 0)
        self.assertEqual(float(p[:, :, 0].sum()), 0)
        torch.testing.assert_close(p.sum(), torch.tensor(1.0))

    setattr(ModelTests, "test_masking_" + method.replace("-", "_"), mask_test)


class LearningTests(unittest.TestCase):
    def test_double_target_uses_online_argmax_target_gather(self):
        class Q:
            def __init__(self, values):
                self.values = torch.tensor([values], dtype=torch.float32)

            def __call__(self, obs):
                return self.values.expand(2, -1)

        target = double_targets(
            Q([1, 9]), Q([20, 3]), None, torch.tensor([1.0, 1.0]), torch.tensor([False, True]), 0.5
        )
        torch.testing.assert_close(target, torch.tensor([2.5, 1.0]))

    def test_replay_copy_and_rng_resume(self):
        r, o = Replay(4, 21), observation()
        for i in range(4):
            r.add(o, i, i, o, False)
        o["tokens"].zero_()
        self.assertGreater(float(r.data[0][0]["tokens"].sum()), 0)
        restored = Replay()
        restored.load_state_dict(r.state_dict())
        self.assertTrue(torch.equal(r.sample(3)[1], restored.sample(3)[1]))

    def test_target_frozen_until_scheduled_sync(self):
        m = make_model("Joint-Double-DQN", 3)
        tr, o = DQNTrainer(m, target_interval=2), observation()
        target = copy.deepcopy(tr.target.state_dict())
        batch = (
            stack([o] * 4),
            torch.tensor([0, 0, 0, 0]),
            torch.ones(4),
            stack([o] * 4),
            torch.ones(4, dtype=torch.bool),
        )
        tr.update(batch)
        self.assertTrue(all(torch.equal(v, target[k]) for k, v in tr.target.state_dict().items()))
        self.assertTrue(all(p.grad is None for p in tr.target.parameters()))
        tr.update(batch)
        self.assertTrue(
            all(torch.equal(v, m.state_dict()[k]) for k, v in tr.target.state_dict().items())
        )

    def test_gae_episode_boundaries(self):
        a, r = gae(
            torch.tensor([1.0, 2.0]), torch.zeros(2), torch.tensor([True, True]), bootstrap=100.0
        )
        torch.testing.assert_close(a, torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(r, a)

    def test_ppo_kernel_changes_parameters(self):
        m, o = Policy("Set-SC-PPO"), stack([observation()] * 4)
        actions, lp, _ = m.sample(o)
        before = [p.detach().clone() for p in m.parameters()]
        loss = ppo_update(
            m,
            torch.optim.Adam(m.parameters(), lr=3e-4),
            o,
            actions,
            lp,
            torch.arange(4.0).float(),
            torch.arange(4.0).float(),
        )
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, m.parameters())))
