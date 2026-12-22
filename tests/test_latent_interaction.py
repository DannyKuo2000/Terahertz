import unittest

import torch

from model.latent_interaction import InteractionConfig, LatentInteraction, spatial_prior


class LatentInteractionTests(unittest.TestCase):
    def test_spatial_prior(self):
        prior = spatial_prior(InteractionConfig())
        torch.testing.assert_close(prior, prior.T)
        torch.testing.assert_close(prior.sum(), torch.tensor(1.))
        self.assertEqual(prior.diag().count_nonzero(), 0)
        self.assertGreater(prior[44, 45], prior[0, 1])
        self.assertGreater(prior[0, 99], 0)
        flat = spatial_prior(InteractionConfig(center_strength=0, global_mix=1))
        torch.testing.assert_close(flat, (1 - torch.eye(100)) / 9900)

    def test_complex_target(self):
        block = LatentInteraction(InteractionConfig(grid=2, patch_size=2))
        p = torch.tensor([[1., -1.], [-1., 1.]])
        field = torch.cat([torch.cat([p, -p], 1), torch.cat([1j*p, p*0], 1)])[None, None]
        field.requires_grad_()
        target = block.field_target(field)
        self.assertFalse(target.requires_grad)
        torch.testing.assert_close(target[0, 0], torch.tensor([1., -1., 0., 0.]))
        torch.testing.assert_close(block.field_target(field * (0.6 + 0.8j)), target)

    def test_identity_and_learning(self):
        torch.manual_seed(2)
        block = LatentInteraction(InteractionConfig())
        x = torch.rand(2, 1, 100, 100)
        adapted, relation = block(x)
        self.assertTrue(torch.equal(adapted, x))
        loss = (adapted - x.square()).square().mean() + block.relation_loss(relation, torch.zeros_like(relation))
        loss.backward()
        for p in (block.query.weight, block.readout.weight):
            self.assertGreater(p.grad.norm(), 0)
        torch.optim.SGD(block.parameters(), lr=1).step()
        updated = block(x)[0]
        self.assertFalse(torch.equal(updated, x))
        torch.testing.assert_close(block.patches(updated).mean(-1), block.patches(x).mean(-1))
        black = torch.zeros(1, 1, 97, 103)
        self.assertTrue(all(t.isfinite().all() for t in block(black)))

    def test_graph_gradients(self):
        block = LatentInteraction(InteractionConfig())
        s = torch.randn(2, 5, 112, 112, requires_grad=True)
        t = torch.randn(2, 8, 104, 104, requires_grad=True)
        loss = block.stage_loss({"a": s}, {"a": t}, (100, 100))
        loss.backward()
        self.assertIsNone(t.grad)
        self.assertGreater(s.grad.norm(), 0)
        self.assertEqual(s.grad[:, :, :6, :].count_nonzero(), 0)
        with self.assertRaises(ValueError):
            block(torch.zeros(1, 3, 100, 100))
