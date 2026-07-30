import unittest

import torch

from ifmdd_losses import (
    CTCLossWithLabelPriors,
    batched_ordered_multilabel_loss,
    build_s3t2_utterance_arcs,
    batched_ottc_loss_bucketized,
    expand_subphonetic_targets,
    make_ottc_inputs,
    s3t2_greedy_complete,
    s3t2_star_star_greedy_complete,
    s3t2_topology_viterbi,
    topology_forward_sum_loss,
)


class IfMddLossTest(unittest.TestCase):
    def test_ordered_multilabel_loss_has_gradients(self):
        logits = torch.randn(2, 5, 3, requires_grad=True)
        targets = torch.tensor(
            [
                [[0, 0, 0], [1, 0, 1], [0, 1, 0]],
                [[0, 0, 0], [0, 0, 1], [0, 0, 0]],
            ],
            dtype=torch.float32,
        )
        frame_mask = torch.ones(2, 5, dtype=torch.bool)
        target_mask = torch.tensor(
            [[True, True, True], [True, True, False]]
        )
        frame_weights = frame_mask / frame_mask.sum(dim=1, keepdim=True)
        target_weights = target_mask / target_mask.sum(dim=1, keepdim=True)
        loss = batched_ordered_multilabel_loss(
            logits,
            targets,
            frame_weights,
            target_weights,
            frame_mask,
            target_mask,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(logits.grad.abs().sum().item(), 0)

    def test_ottc_backpropagates_to_logits_and_weights(self):
        logits = torch.randn(2, 12, 8, requires_grad=True)
        weight_logits = torch.randn(2, 12, requires_grad=True)
        input_lengths = torch.tensor([12, 9])
        targets = torch.tensor([[1, 2, 3, 4], [2, 3, 0, 0]])
        target_lengths = torch.tensor([4, 2])
        frame_weights, target_weights, frame_mask, one_hot = make_ottc_inputs(
            logits, input_lengths, targets, target_lengths, weight_logits
        )
        target_mask = torch.arange(4).unsqueeze(0) < target_lengths.unsqueeze(1)
        loss = batched_ottc_loss_bucketized(
            logits,
            one_hot,
            frame_weights,
            target_weights,
            frame_mask,
            target_mask,
        )
        loss.backward()
        self.assertGreater(logits.grad.abs().sum().item(), 0)
        self.assertGreater(weight_logits.grad.abs().sum().item(), 0)

    def test_label_prior_epoch_update_and_checkpoint_roundtrip(self):
        criterion = CTCLossWithLabelPriors(vocab_size=8, blank=0)
        raw = torch.randn(2, 12, 8, requires_grad=True)
        log_probs = torch.log_softmax(raw, dim=-1)
        loss = criterion(
            log_probs=log_probs,
            targets=torch.tensor([1, 2, 3, 4, 2, 3]),
            input_lengths=torch.tensor([12, 9]),
            target_lengths=torch.tensor([4, 2]),
            collect_priors=True,
        )
        loss.backward()
        self.assertTrue(criterion.finalize_epoch())
        self.assertTrue(criterion.prior_initialized.item())

        restored = CTCLossWithLabelPriors(vocab_size=8, blank=0)
        restored.load_state_dict(criterion.state_dict(), strict=True)
        torch.testing.assert_close(restored.log_priors, criterion.log_priors)

    def test_subphonetic_target_expansion(self):
        expanded, lengths = expand_subphonetic_targets(
            torch.tensor([1, 3, 2]),
            torch.tensor([2, 1]),
        )
        self.assertEqual(expanded.tolist(), [1, 2, 3, 7, 8, 9, 4, 5, 6])
        self.assertEqual(lengths.tolist(), [6, 3])

    def test_s3t2_star_star_completion(self):
        # token 1: S0 loop, skip S1, S2 -> emit token 1
        # token 2: S0, S1 loop, S2 -> emit token 2
        frame_ids = torch.tensor(
            [[1, 1, 0, 3, 0, 4, 5, 5, 6, 0, 7, 0]]
        )
        hypotheses = s3t2_star_star_greedy_complete(
            frame_ids, torch.tensor([12])
        )
        self.assertEqual(hypotheses, [[1, 2]])

    def test_s3t2_accepts_two_state_completion(self):
        # S3T2 permits S0->S2; S0->S1->S2 is also legal.
        frame_ids = torch.tensor([[1, 3, 0, 4, 5, 6, 0]])
        hypotheses = s3t2_greedy_complete(frame_ids, torch.tensor([7]))
        self.assertEqual(hypotheses, [[1, 2]])

    def test_s3t2_topology_arcs_match_original(self):
        plain, plain_final = build_s3t2_utterance_arcs([1], "s3_t2")
        starstar, starstar_final = build_s3t2_utterance_arcs(
            [1], "s3_t2_star_star"
        )
        self.assertEqual(plain_final, 4)
        self.assertEqual(starstar_final, 4)
        plain_triples = {(arc.src, arc.dst, arc.label) for arc in plain}
        starstar_triples = {(arc.src, arc.dst, arc.label) for arc in starstar}
        # Both topologies have the two-emission completion S0 -> S2.
        self.assertIn((0, 1, 1), plain_triples)
        self.assertIn((1, 4, 3), plain_triples)
        # Only S3T2** adds S0 and S2 self-loop paths.
        self.assertNotIn((1, 1, 1), plain_triples)
        self.assertIn((1, 1, 1), starstar_triples)
        self.assertIn((3, 3, 3), starstar_triples)

    def test_topology_forward_sum_is_differentiable(self):
        logits = torch.randn(1, 6, 4, requires_grad=True)
        loss = topology_forward_sum_loss(
            torch.log_softmax(logits, dim=-1),
            torch.tensor([6]),
            torch.tensor([1]),
            torch.tensor([1]),
            topology="s3_t2",
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_topology_viterbi_two_state_completion(self):
        logits = torch.full((1, 2, 4), -20.0)
        logits[0, 0, 1] = 20.0  # phone 1, S0
        logits[0, 1, 3] = 20.0  # phone 1, S2
        hypotheses = s3t2_topology_viterbi(
            torch.log_softmax(logits, dim=-1),
            torch.tensor([2]),
            topology="s3_t2",
        )
        self.assertEqual(hypotheses, [[1]])


if __name__ == "__main__":
    unittest.main()
