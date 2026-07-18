import unittest

import torch

from ifmdd_losses import (
    CTCLossWithLabelPriors,
    batched_ottc_loss_bucketized,
    make_ottc_inputs,
)


class IfMddLossTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
