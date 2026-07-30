import unittest
from types import SimpleNamespace

import k2
import torch
from torch import nn

from model import AsrModel
from zipformer import Zipformer2


class IdentityEmbed(nn.Module):
    def forward(self, x, x_lens):
        return x, x_lens


class IntermediateOttcProbeTest(unittest.TestCase):
    def test_large_fraction_mapping(self):
        encoder = SimpleNamespace(num_encoder_layers=(4, 3, 4, 5, 4, 4))
        self.assertEqual(
            AsrModel._resolve_intermediate_ottc_position(encoder, "quarter"),
            (1, 1, 6),
        )
        self.assertEqual(
            AsrModel._resolve_intermediate_ottc_position(encoder, "middle"),
            (3, 0, 12),
        )
        self.assertEqual(
            AsrModel._resolve_intermediate_ottc_position(
                encoder, "three-quarter"
            ),
            (4, 1, 18),
        )

    @staticmethod
    def _make_encoder():
        return Zipformer2(
            output_downsampling_factor=2,
            downsampling_factor=(1, 2),
            encoder_dim=(32, 32),
            num_encoder_layers=(1, 1),
            encoder_unmasked_dim=(32, 32),
            query_head_dim=(8, 8),
            pos_head_dim=(2, 2),
            value_head_dim=(4, 4),
            num_heads=(4, 4),
            feedforward_dim=(64, 64),
            cnn_module_kernel=(7, 7),
            pos_dim=16,
            dropout=0.0,
            warmup_batches=4,
        )

    def test_pre_upsampling_shape_and_lengths(self):
        encoder = self._make_encoder().eval()
        x = torch.randn(17, 2, 32)
        x_lens = torch.tensor([17, 13])
        mask = torch.arange(17).unsqueeze(0) >= x_lens.unsqueeze(1)
        final, final_lens, hidden, hidden_lens = (
            encoder.forward_with_intermediate(
                x,
                x_lens,
                stack_idx=1,
                layer_idx=0,
                src_key_padding_mask=mask,
            )
        )
        self.assertEqual(final.shape, (9, 2, 32))
        self.assertEqual(hidden.shape, (9, 2, 32))
        torch.testing.assert_close(final_lens, torch.tensor([9, 7]))
        torch.testing.assert_close(hidden_lens, torch.tensor([9, 7]))

    def test_probe_loss_backpropagates(self):
        encoder = self._make_encoder()
        model = AsrModel(
            encoder_embed=IdentityEmbed(),
            encoder=encoder,
            encoder_dim=32,
            vocab_size=8,
            use_transducer=False,
            use_ctc=True,
            ctc_loss_type="ctc",
            intermediate_ottc_position="middle",
        )
        features = torch.randn(2, 17, 32)
        feature_lens = torch.tensor([17, 13])
        _, _, hidden, hidden_lens = model.forward_encoder_with_intermediate(
            features, feature_lens
        )
        logits = model.intermediate_ottc_output(hidden)
        targets = torch.tensor([1, 2, 3, 2, 4])
        target_lens = torch.tensor([3, 2])
        loss = model._forward_ottc_with_weight_head(
            hidden,
            logits,
            hidden_lens,
            targets,
            target_lens,
            model.intermediate_ottc_weight_output,
        )
        loss.backward()
        self.assertGreater(
            model.intermediate_ottc_output[1].weight.grad.abs().sum().item(), 0
        )
        self.assertGreater(
            model.intermediate_ottc_weight_output.weight.grad.abs().sum().item(),
            0,
        )
        first_layer = encoder.encoders[0].layers[0]
        self.assertTrue(
            any(
                parameter.grad is not None
                and parameter.grad.abs().sum().item() > 0
                for parameter in first_layer.parameters()
            )
        )

    def test_full_model_returns_separate_ctc_and_probe_losses(self):
        model = AsrModel(
            encoder_embed=IdentityEmbed(),
            encoder=self._make_encoder(),
            encoder_dim=32,
            vocab_size=8,
            use_transducer=False,
            use_ctc=True,
            ctc_loss_type="ctc",
            intermediate_ottc_position="three-quarter",
        )
        outputs = model(
            x=torch.randn(2, 17, 32),
            x_lens=torch.tensor([17, 13]),
            y=k2.RaggedTensor([[1, 2, 3], [2, 4]]),
        )
        self.assertEqual(len(outputs), 7)
        ctc_loss = outputs[2]
        probe_loss = outputs[5]
        diacritic_loss = outputs[6]
        self.assertTrue(torch.isfinite(ctc_loss))
        self.assertTrue(torch.isfinite(probe_loss))
        self.assertEqual(diacritic_loss.numel(), 0)
        (0.5 * ctc_loss + 0.5 * probe_loss).backward()


if __name__ == "__main__":
    unittest.main()
