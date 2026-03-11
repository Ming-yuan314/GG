import os
import sys
import unittest
from types import SimpleNamespace

import torch
from torch import nn

# Ensure project root is on sys.path
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(THIS_DIR, '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gen1.albef_gen_i import (
    itm_guidance_loss,
    gradient_reachability_step,
    optimize_latent_with_itm,
)


class FakeALBEF(nn.Module):
    def __init__(self, hidden_size=8):
        super().__init__()
        self.image_to_hidden = nn.Linear(1, hidden_size)
        self.itm_head = nn.Linear(hidden_size, 2)

    def inference(self, image, text_input=None, use_embeds=False):
        bsz = image.size(0)
        seq_len = text_input.attention_mask.size(1)
        pooled = image.mean(dim=(1, 2, 3), keepdim=True)  # [B,1,1,1]
        cls = self.image_to_hidden(pooled.view(bsz, 1))
        fusion = torch.zeros(bsz, seq_len, cls.size(-1), device=image.device, dtype=image.dtype)
        fusion[:, 0, :] = cls
        return {'fusion_output': fusion}


class FakeCLIP(nn.Module):
    def inference_image(self, image):
        feat = image.mean(dim=(2, 3))
        feat = feat / (feat.norm(dim=-1, keepdim=True) + 1e-6)
        return {'image_feat': feat}


class TestALBEFGenI(unittest.TestCase):
    def test_margin_loss_backprop_reaches_z(self):
        torch.manual_seed(0)
        z = torch.randn(2, 3, 8, 8, requires_grad=True)

        def decode_fn(latent):
            return torch.sigmoid(latent)

        model = FakeALBEF(hidden_size=8)
        text_input = SimpleNamespace(attention_mask=torch.ones(2, 4, dtype=torch.long))

        loss = itm_guidance_loss(model, decode_fn(z), text_input)
        loss.backward()

        self.assertIsNotNone(z.grad)
        self.assertGreater(z.grad.norm().item(), 0.0)

    def test_gradient_reachability_helper(self):
        torch.manual_seed(1)
        z = torch.randn(1, 3, 4, 4, requires_grad=True)

        def decode_fn(latent):
            return torch.sigmoid(latent)

        model = FakeALBEF(hidden_size=8)
        text_input = SimpleNamespace(attention_mask=torch.ones(1, 3, dtype=torch.long))

        metrics = gradient_reachability_step(
            z=z,
            decode_fn=decode_fn,
            albef_model=model,
            text_input=text_input,
        )

        self.assertIn('score_mean', metrics)
        self.assertIn('grad_norm', metrics)
        self.assertGreater(metrics['grad_norm'], 0.0)

    def test_optimize_latent_with_itm_collects_metrics(self):
        torch.manual_seed(2)
        z = torch.randn(1, 3, 4, 4, requires_grad=True)

        def decode_fn(latent):
            return torch.sigmoid(latent)

        model = FakeALBEF(hidden_size=8)
        text_input = SimpleNamespace(
            input_ids=torch.ones(1, 4, dtype=torch.long),
            attention_mask=torch.ones(1, 4, dtype=torch.long),
        )
        opt = torch.optim.SGD([z], lr=0.1)

        metrics = optimize_latent_with_itm(
            z=z,
            decode_fn=decode_fn,
            albef_model=model,
            text_input=text_input,
            optimizer=opt,
            steps=3,
        )
        self.assertEqual(len(metrics), 3)
        self.assertIn('score_mean', metrics[0])
        self.assertIn('grad_norm', metrics[0])

    def test_optimize_with_tv_and_clip_losses(self):
        torch.manual_seed(3)
        z = torch.randn(1, 3, 4, 4, requires_grad=True)

        def decode_fn(latent):
            return torch.sigmoid(latent)

        model = FakeALBEF(hidden_size=8)
        clip_model = FakeCLIP()
        text_input = SimpleNamespace(
            input_ids=torch.ones(1, 4, dtype=torch.long),
            attention_mask=torch.ones(1, 4, dtype=torch.long),
        )
        clip_text_feat = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
        clip_text_feat = clip_text_feat / clip_text_feat.norm(dim=-1, keepdim=True)
        opt = torch.optim.SGD([z], lr=0.1)

        metrics = optimize_latent_with_itm(
            z=z,
            decode_fn=decode_fn,
            albef_model=model,
            text_input=text_input,
            optimizer=opt,
            steps=2,
            tv_weight=0.1,
            clip_weight=0.2,
            clip_model=clip_model,
            clip_text_feat=clip_text_feat,
        )
        self.assertEqual(len(metrics), 2)
        self.assertIn('tv_loss', metrics[0])
        self.assertIn('clip_loss', metrics[0])


if __name__ == '__main__':
    unittest.main()
