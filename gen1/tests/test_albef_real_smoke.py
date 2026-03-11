import os
import sys
import unittest

import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(THIS_DIR, '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gen1.albef_gen_i import gradient_reachability_step, load_albef_with_tool_utils


class TestALBEFRealSmoke(unittest.TestCase):
    def test_real_albef_itm_gradient_reachability(self):
        cfg_path = '/mnt/data/wzh/GG/configs/Retrieval_flickr_test.yaml'
        ckpt_path = '/mnt/data/wzh/GG/checkpoint/ALBEF/flickr30k.pth'

        self.assertTrue(os.path.exists(cfg_path), f'missing cfg: {cfg_path}')
        self.assertTrue(os.path.exists(ckpt_path), f'missing ckpt: {ckpt_path}')

        device = torch.device('cpu')
        albef_model, tokenizer, image_res = load_albef_with_tool_utils(
            config_path=cfg_path,
            ckpt_path=ckpt_path,
            device=device,
            text_encoder='bert-base-uncased',
        )

        text = ["a photo of a dog"]
        text_input = tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=30,
            return_tensors='pt',
        )
        text_input = type('TextInput', (), {
            'input_ids': text_input['input_ids'].to(device),
            'attention_mask': text_input['attention_mask'].to(device),
        })()

        # Latent -> image decode function for smoke gradient check.
        z = torch.randn(1, 3, 32, 32, requires_grad=True, device=device)

        def decode_fn(latent):
            return torch.sigmoid(
                torch.nn.functional.interpolate(
                    latent, size=(image_res, image_res), mode='bilinear', align_corners=False
                )
            )

        metrics = gradient_reachability_step(
            z=z,
            decode_fn=decode_fn,
            albef_model=albef_model,
            text_input=text_input,
        )

        self.assertGreater(metrics['grad_norm'], 0.0)


if __name__ == '__main__':
    unittest.main()
