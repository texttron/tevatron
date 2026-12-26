"""Check the two DSE wrappers against the trainer used in both examples."""

import tempfile
import unittest

import torch
from dse import DSEModel
from qwen.dse import DSEModel as QwenDSEModel
from transformers import (
    Phi3Config,
    Phi3ForCausalLM,
    Qwen2VLConfig,
    Qwen2VLForConditionalGeneration,
    TrainingArguments,
)

from tevatron.retriever.trainer import TevatronTrainer


class DSECheckpointTest(unittest.TestCase):
    def test_save_and_reload_encoder(self):
        text = {
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
        }
        vision = {"depth": 1, "embed_dim": 32, "hidden_size": 32, "num_heads": 4}
        for wrapper, encoder in (
            (DSEModel, Phi3ForCausalLM(Phi3Config(**text))),
            (
                QwenDSEModel,
                Qwen2VLForConditionalGeneration(
                    Qwen2VLConfig(**text, vision_config=vision)
                ),
            ),
        ):
            with self.subTest(wrapper=wrapper), tempfile.TemporaryDirectory() as out:
                args = TrainingArguments(output_dir=out, use_cpu=True, report_to="none")
                original_width = getattr(encoder.config, "hidden_size", None)
                trainer = TevatronTrainer(model=wrapper(encoder), args=args)
                trainer.save_model()

                restored = type(encoder).from_pretrained(out, local_files_only=True)
                self.assertEqual(trainer.model.hidden_size, text["hidden_size"])
                self.assertEqual(
                    getattr(encoder.config, "hidden_size", None), original_width
                )
                torch.testing.assert_close(
                    encoder.state_dict(), restored.state_dict(), atol=0, rtol=0
                )
