from __future__ import annotations

import pytest
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import BertConfig, BertModel

from ai_client.model_setup_bert import PLMICDModel

TOP50_CODES = (
    "A4151",
    "A4189",
    "A419",
    "C7931",
    "E1165",
    "F10129",
    "F10229",
    "F10239",
    "F29",
    "F319",
    "F329",
    "F332",
    "I110",
    "I130",
    "I132",
    "I214",
    "I2510",
    "I25110",
    "I2699",
    "I350",
    "I472",
    "I480",
    "I4891",
    "I5023",
    "I5033",
    "I671",
    "J189",
    "J441",
    "J690",
    "K3580",
    "K7031",
    "K921",
    "L03115",
    "L03116",
    "M1711",
    "N179",
    "N390",
    "O34211",
    "O480",
    "R0789",
    "R079",
    "R109",
    "R42",
    "R45851",
    "R55",
    "S065X0A",
    "T814XXA",
    "T82868A",
    "U071",
    "Z5111",
)

NUM_LABELS = 6
SEQ_LEN = 8
HIDDEN = 16


def make_tiny_model(seed: int = 0, num_labels: int = NUM_LABELS) -> PLMICDModel:
    torch.manual_seed(seed)
    cfg = BertConfig(
        vocab_size=64,
        hidden_size=HIDDEN,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    encoder = get_peft_model(
        BertModel(cfg),
        LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=["query", "value"],
        ),
    )
    for name, p in encoder.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.1)
    return PLMICDModel(encoder, num_labels=num_labels, hidden_size=HIDDEN)


class TinyDataset:
    def __init__(self, n: int, num_labels: int = NUM_LABELS, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        self.items = []
        for _ in range(n):
            labels = (torch.rand(num_labels, generator=g) < 0.3).float()
            self.items.append(
                {
                    "input_ids": torch.randint(1, 64, (SEQ_LEN,), generator=g),
                    "attention_mask": torch.ones(SEQ_LEN, dtype=torch.long),
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


@pytest.fixture
def tiny_model() -> PLMICDModel:
    return make_tiny_model()


@pytest.fixture
def tiny_dataset() -> TinyDataset:
    return TinyDataset(32)
