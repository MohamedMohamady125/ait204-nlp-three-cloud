"""Behavioral test: the fine-tuned model must strictly outperform the
zero-shot baseline on a frozen sample of the held-out test split."""

import json
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "eval_sample.json"


@pytest.mark.skipif(not FIXTURE.exists(),
                    reason="eval sample fixture not generated yet")
def test_finetuned_strictly_beats_zero_shot():
    from api import inference

    sample = json.loads(FIXTURE.read_text())
    ft_correct = zs_correct = 0
    for item in sample:
        ft_label, _ = inference.predict_finetuned(item["text"])
        zs_label, _ = inference.predict_zero_shot(item["text"])
        ft_correct += ft_label == item["label"]
        zs_correct += zs_label == item["label"]

    n = len(sample)
    print(f"fine-tuned {ft_correct}/{n}, zero-shot {zs_correct}/{n}")
    assert ft_correct > zs_correct, (
        f"fine-tuned ({ft_correct}/{n}) must strictly beat "
        f"zero-shot ({zs_correct}/{n})")
