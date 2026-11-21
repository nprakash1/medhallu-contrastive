import re

import pytest
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

from medhallu.data import make_splits, synthetic_records


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    """A randomly initialized 2-layer BERT whose vocab covers the synthetic records."""
    root = tmp_path_factory.mktemp("tiny_bert")
    words = set()
    for r in synthetic_records(60):
        for text in (r.question, r.correct, r.hallucinated, *r.knowledge):
            words.update(re.findall(r"\w+|[^\w\s]", text.lower()))
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *sorted(words)]
    (root / "vocab.txt").write_text("\n".join(vocab) + "\n")
    tokenizer = BertTokenizerFast(vocab_file=str(root / "vocab.txt"), do_lower_case=True)
    tokenizer.save_pretrained(root)
    config = BertConfig(
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=128, num_labels=1,
    )
    BertForSequenceClassification(config).save_pretrained(root)
    return str(root)


@pytest.fixture
def tiny_splits():
    return make_splits(synthetic_records(60, "pqa_artificial"), synthetic_records(20, "pqa_labeled", seed=1), dev_size=15)
