import json

import pytest

from restock.agent.tokens import (
    count_tokens,
    counter,
    hub_cache,
    token_id,
    tokenizer_counter,
    tokenizer_file,
)


def save_tokenizer(path) -> None:
    """A tokenizer that splits on whitespace and punctuation and knows three words."""
    vocab = {"[UNK]": 0, "type": 1, "Product": 2, "name": 3}
    definition = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(definition))


def test_count_tokens_splits_words_and_punctuation():
    assert count_tokens("type Product { name: String! }") == 8


def test_count_tokens_treats_empty_as_zero():
    assert count_tokens("") == 0


def test_tokenizer_counter_counts_with_the_tokenizer_in_a_file(tmp_path):
    save_tokenizer(tmp_path / "tokenizer.json")
    count = tokenizer_counter(str(tmp_path / "tokenizer.json"))

    assert count("type Product { name: String! }") == 8
    assert count("") == 0
    # No special tokens are added around the text.
    assert count("type") == 1


def test_tokenizer_counter_accepts_a_model_directory(tmp_path):
    save_tokenizer(tmp_path / "merged" / "tokenizer.json")
    assert tokenizer_counter(str(tmp_path / "merged"))("type Product") == 2


def test_a_model_id_is_looked_up_in_the_hub_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    file = tmp_path / "hub" / "models--Acme--Small" / "snapshots" / "abc123" / "tokenizer.json"
    save_tokenizer(file)

    assert hub_cache() == tmp_path / "hub"
    assert tokenizer_file("Acme/Small") == file
    assert tokenizer_counter("Acme/Small")("name name") == 2


def test_the_hub_cache_variable_wins_over_the_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "cache"))
    assert hub_cache() == tmp_path / "cache"


def test_an_unknown_tokenizer_is_an_error_that_names_the_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="'regex'"):
        tokenizer_file("Acme/Missing")


def test_counter_by_name(tmp_path):
    save_tokenizer(tmp_path / "tokenizer.json")

    assert counter("regex") is count_tokens
    assert counter(str(tmp_path))("type Product") == 2


def test_the_id_of_a_token_the_tokenizer_writes_as_one(tmp_path):
    save_tokenizer(tmp_path / "tokenizer.json")

    assert token_id(str(tmp_path), "Product") == 2
    with pytest.raises(ValueError, match="2 tokens"):
        token_id(str(tmp_path), "type Product")
