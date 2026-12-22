"""Token counts for schema text the agent chooses to read.

The reward discounts by how much schema was read, so every tool return needs a
count. The cost a model pays is in its own tokens, so results are reported with
``tokenizer_counter``. ``count_tokens`` needs no tokenizer file and is the
default where only relative cost matters; on compact schema text it gives about
half the count of a real tokenizer.
"""

import os
import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

TokenCounter = Callable[[str], int]

REGEX = "regex"
"""Name under which the approximate counter can be asked for."""

_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def count_tokens(text: str) -> int:
    """Number of tokens in ``text`` under the approximate counter."""
    return sum(1 for _ in _TOKEN.finditer(text))


def tokenizer_counter(name: str) -> TokenCounter:
    """Counter that uses a model's tokenizer.

    ``name`` is a ``tokenizer.json`` file, a directory holding one, or a Hugging
    Face model id that has been downloaded to the local cache. Nothing is
    fetched from the network.
    """
    # Imported here so that the rest of the package works without the library.
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_file(name)))
    # From version 1.0 of the library a tokenizer is compiled before it encodes.
    if hasattr(tokenizer, "compile"):
        tokenizer = tokenizer.compile()

    # The same few hundred type definitions are read over and over.
    @lru_cache(maxsize=8192)
    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return count


def token_id(name: str, token: str) -> int:
    """The id of ``token`` in the tokenizer called ``name``.

    Raises ``ValueError`` when the tokenizer does not write ``token`` as one token.
    """
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_file(name)))
    if hasattr(tokenizer, "compile"):
        tokenizer = tokenizer.compile()
    ids = tokenizer.encode(token, add_special_tokens=False).ids
    if len(ids) != 1:
        raise ValueError(f"{token!r} is {len(ids)} tokens in the tokenizer {name!r}, not one")
    return ids[0]


def counter(name: str) -> TokenCounter:
    """The counter called ``name``: ``regex`` or anything ``tokenizer_counter`` takes."""
    return count_tokens if name == REGEX else tokenizer_counter(name)


def tokenizer_file(name: str) -> Path:
    """Locate the ``tokenizer.json`` that ``name`` refers to."""
    path = Path(name)
    if path.is_file():
        return path
    if (path / "tokenizer.json").is_file():
        return path / "tokenizer.json"

    snapshots = hub_cache() / ("models--" + name.replace("/", "--")) / "snapshots"
    found = sorted(snapshots.glob("*/tokenizer.json"), key=lambda file: file.stat().st_mtime)
    if not found:
        raise FileNotFoundError(
            f"no tokenizer.json for {name!r}: not a file, not a directory and not in "
            f"{hub_cache()}; pass a path, or {REGEX!r} for the approximate counter"
        )
    return found[-1]


def hub_cache() -> Path:
    """Directory in which the Hugging Face hub keeps downloaded models."""
    if "HF_HUB_CACHE" in os.environ:
        return Path(os.environ["HF_HUB_CACHE"])
    home = os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    return Path(home) / "hub"
