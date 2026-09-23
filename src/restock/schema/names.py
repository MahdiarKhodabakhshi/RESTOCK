"""New names for things a simulated version renames.

A real rename is not random: `mount` became `mountName`, and a release note
would call the new name an obvious one. The styles here produce names of that
sort. Some styles are used when a model is trained and others are kept for the
simulated test, so that the test also asks whether a policy copes with a kind
of name it has never been shown.
"""

import re
from collections.abc import Container
from random import Random

TRAIN_STYLES = ("suffix", "prefix", "synonym")
HELD_OUT_STYLES = ("reorder", "generation")

SUFFIXES = ("value", "info", "data", "details", "entry", "item", "field", "record")
PREFIXES = ("current", "primary", "main", "base", "full", "raw")
# For names of one word, which cannot be reordered.
HELD_OUT_SUFFIXES = ("ref", "spec", "text", "kind")
GENERATIONS = ("v2", "next", "new")

SYNONYMS = {
    "name": ("title", "label"),
    "id": ("identifier", "key"),
    "code": ("key", "symbol"),
    "number": ("reference", "serial"),
    "count": ("total", "size"),
    "total": ("sum", "overall"),
    "price": ("cost", "rate"),
    "amount": ("sum", "figure"),
    "status": ("state", "phase"),
    "type": ("kind", "category"),
    "created": ("added", "opened"),
    "updated": ("modified", "changed"),
    "email": ("mail", "contact"),
    "address": ("location", "place"),
    "quantity": ("units", "volume"),
    "description": ("summary", "about"),
    "slug": ("handle", "path"),
    "user": ("account", "member"),
    "customer": ("buyer", "client"),
    "product": ("article", "good"),
    "products": ("articles", "goods"),
    "variant": ("option", "version"),
    "variants": ("options", "versions"),
    "order": ("purchase", "sale"),
    "orders": ("purchases", "sales"),
    "channel": ("market", "outlet"),
    "warehouse": ("depot", "storage"),
    "category": ("section", "group"),
    "collection": ("set", "series"),
    "url": ("link", "address"),
    "date": ("day", "time"),
    "weight": ("mass", "load"),
    "country": ("nation", "region"),
    "city": ("town", "locality"),
    "lines": ("rows", "entries"),
    "note": ("comment", "remark"),
    "message": ("text", "notice"),
    "active": ("enabled", "live"),
    "available": ("offered", "open"),
    "shipping": ("delivery", "dispatch"),
    "payment": ("charge", "settlement"),
    "discount": ("reduction", "rebate"),
    "stock": ("inventory", "supply"),
    "first": ("given", "fore"),
    "last": ("family", "final"),
}

_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
_NAME = re.compile(r"[_A-Za-z][_0-9A-Za-z]*")


def new_name(name: str, style: str, rng: Random, taken: Container[str] = ()) -> str:
    """A name in the given style that differs from ``name`` and from everything in ``taken``.

    The case of ``name`` is kept: ``quantityAvailable`` gives another camelCase
    name, ``PRODUCT_CREATED`` another upper-case one.
    """
    if style not in (*TRAIN_STYLES, *HELD_OUT_STYLES):
        raise ValueError(f"unknown name style: {style}")
    upper = name.isupper()
    words = split(name)
    for candidate in _candidates(words, style, rng):
        result = join(candidate, upper)
        if result != name and result not in taken and _NAME.fullmatch(result):
            return result
    # Every name of the style is in use; number one of them.
    base = join(words + ["alt"], upper)
    number = 2
    while base in taken or base == name:
        base = join([*words, "alt", str(number)], upper)
        number += 1
    return base


def split(name: str) -> list[str]:
    """The words of a camelCase or UPPER_SNAKE name, in lower case."""
    if "_" in name or name.isupper():
        return [word.lower() for word in name.split("_") if word]
    return [word.lower() for word in _CAMEL.findall(name)] or [name.lower()]


def join(words: list[str], upper: bool) -> str:
    if upper:
        return "_".join(word.upper() for word in words)
    return words[0] + "".join(word.capitalize() for word in words[1:])


def _candidates(words: list[str], style: str, rng: Random) -> list[list[str]]:
    if style == "suffix":
        return [[*words, suffix] for suffix in _shuffled(SUFFIXES, rng)]
    if style == "prefix":
        return [[prefix, *words] for prefix in _shuffled(PREFIXES, rng)]
    if style == "synonym":
        swaps = [
            [*words[:index], synonym, *words[index + 1 :]]
            for index, word in enumerate(words)
            for synonym in SYNONYMS.get(word, ())
        ]
        rng.shuffle(swaps)
        # A name without a known word gets a suffix instead.
        return swaps + _candidates(words, "suffix", rng)
    if style == "reorder":
        rotations = [words[shift:] + words[:shift] for shift in range(1, len(words))]
        rng.shuffle(rotations)
        return rotations + [[*words, suffix] for suffix in _shuffled(HELD_OUT_SUFFIXES, rng)]
    return [[*words, generation] for generation in _shuffled(GENERATIONS, rng)]


def _shuffled(items: tuple[str, ...], rng: Random) -> list[str]:
    return rng.sample(items, len(items))
