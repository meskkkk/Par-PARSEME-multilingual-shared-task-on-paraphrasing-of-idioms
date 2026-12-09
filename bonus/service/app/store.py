"""Storage: precomputed answers, retrieval examples, and an LRU cache.

* answers.json.gz holds Model 3's final answer for the 1,601 training sentences, plus each sentence's gold minimal
  rewrite (training data, used as retrieval examples for the generator prompt). In production this would be a
  database (e.g. Azure Cosmos DB or Table Storage) filled by the batch pipeline; a read-only file in the image is
  enough for the demo and costs nothing.
* The LRU cache keeps recent answers so repeated sentences never reach the model.
"""
import gzip
import json
import re
from collections import OrderedDict

from .textcheck import unmark


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", unmark(text)).strip().lower()


def trigrams(text: str) -> set[str]:
    t = f"  {norm(text)} "
    return {t[i:i + 3] for i in range(len(t) - 2)}


class AnswerStore:
    def __init__(self):
        self.answers: dict[tuple[str, str], str] = {}
        self.examples: dict[str, list[dict]] = {}

    def load(self, path: str):
        try:
            rows = json.load(gzip.open(path, "rt", encoding="utf-8"))
        except FileNotFoundError:
            rows = []
        for r in rows:
            self.answers[(r["lang"], norm(r["sentence"]))] = r["answer"]
            if r.get("minimal"):
                self.examples.setdefault(r["lang"], []).append(
                    {"marked": r["marked_gold"], "minimal": r["minimal"], "grams": trigrams(r["sentence"])})
        return len(rows)

    def lookup(self, lang: str, marked: str) -> str | None:
        return self.answers.get((lang, norm(marked)))

    def similar_examples(self, lang: str, marked: str, k: int) -> list[dict]:
        """k most similar training sentences of the same language (character-trigram overlap), for the prompt."""
        q = trigrams(marked)
        pool = self.examples.get(lang, [])
        scored = sorted(pool, key=lambda e: -len(q & e["grams"]) / (len(q | e["grams"]) or 1))
        return [e for e in scored if norm(e["marked"]) != norm(marked)][:k]


class LRUCache:
    def __init__(self, size: int):
        self.size, self.data = size, OrderedDict()

    def get(self, key):
        if key in self.data:
            self.data.move_to_end(key)
            return self.data[key]
        return None

    def put(self, key, value):
        self.data[key] = value
        self.data.move_to_end(key)
        while len(self.data) > self.size:
            self.data.popitem(last=False)


store = AnswerStore()
