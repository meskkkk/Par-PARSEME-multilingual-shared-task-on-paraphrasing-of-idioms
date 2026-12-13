"""The generator: writes the candidate rewrites with an LLM behind any OpenAI-compatible API.

It is a replaceable box. The same code talks to a free hosted API (e.g. Groq or Google's Gemini API), to vLLM
serving Qwen3-8B (Model 2's generator), or to a fine-tuned small model (Model 4), by changing three
environment variables: GEN_BASE_URL, GEN_API_KEY, GEN_MODEL. The live demo uses Groq's free tier
(GEN_BASE_URL=https://api.groq.com/openai/v1, GEN_MODEL=openai/gpt-oss-120b).

The prompt follows Model 2's design: the idiom is marked with [[ ]], similar solved examples from the training data
are shown (retrieval), and the model must change only the marked words. One answer at low temperature plus
GEN_CANDIDATES - 1 sampled answers give the pool the scorer picks from.

If the user does not mark the idiom, find_idiom() asks the same LLM for the idiom's words and the code puts the
[[ ]] around them (the paper's encoder idiom finder does not fit in the demo's 1 GB of memory).
"""
import asyncio
import re

import httpx

from .config import settings
from .store import store

LANG_NAMES = {"EL": "Greek", "FA": "Persian", "FR": "French", "HE": "Hebrew", "JA": "Japanese", "KA": "Georgian",
              "LV": "Latvian", "PL": "Polish", "PT": "Portuguese", "RO": "Romanian", "SL": "Slovene",
              "SV": "Swedish", "UK": "Ukrainian", "EN": "English", "IT": "Italian"}

SYSTEM = ("You rewrite sentences so that an idiom disappears. The idiom is marked with [[ ]]. Replace only the "
          "marked words with plain, literal words that keep the same meaning. Treat the marked words as an idiom "
          "even if they look like a term or a name, and never copy them. Copy every other word exactly. Answer "
          "with the rewritten sentence only, in the same language, without brackets or notes.")


FINDER_SYSTEM = ("You find idioms. An idiom is a multiword expression whose meaning is not literal (e.g. 'kick the "
                 "bucket' = die). Given a sentence, answer with the words of its idiom copied EXACTLY as they appear "
                 "in the sentence (same spelling, same inflection), and nothing else. If the idiom's words are not "
                 "next to each other, give them in order separated by ' ... '. If there is no idiom, answer NONE.")


class GeneratorUnavailable(Exception):
    pass


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def mark_span(sentence: str, idiom: str) -> str | None:
    """Put [[ ]] around the idiom's words in the sentence. Returns None if the words are not found."""
    idiom = _norm(idiom.strip().strip('"\'').strip().rstrip("."))
    if not idiom or idiom.upper() == "NONE":
        return None
    parts = [p.strip() for p in re.split(r"\s*(?:\.\.\.|…)\s*", idiom) if p.strip()]
    out, pos = sentence, 0
    for part in parts:                        # each piece, in order, case-insensitive
        m = re.compile(re.escape(part), re.I).search(out, pos)
        if not m:
            return None
        out = out[:m.start()] + "[[" + m.group(0) + "]]" + out[m.end():]
        pos = m.end() + 4
    return out


def build_messages(marked: str, lang: str) -> list[dict]:
    name = LANG_NAMES.get(lang.upper(), lang)
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in store.similar_examples(lang.upper(), marked, settings.gen_examples):
        msgs.append({"role": "user", "content": f"Language: {name}\nSentence: {ex['marked']}"})
        msgs.append({"role": "assistant", "content": ex["minimal"]})
    msgs.append({"role": "user", "content": f"Language: {name}\nSentence: {marked}"})
    return msgs


def clean_answer(text: str) -> str:
    text = text or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = text.split("\n")[0].strip().strip('"').strip()
    return text.replace("[[", "").replace("]]", "")


class Generator:
    def __init__(self):
        self.client: httpx.AsyncClient | None = None

    @property
    def configured(self) -> bool:
        return settings.generator == "openai" and bool(settings.gen_base_url and settings.gen_model)

    async def start(self):
        self.client = httpx.AsyncClient(timeout=settings.gen_timeout_s)

    async def stop(self):
        if self.client:
            await self.client.aclose()

    async def _one(self, messages, temperature: float) -> str:
        return clean_answer(await self._raw(messages, temperature))

    async def _raw(self, messages, temperature: float) -> str:
        body = {"model": settings.gen_model, "messages": messages, "temperature": temperature,
                "top_p": 0.95, "max_tokens": settings.gen_max_tokens}
        # Reasoning models (e.g. gpt-oss) spend output tokens on thinking first: keep it short.
        effort = settings.gen_reasoning_effort or ("low" if "gpt-oss" in settings.gen_model else "")
        if effort:
            body["reasoning_effort"] = effort
        r = await self.client.post(
            settings.gen_base_url.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {settings.gen_api_key}"}, json=body)
        r.raise_for_status()
        return r.json()["choices"][0]["message"].get("content") or ""

    async def find_idiom(self, sentence: str, lang: str) -> str | None:
        """Idiom finder for unmarked input: the LLM names the idiom's words, the code marks them with [[ ]].
        The code checks the words really occur in the sentence, so the sentence itself is never changed."""
        if not self.configured:
            raise GeneratorUnavailable("no generator configured to find the idiom")
        name = LANG_NAMES.get(lang.upper(), lang)
        messages = [{"role": "system", "content": FINDER_SYSTEM}]
        for ex in store.similar_examples(lang.upper(), sentence, settings.gen_examples):
            spans_ = re.findall(r"\[\[(.+?)\]\]", ex["marked"])
            if spans_:
                plain = _norm(ex["marked"].replace("[[", "").replace("]]", ""))
                messages.append({"role": "user", "content": f"Language: {name}\nSentence: {plain}"})
                messages.append({"role": "assistant", "content": " ... ".join(spans_)})
        messages.append({"role": "user", "content": f"Language: {name}\nSentence: {sentence}"})
        try:
            raw = await self._raw(messages, 0.0)
        except Exception as e:  # noqa: BLE001
            raise GeneratorUnavailable(f"idiom finder failed: {e!r}"[:200])
        raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S).strip().split("\n")[0]
        return mark_span(sentence, raw)

    async def candidates(self, marked: str, lang: str) -> list[str]:
        if not self.configured:
            raise GeneratorUnavailable("no generator configured")
        messages = build_messages(marked, lang)
        temps = [0.2] + [0.8] * (max(1, settings.gen_candidates) - 1)
        results = await asyncio.gather(*[self._one(messages, t) for t in temps], return_exceptions=True)
        out = list(dict.fromkeys(r for r in results if isinstance(r, str) and r))  # drop empty and duplicate answers
        if not out:
            first_error = next((r for r in results if isinstance(r, Exception)), None)
            raise GeneratorUnavailable(f"generator failed: {first_error!r}"[:200])
        return out


generator = Generator()
