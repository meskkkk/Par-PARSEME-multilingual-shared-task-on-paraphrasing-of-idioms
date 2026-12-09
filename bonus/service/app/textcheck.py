"""The filter of Model 3: is the idiom gone, and is the candidate clean?

Same rules as Notebook 3 (m3-nb3-all-seeds), without gold data:
* idiom check: at least one word inside [[ ]] must be missing from the candidate. Notebook 3 used the official
  evaluate.py for this; here a dependency-free word check is used (for Japanese, which has no spaces, the marked
  span must be missing as a whole).
* clean check: reject a foreign writing system, an added note (line break, extra brackets, the word "idiom"),
  or a candidate more than twice as long as the source.
"""
import re
import unicodedata

MARK_RE = re.compile(r"\[\[(.+?)\]\]")
WORD_RE = re.compile(r"\w+", re.UNICODE)
NO_SPACE_LANGS = {"JA", "ZH"}
JA_SCRIPTS = {"CJK", "HIRAGANA", "KATAKANA", "FULLWIDTH", "HALFWIDTH", "IDEOGRAPHIC"}
MAX_LEN_RATIO = 2.0


def spans(marked: str) -> list[str]:
    return [s.strip() for s in MARK_RE.findall(marked) if s.strip()]


def unmark(marked: str) -> str:
    return re.sub(r"\s+", " ", MARK_RE.sub(lambda m: m.group(1), marked)).strip()


def idiom_removed(marked: str, candidate: str, lang: str) -> bool:
    found = spans(marked)
    if not found:                       # nothing marked: only require some change
        return candidate.strip() != unmark(marked)
    if lang.upper() in NO_SPACE_LANGS:
        return any(s not in candidate for s in found)
    cand_words = {w.lower() for w in WORD_RE.findall(candidate)}
    idiom_words = [w.lower() for s in found for w in WORD_RE.findall(s)]
    return any(w not in cand_words for w in idiom_words) if idiom_words else True


def _scripts(text: str, lang: str) -> set[str]:
    out = set()
    for ch in text:
        if ch.isalpha():
            try:
                name = unicodedata.name(ch).split()[0]
            except ValueError:
                continue
            out.add("JA" if lang.upper() == "JA" and name in JA_SCRIPTS else name)
    return out


def why_unclean(source: str, cand: str, lang: str) -> str:
    """Reason a human judge would mark the candidate down; "" = clean."""
    new = _scripts(cand, lang) - _scripts(source, lang)
    if new:
        return "foreign script: " + ",".join(sorted(new))
    if "\\n" in cand or "\n" in cand:
        return "added note (line break)"
    for o in "([":
        if cand.count(o) > source.count(o):
            return "added note (bracket)"
    if "idiom" in cand.lower() and "idiom" not in source.lower():
        return "added note ('idiom')"
    if len(cand) > MAX_LEN_RATIO * max(len(source), 1):
        return "too long"
    if not cand.strip():
        return "empty"
    return ""


def filter_candidates(marked: str, candidates: list[str], lang: str) -> tuple[list[int], list[dict]]:
    """Indices that pass (idiom gone and clean), with the same fallbacks as Notebook 3, plus a report per candidate."""
    source = unmark(marked)
    report = []
    for c in candidates:
        report.append({"idiom_removed": idiom_removed(marked, c, lang), "unclean": why_unclean(source, c, lang)})
    passed = [i for i, r in enumerate(report) if r["idiom_removed"] and not r["unclean"]]
    if not passed:
        passed = [i for i, r in enumerate(report) if r["idiom_removed"]]
    return passed or list(range(len(candidates))), report
