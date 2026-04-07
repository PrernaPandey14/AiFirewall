import csv
import io
import json
import re
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from sqlalchemy import select

from services.common.database import ProfanityTerm


HINDI_PROFANITY_PHRASES = {
    "behen ke lode",
    "behen ke laude",
    "behen ka loda",
    "behen chod",
    "behenchod",
    "behnchod",
    "bhenchod",
    "bhen chodh",
    "behn chodh",
    "behen cho",
    "bhencho",
    "behncho",
    "bencho",
    "ancho",
    "behen ch*d",
    "madarchod",
    "maderchod",
    "maa chod",
    "maa ch*d",
    "bhosdike",
    "bhosadike",
    "chutiya",
    "harami",
    "kamina",
    "kutta",
    "kutte ki aulad",
    "ullu ke patthe",
    "saale",
    "sale kutte",
    "gaali",
    "lomde ki aulad",
    "mc",
    "bc",
}

DATA_DIR = Path(__file__).with_name("datasets")
ENGLISH_JSON_PATH = Path(__file__).with_name("english_abusive_words.json")
HINDI_CSV_PATH = DATA_DIR / "hindi_swear_words.csv"
ENGLISH_CORPUS_CSV_PATH = DATA_DIR / "english_offensive_corpus.csv"
TOKEN_PATTERN = re.compile(r"[0-9a-z\u0900-\u097f']+")
DETECTABLE_ENGLISH_STOPWORDS = {
    "the",
    "and",
    "that",
    "this",
    "with",
    "your",
    "you",
    "for",
    "not",
    "are",
    "was",
    "have",
    "from",
    "they",
    "what",
    "when",
    "will",
    "just",
    "about",
    "like",
    "page",
    "wikipedia",
    "people",
    "some",
    "know",
    "dont",
    "you're",
    "i'm",
    "its",
}
ENGLISH_PHRASE_GLUE_WORDS = {
    "a",
    "all",
    "ass",
    "be",
    "dirty",
    "dumb",
    "fat",
    "for",
    "go",
    "got",
    "is",
    "little",
    "my",
    "of",
    "off",
    "shut",
    "son",
    "stupid",
    "the",
    "this",
    "u",
    "up",
    "ur",
    "you",
    "your",
    "yourself",
}
COMPACT_VARIANT_ALLOWLIST = {
    "ancho",
    "bencho",
    "bhencho",
    "bhenchod",
    "behnchod",
    "behncho",
    "behencho",
    "behenchod",
    "madarchod",
    "maderchod",
    "bhosdike",
    "bhosadike",
    "motherfucker",
}
AMBIGUOUS_TERM_BLOCKLIST = {
    "ho",
}
_runtime_vocabulary: set[str] | None = None


def normalize_text(text: str) -> str:
    lowered = (text or "").lower()
    lowered = lowered.replace("*", "")
    lowered = re.sub(r"[^0-9a-z\u0900-\u097f\s]", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip()
    return lowered


def compact_text(text: str) -> str:
    return normalize_text(text).replace(" ", "")


def _clear_runtime_caches() -> None:
    _normalized_phrase_map.cache_clear()
    _compact_phrase_map.cache_clear()
    abusive_vocabulary.cache_clear()


def _iter_hindi_csv_terms() -> set[str]:
    if not HINDI_CSV_PATH.exists():
        return set()

    terms: set[str] = set()
    with HINDI_CSV_PATH.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            for value in row[:2]:
                normalized = normalize_text(value)
                if normalized:
                    terms.add(normalized)
    return terms


def _iter_english_json_terms() -> set[str]:
    if not ENGLISH_JSON_PATH.exists():
        return {
            "fuck",
            "fuck you",
            "fucking",
            "motherfucker",
            "bastard",
            "asshole",
            "shit",
            "slut",
            "whore",
            "idiot",
            "moron",
            "son of a bitch",
        }

    with ENGLISH_JSON_PATH.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {
        normalized
        for item in payload
        if isinstance(item, str)
        for normalized in [normalize_text(item)]
        if normalized and normalized not in AMBIGUOUS_TERM_BLOCKLIST
    }


def _iter_english_corpus_terms(base_terms: set[str]) -> set[str]:
    if not ENGLISH_CORPUS_CSV_PATH.exists():
        return set()

    base_tokens = {
        token
        for phrase in base_terms
        for token in normalize_text(phrase).split()
        if token and token not in DETECTABLE_ENGLISH_STOPWORDS
    }
    phrases: set[str] = set()
    with ENGLISH_CORPUS_CSV_PATH.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if str(row.get("is_offensive", "")).strip() != "1":
                continue
            normalized = normalize_text(row.get("text", ""))
            tokens = normalized.split()
            if not tokens or len(tokens) > 6:
                continue
            if any(any(char.isdigit() for char in token) for token in tokens):
                continue
            if not any(token in base_tokens for token in tokens):
                continue
            if all(token in DETECTABLE_ENGLISH_STOPWORDS for token in tokens):
                continue
            if not all(token in base_tokens or token in ENGLISH_PHRASE_GLUE_WORDS for token in tokens):
                continue
            phrases.add(normalized)
    return phrases


def _local_seed_vocabulary() -> set[str]:
    english_terms = _iter_english_json_terms()
    english_terms |= _iter_english_corpus_terms(english_terms)
    return {
        normalized
        for normalized in (
            {normalize_text(term) for term in HINDI_PROFANITY_PHRASES if normalize_text(term)}
            | _iter_hindi_csv_terms()
            | english_terms
        )
        if normalized and normalized not in AMBIGUOUS_TERM_BLOCKLIST
    }


@lru_cache(maxsize=1)
def abusive_vocabulary() -> set[str]:
    if _runtime_vocabulary:
        return set(_runtime_vocabulary)
    return _local_seed_vocabulary()


@lru_cache(maxsize=1)
def _normalized_phrase_map() -> dict[str, str]:
    return {normalize_text(phrase): phrase for phrase in abusive_vocabulary() if normalize_text(phrase)}


@lru_cache(maxsize=1)
def _compact_phrase_map() -> dict[str, str]:
    compact_map: dict[str, str] = {}
    for phrase in abusive_vocabulary():
        normalized_phrase = normalize_text(phrase)
        compact_phrase = normalized_phrase.replace(" ", "")
        if not compact_phrase:
            continue
        if " " in normalized_phrase or compact_phrase in COMPACT_VARIANT_ALLOWLIST:
            compact_map[compact_phrase] = phrase
    return compact_map


def detect_abusive_terms(text: str) -> list[str]:
    normalized = normalize_text(text)
    compact = compact_text(text)
    if not normalized:
        return []

    words = set(normalized.split())
    matches: list[str] = []
    for normalized_phrase, original_phrase in _normalized_phrase_map().items():
        if " " in normalized_phrase:
            if normalized_phrase in normalized:
                matches.append(original_phrase)
        elif normalized_phrase in words:
            matches.append(original_phrase)

    for compact_phrase, original_phrase in _compact_phrase_map().items():
        if compact_phrase and compact_phrase in compact:
            matches.append(original_phrase)

    unique_matches = sorted(set(matches), key=lambda item: (len(normalize_text(item).split()), len(normalize_text(item))), reverse=True)
    filtered: list[str] = []
    kept_normalized: list[str] = []
    for item in unique_matches:
        normalized_item = normalize_text(item)
        if any(normalized_item != kept and normalized_item in kept for kept in kept_normalized):
            continue
        filtered.append(item)
        kept_normalized.append(normalized_item)

    return sorted(filtered)


def _detect_language(term: str) -> str:
    if re.search(r"[\u0900-\u097f]", term):
        return "hi"
    if re.search(r"[a-z]", term):
        return "en"
    return "mixed"


async def seed_profanity_terms(sessionmaker) -> int:
    vocabulary = sorted(_local_seed_vocabulary())
    if not vocabulary:
        return 0

    async with sessionmaker() as session:
        existing_terms = {
            row[0]
            for row in (
                await session.execute(select(ProfanityTerm.normalized_term))
            ).all()
        }
        to_insert = []
        for term in vocabulary:
            normalized_term = normalize_text(term)
            if not normalized_term or normalized_term in existing_terms:
                continue
            to_insert.append(
                ProfanityTerm(
                    id=str(uuid4()),
                    term=term,
                    normalized_term=normalized_term,
                    compact_term=compact_text(term),
                    language=_detect_language(term),
                    source="dataset-seed",
                )
            )
            existing_terms.add(normalized_term)

        if to_insert:
            session.add_all(to_insert)
            await session.commit()
        return len(to_insert)


async def hydrate_profanity_cache(sessionmaker) -> int:
    global _runtime_vocabulary

    async with sessionmaker() as session:
        rows = await session.execute(select(ProfanityTerm.term).order_by(ProfanityTerm.normalized_term))
        vocabulary = {normalize_text(row[0]) for row in rows.all() if normalize_text(row[0])}

    _runtime_vocabulary = vocabulary or _local_seed_vocabulary()
    _clear_runtime_caches()
    return len(_runtime_vocabulary)


def _iter_uploaded_csv_terms(csv_bytes: bytes) -> set[str]:
    terms: set[str] = set()
    if not csv_bytes:
        return terms

    text = csv_bytes.decode("utf-8", errors="ignore")
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample)
    except Exception:
        dialect = csv.excel

    reader = csv.reader(io.StringIO(text), dialect)
    for row in reader:
        for value in row:
            normalized = normalize_text(value)
            if normalized and normalized not in AMBIGUOUS_TERM_BLOCKLIST:
                terms.add(normalized)
    return terms


async def import_profanity_terms_from_csv(sessionmaker, csv_bytes: bytes, source: str = "upload") -> int:
    terms = sorted(_iter_uploaded_csv_terms(csv_bytes))
    if not terms:
        return 0

    async with sessionmaker() as session:
        existing_terms = {
            row[0]
            for row in (
                await session.execute(select(ProfanityTerm.normalized_term))
            ).all()
        }
        to_insert = []
        for term in terms:
            normalized_term = normalize_text(term)
            if not normalized_term or normalized_term in existing_terms:
                continue
            to_insert.append(
                ProfanityTerm(
                    id=str(uuid4()),
                    term=term,
                    normalized_term=normalized_term,
                    compact_term=compact_text(term),
                    language=_detect_language(term),
                    source=source,
                )
            )
            existing_terms.add(normalized_term)

        if to_insert:
            session.add_all(to_insert)
            await session.commit()

    await hydrate_profanity_cache(sessionmaker)
    return len(to_insert)
