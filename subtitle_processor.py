import re
import os
import difflib
import unicodedata
from typing import List, Dict, Any, Optional, Tuple


# ==============================================================================
# 1. FORMÁTOVÁNÍ A PARSOVÁNÍ ČASOVÝCH ZNAČEK (BEZ CHYB ZAOKROUHLOVÁNÍ)
# ==============================================================================

def parse_time_input(time_str: str) -> Optional[float]:
    """
    Převede textový čas (např. '01:25', '00:01:25.5', '00:01:25,500', '85') na sekundy (float).
    Vrací None, pokud je řetězec prázdný nebo 'konec' / 'end'.
    """
    if not time_str:
        return None
    s = time_str.strip().lower()
    if not s or s in {"konec", "end", "max", "full", "celé", "cele"}:
        return None

    parts = s.split(":")
    try:
        if len(parts) == 1:
            return max(0.0, float(parts[0].replace(",", ".")))
        elif len(parts) == 2:
            m = int(parts[0])
            sec = float(parts[1].replace(",", "."))
            return max(0.0, m * 60 + sec)
        elif len(parts) == 3:
            h = int(parts[0])
            m = int(parts[1])
            sec = float(parts[2].replace(",", "."))
            return max(0.0, h * 3600 + m * 60 + sec)
    except Exception:
        return None
    return None


def format_timestamp_srt(seconds: float) -> str:
    """Převede sekundy na SRT časový formát HH:MM:SS,mmm bez přetečení 1000 ms."""
    total_ms = max(0, int(round(float(seconds) * 1000)))
    ms = total_ms % 1000
    total_sec = total_ms // 1000
    s = total_sec % 60
    m = (total_sec // 60) % 60
    h = total_sec // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_timestamp_vtt(seconds: float) -> str:
    """Převede sekundy na WebVTT časový formát HH:MM:SS.mmm bez přetečení 1000 ms."""
    total_ms = max(0, int(round(float(seconds) * 1000)))
    ms = total_ms % 1000
    total_sec = total_ms // 1000
    s = total_sec % 60
    m = (total_sec // 60) % 60
    h = total_sec // 3600
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def format_timestamp_ass(seconds: float) -> str:
    """Formát času pro ASS titulky: H:MM:SS.cc (setiny sekundy) bez přetečení."""
    total_cs = max(0, int(round(float(seconds) * 100)))
    cs = total_cs % 100
    total_sec = total_cs // 100
    s = total_sec % 60
    m = (total_sec // 60) % 60
    h = total_sec // 3600
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def format_timestamp_mmss(seconds: float) -> str:
    """Formát času pro GUI editor: MM:SS.cc (nebo H:MM:SS.cc pro videa nad 1 hodinu)."""
    total_cs = max(0, int(round(float(seconds) * 100)))
    cs = total_cs % 100
    total_sec = total_cs // 100
    s = total_sec % 60
    m = (total_sec // 60) % 60
    h = total_sec // 3600
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}.{cs:02d}"
    return f"{m:02d}:{s:02d}.{cs:02d}"


def format_timestamp_short(seconds: float) -> str:
    """Převede sekundy na čitelný čas [MM:SS] nebo [HH:MM:SS]."""
    total_sec = max(0, int(float(seconds)))
    s = total_sec % 60
    m = (total_sec // 60) % 60
    h = total_sec // 3600
    if h > 0:
        return f"[{h:02d}:{m:02d}:{s:02d}]"
    return f"[{m:02d}:{s:02d}]"


# ==============================================================================
# 2. TEXTOVÉ UTILITY, SLOVNÍK POJMŮ (GLOSSARY) & WHISPER INITIAL PROMPT
# ==============================================================================

def _strip_diacritics(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def _normalize_word_for_match(word: str) -> str:
    cleaned = re.sub(r"^[^\w]+|[^\w]+$", "", word, flags=re.UNICODE)
    return _strip_diacritics(cleaned).lower()


def _normalize_phrase(text: str) -> str:
    t = text.strip().lower()
    t = re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def parse_glossary(glossary_text: str) -> Tuple[List[str], List[Tuple[str, str]]]:
    """
    Zpracuje uživatelský slovník pojmů a oprav.
    Podporuje oba zápisy (oddělené novým řádkem nebo středníkem/čárkou):
      - Samotný pojem/jméno:  DaVinci Resolve, RTX 5060 Ti, Bionic Studio
      - Pravidlo opravy:      da vinči -> DaVinci Resolve
                              setap = setup
                              vorkflou => workflow
    Vrací (seznam_pojmů, seznam_pravidel_nahrazení[(chyba, správně)]).
    """
    if not glossary_text or not glossary_text.strip():
        return [], []

    terms: List[str] = []
    replacements: List[Tuple[str, str]] = []
    seen_terms: set[str] = set()

    # Rozdělit po řádcích a střednících (čárky rozdělíme jen v řádcích bez šipky)
    raw_entries: List[str] = []
    for line in glossary_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for part in line.split(";"):
            part = part.strip()
            if not part:
                continue
            if any(sep in part for sep in ("->", "=>", "→", "=")):
                raw_entries.append(part)
            else:
                for sub in part.split(","):
                    sub = sub.strip()
                    if sub:
                        raw_entries.append(sub)

    for entry in raw_entries:
        m = re.split(r"\s*(?:->|=>|→|=)\s*", entry, maxsplit=1)
        if len(m) == 2 and m[0].strip() and m[1].strip():
            wrong, right = m[0].strip(), m[1].strip()
            replacements.append((wrong, right))
            key = right.lower()
            if key not in seen_terms:
                seen_terms.add(key)
                terms.append(right)
        else:
            key = entry.lower()
            if key not in seen_terms:
                seen_terms.add(key)
                terms.append(entry)

    # Delší pravidla nahrazovat jako první, aby 'da vinči rezolv' vyhrálo nad 'da vinči'
    replacements.sort(key=lambda pair: len(pair[0]), reverse=True)
    return terms, replacements


def apply_glossary_replacements(text: str, replacements: List[Tuple[str, str]]) -> str:
    """Aplikuje deterministická pravidla (chybný tvar -> správný tvar) s respektováním hranic slov."""
    if not text or not replacements:
        return text

    result = text
    for wrong, right in replacements:
        if not wrong or wrong == right:
            continue
        escaped = re.escape(wrong)
        # Hranice slova přes Unicode word boundary (negativní lookbehind/lookahead na \w)
        pattern = re.compile(rf"(?<!\w){escaped}(?!\w)", flags=re.IGNORECASE | re.UNICODE)
        result = pattern.sub(right, result)
    return result


def build_whisper_initial_prompt(
    hint_text: str = "",
    glossary_text: str = "",
    language_code: Optional[str] = None,
) -> Optional[str]:
    """
    Sestaví stručný, vysoce účinný initial_prompt pro Whisper (pod 200 tokenů),
    který navede model na správný pravopis jmen, značek, anglicismů a přirozenou interpunkci.
    """
    terms, _ = parse_glossary(glossary_text)
    clean_hint = re.sub(r"\s+", " ", (hint_text or "").strip())

    parts: List[str] = []
    lang = (language_code or "").lower().strip()

    if clean_hint:
        parts.append(clean_hint)
    if terms:
        parts.append(", ".join(terms[:30]))

    if not parts:
        # Pro češtinu/slovenštinu jemně navede na správnou interpunkci a zachování anglicismů
        if lang == "cs":
            return "Přirozený český přepis s přesnou interpunkcí a zachováním anglických pojmů."
        if lang == "sk":
            return "Prirodzený slovenský prepis s presnou interpunkciou a zachovaním anglických pojmov."
        return None

    if lang == "cs":
        prompt = "Téma a klíčové pojmy: " + ". ".join(parts) + "."
    elif lang == "sk":
        prompt = "Téma a kľúčové pojmy: " + ". ".join(parts) + "."
    elif lang == "en":
        prompt = "Topic and key terms: " + ". ".join(parts) + "."
    else:
        prompt = "Context & keywords: " + ". ".join(parts) + "."

    # Whisper využívá posledních 224 tokenů initial_promptu -> držet kompaktní (max ~480 znaků)
    if len(prompt) > 480:
        prompt = prompt[:477].rsplit(" ", 1)[0] + "."
    return prompt


# ==============================================================================
# 3. FILTRACE WHISPER HALUCINACÍ & OPRAVA BPE / INTERPUNKČNÍCH ARTEFAKTŮ
# ==============================================================================

# Fráze, které jsou v běžné mluvené řeči prakticky vždy Whisper halucinací (outro/titulky/šum)
ALWAYS_PHANTOM_SUBSTRINGS = (
    "amara.org",
    "titulky vytvořil",
    "titulky vytvoril",
    "titulky vytvořila",
    "titulky přeložil",
    "titulky prelozil",
    "titulky přeložila",
    "titulky zpracoval",
    "české titulky",
    "ceske titulky",
    "slovenské titulky",
    "slovenske titulky",
    "subtitles by",
    "transcribed by",
    "captioned by",
    "mbc 뉴스",
    "подпишись на канал",
    "субтитры создавал",
    "sous-titres réalisés",
    "untertitel der amara",
)

# Fráze, které mohou být halucinací v tichu/hudbě, ale v reálném proslovu mohou zaznít ->
# filtrují se POUZE při nízké jistotě nebo vysokém no_speech_prob!
CONFIDENCE_GATED_PHANTOMS = {
    "děkuji za pozornost",
    "dekuji za pozornost",
    "děkujeme za pozornost",
    "dekujeme za pozornost",
    "děkuji za zhlédnutí",
    "dekuji za zhlednuti",
    "děkujeme za zhlédnutí",
    "děkuji za sledování",
    "děkujeme za sledování",
    "díky za sledování",
    "díky za zhlédnutí",
    "nezapomeňte odebírat",
    "přihlaste se k odběru",
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "subscribe",
    "you",
    "bye",
    "konec",
    "tak jo",
    "hudba",
    "music",
    "applause",
    "potlesk",
    "smích",
}

STAGE_DIRECTION_RE = re.compile(
    r"^\s*[\[\(\*♪♫]+\s*(?:hudba|music|smích|laughter|potlesk|applause|ticho|silence|zpěv|singing|sound|zvuk|šum|noise|instr\w*)?[^\]\)\*]*[\]\)\*♪♫]+\s*$",
    flags=re.IGNORECASE | re.UNICODE,
)


def _detect_and_trim_repetition_loop(text: str) -> Tuple[str, bool]:
    """
    Odhalí patologickou opakovací smyčku Whisperu (např. 'a tak a tak a tak a tak a tak' nebo 'jo jo jo jo jo').
    Vrací (upravený_text, je_celý_segment_halucinace).
    """
    words = text.strip().split()
    if len(words) < 5:
        return text, False

    norm_words = [_normalize_word_for_match(w) for w in words]

    for n in (1, 2, 3, 4):
        if len(norm_words) < n * 4:
            continue
        i = 0
        while i <= len(norm_words) - n * 4:
            gram = norm_words[i:i + n]
            if not any(gram):
                i += 1
                continue
            reps = 1
            j = i + n
            while j + n <= len(norm_words) and norm_words[j:j + n] == gram:
                reps += 1
                j += n
            if reps >= 4:
                covered = reps * n
                # Pokud smyčka tvoří >= 60 % segmentu, jde o jasnou halucinaci
                if covered / len(norm_words) >= 0.60:
                    prefix = " ".join(words[:i]).strip()
                    if len(prefix.split()) >= 2:
                        return prefix, False
                    return "", True
                # Jinak zkrátit opakování na 1 výskyt
                trimmed = words[:i + n] + words[j:]
                return " ".join(trimmed).strip(), False
            i += 1

    return text, False


def filter_hallucinated_segments(
    segments: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Odfiltruje typické Whisper halucinace v tichu/hudbě a opakovací smyčky.
    Vrací (vyčištěné_segmenty, počet_odstraněných_segmentů).
    """
    cleaned: List[Dict[str, Any]] = []
    removed_count = 0

    for seg in segments:
        raw_text = (seg.get("text") or "").strip()
        if not raw_text:
            removed_count += 1
            continue

        # Čisté znaky/hudební noty/interpunkce bez písmen či číslic
        if not re.search(r"[\w]", raw_text, flags=re.UNICODE):
            removed_count += 1
            continue

        # Scénické poznámky typu [Hudba], (Smích), ♪
        if STAGE_DIRECTION_RE.match(raw_text):
            removed_count += 1
            continue

        norm_txt = _normalize_phrase(raw_text)
        no_speech = float(seg.get("no_speech_prob", 0.0) or 0.0)
        avg_logprob = float(seg.get("avg_logprob", 0.0) or 0.0)

        seg_words = seg.get("words") or []
        probs = [float(w["prob"]) for w in seg_words if "prob" in w and w["prob"] is not None]
        mean_word_prob = (sum(probs) / len(probs)) if probs else 1.0

        # 1. Vždy-fantomové titulkové fráze (Amara, Titulky vytvořil...)
        if any(phantom in norm_txt for phantom in ALWAYS_PHANTOM_SUBSTRINGS):
            removed_count += 1
            continue

        # 2. Extrémně nízká jistota + vysoké no_speech_prob
        if no_speech >= 0.85 and avg_logprob <= -1.15:
            removed_count += 1
            continue

        # 3. Kontextové/outro halucinace filtrované jen při pochybné jistotě
        if norm_txt in CONFIDENCE_GATED_PHANTOMS:
            if no_speech >= 0.48 or avg_logprob <= -0.85 or mean_word_prob < 0.45:
                removed_count += 1
                continue

        # 4. Opakovací smyčka
        trimmed_text, is_full_loop = _detect_and_trim_repetition_loop(raw_text)
        if is_full_loop or not trimmed_text:
            removed_count += 1
            continue

        if trimmed_text != raw_text:
            new_seg = dict(seg)
            new_seg["text"] = trimmed_text
            if seg_words:
                keep_n = len(trimmed_text.split())
                new_seg["words"] = seg_words[:keep_n]
                if new_seg["words"]:
                    new_seg["end"] = float(new_seg["words"][-1]["end"])
            cleaned.append(new_seg)
        else:
            cleaned.append(seg)

    return cleaned, removed_count


# Samostatná koncová interpunkce, která nesmí tvořit vlastní slovo
_TRAILING_PUNCT_RE = re.compile(r"^[.,!?;:…%°\)\]\}\"”’]+$")
# Samostatná otevírací interpunkce
_LEADING_PUNCT_RE = re.compile(r"^[\(\[\{\"„«‚]+$")
# BPE zlomky slov (anglické stažené tvary, přípony s pomlčkou, desetinné tečky)
_ATTACH_PREV_SUFFIX_RE = re.compile(
    r"^(?:'t|'s|'re|'ve|'ll|'m|'d|n't|’t|’s|’re|’ve|’ll|’m|’d|n’t|-[a-zA-ZáčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ0-9]+|\.\d+|:\d{2})$"
)


def normalize_whisper_words(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Extrahuje slova ze segmentů Whisperu, opraví rozsekané BPE tokeny a samostatnou interpunkci,
    zachová jistotu (prob) a zaručí platné monotonní časování slov.
    """
    raw_words: List[Dict[str, Any]] = []
    for seg in segments:
        seg_words = seg.get("words")
        if seg_words:
            for w in seg_words:
                w_text = (w.get("word") or "").strip()
                if not w_text:
                    continue
                ws = max(0.0, float(w.get("start", seg.get("start", 0.0))))
                we = max(ws, float(w.get("end", ws)))
                prob = float(w["prob"]) if ("prob" in w and w["prob"] is not None) else 1.0
                raw_words.append({
                    "start": ws,
                    "end": we,
                    "word": w_text,
                    "prob": max(0.0, min(1.0, prob)),
                })
        else:
            text_words = [x for x in (seg.get("text") or "").strip().split() if x]
            if not text_words:
                continue
            s_start = max(0.0, float(seg.get("start", 0.0)))
            s_end = max(s_start + 0.1, float(seg.get("end", s_start + 1.0)))
            dur = s_end - s_start
            total_chars = sum(max(1, len(w)) for w in text_words)
            cur = s_start
            for w_str in text_words:
                w_dur = dur * (max(1, len(w_str)) / total_chars)
                raw_words.append({
                    "start": cur,
                    "end": cur + w_dur,
                    "word": w_str,
                    "prob": 1.0,
                })
                cur += w_dur

    if not raw_words:
        return []

    # Sloučit rozsekanou interpunkci a BPE fragmenty
    merged: List[Dict[str, Any]] = []
    pending_prefix: Optional[Dict[str, Any]] = None

    for w in raw_words:
        txt = w["word"]

        if pending_prefix is not None:
            w = {
                "start": min(pending_prefix["start"], w["start"]),
                "end": max(pending_prefix["end"], w["end"]),
                "word": pending_prefix["word"] + txt,
                "prob": w["prob"],
            }
            txt = w["word"]
            pending_prefix = None

        if _LEADING_PUNCT_RE.match(txt):
            pending_prefix = w
            continue

        if merged:
            prev = merged[-1]
            gap = w["start"] - prev["end"]
            if _TRAILING_PUNCT_RE.match(txt):
                prev["word"] = prev["word"] + txt
                prev["end"] = max(prev["end"], w["end"])
                continue
            if _ATTACH_PREV_SUFFIX_RE.match(txt) and gap <= 0.12:
                prev["word"] = prev["word"] + txt
                prev["end"] = max(prev["end"], w["end"])
                prev["prob"] = min(prev["prob"], w["prob"])
                continue
            # Pokud předchozí slovo končí spojovníkem (např. 'e-' + 'mail')
            if prev["word"].endswith("-") and len(prev["word"]) > 1 and gap <= 0.12:
                prev["word"] = prev["word"] + txt
                prev["end"] = max(prev["end"], w["end"])
                prev["prob"] = min(prev["prob"], w["prob"])
                continue

        merged.append(w)

    if pending_prefix is not None:
        if merged:
            merged[-1]["word"] += pending_prefix["word"]
            merged[-1]["end"] = max(merged[-1]["end"], pending_prefix["end"])
        else:
            merged.append(pending_prefix)

    # Monotonní sanitace časů jednotlivých slov
    for i, w in enumerate(merged):
        w["start"] = max(0.0, float(w["start"]))
        if i > 0 and w["start"] < merged[i - 1]["start"]:
            w["start"] = merged[i - 1]["end"]
        if w["end"] <= w["start"]:
            w["end"] = w["start"] + 0.05

    return merged


# ==============================================================================
# 4. INTELIGENTNÍ DĚLENÍ DO REELS BLOKŮ (BEZ SIROTKŮ / PŘEDLOŽEK NA KONCI)
# ==============================================================================

# České, slovenské a anglické krátké předložky/spojky, které nemají viset samotné na konci titulku
ORPHAN_TRAILING_WORDS = {
    # Čeština / Slovenština
    "v", "k", "s", "z", "u", "o", "a", "i",
    "ve", "ke", "ku", "se", "ze", "na", "do", "od", "po", "za", "pro", "pre",
    "při", "pri", "bez", "nad", "pod", "před", "pred", "mezi", "medzi",
    "přes", "cez", "proti", "podle", "podľa", "kvůli", "kvôli",
    "že", "aby", "když", "keď", "než", "nebo", "alebo", "ale", "ani", "jak", "ako",
    "ten", "ta", "to", "ty", "ti", "tě", "tento", "tahle", "tohle",
    "je", "jsou", "jsem", "jsi", "jsme", "jste", "by", "bych", "bys", "bychom",
    # Angličtina
    "the", "a", "an", "to", "in", "of", "on", "at", "for", "by", "with", "from",
    "and", "or", "but", "as", "into", "onto", "that", "this", "my", "your", "our",
}

# Krátké jednotky/přívlastky, které patří k předchozímu číslu (např. '16 GB', '5060 Ti', '60 fps')
NUMERIC_UNIT_FOLLOWERS = {
    "%", "gb", "mb", "kb", "tb", "ghz", "mhz", "hz", "khz", "fps", "px",
    "kč", "czk", "eur", "usd", "ti", "pro", "max", "ultra", "plus", "mini",
    "k", "m", "b", "ms", "s", "min", "hod", "km", "cm", "mm", "kg", "g", "l", "ml",
}


def _is_orphan_word(word: str) -> bool:
    if word.endswith((".", "!", "?", "…", ",", ";", ":")):
        return False
    clean = re.sub(r"^[^\w]+|[^\w]+$", "", word, flags=re.UNICODE).lower()
    return clean in ORPHAN_TRAILING_WORDS


def _is_numeric_unit_pair(prev_word: str, next_word: str) -> bool:
    p = re.sub(r"[^\w]", "", prev_word)
    n = re.sub(r"[^\w%]", "", next_word).lower()
    return bool(p and p[-1].isdigit() and n in NUMERIC_UNIT_FOLLOWERS)


def _compute_chunk_min_prob(words: List[Dict[str, Any]]) -> float:
    probs = [float(w.get("prob", 1.0)) for w in words]
    return min(probs) if probs else 1.0


def _make_chunk_dict(words: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "start": float(words[0]["start"]),
        "end": max(float(words[0]["start"]) + 0.06, float(words[-1]["end"])),
        "text": " ".join(w["word"] for w in words),
        "words": [dict(w) for w in words],
        "min_prob": _compute_chunk_min_prob(words),
    }


def sanitize_chunks_timing(
    chunks: List[Dict[str, Any]],
    min_chunk_duration: float = 0.22,
    close_micro_gaps_sec: float = 0.12,
) -> List[Dict[str, Any]]:
    """
    Zajistí bezchybnou časovou hygienu titulků:
    - Žádné překryvy mezi po sobě jdoucími bloky (zabraňuje dvojitému textu v ASS/DaVinci)
    - Sloučení mikro-mezer (< 120 ms), aby titulky neproblikávaly mezi slovy
    - Minimální čitelná délka bloku (pokud nezasahuje do dalšího bloku)
    - Každé slovo leží přesně uvnitř [chunk.start, chunk.end] a je monotonní
    """
    if not chunks:
        return []

    cleaned: List[Dict[str, Any]] = []
    for ch in chunks:
        txt = (ch.get("text") or "").strip()
        if not txt:
            continue
        c = {
            "start": max(0.0, float(ch["start"])),
            "end": max(0.0, float(ch["end"])),
            "text": txt,
            "words": [dict(w) for w in (ch.get("words") or [])],
            "min_prob": float(ch.get("min_prob", 1.0)),
        }
        if c["end"] <= c["start"]:
            c["end"] = c["start"] + min_chunk_duration
        cleaned.append(c)

    if not cleaned:
        return []

    # Seřadit dle počátku pro jistotu
    cleaned.sort(key=lambda x: (x["start"], x["end"]))

    for i in range(len(cleaned)):
        cur = cleaned[i]
        # Zaručit minimální délku, pokud nezasáhne do dalšího bloku
        if cur["end"] - cur["start"] < min_chunk_duration:
            target_end = cur["start"] + min_chunk_duration
            if i + 1 < len(cleaned):
                target_end = min(target_end, cleaned[i + 1]["start"])
            cur["end"] = max(cur["end"], target_end)

        if i + 1 < len(cleaned):
            nxt = cleaned[i + 1]
            gap = nxt["start"] - cur["end"]
            if gap < 0:
                # Vyřešit překryv v polovině nebo oříznutím konce předchozího bloku
                if nxt["start"] > cur["start"] + 0.08:
                    cur["end"] = nxt["start"]
                else:
                    mid = (cur["start"] + max(cur["end"], nxt["end"])) / 2.0
                    cur["end"] = max(cur["start"] + 0.06, mid)
                    nxt["start"] = cur["end"]
                    if nxt["end"] <= nxt["start"]:
                        nxt["end"] = nxt["start"] + 0.08
            elif 0 < gap <= close_micro_gaps_sec:
                # Zavřít drobné mezery (< 120 ms), aby titulky plynule navazovaly bez probliknutí
                cur["end"] = nxt["start"]

    # Zkontrolovat konzistenci word-level časování uvnitř každého bloku
    for ch in cleaned:
        c_start = ch["start"]
        c_end = max(c_start + 0.06, ch["end"])
        ch["end"] = c_end
        words = ch.get("words") or []
        if not words:
            ch["words"] = _distribute_words_in_span(ch["text"].split(), c_start, c_end)
        else:
            prev_t = c_start
            n = len(words)
            for idx, w in enumerate(words):
                ws = max(prev_t, min(c_end - 0.02, float(w.get("start", prev_t))))
                if idx == 0 and ws > c_start:
                    ws = c_start
                if idx > 0 and words[idx - 1]["end"] > ws:
                    words[idx - 1]["end"] = max(words[idx - 1]["start"] + 0.01, ws)
                we = max(ws + 0.02, min(c_end, float(w.get("end", ws + 0.05))))
                if idx == n - 1:
                    we = c_end
                w["start"] = ws
                w["end"] = we
                if "prob" not in w:
                    w["prob"] = 1.0
                prev_t = ws
        ch["min_prob"] = _compute_chunk_min_prob(ch["words"])

    return cleaned


def group_words_into_reels_chunks(
    segments: List[Dict[str, Any]],
    max_words_per_chunk: int = 3,
    max_chars_per_chunk: Optional[int] = None,
    max_chunk_duration: float = 2.6,
    pause_threshold: float = 0.42,
    avoid_orphan_prepositions: bool = True,
    close_micro_gaps_sec: float = 0.12,
) -> List[Dict[str, Any]]:
    """
    Seskupí slova z Faster-Whisper přepisu do čtivých, rytmických Reels / TikTok bloků:
    - Opraví rozsekanou interpunkci a BPE fragmenty
    - Nenechává české/slovenské/anglické jednoslabičné předložky viset na konci bloku
    - Hlídá maximální délku v počtu slov, znaků i sekund
    - Drží pohromadě čísla s jednotkami (např. '16 GB', '5060 Ti')
    - Opraví překryvy a mikro-mezery pro plynulý render bez problikávání
    """
    all_words = normalize_whisper_words(segments)
    if not all_words:
        return []

    if max_chars_per_chunk is None:
        if max_words_per_chunk <= 1:
            max_chars_per_chunk = 22
        elif max_words_per_chunk <= 3:
            max_chars_per_chunk = 28
        elif max_words_per_chunk <= 5:
            max_chars_per_chunk = 40
        else:
            max_chars_per_chunk = 56

    chunks: List[Dict[str, Any]] = []
    current_words: List[Dict[str, Any]] = []

    def _flush(words_to_flush: List[Dict[str, Any]]):
        if words_to_flush:
            chunks.append(_make_chunk_dict(words_to_flush))

    for idx, w in enumerate(all_words):
        if not current_words:
            current_words.append(w)
            continue

        prev_w = current_words[-1]
        gap = w["start"] - prev_w["end"]
        chunk_dur = w["end"] - current_words[0]["start"]
        cur_chars = sum(len(x["word"]) for x in current_words) + max(0, len(current_words) - 1)
        projected_chars = cur_chars + 1 + len(w["word"])

        ends_sentence = prev_w["word"].endswith((".", "!", "?", "…"))
        ends_clause = prev_w["word"].endswith((",", ";", ":", "—"))

        # Povolit 1 slovo navíc jen pro nerozdělitelný pár číslo+jednotka (např. 'RTX 5060 Ti')
        is_unit_pair = _is_numeric_unit_pair(prev_w["word"], w["word"])
        eff_max_words = max_words_per_chunk + (1 if (is_unit_pair and len(current_words) == max_words_per_chunk and projected_chars <= max_chars_per_chunk + 6) else 0)

        should_break = (
            ends_sentence
            or gap >= pause_threshold
            or len(current_words) >= eff_max_words
            or (projected_chars > max_chars_per_chunk and len(current_words) >= 1 and not is_unit_pair)
            or chunk_dur >= max_chunk_duration
            or (ends_clause and len(current_words) >= max(2, max_words_per_chunk - 1))
        )

        if should_break:
            # Ochrana proti sirotkům: pokud poslední slovo aktuálního bloku je krátká předložka/spojka
            # (např. 'na', 'v', 'se', 'a', 'the'), a nešlo o pauzu ani konec věty, přesuň ho do nového bloku!
            if (
                avoid_orphan_prepositions
                and max_words_per_chunk >= 2
                and len(current_words) >= 2
                and not ends_sentence
                and not ends_clause
                and gap < pause_threshold
                and _is_orphan_word(current_words[-1]["word"])
            ):
                orphan = current_words.pop()
                _flush(current_words)
                current_words = [orphan, w]
            else:
                _flush(current_words)
                current_words = [w]
        else:
            current_words.append(w)

    _flush(current_words)

    return sanitize_chunks_timing(
        chunks,
        min_chunk_duration=0.22,
        close_micro_gaps_sec=close_micro_gaps_sec,
    )


# ==============================================================================
# 5. CHYTRÉ PŘEPočÍTÁNÍ WORD-TIMESTAMPS PŘI ÚPRAVĚ TEXTU (SequenceMatcher)
# ==============================================================================

def _distribute_words_in_span(
    words_str: List[str],
    span_start: float,
    span_end: float,
    default_prob: float = 1.0,
) -> List[Dict[str, Any]]:
    """Rozdělí slova proporcionálně podle délky znaků v přesném časovém intervalu [span_start, span_end]."""
    if not words_str:
        return []
    span_start = max(0.0, float(span_start))
    span_end = max(span_start + 0.04 * len(words_str), float(span_end))
    dur = span_end - span_start
    total_chars = sum(max(1, len(w)) for w in words_str)
    cur = span_start
    out: List[Dict[str, Any]] = []
    for idx, w_str in enumerate(words_str):
        w_dur = dur * (max(1, len(w_str)) / total_chars)
        end_t = span_end if idx == len(words_str) - 1 else (cur + w_dur)
        out.append({
            "start": cur,
            "end": max(cur + 0.02, end_t),
            "word": w_str,
            "prob": default_prob,
        })
        cur = end_t
    return out


def update_chunk_words_from_edited_text(chunk: Dict[str, Any], new_text: str) -> Dict[str, Any]:
    """
    Aktualizuje text v bloku (po opravě modelem Gemma 4 12B, slovníkem nebo ruční úpravě uživatelem)
    a POMOCÍ `difflib.SequenceMatcher` ZACHOVÁ přesné Whisper časování všech nezměněných slov!
    Pouze sloučená/rozdělená/přidaná slova interpoluje v jejich přesném lokálním časovém úseku.
    """
    clean_words = [w for w in new_text.strip().split() if w]
    old_words = chunk.get("words") or []
    start = max(0.0, float(chunk["start"]))
    end = max(start + 0.08, float(chunk["end"]))

    if not clean_words:
        return {
            "start": start,
            "end": end,
            "text": "",
            "words": [],
            "min_prob": 1.0,
        }

    if not old_words:
        new_words_list = _distribute_words_in_span(clean_words, start, end)
        return {
            "start": start,
            "end": end,
            "text": " ".join(clean_words),
            "words": new_words_list,
            "min_prob": _compute_chunk_min_prob(new_words_list),
        }

    # Rychlá cesta při shodném počtu slov
    if len(clean_words) == len(old_words):
        new_words_list = []
        for ow, nw_str in zip(old_words, clean_words):
            was_edited = _normalize_word_for_match(ow.get("word", "")) != _normalize_word_for_match(nw_str)
            new_words_list.append({
                "start": float(ow["start"]),
                "end": float(ow["end"]),
                "word": nw_str,
                "prob": 1.0 if was_edited else float(ow.get("prob", 1.0)),
            })
    else:
        # Zarovnání pomocí SequenceMatcher (odolné vůči sloučení např. 'da vinči' -> 'DaVinci' nebo rozdělení)
        old_norm = [_normalize_word_for_match(ow.get("word", "")) for ow in old_words]
        new_norm = [_normalize_word_for_match(nw) for nw in clean_words]
        matcher = difflib.SequenceMatcher(None, old_norm, new_norm, autojunk=False)

        new_words_list: List[Dict[str, Any]] = []
        opcodes = matcher.get_opcodes()

        for tag, i1, i2, j1, j2 in opcodes:
            if tag == "equal":
                for oi, ni in zip(range(i1, i2), range(j1, j2)):
                    ow = old_words[oi]
                    new_words_list.append({
                        "start": float(ow["start"]),
                        "end": float(ow["end"]),
                        "word": clean_words[ni],
                        "prob": float(ow.get("prob", 1.0)),
                    })
            elif tag == "replace":
                seg_old = old_words[i1:i2]
                seg_new = clean_words[j1:j2]
                span_s = float(seg_old[0]["start"])
                span_e = float(seg_old[-1]["end"])
                if len(seg_old) == len(seg_new):
                    for ow, nw_str in zip(seg_old, seg_new):
                        new_words_list.append({
                            "start": float(ow["start"]),
                            "end": float(ow["end"]),
                            "word": nw_str,
                            "prob": 1.0,
                        })
                else:
                    new_words_list.extend(_distribute_words_in_span(seg_new, span_s, span_e, default_prob=1.0))
            elif tag == "insert":
                seg_new = clean_words[j1:j2]
                # Určit lokální okno z okolních hranic
                left_t = float(new_words_list[-1]["end"]) if new_words_list else start
                right_t = float(old_words[i1]["start"]) if i1 < len(old_words) else end
                if right_t <= left_t + 0.04:
                    # Vypůjčit krátký čas ze sousedního slova nebo do konce bloku
                    borrow = min(0.18 * len(seg_new), max(0.06, (end - start) * 0.25))
                    if new_words_list and (new_words_list[-1]["end"] - new_words_list[-1]["start"]) > borrow + 0.05:
                        new_words_list[-1]["end"] -= borrow * 0.5
                        left_t = new_words_list[-1]["end"]
                    right_t = min(end, left_t + borrow)
                new_words_list.extend(_distribute_words_in_span(seg_new, left_t, right_t, default_prob=1.0))
            elif tag == "delete":
                # Smazaný čas plynule převezme sousední slovo při závěrečné sanitaci
                pass

        if not new_words_list:
            new_words_list = _distribute_words_in_span(clean_words, start, end)

    # Závěrečné ohraničení a monotonie v rámci [start, end]
    n = len(new_words_list)
    prev_s = start
    for idx, w in enumerate(new_words_list):
        ws = max(prev_s, min(end - 0.02, float(w["start"])))
        if idx == 0:
            ws = start
        we = max(ws + 0.02, min(end, float(w["end"])))
        if idx == n - 1:
            we = end
        w["start"] = ws
        w["end"] = we
        prev_s = ws

    return {
        "start": start,
        "end": end,
        "text": " ".join(clean_words),
        "words": new_words_list,
        "min_prob": _compute_chunk_min_prob(new_words_list),
    }


def _rescale_chunk_words_to_bounds(chunk: Dict[str, Any], new_start: float, new_end: float) -> Dict[str, Any]:
    """Při ruční změně [start -> end] v editoru proporcionálně přepočítá word-level časy dovnitř nového rozsahu."""
    new_start = max(0.0, float(new_start))
    new_end = max(new_start + 0.08, float(new_end))
    old_start = float(chunk.get("start", new_start))
    old_end = max(old_start + 0.06, float(chunk.get("end", new_end)))
    old_dur = old_end - old_start
    new_dur = new_end - new_start

    rescaled = dict(chunk)
    rescaled["start"] = new_start
    rescaled["end"] = new_end

    words = chunk.get("words") or []
    if not words or abs(old_start - new_start) < 0.005 and abs(old_end - new_end) < 0.005:
        rescaled["words"] = [dict(w) for w in words]
        return rescaled

    new_words = []
    for w in words:
        rel_s = max(0.0, min(1.0, (float(w["start"]) - old_start) / old_dur))
        rel_e = max(rel_s, min(1.0, (float(w["end"]) - old_start) / old_dur))
        ws = new_start + rel_s * new_dur
        we = max(ws + 0.02, new_start + rel_e * new_dur)
        new_words.append({
            "start": ws,
            "end": min(new_end, we),
            "word": w["word"],
            "prob": float(w.get("prob", 1.0)),
        })
    rescaled["words"] = new_words
    return rescaled


# ==============================================================================
# 6. FORMÁTOVÁNÍ A PARSOVÁNÍ EDITORU (ODOLNÉ VŮČI MAZÁNÍ/PŘIDÁVÁNÍ ŘÁDKŮ)
# ==============================================================================

def format_chunks_for_editor(chunks: List[Dict[str, Any]]) -> str:
    """
    Zformátuje Reels bloky do přehledného textu v GUI editoru:
    [00:01.20 -> 00:02.45] Text titulku
    """
    lines = []
    for ch in chunks:
        txt = (ch.get("text") or "").strip()
        if not txt:
            continue
        s_str = format_timestamp_mmss(ch["start"])
        e_str = format_timestamp_mmss(ch["end"])
        lines.append(f"[{s_str} -> {e_str}] {txt}")
    return "\n".join(lines)


def _find_best_matching_chunk(
    s_sec: float,
    e_sec: float,
    existing_chunks: List[Dict[str, Any]],
    used_indices: set[int],
) -> Optional[Tuple[int, Dict[str, Any]]]:
    """Najde v existing_chunks blok s nejlepším časovým překryvem (odolné vůči smazání/vložení řádku!)."""
    best_idx = -1
    best_score = -1.0

    for i, ch in enumerate(existing_chunks):
        if i in used_indices:
            continue
        cs = float(ch["start"])
        ce = float(ch["end"])
        overlap = max(0.0, min(e_sec, ce) - max(s_sec, cs))
        union = max(0.01, max(e_sec, ce) - min(s_sec, cs))
        iou = overlap / union
        dist = abs(cs - s_sec) + abs(ce - e_sec)
        # Preferovat vysoký překryv nebo velmi blízký čas (< 0.4s)
        if iou > 0.25 or dist < 0.4:
            score = iou * 10.0 - dist
            if score > best_score:
                best_score = score
                best_idx = i

    if best_idx >= 0:
        return best_idx, existing_chunks[best_idx]
    return None


def parse_chunks_from_editor(
    editor_text: str,
    existing_chunks: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Načte upravené titulky z GUI editoru zpět do struktury bloků.
    Páruje řádky podle časového překryvu (ne slepě podle indexu!), takže smazání nebo
    přidání řádku uprostřed nerozhodí word-level časování všech ostatních titulků.
    """
    pattern = re.compile(
        r"^\[(\d+:\d+(?::\d+)?(?:[.,]\d+)?)\s*(?:->|-->|→)\s*(\d+:\d+(?::\d+)?(?:[.,]\d+)?)\]\s*(.*)$"
    )
    parsed: List[Dict[str, Any]] = []
    raw_lines = [ln.strip() for ln in editor_text.strip().splitlines() if ln.strip()]
    used_indices: set[int] = set()

    for idx, line in enumerate(raw_lines):
        m = pattern.match(line)
        if m:
            s_val = parse_time_input(m.group(1))
            e_val = parse_time_input(m.group(2))
            s_sec = s_val if s_val is not None else 0.0
            e_sec = e_val if (e_val is not None and e_val > s_sec) else (s_sec + 1.5)
            txt = m.group(3).strip()
            if not txt:
                continue

            matched = _find_best_matching_chunk(s_sec, e_sec, existing_chunks or [], used_indices)
            if matched is not None:
                m_idx, orig_ch = matched
                used_indices.add(m_idx)
                base_ch = _rescale_chunk_words_to_bounds(orig_ch, s_sec, e_sec)
                parsed.append(update_chunk_words_from_edited_text(base_ch, txt))
            else:
                base_ch = {"start": s_sec, "end": e_sec, "text": txt, "words": []}
                parsed.append(update_chunk_words_from_edited_text(base_ch, txt))
        else:
            if existing_chunks and idx < len(existing_chunks) and idx not in used_indices:
                used_indices.add(idx)
                parsed.append(update_chunk_words_from_edited_text(existing_chunks[idx], line))

    return parsed


# ==============================================================================
# 7. GLOBÁLNÍ POSUN ČASU, SLOVNÍK NA BLOCÍCH, HLEDAT/NAHRADIT
# ==============================================================================

def shift_chunks_timing(chunks: List[Dict[str, Any]], offset_sec: float) -> List[Dict[str, Any]]:
    """Posune všechny titulky a jejich word-level časování o `offset_sec` (např. -0.05 s pro svižnější nástup)."""
    if not chunks or abs(offset_sec) < 1e-6:
        return [dict(c) for c in chunks]

    shifted: List[Dict[str, Any]] = []
    for ch in chunks:
        ns = max(0.0, float(ch["start"]) + offset_sec)
        ne = max(ns + 0.06, float(ch["end"]) + offset_sec)
        new_words = []
        for w in ch.get("words") or []:
            ws = max(ns, float(w["start"]) + offset_sec)
            we = max(ws + 0.02, min(ne, float(w["end"]) + offset_sec))
            new_words.append({
                "start": ws,
                "end": we,
                "word": w["word"],
                "prob": float(w.get("prob", 1.0)),
            })
        shifted.append({
            "start": ns,
            "end": ne,
            "text": ch["text"],
            "words": new_words,
            "min_prob": float(ch.get("min_prob", 1.0)),
        })
    return shifted


def apply_glossary_to_chunks(
    chunks: List[Dict[str, Any]],
    glossary_text: str,
) -> Tuple[List[Dict[str, Any]], int]:
    """Aplikuje explicitní nahrazovací pravidla ze slovníku na všechny Reels bloky se zachováním časování."""
    _, replacements = parse_glossary(glossary_text)
    if not replacements or not chunks:
        return chunks, 0

    updated: List[Dict[str, Any]] = []
    changed = 0
    for ch in chunks:
        old_txt = ch.get("text", "")
        new_txt = apply_glossary_replacements(old_txt, replacements)
        if new_txt != old_txt:
            changed += 1
            updated.append(update_chunk_words_from_edited_text(ch, new_txt))
        else:
            updated.append(ch)
    return updated, changed


def search_and_replace_chunks(
    chunks: List[Dict[str, Any]],
    find_text: str,
    replace_text: str,
    case_sensitive: bool = False,
) -> Tuple[List[Dict[str, Any]], int]:
    """Najde a nahradí text napříč všemi titulkovými bloky se 100% zachováním word-level časování."""
    if not find_text or not chunks:
        return chunks, 0

    flags = 0 if case_sensitive else re.IGNORECASE
    pattern = re.compile(re.escape(find_text), flags=flags)

    updated: List[Dict[str, Any]] = []
    replaced_blocks = 0
    for ch in chunks:
        old_txt = ch.get("text", "")
        new_txt = pattern.sub(lambda _: replace_text, old_txt)
        if new_txt != old_txt:
            replaced_blocks += 1
            updated.append(update_chunk_words_from_edited_text(ch, new_txt))
        else:
            updated.append(ch)
    return updated, replaced_blocks


# ==============================================================================
# 8. IMPORT & EXPORT TITULKŮ (.SRT, .VTT, .ASS)
# ==============================================================================

def chunks_to_srt(chunks: List[Dict[str, Any]], uppercase: bool = False) -> str:
    blocks = []
    idx = 1
    for ch in chunks:
        txt = (ch.get("text") or "").strip()
        if not txt:
            continue
        disp = txt.upper() if uppercase else txt
        blocks.append(
            f"{idx}\n{format_timestamp_srt(ch['start'])} --> {format_timestamp_srt(ch['end'])}\n{disp}"
        )
        idx += 1
    return "\n\n".join(blocks)


def chunks_to_vtt(chunks: List[Dict[str, Any]], uppercase: bool = False) -> str:
    blocks = ["WEBVTT"]
    for ch in chunks:
        txt = (ch.get("text") or "").strip()
        if not txt:
            continue
        disp = txt.upper() if uppercase else txt
        blocks.append(
            f"{format_timestamp_vtt(ch['start'])} --> {format_timestamp_vtt(ch['end'])}\n{disp}"
        )
    return "\n\n".join(blocks) + "\n"


def _strip_ass_override_tags(text: str) -> str:
    t = re.sub(r"(?<!\\)\{[^}]*\}", "", text)
    t = t.replace(r"\{", "{").replace(r"\}", "}")
    t = t.replace(r"\N", " ").replace(r"\n", " ").replace(r"\h", " ")
    return re.sub(r"\s+", " ", t).strip()


def import_subtitles_file(file_path: str) -> List[Dict[str, Any]]:
    """
    Načte existující titulky ze souboru .SRT, .VTT nebo .ASS do jednotné struktury Reels bloků.
    Umožňuje pře-stylovat, opravit přes Gemma 4 nebo vyrenderovat overlay z jakýchkoliv hotových titulků!
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Soubor titulků nebyl nalezen: {file_path}")

    with open(file_path, "r", encoding="utf-8-sig", errors="replace") as f:
        content = f.read()

    ext = os.path.splitext(file_path)[1].lower()
    raw_chunks: List[Dict[str, Any]] = []

    if ext == ".ass" or "[Events]" in content:
        # Parsovat ASS Dialogue řádky (a sloučit totožný karaoke text, pokud se jedná o exportovaný karaoke ASS)
        for line in content.splitlines():
            if not line.startswith("Dialogue:"):
                continue
            body = line[len("Dialogue:"):].strip()
            parts = body.split(",", 9)
            if len(parts) < 10:
                continue
            s_sec = parse_time_input(parts[1])
            e_sec = parse_time_input(parts[2])
            clean_txt = _strip_ass_override_tags(parts[9])
            if s_sec is None or e_sec is None or not clean_txt:
                continue
            # Sloučit po sobě jdoucí karaoke řádky se stejným textem do jednoho bloku
            if (
                raw_chunks
                and raw_chunks[-1]["text"].lower() == clean_txt.lower()
                and abs(s_sec - raw_chunks[-1]["end"]) <= 0.15
            ):
                raw_chunks[-1]["end"] = max(raw_chunks[-1]["end"], e_sec)
            else:
                raw_chunks.append({
                    "start": s_sec,
                    "end": max(s_sec + 0.08, e_sec),
                    "text": clean_txt,
                    "words": [],
                })
    else:
        # SRT nebo VTT
        ts_re = re.compile(
            r"(\d{1,2}:\d{2}(?::\d{2})?[.,]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}(?::\d{2})?[.,]\d{1,3})"
        )
        blocks = re.split(r"\r?\n\r?\n+", content.strip())
        for blk in blocks:
            lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
            if not lines:
                continue
            ts_line_idx = -1
            m_ts = None
            for idx, ln in enumerate(lines):
                m = ts_re.search(ln)
                if m:
                    ts_line_idx = idx
                    m_ts = m
                    break
            if m_ts is None:
                continue
            s_sec = parse_time_input(m_ts.group(1))
            e_sec = parse_time_input(m_ts.group(2))
            if s_sec is None or e_sec is None:
                continue
            txt_lines = lines[ts_line_idx + 1:]
            # Odstranit případné HTML/VTT tagy (<i>, <b>, <c>...)
            clean_txt = re.sub(r"<[^>]+>", "", " ".join(txt_lines))
            clean_txt = re.sub(r"\s+", " ", clean_txt).strip()
            if not clean_txt:
                continue
            raw_chunks.append({
                "start": s_sec,
                "end": max(s_sec + 0.08, e_sec),
                "text": clean_txt,
                "words": [],
            })

    # Doplnit word-level časování a časovou hygienu
    final_chunks = [update_chunk_words_from_edited_text(ch, ch["text"]) for ch in raw_chunks]
    return sanitize_chunks_timing(final_chunks, min_chunk_duration=0.18, close_micro_gaps_sec=0.0)


# ==============================================================================
# 9. DIAGNOSTIKA KVALITY TITULKŮ (SUBTITLE QA INSPECTOR)
# ==============================================================================

def analyze_subtitle_quality(
    chunks: List[Dict[str, Any]],
    max_chars_recommended: int = 34,
    max_cps_recommended: float = 23.0,
    low_prob_threshold: float = 0.65,
) -> Dict[str, Any]:
    """
    Provede automatickou kontrolu kvality titulků a vrátí přehledný diagnostický report:
    - score (0–100 %)
    - low_confidence_chunks: bloky s nejistými slovy z Whisperu
    - too_fast_chunks: bloky s příliš vysokou rychlostí čtení (CPS) nebo extrémně krátkou dobou
    - too_long_chunks: bloky s příliš mnoha znaky na obrazovku
    - overlap_count: počet překryvů časů
    - issues: seznam konkrétních doporučení s časem [MM:SS.cc]
    """
    if not chunks:
        return {
            "score": 100,
            "total_chunks": 0,
            "total_words": 0,
            "avg_cps": 0.0,
            "max_cps": 0.0,
            "low_confidence_chunks": [],
            "too_fast_chunks": [],
            "too_long_chunks": [],
            "overlap_count": 0,
            "issues": [],
            "summary": "Žádné titulky k analýze.",
        }

    total_words = 0
    cps_values: List[float] = []
    low_conf: List[Dict[str, Any]] = []
    too_fast: List[Dict[str, Any]] = []
    too_long: List[Dict[str, Any]] = []
    overlap_count = 0
    issues: List[str] = []

    for i, ch in enumerate(chunks):
        s = float(ch["start"])
        e = float(ch["end"])
        dur = max(0.01, e - s)
        txt = (ch.get("text") or "").strip()
        words = ch.get("words") or []
        total_words += len(txt.split())

        cps = len(txt) / dur
        cps_values.append(cps)
        ts_label = format_timestamp_mmss(s)

        # Kontrola překryvu
        if i + 1 < len(chunks) and e > float(chunks[i + 1]["start"]) + 0.01:
            overlap_count += 1
            issues.append(f"⚠️ [{ts_label}] Překryv časování s dalším titulkem.")

        # Kontrola nejistých slov z Whisperu
        uncertain_words = [
            w["word"] for w in words
            if float(w.get("prob", 1.0)) < low_prob_threshold
        ]
        if uncertain_words:
            low_conf.append({"index": i, "time": ts_label, "words": uncertain_words, "text": txt})
            issues.append(f"🔍 [{ts_label}] Nejistý přepis ({', '.join(uncertain_words)}): „{txt}“")

        # Kontrola délky textu
        if len(txt) > max_chars_recommended:
            too_long.append({"index": i, "time": ts_label, "chars": len(txt), "text": txt})
            issues.append(f"📏 [{ts_label}] Delší titulek ({len(txt)} znaků): „{txt}“")

        # Kontrola čitelnosti (příliš rychlé bliknutí)
        if dur < 0.20 or (cps > max_cps_recommended and len(txt) > 8):
            too_fast.append({"index": i, "time": ts_label, "cps": round(cps, 1), "dur": round(dur, 2)})
            issues.append(f"⚡ [{ts_label}] Rychlé čtení ({cps:.0f} zn./s, {dur:.2f} s): „{txt}“")

    avg_cps = round(sum(cps_values) / len(cps_values), 1) if cps_values else 0.0
    max_cps = round(max(cps_values), 1) if cps_values else 0.0

    # Výpočet skóre kvality (0–100)
    n = len(chunks)
    penalty = (
        (len(low_conf) / n) * 35.0
        + (len(too_fast) / n) * 20.0
        + (len(too_long) / n) * 15.0
        + min(30.0, overlap_count * 10.0)
    )
    score = max(0, min(100, int(round(100.0 - penalty))))

    status_icon = "🟢" if score >= 88 else ("🟡" if score >= 70 else "🔴")
    summary = (
        f"{status_icon} Kvalita: {score}/100  •  {n} bloků ({total_words} slov)  •  "
        f"Prům. rychlost: {avg_cps} zn./s  •  Nejistých: {len(low_conf)}  •  Překryvy: {overlap_count}"
    )

    return {
        "score": score,
        "total_chunks": n,
        "total_words": total_words,
        "avg_cps": avg_cps,
        "max_cps": max_cps,
        "low_confidence_chunks": low_conf,
        "too_fast_chunks": too_fast,
        "too_long_chunks": too_long,
        "overlap_count": overlap_count,
        "issues": issues,
        "summary": summary,
    }
