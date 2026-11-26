import os
import re
import json
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable, Tuple
from PIL import Image, ImageDraw, ImageFont

from media_engine import (
    get_ffmpeg_exe,
    probe_media_info,
    check_nvenc_available,
    build_accurate_seek_args,
    run_ffmpeg_with_progress,
    CREATE_NO_WINDOW,
)
from subtitle_processor import (
    parse_time_input,
    format_timestamp_mmss as seconds_to_mmss,
    format_timestamp_ass as seconds_to_ass_time,
    format_timestamp_srt,
    group_words_into_reels_chunks,
    update_chunk_words_from_edited_text,
    format_chunks_for_editor,
    parse_chunks_from_editor,
    sanitize_chunks_timing,
    shift_chunks_timing,
    parse_glossary,
    apply_glossary_to_chunks,
    search_and_replace_chunks,
    import_subtitles_file,
    analyze_subtitle_quality,
    chunks_to_srt,
    chunks_to_vtt,
)


def hex_to_ass_color(hex_color: str, alpha: int = 0) -> str:
    """
    Převede HTML barvu '#RRGGBB' na ASS formát '&HAABBGGRR' (alfa 00 = neprůhledná, FF = průhledná).
    """
    c = hex_color.strip().lstrip("#")
    if len(c) != 6:
        c = "FFFFFF"
    r = c[0:2]
    g = c[2:4]
    b = c[4:6]
    return f"&H{alpha:02X}{b.upper()}{g.upper()}{r.upper()}"


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    c = hex_color.strip().lstrip("#")
    if len(c) != 6:
        return (255, 255, 255)
    return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))


# ==============================================================================
# 1. KONTEXTOVÁ OPRAVA TITULKŮ PŘES GEMMA 4 12B QAT (DÁVKOVÁ, S GUARDRAILY A DIFFEM)
# ==============================================================================

_PROMPT_LEAK_MARKERS = (
    "přepis k opravě",
    "opravené řádky",
    "kontext před",
    "kontext po",
    "nejistá slova",
    "striktní pravidla",
)


def _clean_llm_subtitle_line(text: str) -> str:
    """Vyčistí případné markdown hvězdičky, zpětné apostrofy, zdvojené závorky a <<...>> značky z výstupu LLM."""
    t = text.strip()
    # Odstranit případný echo tag <<nejisté: ...>>
    t = re.sub(r"<<[^>]*>>", "", t).strip()
    # Odstranit případné duplicitní číslování '[12] text'
    t = re.sub(r"^\s*\[\d+\]\s*", "", t).strip()
    # Odstranit markdown **tučné** / *kurzíva* / `kód`
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\1", t)
    t = t.replace("`", "")
    # Odstranit vnější uvozovky, pokud model obalil celý řádek
    if len(t) >= 2 and ((t[0] == '"' and t[-1] == '"') or (t[0] == "„" and t[-1] == "“")):
        t = t[1:-1].strip()
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _validate_gemma_correction(original: str, candidate: str) -> Tuple[bool, str]:
    """
    Ochranný filtr (guardrail) proti halucinacím a rozjetí číslování z LLM:
    - Odmítne prázdnou odpověď
    - Odmítne únik instrukcí ze system/user promptu
    - Odmítne extrémní roztažení nebo smrštění řádku (např. sloučení více titulků do jednoho)
    Vrací (je_platná, vyčištěný_text).
    """
    cleaned = _clean_llm_subtitle_line(candidate)
    if not cleaned:
        return False, original

    low = cleaned.lower()
    if any(marker in low for marker in _PROMPT_LEAK_MARKERS):
        return False, original

    orig_words = original.split()
    new_words = cleaned.split()
    if not new_words:
        return False, original

    n_orig = max(1, len(orig_words))
    n_new = len(new_words)

    # Zabránit tomu, aby model do 2slovného bloku nasypal celou větu o 10 slovech
    max_allowed_words = max(n_orig + 3, int(n_orig * 2.2) + 1)
    if n_new > max_allowed_words:
        return False, original

    # Zabránit kolapsu delšího bloku (5+ slov -> 1 slovo)
    if n_orig >= 5 and n_new <= 1:
        return False, original

    # Zabránit masivnímu nárůstu délky v znacích
    max_allowed_chars = max(len(original) + 32, int(len(original) * 2.4) + 8)
    if len(cleaned) > max_allowed_chars:
        return False, original

    return True, cleaned


def _parse_numbered_llm_response(reply: str, valid_ids: set[int]) -> Dict[int, str]:
    """Vyparsuje `[i] text` řádky z odpovědi LLM a odfiltruje code fences a komentáře."""
    cleaned_reply = re.sub(r"```[a-zA-Z]*\n?", "", reply).replace("```", "")
    line_map: Dict[int, str] = {}
    for raw_line in cleaned_reply.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Podporovat [1] text, 1) text nebo 1. text (primárně [1])
        m = re.match(r"^(?:\[(\d+)\]|(\d+)\))\s*(.+)$", line)
        if m:
            idx = int(m.group(1) or m.group(2))
            if idx in valid_ids:
                txt = m.group(3).strip()
                if txt:
                    line_map[idx] = txt
    return line_map


def correct_chunks_with_gemma(
    chunks: List[Dict[str, Any]],
    bionic_client,
    custom_hint: str = "",
    glossary_text: str = "",
    model_id: Optional[str] = None,
    batch_size: int = 45,
    context_window: int = 6,
    low_prob_threshold: float = 0.65,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    changes_out: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[bool, List[Dict[str, Any]], str]:
    """
    Profesionální dávková korektura přepisu přes lokální model Gemma 4 12B QAT (nebo jiný LLM v Bionic Studiu):
    - Pracuje v překrývajících se kontextových dávkách (spolehlivě zvládne 15s Reels i 2hodinový podcast!)
    - Předává modelu Whisperem označená nejistá slova (`prob < 0.65`) pro chirurgicky přesné opravy
    - Používá nízkou deterministickou teplotu (0.12), aby model nepřepisoval správné věty
    - Aplikuje uživatelský slovník pojmů (glossary) a validuje každý řádek guardraily proti halucinacím
    - Zachovává 100 % přesné word-level časování přes `SequenceMatcher`
    - Volitelně naplní `changes_out` přesným přehledem změn (před -> po)
    """
    if not chunks:
        return False, chunks, "Žádné titulky ke korektuře."

    ok, status_msg, llm_models = bionic_client.check_connection()
    if not ok:
        return False, chunks, f"Nelze se spojit s Bionic Studiem ({status_msg})."

    chosen_model = bionic_client.choose_model(llm_models, preferred_model=model_id, prefer_gemma=True)

    # 1. Deterministická před-oprava podle uživatelského slovníku (pravidla chyba -> správně)
    working_chunks = [dict(ch) for ch in chunks]
    pre_glossary_changed = 0
    if glossary_text.strip():
        working_chunks, pre_glossary_changed = apply_glossary_to_chunks(working_chunks, glossary_text)

    terms, replacements = parse_glossary(glossary_text)
    glossary_hint_lines = []
    if terms:
        glossary_hint_lines.append("Správný pravopis pojmů/jmen/značek (VŽDY dodržuj): " + ", ".join(terms[:40]))
    if replacements:
        pairs_preview = ", ".join(f"'{w}' -> '{r}'" for w, r in replacements[:25])
        glossary_hint_lines.append("Známé přeslechy k opravě: " + pairs_preview)
    glossary_block = ("\n" + "\n".join(glossary_hint_lines) + "\n") if glossary_hint_lines else ""
    hint_block = f"\nKontext / téma videa: {custom_hint.strip()}\n" if custom_hint.strip() else ""

    system_prompt = (
        "Jsi elitní jazykový korektor titulků pro krátká videa (Reels / Shorts / TikTok / YouTube).\n"
        "Dostaneš očíslované titulkové bloky z modelu Whisper. U některých řádků může být na konci nápověda "
        "`<<nejisté: ...>>` označující slova, u kterých si Whisper nebyl jistý.\n\n"
        "TVŮJ ÚKOL:\n"
        "Oprav POUZE skutečné chyby rozpoznávání řeči (přeslechnutá slova, zkomolená jména/značky, "
        "nesmyslné fonetické přepisy, chybějící čárky/háčky u zkomolenin) podle celého okolního kontextu "
        "a zvukové podobnosti.\n\n"
        "ZÁSADNÍ PRAVIDLA:\n"
        "1. NIKDY nepřekládej anglicismy, anglické výrazy, gaming/tech pojmy ani slang do češtiny! "
        "(Např. setup, workflow, vibe, random, content, skill, stream, checknout, vyrenderovat, overlay, "
        "reels, shorts, mindset, feedback, call, hype, cringe, literally, edit, clip, render, prompt, GPU, AI atd. "
        "VŽDY ponechej anglicky!).\n"
        "2. Pokud Whisper zapsal anglický pojem foneticky česky ('setap' -> 'setup', 'vorkflou' -> 'workflow', "
        "'kontent' -> 'content', 'da vinči rezolv' -> 'DaVinci Resolve'), oprav pravopis na originální anglický tvar.\n"
        "3. NIKDY neměň přirozenou hovorovou mluvu na spisovnou/knižní češtinu a nepřeformulovávej správné věty! "
        "Pokud řádek dává smysl, vrať ho BEZE ZMĚNY.\n"
        "4. Značku `<<nejisté: ...>>` NIKDY nevypisuj do výsledku.\n\n"
        "STRIKTNÍ FORMÁT VÝSTUPU:\n"
        "- Vypiš POUZE očíslované řádky z bloku K OPRAVĚ se stejným číslem: `[číslo] text`\n"
        "- Nevypisuj řádky z okolního kontextu (CONTEXT BEFORE / CONTEXT AFTER).\n"
        "- Neslučuj řádky, žádné číslo nevynechávej, nepoužívej markdown (`**`, ```) ani komentáře."
    )

    total = len(working_chunks)
    batch_size = max(10, int(batch_size))
    num_batches = (total + batch_size - 1) // batch_size

    updated_chunks: List[Dict[str, Any]] = [dict(ch) for ch in working_chunks]
    total_changed = 0
    total_rejected = 0
    successful_batches = 0
    last_error = ""
    change_records: List[Dict[str, Any]] = []

    for b_idx in range(num_batches):
        if cancel_event and cancel_event.is_set():
            return False, chunks, "Kontextová korektura byla zrušena uživatelem."

        start_i = b_idx * batch_size
        end_i = min(total, start_i + batch_size)

        if progress_callback:
            frac = 0.56 + 0.42 * (b_idx / max(1, num_batches))
            batch_tag = f" (dávka {b_idx + 1}/{num_batches})" if num_batches > 1 else ""
            progress_callback(
                frac,
                f"🧠 {chosen_model} opravuje titulky {start_i + 1}–{end_i}/{total}{batch_tag}...",
            )

        # Okolní kontext (jen pro pochopení souvislostí na hranicích dávek)
        ctx_before_start = max(0, start_i - context_window)
        ctx_after_end = min(total, end_i + context_window)

        ctx_before_lines = [
            f"  {updated_chunks[k]['text']}" for k in range(ctx_before_start, start_i)
        ]
        ctx_after_lines = [
            f"  {working_chunks[k]['text']}" for k in range(end_i, ctx_after_end)
        ]

        target_lines = []
        valid_ids = set()
        for k in range(start_i, end_i):
            line_num = k + 1
            valid_ids.add(line_num)
            ch = working_chunks[k]
            uncertain = [
                w["word"] for w in (ch.get("words") or [])
                if float(w.get("prob", 1.0)) < low_prob_threshold
            ]
            if uncertain:
                target_lines.append(f"[{line_num}] {ch['text']}  <<nejisté: {', '.join(uncertain)}>>")
            else:
                target_lines.append(f"[{line_num}] {ch['text']}")

        user_parts = []
        if hint_block or glossary_block:
            user_parts.append((hint_block + glossary_block).strip())
        if ctx_before_lines:
            user_parts.append("OKOLNÍ KONTEXT PŘED (pouze ke čtení, nevypisuj):\n" + "\n".join(ctx_before_lines))
        user_parts.append("TITULKY K OPRAVĚ (vypiš přesně tato čísla):\n" + "\n".join(target_lines))
        if ctx_after_lines:
            user_parts.append("OKOLNÍ KONTEXT PO (pouze ke čtení, nevypisuj):\n" + "\n".join(ctx_after_lines))

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]

        ok_call, reply, used_model = bionic_client.chat_completion(
            messages=messages,
            model_id=chosen_model,
            prefer_gemma=True,
            temperature=0.12,
            top_p=0.9,
            repeat_penalty=1.08,
            timeout=240,
        )

        if not ok_call:
            last_error = reply
            continue

        line_map = _parse_numbered_llm_response(reply, valid_ids)
        if not line_map:
            last_error = "Odpověď z modelu neměla očekávaný očíslovaný formát [1] text."
            continue

        successful_batches += 1
        for k in range(start_i, end_i):
            line_num = k + 1
            orig_ch = working_chunks[k]
            if line_num in line_map:
                is_valid, cleaned_txt = _validate_gemma_correction(orig_ch["text"], line_map[line_num])
                if not is_valid:
                    total_rejected += 1
                    continue
                if cleaned_txt != orig_ch["text"]:
                    total_changed += 1
                    updated_chunks[k] = update_chunk_words_from_edited_text(orig_ch, cleaned_txt)
                    change_records.append({
                        "index": line_num,
                        "time": seconds_to_mmss(orig_ch["start"]),
                        "before": chunks[k]["text"],
                        "after": cleaned_txt,
                    })

    if successful_batches == 0:
        # Pokud selhaly všechny LLM dávky, ale slovník něco opravil, zachovat alespoň slovník
        if pre_glossary_changed > 0:
            return False, working_chunks, f"LLM oprava selhala ({last_error}), ale slovník opravil {pre_glossary_changed} bloků."
        return False, chunks, last_error or "Korektura přes LLM se nezdařila."

    # 2. Závěrečné uplatnění explicitních pravidel slovníku (garance 100% přesnosti uživatelských pojmů)
    if glossary_text.strip():
        updated_chunks, post_gloss = apply_glossary_to_chunks(updated_chunks, glossary_text)
        total_changed += post_gloss

    # Připočíst případné před-opravy ze slovníku do diff záznamů
    recorded_indices = {r["index"] for r in change_records}
    for k, (orig, final) in enumerate(zip(chunks, updated_chunks), start=1):
        if orig["text"] != final["text"] and k not in recorded_indices:
            change_records.append({
                "index": k,
                "time": seconds_to_mmss(orig["start"]),
                "before": orig["text"],
                "after": final["text"],
            })
    change_records.sort(key=lambda r: r["index"])

    if changes_out is not None:
        changes_out.clear()
        changes_out.extend(change_records)

    updated_chunks = sanitize_chunks_timing(updated_chunks, min_chunk_duration=0.22, close_micro_gaps_sec=0.12)

    guard_note = f" (ochrana zablokovala {total_rejected} podezřelých přepisů)" if total_rejected > 0 else ""
    summary = (
        f"{chosen_model} zkontroloval kontext ({num_batches} "
        f"{'dávku' if num_batches == 1 else 'dávek'}) a opravil {len(change_records)}/{total} bloků{guard_note}."
    )
    return True, updated_chunks, summary


# ==============================================================================
# 2. VIZUÁLNÍ STYLY, PRESETY & GENERÁTOR .ASS TITULKŮ
# ==============================================================================

KARAOKE_MODE_COLOR = "color"            # Čisté zvýraznění barvou bez horizontálního poskakování řádku
KARAOKE_MODE_COLOR_POP = "color_pop"    # Barva + dynamický scale pop aktivního slova
KARAOKE_MODE_WORD_BUILD = "word_build"  # Postupné odkrývání slov jedno po druhém
KARAOKE_MODE_NONE = "none"              # Celý blok najednou bez karaoke


class ReelsSubtitleStyle:
    """Konfigurace vizuálního stylu Reels titulků."""

    def __init__(
        self,
        font_name: str = "Arial Black",
        font_size: int = 76,
        primary_color: str = "#FFFFFF",
        highlight_color: str = "#FFE600",
        outline_color: str = "#000000",
        back_color: str = "#000000",
        outline_width: int = 6,
        shadow_depth: int = 3,
        box_background: bool = False,
        uppercase: bool = True,
        karaoke_highlight: bool = True,
        karaoke_mode: Optional[str] = None,
        pop_animation: bool = True,
        alignment: str = "Dole (Reels standard)",
        margin_v: int = 260,
        play_res_x: int = 1080,
        play_res_y: int = 1920,
        safe_zone_guides: bool = False,
    ):
        self.font_name = font_name
        self.font_size = int(font_size)
        self.primary_color = primary_color
        self.highlight_color = highlight_color
        self.outline_color = outline_color
        self.back_color = back_color
        self.outline_width = int(outline_width)
        self.shadow_depth = int(shadow_depth)
        self.box_background = bool(box_background)
        self.uppercase = bool(uppercase)
        self.karaoke_highlight = bool(karaoke_highlight)
        if karaoke_mode is not None:
            self.karaoke_mode = karaoke_mode
            self.karaoke_highlight = (karaoke_mode != KARAOKE_MODE_NONE)
        else:
            self.karaoke_mode = KARAOKE_MODE_COLOR_POP if self.karaoke_highlight else KARAOKE_MODE_NONE
        self.pop_animation = bool(pop_animation)
        self.alignment = alignment
        self.margin_v = int(margin_v)
        self.play_res_x = int(play_res_x)
        self.play_res_y = int(play_res_y)
        self.safe_zone_guides = bool(safe_zone_guides)


# Hotové profesionální šablony vzhledu titulků (1 kliknutí)
REELS_STYLE_PRESETS: Dict[str, Dict[str, Any]] = {
    "🔥 Hormozi Viral (Žlutá + silný obrys)": {
        "font_name": "Arial Black",
        "font_size_label": "88 px (Velké)",
        "primary_color": "#FFFFFF",
        "highlight_color": "#FFE600",
        "outline_color": "#000000",
        "outline_label": "8 px (Extra silný obrys)",
        "pos_label": "Uprostřed obrazovky (Center)",
        "marginv_label": "260 px (Safe Zone)",
        "karaoke_mode_label": "Karaoke: Barva + Pop zvětšení aktivního slova",
        "uppercase": True,
        "pop_animation": True,
        "box_background": False,
    },
    "⚡ Modern Creator (Azurová + čistý styl)": {
        "font_name": "Segoe UI Bold",
        "font_size_label": "76 px (Doporučeno pro Reels)",
        "primary_color": "#FFFFFF",
        "highlight_color": "#00E5FF",
        "outline_color": "#000000",
        "outline_label": "6 px (Výrazný Reels obrys)",
        "pos_label": "Dole (Reels standard)",
        "marginv_label": "260 px (Safe Zone)",
        "karaoke_mode_label": "Karaoke: Barva aktivního slova (Čisté bez poskakování)",
        "uppercase": True,
        "pop_animation": True,
        "box_background": False,
    },
    "💚 Neon Tech / Gaming (Zářivě zelená)": {
        "font_name": "Impact",
        "font_size_label": "88 px (Velké)",
        "primary_color": "#FFFFFF",
        "highlight_color": "#00FF66",
        "outline_color": "#000000",
        "outline_label": "6 px (Výrazný Reels obrys)",
        "pos_label": "Dole (Reels standard)",
        "marginv_label": "260 px (Safe Zone)",
        "karaoke_mode_label": "Karaoke: Barva + Pop zvětšení aktivního slova",
        "uppercase": True,
        "pop_animation": True,
        "box_background": False,
    },
    "⬛ Podcast Box (Tmavý box + zlatá)": {
        "font_name": "Segoe UI Bold",
        "font_size_label": "64 px (Střední)",
        "primary_color": "#FFFFFF",
        "highlight_color": "#FFD700",
        "outline_color": "#000000",
        "outline_label": "4 px (Střední obrys)",
        "pos_label": "Dole (Reels standard)",
        "marginv_label": "260 px (Safe Zone)",
        "karaoke_mode_label": "Karaoke: Barva aktivního slova (Čisté bez poskakování)",
        "uppercase": False,
        "pop_animation": False,
        "box_background": True,
    },
    "🎬 Cinematic Minimal (Klasické, bez CAPS)": {
        "font_name": "Trebuchet MS",
        "font_size_label": "52 px (Menší)",
        "primary_color": "#FFFFFF",
        "highlight_color": "#FFE600",
        "outline_color": "#000000",
        "outline_label": "2 px (Jemný obrys)",
        "pos_label": "Dole (Reels standard)",
        "marginv_label": "160 px (Níže)",
        "karaoke_mode_label": "Celý blok najednou (Bez karaoke)",
        "uppercase": False,
        "pop_animation": False,
        "box_background": False,
    },
    "💥 Viral Word-by-Word (Postupné odkrývání)": {
        "font_name": "Arial Black",
        "font_size_label": "76 px (Doporučeno pro Reels)",
        "primary_color": "#FFFFFF",
        "highlight_color": "#FF3366",
        "outline_color": "#000000",
        "outline_label": "6 px (Výrazný Reels obrys)",
        "pos_label": "Uprostřed obrazovky (Center)",
        "marginv_label": "260 px (Safe Zone)",
        "karaoke_mode_label": "Postupné odkrývání slov (Word-by-word build)",
        "uppercase": True,
        "pop_animation": True,
        "box_background": False,
    },
}


def _escape_ass_text(text: str) -> str:
    """Bezpečně escapuje speciální ASS znaky bez poškození běžného textu."""
    # V ASS se složené závorky escapují zpětným lomítkem, literální zpětné lomítko nahradíme bezpečně
    return text.replace("\\", "＼").replace("{", r"\{").replace("}", r"\}")


def _compute_balanced_wrap_index(words: List[str], style: ReelsSubtitleStyle) -> Optional[int]:
    """
    Pokud by se text v dané velikosti písma a rozlišení nevešel pohodlně na 1 řádek,
    najde vyvážený bod zalomení (přibližně v polovině délky v znacích), aby nevznikl 1 osamělý sirotek na 2. řádku.
    """
    if len(words) < 3:
        return None
    full_len = sum(len(w) for w in words) + (len(words) - 1)
    usable_width_px = max(300.0, style.play_res_x * 0.84)
    # Konzervativní průměrná šířka tučného znaku ~ 0.62 * font_size (0.68 pro ALL CAPS)
    char_px = style.font_size * (0.68 if style.uppercase else 0.58)
    est_px = full_len * char_px
    if est_px <= usable_width_px:
        return None

    best_split = None
    best_diff = 10**9
    for split_i in range(1, len(words)):
        left_len = sum(len(w) for w in words[:split_i]) + max(0, split_i - 1)
        right_len = sum(len(w) for w in words[split_i:]) + max(0, len(words) - split_i - 1)
        diff = abs(left_len - right_len)
        if diff < best_diff:
            best_diff = diff
            best_split = split_i
    return best_split


def generate_ass_subtitle_content(
    chunks: List[Dict[str, Any]],
    style: ReelsSubtitleStyle,
) -> str:
    """
    Vygeneruje bezchybný .ASS skript (Advanced SubStation Alpha):
    - Žádné překryvy ani kolize tagů mezi Pop-in animací a Karaoke efektem
    - 4 režimy animace (čistá barva, barva + pop, postupné odkrývání slov, celý blok najednou)
    - Korektní BorderStyle=3 pro poloprůhledný box pod textem (v libass řídí barvu boxu OutlineColour!)
    - Vyvážené automatické zalomení na 2 řádky (\\N) u delších titulků
    """
    prim_ass = hex_to_ass_color(style.primary_color, alpha=0)
    high_ass = hex_to_ass_color(style.highlight_color, alpha=0)

    if style.box_background:
        # V ASS BorderStyle=3 je OutlineColour barva samotného obdélníkového boxu a Outline je vnitřní padding!
        out_ass = hex_to_ass_color(style.back_color, alpha=70)
        back_ass = hex_to_ass_color(style.back_color, alpha=160)
        border_style = 3
        eff_outline = max(12, int(round(style.font_size * 0.16)))
        eff_shadow = 0
    else:
        out_ass = hex_to_ass_color(style.outline_color, alpha=0)
        back_ass = hex_to_ass_color(style.back_color, alpha=110)
        border_style = 1
        eff_outline = style.outline_width
        eff_shadow = style.shadow_depth

    # ASS Alignment: 2 = Bottom Center, 5 = Middle Center, 8 = Top Center
    align_code = 2
    if "Uprostřed" in style.alignment or "Center" in style.alignment:
        align_code = 5
    elif "Horní" in style.alignment or "Top" in style.alignment:
        align_code = 8

    margin_lr = max(48, int(style.play_res_x * 0.065))

    header = f"""[Script Info]
Title: Bionic Studio Reels Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
PlayResX: {style.play_res_x}
PlayResY: {style.play_res_y}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: ReelsStyle,{style.font_name},{style.font_size},{prim_ass},{high_ass},{out_ass},{back_ass},-1,0,0,0,100,100,0,0,{border_style},{eff_outline},{eff_shadow},{align_code},{margin_lr},{margin_lr},{style.margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    dialogue_lines = []
    pop_tag = r"{\fscx110\fscy110\t(0,80,\fscx100\fscy100)}" if style.pop_animation else ""
    mode = style.karaoke_mode

    for ch in chunks:
        words = ch.get("words") or []
        raw_text = (ch.get("text") or "").strip()
        if not raw_text:
            continue

        ch_start = max(0.0, float(ch["start"]))
        ch_end = max(ch_start + 0.06, float(ch["end"]))

        disp_words = [
            (w["word"].upper() if style.uppercase else w["word"])
            for w in words
            if (w.get("word") or "").strip()
        ]
        if not disp_words:
            disp_words = (raw_text.upper() if style.uppercase else raw_text).split()

        wrap_idx = _compute_balanced_wrap_index(disp_words, style)

        def _join_wrapped(parts_list: List[str]) -> str:
            if wrap_idx is not None and 0 < wrap_idx < len(parts_list):
                return " ".join(parts_list[:wrap_idx]) + r"\N" + " ".join(parts_list[wrap_idx:])
            return " ".join(parts_list)

        if mode != KARAOKE_MODE_NONE and len(words) >= 1 and len(words) == len(disp_words):
            # Vypočítat striktně monotonní a nepřekrývající se intervaly pro každé slovo
            n_w = len(words)
            bounds: List[Tuple[float, float]] = []
            cur_t = ch_start
            for idx, w_info in enumerate(words):
                ws = cur_t if idx == 0 else max(cur_t, min(ch_end - 0.02, float(w_info["start"])))
                if idx + 1 < n_w:
                    nxt_s = max(ws + 0.02, min(ch_end - 0.02, float(words[idx + 1]["start"])))
                    we = nxt_s
                else:
                    we = max(ws + 0.02, ch_end)
                bounds.append((ws, we))
                cur_t = we

            for idx, (ws, we) in enumerate(bounds):
                if we <= ws + 0.005:
                    continue
                s_ass = seconds_to_ass_time(ws)
                e_ass = seconds_to_ass_time(we)
                if s_ass == e_ass:
                    continue

                parts = []
                limit_j = (idx + 1) if mode == KARAOKE_MODE_WORD_BUILD else n_w
                for j in range(limit_j):
                    word_escaped = _escape_ass_text(disp_words[j])
                    if j == idx:
                        if mode == KARAOKE_MODE_COLOR_POP and not (idx == 0 and style.pop_animation):
                            # Zvýraznění barvou + dynamický pop (u 1. slova při zapnutém pop_tag se nebijí \fscx tagy!)
                            parts.append(f"{{\\1c{high_ass}\\fscx106\\fscy106}}{word_escaped}{{\\1c{prim_ass}\\fscx100\\fscy100}}")
                        else:
                            parts.append(f"{{\\1c{high_ass}}}{word_escaped}{{\\1c{prim_ass}}}")
                    else:
                        parts.append(word_escaped)

                prefix = pop_tag if idx == 0 else ""
                line_text = prefix + _join_wrapped(parts)
                dialogue_lines.append(f"Dialogue: 0,{s_ass},{e_ass},ReelsStyle,,0,0,0,,{line_text}")
        else:
            s_ass = seconds_to_ass_time(ch_start)
            e_ass = seconds_to_ass_time(ch_end)
            escaped_words = [_escape_ass_text(w) for w in disp_words]
            dialogue_lines.append(f"Dialogue: 0,{s_ass},{e_ass},ReelsStyle,,0,0,0,,{pop_tag}{_join_wrapped(escaped_words)}")

    return header + "\n".join(dialogue_lines) + "\n"


# ==============================================================================
# 3. ŽIVÝ NÁHLED STYLU TITULKŮ (S PODPOROU VÍCE ŘÁDKŮ, SAFE ZÓN A MULTIPLATFORM FONTŮ)
# ==============================================================================

def _resolve_preview_font(font_name: str, font_px: int) -> ImageFont.ImageFont:
    win_font_map = {
        "Arial Black": ["ariblk.ttf", "arialbd.ttf", "arial.ttf"],
        "Impact": ["impact.ttf", "arialbd.ttf"],
        "Segoe UI Bold": ["segoeuib.ttf", "segoeui.ttf"],
        "Trebuchet MS": ["trebucbd.ttf", "trebuc.ttf"],
        "Verdana": ["verdanab.ttf", "verdana.ttf"],
        "Tahoma": ["tahomabd.ttf", "tahoma.ttf"],
        "Franklin Gothic Medium": ["framd.ttf", "arialbd.ttf"],
        "Calibri": ["calibrib.ttf", "calibri.ttf"],
        "Consolas": ["consolab.ttf", "consola.ttf"],
        "Comic Sans MS": ["comicbd.ttf", "comic.ttf"],
    }
    candidates = win_font_map.get(font_name, ["arialbd.ttf", "segoeui.ttf"])
    search_dirs = [
        os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts"),
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts/truetype/liberation",
        "/usr/share/fonts/truetype/freefont",
        "/System/Library/Fonts/Supplemental",
        "/Library/Fonts",
    ]
    linux_fallbacks = ["DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "FreeSansBold.ttf", "DejaVuSans.ttf"]

    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for fn in candidates + linux_fallbacks:
            fp = os.path.join(d, fn)
            if os.path.isfile(fp):
                try:
                    return ImageFont.truetype(fp, font_px)
                except Exception:
                    continue

    return ImageFont.load_default()


def render_style_preview_image(
    style: ReelsSubtitleStyle,
    sample_text: str = "TOHLE VIDEO JE BOMBA!",
    preview_size: Tuple[int, int] = (360, 145),
) -> Image.Image:
    """
    Vygeneruje PIL Image s živým náhledem Reels titulku:
    - Šachovnicové pozadí znázorňující průhledný Alfa kanál
    - Podpora zalomení na 2 řádky, box pozadí, obrysu, stínu a karaoke zvýraznění
    - Volitelné zobrazení Reels/TikTok/Shorts Safe Zone zóny
    """
    w, h = preview_size
    img = Image.new("RGBA", (w, h), (15, 23, 42, 255))
    draw = ImageDraw.Draw(img)

    # Jemná šachovnice pro znázornění průhledného overlaye
    tile = 14
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            if ((x // tile) + (y // tile)) % 2 == 0:
                draw.rectangle([x, y, x + tile, y + tile], fill=(30, 41, 59, 255))

    # Volitelné Safe Zone vodící čáry (Instagram Reels / TikTok / YouTube Shorts UI)
    if style.safe_zone_guides:
        # Pravá lišta tlačítek + spodní popis
        draw.rectangle([w - 42, int(h * 0.35), w - 4, h - 4], outline=(239, 68, 68, 130), width=1)
        draw.rectangle([4, int(h * 0.80), w - 4, h - 4], outline=(239, 68, 68, 130), width=1)
        draw.line([(8, int(h * 0.14)), (w - 8, int(h * 0.14))], fill=(250, 204, 21, 120), width=1)

    # Poměr velikosti písma vůči rozlišení a náhledu (normalizováno na 1920px výšku/šířku)
    norm_font = style.font_size / max(1.0, max(style.play_res_x, style.play_res_y) / 1920.0)
    scaled_font_px = max(14, min(38, int(round(norm_font * 0.32))))
    pil_font = _resolve_preview_font(style.font_name, scaled_font_px)

    disp_text = (sample_text or "UKÁZKA TITULKŮ").strip()
    disp_text = disp_text.upper() if style.uppercase else disp_text
    words = disp_text.split() or ["UKÁZKA", "TITULKŮ"]

    # Rozdělit na 1 nebo 2 řádky podle šířky náhledu
    space_w = draw.textlength(" ", font=pil_font)
    word_widths = [draw.textlength(word, font=pil_font) for word in words]
    total_w = sum(word_widths) + space_w * max(0, len(words) - 1)

    lines_words: List[List[Tuple[int, str, float]]] = []
    if total_w > w - 28 and len(words) >= 2:
        mid = len(words) // 2
        lines_words.append([(i, words[i], word_widths[i]) for i in range(mid)])
        lines_words.append([(i, words[i], word_widths[i]) for i in range(mid, len(words))])
    else:
        lines_words.append([(i, words[i], word_widths[i]) for i in range(len(words))])

    line_h = int(scaled_font_px * 1.25)
    block_h = line_h * len(lines_words)

    if "Horní" in style.alignment:
        y_center = int(h * 0.28)
    elif "Uprostřed" in style.alignment:
        y_center = int(h * 0.52)
    else:
        y_center = int(h * 0.72)

    y_top = max(24, min(h - block_h - 10, y_center - block_h // 2))

    prim_rgb = hex_to_rgb(style.primary_color)
    high_rgb = hex_to_rgb(style.highlight_color)
    out_rgb = hex_to_rgb(style.outline_color)
    stroke_w = 0 if style.box_background else max(0, min(5, int(round(style.outline_width * 0.42))))

    highlight_idx = min(1, len(words) - 1)

    for line_idx, line_items in enumerate(lines_words):
        lw = sum(item[2] for item in line_items) + space_w * max(0, len(line_items) - 1)
        x_start = max(10, int((w - lw) / 2))
        cur_y = y_top + line_idx * line_h

        if style.box_background:
            pad_x, pad_y = 10, 5
            draw.rounded_rectangle(
                [x_start - pad_x, cur_y - pad_y, x_start + lw + pad_x, cur_y + scaled_font_px + pad_y],
                radius=6,
                fill=(0, 0, 0, 185),
            )

        cur_x = x_start
        for orig_i, word, ww in line_items:
            is_active = (style.karaoke_mode != KARAOKE_MODE_NONE) and (orig_i == highlight_idx)
            fill_col = high_rgb if is_active else prim_rgb
            if style.shadow_depth > 0 and not style.box_background:
                sh_off = max(1, min(3, style.shadow_depth))
                draw.text((cur_x + sh_off, cur_y + sh_off), word, font=pil_font, fill=(0, 0, 0, 200))
            draw.text(
                (cur_x, cur_y),
                word,
                font=pil_font,
                fill=fill_col,
                stroke_width=stroke_w,
                stroke_fill=out_rgb,
            )
            cur_x += ww + space_w

    # Popisek rozlišení a režimu v rohu náhledu
    badge = f"{style.play_res_x}×{style.play_res_y} px"
    draw.rounded_rectangle([6, 6, 122, 24], radius=5, fill=(15, 23, 42, 220))
    draw.text((12, 9), badge, fill=(148, 163, 184, 255))

    if style.safe_zone_guides:
        draw.rounded_rectangle([w - 92, 6, w - 6, 24], radius=5, fill=(127, 29, 29, 210))
        draw.text((w - 86, 9), "SAFE ZONE", fill=(254, 202, 202, 255))

    return img


# ==============================================================================
# 4. RENDERING DAVINCI RESOLVE OVERLAYE & BURN-IN VIDEA (S NVENC->X264 FALLBACKEM)
# ==============================================================================

def _build_h264_codec_args(use_nvenc: bool, cq_val: int = 18) -> List[str]:
    if use_nvenc:
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(cq_val), "-b:v", "0", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "fast", "-crf", str(cq_val), "-pix_fmt", "yuv420p"]


def render_reels_video_overlay(
    chunks: List[Dict[str, Any]],
    style: ReelsSubtitleStyle,
    output_path: str,
    export_mode: str,
    total_duration_sec: float,
    fps: int = 30,
    source_video_path: Optional[str] = None,
    trim_start_sec: Optional[float] = None,
    trim_end_sec: Optional[float] = None,
    reset_timeline_to_zero: bool = True,
    burn_in_crop: bool = False,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[bool, str]:
    """
    Vyrenderuje výsledné Reels titulky podle zvoleného režimu:
    1. 'ProRes 4444 Alpha' -> Apple ProRes 4444 (yuva444p10le) — nejlepší přehrávání v DaVinci Resolve V2
    2. 'QuickTime Animation Alpha' / 'Průhledné .MOV' -> qtrle (argb) s průhledným pozadím
    3. 'Černé pozadí .MP4' -> H.264 (NVENC nebo automatický fallback x264) pro Composite Mode -> Screen/Add
    4. 'Zelené plátno .MP4' -> H.264 na #00FF00 pozadí pro 3D Keyer
    5. 'Přímé vypálení do videa' -> frame-accurate burn-in (Crop Fill 9:16 nebo Fit s černými pruhy)
    6. 'Pouze titulkové soubory .ASS + .SRT + .VTT'
    """
    if not chunks:
        return False, "Seznam titulků je prázdný."

    t_start = trim_start_sec if (trim_start_sec is not None and trim_start_sec > 0) else 0.0
    t_end = trim_end_sec if (trim_end_sec is not None and trim_end_sec > t_start) else total_duration_sec
    if t_end <= t_start:
        t_end = max(t_start + 1.0, max(ch["end"] for ch in chunks))

    active_chunks: List[Dict[str, Any]] = []
    for ch in chunks:
        if ch["end"] <= t_start or ch["start"] >= t_end:
            continue
        c_copy = {
            "start": max(t_start, float(ch["start"])),
            "end": min(t_end, float(ch["end"])),
            "text": ch["text"],
            "words": [],
        }
        if reset_timeline_to_zero and t_start > 0:
            c_copy["start"] -= t_start
            c_copy["end"] -= t_start

        for w in ch.get("words") or []:
            ws = max(t_start, float(w["start"]))
            we = min(t_end, float(w["end"]))
            if reset_timeline_to_zero and t_start > 0:
                ws -= t_start
                we -= t_start
            c_copy["words"].append({
                "start": ws,
                "end": max(ws + 0.02, we),
                "word": w["word"],
                "prob": float(w.get("prob", 1.0)),
            })

        active_chunks.append(c_copy)

    if not active_chunks:
        return False, "Ve zvoleném časovém rozmezí (Od – Do) se nenachází žádné titulky."

    # Závěrečná časová sanitace (žádné překryvy v ASS)
    active_chunks = sanitize_chunks_timing(active_chunks, min_chunk_duration=0.14, close_micro_gaps_sec=0.0)

    render_duration = (t_end - t_start) if reset_timeline_to_zero else t_end
    render_duration = max(1.0, render_duration)

    # Vždy uložit doprovodné .ASS, .SRT a .VTT soubory vedle výstupu
    base_no_ext = os.path.splitext(output_path)[0]
    ass_file_path = base_no_ext + ".ass"
    srt_file_path = base_no_ext + ".srt"
    vtt_file_path = base_no_ext + ".vtt"

    ass_content = generate_ass_subtitle_content(active_chunks, style)
    with open(ass_file_path, "w", encoding="utf-8") as f_ass:
        f_ass.write(ass_content)
    with open(srt_file_path, "w", encoding="utf-8") as f_srt:
        f_srt.write(chunks_to_srt(active_chunks, uppercase=style.uppercase))
    with open(vtt_file_path, "w", encoding="utf-8") as f_vtt:
        f_vtt.write(chunks_to_vtt(active_chunks, uppercase=style.uppercase))

    if "Pouze titulkové" in export_mode or "Pouze soubor titulků" in export_mode:
        if progress_callback:
            progress_callback(1.0, "Hotovo! Soubory .ASS, .SRT a .VTT byly uloženy.")
        return True, f"Titulky uloženy do:\n{ass_file_path}\n{srt_file_path}\n{vtt_file_path}"

    ffmpeg = get_ffmpeg_exe()
    tmp_dir = tempfile.mkdtemp(prefix="bionic_reels_")
    tmp_ass_name = "subtitles.ass"
    tmp_ass_full = os.path.join(tmp_dir, tmp_ass_name)
    with open(tmp_ass_full, "w", encoding="utf-8") as f_tmp:
        f_tmp.write(ass_content)

    w_px = style.play_res_x
    h_px = style.play_res_y
    use_nvenc = check_nvenc_available()

    def _build_render_cmd(force_cpu: bool = False, force_qtrle: bool = False) -> List[str]:
        enc_nvenc = use_nvenc and not force_cpu

        if "ProRes 4444" in export_mode and not force_qtrle:
            return [
                ffmpeg, "-y", "-hide_banner",
                "-f", "lavfi",
                "-i", f"color=c=black@0.0:s={w_px}x{h_px}:r={fps}:d={render_duration:.3f},format=rgba",
                "-vf", f"ass=filename={tmp_ass_name}:alpha=1",
                "-c:v", "prores_ks",
                "-profile:v", "4444",
                "-vendor", "apl0",
                "-bits_per_mb", "8000",
                "-pix_fmt", "yuva444p10le",
                output_path,
            ]

        if "Průhledné .MOV" in export_mode or force_qtrle:
            return [
                ffmpeg, "-y", "-hide_banner",
                "-f", "lavfi",
                "-i", f"color=c=black@0.0:s={w_px}x{h_px}:r={fps}:d={render_duration:.3f},format=rgba",
                "-vf", f"ass=filename={tmp_ass_name}:alpha=1",
                "-c:v", "qtrle",
                "-pix_fmt", "argb",
                output_path,
            ]

        if "Zelené plátno" in export_mode:
            return (
                [
                    ffmpeg, "-y", "-hide_banner",
                    "-f", "lavfi",
                    "-i", f"color=c=0x00FF00:s={w_px}x{h_px}:r={fps}:d={render_duration:.3f}",
                    "-vf", f"ass=filename={tmp_ass_name}",
                ]
                + _build_h264_codec_args(enc_nvenc, cq_val=18)
                + ["-movflags", "+faststart", output_path]
            )

        if "Černé pozadí" in export_mode:
            return (
                [
                    ffmpeg, "-y", "-hide_banner",
                    "-f", "lavfi",
                    "-i", f"color=c=black:s={w_px}x{h_px}:r={fps}:d={render_duration:.3f}",
                    "-vf", f"ass=filename={tmp_ass_name}",
                ]
                + _build_h264_codec_args(enc_nvenc, cq_val=18)
                + ["-movflags", "+faststart", output_path]
            )

        # Přímé vypálení do zdrojového videa (Burn-in)
        if not source_video_path or not os.path.isfile(source_video_path):
            raise RuntimeError("Pro přímé vypálení titulků do videa musí být vybrán zdrojový soubor.")

        src_info = probe_media_info(source_video_path)
        pre_seek: List[str] = []
        post_seek: List[str] = []
        if reset_timeline_to_zero and (t_start > 0 or (trim_end_sec is not None and trim_end_sec > t_start)):
            pre_seek, post_seek = build_accurate_seek_args(
                source_video_path, t_start, trim_end_sec, for_subtitle_filter=True
            )

        if src_info.get("has_video"):
            if burn_in_crop:
                # Vyplnit celý formát 9:16 (Center Crop) bez černých pruhů!
                scale_chain = (
                    f"scale={w_px}:{h_px}:force_original_aspect_ratio=increase,"
                    f"crop={w_px}:{h_px}"
                )
            else:
                # Přizpůsobit rozlišení s černými pruhy (Fit)
                scale_chain = (
                    f"scale={w_px}:{h_px}:force_original_aspect_ratio=decrease,"
                    f"pad={w_px}:{h_px}:(ow-iw)/2:(oh-ih)/2:black"
                )
            vf_chain = f"{scale_chain},ass=filename={tmp_ass_name}"
            return (
                [ffmpeg, "-y", "-hide_banner"]
                + pre_seek
                + ["-i", source_video_path]
                + post_seek
                + ["-vf", vf_chain]
                + _build_h264_codec_args(enc_nvenc, cq_val=19)
                + ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", output_path]
            )
        else:
            # Zdrojem je čisté audio -> vygenerovat tmavé pozadí se zvukem a titulky
            return (
                [
                    ffmpeg, "-y", "-hide_banner",
                    "-f", "lavfi", "-i", f"color=c=0x111827:s={w_px}x{h_px}:r={fps}:d={render_duration:.3f}",
                ]
                + pre_seek
                + ["-i", source_video_path]
                + post_seek
                + ["-vf", f"ass=filename={tmp_ass_name}"]
                + _build_h264_codec_args(enc_nvenc, cq_val=19)
                + ["-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", output_path]
            )

    try:
        try:
            cmd = _build_render_cmd(force_cpu=False, force_qtrle=False)
        except RuntimeError as e:
            return False, str(e)

        ok, msg = run_ffmpeg_with_progress(
            cmd=cmd,
            total_duration_sec=render_duration,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            cwd=tmp_dir,
            output_path_to_cleanup=output_path,
            status_prefix="Renderuji Reels titulky:",
        )

        # Automatický fallback při chybě NVENC nebo ProRes
        if not ok and not (cancel_event and cancel_event.is_set()):
            if "ProRes 4444" in export_mode:
                if progress_callback:
                    progress_callback(0.1, "ProRes 4444 nedostupný, přepínám na QuickTime Animation Alpha (qtrle)...")
                cmd_fb = _build_render_cmd(force_qtrle=True)
                ok, msg = run_ffmpeg_with_progress(
                    cmd=cmd_fb,
                    total_duration_sec=render_duration,
                    progress_callback=progress_callback,
                    cancel_event=cancel_event,
                    cwd=tmp_dir,
                    output_path_to_cleanup=output_path,
                    status_prefix="Renderuji Reels titulky (qtrle):",
                )
            elif use_nvenc and ("h264_nvenc" in cmd):
                if progress_callback:
                    progress_callback(0.1, "NVENC selhal, přepínám automaticky na CPU (x264)...")
                cmd_fb = _build_render_cmd(force_cpu=True)
                ok, msg = run_ffmpeg_with_progress(
                    cmd=cmd_fb,
                    total_duration_sec=render_duration,
                    progress_callback=progress_callback,
                    cancel_event=cancel_event,
                    cwd=tmp_dir,
                    output_path_to_cleanup=output_path,
                    status_prefix="Renderuji Reels titulky (CPU x264):",
                )

        if ok:
            if progress_callback:
                progress_callback(1.0, "✅ Reels titulky a Video Overlay úspěšně vygenerovány!")
            return True, output_path
        return False, msg

    finally:
        try:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception:
            pass
