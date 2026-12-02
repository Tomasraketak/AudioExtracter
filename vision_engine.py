import os
import re
import gc
import io
import sys
import json
import time
import base64
import shutil
import inspect
import tempfile
import threading
import contextlib
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from PIL import Image

# Na Windows (WDDM) omezit fragmentaci CUDA alokátoru ještě před importem PyTorch
# (`expandable_segments` není na Windows podporováno; `max_split_size_mb` ano).
if os.name == "nt":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256,garbage_collection_threshold:0.8")

try:
    import requests
except ImportError:
    requests = None  # type: ignore

from media_engine import (
    get_ffmpeg_exe,
    probe_media_info,
    build_accurate_seek_args,
    CREATE_NO_WINDOW,
)
from subtitle_processor import (
    parse_time_input,
    format_timestamp_srt,
    format_timestamp_mmss,
)
from ai_engine import BionicStudioClient, detect_bionic_server_url

SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".flv", ".wmv", ".m4v", ".ts", ".mts"}

# ==============================================================================
# 1. KATALOG LOKÁLNÍCH VISION MODELŮ (Qwen3-VL & CapRL-Video-4B)
# ==============================================================================

BACKEND_HF_LOCAL = "hf_local"
BACKEND_OPENAI_SERVER = "openai_server"

PROMPT_MODE_AI_EDITING = "ai_editing"
PROMPT_MODE_CAPRL_OFFICIAL = "caprl_official"
PROMPT_MODE_BROLL_FAST = "broll_fast"

VISION_MODEL_CATALOG: Dict[str, Dict[str, str]] = {
    "CapRL-Video-4B (internlm/CapRL-Video-4B — Doporučeno pro hustý timestamp popis)": {
        "repo_id": "internlm/CapRL-Video-4B",
        "family": "caprl",
        "vram_hint": "~9 GB (BF16) / ~4.5 GB (4-bit)",
    },
    "Qwen3-VL-4B-Instruct (Qwen/Qwen3-VL-4B-Instruct — Rychlý, výborná čeština & OCR)": {
        "repo_id": "Qwen/Qwen3-VL-4B-Instruct",
        "family": "qwen3_vl",
        "vram_hint": "~9 GB (BF16) / ~4.5 GB (4-bit)",
    },
    "Qwen3-VL-8B-Instruct (Qwen/Qwen3-VL-8B-Instruct — Nejvyšší vizuální detail, 4-bit/BF16)": {
        "repo_id": "Qwen/Qwen3-VL-8B-Instruct",
        "family": "qwen3_vl",
        "vram_hint": "~16 GB (BF16) / ~7 GB (4-bit)",
    },
    "Qwen3-VL-2B-Instruct (Qwen/Qwen3-VL-2B-Instruct — Ultra rychlý pro velké složky)": {
        "repo_id": "Qwen/Qwen3-VL-2B-Instruct",
        "family": "qwen3_vl",
        "vram_hint": "~5 GB (BF16) / ~3 GB (4-bit)",
    },
    "CapRL-Qwen3VL-4B (internlm/CapRL-Qwen3VL-4B — Detailní popis scén & OCR)": {
        "repo_id": "internlm/CapRL-Qwen3VL-4B",
        "family": "caprl",
        "vram_hint": "~9 GB (BF16) / ~4.5 GB (4-bit)",
    },
}

# HF repo ID, která GUI posílá jako výchozí model. Pro OpenAI API server znamenají „vyber automaticky“.
_HF_ONLY_MODEL_IDS = {v["repo_id"] for v in VISION_MODEL_CATALOG.values()}

VISION_SERVER_MODEL_KEYWORDS = (
    "qwen3-vl",
    "qwen3_vl",
    "qwen2.5-vl",
    "qwen2-vl",
    "caprl",
    "-vl",
    "_vl",
    "vision",
    "internvl",
    "llava",
    "minicpm-v",
    "gemma-3",
    "gemma-4",
    "pixtral",
)


def resolve_vision_model_id(selection: str) -> str:
    """Převede popisek z GUI dropdownu nebo vlastní HF ID / lokální cestu na čisté ID modelu."""
    clean = (selection or "").strip()
    if clean in VISION_MODEL_CATALOG:
        return VISION_MODEL_CATALOG[clean]["repo_id"]
    return clean or "internlm/CapRL-Video-4B"


_DEPS_LOCK = threading.RLock()
_DEPS_CACHE: Optional[Dict[str, Any]] = None


def check_local_vlm_dependencies(force_refresh: bool = False) -> Dict[str, Any]:
    """
    Zkontroluje, zda jsou v aktuálním Python prostředí nainstalované knihovny
    pro přímý lokální běh HuggingFace Qwen3-VL / CapRL-Video-4B (torch, transformers, accelerate).

    Výsledek se cachuje a celé ověření běží pod zámkem: import PyTorch / Transformers / bitsandbytes
    trvá na Windows několik sekund a souběžný první import ze dvou vláken (ověření stavu při startu
    aplikace + kliknutí na „Spustit“) končil chybami typu „partially initialized module 'torch'“.
    """
    global _DEPS_CACHE
    with _DEPS_LOCK:
        if _DEPS_CACHE is not None and not force_refresh:
            return dict(_DEPS_CACHE)
        info = _check_local_vlm_dependencies_uncached()
        _DEPS_CACHE = dict(info)
        return info


def _check_local_vlm_dependencies_uncached() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "ready": False,
        "torch_ok": False,
        "torch_version": None,
        "cuda_available": False,
        "gpu_name": None,
        "vram_gb": None,
        "transformers_ok": False,
        "transformers_version": None,
        "qwen3_vl_supported": False,
        "accelerate_ok": False,
        "bitsandbytes_ok": False,
        "missing": [],
        "status_text": "",
    }

    try:
        import torch
        info["torch_ok"] = True
        info["torch_version"] = getattr(torch, "__version__", "unknown")
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            try:
                info["gpu_name"] = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                info["vram_gb"] = round(props.total_memory / (1024 ** 3), 1)
            except Exception:
                pass
    except Exception:
        info["missing"].append("torch")

    try:
        import transformers
        info["transformers_ok"] = True
        info["transformers_version"] = getattr(transformers, "__version__", "unknown")
        has_cls = (
            hasattr(transformers, "Qwen3VLForConditionalGeneration")
            or hasattr(transformers, "AutoModelForImageTextToText")
        )
        info["qwen3_vl_supported"] = has_cls
    except Exception:
        info["missing"].append("transformers>=4.57.0")

    try:
        import accelerate  # noqa: F401
        info["accelerate_ok"] = True
    except Exception:
        info["missing"].append("accelerate")

    try:
        import bitsandbytes  # noqa: F401
        info["bitsandbytes_ok"] = True
    except Exception:
        pass

    info["ready"] = bool(info["torch_ok"] and info["transformers_ok"] and info["qwen3_vl_supported"])

    if info["ready"]:
        if info["cuda_available"]:
            gpu = info["gpu_name"] or "NVIDIA CUDA GPU"
            vram = f" ({info['vram_gb']} GB)" if info["vram_gb"] else ""
            q4 = " • 4-bit OK" if info["bitsandbytes_ok"] else ""
            info["status_text"] = (
                f"🟢 Lokální GPU ready: {gpu}{vram} | PyTorch {info['torch_version']} | "
                f"Transformers {info['transformers_version']}{q4}"
            )
        else:
            info["status_text"] = (
                f"🟡 Lokální CPU režim (CUDA neaktivní) | PyTorch {info['torch_version']} | "
                f"Transformers {info['transformers_version']}"
            )
    else:
        miss_str = ", ".join(info["missing"]) if info["missing"] else "transformers>=4.57.0"
        info["status_text"] = (
            f"🔴 Chybí balíčky pro přímý PyTorch GPU režim ({miss_str}). "
            f"Spusťte 'setup_vision_ai.bat' NEBO přepněte na Lokální API Server (Bionic/LM Studio)."
        )

    return info


# ==============================================================================
# 2. ČASOVÉ POMOCNÍKY & PROMPTY PRO AI VIDEO EDITING / CapRL-Video-4B / Qwen3-VL
# ==============================================================================

def format_tc_mmss(seconds: float) -> str:
    """Formátuje čas jako MM:SS nebo HH:MM:SS (celé sekundy pro přehledné vizuální logy)."""
    total_s = max(0, int(round(float(seconds))))
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def format_smpte_tc(seconds: float, fps: float = 30.0) -> str:
    """Formátuje čas jako SMPTE Timecode HH:MM:SS:FF pro DaVinci Resolve EDL markery."""
    safe_fps = max(1, int(round(fps or 30.0)))
    total_frames = max(0, int(round(float(seconds) * safe_fps)))
    ff = total_frames % safe_fps
    total_s = total_frames // safe_fps
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    return f"{h:02d}:{m:02d}:{s:02d}:{ff:02d}"


def build_visual_analysis_prompt(
    prompt_mode: str = PROMPT_MODE_AI_EDITING,
    output_language: str = "cs",
    window_start_sec: float = 0.0,
    window_end_sec: float = 0.0,
    total_duration_sec: float = 0.0,
    custom_focus: str = "",
    previous_context: str = "",
    scene_cuts_in_window: Optional[List[float]] = None,
) -> str:
    """
    Sestaví optimalizovaný prompt pro Qwen3-VL a CapRL-Video-4B:
    - `caprl_official`: oficiální CapRL++ dense captioning prompt (maximální temporal reward)
    - `ai_editing`: podrobný střihový log (objekty, osoby, akce, typ záběru, kamera, OCR, B-roll kvalita)
    - `broll_fast`: rychlý kompaktní index pro třídění velkých složek záběrů
    """
    lang_code = (output_language or "cs").lower().strip()
    is_czech = lang_code.startswith("cs") or "češt" in lang_code
    is_slovak = lang_code.startswith("sk") or "sloven" in lang_code

    win_range = f"[{format_tc_mmss(window_start_sec)} - {format_tc_mmss(window_end_sec)}]"
    total_str = format_tc_mmss(total_duration_sec) if total_duration_sec > 0 else format_tc_mmss(window_end_sec)

    cuts_note = ""
    if scene_cuts_in_window:
        cuts_tc = ", ".join(format_tc_mmss(c) for c in scene_cuts_in_window[:15])
        if is_czech:
            cuts_note = f"\nDetekované střihy kamery v tomto úseku: {cuts_tc}."
        else:
            cuts_note = f"\nDetected camera scene cuts in this segment: {cuts_tc}."

    prev_note = ""
    if previous_context.strip():
        snippet = previous_context.strip()[-320:]
        if is_czech:
            prev_note = f"\nNavazuje na předchozí děj: {snippet}"
        else:
            prev_note = f"\nContinuing directly after: {snippet}"

    focus_note = ""
    if custom_focus.strip():
        if is_czech:
            focus_note = f"\nZvláštní zaměření uživatele (všímej si prioritně): {custom_focus.strip()}"
        else:
            focus_note = f"\nSpecial user focus (prioritize noting): {custom_focus.strip()}"

    if prompt_mode == PROMPT_MODE_CAPRL_OFFICIAL:
        # Oficiální prompt z internlm/CapRL-Video-4B optimalizovaný na RLVR timestamp-format reward
        lang_req = (
            "\nWrite the entire description in natural, precise Czech."
            if is_czech
            else ("\nWrite the entire description in natural, precise Slovak." if is_slovak else "")
        )
        return (
            "You are a video captioner. Describe this video clip in strictly chronological order and in great detail.\n"
            f"This clip covers {win_range} of a {total_str} video.{cuts_note}{prev_note}{focus_note}\n\n"
            "Your description should cover:\n"
            "1. **Key Visuals:** Detailed appearance of main characters (clothing, colors, expressions, gender) and prominent objects.\n"
            "2. **Actions & Timestamps:** Specific movements, camera work, and interactions. "
            "**Crucially, anchor every distinct shot, action, event, and state change with exact timestamps using the format `[mm:ss - mm:ss]` (one event per line).**\n"
            "3. **Text / OCR & Screen Details:** Transcribe any visible on-screen text, signs, logos, or UI elements.\n"
            "4. **Setting & Lighting:** Describe the background environment, composition, and lighting.\n"
            f"Use absolute timestamps matching the video timeline {win_range}.{lang_req}\n\n"
            "Example Format:\n"
            f"[{format_tc_mmss(window_start_sec)} - {format_tc_mmss(min(window_end_sec, window_start_sec + 5))}] "
            "Medium shot of a person in a dark hoodie adjusting a microphone on a wooden desk under warm studio lighting."
        )

    if prompt_mode == PROMPT_MODE_BROLL_FAST:
        if is_czech:
            return (
                "Jsi asistent pro rychlé třídění B-roll záběrů do AI střihu videa.\n"
                f"Analyzuj tento úsek videa {win_range} (celková délka {total_str}).{cuts_note}{prev_note}{focus_note}\n\n"
                "Vypiš stručný, ale věcný chronologický seznam všech záběrů a vizuálních změn. "
                "Každý záznam dej na samostatný řádek přesně ve formátu:\n"
                "[MM:SS - MM:SS] (typ záběru / pohyb kamery) Co je přesně na obraze, kdo co dělá, hlavní objekty, případný text na obrazovce.\n"
                "Nevymýšlej si nic, co na snímcích není vidět. Používej časy z rozsahu " + win_range + "."
            )
        return (
            "You are a fast B-roll footage logger for AI video editing.\n"
            f"Analyze this video segment {win_range} (total duration {total_str}).{cuts_note}{prev_note}{focus_note}\n\n"
            "Output a concise, factual chronological list of every shot and visual event. "
            "Put each event on its own line using strictly this format:\n"
            "[MM:SS - MM:SS] (shot type / camera motion) Exact subjects, actions, prominent objects, and visible on-screen text.\n"
            "Never hallucinate unseen details. Anchor all timestamps strictly inside " + win_range + "."
        )

    # Výchozí režim: PROMPT_MODE_AI_EDITING (nejbohatší pro AI Video Editing)
    if is_czech:
        return (
            "Jsi elitní video logger a asistent střihače připravující podrobný vizuální podklad pro AI video editing.\n"
            f"Analyzuj přesně tento úsek videa {win_range} (celková délka videa {total_str}).{cuts_note}{prev_note}{focus_note}\n\n"
            "Popiš chronologicky a maximálně konkrétně vše, co se na videu vizuálně děje a nachází:\n"
            "1. **Osoby & objekty:** vzhled, oblečení, barvy, výrazy obličeje, rekvizity, produkty, pozadí.\n"
            "2. **Akce a změny v čase:** přesné pohyby, gesta, manipulace s předměty, vstupy/odchody ze záběru.\n"
            "3. **Kamera & kompozice:** typ záběru (detail / polocelok / celek / POV / screencast), pohyb kamery (statická / pan / tilt / zoom / z ruky), osvětlení a kvalita obrazu (např. rozmazání, přeexpozice).\n"
            "4. **Text na obrazovce (OCR):** přepiš viditelné nápisy, titulky, loga, grafy nebo rozhraní.\n"
            "5. **Střihová poznámka:** zmiň, zda jde o dobrý B-roll, mluvící hlavu, akční moment nebo přechod.\n\n"
            "STRIKTNÍ FORMÁT VÝSTUPU (jeden časový úsek na každý řádek):\n"
            "[MM:SS - MM:SS] Podrobný popis záběru a děje. | Záběr: <typ a kamera> | Objekty: <klíčové objekty> | OCR: <text nebo nic>\n"
            f"Používej výhradně časové značky v rozsahu {win_range}. Popisuj pouze to, co je skutečně vidět. Piš česky."
        )

    return (
        "You are an expert video logger creating a detailed visual edit sheet for an AI video editing pipeline.\n"
        f"Analyze this video segment {win_range} (total video duration {total_str}).{cuts_note}{prev_note}{focus_note}\n\n"
        "Describe chronologically and concretely everything visually present and happening:\n"
        "1. **Subjects & Objects:** appearance, clothing, colors, facial expressions, props, products, environment.\n"
        "2. **Actions & Events:** exact movements, gestures, interactions, entrances/exits, state changes.\n"
        "3. **Camera & Framing:** shot type (close-up / medium / wide / POV / screen recording), camera motion (static / pan / tilt / zoom / handheld), lighting, and visual issues (blur/shake).\n"
        "4. **On-Screen Text (OCR):** visible titles, signs, logos, charts, or UI elements.\n"
        "5. **Editing Utility:** B-roll / talking head / hero action / transition / unusable.\n\n"
        "STRICT OUTPUT FORMAT (one timestamped segment per line):\n"
        "[MM:SS - MM:SS] Detailed visual description of action and scene. | Shot: <framing & camera> | Objects: <key items> | OCR: <visible text or none>\n"
        f"Anchor all timestamps strictly within {win_range}. Only describe what is actually visible."
    )


# ==============================================================================
# 3. FFMPEG EXTRAKCE SNÍMKŮ & DETEKCE STŘIHŮ (NULOVÁ ZÁVISLOST NA DECORD/CV2)
# ==============================================================================

def detect_scene_cuts(
    video_path: str,
    threshold: float = 0.32,
    min_gap_sec: float = 0.8,
    cancel_event: Optional[threading.Event] = None,
) -> List[float]:
    """
    Rychle detekuje střihy / změny scény pomocí FFmpeg filtru `select='gt(scene,threshold)'`.
    Vrací seřazený seznam časů střihů v sekundách.
    """
    if cancel_event and cancel_event.is_set():
        return []

    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-hide_banner", "-i", video_path,
        "-an",
        "-vf", f"select='gt(scene,{threshold:.2f})',showinfo",
        "-vsync", "vfr",
        "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
            timeout=180,
        )
        raw_times = [float(m) for m in re.findall(r"pts_time:\s*(\d+(?:\.\d+)?)", proc.stderr or "")]
        cuts: List[float] = []
        for t in sorted(raw_times):
            if t < 0.25:
                continue
            if not cuts or (t - cuts[-1]) >= min_gap_sec:
                cuts.append(round(t, 2))
        return cuts
    except Exception:
        return []


def extract_video_frames_for_window(
    video_path: str,
    start_sec: float,
    end_sec: float,
    sample_fps: float = 1.0,
    max_side: int = 560,
    max_frames: int = 48,
) -> Tuple[List[Tuple[float, Image.Image]], float]:
    """
    Pomocí FFmpegu vyextrahuje snímky z časového okna [start_sec, end_sec] do paměti jako PIL RGB obrázky.
    Vrací ([(abs_timestamp_sec, PIL.Image), ...], effective_fps).
    """
    start_sec = max(0.0, float(start_sec))
    end_sec = max(start_sec + 0.2, float(end_sec))
    window_dur = end_sec - start_sec
    eff_fps = max(0.2, min(4.0, float(sample_fps)))

    # Pokud by okno vygenerovalo více snímků než max_frames, dynamicky snížíme FPS
    if window_dur * eff_fps > max_frames:
        eff_fps = max(0.15, (max_frames - 0.5) / window_dur)

    ffmpeg = get_ffmpeg_exe()
    tmp_dir = tempfile.mkdtemp(prefix="bionic_vlm_frames_")
    try:
        pre_args, post_args = build_accurate_seek_args(
            video_path, trim_start_sec=start_sec, trim_end_sec=end_sec, for_subtitle_filter=True
        )
        out_pattern = os.path.join(tmp_dir, "frame_%05d.jpg")
        vf = (
            f"fps={eff_fps:.4f},"
            f"scale='min({max_side},iw)':'min({max_side},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2"
        )
        cmd = (
            [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
            + pre_args
            + ["-i", video_path]
            + post_args
            + ["-an", "-vf", vf, "-q:v", "3", out_pattern]
        )
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
            timeout=180,
        )
        files = sorted(f for f in os.listdir(tmp_dir) if f.endswith(".jpg"))
        if not files:
            # Záloha pro extrémně krátké klipy (< 1/fps s) nebo okno za koncem streamu:
            # FFmpeg 7 v takovém případě skončí chybou "Nothing was written" (-22), proto
            # chybu nevyhazujeme hned, ale zkusíme vytáhnout alespoň 1 snímek ze začátku okna / videa.
            single_path = os.path.join(tmp_dir, "frame_00001.jpg")
            scale_vf = (
                f"scale='min({max_side},iw)':'min({max_side},ih)':"
                "force_original_aspect_ratio=decrease:force_divisible_by=2"
            )
            for seek_args in (pre_args, []):
                cmd_single = (
                    [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
                    + seek_args
                    + ["-i", video_path]
                    + ["-an", "-frames:v", "1", "-vf", scale_vf, "-q:v", "3", single_path]
                )
                try:
                    subprocess.run(
                        cmd_single,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        creationflags=CREATE_NO_WINDOW,
                        timeout=60,
                    )
                except Exception:
                    pass
                files = sorted(f for f in os.listdir(tmp_dir) if f.endswith(".jpg"))
                if files:
                    break

        if not files:
            err_tail = (proc.stderr or "").strip()[-300:]
            raise RuntimeError(
                f"FFmpeg nedokázal z videa vytáhnout žádný snímek v úseku "
                f"[{format_tc_mmss(start_sec)} - {format_tc_mmss(end_sec)}]."
                + (f"\nDetail: {err_tail}" if err_tail else "")
            )

        if len(files) > max_frames:
            # Rovnoměrný výběr se zachováním prvního i posledního snímku
            step = (len(files) - 1) / max(1, max_frames - 1)
            keep_idx = sorted({int(round(i * step)) for i in range(max_frames)})
            files = [files[i] for i in keep_idx]

        frames_out: List[Tuple[float, Image.Image]] = []
        n = len(files)
        for i, fname in enumerate(files):
            fp = os.path.join(tmp_dir, fname)
            with Image.open(fp) as im:
                rgb_img = im.convert("RGB")
            if n == 1:
                ts = start_sec
            else:
                ts = min(end_sec, start_sec + (i / eff_fps))
            frames_out.append((round(ts, 2), rgb_img))

        actual_fps = (n / window_dur) if window_dur > 0 and n > 1 else eff_fps
        return frames_out, actual_fps
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _pil_to_jpeg_base64(img: Image.Image, quality: int = 82) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ==============================================================================
# 4. PARSOVÁNÍ A NORMALIZACE TIMESTAMPŮ Z VÝSTUPU VLM (CapRL-Video-4B & Qwen3-VL)
# ==============================================================================

# Podporuje:
#   [00:00 - 00:05], [00:00-00:05], [00:00 – 00:05], [00:00 -> 00:05], [00:01:05 - 00:01:12]
#   [00:06] (bodový timestamp z CapRL-Video-4B!)
#   00:00 - 00:05: (bez hranatých závorek na začátku řádku)
_TS_TOKEN = r"\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{1,3})?"
_BRACKET_TS_RE = re.compile(
    rf"\[({_TS_TOKEN})(?:\s*(?:-|–|—|->|-->|to)\s*({_TS_TOKEN}))?\]",
    flags=re.IGNORECASE,
)
_LINE_START_BARE_TS_RE = re.compile(
    rf"^(?:[-*•]\s*)?(?:\*\*)?({_TS_TOKEN})\s*(?:-|–|—|->|-->)\s*({_TS_TOKEN})(?:\*\*)?\s*[:\-–—]?\s*(.+)$",
    flags=re.IGNORECASE,
)


def _extract_structured_fields(description: str) -> Dict[str, Any]:
    """
    Vytáhne volitelná strukturovaná pole `| Záběr: ... | Objekty: ... | OCR: ...`
    nebo `| Shot: ... | Objects: ... | OCR: ...` pro strojové zpracování v JSONu.
    """
    clean_desc = description.strip()
    shot_info = ""
    objects: List[str] = []
    ocr_text = ""

    parts = [p.strip() for p in clean_desc.split("|")]
    main_text = parts[0] if parts else clean_desc

    for extra in parts[1:]:
        m_shot = re.match(r"^(?:záběr|zaber|shot|kamera|camera)\s*:\s*(.+)$", extra, flags=re.IGNORECASE)
        m_obj = re.match(r"^(?:objekty|objects|items|předměty)\s*:\s*(.+)$", extra, flags=re.IGNORECASE)
        m_ocr = re.match(r"^(?:ocr|text|nápisy)\s*:\s*(.+)$", extra, flags=re.IGNORECASE)
        if m_shot:
            shot_info = m_shot.group(1).strip()
        elif m_obj:
            raw_objs = m_obj.group(1).strip()
            if raw_objs.lower() not in {"nic", "none", "n/a", "-", "žádné"}:
                objects = [o.strip() for o in re.split(r"[,;]", raw_objs) if o.strip()]
        elif m_ocr:
            raw_ocr = m_ocr.group(1).strip()
            if raw_ocr.lower() not in {"nic", "none", "n/a", "-", "žádný", "žádné"}:
                ocr_text = raw_ocr
        else:
            main_text = (main_text + " " + extra).strip()

    # Vyčistit případný markdown bold kolem hlavního textu
    main_text = re.sub(r"\*\*([^*]+)\*\*", r"\1", main_text).strip()
    main_text = re.sub(r"^[:\-–—\s]+", "", main_text).strip()

    return {
        "description": main_text,
        "shot": shot_info,
        "objects": objects,
        "ocr": ocr_text,
    }


def parse_timestamped_visual_events(
    raw_text: str,
    window_start_sec: float = 0.0,
    window_end_sec: float = 0.0,
    total_duration_sec: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Vyparsuje chronologické události s časovými značkami z odpovědi Qwen3-VL / CapRL-Video-4B:
    - Zvládá řádkový výstup (`[00:00 - 00:05] ...`), holé časové rozsahy (`00:00 - 00:05: ...`)
      i CapRL inline formát více `[mm:ss]` tagů uvnitř jednoho odstavce!
    - Automaticky rozpozná, zda model vrátil lokální časy okna (`00:00..00:45`) pro okno
      začínající později (např. `01:00..01:45`), a přesně je přepočte na globální čas videa.
    """
    cleaned = BionicStudioClient.clean_llm_reply(raw_text or "")
    cleaned = re.sub(r"```[a-zA-Z]*\n?", "", cleaned).replace("```", "").strip()
    if not cleaned:
        return []

    raw_events: List[Dict[str, Any]] = []

    # 1. Zkusit parsovat řádek po řádku a podporovat i inline [mm:ss] tokeny v rámci jednoho odstavce
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        matches = list(_BRACKET_TS_RE.finditer(line))
        if matches:
            for idx, m in enumerate(matches):
                s_val = parse_time_input(m.group(1))
                e_val = parse_time_input(m.group(2)) if m.group(2) else None
                if s_val is None:
                    continue
                seg_start = m.end()
                seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(line)
                body = line[seg_start:seg_end].strip()
                # Odstranit úvodní markdown / dvojtečky / odrážky
                body = re.sub(r"^\*\*\s*", "", body)
                body = re.sub(r"^[:\-–—\s]+", "", body).strip()
                if not body:
                    continue
                raw_events.append({
                    "start_sec": float(s_val),
                    "end_sec": float(e_val) if (e_val is not None and e_val >= s_val) else None,
                    "raw_body": body,
                })
            continue

        m_bare = _LINE_START_BARE_TS_RE.match(line)
        if m_bare:
            s_val = parse_time_input(m_bare.group(1))
            e_val = parse_time_input(m_bare.group(2))
            body = m_bare.group(3).strip()
            if s_val is not None and body:
                raw_events.append({
                    "start_sec": float(s_val),
                    "end_sec": float(e_val) if (e_val is not None and e_val >= s_val) else None,
                    "raw_body": body,
                })
            continue

        # Pokračovací řádek předchozí události (pokud to není obecný úvodní komentář)
        if raw_events and not line.lower().startswith(("here is", "tady je", "níže je", "note:", "poznámka:")):
            raw_events[-1]["raw_body"] = (raw_events[-1]["raw_body"] + " " + line).strip()

    # Fallback: pokud model nevypsal žádné časové značky, přiřadit celé okno jako 1 událost
    if not raw_events:
        fields = _extract_structured_fields(cleaned)
        s_sec = max(0.0, float(window_start_sec))
        e_sec = max(s_sec + 0.5, float(window_end_sec or total_duration_sec or (s_sec + 5.0)))
        if total_duration_sec and total_duration_sec > 0:
            e_sec = min(float(total_duration_sec), e_sec)
        return [{
            "start_sec": round(s_sec, 2),
            "end_sec": round(e_sec, 2),
            "start_tc": format_tc_mmss(s_sec),
            "end_tc": format_tc_mmss(e_sec),
            "description": fields["description"],
            "shot": fields["shot"],
            "objects": fields["objects"],
            "ocr": fields["ocr"],
        }]

    # 2. Detekovat, zda model použil lokální časy okna (0..window_dur) místo absolutních (window_start..window_end)
    window_dur = max(1.0, float(window_end_sec - window_start_sec)) if window_end_sec > window_start_sec else 60.0
    needs_offset = False
    if window_start_sec >= 4.0:
        starts = [ev["start_sec"] for ev in raw_events]
        local_like = sum(1 for s in starts if s < window_start_sec - 2.0 and s <= window_dur + 4.0)
        if local_like >= max(1, int(len(starts) * 0.6)):
            needs_offset = True

    max_cap = float(total_duration_sec) if (total_duration_sec and total_duration_sec > 0) else (
        float(window_end_sec) if window_end_sec > 0 else 10**9
    )

    normalized: List[Dict[str, Any]] = []
    for i, ev in enumerate(raw_events):
        s_sec = ev["start_sec"] + (window_start_sec if needs_offset else 0.0)
        e_raw = ev["end_sec"]
        if e_raw is not None:
            e_sec = e_raw + (window_start_sec if needs_offset else 0.0)
        else:
            # Bodový timestamp [00:06] -> odvodit konec ze začátku další události nebo konce okna
            if i + 1 < len(raw_events):
                nxt_s = raw_events[i + 1]["start_sec"] + (window_start_sec if needs_offset else 0.0)
                e_sec = nxt_s if nxt_s > s_sec else (s_sec + 2.0)
            else:
                e_sec = window_end_sec if window_end_sec > s_sec else (s_sec + 3.0)

        s_sec = max(0.0, min(max_cap, s_sec))
        e_sec = max(s_sec + 0.5, min(max_cap, e_sec)) if max_cap > s_sec + 0.5 else max(s_sec, max_cap)

        fields = _extract_structured_fields(ev["raw_body"])
        if not fields["description"]:
            continue

        normalized.append({
            "start_sec": round(s_sec, 2),
            "end_sec": round(e_sec, 2),
            "start_tc": format_tc_mmss(s_sec),
            "end_tc": format_tc_mmss(e_sec),
            "description": fields["description"],
            "shot": fields["shot"],
            "objects": fields["objects"],
            "ocr": fields["ocr"],
        })

    normalized.sort(key=lambda x: (x["start_sec"], x["end_sec"]))
    return normalized


def deduplicate_window_events(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Odstraní případné duplicitní události vzniklé v 2–3s překryvu mezi po sobě jdoucími okny."""
    if len(events) <= 1:
        return events
    ordered = sorted(events, key=lambda x: (x["start_sec"], x["end_sec"]))
    deduped: List[Dict[str, Any]] = []
    for ev in ordered:
        if deduped:
            prev = deduped[-1]
            same_time = abs(ev["start_sec"] - prev["start_sec"]) <= 1.5 and abs(ev["end_sec"] - prev["end_sec"]) <= 2.0
            if same_time and ev["description"].lower() == prev["description"].lower():
                continue
        deduped.append(ev)
    return deduped


def merge_visual_and_audio_timeline(
    visual_events: List[Dict[str, Any]],
    audio_segments: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Spojí vizuální události (`[VISUAL]`) a Whisper zvukový přepis (`[AUDIO]`) do jedné
    chronologické multimodální časové osy připravené přímo pro AI video editing.
    """
    merged: List[Dict[str, Any]] = []
    for ev in visual_events:
        merged.append({
            "type": "visual",
            "start_sec": float(ev["start_sec"]),
            "end_sec": float(ev["end_sec"]),
            "start_tc": ev.get("start_tc") or format_tc_mmss(ev["start_sec"]),
            "end_tc": ev.get("end_tc") or format_tc_mmss(ev["end_sec"]),
            "text": ev["description"],
            "shot": ev.get("shot", ""),
            "objects": ev.get("objects", []),
            "ocr": ev.get("ocr", ""),
        })
    for seg in audio_segments:
        txt = (seg.get("text") or "").strip()
        if not txt:
            continue
        s = float(seg.get("start", 0.0))
        e = float(seg.get("end", s + 0.5))
        merged.append({
            "type": "audio",
            "start_sec": round(s, 2),
            "end_sec": round(e, 2),
            "start_tc": format_tc_mmss(s),
            "end_tc": format_tc_mmss(e),
            "text": txt,
        })
    merged.sort(key=lambda x: (x["start_sec"], 0 if x["type"] == "visual" else 1))
    return merged


# ==============================================================================
# 5. LOKÁLNÍ INFERENCE BACKENDY (1. OpenAI Vision API Server, 2. PyTorch HF GPU)
# ==============================================================================

class OpenAIVisionServerBackend:
    """
    Lokální Vision backend pro OpenAI-kompatibilní servery:
    - Bionic Studio / LM Studio (např. Qwen3-VL-4B-Instruct-GGUF, Qwen3-VL-8B-Instruct-GGUF)
    - vLLM (`vllm serve internlm/CapRL-Video-4B` nebo `Qwen/Qwen3-VL-4B-Instruct`)
    - Ollama (`http://localhost:11434/v1` s `qwen3-vl`) / llama.cpp `llama-server`
    Funguje ihned v základním `.venv` bez nutnosti instalovat PyTorch!
    """

    def __init__(self, base_url: Optional[str] = None, api_key: str = "lm-studio"):
        self.base_url = (base_url or detect_bionic_server_url()).rstrip("/")
        self.api_key = api_key
        self.last_models: List[str] = []
        self.last_loop_stopped = False

    def check_connection(self) -> Tuple[bool, str, List[str]]:
        if requests is None:
            return False, "Chybí knihovna 'requests'.", []

        candidates = [self.base_url]
        for fb in ("http://localhost:1235/v1", "http://localhost:1234/v1", "http://localhost:8000/v1", "http://localhost:11434/v1"):
            if fb not in candidates:
                candidates.append(fb)

        for url in candidates:
            try:
                resp = requests.get(
                    f"{url}/models",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    timeout=3,
                )
                if resp.status_code == 200:
                    self.base_url = url
                    data = resp.json()
                    models = [m.get("id", "unknown") for m in data.get("data", [])]
                    # Filtrovat zjevně ne-LLM / audio / embedding modely
                    filtered = [
                        m for m in models
                        if not any(kw in m.lower() for kw in ("whisper", "embed", "nomic", "rerank", "tts"))
                    ]
                    self.last_models = filtered or models
                    vl_models = [m for m in self.last_models if any(k in m.lower() for k in VISION_SERVER_MODEL_KEYWORDS)]
                    best = vl_models[0] if vl_models else (self.last_models[0] if self.last_models else "unknown")
                    return True, f"Připojeno na {url} (Vision model: {best})", self.last_models
            except Exception:
                continue

        self.last_models = []
        return False, f"Lokální Vision API server na {self.base_url} neběží.", []

    def choose_vision_model(self, preferred_model: Optional[str] = None) -> str:
        pref = (preferred_model or "").strip()
        if pref and not pref.startswith("Auto"):
            if pref in self.last_models:
                return pref
            if not self.last_models and pref not in _HF_ONLY_MODEL_IDS:
                return pref
        for m in self.last_models:
            low = m.lower()
            if "caprl" in low or "qwen3-vl" in low or "qwen3_vl" in low:
                return m
        for m in self.last_models:
            if any(k in m.lower() for k in VISION_SERVER_MODEL_KEYWORDS):
                return m
        return self.last_models[0] if self.last_models else (pref or "qwen3-vl-4b-instruct")

    def describe_window(
        self,
        frames: List[Tuple[float, Image.Image]],
        prompt: str,
        model_id: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1600,
        timeout: int = 600,
        window_end_sec: Optional[float] = None,
        window_duration_sec: Optional[float] = None,
    ) -> Tuple[str, str]:
        self.last_loop_stopped = False
        if requests is None:
            raise RuntimeError("Chybí knihovna 'requests' pro komunikaci s lokálním Vision serverem.")

        if not self.last_models:
            ok, msg, _ = self.check_connection()
            if not ok:
                raise RuntimeError(f"Nelze se připojit k lokálnímu Vision serveru: {msg}")

        chosen_model = self.choose_vision_model(model_id)
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        cur_frames = list(frames)
        while True:
            # Sestavit interleaved [časový popisek] + [JPEG snímek] pro přesnou časovou orientaci v OpenAI Vision API
            content: List[Dict[str, Any]] = []
            for ts_sec, pil_img in cur_frames:
                b64 = _pil_to_jpeg_base64(pil_img, quality=80)
                content.append({"type": "text", "text": f"Frame [{format_tc_mmss(ts_sec)}]:"})
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                })
            content.append({"type": "text", "text": prompt})

            payload_full: Dict[str, Any] = {
                "model": chosen_model,
                "messages": [{"role": "user", "content": content}],
                "temperature": temperature,
                "top_p": 0.9,
                "max_tokens": max_tokens,
                "stream": True,
                "chat_template_kwargs": {"enable_thinking": False},
                "reasoning_effort": "none",
            }
            payload_std: Dict[str, Any] = {
                "model": chosen_model,
                "messages": [{"role": "user", "content": content}],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
            }

            try:
                # Streamování: odpověď čteme průběžně a při zacyklení modelu spojení ukončíme
                resp = requests.post(url, json=payload_full, headers=headers, timeout=timeout, stream=True)
                if resp.status_code in (400, 422):
                    resp = requests.post(url, json=payload_std, headers=headers, timeout=timeout, stream=True)
            except Exception as c_err:
                if "timeout" in type(c_err).__name__.lower():
                    raise RuntimeError(
                        f"Lokální Vision server ({self.base_url}) neodpověděl do {timeout} s. "
                        "Zkuste menší 'Max rozlišení' / kratší okno, nebo zkontrolujte, že model v Bionic/LM Studiu běží na GPU."
                    ) from c_err
                raise RuntimeError(
                    f"Spojení s lokálním Vision serverem ({self.base_url}) selhalo: {c_err}\n"
                    "👉 Spusťte v Bionic Studiu / LM Studiu lokální server (Developer → Start Server) a načtěte Vision model."
                ) from c_err

            if resp.status_code == 200:
                break

            err_text = (resp.text or "")[:600]
            err_low = err_text.lower()

            # Příliš mnoho snímků pro kontext GGUF modelu (výchozí LM Studio kontext je jen 4096 tokenů)
            context_overflow = any(
                tok in err_low
                for tok in ("context", "n_ctx", "too many tokens", "token limit", "exceeds", "too long", "maximum")
            )
            if resp.status_code in (400, 413, 422, 500) and context_overflow and len(cur_frames) > 4:
                target_n = max(4, len(cur_frames) // 2)
                keep_idx = sorted({round(i * (len(cur_frames) - 1) / (target_n - 1)) for i in range(target_n)})
                cur_frames = [cur_frames[i] for i in keep_idx]
                continue

            if any(tok in err_low for tok in ("image", "vision", "mmproj", "multimodal", "image_url")):
                raise RuntimeError(
                    f"Model '{chosen_model}' na lokálním serveru nepodporuje obrázky (HTTP {resp.status_code}).\n"
                    "👉 V Bionic Studiu / LM Studiu načtěte Vision model, např. 'Qwen3-VL-4B-Instruct' (GGUF včetně mmproj), "
                    "a vyberte ho v poli 'Vision Model'.\n\n"
                    f"Detail: {err_text}"
                )
            if context_overflow:
                raise RuntimeError(
                    f"Vstup se nevešel do kontextu modelu '{chosen_model}' (HTTP {resp.status_code}).\n"
                    "👉 V Bionic Studiu / LM Studiu zvyšte 'Context Length' modelu alespoň na 16384, "
                    "nebo zvolte nižší FPS / rozlišení.\n\n"
                    f"Detail: {err_text}"
                )
            raise RuntimeError(f"Lokální Vision server vrátil chybu HTTP {resp.status_code}: {err_text}")

        raw_reply, loop_hit = self._read_reply(resp, window_end_sec, window_duration_sec)
        if loop_hit:
            raw_reply = collapse_generation_repetitions(raw_reply)
        self.last_loop_stopped = loop_hit
        return BionicStudioClient.clean_llm_reply(raw_reply), chosen_model

    def _read_reply(
        self,
        resp: Any,
        window_end_sec: Optional[float] = None,
        window_duration_sec: Optional[float] = None,
    ) -> Tuple[str, bool]:
        """Přečte odpověď serveru: SSE stream (s hlídáním smyček) nebo klasický JSON."""
        headers = getattr(resp, "headers", None) or {}
        ctype = str(headers.get("Content-Type") or headers.get("content-type") or "").lower()

        if "event-stream" in ctype and hasattr(resp, "iter_lines"):
            parts: List[str] = []
            total_len = 0
            last_check = 0
            loop_hit = False
            try:
                for raw_line in resp.iter_lines(decode_unicode=False):
                    if not raw_line:
                        continue
                    line = raw_line.decode("utf-8", "replace") if isinstance(raw_line, bytes) else str(raw_line)
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except ValueError:
                        continue
                    if isinstance(obj, dict) and obj.get("error"):
                        raise RuntimeError(f"Lokální Vision server vrátil chybu: {obj.get('error')}")
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or choices[0].get("message") or {}
                    piece = delta.get("content") or ""
                    if isinstance(piece, list):
                        piece = "".join(p.get("text", "") for p in piece if isinstance(p, dict))
                    if not piece:
                        continue
                    parts.append(piece)
                    total_len += len(piece)
                    if total_len - last_check >= 160:
                        last_check = total_len
                        if detect_generation_loop(
                            "".join(parts),
                            window_end_sec=window_end_sec,
                            window_duration_sec=window_duration_sec,
                        ):
                            loop_hit = True
                            break
            finally:
                try:
                    resp.close()  # ukončí generování na serveru (LM Studio / llama.cpp zastaví úlohu)
                except Exception:
                    pass
            text = "".join(parts)
            if not text.strip():
                raise RuntimeError("Lokální Vision server vrátil prázdnou odpověď.")
            return text, loop_hit

        try:
            data = resp.json()
        except ValueError as json_err:
            raise RuntimeError(f"Lokální Vision server vrátil neplatnou odpověď: {(resp.text or '')[:300]}") from json_err
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("Lokální Vision server vrátil prázdnou odpověď.")
        raw_reply = (choices[0].get("message") or {}).get("content", "") or ""
        if isinstance(raw_reply, list):
            raw_reply = "".join(
                part.get("text", "") for part in raw_reply if isinstance(part, dict)
            )
        return raw_reply, False


def _parse_version_tuple(version_str: str) -> Tuple[int, ...]:
    """Bezpečně vytáhne numerickou verzi (např. '5.24.1' -> (5, 24, 1))."""
    nums = re.findall(r"\d+", str(version_str or ""))
    return tuple(int(n) for n in nums[:3]) if nums else (0, 0, 0)


def _is_cuda_oom_error(exc: BaseException) -> bool:
    """Rozpozná CUDA / GPU Out-Of-Memory výjimku (torch.OutOfMemoryError i RuntimeError)."""
    cls_name = type(exc).__name__.lower()
    if "outofmemory" in cls_name:
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "cuda out of memory",
            "out of memory",
            "cublas_status_alloc_failed",
            "cuda error: out of memory",
        )
    )


@contextlib.contextmanager
def _disable_transformers_allocator_warmup():
    """
    Dočasně vypne `caching_allocator_warmup` v HuggingFace `transformers` (>=4.50 / 5.x).
    Warmup se před načtením první vrstvy pokouší alokovat JEDEN obří souvislý blok VRAM
    (např. 5–10+ GiB přes `torch.empty`), což na Windows (WDDM) při fragmentaci od DWM/prohlížeče
    selhává s `CUDA out of memory` i když je 14+ GiB volných (a PyTorch má alokováno 0 bajtů),
    a v transformers 5.x navíc může padat i při 4-bit bitsandbytes načítání.
    Vypnutí warmup nijak nemění výsledky modelu — váhy se načtou čistě po jednotlivých tenzorech.
    """
    def _noop_warmup(*args, **kwargs):
        return None

    for mod_name in ("transformers.modeling_utils", "transformers.core_model_loading"):
        try:
            __import__(mod_name)
        except Exception:
            pass

    patched: List[Tuple[Any, str, Any]] = []
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if mod_name != "transformers" and not mod_name.startswith("transformers."):
            continue
        for attr in ("caching_allocator_warmup", "_caching_allocator_warmup"):
            orig = getattr(mod, attr, None)
            if callable(orig):
                try:
                    setattr(mod, attr, _noop_warmup)
                    patched.append((mod, attr, orig))
                except Exception:
                    pass
    try:
        yield
    finally:
        for mod, attr, orig in patched:
            try:
                setattr(mod, attr, orig)
            except Exception:
                pass


# ------------------------------------------------------------------------------
# Detekce „zacyklení“ generování (degenerate repetition loops)
# ------------------------------------------------------------------------------
# Qwen3-VL / CapRL při (téměř) greedy dekódování občas skončí ve smyčce a donekonečna opakuje
# stejnou nebo skoro stejnou větu („V horní části je vidět … V pravé části je vidět …“) až do
# limitu `max_new_tokens`. Užitečný popis přitom skončil po pár stovkách tokenů — zbytek je čistě
# promrhaný čas (na CPU i desítky minut na jedno okno). Detektor smyčku pozná a generování ukončí.

_ANY_TS_RE = re.compile(
    rf"\[?\s*({_TS_TOKEN})(?:\s*(?:-|–|—|->|-->|to)\s*({_TS_TOKEN}))?\s*\]?",
    flags=re.IGNORECASE,
)
_FIELD_PREFIX_RE = re.compile(
    r"^(?:záběr|zaber|shot|kamera|camera|objekty|objects|items|předměty|ocr|text|nápisy)\s*:",
    flags=re.IGNORECASE,
)


def _normalize_loop_sentence(sentence: str) -> str:
    txt = _ANY_TS_RE.sub(" ", sentence or "")
    txt = re.sub(r"[*_`#>•]+", " ", txt)
    txt = re.sub(r"^[\s:\-–—]+", "", txt)
    return re.sub(r"\s+", " ", txt).strip().lower()


def _split_loop_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?…])\s+|\n+|\s*\|\s*", text or "")
    out: List[str] = []
    for p in parts:
        norm = _normalize_loop_sentence(p)
        if len(norm) >= 18 and not _FIELD_PREFIX_RE.match(norm):
            out.append(norm)
    return out


def _near_duplicate(a: str, b: str, threshold: float = 0.84) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > max(len(a), len(b)) * 0.35:
        return False
    import difflib
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= threshold


def _has_token_cycle(token_ids: List[int], min_period: int = 6, max_period: int = 160, repeats: int = 3) -> bool:
    """Přesný cyklus na konci výstupu: posledních `p` tokenů se `repeats`× za sebou zopakovalo."""
    n = len(token_ids)
    for p in range(min_period, min(max_period, n // repeats) + 1):
        tail = token_ids[n - p:]
        if all(token_ids[n - (k + 1) * p: n - k * p] == tail for k in range(1, repeats)):
            return True
    return False


def detect_generation_loop(
    text: str,
    window_end_sec: Optional[float] = None,
    window_duration_sec: Optional[float] = None,
) -> bool:
    """
    Vrátí True, pokud se rozpracovaný výstup VLM zacyklil. Bezpečná pravidla (legitimní log je nespustí):
    1. V rámci JEDNÉ události (text za posledním timestampem) se ≥3× opakuje (skoro) stejná věta.
    2. Poslední ≥4 události mají (skoro) stejný popis A jejich časy přestaly postupovat.
    3. Model vypisuje časy daleko za koncem analyzovaného úseku (≥2 události) = halucinované pokračování.
    Řádky s poli `Záběr:` / `Objekty:` / `OCR:` se nepočítají (opakují se legitimně).
    """
    if not text:
        return False

    matches = list(_ANY_TS_RE.finditer(text))
    events: List[Tuple[Optional[float], str]] = []
    if matches:
        for idx, m in enumerate(matches):
            body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            events.append((parse_time_input(m.group(1)), text[m.end():body_end]))
        last_body = events[-1][1]
    else:
        last_body = text

    # Pravidlo 1: opakování uvnitř jedné události / odstavce bez timestampů
    sentences = [x for x in _split_loop_sentences(last_body) if len(x) >= 30]
    for i, sent in enumerate(sentences):
        similar = 1 + sum(1 for other in sentences[i + 1:] if _near_duplicate(sent, other))
        if similar >= 3:
            return True

    if len(events) >= 4:
        # Pravidlo 2: stejné události bez posunu času
        tail = events[-4:]
        firsts = [(_split_loop_sentences(body) or [""])[0] for _, body in tail]
        starts = [st for st, _ in tail]
        if all(firsts) and all(_near_duplicate(firsts[0], f) for f in firsts[1:]):
            if None in starts or not all(b > a for a, b in zip(starts, starts[1:])):
                return True

    # Pravidlo 3: časy daleko za koncem úseku
    if window_end_sec and window_end_sec > 0 and events:
        margin = max(8.0, 0.3 * float(window_duration_sec or window_end_sec))
        overrun = sum(1 for st, _ in events if st is not None and st > float(window_end_sec) + margin)
        if overrun >= 2:
            return True

    return False


def collapse_generation_repetitions(text: str) -> str:
    """
    Vyčistí výstup po zastavení smyčky: v rámci jedné události odstraní věty, které už zazněly
    (skoro) stejně, a vypustí řádky, ze kterých zbyl jen timestamp.
    """
    if not text:
        return text
    out_lines: List[str] = []
    seen_in_event: List[str] = []
    for line in text.splitlines():
        if not line.strip():
            out_lines.append(line)
            continue
        pieces = re.split(r"(?<=[.!?…])\s+", line)
        kept: List[str] = []
        for piece in pieces:
            if _ANY_TS_RE.search(piece):
                seen_in_event = []  # nová událost
            norm = _normalize_loop_sentence(piece.split("|")[0])
            if len(norm) >= 18 and not _FIELD_PREFIX_RE.match(norm):
                if any(_near_duplicate(norm, prev) for prev in seen_in_event):
                    continue
                seen_in_event.append(norm)
            kept.append(piece)
        new_line = " ".join(kept).rstrip()
        stripped = _ANY_TS_RE.sub("", new_line).strip(" -–—:*|")
        if stripped:
            out_lines.append(new_line)
    return "\n".join(out_lines).strip()


def auto_max_new_tokens(window_duration_sec: float) -> int:
    """
    Strop počtu generovaných tokenů podle délky úseku (~40 tokenů na sekundu videa + rezerva).
    Hustý střihový log potřebuje řádově 15–30 tokenů/s; strop slouží jen jako pojistka proti
    smyčkám, takže krátké klipy už nečekají na 1600 tokenů „vaty“.
    """
    dur = max(1.0, float(window_duration_sec or 0.0))
    return int(min(2048, max(640, 320 + 40 * dur)))


def _make_loop_stopping_criteria(
    tokenizer: Any,
    prompt_len: int,
    window_end_sec: Optional[float] = None,
    window_duration_sec: Optional[float] = None,
    check_every: int = 16,
):
    """Vytvoří `transformers.StoppingCriteria`, která průběžně hlídá zacyklení generování."""
    import torch
    from transformers import StoppingCriteria

    class _LoopStopper(StoppingCriteria):
        def __init__(self):
            self.triggered = False
            self._last_checked = prompt_len

        def __call__(self, input_ids, scores=None, **kwargs):
            done = False
            cur_len = int(input_ids.shape[1])
            if cur_len - self._last_checked >= check_every:
                self._last_checked = cur_len
                gen_ids = input_ids[0, prompt_len:].tolist()
                try:
                    if _has_token_cycle(gen_ids) or detect_generation_loop(
                        tokenizer.decode(gen_ids, skip_special_tokens=True),
                        window_end_sec=window_end_sec,
                        window_duration_sec=window_duration_sec,
                    ):
                        self.triggered = True
                        done = True
                except Exception:
                    done = False
            return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)

    return _LoopStopper()


class LocalTransformersVLMBackend:
    """
    Přímý lokální HuggingFace / PyTorch CUDA backend pro:
    - `internlm/CapRL-Video-4B` (architektura `qwen3_vl`, RL-trénovaný dense timestamped video captioner)
    - `Qwen/Qwen3-VL-4B-Instruct`, `Qwen/Qwen3-VL-8B-Instruct`, `Qwen/Qwen3-VL-2B-Instruct`
    - Libovolný lokální adresář se staženým Qwen3-VL / CapRL checkpointem.

    Podporuje BF16/FP16 na RTX 5060 Ti 16GB i 4-bit NF4 kvantizaci (`bitsandbytes`),
    obchází agresivní `caching_allocator_warmup` na Windows (WDDM), automaticky umí
    přepnout z BF16 na 4-bit NF4 při nedostatku VRAM a umí kdykoliv čistě uvolnit VRAM (`unload()`).
    """

    def __init__(self, cache_dir: Optional[str] = None):
        base_cache = cache_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "models_cache", "hf_vlm")
        self.cache_dir = base_cache
        os.makedirs(self.cache_dir, exist_ok=True)
        self._model = None
        self._processor = None
        self._loaded_key: Optional[str] = None
        self._effective_4bit: bool = False
        # Zámek: model se může načítat na pozadí (souběžně s detekcí střihů) a zároveň ho chce okno analýzy
        self._load_lock = threading.RLock()
        self.device_label: str = ""
        self.load_seconds: float = 0.0
        self.last_gen_stats: Dict[str, Any] = {}
        self.notices: List[str] = []

    def is_loaded(self) -> bool:
        return self._model is not None

    def unload(self):
        """Uvolní načtený VLM model z GPU VRAM i RAM (ideální při přechodu zpět na Whisper / DaVinci)."""
        self._model = None
        self._processor = None
        self._loaded_key = None
        self._effective_4bit = False
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    def _format_oom_guidance(self, exc: BaseException, model_id: str, is_4bit: bool) -> str:
        vram_note = ""
        try:
            import torch
            if torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info(0)
                vram_note = (
                    f" (volná VRAM: {free_b / (1024 ** 3):.2f} GiB / "
                    f"{total_b / (1024 ** 3):.2f} GiB)"
                )
        except Exception:
            pass

        tips = [
            "1) Zavřete ostatní aplikace využívající GPU (např. DaVinci Resolve, Bionic/LM Studio s jiným modelem, více oken prohlížeče).",
            "2) Snižte 'Max rozlišení' na 448 px nebo zkraťte 'Okno (s)' na 30 s.",
        ]
        if not is_4bit:
            tips.insert(0, "0) Přepněte přesnost modelu na '4-bit NF4' (spotřebuje jen ~4,5 GB VRAM).")
        return (
            f"Nedostatek GPU VRAM pro lokální model '{model_id}'{vram_note}.\n\n"
            f"👉 Doporučení:\n" + "\n".join(tips) + f"\n\nTechnický detail: {exc}"
        )

    def _find_cached_weights_gb(self, model_id: str) -> Optional[float]:
        """Velikost vah modelu (GB) z lokální složky nebo z HF cache; None pokud model ještě není stažený."""
        candidates: List[str] = []
        if os.path.isdir(model_id):
            candidates.append(model_id)
        else:
            repo_dir = os.path.join(self.cache_dir, "models--" + model_id.replace("/", "--"), "snapshots")
            if os.path.isdir(repo_dir):
                candidates.extend(os.path.join(repo_dir, d) for d in os.listdir(repo_dir))
        for cand in candidates:
            total = 0
            try:
                for fn in os.listdir(cand):
                    if fn.endswith((".safetensors", ".bin")):
                        total += os.path.getsize(os.path.join(cand, fn))
            except Exception:
                continue
            if total > 0:
                return total / 1e9
        return None

    def _estimate_weights_gb(self, model_id: str) -> Optional[float]:
        cached = self._find_cached_weights_gb(model_id)
        if cached:
            return cached
        low = model_id.lower()
        for tag, gb in (("8b", 17.5), ("4b", 8.9), ("2b", 4.3)):
            if f"-{tag}" in low or f"_{tag}" in low or low.endswith(tag):
                return gb
        return None

    def _start_download_watcher(
        self,
        model_id: str,
        progress_callback: Optional[Callable[[float, str], None]],
    ) -> Optional[threading.Event]:
        """
        Při prvním spuštění se model stahuje (CapRL-Video-4B ~9 GB) a GUI dřív jen „viselo“.
        Watcher každé 2 s sečte velikost stahovaných souborů v HF cache a hlásí průběh stahování.
        """
        if not progress_callback or os.path.isdir(model_id) or self._find_cached_weights_gb(model_id):
            return None
        repo_dir = os.path.join(self.cache_dir, "models--" + model_id.replace("/", "--"))
        stop_evt = threading.Event()
        est_total = self._estimate_weights_gb(model_id)

        def _dir_size_gb() -> float:
            total = 0
            for root, _dirs, files in os.walk(repo_dir):
                for fn in files:
                    fp = os.path.join(root, fn)
                    try:
                        if not os.path.islink(fp):
                            total += os.path.getsize(fp)
                    except Exception:
                        pass
            return total / 1e9

        def _watch():
            t_start = time.time()
            last_gb, last_t = 0.0, t_start
            while not stop_evt.wait(2.0):
                cur_gb = _dir_size_gb()
                now = time.time()
                speed = max(0.0, (cur_gb - last_gb) / max(0.1, now - last_t)) * 1000.0
                last_gb, last_t = cur_gb, now
                total_txt = f" / ~{est_total:.1f} GB" if est_total else " GB"
                frac = 0.05 + (0.07 * min(1.0, cur_gb / est_total) if est_total else 0.0)
                try:
                    progress_callback(
                        frac,
                        f"⬇️ Stahuji model {model_id} (jen při 1. spuštění): {cur_gb:.1f}{total_txt} "
                        f"• {speed:.0f} MB/s • {int(now - t_start)} s",
                    )
                except Exception:
                    pass

        threading.Thread(target=_watch, daemon=True).start()
        return stop_evt

    def _load_model_once(
        self,
        model_cls: Any,
        transformers_mod: Any,
        torch_mod: Any,
        model_id: str,
        use_cuda: bool,
        want_4bit: bool,
        dtype: Any,
    ):
        load_kwargs: Dict[str, Any] = {
            "cache_dir": self.cache_dir,
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }

        # Kompatibilita `dtype` vs `torch_dtype` mezi transformers 4.56+/5.x a staršími verzemi
        try:
            sig_params = inspect.signature(model_cls.from_pretrained).parameters
        except Exception:
            sig_params = {}
        use_new_dtype = (
            "dtype" in sig_params
            or _parse_version_tuple(getattr(transformers_mod, "__version__", "")) >= (4, 56)
        )
        if use_new_dtype:
            load_kwargs["dtype"] = dtype
        else:
            load_kwargs["torch_dtype"] = dtype

        if use_cuda:
            # Na 1 GPU (např. RTX 5060 Ti 16GB) načíst celý model přímo na cuda:0 bez rozštěpení vision_tower na CPU
            try:
                dev_count = int(torch_mod.cuda.device_count())
            except Exception:
                dev_count = 1
            load_kwargs["device_map"] = {"": 0} if dev_count == 1 else "auto"
            # SDPA využívá nativní PyTorch Flash/Memory-Efficient Attention kernel -> dramaticky nižší VRAM při videu
            load_kwargs["attn_implementation"] = "sdpa"
            if want_4bit:
                bnb_cfg_cls = getattr(transformers_mod, "BitsAndBytesConfig")
                load_kwargs["quantization_config"] = bnb_cfg_cls(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=dtype,
                )

        # Vypnout `caching_allocator_warmup` po dobu `from_pretrained` (oprava Windows WDDM OOM při 0 B alokováno)
        with _disable_transformers_allocator_warmup():
            try:
                return model_cls.from_pretrained(model_id, **load_kwargs)
            except TypeError as type_err:
                err_txt = str(type_err).lower()
                retried = False
                if "attn_implementation" in err_txt and "attn_implementation" in load_kwargs:
                    load_kwargs.pop("attn_implementation", None)
                    retried = True
                if "dtype" in err_txt and "dtype" in load_kwargs:
                    load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
                    retried = True
                if "low_cpu_mem_usage" in err_txt and "low_cpu_mem_usage" in load_kwargs:
                    load_kwargs.pop("low_cpu_mem_usage", None)
                    retried = True
                if retried:
                    return model_cls.from_pretrained(model_id, **load_kwargs)
                raise

    def _load_model(
        self,
        model_id: str,
        precision: str = "auto",
        progress_callback: Optional[Callable[[float, str], None]] = None,
        force_4bit: bool = False,
    ):
        with self._load_lock:
            t0 = time.time()
            was_loaded_key = self._loaded_key if self._model is not None else None
            self._load_model_locked(
                model_id=model_id,
                precision=precision,
                progress_callback=progress_callback,
                force_4bit=force_4bit,
            )
            if self._loaded_key != was_loaded_key or force_4bit:
                self.load_seconds = round(time.time() - t0, 1)

    def preload_async(
        self,
        model_id: str,
        precision: str = "auto",
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> threading.Thread:
        """
        Načte model na pozadí, zatímco FFmpeg detekuje střihy a extrahuje snímky (úspora 20–90 s).
        Chyby se zde potichu ignorují — první okno analýzy volá `_load_model` znovu (pod zámkem)
        a případnou chybu pak ohlásí standardní cestou.
        """
        def _bg():
            try:
                self._load_model(model_id=model_id, precision=precision, progress_callback=progress_callback)
            except Exception:
                pass

        th = threading.Thread(target=_bg, daemon=True)
        th.start()
        return th

    def _load_model_locked(
        self,
        model_id: str,
        precision: str = "auto",
        progress_callback: Optional[Callable[[float, str], None]] = None,
        force_4bit: bool = False,
    ):
        deps = check_local_vlm_dependencies()
        if not deps["ready"]:
            raise RuntimeError(
                "Pro přímý lokální běh HuggingFace modelů (CapRL-Video-4B / Qwen3-VL) chybí knihovny: "
                f"{', '.join(deps['missing']) or 'transformers>=4.57.0'}.\n"
                "👉 Řešení 1: Spusťte jednou 'setup_vision_ai.bat' ve složce projektu (nainstaluje PyTorch CUDA + Transformers).\n"
                "👉 Řešení 2: Přepněte engine na 'Lokální API Server (Bionic Studio / LM Studio / Ollama / vLLM)'."
            )

        load_key = f"{model_id}::{precision}"
        if self._model is not None and self._loaded_key == load_key:
            if not force_4bit or self._effective_4bit:
                return

        # Uvolnit předchozí model z VRAM před načtením nového
        if self._model is not None:
            self.unload()

        import torch
        import transformers
        from transformers import AutoProcessor

        model_cls = getattr(
            transformers,
            "Qwen3VLForConditionalGeneration",
            getattr(transformers, "AutoModelForImageTextToText", None),
        )
        if model_cls is None:
            raise RuntimeError("Nainstalovaná verze knihovny `transformers` nepodporuje Qwen3-VL. Aktualizujte přes `pip install -U transformers>=4.57.0`.")

        use_cuda = torch.cuda.is_available() and "cpu" not in precision.lower()
        want_4bit = force_4bit or ("4-bit" in precision.lower() or "4bit" in precision.lower())
        want_fp16 = "fp16" in precision.lower()

        if use_cuda:
            if want_fp16:
                dtype = torch.float16
            elif torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
            else:
                dtype = torch.float16
        else:
            # CPU: BF16 je na CPU s AVX-512 BF16 / AMX (např. Ryzen 7000/9000, Intel Xeon) ~2× rychlejší
            # než FP32 a potřebuje polovinu RAM (4B model: ~9 GB místo ~17 GB -> žádný swap).
            # Model je trénovaný v BF16, takže kvalita výstupu je stejná.
            dtype = torch.float32
            try:
                cpu_mod = getattr(torch, "cpu", None)
                if cpu_mod is not None and (
                    getattr(cpu_mod, "_is_avx512_bf16_supported", lambda: False)()
                    or getattr(cpu_mod, "_is_amx_tile_supported", lambda: False)()
                ):
                    dtype = torch.bfloat16
            except Exception:
                dtype = torch.float32

        # Hlídání volné VRAM: na Windows ovladač NVIDIA při nedostatku VRAM NEHODÍ chybu, ale potichu
        # přetéká do sdílené systémové RAM přes PCIe („Sysmem Fallback“) -> generování je 20–100× pomalejší.
        # Když se BF16 model + rezerva pro video nevejde do volné VRAM, použijeme 4-bit NF4 (~4,5 GB).
        self.notices = []
        if use_cuda and not want_4bit:
            try:
                free_b, total_b = torch.cuda.mem_get_info(0)
                free_gb = free_b / 1e9
                weights_gb = self._estimate_weights_gb(model_id)
                if weights_gb:
                    need_gb = weights_gb + 2.5
                    if free_gb < need_gb:
                        if deps.get("bitsandbytes_ok"):
                            want_4bit = True
                            note = (
                                f"⚠️ Volná VRAM je jen {free_gb:.1f} GB (model v BF16 potřebuje ~{need_gb:.1f} GB) — "
                                "zbytek drží jiné aplikace (např. model načtený v Bionic/LM Studiu, DaVinci, prohlížeč). "
                                "Aby Windows nepřetékal do sdílené RAM (desítky× pomalejší), načítám model ve 4-bit NF4. "
                                "Pro plnou BF16 kvalitu uvolněte VRAM a spusťte analýzu znovu."
                            )
                        else:
                            note = (
                                f"⚠️ Volná VRAM je jen {free_gb:.1f} GB (model v BF16 potřebuje ~{need_gb:.1f} GB). "
                                "Windows bude přetékat do sdílené RAM a analýza bude výrazně pomalejší. "
                                "Uvolněte VRAM (zavřete model v Bionic/LM Studiu) nebo nainstalujte bitsandbytes pro 4-bit."
                            )
                        self.notices.append(note)
                        if progress_callback:
                            progress_callback(0.05, note)
            except Exception:
                pass

        if use_cuda and want_4bit and not deps["bitsandbytes_ok"]:
            raise RuntimeError(
                "Pro 4-bit kvantizaci není nainstalována knihovna `bitsandbytes`. "
                "Zvolte 'Auto BF16' nebo spusťte `pip install bitsandbytes`."
            )

        if progress_callback:
            mode_tag = "4-bit NF4" if (use_cuda and want_4bit) else ("CUDA BF16/FP16" if use_cuda else "CPU")
            progress_callback(
                0.05,
                f"Načítám lokální VLM model '{model_id}' ({mode_tag}) — při prvním spuštění se stahuje "
                f"několik GB do models_cache/hf_vlm, může to trvat i desítky minut...",
            )

        if use_cuda:
            gc.collect()
            torch.cuda.empty_cache()

        dl_watch = self._start_download_watcher(model_id, progress_callback)
        try:
            self._processor = AutoProcessor.from_pretrained(
                model_id,
                cache_dir=self.cache_dir,
                trust_remote_code=True,
            )
            self._load_with_fallbacks(
                model_cls=model_cls,
                transformers=transformers,
                torch=torch,
                AutoProcessor=AutoProcessor,
                model_id=model_id,
                use_cuda=use_cuda,
                want_4bit=want_4bit,
                dtype=dtype,
                deps=deps,
                progress_callback=progress_callback,
            )
        finally:
            if dl_watch is not None:
                dl_watch.set()

        self._model.eval()
        self._loaded_key = load_key

        if use_cuda:
            gpu_name = ""
            try:
                gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                pass
            prec_tag = "4-bit NF4" if self._effective_4bit else ("BF16" if dtype == torch.bfloat16 else "FP16")
            self.device_label = f"GPU {gpu_name} • {prec_tag}".replace("GPU  •", "GPU •")
            try:
                free_after = torch.cuda.mem_get_info(0)[0] / 1e9
                if free_after < 0.8:
                    note = (
                        f"⚠️ Po načtení modelu zbývá jen {free_after:.1f} GB volné VRAM — při zpracování videa může "
                        "Windows přetékat do sdílené RAM a analýza se výrazně zpomalí. Zvažte 4-bit NF4 nebo uvolnění VRAM."
                    )
                    self.notices.append(note)
                    if progress_callback:
                        progress_callback(0.12, note)
            except Exception:
                pass
        else:
            self.device_label = f"CPU • {'BF16' if dtype == torch.bfloat16 else 'FP32'}"

    def _load_with_fallbacks(
        self,
        model_cls: Any,
        transformers: Any,
        torch: Any,
        AutoProcessor: Any,
        model_id: str,
        use_cuda: bool,
        want_4bit: bool,
        dtype: Any,
        deps: Dict[str, Any],
        progress_callback: Optional[Callable[[float, str], None]],
    ):
        try:
            self._model = self._load_model_once(
                model_cls=model_cls,
                transformers_mod=transformers,
                torch_mod=torch,
                model_id=model_id,
                use_cuda=use_cuda,
                want_4bit=want_4bit,
                dtype=dtype,
            )
            self._effective_4bit = bool(use_cuda and want_4bit)
        except Exception as load_err:
            if use_cuda and _is_cuda_oom_error(load_err):
                self.unload()
                if not want_4bit and deps["bitsandbytes_ok"]:
                    if progress_callback:
                        progress_callback(
                            0.08,
                            f"⚠️ Nedostatek volné VRAM pro BF16 — automaticky přepínám '{model_id}' na 4-bit NF4 (~4,5 GB VRAM)...",
                        )
                    self._processor = AutoProcessor.from_pretrained(
                        model_id,
                        cache_dir=self.cache_dir,
                        trust_remote_code=True,
                    )
                    try:
                        self._model = self._load_model_once(
                            model_cls=model_cls,
                            transformers_mod=transformers,
                            torch_mod=torch,
                            model_id=model_id,
                            use_cuda=True,
                            want_4bit=True,
                            dtype=dtype,
                        )
                        self._effective_4bit = True
                    except Exception as retry_err:
                        self.unload()
                        if _is_cuda_oom_error(retry_err):
                            raise RuntimeError(self._format_oom_guidance(retry_err, model_id, is_4bit=True)) from retry_err
                        raise
                else:
                    raise RuntimeError(self._format_oom_guidance(load_err, model_id, is_4bit=want_4bit)) from load_err
            else:
                self.unload()
                raise

    def _prepare_inputs(
        self,
        frames: List[Tuple[float, Image.Image]],
        prompt: str,
        sample_fps: float,
        window_duration_sec: float,
    ):
        """
        Připraví vstupy pro `Qwen3VLProcessor`:
        1. Primárně nativní video režim (`type: "video"`) s přesnou `video_metadata`
           (`fps`, `duration`, `total_num_frames`, `frames_indices`, `do_sample_frames=False`),
           který aktivuje Qwen3-VL temporal patch merging (2× méně tokenů) a přesnou distribuci CapRL-Video-4B!
        2. Fallback na interleaved `[MM:SS]` + `type: "image"` při odlišné verzi `transformers`.
        """
        pil_frames = [im for _, im in frames]
        # Qwen3-VL temporal_patch_size=2 vyžaduje sudý počet video snímků (>=2) pro optimální video vstup
        video_frames = list(pil_frames)
        if len(video_frames) == 1:
            video_frames.append(video_frames[0])
        elif len(video_frames) % 2 == 1:
            video_frames.append(video_frames[-1])

        video_meta = [{
            "fps": max(0.2, float(sample_fps)),
            "duration": max(0.5, float(window_duration_sec)),
            "total_num_frames": len(video_frames),
            "frames_indices": list(range(len(video_frames))),
        }]

        # Pokus 1: nativní Qwen3-VL video pipeline (přesně odpovídá tréninku CapRL-Video-4B a Qwen3-VL)
        try:
            messages_video = [{
                "role": "user",
                "content": [
                    {"type": "video", "video": video_frames},
                    {"type": "text", "text": prompt},
                ],
            }]
            text_prompt = self._processor.apply_chat_template(
                messages_video,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self._processor(
                text=[text_prompt],
                videos=[video_frames],
                video_metadata=video_meta,
                do_sample_frames=False,
                padding=True,
                return_tensors="pt",
            )
            return inputs
        except Exception:
            pass

        # Pokus 2: přímý interleaved multi-image fallback s explicitními časovými značkami
        content: List[Dict[str, Any]] = []
        for ts_sec, pil_img in frames:
            content.append({"type": "text", "text": f"[{format_tc_mmss(ts_sec)}]"})
            content.append({"type": "image", "image": pil_img})
        content.append({"type": "text", "text": prompt})

        messages_imgs = [{"role": "user", "content": content}]
        try:
            return self._processor.apply_chat_template(
                messages_imgs,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
        except Exception:
            text_prompt = self._processor.apply_chat_template(
                messages_imgs,
                tokenize=False,
                add_generation_prompt=True,
            )
            return self._processor(
                text=[text_prompt],
                images=pil_frames,
                padding=True,
                return_tensors="pt",
            )

    def _run_generate_on_frames(
        self,
        torch_mod: Any,
        frames: List[Tuple[float, Image.Image]],
        prompt: str,
        sample_fps: float,
        window_duration_sec: float,
        temperature: float,
        max_new_tokens: int,
        window_end_sec: Optional[float] = None,
    ) -> str:
        inputs = self._prepare_inputs(
            frames=frames,
            prompt=prompt,
            sample_fps=sample_fps,
            window_duration_sec=window_duration_sec,
        )
        device = getattr(self._model, "device", None)
        if device is None or str(device) == "meta":
            try:
                device = next(self._model.parameters()).device
            except Exception:
                device = None
        if device is not None and str(device) != "meta":
            inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "repetition_penalty": 1.05,
            "use_cache": True,
        }
        if temperature and temperature > 0.05:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = 0.9
        else:
            gen_kwargs["do_sample"] = False

        # Hlídač zacyklení: ukončí generování, jakmile model začne opakovat stejné věty dokola
        loop_stopper = None
        try:
            tokenizer = getattr(self._processor, "tokenizer", None)
            in_ids_t = inputs["input_ids"]
            prompt_len = int(in_ids_t.shape[1]) if hasattr(in_ids_t, "shape") else len(in_ids_t[0])
            if tokenizer is not None:
                loop_stopper = _make_loop_stopping_criteria(
                    tokenizer,
                    prompt_len,
                    window_end_sec=window_end_sec,
                    window_duration_sec=window_duration_sec,
                )
                from transformers import StoppingCriteriaList
                gen_kwargs["stopping_criteria"] = StoppingCriteriaList([loop_stopper])
        except Exception:
            loop_stopper = None
            gen_kwargs.pop("stopping_criteria", None)

        generated_ids = None
        try:
            t_gen = time.time()
            with torch_mod.inference_mode():
                generated_ids = self._model.generate(**inputs, **gen_kwargs)
            gen_sec = time.time() - t_gen

            in_ids = inputs["input_ids"]
            trimmed = [out_ids[len(inp):] for inp, out_ids in zip(in_ids, generated_ids)]
            decoded = self._processor.batch_decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            text = decoded[0] if decoded else ""
            loop_hit = bool(loop_stopper is not None and getattr(loop_stopper, "triggered", False))
            if loop_hit:
                text = collapse_generation_repetitions(text)
            try:
                n_new = len(trimmed[0]) if trimmed else 0
                n_in = len(in_ids[0])
            except Exception:
                n_new, n_in = 0, 0
            self.last_gen_stats = {
                "input_tokens": int(n_in),
                "new_tokens": int(n_new),
                "max_new_tokens": int(max_new_tokens),
                "gen_sec": round(gen_sec, 2),
                "tokens_per_sec": round(n_new / gen_sec, 2) if gen_sec > 0 else 0.0,
                "loop_stopped": loop_hit,
                "frames": len(frames),
            }
            return text
        finally:
            del inputs
            if generated_ids is not None:
                del generated_ids
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()

    def describe_window(
        self,
        frames: List[Tuple[float, Image.Image]],
        prompt: str,
        model_id: str = "internlm/CapRL-Video-4B",
        precision: str = "auto",
        sample_fps: float = 1.0,
        window_duration_sec: float = 30.0,
        temperature: float = 0.2,
        max_new_tokens: int = 1600,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        window_end_sec: Optional[float] = None,
    ) -> Tuple[str, str]:
        self._load_model(model_id=model_id, precision=precision, progress_callback=progress_callback)

        import torch

        try:
            raw_reply = self._run_generate_on_frames(
                torch_mod=torch,
                frames=frames,
                prompt=prompt,
                sample_fps=sample_fps,
                window_duration_sec=window_duration_sec,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                window_end_sec=window_end_sec,
            )
        except Exception as infer_err:
            if not _is_cuda_oom_error(infer_err):
                raise

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            deps = check_local_vlm_dependencies()
            recovered = False
            raw_reply = ""
            last_err: BaseException = infer_err

            # Pokus 1 o zotavení z OOM: pokud jsme běželi v BF16, přepnout na 4-bit NF4 (ušetří ~4,5 GB VRAM)
            if torch.cuda.is_available() and not self._effective_4bit and deps.get("bitsandbytes_ok"):
                if progress_callback:
                    progress_callback(
                        0.25,
                        "⚠️ Nedostatek VRAM při zpracování videa v BF16 — automaticky přepínám na 4-bit NF4 a opakuji...",
                    )
                try:
                    self._load_model(
                        model_id=model_id,
                        precision=precision,
                        progress_callback=progress_callback,
                        force_4bit=True,
                    )
                    raw_reply = self._run_generate_on_frames(
                        torch_mod=torch,
                        frames=frames,
                        prompt=prompt,
                        sample_fps=sample_fps,
                        window_duration_sec=window_duration_sec,
                        temperature=temperature,
                        max_new_tokens=max_new_tokens,
                        window_end_sec=window_end_sec,
                    )
                    recovered = True
                except Exception as q4_err:
                    last_err = q4_err
                    if not _is_cuda_oom_error(q4_err):
                        raise

            # Pokus 2 o zotavení z OOM: snížit hustotu snímků na polovinu pro toto okno
            if not recovered and len(frames) > 8:
                target_n = max(6, len(frames) // 2)
                keep_idx = [round(i * (len(frames) - 1) / (target_n - 1)) for i in range(target_n)]
                reduced_frames = [frames[i] for i in keep_idx]
                reduced_fps = max(0.2, len(reduced_frames) / max(0.5, float(window_duration_sec)))
                if progress_callback:
                    progress_callback(
                        0.30,
                        f"⚠️ Úsporný režim VRAM: snižuji počet snímků v okně ({len(frames)} → {len(reduced_frames)}) a opakuji...",
                    )
                try:
                    raw_reply = self._run_generate_on_frames(
                        torch_mod=torch,
                        frames=reduced_frames,
                        prompt=prompt,
                        sample_fps=reduced_fps,
                        window_duration_sec=window_duration_sec,
                        temperature=temperature,
                        max_new_tokens=max_new_tokens,
                        window_end_sec=window_end_sec,
                    )
                    recovered = True
                except Exception as sub_err:
                    last_err = sub_err
                    if not _is_cuda_oom_error(sub_err):
                        raise

            if not recovered:
                raise RuntimeError(
                    self._format_oom_guidance(last_err, model_id, is_4bit=self._effective_4bit)
                ) from last_err

        return BionicStudioClient.clean_llm_reply(raw_reply), model_id


# ==============================================================================
# 6. EXPORTY PRO AI VIDEO EDITING (JSON, MARKDOWN, SRT, DAVINCI EDL MARKERS)
# ==============================================================================

def video_log_to_markdown(result: Dict[str, Any]) -> str:
    """Vygeneruje čistý, bohatý Markdown log optimalizovaný pro AI video editační agenty i člověka."""
    fname = result.get("file_name", "video")
    dur_str = format_tc_mmss(result.get("duration_sec", 0.0))
    w = result.get("width", 0)
    h = result.get("height", 0)
    fps = result.get("fps", 30.0)
    model = result.get("model", "")
    cuts = result.get("scene_cuts") or []
    events = result.get("events") or []
    audio_segs = result.get("audio_transcript") or []

    lines: List[str] = [
        f"# 🎬 Visual Edit Log: {fname}",
        "",
        f"- **Soubor:** `{result.get('file_path', fname)}`",
        f"- **Parametry:** `{w}×{h} px` @ `{fps:.2f} fps` | **Délka:** `{dur_str}` ({result.get('duration_sec', 0.0):.1f} s)",
        f"- **Model:** `{model}` (`{result.get('backend', '')}`)",
        f"- **Události:** `{len(events)}` | **Detekované střihy:** `{len(cuts)}` | **Audio segmenty:** `{len(audio_segs)}`",
    ]
    if cuts:
        lines.append(f"- **Časy střihů (Scene Cuts):** {', '.join(format_tc_mmss(c) for c in cuts[:40])}")

    lines.append("")
    lines.append("## 👁️ Vizuální časová osa (Co se děje a nachází v obraze)")
    lines.append("")

    if not events:
        lines.append("*(Nebyly rozpoznány žádné vizuální události.)*")
    else:
        for ev in events:
            tc = f"[{ev['start_tc']} - {ev['end_tc']}]"
            meta_bits = []
            if ev.get("shot"):
                meta_bits.append(f"Záběr: {ev['shot']}")
            if ev.get("objects"):
                meta_bits.append(f"Objekty: {', '.join(ev['objects'])}")
            if ev.get("ocr"):
                meta_bits.append(f"OCR: „{ev['ocr']}“")
            suffix = f"  \n  *({' | '.join(meta_bits)})*" if meta_bits else ""
            lines.append(f"- **{tc}** {ev['description']}{suffix}")

    if audio_segs:
        lines.append("")
        lines.append("## 🎙️ Sjednocená multimodální časová osa (Obraz + Zvuk pro AI střih)")
        lines.append("")
        merged = merge_visual_and_audio_timeline(events, audio_segs)
        for item in merged:
            tag = "👁️ OBRAZ" if item["type"] == "visual" else "🎙️ ŘEČ"
            lines.append(f"- `[{item['start_tc']} - {item['end_tc']}]` **{tag}:** {item['text']}")

    return "\n".join(lines) + "\n"


def video_log_to_srt(result: Dict[str, Any]) -> str:
    """Vygeneruje standardní .SRT titulkový soubor s vizuálním popisem (pro rychlou kontrolu v DaVinci / VLC)."""
    events = result.get("events") or []
    blocks: List[str] = []
    idx = 1
    for ev in events:
        desc = (ev.get("description") or "").strip()
        if not desc:
            continue
        s_ts = format_timestamp_srt(ev["start_sec"])
        e_ts = format_timestamp_srt(max(ev["start_sec"] + 0.5, ev["end_sec"]))
        blocks.append(f"{idx}\n{s_ts} --> {e_ts}\n{desc}")
        idx += 1
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def video_log_to_edl_markers(result: Dict[str, Any]) -> str:
    """
    Vygeneruje CMX 3600 EDL soubor s barevnými markery pro přímý import do DaVinci Resolve
    (`Timeline -> Import -> Timeline Markers from EDL`).
    Každá vizuální událost i detekovaný střih se zobrazí na časové ose DaVinci Resolve!
    """
    title = re.sub(r"[^A-Za-z0-9_\- ]", "_", Path(result.get("file_name", "VISUAL_LOG")).stem)[:48] or "VISUAL_LOG"
    fps = float(result.get("fps") or 30.0)
    events = result.get("events") or []

    lines = [
        f"TITLE: {title}_VISUAL_MARKERS",
        "FCM: NON-DROP FRAME",
        "",
    ]
    for idx, ev in enumerate(events, start=1):
        s_sec = float(ev["start_sec"])
        e_sec = max(s_sec + (1.0 / max(1.0, fps)), float(ev["end_sec"]))
        # DaVinci Resolve timeline obvykle začíná v 01:00:00:00 (pro kompatibilitu s Timeline Markers)
        tc_in = format_smpte_tc(s_sec, fps)
        tc_out = format_smpte_tc(s_sec + (1.0 / max(1.0, fps)), fps)
        dur_frames = max(1, int(round((e_sec - s_sec) * fps)))
        # Zkrátit a vyčistit popis pro EDL marker komentář
        marker_name = ev["description"].replace("\n", " ").replace("|", "/").strip()[:120]
        note_bits = []
        if ev.get("shot"):
            note_bits.append(f"Shot: {ev['shot']}")
        if ev.get("ocr"):
            note_bits.append(f"OCR: {ev['ocr']}")
        note_str = (" | " + " ; ".join(note_bits)) if note_bits else ""
        full_note = (ev["description"].replace("\n", " ").replace("|", "/") + note_str)[:280]

        lines.append(f"{idx:03d}  001      V     C        {tc_in} {tc_out} {tc_in} {tc_out}")
        lines.append(f" {full_note} |C:ResolveColorBlue |M:{marker_name} |D:{dur_frames}")
        lines.append("")

    return "\n".join(lines)


def save_video_visual_log(
    result: Dict[str, Any],
    output_dir: Optional[str] = None,
    save_json: bool = True,
    save_md: bool = True,
    save_srt: bool = True,
    save_edl: bool = True,
) -> Dict[str, str]:
    """Uloží vizuální log pro jedno video ve zvolených formátech vedle videa nebo do `output_dir`."""
    video_path = result.get("file_path", "")
    target_dir = output_dir if (output_dir and os.path.isdir(output_dir)) else (
        os.path.dirname(video_path) if video_path else os.getcwd()
    )
    os.makedirs(target_dir, exist_ok=True)
    stem = Path(video_path).stem if video_path else Path(result.get("file_name", "video")).stem

    saved: Dict[str, str] = {}
    if save_json:
        p_json = os.path.join(target_dir, f"{stem}.visual_log.json")
        with open(p_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        saved["json"] = p_json

    if save_md:
        p_md = os.path.join(target_dir, f"{stem}.visual_log.md")
        with open(p_md, "w", encoding="utf-8") as f:
            f.write(video_log_to_markdown(result))
        saved["md"] = p_md

    if save_srt:
        p_srt = os.path.join(target_dir, f"{stem}.visual_log.srt")
        with open(p_srt, "w", encoding="utf-8") as f:
            f.write(video_log_to_srt(result))
        saved["srt"] = p_srt

    if save_edl:
        p_edl = os.path.join(target_dir, f"{stem}.markers.edl")
        with open(p_edl, "w", encoding="utf-8") as f:
            f.write(video_log_to_edl_markers(result))
        saved["edl"] = p_edl

    return saved


def save_batch_master_index(
    results: List[Dict[str, Any]],
    output_dir: str,
) -> Dict[str, str]:
    """
    Vytvoří sjednocený Master Index pro celou složku videí (`_AI_EDITING_MASTER_INDEX.json` + `.md`),
    který lze rovnou předat AI video editing agentovi pro výběr záběrů a střihovou skladbu.
    """
    os.makedirs(output_dir, exist_ok=True)
    total_dur = sum(float(r.get("duration_sec") or 0.0) for r in results)
    total_events = sum(len(r.get("events") or []) for r in results)

    master_obj = {
        "schema_version": "1.0",
        "generated_by": "Bionic Media & Audio Studio — Visual AI Logger",
        "video_count": len(results),
        "total_duration_sec": round(total_dur, 2),
        "total_events": total_events,
        "videos": results,
    }
    p_json = os.path.join(output_dir, "_AI_EDITING_MASTER_INDEX.json")
    with open(p_json, "w", encoding="utf-8") as f:
        json.dump(master_obj, f, indent=2, ensure_ascii=False)

    md_lines = [
        "# 🎬 AI Video Editing — Master Visual Index",
        "",
        f"- **Počet analyzovaných videí:** `{len(results)}`",
        f"- **Celková stopáž:** `{format_tc_mmss(total_dur)}` ({total_dur:.1f} s)",
        f"- **Celkem vizuálních událostí:** `{total_events}`",
        "",
        "---",
        "",
    ]
    for r in results:
        md_lines.append(video_log_to_markdown(r))
        md_lines.append("---\n")

    p_md = os.path.join(output_dir, "_AI_EDITING_MASTER_INDEX.md")
    with open(p_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    return {"json": p_json, "md": p_md}


# ==============================================================================
# 7. ORCHESTRÁTOR ANALÝZY JEDNOHO VIDEA & CELÉ SLOŽKY VIDEÍ
# ==============================================================================

def collect_videos_from_folder(folder_path: str, recursive: bool = True) -> List[str]:
    """Najde a abecedně seřadí všechna podporovaná videa ve složce (volitelně včetně podsložek)."""
    if not folder_path or not os.path.isdir(folder_path):
        return []
    found: List[str] = []
    if recursive:
        for root, dirs, files in os.walk(folder_path):
            dirs.sort()
            for fn in sorted(files):
                if Path(fn).suffix.lower() in SUPPORTED_VIDEO_EXTS:
                    found.append(os.path.join(root, fn))
    else:
        for fn in sorted(os.listdir(folder_path)):
            full = os.path.join(folder_path, fn)
            if os.path.isfile(full) and Path(fn).suffix.lower() in SUPPORTED_VIDEO_EXTS:
                found.append(full)
    return found


def compute_analysis_windows(
    duration_sec: float,
    window_sec: float = 45.0,
    overlap_sec: float = 2.0,
) -> List[Tuple[float, float]]:
    """
    Rozdělí video na plynulá okna [start, end]:
    - Videa kratší než `window_sec * 1.15` analyzuje v JEDINÉM celistvém průchodu (nejlepší globální kontext!).
    - Delší videa rozseká na mírně se překrývající okna pro bezpečnou spotřebu VRAM.
    """
    dur = max(0.5, float(duration_sec))
    win = max(10.0, float(window_sec))
    ov = max(0.0, min(win * 0.25, float(overlap_sec)))

    if dur <= win * 1.15:
        return [(0.0, dur)]

    windows: List[Tuple[float, float]] = []
    cur = 0.0
    step = max(5.0, win - ov)
    while cur < dur:
        end = min(dur, cur + win)
        # Pokud by za koncem zbýval krátký ocásek (< 6 s), přilepit ho k tomuto oknu
        if dur - end < 6.0:
            end = dur
        windows.append((round(cur, 2), round(end, 2)))
        if end >= dur:
            break
        cur += step
    return windows


class VideoVisualAnalyzer:
    """
    Hlavní řídicí třída pro vizuální analýzu jednoho videa nebo celé složky videí
    pomocí lokálního modelu `CapRL-Video-4B` nebo `Qwen3-VL`.
    """

    def __init__(self, cache_dir: Optional[str] = None):
        self.hf_backend = LocalTransformersVLMBackend(cache_dir=cache_dir)
        self.api_backend = OpenAIVisionServerBackend()

    def unload_local_model(self):
        self.hf_backend.unload()

    def analyze_video(
        self,
        video_path: str,
        backend_type: str = BACKEND_HF_LOCAL,
        model_id: str = "internlm/CapRL-Video-4B",
        api_base_url: Optional[str] = None,
        precision: str = "auto",
        prompt_mode: str = PROMPT_MODE_AI_EDITING,
        output_language: str = "cs",
        sample_fps: float = 1.0,
        window_sec: float = 45.0,
        max_side: int = 560,
        max_frames_per_window: int = 44,
        detect_cuts: bool = True,
        custom_focus: str = "",
        include_audio_transcript: bool = False,
        transcriber: Any = None,
        whisper_model: str = "Bionic Studio: whisper-large-v3-turbo (Lokální model - bez stahování)",
        whisper_device: str = "GPU - NVIDIA CUDA (FP16)",
        whisper_lang: str = "Auto (Automatická detekce)",
        progress_callback: Optional[Callable[[float, str], None]] = None,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video nebylo nalezeno: {video_path}")

        t0 = time.time()
        fname = os.path.basename(video_path)

        if progress_callback:
            progress_callback(0.02, f"Načítám metadata videa {fname}...")

        info = probe_media_info(video_path)
        if not info.get("has_video"):
            raise RuntimeError(f"Soubor '{fname}' neobsahuje video stopu.")

        duration_sec = float(info.get("duration_sec") or 0.0)
        if duration_sec <= 0:
            duration_sec = 10.0

        use_hf = backend_type != BACKEND_OPENAI_SERVER
        hf_model_id = resolve_vision_model_id(model_id)
        will_transcribe = bool(include_audio_transcript and info.get("has_audio") and transcriber is not None)
        # Načítání modelu (desítky sekund) poběží souběžně s FFmpeg detekcí střihů a extrakcí snímků.
        # S Whisperem počkáme, než doběhne přepis, aby se oba modely netloukly o VRAM.
        if use_hf and not will_transcribe:
            self.hf_backend.preload_async(hf_model_id, precision=precision, progress_callback=progress_callback)

        scene_cuts: List[float] = []
        if detect_cuts:
            if progress_callback:
                progress_callback(0.06, f"Detekuji střihy kamery (Scene Cuts) u {fname}...")
            scene_cuts = detect_scene_cuts(video_path, cancel_event=cancel_event)

        if cancel_event and cancel_event.is_set():
            raise RuntimeError("Vizuální analýza byla zrušena uživatelem.")

        # Volitelný audio přepis přes Whisper Turbo (multimodální log Obraz + Zvuk)
        audio_segments: List[Dict[str, Any]] = []
        if include_audio_transcript and info.get("has_audio") and transcriber is not None:
            if progress_callback:
                progress_callback(0.10, f"Přepisuji zvukovou stopu (Whisper Turbo) pro {fname}...")
            try:
                tr_res = transcriber.transcribe(
                    media_path=video_path,
                    model_size=whisper_model,
                    language=whisper_lang,
                    device_preference=whisper_device,
                    word_timestamps=False,
                    enhance_speech=True,
                    anti_hallucination=True,
                    cancel_event=cancel_event,
                )
                audio_segments = [
                    {
                        "start": round(float(s["start"]), 2),
                        "end": round(float(s["end"]), 2),
                        "text": s["text"],
                    }
                    for s in tr_res.segments
                    if (s.get("text") or "").strip()
                ]
            except Exception as audio_err:
                if cancel_event and cancel_event.is_set():
                    raise
                audio_segments = [{"start": 0.0, "end": 0.0, "text": f"[Chyba audio přepisu: {audio_err}]"}]

            if use_hf:
                # Uvolnit Whisper z VRAM, ať se Vision model vejde celý do GPU (jinak přetékání do sdílené RAM)
                unload_fn = getattr(transcriber, "unload", None)
                if callable(unload_fn):
                    try:
                        unload_fn()
                    except Exception:
                        pass
                self.hf_backend.preload_async(hf_model_id, precision=precision, progress_callback=progress_callback)

        if backend_type == BACKEND_OPENAI_SERVER:
            if api_base_url and api_base_url.rstrip("/") != self.api_backend.base_url:
                self.api_backend.base_url = api_base_url.rstrip("/")
                self.api_backend.last_models = []  # nový server -> znovu načíst seznam modelů
            # Pro OpenAI API server držíme menší max_frames_per_window, aby nepřetekl kontext GGUF serveru
            eff_max_frames = min(max_frames_per_window, 24)
        else:
            eff_max_frames = max_frames_per_window

        windows = compute_analysis_windows(duration_sec, window_sec=window_sec, overlap_sec=2.0)
        all_events: List[Dict[str, Any]] = []
        raw_window_outputs: List[Dict[str, Any]] = []
        used_model_name = resolve_vision_model_id(model_id)
        if backend_type == BACKEND_OPENAI_SERVER and (not model_id or model_id in _HF_ONLY_MODEL_IDS):
            used_model_name = "Auto (lokální Vision server)"
        prev_context = ""
        window_errors: List[str] = []
        window_stats: List[Dict[str, Any]] = []

        num_win = len(windows)
        for w_idx, (w_start, w_end) in enumerate(windows):
            if cancel_event and cancel_event.is_set():
                raise RuntimeError("Vizuální analýza byla zrušena uživatelem.")

            base_frac = 0.14 + 0.82 * (w_idx / max(1, num_win))
            if progress_callback:
                progress_callback(
                    base_frac,
                    f"Extrahuji snímky {fname} — okno {w_idx + 1}/{num_win} "
                    f"[{format_tc_mmss(w_start)} - {format_tc_mmss(w_end)}]...",
                )

            try:
                frames, eff_fps = extract_video_frames_for_window(
                    video_path=video_path,
                    start_sec=w_start,
                    end_sec=w_end,
                    sample_fps=sample_fps,
                    max_side=max_side,
                    max_frames=eff_max_frames,
                )
            except Exception as frame_err:
                # Poškozený / nečitelný úsek videa nesmí shodit analýzu celého videa
                window_errors.append(f"[{format_tc_mmss(w_start)} - {format_tc_mmss(w_end)}] {frame_err}")
                continue
            if not frames:
                continue

            win_cuts = [c for c in scene_cuts if w_start <= c <= w_end]
            prompt = build_visual_analysis_prompt(
                prompt_mode=prompt_mode,
                output_language=output_language,
                window_start_sec=w_start,
                window_end_sec=w_end,
                total_duration_sec=duration_sec,
                custom_focus=custom_focus,
                previous_context=prev_context,
                scene_cuts_in_window=win_cuts,
            )

            if progress_callback:
                progress_callback(
                    min(0.95, base_frac + 0.40 / max(1, num_win)),
                    f"👁️ {used_model_name} analyzuje {len(frames)} snímků "
                    f"[{format_tc_mmss(w_start)} - {format_tc_mmss(w_end)}] ({w_idx + 1}/{num_win})...",
                )

            win_dur = max(0.5, w_end - w_start)
            max_new = auto_max_new_tokens(win_dur)
            t_win = time.time()
            if backend_type == BACKEND_OPENAI_SERVER:
                raw_reply, used_model_name = self.api_backend.describe_window(
                    frames=frames,
                    prompt=prompt,
                    model_id=model_id,
                    max_tokens=max_new,
                    window_end_sec=w_end,
                    window_duration_sec=win_dur,
                )
                win_stat: Dict[str, Any] = {
                    "frames": len(frames),
                    "loop_stopped": bool(getattr(self.api_backend, "last_loop_stopped", False)),
                }
            else:
                self.hf_backend.last_gen_stats = {}
                raw_reply, used_model_name = self.hf_backend.describe_window(
                    frames=frames,
                    prompt=prompt,
                    model_id=hf_model_id,
                    precision=precision,
                    sample_fps=eff_fps,
                    window_duration_sec=win_dur,
                    max_new_tokens=max_new,
                    progress_callback=progress_callback,
                    window_end_sec=w_end,
                )
                win_stat = dict(self.hf_backend.last_gen_stats or {})
            win_stat["window_sec"] = round(time.time() - t_win, 2)
            window_stats.append(win_stat)

            if progress_callback:
                speed_txt = ""
                if win_stat.get("new_tokens"):
                    speed_txt = f", {win_stat['new_tokens']} tokenů, {win_stat.get('tokens_per_sec', 0)} tok/s"
                loop_txt = " • zastavena smyčka opakování" if win_stat.get("loop_stopped") else ""
                progress_callback(
                    min(0.97, base_frac + 0.80 / max(1, num_win)),
                    f"✅ Okno {w_idx + 1}/{num_win} hotovo za {win_stat['window_sec']:.0f} s{speed_txt}{loop_txt}",
                )

            parsed_events = parse_timestamped_visual_events(
                raw_text=raw_reply,
                window_start_sec=w_start,
                window_end_sec=w_end,
                total_duration_sec=duration_sec,
            )
            raw_window_outputs.append({
                "window_start": w_start,
                "window_end": w_end,
                "frame_count": len(frames),
                "raw_text": raw_reply,
            })

            for ev in parsed_events:
                all_events.append(ev)
                if event_callback:
                    event_callback(ev)

            if parsed_events:
                prev_context = " ".join(ev["description"] for ev in parsed_events[-2:])

        if window_errors and not raw_window_outputs:
            raise RuntimeError(
                f"Z videa '{fname}' se nepodařilo vytáhnout žádné snímky k analýze:\n" + "\n".join(window_errors[:3])
            )

        final_events = deduplicate_window_events(all_events)
        elapsed = round(time.time() - t0, 2)

        result: Dict[str, Any] = {
            "file_name": fname,
            "file_path": os.path.abspath(video_path),
            "duration_sec": round(duration_sec, 2),
            "duration_tc": format_tc_mmss(duration_sec),
            "width": int(info.get("width") or 0),
            "height": int(info.get("height") or 0),
            "fps": round(float(info.get("fps") or 30.0), 3),
            "rotation": int(info.get("rotation") or 0),
            "backend": backend_type,
            "model": used_model_name,
            "prompt_mode": prompt_mode,
            "output_language": output_language,
            "sample_fps": float(sample_fps),
            "elapsed_sec": elapsed,
            "scene_cuts": scene_cuts,
            "events": final_events,
            "audio_transcript": audio_segments,
            "raw_windows": raw_window_outputs,
        }
        if window_errors:
            result["window_errors"] = window_errors

        # Výkonnostní diagnostika (pro rychlé odhalení CPU režimu / přetékání VRAM)
        perf: Dict[str, Any] = {"windows": window_stats}
        perf_warnings: List[str] = []
        if use_hf:
            perf["device"] = self.hf_backend.device_label
            perf["model_load_sec"] = self.hf_backend.load_seconds
            perf_warnings.extend(self.hf_backend.notices)
            tps = [w["tokens_per_sec"] for w in window_stats if w.get("tokens_per_sec")]
            if self.hf_backend.device_label.startswith("CPU"):
                perf_warnings.append(
                    "🐢 Vision model běžel na CPU (PyTorch nevidí NVIDIA GPU). Na RTX GPU je analýza 20–50× rychlejší — "
                    "spusťte 'setup_vision_ai.bat' (nainstaluje PyTorch s CUDA 12.8) nebo použijte Lokální API Server."
                )
            elif tps and (sum(tps) / len(tps)) < 8.0:
                perf_warnings.append(
                    f"🐢 GPU generovalo jen ~{sum(tps) / len(tps):.1f} tokenů/s (běžně 25–60 tok/s). Nejčastější příčina: "
                    "plná VRAM a přetékání do sdílené RAM (zavřete model v Bionic/LM Studiu, DaVinci apod.) "
                    "nebo zvolte přesnost '4-bit NF4'."
                )
        result["perf"] = perf
        if perf_warnings:
            result["perf_warnings"] = perf_warnings

        if progress_callback:
            progress_callback(
                1.0,
                f"✅ {fname}: rozpoznáno {len(final_events)} vizuálních událostí a {len(scene_cuts)} střihů ({elapsed} s).",
            )
        return result

    def analyze_batch(
        self,
        video_paths: List[str],
        output_dir: Optional[str] = None,
        skip_existing: bool = True,
        auto_save: bool = True,
        save_formats: Tuple[str, ...] = ("json", "md", "srt", "edl"),
        progress_callback: Optional[Callable[[float, str], None]] = None,
        video_done_callback: Optional[Callable[[int, int, Dict[str, Any], bool], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        **analyze_kwargs,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, str], List[str]]:
        """
        Zpracuje dávku videí (např. celou složku záběrů z kamery):
        - Podporuje přeskakování již dříve analyzovaných videí (`skip_existing=True` -> načte existující `.visual_log.json`)
        - Průběžně ukládá výsledky po každém videu (odolné vůči přerušení!)
        - Na závěr vygeneruje `_AI_EDITING_MASTER_INDEX.json` a `_AI_EDITING_MASTER_INDEX.md`.
        Vrací (results, master_index_paths, errors).
        """
        results: List[Dict[str, Any]] = []
        errors: List[str] = []
        total = len(video_paths)
        if total == 0:
            return [], {}, ["Nebyly nalezeny žádné video soubory ke zpracování."]

        for idx, vpath in enumerate(video_paths, start=1):
            if cancel_event and cancel_event.is_set():
                break

            fname = os.path.basename(vpath)
            target_dir = output_dir if (output_dir and os.path.isdir(output_dir)) else os.path.dirname(vpath)
            existing_json = os.path.join(target_dir, f"{Path(vpath).stem}.visual_log.json")

            # Resume: přeskočit video, pokud už jeho .visual_log.json existuje a je platný
            if skip_existing and os.path.isfile(existing_json):
                try:
                    with open(existing_json, "r", encoding="utf-8") as f:
                        cached_res = json.load(f)
                    if isinstance(cached_res, dict) and "events" in cached_res:
                        results.append(cached_res)
                        if progress_callback:
                            progress_callback(idx / total, f"[{idx}/{total}] ⏭️ Přeskočeno (již hotovo): {fname}")
                        if video_done_callback:
                            video_done_callback(idx, total, cached_res, True)
                        continue
                except Exception:
                    pass

            def _per_video_prog(frac: float, msg: str, i=idx, fn=fname):
                overall = ((i - 1) + frac) / total
                if progress_callback:
                    progress_callback(overall, f"[{i}/{total}] {fn} — {msg}")

            try:
                res = self.analyze_video(
                    video_path=vpath,
                    progress_callback=_per_video_prog,
                    cancel_event=cancel_event,
                    **analyze_kwargs,
                )
                if auto_save:
                    saved_paths = save_video_visual_log(
                        res,
                        output_dir=target_dir,
                        save_json=("json" in save_formats),
                        save_md=("md" in save_formats),
                        save_srt=("srt" in save_formats),
                        save_edl=("edl" in save_formats),
                    )
                    res["saved_files"] = saved_paths
                results.append(res)
                if video_done_callback:
                    video_done_callback(idx, total, res, False)
            except Exception as e:
                if cancel_event and cancel_event.is_set():
                    break
                errors.append(f"{fname}: {e}")

        master_paths: Dict[str, str] = {}
        if auto_save and results and len(video_paths) >= 1:
            master_dir = output_dir if (output_dir and os.path.isdir(output_dir)) else os.path.dirname(video_paths[0])
            if len(results) > 1 or output_dir:
                master_paths = save_batch_master_index(results, master_dir)

        return results, master_paths, errors
