import os
import re
import sys
import json
import copy
import threading
import subprocess
from pathlib import Path
from tkinter import filedialog, messagebox, colorchooser
import customtkinter as ctk

import voltino_theme as vl

try:
    from tkinterdnd2 import TkinterDnD, DND_FILES
    HAS_DND = True
except ImportError:
    HAS_DND = False

from media_engine import (
    probe_media_info,
    check_nvenc_available,
    get_hardware_summary,
    build_audio_command,
    build_video_command,
    run_ffmpeg_with_progress,
)
from ai_engine import (
    WhisperTranscriber,
    BionicStudioClient,
    TranscriptionResult,
    format_timestamp_short,
    detect_bionic_server_url,
)
from youtube_engine import fetch_youtube_info, download_youtube_media
from reels_engine import (
    ReelsSubtitleStyle,
    REELS_STYLE_PRESETS,
    KARAOKE_MODE_COLOR,
    KARAOKE_MODE_COLOR_POP,
    KARAOKE_MODE_WORD_BUILD,
    KARAOKE_MODE_NONE,
    parse_time_input,
    group_words_into_reels_chunks,
    format_chunks_for_editor,
    parse_chunks_from_editor,
    sanitize_chunks_timing,
    shift_chunks_timing,
    apply_glossary_to_chunks,
    search_and_replace_chunks,
    import_subtitles_file,
    analyze_subtitle_quality,
    correct_chunks_with_gemma,
    render_style_preview_image,
    render_reels_video_overlay,
)
from vision_engine import (
    VISION_SERVER_MODEL_KEYWORDS,
    BACKEND_HF_LOCAL,
    BACKEND_OPENAI_SERVER,
    PROMPT_MODE_AI_EDITING,
    PROMPT_MODE_CAPRL_OFFICIAL,
    PROMPT_MODE_BROLL_FAST,
    VISION_MODEL_CATALOG,
    VideoVisualAnalyzer,
    check_local_vlm_dependencies,
    resolve_vision_model_id,
    collect_videos_from_folder,
    video_log_to_markdown,
    video_log_to_srt,
    video_log_to_edl_markers,
    save_video_visual_log,
    save_batch_master_index,
    format_tc_mmss,
)

# Nastavení vzhledu: VoltinoLabs design system (tmavé téma, jantarový akcent)
vl.apply_theme()

# Názvy záložek (používají se i pro programové přepínání)
TAB_AUDIO = "Audio"
TAB_VIDEO = "Video"
TAB_YT = "YouTube"
TAB_REELS = "Reels titulky"
TAB_VISION = "Vizuální log"
TAB_AI = "AI přepis"
TAB_ACTID = "TVC / ACTID"
TAB_HELP = "Návod"

# Oddělení procesu od výchozí ikony pythonw.exe na hlavním panelu Windows (Taskbar)
if os.name == "nt":
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("BionicStudio.MediaAudioStudio.App")
    except Exception:
        pass

SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json")
APP_ERROR_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_errors.log")


def _log_app_error(text: str):
    """Zapíše chybu do app_errors.log (pod pythonw.exe neexistuje konzole, kam by se traceback vypsal)."""
    try:
        import datetime
        with open(APP_ERROR_LOG, "a", encoding="utf-8") as f:
            f.write(f"\n===== {datetime.datetime.now().isoformat(timespec='seconds')} =====\n{text.rstrip()}\n")
    except Exception:
        pass


# Pod pythonw.exe (zástupce na Ploše / run.bat) jsou sys.stdout a sys.stderr None. Knihovny jako
# HuggingFace Transformers, tqdm nebo Faster-Whisper pak při výpisu průběhu padají na
# „'NoneType' object has no attribute 'write'“. Přesměrujeme je proto do log souboru / do prázdna.
# Výstup konzole se ukládá do app_console.log (přepisuje se při každém spuštění).
if sys.stderr is None or sys.stdout is None:
    try:
        _console_stream = open(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_console.log"),
            "w",
            encoding="utf-8",
            errors="replace",
            buffering=1,
        )
    except Exception:
        _console_stream = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = _console_stream
    if sys.stderr is None:
        sys.stderr = _console_stream


def _thread_excepthook(args):
    if args.exc_type is SystemExit:
        return
    import traceback
    _log_app_error(
        f"Výjimka ve vlákně {getattr(args.thread, 'name', '?')}:\n"
        + "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
    )


threading.excepthook = _thread_excepthook

SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".flv", ".wmv", ".m4v", ".ts"}
SUPPORTED_AUDIO_EXTS = {".mp3", ".aac", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".wma"}
ALL_SUPPORTED_EXTS = SUPPORTED_VIDEO_EXTS | SUPPORTED_AUDIO_EXTS

KARAOKE_MODE_OPTIONS = [
    "Karaoke: Barva aktivního slova (Čisté bez poskakování)",
    "Karaoke: Barva + Pop zvětšení aktivního slova",
    "Postupné odkrývání slov (Word-by-word build)",
    "Celý blok najednou (Bez karaoke)",
]

VISION_BACKEND_OPTIONS = [
    "Lokální GPU (PyTorch / HuggingFace — CapRL-Video-4B & Qwen3-VL)",
    "Lokální API Server (Bionic Studio / LM Studio / Ollama / vLLM)",
]

VISION_SOURCE_OPTIONS = [
    "Aktuálně vybrané video (vlevo)",
    "Všechna videa ve frontě (vlevo)",
    "Celá složka videí (dávkové zpracování)",
]

VISION_PROMPT_MODE_OPTIONS = [
    "AI Video Editing Log (Detailní záběry, kamera, objekty, OCR)",
    "CapRL-Video-4B Oficiální Dense Prompt (Max. přesnost času)",
    "Rychlý B-roll Index (Kompaktní třídění velkých složek)",
]


def _karaoke_label_to_mode(label: str) -> str:
    if "Postupné" in label:
        return KARAOKE_MODE_WORD_BUILD
    if "Bez karaoke" in label or "najednou" in label:
        return KARAOKE_MODE_NONE
    if "Pop" in label:
        return KARAOKE_MODE_COLOR_POP
    return KARAOKE_MODE_COLOR


class BaseWindow(ctk.CTk, TkinterDnD.DnDWrapper if HAS_DND else object):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        vl.load_fonts()
        if HAS_DND:
            try:
                self.TkdndVersion = TkinterDnD._require(self)
            except Exception:
                pass


class BionicMediaStudioApp(BaseWindow):
    def __init__(self):
        super().__init__()

        self.title("Bionic Media & Audio Studio — Pro AI Subtitle & Media Suite")
        self.geometry("1340x890")
        self.minsize(1140, 770)
        self._apply_app_icon()
        # CustomTkinter přepisuje ikonu okna po 200 ms, proto ji znovu nastavíme po 220 ms a 550 ms
        self.after(220, self._apply_app_icon)
        self.after(550, self._apply_app_icon)

        # Stav aplikace
        self.files: list[str] = []
        self.selected_file: str | None = None
        self.selected_file_info: dict = {}
        self.output_dir: str = ""
        self.is_busy: bool = False
        self.cancel_event = threading.Event()
        self.nvenc_available = False

        self.transcriber = WhisperTranscriber()
        self.last_transcription: TranscriptionResult | None = None
        self.bionic_client = BionicStudioClient()

        # Stav pro Reels Titulky & Video Overlay
        self.reels_chunks: list[dict] = []
        self.reels_chunks_before_gemma: list[dict] = []
        self.reels_last_gemma_changes: list[dict] = []
        self.reels_last_qa: dict = {}
        self.reels_primary_hex: str = "#FFFFFF"
        self.reels_highlight_hex: str = "#FFE600"
        self.reels_outline_hex: str = "#000000"

        # Stav pro Vizuální AI Log (Qwen3-VL & CapRL-Video-4B)
        self.visual_analyzer = VideoVisualAnalyzer()
        self.visual_results: list[dict] = []
        self.visual_folder_path: str = ""

        self._load_settings()
        self._build_ui()
        self._setup_drag_and_drop()
        self.protocol("WM_DELETE_WINDOW", self._on_closing)

        # Automatický test Bionic Studio připojení, detekce hardwaru a Vision AI backendu na pozadí.
        # Spouští se až po startu mainloop (self.after), jinak `self.after()` z vlákna padá na
        # „RuntimeError: main thread is not in main loop“ a stavové štítky zůstanou viset.
        self.after(200, lambda: threading.Thread(target=self._refresh_bionic_status_bg, daemon=True).start())
        self.after(250, lambda: threading.Thread(target=self._refresh_hardware_badge_bg, daemon=True).start())
        self.after(300, self._start_vision_status_refresh)

    def report_callback_exception(self, exc, val, tb):
        """Neošetřená chyba v Tk callbacku: zalogovat a ukázat ji místo tichého „zaseknutí“ pod pythonw.exe."""
        import traceback
        details = "".join(traceback.format_exception(exc, val, tb))
        _log_app_error(details)
        try:
            if self.is_busy:
                self._set_busy(False, f"Neočekávaná chyba: {val}")
        except Exception:
            pass
        try:
            messagebox.showerror(
                "Neočekávaná chyba",
                f"{exc.__name__}: {val}\n\nPodrobnosti byly zapsány do:\n{APP_ERROR_LOG}",
            )
        except Exception:
            pass

    def _on_closing(self):
        self._save_settings()
        try:
            self.visual_analyzer.unload_local_model()
        except Exception:
            pass
        self.destroy()

    def _refresh_hardware_badge_bg(self):
        hw = get_hardware_summary()
        self.nvenc_available = bool(hw.get("nvenc_available"))
        badge = hw.get("badge_text", "Lokální akcelerace připravena")
        self.after(0, lambda b=badge: self.lbl_hw_badge.configure(text=vl.strip_emoji(b)))

    def _apply_app_icon(self):
        """Nastaví vlastní ikonu aplikace do titulkového pruhu i na hlavní panel Windows (Taskbar)."""
        ico_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_icon.ico")
        if not os.path.exists(ico_path):
            try:
                from generate_icon import create_app_icon
                create_app_icon(ico_path)
            except Exception:
                return

        try:
            self.iconbitmap(default=ico_path)
            self.iconbitmap(ico_path)
        except Exception:
            pass

        try:
            from PIL import Image, ImageTk
            img = Image.open(ico_path)
            self._icon_photos = [
                ImageTk.PhotoImage(img.resize((256, 256), Image.Resampling.LANCZOS)),
                ImageTk.PhotoImage(img.resize((64, 64), Image.Resampling.LANCZOS)),
                ImageTk.PhotoImage(img.resize((48, 48), Image.Resampling.LANCZOS)),
                ImageTk.PhotoImage(img.resize((32, 32), Image.Resampling.LANCZOS)),
                ImageTk.PhotoImage(img.resize((16, 16), Image.Resampling.LANCZOS)),
            ]
            self.wm_iconphoto(True, *self._icon_photos)
        except Exception:
            pass

        if os.name == "nt":
            try:
                import ctypes
                user32 = ctypes.windll.user32
                LR_LOADFROMFILE = 0x00000010
                IMAGE_ICON = 1
                WM_SETICON = 0x0080
                ICON_SMALL = 0
                ICON_BIG = 1
                GCLP_HICON = -14
                GCLP_HICONSM = -34
                GA_ROOT = 2

                hicon_big = user32.LoadImageW(None, ico_path, IMAGE_ICON, 256, 256, LR_LOADFROMFILE)
                hicon_small = user32.LoadImageW(None, ico_path, IMAGE_ICON, 32, 32, LR_LOADFROMFILE)

                hwnd = self.winfo_id()
                parent_hwnd = user32.GetParent(hwnd)
                root_hwnd = user32.GetAncestor(hwnd, GA_ROOT)

                for target_hwnd in {hwnd, parent_hwnd, root_hwnd}:
                    if target_hwnd:
                        if hicon_big:
                            user32.SendMessageW(target_hwnd, WM_SETICON, ICON_BIG, hicon_big)
                            if hasattr(user32, "SetClassLongPtrW"):
                                user32.SetClassLongPtrW(target_hwnd, GCLP_HICON, hicon_big)
                        if hicon_small:
                            user32.SendMessageW(target_hwnd, WM_SETICON, ICON_SMALL, hicon_small)
                            if hasattr(user32, "SetClassLongPtrW"):
                                user32.SetClassLongPtrW(target_hwnd, GCLP_HICONSM, hicon_small)
            except Exception:
                pass

    def _load_settings(self):
        detected_url = detect_bionic_server_url()
        self.settings = {
            "bionic_url": detected_url,
            "bionic_api_key": "lm-studio",
            "bionic_llm_model": "Auto (Gemma / Výchozí)",
            "whisper_model": "Bionic Studio: whisper-large-v3-turbo (Lokální model - bez stahování)",
            "whisper_device": "GPU - NVIDIA CUDA (FP16)",
            "whisper_lang": "Auto (Automatická detekce)",
            "whisper_enhance_speech": True,
            "whisper_anti_hallucination": True,
            "custom_glossary": "DaVinci Resolve, Bionic Studio, RTX 5060 Ti, workflow, setup, overlay",
            "output_dir": "",
            # Uložená nastavení Reels titulků
            "reels_words": "2–3 slova (Dynamické Reels / TikTok - Doporučeno)",
            "reels_font": "Arial Black",
            "reels_fontsize": "76 px (Doporučeno pro Reels)",
            "reels_primary_hex": "#FFFFFF",
            "reels_highlight_hex": "#FFE600",
            "reels_outline_hex": "#000000",
            "reels_outline": "6 px (Výrazný Reels obrys)",
            "reels_pos": "Dole (Reels standard)",
            "reels_marginv": "260 px (Safe Zone)",
            "reels_karaoke_mode": KARAOKE_MODE_OPTIONS[0],
            "reels_caps": True,
            "reels_pop": True,
            "reels_box": False,
            "reels_safe_zone": False,
            "reels_res": "9:16 Vertikální - 1080x1920 (Full HD Reels / TikTok / Shorts)",
            "reels_fps": "Podle zdrojového videa (Auto FPS)",
            "reels_export_mode": "DaVinci Resolve Overlay: Průhledné .MOV (ProRes 4444 Alpha — nejlepší pro DaVinci V2)",
            "reels_burn_crop": False,
            "custom_presets": {},
            # Uložená nastavení Vizuálního AI Logu (Qwen3-VL & CapRL-Video-4B)
            "vision_source": VISION_SOURCE_OPTIONS[0],
            "vision_folder_path": "",
            "vision_folder_recursive": True,
            "vision_skip_existing": True,
            "vision_backend": VISION_BACKEND_OPTIONS[0],
            "vision_hf_model": list(VISION_MODEL_CATALOG.keys())[0],
            "vision_custom_model": "",
            "vision_api_url": detected_url,
            "vision_api_model": "Auto (Qwen3-VL / CapRL)",
            "vision_precision": "Auto BF16 (RTX 5060 Ti 16GB — Doporučeno)",
            "vision_prompt_mode": VISION_PROMPT_MODE_OPTIONS[0],
            "vision_lang": "Čeština (cs)",
            "vision_fps": "1.0 fps (Doporučeno — přesnost 1 s)",
            "vision_window": "45 s (Doporučeno — celý B-roll najednou)",
            "vision_res": "560 px (Vyvážené — Doporučeno)",
            "vision_detect_cuts": True,
            "vision_include_audio": False,
            "vision_auto_save": True,
        }
        if os.path.exists(SETTINGS_FILE):
            try:
                with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                    if saved.get("bionic_url") == "http://localhost:1234/v1" and detected_url != "http://localhost:1234/v1":
                        saved["bionic_url"] = detected_url
                    if "Doporučeno pro RTX 5060 Ti" in saved.get("whisper_model", ""):
                        saved["whisper_model"] = "Bionic Studio: whisper-large-v3-turbo (Lokální model - bez stahování)"
                    if "RTX 5060 Ti 16GB FP16" in saved.get("whisper_device", ""):
                        saved["whisper_device"] = "GPU - NVIDIA CUDA (FP16)"
                    self.settings.update(saved)
            except Exception:
                pass
        self.output_dir = self.settings.get("output_dir", "")
        self.visual_folder_path = self.settings.get("vision_folder_path", "")
        self.reels_primary_hex = self.settings.get("reels_primary_hex", "#FFFFFF")
        self.reels_highlight_hex = self.settings.get("reels_highlight_hex", "#FFE600")
        self.reels_outline_hex = self.settings.get("reels_outline_hex", "#000000")
        self.bionic_client = BionicStudioClient(
            base_url=self.settings["bionic_url"],
            api_key=self.settings["bionic_api_key"],
        )

    def _save_settings(self):
        try:
            bionic_url = self.entry_bionic_url.get().strip()
            self.settings["bionic_url"] = bionic_url
            if bionic_url:
                self.bionic_client.base_url = bionic_url.rstrip("/")
            self.settings["bionic_llm_model"] = self.combo_bionic_model.get()
            self.settings["whisper_model"] = self.combo_whisper_model.get()
            self.settings["whisper_device"] = self.combo_whisper_device.get()
            self.settings["whisper_lang"] = self.combo_whisper_lang.get()
            self.settings["whisper_enhance_speech"] = bool(self.chk_reels_enhance.get())
            self.settings["whisper_anti_hallucination"] = bool(self.chk_reels_antihall.get())
            self.settings["custom_glossary"] = self.entry_reels_glossary.get().strip()
            self.settings["output_dir"] = self.output_dir

            # Uložit také kompletní nastavení vzhledu Reels
            self.settings["reels_words"] = self.combo_reels_words.get()
            self.settings["reels_font"] = self.combo_reels_font.get()
            self.settings["reels_fontsize"] = self.combo_reels_fontsize.get()
            self.settings["reels_primary_hex"] = self.reels_primary_hex
            self.settings["reels_highlight_hex"] = self.reels_highlight_hex
            self.settings["reels_outline_hex"] = self.reels_outline_hex
            self.settings["reels_outline"] = self.combo_reels_outline.get()
            self.settings["reels_pos"] = self.combo_reels_pos.get()
            self.settings["reels_marginv"] = self.combo_reels_marginv.get()
            self.settings["reels_karaoke_mode"] = self.combo_reels_karaoke_mode.get()
            self.settings["reels_caps"] = bool(self.chk_reels_caps.get())
            self.settings["reels_pop"] = bool(self.chk_reels_pop.get())
            self.settings["reels_box"] = bool(self.chk_reels_box.get())
            self.settings["reels_safe_zone"] = bool(self.chk_reels_safezone.get())
            self.settings["reels_res"] = self.combo_reels_res.get()
            self.settings["reels_fps"] = self.combo_reels_fps.get()
            self.settings["reels_export_mode"] = self.combo_reels_export_mode.get()
            self.settings["reels_burn_crop"] = bool(self.chk_reels_burn_crop.get())

            # Uložit nastavení Vizuálního AI Logu (Qwen3-VL & CapRL-Video-4B)
            self.settings["vision_source"] = self.combo_vision_source.get()
            self.settings["vision_folder_path"] = self.entry_vision_folder.get().strip()
            self.settings["vision_folder_recursive"] = bool(self.chk_vision_recursive.get())
            self.settings["vision_skip_existing"] = bool(self.chk_vision_skip_existing.get())
            self.settings["vision_backend"] = self.combo_vision_backend.get()
            self.settings["vision_hf_model"] = self.combo_vision_hf_model.get()
            self.settings["vision_custom_model"] = self.entry_vision_custom_model.get().strip()
            self.settings["vision_api_url"] = self.entry_vision_api_url.get().strip()
            self.settings["vision_api_model"] = self.combo_vision_api_model.get()
            self.settings["vision_precision"] = self.combo_vision_precision.get()
            self.settings["vision_prompt_mode"] = self.combo_vision_mode.get()
            self.settings["vision_lang"] = self.combo_vision_lang.get()
            self.settings["vision_fps"] = self.combo_vision_fps.get()
            self.settings["vision_window"] = self.combo_vision_window.get()
            self.settings["vision_res"] = self.combo_vision_res.get()
            self.settings["vision_detect_cuts"] = bool(self.chk_vision_cuts.get())
            self.settings["vision_include_audio"] = bool(self.chk_vision_audio.get())
            self.settings["vision_auto_save"] = bool(self.chk_vision_autosave.get())

            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(self.settings, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=0, minsize=340)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # ==================== HORNÍ HLAVIČKA ====================
        header = ctk.CTkFrame(self, height=64, corner_radius=0, fg_color=vl.BG_RAISED)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        header.grid_columnconfigure(1, weight=1)

        # Spodní vlasová linka hlavičky (color-line)
        ctk.CTkFrame(header, height=1, corner_radius=0, fg_color=vl.LINE).grid(
            row=2, column=0, columnspan=3, sticky="ew"
        )

        brand = ctk.CTkFrame(header, fg_color="transparent")
        brand.grid(row=0, column=0, padx=24, pady=(14, 0), sticky="w")
        ctk.CTkLabel(brand, text="Voltino", font=vl.font("ui"), text_color=vl.TEXT).pack(side="left")
        ctk.CTkLabel(brand, text="Labs", font=vl.font("ui"), text_color=vl.ACCENT).pack(side="left")
        ctk.CTkLabel(
            brand,
            text="  ·  " + vl.kicker("Media & Audio Studio"),
            font=vl.font("kicker"),
            text_color=vl.ACCENT_SOFT,
        ).pack(side="left")

        title_lbl = ctk.CTkLabel(
            header,
            text="Bionic Media & Audio Studio",
            font=vl.font("app-title"),
            text_color=vl.TEXT,
        )
        title_lbl.grid(row=1, column=0, padx=24, pady=(0, 14), sticky="w")

        sub_lbl = ctk.CTkLabel(
            header,
            text="Audio a video · Reels ProRes Alpha · Whisper Turbo + Gemma 4 · Vizuální AI log (CapRL-Video-4B, Qwen3-VL)",
            font=vl.font("small"),
            text_color=vl.MUTED,
        )
        sub_lbl.grid(row=1, column=1, padx=(14, 0), pady=(4, 14), sticky="w")

        self.lbl_hw_badge = ctk.CTkLabel(
            header,
            text="Detekuji GPU / NVENC…",
            font=vl.font("small-strong"),
            **vl.badge("accent"),
            padx=12,
            pady=6,
        )
        self.lbl_hw_badge.grid(row=0, column=2, rowspan=2, padx=24, pady=(14, 12), sticky="e")

        # ==================== LEVÝ PANEL (SOUBORY & DRAG AND DROP) ====================
        left_panel = ctk.CTkFrame(self, width=340, **vl.card("raised"))
        left_panel.grid(row=1, column=0, padx=(16, 8), pady=12, sticky="nsew")
        left_panel.grid_rowconfigure(2, weight=1)
        left_panel.grid_columnconfigure(0, weight=1)

        # Drop zóna
        self.drop_frame = ctk.CTkFrame(
            left_panel,
            height=115,
            corner_radius=vl.RADIUS_MD,
            border_width=1,
            border_color=vl.blend(vl.ACCENT, vl.SURFACE, 0.45),
            fg_color=vl.SURFACE,
        )
        self.drop_frame.grid(row=0, column=0, padx=12, pady=(12, 8), sticky="ew")
        self.drop_frame.grid_propagate(False)
        self.drop_frame.grid_columnconfigure(0, weight=1)

        drop_title = ctk.CTkLabel(
            self.drop_frame,
            text="Přetáhněte soubory sem\nMP4, MOV, MKV · AAC, MP3, WAV, FLAC",
            font=vl.font("ui"),
            text_color=vl.TEXT,
            justify="center",
        )
        drop_title.grid(row=0, column=0, padx=10, pady=(14, 6))

        btn_row = ctk.CTkFrame(self.drop_frame, fg_color="transparent")
        btn_row.grid(row=1, column=0, pady=(2, 10))

        self.btn_add_files = ctk.CTkButton(
            btn_row,
            text="Vybrat soubory",
            width=135,
            **vl.button("primary"),
            height=30,
            command=self._on_add_files,
        )
        self.btn_add_files.pack(side="left", padx=4)

        self.btn_clear_files = ctk.CTkButton(
            btn_row,
            text="Vyčistit seznam",
            width=125,
            height=30,
            **vl.button("secondary"),
            command=self._on_clear_files,
        )
        self.btn_clear_files.pack(side="left", padx=4)

        # Nadpis seznamu
        self.lbl_queue_count = ctk.CTkLabel(
            left_panel,
            text=vl.kicker("Fronta souborů · 0"),
            font=vl.font("kicker"),
            text_color=vl.ACCENT_SOFT,
            anchor="w",
        )
        self.lbl_queue_count.grid(row=1, column=0, padx=14, pady=(4, 2), sticky="ew")

        # Scrollovací seznam souborů
        self.file_list_frame = ctk.CTkScrollableFrame(
            left_panel, corner_radius=vl.RADIUS_MD, fg_color=vl.BG, border_width=1, border_color=vl.LINE
        )
        self.file_list_frame.grid(row=2, column=0, padx=12, pady=4, sticky="nsew")
        self.file_list_frame.grid_columnconfigure(0, weight=1)

        # Detail vybraného souboru
        self.info_box = ctk.CTkFrame(left_panel, **vl.card())
        self.info_box.grid(row=3, column=0, padx=12, pady=(6, 8), sticky="ew")
        self.lbl_file_info = ctk.CTkLabel(
            self.info_box,
            text="Žádný soubor není vybrán.\nPřidejte video nebo audio výše.",
            font=vl.font("small"),
            justify="left",
            anchor="w",
            wraplength=295,
        )
        self.lbl_file_info.pack(padx=10, pady=8, fill="x")

        # Výstupní složka
        out_frame = ctk.CTkFrame(left_panel, fg_color="transparent")
        out_frame.grid(row=4, column=0, padx=12, pady=(2, 12), sticky="ew")
        out_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            out_frame,
            text=vl.kicker("Výstupní složka"),
            font=vl.font("kicker"),
            text_color=vl.ACCENT_SOFT,
            anchor="w",
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 4))

        self.entry_out_dir = ctk.CTkEntry(out_frame, placeholder_text="Prázdné = vedle zdrojového souboru")
        self.entry_out_dir.grid(row=1, column=0, sticky="ew", padx=(0, 4))
        if self.output_dir:
            self.entry_out_dir.insert(0, self.output_dir)

        btn_pick_dir = ctk.CTkButton(out_frame, text="...", width=34, command=self._on_pick_output_dir)
        btn_pick_dir.grid(row=1, column=1, padx=(0, 4))

        btn_open_dir = ctk.CTkButton(
            out_frame,
            text="Otevřít",
            width=64,
            **vl.button("secondary", on=vl.BG_RAISED),
            command=self._on_open_output_dir,
        )
        btn_open_dir.grid(row=1, column=2)

        # ==================== PRAVÝ PANEL (ZÁLOŽKY) ====================
        self.tabview = ctk.CTkTabview(
            self,
            **vl.card("raised"),
            segmented_button_fg_color=vl.BG,
            segmented_button_selected_color=vl.ACCENT_TINT_STRONG,
            segmented_button_selected_hover_color=vl.blend(vl.ACCENT, vl.BG_RAISED, 0.26),
            segmented_button_unselected_color=vl.BG,
            segmented_button_unselected_hover_color=vl.SURFACE,
            text_color=vl.TEXT,
        )
        self.tabview._segmented_button.configure(font=vl.font("ui"), height=34)
        self.tabview.grid(row=1, column=1, padx=(8, 16), pady=12, sticky="nsew")

        self.tab_audio = self.tabview.add(TAB_AUDIO)
        self.tab_video = self.tabview.add(TAB_VIDEO)
        self.tab_yt = self.tabview.add(TAB_YT)
        self.tab_reels = self.tabview.add(TAB_REELS)
        self.tab_vision = self.tabview.add(TAB_VISION)
        self.tab_ai = self.tabview.add(TAB_AI)
        self.tab_actid = self.tabview.add(TAB_ACTID)
        self.tab_help = self.tabview.add(TAB_HELP)

        self._build_tab_audio()
        self._build_tab_video()
        self._build_tab_youtube()
        self._build_tab_reels()
        self._build_tab_vision()
        self._build_tab_ai()
        self._build_tab_actid()
        self._build_tab_help()

        # ==================== SPODNÍ STAVOVÝ ŘÁDEK & PROGRESS ====================
        bottom_bar = ctk.CTkFrame(self, height=58, corner_radius=0, fg_color=vl.BG_RAISED)
        bottom_bar.grid(row=2, column=0, columnspan=2, sticky="ew")
        bottom_bar.grid_columnconfigure(0, weight=1)

        ctk.CTkFrame(bottom_bar, height=1, corner_radius=0, fg_color=vl.LINE).grid(
            row=0, column=0, columnspan=2, sticky="new"
        )
        self.lbl_status = ctk.CTkLabel(
            bottom_bar,
            text="Připraveno. Přetáhněte soubory do levého panelu nebo klikněte na Vybrat soubory.",
            font=vl.font("small"),
            text_color=vl.MUTED,
            anchor="w",
        )
        self.lbl_status.grid(row=0, column=0, padx=20, pady=(8, 2), sticky="ew")

        self.progress_bar = ctk.CTkProgressBar(bottom_bar, height=4)
        self.progress_bar.grid(row=1, column=0, padx=20, pady=(2, 10), sticky="ew")
        self.progress_bar.set(0.0)

        self.btn_cancel = ctk.CTkButton(
            bottom_bar,
            text="Zrušit úlohu",
            width=120,
            **vl.button("danger", on=vl.BG_RAISED),
            state="disabled",
            command=self._on_cancel_task,
        )
        self.btn_cancel.grid(row=0, column=1, rowspan=2, padx=20, pady=10)

    # ------------------------------------------------------------------
    # ZÁLOŽKA 1: EXTRAKCE & KONVERZE AUDIA
    # ------------------------------------------------------------------
    def _build_tab_audio(self):
        tab = self.tab_audio
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_columnconfigure(1, weight=1)

        intro = ctk.CTkFrame(tab, **vl.card("note"))
        intro.grid(row=0, column=0, columnspan=2, padx=14, pady=(10, 14), sticky="ew")
        ctk.CTkLabel(
            intro,
            text=(
                "Zde můžete extrahovat zvuk z jakéhokoliv videa (MP4, MOV, MKV, AVI, WEBM) nebo "
                "vzájemně převádět audio formáty mezi sebou (např. AAC ⇄ MP3 ⇄ WAV ⇄ FLAC ⇄ M4A ⇄ OGG)."
            ),
            font=vl.font("body"),
            wraplength=720,
            justify="left",
        ).pack(padx=14, pady=10, anchor="w")

        # Levý sloupec nastavení
        col1 = ctk.CTkFrame(tab, corner_radius=10)
        col1.grid(row=1, column=0, padx=(14, 7), pady=6, sticky="nsew")
        col1.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(col1, text="1. Cílový audio formát:", font=vl.font("card-title")).pack(
            padx=16, pady=(16, 6), anchor="w"
        )
        self.combo_audio_fmt = ctk.CTkOptionMenu(
            col1,
            values=[
                "mp3 (Univerzální MP3 - libmp3lame)",
                "aac (Pokročilý kodek AAC - .aac)",
                "m4a (Apple / AAC kontejner - .m4a)",
                "wav (Bezztrátový nekomprimovaný PCM 16-bit)",
                "flac (Bezztrátový komprimovaný FLAC)",
                "ogg (Ogg Vorbis)",
                "opus (Moderní vysokoúčinný Opus)",
            ],
            height=36,
            command=self._on_audio_fmt_change,
        )
        self.combo_audio_fmt.pack(padx=16, pady=(0, 14), fill="x")

        ctk.CTkLabel(col1, text="2. Kvalita / Bitrate:", font=vl.font("card-title")).pack(
            padx=16, pady=(4, 6), anchor="w"
        )
        self.combo_audio_bitrate = ctk.CTkOptionMenu(
            col1,
            values=[
                "320k (Maximální studiová kvalita)",
                "256k (Vysoká kvalita)",
                "192k (Doporučený standard)",
                "128k (Dobrá kvalita / menší soubor)",
                "96k (Kompaktní - mluvené slovo)",
                "64k (Minimální velikost)",
            ],
            height=36,
        )
        self.combo_audio_bitrate.set("192k (Doporučený standard)")
        self.combo_audio_bitrate.pack(padx=16, pady=(0, 16), fill="x")

        # Pravý sloupec nastavení
        col2 = ctk.CTkFrame(tab, corner_radius=10)
        col2.grid(row=1, column=1, padx=(7, 14), pady=6, sticky="nsew")
        col2.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(col2, text="3. Vzorkovací frekvence (Sample Rate):", font=vl.font("card-title")).pack(
            padx=16, pady=(16, 6), anchor="w"
        )
        self.combo_audio_sr = ctk.CTkOptionMenu(
            col2,
            values=["Původní", "48000 Hz (DVD / Video standard)", "44100 Hz (CD standard)", "22050 Hz", "16000 Hz (Hlas / AI)"],
            height=36,
        )
        self.combo_audio_sr.pack(padx=16, pady=(0, 14), fill="x")

        ctk.CTkLabel(col2, text="4. Zvukové kanály:", font=vl.font("card-title")).pack(
            padx=16, pady=(4, 6), anchor="w"
        )
        self.combo_audio_ch = ctk.CTkOptionMenu(
            col2,
            values=["Původní", "Stereo (2.0)", "Mono (1.0)"],
            height=36,
        )
        self.combo_audio_ch.pack(padx=16, pady=(0, 14), fill="x")

        self.chk_audio_norm = ctk.CTkCheckBox(
            col2,
            text="Vyrovnat hlasitost (EBU R128 Loudness Normalization)",
            font=vl.font("body"),
        )
        self.chk_audio_norm.pack(padx=16, pady=(6, 16), anchor="w")

        # Spouštěcí tlačítka
        act_frame = ctk.CTkFrame(tab, fg_color="transparent")
        act_frame.grid(row=2, column=0, columnspan=2, padx=14, pady=24, sticky="ew")
        act_frame.grid_columnconfigure(0, weight=1)

        self.btn_run_audio = ctk.CTkButton(
            act_frame,
            text="Extrahovat / Převést Audio (všechny soubory ve frontě)",
            height=50,
            font=vl.font("ui-lg"),
            **vl.button("primary"),
            command=self._start_audio_conversion,
        )
        self.btn_run_audio.grid(row=0, column=0, sticky="ew")

    def _on_audio_fmt_change(self, choice: str):
        fmt = choice.split(" ")[0].lower()
        if fmt in {"wav", "flac"}:
            self.combo_audio_bitrate.configure(state="disabled")
        else:
            self.combo_audio_bitrate.configure(state="normal")

    # ------------------------------------------------------------------
    # ZÁLOŽKA 2: KONVERZE VIDEA (MP4 <-> MOV <-> MKV...)
    # ------------------------------------------------------------------
    def _build_tab_video(self):
        tab = self.tab_video
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_columnconfigure(1, weight=1)

        intro = ctk.CTkFrame(tab, **vl.card("note"))
        intro.grid(row=0, column=0, columnspan=2, padx=14, pady=(10, 14), sticky="ew")
        ctk.CTkLabel(
            intro,
            text=(
                "Převádějte video soubory mezi formáty MP4, MOV, MKV, WEBM a AVI.\n"
                "• Režim 'Stream Copy' změní kontejner (např. MOV ⇄ MP4) během 1 sekundy bez jakékoliv ztráty kvality.\n"
                "• Režim 'NVIDIA NVENC' využije hardwarový enkodér vaší RTX 5060 Ti pro ultra-rychlou rekompresi."
            ),
            font=vl.font("body"),
            wraplength=720,
            justify="left",
        ).pack(padx=14, pady=10, anchor="w")

        col1 = ctk.CTkFrame(tab, corner_radius=10)
        col1.grid(row=1, column=0, padx=(14, 7), pady=6, sticky="nsew")
        col1.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(col1, text="1. Cílový video formát:", font=vl.font("card-title")).pack(
            padx=16, pady=(16, 6), anchor="w"
        )
        self.combo_video_fmt = ctk.CTkOptionMenu(
            col1,
            values=[
                "mp4 (Univerzální MPEG-4 Part 14)",
                "mov (Apple QuickTime Movie)",
                "mkv (Matroska Multimedia Container)",
                "webm (WebM Video VP9)",
                "avi (Audio Video Interleave)",
            ],
            height=36,
        )
        self.combo_video_fmt.pack(padx=16, pady=(0, 14), fill="x")

        ctk.CTkLabel(col1, text="2. Režim enkódování / Akcelerace:", font=vl.font("card-title")).pack(
            padx=16, pady=(4, 6), anchor="w"
        )
        enc_modes = [
            "Stream Copy (Bleskový převod bez rekomprese)",
            "GPU: NVIDIA NVENC H.264 (RTX 5060 Ti)",
            "GPU: NVIDIA NVENC HEVC / H.265 (RTX 5060 Ti)",
            "CPU: x264 (Ryzen 9600 Software Encode)",
        ]
        self.combo_video_mode = ctk.CTkOptionMenu(col1, values=enc_modes, height=36)
        self.combo_video_mode.pack(padx=16, pady=(0, 16), fill="x")

        col2 = ctk.CTkFrame(tab, corner_radius=10)
        col2.grid(row=1, column=1, padx=(7, 14), pady=6, sticky="nsew")
        col2.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(col2, text="3. Kvalita obrazu (při rekompresi):", font=vl.font("card-title")).pack(
            padx=16, pady=(16, 6), anchor="w"
        )
        self.combo_video_quality = ctk.CTkOptionMenu(
            col2,
            values=[
                "Bezztrátová / Maximální (CRF 15 / CQ 15)",
                "Vysoká kvalita (CRF 19 / CQ 19)",
                "Vyvážená kvalita a velikost (CRF 23 / CQ 23)",
                "Menší soubor (CRF 28 / CQ 28)",
            ],
            height=36,
        )
        self.combo_video_quality.set("Vysoká kvalita (CRF 19 / CQ 19)")
        self.combo_video_quality.pack(padx=16, pady=(0, 14), fill="x")

        ctk.CTkLabel(col2, text="4. Změna rozlišení:", font=vl.font("card-title")).pack(
            padx=16, pady=(4, 6), anchor="w"
        )
        self.combo_video_res = ctk.CTkOptionMenu(
            col2,
            values=["Původní", "1080p (Full HD)", "720p (HD)", "480p (SD)"],
            height=36,
        )
        self.combo_video_res.pack(padx=16, pady=(0, 16), fill="x")

        act_frame = ctk.CTkFrame(tab, fg_color="transparent")
        act_frame.grid(row=2, column=0, columnspan=2, padx=14, pady=24, sticky="ew")
        act_frame.grid_columnconfigure(0, weight=1)

        self.btn_run_video = ctk.CTkButton(
            act_frame,
            text="Převést Video soubory (MP4 ⇄ MOV / MKV / WEBM / AVI)",
            height=50,
            font=vl.font("ui-lg"),
            **vl.button("primary"),
            command=self._start_video_conversion,
        )
        self.btn_run_video.grid(row=0, column=0, sticky="ew")

    # ------------------------------------------------------------------
    # ZÁLOŽKA 2.5: YOUTUBE STAHOVAČ (MP4 / MOV / AUDIO)
    # ------------------------------------------------------------------
    def _build_tab_youtube(self):
        tab = self.tab_yt
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_columnconfigure(1, weight=1)

        intro = ctk.CTkFrame(tab, **vl.card("note"))
        intro.grid(row=0, column=0, columnspan=2, padx=14, pady=(10, 12), sticky="ew")
        ctk.CTkLabel(
            intro,
            text=(
                "Stahujte videa nebo samotný zvuk přímo z YouTube podle odkazu do formátů MP4, MOV, MKV, MP3, AAC nebo WAV.\n"
                "• Po stažení se soubor automaticky přidá do levé fronty, takže z něj můžete hned udělat AI přepis nebo konverzi!"
            ),
            font=vl.font("body"),
            wraplength=720,
            justify="left",
        ).pack(padx=14, pady=10, anchor="w")

        # Pole pro vložení odkazu
        url_frame = ctk.CTkFrame(tab, corner_radius=10)
        url_frame.grid(row=1, column=0, columnspan=2, padx=14, pady=6, sticky="ew")
        url_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            url_frame,
            text="Odkaz na YouTube video (URL):",
            font=vl.font("card-title"),
        ).grid(row=0, column=0, columnspan=3, padx=16, pady=(14, 6), sticky="w")

        self.entry_yt_url = ctk.CTkEntry(
            url_frame,
            placeholder_text="https://www.youtube.com/watch?v=... nebo https://youtu.be/...",
            height=38,
            font=vl.font("body"),
        )
        self.entry_yt_url.grid(row=1, column=0, padx=(16, 6), pady=(0, 12), sticky="ew")

        btn_paste_yt = ctk.CTkButton(
            url_frame,
            text="Vložit ze schránky",
            width=140,
            height=38,
            **vl.button("secondary"),
            command=self._on_paste_yt_url,
        )
        btn_paste_yt.grid(row=1, column=1, padx=4, pady=(0, 12))

        self.btn_probe_yt = ctk.CTkButton(
            url_frame,
            text="Načíst info o videu",
            width=155,
            height=38,
            command=self._on_probe_yt_url,
        )
        self.btn_probe_yt.grid(row=1, column=2, padx=(4, 16), pady=(0, 12))

        self.lbl_yt_info = ctk.CTkLabel(
            url_frame,
            text="Zadejte YouTube odkaz výše pro zobrazení názvu, délky a kanálu.",
            font=vl.font("body"),
            text_color=vl.MUTED,
            anchor="w",
            justify="left",
        )
        self.lbl_yt_info.grid(row=2, column=0, columnspan=3, padx=16, pady=(0, 12), sticky="ew")

        # Nastavení formátu a kvality
        col1 = ctk.CTkFrame(tab, corner_radius=10)
        col1.grid(row=2, column=0, padx=(14, 7), pady=6, sticky="nsew")
        col1.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(col1, text="1. Cílový formát stažení:", font=vl.font("card-title")).pack(
            padx=16, pady=(16, 6), anchor="w"
        )
        self.combo_yt_fmt = ctk.CTkOptionMenu(
            col1,
            values=[
                "mp4 (Video MP4 - H.264 / AAC - univerzální)",
                "mov (Video Apple QuickTime .MOV)",
                "mkv (Video Matroska .MKV)",
                "mp3 (Pouze zvuk .MP3 - 192 kbps)",
                "aac (Pouze zvuk .AAC - 192 kbps)",
                "wav (Pouze zvuk .WAV - bezztrátový)",
            ],
            height=36,
        )
        self.combo_yt_fmt.pack(padx=16, pady=(0, 16), fill="x")

        col2 = ctk.CTkFrame(tab, corner_radius=10)
        col2.grid(row=2, column=1, padx=(7, 14), pady=6, sticky="nsew")
        col2.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(col2, text="2. Maximální rozlišení videa:", font=vl.font("card-title")).pack(
            padx=16, pady=(16, 6), anchor="w"
        )
        self.combo_yt_res = ctk.CTkOptionMenu(
            col2,
            values=[
                "1080p (Full HD - ideální pro MP4/MOV)",
                "Nejvyšší dostupná (4K / 1440p / 1080p)",
                "1440p (2K QHD)",
                "720p (HD)",
                "480p (SD - menší soubor)",
            ],
            height=36,
        )
        self.combo_yt_res.pack(padx=16, pady=(0, 16), fill="x")

        # Možnost automaticky přidat do fronty
        opts_frame = ctk.CTkFrame(tab, fg_color="transparent")
        opts_frame.grid(row=3, column=0, columnspan=2, padx=16, pady=(8, 4), sticky="ew")

        self.chk_yt_auto_queue = ctk.CTkCheckBox(
            opts_frame,
            text="Po stažení automaticky přidat soubor do levé fronty a vybrat jej (pro okamžitý AI přepis nebo úpravy)",
            font=vl.font("body"),
        )
        self.chk_yt_auto_queue.select()
        self.chk_yt_auto_queue.pack(anchor="w")

        # Tlačítko stáhnout
        act_frame = ctk.CTkFrame(tab, fg_color="transparent")
        act_frame.grid(row=4, column=0, columnspan=2, padx=14, pady=16, sticky="ew")
        act_frame.grid_columnconfigure(0, weight=1)

        self.btn_run_yt = ctk.CTkButton(
            act_frame,
            text="Stáhnout z YouTube (MP4 / MOV / Audio)",
            height=50,
            font=vl.font("ui-lg"),
            **vl.button("primary"),
            command=self._start_youtube_download,
        )
        self.btn_run_yt.grid(row=0, column=0, sticky="ew")

    # ------------------------------------------------------------------
    # ZÁLOŽKA 2.8: REELS TITULKY, GEMMA 4 OPRAVA & DAVINCI OVERLAY
    # ------------------------------------------------------------------
    def _build_tab_reels(self):
        tab = self.tab_reels
        tab.grid_columnconfigure(0, weight=5)
        tab.grid_columnconfigure(1, weight=6)
        tab.grid_rowconfigure(0, weight=1)

        # ==================== LEVÁ ČÁST: AI PIPELINE, SLOVNÍK, QA & EDITOR ====================
        left_col = ctk.CTkFrame(tab, corner_radius=10)
        left_col.grid(row=0, column=0, padx=(8, 5), pady=6, sticky="nsew")
        left_col.grid_columnconfigure(0, weight=1)
        left_col.grid_rowconfigure(3, weight=1)

        # 1. Časové omezení (Trim)
        trim_frame = ctk.CTkFrame(left_col, **vl.card())
        trim_frame.grid(row=0, column=0, padx=10, pady=(8, 4), sticky="ew")
        trim_frame.grid_columnconfigure((1, 3, 5), weight=1)

        ctk.CTkLabel(
            trim_frame,
            text="Časový výřez videa (přesný na milisekundu — nepovinné):",
            font=vl.font("small-strong"),
        ).grid(row=0, column=0, columnspan=6, padx=10, pady=(6, 3), sticky="w")

        ctk.CTkLabel(trim_frame, text="Od:", font=vl.font("small")).grid(row=1, column=0, padx=(10, 4), pady=(0, 6), sticky="w")
        self.entry_reels_start = ctk.CTkEntry(trim_frame, width=68, height=26, placeholder_text="00:00")
        self.entry_reels_start.insert(0, "00:00")
        self.entry_reels_start.grid(row=1, column=1, padx=2, pady=(0, 6), sticky="ew")

        ctk.CTkLabel(trim_frame, text="Do:", font=vl.font("small")).grid(row=1, column=2, padx=(8, 4), pady=(0, 6), sticky="w")
        self.entry_reels_end = ctk.CTkEntry(trim_frame, width=68, height=26, placeholder_text="Konec")
        self.entry_reels_end.insert(0, "Konec")
        self.entry_reels_end.grid(row=1, column=3, padx=2, pady=(0, 6), sticky="ew")

        self.combo_reels_timeline_mode = ctk.CTkOptionMenu(
            trim_frame,
            values=[
                "Začít od 00:00 (Oříznutý klip)",
                "Původní čas videa (Celá stopa)",
            ],
            height=26,
            width=175,
            font=vl.font("small"),
        )
        self.combo_reels_timeline_mode.grid(row=1, column=4, columnspan=2, padx=(8, 10), pady=(0, 6), sticky="ew")

        # 2. Nastavení AI Přepisu (Whisper Turbo) + Slovník + Kontextová oprava (Gemma 4 12B)
        ai_cfg = ctk.CTkFrame(left_col, **vl.card())
        ai_cfg.grid(row=1, column=0, padx=10, pady=4, sticky="ew")
        ai_cfg.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(ai_cfg, text="Slova na titulek:", font=vl.font("small-strong")).grid(
            row=0, column=0, padx=(10, 6), pady=(6, 3), sticky="w"
        )
        words_opts = [
            "2–3 slova (Dynamické Reels / TikTok - Doporučeno)",
            "1 slovo (Hormozi Flash styl)",
            "4–5 slov (Krátké věty)",
            "6–8 slov (Delší řádky)",
        ]
        self.combo_reels_words = ctk.CTkOptionMenu(
            ai_cfg,
            values=words_opts,
            height=26,
            font=vl.font("small"),
        )
        if self.settings.get("reels_words") in words_opts:
            self.combo_reels_words.set(self.settings["reels_words"])
        self.combo_reels_words.grid(row=0, column=1, padx=(0, 10), pady=(6, 3), sticky="ew")

        ctk.CTkLabel(ai_cfg, text="Kontext / Téma:", font=vl.font("small-strong")).grid(
            row=1, column=0, padx=(10, 6), pady=3, sticky="w"
        )
        self.entry_reels_hint = ctk.CTkEntry(
            ai_cfg,
            height=26,
            placeholder_text="Volitelné: Téma videa (navede Whisper i Gemmu 4 pro méně přeslechů)...",
            font=vl.font("small"),
        )
        self.entry_reels_hint.grid(row=1, column=1, padx=(0, 10), pady=3, sticky="ew")

        ctk.CTkLabel(ai_cfg, text="Slovník / Opravy:", font=vl.font("small-strong")).grid(
            row=2, column=0, padx=(10, 6), pady=3, sticky="w"
        )
        self.entry_reels_glossary = ctk.CTkEntry(
            ai_cfg,
            height=26,
            placeholder_text="Pojmy nebo opravy: DaVinci Resolve, da vinči -> DaVinci, setap -> setup",
            font=vl.font("small"),
        )
        if self.settings.get("custom_glossary"):
            self.entry_reels_glossary.insert(0, self.settings["custom_glossary"])
        self.entry_reels_glossary.grid(row=2, column=1, padx=(0, 10), pady=3, sticky="ew")

        # Přepínače kvality přepisu
        qual_row = ctk.CTkFrame(ai_cfg, fg_color="transparent")
        qual_row.grid(row=3, column=0, columnspan=2, padx=10, pady=(3, 6), sticky="ew")

        self.chk_reels_use_gemma = ctk.CTkCheckBox(
            qual_row,
            text="Oprava Gemma 4",
            font=vl.font("small-strong"),
        )
        self.chk_reels_use_gemma.select()
        self.chk_reels_use_gemma.pack(side="left", padx=(0, 10))

        self.chk_reels_enhance = ctk.CTkCheckBox(
            qual_row,
            text="Čištění hlasu",
            font=vl.font("small"),
        )
        if self.settings.get("whisper_enhance_speech", True):
            self.chk_reels_enhance.select()
        self.chk_reels_enhance.pack(side="left", padx=(0, 10))

        self.chk_reels_antihall = ctk.CTkCheckBox(
            qual_row,
            text="Anti-halucinace",
            font=vl.font("small"),
        )
        if self.settings.get("whisper_anti_hallucination", True):
            self.chk_reels_antihall.select()
        self.chk_reels_antihall.pack(side="left")

        # Tlačítka pro AI přepis a opravu
        ai_btns = ctk.CTkFrame(left_col, fg_color="transparent")
        ai_btns.grid(row=2, column=0, padx=10, pady=3, sticky="ew")
        ai_btns.grid_columnconfigure(0, weight=1)

        self.btn_reels_transcribe = ctk.CTkButton(
            ai_btns,
            text="1. Přepsat (Whisper Turbo) + Opravit (Gemma 4)",
            height=36,
            font=vl.font("ui"),
            **vl.button("primary"),
            command=self._start_reels_transcribe_and_correct,
        )
        self.btn_reels_transcribe.grid(row=0, column=0, padx=(0, 4), sticky="ew")

        self.btn_reels_recorrect = ctk.CTkButton(
            ai_btns,
            text="Opravit v Gemma 4",
            width=155,
            height=36,
            font=vl.font("ui"),
            **vl.button("secondary"),
            command=self._start_reels_gemma_only,
        )
        self.btn_reels_recorrect.grid(row=0, column=1)

        # 3. Textový editor časovaných Reels bloků + profesionální nástrojová lišta + QA panel
        ed_frame = ctk.CTkFrame(left_col, corner_radius=8)
        ed_frame.grid(row=3, column=0, padx=10, pady=(4, 8), sticky="nsew")
        ed_frame.grid_columnconfigure(0, weight=1)
        ed_frame.grid_rowconfigure(2, weight=1)

        ed_head = ctk.CTkFrame(ed_frame, fg_color="transparent")
        ed_head.grid(row=0, column=0, padx=8, pady=(6, 2), sticky="ew")

        ctk.CTkLabel(
            ed_head,
            text="Časované Reels titulky:",
            font=vl.font("small-strong"),
        ).pack(side="left")

        ed_tools = ctk.CTkFrame(ed_frame, fg_color="transparent")
        ed_tools.grid(row=1, column=0, padx=8, pady=(0, 4), sticky="ew")

        ctk.CTkButton(
            ed_tools,
            text="Import",
            width=72,
            height=24,
            font=vl.font("small"),
            **vl.button("secondary"),
            command=self._on_import_reels_subtitles,
        ).pack(side="left", padx=(0, 3))

        ctk.CTkButton(
            ed_tools,
            text="Nahradit",
            width=78,
            height=24,
            font=vl.font("small"),
            **vl.button("secondary"),
            command=self._open_find_replace_dialog,
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            ed_tools,
            text="Časování",
            width=82,
            height=24,
            font=vl.font("small"),
            **vl.button("secondary"),
            command=self._on_fix_reels_timing,
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            ed_tools,
            text="±ms",
            width=56,
            height=24,
            font=vl.font("small"),
            **vl.button("secondary"),
            command=self._open_shift_timing_dialog,
        ).pack(side="left", padx=3)

        self.btn_reels_diff = ctk.CTkButton(
            ed_tools,
            text="Opravy / QA",
            width=92,
            height=24,
            font=vl.font("small"),
            **vl.button("secondary"),
            command=self._open_diff_and_qa_dialog,
        )
        self.btn_reels_diff.pack(side="left", padx=3)

        self.btn_reels_undo = ctk.CTkButton(
            ed_tools,
            text="↩ Zpět",
            width=58,
            height=24,
            font=vl.font("small"),
            **vl.button("secondary"),
            state="disabled",
            command=self._undo_reels_gemma,
        )
        self.btn_reels_undo.pack(side="right")

        self.txt_reels_editor = ctk.CTkTextbox(
            ed_frame,
            font=vl.font("code"),
            wrap="word",
        )
        self.txt_reels_editor.grid(row=2, column=0, padx=8, pady=(2, 4), sticky="nsew")
        self.txt_reels_editor.bind("<KeyRelease>", lambda _e: self._on_reels_editor_edited())
        self.txt_reels_editor.insert(
            "1.0",
            "[00:00.20 -> 00:01.50] Ukázka dynamických titulků\n"
            "[00:01.50 -> 00:03.10] pro Reels a DaVinci Resolve!\n\n"
            "Jak na to:\n"
            "1. Vyberte vlevo video/audio (nebo naimportujte hotové .SRT/.VTT/.ASS tlačítkem 'Import').\n"
            "2. Do pole 'Slovník / Opravy' můžete zadat pojmy i pravidla (např. da vinči -> DaVinci Resolve).\n"
            "3. Klikněte na '1. Přepsat (Whisper Turbo) + Opravit (Gemma 4)' — kontrola kvality (QA) hned ukáže případná nejistá slova!",
        )

        # Lišta automatické diagnostiky kvality titulků (QA)
        self.lbl_reels_qa = ctk.CTkLabel(
            ed_frame,
            text="QA Diagnostika: Připraveno k přepisu nebo importu titulků.",
            font=vl.font("small"),
            text_color=vl.MUTED,
            anchor="w",
        )
        self.lbl_reels_qa.grid(row=3, column=0, padx=10, pady=(0, 6), sticky="ew")

        # ==================== PRAVÁ ČÁST: NÁHLED, PRESETY, STYL & DAVINCI EXPORT ====================
        right_col = ctk.CTkFrame(tab, corner_radius=10)
        right_col.grid(row=0, column=1, padx=(5, 8), pady=6, sticky="nsew")
        right_col.grid_columnconfigure(0, weight=1)
        right_col.grid_rowconfigure(1, weight=1)

        # Živý náhled nahoře vpravo
        preview_box = ctk.CTkFrame(right_col, **vl.card("well"))
        preview_box.grid(row=0, column=0, padx=10, pady=(8, 4), sticky="ew")
        preview_box.grid_columnconfigure(0, weight=1)

        self.lbl_reels_preview = ctk.CTkLabel(preview_box, text="")
        self.lbl_reels_preview.grid(row=0, column=0, padx=6, pady=6)

        # Scrollovací panel nastavení vzhledu a exportu
        style_scroll = ctk.CTkScrollableFrame(right_col, corner_radius=8)
        style_scroll.grid(row=1, column=0, padx=10, pady=4, sticky="nsew")
        style_scroll.grid_columnconfigure((0, 1), weight=1)

        # Řádek 0: Šablony vzhledu (1-Click Presets)
        ctk.CTkLabel(
            style_scroll,
            text="Šablona vzhledu (Preset jedním kliknutím):",
            font=vl.font("ui"),
        ).grid(row=0, column=0, columnspan=2, padx=8, pady=(4, 2), sticky="w")

        preset_row = ctk.CTkFrame(style_scroll, fg_color="transparent")
        preset_row.grid(row=1, column=0, columnspan=2, padx=8, pady=(0, 8), sticky="ew")
        preset_row.grid_columnconfigure(0, weight=1)

        all_preset_names = self._get_all_preset_names()
        self.combo_reels_preset = ctk.CTkOptionMenu(
            preset_row,
            values=all_preset_names,
            height=30,
            command=self._apply_reels_preset,
        )
        self.combo_reels_preset.set("— Vyberte šablonu vzhledu —")
        self.combo_reels_preset.grid(row=0, column=0, padx=(0, 6), sticky="ew")

        ctk.CTkButton(
            preset_row,
            text="Uložit styl",
            width=96,
            height=30,
            **vl.button("secondary"),
            command=self._save_custom_reels_preset,
        ).grid(row=0, column=1)

        # Řádek 1: Font & Velikost písma
        ctk.CTkLabel(style_scroll, text="Font (Písmo):", font=vl.font("ui")).grid(
            row=2, column=0, padx=8, pady=(4, 2), sticky="w"
        )
        ctk.CTkLabel(style_scroll, text="Velikost písma:", font=vl.font("ui")).grid(
            row=2, column=1, padx=8, pady=(4, 2), sticky="w"
        )

        font_opts = [
            "Arial Black",
            "Impact",
            "Segoe UI Bold",
            "Trebuchet MS",
            "Verdana",
            "Tahoma",
            "Franklin Gothic Medium",
            "Calibri",
            "Consolas",
            "Comic Sans MS",
        ]
        self.combo_reels_font = ctk.CTkOptionMenu(
            style_scroll,
            values=font_opts,
            height=30,
            command=lambda _: self._update_reels_preview(),
        )
        if self.settings.get("reels_font") in font_opts:
            self.combo_reels_font.set(self.settings["reels_font"])
        self.combo_reels_font.grid(row=3, column=0, padx=8, pady=(0, 8), sticky="ew")

        fontsize_opts = [
            "52 px (Menší)",
            "64 px (Střední)",
            "76 px (Doporučeno pro Reels)",
            "88 px (Velké)",
            "100 px (Extra výrazné)",
            "115 px (Obří Hormozi styl)",
        ]
        self.combo_reels_fontsize = ctk.CTkOptionMenu(
            style_scroll,
            values=fontsize_opts,
            height=30,
            command=lambda _: self._update_reels_preview(),
        )
        self.combo_reels_fontsize.set(
            self.settings.get("reels_fontsize")
            if self.settings.get("reels_fontsize") in fontsize_opts
            else "76 px (Doporučeno pro Reels)"
        )
        self.combo_reels_fontsize.grid(row=3, column=1, padx=8, pady=(0, 8), sticky="ew")

        # Řádek 2: Hlavní barva textu & Barva zvýrazněného slova (Karaoke)
        ctk.CTkLabel(style_scroll, text="Hlavní barva textu:", font=vl.font("ui")).grid(
            row=4, column=0, padx=8, pady=(4, 2), sticky="w"
        )
        ctk.CTkLabel(style_scroll, text="Barva aktivního slova (Karaoke):", font=vl.font("ui")).grid(
            row=4, column=1, padx=8, pady=(4, 2), sticky="w"
        )

        p_col_frame = ctk.CTkFrame(style_scroll, fg_color="transparent")
        p_col_frame.grid(row=5, column=0, padx=8, pady=(0, 8), sticky="ew")
        p_col_frame.grid_columnconfigure(0, weight=1)

        self.combo_reels_pcolor = ctk.CTkOptionMenu(
            p_col_frame,
            values=[
                "Bílá (#FFFFFF)",
                "Žlutá (#FFD700)",
                "Azurová (#00FFFF)",
                "Světle zelená (#4ADE80)",
                "Oranžová (#FF8800)",
                "Růžová (#F472B6)",
            ],
            height=30,
            command=self._on_preset_pcolor,
        )
        self._sync_color_dropdown(self.combo_reels_pcolor, self.reels_primary_hex)
        self.combo_reels_pcolor.grid(row=0, column=0, padx=(0, 4), sticky="ew")
        self.btn_pick_pcolor = ctk.CTkButton(
            p_col_frame, text="…", width=34, height=30, command=lambda: self._pick_reels_color("primary")
        )
        self.btn_pick_pcolor.grid(row=0, column=1)

        h_col_frame = ctk.CTkFrame(style_scroll, fg_color="transparent")
        h_col_frame.grid(row=5, column=1, padx=8, pady=(0, 8), sticky="ew")
        h_col_frame.grid_columnconfigure(0, weight=1)

        self.combo_reels_hcolor = ctk.CTkOptionMenu(
            h_col_frame,
            values=[
                "Žlutá (#FFE600)",
                "Zářivě zelená (#00FF66)",
                "Azurová (#00E5FF)",
                "Červeno-růžová (#FF3366)",
                "Oranžová (#FF6600)",
                "Bílá (#FFFFFF)",
            ],
            height=30,
            command=self._on_preset_hcolor,
        )
        self._sync_color_dropdown(self.combo_reels_hcolor, self.reels_highlight_hex)
        self.combo_reels_hcolor.grid(row=0, column=0, padx=(0, 4), sticky="ew")
        self.btn_pick_hcolor = ctk.CTkButton(
            h_col_frame, text="…", width=34, height=30, command=lambda: self._pick_reels_color("highlight")
        )
        self.btn_pick_hcolor.grid(row=0, column=1)

        # Řádek 3: Obrys (Tloušťka + Barva) & Pozice na obrazovce
        ctk.CTkLabel(style_scroll, text="Tloušťka a barva obrysu:", font=vl.font("ui")).grid(
            row=6, column=0, padx=8, pady=(4, 2), sticky="w"
        )
        ctk.CTkLabel(style_scroll, text="Pozice a výška titulků:", font=vl.font("ui")).grid(
            row=6, column=1, padx=8, pady=(4, 2), sticky="w"
        )

        o_col_frame = ctk.CTkFrame(style_scroll, fg_color="transparent")
        o_col_frame.grid(row=7, column=0, padx=8, pady=(0, 8), sticky="ew")
        o_col_frame.grid_columnconfigure(0, weight=1)

        outline_opts = [
            "6 px (Výrazný Reels obrys)",
            "8 px (Extra silný obrys)",
            "4 px (Střední obrys)",
            "2 px (Jemný obrys)",
            "0 px (Bez obrysu)",
        ]
        self.combo_reels_outline = ctk.CTkOptionMenu(
            o_col_frame,
            values=outline_opts,
            height=30,
            command=lambda _: self._update_reels_preview(),
        )
        if self.settings.get("reels_outline") in outline_opts:
            self.combo_reels_outline.set(self.settings["reels_outline"])
        self.combo_reels_outline.grid(row=0, column=0, padx=(0, 4), sticky="ew")
        self.btn_pick_ocolor = ctk.CTkButton(
            o_col_frame, text="…", width=34, height=30, command=lambda: self._pick_reels_color("outline")
        )
        self.btn_pick_ocolor.grid(row=0, column=1)

        pos_frame = ctk.CTkFrame(style_scroll, fg_color="transparent")
        pos_frame.grid(row=7, column=1, padx=8, pady=(0, 8), sticky="ew")
        pos_frame.grid_columnconfigure((0, 1), weight=1)

        pos_opts = [
            "Dole (Reels standard)",
            "Uprostřed obrazovky (Center)",
            "Horní třetina (Top)",
        ]
        self.combo_reels_pos = ctk.CTkOptionMenu(
            pos_frame,
            values=pos_opts,
            height=30,
            command=lambda _: self._update_reels_preview(),
        )
        if self.settings.get("reels_pos") in pos_opts:
            self.combo_reels_pos.set(self.settings["reels_pos"])
        self.combo_reels_pos.grid(row=0, column=0, padx=(0, 3), sticky="ew")

        marginv_opts = [
            "260 px (Safe Zone)",
            "380 px (Výše)",
            "160 px (Níže)",
            "80 px (U kraje)",
        ]
        self.combo_reels_marginv = ctk.CTkOptionMenu(
            pos_frame,
            values=marginv_opts,
            height=30,
            command=lambda _: self._update_reels_preview(),
        )
        if self.settings.get("reels_marginv") in marginv_opts:
            self.combo_reels_marginv.set(self.settings["reels_marginv"])
        self.combo_reels_marginv.grid(row=0, column=1, padx=(3, 0), sticky="ew")

        # Řádek 4: Styl Karaoke / Animace
        ctk.CTkLabel(style_scroll, text="Režim Karaoke / Animace slov:", font=vl.font("ui")).grid(
            row=8, column=0, columnspan=2, padx=8, pady=(4, 2), sticky="w"
        )
        self.combo_reels_karaoke_mode = ctk.CTkOptionMenu(
            style_scroll,
            values=KARAOKE_MODE_OPTIONS,
            height=30,
            command=lambda _: self._update_reels_preview(),
        )
        if self.settings.get("reels_karaoke_mode") in KARAOKE_MODE_OPTIONS:
            self.combo_reels_karaoke_mode.set(self.settings["reels_karaoke_mode"])
        self.combo_reels_karaoke_mode.grid(row=9, column=0, columnspan=2, padx=8, pady=(0, 8), sticky="ew")

        # Řádek 5: Efekty (Checkboxes)
        fx_frame = ctk.CTkFrame(style_scroll, **vl.card())
        fx_frame.grid(row=10, column=0, columnspan=2, padx=8, pady=4, sticky="ew")
        fx_frame.grid_columnconfigure((0, 1), weight=1)

        self.chk_reels_caps = ctk.CTkCheckBox(
            fx_frame,
            text="VELKÁ PÍSMENA (ALL CAPS)",
            font=vl.font("small"),
            command=self._update_reels_preview,
        )
        if self.settings.get("reels_caps", True):
            self.chk_reels_caps.select()
        self.chk_reels_caps.grid(row=0, column=0, padx=10, pady=(8, 4), sticky="w")

        self.chk_reels_pop = ctk.CTkCheckBox(
            fx_frame,
            text="Pop-in animace při nástupu titulku",
            font=vl.font("small"),
        )
        if self.settings.get("reels_pop", True):
            self.chk_reels_pop.select()
        self.chk_reels_pop.grid(row=0, column=1, padx=10, pady=(8, 4), sticky="w")

        self.chk_reels_box = ctk.CTkCheckBox(
            fx_frame,
            text="Poloprůhledný tmavý box pod textem",
            font=vl.font("small"),
            command=self._update_reels_preview,
        )
        if self.settings.get("reels_box", False):
            self.chk_reels_box.select()
        self.chk_reels_box.grid(row=1, column=0, padx=10, pady=(2, 8), sticky="w")

        self.chk_reels_safezone = ctk.CTkCheckBox(
            fx_frame,
            text="Zobrazit Safe Zone v náhledu (Reels/TikTok)",
            font=vl.font("small"),
            command=self._update_reels_preview,
        )
        if self.settings.get("reels_safe_zone", False):
            self.chk_reels_safezone.select()
        self.chk_reels_safezone.grid(row=1, column=1, padx=10, pady=(2, 8), sticky="w")

        # Řádek 6: Rozlišení videa a FPS
        ctk.CTkLabel(style_scroll, text="Cílové rozlišení a poměr stran:", font=vl.font("ui")).grid(
            row=11, column=0, padx=8, pady=(8, 2), sticky="w"
        )
        ctk.CTkLabel(style_scroll, text="Snímková frekvence (FPS):", font=vl.font("ui")).grid(
            row=11, column=1, padx=8, pady=(8, 2), sticky="w"
        )

        res_opts = [
            "9:16 Vertikální - 1080x1920 (Full HD Reels / TikTok / Shorts)",
            "9:16 Vertikální - 2160x3840 (4K Reels / Shorts)",
            "16:9 Horizontální - 1920x1080 (Full HD YouTube / Klasické)",
            "16:9 Horizontální - 3840x2160 (4K YouTube)",
            "1:1 Čtverec - 1080x1080 (Instagram Feed)",
            "4:5 Portrét - 1080x1350 (Instagram Portrait)",
            "Podle zdrojového videa (Zachovat původní rozlišení)",
        ]
        self.combo_reels_res = ctk.CTkOptionMenu(
            style_scroll,
            values=res_opts,
            height=30,
            command=lambda _: self._update_reels_preview(),
        )
        if self.settings.get("reels_res") in res_opts:
            self.combo_reels_res.set(self.settings["reels_res"])
        self.combo_reels_res.grid(row=12, column=0, padx=8, pady=(0, 8), sticky="ew")

        fps_opts = [
            "Podle zdrojového videa (Auto FPS)",
            "30 fps (Standard)",
            "60 fps (Plynulý pohyb)",
            "25 fps (PAL)",
            "24 fps (Film)",
        ]
        self.combo_reels_fps = ctk.CTkOptionMenu(
            style_scroll,
            values=fps_opts,
            height=30,
        )
        if self.settings.get("reels_fps") in fps_opts:
            self.combo_reels_fps.set(self.settings["reels_fps"])
        self.combo_reels_fps.grid(row=12, column=1, padx=8, pady=(0, 8), sticky="ew")

        # Řádek 7: Režim exportu pro DaVinci Resolve / Přímé vypálení
        ctk.CTkLabel(
            style_scroll,
            text="Režim exportu (DaVinci Resolve Overlay nebo Přímé vypálení do videa):",
            font=vl.font("ui"),
        ).grid(row=13, column=0, columnspan=2, padx=8, pady=(4, 2), sticky="w")

        export_opts = [
            "DaVinci Resolve Overlay: Průhledné .MOV (ProRes 4444 Alpha — nejlepší pro DaVinci V2)",
            "DaVinci Resolve Overlay: Průhledné .MOV (QuickTime Animation qtrle Alpha)",
            "DaVinci Resolve Overlay: Černé pozadí .MP4 (Composite Mode -> Screen / Add)",
            "DaVinci Resolve Overlay: Zelené plátno .MP4 (Green Screen #00FF00 pro 3D Keyer)",
            "Přímé vypálení do videa: Hotové .MP4 s titulky přímo v obraze (Burn-in)",
            "Přímé vypálení do videa: Hotové .MOV s titulky přímo v obraze (Burn-in)",
            "Pouze titulkové soubory .ASS + .SRT + .VTT (pro přímý import do Subtitle Tracku)",
        ]
        self.combo_reels_export_mode = ctk.CTkOptionMenu(
            style_scroll,
            values=export_opts,
            height=32,
        )
        if self.settings.get("reels_export_mode") in export_opts:
            self.combo_reels_export_mode.set(self.settings["reels_export_mode"])
        self.combo_reels_export_mode.grid(row=14, column=0, columnspan=2, padx=8, pady=(0, 6), sticky="ew")

        self.chk_reels_burn_crop = ctk.CTkCheckBox(
            style_scroll,
            text="Při přímém vypálení (Burn-in) oříznout obraz na plný formát 9:16 (Center Crop bez černých pruhů)",
            font=vl.font("small"),
        )
        if self.settings.get("reels_burn_crop", False):
            self.chk_reels_burn_crop.select()
        self.chk_reels_burn_crop.grid(row=15, column=0, columnspan=2, padx=10, pady=(0, 10), sticky="w")

        # Hlavní tlačítko pro vygenerování Overlaye
        self.btn_reels_export = ctk.CTkButton(
            right_col,
            text="2. Vygenerovat Reels Video Overlay / Titulky",
            height=44,
            font=vl.font("ui-lg"),
            **vl.button("primary"),
            command=self._start_reels_export,
        )
        self.btn_reels_export.grid(row=2, column=0, padx=10, pady=(4, 8), sticky="ew")

        # Vykreslit výchozí náhled
        self._update_reels_preview()

    # ------------------------------------------------------------------
    # ZÁLOŽKA 2.9: VIZUÁLNÍ LOG VIDEA (QWEN3-VL / CAPRL-VIDEO-4B — AI EDITING)
    # ------------------------------------------------------------------
    def _build_tab_vision(self):
        tab = self.tab_vision
        tab.grid_columnconfigure(0, weight=5)
        tab.grid_columnconfigure(1, weight=6)
        tab.grid_rowconfigure(0, weight=1)

        # ==================== LEVÝ PANEL: KONFIGURACE LOKÁLNÍHO VLM & SLOŽKY ====================
        left_col = ctk.CTkFrame(tab, corner_radius=10)
        left_col.grid(row=0, column=0, padx=(8, 5), pady=6, sticky="nsew")
        left_col.grid_columnconfigure(0, weight=1)
        left_col.grid_rowconfigure(0, weight=1)

        cfg_scroll = ctk.CTkScrollableFrame(left_col, corner_radius=8)
        cfg_scroll.grid(row=0, column=0, padx=8, pady=(8, 4), sticky="nsew")
        cfg_scroll.grid_columnconfigure(0, weight=1)

        # --- Sekce 1: Zdroj videa / složky ---
        src_box = ctk.CTkFrame(cfg_scroll, **vl.card())
        src_box.grid(row=0, column=0, padx=4, pady=(2, 6), sticky="ew")
        src_box.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            src_box,
            text="1. Co analyzovat (jedno video, fronta nebo celá složka):",
            font=vl.font("ui"),
        ).grid(row=0, column=0, columnspan=2, padx=10, pady=(8, 4), sticky="w")

        self.combo_vision_source = ctk.CTkOptionMenu(
            src_box,
            values=VISION_SOURCE_OPTIONS,
            height=30,
            font=vl.font("small"),
        )
        if self.settings.get("vision_source") in VISION_SOURCE_OPTIONS:
            self.combo_vision_source.set(self.settings["vision_source"])
        self.combo_vision_source.grid(row=1, column=0, columnspan=2, padx=10, pady=(0, 6), sticky="ew")

        folder_row = ctk.CTkFrame(src_box, fg_color="transparent")
        folder_row.grid(row=2, column=0, columnspan=2, padx=10, pady=(0, 4), sticky="ew")
        folder_row.grid_columnconfigure(0, weight=1)

        self.entry_vision_folder = ctk.CTkEntry(
            folder_row,
            height=28,
            placeholder_text="Složka videí pro dávkový AI log (např. D:\\Záběry\\Projekt)...",
            font=vl.font("small"),
        )
        if self.settings.get("vision_folder_path"):
            self.entry_vision_folder.insert(0, self.settings["vision_folder_path"])
        self.entry_vision_folder.grid(row=0, column=0, padx=(0, 4), sticky="ew")

        ctk.CTkButton(
            folder_row,
            text="Složka",
            width=82,
            height=28,
            font=vl.font("small"),
            command=self._on_pick_vision_folder,
        ).grid(row=0, column=1)

        src_opts_row = ctk.CTkFrame(src_box, fg_color="transparent")
        src_opts_row.grid(row=3, column=0, columnspan=2, padx=10, pady=(2, 8), sticky="ew")

        self.chk_vision_recursive = ctk.CTkCheckBox(
            src_opts_row,
            text="Včetně podsložek",
            font=vl.font("small"),
        )
        if self.settings.get("vision_folder_recursive", True):
            self.chk_vision_recursive.select()
        self.chk_vision_recursive.pack(side="left", padx=(0, 12))

        self.chk_vision_skip_existing = ctk.CTkCheckBox(
            src_opts_row,
            text="Přeskočit již hotová videa (Resume)",
            font=vl.font("small"),
        )
        if self.settings.get("vision_skip_existing", True):
            self.chk_vision_skip_existing.select()
        self.chk_vision_skip_existing.pack(side="left")

        # --- Sekce 2: Lokální AI Engine & Model (Qwen3-VL / CapRL-Video-4B) ---
        mdl_box = ctk.CTkFrame(cfg_scroll, **vl.card())
        mdl_box.grid(row=1, column=0, padx=4, pady=6, sticky="ew")
        mdl_box.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            mdl_box,
            text="2. Lokální Vision AI Engine & Model (100 % u vás na PC):",
            font=vl.font("ui"),
        ).grid(row=0, column=0, padx=10, pady=(8, 4), sticky="w")

        self.combo_vision_backend = ctk.CTkOptionMenu(
            mdl_box,
            values=VISION_BACKEND_OPTIONS,
            height=30,
            font=vl.font("small"),
            command=self._on_vision_backend_change,
        )
        self.settings["vision_backend"] = vl.strip_emoji(self.settings.get("vision_backend", ""))
        if self.settings.get("vision_backend") in VISION_BACKEND_OPTIONS:
            self.combo_vision_backend.set(self.settings["vision_backend"])
        self.combo_vision_backend.grid(row=1, column=0, padx=10, pady=(0, 6), sticky="ew")

        status_row = ctk.CTkFrame(mdl_box, fg_color="transparent")
        status_row.grid(row=2, column=0, padx=10, pady=(0, 6), sticky="ew")
        status_row.grid_columnconfigure(0, weight=1)

        self.lbl_vision_backend_status = ctk.CTkLabel(
            status_row,
            text="Ověřuji lokální Vision AI prostředí...",
            font=vl.font("small"),
            text_color=vl.MUTED,
            anchor="w",
            justify="left",
            wraplength=330,
        )
        self.lbl_vision_backend_status.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        ctk.CTkButton(
            status_row,
            text="Ověřit",
            width=74,
            height=26,
            font=vl.font("small"),
            command=lambda: self._start_vision_status_refresh(force=True),
        ).grid(row=0, column=1)

        # Podpanel A: Přímý lokální HuggingFace / PyTorch CUDA GPU
        self.vision_hf_frame = ctk.CTkFrame(mdl_box, fg_color="transparent")
        self.vision_hf_frame.grid(row=3, column=0, padx=10, pady=(0, 8), sticky="ew")
        self.vision_hf_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            self.vision_hf_frame,
            text="Lokální model (stáhne se 1× do models_cache/hf_vlm):",
            font=vl.font("small-strong"),
        ).grid(row=0, column=0, columnspan=2, pady=(2, 2), sticky="w")

        hf_models = list(VISION_MODEL_CATALOG.keys())
        self.combo_vision_hf_model = ctk.CTkOptionMenu(
            self.vision_hf_frame,
            values=hf_models,
            height=28,
            font=vl.font("small"),
        )
        if self.settings.get("vision_hf_model") in hf_models:
            self.combo_vision_hf_model.set(self.settings["vision_hf_model"])
        self.combo_vision_hf_model.grid(row=1, column=0, columnspan=2, pady=(0, 5), sticky="ew")

        custom_row = ctk.CTkFrame(self.vision_hf_frame, fg_color="transparent")
        custom_row.grid(row=2, column=0, columnspan=2, pady=(0, 5), sticky="ew")
        custom_row.grid_columnconfigure(0, weight=1)

        self.entry_vision_custom_model = ctk.CTkEntry(
            custom_row,
            height=26,
            placeholder_text="Volitelné: vlastní HF repo nebo lokální složka modelu na disku...",
            font=vl.font("small"),
        )
        if self.settings.get("vision_custom_model"):
            self.entry_vision_custom_model.insert(0, self.settings["vision_custom_model"])
        self.entry_vision_custom_model.grid(row=0, column=0, padx=(0, 4), sticky="ew")

        ctk.CTkButton(
            custom_row,
            text="Otevřít",
            width=32,
            height=26,
            **vl.button("secondary"),
            command=self._on_pick_vision_local_model_dir,
        ).grid(row=0, column=1)

        prec_row = ctk.CTkFrame(self.vision_hf_frame, fg_color="transparent")
        prec_row.grid(row=3, column=0, columnspan=2, pady=(0, 2), sticky="ew")
        prec_row.grid_columnconfigure(0, weight=1)

        prec_opts = [
            "Auto BF16 (RTX 5060 Ti 16GB — Doporučeno)",
            "4-bit NF4 (Úspora VRAM — vhodné pro 8B model)",
            "FP16 (Starší NVIDIA GPU)",
            "CPU (Bez GPU — pomalejší)",
        ]
        self.combo_vision_precision = ctk.CTkOptionMenu(
            prec_row,
            values=prec_opts,
            height=26,
            font=vl.font("small"),
        )
        if self.settings.get("vision_precision") in prec_opts:
            self.combo_vision_precision.set(self.settings["vision_precision"])
        self.combo_vision_precision.grid(row=0, column=0, padx=(0, 6), sticky="ew")

        self.btn_vision_unload = ctk.CTkButton(
            prec_row,
            text="Uvolnit VRAM",
            width=112,
            height=26,
            font=vl.font("small"),
            **vl.button("secondary"),
            command=self._on_unload_vision_vram,
        )
        self.btn_vision_unload.grid(row=0, column=1)

        # Podpanel B: Lokální OpenAI Vision API Server (Bionic Studio / LM Studio / Ollama / vLLM)
        self.vision_api_frame = ctk.CTkFrame(mdl_box, fg_color="transparent")
        self.vision_api_frame.grid(row=4, column=0, padx=10, pady=(0, 8), sticky="ew")
        self.vision_api_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(self.vision_api_frame, text="Server URL:", font=vl.font("small-strong")).grid(
            row=0, column=0, padx=(0, 6), pady=3, sticky="w"
        )
        self.entry_vision_api_url = ctk.CTkEntry(
            self.vision_api_frame,
            height=26,
            placeholder_text="http://localhost:1235/v1 (Bionic/LM Studio) nebo :8000/v1 (vLLM) nebo :11434/v1 (Ollama)",
            font=vl.font("small"),
        )
        self.entry_vision_api_url.insert(0, self.settings.get("vision_api_url", self.settings["bionic_url"]))
        self.entry_vision_api_url.grid(row=0, column=1, pady=3, sticky="ew")

        ctk.CTkLabel(self.vision_api_frame, text="Vision Model:", font=vl.font("small-strong")).grid(
            row=1, column=0, padx=(0, 6), pady=3, sticky="w"
        )
        self.combo_vision_api_model = ctk.CTkOptionMenu(
            self.vision_api_frame,
            values=[self.settings.get("vision_api_model", "Auto (Qwen3-VL / CapRL)")],
            height=26,
            font=vl.font("small"),
        )
        self.combo_vision_api_model.set(self.settings.get("vision_api_model", "Auto (Qwen3-VL / CapRL)"))
        self.combo_vision_api_model.grid(row=1, column=1, pady=3, sticky="ew")

        # --- Sekce 3: Parametry vizuálního rozboru pro AI Video Editing ---
        param_box = ctk.CTkFrame(cfg_scroll, **vl.card())
        param_box.grid(row=2, column=0, padx=4, pady=6, sticky="ew")
        param_box.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(
            param_box,
            text="3. Nastavení rozboru pro AI Video Editing:",
            font=vl.font("ui"),
        ).grid(row=0, column=0, columnspan=2, padx=10, pady=(8, 4), sticky="w")

        self.combo_vision_mode = ctk.CTkOptionMenu(
            param_box,
            values=VISION_PROMPT_MODE_OPTIONS,
            height=28,
            font=vl.font("small"),
        )
        self.settings["vision_prompt_mode"] = vl.strip_emoji(self.settings.get("vision_prompt_mode", ""))
        if self.settings.get("vision_prompt_mode") in VISION_PROMPT_MODE_OPTIONS:
            self.combo_vision_mode.set(self.settings["vision_prompt_mode"])
        self.combo_vision_mode.grid(row=1, column=0, columnspan=2, padx=10, pady=(0, 6), sticky="ew")

        ctk.CTkLabel(param_box, text="Jazyk popisu:", font=vl.font("small-strong")).grid(
            row=2, column=0, padx=10, pady=(2, 2), sticky="w"
        )
        ctk.CTkLabel(param_box, text="Vzorkování snímků (FPS):", font=vl.font("small-strong")).grid(
            row=2, column=1, padx=10, pady=(2, 2), sticky="w"
        )

        vlang_opts = [
            "Čeština (cs)",
            "Angličtina (en — max. detail u CapRL-Video-4B)",
            "Slovenština (sk)",
        ]
        self.combo_vision_lang = ctk.CTkOptionMenu(param_box, values=vlang_opts, height=26, font=vl.font("small"))
        if self.settings.get("vision_lang") in vlang_opts:
            self.combo_vision_lang.set(self.settings["vision_lang"])
        self.combo_vision_lang.grid(row=3, column=0, padx=(10, 4), pady=(0, 6), sticky="ew")

        vfps_opts = [
            "1.0 fps (Doporučeno — přesnost 1 s)",
            "0.5 fps (Rychlé pro dlouhá videa)",
            "2.0 fps (Vysoký detail / rychlé akce)",
        ]
        self.combo_vision_fps = ctk.CTkOptionMenu(param_box, values=vfps_opts, height=26, font=vl.font("small"))
        if self.settings.get("vision_fps") in vfps_opts:
            self.combo_vision_fps.set(self.settings["vision_fps"])
        self.combo_vision_fps.grid(row=3, column=1, padx=(4, 10), pady=(0, 6), sticky="ew")

        ctk.CTkLabel(param_box, text="Časové okno analýzy:", font=vl.font("small-strong")).grid(
            row=4, column=0, padx=10, pady=(2, 2), sticky="w"
        )
        ctk.CTkLabel(param_box, text="Rozlišení snímků:", font=vl.font("small-strong")).grid(
            row=4, column=1, padx=10, pady=(2, 2), sticky="w"
        )

        vwin_opts = [
            "45 s (Doporučeno — celý B-roll najednou)",
            "30 s (Menší nároky na VRAM)",
            "60 s (Delší kontext scény)",
        ]
        self.combo_vision_window = ctk.CTkOptionMenu(param_box, values=vwin_opts, height=26, font=vl.font("small"))
        if self.settings.get("vision_window") in vwin_opts:
            self.combo_vision_window.set(self.settings["vision_window"])
        self.combo_vision_window.grid(row=5, column=0, padx=(10, 4), pady=(0, 6), sticky="ew")

        vres_opts = [
            "560 px (Vyvážené — Doporučeno)",
            "768 px (Ostré OCR texty na obrazovce)",
            "448 px (Nejrychlejší)",
        ]
        self.combo_vision_res = ctk.CTkOptionMenu(param_box, values=vres_opts, height=26, font=vl.font("small"))
        if self.settings.get("vision_res") in vres_opts:
            self.combo_vision_res.set(self.settings["vision_res"])
        self.combo_vision_res.grid(row=5, column=1, padx=(4, 10), pady=(0, 6), sticky="ew")

        self.entry_vision_focus = ctk.CTkEntry(
            param_box,
            height=26,
            placeholder_text="Volitelné zaměření pro AI střih (např. 'hledej detail produktu, reakce, nepoužitelné rozmazání')...",
            font=vl.font("small"),
        )
        self.entry_vision_focus.grid(row=6, column=0, columnspan=2, padx=10, pady=(2, 6), sticky="ew")

        self.chk_vision_cuts = ctk.CTkCheckBox(
            param_box,
            text="Detekovat střihy kamery (FFmpeg Scene Cuts)",
            font=vl.font("small"),
        )
        if self.settings.get("vision_detect_cuts", True):
            self.chk_vision_cuts.select()
        self.chk_vision_cuts.grid(row=7, column=0, columnspan=2, padx=10, pady=(2, 3), sticky="w")

        self.chk_vision_audio = ctk.CTkCheckBox(
            param_box,
            text="Připojit i zvukový přepis (Whisper Turbo -> sjednocená osa Obraz + Zvuk)",
            font=vl.font("small"),
        )
        if self.settings.get("vision_include_audio", False):
            self.chk_vision_audio.select()
        self.chk_vision_audio.grid(row=8, column=0, columnspan=2, padx=10, pady=3, sticky="w")

        self.chk_vision_autosave = ctk.CTkCheckBox(
            param_box,
            text="Automaticky ukládat .JSON + .MD + .SRT + DaVinci .EDL (+ Master Index složky)",
            font=vl.font("small"),
        )
        if self.settings.get("vision_auto_save", True):
            self.chk_vision_autosave.select()
        self.chk_vision_autosave.grid(row=9, column=0, columnspan=2, padx=10, pady=(3, 8), sticky="w")

        # Hlavní spouštěcí tlačítko dole vlevo
        self.btn_run_vision = ctk.CTkButton(
            left_col,
            text="Spustit vizuální analýzu (CapRL-Video-4B / Qwen3-VL)",
            height=44,
            font=vl.font("card-title"),
            **vl.button("primary"),
            command=self._start_vision_analysis,
        )
        self.btn_run_vision.grid(row=1, column=0, padx=10, pady=(4, 8), sticky="ew")

        # ==================== PRAVÝ PANEL: ŽIVÝ LOG, VYHLEDÁVÁNÍ & EXPORTY ====================
        right_col = ctk.CTkFrame(tab, corner_radius=10)
        right_col.grid(row=0, column=1, padx=(5, 8), pady=6, sticky="nsew")
        right_col.grid_columnconfigure(0, weight=1)
        right_col.grid_rowconfigure(2, weight=1)

        # Horní nástrojová lišta exportu
        v_toolbar = ctk.CTkFrame(right_col, fg_color="transparent")
        v_toolbar.grid(row=0, column=0, padx=10, pady=(8, 4), sticky="ew")

        ctk.CTkButton(
            v_toolbar,
            text="Kopírovat pro AI Editora",
            width=165,
            height=28,
            font=vl.font("small-strong"),
            **vl.button("secondary"),
            command=self._copy_vision_output,
        ).pack(side="left", padx=(0, 4))

        ctk.CTkButton(
            v_toolbar,
            text=".JSON",
            width=66,
            height=28,
            font=vl.font("small"),
            **vl.button("secondary"),
            command=lambda: self._export_vision_output("json"),
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            v_toolbar,
            text=".MD",
            width=62,
            height=28,
            font=vl.font("small"),
            **vl.button("secondary"),
            command=lambda: self._export_vision_output("md"),
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            v_toolbar,
            text=".SRT",
            width=64,
            height=28,
            font=vl.font("small"),
            **vl.button("secondary"),
            command=lambda: self._export_vision_output("srt"),
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            v_toolbar,
            text="DaVinci .EDL",
            width=108,
            height=28,
            font=vl.font("small-strong"),
            **vl.button("secondary"),
            command=lambda: self._export_vision_output("edl"),
        ).pack(side="left", padx=3)

        # Vyhledávání a filtrování přímo ve vygenerovaném logu
        search_row = ctk.CTkFrame(right_col, fg_color="transparent")
        search_row.grid(row=1, column=0, padx=10, pady=(0, 4), sticky="ew")
        search_row.grid_columnconfigure(0, weight=1)

        self.entry_vision_search = ctk.CTkEntry(
            search_row,
            height=28,
            placeholder_text="Hledat v událostech napříč všemi analyzovanými videi (např. 'detail', 'mikrofon', 'text', 'auto')...",
            font=vl.font("small"),
        )
        self.entry_vision_search.grid(row=0, column=0, padx=(0, 4), sticky="ew")
        self.entry_vision_search.bind("<KeyRelease>", lambda _e: self._on_vision_search_changed())

        ctk.CTkButton(
            search_row,
            text="✕",
            width=30,
            height=28,
            **vl.button("ghost"),
            command=self._clear_vision_search,
        ).grid(row=0, column=1)

        # Hlavní výstupní pole
        self.txt_vision_output = ctk.CTkTextbox(
            right_col,
            font=vl.font("code"),
            wrap="word",
        )
        self.txt_vision_output.grid(row=2, column=0, padx=10, pady=(2, 4), sticky="nsew")
        self.txt_vision_output.insert(
            "1.0",
            "VIZUÁLNÍ AI LOG PRO AI VIDEO EDITING (CapRL-Video-4B & Qwen3-VL)\n"
            "====================================================================\n\n"
            "Zde se v reálném čase zobrazí podrobný timestampovaný popis všeho, co se na videu\n"
            "(nebo v celé složce záběrů z kamery) vizuálně děje a nachází.\n\n"
            "Dva 100 % lokální způsoby spuštění na vašem PC:\n"
            "1. Lokální GPU (PyTorch / HuggingFace): Spustí přímo `internlm/CapRL-Video-4B` nebo\n"
            "   `Qwen/Qwen3-VL-4B-Instruct` / `8B` na vaší GPU (první instalace 1 kliknutím přes `setup_vision_ai.bat`).\n"
            "2. Lokální API Server: Okamžitě funguje s vaším Bionic Studiem / LM Studiem (stačí načíst\n"
            "   GGUF model `Qwen3-VL-4B-Instruct` nebo `8B`), Ollamou nebo vLLM — bez instalace PyTorch!\n\n"
            "Výstupy připravené pro AI Video Editing & DaVinci Resolve:\n"
            "• `.visual_log.json` — strukturovaná časová osa (události, záběr, objekty, OCR, střihy, audio)\n"
            "• `.visual_log.md`   — přehledný Markdown log k přímému vložení do AI střihového agenta\n"
            "• `.visual_log.srt`  — titulková stopa s popisem dění\n"
            "• `.markers.edl`     — DaVinci Resolve Timeline Markers (Timeline -> Import -> Timeline Markers from EDL)\n"
            "• `_AI_EDITING_MASTER_INDEX.json / .md` — sjednocený katalog celé složky videí!",
        )

        # Spodní statistický pruh
        self.lbl_vision_stats = ctk.CTkLabel(
            right_col,
            text="Připraveno. Vyberte video vlevo nebo celou složku videí a klikněte na Spustit.",
            font=vl.font("small"),
            text_color=vl.MUTED,
            anchor="w",
        )
        self.lbl_vision_stats.grid(row=3, column=0, padx=12, pady=(0, 8), sticky="ew")

        # Zobrazit správný podpanel podle zvoleného backendu (ověření proběhne 1× na konci __init__)
        self._on_vision_backend_change(self.combo_vision_backend.get(), refresh=False)

    # ------------------------------------------------------------------
    # ZÁLOŽKA 3: AI PŘEPIS (WHISPER) & BIONIC STUDIO
    # ------------------------------------------------------------------
    def _build_tab_ai(self):
        tab = self.tab_ai
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(2, weight=1)

        # Horní panel nastavení Whisperu
        whisper_bar = ctk.CTkFrame(tab, corner_radius=10)
        whisper_bar.grid(row=0, column=0, padx=10, pady=(6, 6), sticky="ew")
        whisper_bar.grid_columnconfigure((0, 1, 2, 3), weight=1)

        ctk.CTkLabel(whisper_bar, text="AI Model (Bionic Studio / Lokální):", font=vl.font("ui")).grid(
            row=0, column=0, padx=10, pady=(8, 2), sticky="w"
        )
        model_opts = [
            "Bionic Studio: whisper-large-v3-turbo (Lokální model - bez stahování)",
            "large-v3 (Maximální přesnost)",
            "medium (Střední velikost)",
            "small (Rychlý, menší nároky)",
            "base (Základní rychlý)",
        ]
        self.combo_whisper_model = ctk.CTkOptionMenu(whisper_bar, values=model_opts)
        self.combo_whisper_model.set(
            self.settings["whisper_model"] if self.settings["whisper_model"] in model_opts else model_opts[0]
        )
        self.combo_whisper_model.grid(row=1, column=0, padx=10, pady=(0, 8), sticky="ew")

        ctk.CTkLabel(whisper_bar, text="Jazyk audia:", font=vl.font("ui")).grid(
            row=0, column=1, padx=10, pady=(8, 2), sticky="w"
        )
        lang_opts = [
            "Auto (Automatická detekce)",
            "cs (Čeština)",
            "sk (Slovenština)",
            "en (Angličtina)",
            "de (Němčina)",
            "es (Španělština)",
            "fr (Francouzština)",
            "pl (Polština)",
            "uk (Ukrajinština)",
        ]
        self.combo_whisper_lang = ctk.CTkOptionMenu(whisper_bar, values=lang_opts)
        self.combo_whisper_lang.set(
            self.settings["whisper_lang"] if self.settings["whisper_lang"] in lang_opts else lang_opts[0]
        )
        self.combo_whisper_lang.grid(row=1, column=1, padx=10, pady=(0, 8), sticky="ew")

        ctk.CTkLabel(whisper_bar, text="Výpočetní jednotka:", font=vl.font("ui")).grid(
            row=0, column=2, padx=10, pady=(8, 2), sticky="w"
        )
        dev_opts = [
            "GPU - NVIDIA CUDA (FP16)",
            "CPU - Vícejádrový procesor (INT8)",
        ]
        self.combo_whisper_device = ctk.CTkOptionMenu(whisper_bar, values=dev_opts)
        self.combo_whisper_device.set(
            self.settings["whisper_device"] if self.settings["whisper_device"] in dev_opts else dev_opts[0]
        )
        self.combo_whisper_device.grid(row=1, column=2, padx=10, pady=(0, 8), sticky="ew")

        self.btn_transcribe = ctk.CTkButton(
            whisper_bar,
            text="Spustit AI přepis",
            width=180,
            height=38,
            font=vl.font("card-title"),
            **vl.button("primary"),
            command=self._start_transcription,
        )
        self.btn_transcribe.grid(row=0, column=3, rowspan=2, padx=12, pady=8, sticky="ew")

        # Panel Bionic Studio / LM Studio integrace (s výběrem konkrétního LLM modelu)
        bionic_bar = ctk.CTkFrame(tab, **vl.card())
        bionic_bar.grid(row=1, column=0, padx=10, pady=4, sticky="ew")
        bionic_bar.grid_columnconfigure(2, weight=1)

        ctk.CTkLabel(
            bionic_bar,
            text="Bionic / LM Studio:",
            font=vl.font("ui"),
        ).grid(row=0, column=0, padx=(12, 6), pady=8, sticky="w")

        self.entry_bionic_url = ctk.CTkEntry(bionic_bar, width=195)
        self.entry_bionic_url.insert(0, self.settings["bionic_url"])
        self.entry_bionic_url.grid(row=0, column=1, padx=4, pady=8, sticky="w")

        self.lbl_bionic_status = ctk.CTkLabel(
            bionic_bar,
            text="Ověřuji Bionic Studio...",
            font=vl.font("small"),
            text_color=vl.MUTED,
            anchor="w",
        )
        self.lbl_bionic_status.grid(row=0, column=2, padx=8, pady=8, sticky="ew")

        self.combo_bionic_model = ctk.CTkOptionMenu(
            bionic_bar,
            values=[self.settings.get("bionic_llm_model", "Auto (Gemma / Výchozí)")],
            width=190,
            height=28,
            font=vl.font("small"),
        )
        self.combo_bionic_model.set(self.settings.get("bionic_llm_model", "Auto (Gemma / Výchozí)"))
        self.combo_bionic_model.grid(row=0, column=3, padx=4, pady=8)

        btn_test_bionic = ctk.CTkButton(
            bionic_bar,
            text="Test",
            width=72,
            height=28,
            command=self._on_test_bionic,
        )
        btn_test_bionic.grid(row=0, column=4, padx=(4, 10), pady=8)

        # Řádek pro AI akce nad přepisem přes Bionic Studio
        ctk.CTkLabel(
            bionic_bar,
            text="AI Úkol:",
            font=vl.font("ui"),
        ).grid(row=1, column=0, padx=(12, 6), pady=(0, 8), sticky="w")

        self.combo_bionic_task = ctk.CTkOptionMenu(
            bionic_bar,
            values=[
                "Vytvoř strukturované shrnutí, hlavní myšlenky a klíčové body (v češtině)",
                "Oprav přeslechy, interpunkci a pravopis v přepisu (zachovej anglicismy a styl řeči)",
                "Uprav přepis do čtivého článku / poznámek a oprav gramatické chyby",
                "Vypiš ze záznamu úkoly (Action Items) a časovou osu témat",
                "Navrhni 5 virálních hooků, titulek a popis pro YouTube / Reels",
                "Přelož celý přepis plynule do češtiny",
                "Přelož celý přepis plynule do angličtiny",
            ],
        )
        self.combo_bionic_task.grid(row=1, column=1, columnspan=2, padx=4, pady=(0, 8), sticky="ew")

        self.btn_send_bionic = ctk.CTkButton(
            bionic_bar,
            text="Zpracovat v Bionic Studiu",
            width=190,
            height=30,
            **vl.button("secondary"),
            command=self._start_bionic_processing,
        )
        self.btn_send_bionic.grid(row=1, column=3, columnspan=2, padx=(4, 10), pady=(0, 8), sticky="ew")

        # Hlavní textové pole s přepisem a výstupem
        text_container = ctk.CTkFrame(tab, corner_radius=10)
        text_container.grid(row=2, column=0, padx=10, pady=6, sticky="nsew")
        text_container.grid_columnconfigure(0, weight=1)
        text_container.grid_rowconfigure(1, weight=1)

        toolbar = ctk.CTkFrame(text_container, fg_color="transparent")
        toolbar.grid(row=0, column=0, padx=10, pady=(8, 4), sticky="ew")

        self.chk_show_timestamps = ctk.CTkCheckBox(
            toolbar,
            text="Časové značky [MM:SS]",
            font=vl.font("body"),
            command=self._refresh_transcript_view,
        )
        self.chk_show_timestamps.select()
        self.chk_show_timestamps.pack(side="left", padx=(0, 10))

        ctk.CTkButton(
            toolbar,
            text="Kopírovat",
            width=96,
            height=28,
            command=self._copy_transcript,
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            toolbar,
            text=".TXT",
            width=72,
            height=28,
            **vl.button("secondary"),
            command=lambda: self._export_transcript("txt"),
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            toolbar,
            text=".SRT",
            width=74,
            height=28,
            **vl.button("secondary"),
            command=lambda: self._export_transcript("srt"),
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            toolbar,
            text=".VTT",
            width=74,
            height=28,
            **vl.button("secondary"),
            command=lambda: self._export_transcript("vtt"),
        ).pack(side="left", padx=3)

        self.btn_send_to_reels = ctk.CTkButton(
            toolbar,
            text="Poslat do Reels Titulků",
            width=175,
            height=28,
            **vl.button("secondary"),
            command=self._send_transcript_to_reels,
        )
        self.btn_send_to_reels.pack(side="right", padx=3)

        self.txt_transcript = ctk.CTkTextbox(
            text_container,
            font=vl.font("code-lg"),
            wrap="word",
        )
        self.txt_transcript.grid(row=1, column=0, padx=10, pady=(2, 10), sticky="nsew")
        self.txt_transcript.insert(
            "1.0",
            "Zde se v reálném čase zobrazí AI přepis audia nebo videa...\n\n"
            "Postup:\n"
            "1. Vyberte vlevo video (MP4, MOV...) nebo audio (MP3, AAC, WAV...).\n"
            "2. Klikněte na 'Spustit AI Přepis' – přepis automaticky čistí hlas, využívá slovník pojmů a filtruje Whisper halucinace.\n"
            "3. Výsledek můžete uložit jako .TXT/.SRT/.VTT, zpracovat v Bionic Studiu, nebo jedním kliknutím poslat do 'Reels Titulky'!",
        )

    # ------------------------------------------------------------------
    # ZÁLOŽKA 4: PODROBNÝ NÁVOD V APLIKACI
    # ------------------------------------------------------------------
    def _build_tab_help(self):
        tab = self.tab_help
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(0, weight=1)

        help_box = ctk.CTkTextbox(tab, font=vl.font("body"), wrap="word", text_color=vl.MUTED, spacing1=2, spacing3=2)
        help_box.grid(row=0, column=0, padx=12, pady=12, sticky="nsew")

        guide_text = """NÁVOD K POUŽITÍ · BIONIC MEDIA & AUDIO STUDIO

Plně lokální aplikace pro práci s videem a zvukem, přesný AI přepis (Whisper Turbo), Reels titulky pro DaVinci Resolve, vizuální AI log a identifikaci aktuátorů TVC z videa. Nic se neodesílá do cloudu.

────────────────────────────────────────────────────────────
0. ZÁKLADY OVLÁDÁNÍ
────────────────────────────────────────────────────────────
• Levý panel – fronta souborů:
  - Soubory přetáhněte do rámečku vlevo nahoře (nebo celou složku), případně použijte Vybrat soubory.
  - Kliknutím na řádek soubor vyberete (jantarový obrys). Pod frontou se zobrazí délka, velikost, video a audio stopa.
  - Křížkem odeberete jeden soubor, Vyčistit seznam vyprázdní celou frontu.
• Výstupní složka: prázdné pole = výsledky se ukládají vedle originálu. Tlačítkem … vyberete jinou složku, Otevřít ji zobrazí v průzkumníku.
• Spodní lišta: stav aktuální úlohy, průběh a Zrušit úlohu (bezpečně ukončí běžící FFmpeg / přepis / analýzu).
• Hlavní akce každé záložky je tlačítko s jantarovým obrysem. Ostatní tlačítka jsou pomocné nástroje.
• Nastavení (modely, styly, slovník, cesty) se ukládá do settings.json a obnoví se při dalším spuštění.

────────────────────────────────────────────────────────────
1. AUDIO – EXTRAKCE A KONVERZE
────────────────────────────────────────────────────────────
• Vytáhne zvuk z videa (MP4, MOV, MKV, AVI, WEBM) nebo převede audio mezi formáty.
• Formáty: MP3, AAC, M4A, WAV (PCM 16-bit), FLAC, OGG, OPUS. Bitrate 64–320 kb/s, vzorkování původní / 48 / 44,1 / 22,05 / 16 kHz, kanály původní / stereo / mono.
• Vyrovnat hlasitost = normalizace EBU R128 (vhodné pro podcasty a mluvené slovo).
• Zpracují se všechny soubory ve frontě.

────────────────────────────────────────────────────────────
2. VIDEO – KONVERZE (MP4 ⇄ MOV / MKV / WEBM / AVI)
────────────────────────────────────────────────────────────
• Stream Copy: bleskový převod kontejneru bez rekomprese a bez ztráty kvality.
• GPU NVENC H.264 / HEVC: rychlé kódování na grafice NVIDIA. Dostupnost NVENC se před spuštěním ověří, jinak se použije CPU.
• CPU x264: softwarové kódování, nejvyšší kompatibilita.
• Kvalita CRF/CQ 15–28 (nižší číslo = lepší obraz, větší soubor) a volitelné zmenšení na 1080p / 720p / 480p.

────────────────────────────────────────────────────────────
3. YOUTUBE – STAHOVÁNÍ
────────────────────────────────────────────────────────────
• Vložte odkaz (Vložit ze schránky), Načíst info o videu ukáže název, kanál, délku a dostupná rozlišení.
• Stáhne video (MP4, MOV, MKV) do zvoleného maximálního rozlišení nebo jen zvuk (MP3, AAC, WAV).
• Volitelně se stažený soubor hned přidá do fronty a vybere, takže na něj můžete rovnou pustit přepis nebo konverzi.

────────────────────────────────────────────────────────────
4. REELS TITULKY A OVERLAY PRO DAVINCI RESOLVE
────────────────────────────────────────────────────────────
Postup:
  1) Vyberte video vlevo (nebo tlačítkem Import načtěte hotové .SRT / .VTT / .ASS).
  2) Volitelně nastavte Časový výřez (Od / Do s přesností na milisekundy), počet slov na titulek, Kontext / Téma a Slovník / Opravy.
  3) Klikněte na 1. Přepsat (Whisper Turbo) + Opravit (Gemma 4). Text se objeví v editoru, kde ho můžete ručně upravit.
  4) Vpravo zvolte vzhled a klikněte na 2. Vygenerovat Reels Video Overlay / Titulky.
• Přepínače nad tlačítkem přepisu:
  - Oprava Gemma 4: kontextová korektura přeslechů v lokálním LLM (Bionic Studio / LM Studio).
  - Čištění hlasu: před přepisem odfiltruje dunění (< 80 Hz), šum (> 7,8 kHz) a vyrovná hlasitost řeči.
  - Anti-halucinace: Silero VAD, hallucination_silence_threshold a detektor opakovacích smyček a fantomových frází v tichu.
• Slovník pojmů (např. „DaVinci Resolve, da vinči -> DaVinci Resolve“) se předává Whisperu jako initial_prompt, Gemmě do promptu a nakonec se aplikuje i deterministicky.
• Nástroje editoru:
  - Import: načte .SRT / .VTT / .ASS.
  - Nahradit: hromadné hledání a nahrazení se zachováním karaoke časování.
  - Časování: odstraní překryvy a mikro-mezery (< 120 ms) a přepočítá QA skóre.
  - ±ms: globální posun všech titulků (např. -50 ms pro svižnější nástup).
  - Opravy / QA: seznam změn z Gemmy (před → po) a podezřelé, rychlé nebo nejisté bloky.
  - Zpět: vrátí stav před opravou z Gemmy.
• Vzhled: šablony (Hormozi Viral, Modern Creator, Neon Tech, Podcast Box, Cinematic Minimal, Viral Word-by-Word), vlastní šablony přes Uložit styl, font, velikost, barvy (tlačítko … otevře výběr barvy), obrys, pozice, karaoke režim, VELKÁ PÍSMENA, pop-in animace a Safe Zone v náhledu.
• Režimy exportu:
  1) Průhledné .MOV ProRes 4444 Alpha (doporučeno) – 10-bit s alfa kanálem, stačí dát na stopu V2 v DaVinci Resolve.
  2) Průhledné .MOV QuickTime Animation (qtrle) – bezztrátová průhlednost.
  3) Černé pozadí / zelené plátno .MP4 (green #00FF00 pro 3D Keyer) – malé soubory, NVENC s fallbackem na x264.
  4) Přímé vypálení do videa (burn-in), volitelně se středovým ořezem na 9:16.
  Vedle výstupu se vždy uloží i .ASS, .SRT a .VTT.
• Proč je přepis přesný: GGUF Whisper Turbo používá oficiálně kalibrované alignment heads a suppress_ids (časování slov sedí na slabiku), Gemma 4 opravuje v překrývajících se dávkách s nízkou teplotou, dostává konkrétní nejistá slova (prob < 0,65) a SequenceMatcher zachová původní časy nezměněných slov. Dělení bloků nenechává viset předložky na konci řádku a drží čísla s jednotkami (16 GB, 5060 Ti).

────────────────────────────────────────────────────────────
5. VIZUÁLNÍ LOG PRO AI VIDEO EDITING (CapRL-Video-4B, Qwen3-VL)
────────────────────────────────────────────────────────────
• Analyzuje vybrané video, celou frontu nebo celou složku (i s podsložkami) a vytvoří chronologický popis s časovými značkami: osoby, akce, typ záběru, pohyb kamery, objekty, texty na obrazovce (OCR) a střihy.
• Dva lokální režimy:
  1) Lokální GPU (PyTorch / HuggingFace): internlm/CapRL-Video-4B nebo Qwen3-VL-4B/8B přímo na grafice. Jednorázová instalace: setup_vision_ai.bat. Modely se ukládají do models_cache/hf_vlm. Uvolnit VRAM model vyhodí z paměti grafiky.
  2) Lokální API server: Bionic Studio / LM Studio (načtěte GGUF Qwen3-VL-4B-Instruct nebo 8B), Ollama nebo vLLM. Funguje bez PyTorch. Spojení ověříte tlačítkem Ověřit.
• Volitelně: detekce střihů (FFmpeg scene cuts), připojení zvukového přepisu (společná osa [OBRAZ] + [ŘEČ]), přeskočení již hotových videí ve složce a automatické ukládání.
• Výstupy: .visual_log.json (pro skripty a AI agenty), .visual_log.md (pro LLM střihače), .visual_log.srt (náhled v přehrávači), .markers.edl (Timeline -> Import -> Timeline Markers from EDL v DaVinci Resolve) a _AI_EDITING_MASTER_INDEX.json / .md pro celou složku.
• Pole Hledat prohledá události napříč všemi analyzovanými videi.

────────────────────────────────────────────────────────────
6. AI PŘEPIS A BIONIC STUDIO
────────────────────────────────────────────────────────────
• Vyberte soubor vlevo, model (Bionic Studio whisper-large-v3-turbo bez stahování, nebo large-v3 / medium / small / base), jazyk a výpočetní jednotku (GPU CUDA / CPU INT8) a klikněte na Spustit AI přepis.
• Časové značky [MM:SS] lze zapnout nebo vypnout. Výsledek uložíte jako .TXT, .SRT nebo .VTT, nebo ho zkopírujete.
• Bionic / LM Studio: zadejte adresu serveru (výchozí http://localhost:1235/v1), tlačítkem Test ověřte spojení a vyberte model. AI úkol nabízí shrnutí, opravu přepisu, článek, úkoly a časovou osu, virální hooky nebo překlad do češtiny / angličtiny. Výsledek se připojí pod přepis.
• Poslat do Reels titulků přenese přepis i s časováním slov do záložky Reels titulky.

────────────────────────────────────────────────────────────
7. TVC / ACTID – IDENTIFIKACE AKTUÁTORU Z VIDEA (Daidalos / Ariadna V2)
────────────────────────────────────────────────────────────
K čemu to je:
  Z videa (24–100 fps) a záznamu .actid z diagnostické konzole změří skutečný pohyb trysky TVC nebo klapky tahu a vydá parametry aktuátoru (zpoždění, vlastní frekvence, tlumení, maximální rychlost a zrychlení, vůle, zisk) pro firmware Ariadny V2 a pro simulátor LandSim_Light. Hodiny kamery se synchronizují s Masterem podle barev RGB LED, terče se sledují s přesností pod pixel.

Co je potřeba jednou nainstalovat:
  Záložka potřebuje další knihovny (numpy, scipy, opencv-python, matplotlib), které nejsou v základní instalaci. Ve složce aplikace spusťte:
    .venv\\Scripts\\pip install -r tools\\actid_video\\requirements.txt
  Volitelně PyQt6 pro pohodlnější okno setupu (jinak se otevře jednodušší okno v Tkinter).
  Pokud knihovny chybí, aplikace to po kliknutí na Setup nebo Spustit ohlásí.

Příprava měření:
  • Kamera na stativu, kolmo na rovinu pohybu měřené osy, ostrý obraz, stálé světlo. Snímková frekvence 24–100 fps (ideálně 100 fps, např. Sony a6300 1080p100).
  • RGB LED Masteru musí být celou dobu v záběru a nesmí být přepálená do bíla (raději ubrat expozici).
  • Pohyblivý terč (černobílý kvadrantový „X“ terč) nalepte na trysku, páku serva nebo klapku.
  • Alespoň jeden referenční terč nalepte na pevný rám – program podle něj odečte otřesy stativu.
  • Spusťte záznam kamery, potom ACTID test v diagnostické konzoli. Soubor actid_<osa>_*.actid si uložte.

Postup v aplikaci:
  1) Video: přetáhněte video do fronty vlevo, vyberte ho a klikněte na Z fronty, nebo ho najděte přes Vybrat….
  2) Záznam .actid: Vybrat… a zvolte soubor actid_<osa>_*.actid. Z něj se pozná osa (X/Y = TVC, C = klapka).
  3) Klikněte na Označit LED a terče (Setup). Na prvním snímku:
     - režim 1 – klikněte na RGB LED Masteru (žlutý kroužek), nebo použijte Auto-detekce LED,
     - režim 2 – klikněte přesně na střed pohyblivého terče (křížení kvadrantů, zelený kroužek),
     - režim 3 – klikněte na referenční terč na rámu (modrý kroužek),
     - upravte poloměr LED a terče tak, aby kroužek objal celý terč, zvolte umístění terče a readout,
     - Uložit a pokračovat. Setup se uloží do <video>_actid_setup.json ve výstupní složce a příště už nemusíte klikat znovu. Vymazat terče smaže pohyblivé i referenční body.
  4) Nastavte parametry (viz níže) a klikněte na Spustit ACTID analýzu. Průběh se ukazuje ve spodní liště a v logu záložky.
  5) Po dokončení otevřete Otevřít HTML zprávu.

Parametry:
  • Umístění terče:
     - auto = podle osy z .actid (tryska pro X/Y, klapka pro C),
     - nozzle = terč je přímo na trysce,
     - servo = terč je na páce serva; úhel se přepočte na trysku (převod 2 : 1),
     - clamp = terč je na klapce tahu.
  • Zdroj úhlu:
     - trajectory = úhel z kružnice / elipsy, kterou opisuje terč (nezávislé na měřítku, málo šumu),
     - orientation = úhel z natočení kvadrantů terče (bez zkreslení měřítka),
     - auto (doporučeno) = vybere lepší metodu; u malých výchylek (např. TVC ±5°) zkombinuje nízký šum trajektorie s přesným měřítkem z natočení.
  • Readout [ms]: doba čtení rolling shutteru snímače, používá se ke korekci času řádků. Výchozí 4,5 ms platí pro Sony a6300 1080p100; pro jinou kameru zadejte její hodnotu.
  • Bootstrap: počet převzorkování přes úseky testu pro výpočet nejistot (výchozí 16, 0 = vypnout a zrychlit).

Kontrola výsledků (vždy před použitím čísel):
  • Hodiny / LED hrany: nejistota a P95 překročení intervalu < 1 ms. Skutečné FPS z LED se může lišit od FPS v metadatech (běžné u Sony HFR / S&Q) – to je v pořádku, počítá se se skutečným.
  • Klasifikace LED a matice záměn 8×8: téměř čistě diagonální (> 95 %). Pokud se pletou barvy, LED je přepálená – snižte expozici.
  • Varování o rozdílu trajektorie a natočení terče: kamera není kolmo, terč se uvolnil nebo je rozostřený.
  • Vybraný model a R²: čím blíž 1, tím lépe model popisuje skutečný pohyb.

Výstupy (ve výstupní složce, jinak vedle videa):
  • actid_<osa>_report.html – česká zpráva s grafy: rezidua hodin a matice záměn LED, příkaz vs. skutečnost po skupinách (skoky, rampy, malý a velký sinus, PRBS), metriky skoků, saturace rychlosti, Bodeho graf, porovnání modelů a doporučené parametry.
  • actid_<osa>_result.json – všechny parametry s nejistotami a jednotkami, blok ariadna_recommendations (gim.servo_wn_rads, gim.lag_s, srv.tvc_us_per_deg, srovnání s DG_CLAMP_RATE) a blok landsim_recommendations pro tvc_sim.py v LandSim_Light.

Jak číst doporučení (aby odpovídala tomu, co počítá firmware a LandSim):
  • gim.servo_wn_rads a gim.lag_s jsou pro model serva, který běží v Navigation MCU (gim.comp): 2. řád s pevným ζ = 0,7 při 200 Hz. Program je proto fituje právě tímto modelem (malé signály), ne volným fitem. gim.lag_s obsahuje jen zpoždění od Masteru po pohyb trysky – přičtěte zpoždění IMU/odhadu; firmware ho zaokrouhlí na 5 ms takty.
  • LandSim_Light (servo_speed, servo_accel, ctrl_lag, throttle_speed, throttle_accel) se fituje přímo modelem aktuátoru z tvc_sim.py; servo_* jsou ve stupních hřídele serva. servo_max = 10° a servo_quant = 0,15° jsou konstanty firmwaru a zůstávají.
  • Střed TVC (srv.tvc_*_trim_us) a krajní polohy klapky (srv.clamp_*_us) se z videa změřit nedají (nula úhlu = poloha při povelu 0, podíl tahu k jen přes statický zážeh) – program je jen vypíše a nemění.
  • actid_<osa>_timeseries.csv – časové řady v čase Masteru (příkaz, barva LED, změřený úhel, rychlost, zrychlení, výstup modelu, reziduum).

Příkazová řádka (stejná funkce bez GUI):
    python tools/actid_video/actid_video.py VIDEO.MP4 RUN.actid --setup
    python tools/actid_video/actid_video.py VIDEO.MP4 RUN.actid --out DIR --mount nozzle --angle-source auto --readout-ms 4.5 --bootstrap 16
  Automatický test na syntetickém videu: make actidvideo (nebo pytest tests/test_actid_video.py).
  Podrobný manuál: docs/ACTID_VIDEO_MANUAL_CS.md.

Časté problémy:
  • „Chybí setup terčů“ – nejdřív spusťte Označit LED a terče (Setup) pro stejné video a stejnou výstupní složku.
  • „Chybí knihovny pro actid_video“ – nainstalujte tools/actid_video/requirements.txt (viz výše).
  • Málo shodných LED hran – LED je mimo kroužek, přepálená nebo zakrytá; zvětšete poloměr LED nebo použijte Auto-detekce LED.
  • Ztracené řádky v .actid (výpadek USB) se doplní z plánu testu automaticky; plán se bere z lokální kopie Daidalos_Landing_Rocket_Code (proměnná DAIDALOS_REPO), jinak z vestavěné kopie.

────────────────────────────────────────────────────────────
8. INSTALACE, AKTUALIZACE A ŘEŠENÍ PROBLÉMŮ
────────────────────────────────────────────────────────────
• setup.bat nainstaluje základ do .venv, setup_vision_ai.bat přidá PyTorch s CUDA pro lokální Vision modely.
• Zástupce na Ploše (update_and_launch.py) při každém spuštění stáhne nejnovější verzi a při změně requirements.txt doinstaluje knihovny.
• GPU / NVENC: štítek vpravo nahoře ukazuje, zda je k dispozici grafika. Bez ní vše běží na CPU, jen pomaleji.
• Neočekávané chyby se zapisují do app_errors.log ve složce aplikace a zobrazí se v dialogu.
"""
        help_box.insert("1.0", guide_text)
        help_box.configure(state="disabled")

    # ------------------------------------------------------------------
    # DRAG & DROP A SPRÁVA SOUBORŮ
    # ------------------------------------------------------------------
    def _setup_drag_and_drop(self):
        if not HAS_DND:
            return
        for widget in (self, self.drop_frame, self.file_list_frame):
            try:
                widget.drop_target_register(DND_FILES)
                widget.dnd_bind("<<Drop>>", self._on_drop_files)
            except Exception:
                pass

    def _on_drop_files(self, event):
        raw = event.data
        if not raw:
            return
        paths = self.tk.splitlist(raw)
        self._add_file_paths(paths)

    def _on_add_files(self):
        filetypes = [
            ("Všechna podporovaná média", "*.mp4 *.mov *.mkv *.avi *.webm *.flv *.wmv *.m4v *.mp3 *.aac *.m4a *.wav *.flac *.ogg *.opus"),
            ("Video soubory", "*.mp4 *.mov *.mkv *.avi *.webm *.flv *.wmv *.m4v"),
            ("Audio soubory", "*.mp3 *.aac *.m4a *.wav *.flac *.ogg *.opus"),
            ("Všechny soubory", "*.*"),
        ]
        paths = filedialog.askopenfilenames(title="Vyberte video nebo audio soubory", filetypes=filetypes)
        if paths:
            self._add_file_paths(paths)

    def _add_file_paths(self, paths):
        added = 0
        for p in paths:
            clean_p = p.strip("{}").strip('"')
            if os.path.isdir(clean_p):
                for root, _, files in os.walk(clean_p):
                    for f in files:
                        if Path(f).suffix.lower() in ALL_SUPPORTED_EXTS:
                            full = os.path.join(root, f)
                            if full not in self.files:
                                self.files.append(full)
                                added += 1
            elif os.path.isfile(clean_p):
                if clean_p not in self.files:
                    self.files.append(clean_p)
                    added += 1

        if added > 0:
            if not self.selected_file and self.files:
                self.selected_file = self.files[0]
            self._rebuild_file_list()
            self._update_selected_file_info()
            self.lbl_status.configure(text=f"Přidáno {added} souborů. Celkem ve frontě: {len(self.files)}.")

    def _on_clear_files(self):
        if self.is_busy:
            return
        self.files.clear()
        self.selected_file = None
        self._rebuild_file_list()
        self.lbl_file_info.configure(text="Žádný soubor není vybrán.\nPřidejte video nebo audio výše.")
        self.lbl_status.configure(text="Seznam souborů byl vyčištěn.")

    def _rebuild_file_list(self):
        for child in self.file_list_frame.winfo_children():
            child.destroy()

        self.lbl_queue_count.configure(text=vl.kicker(f"Fronta souborů · {len(self.files)}"))

        for idx, fpath in enumerate(self.files):
            is_sel = fpath == self.selected_file
            ext = Path(fpath).suffix.lower()
            icon = "VIDEO" if ext in SUPPORTED_VIDEO_EXTS else "AUDIO"
            row_f = ctk.CTkFrame(
                self.file_list_frame,
                corner_radius=vl.RADIUS_SM,
                fg_color=vl.ACCENT_TINT_BG if is_sel else vl.SURFACE,
                border_width=1,
                border_color=vl.ACCENT if is_sel else vl.LINE,
            )
            row_f.grid(row=idx, column=0, padx=4, pady=3, sticky="ew")
            row_f.grid_columnconfigure(0, weight=1)

            name_btn = ctk.CTkButton(
                row_f,
                text=f"{icon}  ·  {os.path.basename(fpath)}",
                anchor="w",
                fg_color="transparent",
                border_width=0,
                font=vl.font("small"),
                text_color=vl.TEXT if is_sel else vl.MUTED,
                hover_color=vl.ACCENT_TINT if is_sel else vl.NEUTRAL_HOVER,
                height=28,
                command=lambda p=fpath: self._select_file(p),
            )
            name_btn.grid(row=0, column=0, padx=4, pady=2, sticky="ew")

            del_btn = ctk.CTkButton(
                row_f,
                text="✕",
                width=26,
                height=26,
                fg_color="transparent",
                border_width=0,
                text_color=vl.SUBTLE,
                hover_color=vl.DANGER_TINT,
                command=lambda p=fpath: self._remove_single_file(p),
            )
            del_btn.grid(row=0, column=1, padx=4, pady=2)

    def _select_file(self, fpath: str):
        self.selected_file = fpath
        self._rebuild_file_list()
        self._update_selected_file_info()

    def _remove_single_file(self, fpath: str):
        if self.is_busy:
            return
        if fpath in self.files:
            self.files.remove(fpath)
        if self.selected_file == fpath:
            self.selected_file = self.files[0] if self.files else None
        self._rebuild_file_list()
        self._update_selected_file_info()

    def _update_selected_file_info(self):
        if not self.selected_file or not os.path.exists(self.selected_file):
            self.lbl_file_info.configure(text="Žádný soubor není vybrán.")
            return

        fpath = self.selected_file
        self.lbl_file_info.configure(text=f"Načítám informace o {os.path.basename(fpath)}...")

        def _worker():
            info = probe_media_info(fpath)
            self.selected_file_info = info
            res_fps = (
                f" ({info['width']}×{info['height']} @ {info['fps']:.2f} fps)"
                if info.get("has_video")
                else ""
            )
            txt = (
                f"{os.path.basename(fpath)}\n"
                f"Délka: {info['duration_str']}  |  Velikost: {info['size_mb']} MB\n"
                f"Video: {info['video_info']}{res_fps}\n"
                f"Audio: {info['audio_info']}"
            )
            self.after(0, lambda t=txt: (self.lbl_file_info.configure(text=t), self._update_reels_preview()))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_pick_output_dir(self):
        d = filedialog.askdirectory(title="Vyberte výstupní složku")
        if d:
            self.output_dir = d
            self.entry_out_dir.delete(0, "end")
            self.entry_out_dir.insert(0, d)
            self._save_settings()

    def _on_open_output_dir(self):
        target = self.entry_out_dir.get().strip()
        if not target and self.selected_file:
            target = os.path.dirname(self.selected_file)
        if not target or not os.path.isdir(target):
            target = os.path.dirname(os.path.abspath(__file__))
        try:
            if os.name == "nt":
                os.startfile(target)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", target])
            else:
                subprocess.Popen(["xdg-open", target])
        except Exception as e:
            messagebox.showwarning("Nelze otevřít složku", str(e))

    def _resolve_output_path(self, input_path: str, new_ext: str, suffix_tag: str = "") -> str:
        custom_dir = self.entry_out_dir.get().strip()
        out_folder = custom_dir if (custom_dir and os.path.isdir(custom_dir)) else os.path.dirname(input_path)
        stem = Path(input_path).stem
        candidate = os.path.join(out_folder, f"{stem}{suffix_tag}.{new_ext.lstrip('.')}")
        if os.path.abspath(candidate).lower() == os.path.abspath(input_path).lower():
            candidate = os.path.join(out_folder, f"{stem}_converted.{new_ext.lstrip('.')}")
        return candidate

    def _set_busy(self, busy: bool, status_msg: str = ""):
        self.is_busy = busy
        state = "disabled" if busy else "normal"
        self.btn_run_audio.configure(state=state)
        self.btn_run_video.configure(state=state)
        self.btn_run_yt.configure(state=state)
        self.btn_probe_yt.configure(state=state)
        self.btn_reels_transcribe.configure(state=state)
        self.btn_reels_recorrect.configure(state=state)
        self.btn_reels_export.configure(state=state)
        self.btn_run_vision.configure(state=state)
        self.btn_vision_unload.configure(state=state)
        self.btn_transcribe.configure(state=state)
        self.btn_send_bionic.configure(state=state)
        self.btn_send_to_reels.configure(state=state)
        self.btn_add_files.configure(state=state)
        self.btn_clear_files.configure(state=state)
        self.btn_cancel.configure(state="normal" if busy else "disabled")
        if status_msg:
            self.lbl_status.configure(text=vl.strip_emoji(status_msg))

    def _on_cancel_task(self):
        if self.is_busy:
            self.cancel_event.set()
            self.lbl_status.configure(text="Ruším probíhající operaci...")

    # ------------------------------------------------------------------
    # AKCE 1: EXTRAKCE A KONVERZE AUDIA
    # ------------------------------------------------------------------
    def _start_audio_conversion(self):
        if not self.files:
            messagebox.showwarning("Žádné soubory", "Nejprve prosím přidejte alespoň jeden video nebo audio soubor do fronty vlevo.")
            return

        target_fmt = self.combo_audio_fmt.get().split(" ")[0].lower()
        bitrate = self.combo_audio_bitrate.get().split(" ")[0]
        sr = self.combo_audio_sr.get().split(" (")[0]
        ch = self.combo_audio_ch.get()
        norm = bool(self.chk_audio_norm.get())

        self.cancel_event.clear()
        self._set_busy(True, "Zahajuji extrakci / konverzi audia...")
        self.progress_bar.set(0.0)

        files_queue = list(self.files)

        def _worker():
            success_count = 0
            errors = []
            total_files = len(files_queue)

            for idx, fpath in enumerate(files_queue, start=1):
                if self.cancel_event.is_set():
                    break

                fname = os.path.basename(fpath)
                info = probe_media_info(fpath)
                dur = info.get("duration_sec", 0.0)
                out_path = self._resolve_output_path(fpath, target_fmt)

                cmd = build_audio_command(
                    input_path=fpath,
                    output_path=out_path,
                    target_format=target_fmt,
                    bitrate=bitrate,
                    sample_rate=sr,
                    channels=ch,
                    normalize=norm,
                )

                def _prog(frac: float, msg: str, i=idx, fn=fname):
                    overall = ((i - 1) + frac) / total_files
                    self.after(0, lambda v=overall: self.progress_bar.set(v))
                    self.after(0, lambda t=f"[{i}/{total_files}] {fn} — {msg}": self.lbl_status.configure(text=t))

                ok, err_msg = run_ffmpeg_with_progress(
                    cmd, dur, _prog, self.cancel_event, output_path_to_cleanup=out_path
                )
                if ok:
                    success_count += 1
                else:
                    errors.append(f"{fname}: {err_msg}")

            def _finish():
                self.progress_bar.set(1.0 if success_count == total_files else 0.0)
                if self.cancel_event.is_set():
                    self._set_busy(False, f"Operace zrušena. Dokončeno {success_count}/{total_files} souborů.")
                elif errors:
                    self._set_busy(False, f"Hotovo s chybami ({success_count}/{total_files} úspěšně).")
                    messagebox.showerror("Chyba při konverzi", "\n\n".join(errors[:3]))
                else:
                    self._set_busy(False, f"Úspěšně převedeno {success_count} audio souborů do formátu .{target_fmt.upper()}!")
                    messagebox.showinfo(
                        "Hotovo",
                        f"Úspěšně vyexportováno {success_count} souborů do formátu .{target_fmt.upper()}!",
                    )

            self.after(0, _finish)

        threading.Thread(target=_worker, daemon=True).start()

    # ------------------------------------------------------------------
    # AKCE 2: KONVERZE VIDEA (MP4 <-> MOV <-> MKV...)
    # ------------------------------------------------------------------
    def _start_video_conversion(self):
        if not self.files:
            messagebox.showwarning("Žádné soubory", "Nejprve prosím přidejte video soubory do fronty vlevo.")
            return

        target_fmt = self.combo_video_fmt.get().split(" ")[0].lower()
        mode = self.combo_video_mode.get()
        quality = self.combo_video_quality.get()
        res = self.combo_video_res.get()

        self.cancel_event.clear()
        self._set_busy(True, "Zahajuji konverzi videa...")
        self.progress_bar.set(0.0)

        files_queue = list(self.files)

        def _worker():
            success_count = 0
            errors = []
            total_files = len(files_queue)

            for idx, fpath in enumerate(files_queue, start=1):
                if self.cancel_event.is_set():
                    break

                fname = os.path.basename(fpath)
                info = probe_media_info(fpath)
                dur = info.get("duration_sec", 0.0)
                out_path = self._resolve_output_path(fpath, target_fmt)

                cmd = build_video_command(
                    input_path=fpath,
                    output_path=out_path,
                    target_format=target_fmt,
                    mode=mode,
                    resolution=res,
                    quality_preset=quality,
                    nvenc_available=self.nvenc_available,
                )

                def _prog(frac: float, msg: str, i=idx, fn=fname):
                    overall = ((i - 1) + frac) / total_files
                    self.after(0, lambda v=overall: self.progress_bar.set(v))
                    self.after(0, lambda t=f"[{i}/{total_files}] {fn} — {msg}": self.lbl_status.configure(text=t))

                ok, err_msg = run_ffmpeg_with_progress(
                    cmd, dur, _prog, self.cancel_event, output_path_to_cleanup=out_path
                )
                if ok:
                    success_count += 1
                else:
                    errors.append(f"{fname}: {err_msg}")

            def _finish():
                self.progress_bar.set(1.0 if success_count == total_files else 0.0)
                if self.cancel_event.is_set():
                    self._set_busy(False, f"Operace zrušena. Dokončeno {success_count}/{total_files} souborů.")
                elif errors:
                    self._set_busy(False, f"Hotovo s chybami ({success_count}/{total_files} úspěšně).")
                    messagebox.showerror("Chyba při konverzi videa", "\n\n".join(errors[:3]))
                else:
                    self._set_busy(False, f"Úspěšně převedeno {success_count} videí do formátu .{target_fmt.upper()}!")
                    messagebox.showinfo(
                        "Hotovo",
                        f"Úspěšně převedeno {success_count} videí do formátu .{target_fmt.upper()}!",
                    )

            self.after(0, _finish)

        threading.Thread(target=_worker, daemon=True).start()

    # ------------------------------------------------------------------
    # AKCE 2.5: STAHOVÁNÍ Z YOUTUBE (MP4 / MOV / AUDIO)
    # ------------------------------------------------------------------
    def _on_paste_yt_url(self):
        try:
            clip = self.clipboard_get().strip()
            if clip:
                self.entry_yt_url.delete(0, "end")
                self.entry_yt_url.insert(0, clip)
                self._on_probe_yt_url()
        except Exception:
            pass

    def _on_probe_yt_url(self):
        url = self.entry_yt_url.get().strip()
        if not url:
            messagebox.showwarning("Chybí URL", "Zadejte nebo vložte prosím odkaz na YouTube video.")
            return

        self.lbl_yt_info.configure(text="Načítám informace o YouTube videu...", text_color=vl.MUTED)

        def _worker():
            try:
                info = fetch_youtube_info(url)
                res_list = ", ".join(f"{h}p" for h in info["heights"][:6]) if info["heights"] else "Standardní"
                txt = (
                    f"Název: {info['title']}\n"
                    f"Kanál: {info['uploader']}   |   Délka: {info['duration_str']}   |   Dostupná rozlišení: {res_list}"
                )
                self.after(0, lambda t=txt: self.lbl_yt_info.configure(text=t, text_color=vl.POSITIVE))
            except Exception as e:
                self.after(0, lambda err=str(e): self.lbl_yt_info.configure(
                    text=f"Nepodařilo se načíst info o videu: {err}",
                    text_color=vl.DANGER,
                ))

        threading.Thread(target=_worker, daemon=True).start()

    def _get_youtube_download_folder(self) -> str:
        custom_dir = self.entry_out_dir.get().strip()
        if custom_dir and os.path.isdir(custom_dir):
            return custom_dir
        default_dl = os.path.join(str(Path.home()), "Downloads")
        if os.path.isdir(default_dl):
            return default_dl
        out_fallback = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
        os.makedirs(out_fallback, exist_ok=True)
        return out_fallback

    def _start_youtube_download(self):
        url = self.entry_yt_url.get().strip()
        if not url:
            messagebox.showwarning("Chybí odkaz", "Nejprve prosím vložte odkaz na YouTube video.")
            return

        target_fmt = self.combo_yt_fmt.get()
        max_res = self.combo_yt_res.get()
        auto_queue = bool(self.chk_yt_auto_queue.get())
        out_folder = self._get_youtube_download_folder()

        self.cancel_event.clear()
        self._set_busy(True, "Připravuji stahování z YouTube...")
        self.progress_bar.set(0.02)

        def _on_prog(frac: float, msg: str):
            self.after(0, lambda v=frac: self.progress_bar.set(v))
            self.after(0, lambda m=msg: self.lbl_status.configure(text=m))

        def _worker():
            try:
                saved_file = download_youtube_media(
                    url=url,
                    output_dir=out_folder,
                    target_format=target_fmt,
                    max_resolution=max_res,
                    progress_callback=_on_prog,
                    cancel_event=self.cancel_event,
                )

                def _done():
                    self.progress_bar.set(1.0)
                    if auto_queue and os.path.isfile(saved_file):
                        if saved_file not in self.files:
                            self.files.append(saved_file)
                        self.selected_file = saved_file
                        self._rebuild_file_list()
                        self._update_selected_file_info()
                    self._set_busy(False, f"Staženo z YouTube: {os.path.basename(saved_file)} (složka: {out_folder})")
                    messagebox.showinfo(
                        "YouTube stahování dokončeno",
                        f"Soubor byl úspěšně stažen a uložen:\n{saved_file}",
                    )

                self.after(0, _done)
            except Exception as e:
                def _err(err_msg=str(e)):
                    self.progress_bar.set(0.0)
                    self._set_busy(False, f"Chyba při stahování z YouTube: {err_msg}")
                    if not self.cancel_event.is_set():
                        messagebox.showerror("Chyba stahování z YouTube", err_msg)

                self.after(0, _err)

        threading.Thread(target=_worker, daemon=True).start()

    # ------------------------------------------------------------------
    # AKCE 3: AI PŘEPIS AUDIA (FASTER-WHISPER) & MOST DO REELS
    # ------------------------------------------------------------------
    def _start_transcription(self):
        target_file = self.selected_file or (self.files[0] if self.files else None)
        if not target_file or not os.path.exists(target_file):
            messagebox.showwarning("Žádný soubor", "Nejprve prosím vyberte vlevo soubor, který chcete přepsat pomocí AI.")
            return

        self._save_settings()
        model_size = self.combo_whisper_model.get()
        lang = self.combo_whisper_lang.get()
        device_pref = self.combo_whisper_device.get()
        hint_text = self.entry_reels_hint.get().strip()
        glossary_text = self.entry_reels_glossary.get().strip()
        enhance_speech = bool(self.chk_reels_enhance.get())
        anti_hall = bool(self.chk_reels_antihall.get())

        self.cancel_event.clear()
        self._set_busy(True, f"Připravuji AI přepis pro {os.path.basename(target_file)}...")
        self.progress_bar.set(0.02)

        self.txt_transcript.delete("1.0", "end")
        show_ts = bool(self.chk_show_timestamps.get())

        def _on_segment(seg: dict):
            line = f"{format_timestamp_short(seg['start'])} {seg['text']}\n" if show_ts else f"{seg['text']} "
            self.after(0, lambda l=line: self._append_transcript_live(l))

        def _on_prog(frac: float, msg: str):
            self.after(0, lambda v=frac: self.progress_bar.set(v))
            self.after(0, lambda m=msg: self.lbl_status.configure(text=m))

        def _worker():
            try:
                res = self.transcriber.transcribe(
                    media_path=target_file,
                    model_size=model_size,
                    language=lang,
                    device_preference=device_pref,
                    word_timestamps=True,
                    hint_text=hint_text,
                    glossary_text=glossary_text,
                    enhance_speech=enhance_speech,
                    anti_hallucination=anti_hall,
                    progress_callback=_on_prog,
                    segment_callback=_on_segment,
                    cancel_event=self.cancel_event,
                )
                self.last_transcription = res
                hall_note = f", odfiltrováno {res.filtered_hallucinations} halucinací" if res.filtered_hallucinations > 0 else ""
                done_msg = f"AI Přepis dokončen ({len(res.segments)} segmentů, jazyk: {res.detected_language.upper()}{hall_note})."
                self.after(0, lambda m=done_msg: self._set_busy(False, m))
            except Exception as e:
                err_s = str(e)
                self.after(0, lambda m=f"Chyba přepisu: {err_s}": self._set_busy(False, m))
                if not self.cancel_event.is_set():
                    self.after(0, lambda err=err_s: messagebox.showerror("Chyba při AI přepisu", err))

        threading.Thread(target=_worker, daemon=True).start()

    def _send_transcript_to_reels(self):
        if not self.last_transcription or not self.last_transcription.segments:
            messagebox.showwarning(
                "Chybí AI přepis",
                "Nejprve prosím spusťte 'Spustit AI Přepis', aby bylo co přenést do Reels titulků.",
            )
            return

        max_words = self._get_max_words_choice()
        chunks = group_words_into_reels_chunks(
            self.last_transcription.segments,
            max_words_per_chunk=max_words,
        )
        glossary_text = self.entry_reels_glossary.get().strip()
        if glossary_text:
            chunks, _ = apply_glossary_to_chunks(chunks, glossary_text)

        self.reels_chunks = chunks
        self.reels_chunks_before_gemma = []
        self.reels_last_gemma_changes = []
        self.btn_reels_undo.configure(state="disabled")
        self._set_reels_editor_text(format_chunks_for_editor(chunks))
        self._update_reels_qa_bar(chunks)
        self._update_reels_preview()
        self.tabview.set(TAB_REELS)
        self.lbl_status.configure(text=f"Převedeno {len(chunks)} bloků z AI Přepisu do Reels Titulků (se zachovaným word-level časováním).")

    def _append_transcript_live(self, text: str):
        self.txt_transcript.insert("end", text)
        self.txt_transcript.see("end")

    def _refresh_transcript_view(self):
        if not self.last_transcription:
            return
        show_ts = bool(self.chk_show_timestamps.get())
        self.txt_transcript.delete("1.0", "end")
        self.txt_transcript.insert("1.0", self.last_transcription.to_plain_text(include_timestamps=show_ts))

    def _copy_transcript(self):
        content = self.txt_transcript.get("1.0", "end").strip()
        if not content:
            return
        self.clipboard_clear()
        self.clipboard_append(content)
        self.lbl_status.configure(text="Text byl zkopírován do schránky.")

    def _export_transcript(self, fmt: str):
        if not self.last_transcription and fmt in {"srt", "vtt"}:
            messagebox.showwarning("Chybí časová data", "Pro export titulků (.SRT / .VTT) nejprve spusťte AI přepis.")
            return

        default_name = Path(self.selected_file).stem if self.selected_file else "prepis"
        save_path = filedialog.asksaveasfilename(
            title=f"Uložit přepis jako .{fmt.upper()}",
            initialfile=f"{default_name}.{fmt}",
            defaultextension=f".{fmt}",
            filetypes=[(f"Soubor {fmt.upper()}", f"*.{fmt}"), ("Všechny soubory", "*.*")],
        )
        if not save_path:
            return

        if fmt == "srt" and self.last_transcription:
            data = self.last_transcription.to_srt()
        elif fmt == "vtt" and self.last_transcription:
            data = self.last_transcription.to_vtt()
        else:
            data = self.txt_transcript.get("1.0", "end").strip()

        with open(save_path, "w", encoding="utf-8") as f:
            f.write(data)
        self.lbl_status.configure(text=f"Přepis uložen do: {save_path}")

    # ------------------------------------------------------------------
    # AKCE 4: BIONIC STUDIO / LM STUDIO INTEGRACE
    # ------------------------------------------------------------------
    def _get_selected_llm_model(self) -> str | None:
        val = self.combo_bionic_model.get().strip()
        if not val or val.startswith("Auto"):
            return None
        return val

    def _refresh_bionic_status_bg(self):
        ok, msg, llm_models = self.bionic_client.check_connection()
        color = vl.POSITIVE if ok else vl.DANGER
        prefix = "" if ok else ""

        def _upd():
            self.lbl_bionic_status.configure(text=vl.strip_emoji(prefix + msg), text_color=color)
            if ok and self.entry_bionic_url.get().strip() != self.bionic_client.base_url:
                self.entry_bionic_url.delete(0, "end")
                self.entry_bionic_url.insert(0, self.bionic_client.base_url)
            if llm_models:
                opts = ["Auto (Gemma / Výchozí)"] + llm_models
                cur = self.combo_bionic_model.get()
                self.combo_bionic_model.configure(values=opts)
                if cur in opts:
                    self.combo_bionic_model.set(cur)
                else:
                    self.combo_bionic_model.set(opts[0])

        self.after(0, _upd)

    def _on_test_bionic(self):
        url = self.entry_bionic_url.get().strip()
        self.bionic_client.base_url = url.rstrip("/")
        self._save_settings()
        self.lbl_bionic_status.configure(text="Testuji spojení...", text_color=vl.MUTED)
        threading.Thread(target=self._refresh_bionic_status_bg, daemon=True).start()

    def _start_bionic_processing(self):
        raw_text = self.txt_transcript.get("1.0", "end").strip()
        if not raw_text or raw_text.startswith("Zde se v reálném čase zobrazí"):
            messagebox.showwarning("Prázdný text", "Nejprve prosím vytvořte AI přepis audia nebo vložte text do pole.")
            return

        url = self.entry_bionic_url.get().strip()
        self.bionic_client.base_url = url.rstrip("/")
        self._save_settings()

        task_prompt = self.combo_bionic_task.get()
        chosen_llm = self._get_selected_llm_model()
        self._set_busy(True, "Odesílám přepis do Bionic Studia ke zpracování...")
        self.progress_bar.set(0.3)

        def _worker():
            ok, result_text = self.bionic_client.process_transcript(
                raw_text, task_prompt, model_id=chosen_llm
            )

            def _done():
                self.progress_bar.set(1.0 if ok else 0.0)
                if ok:
                    sep = "\n\n" + "=" * 65 + "\nVÝSTUP Z BIONIC STUDIA:\n" + "=" * 65 + "\n\n"
                    self.txt_transcript.insert("end", sep + result_text + "\n")
                    self.txt_transcript.see("end")
                    self._set_busy(False, "Bionic Studio úspěšně zpracovalo přepis!")
                else:
                    self._set_busy(False, "Nelze zpracovat v Bionic Studiu.")
                    messagebox.showerror("Bionic Studio nedostupné", result_text)

            self.after(0, _done)

        threading.Thread(target=_worker, daemon=True).start()

    # ------------------------------------------------------------------
    # AKCE 5: REELS PRESETY, STYL, EDITOR NÁSTROJE, QA, GEMMA 4 & OVERLAY
    # ------------------------------------------------------------------
    def _get_all_preset_names(self) -> list[str]:
        names = list(REELS_STYLE_PRESETS.keys())
        custom_presets = self.settings.get("custom_presets") or {}
        for k in custom_presets.keys():
            if k not in names:
                names.append(k)
        return names

    def _sync_color_dropdown(self, menu: ctk.CTkOptionMenu, hex_color: str):
        hex_up = hex_color.upper()
        for val in menu.cget("values"):
            if hex_up in val.upper():
                menu.set(val)
                return
        menu.set(f"Vlastní ({hex_up})")

    def _apply_reels_preset(self, preset_name: str):
        custom_presets = self.settings.get("custom_presets") or {}
        cfg = REELS_STYLE_PRESETS.get(preset_name) or custom_presets.get(preset_name)
        if not cfg:
            return

        if cfg.get("font_name"):
            self.combo_reels_font.set(cfg["font_name"])
        if cfg.get("font_size_label"):
            self.combo_reels_fontsize.set(cfg["font_size_label"])
        if cfg.get("primary_color"):
            self.reels_primary_hex = cfg["primary_color"].upper()
            self._sync_color_dropdown(self.combo_reels_pcolor, self.reels_primary_hex)
        if cfg.get("highlight_color"):
            self.reels_highlight_hex = cfg["highlight_color"].upper()
            self._sync_color_dropdown(self.combo_reels_hcolor, self.reels_highlight_hex)
        if cfg.get("outline_color"):
            self.reels_outline_hex = cfg["outline_color"].upper()
        if cfg.get("outline_label"):
            self.combo_reels_outline.set(cfg["outline_label"])
        if cfg.get("pos_label"):
            self.combo_reels_pos.set(cfg["pos_label"])
        if cfg.get("marginv_label"):
            self.combo_reels_marginv.set(cfg["marginv_label"])
        if cfg.get("karaoke_mode_label") in KARAOKE_MODE_OPTIONS:
            self.combo_reels_karaoke_mode.set(cfg["karaoke_mode_label"])

        for chk, key in (
            (self.chk_reels_caps, "uppercase"),
            (self.chk_reels_pop, "pop_animation"),
            (self.chk_reels_box, "box_background"),
        ):
            if cfg.get(key):
                chk.select()
            else:
                chk.deselect()

        self._update_reels_preview()
        self._save_settings()
        self.lbl_status.configure(text=f"Aplikována šablona vzhledu: {preset_name}")

    def _save_custom_reels_preset(self):
        dialog = ctk.CTkInputDialog(
            text="Zadejte název vaší vlastní šablony vzhledu titulků:",
            title="Uložit vlastní šablonu stylu",
        )
        name = dialog.get_input()
        if not name or not name.strip():
            return
        preset_key = f"Vlastní · {name.strip()}"
        custom_presets = self.settings.setdefault("custom_presets", {})
        custom_presets[preset_key] = {
            "font_name": self.combo_reels_font.get(),
            "font_size_label": self.combo_reels_fontsize.get(),
            "primary_color": self.reels_primary_hex,
            "highlight_color": self.reels_highlight_hex,
            "outline_color": self.reels_outline_hex,
            "outline_label": self.combo_reels_outline.get(),
            "pos_label": self.combo_reels_pos.get(),
            "marginv_label": self.combo_reels_marginv.get(),
            "karaoke_mode_label": self.combo_reels_karaoke_mode.get(),
            "uppercase": bool(self.chk_reels_caps.get()),
            "pop_animation": bool(self.chk_reels_pop.get()),
            "box_background": bool(self.chk_reels_box.get()),
        }
        self.combo_reels_preset.configure(values=self._get_all_preset_names())
        self.combo_reels_preset.set(preset_key)
        self._save_settings()
        self.lbl_status.configure(text=f"Vlastní šablona '{preset_key}' byla uložena.")

    def _on_preset_pcolor(self, choice: str):
        m = re.search(r"#([0-9A-Fa-f]{6})", choice)
        if m:
            self.reels_primary_hex = "#" + m.group(1).upper()
            self._update_reels_preview()

    def _on_preset_hcolor(self, choice: str):
        m = re.search(r"#([0-9A-Fa-f]{6})", choice)
        if m:
            self.reels_highlight_hex = "#" + m.group(1).upper()
            self._update_reels_preview()

    def _pick_reels_color(self, target: str):
        initial = (
            self.reels_primary_hex if target == "primary"
            else (self.reels_highlight_hex if target == "highlight" else self.reels_outline_hex)
        )
        rgb, hex_val = colorchooser.askcolor(color=initial, title="Vyberte barvu pro Reels titulky")
        if hex_val:
            hex_clean = hex_val.upper()
            if target == "primary":
                self.reels_primary_hex = hex_clean
                self.combo_reels_pcolor.set(f"Vlastní ({hex_clean})")
            elif target == "highlight":
                self.reels_highlight_hex = hex_clean
                self.combo_reels_hcolor.set(f"Vlastní ({hex_clean})")
            else:
                self.reels_outline_hex = hex_clean
            self._update_reels_preview()

    def _resolve_reels_resolution(self) -> tuple[int, int]:
        res_choice = self.combo_reels_res.get()
        if "2160x3840" in res_choice:
            return 2160, 3840
        if "1920x1080" in res_choice:
            return 1920, 1080
        if "3840x2160" in res_choice:
            return 3840, 2160
        if "1080x1080" in res_choice:
            return 1080, 1080
        if "1080x1350" in res_choice:
            return 1080, 1350
        if "Podle zdrojového" in res_choice and self.selected_file_info:
            w = int(self.selected_file_info.get("width") or 1080)
            h = int(self.selected_file_info.get("height") or 1920)
            return w, h
        return 1080, 1920

    def _resolve_reels_fps(self) -> int:
        fps_choice = self.combo_reels_fps.get()
        if "Auto FPS" in fps_choice:
            src_fps = float(self.selected_file_info.get("fps") or 30.0) if self.selected_file_info else 30.0
            return max(15, min(120, int(round(src_fps))))
        try:
            return int(fps_choice.split(" ")[0])
        except Exception:
            return 30

    def _get_current_reels_style(self) -> ReelsSubtitleStyle:
        font_name = self.combo_reels_font.get()
        font_size = int(self.combo_reels_fontsize.get().split(" ")[0])
        outline_w = int(self.combo_reels_outline.get().split(" ")[0])
        margin_v = int(self.combo_reels_marginv.get().split(" ")[0])
        w_px, h_px = self._resolve_reels_resolution()

        scale_factor = max(w_px, h_px) / 1920.0
        scaled_font_size = max(24, int(round(font_size * scale_factor)))
        scaled_outline = max(0, int(round(outline_w * scale_factor)))
        scaled_margin_v = max(20, int(round(margin_v * scale_factor)))
        karaoke_mode = _karaoke_label_to_mode(self.combo_reels_karaoke_mode.get())

        return ReelsSubtitleStyle(
            font_name=font_name,
            font_size=scaled_font_size,
            primary_color=self.reels_primary_hex,
            highlight_color=self.reels_highlight_hex,
            outline_color=self.reels_outline_hex,
            outline_width=scaled_outline,
            shadow_depth=3 if scaled_outline > 0 else 0,
            box_background=bool(self.chk_reels_box.get()),
            uppercase=bool(self.chk_reels_caps.get()),
            karaoke_mode=karaoke_mode,
            pop_animation=bool(self.chk_reels_pop.get()),
            alignment=self.combo_reels_pos.get(),
            margin_v=scaled_margin_v,
            play_res_x=w_px,
            play_res_y=h_px,
            safe_zone_guides=bool(self.chk_reels_safezone.get()),
        )

    def _get_preview_sample_text(self) -> str:
        """Použije první reálný titulek z editoru, nebo výchozí ukázkový text."""
        try:
            raw = self.txt_reels_editor.get("1.0", "end").strip()
            for line in raw.splitlines():
                m = re.match(r"^\[[^\]]+\]\s*(.+)$", line.strip())
                if m:
                    txt = m.group(1).strip()
                    if txt and not txt.startswith("Ukázka dynamických"):
                        return txt[:48]
        except Exception:
            pass
        return "TOHLE VIDEO JE BOMBA!"

    def _update_reels_preview(self):
        try:
            style = self._get_current_reels_style()
            sample = self._get_preview_sample_text()
            pil_img = render_style_preview_image(style, sample_text=sample, preview_size=(360, 140))
            ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(360, 140))
            self.lbl_reels_preview.configure(image=ctk_img, text="")
            self.lbl_reels_preview._image_ref = ctk_img
        except Exception:
            pass

    def _update_reels_qa_bar(self, chunks: list[dict]):
        qa = analyze_subtitle_quality(chunks)
        self.reels_last_qa = qa
        score = qa.get("score", 100)
        color = vl.POSITIVE if score >= 88 else (vl.ACCENT_STRONG if score >= 70 else vl.DANGER)
        self.lbl_reels_qa.configure(text=qa.get("summary", ""), text_color=color)

    def _on_reels_editor_edited(self):
        if hasattr(self, "_reels_edit_after_id") and self._reels_edit_after_id:
            try:
                self.after_cancel(self._reels_edit_after_id)
            except Exception:
                pass
        self._reels_edit_after_id = self.after(450, self._refresh_qa_and_preview_from_editor)

    def _refresh_qa_and_preview_from_editor(self):
        try:
            raw = self.txt_reels_editor.get("1.0", "end").strip()
            if not raw or "Jak na to:" in raw:
                return
            chunks = parse_chunks_from_editor(raw, self.reels_chunks)
            if chunks:
                self._update_reels_qa_bar(chunks)
                self._update_reels_preview()
        except Exception:
            pass

    def _get_max_words_choice(self) -> int:
        val = self.combo_reels_words.get()
        if val.startswith("1 "):
            return 1
        if val.startswith("2–3"):
            return 3
        if val.startswith("4–5"):
            return 5
        return 7

    def _on_import_reels_subtitles(self):
        fpath = filedialog.askopenfilename(
            title="Importovat titulky (.SRT / .VTT / .ASS)",
            filetypes=[
                ("Soubory titulků", "*.srt *.vtt *.ass"),
                ("SubRip (.srt)", "*.srt"),
                ("WebVTT (.vtt)", "*.vtt"),
                ("Advanced SubStation (.ass)", "*.ass"),
                ("Všechny soubory", "*.*"),
            ],
        )
        if not fpath:
            return
        try:
            chunks = import_subtitles_file(fpath)
            if not chunks:
                messagebox.showwarning("Prázdný soubor", "V souboru nebyly nalezeny žádné platné titulky.")
                return
            self.reels_chunks = chunks
            self.reels_chunks_before_gemma = []
            self.reels_last_gemma_changes = []
            self.btn_reels_undo.configure(state="disabled")
            self._set_reels_editor_text(format_chunks_for_editor(chunks))
            self._update_reels_qa_bar(chunks)
            self._update_reels_preview()
            self.lbl_status.configure(text=f"Načteno {len(chunks)} titulků ze souboru {os.path.basename(fpath)}.")
        except Exception as e:
            messagebox.showerror("Chyba při importu titulků", str(e))

    def _on_fix_reels_timing(self):
        raw_editor = self.txt_reels_editor.get("1.0", "end").strip()
        chunks = parse_chunks_from_editor(raw_editor, self.reels_chunks)
        if not chunks:
            messagebox.showwarning("Žádné titulky", "V editoru nejsou žádné časované titulky.")
            return
        fixed = sanitize_chunks_timing(chunks, min_chunk_duration=0.22, close_micro_gaps_sec=0.12)
        self.reels_chunks = fixed
        self._set_reels_editor_text(format_chunks_for_editor(fixed))
        self._update_reels_qa_bar(fixed)
        self.lbl_status.configure(text=f"Časování vyčištěno pro {len(fixed)} bloků (žádné překryvy ani mikro-mezery).")

    def _open_shift_timing_dialog(self):
        raw_editor = self.txt_reels_editor.get("1.0", "end").strip()
        chunks = parse_chunks_from_editor(raw_editor, self.reels_chunks)
        if not chunks:
            messagebox.showwarning("Žádné titulky", "V editoru nejsou žádné časované titulky.")
            return

        dialog = ctk.CTkInputDialog(
            text="Posun všech titulků v milisekundách (např. -50 pro dřívější nástup, +120 pro zpoždění):",
            title="Globální posun časování (±ms)",
        )
        raw_val = dialog.get_input()
        if not raw_val:
            return
        try:
            ms = float(raw_val.strip().replace(",", "."))
        except ValueError:
            messagebox.showwarning("Neplatná hodnota", "Zadejte prosím číslo v milisekundách (např. -50 nebo 100).")
            return

        shifted = shift_chunks_timing(chunks, ms / 1000.0)
        self.reels_chunks = shifted
        self._set_reels_editor_text(format_chunks_for_editor(shifted))
        self._update_reels_qa_bar(shifted)
        self.lbl_status.configure(text=f"Všechny titulky posunuty o {ms:+.0f} ms.")

    def _open_find_replace_dialog(self):
        raw_editor = self.txt_reels_editor.get("1.0", "end").strip()
        chunks = parse_chunks_from_editor(raw_editor, self.reels_chunks)
        if not chunks:
            messagebox.showwarning("Žádné titulky", "V editoru nejsou žádné časované titulky.")
            return

        win = ctk.CTkToplevel(self)
        win.title("Najít a nahradit v titulcích")
        win.geometry("430x210")
        win.transient(self)
        win.grab_set()
        win.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(win, text="Najít text:", font=vl.font("ui")).grid(
            row=0, column=0, padx=14, pady=(16, 6), sticky="w"
        )
        e_find = ctk.CTkEntry(win, placeholder_text="Např. da vinči")
        e_find.grid(row=0, column=1, padx=14, pady=(16, 6), sticky="ew")

        ctk.CTkLabel(win, text="Nahradit za:", font=vl.font("ui")).grid(
            row=1, column=0, padx=14, pady=6, sticky="w"
        )
        e_repl = ctk.CTkEntry(win, placeholder_text="Např. DaVinci")
        e_repl.grid(row=1, column=1, padx=14, pady=6, sticky="ew")

        chk_case = ctk.CTkCheckBox(win, text="Rozlišovat VELKÁ/malá písmena")
        chk_case.grid(row=2, column=0, columnspan=2, padx=14, pady=6, sticky="w")

        def _do_replace():
            f_txt = e_find.get()
            r_txt = e_repl.get()
            if not f_txt:
                return
            cur_chunks = parse_chunks_from_editor(self.txt_reels_editor.get("1.0", "end").strip(), self.reels_chunks)
            updated, count = search_and_replace_chunks(cur_chunks, f_txt, r_txt, case_sensitive=bool(chk_case.get()))
            if count > 0:
                self.reels_chunks = updated
                self._set_reels_editor_text(format_chunks_for_editor(updated))
                self._update_reels_qa_bar(updated)
                self._update_reels_preview()
                self.lbl_status.configure(text=f"Nahrazeno v {count} titulkových blocích (word-level časování zachováno).")
            else:
                messagebox.showinfo("Nenalezeno", f"Výraz „{f_txt}“ nebyl v titulcích nalezen.")
            win.destroy()

        ctk.CTkButton(win, text="Nahradit vše", command=_do_replace, height=34, **vl.button("primary")).grid(
            row=3, column=0, columnspan=2, padx=14, pady=(10, 14), sticky="ew"
        )
        e_find.focus()

    def _open_diff_and_qa_dialog(self):
        raw_editor = self.txt_reels_editor.get("1.0", "end").strip()
        chunks = parse_chunks_from_editor(raw_editor, self.reels_chunks)
        qa = analyze_subtitle_quality(chunks) if chunks else {}

        win = ctk.CTkToplevel(self)
        win.title("Přehled oprav (Gemma 4 Diff) & QA Diagnostika")
        win.geometry("760x540")
        win.transient(self)

        box = ctk.CTkTextbox(win, font=vl.font("code"), wrap="word")
        box.pack(fill="both", expand=True, padx=14, pady=14)

        lines = []
        lines.append("=" * 68)
        lines.append("AUTOMATICKÁ DIAGNOSTIKA KVALITY TITULKŮ (QA)")
        lines.append("=" * 68)
        lines.append(qa.get("summary", "Žádné titulky."))
        if qa.get("issues"):
            lines.append("")
            lines.append(f"Nalezené položky ke kontrole ({len(qa['issues'])}):")
            for item in qa["issues"][:80]:
                lines.append("  " + item)
        else:
            lines.append("  Nebyly nalezeny žádné problémy s časováním, délkou ani jistotou přepisu!")

        lines.append("")
        lines.append("=" * 68)
        lines.append(f"PŘEHLED ZMĚN PROVEDENÝCH GEMMA 4 / SLOVNÍKEM ({len(self.reels_last_gemma_changes)} změn)")
        lines.append("=" * 68)
        if self.reels_last_gemma_changes:
            for chg in self.reels_last_gemma_changes:
                lines.append(f"  #{chg['index']} [{chg['time']}]:")
                lines.append(f"    PŘED: {chg['before']}")
                lines.append(f"    PO:   {chg['after']}")
        else:
            lines.append("  (Zatím nebyly zaznamenány žádné změny z korektury Gemma 4.)")

        box.insert("1.0", "\n".join(lines))
        box.configure(state="disabled")

    def _undo_reels_gemma(self):
        if not self.reels_chunks_before_gemma:
            return
        self.reels_chunks = copy.deepcopy(self.reels_chunks_before_gemma)
        self.reels_chunks_before_gemma = []
        self.reels_last_gemma_changes = []
        self.btn_reels_undo.configure(state="disabled")
        self._set_reels_editor_text(format_chunks_for_editor(self.reels_chunks))
        self._update_reels_qa_bar(self.reels_chunks)
        self._update_reels_preview()
        self.lbl_status.configure(text="↩ Obnoven původní přepis před korekturou Gemma 4.")

    def _start_reels_transcribe_and_correct(self):
        target_file = self.selected_file or (self.files[0] if self.files else None)
        if not target_file or not os.path.exists(target_file):
            messagebox.showwarning("Žádný soubor", "Nejprve prosím vyberte vlevo video nebo audio soubor.")
            return

        self._save_settings()
        model_size = self.combo_whisper_model.get()
        lang = self.combo_whisper_lang.get()
        device_pref = self.combo_whisper_device.get()
        max_words = self._get_max_words_choice()
        use_gemma = bool(self.chk_reels_use_gemma.get())
        enhance_speech = bool(self.chk_reels_enhance.get())
        anti_hall = bool(self.chk_reels_antihall.get())
        hint_text = self.entry_reels_hint.get().strip()
        glossary_text = self.entry_reels_glossary.get().strip()
        chosen_llm = self._get_selected_llm_model()

        t_start = parse_time_input(self.entry_reels_start.get())
        t_end = parse_time_input(self.entry_reels_end.get())

        self.cancel_event.clear()
        self._set_busy(True, f"Spouštím Whisper Turbo s přesným word-level časováním pro {os.path.basename(target_file)}...")
        self.progress_bar.set(0.02)
        self.txt_reels_editor.delete("1.0", "end")
        self.reels_last_gemma_changes = []
        self.reels_chunks_before_gemma = []
        self.btn_reels_undo.configure(state="disabled")

        def _on_prog(frac: float, msg: str):
            scaled = frac * (0.55 if use_gemma else 1.0)
            self.after(0, lambda v=scaled: self.progress_bar.set(v))
            self.after(0, lambda m=msg: self.lbl_status.configure(text=m))

        def _worker():
            try:
                res = self.transcriber.transcribe(
                    media_path=target_file,
                    model_size=model_size,
                    language=lang,
                    device_preference=device_pref,
                    word_timestamps=True,
                    trim_start_sec=t_start,
                    trim_end_sec=t_end,
                    hint_text=hint_text,
                    glossary_text=glossary_text,
                    enhance_speech=enhance_speech,
                    anti_hallucination=anti_hall,
                    progress_callback=_on_prog,
                    cancel_event=self.cancel_event,
                )

                chunks = group_words_into_reels_chunks(
                    res.segments,
                    max_words_per_chunk=max_words,
                )
                self.reels_chunks = chunks
                initial_editor_txt = format_chunks_for_editor(chunks)
                self.after(0, lambda t=initial_editor_txt, c=chunks: (
                    self._set_reels_editor_text(t),
                    self._update_reels_qa_bar(c),
                    self._update_reels_preview(),
                ))

                hall_tag = f" (odfiltrováno {res.filtered_hallucinations} halucinací)" if res.filtered_hallucinations > 0 else ""
                status_note = f"Whisper přepsal {len(chunks)} Reels titulků{hall_tag}."

                if use_gemma and chunks and not self.cancel_event.is_set():
                    pre_gemma_snapshot = copy.deepcopy(chunks)
                    diff_records: list[dict] = []
                    ok_g, corrected_chunks, g_msg = correct_chunks_with_gemma(
                        chunks=chunks,
                        bionic_client=self.bionic_client,
                        custom_hint=hint_text,
                        glossary_text=glossary_text,
                        model_id=chosen_llm,
                        progress_callback=lambda f, m: (
                            self.after(0, lambda v=f: self.progress_bar.set(v)),
                            self.after(0, lambda t=m: self.lbl_status.configure(text=t)),
                        ),
                        cancel_event=self.cancel_event,
                        changes_out=diff_records,
                    )
                    if ok_g:
                        self.reels_chunks_before_gemma = pre_gemma_snapshot
                        self.reels_last_gemma_changes = diff_records
                        self.reels_chunks = corrected_chunks
                        corr_txt = format_chunks_for_editor(corrected_chunks)
                        self.after(0, lambda t=corr_txt, c=corrected_chunks: (
                            self._set_reels_editor_text(t),
                            self._update_reels_qa_bar(c),
                            self._update_reels_preview(),
                            self.btn_reels_undo.configure(state="normal"),
                        ))
                        status_note = f"Hotovo! {g_msg}"
                    else:
                        status_note = f"Whisper hotov ({len(chunks)} titulků{hall_tag}). Info z LLM: {g_msg}"
                elif glossary_text and chunks:
                    # I bez Gemmy aplikovat explicitní pravidla slovníku
                    g_chunks, g_cnt = apply_glossary_to_chunks(chunks, glossary_text)
                    if g_cnt > 0:
                        self.reels_chunks = g_chunks
                        self.after(0, lambda t=format_chunks_for_editor(g_chunks), c=g_chunks: (
                            self._set_reels_editor_text(t),
                            self._update_reels_qa_bar(c),
                            self._update_reels_preview(),
                        ))
                        status_note += f" Slovník upravil {g_cnt} bloků."

                self.after(0, lambda: self.progress_bar.set(1.0))
                self.after(0, lambda s=status_note: self._set_busy(False, s))

            except Exception as e:
                err_s = str(e)
                self.after(0, lambda m=f"Chyba při přípravě Reels titulků: {err_s}": self._set_busy(False, m))
                if not self.cancel_event.is_set():
                    self.after(0, lambda err=err_s: messagebox.showerror("Chyba", err))

        threading.Thread(target=_worker, daemon=True).start()

    def _set_reels_editor_text(self, text: str):
        self.txt_reels_editor.delete("1.0", "end")
        self.txt_reels_editor.insert("1.0", text)

    def _start_reels_gemma_only(self):
        raw_editor = self.txt_reels_editor.get("1.0", "end").strip()
        chunks = parse_chunks_from_editor(raw_editor, self.reels_chunks)
        if not chunks:
            messagebox.showwarning("Žádné titulky", "V editoru nejsou žádné časované titulky [MM:SS -> MM:SS]. Nejprve spusťte přepis nebo importujte .SRT.")
            return

        self._save_settings()
        hint_text = self.entry_reels_hint.get().strip()
        glossary_text = self.entry_reels_glossary.get().strip()
        chosen_llm = self._get_selected_llm_model()
        pre_snapshot = copy.deepcopy(chunks)

        self.cancel_event.clear()
        self._set_busy(True, "Odesílám titulky do lokálního LLM ke kontextové opravě...")
        self.progress_bar.set(0.15)

        def _worker():
            diff_records: list[dict] = []
            ok_g, corrected_chunks, g_msg = correct_chunks_with_gemma(
                chunks=chunks,
                bionic_client=self.bionic_client,
                custom_hint=hint_text,
                glossary_text=glossary_text,
                model_id=chosen_llm,
                progress_callback=lambda f, m: (
                    self.after(0, lambda v=f: self.progress_bar.set(v)),
                    self.after(0, lambda t=m: self.lbl_status.configure(text=t)),
                ),
                cancel_event=self.cancel_event,
                changes_out=diff_records,
            )

            def _done():
                self.progress_bar.set(1.0 if ok_g else 0.0)
                if ok_g:
                    self.reels_chunks_before_gemma = pre_snapshot
                    self.reels_last_gemma_changes = diff_records
                    self.reels_chunks = corrected_chunks
                    self._set_reels_editor_text(format_chunks_for_editor(corrected_chunks))
                    self._update_reels_qa_bar(corrected_chunks)
                    self._update_reels_preview()
                    self.btn_reels_undo.configure(state="normal")
                    self._set_busy(False, f"{g_msg}")
                else:
                    self._set_busy(False, f"{g_msg}")
                    if not self.cancel_event.is_set():
                        messagebox.showwarning("Gemma 4 korektura", g_msg)

            self.after(0, _done)

        threading.Thread(target=_worker, daemon=True).start()

    def _start_reels_export(self):
        raw_editor = self.txt_reels_editor.get("1.0", "end").strip()
        chunks = parse_chunks_from_editor(raw_editor, self.reels_chunks)
        if not chunks:
            messagebox.showwarning(
                "Žádné titulky",
                "Nejprve prosím spusťte přepis nebo naimportujte soubor titulků (.SRT / .VTT / .ASS).",
            )
            return

        self._save_settings()
        self.reels_chunks = chunks
        target_file = self.selected_file or (self.files[0] if self.files else None)
        export_mode = self.combo_reels_export_mode.get()
        fps = self._resolve_reels_fps()
        style = self._get_current_reels_style()
        burn_crop = bool(self.chk_reels_burn_crop.get())

        t_start = parse_time_input(self.entry_reels_start.get())
        t_end = parse_time_input(self.entry_reels_end.get())
        reset_zero = "00:00" in self.combo_reels_timeline_mode.get()

        if "Průhledné .MOV" in export_mode or "ProRes 4444" in export_mode or "Hotové .MOV" in export_mode:
            ext = "mov"
            if "ProRes 4444" in export_mode:
                tag = "_reels_overlay_prores4444_alpha"
            elif "Průhledné" in export_mode:
                tag = "_reels_overlay_alpha"
            else:
                tag = "_reels_subtitled"
        elif "Pouze titulkové" in export_mode:
            ext = "ass"
            tag = "_reels_subtitles"
        else:
            ext = "mp4"
            if "Černé pozadí" in export_mode:
                tag = "_reels_overlay_black"
            elif "Zelené plátno" in export_mode:
                tag = "_reels_overlay_greenscreen"
            else:
                tag = "_reels_subtitled"

        if target_file and os.path.exists(target_file):
            out_path = self._resolve_output_path(target_file, ext, suffix_tag=tag)
            total_dur = float(self.selected_file_info.get("duration_sec") or 0.0)
            if total_dur <= 0:
                info = probe_media_info(target_file)
                total_dur = float(info.get("duration_sec") or 0.0)
        else:
            out_folder = self._get_youtube_download_folder()
            out_path = os.path.join(out_folder, f"reels_overlay{tag}.{ext}")
            total_dur = max(ch["end"] for ch in chunks) + 0.5

        if total_dur <= 0:
            total_dur = max(ch["end"] for ch in chunks) + 0.5

        self.cancel_event.clear()
        self._set_busy(True, f"Generuji Reels Video Overlay ({os.path.basename(out_path)}, {fps} fps)...")
        self.progress_bar.set(0.05)

        def _on_prog(frac: float, msg: str):
            self.after(0, lambda v=frac: self.progress_bar.set(v))
            self.after(0, lambda m=msg: self.lbl_status.configure(text=m))

        def _worker():
            ok, msg_or_path = render_reels_video_overlay(
                chunks=chunks,
                style=style,
                output_path=out_path,
                export_mode=export_mode,
                total_duration_sec=total_dur,
                fps=fps,
                source_video_path=target_file,
                trim_start_sec=t_start,
                trim_end_sec=t_end,
                reset_timeline_to_zero=reset_zero,
                burn_in_crop=burn_crop,
                progress_callback=_on_prog,
                cancel_event=self.cancel_event,
            )

            def _done():
                self.progress_bar.set(1.0 if ok else 0.0)
                if ok:
                    self._set_busy(False, f"Reels Overlay vyexportován: {out_path}")
                    davinci_tip = (
                        "\n\nTIP PRO DAVINCI RESOLVE:\n"
                        "• ProRes 4444 / Průhledné .MOV: Přetáhněte soubor rovnou do Video Track 2 (V2) nad video — Alfa kanál je ihned průhledný!\n"
                        "• Černé pozadí .MP4: Vložte do V2 a v Inspectoru -> Composite Mode zvolte 'Screen' nebo 'Add'.\n"
                        "• Vedle videa byly automaticky uloženy i titulkové soubory .ASS, .SRT a .VTT."
                    )
                    messagebox.showinfo(
                        "Reels Titulky & Overlay hotovy!",
                        f"Výstup byl úspěšně uložen:\n{msg_or_path}{davinci_tip}",
                    )
                else:
                    self._set_busy(False, f"Chyba při renderu Reels titulků: {msg_or_path}")
                    if not self.cancel_event.is_set():
                        messagebox.showerror("Chyba při generování Reels Overlaye", msg_or_path)

            self.after(0, _done)

        threading.Thread(target=_worker, daemon=True).start()

    # ------------------------------------------------------------------
    # AKCE 6: VIZUÁLNÍ AI LOG PRO AI VIDEO EDITING (CAPRL-VIDEO-4B & QWEN3-VL)
    # ------------------------------------------------------------------
    def _is_vision_hf_backend(self) -> bool:
        return "PyTorch" in self.combo_vision_backend.get() or "HuggingFace" in self.combo_vision_backend.get()

    def _on_vision_backend_change(self, _choice: str = "", refresh: bool = True):
        if self._is_vision_hf_backend():
            self.vision_api_frame.grid_remove()
            self.vision_hf_frame.grid()
        else:
            self.vision_hf_frame.grid_remove()
            self.vision_api_frame.grid()
        if refresh:
            self._start_vision_status_refresh()

    def _start_vision_status_refresh(self, force: bool = False):
        """Načte hodnoty z widgetů v hlavním (Tk) vlákně a samotné ověření pustí na pozadí."""
        use_hf = self._is_vision_hf_backend()
        api_url = self.entry_vision_api_url.get().strip()
        self.lbl_vision_backend_status.configure(
            text="Ověřuji lokální Vision AI prostředí...",
            text_color=vl.MUTED,
        )
        threading.Thread(
            target=self._refresh_vision_status_bg,
            args=(use_hf, api_url, force),
            daemon=True,
        ).start()

    def _refresh_vision_status_bg(self, use_hf: bool = True, api_url: str = "", force: bool = False):
        try:
            if use_hf:
                deps = check_local_vlm_dependencies(force_refresh=force)
                txt = deps["status_text"]
                color = vl.POSITIVE if deps["ready"] else vl.DANGER
                self.after(0, lambda t=txt, c=color: self.lbl_vision_backend_status.configure(text=vl.strip_emoji(t), text_color=c))
                return

            api = self.visual_analyzer.api_backend
            if api_url and api_url.rstrip("/") != api.base_url:
                api.base_url = api_url.rstrip("/")
                api.last_models = []
            ok, msg, models = api.check_connection()
            color = vl.POSITIVE if ok else vl.DANGER
            prefix = "" if ok else ""
            resolved_url = api.base_url

            def _upd_api():
                self.lbl_vision_backend_status.configure(text=vl.strip_emoji(prefix + msg), text_color=color)
                if ok and self.entry_vision_api_url.get().strip() != resolved_url:
                    self.entry_vision_api_url.delete(0, "end")
                    self.entry_vision_api_url.insert(0, resolved_url)
                if models:
                    opts = ["Auto (Qwen3-VL / CapRL)"] + models
                    cur = self.combo_vision_api_model.get()
                    self.combo_vision_api_model.configure(values=opts)
                    self.combo_vision_api_model.set(cur if cur in opts else opts[0])

            self.after(0, _upd_api)
        except Exception as e:
            err_s = str(e)
            try:
                self.after(
                    0,
                    lambda: self.lbl_vision_backend_status.configure(
                        text=f"Ověření selhalo: {err_s[:160]}", text_color=vl.DANGER
                    ),
                )
            except Exception:
                pass

    def _on_pick_vision_folder(self):
        d = filedialog.askdirectory(title="Vyberte složku s videi pro dávkový vizuální AI log")
        if d:
            self.visual_folder_path = d
            self.entry_vision_folder.delete(0, "end")
            self.entry_vision_folder.insert(0, d)
            self.combo_vision_source.set(VISION_SOURCE_OPTIONS[2])
            self._save_settings()
            vids = collect_videos_from_folder(d, recursive=bool(self.chk_vision_recursive.get()))
            self.lbl_status.configure(text=f"Složka vybrána: nalezeno {len(vids)} videí k vizuální analýze.")

    def _on_pick_vision_local_model_dir(self):
        d = filedialog.askdirectory(title="Vyberte lokální složku staženého modelu (CapRL-Video-4B / Qwen3-VL)")
        if d:
            self.entry_vision_custom_model.delete(0, "end")
            self.entry_vision_custom_model.insert(0, d)
            self._save_settings()

    def _on_unload_vision_vram(self):
        if self.is_busy:
            return
        self.visual_analyzer.unload_local_model()
        self.lbl_status.configure(text="Lokální Vision model byl uvolněn z GPU VRAM.")

    def _resolve_vision_prompt_mode(self) -> str:
        val = self.combo_vision_mode.get()
        if "CapRL-Video-4B" in val:
            return PROMPT_MODE_CAPRL_OFFICIAL
        if "Rychlý B-roll" in val:
            return PROMPT_MODE_BROLL_FAST
        return PROMPT_MODE_AI_EDITING

    def _resolve_vision_lang(self) -> str:
        val = self.combo_vision_lang.get().lower()
        if "(en" in val or "angli" in val:
            return "en"
        if "(sk" in val or "sloven" in val:
            return "sk"
        return "cs"

    def _resolve_vision_float_prefix(self, text: str, default_val: float) -> float:
        try:
            return float(text.split(" ")[0].replace(",", "."))
        except Exception:
            return default_val

    def _collect_vision_targets(self) -> tuple[list[str], str | None]:
        src_mode = self.combo_vision_source.get()
        if "Celá složka" in src_mode:
            folder = self.entry_vision_folder.get().strip()
            if not folder or not os.path.isdir(folder):
                messagebox.showwarning(
                    "Chybí složka videí",
                    "Nejprve prosím vyberte platnou složku videí tlačítkem 'Složka'.",
                )
                return [], None
            vids = collect_videos_from_folder(folder, recursive=bool(self.chk_vision_recursive.get()))
            if not vids:
                messagebox.showwarning("Prázdná složka", f"Ve složce '{folder}' nebyla nalezena žádná podporovaná videa.")
                return [], None
            return vids, folder

        if "Všechna videa ve frontě" in src_mode:
            vids = [f for f in self.files if Path(f).suffix.lower() in SUPPORTED_VIDEO_EXTS and os.path.isfile(f)]
            if not vids:
                messagebox.showwarning("Žádná videa ve frontě", "Přidejte nejprve video soubory do levého panelu.")
                return [], None
            return vids, None

        # Aktuálně vybrané video
        target = self.selected_file or (self.files[0] if self.files else None)
        if not target or not os.path.isfile(target):
            messagebox.showwarning("Žádné video", "Vyberte prosím video v levém panelu nebo zvolte 'Celá složka videí'.")
            return [], None
        if Path(target).suffix.lower() not in SUPPORTED_VIDEO_EXTS:
            messagebox.showwarning("Není video", f"Soubor '{os.path.basename(target)}' není podporované video.")
            return [], None
        return [target], None

    def _start_vision_analysis(self):
        video_paths, batch_folder = self._collect_vision_targets()
        if not video_paths:
            return

        self._save_settings()

        use_hf = self._is_vision_hf_backend()
        backend_type = BACKEND_HF_LOCAL if use_hf else BACKEND_OPENAI_SERVER

        api_url_entry = self.entry_vision_api_url.get().strip()
        if use_hf:
            custom_mdl = self.entry_vision_custom_model.get().strip()
            model_id = custom_mdl if custom_mdl else resolve_vision_model_id(self.combo_vision_hf_model.get())
            api_url = None
        else:
            api_url = self.entry_vision_api_url.get().strip()
            chosen_api = self.combo_vision_api_model.get().strip()
            model_id = None if (not chosen_api or chosen_api.startswith("Auto")) else chosen_api

        precision = self.combo_vision_precision.get()
        prompt_mode = self._resolve_vision_prompt_mode()
        out_lang = self._resolve_vision_lang()
        sample_fps = self._resolve_vision_float_prefix(self.combo_vision_fps.get(), 1.0)
        window_sec = self._resolve_vision_float_prefix(self.combo_vision_window.get(), 45.0)
        max_side = int(self._resolve_vision_float_prefix(self.combo_vision_res.get(), 560.0))
        custom_focus = self.entry_vision_focus.get().strip()
        detect_cuts = bool(self.chk_vision_cuts.get())
        include_audio = bool(self.chk_vision_audio.get())
        auto_save = bool(self.chk_vision_autosave.get())
        skip_existing = bool(self.chk_vision_skip_existing.get()) and len(video_paths) > 1

        custom_out_dir = self.entry_out_dir.get().strip()
        effective_out_dir = custom_out_dir if (custom_out_dir and os.path.isdir(custom_out_dir)) else batch_folder

        whisper_model = self.combo_whisper_model.get()
        whisper_device = self.combo_whisper_device.get()
        whisper_lang = self.combo_whisper_lang.get()

        self.cancel_event.clear()
        self.visual_results = []
        self.entry_vision_search.delete(0, "end")
        self.txt_vision_output.delete("1.0", "end")
        self.txt_vision_output.insert(
            "1.0",
            f"Spouštím vizuální analýzu ({len(video_paths)} {'video' if len(video_paths) == 1 else 'videí'})...\n"
            f"Engine: {'Lokální PyTorch GPU' if use_hf else 'Lokální API Server'} | Model: {model_id or 'Auto'}\n"
            f"{'=' * 68}\n\n",
        )
        self._set_busy(True, f"Zahajuji vizuální analýzu ({len(video_paths)} videí)...")
        self.progress_bar.set(0.02)

        def _on_prog(frac: float, msg: str):
            self.after(0, lambda v=frac: self.progress_bar.set(v))
            self.after(0, lambda m=msg: self.lbl_status.configure(text=m))

        def _on_event_live(ev: dict):
            line = f"[{ev['start_tc']} - {ev['end_tc']}] {ev['description']}\n"
            self.after(0, lambda l=line: self._append_vision_live(l))

        def _on_video_done(idx: int, total: int, res: dict, was_skipped: bool):
            self.visual_results.append(res)
            tag = "(načteno z disku)" if was_skipped else f"({res.get('elapsed_sec', 0)} s)"
            header_txt = (
                f"\n{'=' * 68}\n"
                f"[{idx}/{total}] {res['file_name']} ({res['duration_tc']}) {tag} "
                f"— {len(res.get('events', []))} událostí, {len(res.get('scene_cuts', []))} střihů\n"
                f"{'=' * 68}\n"
            )
            if was_skipped or total > 1:
                body = video_log_to_markdown(res)
                self.after(0, lambda h=header_txt, b=body: self._append_vision_live(h + b + "\n"))

        def _preflight_backend() -> tuple[str, str | None, str | None]:
            """
            Ověří zvolený engine DŘÍV, než se spustí detekce střihů / Whisper přepis, aby analýza
            nepadala až po minutách práce. Když chybí PyTorch, ale běží lokální Vision server
            (Bionic / LM Studio), automaticky se přepne na něj.
            """
            api = self.visual_analyzer.api_backend
            if backend_type == BACKEND_HF_LOCAL:
                self.after(0, lambda: self.lbl_status.configure(text="Ověřuji PyTorch / CUDA prostředí..."))
                deps = check_local_vlm_dependencies()
                if deps["ready"]:
                    if not deps.get("cuda_available") and "cpu" not in precision.lower():
                        warn = (
                            "POZOR: PyTorch nevidí NVIDIA GPU (nainstalovaná CPU verze PyTorch nebo chybí ovladač).\n"
                            "   Vision model poběží na CPU — analýza bude řádově pomalejší (minuty na každých pár sekund videa).\n"
                            "   Řešení: zavřete aplikaci a spusťte 'setup_vision_ai.bat' (PyTorch s CUDA 12.8),\n"
                            "      nebo přepněte engine na 'Lokální API Server' (Bionic / LM Studio na GPU).\n\n"
                        )
                        self.after(0, lambda w=warn: self._append_vision_live(w))
                    return backend_type, model_id, api_url
                if api_url_entry and api_url_entry.rstrip("/") != api.base_url:
                    api.base_url = api_url_entry.rstrip("/")
                    api.last_models = []
                ok, _msg, models = api.check_connection()
                vision_models = [
                    m for m in models if any(k in m.lower() for k in VISION_SERVER_MODEL_KEYWORDS)
                ]
                if ok and vision_models:
                    note = (
                        "PyTorch / Transformers pro přímý GPU režim nejsou nainstalované "
                        f"({', '.join(deps['missing']) or 'transformers'}).\n"
                        f"Automaticky používám lokální Vision server {api.base_url} (model: {vision_models[0]}).\n\n"
                    )
                    self.after(0, lambda n=note: self._append_vision_live(n))
                    return BACKEND_OPENAI_SERVER, None, api.base_url
                raise RuntimeError(
                    "Pro engine 'Lokální GPU (PyTorch)' chybí knihovny: "
                    f"{', '.join(deps['missing']) or 'transformers>=4.57.0'}.\n\n"
                    "Řešení 1: Zavřete aplikaci a jednou spusťte 'setup_vision_ai.bat' ve složce programu.\n"
                    "Řešení 2: Přepněte engine na 'Lokální API Server' a v Bionic Studiu / LM Studiu "
                    "načtěte Vision model (např. Qwen3-VL-4B-Instruct) a spusťte server."
                )

            if api_url and api_url.rstrip("/") != api.base_url:
                api.base_url = api_url.rstrip("/")
            ok, msg, _models = api.check_connection()
            if not ok:
                raise RuntimeError(
                    f"{msg}\n\nV Bionic Studiu / LM Studiu spusťte lokální server (Developer → Start Server) "
                    "a načtěte Vision model (např. Qwen3-VL-4B-Instruct), pak klikněte na 'Ověřit'."
                )
            return backend_type, model_id, api.base_url

        def _worker():
            try:
                eff_backend, eff_model_id, eff_api_url = _preflight_backend()
                if len(video_paths) == 1:
                    res = self.visual_analyzer.analyze_video(
                        video_path=video_paths[0],
                        backend_type=eff_backend,
                        model_id=eff_model_id or "internlm/CapRL-Video-4B",
                        api_base_url=eff_api_url,
                        precision=precision,
                        prompt_mode=prompt_mode,
                        output_language=out_lang,
                        sample_fps=sample_fps,
                        window_sec=window_sec,
                        max_side=max_side,
                        detect_cuts=detect_cuts,
                        custom_focus=custom_focus,
                        include_audio_transcript=include_audio,
                        transcriber=self.transcriber if include_audio else None,
                        whisper_model=whisper_model,
                        whisper_device=whisper_device,
                        whisper_lang=whisper_lang,
                        progress_callback=_on_prog,
                        event_callback=_on_event_live,
                        cancel_event=self.cancel_event,
                    )
                    if auto_save:
                        saved = save_video_visual_log(res, output_dir=effective_out_dir)
                        res["saved_files"] = saved
                    results = [res]
                    master_paths = {}
                    errors = []
                else:
                    results, master_paths, errors = self.visual_analyzer.analyze_batch(
                        video_paths=video_paths,
                        output_dir=effective_out_dir,
                        skip_existing=skip_existing,
                        auto_save=auto_save,
                        progress_callback=_on_prog,
                        video_done_callback=_on_video_done,
                        cancel_event=self.cancel_event,
                        backend_type=eff_backend,
                        model_id=eff_model_id or "internlm/CapRL-Video-4B",
                        api_base_url=eff_api_url,
                        precision=precision,
                        prompt_mode=prompt_mode,
                        output_language=out_lang,
                        sample_fps=sample_fps,
                        window_sec=window_sec,
                        max_side=max_side,
                        detect_cuts=detect_cuts,
                        custom_focus=custom_focus,
                        include_audio_transcript=include_audio,
                        transcriber=self.transcriber if include_audio else None,
                        whisper_model=whisper_model,
                        whisper_device=whisper_device,
                        whisper_lang=whisper_lang,
                    )

                def _finish():
                    try:
                        _finish_inner()
                    except Exception as fin_err:
                        import traceback
                        _log_app_error("Chyba při zobrazení výsledků vizuální analýzy:\n" + traceback.format_exc())
                        self._set_busy(False, f"Analýza doběhla, ale zobrazení výsledků selhalo: {fin_err}")

                def _finish_inner():
                    self.visual_results = results
                    self._render_vision_results_text()
                    total_ev = sum(len(r.get("events", [])) for r in results)
                    total_cuts = sum(len(r.get("scene_cuts", [])) for r in results)
                    total_dur = sum(float(r.get("duration_sec", 0.0)) for r in results)
                    all_ok = bool(results) and not errors
                    self.lbl_vision_stats.configure(
                        text=(
                            f"{'' if all_ok else ''} Hotovo: {len(results)}/{len(video_paths)} videí  •  "
                            f"Stopáž: {format_tc_mmss(total_dur)}  •  "
                            f"Události: {total_ev}  •  Střihy: {total_cuts}"
                        ),
                        text_color=vl.POSITIVE if all_ok else vl.ACCENT_STRONG,
                    )
                    self.progress_bar.set(1.0 if results and not errors else 0.0)

                    if self.cancel_event.is_set():
                        self._set_busy(False, f"Operace zrušena. Zpracováno {len(results)}/{len(video_paths)} videí.")
                    elif errors:
                        self._set_busy(False, f"Vizuální analýza dokončena s chybami ({len(results)}/{len(video_paths)} OK).")
                        messagebox.showerror("Chyby během vizuální analýzy", "\n\n".join(errors[:4]))
                    else:
                        extra = ""
                        if master_paths.get("md"):
                            extra = f"\n\nMaster Index složky uložen do:\n{master_paths['md']}\n{master_paths['json']}"
                        elif results and results[0].get("saved_files"):
                            sf = results[0]["saved_files"]
                            extra = "\n\nAutomaticky uloženo:\n" + "\n".join(sf.values())
                        perf_warns: list[str] = []
                        for r in results:
                            for w in r.get("perf_warnings") or []:
                                if w not in perf_warns:
                                    perf_warns.append(w)
                        perf_bits = []
                        for r in results:
                            pf = r.get("perf") or {}
                            if pf.get("device"):
                                perf_bits.append(pf["device"])
                                break
                        total_elapsed = sum(float(r.get("elapsed_sec") or 0.0) for r in results)
                        perf_bits.append(f"celkem {total_elapsed:.0f} s")
                        extra += "\n\n" + " • ".join(perf_bits)
                        if perf_warns:
                            extra += "\n\n" + "\n\n".join(perf_warns[:3])
                        self._set_busy(
                            False,
                            f"Vizuální AI log hotov ({len(results)} videí, {total_ev} timestampovaných událostí, "
                            f"{total_elapsed:.0f} s)!",
                        )
                        show_fn = messagebox.showwarning if perf_warns else messagebox.showinfo
                        show_fn(
                            "Vizuální AI Log dokončen",
                            f"Úspěšně analyzováno {len(results)} videí ({total_ev} událostí, {total_cuts} střihů).{extra}",
                        )

                self.after(0, _finish)
            except Exception as e:
                import traceback
                err_s = str(e) or type(e).__name__
                if not self.cancel_event.is_set():
                    _log_app_error("Chyba vizuální analýzy:\n" + traceback.format_exc())

                def _err():
                    self.progress_bar.set(0.0)
                    self._set_busy(False, f"Chyba vizuální analýzy: {err_s.splitlines()[0][:200]}")
                    self.lbl_vision_stats.configure(
                        text=f"{err_s.splitlines()[0][:140]}", text_color=vl.DANGER
                    )
                    if not self.cancel_event.is_set():
                        messagebox.showerror("Chyba vizuální analýzy", err_s)

                self.after(0, _err)

        threading.Thread(target=_worker, daemon=True).start()

    def _append_vision_live(self, text: str):
        self.txt_vision_output.insert("end", text)
        self.txt_vision_output.see("end")

    def _render_vision_results_text(self, query: str = ""):
        if not self.visual_results:
            return
        q = (query or "").strip().lower()
        self.txt_vision_output.delete("1.0", "end")

        if not q:
            parts = [video_log_to_markdown(r) for r in self.visual_results]
            self.txt_vision_output.insert("1.0", ("\n" + "-" * 68 + "\n\n").join(parts))
            return

        # Filtrovat události podle hledaného dotazu napříč všemi videi
        matched_lines: list[str] = []
        hit_count = 0
        for r in self.visual_results:
            v_hits = []
            for ev in r.get("events", []):
                haystack = " ".join([
                    ev.get("description", ""),
                    ev.get("shot", ""),
                    " ".join(ev.get("objects") or []),
                    ev.get("ocr", ""),
                ]).lower()
                if q in haystack:
                    v_hits.append(f"  [{ev['start_tc']} - {ev['end_tc']}] {ev['description']}")
                    hit_count += 1
            for seg in r.get("audio_transcript", []):
                if q in (seg.get("text") or "").lower():
                    v_hits.append(f"  [{format_tc_mmss(seg['start'])} - {format_tc_mmss(seg['end'])}] {seg['text']}")
                    hit_count += 1
            if v_hits:
                matched_lines.append(f"{r['file_name']} ({r['duration_tc']}):")
                matched_lines.extend(v_hits)
                matched_lines.append("")

        if matched_lines:
            header = f"Nalezeno {hit_count} výskytů pro „{query}“ napříč {len(self.visual_results)} videi:\n\n"
            self.txt_vision_output.insert("1.0", header + "\n".join(matched_lines))
        else:
            self.txt_vision_output.insert("1.0", f"Výraz „{query}“ nebyl v analyzovaných videích nalezen.")

    def _on_vision_search_changed(self):
        if not self.visual_results:
            return
        self._render_vision_results_text(self.entry_vision_search.get())

    def _clear_vision_search(self):
        self.entry_vision_search.delete(0, "end")
        self._render_vision_results_text("")

    def _copy_vision_output(self):
        content = self.txt_vision_output.get("1.0", "end").strip()
        if not content:
            return
        self.clipboard_clear()
        self.clipboard_append(content)
        self.lbl_status.configure(text="Vizuální AI log byl zkopírován do schránky (připraveno pro AI editora).")

    def _export_vision_output(self, fmt: str):
        if not self.visual_results:
            messagebox.showwarning("Žádná data", "Nejprve spusťte vizuální analýzu alespoň jednoho videa.")
            return

        default_stem = (
            Path(self.visual_results[0]["file_name"]).stem
            if len(self.visual_results) == 1
            else "AI_EDITING_MASTER_INDEX"
        )
        ext_map = {
            "json": ("visual_log.json", "*.json"),
            "md": ("visual_log.md", "*.md"),
            "srt": ("visual_log.srt", "*.srt"),
            "edl": ("markers.edl", "*.edl"),
        }
        suffix, pattern = ext_map[fmt]
        save_path = filedialog.asksaveasfilename(
            title=f"Exportovat vizuální log jako .{fmt.upper()}",
            initialfile=f"{default_stem}.{suffix}",
            defaultextension=f".{fmt}",
            filetypes=[(f"Soubor {fmt.upper()}", pattern), ("Všechny soubory", "*.*")],
        )
        if not save_path:
            return

        if fmt == "json":
            payload = self.visual_results[0] if len(self.visual_results) == 1 else {
                "schema_version": "1.0",
                "video_count": len(self.visual_results),
                "videos": self.visual_results,
            }
            data = json.dumps(payload, indent=2, ensure_ascii=False)
        elif fmt == "md":
            data = ("\n---\n\n".join(video_log_to_markdown(r) for r in self.visual_results))
        elif fmt == "srt":
            data = video_log_to_srt(self.visual_results[0])
        else:
            data = video_log_to_edl_markers(self.visual_results[0])

        with open(save_path, "w", encoding="utf-8") as f:
            f.write(data)
        self.lbl_status.configure(text=f"Vizuální log uložen do: {save_path}")

    # =========================================================================
    #  ZÁLOŽKA: TVC / ACTID ANALÝZA (Daidalos / Ariadna V2)
    # =========================================================================
    def _build_tab_actid(self):
        tab = self.tab_actid
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(4, weight=1)

        self._actid_last_html: Path | None = None
        self._actid_running = False

        header = ctk.CTkLabel(
            tab,
            text=(
                "Identifikace TVC a klapky tahu z videa (Daidalos / Ariadna V2 — actid_video)\n"
                "Synchronizuje hodiny kamery z RGB LED Masteru, sleduje kvadrantové terče s přesností pod pixel "
                "a vygeneruje parametry pro Ariadnu V2 a LandSim_Light."
            ),
            font=vl.font("body"),
            justify="left",
            anchor="w",
        )
        header.grid(row=0, column=0, padx=14, pady=(10, 8), sticky="ew")

        # File pickers
        fbox = ctk.CTkFrame(tab, corner_radius=10)
        fbox.grid(row=1, column=0, padx=14, pady=4, sticky="ew")
        fbox.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(fbox, text="Video (24–100 fps):").grid(row=0, column=0, padx=10, pady=6, sticky="w")
        self.entry_actid_video = ctk.CTkEntry(fbox, placeholder_text="Vyberte video nebo použijte vybraný soubor z fronty vlevo")
        self.entry_actid_video.grid(row=0, column=1, padx=6, pady=6, sticky="ew")
        ctk.CTkButton(fbox, text="Z fronty", width=74, command=self._actid_use_queue_video).grid(row=0, column=2, padx=(2, 4), pady=6)
        ctk.CTkButton(fbox, text="Vybrat…", width=80, command=self._actid_pick_video).grid(row=0, column=3, padx=(2, 10), pady=6)

        ctk.CTkLabel(fbox, text="Záznam .actid:").grid(row=1, column=0, padx=10, pady=6, sticky="w")
        self.entry_actid_log = ctk.CTkEntry(fbox, placeholder_text="Vyberte soubor actid_<osa>_*.actid z diagnostické konzole")
        self.entry_actid_log.grid(row=1, column=1, columnspan=2, padx=6, pady=6, sticky="ew")
        ctk.CTkButton(fbox, text="Vybrat…", width=80, command=self._actid_pick_log).grid(row=1, column=3, padx=(2, 10), pady=6)

        # Parameters row
        pbox = ctk.CTkFrame(tab, corner_radius=10)
        pbox.grid(row=2, column=0, padx=14, pady=4, sticky="ew")

        ctk.CTkLabel(pbox, text="Umístění terče:").pack(side="left", padx=(10, 4), pady=8)
        self.combo_actid_mount = ctk.CTkComboBox(pbox, values=["auto", "nozzle", "servo", "clamp"], width=105)
        self.combo_actid_mount.set("auto")
        self.combo_actid_mount.pack(side="left", padx=4, pady=8)

        ctk.CTkLabel(pbox, text="Zdroj úhlu:").pack(side="left", padx=(10, 4), pady=8)
        self.combo_actid_angle = ctk.CTkComboBox(pbox, values=["auto", "trajectory", "orientation"], width=115)
        self.combo_actid_angle.set("auto")
        self.combo_actid_angle.pack(side="left", padx=4, pady=8)

        ctk.CTkLabel(pbox, text="Readout [ms]:").pack(side="left", padx=(10, 4), pady=8)
        self.entry_actid_readout = ctk.CTkEntry(pbox, width=62)
        self.entry_actid_readout.insert(0, "4.5")
        self.entry_actid_readout.pack(side="left", padx=4, pady=8)

        ctk.CTkLabel(pbox, text="Bootstrap:").pack(side="left", padx=(10, 4), pady=8)
        self.entry_actid_boot = ctk.CTkEntry(pbox, width=48)
        self.entry_actid_boot.insert(0, "16")
        self.entry_actid_boot.pack(side="left", padx=(4, 10), pady=8)

        # Action buttons
        abox = ctk.CTkFrame(tab, fg_color="transparent")
        abox.grid(row=3, column=0, padx=14, pady=6, sticky="ew")

        self.btn_actid_setup = ctk.CTkButton(
            abox, text="Označit LED a terče (Setup)", command=self._actid_open_setup
        )
        self.btn_actid_setup.pack(side="left", padx=(0, 8))

        self.btn_actid_run = ctk.CTkButton(
            abox, text="Spustit ACTID analýzu", **vl.button("primary"),
            command=self._actid_start_analysis
        )
        self.btn_actid_run.pack(side="left", padx=8)

        self.btn_actid_html = ctk.CTkButton(
            abox, text="Otevřít HTML zprávu", state="disabled", command=self._actid_open_html
        )
        self.btn_actid_html.pack(side="left", padx=8)

        # Output log box
        self.txt_actid_log = ctk.CTkTextbox(tab, font=vl.font("code"))
        self.txt_actid_log.grid(row=4, column=0, padx=14, pady=(4, 12), sticky="nsew")
        self.txt_actid_log.insert(
            "1.0",
            "Připraveno. Vyberte video a soubor .actid, klikněte na 'Označit LED a terče (Setup)' "
            "(uloží se do JSON vedle videa) a spusťte analýzu.\n"
            "CLI ekvivalent:\n"
            "  python tools/actid_video/actid_video.py VIDEO.MP4 RUN.actid --setup\n"
        )

    def _actid_use_queue_video(self):
        if getattr(self, "selected_file", None):
            self.entry_actid_video.delete(0, "end")
            self.entry_actid_video.insert(0, str(self.selected_file))
        elif getattr(self, "files", None):
            self.entry_actid_video.delete(0, "end")
            self.entry_actid_video.insert(0, str(self.files[0]))
        else:
            messagebox.showinfo("Prázdná fronta", "V levé frontě zatím není žádný video soubor.")

    def _actid_pick_video(self):
        p = filedialog.askopenfilename(
            title="Vybrat video ACTID (24–100 fps)",
            filetypes=[("Video soubory", "*.mp4 *.mov *.avi *.mkv *.m4v"), ("Všechny soubory", "*.*")],
        )
        if p:
            self.entry_actid_video.delete(0, "end")
            self.entry_actid_video.insert(0, p)

    def _actid_pick_log(self):
        p = filedialog.askopenfilename(
            title="Vybrat záznam .actid",
            filetypes=[("ACTID log", "*.actid *.txt *.log"), ("Všechny soubory", "*.*")],
        )
        if p:
            self.entry_actid_log.delete(0, "end")
            self.entry_actid_log.insert(0, p)

    def _actid_import_pkg(self):
        tools_dir = str(Path(__file__).resolve().parent / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from actid_video.actid_video import (
            default_setup_json_path,
            format_confusion_matrix_text,
            run_actid_video_pipeline,
        )
        from actid_video.actid_parser import parse_actid_file
        from actid_video.gui import run_interactive_setup
        from actid_video.target_tracker import SetupConfig
        return (
            default_setup_json_path,
            format_confusion_matrix_text,
            run_actid_video_pipeline,
            parse_actid_file,
            run_interactive_setup,
            SetupConfig,
        )

    def _actid_open_setup(self):
        video_p = self.entry_actid_video.get().strip()
        if not video_p or not os.path.isfile(video_p):
            messagebox.showwarning("Chybí video", "Nejprve vyberte platný video soubor.")
            return
        try:
            default_setup_json_path, _, _, parse_actid_file, run_interactive_setup, SetupConfig = self._actid_import_pkg()
        except Exception as exc:
            messagebox.showerror(
                "Chybí knihovny pro actid_video",
                f"Nepodařilo se načíst actid_video ({exc}).\n"
                "Nainstalujte prosím závislosti:\n  pip install -r tools/actid_video/requirements.txt",
            )
            return

        out_dir = self.entry_out_dir.get().strip() or str(Path(video_p).parent)
        setup_path = default_setup_json_path(video_p, out_dir)
        existing = SetupConfig.load(setup_path) if setup_path.is_file() else None
        axis = "X"
        log_p = self.entry_actid_log.get().strip()
        if log_p and os.path.isfile(log_p):
            try:
                axis = parse_actid_file(log_p).axis
            except Exception:
                pass

        setup = run_interactive_setup(video_p, existing_setup=existing, axis=axis)
        if setup is not None:
            setup.save(setup_path)
            self.txt_actid_log.insert("end", f"\nSetup uložen: {setup_path}\n")
            self.txt_actid_log.see("end")

    def _actid_start_analysis(self):
        if self._actid_running:
            return
        video_p = self.entry_actid_video.get().strip()
        log_p = self.entry_actid_log.get().strip()
        if not video_p or not os.path.isfile(video_p):
            messagebox.showwarning("Chybí video", "Vyberte platný video soubor.")
            return
        if not log_p or not os.path.isfile(log_p):
            messagebox.showwarning("Chybí .actid log", "Vyberte platný soubor .actid.")
            return
        try:
            default_setup_json_path, fmt_cm, run_pipe, _, _, SetupConfig = self._actid_import_pkg()
            from actid_video.actid_video import format_recommendations_text as fmt_rec
        except Exception as exc:
            messagebox.showerror(
                "Chybí knihovny pro actid_video",
                f"Nepodařilo se načíst actid_video ({exc}).\n"
                "Nainstalujte prosím: pip install -r tools/actid_video/requirements.txt",
            )
            return

        out_dir = self.entry_out_dir.get().strip() or str(Path(video_p).parent)
        setup_path = default_setup_json_path(video_p, out_dir)
        if not setup_path.is_file():
            messagebox.showwarning(
                "Chybí setup terčů",
                "Nejprve klikněte na 'Označit LED a terče (Setup)', aby program znal polohu LED a terčů.",
            )
            return

        setup = SetupConfig.load(setup_path)
        mount_val = self.combo_actid_mount.get()
        mount_arg = None if mount_val == "auto" else mount_val
        angle_arg = self.combo_actid_angle.get()
        try:
            readout_ms = float(self.entry_actid_readout.get().strip().replace(",", "."))
        except ValueError:
            readout_ms = setup.t_readout_ms
        try:
            n_boot = max(0, int(self.entry_actid_boot.get().strip()))
        except ValueError:
            n_boot = 16

        self._actid_running = True
        self.btn_actid_run.configure(state="disabled")
        self.btn_actid_html.configure(state="disabled")
        self.txt_actid_log.delete("1.0", "end")
        self.txt_actid_log.insert("1.0", f"Spouštím ACTID analýzu:\n  Video: {video_p}\n  Log  : {log_p}\n\n")

        def _worker():
            try:
                def _cb(msg: str, frac: float):
                    self.after(0, lambda m=msg, f=frac: (
                        self.lbl_status.configure(text=f"ACTID ({int(f * 100)} %): {m}"),
                        self.progress_bar.set(f) if hasattr(self, "progress_bar") else None,
                    ))

                res = run_pipe(
                    video_path=video_p,
                    actid_path=log_p,
                    setup=setup,
                    out_dir=out_dir,
                    t_readout_ms=readout_ms,
                    mount=mount_arg,
                    angle_source=angle_arg,
                    n_bootstrap=n_boot,
                    progress_callback=_cb,
                )
                clock = res["clock"]
                model = res["model"]
                bp = model.best_params
                outputs = res["outputs"]
                summary = (
                    f"\n=== HOTOVO za {res['elapsed_s']:.1f} s ===\n"
                    f"Skutečné FPS: {clock.fps_true:.3f} fps (kontejner {clock.fps_container:.2f} fps, drift {clock.clock_drift_ppm:+.1f} ppm)\n"
                    f"Hodiny: ±{clock.a_uncertainty_ms:.3f} ms | P95 překročení: {clock.p95_interval_violation_ms:.3f} ms | Hran: {clock.n_inliers}/{len(clock.matched_edges)}\n"
                    f"Klasifikace LED: {clock.classification_accuracy * 100:.2f} %\n"
                    f"Matice záměn LED:\n{fmt_cm(clock.confusion_matrix)}\n\n"
                    f"Vybraný model: {model.selected_name} (R² = {model.models[model.selected_name].full_r2:.4f})\n"
                    f"  tau = {bp.tau_s * 1e3:.2f} ms | wn = {bp.wn_rads:.1f} rad/s | zeta = {bp.zeta:.3f}\n"
                    f"  Vmax = {bp.vmax:.2f} | Amax = {bp.amax:.1f} | backlash = {bp.backlash:.4f} | gain = {bp.gain:.4f}\n\n"
                    f"{fmt_rec(model)}\n"
                    f"JSON : {outputs['json']}\n"
                    f"CSV  : {outputs['csv']}\n"
                    f"HTML : {outputs['html']}\n"
                )
                self._actid_last_html = outputs["html"]

                def _done_ui():
                    self.txt_actid_log.insert("end", summary)
                    self.txt_actid_log.see("end")
                    self.btn_actid_html.configure(state="normal")
                    self.btn_actid_run.configure(state="normal")
                    self._actid_running = False
                    self.lbl_status.configure(text=f"ACTID analýza hotova: {outputs['html'].name}")

                self.after(0, _done_ui)
            except Exception as exc:
                import traceback
                tb = traceback.format_exc()

                # Bind the message now: Python deletes `exc` when the except block ends,
                # so a callback that runs later via after() must not refer to it.
                def _err_ui(err_msg=str(exc), tb_txt=tb):
                    self.txt_actid_log.insert("end", f"\nCHYBA:\n{err_msg}\n\n{tb_txt}\n")
                    self.txt_actid_log.see("end")
                    self.btn_actid_run.configure(state="normal")
                    self._actid_running = False
                    self.lbl_status.configure(text=f"ACTID analýza selhala: {err_msg}")

                self.after(0, _err_ui)

        threading.Thread(target=_worker, daemon=True).start()

    def _actid_open_html(self):
        if self._actid_last_html and self._actid_last_html.is_file():
            import webbrowser
            webbrowser.open(self._actid_last_html.resolve().as_uri())


if __name__ == "__main__":
    app = BionicMediaStudioApp()
    app.mainloop()
