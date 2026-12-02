import os
import re
import sys
import json
import inspect
import itertools
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Callable, Optional, List, Dict, Any, Tuple
try:
    import requests
except ImportError:
    requests = None  # type: ignore

from media_engine import get_ffmpeg_exe, build_accurate_seek_args, CREATE_NO_WINDOW
from gguf_whisper_loader import find_local_bionic_whisper_gguf, convert_bionic_gguf_to_ct2
from subtitle_processor import (
    format_timestamp_srt,
    format_timestamp_vtt,
    format_timestamp_short,
    build_whisper_initial_prompt,
    filter_hallucinated_segments,
)


def _register_nvidia_dll_paths():
    """
    Zajistí, aby CTranslate2 / Faster-Whisper na Windows automaticky našel
    CUDA 12 knihovny (cublas64_12.dll, cublasLt64_12.dll, cudart64_12.dll):
    přednostně z PyTorch (torch/lib), jinak z Bionic Studia / LM Studia nebo z nvidia balíčků ve venvu.
    """
    if os.name != "nt":
        return

    extra_dll_dirs = []

    # 0. CUDA knihovny přibalené k PyTorch (torch/lib) — MUSÍ mít přednost.
    #    Windows načte DLL se stejným jménem (cublas64_12.dll, cudart64_12.dll) do procesu jen jednou,
    #    takže kdybychom zde přednačetli starší cuBLAS z Bionic/LM Studia, PyTorch (CUDA 12.8 pro RTX 50xx)
    #    by pak při vizuální analýze dostal nekompatibilní knihovnu a padal (CUBLAS / „no kernel image“ chyby).
    torch_lib_has_cuda = False
    try:
        import importlib.util
        spec = importlib.util.find_spec("torch")
        if spec is not None and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                torch_lib = os.path.join(loc, "lib")
                if os.path.isfile(os.path.join(torch_lib, "cublas64_12.dll")):
                    extra_dll_dirs.append(torch_lib)
                    torch_lib_has_cuda = True
                    break
    except Exception:
        pass

    # 1. Bionic Studio / LM Studio CUDA 12 vendor knihovny (jen pokud PyTorch CUDA není nainstalován)
    if not torch_lib_has_cuda:
        try:
            lms_backends = Path.home() / ".lmstudio" / "extensions" / "backends"
            if lms_backends.is_dir():
                for root, _, files in os.walk(lms_backends):
                    for f in files:
                        if f.lower() in {"cublas64_12.dll", "cudart64_12.dll"}:
                            extra_dll_dirs.append(root)
                            break
        except Exception:
            pass

    # 2. Případné nvidia balíčky ve venvu
    try:
        import site
        for pkg_dir in site.getsitepackages():
            nvidia_dir = os.path.join(pkg_dir, "nvidia")
            if os.path.isdir(nvidia_dir):
                for root, dirs, _ in os.walk(nvidia_dir):
                    if "bin" in dirs:
                        extra_dll_dirs.append(os.path.join(root, "bin"))
    except Exception:
        pass

    # PATH prependujeme v opačném pořadí, aby první (preferovaný) adresář skončil na začátku PATH
    for bin_path in reversed(extra_dll_dirs):
        if os.path.isdir(bin_path):
            os.environ["PATH"] = bin_path + os.pathsep + os.environ.get("PATH", "")

    loaded_names: set = set()
    for bin_path in extra_dll_dirs:
        if os.path.isdir(bin_path):
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(bin_path)
                except Exception:
                    pass
            try:
                import ctypes
                for dll_name in ("cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll"):
                    if dll_name in loaded_names:
                        continue
                    dll_full = os.path.join(bin_path, dll_name)
                    if os.path.isfile(dll_full):
                        ctypes.WinDLL(dll_full)
                        loaded_names.add(dll_name)
            except Exception:
                pass


_register_nvidia_dll_paths()


def detect_bionic_server_url() -> str:
    """
    Automaticky zjistí port lokálního serveru Bionic Studia / LM Studia
    ze souboru ~/.lmstudio/apps/bionic/.internal/http-server-config.json (např. 1235 nebo 1234).
    """
    try:
        cfg_path = Path.home() / ".lmstudio" / "apps" / "bionic" / ".internal" / "http-server-config.json"
        if cfg_path.is_file():
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                port = data.get("port")
                if port:
                    return f"http://localhost:{port}/v1"
    except Exception:
        pass

    if requests is not None:
        for port in (1235, 1234):
            try:
                r = requests.get(f"http://localhost:{port}/v1/models", timeout=0.8)
                if r.status_code == 200:
                    return f"http://localhost:{port}/v1"
            except Exception:
                pass

    return "http://localhost:1235/v1"


class TranscriptionResult:
    def __init__(
        self,
        segments: List[Dict[str, Any]],
        detected_language: str,
        duration: float,
        filtered_hallucinations: int = 0,
        language_probability: float = 1.0,
    ):
        self.segments = segments  # [{"start": float, "end": float, "text": str, "words": [...], ...}]
        self.detected_language = detected_language
        self.duration = duration
        self.filtered_hallucinations = filtered_hallucinations
        self.language_probability = language_probability

    def to_plain_text(self, include_timestamps: bool = False) -> str:
        lines = []
        for seg in self.segments:
            txt = seg["text"].strip()
            if not txt:
                continue
            if include_timestamps:
                ts = format_timestamp_short(seg["start"])
                lines.append(f"{ts} {txt}")
            else:
                lines.append(txt)
        return "\n".join(lines) if include_timestamps else " ".join(lines)

    def to_srt(self) -> str:
        blocks = []
        idx = 1
        for seg in self.segments:
            txt = seg["text"].strip()
            if not txt:
                continue
            start_ts = format_timestamp_srt(seg["start"])
            end_ts = format_timestamp_srt(seg["end"])
            blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{txt}")
            idx += 1
        return "\n\n".join(blocks)

    def to_vtt(self) -> str:
        blocks = ["WEBVTT"]
        for seg in self.segments:
            txt = seg["text"].strip()
            if not txt:
                continue
            start_ts = format_timestamp_vtt(seg["start"])
            end_ts = format_timestamp_vtt(seg["end"])
            blocks.append(f"{start_ts} --> {end_ts}\n{txt}")
        return "\n\n".join(blocks) + "\n"


def _filter_supported_kwargs(fn: Callable, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Odfiltruje nepovolené parametry podle reálné signatury nainstalované verze faster-whisper."""
    try:
        sig = inspect.signature(fn)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_kw:
            return kwargs
        return {k: v for k, v in kwargs.items() if k in sig.parameters}
    except Exception:
        return kwargs


class WhisperTranscriber:
    """
    Správa lokálního Whisper modelu s přímým využitím již staženého modelu v Bionic Studiu
    (whisper-large-v3-turbo-Q8_0.gguf) na GPU (CUDA float16) nebo CPU bez stahování z internetu.
    Zahrnuje hlasovou předúpravu zvuku, přesné oříznutí, initial_prompt, anti-halucinační filtr
    a uchování word-level jistoty (probability).
    """

    SPEECH_ENHANCE_FILTER = "highpass=f=80,lowpass=f=7800,dynaudnorm=f=150:g=15:p=0.9:m=10"

    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = cache_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "models_cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        self._loaded_model = None
        self._loaded_model_key = None

    def unload(self):
        """Uvolní Whisper model z GPU VRAM (např. před spuštěním Vision modelu na stejné GPU)."""
        if self._loaded_model is None:
            return
        self._loaded_model = None
        self._loaded_model_key = None
        try:
            import gc
            gc.collect()
        except Exception:
            pass

    def get_local_bionic_model_path(self) -> Optional[str]:
        return find_local_bionic_whisper_gguf()

    def _extract_temp_wav(
        self,
        media_path: str,
        trim_start_sec: Optional[float] = None,
        trim_end_sec: Optional[float] = None,
        enhance_speech: bool = True,
    ) -> str:
        """
        Extrahuje 16kHz mono WAV s dvoufázovým přesným ořezem (nulový keyframe posun titulků)
        a volitelným hlasovým předzpracováním (odstranění dunění/šumu + vyrovnání dynamiky hlasu).
        """
        ffmpeg = get_ffmpeg_exe()
        tmp_fd, tmp_wav = tempfile.mkstemp(suffix=".wav", prefix="whisper_audio_")
        os.close(tmp_fd)

        pre_args, post_args = build_accurate_seek_args(media_path, trim_start_sec, trim_end_sec)

        def _build_cmd(with_filter: bool) -> list[str]:
            cmd = [ffmpeg, "-y", "-hide_banner"]
            cmd += pre_args
            cmd += ["-i", media_path]
            cmd += post_args
            cmd += ["-vn"]
            if with_filter:
                cmd += ["-af", self.SPEECH_ENHANCE_FILTER]
            cmd += ["-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", tmp_wav]
            return cmd

        if enhance_speech:
            res = subprocess.run(
                _build_cmd(with_filter=True),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=CREATE_NO_WINDOW,
            )
            if res.returncode == 0 and os.path.isfile(tmp_wav) and os.path.getsize(tmp_wav) > 128:
                return tmp_wav

        # Čistý fallback bez filtru (nebo pokud uživatel hlasový filtr vypnul)
        subprocess.run(
            _build_cmd(with_filter=False),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=CREATE_NO_WINDOW,
            check=True,
        )
        return tmp_wav

    def _resolve_model_dir(
        self,
        model_size: str,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> tuple[str, bool]:
        """
        Pokud je zvolen model z Bionic Studia nebo 'large-v3-turbo' a na disku existuje
        Bionic Studio GGUF model, převede/načte ho 100% lokálně bez internetu.
        Vrací (model_path_or_id, is_local_dir).
        """
        local_gguf = find_local_bionic_whisper_gguf()
        wants_turbo_or_bionic = (
            "bionic" in model_size.lower()
            or "turbo" in model_size.lower()
        )
        if local_gguf and wants_turbo_or_bionic:
            ct2_dir = os.path.join(self.cache_dir, "bionic-whisper-large-v3-turbo-ct2")
            convert_bionic_gguf_to_ct2(
                gguf_path=local_gguf,
                output_dir=ct2_dir,
                quantization="float16",
                progress_callback=progress_callback,
            )
            return ct2_dir, True

        model_map = {
            "large-v3 (Maximální přesnost)": "large-v3",
            "large-v3-turbo (Rychlý & přesný)": "deepdml/faster-whisper-large-v3-turbo-ct2",
            "medium (Střední velikost)": "medium",
            "small (Rychlý, menší nároky)": "small",
            "base (Základní rychlý)": "base",
        }
        return model_map.get(model_size, model_size), False

    def _build_transcribe_kwargs(
        self,
        lang_code: Optional[str],
        word_timestamps: bool,
        initial_prompt: Optional[str],
        anti_hallucination: bool,
        beam_size: int,
    ) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "language": lang_code,
            "beam_size": max(1, int(beam_size)),
            "best_of": max(1, int(beam_size)),
            "word_timestamps": word_timestamps,
            "vad_filter": True,
            "vad_parameters": {
                "threshold": 0.45,
                "min_speech_duration_ms": 150,
                "min_silence_duration_ms": 350,
                "speech_pad_ms": 250,
            },
            "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
            "compression_ratio_threshold": 2.4,
            "log_prob_threshold": -1.0,
            "no_speech_threshold": 0.6,
        }

        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt

        if anti_hallucination:
            # Vypnutí řetězení kontextu přes 30s okna dramaticky omezuje opakovací smyčky a halucinace v Reels/hudbě
            kwargs["condition_on_previous_text"] = False
            kwargs["repetition_penalty"] = 1.05
            kwargs["no_repeat_ngram_size"] = 3
            if word_timestamps:
                kwargs["hallucination_silence_threshold"] = 2.0
        else:
            kwargs["condition_on_previous_text"] = True

        return kwargs

    def _load_cpu_fallback(self, actual_model_id: str, is_local: bool):
        from faster_whisper import WhisperModel
        cpu_threads = max(2, min(8, os.cpu_count() or 6))
        self._loaded_model = WhisperModel(
            actual_model_id,
            device="cpu",
            compute_type="int8",
            download_root=None if is_local else self.cache_dir,
            local_files_only=is_local,
            cpu_threads=cpu_threads,
        )
        self._loaded_model_key = f"{actual_model_id}:cpu:int8"

    def transcribe(
        self,
        media_path: str,
        model_size: str = "Bionic Studio: whisper-large-v3-turbo (Lokální model - bez stahování)",
        language: Optional[str] = None,
        device_preference: str = "cuda",
        word_timestamps: bool = False,
        trim_start_sec: Optional[float] = None,
        trim_end_sec: Optional[float] = None,
        initial_prompt: Optional[str] = None,
        hint_text: str = "",
        glossary_text: str = "",
        enhance_speech: bool = True,
        anti_hallucination: bool = True,
        beam_size: int = 5,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        segment_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> TranscriptionResult:
        from faster_whisper import WhisperModel

        if progress_callback:
            stage_msg = (
                "Připravuji a čistím hlasovou stopu (16 kHz WAV + speech norm)..."
                if enhance_speech
                else "Připravuji zvukovou stopu (16 kHz WAV)..."
            )
            progress_callback(0.02, stage_msg)

        start_offset = float(trim_start_sec) if (trim_start_sec is not None and trim_start_sec > 0) else 0.0
        tmp_wav = None
        try:
            tmp_wav = self._extract_temp_wav(
                media_path,
                trim_start_sec=trim_start_sec,
                trim_end_sec=trim_end_sec,
                enhance_speech=enhance_speech,
            )

            if cancel_event and cancel_event.is_set():
                raise RuntimeError("Přepis byl zrušen.")

            actual_model_id, is_local = self._resolve_model_dir(model_size, progress_callback)

            use_cuda = "cuda" in device_preference.lower() or "gpu" in device_preference.lower()
            device = "cuda" if use_cuda else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"

            model_key = f"{actual_model_id}:{device}:{compute_type}"
            if self._loaded_model is None or self._loaded_model_key != model_key:
                if progress_callback:
                    progress_callback(
                        0.08,
                        f"Inicializuji lokální model na {device.upper()} ({compute_type})..."
                    )
                try:
                    self._loaded_model = WhisperModel(
                        actual_model_id,
                        device=device,
                        compute_type=compute_type,
                        download_root=None if is_local else self.cache_dir,
                        local_files_only=is_local,
                    )
                    self._loaded_model_key = model_key
                except Exception as cuda_err:
                    if device == "cuda":
                        if progress_callback:
                            progress_callback(
                                0.09,
                                f"CUDA inicializace selhala ({cuda_err}), přepínám na CPU (int8)..."
                            )
                        device = "cpu"
                        self._load_cpu_fallback(actual_model_id, is_local)
                    else:
                        raise

            if progress_callback:
                progress_callback(0.12, "Spouštím AI přepis audia...")

            lang_code = None
            if language and not language.startswith("Auto"):
                lang_code = language.split(" ")[0].strip().lower()

            resolved_prompt = initial_prompt or build_whisper_initial_prompt(
                hint_text=hint_text,
                glossary_text=glossary_text,
                language_code=lang_code,
            )

            raw_kwargs = self._build_transcribe_kwargs(
                lang_code=lang_code,
                word_timestamps=word_timestamps,
                initial_prompt=resolved_prompt,
                anti_hallucination=anti_hallucination,
                beam_size=beam_size,
            )

            def _invoke_transcribe():
                safe_kw = _filter_supported_kwargs(self._loaded_model.transcribe, raw_kwargs)
                gen, inf = self._loaded_model.transcribe(tmp_wav, **safe_kw)
                first = next(gen, None)
                if first is not None:
                    gen = itertools.chain([first], gen)
                else:
                    gen = iter([])
                return gen, inf

            try:
                segments_gen, info = _invoke_transcribe()
            except Exception as runtime_cuda_err:
                err_low = str(runtime_cuda_err).lower()
                if device == "cuda" and ("cublas" in err_low or "cuda" in err_low or "cudnn" in err_low):
                    if progress_callback:
                        progress_callback(0.14, f"CUDA knihovna nebyla nalezena ({runtime_cuda_err}), přepínám na CPU...")
                    device = "cpu"
                    self._load_cpu_fallback(actual_model_id, is_local)
                    segments_gen, info = _invoke_transcribe()
                else:
                    raise

            total_dur = info.duration if info.duration and info.duration > 0 else 1.0
            collected_segments: List[Dict[str, Any]] = []
            filtered_count = 0

            for seg in segments_gen:
                if cancel_event and cancel_event.is_set():
                    raise RuntimeError("Přepis byl zrušen uživatelem.")

                words_list = []
                if word_timestamps and getattr(seg, "words", None):
                    for w in seg.words:
                        w_prob = getattr(w, "probability", None)
                        words_list.append({
                            "start": float(w.start) + start_offset,
                            "end": float(w.end) + start_offset,
                            "word": w.word.strip(),
                            "prob": float(w_prob) if w_prob is not None else 1.0,
                        })

                seg_dict = {
                    "start": float(seg.start) + start_offset,
                    "end": float(seg.end) + start_offset,
                    "text": seg.text.strip(),
                    "words": words_list,
                    "avg_logprob": float(getattr(seg, "avg_logprob", 0.0) or 0.0),
                    "no_speech_prob": float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
                }

                if anti_hallucination:
                    clean_one, rem = filter_hallucinated_segments([seg_dict])
                    if rem > 0 or not clean_one:
                        filtered_count += 1
                        continue
                    seg_dict = clean_one[0]

                collected_segments.append(seg_dict)

                if segment_callback:
                    segment_callback(seg_dict)

                if progress_callback:
                    frac = 0.12 + 0.86 * min(1.0, seg.end / total_dur)
                    progress_callback(
                        frac,
                        f"Přepisuji ({info.language.upper()}): {format_timestamp_short(seg.end)} / {format_timestamp_short(total_dur)}"
                    )

            filter_note = f" (odfiltrováno {filtered_count} halucinací)" if filtered_count > 0 else ""
            if progress_callback:
                progress_callback(
                    1.0,
                    f"Přepis dokončen! Detekovaný jazyk: {info.language.upper()}{filter_note}",
                )

            return TranscriptionResult(
                segments=collected_segments,
                detected_language=info.language,
                duration=total_dur,
                filtered_hallucinations=filtered_count,
                language_probability=float(getattr(info, "language_probability", 1.0) or 1.0),
            )

        finally:
            if tmp_wav and os.path.exists(tmp_wav):
                try:
                    os.remove(tmp_wav)
                except Exception:
                    pass


class BionicStudioClient:
    """
    Klient pro propojení s Bionic Studio / LM Studio lokálním serverem (OpenAI-kompatibilní API).
    Automaticky detekuje port (1235 nebo 1234), filtruje non-LLM modely a bezpečně komunikuje
    s libovolným OpenAI-kompatibilním serverem.
    """

    NON_LLM_KEYWORDS = ("whisper", "embed", "surya", "ocr", "tts", "nomic", "rerank")

    def __init__(self, base_url: Optional[str] = None, api_key: str = "lm-studio"):
        self.base_url = (base_url or detect_bionic_server_url()).rstrip("/")
        self.api_key = api_key
        self.last_available_models: List[str] = []

    def _filter_llm_models(self, models: List[str]) -> List[str]:
        llm_only = [
            m for m in models
            if not any(kw in m.lower() for kw in self.NON_LLM_KEYWORDS)
        ]
        return llm_only if llm_only else models

    def choose_model(
        self,
        llm_models: List[str],
        preferred_model: Optional[str] = None,
        prefer_gemma: bool = False,
    ) -> str:
        if preferred_model and preferred_model in llm_models:
            return preferred_model
        if prefer_gemma:
            for m in llm_models:
                if "gemma" in m.lower():
                    return m
        if llm_models:
            return llm_models[0]
        return preferred_model or "google/gemma-4-12b-qat"

    def check_connection(self) -> tuple[bool, str, List[str]]:
        """
        Otestuje spojení s Bionic / LM Studio serverem. Pokud na zadaném portu neodpovídá,
        automaticky zkusí detekovaný port z Bionic Studia (např. 1235 <-> 1234).
        """
        if requests is None:
            return False, "Chybí knihovna 'requests' (spusťte setup.bat).", []

        urls_to_try = [self.base_url]
        auto_url = detect_bionic_server_url().rstrip("/")
        if auto_url not in urls_to_try:
            urls_to_try.append(auto_url)
        for fallback in ("http://localhost:1235/v1", "http://localhost:1234/v1"):
            if fallback not in urls_to_try:
                urls_to_try.append(fallback)

        for candidate_url in urls_to_try:
            try:
                resp = requests.get(
                    f"{candidate_url}/models",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    timeout=3,
                )
                if resp.status_code == 200:
                    self.base_url = candidate_url
                    data = resp.json()
                    all_models = [m.get("id", "unknown") for m in data.get("data", [])]
                    llm_models = self._filter_llm_models(all_models)
                    self.last_available_models = llm_models
                    has_whisper = any("whisper" in m.lower() for m in all_models)
                    whisper_tag = " + Whisper Turbo nalezen" if has_whisper else ""
                    if llm_models:
                        return True, f"Připojeno ({llm_models[0]}{whisper_tag})", llm_models
                    return True, f"Server běží ({len(all_models)} modelů)", all_models
            except Exception:
                continue

        self.last_available_models = []
        return False, "Server neběží (zapněte Bionic Studio na portu 1235/1234)", []

    @staticmethod
    def clean_llm_reply(text: str) -> str:
        """Odstraní případné <think>/<thought> bloky a markdown code-fence obaly."""
        cleaned = re.sub(r"<(?:think|thought)>.*?</(?:think|thought)>", "", text, flags=re.DOTALL | re.IGNORECASE)
        return cleaned.strip()

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model_id: Optional[str] = None,
        prefer_gemma: bool = False,
        temperature: float = 0.2,
        top_p: float = 0.9,
        repeat_penalty: float = 1.08,
        timeout: int = 180,
    ) -> Tuple[bool, str, str]:
        """
        Provede volání /chat/completions s automatickým fallbackem při odmítnutí
        nestandardních parametrů (chat_template_kwargs / reasoning_effort / repeat_penalty).
        Vrací (ok, content_or_error, used_model_id).
        """
        if requests is None:
            return False, "Chybí knihovna 'requests' (spusťte setup.bat).", ""

        if model_id and model_id in self.last_available_models:
            chosen_model = model_id
        else:
            ok, msg, llm_models = self.check_connection()
            if not ok:
                return False, f"Nelze se spojit s Bionic Studiem na {self.base_url}.\nDetail: {msg}", ""
            chosen_model = self.choose_model(llm_models, preferred_model=model_id, prefer_gemma=prefer_gemma)

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload_full: Dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "repeat_penalty": repeat_penalty,
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning_effort": "none",
        }
        payload_standard: Dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
        }

        try:
            resp = requests.post(url, json=payload_full, headers=headers, timeout=timeout)
            # Pokud jiný OpenAI-kompatibilní server odmítne LM Studio rozšíření (400/422), zkusit standardní payload
            if resp.status_code in (400, 422):
                resp = requests.post(url, json=payload_standard, headers=headers, timeout=timeout)

            if resp.status_code == 200:
                data = resp.json()
                choices = data.get("choices", [])
                if choices:
                    content = choices[0].get("message", {}).get("content", "") or ""
                    return True, self.clean_llm_reply(content), chosen_model
                return False, "Bionic Studio vrátilo prázdnou odpověď.", chosen_model
            return False, f"Chyba API ({resp.status_code}): {resp.text[:500]}", chosen_model
        except Exception as e:
            return False, f"Chyba při komunikaci s Bionic Studiem: {str(e)}", chosen_model

    def process_transcript(
        self,
        transcript_text: str,
        task_prompt: str,
        model_id: Optional[str] = None,
    ) -> tuple[bool, str]:
        """
        Odešle přepsaný text do Bionic Studia ke zpracování pomocí načteného LLM (např. Gemma-4-12B nebo Qwen).
        """
        if not transcript_text.strip():
            return False, "Přepis je prázdný – nejprve prosím spusťte AI přepis audia."

        messages = [
            {
                "role": "system",
                "content": (
                    "Jsi profesionální AI asistent a editor napojený na Bionic Studio. "
                    "Zpracováváš audio přepisy přesně podle zadání uživatele. Odpovídej přehledně, "
                    "strukturovaně (pomocí odrážek a nadpisů) a v jazyce, který požaduje uživatel (výchozí čeština). "
                    "Běžně používané anglicismy, anglické odborné pojmy a slang zbytečně nepřekládej do češtiny, "
                    "pokud o plný překlad uživatel výslovně nepožádá."
                ),
            },
            {
                "role": "user",
                "content": f"{task_prompt}\n\n---\nZDE JE PŘEPIS AUDIA:\n{transcript_text}",
            },
        ]

        ok, content, _ = self.chat_completion(
            messages=messages,
            model_id=model_id,
            temperature=0.35,
            repeat_penalty=1.12,
            timeout=180,
        )
        return ok, content
