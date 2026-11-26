import os
import re
import platform
import subprocess
import threading
from pathlib import Path
from typing import Callable, Optional, Dict, Any, Tuple
try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None  # type: ignore

# Skrytí konzolového okna na Windows
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

_NVENC_CHECK_CACHE: Optional[bool] = None


def get_ffmpeg_exe() -> str:
    """Vrátí cestu k FFmpeg binárce (systémové nebo přibalené v imageio_ffmpeg)."""
    if imageio_ffmpeg is not None:
        try:
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
    return "ffmpeg"


def get_hardware_summary() -> Dict[str, Any]:
    """
    Dynamicky zjistí dostupné GPU (přes nvidia-smi), CPU a reálnou funkčnost NVENC.
    Používá se v horní liště aplikace pro přesné zobrazení hardwaru.
    """
    gpu_name = None
    vram_gb = None
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
            timeout=3,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if parts:
                gpu_name = parts[0]
            if len(parts) > 1 and parts[1].replace(".", "", 1).isdigit():
                vram_gb = int(round(float(parts[1]) / 1024.0))
    except Exception:
        pass

    cpu_name = platform.processor() or platform.machine() or "CPU"
    nvenc_ok = check_nvenc_available()

    if gpu_name:
        vram_tag = f" ({vram_gb} GB VRAM)" if vram_gb else ""
        badge = f"⚡ GPU: {gpu_name}{vram_tag}"
        if nvenc_ok:
            badge += " | NVENC Aktivní"
    else:
        badge = f"💻 CPU Režim ({cpu_name[:32]})"
        if nvenc_ok:
            badge += " | NVENC Aktivní"

    return {
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "cpu_name": cpu_name,
        "nvenc_available": nvenc_ok,
        "badge_text": badge,
    }


_PURE_AUDIO_EXTS = {".mp3", ".aac", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".wma"}


def build_accurate_seek_args(
    media_path: str,
    trim_start_sec: Optional[float] = None,
    trim_end_sec: Optional[float] = None,
    for_subtitle_filter: bool = False,
) -> Tuple[list[str], list[str]]:
    """
    Vrátí dvojici (pre_input_args, post_input_args) pro rychlé a na snímek/milisekundu přesné oříznutí:
    - Pro video soubory a pro render s `-vf ass=...` (`for_subtitle_filter=True`) používá
      `-accurate_seek -ss <start>` před `-i` a `-t <dur>` za `-i`: FFmpeg při transkódování
      přesně dekóduje od `start` A ZÁROVEŇ vynuluje PTS na `0.000s` PŘED filtrem `ass=`, takže
      titulky a obraz jsou v dokonalé 0ms synchronizaci (bez posunu o buffer output `-ss`).
    - Pro čistě audio extrakci (např. VBR MP3 bez seek tabulky) při `for_subtitle_filter=False`
      používá dekódovací `-ss` za `-i` pro 100% sample-accurate přesnost.
    """
    t_start = float(trim_start_sec) if (trim_start_sec is not None and trim_start_sec > 0) else 0.0
    t_end = float(trim_end_sec) if (trim_end_sec is not None and trim_end_sec > t_start) else None

    pre_args: list[str] = []
    post_args: list[str] = []

    ext = Path(media_path).suffix.lower() if media_path else ""
    is_pure_audio = ext in _PURE_AUDIO_EXTS

    if t_start > 0:
        if for_subtitle_filter or not is_pure_audio:
            pre_args += ["-accurate_seek", "-ss", f"{t_start:.3f}"]
        else:
            post_args += ["-ss", f"{t_start:.3f}"]

    if t_end is not None:
        duration = max(0.05, t_end - t_start)
        post_args += ["-t", f"{duration:.3f}"]

    return pre_args, post_args


def probe_media_info(file_path: str) -> Dict[str, Any]:
    """
    Zjistí základní informace o souboru pomocí `ffmpeg -i`:
    - duration_sec: délka v sekundách (float)
    - duration_str: formátovaná délka HH:MM:SS
    - has_video / has_audio: bool
    - video_info / audio_info: popisy streamů
    - width / height: skutečné zobrazovací rozlišení (včetně zohlednění rotace u videí z telefonu!)
    - fps: snímková frekvence videa (float)
    - rotation: detekovaná rotace ve stupních (0 / 90 / 180 / 270)
    - size_mb: velikost v MB
    """
    ffmpeg = get_ffmpeg_exe()
    info: Dict[str, Any] = {
        "duration_sec": 0.0,
        "duration_str": "00:00:00",
        "has_video": False,
        "has_audio": False,
        "video_info": "Žádné video",
        "audio_info": "Žádné audio",
        "size_mb": 0.0,
        "width": 1080,
        "height": 1920,
        "fps": 30.0,
        "rotation": 0,
    }
    try:
        if os.path.exists(file_path):
            info["size_mb"] = round(os.path.getsize(file_path) / (1024 * 1024), 2)
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-i", file_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
            timeout=10,
        )
        stderr = proc.stderr

        # Duration: 00:03:45.12
        dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
        if dur_match:
            h, m, s = int(dur_match.group(1)), int(dur_match.group(2)), float(dur_match.group(3))
            total_sec = h * 3600 + m * 60 + s
            info["duration_sec"] = total_sec
            info["duration_str"] = f"{h:02d}:{m:02d}:{int(s):02d}"

        # Video stream
        vid_match = re.search(r"Stream #\d+:\d+.*?: Video:\s*([^\n\r]+)", stderr)
        if vid_match:
            # Ignorovat cover art (mjpeg / png attached pic) pokud jde o audio soubor
            v_desc = vid_match.group(1).strip()
            ext = Path(file_path).suffix.lower()
            if ext not in {".mp3", ".aac", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".wma"}:
                info["has_video"] = True
                parts = [p.strip() for p in v_desc.split(",")]
                info["video_info"] = ", ".join(parts[:3])
                res_m = re.search(r"\b(\d{2,5})x(\d{2,5})\b", v_desc)
                if res_m:
                    w, h = int(res_m.group(1)), int(res_m.group(2))
                    # Zkontrolovat metadata rotace (např. vertikální videa z iPhonu / Androidu)
                    rot_m = re.search(r"(?:rotate\s*:\s*(-?\d+)|rotation of\s*(-?\d+(?:\.\d+)?)\s*degrees)", stderr, re.IGNORECASE)
                    rot_deg = 0
                    if rot_m:
                        raw_rot = rot_m.group(1) or rot_m.group(2)
                        try:
                            rot_deg = abs(int(round(float(raw_rot)))) % 360
                        except Exception:
                            rot_deg = 0
                    info["rotation"] = rot_deg
                    if rot_deg in (90, 270):
                        w, h = h, w
                    info["width"] = w
                    info["height"] = h

                fps_m = re.search(r"\b(\d+(?:\.\d+)?)\s*fps\b", v_desc)
                if fps_m:
                    try:
                        fps_val = float(fps_m.group(1))
                        if 5.0 <= fps_val <= 240.0:
                            info["fps"] = fps_val
                    except Exception:
                        pass

        # Audio stream
        aud_match = re.search(r"Stream #\d+:\d+.*?: Audio:\s*([^\n\r]+)", stderr)
        if aud_match:
            info["has_audio"] = True
            a_desc = aud_match.group(1).strip()
            parts = [p.strip() for p in a_desc.split(",")]
            info["audio_info"] = ", ".join(parts[:4])

    except Exception as e:
        info["error"] = str(e)

    return info


def check_nvenc_available(force_recheck: bool = False) -> bool:
    """
    Reálně ověří, zda FFmpeg i GPU ovladač podporují h264_nvenc pomocí 1-snímkového testovacího enkódu.
    Pouhý výpis `-encoders` nestačí, protože FFmpeg uvádí `h264_nvenc` i bez NVIDIA GPU.
    """
    global _NVENC_CHECK_CACHE
    if _NVENC_CHECK_CACHE is not None and not force_recheck:
        return _NVENC_CHECK_CACHE

    ffmpeg = get_ffmpeg_exe()
    try:
        proc = subprocess.run(
            [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=256x256:r=1:d=0.1",
                "-frames:v", "1",
                "-c:v", "h264_nvenc",
                "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
            timeout=6,
        )
        _NVENC_CHECK_CACHE = (proc.returncode == 0)
    except Exception:
        _NVENC_CHECK_CACHE = False

    return _NVENC_CHECK_CACHE


def build_audio_command(
    input_path: str,
    output_path: str,
    target_format: str,
    bitrate: str = "192k",
    sample_rate: str = "Původní",
    channels: str = "Původní",
    normalize: bool = False,
) -> list[str]:
    """Sestaví FFmpeg příkaz pro extrakci audia nebo konverzi mezi audio formáty."""
    ffmpeg = get_ffmpeg_exe()
    cmd = [ffmpeg, "-y", "-hide_banner", "-i", input_path, "-vn"]

    fmt = target_format.lower().strip()
    if fmt == "mp3":
        cmd += ["-c:a", "libmp3lame", "-b:a", bitrate]
    elif fmt == "aac":
        cmd += ["-c:a", "aac", "-b:a", bitrate]
    elif fmt == "m4a":
        cmd += ["-c:a", "aac", "-b:a", bitrate]
    elif fmt == "wav":
        cmd += ["-c:a", "pcm_s16le"]
    elif fmt == "flac":
        cmd += ["-c:a", "flac"]
    elif fmt == "ogg":
        cmd += ["-c:a", "libvorbis", "-b:a", bitrate]
    elif fmt == "opus":
        cmd += ["-c:a", "libopus", "-b:a", bitrate]
    else:
        cmd += ["-b:a", bitrate]

    if sample_rate and sample_rate != "Původní":
        sr_clean = sample_rate.replace(" Hz", "").strip()
        if sr_clean.isdigit():
            cmd += ["-ar", sr_clean]

    if channels == "Stereo (2.0)":
        cmd += ["-ac", "2"]
    elif channels == "Mono (1.0)":
        cmd += ["-ac", "1"]

    if normalize:
        cmd += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"]

    cmd.append(output_path)
    return cmd


def build_video_command(
    input_path: str,
    output_path: str,
    target_format: str,
    mode: str = "Stream Copy (Bleskový převod bez rekomprese)",
    resolution: str = "Původní",
    quality_preset: str = "Vysoká kvalita (CRF 18 / CQ 19)",
    audio_bitrate: str = "192k",
    nvenc_available: Optional[bool] = None,
) -> list[str]:
    """
    Sestaví FFmpeg příkaz pro konverzi videa (např. MP4 <-> MOV <-> MKV <-> WEBM <-> AVI).
    Automaticky přepíná na CPU libx264, pokud GPU NVENC není k dispozici.
    """
    ffmpeg = get_ffmpeg_exe()
    cmd = [ffmpeg, "-y", "-hide_banner", "-i", input_path]

    fmt = target_format.lower().strip()

    scale_filter = None
    if resolution == "1080p (Full HD)":
        scale_filter = "scale=-2:1080"
    elif resolution == "720p (HD)":
        scale_filter = "scale=-2:720"
    elif resolution == "480p (SD)":
        scale_filter = "scale=-2:480"

    cq_val = "21"
    if "Bezztrátová / Maximální" in quality_preset:
        cq_val = "15"
    elif "Vysoká kvalita" in quality_preset:
        cq_val = "19"
    elif "Vyvážená" in quality_preset:
        cq_val = "23"
    elif "Menší soubor" in quality_preset:
        cq_val = "28"

    if "Stream Copy" in mode and scale_filter is None and fmt not in {"webm"}:
        cmd += ["-c", "copy"]
        if fmt in {"mp4", "mov"}:
            cmd += ["-movflags", "+faststart"]
        cmd.append(output_path)
        return cmd

    use_nvenc = nvenc_available if nvenc_available is not None else check_nvenc_available()

    if fmt == "webm":
        cmd += ["-c:v", "libvpx-vp9", "-crf", cq_val, "-b:v", "0"]
        if scale_filter:
            cmd += ["-vf", scale_filter]
        cmd += ["-c:a", "libopus", "-b:a", audio_bitrate]
    elif "NVENC" in mode and ("HEVC" in mode or "H.265" in mode) and use_nvenc:
        cmd += ["-c:v", "hevc_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", cq_val, "-b:v", "0", "-pix_fmt", "yuv420p"]
        if scale_filter:
            cmd += ["-vf", scale_filter]
        cmd += ["-c:a", "aac", "-b:a", audio_bitrate]
    elif "NVENC" in mode and use_nvenc:
        cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", cq_val, "-b:v", "0", "-pix_fmt", "yuv420p"]
        if scale_filter:
            cmd += ["-vf", scale_filter]
        cmd += ["-c:a", "aac", "-b:a", audio_bitrate]
    else:
        # CPU libx264 (buď zvoleno uživatelem, nebo bezpečný fallback bez NVENC)
        cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", cq_val, "-pix_fmt", "yuv420p"]
        if scale_filter:
            cmd += ["-vf", scale_filter]
        cmd += ["-c:a", "aac", "-b:a", audio_bitrate]

    if fmt in {"mp4", "mov"}:
        cmd += ["-movflags", "+faststart"]

    cmd.append(output_path)
    return cmd


def _terminate_process_cleanly(proc: subprocess.Popen):
    try:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)
    except Exception:
        pass


def run_ffmpeg_with_progress(
    cmd: list[str],
    total_duration_sec: float,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    cwd: Optional[str] = None,
    output_path_to_cleanup: Optional[str] = None,
    status_prefix: str = "Zpracováno",
) -> tuple[bool, str]:
    """
    Spustí FFmpeg proces, čte stderr v reálném čase a volá `progress_callback(fraction, status_text)`.
    Při zrušení korektně ukončí proces a uklidí případný rozpracovaný poškozený výstupní soubor.
    Vrací (success, error_or_output_message).
    """
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
        )

        stderr_lines = []
        time_pattern = re.compile(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)")
        speed_pattern = re.compile(r"speed=\s*([^\s]+)")

        while True:
            if cancel_event and cancel_event.is_set():
                _terminate_process_cleanly(proc)
                if output_path_to_cleanup and os.path.isfile(output_path_to_cleanup):
                    try:
                        os.remove(output_path_to_cleanup)
                    except Exception:
                        pass
                return False, "Operace byla zrušena uživatelem."

            line = proc.stderr.readline()
            if not line and proc.poll() is not None:
                break

            if line:
                stderr_lines.append(line)
                t_match = time_pattern.search(line)
                if t_match and total_duration_sec > 0 and progress_callback:
                    h, m, s = int(t_match.group(1)), int(t_match.group(2)), float(t_match.group(3))
                    current_sec = h * 3600 + m * 60 + s
                    frac = min(0.99, max(0.0, current_sec / total_duration_sec))
                    sp_match = speed_pattern.search(line)
                    speed_str = f" ({sp_match.group(1)})" if sp_match else ""
                    progress_callback(frac, f"{status_prefix} {int(frac * 100)} %{speed_str}")

        ret_code = proc.wait()
        if ret_code == 0:
            if progress_callback:
                progress_callback(1.0, "Hotovo (100 %)")
            return True, "Úspěšně dokončeno."
        else:
            err_tail = "".join(stderr_lines[-15:])
            return False, f"FFmpeg skončil s chybou (kód {ret_code}):\n{err_tail}"

    except Exception as e:
        return False, f"Chyba při spouštění FFmpeg: {str(e)}"
