import os
import sys
import shutil
import hashlib
import datetime
import threading
import subprocess
from pathlib import Path
from typing import Callable, Optional, Tuple

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

APP_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(APP_DIR, "auto_update.log")


def _log(msg: str):
    try:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] {msg}\n")
    except Exception:
        pass


def _file_sha256(path: str) -> str:
    if not os.path.isfile(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_hidden(cmd: list[str], cwd: str, timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NO_WINDOW,
        timeout=timeout,
    )


def check_and_apply_git_update(
    app_dir: str = APP_DIR,
    branch: str = "main",
    status_callback: Optional[Callable[[str], None]] = None,
) -> Tuple[bool, str]:
    """
    Zkontroluje aktualizace z GitHubu (`origin/<branch>`), případně provede rychlý `git pull`
    a při změně `requirements.txt` automaticky doinstaluje nové balíčky do `.venv`.
    Při výpadku internetu nebo chybě Gitu nikdy neblokuje spuštění aplikace.
    Vrací (was_updated, status_message).
    """
    def _emit(text: str):
        _log(text)
        if status_callback:
            try:
                status_callback(text)
            except Exception:
                pass

    if not os.path.isdir(os.path.join(app_dir, ".git")):
        return False, "Adresář není Git repozitář — spouštím lokální verzi."

    git_exe = shutil.which("git")
    if not git_exe:
        return False, "Git není nainstalován na PATH — spouštím lokální verzi."

    req_path = os.path.join(app_dir, "requirements.txt")
    req_hash_before = _file_sha256(req_path)

    try:
        _emit("Kontroluji aktualizace z GitHubu...")
        fetch_res = _run_hidden([git_exe, "fetch", "origin", branch], cwd=app_dir, timeout=10)
        if fetch_res.returncode != 0:
            return False, "Nelze ověřit aktualizace (offline) — spouštím lokální verzi."

        local_head = _run_hidden([git_exe, "rev-parse", "HEAD"], cwd=app_dir, timeout=5).stdout.strip()
        remote_head = _run_hidden([git_exe, "rev-parse", f"origin/{branch}"], cwd=app_dir, timeout=5).stdout.strip()

        if not local_head or not remote_head or local_head == remote_head:
            return False, "Aplikace je aktuální."

        _emit("Nalezena nová verze! Stahuji aktualizace z GitHubu...")
        pull_res = _run_hidden([git_exe, "pull", "--ff-only", "origin", branch], cwd=app_dir, timeout=30)
        if pull_res.returncode != 0:
            # Zkusit bezpečný autostash, pokud jsou v pracovní kopii drobné lokální úpravy
            pull_res = _run_hidden(
                [git_exe, "pull", "--autostash", "--ff-only", "origin", branch],
                cwd=app_dir,
                timeout=30,
            )

        if pull_res.returncode != 0:
            _log(f"Git pull selhal: {pull_res.stderr.strip()[:400]}")
            return False, "Aktualizaci nelze automaticky sloučit — spouštím aktuální lokální verzi."

        # Pokud se změnil requirements.txt, automaticky doinstalovat nové balíčky
        req_hash_after = _file_sha256(req_path)
        if req_hash_after and req_hash_after != req_hash_before:
            _emit("Aktualizuji Python knihovny (requirements.txt)...")
            pip_exe = (
                os.path.join(app_dir, ".venv", "Scripts", "pip.exe")
                if os.name == "nt"
                else os.path.join(app_dir, ".venv", "bin", "pip")
            )
            if os.path.isfile(pip_exe):
                _run_hidden([pip_exe, "install", "-r", req_path], cwd=app_dir, timeout=300)

        # Zajistit existenci ikony
        icon_path = os.path.join(app_dir, "app_icon.ico")
        if not os.path.isfile(icon_path):
            py_exe = (
                os.path.join(app_dir, ".venv", "Scripts", "python.exe")
                if os.name == "nt"
                else sys.executable
            )
            gen_script = os.path.join(app_dir, "generate_icon.py")
            if os.path.isfile(py_exe) and os.path.isfile(gen_script):
                _run_hidden([py_exe, gen_script], cwd=app_dir, timeout=20)

        _emit(f"Aktualizováno na {remote_head[:7]}! Spouštím aplikaci...")
        return True, f"Aktualizováno na {remote_head[:7]}"
    except Exception as e:
        _log(f"Auto-update výjimka: {e}")
        return False, f"Chyba při kontrole aktualizací ({e}) — spouštím lokální verzi."


def launch_main_app(app_dir: str = APP_DIR):
    """Spustí hlavní aplikaci `app.py` v novém procesu (s čerstvě aktualizovaným kódem)."""
    app_py = os.path.join(app_dir, "app.py")
    if os.name == "nt":
        pythonw = os.path.join(app_dir, ".venv", "Scripts", "pythonw.exe")
        py_exec = pythonw if os.path.isfile(pythonw) else sys.executable
    else:
        venv_py = os.path.join(app_dir, ".venv", "bin", "python")
        py_exec = venv_py if os.path.isfile(venv_py) else sys.executable

    subprocess.Popen([py_exec, app_py], cwd=app_dir)


def _run_with_optional_splash():
    """
    Zobrazí nenápadné malé informační okénko pouze během aktualizace z GitHubu
    a ihned po dokončení (nebo když není aktualizace) spustí `app.py`.
    """
    try:
        import tkinter as tk

        root = tk.Tk()
        root.title("Bionic Media & Audio Studio")
        root.geometry("420x115")
        root.resizable(False, False)
        root.configure(bg="#0f172a")
        # Vycentrovat na obrazovku
        root.update_idletasks()
        x = (root.winfo_screenwidth() - 420) // 2
        y = (root.winfo_screenheight() - 115) // 2
        root.geometry(f"420x115+{x}+{y}")

        ico = os.path.join(APP_DIR, "app_icon.ico")
        if os.path.isfile(ico):
            try:
                root.iconbitmap(ico)
            except Exception:
                pass

        lbl_title = tk.Label(
            root,
            text="🎬 Bionic Media & Audio Studio",
            font=("Segoe UI", 12, "bold"),
            fg="#f8fafc",
            bg="#0f172a",
        )
        lbl_title.pack(pady=(18, 6))

        lbl_status = tk.Label(
            root,
            text="🔄 Kontroluji aktualizace z GitHubu...",
            font=("Segoe UI", 9),
            fg="#93c5fd",
            bg="#0f172a",
        )
        lbl_status.pack(pady=(0, 12))

        def _set_msg(msg: str):
            root.after(0, lambda m=msg: lbl_status.configure(text=f"🔄 {m}"))

        def _worker():
            check_and_apply_git_update(APP_DIR, status_callback=_set_msg)
            root.after(150, root.destroy)

        threading.Thread(target=_worker, daemon=True).start()
        root.mainloop()
    except Exception:
        check_and_apply_git_update(APP_DIR)

    launch_main_app(APP_DIR)


if __name__ == "__main__":
    _run_with_optional_splash()
