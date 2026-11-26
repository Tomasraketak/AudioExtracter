@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================================
echo   BIONIC MEDIA ^& AUDIO STUDIO - AUTOMATICKA INSTALACE (RTX 5060 Ti + Ryzen)
echo ============================================================================
echo.

set INSTALL_VISION=0
if /i "%~1"=="--with-vision" set INSTALL_VISION=1
if /i "%~2"=="--with-vision" set INSTALL_VISION=1

echo [1/4] Kontroluji Python a vytvarim virtualni prostredi (.venv)...
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 (
        echo [CHYBA] Python nebyl nalezen! Nainstalujte prosim Python 3.10+ z python.org.
        pause
        exit /b 1
    )
)

echo [2/4] Instaluji knihovny, FFmpeg engine a NVIDIA CUDA 12 akceleraci...
".\.venv\Scripts\python.exe" -m pip install --upgrade pip
".\.venv\Scripts\pip.exe" install -r requirements.txt

if "%INSTALL_VISION%"=="1" (
    echo.
    echo [2.5/4] Instaluji lokalni Vision AI engine ^(PyTorch CUDA 12.8 + Transformers pro CapRL-Video-4B ^& Qwen3-VL^)...
    call "%~dp0setup_vision_ai.bat" --no-pause
)

echo [3/4] Generuji ikonu a vytvarim auto-update zastupce "Bionic Media & Audio Studio" na Plose...
".\.venv\Scripts\python.exe" generate_icon.py
".\.venv\Scripts\python.exe" create_shortcut.py

echo [4/4] Hotovo! Spoustim aplikaci...
echo ============================================================================
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0app.py"
