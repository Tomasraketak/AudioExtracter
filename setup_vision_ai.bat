@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================================
echo   BIONIC MEDIA ^& AUDIO STUDIO - INSTALACE LOKALNIHO VISION AI ENGINE
echo   Podpora: CapRL-Video-4B ^& Qwen3-VL (PyTorch CUDA 12.8 - RTX 30/40/50)
echo ============================================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Virtualni prostredi .venv neexistuje - nejprve vytvarim zaklad...
    python -m venv .venv
    if errorlevel 1 (
        echo [CHYBA] Python nebyl nalezen! Spustte nejprve setup.bat.
        pause
        exit /b 1
    )
    ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
    ".\.venv\Scripts\pip.exe" install -r requirements.txt
)

echo [1/3] Instaluji PyTorch s CUDA 12.8 akceleraci (plna podpora RTX 5060 Ti / Blackwell)...
".\.venv\Scripts\pip.exe" install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
    echo [UPOZORNENI] CUDA 12.8 instalace selhala, zkousim vychozi PyTorch...
    ".\.venv\Scripts\pip.exe" install --upgrade torch torchvision
)

echo.
echo [1b] Overuji, ze PyTorch vidi NVIDIA GPU (CUDA)...
".\.venv\Scripts\python.exe" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 3)"
if errorlevel 3 (
    echo [UPOZORNENI] Nainstalovany PyTorch NEVIDI GPU - nejspis CPU verze. Preinstalovavam CUDA 12.8 verzi...
    ".\.venv\Scripts\pip.exe" install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu128
    ".\.venv\Scripts\python.exe" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 3)"
    if errorlevel 3 (
        echo.
        echo ****************************************************************************
        echo  [VAROVANI] PyTorch stale nevidi NVIDIA GPU! Vision AI pobezi na CPU = VELMI POMALU.
        echo  Aktualizujte ovladac NVIDIA (pro RTX 50xx verze 570 nebo novejsi) a spustte
        echo  tento skript znovu, nebo pouzijte v aplikaci 'Lokalni API Server' (Bionic/LM Studio).
        echo ****************************************************************************
        echo.
    )
)

echo.
echo [2/3] Instaluji Transformers (>=4.57.0), Accelerate, Safetensors a Qwen-VL-Utils...
".\.venv\Scripts\pip.exe" install --upgrade "transformers>=4.57.0" accelerate safetensors huggingface_hub qwen-vl-utils

echo.
echo [3/3] Instaluji volitelnou 4-bit kvantizaci (bitsandbytes pro usporu VRAM)...
".\.venv\Scripts\pip.exe" install --upgrade bitsandbytes
if errorlevel 1 (
    echo [INFO] bitsandbytes nebylo mozne nainstalovat - nevadi, BF16/FP16 na GPU funguje naplno!
)

echo.
echo ============================================================================
echo   OVERENI INSTALACE (GPU / CUDA / QWEN3-VL):
echo ============================================================================
".\.venv\Scripts\python.exe" -c "from vision_engine import check_local_vlm_dependencies; d = check_local_vlm_dependencies(); print(d['status_text'])"
echo.
echo Hotovo! Nyni spustte zastupce na Plose nebo run.bat a prejdete do zalozky 'Vizualni Log (AI Editing)'.
if /i not "%~1"=="--no-pause" pause
