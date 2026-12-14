# 🎬 Bionic Media & Audio Studio (RTX 5060 Ti & Ryzen 9600 Edition)

Moderní, plně lokální desktopová aplikace s grafickým rozhraním (GUI) pro:
1. **Extrakci audia z videí** (`MP4`, `MOV`, `MKV`, `AVI`, `WEBM`, `FLV`, `WMV` ➔ `MP3`, `AAC`, `M4A`, `WAV`, `FLAC`, `OGG`, `OPUS`).
2. **Vzájemnou konverzi audio a video formátů** (`AAC ⇄ MP3 ⇄ WAV ⇄ FLAC` a `MP4 ⇄ MOV ⇄ MKV ⇄ WEBM ⇄ AVI` včetně bleskového *Stream Copy* režimu a GPU enkódování přes **NVIDIA NVENC**).
3. **Stahování YouTube videí a audia podle odkazu** přímo do formátů `MP4`, `MOV`, `MKV`, `MP3`, `AAC` nebo `WAV` s automatickým přidáním do fronty.
4. **Lokální AI přepis audia a videa (Speech-to-Text)** pomocí **Faster-Whisper** s přímým využitím tvého modelu v **Bionic Studiu** na **NVIDIA GeForce RTX 5060 Ti (16 GB VRAM)** a vícejádrovém procesoru **AMD Ryzen 9600**.
5. **Propojení s Bionic Studiem / LM Studiem** přes lokální API pro okamžité shrnutí přepisů, vytváření poznámek, akčních bodů a překladů.
6. **👁️ Lokální Vizuální AI Log pro AI Video Editing (`CapRL-Video-4B` & `Qwen3-VL`)** — podrobný timestampovaný přepis toho, co se v jednom videu nebo celé složce záběrů vizuálně děje a nachází (osoby, akce, záběry, kamera, objekty, OCR, detekce střihů + volitelně zvuk z Whisperu) s exporty do `.JSON`, `.MD`, `.SRT`, **DaVinci Resolve `.EDL` Timeline Markerů** a `_AI_EDITING_MASTER_INDEX`.

---

## ⚡ Instalace a Auto-Update zástupce na Ploše jedním CMD příkazem

Otevřete **Příkazový řádek (CMD)** a vložte tento jediný příkaz (nainstaluje kompletně celý program včetně lokálního Vision AI pro `CapRL-Video-4B` & `Qwen3-VL`, vytvoří **auto-update zástupce na Ploše** a rovnou program spustí):

```cmd
cd /d "%USERPROFILE%" && (if exist "AudioExtracter\.git" (cd /d "AudioExtracter" && git pull origin main) else (git clone https://github.com/Tomasraketak/AudioExtracter.git && cd /d "AudioExtracter")) && call setup.bat --with-vision
```

> **Pokud už repozitář máte stažený ve vlastní složce** (např. `c:\Projekty\AudioExtracter\AudioExtracter`), stačí v ní spustit:
> ```cmd
> cd /d "c:\Projekty\AudioExtracter\AudioExtracter" && git pull origin main && call setup.bat --with-vision
> ```
> *(Chcete-li jen rychlou základní instalaci bez PyTorch/Transformers pro přímý HF GPU běh, vynechte přepínač `--with-vision` — Vision AI přes Bionic Studio / LM Studio funguje i bez něj.)*

### Co tento příkaz automaticky udělá?
1. Stáhne nebo zaktualizuje nejnovější verzi projektu z větve `main` na GitHubu.
2. Vytvoří izolované Python prostředí (`.venv`) a nainstaluje všechny knihovny, **přibalený FFmpeg engine**, **Faster-Whisper** a **PyTorch CUDA 12.8 + Transformers** pro lokální běh **`CapRL-Video-4B`** a **`Qwen3-VL`** na NVIDIA GPU (RTX 5060 Ti / 40xx / 30xx).
3. Vygeneruje ikonu aplikace (`app_icon.ico`) a **vytvoří na vaší Ploše zástupce `Bionic Media & Audio Studio`**, který při **každém rozkliknutí automaticky zkontroluje a stáhne aktualizace z GitHubu** (včetně nových knihoven) a rovnou aplikaci otevře!
4. Rovnou spustí samotnou aplikaci.

> **Další spouštění:** Kdykoliv později už jen **rozkliknete zástupce `Bionic Media & Audio Studio` na Ploše** (nebo `run.bat`) — aplikace se sama tiše aktualizuje na nejnovější verzi z `main` a otevře se. Pokud jste offline, aktualizace se přeskočí a aplikace se ihned spustí.

---

## 📖 Podrobný návod k použití

### 1. Nahrání souborů (Drag & Drop)
* **Přetažení myší:** Chyťte libovolné video (`MP4`, `MOV`, `MKV`...) nebo audio (`AAC`, `MP3`, `WAV`...) v Průzkumníku Windows a přetáhněte ho do modrého pole v levém panelu.
* **Tlačítko `➕ Vybrat soubory`:** Umožní vybrat jeden nebo desítky souborů najednou (dávkové zpracování).
* **Technické informace:** Po kliknutí na soubor v seznamu uvidíte dole vlevo jeho přesnou délku, velikost v MB, použitý video kodek, rozlišení i parametry zvukové stopy.
* **Výstupní složka:** Pokud necháte pole výstupní složky prázdné, nové soubory se uloží přímo do stejné složky vedle originálu.

---

### 2. Extrakce audia z videa & Konverze audio formátů (`AAC ⇄ MP3 ⇄ WAV...`)
Přejděte na první záložku **🎵 Extrakce & Konverze Audia**:
* **Cílový formát:** Vyberte `MP3`, `AAC`, `M4A`, `WAV` (bezztrátový PCM), `FLAC` (bezztrátový komprimovaný), `OGG` nebo `OPUS`.
* **Kvalita / Bitrate:** Nastavte datový tok od `64k` (mluvené slovo) přes `192k` (standard) až po `320k` (studiová kvalita).
* **Vzorkovací frekvence a kanály:** Můžete ponechat původní hodnoty, nebo vynutit `48000 Hz` / `44100 Hz`, případně převést zvuk na `Stereo (2.0)` či `Mono (1.0)`.
* **Vyrovnání hlasitosti (EBU R128):** Zaškrtnutím volby automaticky vyrovnáte příliš tiché nebo přebuzené nahrávky na vysílací standard.
* Klikněte na **🎵 Extrahovat / Převést Audio** – zpracují se všechny soubory ve frontě.

---

### 3. Konverze videa (`MP4 ⇄ MOV ⇄ MKV ⇄ WEBM ⇄ AVI`)
Přejděte na druhou záložku **🎬 Konverze Videa (MP4 ⇄ MOV)**:
* **Cílový formát:** Zvolte `MP4`, `MOV`, `MKV`, `WEBM` nebo `AVI`.
* **Režim enkódování / Akcelerace:**
  * **Stream Copy (Bleskový převod bez rekomprese):** Pouze změní kontejner (např. `MOV ➔ MP4` nebo `MP4 ➔ MOV`) bez jakéhokoliv překódování obrazu. Trvá jen zlomek vteřiny a zachová 100% kvalitu.
  * **GPU: NVIDIA NVENC H.264 / HEVC (RTX 5060 Ti):** Využije hardwarový enkodér na vaší grafické kartě. Ideální, pokud zároveň měníte rozlišení (`1080p`, `720p`, `480p`) nebo chcete zmenšit velikost videa pomocí nastavení kvality (`CRF / CQ`).
  * **CPU: x264 (Ryzen 9600):** Softwarové kódování přes procesor.

---

### 3.5. Stahování YouTube videí a audia (`MP4 / MOV / MP3 / AAC / WAV`)
Přejděte na záložku **📥 YouTube Stahovač (MP4 / MOV)**:
* Vložte odkaz na YouTube video (nebo klikněte na **📋 Vložit ze schránky**, což rovnou načte název videa, kanál, délku a dostupná rozlišení).
* Zvolte cílový formát (`MP4`, `MOV`, `MKV`, nebo čisté audio `MP3`, `AAC`, `WAV`) a maximální rozlišení (`1080p Full HD`, `4K / 1440p`, `720p`, `480p`).
* Klikněte na **📥 Stáhnout z YouTube** – po stažení se soubor automaticky zařadí do levé fronty a rovnou vybere, takže na něj můžete ihned pustit **AI přepis** nebo další konverzi!

---

### 4. Lokální AI Přepis audia a videa (přímo z modelu v Bionic Studiu – bez stahování!)
Přejděte na záložku **🤖 AI Přepis & Bionic Studio**:
1. Vyberte vlevo video nebo audio soubor.
2. Zvolte **AI Model**:
   * `Bionic Studio: whisper-large-v3-turbo (Lokální model - bez stahování)` *(Výchozí)* – aplikace automaticky najde váš již stažený model v Bionic Studiu (`~/.lmstudio/models/handy-computer/whisper-large-v3-turbo-gguf/whisper-large-v3-turbo-Q8_0.gguf`), nastaví **oficiální 6 kalibrovaných alignment heads OpenAI** a **88 potlačených tokenů** (včetně automatické opravy již existující cache!) a spustí jej v režimu `float16` **100% offline bez stahování z internetu**.
3. Přepis automaticky používá:
   * **Hlasovou předúpravu** (`highpass 80 Hz`, `lowpass 7.8 kHz`, `dynaudnorm`),
   * **Slovník pojmů (Glossary)** jako `initial_prompt` přímo pro Whisper,
   * **Anti-halucinační filtr** (laděné Silero VAD, `hallucination_silence_threshold`, detekce opakovacích smyček a fantomových titulkových frází).
4. Přepis naskakuje živě do textového editoru. Následně ho můžete jedním kliknutím:
   * Zkopírovat (`📋 Kopírovat`), uložit jako `.TXT`, `.SRT`, `.VTT`
   * **🔥 Poslat do Reels Titulků** (přenese přepis včetně přesného word-level časování rovnou do editoru Reels!)

---

### 5. Propojení s Bionic Studiem / LM Studiem
Aplikace obsahuje přímého klienta pro lokální AI server **Bionic Studio / LM Studio**:
1. Aplikace si **automaticky načte port vašeho běžícího Bionic Studia** ze souboru `~/.lmstudio/apps/bionic/.internal/http-server-config.json` (např. `http://localhost:1235/v1` nebo `1234`) a načte seznam dostupných LLM modelů do výběrové roletky.
2. Vyberte z roletky **AI Úkol** (např. *Shrnutí*, *Oprava přeslechů se zachováním anglicismů*, *Článek*, *Action Items*, *5 virálních hooků*, *Překlad*) a klikněte na **✨ Zpracovat v Bionic Studiu**.

---

### 6. 🔥 Reels Titulky, Dávková oprava Gemma 4 12B QAT & DaVinci Resolve Overlay
Přejděte na záložku **🔥 Reels Titulky & Overlay (DaVinci)**:

#### Krok 1: Přesný přepis a inteligentní oprava (`Whisper Turbo` ➔ `Gemma 4 12B QAT`)
* **Milisekundově přesný časový výřez:** Dvoufázové FFmpeg hledání odstraní keyframe posun u oříznutých klipů.
* **Slovník pojmů a oprav (Glossary):** Trvale ukládaný slovník podporuje jak samotné pojmy (`DaVinci Resolve, RTX 5060 Ti, workflow`), tak explicitní opravy (`da vinči -> DaVinci Resolve, setap -> setup`).
* **Chytré lingvistické dělení bloků:** Nenechává české/slovenské/anglické krátké předložky a spojky (`v, k, s, z, na, do, se, a, the...`) viset samotné na konci titulku, spojuje rozsekanou BPE interpunkci a uzavírá mikro-mezery (< 120 ms) proti problikávání.
* **Dávková, jistotou vedená oprava v Gemma 4 12B QAT:**
  1. Dlouhá videa se opravují v překrývajících se kontextových dávkách (zvládne 15s Reel i 2hodinový podcast bez rozjetí číslování).
  2. Whisper předává Gemmě konkrétní nejistá slova (`prob < 0.65`), teplota je snížena na `0.12` a každý řádek prochází ochranným filtrem (guardrail) proti halucinacím.
  3. Zarovnání přes `difflib.SequenceMatcher` zachová přesné Whisper časy nezměněných slov i tehdy, když Gemma sloučí dvě slova v jedno (`da vinči` ➔ `DaVinci`).
* **Profesionální nástroje editoru & QA diagnostika:**
  * `📂 Import` (`.SRT` / `.VTT` / `.ASS`), `🔍 Nahradit`, `🔧 Časování`, `⏱️ ±ms` (globální posun synchronizace), `📋 Opravy / QA` (přesný diff před ➔ po + analýza kvality 0–100 %) a `↩️ Zpět` (návrat před Gemmu).

#### Krok 2: Šablony vzhledu (Presets), Karaoke režimy & Živý náhled
* **6 hotových šablon na 1 kliknutí** (*Hormozi Viral*, *Modern Creator*, *Neon Tech*, *Podcast Box*, *Cinematic Minimal*, *Viral Word-by-Word*) + `💾 Uložit styl` pro vlastní šablony.
* **4 režimy Karaoke / Animace:** Čistá barva bez poskakování řádku, Barva + Pop zvětšení, Postupné odkrývání slov (*Word-by-word build*), nebo celý blok najednou.
* **Živý náhled** vykresluje reálný text z editoru s volitelnými vodícími čárami **Safe Zone** pro Instagram Reels / TikTok / Shorts.
* **Auto FPS:** Automaticky detekuje snímkovou frekvenci i rotaci zdrojového videa (včetně vertikálních videí z telefonu).

#### Krok 3: Export do DaVinci Resolve (vždy s doprovodnými `.ASS`, `.SRT` i `.VTT`)
1. **🅰️ Průhledné `.MOV` — ProRes 4444 Alpha *(Doporučeno pro DaVinci Resolve)*:** 10-bit kodek s přímým Alfa kanálem (`yuva444p10le`), extrémně plynulé přehrávání ve stopě **Video 2 (V2)** (s automatickým fallbackem na `qtrle`).
2. **🅱️ Průhledné `.MOV` — QuickTime Animation (`qtrle`):** Univerzální bezztrátový Alfa overlay.
3. **🅲 Černé pozadí / Zelené plátno `.MP4`:** Kompaktní H.264 přes GPU NVENC (s automatickým fallbackem na CPU `libx264`).
4. **🅳 Přímé vypálení do videa (`Burn-in`):** Volitelně s **Center Crop 9:16** (vyplnění na výšku bez černých pruhů) a frame-accurate ořezem.

---

### 7. 👁️ Lokální Vizuální AI Log pro AI Video Editing (`CapRL-Video-4B` & `Qwen3-VL`)
Přejděte na záložku **👁️ Vizuální Log (AI Editing)** — ideální příprava surových záběrů (B-roll / kamera / screencast) pro AI video editing a DaVinci Resolve:

#### Dva 100 % lokální způsoby spuštění na vašem PC
1. **🤗 Přímý lokální GPU režim (PyTorch + HuggingFace — `internlm/CapRL-Video-4B` & `Qwen/Qwen3-VL-4B / 8B / 2B`)** *(Doporučeno pro CapRL-Video-4B)*:
   * Spusťte jednou jednoklikový instalátor **`setup_vision_ai.bat`** (doinstaluje do `.venv` PyTorch s CUDA 12.8 pro RTX 5060 Ti / RTX 30–50 + `transformers>=4.57.0` + `accelerate` + `bitsandbytes`).
   * Vyberte model (např. **`internlm/CapRL-Video-4B`** nebo **`Qwen/Qwen3-VL-4B-Instruct`**) a přesnost (`Auto BF16` pro RTX 5060 Ti 16 GB nebo `4-bit NF4` pro úsporu VRAM). Váhy se jednou uloží lokálně do `models_cache/hf_vlm`.
   * Využívá nativní Qwen3-VL video pipeline s `video_metadata` (temporal patch merging) a tlačítko **🧹 Uvolnit VRAM** pro okamžité vyčištění GPU paměti.
2. **🖥️ Lokální API Server (Bionic Studio / LM Studio / Ollama / vLLM)** *(Funguje ihned bez instalace PyTorch!)*:
   * Načtěte v Bionic Studiu / LM Studiu GGUF model `Qwen3-VL-4B-Instruct` nebo `Qwen3-VL-8B-Instruct` (případně spusťte lokální `vllm serve internlm/CapRL-Video-4B` nebo Ollamu) a zvolte engine **Lokální API Server**.

#### Funkce pro AI Video Editing
* **Jedno video, celá fronta nebo celá složka videí** (včetně podsložek) s podporou **Resume** (přeskočí již dříve zpracované klipy).
* **3 specializované režimy promptu:** *AI Video Editing Log* (osoby, akce, typ záběru, kamera, objekty, OCR, střihová poznámka), *CapRL-Video-4B Oficiální Dense Prompt* a *Rychlý B-roll Index*.
* **FFmpeg Scene Cut Detection** + **volitelné napojení na Whisper Turbo** (vytvoří sjednocenou multimodální časovou osu `👁️ OBRAZ` + `🎙️ ŘEČ`).
* **Okamžité vyhledávání** napříč všemi analyzovanými záběry (např. vyhledání výrazu *„detail“*, *„produkt“*, *„úsměv“*).
* **Exporty pro AI agenty i DaVinci Resolve:**
  * `.visual_log.json` – strojově čitelný JSON (události, záběr, objekty, OCR, střihy, audio).
  * `.visual_log.md` – přehledný Markdown k přímému vložení do AI střihače.
  * `.visual_log.srt` – titulková stopa s popisem obrazu.
  * `.markers.edl` – barevné **DaVinci Resolve Timeline Markery** (`Timeline -> Import -> Timeline Markers from EDL`).
  * `_AI_EDITING_MASTER_INDEX.json` & `.md` – sjednocený katalog celé složky videí v jednom souboru!

---

### 8. 🚀 Identifikace TVC a klapky tahu z videa (`actid_video` — Daidalos / Ariadna V2)
Přejděte na záložku **🚀 TVC / ACTID Analýza** nebo spusťte nástroj přímo z příkazové řádky:
```bash
pip install -r tools/actid_video/requirements.txt
python tools/actid_video/actid_video.py VIDEO.MP4 RUN.actid --setup
```
* **Synchronizace hodin z RGB LED:** 8třídní klasifikace barev LED s učením prahů ze záznamu `.actid`, DP zarovnání sekvencí, intervalový LP odhad `t_master = a + b · t_video` (odolný proti HFR metadatům i driftu hodin kamery, chyba < 1 ms) a korekce rolling shutteru.
* **Sledování kvadrantových terčů pod pixel:** sedlový detektor X-křížení + `cornerSubPix` + 2. úhlová harmonika natočení, odečtení referenčního terče (otřesy stativu), porovnání trajektorie (kružnice/elipsa) s natočením terče.
* **Vyhodnocení po skupinách & společný nelineární model:** skoky, rampy, Bodeho grafy (malý vs. velký sinus), PRBS, společný fit modelu (`τ`, `ωn`, `ζ`, `Vmax`, `Amax`, vůle, pásmo necitlivosti) s nejistotami (bootstrap) a porovnáním s 1. a 2. řádem.
* **Výstupy:** `actid_<osa>_result.json` (včetně doporučených parametrů pro firmware **Ariadna V2** a simulátor **LandSim_Light**), `actid_<osa>_timeseries.csv` a kompletní česká HTML zpráva `actid_<osa>_report.html`. Podrobný český návod viz [`docs/ACTID_VIDEO_MANUAL_CS.md`](docs/ACTID_VIDEO_MANUAL_CS.md).

---

## 🗂️ Struktura projektu
* `app.py` – Hlavní GUI aplikace (CustomTkinter + Drag & Drop + trvalé ukládání nastavení a presetů, včetně záložky **🚀 TVC / ACTID Analýza**).
* `voltino_theme.py` – Vzhled podle design systemu **VoltinoLabs**: barevné tokeny (tmavý podklad `#161826`, jantarový akcent `#f5a51c` jen jako linka a záře), typografie Inter, obrysová primární tlačítka a globální CustomTkinter téma. V komponentách se nepíší hex barvy – používají se konstanty `vl.*`, `vl.button(...)`, `vl.card(...)`, `vl.font(...)`.
* `fonts/` – Přibalený font Inter (Regular / Medium / SemiBold, licence SIL OFL 1.1 v `fonts/OFL.txt`); načítá se za běhu bez instalace do systému.
* `tools/actid_video/` – Samostatný i integrovaný analyzátor videa ACTID (`actid_video.py`, `actid_parser.py`, `plan_loader.py`, `led_sync.py`, `target_tracker.py`, `signal_analysis.py`, `model_fit.py`, `report.py`, `gui.py`, `synthetic.py`, `requirements.txt`).
* `docs/ACTID_VIDEO_MANUAL_CS.md` – Český návod (kap. 18.4) k vyhodnocení videa ACTID.
* `vision_engine.py` – Lokální Vision AI jádro pro `CapRL-Video-4B` a `Qwen3-VL` (přímý PyTorch/Transformers GPU backend i OpenAI Vision API server, FFmpeg extrakce snímků & detekce střihů, normalizace timestampů, multimodální spojení s audiem a exporty `.JSON` / `.MD` / `.SRT` / DaVinci `.EDL` + Master Index složky).
* `subtitle_processor.py` – Dedikované jádro pro zpracování titulků: anti-halucinační filtr, oprava BPE/interpunkce, lingvistické dělení bloků bez sirotků, `SequenceMatcher` zarovnání časů, slovník pojmů, SRT/VTT/ASS import/export a QA diagnostika.
* `reels_engine.py` – Dávková kontextová korektura přes Gemma 4 12B QAT s guardraily a diffem, šablony vzhledu, bezchybný `.ASS` generátor, živý náhled se Safe Zone a DaVinci Resolve ProRes 4444 / qtrle / NVENC / x264 renderer.
* `ai_engine.py` – Lokální Whisper přepis s hlasovou předúpravou, přesným ořezem, `initial_prompt`, uchováním jistoty slov a odolným Bionic Studio API klientem.
* `gguf_whisper_loader.py` – Offline GGUF ➔ CTranslate2 konvertor s oficiálními kalibrovanými alignment heads pro `whisper-large-v3-turbo` a automatickou opravou existující cache.
* `media_engine.py` – FFmpeg jádro s reálným ověřením NVENC, detekcí FPS a rotace videa, dynamickou detekcí GPU a bezpečným ukončováním procesů.
* `youtube_engine.py` – Modul pro stahování YouTube videí a audia (`MP4`, `MOV`, `MKV`, `MP3`, `AAC`, `WAV`) s NVENC/x264 fallbackem.
* `tests/` – Automatizovaná testovací sada (`pytest`) ověřující titulkovou pipeline, Vision AI engine i ACTID video analyzátor (`test_subtitle_pipeline.py`, `test_vision_engine.py`, `test_actid_video.py`; spuštění `make actidvideo`).
* `setup.bat`, `setup_vision_ai.bat` & `run.bat` – Jednoklikový instalátor základu (s přepínačem `--with-vision` včetně GPU PyTorch+Transformers pro `CapRL-Video-4B` / `Qwen3-VL`) a rychlý auto-update spouštěč pro Windows.
* `update_and_launch.py` – Auto-update spouštěč zástupce na Ploše (při každém kliknutí ověří a stáhne nejnovější `main` z GitHubu, při změně `requirements.txt` doinstaluje balíčky a otevře aplikaci).
* `create_shortcut.py` & `generate_icon.py` – Generátor ikony a auto-update zástupce na Plochu Windows.


