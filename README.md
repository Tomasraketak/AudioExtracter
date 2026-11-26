# 🎬 Bionic Media & Audio Studio (RTX 5060 Ti & Ryzen 9600 Edition)

Moderní, plně lokální desktopová aplikace s grafickým rozhraním (GUI) pro:
1. **Extrakci audia z videí** (`MP4`, `MOV`, `MKV`, `AVI`, `WEBM`, `FLV`, `WMV` ➔ `MP3`, `AAC`, `M4A`, `WAV`, `FLAC`, `OGG`, `OPUS`).
2. **Vzájemnou konverzi audio a video formátů** (`AAC ⇄ MP3 ⇄ WAV ⇄ FLAC` a `MP4 ⇄ MOV ⇄ MKV ⇄ WEBM ⇄ AVI` včetně bleskového *Stream Copy* režimu a GPU enkódování přes **NVIDIA NVENC**).
3. **Stahování YouTube videí a audia podle odkazu** přímo do formátů `MP4`, `MOV`, `MKV`, `MP3`, `AAC` nebo `WAV` s automatickým přidáním do fronty.
4. **Lokální AI přepis audia a videa (Speech-to-Text)** pomocí **Faster-Whisper** s přímým využitím tvého modelu v **Bionic Studiu** na **NVIDIA GeForce RTX 5060 Ti (16 GB VRAM)** a vícejádrovém procesoru **AMD Ryzen 9600**.
5. **Propojení s Bionic Studiem / LM Studiem** přes lokální API pro okamžité shrnutí přepisů, vytváření poznámek, akčních bodů a překladů.

---

## ⚡ Instalace a spuštění jedním příkazem (včetně zástupce na Ploše)

Otevřete **Příkazový řádek (CMD)** a vložte tento jediný příkaz:

```cmd
cd /d "c:\Projekty\AudioExtracter\AudioExtracter" && call setup.bat
```

### Co tento příkaz automaticky udělá?
1. Vytvoří izolované Python prostředí (`.venv`).
2. Nainstaluje veškeré potřebné knihovny, **přibalený FFmpeg engine** (nemusíte nic instalovat ručně do Windows) a **NVIDIA CUDA 12** knihovny pro vaši RTX 5060 Ti.
3. Vygeneruje ikonu aplikace (`app_icon.ico`) a **automaticky vytvoří zástupce `Bionic Media & Audio Studio` přímo na vaší Ploše**.
4. Rovnou spustí samotnou aplikaci.

> **Další spouštění:** Kdykoliv později už stačí poklepat na zástupce **Bionic Media & Audio Studio** na Ploše (nebo spustit soubor [`run.bat`](file:///c:/Projekty/AudioExtracter/AudioExtracter/run.bat)).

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

## 🗂️ Struktura projektu
* `app.py` – Hlavní GUI aplikace (CustomTkinter + Drag & Drop + trvalé ukládání nastavení a presetů).
* `subtitle_processor.py` – Dedikované jádro pro zpracování titulků: anti-halucinační filtr, oprava BPE/interpunkce, lingvistické dělení bloků bez sirotků, `SequenceMatcher` zarovnání časů, slovník pojmů, SRT/VTT/ASS import/export a QA diagnostika.
* `reels_engine.py` – Dávková kontextová korektura přes Gemma 4 12B QAT s guardraily a diffem, šablony vzhledu, bezchybný `.ASS` generátor, živý náhled se Safe Zone a DaVinci Resolve ProRes 4444 / qtrle / NVENC / x264 renderer.
* `ai_engine.py` – Lokální Whisper přepis s hlasovou předúpravou, přesným ořezem, `initial_prompt`, uchováním jistoty slov a odolným Bionic Studio API klientem.
* `gguf_whisper_loader.py` – Offline GGUF ➔ CTranslate2 konvertor s oficiálními kalibrovanými alignment heads pro `whisper-large-v3-turbo` a automatickou opravou existující cache.
* `media_engine.py` – FFmpeg jádro s reálným ověřením NVENC, detekcí FPS a rotace videa, dynamickou detekcí GPU a bezpečným ukončováním procesů.
* `youtube_engine.py` – Modul pro stahování YouTube videí a audia (`MP4`, `MOV`, `MKV`, `MP3`, `AAC`, `WAV`) s NVENC/x264 fallbackem.
* `tests/` – Automatizovaná testovací sada (`pytest`) ověřující časování, anti-halucinační filtr, zarovnání slov, Gemma guardraily, ASS/SRT/VTT generování i GGUF konfiguraci.
* `setup.bat` & `run.bat` – Jednoklikový instalátor prostředí a rychlý spouštěč pro Windows.
* `create_shortcut.py` & `generate_icon.py` – Generátor ikony a zástupce na Plochu Windows.

