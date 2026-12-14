### 18.4 Vyhodnocení videa (`actid_video`)

*(Sekce připravená k vložení do `Daidalos_Landing_Rocket_Code/USER_MANUAL.md` za kap. 18.3.)*

Program `tools/actid_video/actid_video.py` (dostupný také přímo v záložce **🚀 TVC / ACTID Analýza** v aplikaci `AudioExtracter`) ze záznamu kamery (24–100 fps) a souboru `.actid` spočítá skutečný pohyb TVC nebo klapky a vydá parametry pro firmware Ariadny V2 a simulátor `LandSim_Light`.

#### Instalace závislostí (Windows i Linux, Python 3.10+)

```bash
pip install -r tools/actid_video/requirements.txt
# Volitelně pro PyQt6 okno (jinak se použije vestavěné Tkinter okno):
pip install PyQt6
```

#### Postup spuštění

1. **První spuštění (označení LED a terčů):**
   ```bash
   python tools/actid_video/actid_video.py VIDEO.MP4 actid_X_20260601_120000.actid --setup
   ```
   V okně na prvním snímku klikněte na:
   - **RGB LED Masteru** (nebo použijte tlačítko **Auto-detekce LED**),
   - střed **pohyblivého terče** (křížení „X“ černobílých kvadrantů),
   - alespoň jeden **referenční terč** na pevném rámu (odečte otřesy stativu).

   Zvolte umístění terče (`nozzle` = tryska, `servo` = páka serva 2× trysky, `clamp` = klapka) a čas čtení rolling shutteru (`--readout-ms`, výchozí `4.5` ms pro Sony a6300 1080p100). Nastavení se uloží do `<video>_actid_setup.json` a při příštím běhu už není třeba klikat znovu.

2. **Opakované spuštění / volby příkazové řádky:**
   ```bash
   python tools/actid_video/actid_video.py VIDEO.MP4 RUN.actid [--out DIR] [--mount nozzle|servo|clamp] [--readout-ms 4.5] [--gui]
   ```

#### Kontrola před použitím výsledků (důležité!)

Než naměřeným číslům uvěříte, v konzoli nebo v 1. kapitole HTML zprávy vždy zkontrolujte:
- **Rezidua hodin (LED hrany):** všechny shodné hrany leží v pásmu `±½ snímku` bez systematického sklonu a intervalová chyba (P95 / LP pásmo) je **< 1 ms**. Skutečné FPS z LED se smí lišit od metadat kontejneru (typické v režimu Sony HFR/S&Q).
- **Matice záměn LED (8×8):** téměř čistě diagonální (> 95 % na vnitřních snímcích úseků). Pokud se pletou barvy, LED byla pravděpodobně přepálená do bíla.
- **Shoda trajektorie vs. natočení terče:** program porovnává úhel z kružnice/elipsy trajektorie s natočením kvadrantů samotného terče a vypíše varování, pokud se liší (např. šikmá kamera nebo uvolněný terč).

#### Výstupy (uložené do složky vedle videa nebo `--out`)

- `actid_<osa>_report.html` — přehledná česká zpráva s grafy: rezidua hodin a matice záměn LED, příkaz vs. skutečnost po skupinách, metriky skoků podle amplitudy, rampy a saturace rychlosti, Bodeho graf (malý vs. velký sinus), porovnání modelů a doporučené parametry.
- `actid_<osa>_result.json` — všechny parametry s nejistotami (bootstrap přes úseky) a jednotkami (`deg_nozzle`, `deg_servo`, `k`), blok **`ariadna_recommendations`** (`gim.servo_wn_rads`, `gim.lag_s`, `srv.tvc_us_per_deg`, `srv.tvc_*_trim_us`, `srv.clamp_*_us`, srovnání s `DG_CLAMP_RATE = 12,84 k/s`) a blok **`landsim_recommendations`** mapovaný přímo na pole `tvc_sim.py` v `LandSim_Light`.
- `actid_<osa>_timeseries.csv` — časové řady v čase Masteru (`t_master_s`, snímek, příkaz `u`/`phys`/`us`, barvy LED, změřený úhel, rychlost, zrychlení, výstup modelu, reziduum).

#### Automatické ověření bez skutečného videa (CI)

```bash
make actidvideo
# nebo přímo:
pytest tests/test_actid_video.py -v
```
Test vygeneruje syntetické video se známými parametry aktuátoru, rolling shutterem, rozmazáním, šumem, driftem hodin +0,1 %, nesouladem FPS kontejneru (25p/100p), přetečením `micros()` a ztracenými USB řádky, a ověří nalezení parametrů v toleranci (`τ ±1 ms`, `Vmax ±5 %`, `ωn ±10 %`, statické zesílení `±1 %`).
