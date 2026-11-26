import os
import sys
import json
import types
import struct
import tempfile
import threading
import pytest

# Přidat kořen repozitáře do sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import subtitle_processor as sp


# ==============================================================================
# 1. TESTY ČASOVÁNÍ & ZAOKROUHLOVÁNÍ (BEZ PŘETEČENÍ 1000 ms / 100 cs / 60 s)
# ==============================================================================

def test_timestamp_rounding_edge_cases():
    # Dříve 1.9996 produkovalo '00:00:01,1000' -> nyní přesně '00:00:02,000'
    assert sp.format_timestamp_srt(1.9996) == "00:00:02,000"
    assert sp.format_timestamp_vtt(1.9996) == "00:00:02.000"
    assert sp.format_timestamp_ass(1.996) == "0:00:02.00"
    assert sp.format_timestamp_mmss(59.996) == "01:00.00"
    assert sp.format_timestamp_mmss(3661.25) == "01:01:01.25"
    # Záporná hodnota musí být bezpečně oříznuta na 0
    assert sp.format_timestamp_srt(-1.5) == "00:00:00,000"
    assert sp.format_timestamp_ass(-0.2) == "0:00:00.00"


def test_parse_time_input_formats():
    assert sp.parse_time_input("01:25") == pytest.approx(85.0)
    assert sp.parse_time_input("00:01:25.5") == pytest.approx(85.5)
    assert sp.parse_time_input("00:01:25,500") == pytest.approx(85.5)
    assert sp.parse_time_input("42.75") == pytest.approx(42.75)
    assert sp.parse_time_input("Konec") is None
    assert sp.parse_time_input("") is None


# ==============================================================================
# 2. TESTY FILTRACE WHISPER HALUCINACÍ & OPRAVY BPE / INTERPUNKCE
# ==============================================================================

def test_hallucination_filtering_removes_phantoms_keeps_real_speech():
    segments = [
        {"start": 0.0, "end": 2.0, "text": "Titulky vytvořil JohnyX", "no_speech_prob": 0.1, "avg_logprob": -0.2},
        {"start": 2.0, "end": 4.0, "text": "[Hudba]", "no_speech_prob": 0.2, "avg_logprob": -0.3},
        {"start": 4.0, "end": 7.0, "text": "Dneska si ukážeme super workflow v DaVinci.", "no_speech_prob": 0.05, "avg_logprob": -0.15},
        # Reálný poděkovací závěr s vysokou jistotou NESMÍ být smazán!
        {"start": 7.0, "end": 9.0, "text": "Děkuji za zhlédnutí!", "no_speech_prob": 0.04, "avg_logprob": -0.18, "words": [{"word": "Děkuji", "start": 7.0, "end": 7.6, "prob": 0.96}]},
        # Fantomové poděkování v šumu (vysoké no_speech_prob) MUSÍ být smazáno!
        {"start": 10.0, "end": 12.0, "text": "Děkuji za zhlédnutí", "no_speech_prob": 0.72, "avg_logprob": -0.95},
        # Opakovací halucinační smyčka
        {"start": 12.0, "end": 16.0, "text": "a tak a tak a tak a tak a tak a tak", "no_speech_prob": 0.4, "avg_logprob": -0.5},
    ]
    cleaned, removed = sp.filter_hallucinated_segments(segments)
    assert removed == 4
    texts = [s["text"] for s in cleaned]
    assert texts == [
        "Dneska si ukážeme super workflow v DaVinci.",
        "Děkuji za zhlédnutí!",
    ]


def test_bpe_subword_and_punctuation_merging():
    segments = [
        {
            "start": 0.0,
            "end": 3.0,
            "text": "I don't know 100%, e-mail!",
            "words": [
                {"start": 0.0, "end": 0.2, "word": "I", "prob": 0.99},
                {"start": 0.2, "end": 0.5, "word": "don", "prob": 0.95},
                {"start": 0.5, "end": 0.65, "word": "'t", "prob": 0.90},
                {"start": 0.7, "end": 1.0, "word": "know", "prob": 0.98},
                {"start": 1.1, "end": 1.4, "word": "100", "prob": 0.92},
                {"start": 1.4, "end": 1.45, "word": "%", "prob": 0.91},
                {"start": 1.45, "end": 1.46, "word": ",", "prob": 0.99},
                {"start": 1.6, "end": 1.8, "word": "e-", "prob": 0.85},
                {"start": 1.82, "end": 2.1, "word": "mail", "prob": 0.88},
                {"start": 2.1, "end": 2.12, "word": "!", "prob": 0.99},
            ],
        }
    ]
    words = sp.normalize_whisper_words(segments)
    assert [w["word"] for w in words] == ["I", "don't", "know", "100%,", "e-mail!"]
    assert words[1]["start"] == pytest.approx(0.2)
    assert words[1]["end"] == pytest.approx(0.65)
    assert words[3]["end"] == pytest.approx(1.46)


# ==============================================================================
# 3. TESTY LINGVISTICKÉHO DĚLENÍ BEZ PŘEDLOŽEK-SIROTKŮ & ČASOVÉ HYGIENY
# ==============================================================================

def test_czech_orphan_preposition_avoidance():
    segments = [
        {
            "start": 0.0,
            "end": 3.0,
            "text": "Podíváme se na nejlepší nastavení videa",
            "words": [
                {"start": 0.0, "end": 0.45, "word": "Podíváme", "prob": 0.98},
                {"start": 0.46, "end": 0.65, "word": "se", "prob": 0.99},
                {"start": 0.66, "end": 0.80, "word": "na", "prob": 0.97},
                {"start": 0.82, "end": 1.40, "word": "nejlepší", "prob": 0.95},
                {"start": 1.42, "end": 2.10, "word": "nastavení", "prob": 0.94},
                {"start": 2.12, "end": 2.70, "word": "videa", "prob": 0.97},
            ],
        }
    ]
    chunks = sp.group_words_into_reels_chunks(segments, max_words_per_chunk=3)
    # Předložka 'na' nesmí zůstat viset na konci 1. bloku! Musí se přesunout na začátek 2. bloku.
    assert chunks[0]["text"] == "Podíváme se"
    assert chunks[1]["text"].startswith("na nejlepší")
    # Mikro-mezery mezi bloky (0.02 s) musí být plynule uzavřeny (žádné problikávání)
    assert chunks[0]["end"] == pytest.approx(chunks[1]["start"])


def test_numeric_unit_stays_together():
    segments = [
        {
            "start": 0.0,
            "end": 2.4,
            "text": "Nová karta RTX 5060 Ti jede rychle",
            "words": [
                {"start": 0.0, "end": 0.3, "word": "Nová", "prob": 0.99},
                {"start": 0.3, "end": 0.6, "word": "karta", "prob": 0.99},
                {"start": 0.6, "end": 0.9, "word": "RTX", "prob": 0.95},
                {"start": 0.9, "end": 1.2, "word": "5060", "prob": 0.94},
                {"start": 1.2, "end": 1.45, "word": "Ti", "prob": 0.92},
                {"start": 1.5, "end": 1.9, "word": "jede", "prob": 0.98},
                {"start": 1.9, "end": 2.3, "word": "rychle", "prob": 0.98},
            ],
        }
    ]
    chunks = sp.group_words_into_reels_chunks(segments, max_words_per_chunk=3)
    joined_all = [c["text"] for c in chunks]
    # '5060 Ti' by mělo zůstat spolu v jednom titulku
    assert any("5060 Ti" in txt for txt in joined_all)


# ==============================================================================
# 4. TESTY SequenceMatcher ZAROVNÁNÍ WORD-TIMESTAMPS & EDITOR PARSERU
# ==============================================================================

def test_sequence_matcher_preserves_word_timestamps_when_merging_words():
    # Whisper rozdělil 'DaVinci' na 2 slova ('da' + 'vinči'), Gemma je sloučila na 1 slovo ('DaVinci')
    orig_chunk = {
        "start": 1.0,
        "end": 3.5,
        "text": "da vinči rezolv je super",
        "words": [
            {"start": 1.00, "end": 1.30, "word": "da", "prob": 0.45},
            {"start": 1.30, "end": 1.70, "word": "vinči", "prob": 0.40},
            {"start": 1.75, "end": 2.20, "word": "rezolv", "prob": 0.55},
            {"start": 2.40, "end": 2.65, "word": "je", "prob": 0.99},
            {"start": 2.70, "end": 3.50, "word": "super", "prob": 0.99},
        ],
    }
    updated = sp.update_chunk_words_from_edited_text(orig_chunk, "DaVinci Resolve je super")
    words = updated["words"]
    assert [w["word"] for w in words] == ["DaVinci", "Resolve", "je", "super"]
    # Nezměněná slova 'je' a 'super' MUSÍ zachovat svá původní přesná Whisper časování!
    assert words[2]["start"] == pytest.approx(2.40)
    assert words[2]["end"] == pytest.approx(2.65)
    assert words[3]["start"] == pytest.approx(2.70)
    assert words[3]["end"] == pytest.approx(3.50)
    # Sloučená oblast 'DaVinci Resolve' leží přesně v původním okně [1.00, 2.20]!
    assert words[0]["start"] == pytest.approx(1.00)
    assert words[1]["end"] == pytest.approx(2.20)


def test_editor_parser_survives_deleted_line_without_corrupting_subsequent_timestamps():
    existing = [
        {"start": 0.0, "end": 1.0, "text": "První řádek", "words": [{"start": 0.0, "end": 0.4, "word": "První", "prob": 1.0}, {"start": 0.4, "end": 1.0, "word": "řádek", "prob": 1.0}]},
        {"start": 1.0, "end": 2.0, "text": "Druhý smazaný", "words": [{"start": 1.0, "end": 1.5, "word": "Druhý", "prob": 1.0}, {"start": 1.5, "end": 2.0, "word": "smazaný", "prob": 1.0}]},
        {"start": 2.0, "end": 4.0, "text": "Třetí zachovaný", "words": [{"start": 2.0, "end": 2.3, "word": "Třetí", "prob": 1.0}, {"start": 2.3, "end": 4.0, "word": "zachovaný", "prob": 1.0}]},
    ]
    # Uživatel smazal 2. řádek a upravil text 3. řádku
    editor_text = "[00:00.00 -> 00:01.00] První řádek\n[00:02.00 -> 00:04.00] Třetí zachovaný!"
    parsed = sp.parse_chunks_from_editor(editor_text, existing)
    assert len(parsed) == 2
    # 2. parsovaný blok musí převzít word timestamps z 3. původního bloku (2.0..2.3, 2.3..4.0), NE z 2.!
    assert parsed[1]["words"][0]["start"] == pytest.approx(2.0)
    assert parsed[1]["words"][0]["end"] == pytest.approx(2.3)
    assert parsed[1]["words"][1]["start"] == pytest.approx(2.3)
    assert parsed[1]["words"][1]["end"] == pytest.approx(4.0)


# ==============================================================================
# 5. TESTY SLOVNÍKU (GLOSSARY), INITIAL PROMPTU, IMPORTU & QA
# ==============================================================================

def test_glossary_parsing_prompt_and_deterministic_replacement():
    gloss = "RTX 5060 Ti, Bionic Studio\nda vinči rezolv -> DaVinci Resolve\nsetap = setup"
    terms, repls = sp.parse_glossary(gloss)
    assert "RTX 5060 Ti" in terms
    assert "DaVinci Resolve" in terms
    assert "setup" in terms
    assert ("da vinči rezolv", "DaVinci Resolve") in repls

    prompt = sp.build_whisper_initial_prompt(
        hint_text="Návod na střih Reels",
        glossary_text=gloss,
        language_code="cs",
    )
    assert "DaVinci Resolve" in prompt
    assert "Návod na střih Reels" in prompt
    assert len(prompt) <= 480

    chunks = [{"start": 0.0, "end": 2.0, "text": "Můj setap v da vinči rezolv", "words": []}]
    updated, count = sp.apply_glossary_to_chunks(chunks, gloss)
    assert count == 1
    assert updated[0]["text"] == "Můj setup v DaVinci Resolve"


def test_import_srt_vtt_and_ass_roundtrip(tmp_path):
    srt_file = tmp_path / "sample.srt"
    srt_file.write_text(
        "1\n00:00:01,000 --> 00:00:02,500\nAhoj všichni!\n\n"
        "2\n00:00:02,600 --> 00:00:04,200\nTohle je test titulků.\n",
        encoding="utf-8",
    )
    chunks = sp.import_subtitles_file(str(srt_file))
    assert len(chunks) == 2
    assert chunks[0]["text"] == "Ahoj všichni!"
    assert chunks[0]["start"] == pytest.approx(1.0)
    assert len(chunks[0]["words"]) == 2

    # VTT import
    vtt_file = tmp_path / "sample.vtt"
    vtt_file.write_text(sp.chunks_to_vtt(chunks), encoding="utf-8")
    vtt_chunks = sp.import_subtitles_file(str(vtt_file))
    assert len(vtt_chunks) == 2
    assert vtt_chunks[1]["text"] == "Tohle je test titulků."


def test_quality_inspector_flags_uncertain_and_overlaps():
    chunks = [
        {
            "start": 0.0,
            "end": 1.5,
            "text": "Dneska zkusíme setap",
            "words": [
                {"start": 0.0, "end": 0.5, "word": "Dneska", "prob": 0.99},
                {"start": 0.5, "end": 1.0, "word": "zkusíme", "prob": 0.95},
                {"start": 1.0, "end": 1.5, "word": "setap", "prob": 0.42},
            ],
        },
        {
            "start": 1.2,  # úmyslný překryv
            "end": 1.35,  # extrémně krátké
            "text": "super rychlý blikající titulek",
            "words": [{"start": 1.2, "end": 1.35, "word": "super", "prob": 0.9}],
        },
    ]
    qa = sp.analyze_subtitle_quality(chunks)
    assert qa["overlap_count"] == 1
    assert len(qa["low_confidence_chunks"]) == 1
    assert qa["low_confidence_chunks"][0]["words"] == ["setap"]
    assert len(qa["too_fast_chunks"]) == 1
    assert qa["score"] < 80


# ==============================================================================
# 6. TESTY DÁVKOVÉ GEMMA 4 KOREKTURY S GUARDRAILY & ASS GENERÁTORU
# ==============================================================================

class _MockBionicClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def check_connection(self):
        return True, "Připojeno (google/gemma-4-12b-qat)", ["google/gemma-4-12b-qat"]

    def choose_model(self, llm_models, preferred_model=None, prefer_gemma=False):
        return "google/gemma-4-12b-qat"

    def chat_completion(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        reply = self.responses.pop(0) if self.responses else ""
        return True, reply, "google/gemma-4-12b-qat"


def test_gemma_batched_correction_with_confidence_hints_and_guardrails():
    import reels_engine as re_eng

    # 55 bloků -> rozdělit do 2 dávek (batch_size=30)
    chunks = []
    for i in range(55):
        t0 = i * 1.0
        t1 = t0 + 0.95
        word = "setap" if i == 1 else f"slovo{i}"
        prob = 0.40 if i == 1 else 0.99
        chunks.append({
            "start": t0,
            "end": t1,
            "text": f"test {word}",
            "words": [
                {"start": t0, "end": t0 + 0.4, "word": "test", "prob": 0.99},
                {"start": t0 + 0.4, "end": t1, "word": word, "prob": prob},
            ],
        })

    # Dávka 1: opraví [2] na 'test setup' (s markdown ** a echo tagem, které se musí vyčistit!),
    # a u [3] zkusí halucinovat 12 slov -> guardrail MUSÍ [3] zablokovat!
    batch1_lines = []
    for k in range(1, 31):
        if k == 2:
            batch1_lines.append("[2] test **setup** <<nejisté: setap>>")
        elif k == 3:
            batch1_lines.append("[3] tohle je úplně šílená dlouhá halucinace modelu která vůbec nedává smysl ani časově")
        else:
            batch1_lines.append(f"[{k}] {chunks[k-1]['text']}")

    batch2_lines = [f"[{k}] {chunks[k-1]['text']}" for k in range(31, 56)]
    mock_client = _MockBionicClient(["\n".join(batch1_lines), "\n".join(batch2_lines)])

    diffs = []
    ok, corrected, msg = re_eng.correct_chunks_with_gemma(
        chunks=chunks,
        bionic_client=mock_client,
        custom_hint="PC setup video",
        glossary_text="setup, DaVinci Resolve",
        batch_size=30,
        context_window=4,
        changes_out=diffs,
    )

    assert ok is True
    assert len(mock_client.calls) == 2
    # Zkontrolovat, že teplota je nízká a deterministická
    assert mock_client.calls[0][1]["temperature"] <= 0.2
    # Zkontrolovat, že 1. dávka obsahovala nápovědu nejistého slova pro [2]
    assert "<<nejisté: setap>>" in mock_client.calls[0][0][1]["content"]
    # Zkontrolovat, že 2. dávka obsahovala okolní kontext z konce 1. dávky
    assert "OKOLNÍ KONTEXT PŘED" in mock_client.calls[1][0][1]["content"]
    # [2] opraveno bez markdownu i bez tagu
    assert corrected[1]["text"] == "test setup"
    # [3] ochráněno guardrailem -> zůstal původní text!
    assert corrected[2]["text"] == "test slovo2"
    assert "ochrana zablokovala 1" in msg
    assert len(diffs) == 1
    assert diffs[0]["before"] == "test setap"
    assert diffs[0]["after"] == "test setup"


def test_ass_generation_no_overlaps_no_pop_conflict_and_box_style():
    import reels_engine as re_eng

    chunks = [
        {
            "start": 0.5,
            "end": 2.0,
            "text": "Tohle je bomba!",
            "words": [
                {"start": 0.5, "end": 0.9, "word": "Tohle", "prob": 0.99},
                {"start": 0.9, "end": 1.2, "word": "je", "prob": 0.99},
                {"start": 1.2, "end": 2.0, "word": "bomba!", "prob": 0.99},
            ],
        }
    ]
    style = re_eng.ReelsSubtitleStyle(
        karaoke_mode=re_eng.KARAOKE_MODE_COLOR_POP,
        pop_animation=True,
        box_background=True,
    )
    ass = re_eng.generate_ass_subtitle_content(chunks, style)
    # BorderStyle=3 a poloprůhledný OutlineColour (&H46000000) pro box
    assert ",3," in ass
    assert "&H46000000" in ass
    dialogue_lines = [ln for ln in ass.splitlines() if ln.startswith("Dialogue:")]
    assert len(dialogue_lines) == 3
    # První slovo nesmí mít kolizi \t(...\fscx100) + \fscx106
    assert r"\fscx106" not in dialogue_lines[0]
    assert r"\fscx106" in dialogue_lines[1]
    # Časování všech Dialogue řádků musí být striktně monotonní bez překryvů
    prev_end = 0.0
    for dl in dialogue_lines:
        parts = dl.split(",", 9)
        s = sp.parse_time_input(parts[1])
        e = sp.parse_time_input(parts[2])
        assert e > s
        assert s >= prev_end - 1e-6
        prev_end = e


def test_preview_image_renders_cross_platform():
    import reels_engine as re_eng

    style = re_eng.ReelsSubtitleStyle(safe_zone_guides=True, box_background=True)
    img = re_eng.render_style_preview_image(style, sample_text="DaVinci Resolve workflow je super", preview_size=(360, 140))
    assert img.size == (360, 140)
    assert img.mode == "RGBA"


# ==============================================================================
# 7. TESTY GGUF CONFIG AUTO-PATCHINGU & ACCURATE SEEKING
# ==============================================================================

def test_gguf_ct2_config_auto_patches_old_40_head_cache(tmp_path):
    import gguf_whisper_loader as gwl

    # Simulovat starý config.json se 40 neoptimálními alignment_heads a prázdným suppress_ids
    old_heads = [[l, h] for l in (2, 3) for h in range(20)]
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({
        "alignment_heads": old_heads,
        "suppress_ids": [],
        "suppress_ids_begin": [],
    }), encoding="utf-8")

    patched = gwl.patch_ct2_config_if_needed(str(tmp_path))
    assert patched is True

    new_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert new_cfg["alignment_heads"] == [[2, 4], [2, 11], [3, 3], [3, 6], [3, 11], [3, 14]]
    assert len(new_cfg["suppress_ids"]) == 88
    assert new_cfg["suppress_ids_begin"] == [220, 50257]

    # Opakované zavolání už nic nemění
    assert gwl.patch_ct2_config_if_needed(str(tmp_path)) is False


def test_build_accurate_seek_args():
    import media_engine as me

    # Video soubory používají -accurate_seek -ss před -i (nulový posun u transkódování i -vf ass=)
    pre, post = me.build_accurate_seek_args("clip.mp4", trim_start_sec=15.5, trim_end_sec=40.0)
    assert pre == ["-accurate_seek", "-ss", "15.500"]
    assert post == ["-t", "24.500"]

    # Čisté audio (např. VBR MP3) při audio extrakci používá sample-accurate -ss za -i
    pre_a, post_a = me.build_accurate_seek_args("podcast.mp3", trim_start_sec=12.25, trim_end_sec=30.0)
    assert pre_a == []
    assert post_a == ["-ss", "12.250", "-t", "17.750"]

    # Při burn-in s ASS filtrem (for_subtitle_filter=True) nesmí být -ss v post_args ani pro audio!
    pre_s, post_s = me.build_accurate_seek_args(
        "podcast.mp3", trim_start_sec=12.25, trim_end_sec=30.0, for_subtitle_filter=True
    )
    assert pre_s == ["-accurate_seek", "-ss", "12.250"]
    assert post_s == ["-t", "17.750"]


# ==============================================================================
# 8. TESTY AI ENGINE, BIONIC STUDIO CLIENTA, KARAOKE REŽIMŮ & MEDIA ENGINE
# ==============================================================================

def test_ai_engine_transcription_result_and_whisper_kwargs():
    import ai_engine as ae

    res = ae.TranscriptionResult(
        segments=[
            {"start": 0.0, "end": 1.9996, "text": "První věta."},
            {"start": 2.0, "end": 2.5, "text": "   "},  # prázdný segment musí být přeskočen
            {"start": 2.6, "end": 4.2, "text": "Druhá věta."},
        ],
        detected_language="cs",
        duration=4.2,
        filtered_hallucinations=2,
    )
    srt = res.to_srt()
    assert "1\n00:00:00,000 --> 00:00:02,000\nPrvní věta." in srt
    assert "2\n00:00:02,600 --> 00:00:04,200\nDruhá věta." in srt
    assert "3\n" not in srt

    vtt = res.to_vtt()
    assert vtt.startswith("WEBVTT")
    assert "00:00:00.000 --> 00:00:02.000" in vtt

    transcriber = ae.WhisperTranscriber(cache_dir=tempfile.gettempdir())
    kw = transcriber._build_transcribe_kwargs(
        lang_code="cs",
        word_timestamps=True,
        initial_prompt="Téma: DaVinci Resolve",
        anti_hallucination=True,
        beam_size=5,
    )
    assert kw["condition_on_previous_text"] is False
    assert kw["hallucination_silence_threshold"] == pytest.approx(2.0)
    assert kw["initial_prompt"] == "Téma: DaVinci Resolve"
    assert kw["vad_filter"] is True

    # Ověřit filtrování nepodporovaných parametrů pro starší verze faster-whisper
    def _dummy_old_transcribe(audio, language=None, beam_size=5):
        pass

    filtered = ae._filter_supported_kwargs(_dummy_old_transcribe, kw)
    assert set(filtered.keys()) == {"language", "beam_size"}


def test_bionic_client_model_selection_reply_cleaning_and_400_fallback(monkeypatch):
    import ai_engine as ae

    client = ae.BionicStudioClient(base_url="http://localhost:1235/v1")

    # Odstranění <think> / <thought> bloků
    raw = "<think>interní úvaha modelu</think>\n[1] Opravený text"
    assert client.clean_llm_reply(raw) == "[1] Opravený text"

    # Filtrování non-LLM modelů a preference Gemmy
    all_models = ["whisper-large-v3-turbo", "text-embedding-nomic", "qwen2.5-14b", "google/gemma-4-12b-qat"]
    llms = client._filter_llm_models(all_models)
    assert llms == ["qwen2.5-14b", "google/gemma-4-12b-qat"]
    assert client.choose_model(llms, prefer_gemma=True) == "google/gemma-4-12b-qat"
    assert client.choose_model(llms, preferred_model="qwen2.5-14b", prefer_gemma=True) == "qwen2.5-14b"

    # Simulace HTTP 400 na nestandardní payload a úspěšného retry se standardním payloadem
    post_payloads = []

    class _Resp:
        def __init__(self, status_code, payload_dict=None, text=""):
            self.status_code = status_code
            self._payload = payload_dict or {}
            self.text = text

        def json(self):
            return self._payload

    class _FakeRequests:
        @staticmethod
        def get(url, headers=None, timeout=3):
            return _Resp(200, {"data": [{"id": "google/gemma-4-12b-qat"}]})

        @staticmethod
        def post(url, json=None, headers=None, timeout=180):
            post_payloads.append(json)
            if "chat_template_kwargs" in (json or {}):
                return _Resp(400, text="unknown field chat_template_kwargs")
            return _Resp(200, {"choices": [{"message": {"content": "<thought>ok</thought>Hotový výstup"}}]})

    monkeypatch.setattr(ae, "requests", _FakeRequests)
    ok, reply, used_model = client.chat_completion(
        messages=[{"role": "user", "content": "Test"}],
        prefer_gemma=True,
    )
    assert ok is True
    assert reply == "Hotový výstup"
    assert used_model == "google/gemma-4-12b-qat"
    assert len(post_payloads) == 2
    assert "chat_template_kwargs" in post_payloads[0]
    assert "chat_template_kwargs" not in post_payloads[1]


def test_ass_all_karaoke_modes_balanced_wrap_and_roundtrip(tmp_path):
    import reels_engine as re_eng

    chunks = [
        {
            "start": 0.5,
            "end": 2.5,
            "text": "Tohle je dlouhý ukázkový titulek pro test zalomení",
            "words": [
                {"start": 0.5, "end": 0.8, "word": "Tohle", "prob": 0.99},
                {"start": 0.8, "end": 1.0, "word": "je", "prob": 0.99},
                {"start": 1.0, "end": 1.3, "word": "dlouhý", "prob": 0.99},
                {"start": 1.3, "end": 1.6, "word": "ukázkový", "prob": 0.99},
                {"start": 1.6, "end": 1.9, "word": "titulek", "prob": 0.99},
                {"start": 1.9, "end": 2.1, "word": "pro", "prob": 0.99},
                {"start": 2.1, "end": 2.3, "word": "test", "prob": 0.99},
                {"start": 2.3, "end": 2.5, "word": "zalomení", "prob": 0.99},
            ],
        }
    ]

    # 1. KARAOKE_MODE_COLOR: žádný \fscx106, musí mít vyvážené \N zalomení
    st_color = re_eng.ReelsSubtitleStyle(karaoke_mode=re_eng.KARAOKE_MODE_COLOR, font_size=76, play_res_x=1080)
    ass_color = re_eng.generate_ass_subtitle_content(chunks, st_color)
    assert r"\fscx106" not in ass_color
    assert r"\N" in ass_color

    # Ověřit roundtrip importu karaoke .ASS (8 sub-řádků se musí sloučit zpět do 1 bloku!)
    ass_path = tmp_path / "karaoke.ass"
    ass_path.write_text(ass_color, encoding="utf-8")
    imported = sp.import_subtitles_file(str(ass_path))
    assert len(imported) == 1
    assert imported[0]["text"].lower() == "tohle je dlouhý ukázkový titulek pro test zalomení"

    # 2. KARAOKE_MODE_WORD_BUILD: postupné odkrývání slov (1. řádek má 1 slovo, poslední má všech 8)
    st_build = re_eng.ReelsSubtitleStyle(karaoke_mode=re_eng.KARAOKE_MODE_WORD_BUILD, uppercase=False)
    ass_build = re_eng.generate_ass_subtitle_content(chunks, st_build)
    build_lines = [ln for ln in ass_build.splitlines() if ln.startswith("Dialogue:")]
    assert len(build_lines) == 8
    assert "dlouhý" not in build_lines[0]
    assert "zalomení" in build_lines[-1]

    # 3. KARAOKE_MODE_NONE: přesně 1 Dialogue řádek pro celý blok
    st_none = re_eng.ReelsSubtitleStyle(karaoke_mode=re_eng.KARAOKE_MODE_NONE, uppercase=False)
    ass_none = re_eng.generate_ass_subtitle_content(chunks, st_none)
    none_lines = [ln for ln in ass_none.splitlines() if ln.startswith("Dialogue:")]
    assert len(none_lines) == 1


def test_shift_timing_and_search_replace_preserve_words():
    chunks = [
        {
            "start": 0.1,
            "end": 1.5,
            "text": "Můj da vinči projekt",
            "words": [
                {"start": 0.1, "end": 0.4, "word": "Můj", "prob": 0.99},
                {"start": 0.4, "end": 0.7, "word": "da", "prob": 0.5},
                {"start": 0.7, "end": 1.0, "word": "vinči", "prob": 0.5},
                {"start": 1.0, "end": 1.5, "word": "projekt", "prob": 0.98},
            ],
        }
    ]
    # Negativní posun musí oříznout na >= 0.0
    shifted = sp.shift_chunks_timing(chunks, -0.25)
    assert shifted[0]["start"] == pytest.approx(0.0)
    assert shifted[0]["end"] == pytest.approx(1.25)

    # Hromadné hledání/nahrazení musí zachovat čas slova 'projekt'
    replaced, cnt = sp.search_and_replace_chunks(chunks, "da vinči", "DaVinci")
    assert cnt == 1
    assert replaced[0]["text"] == "Můj DaVinci projekt"
    assert replaced[0]["words"][-1]["start"] == pytest.approx(1.0)
    assert replaced[0]["words"][-1]["end"] == pytest.approx(1.5)


def test_media_engine_video_command_hevc_nvenc_and_cpu_fallback(monkeypatch):
    import media_engine as me

    cmd_hevc = me.build_video_command(
        "in.mp4",
        "out.mov",
        "mov",
        mode="GPU: NVIDIA NVENC HEVC / H.265 (RTX 5060 Ti)",
        nvenc_available=True,
    )
    assert "hevc_nvenc" in cmd_hevc
    assert "-pix_fmt" in cmd_hevc

    # Bez NVENC musí automaticky spadnout na CPU libx264
    cmd_fb = me.build_video_command(
        "in.mp4",
        "out.mp4",
        "mp4",
        mode="GPU: NVIDIA NVENC H.264 (RTX 5060 Ti)",
        nvenc_available=False,
    )
    assert "libx264" in cmd_fb
    assert "h264_nvenc" not in cmd_fb

    # Test detekce rotace (vertikální video z telefonu 1920x1080 s rotací -90° -> 1080x1920 @ 59.94 fps)
    fake_stderr = (
        "  Duration: 00:00:42.50, start: 0.000000, bitrate: 12000 kb/s\n"
        "  Stream #0:0(und): Video: h264 (High), yuv420p, 1920x1080, 11800 kb/s, 59.94 fps, 60 tbr\n"
        "    Side data:\n"
        "      displaymatrix: rotation of -90.00 degrees\n"
        "  Stream #0:1(und): Audio: aac (LC), 48000 Hz, stereo, fltp, 192 kb/s\n"
    )

    class _FakeProc:
        returncode = 1
        stderr = fake_stderr
        stdout = ""

    monkeypatch.setattr(me.subprocess, "run", lambda *a, **kw: _FakeProc())
    info = me.probe_media_info("iphone_clip.mov")
    assert info["has_video"] is True
    assert info["has_audio"] is True
    assert info["rotation"] == 90
    assert info["width"] == 1080
    assert info["height"] == 1920
    assert info["fps"] == pytest.approx(59.94)
    assert info["duration_sec"] == pytest.approx(42.5)

