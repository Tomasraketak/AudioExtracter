import os
import sys
import json
from PIL import Image
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import vision_engine as ve


def test_parse_timestamped_events_structured_and_inline_caprl():
    # 1. Strukturovaný AI Editing výstup v češtině + <think> tag k odstranění
    raw_ai_edit = (
        "<think>analyzuji snímky...</think>\n"
        "[00:00 - 00:05] Detail rukou otevírajících krabici s RTX 5060 Ti. | Záběr: detail, statická | Objekty: krabice, grafická karta | OCR: RTX 5060 Ti\n"
        "[00:05 - 00:12] Mluvčí v černé mikině zvedá kartu do kamery a usmívá se. | Záběr: polocelok | Objekty: mluvčí, GPU | OCR: nic\n"
    )
    events = ve.parse_timestamped_visual_events(raw_ai_edit, window_start_sec=0.0, window_end_sec=15.0, total_duration_sec=15.0)
    assert len(events) == 2
    assert events[0]["start_sec"] == pytest.approx(0.0)
    assert events[0]["end_sec"] == pytest.approx(5.0)
    assert events[0]["shot"] == "detail, statická"
    assert events[0]["objects"] == ["krabice", "grafická karta"]
    assert events[0]["ocr"] == "RTX 5060 Ti"
    assert events[1]["ocr"] == ""

    # 2. Oficiální inline formát z internlm/CapRL-Video-4B (více tagů v jednom odstavci + bodový [00:06])
    raw_caprl = (
        "[00:00 - 00:05] A man wearing a red jacket stands by a window. "
        "[00:06] He suddenly turns around and "
        "[00:08 - 00:12] walks quickly towards a wooden desk."
    )
    cap_events = ve.parse_timestamped_visual_events(raw_caprl, window_start_sec=0.0, window_end_sec=12.0, total_duration_sec=12.0)
    assert len(cap_events) == 3
    assert cap_events[0]["start_sec"] == pytest.approx(0.0)
    assert cap_events[0]["end_sec"] == pytest.approx(5.0)
    assert cap_events[1]["start_sec"] == pytest.approx(6.0)
    assert cap_events[1]["end_sec"] == pytest.approx(8.0)  # dovozeno ze začátku další události
    assert "turns around" in cap_events[1]["description"]
    assert cap_events[2]["start_sec"] == pytest.approx(8.0)
    assert cap_events[2]["end_sec"] == pytest.approx(12.0)


def test_parse_timestamped_events_auto_offsets_local_window_timestamps():
    # Okno začíná v 01:00 (60s), ale model vypsal lokální časy [00:00 - 00:15] a [00:15 - 00:40]
    raw_local = (
        "[00:00 - 00:15] Záběr na monitor s DaVinci Resolve.\n"
        "[00:15 - 00:40] Střihač přetahuje klip na časovou osu.\n"
    )
    ev_shifted = ve.parse_timestamped_visual_events(
        raw_local, window_start_sec=60.0, window_end_sec=105.0, total_duration_sec=120.0
    )
    assert len(ev_shifted) == 2
    assert ev_shifted[0]["start_sec"] == pytest.approx(60.0)
    assert ev_shifted[0]["end_sec"] == pytest.approx(75.0)
    assert ev_shifted[0]["start_tc"] == "01:00"
    assert ev_shifted[1]["end_sec"] == pytest.approx(100.0)

    # Pokud model už vrátil globální časy [01:00 - 01:20], NESMÍ se posunout dvakrát!
    raw_global = "[01:00 - 01:20] Globálně správně časovaný záběr."
    ev_global = ve.parse_timestamped_visual_events(
        raw_global, window_start_sec=60.0, window_end_sec=105.0, total_duration_sec=120.0
    )
    assert ev_global[0]["start_sec"] == pytest.approx(60.0)
    assert ev_global[0]["end_sec"] == pytest.approx(80.0)


def test_compute_analysis_windows_and_deduplication():
    # Krátké video do 1.15 * 45s -> 1 celistvé okno
    assert ve.compute_analysis_windows(50.0, window_sec=45.0) == [(0.0, 50.0)]

    # Dlouhé video 130s -> více oken s plynulým překryvem a bez 1s ocásku
    wins = ve.compute_analysis_windows(130.0, window_sec=45.0, overlap_sec=2.0)
    assert len(wins) == 3
    assert wins[0][0] == 0.0
    assert wins[-1][1] == 130.0

    # Deduplikace shodné události z překryvu oken
    dup_events = [
        {"start_sec": 43.0, "end_sec": 45.0, "start_tc": "00:43", "end_tc": "00:45", "description": "Stejný záběr."},
        {"start_sec": 43.5, "end_sec": 45.5, "start_tc": "00:44", "end_tc": "00:46", "description": "Stejný záběr."},
        {"start_sec": 46.0, "end_sec": 50.0, "start_tc": "00:46", "end_tc": "00:50", "description": "Nový záběr."},
    ]
    deduped = ve.deduplicate_window_events(dup_events)
    assert len(deduped) == 2


def test_merge_visual_and_audio_timeline():
    visual = [
        {"start_sec": 0.0, "end_sec": 5.0, "start_tc": "00:00", "end_tc": "00:05", "description": "Úvodní záběr studia"},
        {"start_sec": 6.0, "end_sec": 10.0, "start_tc": "00:06", "end_tc": "00:10", "description": "Detail na kameru"},
    ]
    audio = [
        {"start": 1.2, "end": 4.5, "text": "Čau lidi, dneska si ukážeme nový setup."},
        {"start": 6.0, "end": 9.0, "text": "Tady vidíte detail objektivu."},
    ]
    merged = ve.merge_visual_and_audio_timeline(visual, audio)
    assert [m["type"] for m in merged] == ["visual", "audio", "visual", "audio"]
    assert merged[1]["text"].startswith("Čau lidi")


def test_exports_markdown_srt_json_davinci_edl_and_master_index(tmp_path):
    sample_res = {
        "file_name": "broll_01.mp4",
        "file_path": str(tmp_path / "broll_01.mp4"),
        "duration_sec": 12.5,
        "duration_tc": "00:12",
        "width": 1920,
        "height": 1080,
        "fps": 30.0,
        "backend": ve.BACKEND_HF_LOCAL,
        "model": "internlm/CapRL-Video-4B",
        "scene_cuts": [4.5, 9.2],
        "events": [
            {
                "start_sec": 0.0,
                "end_sec": 4.5,
                "start_tc": "00:00",
                "end_tc": "00:04",
                "description": "Široký záběr na pracovní stůl s PC.",
                "shot": "celek, pomalý pan",
                "objects": ["PC", "monitor", "klávesnice"],
                "ocr": "BIONIC",
            },
            {
                "start_sec": 4.5,
                "end_sec": 12.5,
                "start_tc": "00:04",
                "end_tc": "00:12",
                "description": "Detail na stisknutí tlačítka exportu.",
                "shot": "detail",
                "objects": ["myš"],
                "ocr": "",
            },
        ],
        "audio_transcript": [{"start": 1.0, "end": 4.0, "text": "Takhle vypadá můj stůl."}],
    }

    saved = ve.save_video_visual_log(sample_res, output_dir=str(tmp_path))
    assert set(saved.keys()) == {"json", "md", "srt", "edl"}
    for p in saved.values():
        assert os.path.isfile(p)

    md_txt = open(saved["md"], "r", encoding="utf-8").read()
    assert "# 🎬 Visual Edit Log: broll_01.mp4" in md_txt
    assert "OCR: „BIONIC“" in md_txt
    assert "👁️ OBRAZ" in md_txt and "🎙️ ŘEČ" in md_txt

    srt_txt = open(saved["srt"], "r", encoding="utf-8").read()
    assert "1\n00:00:00,000 --> 00:00:04,500\nŠiroký záběr" in srt_txt

    edl_txt = open(saved["edl"], "r", encoding="utf-8").read()
    assert "TITLE: broll_01_VISUAL_MARKERS" in edl_txt
    assert "00:00:04:15" in edl_txt  # 4.5s @ 30fps = 00:00:04:15
    assert "|C:ResolveColorBlue |M:" in edl_txt

    master = ve.save_batch_master_index([sample_res], str(tmp_path))
    master_data = json.loads(open(master["json"], "r", encoding="utf-8").read())
    assert master_data["video_count"] == 1
    assert master_data["total_events"] == 2
    assert os.path.isfile(master["md"])


def test_collect_videos_from_folder_recursive_and_flat(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    (tmp_path / "audio.mp3").write_bytes(b"")
    sub = tmp_path / "day2"
    sub.mkdir()
    (sub / "b.MOV").write_bytes(b"")

    flat = ve.collect_videos_from_folder(str(tmp_path), recursive=False)
    rec = ve.collect_videos_from_folder(str(tmp_path), recursive=True)
    assert len(flat) == 1 and flat[0].endswith("a.mp4")
    assert len(rec) == 2 and any(p.endswith("b.MOV") for p in rec)


def test_detect_scene_cuts_parsing(monkeypatch):
    fake_stderr = (
        "[Parsed_showinfo_1] n:0 pts:100 pts_time:0.10 pos:100\n"
        "[Parsed_showinfo_1] n:1 pts:200 pts_time:3.45 pos:200\n"
        "[Parsed_showinfo_1] n:2 pts:210 pts_time:3.70 pos:210\n"  # příliš blízko 3.45 -> ignorovat
        "[Parsed_showinfo_1] n:3 pts:500 pts_time:9.12 pos:500\n"
    )

    class _Proc:
        returncode = 0
        stderr = fake_stderr
        stdout = ""

    monkeypatch.setattr(ve.subprocess, "run", lambda *a, **kw: _Proc())
    cuts = ve.detect_scene_cuts("fake.mp4", min_gap_sec=0.8)
    assert cuts == [3.45, 9.12]


def test_openai_vision_server_backend_payload_and_400_fallback(monkeypatch):
    posted = []

    class _Resp:
        def __init__(self, status, data=None, text=""):
            self.status_code = status
            self._data = data or {}
            self.text = text

        def json(self):
            return self._data

    class _FakeReq:
        @staticmethod
        def get(url, headers=None, timeout=3):
            return _Resp(200, {"data": [{"id": "whisper-large-v3-turbo"}, {"id": "qwen3-vl-4b-instruct"}]})

        @staticmethod
        def post(url, json=None, headers=None, timeout=300, **kw):
            posted.append(json)
            if "chat_template_kwargs" in (json or {}):
                return _Resp(400, text="unsupported field")
            return _Resp(200, {"choices": [{"message": {"content": "<think>ok</think>[00:00 - 00:03] Test záběr."}}]})

    monkeypatch.setattr(ve, "requests", _FakeReq)
    backend = ve.OpenAIVisionServerBackend(base_url="http://localhost:1235/v1")
    ok, msg, models = backend.check_connection()
    assert ok is True
    assert models == ["qwen3-vl-4b-instruct"]

    frames = [(0.0, Image.new("RGB", (64, 64), (255, 0, 0))), (1.0, Image.new("RGB", (64, 64), (0, 255, 0)))]
    reply, used_model = backend.describe_window(frames, prompt="Popiš video.")
    assert used_model == "qwen3-vl-4b-instruct"
    assert reply == "[00:00 - 00:03] Test záběr."
    assert len(posted) == 2
    content = posted[1]["messages"][0]["content"]
    assert any(item.get("type") == "image_url" and item["image_url"]["url"].startswith("data:image/jpeg;base64,") for item in content)
    assert any(item.get("type") == "text" and "Frame [00:01]:" in item.get("text", "") for item in content)


def test_local_hf_backend_native_video_and_fallback_inputs(tmp_path):
    backend = ve.LocalTransformersVLMBackend(cache_dir=str(tmp_path))

    # 1. Ověření nativního video vstupu s přesnou video_metadata a sudým počtem snímků
    captured = {}

    class _NativeProcessor:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
            captured["messages"] = messages
            return "<video_prompt>"

        def __call__(self, text=None, videos=None, video_metadata=None, do_sample_frames=None, **kw):
            captured["videos"] = videos
            captured["video_metadata"] = video_metadata
            captured["do_sample_frames"] = do_sample_frames
            return {"input_ids": [[1, 2, 3]]}

    backend._processor = _NativeProcessor()
    frames_3 = [(float(i), Image.new("RGB", (32, 32))) for i in range(3)]
    out = backend._prepare_inputs(frames_3, prompt="Describe", sample_fps=1.0, window_duration_sec=3.0)
    assert "input_ids" in out
    assert captured["do_sample_frames"] is False
    # 3 snímky doplněny na 4 (sudý počet pro Qwen3-VL temporal_patch_size=2)
    assert len(captured["videos"][0]) == 4
    assert captured["video_metadata"][0]["total_num_frames"] == 4
    assert captured["video_metadata"][0]["frames_indices"] == [0, 1, 2, 3]

    # 2. Ověření fallbacku na interleaved [MM:SS] + image při selhání nativního video volání
    fallback_msgs = {}

    class _FallbackProcessor:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, return_dict=False, **kw):
            if not tokenize:
                raise TypeError("video kwarg unsupported")
            fallback_msgs["content"] = messages[0]["content"]
            return {"input_ids": [[1, 2]]}

    backend._processor = _FallbackProcessor()
    out_fb = backend._prepare_inputs(frames_3, prompt="Describe", sample_fps=1.0, window_duration_sec=3.0)
    assert "input_ids" in out_fb
    assert any(item.get("type") == "image" for item in fallback_msgs["content"])
    assert any(item.get("text") == "[00:02]" for item in fallback_msgs["content"])


def test_analyze_batch_with_resume_skip_existing_and_master_index(tmp_path, monkeypatch):
    v1 = tmp_path / "clip1.mp4"
    v2 = tmp_path / "clip2.mp4"
    v1.write_bytes(b"fake1")
    v2.write_bytes(b"fake2")

    # clip1 už má hotový .visual_log.json -> Resume jej musí přeskočit a načíst z disku
    cached_v1 = {
        "file_name": "clip1.mp4",
        "file_path": str(v1),
        "duration_sec": 8.0,
        "duration_tc": "00:08",
        "width": 1080,
        "height": 1920,
        "fps": 30.0,
        "scene_cuts": [],
        "events": [{"start_sec": 0.0, "end_sec": 8.0, "start_tc": "00:00", "end_tc": "00:08", "description": "Už hotový klip 1."}],
        "audio_transcript": [],
    }
    (tmp_path / "clip1.visual_log.json").write_text(json.dumps(cached_v1), encoding="utf-8")

    # Mock FFmpeg probe, scene cuts, frame extraction a API backend pro clip2
    monkeypatch.setattr(ve, "probe_media_info", lambda p: {"has_video": True, "has_audio": False, "duration_sec": 10.0, "width": 1080, "height": 1920, "fps": 30.0, "rotation": 0})
    monkeypatch.setattr(ve, "detect_scene_cuts", lambda p, **kw: [5.0])
    monkeypatch.setattr(ve, "extract_video_frames_for_window", lambda **kw: ([(0.0, Image.new("RGB", (32, 32))), (5.0, Image.new("RGB", (32, 32)))], 1.0))

    analyzer = ve.VideoVisualAnalyzer(cache_dir=str(tmp_path / "cache"))
    monkeypatch.setattr(
        analyzer.api_backend,
        "describe_window",
        lambda frames, prompt, model_id=None, **kw: ("[00:00 - 00:05] Nový klip 2 začátek.\n[00:05 - 00:10] Nový klip 2 konec.", "qwen3-vl-4b"),
    )

    done_flags = []
    results, master, errors = analyzer.analyze_batch(
        video_paths=[str(v1), str(v2)],
        output_dir=str(tmp_path),
        skip_existing=True,
        auto_save=True,
        video_done_callback=lambda i, t, r, skipped: done_flags.append((r["file_name"], skipped)),
        backend_type=ve.BACKEND_OPENAI_SERVER,
        model_id="qwen3-vl-4b",
    )

    assert not errors
    assert len(results) == 2
    assert done_flags == [("clip1.mp4", True), ("clip2.mp4", False)]
    assert (tmp_path / "clip2.visual_log.json").is_file()
    assert (tmp_path / "clip2.visual_log.md").is_file()
    assert (tmp_path / "clip2.visual_log.srt").is_file()
    assert (tmp_path / "clip2.markers.edl").is_file()
    assert os.path.isfile(master["json"])
    assert os.path.isfile(master["md"])


def test_auto_updater_up_to_date_and_offline_and_pull_with_pip(tmp_path, monkeypatch):
    import update_and_launch as ual

    (tmp_path / ".git").mkdir()
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("requests>=2.31.0\n", encoding="utf-8")
    monkeypatch.setattr(ual.shutil, "which", lambda name: "/usr/bin/git")

    class _CP:
        def __init__(self, rc=0, stdout="", stderr=""):
            self.returncode = rc
            self.stdout = stdout
            self.stderr = stderr

    # 1. Offline -> nespadne a vrátí (False, ...)
    monkeypatch.setattr(ual, "_run_hidden", lambda cmd, cwd, timeout=30: _CP(rc=1, stderr="network down"))
    updated, msg = ual.check_and_apply_git_update(str(tmp_path))
    assert updated is False
    assert "offline" in msg.lower()

    # 2. Aktuální verze (HEAD == origin/main) -> nespouští pull
    calls_same = []

    def _run_same(cmd, cwd, timeout=30):
        calls_same.append(cmd)
        if "rev-parse" in cmd:
            return _CP(rc=0, stdout="abc1234\n")
        return _CP(rc=0)

    monkeypatch.setattr(ual, "_run_hidden", _run_same)
    updated2, _ = ual.check_and_apply_git_update(str(tmp_path))
    assert updated2 is False
    assert not any("pull" in c for c in calls_same)

    # 3. Nová verze na origin/main se změnou requirements.txt -> spustí git pull + pip install
    pip_dir = tmp_path / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    pip_dir.mkdir(parents=True)
    pip_bin = pip_dir / ("pip.exe" if os.name == "nt" else "pip")
    pip_bin.write_text("", encoding="utf-8")
    (tmp_path / "app_icon.ico").write_bytes(b"ico")

    calls_upd = []

    def _run_upd(cmd, cwd, timeout=30):
        calls_upd.append(cmd)
        if cmd[-1] == "HEAD":
            return _CP(rc=0, stdout="aaa1111\n")
        if cmd[-1] == "origin/main":
            if "rev-parse" in cmd:
                return _CP(rc=0, stdout="bbb2222\n")
        if "pull" in cmd:
            req_file.write_text("requests>=2.31.0\npillow>=10.0.0\n", encoding="utf-8")
            return _CP(rc=0)
        return _CP(rc=0)

    monkeypatch.setattr(ual, "_run_hidden", _run_upd)
    updated3, msg3 = ual.check_and_apply_git_update(str(tmp_path))
    assert updated3 is True
    assert "bbb2222" in msg3
    assert any("pull" in c for c in calls_upd)
    assert any(str(pip_bin) in c for c in calls_upd)


def test_disable_transformers_allocator_warmup_patches_and_restores(monkeypatch):
    import types

    calls = []

    def _oom_warmup(*args, **kwargs):
        calls.append("called")
        raise RuntimeError("CUDA out of memory. Tried to allocate 5.27 GiB.")

    fake_modeling = types.ModuleType("transformers.modeling_utils")
    fake_modeling.caching_allocator_warmup = _oom_warmup
    fake_core = types.ModuleType("transformers.core_model_loading")
    fake_core.caching_allocator_warmup = _oom_warmup

    monkeypatch.setitem(sys.modules, "transformers.modeling_utils", fake_modeling)
    monkeypatch.setitem(sys.modules, "transformers.core_model_loading", fake_core)

    with ve._disable_transformers_allocator_warmup():
        assert fake_modeling.caching_allocator_warmup() is None
        assert fake_core.caching_allocator_warmup() is None
        assert calls == []

    # Po opuštění kontextu se musí vrátit původní funkce (i kdyby uvnitř nastala výjimka)
    assert fake_modeling.caching_allocator_warmup is _oom_warmup
    assert fake_core.caching_allocator_warmup is _oom_warmup

    with pytest.raises(ValueError):
        with ve._disable_transformers_allocator_warmup():
            assert fake_modeling.caching_allocator_warmup() is None
            raise ValueError("boom")
    assert fake_modeling.caching_allocator_warmup is _oom_warmup


def test_local_hf_backend_transformers5_args_and_auto_4bit_oom_fallback(tmp_path, monkeypatch):
    import contextlib
    import types

    class _FakeOutOfMemoryError(RuntimeError):
        pass

    _FakeOutOfMemoryError.__name__ = "OutOfMemoryError"

    # Simulace PyTorch CUDA + Transformers 5.24.1 + bitsandbytes OK
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: True,
        device_count=lambda: 1,
        empty_cache=lambda: None,
        ipc_collect=lambda: None,
        mem_get_info=lambda dev=0: (int(14.02 * 1024**3), int(15.93 * 1024**3)),
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = fake_cuda
    fake_torch.bfloat16 = "bf16"
    fake_torch.float16 = "fp16"
    fake_torch.float32 = "fp32"
    fake_torch.inference_mode = contextlib.nullcontext

    load_calls = []
    warmup_called = []

    fake_modeling = types.ModuleType("transformers.modeling_utils")
    fake_modeling.caching_allocator_warmup = lambda *a, **kw: warmup_called.append(True)

    class _FakeModel:
        device = "cuda:0"

        def eval(self):
            return self

        def generate(self, **kwargs):
            return [[1, 2, 99]]

    class _FakeBnBConfig:
        def __init__(self, **kw):
            self.kw = kw

    class _FakeModelCls:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            # Simulace volání caching_allocator_warmup uvnitř transformers 5.x (musí být vypnuto!)
            fake_modeling.caching_allocator_warmup(model_id)
            load_calls.append(dict(kwargs))
            if "quantization_config" not in kwargs:
                raise _FakeOutOfMemoryError("CUDA out of memory. Tried to allocate 5.27 GiB.")
            return _FakeModel()

    class _FakeProcessorCls:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            return cls()

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
            return "<prompt>"

        def __call__(self, text=None, videos=None, video_metadata=None, do_sample_frames=None, **kw):
            return {"input_ids": [[1, 2]]}

        def batch_decode(self, seqs, **kw):
            return ["[00:00 - 00:05] Test záběr po automatickém 4-bit fallbacku."]

    fake_tf = types.ModuleType("transformers")
    fake_tf.__version__ = "5.24.1"
    fake_tf.Qwen3VLForConditionalGeneration = _FakeModelCls
    fake_tf.AutoProcessor = _FakeProcessorCls
    fake_tf.BitsAndBytesConfig = _FakeBnBConfig

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "transformers.modeling_utils", fake_modeling)
    monkeypatch.setattr(
        ve,
        "check_local_vlm_dependencies",
        lambda: {"ready": True, "bitsandbytes_ok": True, "missing": []},
    )

    backend = ve.LocalTransformersVLMBackend(cache_dir=str(tmp_path))
    prog_msgs = []
    frames = [(0.0, Image.new("RGB", (32, 32))), (1.0, Image.new("RGB", (32, 32)))]
    reply, used_mdl = backend.describe_window(
        frames=frames,
        prompt="Popiš video.",
        model_id="internlm/CapRL-Video-4B",
        precision="Auto BF16 (RTX 5060 Ti 16GB — Doporučeno)",
        progress_callback=lambda f, m: prog_msgs.append(m),
    )

    assert used_mdl == "internlm/CapRL-Video-4B"
    assert "4-bit fallbacku" in reply
    # caching_allocator_warmup nesměl běžet!
    assert warmup_called == []
    # První pokus (BF16) použil nové `dtype` (ne `torch_dtype`), `sdpa`, `low_cpu_mem_usage` a `{"": 0}`
    assert len(load_calls) == 2
    assert load_calls[0]["dtype"] == "bf16"
    assert "torch_dtype" not in load_calls[0]
    assert load_calls[0]["attn_implementation"] == "sdpa"
    assert load_calls[0]["low_cpu_mem_usage"] is True
    assert load_calls[0]["device_map"] == {"": 0}
    # Druhý pokus se automaticky přepnul na 4-bit NF4
    assert isinstance(load_calls[1]["quantization_config"], _FakeBnBConfig)
    assert load_calls[1]["quantization_config"].kw["load_in_4bit"] is True
    assert load_calls[1]["quantization_config"].kw["bnb_4bit_quant_type"] == "nf4"
    assert backend._effective_4bit is True
    assert any("4-bit NF4" in m for m in prog_msgs)

    # Další okno stejného videa musí znovupoužít již načtený 4-bit model bez dalšího reloadu
    backend.describe_window(
        frames=frames,
        prompt="Okno 2",
        model_id="internlm/CapRL-Video-4B",
        precision="Auto BF16 (RTX 5060 Ti 16GB — Doporučeno)",
    )
    assert len(load_calls) == 2


def test_local_hf_backend_inference_oom_recovers_via_frame_reduction(tmp_path, monkeypatch):
    import contextlib
    import types

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        empty_cache=lambda: None,
        ipc_collect=lambda: None,
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = fake_cuda
    fake_torch.inference_mode = contextlib.nullcontext
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(
        ve,
        "check_local_vlm_dependencies",
        lambda: {"ready": True, "bitsandbytes_ok": False, "missing": []},
    )

    backend = ve.LocalTransformersVLMBackend(cache_dir=str(tmp_path))
    seen_frame_counts = []

    class _FakeGenModel:
        device = "cuda:0"

        def generate(self, input_ids=None, **kw):
            if len(seen_frame_counts) == 1:
                raise RuntimeError("CUDA out of memory during attention")
            return [[1, 2, 3]]

    class _FakeProc:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
            return "<p>"

        def __call__(self, text=None, videos=None, video_metadata=None, do_sample_frames=None, **kw):
            seen_frame_counts.append(len(videos[0]))
            return {"input_ids": [[1, 2]]}

        def batch_decode(self, seqs, **kw):
            return ["[00:00 - 00:12] Úspěšný fallback s menším počtem snímků."]

    backend._model = _FakeGenModel()
    backend._processor = _FakeProc()
    backend._loaded_key = "internlm/CapRL-Video-4B::4-bit NF4"
    backend._effective_4bit = True

    frames_12 = [(float(i), Image.new("RGB", (32, 32))) for i in range(12)]
    reply, _ = backend.describe_window(
        frames=frames_12,
        prompt="Popiš",
        model_id="internlm/CapRL-Video-4B",
        precision="4-bit NF4",
        window_duration_sec=12.0,
    )
    assert "Úspěšný fallback" in reply
    assert seen_frame_counts == [12, 6]




def test_extract_frames_from_very_short_clip_does_not_crash(tmp_path):
    """Klip kratší než 1/fps: FFmpeg 7 skončí chybou „Nothing was written“ — musí se použít záložní 1 snímek."""
    import subprocess
    ffmpeg = ve.get_ffmpeg_exe()
    clip = tmp_path / "short.mp4"
    try:
        proc = subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=0.4",
             "-pix_fmt", "yuv420p", str(clip)],
            capture_output=True,
            timeout=60,
        )
    except Exception:
        pytest.skip("FFmpeg není k dispozici")
    if proc.returncode != 0 or not clip.is_file():
        pytest.skip("FFmpeg nedokázal vytvořit testovací klip")

    frames, _fps = ve.extract_video_frames_for_window(str(clip), 0.0, 0.4, sample_fps=1.0, max_side=160)
    assert len(frames) >= 1
    assert frames[0][0] == pytest.approx(0.0)
    assert max(frames[0][1].size) <= 160


def test_openai_backend_context_overflow_retries_with_fewer_frames_and_ignores_hf_ids(monkeypatch):
    posted = []

    class _Resp:
        def __init__(self, status, data=None, text=""):
            self.status_code = status
            self._data = data or {}
            self.text = text

        def json(self):
            return self._data

    class _FakeReq:
        @staticmethod
        def get(url, headers=None, timeout=3):
            return _Resp(200, {"data": [{"id": "gemma-4-12b-qat"}, {"id": "qwen3-vl-8b-instruct"}]})

        @staticmethod
        def post(url, json=None, headers=None, timeout=300, **kw):
            n_imgs = sum(1 for c in json["messages"][0]["content"] if c.get("type") == "image_url")
            posted.append((json["model"], n_imgs))
            if n_imgs > 6:
                return _Resp(400, text="the request exceeds the available context size (n_ctx 4096)")
            return _Resp(200, {"choices": [{"message": {"content": "[00:00 - 00:04] Záběr."}}]})

    monkeypatch.setattr(ve, "requests", _FakeReq)
    backend = ve.OpenAIVisionServerBackend(base_url="http://localhost:1235/v1")
    frames = [(float(i), Image.new("RGB", (32, 32), (i * 10, 0, 0))) for i in range(20)]

    # HF repo ID, které GUI posílá jako výchozí, na serveru neexistuje -> automatický výběr Vision modelu
    reply, used_model = backend.describe_window(frames, prompt="Popiš.", model_id="internlm/CapRL-Video-4B")
    assert used_model == "qwen3-vl-8b-instruct"
    assert reply == "[00:00 - 00:04] Záběr."
    assert posted[-1][1] <= 6
    assert all(m == "qwen3-vl-8b-instruct" for m, _ in posted)


def test_openai_backend_reports_non_vision_model_clearly(monkeypatch):
    class _Resp:
        def __init__(self, status, data=None, text=""):
            self.status_code = status
            self._data = data or {}
            self.text = text

        def json(self):
            return self._data

    class _FakeReq:
        @staticmethod
        def get(url, headers=None, timeout=3):
            return _Resp(200, {"data": [{"id": "llama-3.1-8b"}]})

        @staticmethod
        def post(url, json=None, headers=None, timeout=300, **kw):
            return _Resp(400, text="Model does not support image input")

    monkeypatch.setattr(ve, "requests", _FakeReq)
    backend = ve.OpenAIVisionServerBackend(base_url="http://localhost:1235/v1")
    with pytest.raises(RuntimeError, match="nepodporuje obrázky"):
        backend.describe_window([(0.0, Image.new("RGB", (16, 16)))], prompt="x")


def test_analyze_video_survives_single_broken_window(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    monkeypatch.setattr(ve, "probe_media_info", lambda p: {"has_video": True, "has_audio": False, "duration_sec": 100.0, "fps": 25.0})
    monkeypatch.setattr(ve, "detect_scene_cuts", lambda *a, **k: [])

    calls = {"n": 0}

    def _fake_extract(video_path, start_sec, end_sec, sample_fps=1.0, max_side=560, max_frames=48):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("poškozený úsek")
        return [(start_sec, Image.new("RGB", (16, 16)))], 1.0

    monkeypatch.setattr(ve, "extract_video_frames_for_window", _fake_extract)
    analyzer = ve.VideoVisualAnalyzer(cache_dir=str(tmp_path / "cache"))
    monkeypatch.setattr(
        analyzer.api_backend,
        "describe_window",
        lambda frames, prompt, model_id=None, **kw: ("[00:00 - 00:05] Něco se děje.", "qwen3-vl"),
    )
    res = analyzer.analyze_video(str(video), backend_type=ve.BACKEND_OPENAI_SERVER, window_sec=45.0)
    assert res["events"]
    assert len(res["window_errors"]) == 1

    # Pokud selžou všechna okna, musí přijít srozumitelná chyba (ne prázdný výsledek)
    monkeypatch.setattr(ve, "extract_video_frames_for_window", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    with pytest.raises(RuntimeError, match="nepodařilo vytáhnout"):
        analyzer.analyze_video(str(video), backend_type=ve.BACKEND_OPENAI_SERVER, window_sec=45.0)


def test_check_local_vlm_dependencies_is_cached_and_thread_safe(monkeypatch):
    import threading as _th
    calls = {"n": 0}

    def _slow_check():
        calls["n"] += 1
        import time as _t
        _t.sleep(0.05)
        return {"ready": False, "missing": ["torch"], "status_text": "x"}

    monkeypatch.setattr(ve, "_check_local_vlm_dependencies_uncached", _slow_check)
    monkeypatch.setattr(ve, "_DEPS_CACHE", None)
    threads = [_th.Thread(target=ve.check_local_vlm_dependencies) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert calls["n"] == 1
    ve.check_local_vlm_dependencies(force_refresh=True)
    assert calls["n"] == 2


def test_detect_generation_loop_catches_real_qwen3vl_loops_but_not_legit_logs():
    # Skutečná smyčka z Qwen3-VL-2B (CPU benchmark): stejná věta dokola v jedné události
    real_loop = (
        "[00:00 - 00:16] Pohled na park s dlouhou cestou, která se táhne mezi stromy. "
        "Kamera se pohybuje mírně doprava a některé stromy se zvedají. "
        "Kamera se pohybuje mírně doprava a některé stromy se zvedají. "
        "Kamera se pohybuje mírně doprava a některé stromy se zvedají."
    )
    assert ve.detect_generation_loop(real_loop, 15.6, 15.6) is True

    # Rotující skoro-stejné věty („V horní / pravé / dolní části je vidět…“)
    rotating = "[00:00 - 00:12] Testovací obrazovka. " + " ".join(
        f"V {pos} části je vidět část obrazovky s červenými a modrými čarami, které se přesouvají."
        for pos in ("horní", "pravé", "dolní")
    )
    assert ve.detect_generation_loop(rotating, 12, 12) is True

    # Legitimní hustý log mluvící hlavy: podobné řádky, ale čas postupuje -> NEZASTAVOVAT
    legit = "\n".join(
        f"[00:{i * 5:02d} - 00:{i * 5 + 5:02d}] Muž v modré košili mluví do kamery a gestikuluje rukama. "
        "| Záběr: polocelek, statická | Objekty: mikrofon | OCR: nic"
        for i in range(9)
    )
    assert ve.detect_generation_loop(legit, 45, 45) is False

    # Stejné řádky bez posunu času = smyčka
    stuck = "\n".join("[00:10 - 00:15] Muž v modré košili mluví do kamery a gestikuluje rukama." for _ in range(4))
    assert ve.detect_generation_loop(stuck, 45, 45) is True

    # Halucinované časy daleko za koncem 12s klipu
    overrun = (
        "[00:00 - 00:05] Muž stojí u okna a dívá se ven.\n"
        "[01:20 - 01:25] Muž stojí u okna a dívá se ven do zahrady.\n"
        "[01:30 - 01:35] Muž se otáčí a odchází z místnosti pryč."
    )
    assert ve.detect_generation_loop(overrun, 12, 12) is True

    # Krátké opakující se fragmenty polí (Záběr/OCR) se nepočítají
    fields = "[00:00 - 00:05] Detail produktu. | OCR: nic | OCR: nic | OCR: nic"
    assert ve.detect_generation_loop(fields, 12, 12) is False


def test_collapse_repetitions_token_cycle_and_auto_max_tokens():
    looped = (
        "[00:00 - 00:16] Pohled na park s dlouhou cestou mezi stromy. "
        "Kamera se pohybuje mírně doprava a některé stromy se zvedají. "
        "Kamera se pohybuje mírně doprava a některé stromy se zvedají. "
        "Kamera se pohybuje mírně doprava a některé stromy se zve\n"
        "[00:05 - 00:10] Druhá událost zůstává zachována beze změny."
    )
    cleaned = ve.collapse_generation_repetitions(looped)
    assert cleaned.count("Kamera se pohybuje mírně doprava") == 1
    assert "Druhá událost zůstává zachována" in cleaned
    events = ve.parse_timestamped_visual_events(cleaned, 0.0, 16.0, 16.0)
    assert len(events) == 2

    assert ve._has_token_cycle([5, 6, 7, 8, 9, 10] * 3) is True
    assert ve._has_token_cycle(list(range(60))) is False

    # Krátký klip už nečeká na 1600 tokenů, dlouhé okno dostane dostatečnou rezervu
    assert ve.auto_max_new_tokens(12) < 1000
    assert ve.auto_max_new_tokens(45) >= 1600
    assert ve.auto_max_new_tokens(600) <= 2048


def test_loop_stopping_criteria_stops_generation_with_real_tokenizer():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    class _Tok:
        def decode(self, ids, skip_special_tokens=True):
            words = {1: "Kamera se pohybuje mírně doprava a některé stromy se zvedají.", 2: " "}
            return "[00:00 - 00:10] Park. " + "".join(words.get(i, "") for i in ids)

    stopper = ve._make_loop_stopping_criteria(_Tok(), prompt_len=4, window_end_sec=10, window_duration_sec=10, check_every=4)
    ids = torch.tensor([[0, 0, 0, 0, 1, 2, 1, 2]])
    assert bool(stopper(ids, None)[0]) is False  # zatím jen 2 opakování
    ids = torch.tensor([[0, 0, 0, 0, 1, 2, 1, 2, 1, 2, 3, 3]])
    assert bool(stopper(ids, None)[0]) is True
    assert stopper.triggered is True


def test_low_free_vram_switches_to_4bit_instead_of_windows_sysmem_spill(tmp_path, monkeypatch):
    import contextlib
    import types

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: True,
        device_count=lambda: 1,
        empty_cache=lambda: None,
        ipc_collect=lambda: None,
        get_device_name=lambda i=0: "NVIDIA GeForce RTX 5060 Ti",
        # Bionic Studio drží ve VRAM Gemmu -> volných jen 7 GB z 16 GB
        mem_get_info=lambda dev=0: (int(7.0e9), int(16.0e9)),
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = fake_cuda
    fake_torch.bfloat16 = "bf16"
    fake_torch.float16 = "fp16"
    fake_torch.float32 = "fp32"
    fake_torch.inference_mode = contextlib.nullcontext

    load_calls = []

    class _FakeModel:
        device = "cuda:0"

        def eval(self):
            return self

    class _FakeModelCls:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            load_calls.append(kwargs)
            return _FakeModel()

    class _FakeProcessorCls:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            return cls()

    class _FakeBnBConfig:
        def __init__(self, **kw):
            self.kw = kw

    fake_tf = types.ModuleType("transformers")
    fake_tf.__version__ = "5.24.1"
    fake_tf.Qwen3VLForConditionalGeneration = _FakeModelCls
    fake_tf.AutoProcessor = _FakeProcessorCls
    fake_tf.BitsAndBytesConfig = _FakeBnBConfig

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(ve, "check_local_vlm_dependencies", lambda: {"ready": True, "bitsandbytes_ok": True, "missing": []})

    backend = ve.LocalTransformersVLMBackend(cache_dir=str(tmp_path))
    msgs = []
    backend._load_model("internlm/CapRL-Video-4B", precision="Auto BF16", progress_callback=lambda f, m: msgs.append(m))

    assert len(load_calls) == 1
    assert "quantization_config" in load_calls[0]
    assert backend._effective_4bit is True
    assert "4-bit" in backend.device_label
    assert any("Volná VRAM je jen 7.0 GB" in m for m in msgs)
    assert backend.notices
