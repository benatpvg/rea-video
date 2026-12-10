"""$0 automated tests for watch.py, gen.py compiled-unit execution, and rea_video.integrations.amory_exec."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

# Allow running directly via `python tests/test_amory_exec.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rea_video.integrations import amory_exec  # noqa: E402

SCRIPTS_DIR = Path("/Users/ben/.gemini/config/skills/amory-commercial-studio/scripts")
GEN_PY = SCRIPTS_DIR / "gen.py"
WATCH_PY = SCRIPTS_DIR / "watch.py"


def _load_script_module(name: str, path: Path):
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def _sign_plan(plan: dict) -> dict:
    payload = {k: v for k, v in plan.items() if k != "plan_sha256"}
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    out = dict(payload)
    out["plan_sha256"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return out


def _make_tiny_mp4(path: Path, dur_s: float = 0.6) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"color=c=navy:s=160x90:r=24:d={dur_s}",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={dur_s}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
            str(path),
        ],
        check=True,
    )
    return path


def _make_compiled_project(
    base_dir: Path,
    *,
    units: list[dict] | None = None,
    prompts: dict[str, str] | None = None,
    image_tasks: list[dict] | None = None,
    checks: list[dict] | None = None,
    checks_ok: bool = True,
    checks_errors: int = 0,
    model: str = "seedance-2.5",
    strategy: str = "keyframes",
    video_ref: str = "none",
    aspect_ratio: str = "16:9",
    duration: float = 20.0,
    brand_plate: Path | None = None,
    write_prompts_file: bool = True,
) -> Path:
    proj = base_dir / "spot"
    (proj / "remake").mkdir(parents=True, exist_ok=True)

    if brand_plate is None:
        brand_plate = proj / "brand_bottle.jpg"
        brand_plate.write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG")

    if prompts is None:
        prompts = {
            "G1": "Shot 1: Sunlit olive grove wide tracking shot. Shot 2: Close-up pour from @Image1 onto warm bread.",
            "G2": "Shot 3: Golden hour tabletop hero packshot with @Image1 catching rim light.",
        }

    if units is None:
        units = [
            {
                "id": "G1",
                "shots": [1, 2],
                "start": 0.0,
                "end": 10.0,
                "ranges": [[0.0, 10.0]],
                "duration": 10.0,
                "generate_s": 10.0,
                "calls": 1,
                "call_s": 10,
                "mode": "multi_shot",
                "label": "ai_video",
                "strategy": strategy,
                "video_ref": video_ref,
                "refs": [
                    {"tag": "@图片1", "user": True, "path": str(brand_plate), "what": "hero bottle"},
                    {"tag": "@图片2", "keyframe": 1, "t": 0.25, "what": "shot 1 keyframe"},
                ],
                "inputs": [{"kind": "text", "need": "yes"}, {"kind": "ref_image", "need": "yes"}],
                "draft": "Draft G1",
            },
            {
                "id": "G2",
                "shots": [3, 4],
                "start": 10.0,
                "end": 20.0,
                "ranges": [[10.0, 20.0]],
                "duration": 10.0,
                "generate_s": 10.0,
                "calls": 1,
                "call_s": 10,
                "mode": "multi_shot",
                "label": "ai_video",
                "strategy": strategy,
                "video_ref": video_ref,
                "refs": [
                    {"tag": "@图片1", "user": True, "path": str(brand_plate), "what": "hero bottle"},
                    {"tag": "@图片2", "keyframe": 3, "t": 10.25, "what": "shot 3 keyframe"},
                ],
                "inputs": [{"kind": "text", "need": "yes"}, {"kind": "ref_image", "need": "yes"}],
                "draft": "Draft G2",
            },
        ]

    sealed_units = []
    active_prompts = {}
    for u in units:
        u2 = dict(u)
        uid = u2["id"]
        if uid in prompts and prompts[uid].strip():
            ptxt = prompts[uid].strip()
            u2["prompt"] = ptxt
            u2["prompt_source"] = "prompts.json"
            u2["prompt_sha256"] = _sha256_text(ptxt)
            active_prompts[uid] = ptxt
        else:
            u2.setdefault("prompt", None)
            u2.setdefault("prompt_source", "draft")
            u2.setdefault("prompt_sha256", None)
        sealed_units.append(u2)

    if image_tasks is None:
        image_tasks = [
            {
                "shot": 1,
                "role": "first_frame",
                "method": "t2i",
                "image_ref": "none",
                "refs": [f"`{brand_plate.name}` (hero bottle)"],
                "prompt": "Wide sunlit olive grove with rustic table and glass bottle.",
                "source_frame": "",
                "target": "remake/redrawn/shot001.png",
            },
            {
                "shot": 3,
                "role": "first_frame",
                "method": "i2i",
                "image_ref": "none",
                "refs": [f"`{brand_plate.name}` (hero bottle)"],
                "prompt": "Golden hour close-up hero bottle on travertine stone.",
                "source_frame": "",
                "target": "remake/redrawn/shot003.png",
            },
        ]

    prompts_sha = hashlib.sha256(
        json.dumps(active_prompts, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    plan = _sign_plan({
        "schema_version": 1,
        "project_dir": str(proj.resolve()),
        "model": model,
        "model_name": "Seedance 2.5" if model == "seedance-2.5" else model,
        "aspect_ratio": aspect_ratio,
        "duration": duration,
        "strategy": strategy,
        "video_ref": video_ref,
        "discontinuous_montage": False,
        "rules": {"max_s": 15, "max_shots": 6, "mode": "ai", "generate": "all", "video_ref": video_ref, "image_ref": "none"},
        "units": sealed_units,
        "image_tasks": image_tasks,
        "checks": checks or [],
        "checks_errors": checks_errors,
        "checks_ok": checks_ok,
        "prompts_sha256": prompts_sha,
    })

    (proj / "remake" / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    if write_prompts_file:
        (proj / "remake" / "prompts.json").write_text(json.dumps(prompts, indent=2) + "\n", encoding="utf-8")

    breakdown = {
        "source": {"aspect_ratio": aspect_ratio, "duration": duration, "path": ""},
        "shots": [{"index": i, "assets": {"first_frame": "", "last_frame": ""}} for i in range(1, 5)],
        "compose_meta": {
            "schema_version": 1,
            "n_refs": 2,
            "composition_kind": "multi_ref",
            "mode": "ai",
            "brand_kit": {
                "brand_name": "Brasi",
                "product_refs": [{"id": "bottle", "label": "Hero Bottle", "path": str(brand_plate), "role": "product", "exists": True}],
                "fonts": [],
                "palette": ["#1A2E1A"],
                "voices": [],
            },
        },
    }
    (proj / "breakdown.json").write_text(json.dumps(breakdown, indent=2) + "\n", encoding="utf-8")
    return proj


def _parse_dry_run_json(stdout: str) -> dict:
    idx = stdout.index("\n{")
    return json.loads(stdout[idx + 1 :])


class TestAmoryExecAndStudio(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.fake_home = self.tmp / "home"
        self.fake_home.mkdir()
        self.env = {**os.environ, "HOME": str(self.fake_home)}

    def tearDown(self):
        self._td.cleanup()

    def _run_gen(self, argv: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(GEN_PY), *argv],
            capture_output=True, text=True, check=False, env=self.env,
        )

    def _run_watch(self, argv: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(WATCH_PY), *argv],
            capture_output=True, text=True, check=False, env=self.env,
        )

    def _invoke_exec(self, argv: list[str]) -> tuple[int, str]:
        ap = argparse.ArgumentParser(prog="rea-video")
        sub = ap.add_subparsers(dest="cmd", required=True)
        amory_exec.register_exec_args(sub)
        ns = ap.parse_args(["exec", *argv])
        buf = io.StringIO()
        with mock.patch.dict(os.environ, {"HOME": str(self.fake_home)}), contextlib.redirect_stdout(buf):
            rc = int(ns.func(ns))
        return rc, buf.getvalue()

    # ── 1. watch.py Tests ($0) ─────────────────────────────────────────────────────────────
    def test_watch_default_model_and_pricing(self):
        watch = _load_script_module("amory_watch_test", WATCH_PY)
        self.assertEqual(watch.DEFAULT_MODEL, "gemini-3.8-flash")
        self.assertEqual(watch.PRICING_PER_1M["gemini-3.8-flash"], (0.75, 3.75))
        self.assertEqual(watch.PRICING_PER_1M["gemini-4-hydrogen"], (1.50, 7.50))
        self.assertEqual(watch.PRICING_PER_1M["gemini-4-neon"], (3.00, 15.00))
        self.assertEqual(watch.PRICING_PER_1M["gemini-3.1-pro-preview"], (2.00, 12.00))
        self.assertEqual(watch.PRICING_PER_1M["gemini-3.5-flash-lite"], (0.30, 2.50))

        self.assertAlmostEqual(watch.compute_cost_usd("gemini-3.8-flash", 100_000, 2_000), 0.0825)
        self.assertAlmostEqual(watch.compute_cost_usd("gemini-4-hydrogen", 100_000, 2_000), 0.165)
        self.assertAlmostEqual(watch.compute_cost_usd("gemini-4-neon", 100_000, 2_000), 0.33)
        self.assertAlmostEqual(watch.compute_cost_usd("gemini-3.1-pro-preview", 100_000, 2_000), 0.224)
        self.assertAlmostEqual(watch.compute_cost_usd("gemini-3.5-flash-lite", 100_000, 2_000), 0.035)

    def test_watch_cli_dry_run_defaults_and_escalation(self):
        clip = _make_tiny_mp4(self.tmp / "cut.mp4")

        p_def = self._run_watch([str(clip), "--project-dir", str(self.tmp), "--dry-run"])
        self.assertEqual(p_def.returncode, 0, p_def.stderr)
        d = json.loads(p_def.stdout)
        self.assertEqual(d["model"], "gemini-3.8-flash")
        self.assertEqual(d["fps"], 24.0)
        self.assertEqual(d["resolution"], "high")
        self.assertEqual(d["pricing_per_1m"], {"input": 0.75, "output": 3.75})

        p_hyd = self._run_watch([
            str(clip), "--project-dir", str(self.tmp),
            "--model", "gemini-4-hydrogen", "--fps", "12", "--resolution", "medium", "--dry-run",
        ])
        self.assertEqual(p_hyd.returncode, 0, p_hyd.stderr)
        dh = json.loads(p_hyd.stdout)
        self.assertEqual(dh["model"], "gemini-4-hydrogen")
        self.assertEqual(dh["fps"], 12.0)
        self.assertEqual(dh["resolution"], "medium")
        self.assertEqual(dh["pricing_per_1m"], {"input": 1.5, "output": 7.5})

        p_neon = self._run_watch([str(clip), "--project-dir", str(self.tmp), "--model", "gemini-4-neon", "--dry-run"])
        self.assertEqual(p_neon.returncode, 0, p_neon.stderr)
        self.assertEqual(json.loads(p_neon.stdout)["model"], "gemini-4-neon")

    def test_watch_records_required_receipt_fields(self):
        watch = _load_script_module("amory_watch_receipt_test", WATCH_PY)
        clip = _make_tiny_mp4(self.tmp / "final.mp4")
        fake_log = self.tmp / "watched_receipts.jsonl"

        fake_resp_body = json.dumps({
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Clean cut."}]}],
            "usage": {"total_input_tokens": 200_000, "total_output_tokens": 1_000, "total_thought_tokens": 1_000},
        }).encode("utf-8")

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return fake_resp_body

        with (
            mock.patch.object(watch, "RECEIPTS_LOG", str(fake_log)),
            mock.patch.object(watch.gen, "load_key", return_value="fake-key"),
            mock.patch.object(watch.gen, "log_spend") as m_spend,
            mock.patch.object(watch, "_upload_file", return_value={"name": "files/abc", "uri": "https://x/files/abc", "mimeType": "video/mp4"}),
            mock.patch.object(watch, "_delete_file") as m_del,
            mock.patch.object(watch.urllib.request, "urlopen", return_value=_FakeResp()),
            mock.patch.object(sys, "argv", ["watch.py", str(clip), "--project-dir", str(self.tmp)]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            watch.main()

        m_del.assert_called_once_with("fake-key", "files/abc")
        m_spend.assert_called_once()
        wjson = json.loads((self.tmp / ".watched.json").read_text(encoding="utf-8"))
        self.assertEqual(len(wjson), 1)
        rec = next(iter(wjson.values()))
        for field in ("model", "fps", "resolution", "sha256", "cost_usd"):
            self.assertIn(field, rec)
        self.assertEqual(rec["model"], "gemini-3.8-flash")
        self.assertEqual(rec["fps"], 24.0)
        self.assertEqual(rec["resolution"], "high")
        self.assertAlmostEqual(rec["cost_usd"], 0.1575)
        self.assertAlmostEqual(rec["usd"], 0.1575)

        lines = [json.loads(ln) for ln in fake_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 1)
        self.assertAlmostEqual(lines[0]["cost_usd"], 0.1575)
        self.assertEqual(lines[0]["resolution"], "high")
        self.assertEqual(lines[0]["model"], "gemini-3.8-flash")

    # ── 2. gen.py Compiled-Unit, Native 1080p, Tamper Rejection & Stills Tests ($0) ───────
    def test_gen_video_compiled_unit_draft_and_native_1080p(self):
        proj = _make_compiled_project(self.tmp)
        redrawn = proj / "remake" / "redrawn" / "shot001.png"
        redrawn.parent.mkdir(parents=True, exist_ok=True)
        redrawn.write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNG")

        # 480p draft
        p_draft = self._run_gen(["video", "--unit", "G1", "--project-dir", str(proj), "--draft", "--dry-run"])
        self.assertEqual(p_draft.returncode, 0, p_draft.stderr)
        self.assertIn("name=G1_draft", p_draft.stdout)
        self.assertIn("unit=G1", p_draft.stdout)
        self.assertIn("est=$1.03", p_draft.stdout)
        body_d = _parse_dry_run_json(p_draft.stdout)
        self.assertEqual(body_d["model"], "dreamina-seedance-2-5-260628")
        self.assertEqual(body_d["resolution"], "480p")
        self.assertTrue(body_d["draft"])
        self.assertEqual(body_d["duration"], 10)
        self.assertEqual(body_d["ratio"], "16:9")
        self.assertEqual(body_d["omni_reference_task_type"], "reference")
        self.assertTrue(body_d["content"][0]["text"].startswith("Shot 1: Sunlit olive grove"))
        ref_urls = [c["image_url"]["url"] for c in body_d["content"] if c.get("role") == "reference_image"]
        self.assertEqual(len(ref_urls), 2)
        self.assertIn("brand_bottle.jpg", ref_urls[0])
        self.assertIn("shot001.png", ref_urls[1])

        # Native 1080p default (direct Flagship roll without --draft)
        p_1080 = self._run_gen(["video", "--unit", "G1", "--project-dir", str(proj), "--dry-run"])
        self.assertEqual(p_1080.returncode, 0, p_1080.stderr)
        self.assertIn("name=G1_1080p", p_1080.stdout)
        self.assertIn("est=$5.73", p_1080.stdout)
        body_1080 = _parse_dry_run_json(p_1080.stdout)
        self.assertEqual(body_1080["resolution"], "1080p")
        self.assertNotIn("draft", body_1080)

        # Exact-seed --from-draft MUST default to native 1080p Flagship (NEVER silently downgrade to 720p)
        p_prom = self._run_gen([
            "video", "--unit", "G1", "--project-dir", str(proj),
            "--from-draft", "cgt-draft-001", "--dry-run",
        ])
        self.assertEqual(p_prom.returncode, 0, p_prom.stderr)
        self.assertIn("name=G1_1080p", p_prom.stdout)
        self.assertIn("est=$5.73", p_prom.stdout)
        body_prom = _parse_dry_run_json(p_prom.stdout)
        self.assertEqual(body_prom["model"], "dreamina-seedance-2-5-260628")
        self.assertEqual(body_prom["resolution"], "1080p")
        self.assertEqual(body_prom["content"], [{"type": "draft_task", "draft_task": {"id": "cgt-draft-001"}}])

    def test_gen_video_dry_run_degrades_cleanly_before_redrawn_and_clamps_short_call_s(self):
        proj = _make_compiled_project(
            self.tmp,
            units=[{
                "id": "G1",
                "shots": [1],
                "start": 0.0,
                "end": 2.0,
                "ranges": [[0.0, 2.0]],
                "duration": 2.0,
                "generate_s": 2.0,
                "calls": 1,
                "call_s": 2,
                "mode": "single",
                "label": "ai_video",
                "strategy": "frames",
                "video_ref": "none",
                "refs": [],
                "inputs": [{"kind": "text", "need": "yes"}, {"kind": "first_frame", "need": "yes"}],
                "draft": "Short shot",
            }],
            prompts={"G1": "Crisp handheld push-in toward the espresso cup."},
            strategy="frames",
        )
        p = self._run_gen(["video", "--unit", "G1", "--project-dir", str(proj), "--draft", "--dry-run"])
        self.assertEqual(p.returncode, 0, p.stderr)
        body = _parse_dry_run_json(p.stdout)
        self.assertEqual(body["duration"], 4)  # clamped from 2 -> 4
        self.assertEqual(body["ratio"], "adaptive")
        first_items = [c for c in body["content"] if c.get("role") == "first_frame"]
        self.assertEqual(len(first_items), 1)
        self.assertTrue(first_items[0]["image_url"]["url"].startswith("<planned:"))
        self.assertIn("shot001.png", first_items[0]["image_url"]["url"])

    def test_gen_video_tamper_and_gate_rejections(self):
        # 1. Tampered prompts.json after planning -> MUST reject
        proj = _make_compiled_project(self.tmp / "t1")
        p_file = proj / "remake" / "prompts.json"
        bad_prompts = json.loads(p_file.read_text(encoding="utf-8"))
        bad_prompts["G1"] += " TAMPERED AFTER PLAN"
        p_file.write_text(json.dumps(bad_prompts, indent=2), encoding="utf-8")
        res = self._run_gen(["video", "--unit", "G1", "--project-dir", str(proj), "--draft", "--dry-run"])
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("SHA-256", res.stderr)

        # 2. Tampered plan.json (hand-edited checks_ok without re-signing plan_sha256) -> MUST reject
        proj2 = _make_compiled_project(
            self.tmp / "t2", checks=[{"level": "error", "msg": "bad prompt"}], checks_ok=False, checks_errors=1
        )
        plan_file = proj2 / "remake" / "plan.json"
        tampered_plan = json.loads(plan_file.read_text(encoding="utf-8"))
        tampered_plan["checks_ok"] = True
        tampered_plan["checks_errors"] = 0
        tampered_plan["checks"] = []
        plan_file.write_text(json.dumps(tampered_plan, indent=2), encoding="utf-8")
        res2 = self._run_gen(["video", "--unit", "G1", "--project-dir", str(proj2), "--draft", "--dry-run"])
        self.assertNotEqual(res2.returncode, 0)
        self.assertIn("PLAN SHA-256", res2.stderr)

        # 3. Signed plan.json with checks_ok=False / checks_errors=1 -> MUST reject
        proj3 = _make_compiled_project(
            self.tmp / "t3", checks=[{"level": "error", "msg": "over word limit"}], checks_ok=False, checks_errors=1
        )
        res3 = self._run_gen(["video", "--unit", "G1", "--project-dir", str(proj3), "--draft", "--dry-run"])
        self.assertNotEqual(res3.returncode, 0)
        self.assertIn("PLAN CHECKS FAILED", res3.stderr)

        # 4. Missing prompts.json[G1] (draft-only unit) -> MUST reject (NO draft fallback!)
        proj4 = _make_compiled_project(self.tmp / "t4", prompts={})
        res4 = self._run_gen(["video", "--unit", "G1", "--project-dir", str(proj4), "--draft", "--dry-run"])
        self.assertNotEqual(res4.returncode, 0)
        self.assertIn("COMPILED PROMPT MISSING", res4.stderr)

        # 5. Missing unit ID -> MUST reject
        proj5 = _make_compiled_project(self.tmp / "t5")
        res5 = self._run_gen(["video", "--unit", "G99", "--project-dir", str(proj5), "--draft", "--dry-run"])
        self.assertNotEqual(res5.returncode, 0)
        self.assertIn("not found", res5.stderr)

        # 6. Combining --unit and --offplan -> MUST reject
        res6 = self._run_gen(["video", "--unit", "G1", "--offplan", "--project-dir", str(proj5), "--draft", "--dry-run"])
        self.assertNotEqual(res6.returncode, 0)
        self.assertIn("--offplan", res6.stderr)

        # 7. --offplan alone works on dry-run
        res7 = self._run_gen([
            "video", "adhoc_test", "Handheld macro shot of olive oil pour.",
            "--duration", "5", "--offplan", "--project-dir", str(proj5), "--draft", "--dry-run",
        ])
        self.assertEqual(res7.returncode, 0, res7.stderr)
        self.assertIn("offplan=true", res7.stdout)

    def test_gen_video_writes_unit_receipt_metadata_and_keeps_audio_commands_intact(self):
        gen = _load_script_module("amory_gen_receipt_test", GEN_PY)
        proj = _make_compiled_project(self.tmp)
        redrawn = proj / "remake" / "redrawn" / "shot001.png"
        redrawn.parent.mkdir(parents=True, exist_ok=True)
        redrawn.write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNG")

        # Verify fail-closed spend.json blocks live run when missing
        with (
            mock.patch.object(gen, "SIGNYL_DIR", str(self.tmp / ".signyl")),
            mock.patch.object(gen, "LEDGER_PATH", str(self.tmp / ".signyl" / "spend_ledger.jsonl")),
            mock.patch.object(gen, "LOCK_PATH", str(self.tmp / ".signyl" / "spend.lock")),
            mock.patch.object(gen, "INFLIGHT_DIR", str(self.tmp / ".signyl" / "spend_inflight")),
            mock.patch.object(sys, "argv", ["gen.py", "video", "--unit", "G1", "--project-dir", str(proj), "--draft"]),
        ):
            with self.assertRaises(SystemExit) as ctx:
                gen.main()
            self.assertIn("SPEND BLOCKED", str(ctx.exception))

        # Approve spend.json and verify receipt writes unit_id, plan_sha256, prompt_sha256
        (proj / "spend.json").write_text(
            json.dumps({"cap_usd": 25.0, "spent_usd": 0.0, "approved_by_user": True, "entries": []}),
            encoding="utf-8",
        )
        plan = json.loads((proj / "remake" / "plan.json").read_text(encoding="utf-8"))
        expected_plan_sha = plan["plan_sha256"]
        expected_prompt_sha = plan["units"][0]["prompt_sha256"]

        def _fake_ark(method, path, body=None, timeout=180):
            if method == "POST":
                return 200, {"id": "cgt-mock-draft-1"}
            return 200, {
                "id": "cgt-mock-draft-1",
                "status": "succeeded",
                "usage": {"total_tokens": 100_000},
                "content": {"video_url": "https://example.invalid/mock.mp4"},
            }

        def _fake_download(url, dst):
            Path(dst).write_bytes(b"FAKE_MP4_DATA")

        with (
            mock.patch.object(gen, "SIGNYL_DIR", str(self.tmp / ".signyl")),
            mock.patch.object(gen, "LEDGER_PATH", str(self.tmp / ".signyl" / "spend_ledger.jsonl")),
            mock.patch.object(gen, "LOCK_PATH", str(self.tmp / ".signyl" / "spend.lock")),
            mock.patch.object(gen, "INFLIGHT_DIR", str(self.tmp / ".signyl" / "spend_inflight")),
            mock.patch.object(gen, "_ark_call", side_effect=_fake_ark),
            mock.patch.object(gen.urllib.request, "urlretrieve", side_effect=_fake_download),
            mock.patch.object(gen.time, "sleep", return_value=None),
            mock.patch.object(sys, "argv", ["gen.py", "video", "--unit", "G1", "--project-dir", str(proj), "--draft"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            gen.main()

        take_json = json.loads((proj / "takes" / "G1_draft.json").read_text(encoding="utf-8"))
        self.assertEqual(take_json["unit_id"], "G1")
        self.assertEqual(take_json["plan_sha256"], expected_plan_sha)
        self.assertEqual(take_json["prompt_sha256"], expected_prompt_sha)
        self.assertEqual(take_json["task_id"], "cgt-mock-draft-1")
        self.assertEqual(take_json["status"], "succeeded")

        def _fake_ark_promote(method, path, body=None, timeout=180):
            if method == "POST":
                self.assertEqual(body["resolution"], "1080p")
                self.assertEqual(body["content"], [{"type": "draft_task", "draft_task": {"id": "cgt-mock-draft-1"}}])
                return 200, {"id": "cgt-mock-1080-1"}
            return 200, {
                "id": "cgt-mock-1080-1",
                "status": "succeeded",
                "usage": {"total_tokens": 489_743},
                "content": {"video_url": "https://example.invalid/mock1080.mp4"},
            }

        with (
            mock.patch.object(gen, "SIGNYL_DIR", str(self.tmp / ".signyl")),
            mock.patch.object(gen, "LEDGER_PATH", str(self.tmp / ".signyl" / "spend_ledger.jsonl")),
            mock.patch.object(gen, "LOCK_PATH", str(self.tmp / ".signyl" / "spend.lock")),
            mock.patch.object(gen, "INFLIGHT_DIR", str(self.tmp / ".signyl" / "spend_inflight")),
            mock.patch.object(gen, "_ark_call", side_effect=_fake_ark_promote),
            mock.patch.object(gen.urllib.request, "urlretrieve", side_effect=_fake_download),
            mock.patch.object(gen.time, "sleep", return_value=None),
            mock.patch.object(sys, "argv", ["gen.py", "video", "--unit", "G1", "--project-dir", str(proj), "--from-draft", "cgt-mock-draft-1"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            gen.main()

        prom_json = json.loads((proj / "takes" / "G1_1080p.json").read_text(encoding="utf-8"))
        self.assertEqual(prom_json["unit_id"], "G1")
        self.assertEqual(prom_json["plan_sha256"], expected_plan_sha)
        self.assertEqual(prom_json["prompt_sha256"], expected_prompt_sha)
        self.assertEqual(prom_json["draft_source_id"], "cgt-mock-draft-1")
        self.assertEqual(prom_json["request"]["resolution"], "1080p")

        # Keep Gemini 3.8 Flash TTS Voice Design, Lyria, ElevenLabs dry-runs 100% intact
        vd = self._run_gen(["voice-design", "--name", "Sal", "--description", "Warm baritone", "--project-dir", str(proj), "--dry-run"])
        self.assertEqual(vd.returncode, 0, vd.stderr)
        self.assertIn("gemini-3.8-flash-tts", vd.stdout)
        mu = self._run_gen(["music", "--provider", "lyria", "--prompt", "Warm acoustic guitar", "--out", str(proj / "m.wav"), "--dry-run"])
        self.assertEqual(mu.returncode, 0, mu.stderr)
        self.assertIn("lyria", mu.stdout)

    def test_gen_stills_from_plan_dry_run_wires_brand_kit_and_filter(self):
        proj = _make_compiled_project(self.tmp, aspect_ratio="9:16")

        p_all = self._run_gen(["stills-from-plan", "--project-dir", str(proj), "--dry-run"])
        self.assertEqual(p_all.returncode, 0, p_all.stderr)
        data = json.loads(p_all.stdout)
        self.assertTrue(data["dry_run"])
        self.assertEqual(data["count"], 2)
        self.assertEqual(data["size"], "1080x1920")
        self.assertAlmostEqual(data["est_total_usd"], 0.04)
        self.assertEqual(data["tasks"][0]["target"], "remake/redrawn/shot001.png")
        self.assertTrue(any("brand_bottle.jpg" in r for r in data["tasks"][0]["refs"]))

        p_one = self._run_gen(["stills-from-plan", "--project-dir", str(proj), "--only", "shot003", "--dry-run"])
        self.assertEqual(p_one.returncode, 0, p_one.stderr)
        data_one = json.loads(p_one.stdout)
        self.assertEqual(data_one["count"], 1)
        self.assertEqual(data_one["tasks"][0]["shot"], 3)
        self.assertEqual(data_one["tasks"][0]["target"], "remake/redrawn/shot003.png")

    # ── 3. amory_exec.py (`rea-video exec`) Tests ($0) ────────────────────────────────────
    def test_plan_cost_math_native_1080p_and_edge_cases(self):
        proj = _make_compiled_project(self.tmp / "spot20")
        rep = amory_exec.compute_plan_cost(proj)
        self.assertEqual(rep["units_count"], 2)
        self.assertEqual(rep["total_billable_s"], 20)
        self.assertTrue(all(u["final_resolution"] == "1080p" for u in rep["units"]))
        self.assertAlmostEqual(rep["totals"]["drafts_480p_usd"], 2.06, places=3)
        self.assertAlmostEqual(rep["totals"]["final_video_usd"], 11.46, places=3)
        self.assertEqual(rep["totals"]["seedvr2_upscale_usd"], 0.0)
        self.assertAlmostEqual(rep["totals"]["stills_usd"], 0.04, places=3)
        self.assertEqual(rep["watch"]["model"], "gemini-3.8-flash")
        self.assertEqual(rep["watch"]["fps"], 24.0)
        self.assertEqual(rep["watch"]["resolution"], "high")
        self.assertGreaterEqual(rep["totals"]["clean_pass_total_usd"], 13.5)
        self.assertLessEqual(rep["totals"]["clean_pass_total_usd"], 14.5)
        self.assertGreaterEqual(rep["totals"]["with_draft_reroll_buffer_usd"], 14.5)
        self.assertLessEqual(rep["totals"]["with_draft_reroll_buffer_usd"], 16.0)

        # Video-ref unit caps at 720p + SeedVR2 upscale
        proj_vref = _make_compiled_project(
            self.tmp / "spot_vref",
            units=[{
                "id": "G1",
                "shots": [1, 2],
                "start": 0.0,
                "end": 10.0,
                "ranges": [[0.0, 10.0]],
                "duration": 10.0,
                "generate_s": 10.0,
                "calls": 1,
                "call_s": 10,
                "mode": "multi_shot",
                "label": "ai_video",
                "strategy": "remix",
                "video_ref": "source",
                "refs": [{"tag": "@视频1", "part": 1, "ranges": [[0.0, 10.0]]}],
                "inputs": [{"kind": "text", "need": "yes"}, {"kind": "ref_video", "need": "yes"}],
                "draft": "Remix unit",
            }],
            prompts={"G1": "Remix prompt referencing @Video1."},
            image_tasks=[],
            strategy="remix",
            video_ref="source",
            duration=10.0,
        )
        rep_v = amory_exec.compute_plan_cost(proj_vref)
        self.assertEqual(rep_v["units"][0]["final_resolution"], "720p")
        self.assertAlmostEqual(rep_v["units"][0]["final_video_usd"], 1.40, places=3)
        self.assertAlmostEqual(rep_v["units"][0]["seedvr2_upscale_usd"], 0.14, places=3)

        # Zero-unit live-action / Remotion plan -> $0.00 video gen, no crash
        proj_zero = _make_compiled_project(
            self.tmp / "spot_shoot",
            units=[],
            prompts={},
            image_tasks=[],
            duration=15.0,
        )
        rep_z = amory_exec.compute_plan_cost(proj_zero)
        self.assertEqual(rep_z["units_count"], 0)
        self.assertEqual(rep_z["totals"]["drafts_480p_usd"], 0.0)
        self.assertEqual(rep_z["totals"]["final_video_usd"], 0.0)
        self.assertEqual(rep_z["totals"]["stills_usd"], 0.0)

    def test_amory_exec_subcommands_end_to_end_zero_spend(self):
        proj = _make_compiled_project(self.tmp)

        rc, out_json = self._invoke_exec([str(proj), "plan-cost", "--json"])
        self.assertEqual(rc, 0)
        pc = json.loads(out_json)
        self.assertEqual(pc["units_count"], 2)
        self.assertAlmostEqual(pc["totals"]["final_video_usd"], 11.46, places=3)

        rc, out_txt = self._invoke_exec([str(proj), "plan-cost"])
        self.assertEqual(rc, 0)
        self.assertIn("Native Final Video", out_txt)
        self.assertIn("gemini-3.8-flash", out_txt)

        # Verify subprocess-backed exec commands with real stdout inspection
        def _run_exec_cli(argv: list[str]) -> subprocess.CompletedProcess:
            code = (
                "import argparse, sys; "
                "from rea_video.integrations import amory_exec; "
                "ap = argparse.ArgumentParser(prog='rea-video'); "
                "sub = ap.add_subparsers(dest='cmd', required=True); "
                "amory_exec.register_exec_args(sub); "
                "ns = ap.parse_args(['exec', *sys.argv[1:]]); "
                "sys.exit(ns.func(ns))"
            )
            return subprocess.run(
                [sys.executable, "-c", code, *argv],
                capture_output=True, text=True, check=False, env=self.env, cwd=str(REPO_ROOT),
            )

        p_stills = _run_exec_cli([str(proj), "stills", "--dry-run"])
        self.assertEqual(p_stills.returncode, 0, p_stills.stderr)
        self.assertEqual(json.loads(p_stills.stdout)["count"], 2)

        p_draft = _run_exec_cli([str(proj), "drafts", "--unit", "G1", "--dry-run"])
        self.assertEqual(p_draft.returncode, 0, p_draft.stderr)
        self.assertEqual(_parse_dry_run_json(p_draft.stdout)["resolution"], "480p")

        p_drafts_all = _run_exec_cli([str(proj), "drafts", "--dry-run"])
        self.assertEqual(p_drafts_all.returncode, 0, p_drafts_all.stderr)
        self.assertIn("unit=G1", p_drafts_all.stdout)
        self.assertIn("unit=G2", p_drafts_all.stdout)

        # promote --dry-run MUST output native 1080p Flagship payload
        p_prom = _run_exec_cli([str(proj), "promote", "--unit", "G1", "--dry-run"])
        self.assertEqual(p_prom.returncode, 0, p_prom.stderr)
        prom_body = _parse_dry_run_json(p_prom.stdout)
        self.assertEqual(prom_body["resolution"], "1080p")
        self.assertEqual(prom_body["content"][0]["draft_task"]["id"], "DRY_DRAFT_G1")

        # promote live without succeeded draft -> MUST fail closed
        p_prom_fail = _run_exec_cli([str(proj), "promote", "--unit", "G1"])
        self.assertNotEqual(p_prom_fail.returncode, 0)
        self.assertIn("no succeeded 480p draft", p_prom_fail.stderr)

        # Add succeeded draft receipt -> promote resolves exact task_id automatically
        takes = proj / "takes"
        takes.mkdir(exist_ok=True)
        (takes / "G1_draft.json").write_text(json.dumps({
            "name": "G1_draft",
            "unit_id": "G1",
            "mode": "480p-draft",
            "status": "succeeded",
            "task_id": "cgt-real-draft-99",
            "request": {"duration": 10, "draft": True},
        }), encoding="utf-8")
        self.assertEqual(amory_exec.find_latest_draft_task_id(proj, "G1"), "cgt-real-draft-99")
        p_prom_real = _run_exec_cli([str(proj), "promote", "--unit", "G1", "--dry-run"])
        self.assertEqual(p_prom_real.returncode, 0, p_prom_real.stderr)
        self.assertEqual(_parse_dry_run_json(p_prom_real.stdout)["content"][0]["draft_task"]["id"], "cgt-real-draft-99")

        # Synthetic tiny clip -> test tiles, watch --dry-run, deliver (10-bit clean), recipe build
        take_mp4 = _make_tiny_mp4(takes / "G1_draft.mp4")
        p_tiles = _run_exec_cli([str(proj), "tiles", "--take", "G1_draft", "--every", "0.2"])
        self.assertEqual(p_tiles.returncode, 0, p_tiles.stderr)
        self.assertTrue((proj / "tiles" / "G1_draft_tiles.jpg").is_file())

        p_watch_def = _run_exec_cli([str(proj), "watch", str(take_mp4), "--dry-run"])
        self.assertEqual(p_watch_def.returncode, 0, p_watch_def.stderr)
        self.assertEqual(json.loads(p_watch_def.stdout)["model"], "gemini-3.8-flash")

        p_watch_hyd = _run_exec_cli([str(proj), "watch", str(take_mp4), "--model", "gemini-4-hydrogen", "--dry-run"])
        self.assertEqual(p_watch_hyd.returncode, 0, p_watch_hyd.stderr)
        self.assertEqual(json.loads(p_watch_hyd.stdout)["model"], "gemini-4-hydrogen")

        if shutil.which("ffmpeg"):
            master = proj / "deliverables" / "spot_master.mp4"
            p_del = _run_exec_cli([str(proj), "deliver", str(take_mp4), str(master)])
            self.assertEqual(p_del.returncode, 0, p_del.stderr)
            del_info = json.loads(p_del.stdout)
            self.assertEqual(del_info["status"], "OK_CLEAN_10BIT")
            self.assertGreaterEqual(del_info["bit_depth"], 10)
            self.assertTrue(del_info["meta_clean"])

        p_rec = _run_exec_cli([str(proj), "recipe", "build"])
        self.assertEqual(p_rec.returncode, 0, p_rec.stderr)
        self.assertTrue((proj / "recipe.json").is_file())
        self.assertTrue((proj / "RECIPE.md").is_file())

    def test_exec_drafts_and_promote_concurrency_and_chain_order(self):
        units = [
            {
                "id": f"G{i}",
                "shots": [i],
                "start": float((i - 1) * 6),
                "end": float(i * 6),
                "ranges": [[float((i - 1) * 6), float(i * 6)]],
                "duration": 6.0,
                "generate_s": 6.0,
                "calls": 1,
                "call_s": 6,
                "mode": "multi_shot",
                "label": "ai_video",
                "strategy": "keyframes",
                "video_ref": "none",
                "refs": [],
                "inputs": [{"kind": "text", "need": "yes"}],
                "draft": f"Draft G{i}",
            }
            for i in (1, 2, 3)
        ]
        prompts = {f"G{i}": f"Shot {i}: Crisp handheld tracking beat." for i in (1, 2, 3)}
        proj = _make_compiled_project(self.tmp / "conc", units=units, prompts=prompts, duration=18.0)

        # Register succeeded 480p drafts for promote
        takes = proj / "takes"
        takes.mkdir(exist_ok=True)
        for i in (1, 2, 3):
            (takes / f"G{i}_draft.json").write_text(json.dumps({
                "name": f"G{i}_draft", "unit_id": f"G{i}", "mode": "480p-draft",
                "status": "succeeded", "task_id": f"cgt-d-{i}", "request": {"duration": 6, "draft": True},
            }), encoding="utf-8")

        # 1. Verify _partition_unit_waves dependency wave grouping
        chained_units = [
            dict(units[0]),
            dict(units[1], refs=[{"tag": "@图片1", "path": "takes/G1_last.png"}]),
            dict(units[2]),
        ]
        waves = amory_exec._partition_unit_waves(chained_units, return_last_frame=False)
        self.assertEqual([[u["id"] for u in w] for w in waves], [["G1", "G3"], ["G2"]])
        seq_waves = amory_exec._partition_unit_waves(units, return_last_frame=True)
        self.assertEqual([[u["id"] for u in w] for w in seq_waves], [["G1"], ["G2"], ["G3"]])

        # 2. Verify live drafts run concurrently across independent units
        lock = threading.Lock()
        inflight = 0
        max_inflight = 0
        order: list[str] = []

        def _fake_run(script_name: str, argv: list[str], *, capture: bool = False) -> int:
            nonlocal inflight, max_inflight
            uid = argv[argv.index("--unit") + 1]
            with lock:
                inflight += 1
                max_inflight = max(max_inflight, inflight)
                order.append(uid)
            time.sleep(0.18)
            with lock:
                inflight -= 1
            return 0

        with mock.patch.object(amory_exec, "_run_script", side_effect=_fake_run):
            t0 = time.monotonic()
            rc, _ = self._invoke_exec([str(proj), "drafts", "--workers", "4"])
            dt = time.monotonic() - t0
        self.assertEqual(rc, 0)
        self.assertGreaterEqual(max_inflight, 2, f"Expected concurrent drafts, max_inflight={max_inflight}")
        self.assertLess(dt, 0.48, f"Expected parallel wall clock (<0.48s), got {dt:.2f}s")
        self.assertEqual(set(order), {"G1", "G2", "G3"})

        # 3. Verify live promote runs concurrently when independent, sequential when --return-last-frame
        max_inflight = 0
        order.clear()
        with mock.patch.object(amory_exec, "_run_script", side_effect=_fake_run):
            t0 = time.monotonic()
            rc, _ = self._invoke_exec([str(proj), "promote", "--workers", "4"])
            dt = time.monotonic() - t0
        self.assertEqual(rc, 0)
        self.assertGreaterEqual(max_inflight, 2)
        self.assertLess(dt, 0.48)

        max_inflight = 0
        order.clear()
        with mock.patch.object(amory_exec, "_run_script", side_effect=_fake_run):
            rc, _ = self._invoke_exec([str(proj), "promote", "--return-last-frame", "--workers", "4"])
        self.assertEqual(rc, 0)
        self.assertEqual(max_inflight, 1)
        self.assertEqual(order, ["G1", "G2", "G3"])

        # 4. Verify --dry-run stays sequential & deterministic
        max_inflight = 0
        order.clear()
        with mock.patch.object(amory_exec, "_run_script", side_effect=_fake_run):
            rc, _ = self._invoke_exec([str(proj), "drafts", "--dry-run", "--workers", "4"])
        self.assertEqual(rc, 0)
        self.assertEqual(max_inflight, 1)
        self.assertEqual(order, ["G1", "G2", "G3"])

    def test_stills_from_plan_waves_concurrency_and_atomic_spend(self):
        gen = _load_script_module("amory_gen_conc_test", GEN_PY)
        brand_plate = self.tmp / "plate.jpg"
        brand_plate.write_bytes(b"\xff\xd8\xff\xe0PLATE")
        tasks = [
            {
                "shot": 1, "role": "first_frame", "method": "t2i", "image_ref": "none",
                "refs": [f"`{brand_plate.name}` (product)"],
                "prompt": "Shot 1 anchor hero frame.", "target": "remake/redrawn/shot001.png",
            },
            {
                "shot": 2, "role": "first_frame", "method": "t2i", "image_ref": "none",
                "refs": [f"`{brand_plate.name}` (product)"],
                "prompt": "Shot 2 wide grove frame.", "target": "remake/redrawn/shot002.png",
            },
            {
                "shot": 4, "role": "first_frame", "method": "t2i", "image_ref": "none",
                "refs": [f"`{brand_plate.name}` (product)"],
                "prompt": "Shot 4 crowd ridge frame.", "target": "remake/redrawn/shot004.png",
            },
            {
                "shot": 3, "role": "first_frame", "method": "i2i", "image_ref": "none",
                "refs": ["anchor frame from shot #1 (locks farmer look)", f"`{brand_plate.name}` (product)"],
                "prompt": "Shot 3 farmer reaction referencing shot 1 anchor.", "target": "remake/redrawn/shot003.png",
            },
            {
                "shot": 1, "role": "last_frame", "method": "i2i", "image_ref": "none",
                "refs": ["this shot's generated first frame"],
                "prompt": "Shot 1 end state.", "target": "remake/redrawn/G1_last.png",
            },
        ]

        waves = gen._partition_still_waves(tasks)
        self.assertEqual(len(waves), 2)
        self.assertEqual([t["target"] for t in waves[0]], [
            "remake/redrawn/shot001.png",
            "remake/redrawn/shot002.png",
            "remake/redrawn/shot004.png",
        ])
        self.assertEqual([t["target"] for t in waves[1]], [
            "remake/redrawn/shot003.png",
            "remake/redrawn/G1_last.png",
        ])

        proj = _make_compiled_project(self.tmp / "stills_conc", image_tasks=tasks, brand_plate=brand_plate)
        (proj / "spend.json").write_text(json.dumps({"approved_by_user": True, "cap_usd": 5.0, "spent_usd": 0.0, "entries": []}), encoding="utf-8")

        signyl_dir = self.tmp / "signyl_conc"
        signyl_dir.mkdir(exist_ok=True)
        lock = threading.Lock()
        inflight = 0
        max_inflight = 0
        seen_bodies: dict[str, dict] = {}

        def _fake_ark(method, path, body=None, timeout=180):
            nonlocal inflight, max_inflight
            with lock:
                inflight += 1
                max_inflight = max(max_inflight, inflight)
                seen_bodies[body["prompt"]] = dict(body)
            time.sleep(0.15)
            with lock:
                inflight -= 1
            return 200, {"data": [{"url": f"https://example.invalid/{hashlib.md5(body['prompt'].encode()).hexdigest()}.png"}]}

        def _fake_dl(url, dst):
            Path(dst).write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNGDATA")
            return dst, None

        ns = argparse.Namespace(project_dir=str(proj), only="", size=None, overwrite=False, workers=4, dry_run=False)
        with (
            mock.patch.object(gen, "SIGNYL_DIR", str(signyl_dir)),
            mock.patch.object(gen, "LEDGER_PATH", str(signyl_dir / "spend_ledger.jsonl")),
            mock.patch.object(gen, "LOCK_PATH", str(signyl_dir / "spend.lock")),
            mock.patch.object(gen, "INFLIGHT_DIR", str(signyl_dir / "spend_inflight")),
            mock.patch.object(gen, "_ark_call", side_effect=_fake_ark),
            mock.patch.object(gen.urllib.request, "urlretrieve", side_effect=_fake_dl),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            t0 = time.monotonic()
            gen.cmd_stills_from_plan(ns)
            dt = time.monotonic() - t0

        self.assertGreaterEqual(max_inflight, 2, f"Expected concurrent Wave 1 stills, max_inflight={max_inflight}")
        self.assertLess(dt, 0.65, f"Expected 2 parallel waves (<0.65s), got {dt:.2f}s")
        # Wave 2 tasks MUST have wired Wave 1's generated shot001.png on disk
        shot3_sc = json.loads((proj / "remake" / "redrawn" / "shot003.json").read_text(encoding="utf-8"))
        self.assertTrue(any(r.endswith("shot001.png") for r in shot3_sc["refs"]), shot3_sc["refs"])
        last1_sc = json.loads((proj / "remake" / "redrawn" / "G1_last.json").read_text(encoding="utf-8"))
        self.assertTrue(any(r.endswith("shot001.png") for r in last1_sc["refs"]), last1_sc["refs"])

        # Atomic spend integrity: 5 stills x $0.02 = $0.10, zero lost updates
        sp = json.loads((proj / "spend.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(sp["spent_usd"], 0.10, places=4)
        self.assertEqual(len(sp["entries"]), 5)
        ledger_lines = [ln for ln in (signyl_dir / "spend_ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(ledger_lines), 5)

    def test_stills_from_plan_compiled_image_prompts_seal_and_tamper(self):
        gen = _load_script_module("amory_gen_seal_test", GEN_PY)
        p1 = "Raw 35mm documentary still of a solitary runner pausing on a sunlit limestone ridge."
        p2 = "Handheld close-up of dusty trail shoes on cracked pale gravel under bright noon sun."
        tasks = [
            {
                "id": "shot001", "shot": 1, "role": "first_frame", "method": "t2i", "image_ref": "none",
                "refs": [], "prompt": p1, "prompt_source": "image_prompts.json",
                "prompt_sha256": _sha256_text(p1), "target": "remake/redrawn/shot001.png",
            },
            {
                "id": "shot002", "shot": 2, "role": "first_frame", "method": "t2i", "image_ref": "none",
                "refs": [], "prompt": p2, "prompt_source": "image_prompts.json",
                "prompt_sha256": _sha256_text(p2), "target": "remake/redrawn/shot002.png",
            },
        ]
        proj = _make_compiled_project(self.tmp / "stills_sealed", image_tasks=tasks)
        image_prompts = {"shot001": p1, "shot002": p2}
        (proj / "remake" / "image_prompts.json").write_text(json.dumps(image_prompts, indent=2) + "\n", encoding="utf-8")
        plan_path = proj / "remake" / "plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        plan["image_prompts_sha256"] = hashlib.sha256(
            json.dumps(image_prompts, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        plan = _sign_plan(plan)
        plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        (proj / "spend.json").write_text(
            json.dumps({"approved_by_user": True, "cap_usd": 5.0, "spent_usd": 0.0, "entries": []}),
            encoding="utf-8",
        )

        signyl_dir = self.tmp / "signyl_seal"
        signyl_dir.mkdir(exist_ok=True)
        seen_prompts: list[str] = []

        def _fake_ark(method, path, body=None, timeout=180):
            seen_prompts.append(body["prompt"])
            return 200, {"data": [{"url": f"https://example.invalid/{hashlib.md5(body['prompt'].encode()).hexdigest()}.png"}]}

        def _fake_dl(url, dst):
            Path(dst).write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNGDATA")
            return dst, None

        # 1. Valid sealed remake/image_prompts.json must execute cleanly via compute_prompt_sha256
        ns = argparse.Namespace(project_dir=str(proj), only="", size=None, overwrite=False, workers=2, dry_run=False)
        with (
            mock.patch.object(gen, "SIGNYL_DIR", str(signyl_dir)),
            mock.patch.object(gen, "LEDGER_PATH", str(signyl_dir / "spend_ledger.jsonl")),
            mock.patch.object(gen, "LOCK_PATH", str(signyl_dir / "spend.lock")),
            mock.patch.object(gen, "INFLIGHT_DIR", str(signyl_dir / "spend_inflight")),
            mock.patch.object(gen, "_ark_call", side_effect=_fake_ark),
            mock.patch.object(gen.urllib.request, "urlretrieve", side_effect=_fake_dl),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            gen.cmd_stills_from_plan(ns)
        self.assertEqual(set(seen_prompts), {p1, p2})
        self.assertTrue((proj / "remake" / "redrawn" / "shot001.png").is_file())
        self.assertTrue((proj / "remake" / "redrawn" / "shot002.png").is_file())

        # 2. Tampering with remake/image_prompts.json after plan seal must fail closed
        tampered = dict(image_prompts, shot001="Hand-edited off-plan prompt bypassing compiler.")
        (proj / "remake" / "image_prompts.json").write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")
        ns_over = argparse.Namespace(project_dir=str(proj), only="1", size=None, overwrite=True, workers=1, dry_run=False)
        with (
            mock.patch.object(gen, "SIGNYL_DIR", str(signyl_dir)),
            mock.patch.object(gen, "LEDGER_PATH", str(signyl_dir / "spend_ledger.jsonl")),
            mock.patch.object(gen, "LOCK_PATH", str(signyl_dir / "spend.lock")),
            mock.patch.object(gen, "INFLIGHT_DIR", str(signyl_dir / "spend_inflight")),
            mock.patch.object(gen, "_ark_call", side_effect=_fake_ark),
            mock.patch.object(gen.urllib.request, "urlretrieve", side_effect=_fake_dl),
            self.assertRaises(SystemExit) as ctx,
        ):
            gen.cmd_stills_from_plan(ns_over)
        self.assertIn("STILL PROMPT TAMPER DETECTED", str(ctx.exception))

    def test_exec_assets_tournament_drafts_judge_approve_and_winner_promote(self):
        gen = _load_script_module("amory_gen_assets_test", GEN_PY)
        prod_plate = self.tmp / "studio_prod.png"
        prod_plate.write_bytes(b"\x89PNG\r\n\x1a\nPROD")
        p1 = "Shot 1 (0-4s): Technician strides across workshop. Shot 2 (4-8s): Hands lift precision gauge. No BGM."
        p2 = "Shot 3 (0-4s): Macro glide across precision watch dial under key light. No BGM."
        units = [
            {
                "id": "G1", "shots": [1, 2], "start": 0.0, "end": 8.0, "ranges": [[0.0, 8.0]],
                "duration": 8.0, "generate_s": 8.0, "calls": 1, "call_s": 8,
                "mode": "multi_shot", "label": "ai_video", "strategy": "assets", "video_ref": "none",
                "refs": [
                    {"tag": "@图片1", "user": True, "path": "remake/assets/cast_a.png", "what": "Technician"},
                    {"tag": "@图片2", "user": True, "path": "remake/assets/loc_s1.png", "what": "Workshop"},
                ],
                "inputs": [{"kind": "text", "need": "yes"}, {"kind": "ref_image", "need": "yes"}],
                "draft": "Draft G1",
            },
            {
                "id": "G2", "shots": [3], "start": 8.0, "end": 12.0, "ranges": [[8.0, 12.0]],
                "duration": 4.0, "generate_s": 4.0, "calls": 1, "call_s": 4,
                "mode": "single_shot", "label": "ai_video", "strategy": "assets", "video_ref": "none",
                "refs": [
                    {"tag": "@图片1", "user": True, "path": "remake/assets/loc_s2.png", "what": "Macro bench"},
                    {"tag": "@图片2", "user": True, "path": str(prod_plate), "what": "Hero watch"},
                ],
                "inputs": [{"kind": "text", "need": "yes"}, {"kind": "ref_image", "need": "yes"}],
                "draft": "Draft G2",
            },
        ]
        image_tasks = [
            {"id": "cast_a", "shot": 1, "role": "cast_plate", "method": "t2i", "image_ref": "none",
             "refs": [], "product_refs": [], "prompt": "Naturalistic portrait of technician.", "target": "remake/assets/cast_a.png"},
            {"id": "loc_s1", "shot": 1, "role": "location_plate", "method": "t2i", "image_ref": "none",
             "refs": [], "product_refs": [], "prompt": "Empty sunlit workshop wide plate.", "target": "remake/assets/loc_s1.png"},
            {"id": "loc_s2", "shot": 3, "role": "location_plate", "method": "i2i", "image_ref": "none",
             "refs": ["`remake/assets/loc_s1.png` (primary location plate)"], "product_refs": [],
             "prompt": "Empty macro bench matching primary sunlight.", "target": "remake/assets/loc_s2.png"},
        ]
        proj = _make_compiled_project(
            self.tmp / "assets_spot",
            units=units,
            prompts={"G1": p1, "G2": p2},
            image_tasks=image_tasks,
            strategy="assets",
            duration=12.0,
            brand_plate=prod_plate,
        )

        # 1. Still waves partition Wave-2 loc_s2 strictly after Wave-1 (cast_a + loc_s1) and dry-run wires anchor!
        waves = gen._partition_still_waves(image_tasks)
        self.assertEqual(len(waves), 2)
        self.assertEqual({t["id"] for t in waves[0]}, {"cast_a", "loc_s1"})
        self.assertEqual([t["id"] for t in waves[1]], ["loc_s2"])
        p_stills = self._run_gen(["stills-from-plan", "--project-dir", str(proj), "--dry-run"])
        self.assertEqual(p_stills.returncode, 0, p_stills.stderr)
        st_json = json.loads(p_stills.stdout)
        loc2_dry = next(t for t in st_json["tasks"] if t["target"] == "remake/assets/loc_s2.png")
        self.assertTrue(any(r.endswith("remake/assets/loc_s1.png") for r in loc2_dry["refs"]), loc2_dry["refs"])
        self.assertFalse(any("studio_prod.png" in r for r in loc2_dry["refs"]))

        # 2. Materialize plates + seal via approve-assets + verify tamper detection
        (proj / "remake" / "assets").mkdir(parents=True, exist_ok=True)
        for nm in ("cast_a.png", "loc_s1.png", "loc_s2.png"):
            (proj / "remake" / "assets" / nm).write_bytes(b"\x89PNG\r\n\x1a\n" + nm.encode())
        rc_aa, out_aa = self._invoke_exec([str(proj), "approve-assets"])
        self.assertEqual(rc_aa, 0, out_aa)
        self.assertTrue((proj / "remake" / "approved_assets.json").is_file())
        rc_chk, _ = self._invoke_exec([str(proj), "approve-assets", "--check"])
        self.assertEqual(rc_chk, 0)

        # 3. plan-cost includes 2x 480p tournament totals
        rc_pc, out_pc = self._invoke_exec([str(proj), "plan-cost", "--json"])
        self.assertEqual(rc_pc, 0)
        pc_data = json.loads(out_pc)
        self.assertAlmostEqual(pc_data["totals"]["tournament_2x_drafts_usd"], pc_data["totals"]["drafts_480p_usd"] * 2, places=4)
        self.assertGreater(pc_data["totals"]["with_2x_tournament_total_usd"], pc_data["totals"]["clean_pass_total_usd"])

        # 4. In `assets` mode, `exec drafts --dry-run` defaults to 2 parallel takes (A & B) per unit (4 calls total)
        seen_argv: list[list[str]] = []
        def _cap_draft(script_name: str, argv: list[str], *, capture: bool = False) -> int:
            seen_argv.append(list(argv))
            return 0
        with mock.patch.object(amory_exec, "_run_script", side_effect=_cap_draft):
            rc_dr, _ = self._invoke_exec([str(proj), "drafts", "--dry-run"])
        self.assertEqual(rc_dr, 0)
        self.assertEqual(len(seen_argv), 4)
        take_names = [a[1] for a in seen_argv]
        self.assertEqual(take_names, ["G1_A_draft", "G1_B_draft", "G2_A_draft", "G2_B_draft"])

        # 5. Create succeeded draft takes A & B for G1 -> run `judge` (mocked watch.py picking B) -> `promote` picks B!
        takes_dir = proj / "takes"
        takes_dir.mkdir(exist_ok=True)
        for lbl, tid in (("A", "cgt-g1-take-a"), ("B", "cgt-g1-take-b")):
            mp4 = _make_tiny_mp4(takes_dir / f"G1_{lbl}_draft.mp4", dur_s=0.4)
            (takes_dir / f"G1_{lbl}_draft.json").write_text(json.dumps({
                "name": f"G1_{lbl}_draft", "unit_id": "G1", "task_id": tid,
                "status": "succeeded", "mode": "480p-draft", "output_file": str(mp4),
                "request": {"draft": True, "duration": 8},
            }), encoding="utf-8")

        rc_jd, out_jd = self._invoke_exec([str(proj), "judge", "--unit", "G1", "--dry-run"])
        self.assertEqual(rc_jd, 0)
        jd_data = json.loads(out_jd)
        self.assertEqual(jd_data["judge_model"], "gemini-4-hydrogen")
        self.assertEqual([t["label"] for t in jd_data["units"][0]["takes"]], ["A", "B"])

        def _fake_watch(script_name: str, argv: list[str], *, capture: bool = False) -> int:
            self.assertEqual(script_name, "watch.py")
            out_idx = argv.index("--out") + 1
            Path(argv[out_idx]).write_text(
                'TAKE A drags slightly. TAKE B has lively motion and crisp sound.\n'
                '{"winner": "B", "confidence": "high", "reroll_needed": false, "reason": "Clean motion and audio"}\n',
                encoding="utf-8",
            )
            return 0

        with mock.patch.object(amory_exec, "_run_script", side_effect=_fake_watch):
            rc_j, _ = self._invoke_exec([str(proj), "judge", "--unit", "G1"])
        self.assertEqual(rc_j, 0)
        tw = json.loads((proj / "cuts" / "tournament_winners.json").read_text(encoding="utf-8"))
        self.assertEqual(tw["winners"]["G1"]["winner"], "B")
        self.assertEqual(tw["winners"]["G1"]["task_id"], "cgt-g1-take-b")

        # Promote automatically picks judged winner `cgt-g1-take-b` (even if A has a newer mtime!)
        os.utime(takes_dir / "G1_A_draft.json", (time.time() + 100, time.time() + 100))
        self.assertEqual(amory_exec.find_latest_draft_task_id(proj, "G1"), "cgt-g1-take-b")
        pr_proc = subprocess.run(
            [sys.executable, "-m", "rea_video.cli", "exec", str(proj), "promote", "--unit", "G1", "--dry-run"],
            capture_output=True, text=True, check=False, env=self.env, cwd=str(REPO_ROOT),
        )
        self.assertEqual(pr_proc.returncode, 0, pr_proc.stderr)
        self.assertIn("cgt-g1-take-b", pr_proc.stdout)
        self.assertIn('"resolution": "1080p"', pr_proc.stdout)


if __name__ == "__main__":
    unittest.main()
