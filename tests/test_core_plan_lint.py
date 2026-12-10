"""Core tests for Gemini 3.8 Flash defaults, English Seedance 2.5 linting, compiled remake/plan.json,
and N=0 / N=1 / N>1 / shoot / code planning robustness (zero paid API calls)."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rea_video import cli, gemini, generation
from rea_video.plan import Planner


def _make_shot(
    idx: int,
    start: float,
    end: float,
    label: str = "ai_video",
    desc: str = "Wide sunlit olive grove pan",
    assets: dict | None = None,
) -> dict:
    return {
        "id": f"shot_{idx:03d}",
        "index": idx,
        "start": start,
        "end": end,
        "duration": round(end - start, 3),
        "start_frame": int(start * 24),
        "end_frame": int(end * 24),
        "transition_in": "start" if idx == 1 else "cut",
        "features": {
            "camera": "smooth_move",
            "camera_traj": "push_in",
            "motion_regime": "smooth",
        },
        "faces": 0.0,
        "aspects": {},
        "overlay": {},
        "text": {"tracks": [], "text_coverage": 0.0, "items": []},
        "layers": [],
        "embedded_assets": [],
        "deterministic": {
            "probs": {label: 0.95},
            "evidence": ["synthetic test shot"],
            "facts": {"temporal_family": "dynamic"},
        },
        "base": {
            "label": label,
            "label_zh": label,
            "confidence": 0.95,
            "probs": {label: 0.95},
            "decided_by": "user",
            "evidence": [],
            "seen": [],
            "measured": [],
        },
        "user": {"label": label, "note": "test"},
        "vlm": {
            "label_probs": {label: 0.95},
            "description": desc,
            "video_prompt_en": desc,
            "motion_prompt_en": "Camera tracks forward across the sunlit grove",
        },
        "assets": {} if assets is None else assets,
    }


def _make_breakdown(
    shots: list[dict],
    source_path: str = "",
    aspect_ratio: str = "16:9",
    compose_meta: dict | None = None,
    lang: str = "en",
) -> dict:
    dur = round(sum(s["duration"] for s in shots), 3)
    b: dict = {
        "schema": "rea_video.breakdown.v1",
        "tool": {"name": "rea-video", "version": "test"},
        "lang": lang,
        "source": {
            "path": source_path,
            "filename": Path(source_path).name if source_path else "composed.mp4",
            "width": 1920 if aspect_ratio == "16:9" else 1080,
            "height": 1080 if aspect_ratio == "16:9" else 1920,
            "fps": 24.0,
            "duration": dur,
            "vcodec": "h264",
            "aspect_ratio": aspect_ratio,
            "has_audio": False,
            "rotation": 0,
        },
        "provenance": {},
        "summary": {},
        "audio": {"has_audio": False},
        "global_layers": {},
        "whole_video_vlm": None,
        "shots": shots,
        "analysis": {"vlm": {"used": False, "requested": False, "status": "off"}, "ocr": False, "seconds": 0.0},
        "assets": {"storyboard": "storyboard.jpg"},
        "platform_meta": {},
        "stems": {},
        "speech": {},
        "speakers": {},
    }
    if compose_meta is not None:
        b["compose_meta"] = compose_meta
    return b


def _verify_plan_self_hash(test: unittest.TestCase, plan_data: dict) -> None:
    expected = plan_data["plan_sha256"]
    test.assertIsInstance(expected, str)
    test.assertEqual(len(expected), 64)
    without = {k: v for k, v in plan_data.items() if k != "plan_sha256"}
    actual = hashlib.sha256(
        json.dumps(without, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    test.assertEqual(actual, expected)


class TestGeminiDefaultsAndRouting(unittest.TestCase):
    def test_default_model_and_interactions_routing(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("REA_GEMINI_MODEL", None)
            self.assertEqual(gemini.DEFAULT_MODEL, "gemini-3.8-flash")

            c_default = gemini.GeminiClient(key="fake-key")
            self.assertEqual(c_default.model, "gemini-3.8-flash")
            self.assertTrue(c_default._uses_interactions())

            for m in ("gemini-3.8-flash", "gemini-4-hydrogen", "gemini-4-neon", "models/gemini-3.8-flash"):
                self.assertTrue(gemini.GeminiClient(model=m, key="fake-key")._uses_interactions(), m)

            for m in ("gemini-3.7-flash", "gemini-2.5-flash"):
                self.assertFalse(gemini.GeminiClient(model=m, key="fake-key")._uses_interactions(), m)

            os.environ["REA_GEMINI_MODEL"] = "gemini-4-hydrogen"
            c_env = gemini.GeminiClient(key="fake-key")
            self.assertEqual(c_env.model, "gemini-4-hydrogen")
            self.assertTrue(c_env._uses_interactions())

    def test_ask_json_routes_to_v1_interactions_without_network(self):
        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "frame.jpg"
            img.write_bytes(b"\xff\xd8\xff\xd9")

            seen_calls: list[tuple[str, str, dict]] = []

            def fake_call(client_self, method, url, data=None, headers=None, timeout=120.0):
                seen_calls.append((method, url, json.loads(data.decode("utf-8")) if data else {}))
                resp = {
                    "steps": [
                        {"type": "model_output", "content": [{"type": "text", "text": '{"ok": true, "model": "3.8"}'}]}
                    ]
                }
                return {}, json.dumps(resp).encode("utf-8")

            with mock.patch.object(gemini.GeminiClient, "_call", fake_call):
                c = gemini.GeminiClient(model="gemini-3.8-flash", key="fake-key")
                out = c.ask_json("Return JSON", [(img, "image/jpeg")])

            self.assertEqual(out, {"ok": True, "model": "3.8"})
            self.assertEqual(len(seen_calls), 1)
            method, url, payload = seen_calls[0]
            self.assertEqual(method, "POST")
            self.assertEqual(url, "https://generativelanguage.googleapis.com/v1/interactions")
            self.assertEqual(payload["model"], "gemini-3.8-flash")
            self.assertIs(payload["store"], False)

    def test_repo_env_and_user_prefs_defaults(self):
        env_file = Path("/Users/ben/rea-video/.env")
        env_text = env_file.read_text(encoding="utf-8")
        self.assertIn("REA_GEMINI_MODEL=gemini-3.8-flash", env_text)

        prefs_file = Path("/Users/ben/.rea-video/prefs.json")
        prefs = json.loads(prefs_file.read_text(encoding="utf-8"))
        self.assertEqual(prefs.get("lang"), "en")
        self.assertEqual(prefs.get("engine"), "seedance-2.5")
        self.assertEqual(prefs.get("vlm"), "on")


class TestEnglishSeedanceLinting(unittest.TestCase):
    def test_max_en_words_lint(self):
        planner = Planner()
        for model_id in ("seedance-2.5", "seedance-2.5-flash"):
            with self.subTest(model_id=model_id):
                notes = planner.prompting[model_id]
                self.assertEqual(notes["lint"]["max_en_words"], 1000)

                ok_text = " ".join(["sunlit"] * 1000)
                self.assertEqual(generation.lint_prompt(ok_text, 0, 0, notes), [])

                too_long = " ".join(["sunlit"] * 1001)
                errs = generation.lint_prompt(too_long, 0, 0, notes)
                self.assertEqual(len(errs), 1)
                self.assertIn("1001", errs[0])
                self.assertIn("1000", errs[0])

    def test_english_omni_ref_edit_trigger_and_negative_prompt_rules(self):
        planner = Planner()
        for model_id in ("seedance-2.5", "seedance-2.5-flash"):
            with self.subTest(model_id=model_id):
                notes = planner.prompting[model_id]
                for phrase, n_img, n_vid in (
                    ("Edit video 1 to add morning mist over the grove.", 1, 1),
                    ("Replace the video background with sunset light.", 1, 0),
                    ("Extend video 1 by four seconds of table pouring.", 0, 1),
                    ("Modify the video grading to warmer amber tones.", 1, 0),
                ):
                    with_refs = generation.lint(phrase, n_images=n_img, n_videos=n_vid, notes=notes)
                    self.assertTrue(any(lv == "warn" for lv, _ in with_refs), f"Expected warn for {phrase}: {with_refs}")
                    self.assertFalse(any(lv == "error" for lv, _ in with_refs), f"Unexpected error for {phrase}: {with_refs}")

                    without_refs = generation.lint(phrase, n_images=0, n_videos=0, notes=notes)
                    self.assertFalse(any(lv == "warn" for lv, _ in without_refs), f"Expected no edit-trigger warn without refs: {without_refs}")

                clean = "Image 1 shows the glass olive oil bottle on stone. Camera tracks in smoothly. No BGM, no subtitles."
                self.assertEqual(generation.lint(clean, n_images=1, n_videos=0, notes=notes), [])

                for bad in (
                    "Olive bottle on stone table --no subtitles",
                    "--NO watermark on screen",
                    "Golden hour pour. Negative prompt: blurry hands, distorted label",
                    "Warm kitchen scene. negative prompt: text overlays",
                ):
                    res = generation.lint(bad, n_images=0, n_videos=0, notes=notes)
                    self.assertTrue(any(lv == "error" for lv, _ in res), f"Expected error for {bad}")

    def test_slowmo_drift_adverb_lint_in_frames_strategy(self):
        notes = Planner().prompting["seedance-2.5"]

        for drift_prompt in (
            "Camera slowly pushes toward the olive bottle on the wooden table.",
            "Morning mist lazily rises through the Tuscan olive trees.",
            "A hand languidly reaches for the glass carafe.",
            "The wooden cap sluggishly rotates open.",
            "Sunlight gently drifts across the terracotta tiles.",
        ):
            res_frames = generation.lint(drift_prompt, 0, 0, notes, strategy="frames")
            self.assertTrue(any(lv == "warn" for lv, _ in res_frames), f"Expected frames slow-mo warn for: {drift_prompt}")

            res_kf = generation.lint(drift_prompt, 0, 0, notes, strategy="keyframes")
            self.assertFalse(any("slow-motion" in msg.lower() or "慢动作" in msg for _, msg in res_kf))

        for explicit in (
            "Shot in 120 fps slow motion: golden oil slowly arcs into the ceramic bowl.",
            "High-speed 60 fps macro: droplets gently drift past the rim.",
            "Bullet time slow-mo orbit as the leaves slowly turn.",
        ):
            res = generation.lint(explicit, 0, 0, notes, strategy="frames")
            self.assertEqual(res, [], f"Unexpected warning for explicit slow-mo intent: {res}")


class TestCompiledPlanArtifactAndModes(unittest.TestCase):
    def test_plan_generation_n0_original_handles_missing_assets_and_frames_strategy(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            shots = [
                _make_shot(1, 0.0, 4.0, desc="Establishing aerial over coastal oil rig at dawn", assets={}),
                _make_shot(2, 4.0, 8.0, desc="Close-up of solar glass panels unfolding in sunlight", assets={}),
                _make_shot(3, 8.0, 12.0, desc="Wide shot of community wind turbines turning cleanly", assets={}),
            ]
            b = _make_breakdown(shots, source_path="", aspect_ratio="16:9", compose_meta={"n_refs": 0})
            pl = Planner()
            model = pl.models["seedance-2.5"]
            notes = pl.prompting["seedance-2.5"]

            intent = generation.clean_intent({"model": "seedance-2.5", "mode": "ai", "image_ref": "none"})
            g = generation.plan_generation(
                b, model, intent, new_scene={1}, style={"en": "Horizontal 16:9"}, skip=set(), notes=notes, out=tmp_path
            )
            self.assertEqual(g["strategy"], "keyframes")
            self.assertEqual(g["video_ref"], "none")
            self.assertTrue(1 <= len(g["units"]) <= 2)
            self.assertTrue((tmp_path / "remake" / "plan.json").is_file())

            # Frames strategy must also succeed with empty assets={} (no KeyError)
            intent_frames = generation.clean_intent(
                {"model": "seedance-2.5", "mode": "ai", "strategy": "frames", "video_ref": "none", "image_ref": "none"}
            )
            g_frames = generation.plan_generation(
                b, model, intent_frames, new_scene={1}, style={"en": "Horizontal 16:9"}, skip=set(), notes=notes
            )
            self.assertEqual(g_frames["strategy"], "frames")
            self.assertEqual(len(g_frames["units"]), 3)
            for u in g_frames["units"]:
                self.assertTrue(any(inp["kind"] == "first_frame" for inp in u["inputs"]))

    def test_cli_plan_n_gt_1_multi_ref_compiles_plan_json_and_verifies_sha256(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            prod_img = tmp_path / "brasi_bottle.jpg"
            prod_img.write_bytes(b"\xff\xd8\xff\xd9")

            shots = [
                _make_shot(i, (i - 1) * 3.0, i * 3.0, desc=f"Shot {i} olive grove table action", assets={"first_frame": "", "last_frame": ""})
                for i in range(1, 7)
            ]
            b = _make_breakdown(shots, source_path="", aspect_ratio="16:9", compose_meta={"n_refs": 2, "composition_kind": "multi_ref"})
            (tmp_path / "breakdown.json").write_text(json.dumps(b), encoding="utf-8")
            generation.save_intent(
                tmp_path,
                generation.clean_intent({
                    "model": "seedance-2.5",
                    "mode": "ai",
                    "video_ref": "none",
                    "image_ref": "none",
                    "swaps": [{"from": "generic bottle", "to": "Brasi 350ml bottle", "image": str(prod_img)}],
                    "adapt": [],
                }),
            )

            rc = cli.main(["plan", str(tmp_path), "--model", "seedance-2.5"])
            self.assertEqual(rc, 0)

            plan_path = tmp_path / "remake" / "plan.json"
            self.assertTrue(plan_path.is_file())
            self.assertEqual(list((tmp_path / "remake").glob("*.tmp")), [])

            data = json.loads(plan_path.read_text(encoding="utf-8"))
            _verify_plan_self_hash(self, data)
            self.assertEqual(data["schema_version"], 1)
            self.assertEqual(data["project_dir"], str(tmp_path.resolve()))
            self.assertEqual(data["model"], "seedance-2.5")
            self.assertEqual(data["aspect_ratio"], "16:9")
            self.assertEqual(data["strategy"], "keyframes")
            self.assertEqual(data["video_ref"], "none")
            self.assertEqual(data["checks_errors"], 0)
            self.assertIs(data["checks_ok"], True)
            self.assertTrue(1 <= len(data["units"]) <= 3)

            for u in data["units"]:
                self.assertIsNone(u["prompt"])
                self.assertIsNone(u["prompt_sha256"])
                self.assertEqual(u["prompt_source"], "draft")
                self.assertGreaterEqual(u["call_s"], 1)

            for t in data["image_tasks"]:
                self.assertEqual(t["source_frame"], "")
                self.assertTrue(any("brasi_bottle.jpg" in r for r in t["refs"]))

            # Compile valid English prompts and re-plan
            prompts = {
                u["id"]: f"Image 1 is the Brasi 350ml bottle. Clean sunlit Italian table pour across {len(u['shots'])} beats. No BGM, no subtitles."
                for u in data["units"]
            }
            generation.save_prompts(tmp_path, prompts)
            rc2 = cli.main(["plan", str(tmp_path)])
            self.assertEqual(rc2, 0)

            data2 = json.loads(plan_path.read_text(encoding="utf-8"))
            _verify_plan_self_hash(self, data2)
            self.assertIs(data2["checks_ok"], True)
            self.assertEqual(data2["checks_errors"], 0)
            self.assertEqual(data2["prompts_sha256"], generation.prompts_map_sha256(prompts))
            for u in data2["units"]:
                uid = u["id"]
                self.assertEqual(u["prompt"], prompts[uid])
                self.assertEqual(u["prompt_source"], "prompts.json")
                self.assertEqual(u["prompt_sha256"], generation.prompt_sha256(prompts[uid]))

            # Negative-prompt syntax fails plan checks and stamps checks_ok=False
            bad_prompts = dict(prompts)
            bad_prompts["G1"] = "Image 1 bottle pour on table --no subtitles"
            generation.save_prompts(tmp_path, bad_prompts)
            rc3 = cli.main(["plan", str(tmp_path)])
            self.assertEqual(rc3, 1)

            data3 = json.loads(plan_path.read_text(encoding="utf-8"))
            _verify_plan_self_hash(self, data3)
            self.assertGreaterEqual(data3["checks_errors"], 1)
            self.assertIs(data3["checks_ok"], False)

    def test_cli_plan_rewrite_prompts_seals_plan_json_in_single_pass(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            shots = [
                _make_shot(1, 0.0, 4.0, desc="Chef opens olive oil tin on kitchen counter", assets={"first_frame": "", "last_frame": ""}),
                _make_shot(2, 4.0, 8.0, desc="Golden stream pours over fresh focaccia", assets={"first_frame": "", "last_frame": ""}),
            ]
            b = _make_breakdown(shots, source_path="", aspect_ratio="16:9", compose_meta={"n_refs": 0})
            (tmp_path / "breakdown.json").write_text(json.dumps(b), encoding="utf-8")
            generation.save_intent(
                tmp_path,
                generation.clean_intent({"model": "seedance-2.5", "mode": "ai", "video_ref": "none", "image_ref": "none"}),
            )

            class FakeClient:
                def ask_json(self, prompt, media=None, max_tokens=4096):
                    if "image_prompts" in prompt:
                        return {
                            "image_prompts": {
                                "shot001": "35mm Kodak Vision3 sunlit medium still of chef twisting open olive oil bottle on limestone counter.",
                                "shot002": "35mm macro still of bright golden olive oil stream landing on torn warm focaccia in natural window light.",
                            }
                        }
                    return {
                        "prompts": {
                            "G1": "0-4s: Medium shot, chef twists open olive oil bottle on sunlit stone counter. 4-8s: Close-up golden pour over warm focaccia. No BGM, no subtitles."
                        }
                    }

            with mock.patch.object(cli, "_check_vlm_config", lambda: None), mock.patch.object(cli, "_vlm_client", lambda out: FakeClient()):
                rc = cli.main(["plan", str(tmp_path), "--model", "seedance-2.5", "--rewrite-prompts"])
            self.assertEqual(rc, 0)

            plan_data = json.loads((tmp_path / "remake" / "plan.json").read_text(encoding="utf-8"))
            prompts_data = json.loads((tmp_path / "remake" / "prompts.json").read_text(encoding="utf-8"))
            img_prompts_data = json.loads((tmp_path / "remake" / "image_prompts.json").read_text(encoding="utf-8"))
            _verify_plan_self_hash(self, plan_data)
            self.assertIs(plan_data["checks_ok"], True)
            self.assertEqual(plan_data["units"][0]["prompt_source"], "prompts.json")
            self.assertEqual(plan_data["units"][0]["prompt_sha256"], generation.prompt_sha256(prompts_data["G1"]))
            self.assertEqual(plan_data["image_prompts_sha256"], generation.prompts_map_sha256(img_prompts_data))
            self.assertEqual(len(plan_data["image_tasks"]), 2)
            for t in plan_data["image_tasks"]:
                tid = t["id"]
                self.assertEqual(t["prompt_source"], "image_prompts.json")
                self.assertEqual(t["prompt"], img_prompts_data[tid])
                self.assertEqual(t["prompt_sha256"], generation.prompt_sha256(img_prompts_data[tid]))

            # Verify still-prompt linter catches negative syntax and out-of-range Image tags
            self.assertTrue(any("negative" in e.lower() for e in generation._lint_image_prompt("Wide grove --no text", 0)))
            self.assertTrue(any("Image 3" in e for e in generation._lint_image_prompt("Match Image 3 bottle", 1)))
            self.assertEqual(generation._lint_image_prompt("Match Image 1 bottle in sunlit grove.", 1), [])

    def test_cli_plan_zero_ai_modes_shoot_and_code(self):
        for mode, label in (("shoot", "live_action"), ("code", "code_render")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as td:
                tmp_path = Path(td)
                shots = [_make_shot(1, 0.0, 5.0, label=label, desc=f"Synthetic {mode} beat", assets={"first_frame": "", "last_frame": ""})]
                b = _make_breakdown(shots, source_path="", aspect_ratio="16:9", compose_meta={"n_refs": 0, "mode": mode})
                (tmp_path / "breakdown.json").write_text(json.dumps(b), encoding="utf-8")
                generation.save_intent(tmp_path, generation.clean_intent({"model": "seedance-2.5", "mode": mode}))

                rc = cli.main(["plan", str(tmp_path), "--mode", mode])
                self.assertEqual(rc, 0)

                plan_data = json.loads((tmp_path / "remake" / "plan.json").read_text(encoding="utf-8"))
                _verify_plan_self_hash(self, plan_data)
                self.assertEqual(plan_data["units"], [])
                self.assertEqual(plan_data["image_tasks"], [])
                self.assertEqual(plan_data["checks_errors"], 0)
                self.assertIs(plan_data["checks_ok"], True)
                self.assertEqual(plan_data["rules"]["mode"], mode)

    def test_plan_generation_n1_remake_preserves_remix_strategy(self):
        shots = [
            _make_shot(1, 0.0, 4.0, desc="Opening product hero", assets={"first_frame": "shots/shot_001_first.jpg", "last_frame": "shots/shot_001_last.jpg"}),
            _make_shot(2, 4.0, 8.0, desc="Pouring close-up", assets={"first_frame": "shots/shot_002_first.jpg", "last_frame": "shots/shot_002_last.jpg"}),
        ]
        b = _make_breakdown(shots, source_path="reference_spot.mp4", aspect_ratio="9:16")
        pl = Planner()
        model = pl.models["seedance-2.5"]
        notes = pl.prompting["seedance-2.5"]
        intent = generation.clean_intent({"model": "seedance-2.5", "mode": "ai"})

        g = generation.plan_generation(b, model, intent, new_scene={1}, style={"en": "Vertical 9:16"}, skip=set(), notes=notes)
        self.assertEqual(g["strategy"], "remix")
        self.assertEqual(g["video_ref"], "source")
        self.assertEqual(len(g["units"]), 1)
        self.assertTrue(any(r["tag"] == "@视频1" for r in g["units"][0]["refs"]))

    def test_assets_strategy_lint_blocks_first_frame_pin_and_bgm_contradiction(self):
        pl = Planner()
        notes = pl.prompting["seedance-2.5"]
        # 1. Pinning a still as first frame is a hard ERROR in `assets` mode, NOT in `keyframes`
        pin_prompt = "Use @Image1 as the first frame of the sunlit workshop. Camera slowly tracks forward. No BGM."
        errs_assets = generation.lint_prompt(pin_prompt, 2, 0, notes, strategy="assets")
        self.assertTrue(any("first frame" in e.lower() for e in errs_assets), errs_assets)
        errs_kf = generation.lint_prompt(pin_prompt, 2, 0, notes, strategy="keyframes")
        self.assertFalse(any("first frame" in e.lower() for e in errs_kf), errs_kf)

        # 2. Contradictory No-BGM + music request is a hard ERROR across strategies
        bad_audio = "Shot 1 (0-4s): Sprinter crosses wet tarmac with soft acoustic guitar melody underneath. No BGM, no subtitles."
        errs_audio = generation.lint_prompt(bad_audio, 2, 0, notes, strategy="assets")
        self.assertTrue(any("contradictory audio" in e.lower() or "bgm" in e.lower() for e in errs_audio), errs_audio)

        # 3. Clean assets prompt with diegetic SFX and No BGM passes cleanly
        good_prompt = (
            "【Generation Goal】Dynamic 8s spot.\n"
            "【Reference Asset Roles】@Image1 defines the watchmaker's face and jacket; @Image2 defines the empty workshop.\n"
            "【Event Script】Shot 1 (0-4s): Watchmaker strides across @Image2 workshop <SFX: crisp leather footsteps, ticking bench clocks>. "
            "Shot 2 (4-8s): Hands lift caliper to brass bezel. No BGM, no subtitles.\n"
            "【Maintain Consistency】Keep lighting and wardrobe consistent."
        )
        self.assertEqual(generation.lint_prompt(good_prompt, 2, 0, notes, strategy="assets"), [])

    def test_assets_strategy_per_unit_shots_scoping_and_world_bible(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            prod_img = tmp_path / "chronograph.png"
            prod_img.write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNG")
            shots = [
                _make_shot(1, 0.0, 5.0, desc="Watchmaker enters Geneva studio", assets={"first_frame": "", "last_frame": ""}),
                _make_shot(2, 5.0, 10.0, desc="Watchmaker polishes lens", assets={"first_frame": "", "last_frame": ""}),
                _make_shot(3, 10.0, 15.0, desc="Macro sweep of steel chronograph on dark slate", assets={"first_frame": "", "last_frame": ""}),
                _make_shot(4, 15.0, 20.0, desc="Hero packshot of chronograph under rim light", assets={"first_frame": "", "last_frame": ""}),
            ]
            shots[0]["scene"], shots[1]["scene"], shots[2]["scene"], shots[3]["scene"] = "S1", "S1", "S2", "S2"
            shots[0]["cast"], shots[1]["cast"], shots[2]["cast"], shots[3]["cast"] = ["A"], ["A"], [], []
            b = _make_breakdown(shots, source_path="", aspect_ratio="16:9", compose_meta={"n_refs": 0})
            b["whole_video_vlm"] = {
                "characters": [{"id": "A", "name": "Master Watchmaker", "kind": "person", "look": "Grey-haired artisan in navy coat", "shots": [1, 2]}],
                "scenes": [
                    {"id": "S1", "where": "Geneva watchmaking workshop", "when": "morning", "look": "warm window light", "shots": [1, 2]},
                    {"id": "S2", "where": "Dark slate macro studio table", "when": "studio", "look": "crisp rim light", "shots": [3, 4]},
                ],
                "props": [],
                "style": "35mm tungsten studio",
            }
            pl = Planner()
            model = pl.models["seedance-2.5"]
            notes = pl.prompting["seedance-2.5"]
            intent = generation.clean_intent({
                "model": "seedance-2.5",
                "mode": "ai",
                "strategy": "assets",
                "video_ref": "none",
                "image_ref": "none",
                "swaps": [{"from": "", "to": "Steel Chronograph", "image": str(prod_img), "shots": [3, 4], "asset_kind": "product"}],
                "adapt": [],
            })
            g = generation.plan_generation(b, model, intent, new_scene={1, 3}, style={"en": "35mm tungsten studio"}, skip=set(), notes=notes)
            self.assertEqual(g["strategy"], "assets")
            self.assertEqual(len(g["units"]), 2)
            # Unit 1 (shots 1,2) has cast + S1 location, NOT product plate; Unit 2 (shots 3,4) has S2 location + product plate, NOT cast!
            u1_paths = [str(r.get("path") or "") for r in g["units"][0]["refs"]]
            u2_paths = [str(r.get("path") or "") for r in g["units"][1]["refs"]]
            self.assertTrue(any("cast_a.png" in p for p in u1_paths), u1_paths)
            self.assertTrue(any("loc_s1.png" in p for p in u1_paths), u1_paths)
            self.assertFalse(any("chronograph.png" in p for p in u1_paths), u1_paths)
            self.assertFalse(any("cast_a.png" in p for p in u2_paths), u2_paths)
            self.assertTrue(any("loc_s2.png" in p for p in u2_paths), u2_paths)
            self.assertTrue(any("chronograph.png" in p for p in u2_paths), u2_paths)
            # Zero per-shot keyframe refs in assets mode!
            for u in g["units"]:
                self.assertFalse(any(r.get("keyframe") for r in u["refs"]))
                tags = [r["tag"] for r in u["refs"] if r["tag"].startswith("@图片")]
                self.assertEqual(tags, [f"@图片{i}" for i in range(1, len(tags) + 1)])

    def test_gemini_default_resolution_is_medium(self):
        from rea_video import gemini
        import inspect
        src = inspect.getsource(gemini.GeminiClient._ask_interactions)
        self.assertIn('os.getenv("REA_GEMINI_RESOLUTION", "medium")', src)


if __name__ == "__main__":
    unittest.main()
