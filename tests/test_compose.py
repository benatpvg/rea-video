"""Comprehensive $0 unit and integration tests for rea_video.compose.

Covers:
  - N = 0 pure original director treatment/script
  - N = 1 single reference with Brand Kit & swaps (verbatim & authored)
  - N > 1 multi-ref orthogonal craft mixing (look_lock + pacing_ref + camera_borrows + audio_ref)
  - Frankenspot protection (look-lock enforcement, multi-look rejection, raw pixel mixing rejection)
  - mode: shoot (live-action setups, zero AI calls)
  - mode: code / code_render (Remotion code composition, zero AI calls)
  - Hybrid spot (ai_video + code_render + still_motion + static_hold)
  - Recurring cast vs discontinuous anthology montage (S01 guard accuracy)
  - Brand Kit auto-discovery (.otf/.ttf fonts & canonical product plates, plus empty client_dir)
  - Direct feeding of every compiled breakdown.json into generation.plan_generation(),
    build_image_tasks(), checks(), write_compiled_plan(), and videomd.check()
  - Compounding library indexing & search (decomposed refs + finished recipes + recipes_index.jsonl)
  - CLI entrypoints: rea-video compose (--init, --plan, --json), rea-video plan, rea-video library
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from rea_video import compose, generation, plan as plan_mod, production, videomd
from rea_video.compose import (
    ComposeValidationError,
    compose_project,
    discover_brand_kit,
    index_library,
    init_compose_template,
    search_library,
)
from rea_video.util import read_json

REPO_ROOT = Path(__file__).resolve().parent.parent
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
REAL_IKEA_REF = Path("/Users/ben/signyl/clients/brasi/commercial/09_every_table/refs/rea_ikea")
REAL_SHAUN_REF = Path("/Users/ben/signyl/clients/brasi/commercial/09_every_table/refs/rea_shaun")
REAL_BRASI_DIR = Path("/Users/ben/signyl/clients/brasi")


def _make_mock_ref(
    ref_dir: Path,
    *,
    name: str,
    style: str,
    lighting: str,
    grade: str,
    durations: list[float],
    camera_moves: list[str],
    shot_sizes: list[str],
    bpm: float = 128.0,
    aspect_ratio: str = "16:9",
) -> Path:
    """Create a minimal realistic decomposed reference directory with breakdown.json."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    shots = []
    t = 0.0
    for i, dur in enumerate(durations, 1):
        end = round(t + dur, 3)
        mv = camera_moves[(i - 1) % len(camera_moves)]
        sz = shot_sizes[(i - 1) % len(shot_sizes)]
        traj = "push_in" if mv == "push-in" else ("pull_out" if mv == "pull-out" else ("handheld" if mv == "handheld" else "pan_right" if mv in ("pan", "track") else "static"))
        cam_kind = "handheld_like" if mv == "handheld" else ("static_with_subject_motion" if mv == "static" else "smooth_move")
        shots.append({
            "id": f"shot_{i:03d}",
            "index": i,
            "start": round(t, 3),
            "end": end,
            "duration": round(dur, 3),
            "start_frame": int(round(t * 24)),
            "end_frame": int(round(end * 24)),
            "transition_in": "start" if i == 1 else ("whip" if i % 3 == 0 else "cut"),
            "boundary_score": 0.0 if i == 1 else 0.9,
            "beats": [],
            "keyframes": [{"t": round(t, 3), "frame": int(round(t * 24)), "role": "first", "by": "tool"}],
            "features": {
                "camera": cam_kind,
                "camera_traj": traj,
                "zoom_per_s": 0.12 if mv == "push-in" else (-0.10 if mv == "pull-out" else 0.0),
                "pan_px_per_s": 35.0 if mv in ("pan", "track") else 0.0,
                "pan_dir_deg": 0.0,
                "rot_deg_per_s": 0.0,
                "motion_regime": "articulated_action",
                "sign_flip_rate": 0.42 if mv == "handheld" else 0.12,
                "local_motion_ratio": 0.25,
            },
            "faces": 0.0,
            "aspects": {
                "framing": {
                    "measured": {"subject": "focus", "center_x": 0.5, "center_y": 0.45, "area": 0.35, "shot_size": sz, "position": "centred"},
                    "result": {"shot_size": sz, "camera_angle": "low angle" if i % 2 == 0 else "eye level", "position": "centred", "subject": "focus"},
                },
                "camera": {
                    "measured": {"support": "handheld" if mv == "handheld" else ("moving" if cam_kind == "smooth_move" else "fixed"),
                                 "motion": cam_kind, "move": None if mv == "static" else mv, "trajectory": traj, "shake": 0.15},
                    "result": {"support": "moving", "support_zh": "gimbal", "move": None if mv == "static" else mv},
                },
                "lighting": {
                    "measured": {"ratio": 1.6, "top_bottom": 1.2, "transition": 0.4, "subject_luma": 140.0, "bg_luma": 90.0,
                                 "dark_share": 0.08, "warmth": 8.0, "bg_warmth": 6.0, "bg_blur": 0.3, "point_lights": 0, "bg_std": 35.0, "key_side": "left"},
                    "result": {"setup_name": lighting, "color_temp": "warm", "quality": "soft light"},
                },
                "grade": {
                    "measured": {"sat": 0.30, "contrast": 0.22, "black": 6.0, "white": 90.0, "shadow_b": 2.0, "highlight_b": 9.0,
                                 "mean_b": 7.0, "mean_l": 56.0, "bright_share": 0.12, "dark_share": 0.06, "bright_sat": 0.18, "hue_bins": 1},
                    "result": {"look": grade},
                },
            },
            "assets": {
                "first_frame": f"shots/shot_{i:03d}_first.jpg",
                "last_frame": f"shots/shot_{i:03d}_last.jpg",
                "sheet": f"shots/shot_{i:03d}.jpg",
            },
            "vlm": {
                "description": f"{name} reference shot {i} showing original scene",
                "shot_size": sz,
                "camera_move": mv,
                "style": style,
                "aspects": {
                    "framing": {"shot_size": sz, "camera_angle": "low angle" if i % 2 == 0 else "eye level", "composition": "Rule of thirds"},
                    "camera": {"camera_support": "gimbal", "lens": "50mm prime", "speed": "normal"},
                    "lighting": {"lighting_setup": lighting},
                    "grade": {"color_grade": grade},
                },
                "performance": {
                    "who": f"{name} actor",
                    "emotion": "focused",
                    "intensity": "high",
                    "face": "Sharp glance toward the lens with tight focus",
                    "body": "Brisk forward stride into frame",
                    "arc": [],
                    "key": True,
                    "en": "Sharp glance toward the lens, brisk forward stride",
                },
            },
            "base": {"label": "ai_video", "label_zh": "AI-generated video", "confidence": 0.9, "probs": {"ai_video": 0.9, "live_action": 0.1}, "decided_by": "fused"},
        })
        t = end

    total_dur = round(t, 3)
    data = {
        "schema": "rea_video.breakdown.v1",
        "tool": {"name": "rea-video", "version": "0.1.0"},
        "lang": "en",
        "source": {
            "path": f"{name}.mp4",
            "filename": f"{name}.mp4",
            "width": 1920,
            "height": 1080,
            "fps": 24.0,
            "duration": total_dur,
            "vcodec": "h264",
            "aspect_ratio": aspect_ratio,
            "has_audio": True,
            "rotation": 0,
        },
        "summary": {"duration": total_dur, "shots": len(shots), "verdict": f"{name} ref", "avg_shot_s": round(total_dur / len(shots), 2)},
        "audio": {
            "has_audio": True,
            "duration": total_dur,
            "voice": {"present": False, "ratio": 0.0, "segments": []},
            "music": {"present": True, "ratio": 0.85, "segments": [[0.0, max(0.5, total_dur - 1.5)]], "tempo_bpm": bpm, "beats": [0.5, 1.0, 1.5], "end": max(0.5, total_dur - 1.5)},
            "sfx": {"events": [], "source": "effects_stem"},
            "tempo_bpm": bpm,
            "beat_synced_edit": True,
        },
        "whole_video_vlm": {
            "summary": f"{name} reference commercial spot.",
            "style": style,
            "ambience": f"{name} natural ambience",
            "mix": f"{name} punchy foley and {bpm} BPM rhythm",
            "music": {"present": True, "style": "Percussive indie groove", "mood": "energetic", "bpm_estimate": bpm},
            "characters": [{"id": "A", "name": f"{name} Lead", "kind": "person", "look": "Original ref actor", "shots": list(range(1, len(shots) + 1))}],
            "scenes": [{"id": "S1", "where": f"{name} set", "when": "day", "look": style, "shots": list(range(1, len(shots) + 1))}],
            "props": [],
            "aspects": {
                "lighting": {"lighting_overall": lighting},
                "grade": {"grade_overall": grade},
                "camera": {"gear_guess": "Cinema prime 35mm"},
            },
        },
        "shots": shots,
    }
    (ref_dir / "breakdown.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return ref_dir


def _run_direct_generation_pipeline(out_dir: Path) -> tuple[dict, list[dict], list[dict]]:
    """Feed compiled breakdown.json directly into generation.plan_generation() + build_image_tasks() + checks()."""
    b = read_json(out_dir / "breakdown.json")
    intent = generation.load_intent(out_dir)
    planner = plan_mod.Planner()
    _, model = production.pick_model(planner, intent.get("model") or "seedance-2.5")
    notes = planner.prompting.get((model or {}).get("id"))
    new_scene = {r["index"] for r in b["shots"]}
    plan = generation.plan_generation(
        b,
        model,
        intent,
        new_scene,
        style={"en": b.get("whole_video_vlm", {}).get("style", "")},
        skip=set(),
        notes=notes,
    )
    img_tasks = generation.build_image_tasks(b, plan["units"], intent)
    gen_s = sum(u["duration"] for u in plan["units"])
    cs = generation.checks(plan, intent, generation.load_prompts(out_dir), notes, gen_s, root=out_dir)
    return plan, img_tasks, cs


class TestComposeUniversal(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_compose_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_fake_client_dir(self) -> Path:
        cdir = self.tmp / "acme_brand"
        (cdir / "products").mkdir(parents=True)
        (cdir / "assets" / "fonts").mkdir(parents=True)
        (cdir / "launch" / "dist" / "fonts").mkdir(parents=True)
        # Dummy image/font files (valid non-empty bytes)
        (cdir / "products" / "acme_350ml_front_hero.jpg").write_bytes(b"\xff\xd8\xff\xe0dummyjpg")
        (cdir / "products" / "acme_shelf_angle.png").write_bytes(b"\x89PNG\r\n\x1a\ndummypng")
        (cdir / "assets" / "fonts" / "acme-display.otf").write_bytes(b"OTTOdummyfont")
        (cdir / "launch" / "dist" / "fonts" / "acme-display.otf").write_bytes(b"OTTOdupfont")
        (cdir / "assets" / "fonts" / "acme-sans.ttf").write_bytes(b"\x00\x01\x00\x00dummyttf")
        return cdir

    # ---------------- 1. N = 0 Original ----------------
    def test_n0_pure_original(self) -> None:
        out = self.tmp / "rise_against_big_oil"
        spec = {
            "title": "The Rise Against Big Oil",
            "mode": "ai",
            "model": "seedance-2.5",
            "aspect_ratio": "16:9",
            "fps": 24,
            "summary": "Communities shift from smokestacks to sunlit clean grids in 16 seconds.",
            "look_lock": {
                "style": "35mm Kodak Vision3 filmic documentary commercial, tactile natural grain",
                "lighting": "Golden hour directional sunlight with crisp atmospheric haze",
                "grade": "Warm natural filmic grade with deep emerald shadows",
                "lens": "35mm anamorphic cinema prime",
                "palette": ["#14241A", "#E3A73C", "#F6F1E7"],
            },
            "audio_ref": {
                "bpm": 116,
                "silence_drop_s": 12.0,
                "ambience": "Low desert wind and quiet turbine hum",
                "voice": {
                    "present": True,
                    "lines": [{"start": 0.5, "end": 3.5, "speaker": "Narrator", "text": "Power should belong to the people."}],
                },
            },
            "cast": {
                "characters": [
                    {"id": "A", "name": "Solar Tech", "kind": "person", "look": "Young woman in sun-faded denim work jacket"},
                ],
                "scenes": [
                    {"id": "S1", "where": "Hillside solar array", "when": "dawn", "look": "Golden clouds over mirrored panels"},
                    {"id": "S2", "where": "Neighborhood street", "when": "golden hour", "look": "Tree-lined homes glowing warm"},
                ],
            },
            "shots": [
                {"duration": 4.0, "medium": "ai_video", "scene": "S1", "cast": ["A"], "role": "hook",
                 "description": "Wide tracking reveal over glistening solar mirrors as Solar Tech walks the ridge.", "camera_move": "push-in", "sfx": ["wind gust"]},
                {"duration": 4.0, "medium": "ai_video", "scene": "S1", "cast": ["A"], "role": "info",
                 "description": "Medium close-up of Solar Tech locking the grid switch with confident focus.", "camera_move": "track"},
                {"duration": 4.0, "medium": "ai_video", "scene": "S2", "cast": ["A"], "role": "proof",
                 "description": "Street lamps and porch lights bloom warm gold across the neighborhood.", "camera_move": "pan"},
                {"duration": 4.0, "medium": "ai_video", "scene": "S2", "cast": ["A"], "role": "payoff",
                 "description": "Hero pull-out showing Solar Tech watching the sunlit town glow.", "camera_move": "pull-out"},
            ],
        }
        res = compose_project(spec, out, run_plan=True)
        self.assertEqual(res["composition_kind"], "original")
        self.assertEqual(res["n_refs"], 0)
        self.assertEqual(res["shots"], 4)
        self.assertAlmostEqual(res["duration"], 16.0, places=2)
        self.assertTrue(res["checks_ok"])
        self.assertLessEqual(res["units"], 3)
        self.assertTrue((out / "breakdown.json").is_file())
        self.assertTrue((out / "remake" / "intent.yaml").is_file())
        self.assertTrue((out / "VIDEO.md").is_file())
        self.assertTrue((out / "video" / "transcript.vtt").is_file())
        self.assertTrue((out / "remake" / "plan.json").is_file())
        self.assertEqual(videomd.check(out), [])

        intent = generation.load_intent(out)
        self.assertEqual(intent["model"], "seedance-2.5")
        self.assertEqual(intent["video_ref"], "none")
        self.assertEqual(intent["image_ref"], "none")

        # Feed directly into generation.plan_generation() + build_image_tasks() + checks()
        # N=0 originals default to World-Bible Asset-Plate mode (`strategy: assets`): 1 cast + 2 empty locations (3 plates, zero per-shot stills)
        plan, img_tasks, cs = _run_direct_generation_pipeline(out)
        self.assertEqual(plan["strategy"], "assets")
        self.assertFalse(plan["discontinuous_montage"])  # Character A recurs across all 4 shots!
        self.assertEqual(len(plan["units"]), 2)  # 16s packed into 2 multi-shot units (<=10s each)
        self.assertEqual(len(img_tasks), 3)
        self.assertEqual(sum(1 for c in cs if c["level"] == "error"), 0)
        roles = [t["role"] for t in img_tasks]
        self.assertEqual(roles.count("cast_plate"), 1)
        self.assertEqual(roles.count("location_plate"), 2)
        loc_tasks = [t for t in img_tasks if t["role"] == "location_plate"]
        self.assertEqual(loc_tasks[0]["method"], "t2i")
        self.assertEqual(loc_tasks[1]["method"], "i2i")
        self.assertTrue(any(loc_tasks[0]["target"] in r for r in loc_tasks[1]["refs"]), loc_tasks[1]["refs"])

    # ---------------- 2. N = 1 Single Reference with Brand Kit & Swaps ----------------
    def test_n1_single_ref_with_brand_kit(self) -> None:
        ref_a = _make_mock_ref(
            self.tmp / "ref_scandi",
            name="scandi",
            style="Clean Scandinavian daylight commercial look",
            lighting="Soft directional window sunlight",
            grade="Crisp warm-neutral commercial grade",
            durations=[2.5, 3.0, 2.5, 3.0],
            camera_moves=["push-in", "static", "track", "pull-out"],
            shot_sizes=["wide shot", "close-up", "medium shot", "close-up"],
        )
        cdir = self._make_fake_client_dir()
        out = self.tmp / "n1_remake"
        spec = {
            "title": "Acme Kitchen Remake",
            "mode": "ai",
            "refs": {"scandi": str(ref_a)},
            "brand_kit": {"client_dir": str(cdir), "brand_name": "Acme"},
        }
        res = compose_project(spec, out, run_plan=True)
        self.assertEqual(res["composition_kind"], "single_ref")
        self.assertEqual(res["n_refs"], 1)
        self.assertEqual(res["shots"], 4)
        self.assertAlmostEqual(res["duration"], 11.0, places=2)
        self.assertTrue(res["checks_ok"])
        self.assertEqual(videomd.check(out), [])

        b = read_json(out / "breakdown.json")
        bk = b["compose_meta"]["brand_kit"]
        self.assertEqual(bk["brand_name"], "Acme")
        self.assertEqual(len(bk["product_refs"]), 2)
        self.assertIn("acme_350ml_front_hero.jpg", bk["product_refs"][0]["path"])
        # Deduplicated dist/ font, keeping primary assets/fonts/
        self.assertEqual(len(bk["fonts"]), 2)
        self.assertTrue(all("/dist/" not in f["path"] for f in bk["fonts"]))

        intent = generation.load_intent(out)
        self.assertEqual(len(intent["swaps"]), 1)
        self.assertIn("acme_350ml_front_hero.jpg", intent["swaps"][0]["image"])

        plan, img_tasks, cs = _run_direct_generation_pipeline(out)
        self.assertEqual(len(plan["own_refs"]), 1)
        self.assertEqual(sum(1 for c in cs if c["level"] == "error"), 0)
        self.assertEqual(len(img_tasks), 4)

    # ---------------- 3. N > 1 Multi-Ref Orthogonal Craft Mixing ----------------
    def test_n_gt_1_multi_ref_orthogonal_mixing(self) -> None:
        ref_look = _make_mock_ref(
            self.tmp / "ref_look",
            name="sunlit_look",
            style="Golden Mediterranean 35mm daylight look, warm tactile grain",
            lighting="Warm golden-hour sunlight with crisp rim light",
            grade="Golden Mediterranean commercial grade",
            durations=[1.5, 2.0, 1.5, 2.5, 2.0, 2.5],
            camera_moves=["static", "static", "static", "static", "static", "static"],
            shot_sizes=["medium shot"] * 6,
            bpm=108.0,
        )
        ref_action = _make_mock_ref(
            self.tmp / "ref_action",
            name="kinetic_action",
            style="Moody rainy neon cyberpunk night style — MUST NOT LEAK",
            lighting="Harsh cyan-magenta neon backlight — MUST NOT LEAK",
            grade="Crushed teal-purple night grade — MUST NOT LEAK",
            durations=[3.0, 3.0, 3.0, 3.0],
            camera_moves=["handheld", "push-in", "track", "pull-out"],
            shot_sizes=["extreme close-up", "wide shot", "close-up", "full shot"],
            bpm=142.0,
        )
        cdir = self._make_fake_client_dir()
        out = self.tmp / "multi_ref_spot"
        spec = {
            "title": "Sunlit Kinetic Stampede",
            "mode": "ai",
            "refs": {"look_src": str(ref_look), "action_src": str(ref_action)},
            "look_lock": {"ref": "look_src"},
            "pacing_ref": {"ref": "look_src", "target_duration_s": 18.0},
            "audio_ref": {"ref": "action_src", "silence_drop_s": 14.5},
            "camera_borrows": [
                {"shot": 1, "ref": "action_src", "ref_shot": 1},
                {"shot": 2, "ref": "action_src", "ref_shot": 2},
                {"shot": 3, "ref": "action_src", "ref_shot": 3},
            ],
            "brand_kit": {"client_dir": str(cdir), "palette": ["#1c3b2a", "#d4a843"]},
            "cast": {
                "characters": [
                    {"id": "A", "name": "Harvester", "kind": "person", "look": "Sunlit farmer in linen shirt"},
                    {"id": "B", "name": "Acme Bottle", "kind": "product", "look": "Acme hero 350ml bottle"},
                ],
                "scenes": [
                    {"id": "S1", "where": "Sunlit grove", "when": "afternoon", "look": "Golden olive hills"},
                    {"id": "S2", "where": "Timber kitchen table", "when": "afternoon", "look": "Warm wooden table"},
                ],
            },
            "shots": [
                {"medium": "ai_video", "scene": "S1", "cast": ["A"], "role": "hook", "description": "Harvester bursts down the grove row."},
                {"medium": "ai_video", "scene": "S1", "cast": ["A"], "role": "info", "description": "Crates of green fruit pour into the press."},
                {"medium": "ai_video", "scene": "S2", "cast": ["A", "B"], "role": "proof", "description": "Golden oil ribbons across fresh bread from the Acme bottle."},
                {"medium": "ai_video", "scene": "S2", "cast": ["B"], "role": "payoff", "description": "Hero packshot of the Acme bottle in warm sunlight."},
            ],
        }
        res = compose_project(spec, out, run_plan=True)
        self.assertEqual(res["composition_kind"], "multi_ref")
        self.assertEqual(res["n_refs"], 2)
        self.assertAlmostEqual(res["duration"], 18.0, delta=0.15)
        self.assertLessEqual(res["units"], 3)
        self.assertTrue(res["checks_ok"])
        self.assertEqual(videomd.check(out), [])

        b = read_json(out / "breakdown.json")
        meta = b["compose_meta"]
        self.assertEqual(meta["layers"]["look_lock"]["ref_alias"], "look_src")
        self.assertEqual(meta["layers"]["pacing"]["ref_alias"], "look_src")
        self.assertEqual(meta["layers"]["audio"]["ref_alias"], "action_src")
        self.assertEqual(meta["layers"]["audio"]["bpm"], 142.0)
        self.assertEqual(meta["layers"]["audio"]["silence_drop_s"], 14.5)
        self.assertEqual(len(meta["layers"]["camera_borrows"]), 3)

        # Verify ZERO look/pixel leakage from action_src onto shots!
        for sh in b["shots"]:
            self.assertEqual(sh["assets"]["first_frame"], "")
            self.assertEqual(sh["assets"]["last_frame"], "")
            self.assertNotIn("MUST NOT LEAK", sh["vlm"]["style"])
            self.assertIn("Mediterranean", sh["vlm"]["style"])
            self.assertNotIn("MUST NOT LEAK", json.dumps(sh["aspects"].get("lighting") or {}))
            self.assertNotIn("MUST NOT LEAK", json.dumps(sh["aspects"].get("grade") or {}))

        # Verify camera telemetry WAS borrowed onto shots 1-3 from action_src!
        self.assertEqual(b["shots"][0]["features"]["camera"], "handheld_like")
        self.assertEqual(b["shots"][1]["features"]["camera_traj"], "push_in")
        self.assertEqual(b["shots"][2]["transition_in"], "whip")
        self.assertEqual(b["shots"][0]["vlm"]["shot_size"], "extreme close-up")
        self.assertIsNotNone(b["shots"][0]["vlm"]["performance"])

        # Verify intent.yaml never passes raw source pixels for N > 1
        intent = generation.load_intent(out)
        self.assertEqual(intent["video_ref"], "none")
        self.assertEqual(intent["image_ref"], "none")

        plan, img_tasks, cs = _run_direct_generation_pipeline(out)
        self.assertEqual(plan["strategy"], "assets")
        self.assertEqual(sum(1 for c in cs if c["level"] == "error"), 0)
        self.assertLessEqual(len(plan["units"]), 3)
        # N > 1 defaults to World-Bible Asset-Plate mode (1 cast + 2 sun-locked empty locations = 3 plates, zero per-shot frozen stills)
        self.assertEqual(len(img_tasks), 3)
        for t in img_tasks:
            self.assertEqual(t["source_frame"], "")
            self.assertEqual(t["product_refs"], [])
        # Brand Kit product plate is wired strictly onto units covering product shots (3, 4), NOT non-product unit (shots 1, 2)!
        u_nonprod = [u for u in plan["units"] if not (set(u["shots"]) & {3, 4})]
        u_prod = [u for u in plan["units"] if (set(u["shots"]) & {3, 4})]
        self.assertTrue(u_prod)
        for u in u_nonprod:
            self.assertFalse(any("acme_350ml_front_hero.jpg" in str(r.get("path") or "") for r in u["refs"]))
        for u in u_prod:
            self.assertTrue(any("acme_350ml_front_hero.jpg" in str(r.get("path") or "") for r in u["refs"]))

    # ---------------- 4. Frankenspot Protection Guards ----------------
    def test_frankenspot_look_lock_enforcement(self) -> None:
        ref_a = _make_mock_ref(
            self.tmp / "ra", name="ra", style="Style A", lighting="Light A", grade="Grade A",
            durations=[3.0, 3.0], camera_moves=["static"], shot_sizes=["medium shot"],
        )
        ref_b = _make_mock_ref(
            self.tmp / "rb", name="rb", style="Style B", lighting="Light B", grade="Grade B",
            durations=[3.0, 3.0], camera_moves=["push-in"], shot_sizes=["close-up"],
        )
        base = {
            "title": "Frankenspot Attempt",
            "refs": {"a": str(ref_a), "b": str(ref_b)},
            "shots": [{"duration": 3.0, "description": "Shot 1"}, {"duration": 3.0, "description": "Shot 2"}],
        }

        # Case 1: N > 1 with NO look_lock -> rejected
        with self.assertRaises(ComposeValidationError):
            compose_project(dict(base), self.tmp / "err1")

        # Case 2: look_lock as a list of multiple refs -> rejected
        with self.assertRaises(ComposeValidationError):
            compose_project({**base, "look_lock": ["a", "b"]}, self.tmp / "err2")

        # Case 3: look_lock dict with plural `refs` -> rejected
        with self.assertRaises(ComposeValidationError):
            compose_project({**base, "look_lock": {"refs": ["a", "b"]}}, self.tmp / "err3")

        # Case 4: N > 1 with video_ref: source -> rejected
        with self.assertRaises(ComposeValidationError):
            compose_project({**base, "look_lock": "a", "video_ref": "source"}, self.tmp / "err4")

        # Case 5: N > 1 with image_ref: source -> rejected
        with self.assertRaises(ComposeValidationError):
            compose_project({**base, "look_lock": "a", "image_ref": "source"}, self.tmp / "err5")

        # Case 6: N > 1 with strategy: edit -> rejected
        with self.assertRaises(ComposeValidationError):
            compose_project({**base, "look_lock": "a", "strategy": "edit"}, self.tmp / "err6")

        # Case 7: Per-shot look_ref conflicting with global look_lock -> rejected
        with self.assertRaises(ComposeValidationError):
            compose_project({
                **base,
                "look_lock": "a",
                "shots": [{"duration": 3.0, "description": "Shot 1", "look_ref": "b"}],
            }, self.tmp / "err7")

        # Valid control: N > 1 with depth/edge image_ref IS allowed!
        res = compose_project({**base, "look_lock": "a", "image_ref": "depth"}, self.tmp / "ok_depth")
        self.assertTrue(res["checks_ok"])
        self.assertEqual(generation.load_intent(self.tmp / "ok_depth")["image_ref"], "depth")

    # ---------------- 5. Live-Action Shoot Mode ----------------
    def test_mode_shoot_live_action(self) -> None:
        out = self.tmp / "live_shoot"
        spec = {
            "title": "Roastery Live Shoot",
            "mode": "shoot",
            "look_lock": {
                "style": "Natural window-lit cinema documentary",
                "lighting": "Soft side window key, negative fill opposite",
                "grade": "Warm organic documentary grade",
                "lens": "50mm f/1.4 cinema prime",
            },
            "cast": {
                "characters": [{"id": "A", "name": "Roaster", "kind": "person", "look": "Apron over charcoal tee"}],
                "scenes": [{"id": "S1", "where": "Roastery floor", "when": "morning", "look": "Steam and warm brass"}],
            },
            "shots": [
                {"duration": 4.0, "scene": "S1", "cast": ["A"], "description": "Wide shot of beans tumbling into cooling tray.", "shot_size": "wide shot", "camera_move": "static"},
                {"duration": 3.5, "scene": "S1", "cast": ["A"], "description": "Close-up of roaster cupping aroma.", "shot_size": "close-up", "camera_move": "push-in"},
                {"duration": 4.5, "scene": "S1", "cast": ["A"], "description": "Medium shot pouring espresso into ceramic cup.", "shot_size": "medium shot", "camera_move": "handheld"},
            ],
        }
        res = compose_project(spec, out, run_plan=True)
        self.assertEqual(res["mode"], "shoot")
        self.assertEqual(res["units"], 0)
        self.assertEqual(res["image_tasks"], 0)
        self.assertGreaterEqual(res["shoot_scenes"], 1)
        self.assertTrue(res["checks_ok"])
        self.assertEqual(videomd.check(out), [])

        plan, img_tasks, cs = _run_direct_generation_pipeline(out)
        self.assertEqual(plan["units"], [])
        self.assertEqual(img_tasks, [])
        self.assertEqual(sum(1 for c in cs if c["level"] == "error"), 0)

        pjson = json.loads((out / "remake" / "plan.json").read_text(encoding="utf-8"))
        self.assertTrue(pjson["checks_ok"])
        self.assertEqual(pjson["units"], [])

    # ---------------- 6. Remotion / Code Render Mode ----------------
    def test_mode_code_remotion(self) -> None:
        out = self.tmp / "saas_remotion"
        spec = {
            "title": "B2B SaaS Launch",
            "mode": "code",
            "aspect_ratio": "16:9",
            "brand_kit": {"brand_name": "VectorFlow", "palette": ["#0B0F19", "#38BDF8", "#F8FAFC"]},
            "shots": [
                {"duration": 3.0, "medium": "code_render", "role": "hook",
                 "description": "Kinetic typography headline snaps in on deep navy canvas.",
                 "on_screen_text": ["DEPLOY IN 4 SECONDS"],
                 "code_spec": {"background": "#0B0F19", "palette": ["#0B0F19", "#38BDF8", "#F8FAFC"]}},
                {"duration": 4.0, "medium": "code_render", "role": "proof",
                 "description": "Animated latency chart drops from 420ms to 18ms.",
                 "on_screen_text": ["420ms", "18ms", "99.99%"],
                 "code_spec": {"background": "#0B0F19", "palette": ["#0B0F19", "#22C55E", "#F8FAFC"]}},
                {"duration": 3.0, "medium": "code_render", "role": "cta",
                 "description": "Clean wordmark lockup and URL reveal.",
                 "on_screen_text": ["vectorflow.dev"]},
            ],
        }
        res = compose_project(spec, out, run_plan=True)
        self.assertEqual(res["mode"], "code")
        self.assertEqual(res["units"], 0)
        self.assertEqual(res["code_parts"], 1)
        self.assertTrue(res["checks_ok"])
        self.assertEqual(videomd.check(out), [])

        b = read_json(out / "breakdown.json")
        self.assertEqual(b["compose_meta"]["mode"], "code")
        self.assertEqual(b["compose_meta"]["brand_kit"]["fonts"], [])
        self.assertEqual(len(b["production_plan"]["code"]), 1)
        self.assertEqual(len(b["production_plan"]["code"][0]["scenes"]), 3)
        self.assertEqual(b["production_plan"]["shoot"], [])

        plan, img_tasks, cs = _run_direct_generation_pipeline(out)
        self.assertEqual(plan["units"], [])
        self.assertEqual(img_tasks, [])
        self.assertEqual(sum(1 for c in cs if c["level"] == "error"), 0)

    # ---------------- 7. Hybrid Spot + Discontinuous Montage S01 Guard ----------------
    def test_hybrid_mediums_and_discontinuous_montage_guard(self) -> None:
        out = self.tmp / "anthology_hybrid"
        spec = {
            "title": "Anthology Hybrid",
            "mode": "match",
            "cast": {
                "characters": [
                    {"id": "A", "name": "Chef", "kind": "person", "look": "Chef in white coat", "shots": [1]},
                    {"id": "B", "name": "Cyclist", "kind": "person", "look": "Courier in red jersey", "shots": [2]},
                    {"id": "C", "name": "Painter", "kind": "person", "look": "Artist in studio", "shots": [3]},
                ],
                "scenes": [
                    {"id": "S1", "where": "Kitchen", "shots": [1]},
                    {"id": "S2", "where": "City bridge", "shots": [2]},
                    {"id": "S3", "where": "Loft studio", "shots": [3]},
                ],
            },
            "shots": [
                {"duration": 3.0, "medium": "ai_video", "description": "Chef tosses flames in wok."},
                {"duration": 3.0, "medium": "ai_video", "description": "Cyclist weaves across morning bridge."},
                {"duration": 3.0, "medium": "ai_video", "description": "Painter sweeps gold pigment on canvas."},
                {"duration": 2.5, "medium": "code_render", "description": "Animated typography lockup.", "on_screen_text": ["MADE FOR MAKERS"]},
                {"duration": 2.0, "medium": "still_motion", "description": "Ken Burns push on hero still."},
                {"duration": 1.5, "medium": "static_hold", "description": "Endcard hold."},
            ],
        }
        res = compose_project(spec, out, run_plan=True)
        self.assertTrue(res["checks_ok"])
        self.assertEqual(res["units"], 1)  # 3 ai_video shots (9s total) -> 1 unit; inserts excluded!
        self.assertEqual(res["code_parts"], 1)
        self.assertEqual(videomd.check(out), [])

        b = read_json(out / "breakdown.json")
        self.assertEqual(len(b["production_plan"]["local"]), 2)  # still_motion + static_hold
        # Disjoint one-off characters across 3 distinct scenes -> S01 guard MUST fire!
        plan, _, cs = _run_direct_generation_pipeline(out)
        self.assertTrue(plan["discontinuous_montage"])
        self.assertEqual(sum(1 for c in cs if c["level"] == "error"), 0)

    # ---------------- 8. Brand Kit Discovery Edge Cases ----------------
    def test_brand_kit_discovery(self) -> None:
        cdir = self._make_fake_client_dir()
        bk = discover_brand_kit({"client_dir": str(cdir), "voices": ["Warm narrator"]})
        self.assertEqual(bk["brand_name"], "Acme_Brand")
        self.assertEqual([Path(p["path"]).name for p in bk["product_refs"]], ["acme_350ml_front_hero.jpg", "acme_shelf_angle.png"])
        self.assertEqual(len(bk["fonts"]), 2)
        self.assertEqual(len(bk["voices"]), 1)

        # Missing / empty client_dir degrades cleanly
        empty_dir = self.tmp / "empty_client"
        empty_dir.mkdir()
        bk_empty = discover_brand_kit({"client_dir": str(empty_dir)})
        self.assertEqual(bk_empty["product_refs"], [])
        self.assertEqual(bk_empty["fonts"], [])

    # ---------------- 9. Compounding Library Indexing & Filtering ----------------
    def test_library_index_search_and_compounding(self) -> None:
        lib_root = self.tmp / "lib_root"
        _make_mock_ref(
            lib_root / "clients" / "brasi" / "commercial" / "spot1" / "refs" / "fast_kitchen",
            name="fast_kitchen",
            style="Bright Scandinavian daylight kitchen look",
            lighting="Warm window sunlight",
            grade="Natural commercial",
            durations=[0.8, 0.9, 1.0, 0.7, 0.9],
            camera_moves=["push-in"],
            shot_sizes=["close-up"],
        )
        _make_mock_ref(
            lib_root / "clients" / "deliboy" / "commercial" / "spot2" / "refs" / "slow_noir",
            name="slow_noir",
            style="Moody 35mm night street film noir",
            lighting="Sodium streetlamp backlight",
            grade="High contrast moody",
            durations=[5.0, 4.5, 5.5],
            camera_moves=["track"],
            shot_sizes=["wide shot"],
        )
        # Add a finished recipe + JSONL index entry
        recipe_dir = lib_root / "clients" / "brasi" / "commercial" / "09_every_table"
        recipe_dir.mkdir(parents=True)
        (recipe_dir / "recipe.json").write_text(json.dumps({
            "schema_version": 1,
            "project_name": "09_every_table",
            "project_dir": str(recipe_dir),
            "media_kinds": ["ai_video"],
            "runtime_s": 15.4,
            "spend": {"total_usd": 14.8, "usd_per_finished_sec": 0.96},
            "deliverables": [{"file": "cuts/spot_16x9_10bit.mp4", "width": 1920, "height": 1080}],
        }), encoding="utf-8")
        (recipe_dir / "RECIPE.md").write_text("# 09_every_table\nWarm golden olive grove lighting and 10-bit master.\n", encoding="utf-8")
        idx_jsonl = self.tmp / "recipes_index.jsonl"
        idx_jsonl.write_text(json.dumps({"project_name": "09_every_table", "project_dir": str(recipe_dir), "runtime_s": 15.4, "total_usd": 14.8}) + "\n", encoding="utf-8")

        # Compounding: compose a new spot directly under lib_root and verify library indexes it immediately!
        compose_project({
            "title": "Compounded Sunset Spot",
            "mode": "ai",
            "look_lock": {"style": "Golden sunset coastal look"},
            "shots": [{"duration": 2.5, "description": "Coastal wave crash"}, {"duration": 2.5, "description": "Bottle reveal"}],
        }, lib_root / "clients" / "brasi" / "commercial" / "10_sunset_spot")

        items = index_library(roots=[idx_jsonl, lib_root])
        self.assertEqual(len(items), 4)

        self.assertEqual(len(search_library(items, kind="recipe")), 1)
        self.assertEqual(len(search_library(items, kind="ref")), 3)
        self.assertEqual([x["name"] for x in search_library(items, pacing="fast")], ["fast_kitchen"])
        self.assertEqual([x["name"] for x in search_library(items, pacing="slow")], ["slow_noir"])
        self.assertEqual([x["name"] for x in search_library(items, look="noir")], ["slow_noir"])
        self.assertEqual([x["name"] for x in search_library(items, query="sunset")], ["Compounded Sunset Spot"])
        self.assertEqual(len(search_library(items, min_duration=14.0, max_duration=16.0)), 2)
        self.assertEqual([x["name"] for x in search_library(items, min_shots=4, max_shots=6)], ["fast_kitchen"])

    # ---------------- 10. CLI End-to-End (compose --init, compose --plan, plan, library) ----------------
    def test_cli_init_compose_plan_and_library(self) -> None:
        init_dir = self.tmp / "starter"
        r_init = subprocess.run(
            [str(VENV_PYTHON), "-m", "rea_video.cli", "compose", "--init", str(init_dir), "--json"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_init.returncode, 0, r_init.stderr)
        spec_file = Path(json.loads(r_init.stdout)["init"])
        self.assertTrue(spec_file.is_file())

        out_dir = self.tmp / "compiled_cli"
        r_comp = subprocess.run(
            [str(VENV_PYTHON), "-m", "rea_video.cli", "compose", str(spec_file), "-o", str(out_dir), "--plan", "--json"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_comp.returncode, 0, r_comp.stderr)
        payload = json.loads(r_comp.stdout)
        self.assertTrue(payload["checks_ok"])
        self.assertTrue(Path(payload["plan_json"]).is_file())

        r_plan = subprocess.run(
            [str(VENV_PYTHON), "-m", "rea_video.cli", "plan", str(out_dir)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_plan.returncode, 0, r_plan.stdout + r_plan.stderr)

        r_lib = subprocess.run(
            [str(VENV_PYTHON), "-m", "rea_video.cli", "library", "--root", str(out_dir), "--json"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_lib.returncode, 0, r_lib.stderr)
        lib_rows = json.loads(r_lib.stdout)
        self.assertEqual(len(lib_rows), 1)
        self.assertEqual(lib_rows[0]["name"], "starter")

    # ---------------- 11. Real On-Disk Brasi Multi-Ref Integration ----------------
    @unittest.skipUnless(
        REAL_IKEA_REF.is_dir() and REAL_SHAUN_REF.is_dir() and REAL_BRASI_DIR.is_dir(),
        "Real Brasi references not present on disk",
    )
    def test_real_brasi_olive_grove_stampede_multi_ref(self) -> None:
        out = self.tmp / "brasi_olive_grove_stampede"
        spec = {
            "title": "Brasi Olive Grove Stampede",
            "mode": "ai",
            "model": "seedance-2.5",
            "aspect_ratio": "16:9",
            "refs": {"ikea": str(REAL_IKEA_REF), "shaun": str(REAL_SHAUN_REF)},
            "look_lock": {"ref": "ikea"},
            "pacing_ref": {"ref": "ikea", "target_duration_s": 18.0},
            "audio_ref": {"ref": "shaun", "silence_drop_s": 14.0},
            "camera_borrows": [
                {"shot": 1, "ref": "shaun", "ref_shot": 1},
                {"shot": 2, "ref": "shaun", "ref_shot": 2},
                {"shot": 3, "ref": "ikea", "ref_shot": 2},
            ],
            "brand_kit": {"client_dir": str(REAL_BRASI_DIR)},
            "cast": {
                "characters": [
                    {"id": "A", "name": "Mantiqueira Grower", "kind": "person", "look": "Weathered Brazilian farmer in olive linen shirt"},
                    {"id": "B", "name": "Brasi 350ml Bottle", "kind": "product", "look": "Brasi 350ml dark glass olive oil bottle with wood cap"},
                ],
                "scenes": [
                    {"id": "S1", "where": "Mantiqueira olive grove", "when": "golden hour", "look": "Sunlit hills of silver-green olive trees"},
                    {"id": "S2", "where": "Sunlit timber table", "when": "afternoon", "look": "Warm wooden dining table with sourdough"},
                ],
            },
            "shots": [
                {"medium": "ai_video", "scene": "S1", "cast": ["A"], "role": "hook", "description": "Mantiqueira Grower hears the harvest bell and bolts down the sunlit olive row."},
                {"medium": "ai_video", "scene": "S1", "cast": ["A"], "role": "info", "description": "Rhythmic kinetic burst of green olives cascading from woven baskets into crates."},
                {"medium": "ai_video", "scene": "S1", "cast": ["A", "B"], "role": "turn", "description": "Fresh cold-pressed golden olive oil fills the dark glass Brasi bottle."},
                {"medium": "ai_video", "scene": "S2", "cast": ["A", "B"], "role": "proof", "description": "Lush ribbon of emerald-gold Brasi olive oil pours across torn crusty bread."},
                {"medium": "ai_video", "scene": "S2", "cast": ["B"], "role": "payoff", "description": "Hero macro of the Brasi 350ml bottle with natural wood cap gleaming in sunlight."},
            ],
        }
        res = compose_project(spec, out, run_plan=True)
        self.assertEqual(res["composition_kind"], "multi_ref")
        self.assertTrue(res["checks_ok"])
        self.assertLessEqual(res["units"], 3)
        self.assertEqual(videomd.check(out), [])

        b = read_json(out / "breakdown.json")
        bk = b["compose_meta"]["brand_kit"]
        self.assertTrue(any("brasi_350ml_front_woodcap.jpg" in p["path"] for p in bk["product_refs"]))
        self.assertTrue(any("pesto-fresco-traced.otf" in f["path"] for f in bk["fonts"]))

        pjson = json.loads((out / "remake" / "plan.json").read_text(encoding="utf-8"))
        self.assertTrue(pjson["checks_ok"])
        self.assertEqual(pjson["strategy"], "assets")
        self.assertLessEqual(len(pjson["units"]), 3)
        # Default `assets` strategy produces reusable World Bible plates (1 person cast — skipping kind='product' B! — + 2 sun-locked empty locations = 3 plates)
        roles = [t["role"] for t in pjson["image_tasks"]]
        self.assertEqual(roles.count("cast_plate"), 1)
        self.assertEqual(roles.count("location_plate"), 2)
        for t in pjson["image_tasks"]:
            self.assertTrue(str(t["target"]).startswith("remake/assets/"), t["target"])
            self.assertEqual(t["product_refs"], [])
        # Product plate is unit-scoped strictly to units covering product shots (3, 4, 5), NOT shots 1-2!
        for u in pjson["units"]:
            has_prod_shot = bool(set(u["shots"]) & {3, 4, 5})
            has_prod_ref = any("brasi_350ml" in str(r.get("path") or "") for r in u["refs"])
            self.assertEqual(has_prod_ref, has_prod_shot, u)

        # Explicit `strategy: keyframes` opt-in still preserves per-shot character anchoring + shot-scoped product refs
        out_kf = self.tmp / "brasi_olive_grove_kf"
        spec_kf = dict(spec, strategy="keyframes")
        compose_project(spec_kf, out_kf, run_plan=True)
        pjson_kf = json.loads((out_kf / "remake" / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(pjson_kf["strategy"], "keyframes")
        tasks_by_shot = {int(t["shot"]): t for t in pjson_kf["image_tasks"]}
        self.assertEqual(tasks_by_shot[1]["product_refs"], [])
        self.assertEqual(tasks_by_shot[2]["product_refs"], [])
        self.assertTrue(any("shot #1" in r.lower() for r in tasks_by_shot[2]["refs"]), tasks_by_shot[2]["refs"])
        for sidx in (3, 4, 5):
            self.assertTrue(any("brasi_350ml" in r for r in tasks_by_shot[sidx]["product_refs"]), tasks_by_shot[sidx])

    def test_camera_borrows_strip_reference_object_composition_nouns(self) -> None:
        ref_dir = _make_mock_ref(
            self.tmp / "ref_jeep",
            name="ref_jeep",
            style="Moody rainy night thriller",
            lighting="Low-key night",
            grade="Cool blue shadows",
            durations=[4.0, 4.0],
            shot_sizes=["close-up", "medium close-up"],
            camera_moves=["static", "push-in"],
        )
        # Inject realistic VLM object-noun composition captions into the decomposed reference
        b_ref = read_json(ref_dir / "breakdown.json")
        b_ref["shots"][0]["vlm"]["aspects"]["framing"]["composition"] = "Two plastic water cups placed side by side on a Jeep dashboard"
        b_ref["shots"][0]["aspects"]["framing"]["result"]["composition"] = "Two plastic water cups placed side by side on a Jeep dashboard"
        (ref_dir / "breakdown.json").write_text(json.dumps(b_ref), encoding="utf-8")

        out = self.tmp / "no_noun_leak"
        spec = {
            "title": "Clean Borrow Spot",
            "mode": "ai",
            "refs": {"jeep": str(ref_dir)},
            "look_lock": {"style": "Sunlit 35mm Kodak Vision3 Mediterranean olive grove"},
            "camera_borrows": [{"shot": 1, "ref": "jeep", "ref_shot": 1}],
            "shots": [
                {"duration": 4.0, "description": "Silver-green olive branch trembling in golden morning light."},
                {"duration": 4.0, "description": "Wide panoramic horizon over terraced hills."},
            ],
        }
        compose_project(spec, out, run_plan=True)
        b_out = read_json(out / "breakdown.json")
        p_out = read_json(out / "remake" / "plan.json")
        # Borrowed framing telemetry keeps shot_size/camera_angle, NEVER "water cups" or "Jeep dashboard"!
        shot1_blob = json.dumps(b_out["shots"][0]) + json.dumps(p_out["image_tasks"][0])
        self.assertNotIn("water cups", shot1_blob.lower())
        self.assertNotIn("jeep dashboard", shot1_blob.lower())
        self.assertEqual(b_out["shots"][0]["vlm"]["shot_size"], "close-up")
        # English fallback still prompt includes look_lock style!
        self.assertIn("Kodak Vision3", p_out["image_tasks"][0]["prompt"])

    # ---------------- 12. Adversarial Generalization Kill-Tests (Unseen Domains) ----------------
    def test_unseen_domains_assets_generalization(self) -> None:
        # Domain A: 0-cast tabletop luxury watch commercial (N=0)
        watch_img = self.tmp / "caliber_watch.png"
        watch_img.write_bytes(b"\x89PNG\r\n\x1a\nWATCH")
        out_watch = self.tmp / "unseen_watch_tabletop"
        spec_watch = {
            "title": "Geneve Caliber Macro Spot",
            "mode": "ai",
            "look_lock": {"style": "High-contrast 65mm macro tabletop commercial photography on matte obsidian"},
            "swaps": [{"to": "Caliber 09 Steel Watch", "image": str(watch_img), "shots": [2, 3]}],
            "shots": [
                {"duration": 4.0, "scene": "Studio", "description": "Micro dust motes drift across dark brushed slate macro surface."},
                {"duration": 4.0, "scene": "Studio", "description": "Caliber 09 Steel Watch gears engage as sweeping hand glides across dial."},
                {"duration": 4.0, "scene": "Studio", "description": "Hero macro glide past sapphire bezel and polished steel lugs."},
            ],
        }
        compose_project(spec_watch, out_watch, run_plan=True)
        pw = json.loads((out_watch / "remake" / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(pw["strategy"], "assets")
        self.assertTrue(pw["checks_ok"])
        self.assertEqual([t["role"] for t in pw["image_tasks"]], ["location_plate"])  # 0 cast, 1 empty studio plate!
        self.assertTrue(any("caliber_watch.png" in str(r.get("path") or "") for u in pw["units"] for r in u["refs"]))

        # Domain B: Multi-location documentary/anthology (3 scenes + 2 cast + recurring vs 1-shot prop)
        out_doc = self.tmp / "unseen_expedition_anthology"
        spec_doc = {
            "title": "Highland Cartographer Anthology",
            "mode": "ai",
            "look_lock": {"style": "Naturalistic 16mm overcast documentary film stock"},
            "cast": [
                {"id": "A", "name": "Cartographer", "description": "Weathered woman in waxed olive parka"},
                {"id": "B", "name": "Boatman", "description": "Bearded local skipper in wool knit"},
            ],
            "shots": [
                {"duration": 4.0, "scene": "Harbor", "cast": ["A", "B"], "props": ["brass compass", "coffee mug"],
                 "description": "Cartographer checks brass compass on timber pier while holding coffee mug."},
                {"duration": 4.0, "scene": "Fjord", "cast": ["A", "B"], "props": ["brass compass"],
                 "description": "Boat cuts cold grey water as Cartographer sights peak with brass compass."},
                {"duration": 4.0, "scene": "Ridge", "cast": ["A"], "props": ["brass compass"],
                 "description": "Cartographer aligns brass compass over windblown topographic map on summit stone."},
            ],
        }
        compose_project(spec_doc, out_doc, run_plan=True)
        pd = json.loads((out_doc / "remake" / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(pd["strategy"], "assets")
        self.assertTrue(pd["checks_ok"])
        roles_d = [t["role"] for t in pd["image_tasks"]]
        self.assertEqual(roles_d.count("cast_plate"), 2)
        self.assertEqual(roles_d.count("location_plate"), 3)
        # Recurring prop ("brass compass", 3 shots) gets a World Bible prop_plate; 1-shot prop ("coffee mug") does NOT!
        prop_tasks = [t for t in pd["image_tasks"] if t["role"] == "prop_plate"]
        self.assertEqual(len(prop_tasks), 1)
        self.assertIn("compass", prop_tasks[0]["id"])
        # Secondary locations (Fjord, Ridge) are Wave-2 I2I locked to primary location (Harbor)
        locs = [t for t in pd["image_tasks"] if t["role"] == "location_plate"]
        self.assertEqual(locs[0]["method"], "t2i")
        for sec in locs[1:]:
            self.assertEqual(sec["method"], "i2i")
            self.assertTrue(any(locs[0]["target"] in r for r in sec["refs"]), sec["refs"])


if __name__ == "__main__":
    unittest.main()
