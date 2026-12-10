"""Universal composition compiler & compounding reference/recipe library for rea-video.

Compiles a declarative ``compose.yaml`` (or dict) into an upstream-compatible
``rea-video`` project directory (``breakdown.json``, ``remake/intent.yaml``,
``VIDEO.md`` + ``video/*.md``, and optionally ``remake/plan.json``) across:

- ``N = 0`` (pure original director treatment/script — zero reference videos)
- ``N = 1`` (single reference remake with Brand Kit & swaps)
- ``N > 1`` (multi-reference orthogonal craft mixing without Frankenspot collages)
- ``mode: shoot`` (live-action shoot planning — zero AI calls)
- ``mode: code`` / ``code_render`` (Remotion / HTML code composition — zero AI calls)

Orthogonal Craft Layer Mixing (prevents Frankenspot collages):
  - ``look_lock``: strictly ONE global lighting/color/grade/lens source
  - ``pacing_ref``: optional measured shot durations / beat curve
  - ``camera_borrows``: optional per-shot camera/framing/transitions/acting (zero pixels)
  - ``audio_ref``: optional 3-stem audio structure, BPM, silence drop, or explicit arc
  - ``brand_kit``: client fonts (.otf/.ttf), canonical product plates, palette, voices
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import yaml

from .classify import LABELS, LABEL_ZH
from .i18n import set_lang
from .util import read_json, write_json

COMPOSE_SCHEMA_VERSION = 1
VALID_COMPOSE_MODES = ("ai", "shoot", "match", "code")
DEFAULT_MODEL = "seedance-2.5"
DEFAULT_ASPECT_RATIO = "16:9"
DEFAULT_FPS = 24.0
DEFAULT_SHOT_DURATION_S = 3.0

ASPECT_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "4:3": (1440, 1080),
    "3:4": (1080, 1440),
    "21:9": (2560, 1080),
}

MEDIUM_ALIASES: dict[str, str] = {
    "ai": "ai_video",
    "ai_video": "ai_video",
    "video": "ai_video",
    "gen": "ai_video",
    "live": "live_action",
    "live_action": "live_action",
    "shoot": "live_action",
    "filmed": "live_action",
    "code": "code_render",
    "code_render": "code_render",
    "remotion": "code_render",
    "mg": "code_render",
    "motion_graphics": "code_render",
    "screen": "screen_capture",
    "screen_capture": "screen_capture",
    "still": "still_motion",
    "still_motion": "still_motion",
    "ken_burns": "still_motion",
    "hold": "static_hold",
    "static": "static_hold",
    "static_hold": "static_hold",
    "card": "static_hold",
    "3d": "cg_3d",
    "cg": "cg_3d",
    "cg_3d": "cg_3d",
    "2d": "anim_2d",
    "anim": "anim_2d",
    "anim_2d": "anim_2d",
    "stop_motion": "stop_motion",
    "avatar": "avatar",
    "film": "film_footage",
    "film_footage": "film_footage",
}

FONT_EXTENSIONS = (".otf", ".ttf")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
_SKIP_SCAN_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".shop-browser",
    ".next",
    ".cache",
    "vlm_cache",
    "shots",
    "frames",
    "clips",
    "stems",
    "sfx",
    "moments",
    "packaging",
    "remake",
    "takes",
    "cuts",
    "survey",
    "video",
    "audio",
}
_SKIP_FONT_DIRS = _SKIP_SCAN_DIRS | {"commercial", "deliverables", "output", "tmp"}
_PRODUCT_PRIORITY = ("hero", "front", "primary", "main", "canonical", "product", "angle")

_CAMERA_MOVE_FEATURES: dict[str, dict[str, Any]] = {
    "static": {"camera": "static_with_subject_motion", "camera_traj": "static", "zoom_per_s": 0.0, "pan_px_per_s": 0.0},
    "push-in": {"camera": "smooth_move", "camera_traj": "push_in", "zoom_per_s": 0.08, "pan_px_per_s": 2.0},
    "push_in": {"camera": "smooth_move", "camera_traj": "push_in", "zoom_per_s": 0.08, "pan_px_per_s": 2.0},
    "pull-out": {"camera": "smooth_move", "camera_traj": "pull_out", "zoom_per_s": -0.08, "pan_px_per_s": 2.0},
    "pull_out": {"camera": "smooth_move", "camera_traj": "pull_out", "zoom_per_s": -0.08, "pan_px_per_s": 2.0},
    "pan": {"camera": "smooth_move", "camera_traj": "pan_right", "zoom_per_s": 0.0, "pan_px_per_s": 24.0},
    "pan_left": {"camera": "smooth_move", "camera_traj": "pan_left", "zoom_per_s": 0.0, "pan_px_per_s": 24.0},
    "pan_right": {"camera": "smooth_move", "camera_traj": "pan_right", "zoom_per_s": 0.0, "pan_px_per_s": 24.0},
    "tilt_up": {"camera": "smooth_move", "camera_traj": "tilt_up", "zoom_per_s": 0.0, "pan_px_per_s": 18.0},
    "tilt_down": {"camera": "smooth_move", "camera_traj": "tilt_down", "zoom_per_s": 0.0, "pan_px_per_s": 18.0},
    "track": {"camera": "smooth_move", "camera_traj": "pan_right", "zoom_per_s": 0.0, "pan_px_per_s": 32.0},
    "follow": {"camera": "smooth_move", "camera_traj": "pan_right", "zoom_per_s": 0.0, "pan_px_per_s": 28.0},
    "orbit": {"camera": "smooth_move", "camera_traj": "pan_right", "zoom_per_s": 0.0, "pan_px_per_s": 26.0, "rot_deg_per_s": 4.0},
    "handheld": {"camera": "handheld_like", "camera_traj": "handheld", "zoom_per_s": 0.0, "pan_px_per_s": 14.0, "sign_flip_rate": 0.45},
}

_BORROWABLE_CAMERA_FEATURE_KEYS = (
    "camera",
    "camera_traj",
    "zoom_per_s",
    "pan_px_per_s",
    "pan_dir_deg",
    "rot_deg_per_s",
    "radial_zoom_per_s",
    "net_zoom_pct",
    "motion_regime",
    "sign_flip_rate",
    "local_motion_ratio",
)


class ComposeValidationError(ValueError):
    """Raised when compose.yaml violates schema or Frankenspot look-lock rules."""


# ---------------------------------------------------------------- helpers


def _norm_medium(raw: Any, default: str) -> str:
    if raw is None or not str(raw).strip():
        return default
    key = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    mapped = MEDIUM_ALIASES.get(key, key)
    if mapped not in LABELS:
        raise ComposeValidationError(
            f"Unsupported shot medium '{raw}'. Valid mediums: {', '.join(LABELS)}"
        )
    return mapped


def _resolve_path(raw: str | Path, base_dir: Path | None = None) -> Path:
    p = Path(str(raw)).expanduser()
    if not p.is_absolute() and base_dir is not None:
        cand = (base_dir / p).resolve()
        if cand.exists():
            return cand
        return cand
    return p.resolve()


def _parse_resolution(spec: dict, fallback_ar: str) -> tuple[int, int, str]:
    ar = str(spec.get("aspect_ratio") or fallback_ar or DEFAULT_ASPECT_RATIO).strip()
    res = spec.get("resolution")
    if isinstance(res, str) and "x" in res.lower():
        parts = res.lower().split("x", 1)
        try:
            w, h = int(parts[0].strip()), int(parts[1].strip())
            if w > 0 and h > 0:
                return w, h, ar
        except ValueError:
            pass
    w_raw, h_raw = spec.get("width"), spec.get("height")
    if isinstance(w_raw, (int, float)) and isinstance(h_raw, (int, float)) and w_raw > 0 and h_raw > 0:
        return int(w_raw), int(h_raw), ar
    w, h = ASPECT_RESOLUTIONS.get(ar, (1920, 1080))
    return w, h, ar


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")
    return s or "composed_spot"


def _default_features(medium: str, camera_move: str | None = None) -> dict[str, Any]:
    move_key = str(camera_move or "static").strip().lower().replace(" ", "_")
    cam_patch = _CAMERA_MOVE_FEATURES.get(move_key, _CAMERA_MOVE_FEATURES["static"])
    base: dict[str, Any] = {
        "tex_fine": 0.35 if medium not in ("code_render", "screen_capture") else 0.03,
        "grad_share": 0.55,
        "grad_clean": 0.80,
        "vivid": 0.25,
        "hue_n": 3.0,
        "sat_p90": 0.45,
        "lit_ratio": 0.65,
        "lit_smooth": 0.72,
        "lit_peaks": 0.40,
        "detail_ratio": 0.15,
        "detail_smooth": 0.70,
        "detail_peaks": 0.50,
        "light_ratio": 0.0,
        "ink_ratio": 0.95,
        "ink_smooth": 0.80,
        "ink_peaks": 0.25,
        "noise_sigma": 0.12,
        "flat_ratio": 0.12 if medium not in ("code_render", "screen_capture") else 0.75,
        "dark_ratio": 0.10,
        "dark_std": 2.0,
        "dark_flat": 0.20,
        "flat_lit": 0.08,
        "palette95": 88,
        "edge_density": 0.08,
        "axis_edge_ratio": 0.32 if medium not in ("code_render", "screen_capture") else 0.72,
        "saturation": 0.30,
        "luma": 120.0,
        "contrast": 46.0,
        "dup_count": 0,
        "pair_mad_median": 0.0 if medium == "static_hold" else 5.5,
        "pair_mad_p90": 0.0 if medium == "static_hold" else 11.0,
        "dup_ratio": 1.0 if medium == "static_hold" else 0.0,
        "dup_period": None,
        "dup_regularity": 0.0,
        "moving_pair_ratio": 0.0 if medium == "static_hold" else 0.95,
        "zero_pixel_ratio": 0.98 if medium == "static_hold" else 0.15,
        "temporal_noise": 0.0 if medium == "static_hold" else 1.2,
        "spatial_std_noise": 0.08,
        "start_end_mad": 0.0 if medium == "static_hold" else 35.0,
        "sharp_alt": 0.0,
        "sharp_period": None,
        "sharp_period_ac": 0.0,
        "motion_pairs": 12,
        "zoom_per_s": 0.0,
        "pan_px_per_s": 0.0,
        "pan_dir_deg": 0.0,
        "rot_deg_per_s": 0.0,
        "flow_median": 0.0 if medium == "static_hold" else 1.8,
        "flow_p90": 0.0 if medium == "static_hold" else 5.4,
        "rigid_inlier_ratio": 0.95 if medium == "still_motion" else 0.70,
        "rigid_residual": 0.12,
        "local_motion_ratio": 0.0 if medium in ("static_hold", "still_motion") else 0.22,
        "trans_cv": 0.50,
        "sign_flip_rate": 0.15,
        "kenburns_score": 0.85 if medium == "still_motion" else 0.0,
        "comp_block_p98": 30.0,
        "camera": "static" if medium == "static_hold" else ("planar_zoom_pan" if medium == "still_motion" else "static_with_subject_motion"),
        "radial_zoom_per_s": 0.0,
        "net_zoom_pct": 0.0,
        "parallax_score": 0.0,
        "camera_traj": "static",
        "pose_change": 0.0 if medium in ("static_hold", "still_motion", "code_render") else 0.20,
        "motion_regime": "static" if medium == "static_hold" else "anchored_pose",
        "face_presence": 0.0,
        "face_area": 0.0,
    }
    if medium not in ("static_hold", "still_motion"):
        base.update(cam_patch)
    elif medium == "still_motion":
        base["zoom_per_s"] = cam_patch.get("zoom_per_s") or 0.04
        base["pan_px_per_s"] = cam_patch.get("pan_px_per_s") or 0.0
    return base


# ---------------------------------------------------------------- reference loading


def load_reference(ref_path: str | Path, alias: str | None = None, base_dir: Path | None = None) -> dict[str, Any]:
    """Load a decomposed rea-video reference directory (or breakdown.json path)."""
    p = _resolve_path(ref_path, base_dir=base_dir)
    if p.is_dir():
        bpath = p / "breakdown.json"
        ref_dir = p
    elif p.is_file() and p.name == "breakdown.json":
        bpath = p
        ref_dir = p.parent
    else:
        raise ComposeValidationError(f"Reference path not found or missing breakdown.json: {p}")
    if not bpath.is_file():
        raise ComposeValidationError(f"Reference directory has no breakdown.json: {ref_dir}")
    try:
        data = read_json(bpath)
    except (OSError, ValueError) as exc:
        raise ComposeValidationError(f"Failed to read breakdown.json at {bpath}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("shots"), list):
        raise ComposeValidationError(f"Invalid breakdown.json (missing shots list): {bpath}")
    return {
        "alias": alias or ref_dir.name,
        "dir": ref_dir,
        "breakdown_path": bpath,
        "breakdown": data,
    }


def _collect_refs(spec: dict, base_dir: Path | None) -> dict[str, dict[str, Any]]:
    """Resolve explicit `refs:` map plus any inline ref directory paths in layer fields."""
    refs: dict[str, dict[str, Any]] = {}
    by_dir: dict[Path, str] = {}

    def _register(alias: str | None, raw_path: str | Path) -> str:
        resolved = _resolve_path(raw_path, base_dir=base_dir)
        rdir = resolved.parent if resolved.name == "breakdown.json" else resolved
        if rdir in by_dir:
            return by_dir[rdir]
        ref = load_reference(resolved, alias=alias, base_dir=base_dir)
        key = alias or ref["alias"]
        while key in refs and refs[key]["dir"] != ref["dir"]:
            key = f"{key}_{len(refs) + 1}"
        ref["alias"] = key
        refs[key] = ref
        by_dir[ref["dir"]] = key
        return key

    raw_refs = spec.get("refs")
    if isinstance(raw_refs, dict):
        for k, v in raw_refs.items():
            if not isinstance(v, (str, Path)) or not str(v).strip():
                raise ComposeValidationError(f"refs.{k} must be a path to a decomposed reference directory")
            _register(str(k).strip(), v)
    elif isinstance(raw_refs, list):
        for idx, v in enumerate(raw_refs, 1):
            if isinstance(v, dict) and v.get("path"):
                _register(str(v.get("id") or v.get("alias") or f"ref{idx}"), v["path"])
            elif isinstance(v, (str, Path)):
                _register(None, v)
            else:
                raise ComposeValidationError(f"Invalid entry in refs list: {v!r}")
    elif raw_refs is not None:
        raise ComposeValidationError("`refs` must be a mapping {alias: dir} or list of paths")

    def _maybe_inline(val: Any) -> None:
        if isinstance(val, (str, Path)):
            s = str(val).strip()
            if s and s not in refs:
                p = _resolve_path(s, base_dir=base_dir)
                if p.exists():
                    _register(None, p)

    # Allow inline paths in look_lock / pacing_ref / audio_ref / camera_borrows
    ll = spec.get("look_lock")
    if isinstance(ll, (str, Path)):
        _maybe_inline(ll)
    elif isinstance(ll, dict) and ll.get("ref"):
        _maybe_inline(ll["ref"])
    pr = spec.get("pacing_ref")
    if isinstance(pr, (str, Path)):
        _maybe_inline(pr)
    elif isinstance(pr, dict) and pr.get("ref"):
        _maybe_inline(pr["ref"])
    ar = spec.get("audio_ref")
    if isinstance(ar, (str, Path)):
        _maybe_inline(ar)
    elif isinstance(ar, dict) and ar.get("ref"):
        _maybe_inline(ar["ref"])
    cbs = spec.get("camera_borrows")
    if isinstance(cbs, list):
        for cb in cbs:
            if isinstance(cb, dict) and cb.get("ref"):
                _maybe_inline(cb["ref"])
    elif isinstance(cbs, dict):
        for cb in cbs.values():
            if isinstance(cb, dict) and cb.get("ref"):
                _maybe_inline(cb["ref"])
    for sh in spec.get("shots") or []:
        if isinstance(sh, dict):
            for key in ("camera_borrow", "borrow"):
                cb = sh.get(key)
                if isinstance(cb, dict) and cb.get("ref"):
                    _maybe_inline(cb["ref"])
    return refs


def _lookup_ref(token: Any, refs: dict[str, dict[str, Any]], base_dir: Path | None, field: str) -> dict[str, Any]:
    if not isinstance(token, (str, Path)) or not str(token).strip():
        raise ComposeValidationError(f"{field}: expected a reference alias or path, got {token!r}")
    s = str(token).strip()
    if s in refs:
        return refs[s]
    p = _resolve_path(s, base_dir=base_dir)
    rdir = p.parent if p.name == "breakdown.json" else p
    for r in refs.values():
        if r["dir"] == rdir:
            return r
    raise ComposeValidationError(f"{field}: unknown reference '{s}' (available: {', '.join(refs) or 'none'})")


# ---------------------------------------------------------------- Frankenspot & Look Lock


def _extract_ref_look(ref: dict[str, Any]) -> dict[str, Any]:
    b = ref["breakdown"]
    whole = b.get("whole_video_vlm") or {}
    w_asp = whole.get("aspects") or {}
    shots = b.get("shots") or []

    style = str(whole.get("style") or "").strip()
    if not style:
        styles = [str((s.get("vlm") or {}).get("style") or "").strip() for s in shots]
        styles = [x for x in dict.fromkeys(styles) if x]
        style = "; ".join(styles[:2])

    lighting_text = str((w_asp.get("lighting") or {}).get("lighting_overall") or "").strip()
    grade_text = str((w_asp.get("grade") or {}).get("grade_overall") or "").strip()
    lens_text = str((w_asp.get("camera") or {}).get("gear_guess") or "").strip()

    # Representative measured lighting/grade from the longest photographic shot in look_lock ref
    best_shot = max(
        shots,
        key=lambda s: float(s.get("duration") or 0.0)
        if ((s.get("aspects") or {}).get("lighting") or (s.get("aspects") or {}).get("grade"))
        else -1.0,
        default={},
    )
    asp = best_shot.get("aspects") or {}
    vlm_asp = (best_shot.get("vlm") or {}).get("aspects") or {}
    if not lighting_text:
        lighting_text = str((vlm_asp.get("lighting") or {}).get("lighting_setup") or "").strip()
    if not grade_text:
        grade_text = str((vlm_asp.get("grade") or {}).get("color_grade") or "").strip()
    if not lens_text:
        lens_text = str((vlm_asp.get("camera") or {}).get("lens") or "").strip()

    palette: list[str] = []
    for s in shots:
        pal = (s.get("motion") or {}).get("palette") or {}
        for c in pal.get("colours") or []:
            hx = str(c.get("hex") or "").strip()
            if hx and hx not in palette:
                palette.append(hx)
            if len(palette) >= 6:
                break
        if len(palette) >= 6:
            break

    return {
        "source": f"ref:{ref['alias']}",
        "ref_alias": ref["alias"],
        "ref_dir": str(ref["dir"]),
        "style": style,
        "lighting": lighting_text,
        "grade": grade_text,
        "lens": lens_text,
        "palette": palette,
        "_lighting_aspect": copy.deepcopy(asp.get("lighting") or {}),
        "_grade_aspect": copy.deepcopy(asp.get("grade") or {}),
        "_vlm_lighting": copy.deepcopy(vlm_asp.get("lighting") or {}),
        "_vlm_grade": copy.deepcopy(vlm_asp.get("grade") or {}),
    }


def _resolve_look_lock(spec: dict, refs: dict[str, dict[str, Any]], base_dir: Path | None) -> dict[str, Any]:
    """Enforce strictly ONE global look/lighting/color/lens source (Frankenspot guard)."""
    raw = spec.get("look_lock")

    # Reject multi-ref lists or plural ref dicts immediately
    if isinstance(raw, (list, tuple)):
        raise ComposeValidationError(
            "Frankenspot guard: `look_lock` must specify strictly ONE look source (a single ref alias/dir or one explicit look block), never a list of multiple looks."
        )
    if isinstance(raw, dict):
        if "refs" in raw or "sources" in raw or "look_refs" in raw:
            raise ComposeValidationError(
                "Frankenspot guard: `look_lock` cannot mix multiple references (`refs`/`sources`/`look_refs`). Pick strictly ONE `ref` or an explicit look block."
            )
        ref_fields = [k for k in ("ref", "ref_dir", "source_ref") if raw.get(k) is not None]
        if len(ref_fields) > 1:
            vals = {str(raw[k]).strip() for k in ref_fields}
            if len(vals) > 1:
                raise ComposeValidationError(
                    "Frankenspot guard: `look_lock` names multiple conflicting reference sources."
                )
        ref_token = next((raw[k] for k in ref_fields), None)
        if isinstance(ref_token, (list, tuple)):
            raise ComposeValidationError(
                "Frankenspot guard: `look_lock.ref` must be a single reference alias or path, not a list."
            )
    else:
        ref_token = None

    if raw is None:
        if len(refs) > 1:
            raise ComposeValidationError(
                f"Frankenspot guard: multi-ref composition ({len(refs)} refs: {', '.join(refs)}) requires an explicit `look_lock` naming strictly ONE ref or an explicit look block."
            )
        if len(refs) == 1:
            only_ref = next(iter(refs.values()))
            look = _extract_ref_look(only_ref)
        else:
            # N = 0 pure original with no explicit look_lock block: synthesize from top-level hints
            look = {
                "source": "explicit",
                "ref_alias": None,
                "ref_dir": None,
                "style": str(spec.get("style") or "Naturalistic commercial cinematography, crisp textures, balanced dynamic range.").strip(),
                "lighting": str(spec.get("lighting") or "Motivated natural key light with soft fill and clean subject separation.").strip(),
                "grade": str(spec.get("grade") or "Natural balanced commercial colour grade.").strip(),
                "lens": str(spec.get("lens") or "35mm cinema prime, shallow depth of field.").strip(),
                "palette": [str(c).strip() for c in (spec.get("palette") or []) if str(c).strip()],
                "_lighting_aspect": {},
                "_grade_aspect": {},
                "_vlm_lighting": {},
                "_vlm_grade": {},
            }
    elif isinstance(raw, (str, Path)):
        ref = _lookup_ref(raw, refs, base_dir, "look_lock")
        look = _extract_ref_look(ref)
    elif isinstance(raw, dict):
        if ref_token is not None:
            ref = _lookup_ref(ref_token, refs, base_dir, "look_lock.ref")
            look = _extract_ref_look(ref)
            for k in ("style", "lighting", "grade", "lens"):
                if raw.get(k):
                    look[k] = str(raw[k]).strip()
            if isinstance(raw.get("palette"), list) and raw["palette"]:
                look["palette"] = [str(c).strip() for c in raw["palette"] if str(c).strip()]
        else:
            style = str(raw.get("style") or "").strip()
            lighting = str(raw.get("lighting") or "").strip()
            grade = str(raw.get("grade") or "").strip()
            lens = str(raw.get("lens") or "").strip()
            palette = [str(c).strip() for c in (raw.get("palette") or []) if str(c).strip()]
            if not any((style, lighting, grade, lens, palette)):
                raise ComposeValidationError(
                    "look_lock block is empty: provide `ref: <alias>` or explicit style/lighting/grade/lens/palette fields."
                )
            if not style:
                style = "; ".join(x for x in (lighting, grade, lens) if x)
            look = {
                "source": "explicit",
                "ref_alias": None,
                "ref_dir": None,
                "style": style,
                "lighting": lighting,
                "grade": grade,
                "lens": lens,
                "palette": palette,
                "_lighting_aspect": {},
                "_grade_aspect": {},
                "_vlm_lighting": {"lighting_setup": lighting} if lighting else {},
                "_vlm_grade": {"color_grade": grade} if grade else {},
            }
    else:
        raise ComposeValidationError(f"Invalid look_lock type: {type(raw).__name__}")

    # Enforce per-shot look_ref / style_ref cannot conflict with global look_lock
    for idx, sh in enumerate(spec.get("shots") or [], 1):
        if not isinstance(sh, dict):
            continue
        for k in ("look_ref", "style_ref"):
            val = sh.get(k)
            if val is not None and str(val).strip():
                if look["ref_alias"] is None or str(val).strip() != look["ref_alias"]:
                    raise ComposeValidationError(
                        f"Frankenspot guard: shot #{idx} sets `{k}: {val}`, conflicting with global `look_lock` ({look['source']}). All shots must share ONE global look_lock."
                    )
    return look


def _validate_no_frankenspot_pixels(spec: dict, refs: dict[str, dict[str, Any]], look_lock: dict[str, Any]) -> None:
    """Reject conflicting multi-look raw pixel mixing when N > 1 refs are used."""
    if len(refs) <= 1:
        return
    vref = str(spec.get("video_ref") or "").strip().lower()
    iref = str(spec.get("image_ref") or "").strip().lower()
    strat = str(spec.get("strategy") or "").strip().lower()
    if vref == "source":
        raise ComposeValidationError(
            "Frankenspot guard: `video_ref: source` is forbidden in multi-ref (N > 1) compositions to prevent raw pixel/look leakage across references. Use `video_ref: none` (or structural `depth`/`edge`)."
        )
    if iref == "source":
        raise ComposeValidationError(
            "Frankenspot guard: `image_ref: source` is forbidden in multi-ref (N > 1) compositions to prevent raw pixel/look leakage across references. Use `image_ref: none` (or structural `depth`/`edge`) with Brand Kit refs."
        )
    if strat == "edit":
        raise ComposeValidationError(
            "Frankenspot guard: `strategy: edit` requires a single source video (N = 1) and cannot be used in multi-ref (N > 1) compositions."
        )
    for idx, sh in enumerate(spec.get("shots") or [], 1):
        if not isinstance(sh, dict):
            continue
        if sh.get("pixel_ref") and str(sh["pixel_ref"]).strip() != (look_lock.get("ref_alias") or ""):
            raise ComposeValidationError(
                f"Frankenspot guard: shot #{idx} requests raw pixel_ref '{sh['pixel_ref']}' outside look_lock ({look_lock['source']})."
            )


# ---------------------------------------------------------------- Brand Kit discovery


def _product_sort_key(path: Path) -> tuple[int, str]:
    stem = path.stem.lower()
    for rank, kw in enumerate(_PRODUCT_PRIORITY):
        if kw in stem:
            return (rank, path.name.lower())
    return (len(_PRODUCT_PRIORITY), path.name.lower())


def _font_sort_key(path: Path) -> tuple[int, str]:
    low = str(path).lower()
    if "/dist/" in low or "/build/" in low:
        return (2, path.name.lower())
    if "/fonts/" in low:
        return (0, path.name.lower())
    return (1, path.name.lower())


def discover_brand_kit(raw_kit: dict | None, base_dir: Path | None = None) -> dict[str, Any]:
    """Auto-discover client fonts (.otf/.ttf) & canonical product plates, merged with explicit Brand Kit fields."""
    kit = raw_kit if isinstance(raw_kit, dict) else {}
    client_dir_raw = kit.get("client_dir")
    client_dir: Path | None = None
    if isinstance(client_dir_raw, (str, Path)) and str(client_dir_raw).strip():
        client_dir = _resolve_path(client_dir_raw, base_dir=base_dir)

    brand_name = str(kit.get("brand_name") or kit.get("name") or (client_dir.name.title() if client_dir else "")).strip()

    product_refs: list[dict[str, Any]] = []
    seen_prod_paths: set[str] = set()

    def _add_product(item: Any, *, explicit: bool) -> None:
        if isinstance(item, (str, Path)):
            p = _resolve_path(item, base_dir=base_dir)
            key = str(p)
            if key in seen_prod_paths:
                return
            seen_prod_paths.add(key)
            product_refs.append({
                "id": _slug(p.stem),
                "label": p.stem.replace("_", " ").replace("-", " ").strip(),
                "path": key,
                "role": "product",
                "swap_from": "",
                "explicit": explicit,
                "exists": p.is_file(),
            })
        elif isinstance(item, dict) and item.get("path"):
            p = _resolve_path(item["path"], base_dir=base_dir)
            key = str(p)
            if key in seen_prod_paths:
                return
            seen_prod_paths.add(key)
            product_refs.append({
                "id": str(item.get("id") or _slug(p.stem)).strip(),
                "label": str(item.get("label") or item.get("to") or p.stem.replace("_", " ")).strip(),
                "path": key,
                "role": str(item.get("role") or "product").strip(),
                "swap_from": str(item.get("swap_from") or item.get("from") or "").strip(),
                "explicit": explicit,
                "exists": p.is_file(),
            })

    for item in kit.get("product_refs") or []:
        _add_product(item, explicit=True)

    fonts: list[dict[str, Any]] = []
    seen_font_paths: set[str] = set()
    seen_font_names: set[str] = set()

    def _add_font(item: Any, *, explicit: bool) -> None:
        if isinstance(item, (str, Path)):
            p = _resolve_path(item, base_dir=base_dir)
            name = p.stem
        elif isinstance(item, dict) and item.get("path"):
            p = _resolve_path(item["path"], base_dir=base_dir)
            name = str(item.get("name") or p.stem).strip()
        else:
            return
        key = str(p)
        fname_key = p.name.lower()
        if key in seen_font_paths or (not explicit and fname_key in seen_font_names):
            return
        seen_font_paths.add(key)
        seen_font_names.add(fname_key)
        fonts.append({
            "name": name,
            "path": key,
            "ext": p.suffix.lower(),
            "explicit": explicit,
            "exists": p.is_file(),
        })

    for item in kit.get("fonts") or []:
        _add_font(item, explicit=True)

    # Auto-discovery from client_dir (non-destructive, deterministic)
    if client_dir is not None and client_dir.is_dir():
        # 1. Product plates in canonical product directories
        prod_candidates: list[Path] = []
        for rel in ("products", "brand/products", "assets/products"):
            pdir = client_dir / rel
            if pdir.is_dir():
                for child in sorted(pdir.iterdir()):
                    if child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS and not child.name.startswith("."):
                        prod_candidates.append(child)
        for p in sorted(prod_candidates, key=_product_sort_key):
            _add_product(p, explicit=False)

        # 2. Brand fonts (.otf / .ttf) anywhere cleanly inside client_dir (skipping hidden / build noise)
        font_candidates: list[Path] = []

        def _walk_fonts(root: Path, depth: int = 0) -> None:
            if depth > 5:
                return
            try:
                entries = sorted(root.iterdir())
            except OSError:
                return
            for entry in entries:
                nm = entry.name
                if nm.startswith(".") or nm in _SKIP_FONT_DIRS:
                    continue
                if entry.is_dir():
                    _walk_fonts(entry, depth + 1)
                elif entry.is_file() and entry.suffix.lower() in FONT_EXTENSIONS:
                    font_candidates.append(entry)

        _walk_fonts(client_dir)
        for f in sorted(font_candidates, key=_font_sort_key):
            _add_font(f, explicit=False)

    palette = [str(c).strip() for c in (kit.get("palette") or []) if str(c).strip()]
    voices: list[dict[str, Any]] = []
    for idx, v in enumerate(kit.get("voices") or [], 1):
        if isinstance(v, str) and v.strip():
            voices.append({"id": f"voice_{idx}", "name": v.strip(), "provider": "gemini-3.8-flash-tts", "prompt": v.strip()})
        elif isinstance(v, dict):
            voices.append({
                "id": str(v.get("id") or f"voice_{idx}").strip(),
                "name": str(v.get("name") or v.get("id") or f"Voice {idx}").strip(),
                "provider": str(v.get("provider") or "gemini-3.8-flash-tts").strip(),
                "prompt": str(v.get("prompt") or v.get("description") or "").strip(),
                **({"voice_id": str(v["voice_id"]).strip()} if v.get("voice_id") else {}),
            })

    return {
        "client_dir": str(client_dir) if client_dir else None,
        "brand_name": brand_name,
        "product_refs": product_refs,
        "fonts": fonts,
        "palette": palette,
        "voices": voices,
    }


# ---------------------------------------------------------------- Pacing, Camera Borrows & Audio


def _resolve_pacing(spec: dict, refs: dict[str, dict[str, Any]], base_dir: Path | None) -> dict[str, Any]:
    raw = spec.get("pacing_ref")
    if raw is None:
        return {"source": "explicit", "ref_alias": None, "ref_dir": None, "durations": [], "transitions": [], "ref_shots": []}

    scale = 1.0
    target_dur: float | None = None
    shot_indices: list[int] | None = None
    if isinstance(raw, (str, Path)):
        ref = _lookup_ref(raw, refs, base_dir, "pacing_ref")
    elif isinstance(raw, dict) and raw.get("ref"):
        ref = _lookup_ref(raw["ref"], refs, base_dir, "pacing_ref.ref")
        if raw.get("scale") is not None:
            scale = float(raw["scale"])
        if raw.get("target_duration_s") is not None:
            target_dur = float(raw["target_duration_s"])
        if isinstance(raw.get("shot_indices"), list) and raw["shot_indices"]:
            shot_indices = [int(i) for i in raw["shot_indices"]]
    else:
        raise ComposeValidationError(f"Invalid pacing_ref: {raw!r}")

    ref_shots = ref["breakdown"].get("shots") or []
    if shot_indices:
        by_idx = {int(s["index"]): s for s in ref_shots}
        chosen = []
        for idx in shot_indices:
            if idx not in by_idx:
                raise ComposeValidationError(f"pacing_ref.shot_indices: shot #{idx} not found in ref '{ref['alias']}'")
            chosen.append(by_idx[idx])
    else:
        chosen = list(ref_shots)

    durs = [max(0.3, float(s.get("duration") or DEFAULT_SHOT_DURATION_S) * scale) for s in chosen]
    if target_dur is not None and target_dur > 0 and durs:
        cur_sum = sum(durs)
        if cur_sum > 0:
            factor = target_dur / cur_sum
            durs = [max(0.3, round(d * factor, 2)) for d in durs]
    else:
        durs = [round(d, 2) for d in durs]
    transitions = [str(s.get("transition_in") or ("start" if i == 0 else "cut")) for i, s in enumerate(chosen)]
    return {
        "source": f"ref:{ref['alias']}",
        "ref_alias": ref["alias"],
        "ref_dir": str(ref["dir"]),
        "durations": durs,
        "transitions": transitions,
        "ref_shots": chosen,
    }


def _map_pacing_durations(pacing_durs: list[float], n_target: int) -> list[float]:
    """Map N_ref measured shot durations onto N_target authored shots while preserving pacing curve."""
    if not pacing_durs or n_target <= 0:
        return [DEFAULT_SHOT_DURATION_S] * n_target
    if len(pacing_durs) == n_target:
        return list(pacing_durs)
    if len(pacing_durs) > n_target:
        # Group consecutive ref beats into n_target buckets (preserves total duration and rhythm shape)
        out: list[float] = []
        m = len(pacing_durs)
        for i in range(n_target):
            a = int(round(i * m / n_target))
            b = max(a + 1, int(round((i + 1) * m / n_target)))
            out.append(round(sum(pacing_durs[a:b]), 2))
        return out
    # Fewer ref durations than authored shots: cycle the measured beat curve
    return [pacing_durs[i % len(pacing_durs)] for i in range(n_target)]


def _strip_framing_nouns(obj: Any) -> Any:
    """Remove free-text reference-object `composition` captions from borrowed framing telemetry
    while keeping pure optical/geometric fields (shot_size, camera_angle, position, center_x/y, area)."""
    if not isinstance(obj, dict):
        return copy.deepcopy(obj)
    out: dict[str, Any] = {}
    for k, v in obj.items():
        if k == "composition":
            continue
        out[k] = _strip_framing_nouns(v) if isinstance(v, dict) else copy.deepcopy(v)
    return out


def _extract_camera_borrow(ref: dict[str, Any], ref_shot_idx: int, fields: list[str] | None = None) -> dict[str, Any]:
    """Extract ONLY pixel-free camera/framing/transition/acting craft telemetry from a ref shot."""
    shots = ref["breakdown"].get("shots") or []
    src = next((s for s in shots if int(s.get("index") or 0) == ref_shot_idx), None)
    if src is None:
        raise ComposeValidationError(
            f"camera_borrows: shot #{ref_shot_idx} not found in reference '{ref['alias']}' (has {len(shots)} shots)"
        )
    allowed = set(fields) if fields else {"camera_move", "framing", "shot_size", "camera_angle", "transition_in", "acting"}
    borrowed_fields: list[str] = []

    src_feat = src.get("features") or {}
    feat_patch = {k: src_feat[k] for k in _BORROWABLE_CAMERA_FEATURE_KEYS if k in src_feat}
    src_asp = src.get("aspects") or {}
    src_vlm = src.get("vlm") or {}
    src_vlm_asp = src_vlm.get("aspects") or {}

    out: dict[str, Any] = {
        "ref_alias": ref["alias"],
        "ref_dir": str(ref["dir"]),
        "ref_shot": ref_shot_idx,
        "features": {},
        "aspects": {},
        "vlm_aspects": {},
        "shot_size": None,
        "camera_move": None,
        "transition_in": None,
        "transition": None,
        "performance": None,
    }

    if "camera_move" in allowed or "camera" in allowed:
        out["features"].update(feat_patch)
        if src_asp.get("camera"):
            out["aspects"]["camera"] = copy.deepcopy(src_asp["camera"])
        if src_vlm_asp.get("camera"):
            cam_vlm = {k: v for k, v in src_vlm_asp["camera"].items() if k in ("camera_support", "speed")}
            if cam_vlm:
                out["vlm_aspects"]["camera"] = cam_vlm
        if src_vlm.get("camera_move"):
            out["camera_move"] = str(src_vlm["camera_move"])
        borrowed_fields.append("camera_move")

    if allowed & {"framing", "shot_size", "camera_angle"}:
        if src_asp.get("framing"):
            out["aspects"]["framing"] = _strip_framing_nouns(src_asp["framing"])
        if src_vlm_asp.get("framing"):
            out["vlm_aspects"]["framing"] = _strip_framing_nouns(src_vlm_asp["framing"])
        if src_vlm.get("shot_size"):
            out["shot_size"] = str(src_vlm["shot_size"])
        borrowed_fields.append("framing")

    if "transition_in" in allowed or "transitions" in allowed:
        tr_in = src.get("transition_in")
        if tr_in and tr_in != "start":
            out["transition_in"] = str(tr_in)
            if src.get("transition"):
                out["transition"] = copy.deepcopy(src["transition"])
            borrowed_fields.append("transition_in")

    if "acting" in allowed or "performance" in allowed:
        perf = (src.get("review") or {}).get("performance") or src_vlm.get("performance")
        if isinstance(perf, dict) and perf:
            # Copy acting kinetics/emotion without leaking character identity
            clean_perf = {
                k: copy.deepcopy(perf[k])
                for k in ("emotion", "intensity", "face", "body", "arc", "key", "en")
                if k in perf and perf[k] not in (None, "")
            }
            if clean_perf:
                out["performance"] = clean_perf
                borrowed_fields.append("acting")

    out["borrowed"] = borrowed_fields
    return out


def _resolve_camera_borrows(
    spec: dict,
    refs: dict[str, dict[str, Any]],
    base_dir: Path | None,
) -> dict[int, dict[str, Any]]:
    borrows: dict[int, dict[str, Any]] = {}

    def _add(shot_idx: int, item: dict[str, Any]) -> None:
        ref = _lookup_ref(item.get("ref"), refs, base_dir, f"camera_borrows[shot={shot_idx}].ref")
        ref_shot = int(item.get("ref_shot") or item.get("source_shot") or shot_idx)
        fields = item.get("fields") if isinstance(item.get("fields"), list) else None
        borrows[shot_idx] = _extract_camera_borrow(ref, ref_shot, fields=fields)

    raw = spec.get("camera_borrows")
    if isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict) or not entry.get("shot"):
                raise ComposeValidationError(f"Each camera_borrows entry must be a dict with `shot` and `ref`: {entry!r}")
            _add(int(entry["shot"]), entry)
    elif isinstance(raw, dict):
        for k, entry in raw.items():
            if not isinstance(entry, dict):
                raise ComposeValidationError(f"camera_borrows[{k}] must be a dict with `ref` and `ref_shot`")
            _add(int(k), entry)
    elif raw is not None:
        raise ComposeValidationError("`camera_borrows` must be a list or mapping keyed by shot index")

    for idx, sh in enumerate(spec.get("shots") or [], 1):
        if not isinstance(sh, dict):
            continue
        shot_idx = int(sh.get("id") or idx)
        inline = sh.get("camera_borrow") or sh.get("borrow")
        if isinstance(inline, dict) and inline.get("ref"):
            _add(shot_idx, inline)

    return borrows


def _resolve_audio(
    spec: dict,
    refs: dict[str, dict[str, Any]],
    shots_compiled: list[dict[str, Any]],
    raw_shots: list[dict[str, Any]],
    total_duration: float,
    base_dir: Path | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build (audio, whole_audio_fields, speech, audio_meta) from audio_ref + per-shot audio."""
    raw = spec.get("audio_ref")
    ref_alias: str | None = None
    ref_dir: str | None = None
    ref_audio: dict[str, Any] = {}
    ref_whole: dict[str, Any] = {}
    cfg: dict[str, Any] = {}

    if isinstance(raw, (str, Path)):
        ref = _lookup_ref(raw, refs, base_dir, "audio_ref")
        ref_alias, ref_dir = ref["alias"], str(ref["dir"])
        ref_audio = copy.deepcopy(ref["breakdown"].get("audio") or {})
        ref_whole = copy.deepcopy(ref["breakdown"].get("whole_video_vlm") or {})
    elif isinstance(raw, dict):
        cfg = raw
        if raw.get("ref"):
            ref = _lookup_ref(raw["ref"], refs, base_dir, "audio_ref.ref")
            ref_alias, ref_dir = ref["alias"], str(ref["dir"])
            ref_audio = copy.deepcopy(ref["breakdown"].get("audio") or {})
            ref_whole = copy.deepcopy(ref["breakdown"].get("whole_video_vlm") or {})
    elif raw is not None:
        raise ComposeValidationError(f"Invalid audio_ref: {raw!r}")

    # Collect dialogue lines from explicit audio_ref.voice.lines + per-shot dialogue
    lines: list[dict[str, Any]] = []
    voice_cfg = cfg.get("voice") if isinstance(cfg.get("voice"), dict) else {}
    for ln in voice_cfg.get("lines") or []:
        if isinstance(ln, dict) and str(ln.get("text") or "").strip():
            lines.append({
                "start": round(float(ln.get("start") or 0.0), 3),
                "end": round(float(ln.get("end") or min(total_duration, float(ln.get("start") or 0.0) + 2.0)), 3),
                "speaker": str(ln.get("speaker") or "Narrator").strip(),
                "text": str(ln["text"]).strip(),
                **({"delivery": str(ln["delivery"]).strip()} if ln.get("delivery") else {}),
            })

    # Collect SFX from explicit audio_ref.sfx + per-shot sfx
    sfx_vlm: list[dict[str, Any]] = []
    for e in cfg.get("sfx") or []:
        if isinstance(e, dict) and str(e.get("description") or e.get("type") or "").strip():
            sfx_vlm.append({
                "t": round(float(e.get("t") or 0.0), 3),
                "type": str(e.get("type") or "other").strip(),
                "description": str(e.get("description") or e.get("type")).strip(),
                "sync_with": str(e.get("sync_with") or "action").strip(),
            })

    for sh_c, sh_raw in zip(shots_compiled, raw_shots):
        if not isinstance(sh_raw, dict):
            continue
        sh_dlg = sh_raw.get("dialogue")
        if isinstance(sh_dlg, str) and sh_dlg.strip():
            lines.append({
                "start": sh_c["start"],
                "end": sh_c["end"],
                "speaker": "Narrator",
                "text": sh_dlg.strip(),
            })
        elif isinstance(sh_dlg, list):
            n_ln = max(1, len(sh_dlg))
            span = sh_c["duration"] / n_ln
            for j, ln in enumerate(sh_dlg):
                if isinstance(ln, str) and ln.strip():
                    lines.append({
                        "start": round(sh_c["start"] + j * span, 3),
                        "end": round(sh_c["start"] + (j + 1) * span, 3),
                        "speaker": "Narrator",
                        "text": ln.strip(),
                    })
                elif isinstance(ln, dict) and str(ln.get("text") or "").strip():
                    lines.append({
                        "start": round(float(ln.get("start") if ln.get("start") is not None else sh_c["start"] + j * span), 3),
                        "end": round(float(ln.get("end") if ln.get("end") is not None else sh_c["start"] + (j + 1) * span), 3),
                        "speaker": str(ln.get("speaker") or "Narrator").strip(),
                        "text": str(ln["text"]).strip(),
                        **({"delivery": str(ln["delivery"]).strip()} if ln.get("delivery") else {}),
                    })
        for j, s_item in enumerate(sh_raw.get("sfx") or []):
            t_at = round(sh_c["start"] + min(0.2 + 0.3 * j, max(0.0, sh_c["duration"] - 0.1)), 3)
            if isinstance(s_item, str) and s_item.strip():
                sfx_vlm.append({"t": t_at, "type": "other", "description": s_item.strip(), "sync_with": "action"})
            elif isinstance(s_item, dict) and str(s_item.get("description") or s_item.get("type") or "").strip():
                sfx_vlm.append({
                    "t": round(float(s_item.get("t") if s_item.get("t") is not None else t_at), 3),
                    "type": str(s_item.get("type") or "other").strip(),
                    "description": str(s_item.get("description") or s_item.get("type")).strip(),
                    "sync_with": str(s_item.get("sync_with") or "action").strip(),
                })

    music_cfg = cfg.get("music") if isinstance(cfg.get("music"), dict) else {}
    ref_music = ref_audio.get("music") or {}
    ref_w_music = ref_whole.get("music") or {}
    ref_voice = ref_audio.get("voice") or {}

    bpm = cfg.get("bpm") or music_cfg.get("bpm") or ref_music.get("tempo_bpm") or ref_audio.get("tempo_bpm") or ref_w_music.get("bpm_estimate")
    bpm_f = round(float(bpm), 1) if isinstance(bpm, (int, float)) and float(bpm) > 0 else None

    silence_drop_s = cfg.get("silence_drop_s")
    if silence_drop_s is not None:
        silence_drop_s = round(float(silence_drop_s), 3)
    elif ref_music.get("present") and isinstance(ref_music.get("end"), (int, float)):
        ref_dur = float(ref_audio.get("duration") or 0.0)
        if ref_dur > 0 and ref_dur - float(ref_music["end"]) >= 1.0:
            silence_drop_s = round(min(total_duration, float(ref_music["end"])), 3)

    has_voice = bool(lines or voice_cfg.get("present") or (not cfg and ref_voice.get("present")))
    has_music = bool(
        music_cfg.get("present")
        if "present" in music_cfg
        else (bool(music_cfg.get("style") or music_cfg.get("mood") or bpm_f) or bool(ref_music.get("present")))
    )
    ambience = str(cfg.get("ambience") or ref_whole.get("ambience") or "").strip()
    mix_notes = str(cfg.get("mix") or ref_whole.get("mix") or "").strip()
    if silence_drop_s is not None and f"{silence_drop_s:g}" not in mix_notes:
        drop_note = f"Silence drop at {silence_drop_s:.2f}s."
        mix_notes = f"{mix_notes} {drop_note}".strip()

    has_audio = bool(has_voice or has_music or sfx_vlm or ambience or ref_audio.get("has_audio"))

    voice_segs = [[ln["start"], ln["end"]] for ln in lines]
    if not voice_segs and has_voice:
        voice_segs = [
            [round(a, 3), round(min(total_duration, z), 3)]
            for a, z in (ref_voice.get("segments") or [])
            if a < total_duration
        ]
    voice_ratio = round(min(1.0, sum(max(0.0, z - a) for a, z in voice_segs) / max(total_duration, 0.1)), 3)

    music_end = min(total_duration, silence_drop_s) if silence_drop_s is not None else total_duration
    music_segs = [[0.0, round(music_end, 3)]] if has_music and music_end > 0 else []
    beats: list[float] = []
    if has_music and bpm_f and bpm_f > 0:
        step = 60.0 / bpm_f
        t = 0.0
        while t < music_end and len(beats) < 400:
            beats.append(round(t, 3))
            t += step

    music_ratio = round(min(1.0, music_end / max(total_duration, 0.1)), 3) if has_music else 0.0
    beat_synced = bool(cfg.get("beat_synced_edit") if "beat_synced_edit" in cfg else ref_audio.get("beat_synced_edit", False))

    # Synthesize a clean energy curve (one sample per 0.5s) so audio_timeline() renders cleanly
    n_curve = max(2, int(math.ceil(total_duration / 0.5)) + 1)
    energy_curve: list[float] = []
    for k in range(n_curve):
        t = k * 0.5
        if silence_drop_s is not None and silence_drop_s <= t < silence_drop_s + 0.8:
            energy_curve.append(-48.0)
        elif any(a <= t <= z for a, z in voice_segs):
            energy_curve.append(-12.0)
        elif has_music and t <= music_end:
            energy_curve.append(-16.0)
        else:
            energy_curve.append(-28.0)

    audio_dict: dict[str, Any] = {
        "has_audio": has_audio,
        "duration": round(total_duration, 3),
        "rms_dbfs": -18.0 if has_audio else -60.0,
        "peak_dbfs": -3.0 if has_audio else -60.0,
        "silence_ratio": 0.05 if silence_drop_s is not None else 0.01,
        "voice": {
            "present": has_voice,
            "ratio": voice_ratio,
            "segments": voice_segs,
            "sustained_note_ratio": 0.0,
            "sung": False,
            "style": "speech" if has_voice else "",
        },
        "music": {
            "present": has_music,
            "ratio": music_ratio,
            "segments": music_segs,
            "tempo_bpm": bpm_f,
            "no_beat": bool(has_music and bpm_f is None),
            "beats": beats,
            "key": copy.deepcopy(ref_music.get("key")) if ref_music.get("key") else None,
            "section_changes": [silence_drop_s] if silence_drop_s is not None else [],
            "start": 0.0 if has_music else None,
            "end": round(music_end, 3) if has_music else None,
        },
        "sfx": {"events": [], "source": "compose"},
        "speech_likely": has_voice,
        "music_likely": has_music,
        "tempo_bpm": bpm_f,
        "beat_synced_edit": beat_synced,
        "energy_curve": energy_curve,
    }

    narr_type = "none"
    if has_voice:
        narr_type = str(voice_cfg.get("type") or ("human" if spec.get("mode") == "shoot" else "tts")).strip()
    whole_audio: dict[str, Any] = {
        "narration": {
            "type": narr_type,
            "source": "compose",
            "voice": str(voice_cfg.get("voice") or voice_cfg.get("style") or "").strip(),
            "style": str(voice_cfg.get("style") or "").strip(),
            "language": str(spec.get("lang") or "en"),
            "lines": lines,
        },
        "music": {
            "present": has_music,
            "segments": music_segs,
            "style": str(music_cfg.get("style") or ref_w_music.get("style") or "").strip(),
            "genre": str(music_cfg.get("genre") or ref_w_music.get("genre") or "").strip(),
            "mood": str(music_cfg.get("mood") or ref_w_music.get("mood") or "").strip(),
            "instruments": list(music_cfg.get("instruments") or ref_w_music.get("instruments") or []),
            "bpm_estimate": bpm_f or 0,
            "has_vocals": bool(music_cfg.get("has_vocals", False)),
            "source_guess": "ai_generated" if has_music else "unknown",
            "song_guess": "",
            "ending": "hard_cut" if silence_drop_s is not None else "natural_end",
            "beat_synced_cuts": beat_synced,
        },
        "sfx": sfx_vlm,
        "ambience": ambience,
        "mix": mix_notes,
    }
    speech_dict = {"lines": lines}
    audio_meta = {
        "source": f"ref:{ref_alias}" if ref_alias else ("explicit" if has_audio else "none"),
        "ref_alias": ref_alias,
        "ref_dir": ref_dir,
        "bpm": bpm_f,
        "has_voice": has_voice,
        "has_music": has_music,
        "silence_drop_s": silence_drop_s,
        "notes": mix_notes,
    }
    return audio_dict, whole_audio, speech_dict, audio_meta


# ---------------------------------------------------------------- Shot & Cast compilation


def _compile_cast(
    spec: dict,
    shots_raw: list[dict[str, Any]],
    shots_compiled: list[dict[str, Any]],
    look_lock: dict[str, Any],
    brand_kit: dict[str, Any],
    single_ref: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build unified cast (`characters`, `scenes`, `props`, `style`) with accurate per-shot indices."""
    raw_cast = spec.get("cast") if isinstance(spec.get("cast"), dict) else {}
    chars_in = raw_cast.get("characters") or spec.get("characters") or []
    scenes_in = raw_cast.get("scenes") or spec.get("scenes") or []
    props_in = raw_cast.get("props") or spec.get("props") or []

    # For N=1 verbatim remake with no authored cast, inherit ref cast
    if single_ref is not None and not (chars_in or scenes_in or props_in):
        w_ref = single_ref["breakdown"].get("whole_video_vlm") or {}
        chars_in = copy.deepcopy(w_ref.get("characters") or [])
        scenes_in = copy.deepcopy(w_ref.get("scenes") or [])
        props_in = copy.deepcopy(w_ref.get("props") or [])

    characters: list[dict[str, Any]] = []
    char_by_key: dict[str, dict[str, Any]] = {}
    for idx, c in enumerate(chars_in):
        if isinstance(c, str) and c.strip():
            cid = chr(ord("A") + idx) if idx < 26 else f"C{idx + 1}"
            rec = {"id": cid, "name": c.strip(), "kind": "person", "look": c.strip(), "role": "", "voice": "", "shots": []}
        elif isinstance(c, dict):
            cid = str(c.get("id") or (chr(ord("A") + idx) if idx < 26 else f"C{idx + 1}")).strip()
            name = str(c.get("name") or cid).strip()
            kind = str(c.get("kind") or "person").strip().lower()
            if kind not in ("person", "animal", "cartoon", "avatar", "product", "other"):
                kind = "other"
            rec = {
                "id": cid,
                "name": name,
                "kind": kind,
                "look": str(c.get("look") or name).strip(),
                "role": str(c.get("role") or "").strip(),
                "voice": str(c.get("voice") or "").strip(),
                "shots": [int(x) for x in (c.get("shots") or []) if isinstance(x, (int, float)) and int(x) > 0],
            }
        else:
            continue
        characters.append(rec)
        char_by_key[rec["id"].lower()] = rec
        char_by_key[rec["name"].lower()] = rec

    scenes: list[dict[str, Any]] = []
    scene_by_key: dict[str, dict[str, Any]] = {}
    for idx, sc in enumerate(scenes_in, 1):
        if isinstance(sc, str) and sc.strip():
            sid = f"S{idx}"
            rec = {"id": sid, "where": sc.strip(), "when": "", "look": sc.strip(), "shots": []}
        elif isinstance(sc, dict):
            sid = str(sc.get("id") or f"S{idx}").strip()
            rec = {
                "id": sid,
                "where": str(sc.get("where") or sc.get("name") or sid).strip(),
                "when": str(sc.get("when") or "").strip(),
                "look": str(sc.get("look") or sc.get("where") or "").strip(),
                "shots": [int(x) for x in (sc.get("shots") or []) if isinstance(x, (int, float)) and int(x) > 0],
            }
        else:
            continue
        scenes.append(rec)
        scene_by_key[rec["id"].lower()] = rec
        scene_by_key[rec["where"].lower()] = rec

    # Sync per-shot `cast:` and `scene:` references back into characters/scenes shot lists
    for sh_raw, sh_c in zip(shots_raw, shots_compiled):
        if not isinstance(sh_raw, dict):
            continue
        sidx = sh_c["index"]
        for tok in sh_raw.get("cast") or sh_raw.get("characters") or []:
            t = str(tok).strip()
            if not t:
                continue
            target = char_by_key.get(t.lower())
            if target is None:
                cid = t if len(t) <= 6 else f"C{len(characters) + 1}"
                target = {"id": cid, "name": t, "kind": "person", "look": t, "role": "", "voice": "", "shots": []}
                characters.append(target)
                char_by_key[cid.lower()] = target
                char_by_key[t.lower()] = target
            if sidx not in target["shots"]:
                target["shots"].append(sidx)

        sc_tok = sh_raw.get("scene")
        if sc_tok is not None and str(sc_tok).strip():
            st = str(sc_tok).strip()
            sc_target = scene_by_key.get(st.lower())
            if sc_target is None:
                sid = st if re.fullmatch(r"S\d+", st) else f"S{len(scenes) + 1}"
                sc_target = {"id": sid, "where": st, "when": "", "look": st, "shots": []}
                scenes.append(sc_target)
                scene_by_key[sid.lower()] = sc_target
                scene_by_key[st.lower()] = sc_target
            if sidx not in sc_target["shots"]:
                sc_target["shots"].append(sidx)

    for c in characters:
        c["shots"] = sorted(set(c["shots"]))
    for sc in scenes:
        sc["shots"] = sorted(set(sc["shots"]))

    props: list[dict[str, Any]] = []
    prop_by_key: dict[str, dict[str, Any]] = {}
    for p in props_in:
        if isinstance(p, str) and p.strip():
            nm = p.strip()
            rec = {"name": nm, "note": "", "shots": []}
            props.append(rec)
            prop_by_key[nm.lower()] = rec
        elif isinstance(p, dict) and str(p.get("name") or "").strip():
            nm = str(p["name"]).strip()
            rec = {
                "name": nm,
                "note": str(p.get("note") or "").strip(),
                "shots": sorted({int(x) for x in (p.get("shots") or []) if isinstance(x, (int, float)) and int(x) > 0}),
            }
            if p.get("bible"):
                rec["bible"] = True
            if p.get("ref_image"):
                rec["ref_image"] = str(p["ref_image"])
            props.append(rec)
            prop_by_key[nm.lower()] = rec

    # Aggregate per-shot `props:` declarations so recurring cross-unit props carry exact shot lists
    for idx, sh in enumerate(shots_raw, 1):
        raw_p = sh.get("props") or []
        if isinstance(raw_p, str):
            raw_p = [raw_p]
        for tok in raw_p:
            nm = str(tok).strip()
            if not nm:
                continue
            key = nm.lower()
            target_p = prop_by_key.get(key)
            if target_p is None:
                target_p = {"name": nm, "note": "", "shots": []}
                props.append(target_p)
                prop_by_key[key] = target_p
            if idx not in target_p["shots"]:
                target_p["shots"].append(idx)
    for pr_rec in props:
        pr_rec["shots"] = sorted(set(pr_rec["shots"]))

    for pr in brand_kit.get("product_refs") or []:
        lbl = str(pr.get("label") or pr.get("id") or "").strip()
        if lbl and lbl.lower() not in prop_by_key:
            rec = {
                "name": lbl,
                "note": f"Brand Kit ref: {Path(pr['path']).name}",
                "shots": [],
                "ref_image": str(pr["path"]),
            }
            props.append(rec)
            prop_by_key[lbl.lower()] = rec

    return {
        "characters": characters,
        "scenes": scenes,
        "props": props,
        "style": look_lock.get("style") or "",
    }


def _build_shot_record(
    idx: int,
    start: float,
    end: float,
    fps: float,
    medium: str,
    raw_shot: dict[str, Any],
    look_lock: dict[str, Any],
    borrow: dict[str, Any] | None,
    brand_kit: dict[str, Any],
    cloned_shot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile one shot into a 100% upstream-valid breakdown.json shot dict."""
    dur = round(max(0.1, end - start), 3)
    start_r, end_r = round(start, 3), round(end, 3)
    sf = int(round(start_r * fps))
    ef = max(sf + 1, int(round(end_r * fps)))

    # Framing / camera / transition resolution: explicit shot > camera_borrow > cloned_shot > defaults
    shot_size = str(
        raw_shot.get("shot_size")
        or (borrow or {}).get("shot_size")
        or ((cloned_shot or {}).get("vlm") or {}).get("shot_size")
        or "medium shot"
    ).strip()
    camera_angle = str(
        raw_shot.get("camera_angle")
        or (((borrow or {}).get("vlm_aspects") or {}).get("framing") or {}).get("camera_angle")
        or ((((cloned_shot or {}).get("vlm") or {}).get("aspects") or {}).get("framing") or {}).get("camera_angle")
        or "eye level"
    ).strip()
    camera_move = str(
        raw_shot.get("camera_move")
        or (borrow or {}).get("camera_move")
        or ((cloned_shot or {}).get("vlm") or {}).get("camera_move")
        or "static"
    ).strip()
    # Never leak free-text reference-object composition captions from camera_borrows;
    # only honor composition explicitly authored on this shot.
    composition = str(raw_shot.get("composition") or "").strip()

    transition_in = str(
        raw_shot.get("transition_in")
        or (borrow or {}).get("transition_in")
        or (cloned_shot or {}).get("transition_in")
        or ("start" if idx == 1 else "cut")
    ).strip()
    if idx == 1:
        transition_in = "start"

    # Features: start with medium defaults, overlay camera_borrow telemetry (never pixels)
    features = _default_features(medium, camera_move=camera_move)
    if cloned_shot and isinstance(cloned_shot.get("features"), dict):
        for k in _BORROWABLE_CAMERA_FEATURE_KEYS:
            if k in cloned_shot["features"]:
                features[k] = cloned_shot["features"][k]
    if borrow and borrow.get("features"):
        features.update(borrow["features"])
    if raw_shot.get("camera_move"):
        mk = str(raw_shot["camera_move"]).strip().lower().replace(" ", "_")
        if mk in _CAMERA_MOVE_FEATURES:
            features.update(_CAMERA_MOVE_FEATURES[mk])

    # Aspects: framing & camera from shot/borrow; lighting & grade STRICTLY from global look_lock!
    aspects_dict: dict[str, Any] = {}
    if borrow and borrow.get("aspects", {}).get("framing"):
        aspects_dict["framing"] = copy.deepcopy(borrow["aspects"]["framing"])
    elif cloned_shot and (cloned_shot.get("aspects") or {}).get("framing"):
        aspects_dict["framing"] = copy.deepcopy(cloned_shot["aspects"]["framing"])
    else:
        aspects_dict["framing"] = {
            "measured": {"subject": "focus", "center_x": 0.5, "center_y": 0.5, "area": 0.3, "shot_size": shot_size, "position": "centred"},
            "result": {"shot_size": shot_size, "camera_angle": camera_angle, "position": "centred", "subject": "focus"},
        }

    if borrow and borrow.get("aspects", {}).get("camera"):
        aspects_dict["camera"] = copy.deepcopy(borrow["aspects"]["camera"])
    elif cloned_shot and (cloned_shot.get("aspects") or {}).get("camera"):
        aspects_dict["camera"] = copy.deepcopy(cloned_shot["aspects"]["camera"])
    else:
        sup = "handheld" if features.get("camera") == "handheld_like" else ("moving" if features.get("camera") == "smooth_move" else "fixed")
        aspects_dict["camera"] = {
            "measured": {
                "support": sup,
                "motion": features.get("camera", "static_with_subject_motion"),
                "move": None if camera_move.lower() == "static" else camera_move,
                "trajectory": features.get("camera_traj", "static"),
                "shake": float(features.get("sign_flip_rate", 0.15)),
            }
        }

    # Global look_lock lighting & grade ONLY (zero cross-ref pixel/look bleed!)
    if look_lock.get("_lighting_aspect"):
        aspects_dict["lighting"] = copy.deepcopy(look_lock["_lighting_aspect"])
    if look_lock.get("_grade_aspect"):
        aspects_dict["grade"] = copy.deepcopy(look_lock["_grade_aspect"])

    # Acting / performance
    perf: dict[str, Any] | None = None
    if isinstance(raw_shot.get("acting"), dict) and raw_shot["acting"]:
        a = raw_shot["acting"]
        perf = {
            "who": str(a.get("who") or "").strip(),
            "emotion": str(a.get("emotion") or "").strip(),
            "intensity": str(a.get("intensity") or "medium").strip(),
            "face": str(a.get("face") or "").strip(),
            "body": str(a.get("body") or "").strip(),
            "arc": list(a.get("arc") or []),
            "voice": str(a.get("voice") or "").strip(),
            "key": bool(a.get("key", False)),
            "en": str(a.get("en") or "; ".join(x for x in (a.get("face"), a.get("body")) if x)).strip(),
        }
    elif borrow and borrow.get("performance"):
        perf = copy.deepcopy(borrow["performance"])
    elif cloned_shot and (cloned_shot.get("vlm") or {}).get("performance"):
        perf = copy.deepcopy(cloned_shot["vlm"]["performance"])

    # Descriptions & prompts
    desc = str(
        raw_shot.get("description")
        or raw_shot.get("beat")
        or ((cloned_shot or {}).get("vlm") or {}).get("description")
        or f"Shot {idx}: {shot_size}"
    ).strip()
    style_str = str(look_lock.get("style") or "").strip()

    video_prompt = str(raw_shot.get("video_prompt") or "").strip()
    if not video_prompt:
        bits = [f"{shot_size}, {camera_angle}".strip(", "), desc]
        if camera_move and camera_move.lower() != "static":
            bits.append(f"Camera {camera_move}")
        if style_str and medium != "code_render":
            bits.append(style_str)
        video_prompt = ". ".join(b.rstrip(".") for b in bits if b) + "."

    motion_prompt = str(raw_shot.get("motion_prompt") or "").strip()
    if not motion_prompt:
        mv_clause = "Camera stays fixed" if camera_move.lower() == "static" else f"Camera executes a {camera_move}"
        motion_prompt = f"{desc.rstrip('.')}. {mv_clause}."

    image_prompt = str(raw_shot.get("image_prompt") or "").strip()
    if not image_prompt:
        bits = [f"{shot_size}, {camera_angle}".strip(", "), desc]
        if style_str:
            bits.append(style_str)
        image_prompt = ". ".join(b.rstrip(".") for b in bits if b) + "."

    # On-screen text (especially for code_render / Remotion shots)
    on_screen_raw = raw_shot.get("on_screen_text") or []
    if isinstance(on_screen_raw, str):
        on_screen_raw = [on_screen_raw]
    on_screen_list = [str(t).strip() for t in on_screen_raw if str(t).strip()]
    text_block: dict[str, Any] = {"tracks": [], "text_coverage": 0.0, "items": []}
    if on_screen_list:
        text_block = {
            "tracks": [{"kind": "title", "band": "middle", "texts": on_screen_list, "changing": len(on_screen_list) > 1, "axis_aligned": True}],
            "text_coverage": 0.08,
            "items": [{"t": start_r, "text": t, "conf": 0.99, "bbox": [0.1, 0.4, 0.8, 0.12], "band": "middle"} for t in on_screen_list],
        }

    # Code-render motion/palette metadata
    motion_block: dict[str, Any] = {}
    code_spec = raw_shot.get("code_spec") if isinstance(raw_shot.get("code_spec"), dict) else {}
    if medium == "code_render" or code_spec:
        pal_cols = list(code_spec.get("palette") or look_lock.get("palette") or brand_kit.get("palette") or ["#0B0F19", "#F8FAFC"])
        bg_hex = str(code_spec.get("background") or (pal_cols[0] if pal_cols else "#0B0F19"))
        motion_block = {
            "fps": fps,
            "events": list(code_spec.get("events") or []),
            "sequences": list(code_spec.get("sequences") or []),
            "static": list(code_spec.get("static") or []),
            "palette": {"background": bg_hex, "colours": [{"hex": c, "share": round(1.0 / max(1, len(pal_cols)), 2)} for c in pal_cols[:6]]},
            "drawn": [c for c in pal_cols if c != bg_hex][:4],
        }

    vlm_aspects: dict[str, Any] = {
        "framing": {
            "shot_size": shot_size,
            "camera_angle": camera_angle,
            **({"composition": composition} if composition else {}),
        },
        "camera": {
            "camera_support": (((borrow or {}).get("vlm_aspects") or {}).get("camera") or {}).get("camera_support")
            or ("handheld" if features.get("camera") == "handheld_like" else ("gimbal" if features.get("camera") == "smooth_move" else "tripod / fixed")),
            **({"lens": look_lock["lens"]} if look_lock.get("lens") else {}),
            "speed": "normal",
        },
        "lighting": dict(look_lock.get("_vlm_lighting") or {}, **({"lighting_setup": look_lock["lighting"]} if look_lock.get("lighting") else {})),
        "grade": dict(look_lock.get("_vlm_grade") or {}, **({"color_grade": look_lock["grade"]} if look_lock.get("grade") else {})),
    }

    probs = {k: (1.0 if k == medium else 0.0) for k in LABELS}

    rec: dict[str, Any] = {
        "id": f"shot_{idx:03d}",
        "index": idx,
        "start": start_r,
        "end": end_r,
        "duration": dur,
        "start_frame": sf,
        "end_frame": ef,
        "transition_in": transition_in,
        "boundary_score": 0.0 if idx == 1 else 1.0,
        "beats": [],
        "keyframes": [
            {"t": start_r, "frame": sf, "role": "first", "by": "compose"},
            {"t": end_r, "frame": ef, "role": "last", "by": "compose"},
        ],
        "features": features,
        "faces": 0.0,
        "aspects": aspects_dict,
        "overlay": {"background_changes": medium != "static_hold", "boxes": [], "static_edge_ratio": 0.0},
        "text": text_block,
        "layers": [],
        "embedded_assets": [],
        "assets": {"first_frame": "", "last_frame": "", "sheet": ""},
        "user": {
            "label": medium,
            "note": "authored in compose.yaml",
            "real_material": medium in ("live_action", "stop_motion", "film_footage"),
        },
        "vlm": {
            "label_probs": probs,
            "image_source": "graphic" if medium in ("code_render", "screen_capture") else ("ai_image" if medium == "ai_video" else "photo"),
            "evidence": [f"Authored medium: {medium}"],
            "generator_guess": "unknown",
            "description": desc,
            "shot_size": shot_size,
            "camera_move": camera_move,
            "style": style_str,
            "overlay_text": on_screen_list,
            "aspects": vlm_aspects,
            "material_origin": "real" if medium in ("live_action", "stop_motion", "film_footage") else ("rendered" if medium in ("code_render", "cg_3d") else "ai_generated"),
            "embedded_assets": [],
            "ai_edits": [],
            "performance": perf,
            "replication": {
                "image_prompt": image_prompt,
                "video_prompt": video_prompt,
                "video_prompt_en": video_prompt,
                "motion_prompt": motion_prompt,
                "motion_prompt_en": motion_prompt,
            },
        },
        "base": {
            "label": medium,
            "label_zh": LABEL_ZH[medium],
            "confidence": 1.0,
            "probs": probs,
            "image_source": None,
            "generator_guess": "unknown",
            "decided_by": "user",
            "evidence": [f"Authored medium: {medium}"],
            "seen": [],
            "measured": [],
        },
        "verdict": LABEL_ZH[medium],
    }
    if borrow and borrow.get("transition"):
        rec["transition"] = copy.deepcopy(borrow["transition"])
    if motion_block:
        rec["motion"] = motion_block
    return rec


# ---------------------------------------------------------------- Intent construction


def _infer_product_shots(
    spec: dict,
    raw_shots: list[dict[str, Any]],
    brand_kit: dict[str, Any],
) -> list[int]:
    """Identify which shot indices (1-based) feature the brand subject/asset so Brand Kit plates
    never pollute unrelated shots in composed/original productions."""
    if not raw_shots:
        return []
    explicit_spec = spec.get("product_shots")
    if isinstance(explicit_spec, list):
        valid = sorted({int(x) for x in explicit_spec if isinstance(x, (int, float)) and 1 <= int(x) <= len(raw_shots)})
        if valid:
            return valid

    # 1. Match cast entities declared with kind == "product" directly via shot cast membership
    product_cast_ids: set[str] = set()
    product_cast_names: set[str] = set()
    cast_spec = spec.get("cast")
    if isinstance(cast_spec, dict):
        for ch in cast_spec.get("characters") or []:
            if isinstance(ch, dict) and str(ch.get("kind") or "").strip().lower() == "product":
                cid = str(ch.get("id") or "").strip()
                cname = str(ch.get("name") or "").strip().lower()
                if cid:
                    product_cast_ids.add(cid)
                if len(cname) >= 3:
                    product_cast_names.add(cname)

    # 2. Derive domain-agnostic lexical terms strictly from this project's brand_name & product_refs
    generic_view_words = {
        "front", "back", "side", "angle", "hero", "main", "primary", "canonical",
        "shot", "plate", "brand", "image", "photo", "view", "detail", "close", "wide",
    }
    unit_re = re.compile(r"^\d+(?:ml|oz|g|kg|lb|mm|cm|in|px|l)$", re.I)
    terms: set[str] = set(product_cast_names)
    bname = str(brand_kit.get("brand_name") or "").strip().lower()
    if len(bname) >= 3:
        terms.add(bname)
    for pr in brand_kit.get("product_refs") or []:
        for key in ("id", "label"):
            val = str(pr.get(key) or "").strip().lower()
            for tok in re.findall(r"[a-z0-9]+", val):
                if len(tok) >= 4 and tok not in generic_view_words and not unit_re.match(tok):
                    terms.add(tok)

    explicit_on: list[int] = []
    matched: list[int] = []
    for i, sh in enumerate(raw_shots, 1):
        if sh.get("show_product") is False:
            continue
        if sh.get("show_product") is True or sh.get("product_refs") or sh.get("brand_refs"):
            explicit_on.append(i)
            continue
        sh_cast = {str(x).strip() for x in (sh.get("cast") or sh.get("characters") or [])}
        if product_cast_ids and (sh_cast & product_cast_ids):
            matched.append(i)
            continue
        blob_parts = [
            str(sh.get("description") or ""),
            str(sh.get("prompt") or ""),
            str(sh.get("video_prompt") or ""),
            str(sh.get("image_prompt") or ""),
            str(sh.get("beat") or ""),
            str(sh.get("action") or ""),
            " ".join(str(x) for x in (sh.get("characters") or [])),
            " ".join(str(x) for x in (sh.get("entities") or [])),
            " ".join(str(x) for x in (sh.get("props") or [])),
        ]
        blob = " ".join(blob_parts).lower()
        if terms and any(re.search(rf"\b{re.escape(t)}\b", blob) for t in terms):
            matched.append(i)

    if explicit_on:
        return sorted(set(explicit_on + matched))
    if matched:
        return sorted(set(matched))
    # Default for composed spots with Brand Kit plates: hero closing shot
    return [len(raw_shots)]


def _build_intent(
    spec: dict,
    refs: dict[str, dict[str, Any]],
    brand_kit: dict[str, Any],
    compose_mode: str,
    cloned_verbatim: bool,
    source_video_exists: bool,
    raw_shots: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build remake/intent.yaml payload with safe video_ref/image_ref and shot-scoped Brand Kit swaps."""
    n_refs = len(refs)
    model = str(spec.get("model") or DEFAULT_MODEL).strip()

    # Map universal compose modes -> upstream generation.py VALID_MODES ("match", "ai", "shoot", "code")
    if compose_mode == "ai":
        intent_mode, gen_val = "ai", "all"
    elif compose_mode == "shoot":
        intent_mode, gen_val = "shoot", "none"
    elif compose_mode == "code":
        intent_mode, gen_val = "code", "none"
    else:
        intent_mode, gen_val = "match", "ai"

    req_vref = str(spec.get("video_ref") or "auto").strip().lower()
    req_iref = str(spec.get("image_ref") or "auto").strip().lower()
    req_strat = str(spec.get("strategy") or "auto").strip().lower()

    if n_refs == 0:
        eff_vref = "none"
        eff_iref = "none"
    elif n_refs > 1:
        # Multi-ref: NEVER leak raw source pixels across refs
        eff_vref = req_vref if req_vref in ("none", "depth", "edge") else "none"
        eff_iref = req_iref if req_iref in ("none", "depth", "edge") else "none"
    else:
        if cloned_verbatim and source_video_exists:
            eff_vref = req_vref if req_vref in ("none", "source", "depth", "edge") else "auto"
            eff_iref = req_iref if req_iref in ("none", "source", "depth", "edge") else "auto"
        else:
            eff_vref = req_vref if req_vref in ("none", "depth", "edge") else "none"
            eff_iref = req_iref if req_iref in ("none", "depth", "edge") else "none"

    is_composed_original = (n_refs != 1) or (not cloned_verbatim)
    product_shots = _infer_product_shots(spec, raw_shots or [], brand_kit) if (is_composed_original and raw_shots) else []
    if product_shots:
        brand_kit["product_shots"] = product_shots

    swaps: list[dict[str, Any]] = []
    seen_swap_imgs: set[str] = set()
    if compose_mode in ("ai", "match"):
        for sw in spec.get("swaps") or []:
            if not isinstance(sw, dict) or not (sw.get("to") or sw.get("image")):
                continue
            img = str(_resolve_path(sw["image"])) if sw.get("image") else None
            if img:
                seen_swap_imgs.add(img)
            sw_entry: dict[str, Any] = {
                "from": str(sw.get("from") or "").strip(),
                "to": str(sw.get("to") or "").strip(),
                "image": img,
            }
            if isinstance(sw.get("shots"), list):
                sw_shots = sorted({int(x) for x in sw["shots"] if isinstance(x, (int, float)) and int(x) > 0})
                if sw_shots:
                    sw_entry["shots"] = sw_shots
            swaps.append(sw_entry)

        # Wire Brand Kit product_refs automatically (scoped strictly to product_shots on composed spots!)
        bk_prods = [p for p in (brand_kit.get("product_refs") or []) if p.get("path")]
        explicit_prods = [p for p in bk_prods if p.get("explicit")]
        chosen_prods = explicit_prods if explicit_prods else (bk_prods[:1] if not swaps else [])
        for pr in chosen_prods:
            p_str = str(pr["path"])
            if p_str in seen_swap_imgs:
                continue
            seen_swap_imgs.add(p_str)
            pr_shots = pr.get("shots") if isinstance(pr.get("shots"), list) else product_shots
            sw_entry = {
                "from": str(pr.get("swap_from") or ("" if is_composed_original else "generic product")).strip(),
                "to": str(pr.get("label") or pr.get("id") or "brand product").strip(),
                "image": p_str,
                "asset_kind": str(pr.get("role") or "product").strip().lower(),
            }
            if pr_shots:
                sw_entry["shots"] = sorted({int(x) for x in pr_shots if isinstance(x, (int, float)) and int(x) > 0})
            swaps.append(sw_entry)

    own_entries: list[dict[str, Any]] = []
    if compose_mode in ("ai", "match"):
        for item in spec.get("own") or []:
            if not isinstance(item, dict) or not item.get("path"):
                continue
            oe: dict[str, Any] = {
                "path": str(_resolve_path(item["path"])),
                "what": str(item.get("what") or item.get("label") or Path(str(item["path"])).stem).strip(),
            }
            if item.get("asset_kind") or item.get("role"):
                oe["asset_kind"] = str(item.get("asset_kind") or item.get("role")).strip().lower()
            if isinstance(item.get("shots"), list):
                o_shots = sorted({int(x) for x in item["shots"] if isinstance(x, (int, float)) and int(x) > 0})
                if o_shots:
                    oe["shots"] = o_shots
            own_entries.append(oe)

    intent: dict[str, Any] = {
        "model": model,
        "mode": intent_mode,
        "generate": gen_val,
        "swaps": swaps,
    }
    if own_entries:
        intent["own"] = own_entries
    if req_strat not in ("", "auto"):
        intent["strategy"] = req_strat
    elif compose_mode in ("ai", "match") and is_composed_original:
        # Original (N=0) and multi-ref (N>1) compositions default to World-Bible Asset-Plate mode
        # (shared cast/empty-location/prop/product plates, zero per-shot first-frame still pinning, native 1080p).
        intent["strategy"] = "assets"
    if eff_vref != "auto":
        intent["video_ref"] = eff_vref
    if eff_iref != "auto":
        intent["image_ref"] = eff_iref
    if isinstance(spec.get("adapt"), list):
        intent["adapt"] = spec["adapt"]
    elif swaps and (n_refs != 1 or not cloned_verbatim):
        # No unmodified source video to check actions against -> mark adapt verified
        intent["adapt"] = []
    if spec.get("notes"):
        intent["notes"] = str(spec["notes"]).strip()
    if spec.get("native_dialogue"):
        intent["native_dialogue"] = True
    if spec.get("max_images"):
        intent["max_images"] = int(spec["max_images"])
    if spec.get("max_ref_video_s"):
        intent["max_ref_video_s"] = float(spec["max_ref_video_s"])
    return intent


# ---------------------------------------------------------------- Main compiler


def compose_project(
    spec_path_or_dict: str | Path | dict[str, Any],
    out_dir: str | Path,
    *,
    run_plan: bool = False,
    model: str | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    """Compile a universal compose.yaml (or dict) into an upstream-valid rea-video project directory.

    Writes:
      - ``<out_dir>/breakdown.json`` (upstream schema + ``compose_meta``)
      - ``<out_dir>/remake/intent.yaml``
      - ``<out_dir>/VIDEO.md`` + ``<out_dir>/video/*.md`` (plus ``report.md`` / ``report.html``)
      - ``<out_dir>/remake/plan.json`` (when ``run_plan=True`` or ``write_compiled_plan`` is available)
    """
    from . import __version__, generation, pipeline, videomd

    base_dir: Path | None = None
    spec_path_str: str | None = None
    if isinstance(spec_path_or_dict, (str, Path)):
        sp = Path(spec_path_or_dict).expanduser().resolve()
        if not sp.is_file():
            raise FileNotFoundError(str(sp))
        base_dir = sp.parent
        spec_path_str = str(sp)
        raw_spec = yaml.safe_load(sp.read_text(encoding="utf-8"))
        if not isinstance(raw_spec, dict):
            raise ComposeValidationError(f"compose.yaml must be a YAML mapping: {sp}")
        spec = dict(raw_spec)
    elif isinstance(spec_path_or_dict, dict):
        spec = copy.deepcopy(spec_path_or_dict)
    else:
        raise ComposeValidationError(f"spec_path_or_dict must be a path or dict, got {type(spec_path_or_dict).__name__}")

    if model:
        spec["model"] = model
    if mode:
        spec["mode"] = mode

    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    lang_code = str(spec.get("lang") or "en").strip().lower()
    if lang_code not in ("zh", "en"):
        lang_code = "en"
    set_lang(lang_code)

    compose_mode = str(spec.get("mode") or "ai").strip().lower()
    if compose_mode not in VALID_COMPOSE_MODES:
        raise ComposeValidationError(
            f"Unsupported compose mode '{compose_mode}'. Choose from: {', '.join(VALID_COMPOSE_MODES)}"
        )

    # 1. Load refs & enforce Frankenspot protection
    refs = _collect_refs(spec, base_dir=base_dir)
    look_lock = _resolve_look_lock(spec, refs, base_dir=base_dir)
    _validate_no_frankenspot_pixels(spec, refs, look_lock)

    # 2. Brand Kit discovery
    brand_kit = discover_brand_kit(spec.get("brand_kit"), base_dir=base_dir)
    if brand_kit["palette"] and not look_lock["palette"]:
        look_lock["palette"] = list(brand_kit["palette"])

    # 3. Pacing & camera borrows
    pacing = _resolve_pacing(spec, refs, base_dir=base_dir)
    borrows = _resolve_camera_borrows(spec, refs, base_dir=base_dir)

    single_ref = next(iter(refs.values())) if len(refs) == 1 else None
    raw_shots_in = spec.get("shots")
    cloned_verbatim = False

    if raw_shots_in is None:
        if single_ref is not None:
            ref_shots = single_ref["breakdown"].get("shots") or []
            raw_shots = [
                {
                    "id": s["index"],
                    "duration": s["duration"],
                    "medium": "code_render" if compose_mode == "code" else (
                        "live_action" if compose_mode == "shoot" else (s.get("base") or {}).get("label", "ai_video")
                    ),
                    "description": ((s.get("vlm") or {}).get("description") or ""),
                    "transition_in": s.get("transition_in") or ("start" if i == 0 else "cut"),
                }
                for i, s in enumerate(ref_shots)
            ]
            cloned_verbatim = compose_mode != "code"
            cloned_src_shots = list(ref_shots)
        elif pacing["ref_shots"]:
            raw_shots = [
                {
                    "id": i + 1,
                    "duration": d,
                    "transition_in": pacing["transitions"][i],
                    "description": f"Shot {i + 1}",
                }
                for i, d in enumerate(pacing["durations"])
            ]
            cloned_src_shots = [None] * len(raw_shots)
        else:
            raise ComposeValidationError(
                "No `shots` defined in compose.yaml (required for N = 0 original or N > 1 without pacing_ref)."
            )
    else:
        if not isinstance(raw_shots_in, list) or not raw_shots_in:
            raise ComposeValidationError("`shots` must be a non-empty list of shot objects")
        raw_shots = [dict(s) if isinstance(s, dict) else {"description": str(s)} for s in raw_shots_in]
        cloned_src_shots = [None] * len(raw_shots)

    # Determine FPS, resolution, aspect ratio
    ref_for_meta = (
        refs[look_lock["ref_alias"]]["breakdown"]
        if look_lock.get("ref_alias") and look_lock["ref_alias"] in refs
        else (single_ref["breakdown"] if single_ref else None)
    )
    fallback_ar = str((ref_for_meta or {}).get("source", {}).get("aspect_ratio") or DEFAULT_ASPECT_RATIO)
    width, height, aspect_ratio = _parse_resolution(spec, fallback_ar)
    fps = float(spec.get("fps") or (ref_for_meta or {}).get("source", {}).get("fps") or DEFAULT_FPS)

    # Resolve shot durations using explicit durations or pacing_ref curve
    mapped_pacing = _map_pacing_durations(pacing["durations"], len(raw_shots)) if pacing["durations"] else []
    default_medium = (
        "live_action" if compose_mode == "shoot" else ("code_render" if compose_mode == "code" else "ai_video")
    )

    shots_compiled: list[dict[str, Any]] = []
    cursor = 0.0
    for i, sh_raw in enumerate(raw_shots):
        idx = i + 1
        if sh_raw.get("duration") is not None:
            dur = max(0.1, float(sh_raw["duration"]))
        elif sh_raw.get("start") is not None and sh_raw.get("end") is not None:
            dur = max(0.1, float(sh_raw["end"]) - float(sh_raw["start"]))
        elif mapped_pacing:
            dur = mapped_pacing[i]
        else:
            dur = DEFAULT_SHOT_DURATION_S

        # If mode == "code", default medium is code_render; explicit medium still honored unless omitted
        medium = _norm_medium(sh_raw.get("medium") or sh_raw.get("label"), default=default_medium)
        start_t = cursor
        end_t = round(cursor + dur, 3)
        cursor = end_t

        # Borrowed transition from pacing_ref if not explicitly set and no camera_borrow
        sh_eff = dict(sh_raw)
        if not sh_eff.get("transition_in") and i < len(pacing["transitions"]) and idx not in borrows:
            sh_eff["transition_in"] = pacing["transitions"][i]

        rec = _build_shot_record(
            idx=idx,
            start=start_t,
            end=end_t,
            fps=fps,
            medium=medium,
            raw_shot=sh_eff,
            look_lock=look_lock,
            borrow=borrows.get(idx),
            brand_kit=brand_kit,
            cloned_shot=cloned_src_shots[i] if i < len(cloned_src_shots) else None,
        )
        shots_compiled.append(rec)

    total_duration = round(cursor, 3)

    # 4. Cast & scenes (with accurate entity shot lists for S01 discontinuous-montage guard!)
    cast_data = _compile_cast(spec, raw_shots, shots_compiled, look_lock, brand_kit, single_ref)

    # Stamp face presence on shots containing person characters (keeps metadata realistic)
    person_shots = {
        sidx
        for ch in cast_data["characters"]
        if ch.get("kind") == "person"
        for sidx in (ch.get("shots") or [])
    }
    for sh_c in shots_compiled:
        if sh_c["index"] in person_shots and sh_c["base"]["label"] in ("live_action", "avatar"):
            sh_c["faces"] = 0.8
            sh_c["features"]["face_presence"] = 0.8

    # 5. Audio layer
    audio_dict, whole_audio, speech_dict, audio_meta = _resolve_audio(
        spec, refs, shots_compiled, raw_shots, total_duration, base_dir=base_dir
    )

    # 6. Narrative segments from authored shots
    segments: list[dict[str, Any]] = []
    for sh_raw, sh_c in zip(raw_shots, shots_compiled):
        role = str(sh_raw.get("role") or "").strip().lower()
        beat = str(sh_raw.get("beat") or sh_raw.get("description") or "").strip()
        if role or beat:
            segments.append({
                "start": sh_c["start"],
                "end": sh_c["end"],
                "role": role or "info",
                "beat": beat,
                "copy": " / ".join(sh_c["vlm"].get("overlay_text") or []),
                "audio": "",
            })

    title = str(spec.get("title") or out.name).strip()
    summary_text = str(
        spec.get("summary")
        or (single_ref["breakdown"].get("whole_video_vlm", {}).get("summary") if single_ref else "")
        or f"{title}: {len(shots_compiled)}-shot composed spot ({total_duration:.1f}s)."
    ).strip()

    # Check if a single source video file physically exists on disk (only relevant for N=1 verbatim remakes)
    source_path = f"{_slug(title)}.mp4"
    source_filename = f"{_slug(title)}.mp4"
    source_video_exists = False
    if single_ref is not None and cloned_verbatim:
        ref_src = single_ref["breakdown"].get("source") or {}
        cand = Path(str(ref_src.get("path") or ""))
        if cand.is_file():
            source_path = str(cand.resolve())
            source_filename = cand.name
            source_video_exists = True
        elif ref_src.get("filename"):
            source_filename = str(ref_src["filename"])
            source_path = source_filename

    # 7. Intent (remake/intent.yaml)
    intent = _build_intent(
        spec=spec,
        refs=refs,
        brand_kit=brand_kit,
        compose_mode=compose_mode,
        cloned_verbatim=cloned_verbatim,
        source_video_exists=source_video_exists,
        raw_shots=raw_shots,
    )
    generation.save_intent(out, intent)

    # 8. Compose provenance metadata (for executor, hooks, and library compounding)
    n_refs = len(refs)
    comp_kind = "original" if n_refs == 0 else ("single_ref" if n_refs == 1 else "multi_ref")
    look_meta = {k: v for k, v in look_lock.items() if not k.startswith("_")}
    camera_borrows_meta = [
        {
            "shot": shot_idx,
            "ref_alias": b["ref_alias"],
            "ref_dir": b["ref_dir"],
            "ref_shot": b["ref_shot"],
            "borrowed": b["borrowed"],
        }
        for shot_idx, b in sorted(borrows.items())
    ]
    compose_meta: dict[str, Any] = {
        "schema_version": COMPOSE_SCHEMA_VERSION,
        "n_refs": n_refs,
        "composition_kind": comp_kind,
        "mode": compose_mode,
        "title": title,
        "spec_path": spec_path_str,
        "refs": {k: str(v["dir"]) for k, v in refs.items()},
        "layers": {
            "look_lock": look_meta,
            "pacing": {
                "source": pacing["source"],
                "ref_alias": pacing["ref_alias"],
                "ref_dir": pacing["ref_dir"],
                "avg_shot_s": round(total_duration / max(1, len(shots_compiled)), 2),
                "total_s": total_duration,
            },
            "camera_borrows": camera_borrows_meta,
            "audio": audio_meta,
        },
        "brand_kit": brand_kit,
    }

    # 9. Assemble upstream-compatible breakdown.json
    shot_lengths = [round(s["duration"], 2) for s in shots_compiled]
    rhythm = {
        "cuts_per_min": round(max(0, len(shots_compiled) - 1) / max(total_duration / 60.0, 1e-3), 1),
        "mean_shot_s": round(total_duration / max(1, len(shots_compiled)), 2),
        "shot_lengths": shot_lengths,
    }

    breakdown: dict[str, Any] = {
        "schema": "rea_video.breakdown.v1",
        "tool": {"name": "rea-video", "version": __version__},
        "lang": lang_code,
        "source": {
            "path": source_path,
            "filename": source_filename,
            "width": width,
            "height": height,
            "fps": fps,
            "duration": total_duration,
            "vcodec": "composed",
            "aspect_ratio": aspect_ratio,
            "has_audio": audio_dict["has_audio"],
            "rotation": 0,
        },
        "provenance": {
            "container": "compose.yaml",
            "encoder": "rea-video.compose",
            "handlers": [],
            "creation_time": "",
            "aigc": None,
            "hints": {},
            "evidence": [],
        },
        "summary": {},
        "audio": audio_dict,
        "global_layers": {"frozen_ratio": 0.0, "frozen_edge_ratio": 0.0, "boxes": []},
        "whole_video_vlm": {
            "summary": summary_text,
            "format": str(spec.get("format") or "commercial"),
            "hook": segments[0]["beat"] if segments else "",
            "highlights": [],
            "segments": segments,
            **whole_audio,
            "subtitles": {"present": False, "style": ""},
            "text_effects": [],
            "stickers": [],
            "style": look_lock.get("style") or "",
            "characters": cast_data["characters"],
            "scenes": cast_data["scenes"],
            "props": cast_data["props"],
            "aspects": {
                "camera": {"setups": f"{len(cast_data['scenes']) or 1} scene(s)", "gear_guess": look_lock.get("lens") or ""},
                "lighting": {"lighting_overall": look_lock.get("lighting") or ""},
                "grade": {"grade_overall": look_lock.get("grade") or ""},
                "editing": {"editing": f"{len(shots_compiled)} shots, mean {rhythm['mean_shot_s']}s"},
                "format": {"format": str(spec.get("format") or "commercial")},
            },
            "overall_production": f"Composed project ({comp_kind}, mode={compose_mode}).",
            "warnings": [],
        },
        "review_cast": cast_data,
        "shots": shots_compiled,
        "analysis": {
            "vlm": {
                "used": True,
                "requested": False,
                "status": "ok",
                "model": "compose",
                "media": "none",
                "errors": [],
                "whole_media": "none",
                "ok_shots": len(shots_compiled),
                "asked_shots": len(shots_compiled),
                "total_shots": len(shots_compiled),
                "calls": 0,
                "whole_ok": True,
            },
            "ocr": False,
            "seconds": 0.0,
        },
        "assets": {},
        "platform_meta": None,
        "stems": {"ok": False},
        "speech": speech_dict,
        "speakers": {"count": 0, "speakers": [], "turns": []},
        "rhythm": rhythm,
        "survey": {},
        "per_clip_audio": {},
        "packaging": None,
        "moments": {"status": "skipped"},
        "intent": intent,
        "compose_meta": compose_meta,
    }

    # Save a local snapshot of compose.yaml inside out_dir for full reproducibility
    local_spec_path = out / "compose.yaml"
    if spec_path_str is None or Path(spec_path_str).resolve() != local_spec_path.resolve():
        local_spec_path.write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8")

    write_json(out / "breakdown.json", breakdown, compact=True)

    # 10. Finalize via rea-video's native pipeline (plans units, checks, reports, and VIDEO.md)
    breakdown = pipeline.finalize(breakdown, out, engine=intent["model"])

    # Guarantee VIDEO.md exists (graceful fallback if report generation was skipped)
    videomd_path = out / "VIDEO.md"
    if not videomd_path.is_file():
        videomd.write(breakdown, out)

    # 11. Write compiled remake/plan.json when requested (or when write_compiled_plan exists)
    plan_json_path: Path | None = None
    prod_plan = breakdown.get("production_plan") or {}
    if run_plan or hasattr(generation, "write_compiled_plan"):
        if hasattr(generation, "write_compiled_plan"):
            plan_json_path = generation.write_compiled_plan(out, prod_plan, breakdown)

    checks_list = prod_plan.get("checks") or []
    checks_errors = sum(1 for c in checks_list if c.get("level") == "error")

    return {
        "out_dir": str(out),
        "title": title,
        "composition_kind": comp_kind,
        "n_refs": n_refs,
        "mode": compose_mode,
        "model": prod_plan.get("model") or intent["model"],
        "strategy": prod_plan.get("strategy"),
        "shots": len(breakdown["shots"]),
        "duration": breakdown["source"]["duration"],
        "units": len(prod_plan.get("units") or []),
        "image_tasks": len(prod_plan.get("image_tasks") or []),
        "shoot_scenes": len(prod_plan.get("shoot") or []),
        "code_parts": len(prod_plan.get("code") or []),
        "checks_errors": checks_errors,
        "checks_ok": checks_errors == 0,
        "breakdown": str(out / "breakdown.json"),
        "intent": str(out / "remake" / "intent.yaml"),
        "videomd": str(videomd_path),
        **({"plan_json": str(plan_json_path)} if plan_json_path else {}),
        "compose_meta": compose_meta,
    }


# ---------------------------------------------------------------- Template generator (--init)


STARTER_COMPOSE_TEMPLATE = """# Universal rea-video compose.yaml specification
# Supports:
#   - N = 0 original (leave `refs` empty, author `look_lock` + `shots`)
#   - N = 1 single-ref remake (add 1 entry in `refs` + optional `brand_kit` & `swaps`)
#   - N > 1 multi-ref craft mixing (add refs, pick strictly ONE `look_lock`, borrow pacing/camera/audio orthogonally)
#   - mode: ai | shoot | match | code (Remotion / code_render)

title: "{title}"
lang: en
mode: {mode}
model: seedance-2.5
aspect_ratio: "16:9"
fps: 24
summary: "Describe the spot concept and emotional arc in 1-2 sentences."

# Named decomposed reference directories (0, 1, or N > 1)
refs: {{}}
  # look_ref: /path/to/decomposed_ref_a
  # pace_ref: /path/to/decomposed_ref_b

# Strictly ONE global look / lighting / color / lens source (prevents Frankenspot collages)
look_lock:
  style: "Describe unified visual medium, film stock or rendering look, and texture"
  lighting: "Describe consistent key light direction, contrast ratio, and atmosphere"
  grade: "Describe cohesive color grade and tonal roll-off"
  lens: "35mm cinema prime"
  palette: []

# Optional orthogonal craft layers:
# pacing_ref: pace_ref
# audio_ref:
#   bpm: 120
#   silence_drop_s: 12.0
#   ambience: "Warm natural room tone"
# camera_borrows:
#   - shot: 1
#     ref: pace_ref
#     ref_shot: 2

# Optional Brand Kit (client_dir auto-discovers .otf/.ttf fonts & canonical product plates)
brand_kit:
  brand_name: "{title}"
  # client_dir: /Users/ben/signyl/clients/<client>
  product_refs: []
  fonts: []
  palette: []
  voices: []

# Recurring entities & scenes (feeds discontinuous-montage guard and anchor pinning)
cast:
  characters:
    - id: A
      name: "Lead Subject"
      kind: person
      look: "Concrete visual appearance and wardrobe"
      role: Protagonist
  scenes:
    - id: S1
      where: "Primary location"
      when: "afternoon"
      look: "Warm sunlit interior"
  props: []

# Shot list (medium: ai_video | live_action | code_render | still_motion | static_hold)
shots:
  - id: 1
    duration: 4.0
    medium: {default_medium}
    scene: S1
    cast: [A]
    role: hook
    beat: "Opening hook establishing world and character"
    description: "Medium wide shot introducing the lead subject in warm directional sunlight."
    shot_size: "medium shot"
    camera_angle: "eye level"
    camera_move: "push-in"
    transition_in: "start"
  - id: 2
    duration: 4.0
    medium: {default_medium}
    scene: S1
    cast: [A]
    role: payoff
    beat: "Hero reveal and closing beat"
    description: "Close-up hero reveal with crisp tactile texture and natural highlight roll-off."
    shot_size: "close-up"
    camera_angle: "eye level"
    camera_move: "static"
    transition_in: "cut"

swaps: []
adapt: []
"""


def init_compose_template(target_dir: str | Path, *, title: str | None = None, mode: str = "ai", force: bool = False) -> Path:
    """Create a starter compose.yaml inside target_dir."""
    if mode not in VALID_COMPOSE_MODES:
        raise ComposeValidationError(f"Unsupported mode '{mode}'. Choose from: {', '.join(VALID_COMPOSE_MODES)}")
    target = Path(target_dir).expanduser().resolve()
    if target.suffix.lower() in (".yaml", ".yml"):
        dest = target
        dest.parent.mkdir(parents=True, exist_ok=True)
        spot_title = title or dest.parent.name
    else:
        target.mkdir(parents=True, exist_ok=True)
        dest = target / "compose.yaml"
        spot_title = title or target.name
    if dest.exists() and not force:
        raise FileExistsError(f"compose.yaml already exists at {dest} (pass --force to overwrite)")
    default_medium = "live_action" if mode == "shoot" else ("code_render" if mode == "code" else "ai_video")
    content = STARTER_COMPOSE_TEMPLATE.format(title=spot_title, mode=mode, default_medium=default_medium)
    dest.write_text(content, encoding="utf-8")
    return dest


# ---------------------------------------------------------------- Compounding Library


def default_library_roots() -> list[Path]:
    """Default roots scanned by `rea-video library`: recipes index + client commercial/ref folders."""
    roots: list[Path] = []
    home = Path.home()
    idx_file = home / ".signyl" / "recipes_index.jsonl"
    if idx_file.is_file():
        roots.append(idx_file)
    clients = home / "signyl" / "clients"
    if clients.is_dir():
        for client_dir in sorted(clients.iterdir()):
            if not client_dir.is_dir() or client_dir.name.startswith("."):
                continue
            comm = client_dir / "commercial"
            if comm.is_dir():
                roots.append(comm)
            site = client_dir / "site"
            if site.is_dir():
                for cand in site.glob("*/rea-refs"):
                    if cand.is_dir():
                        roots.append(cand)
    return roots


def _infer_client(path: Path) -> str:
    parts = path.parts
    for i, part in enumerate(parts):
        if part == "clients" and i + 1 < len(parts):
            return parts[i + 1]
    return ""


def _classify_pacing(avg_shot_s: float | None) -> str | None:
    if avg_shot_s is None or avg_shot_s <= 0:
        return None
    if avg_shot_s < 1.5:
        return "fast"
    if avg_shot_s <= 3.5:
        return "medium"
    return "slow"


def _entry_from_breakdown(bpath: Path) -> dict[str, Any] | None:
    try:
        b = json.loads(bpath.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(b, dict) or not isinstance(b.get("shots"), list):
        return None
    pdir = bpath.parent.resolve()
    src = b.get("source") or {}
    summ = b.get("summary") or {}
    whole = b.get("whole_video_vlm") or {}
    cm = b.get("compose_meta") or {}
    shots = b.get("shots") or []
    dur = float(src.get("duration") or summ.get("duration") or sum(float(s.get("duration") or 0) for s in shots))
    n_shots = len(shots)
    avg_s = round(dur / n_shots, 2) if n_shots > 0 and dur > 0 else None

    look_bits = []
    if (cm.get("layers") or {}).get("look_lock", {}).get("style"):
        look_bits.append(str(cm["layers"]["look_lock"]["style"]))
    if whole.get("style"):
        look_bits.append(str(whole["style"]))
    w_asp = whole.get("aspects") or {}
    if (w_asp.get("lighting") or {}).get("lighting_overall"):
        look_bits.append(str(w_asp["lighting"]["lighting_overall"]))
    if (w_asp.get("grade") or {}).get("grade_overall"):
        look_bits.append(str(w_asp["grade"]["grade_overall"]))
    look_str = " | ".join(dict.fromkeys(x.strip() for x in look_bits if x and x.strip()))

    media_kinds = sorted({str((s.get("base") or {}).get("label") or "") for s in shots} - {""})
    summary_str = str(whole.get("summary") or summ.get("verdict") or "").strip()

    return {
        "kind": "ref",
        "name": str(cm.get("title") or pdir.name),
        "path": str(pdir),
        "client": _infer_client(pdir),
        "duration_s": round(dur, 2),
        "shots": n_shots,
        "avg_shot_s": avg_s,
        "pacing": _classify_pacing(avg_s),
        "aspect_ratio": str(src.get("aspect_ratio") or ""),
        "look": look_str[:240],
        "summary": summary_str[:240],
        "media_kinds": media_kinds,
        "total_usd": None,
        "usd_per_sec": None,
        "deliverables": [],
        "has_breakdown": True,
        "has_videomd": (pdir / "VIDEO.md").is_file(),
        "has_recipe": (pdir / "recipe.json").is_file() or (pdir / "RECIPE.md").is_file(),
        "tags": sorted(set(media_kinds + ([cm["composition_kind"]] if cm.get("composition_kind") else []))),
    }


def _entry_from_recipe_dict(data: dict[str, Any], pdir: Path) -> dict[str, Any]:
    pdir = pdir.resolve()
    spend = data.get("spend") if isinstance(data.get("spend"), dict) else {}
    total_usd = data.get("total_usd") if data.get("total_usd") is not None else spend.get("total_usd")
    usd_per_sec = data.get("usd_per_sec") if data.get("usd_per_sec") is not None else spend.get("usd_per_finished_sec")
    dur = float(data.get("runtime_s") or 0.0)
    delivs_raw = data.get("deliverables") or []
    delivs = [d["file"] if isinstance(d, dict) and d.get("file") else str(d) for d in delivs_raw]
    ar = ""
    if delivs_raw and isinstance(delivs_raw[0], dict):
        w, h = delivs_raw[0].get("width"), delivs_raw[0].get("height")
        if w and h:
            ar = "16:9" if w > h else ("9:16" if h > w else "1:1")
    recipe_md = pdir / "RECIPE.md"
    look_str = ""
    summary_str = ""
    if recipe_md.is_file():
        try:
            txt = recipe_md.read_text(encoding="utf-8", errors="ignore")
            for ln in txt.splitlines():
                s = ln.strip()
                if s and not s.startswith("#") and not s.startswith("|") and not s.startswith("---"):
                    if not summary_str:
                        summary_str = s[:240]
                    if any(k in s.lower() for k in ("light", "look", "grade", "35mm", "lens", "style", "warm", "color")):
                        look_str = s[:240]
                        break
        except OSError:
            pass
    media_kinds = [str(x) for x in (data.get("media_kinds") or []) if str(x)]
    return {
        "kind": "recipe",
        "name": str(data.get("project_name") or pdir.name),
        "path": str(pdir),
        "client": _infer_client(pdir),
        "duration_s": round(dur, 2),
        "shots": None,
        "avg_shot_s": None,
        "pacing": None,
        "aspect_ratio": ar,
        "look": look_str,
        "summary": summary_str or f"Finished recipe ({', '.join(media_kinds) or 'spot'})",
        "media_kinds": media_kinds,
        "total_usd": round(float(total_usd), 4) if isinstance(total_usd, (int, float)) else None,
        "usd_per_sec": round(float(usd_per_sec), 3) if isinstance(usd_per_sec, (int, float)) else None,
        "deliverables": delivs,
        "has_breakdown": (pdir / "breakdown.json").is_file(),
        "has_videomd": (pdir / "VIDEO.md").is_file(),
        "has_recipe": True,
        "tags": sorted(set(media_kinds + ["finished_recipe"])),
    }


def index_library(roots: list[str | Path] | None = None, *, max_depth: int = 6) -> list[dict[str, Any]]:
    """Scan configured roots for decomposed references (breakdown.json / VIDEO.md) and finished recipes (recipe.json / RECIPE.md)."""
    scan_roots = [Path(r).expanduser() for r in roots] if roots else default_library_roots()
    by_key: dict[tuple[str, str], dict[str, Any]] = {}

    def _put(entry: dict[str, Any] | None) -> None:
        if not entry:
            return
        key = (entry["kind"], entry["path"])
        if key not in by_key:
            by_key[key] = entry

    def _scan_dir(root: Path, depth: int = 0) -> None:
        if depth > max_depth or not root.is_dir():
            return
        bpath = root / "breakdown.json"
        if bpath.is_file():
            _put(_entry_from_breakdown(bpath))
        rpath = root / "recipe.json"
        if rpath.is_file():
            try:
                rdata = json.loads(rpath.read_text(encoding="utf-8"))
                if isinstance(rdata, dict):
                    _put(_entry_from_recipe_dict(rdata, root))
            except (OSError, ValueError):
                pass
        elif (root / "RECIPE.md").is_file():
            _put(_entry_from_recipe_dict({"project_name": root.name}, root))

        try:
            children = sorted(root.iterdir())
        except OSError:
            return
        for child in children:
            if child.is_dir() and not child.name.startswith(".") and child.name not in _SKIP_SCAN_DIRS:
                _scan_dir(child, depth + 1)

    for root in scan_roots:
        if root.is_file() and root.suffix.lower() == ".jsonl":
            try:
                for line in root.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if isinstance(row, dict) and row.get("project_dir"):
                        pdir = Path(row["project_dir"]).expanduser()
                        rjson = pdir / "recipe.json"
                        if rjson.is_file():
                            try:
                                full = json.loads(rjson.read_text(encoding="utf-8"))
                                if isinstance(full, dict):
                                    _put(_entry_from_recipe_dict(full, pdir))
                                    continue
                            except (OSError, ValueError):
                                pass
                        _put(_entry_from_recipe_dict(row, pdir))
            except (OSError, ValueError):
                continue
        elif root.is_file() and root.name == "breakdown.json":
            _put(_entry_from_breakdown(root))
        elif root.is_file() and root.name == "recipe.json":
            try:
                rdata = json.loads(root.read_text(encoding="utf-8"))
                if isinstance(rdata, dict):
                    _put(_entry_from_recipe_dict(rdata, root.parent))
            except (OSError, ValueError):
                pass
        elif root.is_dir():
            _scan_dir(root, 0)

    return sorted(by_key.values(), key=lambda x: (0 if x["kind"] == "recipe" else 1, x["client"], x["name"].lower(), x["path"]))


def search_library(
    items: list[dict[str, Any]],
    *,
    query: str | None = None,
    kind: str = "all",
    min_duration: float | None = None,
    max_duration: float | None = None,
    min_shots: int | None = None,
    max_shots: int | None = None,
    look: str | None = None,
    pacing: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Filter indexed library entries by kind, duration, shot count, pacing, lighting/look, or keyword."""
    q_tokens = [t.lower() for t in re.split(r"\s+", str(query or "").strip()) if t]
    look_tokens = [t.lower() for t in re.split(r"\s+", str(look or "").strip()) if t]
    want_kind = str(kind or "all").strip().lower()
    want_pacing = str(pacing or "").strip().lower()

    out: list[dict[str, Any]] = []
    for it in items:
        if want_kind not in ("", "all") and it.get("kind") != want_kind:
            continue
        dur = it.get("duration_s")
        if min_duration is not None and (dur is None or float(dur) < float(min_duration)):
            continue
        if max_duration is not None and (dur is None or float(dur) > float(max_duration)):
            continue
        sh = it.get("shots")
        if min_shots is not None and (sh is None or int(sh) < int(min_shots)):
            continue
        if max_shots is not None and (sh is None or int(sh) > int(max_shots)):
            continue
        if want_pacing and (it.get("pacing") or "") != want_pacing:
            continue
        if look_tokens:
            hay_look = " ".join(str(x or "") for x in (it.get("look"), it.get("summary"))).lower()
            if not all(tok in hay_look for tok in look_tokens):
                continue
        if q_tokens:
            hay = " ".join(
                str(x or "")
                for x in (
                    it.get("name"),
                    it.get("client"),
                    it.get("summary"),
                    it.get("look"),
                    " ".join(it.get("media_kinds") or []),
                    " ".join(it.get("tags") or []),
                    it.get("path"),
                )
            ).lower()
            if not all(tok in hay for tok in q_tokens):
                continue
        out.append(it)

    if limit is not None and limit > 0:
        return out[:limit]
    return out


# ---------------------------------------------------------------- CLI entrypoints


def register_compose_args(subparsers: argparse._SubParsersAction) -> None:
    """Register `rea-video compose` and `rea-video library` subcommands on the main CLI."""
    co = subparsers.add_parser(
        "compose",
        help="Compile a compose.yaml spec (N=0 original, N=1 remake, N>1 multi-ref, shoot, or code) into a rea-video project",
    )
    co.add_argument("spec", nargs="?", help="Path to compose.yaml (or target directory when used with --init)")
    co.add_argument("-o", "--out", help="Output project directory")
    co.add_argument("--init", action="store_true", help="Write a starter compose.yaml template into <out_dir>")
    co.add_argument("--force", action="store_true", help="Overwrite an existing compose.yaml with --init")
    co.add_argument("--plan", action="store_true", help="Also write compiled remake/plan.json after composition")
    co.add_argument("--model", help="Override target video model (default: seedance-2.5)")
    co.add_argument("--mode", choices=VALID_COMPOSE_MODES, help="Override mode: ai | shoot | match | code")
    co.add_argument("--json", action="store_true", help="Print JSON summary")
    co.set_defaults(func=cmd_compose)

    lib = subparsers.add_parser(
        "library",
        help="Search decomposed references (breakdown.json / VIDEO.md) and finished recipes (RECIPE.md / recipe.json)",
    )
    lib.add_argument("--query", "-q", help="Keyword filter across name, client, summary, look, and media kinds")
    lib.add_argument("--root", action="append", help="Directory or recipes_index.jsonl to scan (repeatable)")
    lib.add_argument("--kind", choices=("all", "ref", "recipe"), default="all", help="Filter by item kind")
    lib.add_argument("--min-duration", type=float, help="Minimum duration in seconds")
    lib.add_argument("--max-duration", type=float, help="Maximum duration in seconds")
    lib.add_argument("--min-shots", type=int, help="Minimum shot count")
    lib.add_argument("--max-shots", type=int, help="Maximum shot count")
    lib.add_argument("--look", help="Filter by lighting / grade / visual look keyword")
    lib.add_argument("--pacing", choices=("fast", "medium", "slow"), help="Filter by cutting pace")
    lib.add_argument("--limit", type=int, help="Maximum rows to return")
    lib.add_argument("--json", action="store_true", help="Output JSON")
    lib.set_defaults(func=cmd_library)


def cmd_compose(args: argparse.Namespace) -> int:
    """CLI handler for `rea-video compose`."""
    if getattr(args, "init", False):
        target = args.out or args.spec or "."
        try:
            dest = init_compose_template(target, mode=args.mode or "ai", force=bool(getattr(args, "force", False)))
        except (ComposeValidationError, FileExistsError) as exc:
            print(f"rea-video compose: {exc}", file=sys.stderr)
            return 2
        if getattr(args, "json", False):
            print(json.dumps({"init": str(dest)}, ensure_ascii=False, indent=2))
        else:
            print(f"Created starter compose spec: {dest}")
        return 0

    if not args.spec:
        print("rea-video compose: provide a compose.yaml path (or use --init <dir>)", file=sys.stderr)
        return 2

    spec_path = Path(args.spec).expanduser()
    out_dir = Path(args.out).expanduser() if args.out else (spec_path.parent / spec_path.stem)
    try:
        res = compose_project(
            spec_path,
            out_dir,
            run_plan=bool(getattr(args, "plan", False)),
            model=getattr(args, "model", None),
            mode=getattr(args, "mode", None),
        )
    except ComposeValidationError as exc:
        print(f"rea-video compose: {exc}", file=sys.stderr)
        return 2

    if getattr(args, "json", False):
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(
            f"Composed '{res['title']}' ({res['composition_kind']}, mode={res['mode']}) -> {res['out_dir']}\n"
            f"  shots={res['shots']} ({res['duration']:.1f}s) | model={res['model']} | strategy={res['strategy']} | "
            f"units={res['units']} | image_tasks={res['image_tasks']} | checks_ok={res['checks_ok']}\n"
            f"  VIDEO.md: {res['videomd']}"
        )
    return 0 if res["checks_ok"] else 1


def cli_library(args: argparse.Namespace) -> int:
    """CLI handler for `rea-video library`."""
    items = index_library(roots=getattr(args, "root", None))
    hits = search_library(
        items,
        query=getattr(args, "query", None),
        kind=getattr(args, "kind", "all"),
        min_duration=getattr(args, "min_duration", None),
        max_duration=getattr(args, "max_duration", None),
        min_shots=getattr(args, "min_shots", None),
        max_shots=getattr(args, "max_shots", None),
        look=getattr(args, "look", None),
        pacing=getattr(args, "pacing", None),
        limit=getattr(args, "limit", None),
    )
    if getattr(args, "json", False):
        print(json.dumps(hits, ensure_ascii=False, indent=2))
        return 0
    if not hits:
        print("No matching references or recipes found.")
        return 0
    for it in hits:
        shots_s = f"{it['shots']}sh" if it.get("shots") is not None else "-"
        pace_s = it.get("pacing") or "-"
        cost_s = f" ${it['total_usd']:.2f}" if it.get("total_usd") is not None else ""
        desc = it.get("look") or it.get("summary") or ""
        if len(desc) > 90:
            desc = desc[:89] + "…"
        print(
            f"[{it['kind']:6s}] {it['name']:<26s} {it['duration_s']:5.1f}s {shots_s:>5s} {pace_s:<6s}{cost_s} | {desc}\n"
            f"         {it['path']}"
        )
    return 0


cmd_library = cli_library
