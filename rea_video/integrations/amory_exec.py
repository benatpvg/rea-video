"""Native Amory Commercial Studio execution adapter for `rea-video exec`.

Wraps `/Users/ben/.gemini/config/skills/amory-commercial-studio/scripts/{gen,watch,post,recipe}.py`
and `rea-video tiles` behind one native front door without duplicating spend ledgers, BytePlus API
calls, Gemini watch uploads, or 10-bit delivery pipelines.

Hard invariants:
  - Native 1080p Seedance 2.5 Flagship is the non-negotiable default final resolution
    (480p --draft -> exact-seed --from-draft native 1080p 10-bit). Never silently downgrade to 720p.
  - Default watch model is `gemini-3.8-flash` ($0.75 / $3.75 per 1M tokens; escalates cleanly to
    `gemini-4-hydrogen` or `gemini-4-neon`), preserving 24 fps HIGH resolution for final QC.
  - Zero paid API calls on `plan-cost` or any `--dry-run` invocation.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

AMORY_SCRIPTS_DIR = Path(
    os.environ.get(
        "AMORY_STUDIO_SCRIPTS_DIR",
        "/Users/ben/.gemini/config/skills/amory-commercial-studio/scripts",
    )
).expanduser()

DEFAULT_WATCH_MODEL = "gemini-3.8-flash"
DEFAULT_MAX_WORKERS = max(1, min(8, int(os.environ.get("AMORY_MAX_WORKERS", "4") or "4")))
_OUTPUT_LOCK = threading.Lock()

# Keep in sync with watch.py PRICING_PER_1M:
# Note: gemini-3.8-flash ($0.75 / $3.75 per 1M tokens) steps up on Jan 1, 2027.
WATCH_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-carbon": (4.00, 20.00),
    "gemini-4-argon": (4.00, 20.00),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-3.5-flash-lite": (0.30, 2.50),
}

# BytePlus ModelArk 0% VAT rates ($/s), matching gen.py _est_video_usd
RATE_STILL_USD = 0.02
RATE_DRAFT_480P_PER_S = 0.103
RATE_FLAGSHIP_1080P_PER_S = 0.573
RATE_FLAGSHIP_720P_VREF_PER_S = 0.140
RATE_FLAGSHIP_720P_PER_S = 0.233
RATE_FLASH_720P_PER_S = 0.153
RATE_FLASH_720P_VREF_PER_S = 0.095
RATE_SEEDVR2_1080P_PER_CALL = 0.14

# Approximate Gemini 24fps HIGH-res token consumption for watch cost estimation
WATCH_TOKENS_PER_FRAME_HIGH = 280.0
WATCH_AUDIO_TOKENS_PER_S = 32.0
WATCH_OUTPUT_TOKENS_PER_PASS = 1500


def _scripts_dir() -> Path:
    env_override = os.environ.get("AMORY_STUDIO_SCRIPTS_DIR")
    return Path(env_override).expanduser() if env_override else AMORY_SCRIPTS_DIR


def _script_path(name: str) -> Path:
    p = _scripts_dir() / name
    if not p.is_file():
        raise SystemExit(f"rea-video exec: missing Amory studio script: {p}")
    return p


def _run_script(script_name: str, argv: list[str], *, capture: bool = False) -> int:
    sp = _script_path(script_name)
    if not capture:
        proc = subprocess.run([sys.executable, str(sp), *argv], check=False)
        return int(proc.returncode)
    proc = subprocess.run([sys.executable, str(sp), *argv], capture_output=True, text=True, check=False)
    with _OUTPUT_LOCK:
        if proc.stdout:
            sys.stdout.write(proc.stdout)
            sys.stdout.flush()
        if proc.stderr:
            sys.stderr.write(proc.stderr)
            sys.stderr.flush()
    return int(proc.returncode)


def _partition_unit_waves(units: list[dict], *, return_last_frame: bool = False) -> list[list[dict]]:
    """Group units into dependency waves. Independent units share a wave and run concurrently;
    if --return-last-frame chaining is enabled or a unit references an earlier unit's output,
    dependent units run in strictly subsequent waves."""
    if not units:
        return []
    if return_last_frame:
        return [[u] for u in units]

    id_to_pos: dict[str, int] = {}
    for pos, u in enumerate(units):
        uid = str(u.get("id") or "").strip()
        if uid:
            id_to_pos[uid.lower()] = pos

    deps: list[set[int]] = [set() for _ in units]
    for pos, u in enumerate(units):
        parent = str(u.get("depends_on") or u.get("parent_unit") or "").strip().lower()
        if parent and parent in id_to_pos and id_to_pos[parent] != pos:
            deps[pos].add(id_to_pos[parent])
        # Detect explicit cross-unit file reference (e.g. G1_last.png / G1_draft.mp4 / G1_1080p.mp4)
        blob = json.dumps(u.get("refs") or [], ensure_ascii=False).lower()
        for other_id, other_pos in id_to_pos.items():
            if other_pos == pos:
                continue
            if re.search(rf"\b{re.escape(other_id)}_(?:last|draft|1080p|720p)\b", blob):
                deps[pos].add(other_pos)

    remaining = list(range(len(units)))
    done: set[int] = set()
    waves: list[list[dict]] = []
    while remaining:
        ready = [p for p in remaining if deps[p] <= done]
        if not ready:
            ready = [remaining[0]]
        waves.append([units[p] for p in ready])
        done.update(ready)
        remaining = [p for p in remaining if p not in done]
    return waves


def _run_unit_waves(
    waves: list[list[dict]],
    runner,
    *,
    max_workers: int,
    dry_run: bool,
) -> int:
    """Execute unit waves: sequential & deterministic on --dry-run, concurrent per wave otherwise."""
    for wave in waves:
        if dry_run or max_workers <= 1 or len(wave) <= 1:
            for u in wave:
                rc = int(runner(u, capture=False))
                if rc != 0:
                    return rc
        else:
            rcs: list[int] = []
            with ThreadPoolExecutor(max_workers=min(max_workers, len(wave))) as pool:
                futs = [pool.submit(runner, u, capture=True) for u in wave]
                for fut in as_completed(futs):
                    rcs.append(int(fut.result()))
            for rc in rcs:
                if rc != 0:
                    return rc
    return 0


def _load_plan(project_dir: Path) -> dict:
    plan_path = project_dir / "remake" / "plan.json"
    if not plan_path.is_file():
        raise SystemExit(
            f"rea-video exec: missing {plan_path}. Run `rea-video plan {project_dir}` first."
        )
    try:
        data = json.loads(plan_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"rea-video exec: invalid JSON in {plan_path}: {exc}") from None
    if not isinstance(data, dict):
        raise SystemExit(f"rea-video exec: expected JSON object in {plan_path}")
    return data


def _clamp_call_s(raw_call_s: float | int | None, fallback: float = 5.0) -> int:
    val = fallback if raw_call_s is None else float(raw_call_s)
    return max(4, min(30, int(round(val))))


def _unit_has_video_ref(unit: dict) -> bool:
    vref = str(unit.get("video_ref") or "none").strip().lower()
    if vref not in ("", "none"):
        return True
    return any(
        isinstance(r, dict) and str(r.get("tag") or "").startswith("@视频")
        for r in (unit.get("refs") or [])
    )


def estimate_watch_cost(
    runtime_s: float,
    model: str = DEFAULT_WATCH_MODEL,
    fps: float = 24.0,
    resolution: str = "high",
    passes: int = 3,
) -> dict:
    """Deterministic $0 estimate of watch.py spend for a project runtime."""
    pin, pout = WATCH_PRICING_PER_1M.get(model, WATCH_PRICING_PER_1M[DEFAULT_WATCH_MODEL])
    res_scale = {"low": 0.35, "medium": 0.65, "high": 1.0}.get(resolution, 1.0)
    eff_s = max(0.0, float(runtime_s or 0.0))
    if eff_s <= 0.0 or passes <= 0:
        in_tok = 0
        out_tok = 0
        per_pass = 0.0
    else:
        in_tok = int(round(eff_s * float(fps) * WATCH_TOKENS_PER_FRAME_HIGH * res_scale + eff_s * WATCH_AUDIO_TOKENS_PER_S))
        out_tok = WATCH_OUTPUT_TOKENS_PER_PASS
        per_pass = round((in_tok * pin + out_tok * pout) / 1e6, 4)
    return {
        "model": model,
        "fps": float(fps),
        "resolution": resolution,
        "passes": int(passes),
        "runtime_s": round(eff_s, 2),
        "pricing_per_1m": {"input": pin, "output": pout},
        "input_tokens_per_pass": in_tok,
        "output_tokens_per_pass": out_tok,
        "per_pass_usd": per_pass,
        "total_usd": round(per_pass * max(0, int(passes)), 4),
    }


def compute_plan_cost(
    project_dir: str | Path,
    watch_model: str = DEFAULT_WATCH_MODEL,
    watch_passes: int = 3,
) -> dict:
    """Deterministic $0 cost breakdown from <project_dir>/remake/plan.json."""
    proj = Path(project_dir).expanduser().resolve()
    plan = _load_plan(proj)
    model_id = str(plan.get("model") or "seedance-2.5")
    is_flash = model_id == "seedance-2.5-flash"

    units_out: list[dict] = []
    total_content_s = 0.0
    total_billable_s = 0
    total_calls = 0
    total_draft_usd = 0.0
    total_final_usd = 0.0
    total_upscale_usd = 0.0

    for u in plan.get("units") or []:
        if not isinstance(u, dict):
            continue
        calls = max(1, int(u.get("calls") or 1))
        dur_s = float(u.get("duration") or u.get("generate_s") or 0.0)
        per_call_fallback = dur_s / calls if dur_s > 0 else 5.0
        call_s = _clamp_call_s(u.get("call_s"), fallback=per_call_fallback)
        billable_s = call_s * calls
        has_vref = _unit_has_video_ref(u)

        if is_flash:
            draft_usd = 0.0
            final_res = "720p"
            final_usd = round(billable_s * (RATE_FLASH_720P_VREF_PER_S if has_vref else RATE_FLASH_720P_PER_S), 4)
            upscale_usd = round(RATE_SEEDVR2_1080P_PER_CALL * calls, 4) if has_vref else 0.0
        else:
            draft_usd = round(billable_s * RATE_DRAFT_480P_PER_S, 4)
            if has_vref:
                # BytePlus caps --video-ref at 720p; SeedVR2 restores to 1080p
                final_res = "720p"
                final_usd = round(billable_s * RATE_FLAGSHIP_720P_VREF_PER_S, 4)
                upscale_usd = round(RATE_SEEDVR2_1080P_PER_CALL * calls, 4)
            else:
                # Native 1080p Flagship is the non-negotiable default final resolution
                final_res = "1080p"
                final_usd = round(billable_s * RATE_FLAGSHIP_1080P_PER_S, 4)
                upscale_usd = 0.0

        total_content_s += dur_s
        total_billable_s += billable_s
        total_calls += calls
        total_draft_usd += draft_usd
        total_final_usd += final_usd
        total_upscale_usd += upscale_usd

        units_out.append({
            "id": str(u.get("id") or ""),
            "shots": list(u.get("shots") or []),
            "strategy": str(u.get("strategy") or plan.get("strategy") or ""),
            "video_ref": str(u.get("video_ref") or "none"),
            "has_video_ref": has_vref,
            "calls": calls,
            "duration_s": round(dur_s, 2),
            "call_s": call_s,
            "billable_s": billable_s,
            "draft_480p_usd": draft_usd,
            "final_resolution": final_res,
            "final_video_usd": final_usd,
            "seedvr2_upscale_usd": upscale_usd,
        })

    image_tasks = [t for t in (plan.get("image_tasks") or []) if isinstance(t, dict)]
    stills_count = len(image_tasks)
    stills_usd = round(stills_count * RATE_STILL_USD, 4)

    runtime_s = float(plan.get("duration") or total_content_s or 0.0)
    watch_est = estimate_watch_cost(runtime_s, model=watch_model, fps=24.0, resolution="high", passes=watch_passes)

    total_draft_usd = round(total_draft_usd, 4)
    total_final_usd = round(total_final_usd, 4)
    total_upscale_usd = round(total_upscale_usd, 4)
    clean_total = round(stills_usd + total_draft_usd + total_final_usd + total_upscale_usd + watch_est["total_usd"], 2)
    buffered_total = round(clean_total + total_draft_usd * 0.5, 2)

    return {
        "project_dir": str(proj),
        "model": model_id,
        "strategy": str(plan.get("strategy") or ""),
        "video_ref": str(plan.get("video_ref") or "none"),
        "aspect_ratio": str(plan.get("aspect_ratio") or "16:9"),
        "checks_ok": bool(plan.get("checks_ok")),
        "checks_errors": int(plan.get("checks_errors") or 0),
        "units_count": len(units_out),
        "calls_count": total_calls,
        "total_content_s": round(total_content_s, 2),
        "total_billable_s": total_billable_s,
        "units": units_out,
        "stills": {
            "count": stills_count,
            "per_still_usd": RATE_STILL_USD,
            "total_usd": stills_usd,
        },
        "watch": watch_est,
        "totals": {
            "stills_usd": stills_usd,
            "drafts_480p_usd": total_draft_usd,
            "final_video_usd": total_final_usd,
            "seedvr2_upscale_usd": total_upscale_usd,
            "watch_usd": watch_est["total_usd"],
            "clean_pass_total_usd": clean_total,
            "with_draft_reroll_buffer_usd": buffered_total,
        },
    }


def _format_plan_cost(rep: dict) -> str:
    t = rep["totals"]
    w = rep["watch"]
    lines = [
        f"Plan Cost Breakdown — {Path(rep['project_dir']).name}",
        f"  Model: {rep['model']} | Strategy: {rep['strategy']} | Ratio: {rep['aspect_ratio']} | checks_ok={rep['checks_ok']}",
        f"  Units: {rep['units_count']} ({rep['calls_count']} calls) | Content: {rep['total_content_s']:.2f}s | Billable: {rep['total_billable_s']}s",
    ]
    if rep["units"]:
        lines.append("")
        lines.append("  Unit | Shots | Strategy  | Call s | 480p Draft | Final Res | Final Video")
        lines.append("  -----+-------+-----------+--------+------------+-----------+------------")
        for u in rep["units"]:
            sh = ",".join(str(x) for x in u["shots"])
            lines.append(
                f"  {u['id']:<4} | {sh:<5} | {u['strategy']:<9} | {u['billable_s']:>5}s | "
                f"${u['draft_480p_usd']:>9.2f} | {u['final_resolution']:<9} | ${u['final_video_usd']:>10.2f}"
            )
    else:
        lines.append("  (0 AI video generation units — $0.00 video generation spend)")
    lines += [
        "",
        f"  Stills (Seedream 5.5, {rep['stills']['count']} x $0.02):       ${t['stills_usd']:.2f}",
        f"  480p Drafts ($0.103/s):                       ${t['drafts_480p_usd']:.2f}",
        f"  Native Final Video (1080p $0.573/s default):  ${t['final_video_usd']:.2f}",
    ]
    if t["seedvr2_upscale_usd"] > 0:
        lines.append(f"  SeedVR2 1080p Upscale (--video-ref units):    ${t['seedvr2_upscale_usd']:.2f}")
    lines += [
        f"  Watch ({w['model']} @ {w['fps']:g}fps x{w['passes']}):        ${t['watch_usd']:.2f}",
        f"  -----------------------------------------------------------",
        f"  Estimated Total (1x clean pass):              ${t['clean_pass_total_usd']:.2f}",
        f"  Estimated Total (1.5x draft reroll buffer):   ${t['with_draft_reroll_buffer_usd']:.2f}",
    ]
    return "\n".join(lines)


def _select_units(plan: dict, unit_id: str | None) -> list[dict]:
    units = [u for u in (plan.get("units") or []) if isinstance(u, dict)]
    if not unit_id:
        return units
    want = unit_id.strip()
    hit = [u for u in units if str(u.get("id") or "") == want]
    if not hit:
        hit = [u for u in units if str(u.get("id") or "").upper() == want.upper()]
    if not hit:
        avail = [str(u.get("id")) for u in units]
        raise SystemExit(f"rea-video exec: unit {unit_id!r} not found in remake/plan.json. Available: {avail}")
    return hit


def find_latest_draft_task_id(project_dir: Path, unit_id: str, part: int = 1, calls: int = 1) -> str | None:
    """Find the most recent succeeded 480p draft task_id for a compiled unit in <project>/takes/*.json."""
    takes_dir = project_dir / "takes"
    if not takes_dir.is_dir():
        return None
    want_prefix = f"{unit_id}_draft" if calls <= 1 else f"{unit_id}_p{part}_draft"
    candidates: list[tuple[float, str]] = []
    for p in takes_dir.glob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        tid = str(d.get("task_id") or "").strip()
        if not tid or d.get("status") != "succeeded":
            continue
        req = d.get("request") or {}
        is_draft = (d.get("mode") == "480p-draft") or bool(req.get("draft"))
        if not is_draft:
            continue
        rec_uid = str(d.get("unit_id") or "")
        name = str(d.get("name") or p.stem)
        matches = (rec_uid.upper() == unit_id.upper()) or name.lower().startswith(want_prefix.lower())
        if calls > 1 and f"_p{part}_" not in name.lower() and not name.lower().startswith(want_prefix.lower()):
            continue
        if matches:
            candidates.append((p.stat().st_mtime, tid))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def _resolve_input_path(project_dir: Path, raw: str) -> Path:
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    cand = project_dir / p
    if cand.exists():
        return cand.resolve()
    return p.resolve()


def _resolve_output_path(project_dir: Path, raw: str) -> Path:
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p
    if p.parent != Path(".") and p.parent.exists():
        return p.resolve()
    return (project_dir / p).resolve()


def _exec_plan_cost(proj: Path, args) -> int:
    rep = compute_plan_cost(
        proj,
        watch_model=getattr(args, "watch_model", DEFAULT_WATCH_MODEL) or DEFAULT_WATCH_MODEL,
        watch_passes=int(getattr(args, "watch_passes", 3)),
    )
    if getattr(args, "json", False):
        print(json.dumps(rep, indent=2))
    else:
        print(_format_plan_cost(rep))
    return 0


def _exec_stills(proj: Path, args) -> int:
    argv = ["stills-from-plan", "--project-dir", str(proj)]
    if getattr(args, "only", ""):
        argv += ["--only", args.only]
    if getattr(args, "size", None):
        argv += ["--size", args.size]
    if getattr(args, "overwrite", False):
        argv.append("--overwrite")
    workers = getattr(args, "workers", None)
    if workers is not None:
        argv += ["--workers", str(max(1, min(8, int(workers))))]
    if getattr(args, "dry_run", False):
        argv.append("--dry-run")
    return _run_script("gen.py", argv)


def _exec_drafts(proj: Path, args) -> int:
    plan = _load_plan(proj)
    selected = _select_units(plan, getattr(args, "unit", None))
    if not selected:
        print(f"No AI video units in {proj / 'remake' / 'plan.json'} (0 calls, $0.00).")
        return 0
    if getattr(args, "name", None) and (len(selected) > 1 or int(selected[0].get("calls") or 1) > 1):
        raise SystemExit("rea-video exec drafts: --name can only be used when running a single single-call unit")

    dry_run = bool(getattr(args, "dry_run", False))
    max_workers = max(1, min(8, int(getattr(args, "workers", DEFAULT_MAX_WORKERS) or DEFAULT_MAX_WORKERS)))

    def _run_unit(u: dict, *, capture: bool = False) -> int:
        uid = str(u["id"])
        calls = max(1, int(u.get("calls") or 1))
        for part in range(1, calls + 1):
            argv = ["video"]
            if getattr(args, "name", None):
                argv.append(args.name)
            argv += ["--unit", uid, "--project-dir", str(proj), "--draft"]
            if calls > 1:
                argv += ["--part", str(part)]
            if getattr(args, "ratio", None):
                argv += ["--ratio", args.ratio]
            if dry_run:
                argv.append("--dry-run")
            rc = _run_script("gen.py", argv, capture=capture) if capture else _run_script("gen.py", argv)
            if rc != 0:
                return rc
        return 0

    waves = _partition_unit_waves(selected, return_last_frame=False)
    return _run_unit_waves(waves, _run_unit, max_workers=max_workers, dry_run=dry_run)


def _exec_promote(proj: Path, args) -> int:
    plan = _load_plan(proj)
    selected = _select_units(plan, getattr(args, "unit", None))
    if not selected:
        print(f"No AI video units in {proj / 'remake' / 'plan.json'} (0 calls, $0.00).")
        return 0

    explicit_tid = getattr(args, "from_draft", None)
    total_calls = sum(max(1, int(u.get("calls") or 1)) for u in selected)
    if explicit_tid and total_calls > 1:
        raise SystemExit("rea-video exec promote: pass --unit <ID> when specifying an explicit --from-draft TASK_ID")
    if getattr(args, "name", None) and total_calls > 1:
        raise SystemExit("rea-video exec promote: --name can only be used when promoting a single single-call unit")

    dry_run = bool(getattr(args, "dry_run", False))
    return_last_frame = bool(getattr(args, "return_last_frame", False))
    max_workers = max(1, min(8, int(getattr(args, "workers", DEFAULT_MAX_WORKERS) or DEFAULT_MAX_WORKERS)))

    # Validate all draft task IDs upfront before launching concurrent promotions
    resolved_tids: dict[tuple[str, int], str] = {}
    for u in selected:
        uid = str(u["id"])
        calls = max(1, int(u.get("calls") or 1))
        for part in range(1, calls + 1):
            tid = explicit_tid or find_latest_draft_task_id(proj, uid, part=part, calls=calls)
            if not tid:
                if dry_run:
                    tid = f"DRY_DRAFT_{uid}" if calls <= 1 else f"DRY_DRAFT_{uid}_p{part}"
                else:
                    raise SystemExit(
                        f"rea-video exec promote: no succeeded 480p draft task found for unit {uid} in {proj / 'takes'}.\n"
                        f"  Run `rea-video exec {proj} drafts --unit {uid}` first, or pass --from-draft TASK_ID."
                    )
            resolved_tids[(uid, part)] = tid

    def _run_unit(u: dict, *, capture: bool = False) -> int:
        uid = str(u["id"])
        calls = max(1, int(u.get("calls") or 1))
        for part in range(1, calls + 1):
            tid = resolved_tids[(uid, part)]
            argv = ["video"]
            if getattr(args, "name", None):
                argv.append(args.name)
            argv += ["--unit", uid, "--project-dir", str(proj), "--from-draft", tid]
            if calls > 1:
                argv += ["--part", str(part)]
            if getattr(args, "resolution", None):
                argv += ["--resolution", args.resolution]
            if return_last_frame:
                argv.append("--return-last-frame")
            if dry_run:
                argv.append("--dry-run")
            rc = _run_script("gen.py", argv, capture=capture) if capture else _run_script("gen.py", argv)
            if rc != 0:
                return rc
        return 0

    waves = _partition_unit_waves(selected, return_last_frame=return_last_frame)
    return _run_unit_waves(waves, _run_unit, max_workers=max_workers, dry_run=dry_run)


def _resolve_tiles_video(proj: Path, take: str | None, video: str | None) -> Path:
    if video:
        vp = _resolve_input_path(proj, video)
        if not vp.is_file():
            raise SystemExit(f"rea-video exec tiles: video not found: {vp}")
        return vp
    if take:
        tdir = proj / "takes"
        for cand in (tdir / take, tdir / f"{take}.mp4", tdir / f"{take}.mov", _resolve_input_path(proj, take)):
            if cand.is_file():
                return cand.resolve()
        raise SystemExit(f"rea-video exec tiles: take {take!r} not found under {tdir}")
    for sub in ("takes", "cuts", "deliverables"):
        d = proj / sub
        if d.is_dir():
            vids = sorted(
                [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in (".mp4", ".mov")],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if vids:
                return vids[0].resolve()
    raise SystemExit(f"rea-video exec tiles: no video found in {proj}/{{takes,cuts,deliverables}}; pass --take or --video")


def _exec_tiles(proj: Path, args) -> int:
    from ..cli import cmd_tiles

    vp = _resolve_tiles_video(proj, getattr(args, "take", None), getattr(args, "video", None))
    if getattr(args, "out", None):
        out_path = _resolve_output_path(proj, args.out)
    else:
        out_path = (proj / "tiles" / f"{vp.stem}_tiles.jpg").resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ns = argparse.Namespace(
        video=str(vp),
        start=float(args.start),
        end=args.end,
        every=float(args.every),
        cols=int(args.cols),
        cell=int(args.cell),
        max=int(args.max),
        focus=args.focus,
        grid=bool(args.grid),
        out=str(out_path),
    )
    return int(cmd_tiles(ns))


def _exec_watch(proj: Path, args) -> int:
    vp = _resolve_input_path(proj, args.video)
    if not vp.is_file():
        raise SystemExit(f"rea-video exec watch: file not found: {vp}")
    argv = [str(vp)]
    if getattr(args, "question", None):
        argv.append(args.question)
    argv += [
        "--project-dir", str(proj),
        "--model", args.model,
        "--fps", str(args.fps),
        "--resolution", args.resolution,
        "--thinking", args.thinking,
    ]
    if args.start is not None:
        argv += ["--start", str(args.start)]
    if args.end is not None:
        argv += ["--end", str(args.end)]
    if args.ref_image:
        argv += ["--ref-image", *[str(_resolve_input_path(proj, r)) for r in args.ref_image]]
    if getattr(args, "out", ""):
        argv += ["--out", str(_resolve_output_path(proj, args.out))]
    if getattr(args, "check_meta", False):
        argv.append("--check-meta")
    if getattr(args, "dry_run", False):
        argv.append("--dry-run")
    return _run_script("watch.py", argv)


def _exec_deliver(proj: Path, args) -> int:
    inp = _resolve_input_path(proj, args.input)
    if not inp.is_file():
        raise SystemExit(f"rea-video exec deliver: input video not found: {inp}")
    outp = _resolve_output_path(proj, args.out)
    argv = ["deliver", str(inp), str(outp), "--target", args.target, "--true-peak", str(args.true_peak), "--crf", str(args.crf)]
    if args.lufs is not None:
        argv += ["--lufs", str(args.lufs)]
    if getattr(args, "no_norm", False):
        argv.append("--no-norm")
    return _run_script("post.py", argv)


def _exec_recipe(proj: Path, args) -> int:
    action = getattr(args, "action", None) or "build"
    argv = [action, str(proj)]
    if action == "check" and getattr(args, "file", None):
        argv += ["--file", str(_resolve_input_path(proj, args.file))]
    return _run_script("recipe.py", argv)


def cmd_exec(args) -> int:
    """CLI entrypoint for `rea-video exec <project_dir> <subcmd> ...`."""
    proj = Path(args.project_dir).expanduser().resolve()
    sub = args.exec_cmd
    handlers = {
        "plan-cost": _exec_plan_cost,
        "stills": _exec_stills,
        "drafts": _exec_drafts,
        "promote": _exec_promote,
        "tiles": _exec_tiles,
        "watch": _exec_watch,
        "deliver": _exec_deliver,
        "recipe": _exec_recipe,
    }
    fn = handlers.get(sub)
    if fn is None:
        raise SystemExit(f"rea-video exec: unknown subcommand {sub!r}")
    return int(fn(proj, args))


def register_exec_args(subparsers) -> argparse.ArgumentParser:
    """Register the `exec` subcommand on rea-video's top-level argparse subparsers."""
    ex = subparsers.add_parser(
        "exec",
        help="Execute compiled Amory studio plans (plan-cost, stills, drafts, promote, tiles, watch, deliver, recipe)",
    )
    ex.add_argument("project_dir", help="Project directory containing remake/plan.json")
    ex_sub = ex.add_subparsers(dest="exec_cmd", required=True)

    pc = ex_sub.add_parser("plan-cost", help="$0 deterministic cost breakdown from remake/plan.json")
    pc.add_argument("--watch-model", default=DEFAULT_WATCH_MODEL, help=f"Watch model for estimate (default: {DEFAULT_WATCH_MODEL})")
    pc.add_argument("--watch-passes", type=int, default=3, help="Estimated 24fps watch passes (default: 3)")
    pc.add_argument("--json", action="store_true", help="Output structured JSON")

    st = ex_sub.add_parser("stills", help="Execute image_tasks from plan.json via Seedream 5.5 -> remake/redrawn/")
    st.add_argument("--only", default="", help="Comma-separated shots or targets (e.g. shot001,shot003)")
    st.add_argument("--size", default=None, help="Optional Seedream size override")
    st.add_argument("--overwrite", action="store_true", help="Regenerate existing redrawn stills")
    st.add_argument("--workers", type=int, default=DEFAULT_MAX_WORKERS, help=f"Concurrent workers for independent stills (default: {DEFAULT_MAX_WORKERS})")
    st.add_argument("--dry-run", action="store_true", help="$0 dry run (zero paid API calls)")

    dr = ex_sub.add_parser("drafts", help="Roll 480p Seedance 2.5 Flagship drafts for compiled unit(s)")
    dr.add_argument("--unit", default=None, help="Single compiled unit ID (default: all units in plan.json)")
    dr.add_argument("--name", default=None, help="Optional take name (single unit only)")
    dr.add_argument("--ratio", default=None, help="Optional aspect ratio override")
    dr.add_argument("--workers", type=int, default=DEFAULT_MAX_WORKERS, help=f"Concurrent workers for independent units (default: {DEFAULT_MAX_WORKERS})")
    dr.add_argument("--dry-run", action="store_true", help="$0 dry run (zero paid API calls)")

    pr = ex_sub.add_parser("promote", help="Promote approved 480p draft(s) to exact-seed native 1080p 10-bit Flagship")
    pr.add_argument("--unit", default=None, help="Single compiled unit ID (default: all units in plan.json)")
    pr.add_argument("--from-draft", default=None, help="Explicit draft task_id override")
    pr.add_argument("--resolution", choices=["1080p", "720p"], default=None, help="Default: native 1080p (720p only for --video-ref units)")
    pr.add_argument("--name", default=None, help="Optional take name (single unit only)")
    pr.add_argument("--return-last-frame", action="store_true")
    pr.add_argument("--workers", type=int, default=DEFAULT_MAX_WORKERS, help=f"Concurrent workers for independent units (default: {DEFAULT_MAX_WORKERS})")
    pr.add_argument("--dry-run", action="store_true", help="$0 dry run (zero paid API calls)")

    tl = ex_sub.add_parser("tiles", help="$0 timestamped frame sheet via rea-video tiles")
    tl.add_argument("--take", default=None, help="Take name under <project_dir>/takes/")
    tl.add_argument("--video", default=None, help="Explicit video path")
    tl.add_argument("--start", type=float, default=0.0)
    tl.add_argument("--end", type=float, default=None)
    tl.add_argument("--every", type=float, default=0.5)
    tl.add_argument("--cols", type=int, default=6)
    tl.add_argument("--cell", type=int, default=320)
    tl.add_argument("--max", type=int, default=48)
    tl.add_argument("--focus", default=None)
    tl.add_argument("--grid", action="store_true")
    tl.add_argument("-o", "--out", default=None, help="Output image path (default: <project_dir>/tiles/<stem>_tiles.jpg)")

    wa = ex_sub.add_parser("watch", help="Watch video/audio at 24fps HIGH res via watch.py (default: gemini-3.8-flash)")
    wa.add_argument("video", help="Video or audio file path")
    wa.add_argument("question", nargs="?", default=None, help="Optional custom director/editing question")
    wa.add_argument("--model", default=DEFAULT_WATCH_MODEL, help=f"Gemini watch model (default: {DEFAULT_WATCH_MODEL}; escalate to gemini-4-hydrogen or gemini-4-neon)")
    wa.add_argument("--fps", type=float, default=24.0)
    wa.add_argument("--resolution", choices=["low", "medium", "high"], default="high")
    wa.add_argument("--thinking", choices=["low", "medium", "high"], default="medium")
    wa.add_argument("--start", type=float, default=None)
    wa.add_argument("--end", type=float, default=None)
    wa.add_argument("--ref-image", nargs="*", default=[])
    wa.add_argument("--out", default="")
    wa.add_argument("--check-meta", action="store_true")
    wa.add_argument("--dry-run", action="store_true")

    dl = ex_sub.add_parser("deliver", help="$0 single-encode 10-bit metadata-stripped client master via post.py deliver")
    dl.add_argument("input", help="Input rough/locked video path")
    dl.add_argument("out", help="Output 10-bit clean master path (.mp4 or .mov)")
    dl.add_argument("--target", choices=["web", "broadcast", "prores"], default="web")
    dl.add_argument("--lufs", type=float, default=None)
    dl.add_argument("--true-peak", type=float, default=-1.0)
    dl.add_argument("--crf", type=int, default=16)
    dl.add_argument("--no-norm", action="store_true")

    rc = ex_sub.add_parser("recipe", help="Build or validate universal Production Recipe (RECIPE.md + recipe.json)")
    rc.add_argument("action", nargs="?", choices=["build", "check"], default="build")
    rc.add_argument("--file", default=None, help="Optional deliverable video path for `recipe check`")

    ex.set_defaults(func=cmd_exec)
    return ex
