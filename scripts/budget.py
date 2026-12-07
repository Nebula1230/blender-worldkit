#!/usr/bin/env python3
"""What a cloud run will cost in all, while it runs, against its budget (2026-12-04: a final ran 7.9 h and $3.49 for
frames the realism pass then redrew, and nothing said so while it ran). It runs ON THE RENTED MACHINE (cloud_boot.sh
calls it every WK_BUDGET_EVERY s, 300): the frame records and the job log are there, and so is the email sender.

    python3 budget.py check --out-root OUT --mode final --job JOB.json --price 0.42 --budget 2.5 --state STATE.json
                            [--every 2] [--only A,B] [--log job.log] [--tick 300] [--mail MAIL.py]

projected = price x (active hours so far + hours left)
  active hours: the time this check has seen the machine run (a gap longer than 3 ticks is a pause of a bid machine:
                not billed for compute, not counted)
  hours left:   render: the frames still wanted per shot (its range on the --every grid, minus frame records and
                frames on disk), each at the shot's measured seconds per frame (scripts/costplan.py per_frame; a shot
                not measured yet takes the mean of those measured), divided by the renders running at once (frame
                time finished in the last 20 min / 20 min, at least 1);
                the AI passes of the job's "after" step (post/realism.py, post/upscale.py): each one's own estimate
                ("[realism|upscale] model choice for N chunk(s) ... ~X h <- chosen", its last one in the log) for
                the chunks not submitted yet.
At 80 % and at 100 % of the budget it warns once each: a line in the log, the "budget" field of status.json (the
laptop's `cloud.py watch` shows it), and an email from this machine (--mail, the run-end email's sender). It never
stops the run: `cloud.py stop RUN` does, and the frames stay in storage (`launch --resume`).
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import costplan  # noqa: E402

LEVELS = (0.8, 1.0)
WINDOW_S = 1200


def render_left(out_dir, manifest, every=None, only=None, now=None, mode="final"):
    """(hours left, frames left, [shots not measured yet]) for the shots of the job still to render, on the frames
    `mode` renders (costplan.wanted_frames: the step job.py renders with)."""
    now = time.time() if now is None else now
    m = manifest if isinstance(manifest, dict) else json.load(open(manifest))
    shots = [s for s in m.get("shots", []) if not only or s["id"] in only]
    rows, recs_all = [], []
    for s in shots:
        sd = os.path.join(out_dir, s["id"])
        recs = costplan.records(sd)
        recs_all += list(recs.values())
        rng = costplan.shot_range(s, [out_dir])
        want = costplan.wanted_frames(mode, s, m, rng, every)
        left = len(want - set(recs) - costplan.frames_on_disk(sd))
        sec, _ = costplan.per_frame(recs)
        rows.append((s["id"], left, sec))
    known = [sec for _, _, sec in rows if sec is not None]
    mean = statistics.mean(known) if known else None
    serial_s, unknown, n_left = 0.0, [], 0
    for sid, left, sec in rows:
        n_left += left
        if not left:
            continue
        if sec is None:
            unknown.append(sid)
            sec = mean
        serial_s += left * (sec or 0)
    busy = sum(min(r["total_s"], max(0.0, r["t0"] + r["total_s"] - (now - WINDOW_S)))
               for r in recs_all if "t0" in r and "total_s" in r and r["t0"] + r["total_s"] > now - WINDOW_S)
    at_once = max(1.0, busy / WINDOW_S)
    return serial_s / at_once / 3600, n_left, unknown


CHOICE_RE = re.compile(r"model choice for (\d+) chunk")
CHOSEN_RE = re.compile(r"~([\d.]+) h\s+<- chosen")
PASSES = ("realism", "upscale")   # the "after" passes that plan in the log (post/realism.py, post/upscale.py)


def realism_left(log_text, tag="realism"):
    """Hours an AI pass ([realism], [upscale]) still needs from its own plan in the log, or None before it planned
    (or without it). The last "model choice" counts (it plans again after measuring this card); the chunks submitted
    after it are done but the last one, which is still running."""
    lines = [ln for ln in log_text.splitlines() if ln.startswith(f"[{tag}]")]
    chunk_re = re.compile(rf"\[{tag}\].* chunk \d+/\d+: frames .* queued as")
    at = max((i for i, ln in enumerate(lines) if CHOICE_RE.search(ln)), default=None)
    if at is None:
        return None
    n = int(CHOICE_RE.search(lines[at]).group(1))
    est = next((float(CHOSEN_RE.search(ln).group(1)) for ln in lines[at + 1:at + 6] if CHOSEN_RE.search(ln)), None)
    if est is None or n <= 0:
        return None
    sent = sum(1 for ln in lines[at + 1:] if chunk_re.search(ln))
    return est * max(0, n - max(0, sent - 1)) / n


def active_hours(state, now, tick):
    """Hours of this machine running, from the checks' own clock: a gap over 3 ticks (a paused bid machine, a
    restart) adds one tick, not the gap."""
    last = state.get("last")
    if last is not None:
        gap = now - last
        state["active_s"] = state.get("active_s", 0.0) + (gap if 0 <= gap <= 3 * tick else tick)
    state["last"] = now
    return state.get("active_s", 0.0) / 3600


def check(out_dir, manifest, price, budget, state, now=None, every=None, only=None, log_text="", tick=300,
          render=True, mode="final"):
    """(text for status.json, [warning lines to send]); `state` (a dict, kept by the caller) carries the active time
    and the levels already warned."""
    now = time.time() if now is None else now
    act = active_hours(state, now, tick)
    # an --after-only run renders nothing (2026-12-04: the realism-only F/G run, without --every, counted 214 frames
    # of the step-2 render as still to do)
    # the asset stage renders review views, not the shots' frames (its --only names assets, not shots)
    render = render and mode != "assets"
    r_h, n_left, unknown = render_left(out_dir, manifest, every, only, now, mode) if render else (0.0, 0, [])
    passes = {t: realism_left(log_text, t) for t in PASSES}
    left = r_h + sum(h for h in passes.values() if h)
    proj = price * (act + left)
    text = (f"${proj:.2f} of ${budget:g} projected (${price * act:.2f} spent, {left:.1f} h left: "
            f"{n_left} frame(s){''.join(f', {t} {h:.1f} h' for t, h in passes.items() if h is not None)})")
    if unknown:
        text += f"; not measured yet: {', '.join(unknown)}"
    warn = []
    for lv in LEVELS:
        key = f"{int(lv * 100)}"
        if budget > 0 and proj >= lv * budget and key not in state.setdefault("warned", []):
            state["warned"].append(key)
            warn.append(f"BUDGET {key} %: {text}")
    return text, warn


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--out-root", required=True, help="WORLDKIT_OUT_ROOT of the job (the manifest's out is under it)")
    c.add_argument("--mode", default="final", help="final | preview | look | probe (a probe writes into final)")
    c.add_argument("--job", required=True)
    c.add_argument("--price", type=float, required=True, help="$ per hour of this machine")
    c.add_argument("--budget", type=float, required=True)
    c.add_argument("--state", required=True, help="JSON file kept between checks")
    c.add_argument("--every", type=int)
    c.add_argument("--only")
    c.add_argument("--log", help="the job log (the realism pass plans its chunks there)")
    c.add_argument("--tick", type=float, default=300)
    c.add_argument("--no-render", action="store_true", help="the job renders nothing (job.py --after-only)")
    c.add_argument("--mail", help="cloud_mail.py: send the warnings by email")
    c.add_argument("--run", default=os.environ.get("WK_RUN", "run"))
    a = ap.parse_args(argv)
    try:
        state = json.load(open(a.state))
    except (OSError, ValueError):
        state = {}
    log_text = ""
    if a.log:
        try:
            log_text = open(a.log, errors="replace").read()
        except OSError:
            pass
    m = json.load(open(a.job))
    out = m.get("out", os.path.join("out", m.get("name", "job")))
    out = os.path.join(out if os.path.isabs(out) else os.path.join(a.out_root, out),
                       "final" if a.mode == "probe" else a.mode)
    text, warn = check(out, m, a.price, a.budget, state, every=a.every,
                       only=set(a.only.split(",")) if a.only else None, log_text=log_text, tick=a.tick,
                       render=not a.no_render, mode=a.mode)
    with open(a.state + ".tmp", "w") as fh:
        json.dump(state, fh)
    os.replace(a.state + ".tmp", a.state)
    print(text)
    for w in warn:
        print(w, file=sys.stderr)
        if a.mail:
            body = (f"Run {a.run}: {w}\n\nThe run goes on. To stop it (its frames stay in storage):\n"
                    f"    python3 scripts/cloud.py stop {a.run}\nthen later: cloud.py launch --resume {a.run}\n")
            subprocess.run([sys.executable, a.mail, f"[worldkit] {w.split(':')[0]} {a.run}"], input=body, text=True,
                           timeout=90, check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
