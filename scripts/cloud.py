#!/usr/bin/env python3
"""Run a job manifest on a disposable cloud GPU (Vast.ai). Nothing on the rented machine needs keeping: code, tools,
data and results each have their own home, so a machine is destroyed after every run and the next one starts clean.

    python3 scripts/cloud.py keys r2 | vast | mail          # type the keys in (hidden), saved chmod 600; mail =
                                                            # the machine emails you when its job succeeds or fails
    python3 scripts/cloud.py check                          # keys, tools, storage, image: what is missing
    python3 scripts/cloud.py sync JOB.json                  # upload engine data + the job's inputs (changed files only)
    python3 scripts/cloud.py launch JOB.json --preview      # rent a GPU, run job.py there, stream results to storage
    python3 scripts/cloud.py launch JOB.json --look --only E,F --gpu RTX_4090 --hours 2
    python3 scripts/cloud.py launch JOB.json --final --on-demand   # not a bid machine (bid is the default:
                                                                    # cheaper, may pause, resumes by itself)
    python3 scripts/cloud.py launch JOB.json --assets --prebuilt OUT -- --only a,b   # review the laptop build in OUT
    python3 scripts/cloud.py launch JOB.json --assets --prebuilt OUT --draft -- ...  # ... even if not the commits' build
    python3 scripts/cloud.py launch --resume RUN            # same run (same commits) on a new machine: skips done frames
    python3 scripts/cloud.py status [RUN]                   # phase, frames, last log line, machine state, cost so far
    python3 scripts/cloud.py logs RUN [--job]               # the boot log (or job.py's log)
    python3 scripts/cloud.py fetch RUN                      # results -> results.py import; then clean storage
    python3 scripts/cloud.py stop RUN [--bad-host]          # destroy the machine now (outputs stay in storage);
                                                            # --bad-host: later launches skip that host
    python3 scripts/cloud.py list                           # runs launched from here (with their bill), live instances
    python3 scripts/cloud.py watch [RUN...]                 # the guard launch starts in the background (see below)

    --provider docker: the same image and boot on THIS machine (docker run; --gpus all when nvidia-smi works), e.g.
    to try a manifest end to end before renting. WORLDKIT_CLOUD_STORE_DIR=/some/dir uses a folder as the storage
    instead of R2 (tests, a NAS); it is mounted into the container at the same path.

Layers (docs/gpu.md "Container image" and "Cloud runs"):
  code   git bundles of the engine and of the project at their current commits (pushed or not; tracked changes
         that are not committed refuse the launch: the run must be reproducible) -> runs/<run>/code/
  tools  the image worldkit-env:<target>-<hash> (docker/build.sh), public on the registry
  data   $WORLDKIT_DATA -> engine-data/ (minus --data-exclude, default hf/: laptop-only voice models);
         the manifest's "bundle" inputs that git does not carry -> projects/<job name>/inputs/
  output runs/<run>/out/ (streamed while it runs), status.json, boot.log, job.log, PUSHED, DONE | FAILED
  keys   ~/.config/worldkit/r2 (R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_ENDPOINT, R2_BUCKET; KEY=value lines)
         ~/.config/worldkit/vast_key (one line). The storage keys go to the machine as environment variables (scope
         the R2 token to the bucket); the Vast account key never leaves this machine: an instance destroys itself
         with the per-instance key Vast gives it (CONTAINER_API_KEY).
Guard (`watch`, started by launch unless --no-watch; log in out/cloud/watch-<run>.log): every minute it reads the
run's heartbeat (status.json, rewritten every 60 s by the machine) and the provider's state. Errors: the image pull
fails (Vast's status message: retrying, denied, no space...), the host goes offline, the machine exited or stopped
before the run finished, no heartbeat --boot-min (15) after renting, heartbeat stopped for --stale-min (5). An error
that lasts --grace-min (3) destroys the machine (a passing hiccup clears and is forgotten); a host at fault is
skipped by later launches (out/cloud/bad_hosts.json). Destroyed at once: past --max-hours + 30 min, or finished and
its self-destroy did not happen. A paused interruptible machine is left alone (it resumes).
It stops when the run is over; it needs this computer awake (`cloud.py watch` again after a reboot).
Bill: the prices are recorded at rental (price/h, the host's $/GB in and out, $/GB-month disk) and the run is billed
from its real times (rented -> ended): compute + bandwidth + storage, an estimate shown by status and list.
Machine choice: offers matching --gpu and the filters, ranked by estimated cost for the run (price x --hours +
the host's bandwidth prices x the GB moved + its storage price), cheapest first; the plan is printed and confirmed
before anything is rented (--yes skips the question). Tools: bash scripts/cloud_setup.sh (rclone + vastai CLI).
"""
import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

CONF = os.environ.get("WORLDKIT_CONFIG", os.path.expanduser("~/.config/worldkit"))
STATE = os.environ.get("WORLDKIT_CLOUD_STATE", os.path.join(REPO, "out", "cloud"))
R2_KEYS = ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_ENDPOINT", "R2_BUCKET")
DATA_PREFIX = "engine-data"
DEFAULT_BUDGET = 2.0           # $ per video when neither --budget nor job.json "budget" says (2026-12-04 target)
MODEL_CACHE = "model-cache"     # AI model files and realism_bench.json, shared by the machines (cloud_boot.sh)
DEFAULT_DATA_EXCLUDE = ["hf/**"]
SYNC_EXCLUDE = ["**/__pycache__/**", "*.blend1", "*.pyc", "*.part"]
def bid_machine(mode, flag=None):
    """Rent a bid (interruptible) machine? The flag when given (--interruptible / --on-demand), else yes, except for
    a short asset review: an outbid machine lost two review runs on 2026-12-05 (each one costs a relaunch)."""
    return flag if flag is not None else mode != "assets"


RENT_TRIES = 5            # offers tried in rank order when the chosen one is gone (Vast 410 no_such_ask)
MODES = {"preview": ["--preview"], "look": ["--look"], "final": [], "probe": ["--probe"], "assets": ["--assets"]}
DEFAULT_QUERY = "num_gpus=1 verified=true rentable=true reliability>0.99 inet_down>=500 cuda_max_good>=12.6"   # the ai image's PyTorch: a CUDA 12.6 build


class CloudError(Exception):
    """A storage or Vast call failed (often: no network). The guard waits and retries; other commands stop."""


def die(msg, code=2):
    print(f"cloud: {msg}", file=sys.stderr)
    sys.exit(code)


# ------------------------------------------------------------------ keys and tools
def read_kv(path):
    """KEY=value lines (# comments, blank lines and `export ` allowed) -> dict."""
    out = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            line = line[7:] if line.startswith("export ") else line
            k, sep, v = line.partition("=")
            if sep:
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def mail_env(path=None):
    """{"WK_MAIL": base64 settings} when ~/.config/worldkit/mail exists (checked), else {}: the machine emails the
    run's end with them (scripts/cloud_mail.py); nothing is ever sent from this computer."""
    import cloud_mail
    path = path or os.path.join(CONF, "mail")
    if not os.path.isfile(path):
        return {}
    text = open(path).read()
    try:
        cloud_mail.check(cloud_mail.parse(text))
    except ValueError as e:
        die(f"{path}: {e} (python3 scripts/cloud.py keys mail)")
    return {"WK_MAIL": cloud_mail.encode(text)}


def mail_to(path=None):
    import cloud_mail
    return ", ".join(cloud_mail.recipients(cloud_mail.parse(open(path or os.path.join(CONF, "mail")).read())))


def r2_conf(path=None):
    path = path or os.path.join(CONF, "r2")
    if not os.path.isfile(path):
        die(f"no storage keys: {path} (R2_ACCESS_KEY_ID=, R2_SECRET_ACCESS_KEY=, R2_ENDPOINT=, R2_BUCKET=)")
    if os.stat(path).st_mode & 0o077:
        print(f"cloud: WARN {path} is readable by others: chmod 600 {path}", file=sys.stderr)
    c = read_kv(path)
    missing = [k for k in R2_KEYS if not c.get(k)]
    if missing:
        die(f"{path} lacks {', '.join(missing)}")
    if not re.match(r"^https://", c["R2_ENDPOINT"]):
        die(f"R2_ENDPOINT must be the https://<account>.r2.cloudflarestorage.com URL, not {c['R2_ENDPOINT']!r}")
    return c


def store_conf():
    """Storage settings: a local folder when WORLDKIT_CLOUD_STORE_DIR is set, else the R2 keys file."""
    d = os.environ.get("WORLDKIT_CLOUD_STORE_DIR")
    if d:
        os.makedirs(d, exist_ok=True)
        return {"LOCAL_DIR": os.path.abspath(d), "R2_BUCKET": os.environ.get("WORLDKIT_CLOUD_BUCKET", "worldkit")}
    return r2_conf()


def rclone_env(c):
    """An rclone remote named `wk` from environment variables only (no config file on any machine). no_check_bucket:
    a token scoped to one bucket may not create or list buckets. A local folder is an alias remote."""
    if c.get("LOCAL_DIR"):
        return {"RCLONE_CONFIG": "/dev/null", "RCLONE_CONFIG_WK_TYPE": "alias", "RCLONE_CONFIG_WK_REMOTE": c["LOCAL_DIR"]}
    return {"RCLONE_CONFIG": "/dev/null", "RCLONE_CONFIG_WK_TYPE": "s3", "RCLONE_CONFIG_WK_PROVIDER": "Cloudflare",
            "RCLONE_CONFIG_WK_ACCESS_KEY_ID": c["R2_ACCESS_KEY_ID"],
            "RCLONE_CONFIG_WK_SECRET_ACCESS_KEY": c["R2_SECRET_ACCESS_KEY"],
            "RCLONE_CONFIG_WK_ENDPOINT": c["R2_ENDPOINT"], "RCLONE_CONFIG_WK_NO_CHECK_BUCKET": "true"}


def vast_key(path=None):
    path = path or os.path.join(CONF, "vast_key")
    if not os.path.isfile(path):
        die(f"no Vast.ai API key: {path} (Vast console: Account -> API Keys)")
    k = open(path).read().strip()
    if not k:
        die(f"{path} is empty")
    return k


def tools_dir():
    return os.environ.get("WORLDKIT_TOOLS") or os.path.join(REPO, "tools")


def rclone_bin():
    for c in (os.environ.get("WORLDKIT_RCLONE"), os.path.join(tools_dir(), "rclone", "rclone"), shutil.which("rclone")):
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    die("rclone not found: bash scripts/cloud_setup.sh")


def vastai_bin():
    from worldkit import toolenv
    py = toolenv.python("vastai")
    for c in ((os.path.join(os.path.dirname(py), "vastai") if py else None), shutil.which("vastai")):
        if c and os.path.isfile(c):
            return c
    die("vastai CLI not found: bash scripts/cloud_setup.sh")


class Store:
    """The bucket through rclone (remote `wk` from environment variables)."""

    def __init__(self, conf):
        self.conf, self.bucket = conf, conf["R2_BUCKET"]
        self.env = dict(os.environ, **rclone_env(conf))
        self.bin = rclone_bin()

    def path(self, *parts):
        return "wk:" + "/".join([self.bucket] + [p.strip("/") for p in parts if p])

    def run(self, *args, capture=False, check=True):
        cmd = [self.bin, *args]
        r = subprocess.run(cmd, env=self.env, text=True, capture_output=capture)
        if check and r.returncode != 0:
            raise CloudError(f"rclone {' '.join(args[:2])} failed" + (f": {r.stderr.strip()[-400:]}" if capture else ""))
        return r

    def copy(self, src, dst, excludes=(), extra=()):
        args = ["copy", src, dst, "--transfers", "16", "--checkers", "32", "--fast-list", "-P", "--stats-one-line"]
        for e in excludes:
            args += ["--exclude", e]
        return self.run(*args, *extra)

    def _read(self, verb, *parts):
        """stdout; "" when the object is missing (R2 answers 0 with nothing; a folder store exits 3/4); CloudError
        when the store cannot be reached: "missing" and "no network" must never be confused (the guard would
        take a working machine for a dead one)."""
        r = self.run(verb, self.path(*parts), "--retries", "2", "--low-level-retries", "3", "--contimeout", "15s",
                     "--timeout", "60s", capture=True, check=False)
        if r.returncode == 0:
            return r.stdout
        if r.returncode in (3, 4):
            return ""
        raise CloudError(f"storage unreachable ({verb}): {(r.stderr.strip().splitlines() or ['?'])[-1][-200:]}")

    def cat(self, *parts):
        out = self._read("cat", *parts)
        return out if out else None

    def exists(self, *parts):
        return bool(self._read("lsf", *parts).strip())

    def put_text(self, text, *parts):
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".tmp") as fh:
            fh.write(text)
        try:
            self.run("copyto", fh.name, self.path(*parts))
        finally:
            os.unlink(fh.name)


class Vast:
    def __init__(self, key):
        self.key, self.bin = key, vastai_bin()

    def run(self, *args, raw=True):
        # the options first: create's --args takes every token after it
        cmd = [self.bin, "--api-key", self.key] + (["--raw"] if raw else []) + list(args)
        r = subprocess.run(cmd, text=True, capture_output=True)
        if r.returncode != 0:
            raise CloudError(f"vastai {' '.join(args[:2])} failed: {(r.stderr or r.stdout).strip()[-400:]}")
        if not raw:
            return r.stdout
        try:
            return json.loads(r.stdout)
        except json.JSONDecodeError:
            raise CloudError(f"vastai {' '.join(args[:2])}: unexpected output {r.stdout.strip()[:300]!r}"
                             + (f" (stderr: {r.stderr.strip()[-400:]})" if r.stderr.strip() else ""))

    def offers(self, query, interruptible=False):
        return self.run("search", "offers", query, "-o", "dph", *(["--type", "bid"] if interruptible else []))

    def create(self, offer_id, image, disk_gb, env_arg, command, label, bid=None):
        """Rent the offer in Vast's args mode: the image runs as it is, `bash -c COMMAND` in the foreground. The ssh
        mode rebuilt the image on every rental to add an ssh server (apt-get update + install from the host's
        mirror): 2026-12-04, 30 min stuck on a slow mirror before our boot could start; nothing here uses ssh."""
        args = ["create", "instance", str(offer_id), "--image", image, "--disk", str(int(disk_gb)),
                "--env", env_arg, "--label", label, "--cancel-unavail"]
        if bid:
            args += ["--bid_price", f"{bid:.4f}"]
        return self.run(*args, "--entrypoint", "bash", "--args", "-c", command)      # --args must come last

    def show(self, iid):
        r = self.run("show", "instance", str(iid))
        return r[0] if isinstance(r, list) and r else r

    def instances(self):
        return self.run("show", "instances")

    def destroy(self, iid, checks=6, wait=5.0):
        """Destroy, then make sure: vastai asks "[y/N]" without -y and, with no terminal, prints "Aborted." and exits 0
        (2026-12-03: the first real run's machine survived stop/fetch/watch that way). Gone = absent from the
        instance list; CloudError if it is still there after `checks` looks."""
        out = self.run("destroy", "instance", str(iid), "-y", raw=False)
        for n in range(checks):
            if vast_state_in(self.instances(), iid) is None:
                return out
            if n < checks - 1:
                time.sleep(wait)
        raise CloudError(f"instance {iid} still listed after destroy ({out.strip()[-200:]!r}): destroy it at "
                         "https://cloud.vast.ai/instances/")


# ------------------------------------------------------------------ pure parts (tests/test_cloud.py)
def vast_query(gpu=None, min_vram=None, disk_gb=80, datacenter=False, extra="", base=DEFAULT_QUERY, min_ram=64,
               min_cpus=16, gpus=1):
    """Vast search query. Vast's query units are GB for gpu_ram and cpu_ram (the offers it returns give MB).
    gpus: cards per machine (a final's frames split over them: 4 cards, a quarter of the wait, about the same $)."""
    if int(gpus) < 1:
        raise ValueError(f"gpus {gpus}: at least 1")
    q = [re.sub(r"\bnum_gpus=\d+", f"num_gpus={int(gpus)}", base), f"disk_space>={int(disk_gb)}"]
    if min_ram:      # scene builds and big textures need host RAM: the Lightning L4 box (29 GB) ran out
        q.append(f"cpu_ram>={float(min_ram):g}")
    if min_cpus:     # the CPU prebuilds the next shot while the GPU renders
        q.append(f"cpu_cores_effective>={float(min_cpus):g}")
    if gpu:
        names = [g.strip().replace(" ", "_") for g in gpu.split(",") if g.strip()]
        q.append(f"gpu_name={names[0]}" if len(names) == 1 else "gpu_name in [" + ",".join(names) + "]")
    if min_vram:
        q.append(f"gpu_ram>={float(min_vram):g}")
    if datacenter:
        q.append("datacenter=true")
    if extra:
        q.append(extra)
    return " ".join(q)


def estimate(offer, hours, down_gb, up_gb, disk_gb, interruptible=False):
    """Estimated $ for the run on this offer: compute + the host's bandwidth prices + its storage (per month)."""
    dph = offer.get("min_bid") if interruptible and offer.get("min_bid") else offer.get("dph_total", 0.0)
    bw = down_gb * float(offer.get("inet_down_cost") or 0) + up_gb * float(offer.get("inet_up_cost") or 0)
    storage = disk_gb * float(offer.get("storage_cost") or 0) * hours / (30 * 24)
    return float(dph or 0) * hours + bw + storage


def rank(offers, hours, down_gb, up_gb, disk_gb, interruptible=False, speed=None):
    """Offers by estimated $ (then reliability). speed: offer -> relative speed of the work (1 = the reference card):
    the hours on a card scale by 1/speed, so a dearer but faster card can cost less in all."""
    def hrs(o):
        return hours / max(0.05, speed(o)) if speed else hours
    return sorted(offers, key=lambda o: (estimate(o, hrs(o), down_gb, up_gb, disk_gb, interruptible),
                                         -float(o.get("reliability2") or o.get("reliability") or 0)))


OFFLOAD_UNDER_GB = 32     # the 14B realism model streams its weights from RAM on smaller cards (realism.py offload)


def realism_speed(bench, gpu_name, vram_gb=None):
    """(relative realism throughput, "measured" | "table") of a card for the 14B model: its speed from the shared
    bench (realism_bench.json, kept in the model cache by the machines that ran a chunk) or post/realism.py's
    GPU_SPEED table, divided by realism.OFFLOAD_PENALTY when the card is too small to hold the model."""
    sys.path.insert(0, os.path.join(REPO, "post"))
    import realism
    name = str(gpu_name or "").upper()
    hit = next((v for k, v in (bench or {}).items() if name and name in k.upper() and v.get("speed")), None)
    if hit:                                   # calibrate() stores the card's own speed, offload taken out
        sp, src = float(hit["speed"]), "measured"
    else:
        sp, src = next((v for k, v in realism.GPU_SPEED if k.upper() in name), 0.2), "table"
    if vram_gb is not None and vram_gb < OFFLOAD_UNDER_GB:
        sp /= realism.OFFLOAD_PENALTY
    return sp, src


def realism_ranker(st, offers):
    """speed function for rank(): realism throughput relative to the best offer's card, from the shared bench."""
    try:
        bench = json.loads(st.cat(MODEL_CACHE, "realism_bench.json") or "{}")
    except (CloudError, ValueError):
        bench = {}
    sp = {id(o): realism_speed(bench, o.get("gpu_name"), float(o.get("gpu_ram") or 0) / 1024 or None)
          for o in offers}
    top = max((v[0] for v in sp.values()), default=1.0) or 1.0
    names = {}
    for o in offers:
        names.setdefault(o.get("gpu_name"), sp[id(o)])
    print("== realism speed per card (ranked by $ per chunk): " +
          ", ".join(f"{n} {v[0]:.2f} ({v[1]})" for n, v in names.items()))
    return lambda o: sp[id(o)][0] / top


# ------------------------------------------------------------------ what a job needs from a machine
# Cycles (OptiX) throughput per card, relative to an RTX 4090 (Blender Open Data medians, rounded; cards without RT
# cores fall back to CUDA). Matched by substring of Vast's gpu_name, most specific first. A card that is not listed
# gets its FP32 TFLOPS / the 4090's x 0.6 (a guess, shown as "flops").
GPU_CYCLES = [("RTX 5090", 1.35), ("RTX 6000Ada", 0.95), ("RTX 5880Ada", 0.8), ("RTX 5000Ada", 0.65),
              ("RTX 4500Ada", 0.5), ("RTX 4000Ada", 0.33), ("RTX 4090", 1.0), ("RTX 5080", 0.8),
              ("RTX 4080S", 0.72), ("RTX 4080", 0.7), ("RTX 4070S Ti", 0.58), ("RTX 4070 Ti", 0.55),
              ("RTX 4070S", 0.5), ("RTX 4070", 0.45), ("RTX 4060 Ti", 0.33), ("RTX 3090 Ti", 0.52),
              ("RTX 3090", 0.48), ("RTX 3080 Ti", 0.46), ("RTX 3080", 0.42), ("RTX A6000", 0.47),
              ("RTX A5000", 0.38), ("RTX A4500", 0.33), ("RTX A4000", 0.27), ("L40S", 0.9), ("L40", 0.85),
              ("L4", 0.25), ("A10", 0.3), ("Titan RTX", 0.25), ("Q RTX 8000", 0.22), ("Q RTX 6000", 0.22),
              ("Q RTX 5000", 0.18), ("A100", 0.3), ("A800", 0.3), ("H100", 0.4), ("H200", 0.45),
              ("V100", 0.18), ("P100", 0.07), ("P40", 0.07), ("CMP", 0.0)]
# per-core speed of the host CPU, relative to a current desktop core (Ryzen 7950X): loading a scene, building the
# BVH, syncing it to Cycles and writing images run mostly on one core. Regex on Vast's cpu_name, first match wins.
CPU_CORE = [(r"Ryzen (5|7|9) [79]\d{3}|Core.*i[579]-1[34]\d{3}|Threadripper.*7\d{3}", 1.0),
            (r"Ryzen (5|7|9) 5\d{3}|Core.*i[579]-12\d{3}|EPYC 9\w{3}", 0.85),
            (r"Threadripper PRO 5\d{3}|Xeon.*(Gold|Platinum|Silver) [4-8][45]\d{2}|XEON.*PLATINUM 8[45]\d{2}", 0.78),
            (r"Threadripper (PRO )?3\d{3}|EPYC 7\w{2}3|Xeon.*(Gold|Platinum|Silver) [4-8]3\d{2}|Core.*i9-(9|10|11)\d{3}",
             0.7),
            (r"EPYC 7\w{2}2|Xeon.*(Gold|Platinum|Silver) [4-8]2\d{2}|Xeon.*W-\d{4}|Core.*i[3579]-(10|11)\d{3}", 0.6),
            (r"Xeon.*(Gold|Platinum|Silver|Bronze) [3-8]1\d{2}|Core.*i[3579]-[6789]\d{3}|EPYC 7\w{2}1", 0.5),
            (r"E5-\d{4}[A-Z]? v4", 0.45), (r"E5-\d{4}[A-Z]? v3", 0.4), (r"E5-\d{4}[A-Z]? v2", 0.33)]
CPU_UNKNOWN = 0.55
# what each kind of run spends its time on (shares of the reference machine's time: they add up to 1) and the least
# it needs. review: the asset stage's review views, short renders each after loading and syncing a heavy set (CPU);
# render: preview / look / final / probe frames (GPU); gen3d: TRELLIS image or text to 3D (GPU, 16 GB+).
PROFILES = {
    "review": {"gpu": 0.35, "cpu": 0.65, "min_vram": 16.0, "min_ram": 48.0, "min_cpus": 12.0, "min_speed": 0.3},
    "render": {"gpu": 0.85, "cpu": 0.15, "min_vram": 16.0, "min_ram": 64.0, "min_cpus": 16.0, "min_speed": 0.35},
    "gen3d": {"gpu": 0.9, "cpu": 0.1, "min_vram": 24.0, "min_ram": 48.0, "min_cpus": 8.0, "min_speed": 0.3},
}


def gpu_speed(offer):
    """(Cycles throughput relative to an RTX 4090, "table" | "flops") of an offer's card."""
    name = str(offer.get("gpu_name") or "")
    hit = next((v for k, v in GPU_CYCLES if k.upper() in name.upper()), None)
    if hit is not None:
        return hit, "table"
    return 0.6 * float(offer.get("total_flops") or 0) / 82.6, "flops"


def cpu_speed(offer):
    """Per-core speed of an offer's CPU relative to a current desktop core (CPU_CORE; CPU_UNKNOWN if unmatched)."""
    import re
    name = str(offer.get("cpu_name") or "")
    return next((v for pat, v in CPU_CORE if re.search(pat, name, re.I)), CPU_UNKNOWN)


def profile_of(mode, target, image=""):
    """The kind of work a run does: review (asset stage), gen3d, ai (render + realism pass: realism_ranker), render."""
    if ":ai-" in image or target == "ai":
        return "ai"
    if target == "gen3d":
        return "gen3d"
    return "review" if mode == "assets" else "render"


def work_speed(profile, offer):
    """How fast this offer does a profile's work relative to the reference machine (an RTX 4090 with a current desktop
    CPU): its GPU and CPU shares of the time each scaled by that part's speed (Amdahl)."""
    pr = PROFILES[profile]
    g, c = gpu_speed(offer)[0], cpu_speed(offer)
    if g <= 0 or c <= 0:
        return 0.0
    return 1.0 / (pr["gpu"] / g + pr["cpu"] / c)


def offer_hours(work, offer):
    """(hours, renders per card) the measured work (costplan.measured_work) takes on an offer, or (None, 0) when one
    render does not fit its card. Renders per card come from job.py's own fit (gpuplan.renders_alone: VRAM budget per
    card, then CPU cores and RAM); the frames split over the machine's cards. Per card, the GPU part (scaled by the
    card's Cycles speed vs the card that measured it) is the floor, and the CPU part overlaps it when two or more
    renders share the card: max(gpu, (gpu + cpu) / renders). 2026-12-08, 4 x RTX 4090, 2 renders per card:
    12.8 s GPU + 13.0 s CPU per frame -> 1.5 h for 1680 frames, measured 1.5 h of rendering."""
    import gpuplan
    n = max(1, int(offer.get("num_gpus") or 1))
    hw = {"gpus": [{"index": i, "name": str(offer.get("gpu_name") or ""), "vram_mb": float(offer.get("gpu_ram") or 0),
                    "used_mb": 0} for i in range(n)],
          "cpu_cores": float(offer.get("cpu_cores_effective") or offer.get("cpu_cores") or 1),
          "ram_free_mb": float(offer.get("cpu_ram") or 0)}
    renders = n
    if work.get("need_mb"):
        fit = gpuplan.renders_alone(work["need_mb"], hw, pinned=True)
        if not any(fit["fits"].values()):
            return None, 0
        renders = fit["renders"]
    per_card = max(1.0, renders / n)
    ref = gpu_speed({"gpu_name": work.get("card") or "RTX 4090"})[0] or 1.0
    g_ratio = gpu_speed(offer)[0] / ref
    if g_ratio <= 0:
        return None, 0
    g = work["gpu_s"] / g_ratio
    return max(g, (g + work["cpu_s"]) / per_card) / n / 3600, per_card


def launch_work(m, job_path, mode, job_args):
    """costplan.measured_work for a launch of `mode` from the job's local outputs (fetched earlier runs; a probe
    writes into final/), with the job args' --every and --only. None: nothing measured yet."""
    if mode not in ("final", "preview", "look"):
        return None
    def arg(name):
        return job_args[job_args.index(name) + 1] if name in job_args[:-1] else None
    import costplan
    out = m.get("out", os.path.join("out", m.get("name", "job")))
    out = out if os.path.isabs(out) else os.path.join(os.environ.get("WORLDKIT_OUT_ROOT")
                                                      or os.path.dirname(os.path.abspath(job_path)), out)
    only = set(arg("--only").split(",")) if arg("--only") else None
    w = costplan.measured_work(m, [os.path.join(out, mode)], mode, int(arg("--every")) if arg("--every") else None,
                               only)
    if w and arg("--quality") and w.get("quality") and arg("--quality") != w["quality"]:
        w["warning"] = f"timing measured at {w['quality']}, this run renders at {arg('--quality')}"
    return w


def _local_twin(path, tops, roots):
    """A file recorded on another machine -> the same file in a local checkout (its path under the recorded repo
    top, looked up in each local root), or None."""
    top = next((t for t in sorted(tops, key=len, reverse=True) if path.startswith(t.rstrip("/") + "/")), None)
    if top is None:
        return None
    rel = os.path.relpath(path, top)
    return next((os.path.join(r, rel) for r in roots if os.path.isfile(os.path.join(r, rel))), None)


def record_fresh(meta, roots, env):
    """None when a build's recorded data needs still hold for a build now, else why not: the build's files (engine
    and project code, the scene's data files, the asset lock) hash the same in the local checkouts, and it chose
    asset versions the same way (WORLDKIT_ASSET_VERSIONS). A record from the GPU machine maps through its repo tops."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import buildkey
    if "data_inputs" not in meta:
        return "no data record (a build before 2026-12-08)"
    inp = meta.get("build_inputs") or {}
    tops = list((inp.get("commits") or {}).keys())
    for f, h in (inp.get("files") or {}).items():
        local = f if os.path.isfile(f) and any(f.startswith(r + "/") for r in roots) else _local_twin(f, tops, roots)
        if local is None:
            if any(f.startswith(t.rstrip("/") + "/") for t in tops):
                return f"{os.path.basename(f)} is gone"
            continue                                        # a generated file outside the repos (the run's asset list)
        if buildkey.file_hash(local) != h:
            return f"{os.path.basename(f)} changed since that build"
    then = (inp.get("env") or {}).get("WORLDKIT_ASSET_VERSIONS")
    if then != env.get("WORLDKIT_ASSET_VERSIONS"):
        return f"asset versions {then or 'default'} then, {env.get('WORLDKIT_ASSET_VERSIONS') or 'default'} now"
    return None


BUILD_MODES = ("look", "preview", "final", "probe")


def data_plan(m, job_path, mode, job_args, env):
    """What the machine pulls: (data units or None for everything, project inputs needed, why). 2026-12-08: every
    run pulled the whole data folder (9.3 GB) and the project inputs, an upscale of seeded frames included.
    No build on the machine (--after-only, --prebuilt): no data, no inputs. A build run: the union of the data units
    the local builds of its shots recorded (scene.json "data_inputs", worldkit/datadeps.py; this mode's build first,
    then the other modes'), when every shot has a fresh record (record_fresh); else everything."""
    if "--after-only" in job_args:
        return [], False, "after step only, nothing built"
    if "--prebuilt" in job_args:
        return [], False, "the laptop's packed build"
    if mode not in BUILD_MODES:
        return None, True, f"{mode} builds do not record their data"

    def arg(name):
        return job_args[job_args.index(name) + 1] if name in job_args[:-1] else None
    base = os.path.dirname(os.path.abspath(job_path))
    out = m.get("out", os.path.join("out", m.get("name", "job")))
    out = out if os.path.isabs(out) else os.path.join(os.environ.get("WORLDKIT_OUT_ROOT") or base, out)
    roots = [REPO, repo_state(job_path)["top"]]
    only = set(arg("--only").split(",")) if arg("--only") else None
    first = "final" if mode == "probe" else mode
    units, why = set(), []
    for s in m.get("shots", []):
        if only and s["id"] not in only:
            continue
        got = None
        for md in [first] + [x for x in ("final", "preview", "look") if x != first]:
            try:
                meta = json.load(open(os.path.join(out, md, s["id"], "scene.json")))
            except (OSError, ValueError):
                continue
            r = record_fresh(meta, roots, env)
            if r is None:                               # the raw paths when recorded: today's unit rules apply
                from worldkit import datadeps
                got = datadeps.units(meta["data_paths"], meta.get("data_listed", [])) if "data_paths" in meta \
                    else meta["data_inputs"]
                break
            why.append(f"{s['id']} ({md}): {r}")
        if got is None:
            return None, True, ("no fresh local build record: " + "; ".join(why[:3])) if why else \
                f"shot {s['id']} has no local build (job.py --build-only records what it reads)"
        units |= set(got)
    from worldkit import datadeps
    return datadeps.merge(units), True, "what the local builds read"


def model_plan(m, job_path, mode, job_args, env):
    """(weight file names the machine pulls from the model cache, or None for the whole cache, why). The AI passes
    of the run's after step say what they load (post/upscale.py, post/realism.py needed_files); no after step, no
    weights. 2026-12-08: every ai machine copied the whole cache (the realism pass's Wan models with it) for a
    SeedVR2 bench."""
    if "--no-after" in job_args or mode != "final":
        return [], "no after step"
    if m.get("gpu_tasks") and "--after-only" not in job_args:
        return None, "the job's GPU side tasks may load any model"
    after = job_args[job_args.index("--after") + 1] if "--after" in job_args[:-1] else m.get("after", "")
    if not after:
        return [], "no after step"
    project = os.path.dirname(os.path.abspath(job_path))
    files, what = [], []
    sys.path.insert(0, os.path.join(REPO, "post"))
    for cmd in re.split(r"&&|;|\|\|", after):
        cmd = cmd.replace("{repo}", REPO).replace("{project}", project).replace("{manifest_dir}", project)
        spec = re.search(r"--spec\s+(\S+)", cmd)
        spec = spec.group(1).strip("'\"") if spec else None
        if "upscale.py" in cmd or "realism.py" in cmd:
            mod = __import__("upscale" if "upscale.py" in cmd else "realism")
            got = mod.needed_files(spec, env)
            what.append(f"{mod.__name__}: {len(got)} file(s)")
            files += [f for f in got if f not in files]
        elif re.search(r"comfy|gen3d|trellis", cmd, re.I):
            return None, f"an after step that may load any model ({cmd.strip()[:60]})"
    return files, ", ".join(what) or "the after step loads no model"


FRAME_FILE = re.compile(r"f_(\d+)\.(png|exr|jpg|jpeg)$", re.I)


def seed_files(path, frames=None):
    """The files of a local seed folder to upload (relative): all, or with frames "A-B" only the frame images in
    that range (every other file, the shot's scene.json and records, kept)."""
    lo, hi = (int(x) for x in frames.split("-")) if frames else (None, None)
    out = []
    for d, _, fs in os.walk(path):
        for f in fs:
            hit = FRAME_FILE.search(f)
            if frames and hit and not lo <= int(hit.group(1)) <= hi:
                continue
            out.append(os.path.relpath(os.path.join(d, f), path))
    return sorted(out)


def seed_size_gb(path, frames=None):
    return sum(os.path.getsize(os.path.join(path, f)) for f in seed_files(path, frames)) / 1e9


def measured_offers(work, offers, max_hours):
    """(offers kept, speed function, hours) for rank() from measured work: offers whose card fits one render and
    that finish within 80 % of the time cap; speed = 1 / the offer's hours, so rank(hours=1) costs the whole run."""
    oh = {id(o): offer_hours(work, o)[0] for o in offers}
    need = (work.get("need_mb") or 0) / 1024
    print(f"== measured work: {work['frames']} frames, {work['gpu_s'] / 3600:.1f} h GPU + {work['cpu_s'] / 3600:.1f} h "
          f"CPU on {work.get('card') or 'an unknown card'} at {work.get('quality') or '?'}, {need:.1f} GB per render"
          + (f"; not measured (counted at the mean): {', '.join(work['unknown'])}" if work.get("unknown") else ""))
    if work.get("warning"):
        print(f"   WARNING: {work['warning']}: the hours below are off by the quality's difference")
    fit = [o for o in offers if oh[id(o)] is not None]
    if not fit:
        die(f"no offer's card fits one render (~{need:.1f} GB measured per render): --min-vram {need * 1.15:.0f}")
    keep = [o for o in fit if oh[id(o)] <= 0.8 * max_hours]
    if not keep:
        die(f"every offer needs more than 80 % of --max-hours {max_hours:g} (fastest ~{min(oh[id(o)] for o in fit):.1f} h)"
            ": more cards (--gpus N), a faster --quality, or a higher --max-hours")
    if len(keep) < len(offers):
        print(f"== {len(offers) - len(keep)} offer(s) dropped: a render does not fit the card, or the run would pass "
              f"80 % of --max-hours {max_hours:g}")
    return keep, (lambda o: 1.0 / max(1e-6, oh[id(o)])), 1.0


def profile_offers(profile, offers, hours, max_hours):
    """Offers fast enough for a profile: work speed at least its min_speed and the run's hours on it within 80 % of
    the machine's time cap. Returns (kept, speed function, a one-line summary per card)."""
    sp = {id(o): work_speed(profile, o) for o in offers}
    keep = [o for o in offers if sp[id(o)] >= PROFILES[profile]["min_speed"]
            and hours / max(sp[id(o)], 1e-6) <= 0.8 * max_hours]
    cards = {}
    for o in keep:
        cards.setdefault(o.get("gpu_name"), (sp[id(o)], gpu_speed(o)))
    line = ", ".join(f"{n} x{v:.2f} (gpu {g:.2f} {src})" for n, (v, (g, src)) in
                     sorted(cards.items(), key=lambda x: -x[1][0]))
    return keep, (lambda o: sp[id(o)]), line


def _ts(x):
    """ISO time (or epoch seconds) -> epoch seconds; None when absent."""
    if x in (None, ""):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    return datetime.datetime.fromisoformat(str(x).replace("Z", "+00:00")).timestamp()


def bill(rec, status=None, now=None, finished=False):
    """Estimated cost of a run from its rental record and its heartbeat: {hours, compute, bandwidth, storage, total}.
    Ends at the machine's own end time, else the time it was destroyed, else (finished: the run is DONE / FAILED or
    its machine is gone) its last heartbeat, else now (still running). 2026-12-08: the guard slept with the laptop,
    the last heartbeat had no end time, and status billed a 1.7 h run until the next morning ($11.63 for $2.81)."""
    p = rec.get("pricing") or {}
    t0 = _ts(rec.get("rented"))
    if t0 is None or not p:
        return None
    t1 = _ts((status or {}).get("ended")) or _ts(rec.get("ended")) or \
        (_ts((status or {}).get("time")) if finished else None) or (now if now is not None else time.time())
    h = max(0.0, (t1 - t0) / 3600)
    compute = h * float(p.get("price") or 0)
    bandwidth = (float(p.get("down_gb") or 0) * float(p.get("inet_down_cost") or 0)
                 + float(rec.get("out_gb", p.get("up_gb") or 0)) * float(p.get("inet_up_cost") or 0))
    storage = float(p.get("disk") or 0) * float(p.get("storage_cost") or 0) * h / (30 * 24)
    return {"hours": round(h, 3), "compute": round(compute, 3), "bandwidth": round(bandwidth, 3),
            "storage": round(storage, 3), "total": round(compute + bandwidth + storage, 2)}


PULL_ERROR = re.compile(r"retrying|error|denied|unauthori[sz]ed|not found|manifest unknown|no space|failed|"
                        r"time[d ]*out|toomanyrequests", re.I)


PULL_STALL_MIN = 15   # a boot past boot_min is still alive while the provider's pull message changes this often
PULL_MAX_MIN = 90     # ... but never past this (a pull that slow belongs to a host too slow to keep)


def watch_decision(rec, status, finished, state, now, boot_min=15, stale_min=5, msg="", err_since=None,
                   grace_min=3, moved=None):
    """(action, reason, host_fault) for one run. action: "destroy", "gone" (nothing left to watch), "error" (something
    is wrong: destroyed once it has lasted grace_min; the caller passes err_since, when it was first seen) or "wait".
    state: the machine's state ("running", "loading", "created", "stopped", "exited", "offline"...) or None if gone;
    msg: the provider's status message (Vast: the image pull's progress or error). host_fault: the host is to blame
    (its pull, its network, it went away), so later launches skip it. moved: when msg last changed (the pull advancing:
a large image outlasts boot_min while every layer still completes)."""
    if state is None:
        return "gone", "the machine no longer exists", False
    rented = _ts(rec.get("rented")) or now
    age_min = (now - rented) / 60
    if finished:
        return "destroy", f"run {finished} but the machine still exists (self-destroy did not happen)", False
    cap = float(rec.get("max_hours") or 12) + 0.5
    if age_min > cap * 60:
        return "destroy", f"past the time cap ({cap - 0.5:g} h + 30 min)", False
    if state in ("stopped", "paused") and rec.get("bid"):
        return "wait", "paused by the host (interruptible): resumes by itself", False
    err, host = None, True
    if not status and msg and PULL_ERROR.search(msg):
        err = f"the image pull fails on this host ({msg.strip()[:120]})"
    elif state == "offline":
        err = "the host went offline"
    elif state in ("exited", "stopped", "paused"):
        err, host = f"the machine is {state} but the run did not finish", not status
    elif not status and rec.get("bid") and state == "created" and msg and re.search(r"loaded|downloaded", msg, re.I) \
            and age_min > boot_min:
        # 2026-12-04: a bid machine with its image loaded stayed "created" 25 min: outbid, never scheduled. Not the
        # host's fault; relaunch (a higher --bid-margin, or --on-demand)
        err, host = (f"the bid machine never started {age_min:.0f} min after renting, its image loaded (outbid?): "
                     f"relaunch with a higher --bid-margin or --on-demand"), False
    elif not status:
        still = (now - moved) / 60 if moved is not None and msg else None
        if age_min > boot_min and still is not None and still <= PULL_STALL_MIN and age_min <= PULL_MAX_MIN:
            pass                                                 # slow, but the pull advances
        elif age_min > boot_min:
            err = f"no heartbeat {age_min:.0f} min after renting (the boot never started: image pull, host?)"
            if still is not None:
                err += f"; pull message unchanged for {still:.0f} min"
    else:
        beat_min = (now - (_ts(status.get("time")) or rented)) / 60
        if beat_min > stale_min:
            err = f"heartbeat stopped {beat_min:.0f} min ago (machine {state})"
    if err:
        t = now if err_since is None else err_since
        if now - t >= grace_min * 60:
            return "destroy", err + (f" for {(now - t) / 60:.0f} min" if grace_min else ""), host
        return "error", f"{err}: destroyed in {grace_min - (now - t) / 60:.0f} min unless it clears", host
    if not status:
        return "wait", "starting" + (f" ({msg.strip()[:80]})" if msg else ""), False
    return "wait", f"{status.get('phase')}, {status.get('frames')} frame(s)" + \
        (f"; budget: {status['budget']}" if status.get("budget") else ""), False


def run_id(name, mode, now=None):
    now = now or datetime.datetime.now(datetime.timezone.utc)
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "job"
    return f"{slug}-{mode}-{now:%Y%m%d-%H%M%S}"


def env_arg(env):
    """Vast's --env string ('-e K=V ...'). Values must not need shell quoting (keys and ids never do)."""
    parts = []
    for k, v in env.items():
        if not re.match(r"^[A-Z_][A-Z0-9_]*$", k) or not re.match(r"^[A-Za-z0-9._:/@+=,-]*$", str(v)):
            raise ValueError(f"env {k}: value not safe to pass to the instance")
        parts.append(f"-e {k}={v}")
    return " ".join(parts)


def _commit_tree(state):
    """The content tree of a repo_state's commit (a prebuilt build made on the same files matches it)."""
    import assets as _assets
    return _assets.commit_tree(state["top"], state["commit"]) if state.get("top") and state.get("commit") else ""


def prebuilt_plan(m, out_dir, engine, project, job_args, trees=None, draft=False):
    """(storage path parts under runs/<run>/out, [files]) for a laptop build reviewed by a run (--prebuilt), or die
    with every reason it cannot stand in for the machine's own build (scripts/assets.py prebuilt_problems)."""
    import assets as _assets
    p = os.path.join(out_dir, "BUILD.json")
    stamp = json.load(open(p)) if os.path.exists(p) else None
    only = None
    if "--only" in job_args and job_args.index("--only") + 1 < len(job_args):
        only = sorted(job_args[job_args.index("--only") + 1].split(","))
    probs = _assets.prebuilt_problems(stamp, engine, project, only, trees, draft)
    if draft and stamp:
        for d in _assets.prebuilt_drift(stamp, engine, project, trees) or ["(none: it is the commits' build)"]:
            print(f"   DRAFT review, build drift: {d}")
    files = [os.path.join(out_dir, f) for f in _assets.PREBUILT_FILES]
    probs += [f"missing: {f}" for f in files if not os.path.exists(f)]
    rel = m.get("out", os.path.join("out", m.get("name", "job")))
    if os.path.isabs(rel):
        probs.append(f'the manifest\'s "out" is absolute ({rel}): a run writes under its own output root')
    if probs:
        die("--prebuilt " + out_dir + ":\n  " + "\n  ".join(probs))
    return [*os.path.normpath(rel).split(os.sep), "assets"], files


def upload_prebuilt(st, run, plan, out_dir, dry=False):
    """Put the laptop build (`plan`: prebuilt_plan) where the machine's job.py --assets --prebuilt finds it
    (runs/<run>/out/<out>/assets, pulled before the job starts). Uploaded before anything is rented: the machine
    only renders. Returns the stamp."""
    parts, files = plan
    mb = sum(os.path.getsize(f) for f in files) / 1e6
    print(f"== prebuilt: {out_dir} ({mb:.0f} MB) -> runs/{run}/out/{'/'.join(parts)}" + (" (dry run)" if dry else ""))
    if not dry:
        for f in files:
            st.run("copyto", f, st.path("runs", run, "out", *parts, os.path.basename(f)))
    return json.load(open(os.path.join(out_dir, "BUILD.json")))


def local_seed(path, job_path):
    """A local --seed folder -> its place under the machine's output root (runs/<run>/out mirrors the job's local
    tree: WORLDKIT_OUT_ROOT, else the job.json folder), or die when it is not inside that tree. 2026-12-08: a fetched
    final's storage is purged, so an upscale of its frames had no run to seed from; the frames were on the laptop."""
    root = os.path.abspath(os.environ.get("WORLDKIT_OUT_ROOT") or os.path.dirname(os.path.abspath(job_path)))
    rel = os.path.relpath(os.path.abspath(path), root)
    if rel == "." or rel.startswith(".."):
        die(f"--seed {path}: a local seed is a folder inside the job's output tree ({root}/<out>/<mode>...), so the "
            "machine finds it where the job writes")
    return rel.replace(os.sep, "/")


def seed_outputs(st, run, seeds, dry=False, job_path=None, frames=None):
    """Copy earlier outputs into this run's (in order: a later seed wins for the same file), so its machine starts
    with them: job.py skips frames on disk, and --after-only works on them. A seed is an earlier run (copied
    storage-side) or a local folder of the job's output tree, e.g. out/<name>/final of a fetched run (uploaded to the
    same place under the run's outputs). frames "A-B": a local seed's frame images in that range only (the machine
    downloads what the run reads: an upscale bench needs one window, not the whole film). Returns the seeds."""
    plan = []
    for sd in seeds:
        if os.path.isdir(sd):
            job_path or die(f"--seed {sd}: a local seed needs the job (not with --resume)")
            rel = local_seed(sd, job_path)
            files = seed_files(sd, frames) if frames else None
            plan.append((sd, os.path.abspath(sd), st.path("runs", run, "out", rel),
                         f"{sd} -> runs/{run}/out/{rel}" + (f" ({len(files)} files, frames {frames})" if files else ""),
                         files))
            continue
        if frames:
            die(f"--seed-frames applies to local seed folders, not to run {sd}")
        if not st.exists("runs", sd, "run.json"):
            die(f"--seed {sd}: no such run in storage (nor a local folder; a fetched run's storage is purged: seed "
                "its local output folder instead)")
        if not st.exists("runs", sd, "out"):
            die(f"--seed {sd}: that run has no outputs")
        plan.append((sd, st.path("runs", sd, "out"), st.path("runs", run, "out"), f"runs/{sd}/out -> runs/{run}/out",
                     None))
    seeded = []                     # runs/<run>/seeded.txt: the machine leaves these out of its results archive
    for sd, src, dst, what, files in plan:
        print(f"== seed: {what}" + (" (dry run)" if dry else ""))
        if dry:
            continue
        if os.path.isdir(sd):
            rel = local_seed(sd, job_path)
            seeded += [f"{rel}/{f}" for f in (files or seed_files(sd))]
        else:
            seeded += [x for x in st._read("lsf", "-R", "--files-only", "runs", sd, "out").splitlines() if x]
        if files is None:
            st.copy(src, dst)
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
            fh.write("\n".join(files) + "\n")
        try:
            st.copy(src, dst, extra=["--files-from", fh.name])
        finally:
            os.unlink(fh.name)
    if seeded and not dry:
        st.put_text("".join(x + "\n" for x in sorted(set(seeded))), "runs", run, "seeded.txt")
    return list(seeds)


def boot_cmd():
    """The container's command (bash -c): fetch this run's boot script from storage and become it, in the
    foreground as PID 1 (the container lives as long as the boot script, and a stop's SIGTERM reaches its trap).
    The storage remote, WK_RUN and WK_BUCKET come in the environment."""
    return ('B="${WK_BOOT:-/root/wk_boot.sh}"; rclone copyto "wk:$WK_BUCKET/runs/$WK_RUN/boot.sh" "$B" '
            '&& exec bash "$B"')


def git(repo, *args, check=True):
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        die(f"git {' '.join(args)} in {repo}: {r.stderr.strip()}")
    return r.stdout.strip()


def bundle_at(top, branch, commit, out):
    """A git bundle of `branch` pinned at `commit` (the commit recorded at launch), whatever the branch points to by
    now: a commit made while a launch uploads (2026-12-06: the machine cloned the newer head, refused it and the run
    failed) never changes what runs. A throw-away bare repo borrows the checkout's objects (alternates: no copy)."""
    common = git(top, "rev-parse", "--path-format=absolute", "--git-common-dir")
    with tempfile.TemporaryDirectory() as bare:
        subprocess.run(["git", "init", "-q", "--bare", bare], check=True)
        with open(os.path.join(bare, "objects", "info", "alternates"), "w") as fh:
            fh.write(os.path.join(common, "objects") + "\n")
        git(bare, "update-ref", f"refs/heads/{branch}", commit)
        git(bare, "bundle", "create", out, branch)
    return out


def repo_state(path):
    top = git(path if os.path.isdir(path) else os.path.dirname(path), "rev-parse", "--show-toplevel")
    branch = git(top, "rev-parse", "--abbrev-ref", "HEAD")
    if branch == "HEAD":
        die(f"{top}: detached HEAD; check out a branch to launch from")
    dirty = [l for l in git(top, "status", "--porcelain", "--untracked-files=no").splitlines() if l.strip()]
    return {"top": top, "dir": os.path.basename(top), "branch": branch, "commit": git(top, "rev-parse", "HEAD"),
            "dirty": dirty}


def input_plan(job_path, tracked=None):
    """(inputs_root relative to the project checkout, [(source, dest relative to inputs_root)]): the manifest's
    "bundle" items (scripts/make_bundle.py collect) that the project's git checkout does not already carry at the
    same place. `tracked` (set of repo-relative paths) defaults to `git ls-files`."""
    import make_bundle
    m = json.load(open(job_path))
    if not m.get("bundle"):
        return ".", []
    top = git(os.path.dirname(os.path.abspath(job_path)), "rev-parse", "--show-toplevel")
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(job_path)), m["bundle"].get("root", ".")))
    root_rel = os.path.relpath(root, top)
    if root_rel.startswith(".."):
        die(f"bundle root {root} is outside the project checkout {top}")
    if tracked is None:
        tracked = set(git(top, "ls-files").splitlines())
    _out, items, _private = make_bundle.collect(job_path)
    keep = []
    for src, arc in items:
        dest_repo = os.path.normpath(os.path.join(root_rel, arc))
        src_repo = os.path.relpath(os.path.abspath(src), top)
        if src_repo == dest_repo and src_repo in tracked:
            continue                                              # git brings it, at the launched commit
        keep.append((src, arc))
    return root_rel, keep


def stage(items, into):
    """Symlink tree with the destination layout (rclone --copy-links uploads it as files)."""
    for src, arc in items:
        dst = os.path.join(into, arc)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.lexists(dst):
            os.unlink(dst)
        os.symlink(os.path.abspath(src), dst)


def du_gb(paths, exclude=()):
    """GB of files under `paths`, following links (as the upload does), minus the "<dir>/**" patterns of `exclude`
    (relative to each path): the size the machine will download."""
    skip = {e[:-3].strip("/") for e in exclude if e.endswith("/**")}
    n = 0
    for p in paths:
        if os.path.isfile(p):
            n += os.path.getsize(p)
            continue
        for d, dirs, fs in os.walk(p, followlinks=True):
            rel = os.path.relpath(d, p)
            dirs[:] = [x for x in dirs if os.path.normpath(os.path.join(rel, x)) not in skip]
            n += sum(os.path.getsize(os.path.join(d, f)) for f in fs if os.path.isfile(os.path.join(d, f)))
    return n / 1e9


def image_tag(target, registry):
    r = subprocess.run(["bash", os.path.join(REPO, "docker", "build.sh"), target, "--registry", registry,
                        "--print-tag"], capture_output=True, text=True)
    if r.returncode != 0:
        die(f"docker/build.sh --print-tag: {r.stderr.strip()}")
    return r.stdout.strip()


MANIFEST_TYPES = ("application/vnd.oci.image.index.v1+json,application/vnd.oci.image.manifest.v1+json,"
                  "application/vnd.docker.distribution.manifest.list.v2+json,"
                  "application/vnd.docker.distribution.manifest.v2+json")


def _manifest(tag, ref=None, method="GET"):
    """The registry's manifest of tag (or of ref, a digest in tag's repository), fetched without a login."""
    name, _, tref = tag.rpartition(":")
    host, _, repo = name.partition("/")
    tok = json.load(urllib.request.urlopen(f"https://{host}/token?scope=repository:{repo}:pull", timeout=20))
    req = urllib.request.Request(f"https://{host}/v2/{repo}/manifests/{ref or tref}", method=method, headers={
        "Authorization": f"Bearer {tok.get('token', '')}", "Accept": MANIFEST_TYPES})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.status, (json.load(r) if method == "GET" else None)


def image_public(tag):
    """True when the registry serves the image's manifest without a login (what a rented machine does)."""
    try:
        return _manifest(tag, method="HEAD")[0] == 200
    except Exception:
        return False


def image_gb(tag, default=3.6):
    """The image's download in GB (its compressed layers, linux/amd64), or default when the registry does not say."""
    try:
        m = _manifest(tag)[1]
        if "manifests" in m:                                     # an index: the amd64 image in it
            pick = [x for x in m["manifests"] if x.get("platform", {}).get("architecture") == "amd64"
                    and x.get("platform", {}).get("os", "linux") == "linux"]
            m = _manifest(tag, (pick or m["manifests"])[0]["digest"])[1]
        return sum(int(x.get("size", 0)) for x in m.get("layers", [])) / 1e9 or default
    except Exception:
        return default


# ------------------------------------------------------------------ local run records
def _runs_file():
    return os.path.join(STATE, "runs.json")


def load_runs():
    try:
        return json.load(open(_runs_file()))
    except (OSError, ValueError):
        return {}


def save_run(run, rec):
    runs = load_runs()
    runs[run] = {**runs.get(run, {}), **rec}
    os.makedirs(STATE, exist_ok=True)
    with open(_runs_file(), "w") as fh:
        json.dump(runs, fh, indent=1, sort_keys=True)


def _bad_file():
    return os.path.join(STATE, "bad_hosts.json")


def bad_hosts():
    """{machine id or offer id (str): {"reason", "when", "run"}}: hosts a run failed on; launch skips them."""
    try:
        return json.load(open(_bad_file()))
    except (OSError, ValueError):
        return {}


def mark_bad_host(rec, reason, run=""):
    o = rec.get("offer") or {}
    keys = [str(k) for k in (o.get("machine_id") and f"m{o['machine_id']}", o.get("id") and f"o{o['id']}") if k]
    if not keys:
        return []
    b = bad_hosts()
    for k in keys:
        b[k] = {"reason": reason, "when": _now_iso(), "run": run}
    os.makedirs(STATE, exist_ok=True)
    with open(_bad_file(), "w") as fh:
        json.dump(b, fh, indent=1, sort_keys=True)
    return keys


def is_bad(offer, bad):
    return f"m{offer.get('machine_id')}" in bad or f"o{offer.get('id')}" in bad


def last_run():
    runs = load_runs()
    return max(runs, key=lambda r: runs[r].get("created", "")) if runs else None


def write_secret(path, text):
    """Create or replace a key file readable by its owner only (never world-readable, not even briefly)."""
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, text.encode())
    finally:
        os.close(fd)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def r2_text(key_id, secret, endpoint, bucket):
    """The r2 key file, after checking the values look right (a pasted endpoint often carries the bucket name)."""
    key_id, secret, endpoint, bucket = (x.strip() for x in (key_id, secret, endpoint, bucket))
    m = re.match(r"^(https://[a-z0-9]+(?:\.[a-z]+)?\.r2\.cloudflarestorage\.com)(?:/([^/]+))?/?$", endpoint)
    if not m:
        raise ValueError("the endpoint is https://<account id>.r2.cloudflarestorage.com (R2 -> bucket -> Settings -> S3 API)")
    if m.group(2) and not bucket:
        bucket = m.group(2)
    if not re.match(r"^[a-z0-9][a-z0-9-]{1,61}[a-z0-9]$", bucket):
        raise ValueError(f"bucket name {bucket!r}: lowercase letters, digits and dashes")
    # R2 S3 credentials: Access Key ID = 32 hex characters, Secret Access Key = 64 (a SHA-256); a short paste of the
    # secret signs every request wrongly (SignatureDoesNotMatch)
    if not re.fullmatch(r"[0-9a-f]{32}", key_id):
        raise ValueError(f"the Access Key ID has {len(key_id)} characters; an R2 one is 32 (0-9, a-f): copy it again")
    if not re.fullmatch(r"[0-9a-f]{64}", secret):
        raise ValueError(f"the Secret Access Key has {len(secret)} characters; an R2 one is 64 (0-9, a-f): "
                         "copy it again with Cloudflare's copy button")
    return f"R2_ACCESS_KEY_ID={key_id}\nR2_SECRET_ACCESS_KEY={secret}\nR2_ENDPOINT={m.group(1)}\nR2_BUCKET={bucket}\n"


def cmd_keys(a):
    import getpass
    if a.which == "r2":
        path = os.path.join(CONF, "r2")
        try:
            text = r2_text(getpass.getpass("R2 Access Key ID (hidden): "), getpass.getpass("R2 Secret Access Key (hidden): "),
                           input("R2 endpoint (https://<id>.r2.cloudflarestorage.com): "), input("Bucket name: "))
        except ValueError as e:
            die(f"not saved: {e}")
    elif a.which == "mail":
        import cloud_mail
        path = os.path.join(CONF, "mail")
        print("The run-end email is sent by the rented machine itself, through this SMTP account (use an app password\n"
              "or a dedicated sender: the password travels to the machine like the storage keys).")
        port = input("SMTP port [465]: ").strip() or "465"
        conf = {"SMTP_HOST": input("SMTP host (e.g. smtp.gmail.com): ").strip(), "SMTP_PORT": port,
                "SMTP_USER": input("SMTP user (the sending address): ").strip(),
                "SMTP_PASS": getpass.getpass("SMTP password / app password (hidden): ").strip()}
        conf["MAIL_FROM"] = input(f"From address [{conf['SMTP_USER']}]: ").strip() or conf["SMTP_USER"]
        conf["MAIL_TO"] = input("Send to (one or more addresses, comma separated): ").strip()
        try:
            cloud_mail.check(conf)
        except ValueError as e:
            die(f"not saved: {e}")
        text = "".join(f"{k}={v}\n" for k, v in conf.items())
    else:
        path = os.path.join(CONF, "vast_key")
        k = getpass.getpass("Vast.ai API key (hidden): ").strip()
        if not re.match(r"^[A-Za-z0-9]{20,}$", k):
            die("not saved: a Vast API key is a long string of letters and digits (Account -> API Keys)")
        text = k + "\n"
    write_secret(path, text)
    print(f"saved {path} (only you can read it). Next: python3 scripts/cloud.py check")
    return 0


# ------------------------------------------------------------------ commands
def cmd_check(a):
    ok = True

    def line(good, what, hint=""):
        nonlocal ok
        ok &= good
        print(f"  {'ok  ' if good else 'MISS'} {what}" + (f"  -> {hint}" if hint and not good else ""))
    local = os.environ.get("WORLDKIT_CLOUD_STORE_DIR")
    line(bool(local) or os.path.isfile(os.path.join(CONF, "r2")),
         f"storage: folder {local}" if local else "storage keys ~/.config/worldkit/r2", "see docs/gpu.md 'Cloud runs'")
    line(os.path.isfile(os.path.join(CONF, "vast_key")), "Vast.ai key ~/.config/worldkit/vast_key",
         "Vast console: Account -> API Keys")
    mail = os.path.join(CONF, "mail")
    print(f"  {'ok  ' if os.path.isfile(mail) else '--  '} run-end email {mail}"
          + (f" (the machine emails {mail_to(mail)})" if os.path.isfile(mail) else
             "  (optional: python3 scripts/cloud.py keys mail)"))
    if os.path.isfile(mail):
        import cloud_mail
        try:
            cloud_mail.check(cloud_mail.parse(open(mail).read()))
        except ValueError as e:
            line(False, f"mail settings: {e}", "python3 scripts/cloud.py keys mail")
    rc = next((c for c in (os.path.join(tools_dir(), "rclone", "rclone"), shutil.which("rclone")) if c and os.path.isfile(c)), None)
    line(bool(rc), "rclone", "bash scripts/cloud_setup.sh")
    from worldkit import toolenv
    line(bool(toolenv.python("vastai") or shutil.which("vastai")), "vastai CLI", "bash scripts/cloud_setup.sh")
    if rc and (local or os.path.isfile(os.path.join(CONF, "r2"))):
        st = Store(store_conf())
        r = st.run("lsf", st.path(), "--max-depth", "1", capture=True, check=False)
        line(r.returncode == 0, f"bucket {st.bucket} readable", (r.stderr.strip().splitlines() or ["?"])[-1])
        if r.returncode == 0:                                     # a read-only token lists fine and fails every run
            probe = st.path("_check", f"probe-{os.getpid()}.txt")
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
                fh.write("ok\n")
            w = st.run("copyto", fh.name, probe, "--retries", "1", capture=True, check=False)
            os.unlink(fh.name)
            line(w.returncode == 0, f"bucket {st.bucket} writable",
                 "the token is read-only: it needs Object Read & Write on this bucket" if "AccessDenied" in w.stderr
                 else (w.stderr.strip().splitlines() or ["?"])[-1])
            if w.returncode == 0:
                d = st.run("deletefile", probe, "--retries", "1", capture=True, check=False)
                line(d.returncode == 0, f"bucket {st.bucket} deletable (fetch cleans finished runs)",
                     "the token cannot delete: it needs Object Read & Write")
    reg = a.registry or os.environ.get("WORLDKIT_REGISTRY")
    if reg:
        for t in ("render", "gen3d", "ai"):
            tag = image_tag(t, reg)
            pub = image_public(tag)
            print(f"  {'ok  ' if pub else '--  '} image {tag}" + ("" if pub else
                  f"  (not on the registry: docker/build.sh {t} --registry {reg} --push)"))
    else:
        line(False, "registry", "--registry ghcr.io/<user> or WORLDKIT_REGISTRY")
    print("ready" if ok else "not ready: fix the MISS lines")
    return 0 if ok else 1


def do_sync(st, job_path, data_exclude, dry=False):
    from worldkit import config
    extra = ["--dry-run"] if dry else []
    print(f"== engine data {config.DATA} -> {st.path(DATA_PREFIX)} (excluded: {', '.join(data_exclude) or 'none'})")
    # --copy-links: data folders are often links to a shared copy (mocap/cmu -> the reels' assets); upload the content
    st.copy(config.DATA, st.path(DATA_PREFIX), excludes=SYNC_EXCLUDE + list(data_exclude),
            extra=["--copy-links", *extra])
    if job_path:
        m = json.load(open(job_path))
        root_rel, items = input_plan(job_path)
        dest = st.path("projects", m["name"], "inputs")
        print(f"== {len(items)} input file(s) of {m['name']} (not in git) -> {dest}")
        if items:
            with tempfile.TemporaryDirectory() as tmp:
                stage(items, tmp)
                st.copy(tmp, dest, excludes=SYNC_EXCLUDE, extra=["--copy-links", *extra])
        return root_rel, items
    return ".", []


def cmd_sync(a):
    st = Store(store_conf())
    do_sync(st, a.job, a.data_exclude if a.data_exclude is not None else DEFAULT_DATA_EXCLUDE, dry=a.dry_run)
    return 0


ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]*$")
ENV_RESERVED = ("WK_", "RCLONE_", "CONTAINER_", "VAST_", "PATH", "HOME")


def job_env(pairs):
    """--env K=V values -> {K: V}; refuses names the boot script or the provider own (WK_*, RCLONE_*, ...)."""
    out = {}
    for p in pairs or ():
        k, sep, v = p.partition("=")
        if not sep or not ENV_NAME.match(k):
            die(f"--env {p!r}: NAME=value with an upper-case name")
        if k.startswith(ENV_RESERVED):
            die(f"--env {k}: reserved for the boot script or the provider")
        out[k] = v
    return out


def default_target(m, mode, job_args=()):
    """The image for a launch without --target. A final whose "after" step is the realism pass runs on the ai image
    (it holds Blender too: docker/Dockerfile ai FROM gen3d FROM render): one machine renders then redraws, instead of
    a render machine and an ai machine that boots, pulls and gets the frames again (2026-12-04: ~$0.25 of overhead a
    machine). --no-after (render now, realism elsewhere) keeps the small render image."""
    after = "realism.py" in str(m.get("after") or "")
    if mode == "final" and after and "--no-after" not in job_args:
        print("   target  ai (default): this final's after step is the realism pass, on the same machine")
        return "ai"
    return "render"


def skip_tasks(m, job_path, job_args=()):
    """["--skip-task", id, ...] for the manifest's gpu_tasks whose "creates" outputs are already in the local
    project (fetched from an earlier run): the machine does not have them, and would make them again (2026-12-04:
    the 3D-model task ran on two realism machines). Not when the job already names it."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import job as jobmod
    named = {job_args[i + 1] for i, x in enumerate(job_args[:-1]) if x == "--skip-task"}
    out = []
    for i, t in enumerate(m.get("gpu_tasks") or []):
        tid = t.get("id") or f"task{i + 1}"
        if tid not in named and jobmod.task_outputs_ready(t, os.path.dirname(job_path)):
            print(f"   GPU task {tid}: its outputs are in the project already: --skip-task {tid}")
            out += ["--skip-task", tid]
    return out


def cmd_launch(a):
    conf = store_conf()
    st = Store(conf)
    docker = a.provider == "docker"
    vast = None if docker else Vast(vast_key())
    reg = a.registry or os.environ.get("WORLDKIT_REGISTRY") or ("" if a.image else
                                                                die("--registry ghcr.io/<user> or WORLDKIT_REGISTRY"))
    if a.resume and a.seed:
        die("--seed starts a new run from earlier outputs: not with --resume (which continues its own)")
    if a.resume:
        run = a.resume
        spec = json.loads(st.cat("runs", run, "run.json") or "null") or die(f"no run {run} in storage")
        if st.exists("runs", run, "DONE"):
            die(f"{run} already finished: python3 scripts/cloud.py fetch {run}")
        image, job_local = spec["image"], load_runs().get(run, {}).get("job")
        down_gb = spec.get("down_gb", 5.0)
        mode = spec.get("mode") or "preview"          # (unset here, bid_machine below raised on every resume)
    else:
        if not a.job:
            die("launch needs JOB.json (or --resume RUN)")
        job_path = os.path.abspath(a.job)
        m = json.load(open(job_path))
        eng, proj = repo_state(REPO), repo_state(job_path)
        for r in (eng, proj):
            if r["dirty"] and not a.allow_dirty:
                die(f"{r['top']} has {len(r['dirty'])} uncommitted change(s) (they would not be in the run):\n    "
                    + "\n    ".join(r["dirty"][:10]) + "\n  commit them, or --allow-dirty to run the last commit")
        if eng["dir"] == proj["dir"]:
            proj = {**proj, "dir": proj["dir"] + "-project"}
        mode = "look" if a.look else "final" if a.final else "probe" if a.probe else \
            "assets" if a.assets else "preview"
        if a.prebuilt and mode != "assets":
            die("--prebuilt reviews a laptop build: only with --assets")
        if a.draft and not a.prebuilt:
            die("--draft relaxes --prebuilt's commit check: only with --prebuilt")
        if mode == "final" and any(e.split("=", 1)[0] == "WORLDKIT_ASSET_VERSIONS" and not e.endswith("=approved")
                                   for e in a.env):
            die("WORLDKIT_ASSET_VERSIONS=latest shows unapproved assets: previews only, never a final")
        pre = prebuilt_plan(m, os.path.abspath(a.prebuilt), eng["commit"], proj["commit"], a.job_args,
                            {s: _commit_tree(r) for s, r in (("engine", eng), ("project", proj))}, a.draft) \
            if a.prebuilt else None                         # refused before anything is uploaded or rented
        run = run_id(m["name"], mode)
        job_args = MODES[mode] + ["--pack"] + a.job_args + skip_tasks(m, job_path, a.job_args)
        a.target = a.target or default_target(m, mode, a.job_args)
        image = a.image or image_tag(a.target, reg)
        if not docker and not image_public(image):
            die(f"image {image} is not public on the registry: docker/build.sh {a.target} --registry {reg} --push, "
                "then make the package public")
        print(f"== run {run}: {os.path.relpath(job_path)} {' '.join(job_args)}")
        print(f"   engine  {eng['commit'][:12]} on {eng['branch']}   project {proj['commit'][:12]} on {proj['branch']}")
        img_gb = image_gb(image)
        print(f"   image   {image} ({img_gb:.1f} GB to download)")
        root_rel, items = (input_plan(job_path) if a.no_sync else
                           do_sync(st, job_path, a.data_exclude if a.data_exclude is not None else DEFAULT_DATA_EXCLUDE,
                                   dry=a.dry_run))
        from worldkit import config
        excl = a.data_exclude if a.data_exclude is not None else DEFAULT_DATA_EXCLUDE
        # the machine pulls only what this run reads (data_plan): no data or inputs for an after step or a laptop
        # build, the units the local builds recorded for a build run, everything only when nothing tells
        plan, needs_inputs, why = data_plan(m, job_path, mode, job_args + (["--prebuilt"] if a.prebuilt else []),
                                            job_env(a.env))
        data_gb = du_gb([config.DATA], excl) if plan is None else du_gb([os.path.join(config.DATA, u) for u in plan])
        in_gb = du_gb([s for s, _ in items]) if needs_inputs else 0.0
        seed_gb = sum(seed_size_gb(sd, a.seed_frames) for sd in (a.seed or []) if os.path.isdir(sd))
        print(f"   pulls   data {'everything' if plan is None else f'{len(plan)} unit(s)'} ({data_gb:.1f} GB: {why}), "
              f"inputs {'yes' if needs_inputs else 'no'} ({in_gb:.1f} GB)"
              + (f", local seeds {seed_gb:.1f} GB" if seed_gb else ""))
        models, mwhy = model_plan(m, job_path, mode, job_args, job_env(a.env)) if a.target == "ai" else ([], "")
        if a.target == "ai":
            print(f"   models  {'the whole cache' if models is None else ', '.join(models) or 'none'} ({mwhy})")
        down_gb = img_gb + data_gb + in_gb + seed_gb
        spec = {"run": run, "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "image": image, "mode": mode, "job": os.path.relpath(job_path, proj["top"]), "job_args": job_args,
                "engine": {k: eng[k] for k in ("dir", "branch", "commit")},
                "project": {k: proj[k] for k in ("dir", "branch", "commit")},
                "data_prefix": DATA_PREFIX, "inputs_prefix": f"projects/{m['name']}/inputs", "inputs_root": root_rel,
                "max_hours": a.max_hours, "down_gb": round(down_gb, 2), "inputs": needs_inputs}
        if plan is not None:
            spec["data"] = plan                     # cloud_boot.sh pulls these units only (absent: everything)
        if models is not None:
            spec["models"] = models                 # model cache files to pull (absent: the whole cache)
        env = job_env(a.env)
        if env:
            spec["env"] = env
            print(f"   env     {' '.join(f'{k}={v}' for k, v in env.items())}")
        budget = a.budget if a.budget is not None else m.get("budget", DEFAULT_BUDGET)
        if budget:
            spec["budget"] = float(budget)
            print(f"   budget  ${float(budget):g}: the machine warns by email at 80 % and 100 % of the projected cost "
                  f"(scripts/budget.py; the run is not stopped)")
        job_local = job_path
        if not a.dry_run:
            with tempfile.TemporaryDirectory() as tmp:
                for side, r in (("engine", eng), ("project", proj)):
                    bundle_at(r["top"], r["branch"], r["commit"], os.path.join(tmp, f"{side}.bundle"))
                st.run("copy", tmp, st.path("runs", run, "code"))
                with open(os.path.join(tmp, "boot.sh"), "w") as fh:     # the committed boot script, not the worktree
                    fh.write(git(REPO, "show", f"{eng['commit']}:scripts/cloud_boot.sh") + "\n")
                st.run("copyto", os.path.join(tmp, "boot.sh"), st.path("runs", run, "boot.sh"))
                with open(os.path.join(tmp, "mail.py"), "w") as fh:     # the machine's run-end email sender
                    fh.write(git(REPO, "show", f"{eng['commit']}:scripts/cloud_mail.py") + "\n")
                st.run("copyto", os.path.join(tmp, "mail.py"), st.path("runs", run, "mail.py"))
        if a.prebuilt:
            job_args += ["--prebuilt"] + (["--draft"] if a.draft else [])
            spec["job_args"] = job_args
            spec["prebuilt"] = upload_prebuilt(st, run, pre, a.prebuilt, a.dry_run)
        if a.seed:
            spec["seeds"] = seed_outputs(st, run, a.seed, a.dry_run, job_path, a.seed_frames)
        if not a.dry_run:
            st.put_text(json.dumps(spec, indent=1), "runs", run, "run.json")

    env = {**rclone_env(conf), "WK_RUN": run, "WK_BUCKET": conf["R2_BUCKET"]}
    if a.keep:
        env["WK_KEEP"] = "1"
    mail = mail_env()
    env.update(mail)
    print("== run-end email: " + ("sent by the machine to " + mail_to() if mail else
                                  "none (python3 scripts/cloud.py keys mail to get one)"))
    if docker:
        return launch_docker(a, run, spec, image, env, conf, job_local)
    if a.disk is None:     # the ai image is 47 GB unpacked, its models ~40 GB more (model cache): 120; else 80
        a.disk = 120.0 if ":ai-" in image else 80.0
    hours = a.hours or 1.0
    # what the run needs from a machine depends on its work (PROFILES): the minimums come from it unless given,
    # and every card type able to do it competes on $ for the whole run (its speed for that work, table-based)
    profile = a.profile or profile_of(mode, a.target, image)
    pr = PROFILES.get(profile, PROFILES["render"])
    min_vram = a.min_vram if a.min_vram is not None else (None if profile == "ai" else pr["min_vram"])
    min_ram = a.min_ram if a.min_ram is not None else pr["min_ram"]
    min_cpus = a.min_cpus if a.min_cpus is not None else pr["min_cpus"]
    gpu = a.gpu if a.gpu is not None else ("RTX_4090" if profile == "ai" else None)     # ai: as before (14B on a 4090)
    query = vast_query(gpu, min_vram, a.disk, a.datacenter, a.query or "", min_ram=min_ram, min_cpus=min_cpus,
                       gpus=a.gpus)
    a.interruptible = bid_machine(mode, a.interruptible)
    offers = vast.offers(query, a.interruptible) or []
    if not offers:
        die(f"no offer matches: {query}")
    if profile != "ai":
        n0 = len(offers)
        offers, work, cards = profile_offers(profile, offers, hours, a.max_hours)
        if not offers:
            die(f"no offer fast enough for {profile} work within --max-hours {a.max_hours:g} ({n0} matched {query})")
        print(f"== {profile} work: {len(offers)}/{n0} offers fast enough; speed per card (x the 4090 + desktop CPU "
              f"reference, by GPU {pr['gpu']:.0%} / CPU {pr['cpu']:.0%} of the time): {cards}")
    bad = bad_hosts()
    skipped = [o for o in offers if is_bad(o, bad)]
    offers = [o for o in offers if not is_bad(o, bad)] or die(f"every matching offer is a host that failed before "
                                                              f"({_bad_file()})")
    if skipped:
        print(f"== {len(skipped)} offer(s) skipped: hosts that failed a run before ({_bad_file()})")
    # the ai image runs the realism pass: with several card types allowed, the cheapest per chunk wins
    if profile == "ai":
        speed = realism_ranker(st, offers) if len({o.get("gpu_name") for o in offers}) > 1 else None
    else:
        speed = work
    # a render run measured before (probe, earlier final or preview): hours per offer from its measured seconds and
    # memory per render, so the ranking, the time cap check and the printed cost are this run's, not 1 h guesses
    measured = launch_work(m, job_local, mode, job_args) if (profile == "render" and a.hours is None
                                                              and not a.resume) else None
    if measured:
        offers, speed, hours = measured_offers(measured, offers, a.max_hours)
    ranked = rank(offers, hours, down_gb, a.up_gb, a.disk, a.interruptible, speed)
    print(f"== offers for: {query}   (" + ("hours from the measured work" if measured else
                                         f"estimate for {hours:g} h on the reference machine / the offer's speed")
          + f", {down_gb:.1f} GB in, {a.up_gb:g} GB out)")
    print("   id          gpu              $/h     est h  est $   rel    down Mb/s  $/GB in  cpu                       where")
    for o in ranked[:8]:
        sp_ = speed(o) if speed else 1.0
        print(f"   {o.get('id'):<11} {str(o.get('gpu_name'))[:16]:<16} {float(o.get('dph_total') or 0):<7.3f} "
              f"{hours / max(0.05, sp_):<6.2f} "
              f"{estimate(o, hours / max(0.05, sp_), down_gb, a.up_gb, a.disk, a.interruptible):<7.2f} "
              f"{float(o.get('reliability2') or o.get('reliability') or 0):<6.3f} {float(o.get('inet_down') or 0):<10.0f} "
              f"{float(o.get('inet_down_cost') or 0):<8.4f} {str(o.get('cpu_name') or '').strip()[:25]:<25} "
              f"{o.get('geolocation', '')}")
    best = ranked[0]
    if measured:
        h_best, k_best = offer_hours(measured, best)
        print(f"== this run: ~{h_best:.1f} h of rendering on {int(best.get('num_gpus') or 1)} x {best.get('gpu_name')} "
              f"({k_best:g} render(s) per card), ~${estimate(best, h_best, down_gb, a.up_gb, a.disk, a.interruptible):.2f}"
              f" + boot and build")
    bid = None
    if a.interruptible:
        bid = round(float(best.get("min_bid") or best.get("dph_total") or 0) * (1 + a.bid_margin), 4)
    print(f"== rent {best.get('id')} ({best.get('gpu_name')}, {'bid $%.3f/h, interruptible' % bid if bid else '$%.3f/h' % float(best.get('dph_total') or 0)}), "
          f"{a.disk:g} GB disk, at most {a.max_hours:g} h")
    if a.dry_run:
        print("dry run: nothing uploaded, nothing rented")
        return 0
    if not a.yes and input("   rent it? [y/N] ").strip().lower() not in ("y", "yes"):
        print("not rented (the run's code and spec stay in storage: launch --resume " + run + ")")
        return 1
    res = None
    for k, best in enumerate(ranked[:RENT_TRIES]):         # offers vanish between listing and renting (410)
        if k:
            bid = round(float(best.get("min_bid") or best.get("dph_total") or 0) * (1 + a.bid_margin), 4) \
                if a.interruptible else None
            print(f"== offer gone; rent {best.get('id')} ({best.get('gpu_name')}, "
                  f"{'bid $%.3f/h' % bid if bid else '$%.3f/h' % float(best.get('dph_total') or 0)}) instead")
        env["WK_PRICE"] = f"{bid or float(best.get('dph_total') or 0):.4f}"      # the email's compute cost line
        try:
            res = vast.create(best["id"], image, a.disk, env_arg(env), boot_cmd(), run, bid)
            break
        except (CloudError, SystemExit) as e:
            if "no_such_ask" not in str(e) and "no longer available" not in str(e):
                raise
    if res is None:
        die(f"the {RENT_TRIES} best offers were all gone: launch again (--resume {run})", 1)
    iid = res.get("new_contract") if isinstance(res, dict) else None
    if not iid:
        die(f"Vast did not create the instance: {res}", 1)
    save_run(run, {"provider": "vast", "instance": iid, "job": job_local, "image": image, "created": spec.get("created"),
                   "rented": _now_iso(), "max_hours": a.max_hours, "ended": None, "bill": None,
                   "offer": {k: best.get(k) for k in ("id", "machine_id", "host_id", "gpu_name", "dph_total",
                                                      "geolocation")}, "bid": bid,
                   "pricing": {"price": bid or float(best.get("dph_total") or 0), "down_gb": round(down_gb, 2),
                               "up_gb": a.up_gb, "disk": a.disk, "inet_down_cost": best.get("inet_down_cost"),
                               "inet_up_cost": best.get("inet_up_cost"), "storage_cost": best.get("storage_cost")}})
    print(f"== instance {iid} starting. Follow it:  python3 scripts/cloud.py status {run}")
    if not a.no_watch:
        spawn_watch(run)
    return 0


def _now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def spawn_watch(run):
    """The guard in the background, detached from this terminal (survives closing it, not a reboot)."""
    os.makedirs(STATE, exist_ok=True)
    log = open(os.path.join(STATE, f"watch-{run}.log"), "a")
    subprocess.Popen([sys.executable, os.path.abspath(__file__), "watch", run], stdout=log, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, start_new_session=True)
    print(f"== guard watching it in the background (log: {os.path.join(STATE, f'watch-{run}.log')})")


def launch_docker(a, run, spec, image, env, conf, job_local):
    """The boot in a local container: same image, same storage layout; the boot runs in the foreground of the
    container running boot_cmd() like a Vast instance, which is removed when it ends."""
    name = "wk-" + run
    cmd = ["docker", "run", "-d", "--rm", "--name", name]
    if shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0:
        cmd += ["--gpus", "all"]
    if conf.get("LOCAL_DIR"):
        cmd += ["-v", f"{conf['LOCAL_DIR']}:{conf['LOCAL_DIR']}"]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    cmd += [image, "bash", "-c", boot_cmd()]
    print(f"== docker run {image} as {name}" + (" (dry run)" if a.dry_run else ""))
    if a.dry_run:
        return 0
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        die(f"docker run failed: {r.stderr.strip()[-400:]}", 1)
    save_run(run, {"provider": "docker", "instance": name, "job": job_local, "image": image,
                   "created": spec.get("created"), "rented": _now_iso(), "max_hours": a.max_hours, "ended": None})
    print(f"== container {name} started. Follow it:  python3 scripts/cloud.py status {run}")
    if not a.no_watch:
        spawn_watch(run)
    return 0


def _docker_state(name):
    r = subprocess.run(["docker", "inspect", "-f", "{{.State.Status}}", name], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def _destroy(rec):
    if rec.get("provider") == "docker":
        subprocess.run(["docker", "rm", "-f", rec["instance"]], capture_output=True)
    else:
        Vast(vast_key()).destroy(rec["instance"])


def vast_machine_state(inst):
    """The state the guard reads from a Vast instance record. A bid machine the host takes back (outbid) reads
    actual_status "exited" with intended_status "stopped" (2026-12-07: the loop_room final, outbid 2 min after
    renting, was taken for a crashed run and destroyed): that is "paused", it resumes when the bid wins again. A
    container that ends by itself keeps intended_status "running"; we never stop our machines (we destroy them)."""
    st = inst.get("actual_status") or inst.get("cur_state") or "unknown"
    if st != "running" and "stopped" in (inst.get("intended_status"), inst.get("cur_state")):
        return "paused"
    return st


def machine_state(rec):
    """(state, status message) of the machine; state None when it no longer exists."""
    if rec.get("provider") == "docker":
        st = _docker_state(rec["instance"])
        return (None if st in (None, "removing", "dead") else st), ""
    inst = _vast_state(Vast(vast_key()), rec["instance"])                  # CloudError when Vast is unreachable
    if inst is None:
        return None, ""
    return vast_machine_state(inst), inst.get("status_msg") or ""


def machine_gone(rec):
    """True when the run's machine no longer exists (or it never had one); False when it does or Vast cannot say."""
    if not rec.get("instance"):
        return True
    try:
        return machine_state(rec)[0] is None
    except CloudError:
        return False


def vast_state_in(instances, iid):
    """State of instance `iid` in a successful `show instances` answer; None = not on the account any more."""
    for i in instances or []:
        if str(i.get("id")) == str(iid):
            return vast_machine_state(i)
    return None


def _bill_text(b):
    return f"bill ~${b['total']:.2f}" if b else "no bill (local run)"


def conclude(run, st, reason=None):
    """Record the end of a run's machine and its bill (once)."""
    rec = load_runs().get(run, {})
    status = json.loads(st.cat("runs", run, "status.json") or "null")
    # the machine's own end, else its last heartbeat (a laptop offline for hours then found the machine gone: "now"
    # billed 3.35 h for a 22-minute run, 2026-12-05), else now
    upd = {"ended": rec.get("ended") or (status or {}).get("ended") or (status or {}).get("time") or _now_iso()}
    if reason:
        upd["end_reason"] = reason
    upd["bill"] = bill({**rec, **upd}, status)
    save_run(run, upd)
    return upd


def _vast_state(vast, iid):
    """The instance's record, or None when it is gone (CloudError when Vast cannot be reached)."""
    for i in vast.instances() or []:
        if str(i.get("id")) == str(iid):
            return i
    return None


def status_line(run, rec, remote, marker, local=None, gone=False):
    """The run's one-line state from what is known: its heartbeat in storage, else (fetch purges storage) the copy
    fetch kept and the result it recorded, else whether its machine still exists. 2026-12-07: a finished, fetched
    preview read "no status yet (the machine is starting)" and was taken for a job that never ran."""
    s = remote or local
    head = f"{s['phase']} at {s['time']}, {s['frames']} frame(s); {s['detail']}" if s else None
    result = marker or rec.get("result")
    if rec.get("fetched") and not remote:
        return (f"run {run}: finished and fetched {rec['fetched'][:16]} (storage cleaned; logs in {os.path.join(STATE, run)})"
                + (f"; last status {head}" if head else "") + (f"  [{result}]" if result else ""))
    if not s:
        if gone:
            return (f"run {run}: never reported and its machine is gone (it died before its first heartbeat): "
                    f"cloud.py logs {run}")
        return f"run {run}: no status yet (the machine is starting or pulling the image)"
    return f"run {run}: {head}" + (f"  [{result}]" if result else "")


def cmd_status(a):
    st = Store(store_conf())
    run = a.run or last_run() or die("no run: give RUN")
    rec = load_runs().get(run, {})
    s = json.loads(st.cat("runs", run, "status.json") or "null")
    done = "DONE" if st.exists("runs", run, "DONE") else "FAILED" if st.exists("runs", run, "FAILED") else None
    gone = False
    local = None
    if not s and rec.get("fetched"):
        try:
            local = json.load(open(os.path.join(STATE, run, "status.json")))
        except (OSError, ValueError):
            pass
    print(status_line(run, rec, s, done, local, machine_gone(rec) if not s and not rec.get("fetched") else False))
    if rec.get("provider") == "docker":
        print(f"container {rec['instance']}: {_docker_state(rec['instance']) or 'gone'}")
    elif rec.get("instance") and os.path.isfile(os.path.join(CONF, "vast_key")):
        vast = Vast(vast_key())
        i = _vast_state(vast, rec["instance"])
        if i:
            up_h = (time.time() - float(i.get("start_date") or time.time())) / 3600
            print(f"instance {rec['instance']}: {i.get('actual_status')} ({i.get('status_msg') or ''})".rstrip()
                  + f", ${float(i.get('dph_total') or 0):.3f}/h, up {up_h:.2f} h (~${up_h * float(i.get('dph_total') or 0):.2f})")
            if done and not a.no_destroy:
                print(f"run finished but instance {rec['instance']} still exists: destroying it")
                vast.destroy(rec["instance"])
        else:
            print(f"instance {rec['instance']}: gone")
            gone = True
    b = (rec.get("bill") if rec.get("ended") else bill(rec, s, finished=bool(done) or gone)) \
        if rec.get("pricing") else None
    if b:
        print(f"bill {'(final) ' if rec.get('ended') else 'so far '}~${b['total']:.2f}: {b['hours']:.2f} h compute "
              f"${b['compute']:.2f} + bandwidth ${b['bandwidth']:.2f} + disk ${b['storage']:.2f}"
              + (f"  [{rec['end_reason']}]" if rec.get("end_reason") else ""))
    return 0


def cmd_watch(a):
    st = Store(store_conf())
    runs = load_runs()
    todo = a.runs or [r for r, x in runs.items() if x.get("instance") and not x.get("ended")]
    if not todo:
        print("nothing to watch")
        return 0
    pid_files = {}
    for r in list(todo):                                         # one guard per run
        pf = os.path.join(STATE, f"watch-{r}.pid")
        try:
            other = int(open(pf).read())
            if other != os.getpid() and os.path.exists(f"/proc/{other}"):
                print(f"{r}: already watched by process {other}")
                todo.remove(r)
                continue
        except (OSError, ValueError):
            pass
        os.makedirs(STATE, exist_ok=True)
        open(pf, "w").write(str(os.getpid()))
        pid_files[r] = pf
    err_since = {}                                               # run -> when its current error was first seen
    seen = {}                                                    # run -> (provider message, when it last changed)
    try:
        while todo:
            for r in list(todo):
                rec = load_runs().get(r, {})
                stamp = time.strftime("%H:%M:%S")
                try:
                    status = json.loads(st.cat("runs", r, "status.json") or "null")
                    fin = "DONE" if st.exists("runs", r, "DONE") else "FAILED" if st.exists("runs", r, "FAILED") else None
                    state, msg = machine_state(rec)
                except CloudError as e:                        # no network here: decide nothing, check again later
                    print(f"[{stamp}] {r}: cannot check ({e}); retrying", flush=True)
                    continue
                now = time.time()
                if msg and seen.get(r, ("",))[0] != msg:
                    seen[r] = (msg, now)
                action, why, host_fault = watch_decision(rec, status, fin, state, now, a.boot_min, a.stale_min, msg,
                                                         err_since.get(r), a.grace_min, seen.get(r, (0, None))[1])
                if action == "error":
                    err_since.setdefault(r, now)
                else:
                    err_since.pop(r, None)
                if action == "destroy":
                    print(f"[{stamp}] {r}: DESTROY - {why}", flush=True)
                    try:
                        _destroy(rec)
                    except CloudError as e:
                        print(f"[{stamp}] {r}: destroy failed ({e}); retrying", flush=True)
                        continue
                    if host_fault and rec.get("provider") != "docker":             # the host failed, not the run
                        keys = mark_bad_host(rec, why, r)
                        if keys:
                            print(f"[{stamp}] {r}: host {', '.join(keys)} skipped by later launches", flush=True)
                    b = conclude(r, st, why)["bill"]
                    print(f"[{stamp}] {r}: destroyed; {_bill_text(b)}", flush=True)
                    todo.remove(r)
                elif action == "gone":
                    b = conclude(r, st, fin and f"run {fin}" or why)["bill"]
                    print(f"[{stamp}] {r}: {why}{' (' + fin + ')' if fin else ''}; {_bill_text(b)}", flush=True)
                    todo.remove(r)
                else:
                    print(f"[{stamp}] {r}: {'ERROR - ' if action == 'error' else ''}{why}", flush=True)
            if a.once or not todo:
                break
            time.sleep(a.interval)
    finally:
        for pf in pid_files.values():
            try:
                os.unlink(pf)
            except OSError:
                pass
    return 0


def cmd_logs(a):
    st = Store(store_conf())
    run = a.run or last_run() or die("no run: give RUN")
    txt = st.cat("runs", run, "job.log" if a.job_log else "boot.log")
    print(txt if txt is not None else "(no log in storage yet)")
    return 0


def cmd_fetch(a):
    st = Store(store_conf())
    run = a.run or last_run() or die("no run: give RUN")
    result = "DONE" if st.exists("runs", run, "DONE") else "FAILED" if st.exists("runs", run, "FAILED") else None
    if not result and not a.partial:
        # PUSHED: the job ended and its outputs are complete in storage, then the machine died before DONE (killed
        # during the model-cache upload, 2026-12-04): final once the machine is gone
        if not (st.exists("runs", run, "PUSHED") and machine_gone(load_runs().get(run, {}))):
            die(f"{run} is still running (cloud.py status {run}); --partial fetches what is there now")
        print(f"{run}: the machine ended after pushing its outputs (no DONE marker): importing them")
        result = "PUSHED"
    result = result or "PARTIAL"
    spec = json.loads(st.cat("runs", run, "run.json") or "null") or die(f"no run {run} in storage")
    job = a.job or load_runs().get(run, {}).get("job") or die("which local manifest? --job JOB.json")
    dest = os.path.join(STATE, run)
    os.makedirs(dest, exist_ok=True)
    st.run("copy", st.path("runs", run), dest, "--include", "*.log", "--include", "status.json", "--max-depth", "1")
    if not st.exists("runs", run, "out"):
        print(f"{run} produced no outputs (logs in {dest}); cloud.py logs {run} --job")
        return 1
    st.run("copy", st.path("runs", run, "out"), dest, "--include", "*_results.tar", "--transfers", "8", "-P",
           "--stats-one-line")
    tars = [os.path.join(d, f) for d, _, fs in os.walk(dest) for f in fs if f.endswith("_results.tar")]
    if not tars:
        print(f"no results archive yet; the raw outputs are in {st.path('runs', run, 'out')}")
        return 1
    for t in sorted(tars):
        print(f"== import {t}", flush=True)
        r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "results.py"), "import", t, "--job", job])
        if r.returncode != 0:
            die(f"results.py import failed for {t}: the archive stays in {dest}", 1)
    rec = load_runs().get(run, {})
    if rec.get("provider") == "docker":
        if _docker_state(rec["instance"]):
            _destroy(rec)
    elif rec.get("instance") and os.path.isfile(os.path.join(CONF, "vast_key")):
        vast = Vast(vast_key())
        if _vast_state(vast, rec["instance"]):
            vast.destroy(rec["instance"])
            print(f"instance {rec['instance']} destroyed")
    if not load_runs().get(run, {}).get("ended"):
        conclude(run, st)
    if not a.keep_remote and not a.partial:
        st.run("purge", st.path("runs", run))
        print(f"storage cleaned: runs/{run} (logs kept in {dest})")
    save_run(run, {"fetched": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                   "mode": spec.get("mode"), "result": result})
    return 0


def cmd_stop(a):
    rec = load_runs().get(a.run) or die(f"unknown run {a.run} (cloud.py list)")
    if not a.yes and input(f"destroy instance {rec['instance']} of {a.run}? [y/N] ").strip().lower() not in ("y", "yes"):
        return 1
    _destroy(rec)
    if a.bad_host:
        print(f"host {', '.join(mark_bad_host(rec, 'stopped by hand: bad host', a.run)) or '(unknown)'} skipped by later launches")
    b = conclude(a.run, Store(store_conf()), "stopped by hand")["bill"]
    print(f"{rec['instance']} destroyed" + (f"; bill ~${b['total']:.2f}" if b else ""))
    print(f"outputs so far stay in storage: cloud.py fetch {a.run} --partial, or launch --resume {a.run}")
    return 0


def cmd_list(a):
    runs = load_runs()
    total = 0.0
    for r in sorted(runs, key=lambda r: runs[r].get("created", "")):
        x = runs[r]
        b = x.get("bill") if x.get("ended") else (bill(x) if x.get("pricing") else None)
        total += (b or {}).get("total", 0)
        print(f"  {r:<40} {x.get('instance')!s:<12} {(x.get('offer') or {}).get('gpu_name', x.get('provider', ''))!s:<10}"
              + (f" ~${b['total']:.2f}{'' if x.get('ended') else ' so far'}" if b else "")
              + (f"  fetched {x['fetched'][:16]}" + (f" ({x['result']})" if x.get("result") else "") if x.get("fetched") else "")
              + (f"  [{x['end_reason']}]" if x.get("end_reason") else ""))
    if runs:
        print(f"  total ~${total:.2f}")
    if os.path.isfile(os.path.join(CONF, "vast_key")):
        live = Vast(vast_key()).instances() or []
        print(f"live instances on the account: {len(live)}")
        for i in live:
            print(f"  {i.get('id')} {i.get('label') or ''} {i.get('gpu_name')} {i.get('actual_status')} "
                  f"${float(i.get('dph_total') or 0):.3f}/h")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keys")
    k.add_argument("which", choices=("r2", "vast", "mail"))
    c = sub.add_parser("check")
    c.add_argument("--registry")
    s = sub.add_parser("sync")
    s.add_argument("job", nargs="?")
    s.add_argument("--data-exclude", action="append")
    s.add_argument("--dry-run", action="store_true")
    la = sub.add_parser("launch")
    la.add_argument("job", nargs="?")
    m = la.add_mutually_exclusive_group()
    m.add_argument("--preview", action="store_true", help="(default)")
    m.add_argument("--look", action="store_true")
    m.add_argument("--final", action="store_true")
    m.add_argument("--probe", action="store_true",
                   help="measure the final first: 2 frames per shot at final quality (job.py --probe); its PROBE.md "
                        "gives the hours and dollars the final needs")
    m.add_argument("--assets", action="store_true",
                   help="the asset modeling stage (job.py --assets): model, deepen and check every asset of the "
                        "job's \"assets\" list, render its review views, bring the library units and ASSET_SHEET.png "
                        "back; approve them on the laptop (scripts/assets.py approve)")
    la.add_argument("--resume", metavar="RUN")
    la.add_argument("--prebuilt", metavar="OUT",
                    help="with --assets: review the laptop's build in OUT (scripts/assets.py build ... OUT) instead of "
                         "rebuilding on the machine; refused unless OUT/BUILD.json is at the launch commits, clean, "
                         "self-contained (packed) and covers -- --only (the machine checks it again)")
    la.add_argument("--draft", action="store_true",
                    help="with --prebuilt: review a build the launch commits did not make (built before a later "
                         "edit, or on uncommitted files): its drift is printed and written to the run's DRAFT.md with "
                         "the library versions it shows (approve those as name@v); unpacked files, missing assets "
                         "are still refused")
    la.add_argument("--seed", metavar="RUN", action="append",
                    help="start from this earlier run's outputs, or a local folder of the job's output tree (e.g. "
                         "out/<name>/final of a fetched run: uploaded) (repeatable, later wins): frames on disk are "
                         "skipped; with -- --after-only, only the manifest's after step runs on them")
    la.add_argument("--seed-frames", metavar="A-B",
                    help="with a local --seed folder: upload only the frame images numbered A to B (the rest of the "
                         "folder is kept), e.g. 0-120 for an upscale bench's first window")
    la.add_argument("--env", metavar="K=V", action="append", default=[],
                    help="an environment variable for the job on the machine (repeatable), e.g. "
                         "WORLDKIT_UPSCALE_BENCH=3b,7b: stored in run.json in the bucket, so never a key or password")
    la.add_argument("--provider", default="vast", choices=("vast", "docker"),
                    help="vast (rent a GPU) or docker (this machine, same image and boot)")
    la.add_argument("--target", choices=("render", "gen3d", "ai"),
                    help="image target (default: ai for a final whose after step is the realism pass, so one machine "
                         "renders and then redraws; else render)")
    la.add_argument("--image", help="explicit image tag (default: the target's tag for the current setup)")
    la.add_argument("--registry")
    la.add_argument("--profile", choices=("review", "render", "gen3d", "ai"),
                    help="the kind of work, which sets the machine search (default: review for --assets, gen3d for "
                         "--target gen3d, ai for the realism image, else render; see PROFILES)")
    la.add_argument("--gpu", help="GPU name(s), comma-separated (Vast names: RTX_4090,L40S); default: any card fast "
                                  "enough for the profile, ranked by $ for the whole run")
    la.add_argument("--min-vram", type=float, help="GB of GPU memory (default: the profile's)")
    la.add_argument("--min-ram", type=float, help="GB of host RAM (default: the profile's; 0 = any)")
    la.add_argument("--min-cpus", type=float, help="CPU cores for the instance (default: the profile's; 0 = any)")
    la.add_argument("--disk", type=float, help="GB of disk (default 120 on the ai image, 80 on the others)")
    la.add_argument("--datacenter", action="store_true", help="datacenter hosts only (safer for keys, pricier)")
    la.add_argument("--query", help="extra Vast search filters, e.g. 'geolocation in [FR,DE,NL]'")
    la.add_argument("--gpus", type=int, default=1,
                    help="cards per machine (default 1): a final's frames split over them, e.g. 4 = a quarter of the "
                         "wait for about the same $ (the plan fits renders per card from the measured VRAM)")
    la.add_argument("--hours", type=float, help="expected run time, for the cost estimate (default 1)")
    la.add_argument("--max-hours", type=float, default=12.0, help="time cap on the machine (default 12)")
    la.add_argument("--up-gb", type=float, default=3.0, help="GB of results, for the cost estimate")
    la.add_argument("--interruptible", dest="interruptible", action="store_true", default=None,
                    help="bid instance (the default since 2026-12-04): 30-50 %% cheaper, may pause and resume; frames "
                         "and realism chunks already done are kept")
    la.add_argument("--budget", type=float, help="$ this run may cost (default: job.json \"budget\", else $2; 0 = "
                    "none): the machine emails a warning at 80 %% and 100 %% of its projected cost")
    la.add_argument("--on-demand", dest="interruptible", action="store_false",
                    help="on-demand instance: never paused, dearer (a deadline)")
    la.add_argument("--bid-margin", type=float, default=0.1, help="bid above the minimum (default +10%%)")
    la.add_argument("--data-exclude", action="append")
    la.add_argument("--no-sync", action="store_true", help="skip the data/inputs upload (nothing changed)")
    la.add_argument("--allow-dirty", action="store_true")
    la.add_argument("--keep", action="store_true", help="do not self-destroy at the end (debugging)")
    la.add_argument("--no-watch", action="store_true", help="no background guard (run cloud.py watch yourself)")
    la.add_argument("--dry-run", action="store_true", help="plan and offers only: no upload, no rental")
    la.add_argument("-y", "--yes", action="store_true")
    for name in ("status", "logs", "fetch"):
        p = sub.add_parser(name)
        p.add_argument("run", nargs="?")
        if name == "status":
            p.add_argument("--no-destroy", action="store_true")
        if name == "logs":
            p.add_argument("--job", dest="job_log", action="store_true")
        if name == "fetch":
            p.add_argument("--job", help="local manifest (default: the one it was launched with)")
            p.add_argument("--partial", action="store_true")
            p.add_argument("--keep-remote", action="store_true")
    p = sub.add_parser("stop")
    p.add_argument("run")
    p.add_argument("--bad-host", action="store_true", help="the host misbehaved: later launches skip it")
    p.add_argument("-y", "--yes", action="store_true")
    sub.add_parser("list")
    w = sub.add_parser("watch")
    w.add_argument("runs", nargs="*", help="default: every run whose machine has not ended")
    w.add_argument("--interval", type=float, default=60.0, help="seconds between checks (60)")
    w.add_argument("--boot-min", type=float, default=15.0, help="minutes allowed before the first heartbeat (15)")
    w.add_argument("--stale-min", type=float, default=5.0, help="minutes without heartbeat that count as an error (5)")
    w.add_argument("--grace-min", type=float, default=3.0,
                   help="minutes an error must last before the machine is destroyed (3; 0 = at once)")
    w.add_argument("--once", action="store_true", help="one check, then exit")
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index("--") + 1:] if "--" in argv else []      # after --: job.py's own arguments (--only E,F)
    argv = argv[:argv.index("--")] if "--" in argv else argv
    a = ap.parse_args(argv)
    a.job_args = extra
    try:
        return _dispatch(a)
    except CloudError as e:
        die(str(e), 1)


def _dispatch(a):
    return {"keys": cmd_keys, "check": cmd_check, "sync": cmd_sync, "launch": cmd_launch, "status": cmd_status, "logs": cmd_logs,
            "fetch": cmd_fetch, "stop": cmd_stop, "list": cmd_list, "watch": cmd_watch}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
