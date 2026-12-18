#!/usr/bin/env python3
"""Build the living-world mono sample bank. See assets/audio/README.md."""
import argparse
from array import array
from contextlib import contextmanager
import fcntl
import hashlib
import http.client
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import wave
import zipfile

ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "assets/audio"
RATE = 48000
ENDPOINT = "https://api.elevenlabs.io/v1/sound-generation?output_format=mp3_44100_128"
FLOAT_INPUT = ["-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", "pipe:0"]
SHA = re.compile(r"[0-9a-f]{64}")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def number(value, low, high):
    return type(value) in (float, int) and low <= value <= high


def read_manifest(path):
    manifest = json.loads(path.read_text())
    if manifest["schema_version"] != 1 or manifest["model_id"] != "eleven_text_to_sound_v2":
        raise ValueError("unsupported SFX manifest or model")
    targets = manifest["normalization"]
    if not (number(targets["integrated_lufs"], -30, -8)
            and number(targets["true_peak_dbtp"], -5, -0.5)):
        raise ValueError("invalid mastering targets")
    ids = set()
    for cue in manifest["cues"]:
        name = cue["id"]
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in ids:
            raise ValueError(f"invalid or duplicate cue id {name!r}")
        ids.add(name)
        if not (isinstance(cue["prompt"], str) and cue["prompt"].strip()
                and number(cue["duration_seconds"], 0.5, 30)
                and number(cue["prompt_influence"], 0, 1)
                and type(cue["loop"]) is bool
                and number(cue["crossfade_seconds"], 0, cue["duration_seconds"] / 2)
                and cue["loop"] == (cue["crossfade_seconds"] > 0)):
            raise ValueError(f"invalid sound design for {name}")
    reserved = set()
    for source in manifest["sources"].values():
        if source["license"] != "CC0-1.0" or not SHA.fullmatch(source["archive_sha256"]):
            raise ValueError("invalid CC0 source")
        for name, record in source["members"].items():
            if name not in ids or name in reserved or not SHA.fullmatch(record["sha256"]):
                raise ValueError(f"invalid CC0 member for {name}")
            reserved.add(name)
    return manifest, reserved


def ffmpeg(args, data, log="error"):
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-v", log, "-filter_threads", "1",
           "-threads", "1", *args]
    process = subprocess.run(cmd, input=data, capture_output=True)
    if process.returncode:
        raise ValueError("FFmpeg: " + process.stderr.decode(errors="replace")[-700:].strip())
    return process


def join_loop(raw, seconds):
    """Put the overlapped tail/head inside a period; the wrap lands on adjacent samples."""
    samples = array("f")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    n = round(seconds * RATE)
    if n < 2 or 2 * n >= len(samples):
        raise ValueError("crossfade must fit twice inside the decoded audio")
    joined = samples[n:-n]
    for i in range(n):
        angle = math.pi * i / (2 * (n - 1))
        joined.append(samples[-n + i] * math.cos(angle) + samples[i] * math.sin(angle))
    if sys.byteorder != "little":
        joined.byteswap()
    return joined.tobytes()


def measure(raw, fmt="f32le"):
    args = ["-f", fmt, "-ar", str(RATE), "-ac", "1", "-i", "pipe:0",
            "-af", "loudnorm=print_format=json", "-f", "null", "-"]
    log = ffmpeg(args, raw, log="info").stderr.decode()
    stats = json.loads(log[log.rindex("{"):log.rindex("}") + 1])
    loudness, peak = float(stats["input_i"]), float(stats["input_tp"])
    if not math.isfinite(loudness) or not math.isfinite(peak):
        raise ValueError("silent or unmeasurable audio")
    return loudness, peak


def master(encoded, cue, targets):
    # Restrict decoding to bytes supplied through stdin, including on cache replay.
    raw = ffmpeg(["-protocol_whitelist", "pipe", "-i", "pipe:0", "-map", "0:a:0",
                  "-t", "31", "-ar", str(RATE), "-ac", "1", "-f", "f32le", "-"], encoded).stdout
    if cue["loop"]:
        raw = join_loop(raw, cue["crossfade_seconds"])
    elif len(raw) < RATE * 4 // 2:
        # Retain the onset and tail; short contacts need a complete R128 measurement block.
        raw = raw.ljust(RATE * 4 // 2, b"\0")
    loudness, peak = measure(raw)
    target, ceiling = targets["integrated_lufs"], targets["true_peak_dbtp"]
    gain = target - loudness
    # Limit at 4x rate with reconstruction headroom only when gain would exceed the ceiling.
    # Feed the limiter the preceding and following period to preserve the loop seam.
    period_bytes = len(raw) // 2  # float32 input -> signed 16-bit output
    feed = raw * 3 if cue["loop"] else raw
    limit = 10 ** ((ceiling - 0.25) / 20)
    max_limit = 10 ** ((ceiling - 0.02) / 20)
    for _ in range(18):
        filters = [f"volume={gain:.6f}dB:precision=double"]
        if peak + gain > ceiling - 0.1:
            filters.extend(["aresample=192000",
                            f"alimiter=limit={limit:.8f}:attack=2:release=35:level=false:latency=true"])
        filters.append(f"aresample={RATE}:dither_method=none")
        pcm = ffmpeg([*FLOAT_INPUT, "-af", ",".join(filters), "-f", "s16le", "-"], feed).stdout
        pcm = pcm[period_bytes:2 * period_bytes] if cue["loop"] else pcm[:period_bytes]
        if len(pcm) != period_bytes:
            raise ValueError("mastering changed the sample count")
        loudness, final_peak = measure(pcm, fmt="s16le")
        if abs(target - loudness) <= 0.25 and final_peak <= ceiling:
            out = io.BytesIO()
            with wave.open(out, "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
            return out.getvalue(), loudness, final_peak
        if final_peak > ceiling:
            limit *= 10 ** ((ceiling - final_peak - 0.05) / 20)
        elif loudness < target - 0.25 and final_peak < ceiling - 0.04:
            limit = min(max_limit, limit * 10 ** ((ceiling - final_peak - 0.03) / 20))
        gain += max(-6, min(6, (target - loudness) * 1.2))
    raise ValueError(f"mastering target unreachable ({loudness:.2f} LUFS, {final_peak:.2f} dBTP)")


@contextmanager
def staged_file(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory) as tmp:
        yield tmp


def sync_dir(directory):
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(tmp, target):
    # Hard-link creation never replaces a file, even with two concurrent bank builds.
    tmp.flush()
    os.fsync(tmp.fileno())
    os.link(tmp.name, target)
    sync_dir(target.parent)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def download(payload, api_key):
    request = urllib.request.Request(ENDPOINT, data=payload,
                                     headers={"xi-api-key": api_key, "Content-Type": "application/json",
                                              "Accept": "audio/mpeg"})
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=120) as response:
            data = response.read(16 * 1024 * 1024 + 1)
    except urllib.error.HTTPError as err:
        raise ValueError(f"sound-generation HTTP {err.code}; inspect the pending request before retry") from None
    except (OSError, ValueError, http.client.HTTPException):
        # A transport exception may contain the request headers. Keep them out of logs.
        raise ValueError("sound-generation transport failure; inspect the pending request before retry") from None
    if not data or len(data) > 16 * 1024 * 1024:
        raise ValueError("empty or oversized sound-generation response")
    return data


def cached_take(cache, cue, model, api_key, fetch=download):
    payload = json.dumps({"text": cue["prompt"], "duration_seconds": cue["duration_seconds"],
                          "prompt_influence": cue["prompt_influence"], "loop": cue["loop"],
                          "model_id": model}, sort_keys=True, separators=(",", ":")).encode()
    key = digest(ENDPOINT.encode() + b"\0" + payload)
    if not api_key and not cache.exists():
        return None
    cache.mkdir(parents=True, exist_ok=True)
    entry, pending = cache / f"{key}.zip", cache / f"{key}.pending"
    with (cache / f"{key}.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if entry.exists():
            with zipfile.ZipFile(entry) as archive:
                audio = archive.read("source.mp3")
                if archive.read("request.json") != payload or archive.read("sha256").decode() != digest(audio):
                    raise ValueError(f"invalid cached take {entry}")
                return audio
        if not api_key:
            return None
        if pending.exists():
            raise ValueError(f"previous paid request unresolved; inspect {pending}")
        # The API has no idempotency guarantee. Persist intent before sending even one byte.
        with pending.open("x") as marker:
            marker.write(f"{cue['id']}\n{key}\n")
            marker.flush()
            os.fsync(marker.fileno())
        sync_dir(cache)
        audio = fetch(payload, api_key)
        with staged_file(cache) as tmp:
            with zipfile.ZipFile(tmp, "w") as archive:
                archive.writestr("request.json", payload)
                archive.writestr("source.mp3", audio)
                archive.writestr("sha256", digest(audio))
            publish(tmp, entry)
        pending.unlink()
        return audio


def emit(bank, cue, encoded, targets):
    wav, loudness, peak = master(encoded, cue, targets)
    path = bank / (cue["id"] + ".wav")
    with staged_file(bank) as tmp:
        tmp.write(wav)
        os.fchmod(tmp.fileno(), 0o644)
        try:
            publish(tmp, path)
        except FileExistsError:
            print(f"keep {path.name} (already present)")
            return
    print(f"wrote {path.name}  {loudness:.2f} LUFS  {peak:.2f} dBTP")


def run(args):
    manifest, reserved = read_manifest(args.manifest)
    cues = manifest["cues"]
    if args.cue:
        missing = set(args.cue) - {c["id"] for c in cues}
        if missing:
            raise ValueError("unknown cue: " + ", ".join(sorted(missing)))
        cues = [c for c in cues if c["id"] in args.cue]
    api_key = None if args.offline else os.environ.get("ELEVENLABS_API_KEY")
    source = None
    if args.import_cc0:
        archive_hash = digest(args.import_cc0.read_bytes())
        source = next((s for s in manifest["sources"].values() if s["archive_sha256"] == archive_hash), None)
        if source is None:
            raise ValueError("CC0 archive SHA-256 does not match the manifest")
        cues = [c for c in cues if c["id"] in source["members"]]
        if not cues:
            raise ValueError("no selected cues belong to this archive")
    for cue in cues:
        name = cue["id"]
        if any((args.output_dir / (name + ext)).exists() for ext in (".wav", ".ogg", ".pcm", ".raw", ".s16le")):
            print(f"keep {name} (already in bank)")
            continue
        if source is None and name in reserved:
            print(f"skip {name} (reserved for verified CC0 import)")
            continue
        if args.dry_run:
            print(f"{'CC0' if source else 'ElevenLabs'}  {name}  {cue['duration_seconds']}s")
            continue
        if (source or api_key) and not shutil.which("ffmpeg"):
            raise ValueError("FFmpeg required for mastering")
        if source:
            record = source["members"][name]
            with zipfile.ZipFile(args.import_cc0) as archive:
                encoded = archive.read(record["member"])
            if digest(encoded) != record["sha256"]:
                raise ValueError(f"CC0 source hash mismatch for {name}")
        else:
            encoded = cached_take(args.cache_dir, cue, manifest["model_id"], api_key)
            if encoded is None:
                print(f"skip {name} (no cached take; API generation disabled)")
                continue
        emit(args.output_dir, cue, encoded, manifest["normalization"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=AUDIO / "sfx_manifest.json")
    parser.add_argument("--output-dir", type=Path, default=AUDIO / "bank")
    parser.add_argument("--cache-dir", type=Path, default=AUDIO / ".sfx-cache")
    parser.add_argument("--cue", action="append", help="select a cue by id; repeatable")
    parser.add_argument("--dry-run", action="store_true", help="list selected missing cues offline")
    parser.add_argument("--offline", action="store_true", help="reuse cached takes without contacting ElevenLabs")
    parser.add_argument("--import-cc0", type=Path, metavar="ZIP", help="import matching cues from a verified archive")
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as err:
        print(f"SFX build: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
