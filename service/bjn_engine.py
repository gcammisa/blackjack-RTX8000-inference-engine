"""Adapter from the API service to the bjn-sm75 engine: several generations at once, one conversation each.
Images: a separate encoder process (vision tower only) turns each picture into projector rows, which the
engine reads by name; the picture's cells then take part in the prompt like tokens."""

import asyncio
import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from chat_tokens import ROOT, renderer
import site_config
from chat_bpe import reference
from api_protocol import APIError
from api_modal import encode as encode_prompt, VisionInput

# What the service runs is fixed at start and pinned by hash. No request can select a binary, a model or a setting.
PROFILES = {
    "bjn-sm75": dict(
        binary=".build/release/bjn-sm75",
        release=".build/release/release.json",  # written by scripts/release
        # Packs, shortlist, image encoder, model metadata and projector: the paths of this installation (site_config).
        sessions=".build/api/sessions",
        lanes=4,
        images=".build/api/images",
        encoder_device="gpu",
        handshake="READY bjn-sm75",
        eos=(248044, 248046),
        vocab=248320,
    ),
    # NemoChonk-Nano-95B-A7B: Tekken tokenizer, Mistral template, in-engine vision tower.
    "bjn-nc": dict(
        binary=".build/release-nc/bjn-nc",
        release=".build/release-nc/release.json",  # sha256 of the binary and of every GGUF part
        sessions=".build/api/sessions-nc",
        lanes=4,
        images=".build/api/images-nc",
        encoder_device=None,
        handshake="READY bjn-nc",
        eos=(2,),
        vocab=262144,
    ),
}


def sha(path):
    with Path(path).open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def parts(first):
    """Every part of a split GGUF, from its first part (NAME-00001-of-0000N.gguf)."""
    first = Path(first)
    stem, sep, tail = first.name.rpartition("-00001-of-")
    if not sep or not tail.endswith(".gguf"):
        return [first]
    n = tail[: -len(".gguf")]
    return [first.with_name(f"{stem}-{i:05d}-of-{n}.gguf") for i in range(1, int(n) + 1)]


class NativeEngine:
    """What the service needs of an engine: start/close/ready/encode/generate, and `slots` generations at once."""

    def __init__(
        self,
        cap,
        speeds,
        *,
        pool,
        label="bjn-sm75",
        binary=None,
        lanes=None,
        encoder_device=None,
        engine_env=None,
        packs=None,
        shared_gpu=False,
    ):
        self.cap = cap
        self.pool = pool
        self.speeds = speeds
        self.worker_label = label
        self.proc = None
        self.active = {}
        self.serial = 0
        s = site_config.site()
        self.nc = label == "bjn-nc"
        if self.nc:
            self.profile = dict(PROFILES[label], packs=None, model=s["nc_model"], projector=s["nc_projector"])
        else:
            self.profile = dict(
                PROFILES[label],
                packs=site_config.packs(),
                **{k: s[k] for k in ("encoder", "projector")},
                draft=s["draft_vocab"],
                model=s["model_dir"],
            )
        self.vision = True
        self.row_bytes = 12288 if self.nc else 8192
        self.pinned = binary is None and packs is None
        self.binary = Path(binary) if binary else ROOT / self.profile["binary"]
        self.slots = lanes or self.profile["lanes"]
        self.encoder_device = encoder_device or self.profile["encoder_device"]
        self.engine_env = dict(engine_env or {})
        self.packs = packs or self.profile["packs"]
        self.shared_gpu = shared_gpu
        self.reader = None
        self.started = None
        self.encoder = None
        self.encoded = {}  # image file -> (nx, ny), least recently used first
        self.pictures = {}  # key of a picture as a client sent it -> (file, nx, ny)
        self.picture_layouts = {}  # tiled base key -> [(label, sub_key), ...]
        self.encoding = asyncio.Lock()

    async def start(self):
        os.chdir(ROOT)
        key = ROOT / ".build/api"
        self.lock = (key / "gpu.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        mem = (
            int(
                next(
                    l.split()[1]
                    for l in Path("/proc/meminfo").read_text().splitlines()
                    if l.startswith("MemAvailable:")
                )
            )
            * 1024
        )
        # --shared-gpu: another process keeps part of the card; our allocation simply fails if it does not fit.
        busy = (
            not self.shared_gpu
            and subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
            ).strip()
        )
        if mem < 55 * 2**30 or shutil.disk_usage(ROOT).free < 50 * 2**30 or busy:
            raise RuntimeError("GPU busy, or less than 55 GiB of free RAM or 50 GiB of free disk")
        if self.pinned:
            self.verify_release()
        sessions = ROOT / self.profile["sessions"]
        sessions.mkdir(mode=0o700, parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith("BJN_")}
        if self.nc:
            import chat_tekken

            self.tok = chat_tekken.Tekken()
            argv = [str(ROOT / self.profile["model"]), str(self.pool)]
            env.update(
                BJN_NC_LEDGER="1",
                BJN_NC_LANES=str(self.slots),
                BJN_NC_SAVE_ON_EXIT="1",
                BJN_NC_SESSION_DIR=str(sessions),
                BJN_NC_PROJECTOR=str(ROOT / self.profile["projector"]),
            )
        else:
            self.enc = renderer()
            self.tok = reference()
            argv = [*(str(ROOT / p) for p in self.packs), str(self.pool)]
            env.update(
                BJN_SM75_LEDGER="1",
                BJN_SM75_LANES=str(self.slots),
                BJN_SM75_SAVE_ON_EXIT="1",
                BJN_SM75_DRAFT_VOCAB=str(ROOT / self.profile["draft"]),
                BJN_SM75_SESSION_DIR=str(sessions),
            )
        self.images = ROOT / self.profile["images"]
        self.images.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.load_pictures()
        env["BJN_NC_IMAGE_DIR" if self.nc else "BJN_SM75_IMAGE_DIR"] = str(self.images)
        env.update(self.engine_env)
        self.env = env
        self.log = (key / "engine.log").open("ab")
        self.proc = await asyncio.create_subprocess_exec(
            str(self.binary),
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=self.log,
            env=env,
            limit=2**20,
        )
        try:
            ready = await asyncio.wait_for(self.proc.stdout.readline(), 600)
            if ready.decode().strip() != f"{self.profile['handshake']} context={self.pool}":
                raise RuntimeError("Incorrect engine handshake")
            if not self.nc:
                await self.start_encoder()
        except BaseException:
            await self.close()
            raise
        self.started = time.time()
        self.reader = asyncio.create_task(self.pump())

    def verify_release(self):
        """The released set, by digest. bjn-sm75: engine, image encoder, projector and the packs' manifests and
        index. bjn-nc: engine, projector and every part of the GGUF. Explicit --engine-binary/--engine-packs (qualification
        runs) are not a release and skip this."""
        release = json.loads((ROOT / self.profile["release"]).read_text())
        for path, want in release["sha256"].items():
            if sha(ROOT / path) != want:
                raise RuntimeError("Native release fingerprint mismatch: " + path)
        if self.nc:
            # Paths as configured: relative to the checkout, or absolute.
            need = {self.profile["binary"], self.profile["projector"], *map(str, parts(self.profile["model"]))}
        else:
            self.packs = release["packs"]
            need = {self.profile["binary"], self.profile["encoder"], self.profile["projector"], release["packs"][2]}
        if not need <= set(release["sha256"]):
            raise RuntimeError("Incomplete native release")

    async def start_encoder(self):
        gguf = sorted((ROOT / self.profile["model"]).glob("*-00001-of-*.gguf"))
        if len(gguf) != 1:
            raise RuntimeError("Model metadata file not found")
        self.encoder = await asyncio.create_subprocess_exec(
            str(ROOT / self.profile["encoder"]),
            str(gguf[0]),
            str(ROOT / self.profile["projector"]),
            str(self.images),
            self.encoder_device,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=self.log,
            env=self.env,
        )
        if (await asyncio.wait_for(self.encoder.stdout.readline(), 300)).strip() != b"READY bjn-vision":
            raise RuntimeError("Incorrect image encoder handshake")

    IMAGE_BYTES = 40 * 2**30  # projector rows kept on disk; the least recently used pictures go first

    def load_pictures(self):
        """The encoded pictures outlive a restart, like the conversations that hold them: `index` lists the
        files (grid of each) and the keys of the pictures clients sent. Anything else in the directory goes."""
        index = self.images / "index"
        self.encoded, self.pictures, self.picture_layouts = {}, {}, {}
        keys = {}
        for line in index.read_text().splitlines() if index.exists() else []:
            try:
                row = json.loads(line)
                if "key" in row:
                    keys[row["key"]] = row["name"]
                elif (self.images / row["name"]).stat().st_size == row["nx"] * row["ny"] * self.row_bytes:
                    self.encoded[row["name"]] = (row["nx"], row["ny"])
            except (ValueError, KeyError, TypeError, OSError):
                continue
        self.pictures = {k: n for k, n in keys.items() if n in self.encoded}
        for path in self.images.iterdir():
            if path.name not in self.encoded:
                path.unlink()
        rows = [dict(name=n, nx=g[0], ny=g[1]) for n, g in self.encoded.items()]
        rows += [dict(key=k, name=n) for k, n in self.pictures.items()]
        index.write_text("".join(json.dumps(r) + "\n" for r in rows))
        index.chmod(0o600)

    def note_picture(self, **row):
        with (self.images / "index").open("a") as f:
            f.write(json.dumps(row) + "\n")

    def picture(self, name):
        """(reference for the engine, cells) of an encoded picture, or None if it is no longer kept."""
        if name not in self.encoded:
            return None
        nx, ny = self.encoded[name]
        self.encoded[name] = self.encoded.pop(name)  # most recently used
        return f"@{name}:{nx}:{ny}", (nx + int(self.nc)) * ny

    async def nc_image(self, name, w, h, raw):
        nx, ny = w // 28, h // 28
        path = self.images / (name + ".rgb")
        q = self.active["vision"] = asyncio.Queue()
        try:
            path.write_bytes(raw)
            self.proc.stdin.write(f"V {name} {nx} {ny}\n".encode())
            await self.proc.stdin.drain()
            ans = await asyncio.wait_for(q.get(), 300)
            if ans != [b"OK", str(nx).encode(), str(ny).encode()]:
                raise APIError("Image could not be encoded", 502, "vision_unavailable")
            return nx, ny
        finally:
            self.active.pop("vision", None)
            path.unlink(missing_ok=True)

    async def image(self, w, h, raw, key=None):
        """Projector rows of one picture, as the engine's "@file:nx:ny" reference. Encoded once per content."""
        name = hashlib.sha256(f"{w}x{h}:".encode() + raw).hexdigest()[:40]
        async with self.encoding:
            if name not in self.encoded:
                (self.images / name).unlink(missing_ok=True)
                if self.nc:
                    nx, ny = await self.nc_image(name, w, h, raw)
                else:
                    e = self.encoder
                    if e is None or e.returncode is not None:
                        raise APIError("Image encoder unavailable; restart service", 503, "vision_unavailable")
                    e.stdin.write(f"ENC {name} {w} {h}\n".encode() + raw + b"\n")
                    await e.stdin.drain()
                    ans = (await asyncio.wait_for(e.stdout.readline(), 300)).split()
                    if len(ans) != 5 or ans[0] != b"OK" or ans[3:] != [b"248053", b"248054"]:
                        raise APIError("Image could not be encoded", 400, "invalid_image")
                    nx, ny = int(ans[1]), int(ans[2])
                self.encoded[name] = (nx, ny)
                self.note_picture(name=name, nx=nx, ny=ny)
                held = sum(nx * ny for nx, ny in self.encoded.values()) * self.row_bytes
                while held > self.IMAGE_BYTES and len(self.encoded) > 1:
                    old = next(iter(self.encoded))
                    nx, ny = self.encoded.pop(old)
                    held -= nx * ny * self.row_bytes
                    (self.images / old).unlink(missing_ok=True)
                    self.pictures = {k: v for k, v in self.pictures.items() if v != old}
            if key and self.pictures.get(key) != name:
                self.pictures[key] = name
                self.note_picture(key=key, name=name)
        return self.picture(name)

    @property
    def ready(self):
        return self.proc is not None and self.proc.returncode is None

    async def pump(self):
        # One reader for the engine's answers; every line belongs to the request named by its "@tag".
        try:
            while True:
                line = await self.proc.stdout.readline()
                if not line:
                    break
                parts = line.split()
                if len(parts) >= 2 and parts[0][:1] == b"@":
                    q = self.active.get(parts[0][1:].decode())
                    if q is not None:
                        q.put_nowait(parts[1:])
        finally:
            for q in self.active.values():
                q.put_nowait(None)  # engine gone: release every waiter

    async def close(self):
        p, self.proc = self.proc, None
        e, self.encoder = self.encoder, None
        if e and e.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                e.kill()
            await e.wait()
        if p and p.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                p.terminate()  # SIGTERM: the engine saves its conversations
            try:
                await asyncio.wait_for(p.wait(), 180)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    p.kill()
                await p.wait()
        if self.reader:
            self.reader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.reader
            self.reader = None

    def encode(self, req):
        if self.nc:
            import chat_tekken

            return chat_tekken.encode(self, req)
        return encode_prompt(self, req)

    async def generate(self, ids, limit, token, *, response_id, endpoint, stream, sampling=None, gone=None):
        """gone(): true once the client has left. Its request is then cancelled in the engine, also while it
        waits for a conversation or for context, or reads its prompt."""
        if not self.ready:
            raise APIError("Blackjack engine unavailable; restart service", 503, "engine_unavailable")
        # Without settings (legacy completions) the engine takes the most probable token.
        draw = ""
        if sampling:
            seed = sampling["seed"] if sampling["seed"] is not None else int.from_bytes(os.urandom(8), "little") >> 1
            draw = (
                f"t={sampling['temperature']:.6g} k={sampling['top_k']} p={sampling['top_p']:.6g} s={seed} "
                f"r={sampling['presence_penalty']:.6g} l={sampling['loop_penalty']:.6g} "
            )
            if self.nc and "min_p" in sampling:
                draw += f"m={sampling['min_p']:.6g} "
        self.serial += 1
        tag = f"q{self.serial}"
        q = asyncio.Queue()
        self.active[tag] = q
        n = 0
        callback_error = None
        ended = False
        first = None
        eog = False
        start = time.monotonic()
        visual = isinstance(ids, VisionInput)
        try:
            async with asyncio.timeout(7200):
                if visual:
                    words = []
                    nin = 0
                    for kind, part in ids.parts:
                        if kind == "IDS":
                            words.extend(map(str, part))
                            nin += len(part)
                        else:
                            found = self.picture(part) if kind == "REF" else await self.image(*part)
                            if found is None:
                                ended = True
                                raise APIError("The image cache changed while the request arrived; retry", 503, "retry")
                            ref, cells = found
                            words += [ref] if self.nc else ["248053", ref, "248054"]
                            nin += cells if self.nc else cells + 2
                    if nin + limit > self.cap:
                        ended = True
                        raise APIError("Prompt including image tokens exceeds context", 400, "context_length_exceeded")
                else:
                    words = list(map(str, ids))
                    nin = len(ids)
                self.proc.stdin.write((f"R {tag} SPEC {limit} " + draw + " ".join(words) + "\n").encode())
                await self.proc.stdin.drain()
                checked = time.monotonic()
                while True:
                    # Once a second, whether tokens are arriving or not: a client that does not stream, or
                    # whose answer has nothing to show yet, is never written to.
                    if gone is not None and callback_error is None and time.monotonic() - checked >= 1.0:
                        checked = time.monotonic()
                        if gone():
                            callback_error = ConnectionResetError("client disconnected")
                            self.proc.stdin.write(f"CANCEL {tag}\n".encode())
                    try:
                        parts = await asyncio.wait_for(q.get(), 1.0)
                    except TimeoutError:
                        continue
                    if parts is None:
                        raise ValueError("engine terminated")
                    if parts[0] == b"TOKEN" and len(parts) == 2:
                        t = int(parts[1])
                        if first is None:
                            first = time.monotonic() - start
                        # The engine emits its end-of-generation token; the service neither counts nor shows it.
                        if t in self.profile["eos"]:
                            eog = True
                            continue
                        n += 1
                        if n > limit or not 0 <= t < self.profile["vocab"]:
                            raise ValueError("Invalid engine token")
                        if callback_error is None:
                            try:
                                await token(t)
                            except (APIError, ConnectionError) as e:
                                # The client is gone or the answer was rejected: free the GPU for the others.
                                callback_error = e
                                self.proc.stdin.write(f"CANCEL {tag}\n".encode())
                        continue
                    if parts[0] == b"DONE" and len(parts) == 2 and int(parts[1]) == n + eog:
                        ended = True
                        break
                    if parts[0] == b"ERR":
                        ended = True
                        reason = b" ".join(parts[1:]).decode()
                        if "context" in reason or "pool" in reason:
                            raise APIError(
                                "Prompt and output exceed the available context", 400, "context_length_exceeded"
                            )
                        raise APIError("Engine refused the request: " + reason, 502, "engine_failure")
                    raise ValueError("Invalid engine answer")
        except TimeoutError as e:
            raise APIError("Generation timed out", 504, "generation_timeout") from e
        except (OSError, ValueError) as e:
            raise APIError("Engine protocol failure", 502, "engine_failure") from e
        finally:
            self.active.pop(tag, None)
            if not ended and self.ready:
                # The request did not finish here (timeout, protocol error): stop it in the engine.
                with contextlib.suppress(Exception):
                    self.proc.stdin.write(f"CANCEL {tag}\n".encode())
        total = time.monotonic() - start
        stop = "eog" if eog or callback_error is not None else "limit"
        self.speeds.record(
            response_id=response_id,
            endpoint=endpoint,
            stream=stream,
            vision=visual,
            nin=nin,
            nout=n,
            first=first or 0,
            total=total,
            stop=stop,
            worker=self.worker_label,
        )
        if callback_error:
            raise callback_error
        return stop, n, nin
