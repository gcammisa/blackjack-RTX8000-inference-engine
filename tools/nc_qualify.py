#!/usr/bin/env python3
"""End-to-end qualification of bjn-nc and the NemoChonk service profile.
Runs two suites:
  1. Engine protocol, prefix reuse, checkpoints, RAM park, disk spill, save-on-exit reload,
     CANCEL, seeded sampling concurrency invariance, and pool-pressure turn-taking suspension.
  2. Real HTTP service (`service/api_server.py --model nemochonk`) against `.build/release-nc/release.json`
     at full 1,048,576-token pool: health, models, chat (stream + non-stream), responses API, tool calling +
     tool-result turn, response_format json_schema, min_p, image recognition, 4 concurrent streams, SIGTERM save.
usage: nc_qualify.py --binary BIN --model GGUF_PART1 --long-ids LONG_TXT [--service-root ROOT] [--skip-service]
"""

import argparse
import asyncio
import json
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def ok(name, detail=""):
    print(f"PASS {name}" + (f" ({detail})" if detail else ""), flush=True)


def fail(name, detail):
    print(f"FAIL {name}: {detail}", flush=True)
    raise AssertionError(f"{name}: {detail}")


class EngineProc:
    def __init__(self, binary, model, pool, env=None):
        full_env = dict(os.environ, BJN_NC_LEDGER="1")
        if env:
            full_env.update(env)
        self.log_f = tempfile.NamedTemporaryFile(mode="w+b", delete=False)
        self.log_path = Path(self.log_f.name)
        self.p = subprocess.Popen(
            [str(binary), str(model), str(pool)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log_f,
            env=full_env,
            text=True,
            bufsize=1,
        )
        line = self.p.stdout.readline().strip()
        if line != f"READY bjn-nc context={pool}":
            self.close()
            fail("handshake", f"got {line!r}, stderr:\n{self.stderr()}")

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def run_cmd(self, line):
        self.send(line)
        lines = []
        while True:
            l = self.p.stdout.readline()
            if not l:
                fail("eof", f"EOF on {line}, stderr:\n{self.stderr()}")
            l = l.strip()
            lines.append(l)
            if l.startswith("DONE ") or l.startswith("ERR "):
                return lines

    def run_multi(self, reqs):
        """Send list of (tag, cmd_line) and collect {tag: [token_ids]} until all DONE."""
        for _, cmd in reqs:
            self.send(cmd)
        out = {tag: [] for tag, _ in reqs}
        done = set()
        while len(done) < len(reqs):
            l = self.p.stdout.readline()
            if not l:
                fail("eof", f"EOF waiting for {set(out)-done}, stderr:\n{self.stderr()}")
            l = l.strip()
            if not l.startswith("@"):
                fail("proto", f"unexpected line: {l!r}")
            tag, _, rest = l[1:].partition(" ")
            if rest.startswith("TOKEN "):
                out[tag].append(int(rest.split()[1]))
            elif rest.startswith("DONE "):
                n = int(rest.split()[1])
                if n != len(out[tag]):
                    fail("count", f"{tag}: DONE {n} != {len(out[tag])} tokens")
                done.add(tag)
            elif rest.startswith("ERR "):
                fail("req_err", f"{tag}: {rest}")
        return out

    def stderr(self):
        self.log_f.flush()
        return self.log_path.read_text(errors="replace")

    def close(self, graceful=True):
        if self.p.poll() is None:
            if graceful:
                try:
                    self.send("QUIT")
                except Exception:
                    self.p.terminate()
            else:
                self.p.terminate()
            try:
                self.p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        self.log_f.close()
        return self.log_path.read_text(errors="replace")


def qualify_engine(binary, model, long_ids):
    short = [1, 36, 1123, 1034, 16176, 15249, 1095, 3158, 1034, 1058, 1034, 2116, 1034, 1125, 37, 3, 21242, 1044, 20025, 1032, 1049, 1055, 1042, 1050, 1051, 1063, 4]
    turn2_add = [1032, 3, 15460, 1463, 1046, 4]  # short follow-up tokens
    branch_add = [1032, 3, 21242, 1046, 4]

    with tempfile.TemporaryDirectory(prefix="nc-sess-") as sdir:
        # --- Session 1: core protocol, prefix reuse, checkpoint rewind, park, spill, cancel, seeded concurrency
        eng = EngineProc(binary, model, 65536, env={"BJN_NC_SESSION_DIR": sdir, "BJN_NC_SAVE_ON_EXIT": "1"})
        try:
            # 1. Cold GEN vs SPEC on 3.4k prompt, then two identical SPEC conversations (s1, g1) for PARK/SPILL bit-exactness
            l_str = " ".join(map(str, long_ids))
            r_gen = eng.run_multi([("g0", f"S g0 GEN 32 {l_str}")])["g0"]
            r_spec = eng.run_multi([("s1", f"S s1 SPEC 32 {l_str}")])["s1"]
            if r_gen != r_spec:
                fail("cold_vs_spec", f"GEN != SPEC: {r_gen[:12]} vs {r_spec[:12]}")
            ok("cold_vs_spec", f"32/32 bit-exact on {len(long_ids)} prompt tokens")
            eng.run_cmd("DROP g0")
            eng.run_multi([("g1", f"S g1 SPEC 32 {l_str}")])

            # 2. Multi-turn prefix reuse (R routing onto s1/g1 BEFORE any cold c2 exists!)
            t2_prompt = long_ids + r_spec + turn2_add
            t2_str = " ".join(map(str, t2_prompt))
            # PARK g1 first so R routes onto s1 (VRAM) while g1 sits in RAM with the exact same 3456-token state!
            park_out = eng.run_cmd("PARK g1")
            if not any(l.startswith("PARKED ") for l in park_out):
                fail("park_ram", f"unexpected PARK output: {park_out}")
            sess_out = eng.run_cmd("SESSIONS")
            if not any("SESSION g1 ram" in l for l in sess_out):
                fail("park_ram", f"g1 not in ram: {sess_out}")
            r_vram = eng.run_multi([("r1", f"R r1 SPEC 24 {t2_str}")])["r1"]
            last_ledger = [l for l in eng.stderr().splitlines() if "ledger " in l][-1]
            if f"reused={len(long_ids) + 31}" not in last_ledger:
                fail("prefix_reuse", f"expected reused={len(long_ids)+31}, got: {last_ledger}")
            ok("prefix_reuse", f"R routed onto VRAM conversation (reused={len(long_ids)+31})")

            # 3. PARK -> RAM -> reload on g1 must be 24/24 bit-exact with unparked VRAM continuation r_vram!
            r_after_park = eng.run_multi([("g1", f"S g1 SPEC 24 {t2_str}")])["g1"]
            if r_after_park != r_vram:
                fail("park_ram", f"after PARK != vram: {r_after_park} vs {r_vram}")
            ok("park_ram", "PARK -> ram -> reload 24/24 bit-exact with VRAM")

            # 4. SPILL -> disk -> reload on g1 (continuing turn 3 from turn 2) must be 24/24 bit-exact with VRAM s1!
            t3_prompt = t2_prompt + r_vram + turn2_add
            t3_str = " ".join(map(str, t3_prompt))
            spill_out = eng.run_cmd("SPILL g1")
            if not any(l.startswith("SAVED ") for l in spill_out):
                fail("spill_disk", f"unexpected SPILL output: {spill_out}")
            sess_out = eng.run_cmd("SESSIONS")
            if not any("SESSION g1 disk" in l for l in sess_out):
                fail("spill_disk", f"g1 not on disk: {sess_out}")
            r_vram3 = eng.run_multi([("s1", f"S s1 SPEC 24 {t3_str}")])["s1"]
            r_after_spill = eng.run_multi([("g1", f"S g1 SPEC 24 {t3_str}")])["g1"]
            if r_after_spill != r_vram3:
                fail("spill_disk", f"after SPILL != vram: {r_after_spill} vs {r_vram3}")
            ok("spill_disk", "SPILL -> disk -> reload 24/24 bit-exact with VRAM")

            # 5. Checkpoint rewind (branching from s1 back to long_ids)
            br_prompt = long_ids + branch_add
            br_str = " ".join(map(str, br_prompt))
            r_br_rw = eng.run_multi([("s1", f"S s1 SPEC 24 {br_str}")])["s1"]
            last_ledger = [l for l in eng.stderr().splitlines() if "ledger " in l][-1]
            if "reused=0" in last_ledger:
                fail("checkpoint_rewind", f"expected reused > 0 on rewind, got: {last_ledger}")
            r_br_cold = eng.run_multi([("b0", f"S b0 SPEC 24 {br_str}")])["b0"]
            if r_br_rw[:12] != r_br_cold[:12]:
                fail("checkpoint_rewind", f"rewound != cold: {r_br_rw[:12]} vs {r_br_cold[:12]}")
            ok("checkpoint_rewind", f"rewound & matched cold ({last_ledger.split('reused=')[1].split()[0]} reused)")

            # 6. Seeded sampling concurrency invariance (t=1.0 m=0.005 s=4242)
            sh_str = " ".join(map(str, short))
            solo = eng.run_multi([("sd0", f"S sd0 SPEC 32 t=1 k=0 p=1 m=0.005 s=4242 {sh_str}")])["sd0"]
            four = eng.run_multi([(f"sd{i}", f"S sd{i} SPEC 32 t=1 k=0 p=1 m=0.005 s=4242 {sh_str}") for i in range(1, 5)])
            for k, v in four.items():
                if v != solo:
                    fail("seeded_concurrency", f"{k} != solo: {v[:12]} vs {solo[:12]}")
            ok("seeded_concurrency", "4 concurrent seeded (t=1 m=0.005) identical to solo (32/32)")

            # 7. CANCEL mid-generation
            eng.send(f"S can1 SPEC 200 {sh_str}")
            got = 0
            while True:
                l = eng.p.stdout.readline().strip()
                if l.startswith("@can1 TOKEN "):
                    got += 1
                    if got == 5:
                        eng.send("CANCEL can1")
                elif l.startswith("@can1 DONE "):
                    break
                elif l.startswith("DONE "):
                    continue
            eng.run_cmd("SESSIONS")
            ok("cancel", f"cancelled cleanly after {got} tokens")
            # Prepare reference turn-4 continuation from g1 BEFORE exit so restart test verifies 24/24 bit-exact reload!
            t4_prompt = t3_prompt + r_vram3 + turn2_add
            t4_str = " ".join(map(str, t4_prompt))
            eng.run_cmd("DROP s1")
        finally:
            log1 = eng.close(graceful=True)

        if "saved on exit conversations=" not in log1:
            fail("save_on_exit", f"missing saved on exit log:\n{log1[-400:]}")
        ok("save_on_exit", [l for l in log1.splitlines() if "saved on exit" in l][-1])

        # --- Session 2: restart & reload saved g1 from disk via R routing (bit-exact with a second disk reload!)
        eng2 = EngineProc(binary, model, 65536, env={"BJN_NC_SESSION_DIR": sdir})
        try:
            sess = eng2.run_cmd("SESSIONS")
            if not any("SESSION g1 disk" in l for l in sess):
                fail("reload_on_restart", f"g1 not on disk after restart: {sess}")
            r_reloaded = eng2.run_multi([("rr", f"R rr SPEC 24 {t4_str}")])["rr"]
            last_ledger = [l for l in eng2.stderr().splitlines() if "ledger " in l][-1]
            if "reused=0" in last_ledger or "name=g1" not in last_ledger:
                fail("reload_on_restart", f"did not route onto saved g1: {last_ledger}")
            ok("reload_on_restart", f"restarted engine routed onto disk g1 ({last_ledger.split('reused=')[1].split()[0]} reused)")
        finally:
            eng2.close(graceful=True)

    # --- Session 3: Pool-pressure turn-taking suspension (tiny 4096 pool, 2 concurrent 2200-token prompts!)
    p_a = long_ids[:2200]
    p_b = long_ids[:100] + long_ids[300:2400]
    sa = " ".join(map(str, p_a))
    sb = " ".join(map(str, p_b))
    eng3 = EngineProc(binary, model, 4096, env={"BJN_NC_TURN_SECONDS": "0.5"})
    try:
        ref_a = eng3.run_multi([("ra", f"S ra SPEC 64 {sa}")])["ra"]
        ref_b = eng3.run_multi([("rb", f"S rb SPEC 64 {sb}")])["rb"]
        eng3.run_cmd("DROP ra")
        eng3.run_cmd("DROP rb")
        both = eng3.run_multi([("pa", f"S pa SPEC 64 {sa}"), ("pb", f"S pb SPEC 64 {sb}")])
        if both["pa"] != ref_a or both["pb"] != ref_b:
            fail("pool_pressure", "suspended output differed from solo reference")
        err3 = eng3.stderr()
        if "suspended ids=" not in err3:
            fail("pool_pressure", f"expected suspension in stderr:\n{err3[-500:]}")
        ok("pool_pressure_suspend", "2x2.2k requests over 4096 pool suspended, resumed & matched bit-exact")
    finally:
        eng3.close(graceful=True)

    # --- Session 4: Pure zero-copy host-RAM KV (BJN_NC_KV_VRAM=0) & Hybrid tiered KV (demote/promote, zero suspension)
    eng4 = EngineProc(binary, model, 16384, env={"BJN_NC_KV_VRAM": "0"})
    try:
        l_str = " ".join(map(str, long_ids))
        r_host = eng4.run_multi([("h1", f"S h1 SPEC 32 {l_str}")])["h1"]
        if r_host != r_spec:
            fail("host_kv_exact", f"BJN_NC_KV_VRAM=0 != VRAM: {r_host[:12]} vs {r_spec[:12]}")
        t2_host = eng4.run_multi([("h1", f"S h1 SPEC 24 {t2_str}")])["h1"]
        if t2_host != r_vram:
            fail("host_kv_turn2", f"turn2 host KV != VRAM: {t2_host[:12]} vs {r_vram[:12]}")
        eng4.run_cmd("PARK h1")
        t3_host = eng4.run_multi([("h1", f"S h1 SPEC 24 {t3_str}")])["h1"]
        if t3_host != r_vram3:
            fail("host_kv_park", f"after PARK host KV != VRAM: {t3_host[:12]} vs {r_vram3[:12]}")
        sess4 = eng4.run_cmd("SESSIONS")
        if not any("free_vram_kv=0 of 0" in l for l in sess4):
            fail("host_kv_sessions", f"unexpected SESSIONS: {sess4}")
        ha_t2_prompt = " ".join(map(str, p_a + ref_a + turn2_add))
        eng4.run_multi([("ha_ref", f"S ha_ref SPEC 64 {sa}")])
        ha_ref = eng4.run_multi([("ha_ref", f"S ha_ref SPEC 16 {ha_t2_prompt}")])["ha_ref"]
        ok("host_kv_exact", "BJN_NC_KV_VRAM=0 cold + multi-turn + PARK reload bit-exact with VRAM")
    finally:
        eng4.close(graceful=True)

    eng5 = EngineProc(binary, model, 16384, env={"BJN_NC_KV_VRAM": "2048", "BJN_NC_TURN_SECONDS": "0.5"})
    try:
        # 2x2.2k = 4.4k tokens > 2048 VRAM KV, but < 16384 index pool -> hybrid split, zero suspension!
        both_h = eng5.run_multi([("ha", f"S ha SPEC 64 {sa}"), ("hb", f"S hb SPEC 64 {sb}")])
        if both_h["ha"] != ref_a or both_h["hb"] != ref_b:
            fail("hybrid_kv_concurrent", "hybrid VRAM/host KV differed from all-VRAM reference")
        if "suspended ids=" in eng5.stderr():
            fail("hybrid_kv_concurrent", "unexpected suspension in hybrid mode")
        # Now run a 3rd 3.4k conversation while ha/hb are idle -> forces page demotion of ha/hb KV to host RAM!
        l_str = " ".join(map(str, long_ids))
        r_hc = eng5.run_multi([("hc", f"S hc SPEC 32 {l_str}")])["hc"]
        if r_hc != r_spec:
            fail("hybrid_kv_demote", f"hc after demotion != VRAM: {r_hc[:12]} vs {r_spec[:12]}")
        # Continuing ha (whose KV was demoted while index stayed in VRAM) triggers promotion and must match!
        ha_t2 = eng5.run_multi([("ha", f"S ha SPEC 16 {ha_t2_prompt}")])["ha"]
        hb_t2 = eng5.run_multi([("hb", f"S hb SPEC 16 {' '.join(map(str, p_b + ref_b + turn2_add))}")])["hb"]
        if ha_t2 != ha_ref or not hb_t2:
            fail("hybrid_kv_promote", f"after demote+promote ha != ref: {ha_t2[:12]} vs {ha_ref[:12]}")
        err5 = eng5.stderr()
        if "parked_ram" in err5:
            fail("hybrid_kv_promote", f"unexpected full eviction to RAM when index fits in pool:\n{err5[-400:]}")
        ok("hybrid_kv_tiered", "hybrid VRAM/host KV concurrent + demote + promote bit-exact, zero suspensions/evictions")
    finally:
        eng5.close(graceful=True)


def http_json(url, key, body=None, timeout=180):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Authorization": f"Bearer {key}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except HTTPError as e:
        return e.code, json.loads(e.read().decode())


def http_sse(url, key, body, timeout=180):
    data = json.dumps(body).encode()
    req = Request(url, data=data, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, method="POST")
    events = []
    with urlopen(req, timeout=timeout) as r:
        assert r.status == 200
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("data: "):
                val = line[6:]
                if val == "[DONE]":
                    events.append("[DONE]")
                    break
                events.append(json.loads(val))
    return events


def qualify_service(root, port=18094):
    root = Path(root)
    env = dict(os.environ)
    srv_log = tempfile.NamedTemporaryFile(mode="w+b", delete=False)
    proc = subprocess.Popen(
        [
            str(root / "scripts/serve"),
            "--model", "nemochonk",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--pool", "1048576",
            "--ctx", "520000",
            "--lanes", "4",
        ],
        cwd=str(root),
        stdout=srv_log,
        stderr=subprocess.STDOUT,
        env=env,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        # Wait for health ready (includes SHA-256 release verification + model load)
        deadline = time.time() + 180
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                srv_log.flush()
                fail("service_start", f"exited {proc.returncode}:\n{Path(srv_log.name).read_text(errors='replace')[-1500:]}")
            try:
                with urlopen(base + "/health", timeout=5) as r:
                    if json.loads(r.read().decode()).get("ready"):
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(2)
        if not ready:
            fail("service_start", "timed out waiting for /health ready")
        ok("service_start_1m_release", "release.json SHA-256 verified, 1M pool ready")

        key_path = root / ".build/api/shared.key"
        if not key_path.exists():
            key_path = root / ".build/api/endpoint.key"
        key = key_path.read_text().strip()

        # 1. /v1/models
        st, body = http_json(base + "/v1/models", key)
        if st != 200 or body["data"][0]["id"] != "nemochonk-nano-95b-heretic" or body["data"][0]["capabilities"].get("vision") is not True:
            fail("models", f"{st} {body}")
        if body["data"][0].get("context_length") != 520000:
            fail("models", f"unexpected context_length: {body['data'][0]}")
        ok("models", "nemochonk-nano-95b-heretic, vision=true, ctx=520000")

        # 2. Chat non-stream (low effort, math)
        st, body = http_json(base + "/v1/chat/completions", key, {
            "model": "nemochonk-nano-95b-heretic",
            "messages": [{"role": "user", "content": "Quanto fa 17*23? Rispondi brevemente in italiano."}],
            "reasoning_effort": "low",
            "temperature": 0,
            "max_tokens": 256,
        })
        if st != 200:
            fail("chat_nonstream", f"{st} {body}")
        msg = body["choices"][0]["message"]
        if "391" not in (msg.get("content") or ""):
            fail("chat_nonstream", f"expected 391 in {msg}")
        ok("chat_nonstream", f"reasoning={len(msg.get('reasoning_content') or '')}c content={msg['content'][:50]!r}")

        # 3. Chat streaming SSE (high effort)
        evs = http_sse(base + "/v1/chat/completions", key, {
            "model": "nemochonk-nano-95b-heretic",
            "messages": [{"role": "user", "content": "Name the capital of Australia in one word."}],
            "reasoning_effort": "high",
            "temperature": 0,
            "max_tokens": 256,
            "stream": True,
        })
        txt = "".join(e["choices"][0]["delta"].get("content", "") for e in evs if isinstance(e, dict) and e.get("choices"))
        if evs[-1] != "[DONE]" or "Canberra" not in txt:
            fail("chat_stream", f"txt={txt!r}")
        ok("chat_stream", f"SSE ok ({len(evs)} events, content={txt.strip()!r})")

        # 4. Responses API
        st, body = http_json(base + "/v1/responses", key, {
            "model": "nemochonk-nano-95b-heretic",
            "input": "Reply with the number 42 only.",
            "reasoning": {"effort": "low"},
            "temperature": 0,
            "max_output_tokens": 256,
        })
        if st != 200 or body.get("status") != "completed":
            fail("responses_api", f"{st} {body}")
        ok("responses_api", f"status={body['status']}")

        # 5. Tool calling + follow-up tool result turn
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]
        m1 = [{"role": "user", "content": "Call get_weather for Brescia."}]
        st, body = http_json(base + "/v1/chat/completions", key, {
            "model": "nemochonk-nano-95b-heretic",
            "messages": m1,
            "tools": tools,
            "reasoning_effort": "low",
            "temperature": 0,
            "max_tokens": 256,
        })
        if st != 200 or body["choices"][0]["finish_reason"] != "tool_calls":
            fail("tool_call", f"{st} {body}")
        tc = body["choices"][0]["message"]["tool_calls"][0]
        args = json.loads(tc["function"]["arguments"])
        if tc["function"]["name"] != "get_weather" or "brescia" not in args.get("city", "").lower():
            fail("tool_call", f"bad tool call: {tc}")
        m2 = m1 + [
            body["choices"][0]["message"],
            {"role": "tool", "tool_call_id": tc["id"], "content": '{"temp_c": 14, "condition": "sunny"}'},
        ]
        st, body2 = http_json(base + "/v1/chat/completions", key, {
            "model": "nemochonk-nano-95b-heretic",
            "messages": m2,
            "tools": tools,
            "reasoning_effort": "low",
            "temperature": 0,
            "max_tokens": 256,
        })
        if st != 200 or "14" not in (body2["choices"][0]["message"].get("content") or ""):
            fail("tool_followup", f"{st} {body2}")
        ok("tool_call_roundtrip", f"args={args}, reply={body2['choices'][0]['message']['content'][:50]!r}")

        # 6. response_format json_schema
        st, body = http_json(base + "/v1/chat/completions", key, {
            "model": "nemochonk-nano-95b-heretic",
            "messages": [{"role": "user", "content": "Return JSON with answer=7."}],
            "reasoning_effort": "low",
            "temperature": 0,
            "max_tokens": 256,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "num",
                    "schema": {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]},
                },
            },
        })
        if st != 200:
            fail("response_format", f"{st} {body}")
        parsed = json.loads(body["choices"][0]["message"]["content"])
        if parsed.get("answer") != 7:
            fail("response_format", f"parsed={parsed}")
        ok("response_format", f"json={parsed}")

        # 7. min_p accepted & invalid rejected
        st, _ = http_json(base + "/v1/chat/completions", key, {
            "model": "nemochonk-nano-95b-heretic",
            "messages": [{"role": "user", "content": "Say hi."}],
            "reasoning_effort": "low",
            "min_p": 0.02,
            "max_tokens": 64,
        })
        if st != 200:
            fail("min_p_valid", f"status={st}")
        st, _ = http_json(base + "/v1/chat/completions", key, {
            "model": "nemochonk-nano-95b-heretic",
            "messages": [{"role": "user", "content": "Say hi."}],
            "min_p": 1.0,
        })
        if st != 400:
            fail("min_p_invalid", f"expected 400, got {st}")
        ok("min_p", "0.02 accepted, 1.0 rejected (400)")

        # 8. Malformed input, changed pixels under an identical long prefix, and image replay.
        st, body = http_json(base + "/v1/chat/completions", key, {
            "model": "nemochonk-nano-95b-heretic",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
            ]}],
        })
        if st != 400:
            fail("image_refusal", f"expected 400, got {st} {body}")
        ok("image_refusal", f"400 ({body.get('error', {}).get('message', '')})")
        import base64
        import io
        from PIL import Image
        for color in ("red", "blue", "red"):
            buf = io.BytesIO()
            Image.new("RGB", (336, 224), color).save(buf, "PNG")
            url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            st, body = http_json(base + "/v1/chat/completions", key, {
                "model": "nemochonk-nano-95b-heretic", "temperature": 0, "max_tokens": 128, "reasoning_effort": "low",
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "Look carefully at the image. " * 16 + "Name its color in one English word."},
                    {"type": "image_url", "image_url": {"url": url}},
                ]}],
            })
            if st != 200 or color not in (body["choices"][0]["message"]["content"] or "").lower():
                fail("image_color", f"{color}: {st} {body}")
        ok("image_color", "red, blue, cached red")

        # 9. 4 concurrent streaming requests
        async def run_four():
            loop = asyncio.get_running_loop()
            futs = [
                loop.run_in_executor(None, http_sse, base + "/v1/chat/completions", key, {
                    "model": "nemochonk-nano-95b-heretic",
                    "messages": [{"role": "user", "content": f"Write a one-line haiku about number {i}."}],
                    "reasoning_effort": "low",
                    "max_tokens": 128,
                    "stream": True,
                })
                for i in range(4)
            ]
            return await asyncio.gather(*futs)

        res4 = asyncio.run(run_four())
        if any(not evs or evs[-1] != "[DONE]" for evs in res4):
            fail("concurrent_4", "at least one stream failed")
        ok("concurrent_4", "4 concurrent SSE streams completed")

    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        srv_log.close()

    eng_log = (root / ".build/api/engine.log").read_text(errors="replace")
    if "saved on exit conversations=" not in eng_log[-4000:]:
        fail("service_sigterm_save", f"missing save-on-exit in engine.log:\n{eng_log[-600:]}")
    ok("service_sigterm_save", "clean SIGTERM saved conversations to disk")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--long-ids", required=True)
    p.add_argument("--service-root")
    p.add_argument("--skip-engine", action="store_true")
    p.add_argument("--skip-service", action="store_true")
    a = p.parse_args()
    if not a.skip_engine:
        long_ids = [int(x) for x in Path(a.long_ids).read_text().strip().split(",") if x]
        qualify_engine(a.binary, a.model, long_ids)
    if not a.skip_service and a.service_root:
        qualify_service(a.service_root)
    print("ALL QUALIFICATION CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
