import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import concurrent.futures
import io
import socket
import struct
import time
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "deploy" if (ROOT / "deploy").is_dir() else ROOT))

import xflare_ops_console_cards as cc
import xflare_ops_console_ui as ui
import xflare_proxy_keys as pk
import xflare_ops_console as con
import xflare_dual_proxy as dp
import standalone_4x2_router as sr


class _MockBackendHandler(BaseHTTPRequestHandler):
    def log_message(self, *_a):
        pass

    def do_GET(self):
        if self.path == "/health":
            body = b'{"status":"ok"}'
        elif self.path == "/v1/models":
            body = json.dumps({"object": "list", "data": [{"id": "DeepSeek-V4.1-Flash", "object": "model"}]}).encode()
        elif self.path == "/metrics":
            m = getattr(self.server, "mock_metrics", {})
            lines = [f"{k} {v}" for k, v in m.items()]
            body = ("\n".join(lines) + "\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        else:
            body = b"{}"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(n) if n > 0 else b"{}"
        req = json.loads(raw)
        port = self.server.server_port
        if req.get("stream"):
            chunk1 = (
                f'data: {{"id":"c1","model":"DeepSeek-V4.1-Flash","backend":{port},'
                f'"choices":[{{"delta":{{"content":"ok"}}}}]}}\n\n'
            ).encode()
            chunk2 = b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                self.wfile.write(chunk1)
                self.wfile.flush()
                delay = float(req.get("_mock_stream_delay_s") or 0.0)
                if delay > 0:
                    deadline = time.monotonic() + delay
                    while time.monotonic() < deadline:
                        time.sleep(0.03)
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                self.wfile.write(chunk2)
                self.wfile.flush()
            except OSError:
                ev = getattr(self.server, "client_abort_event", None)
                if ev is not None:
                    ev.set()
        else:
            body = json.dumps({"id": "c1", "model": "DeepSeek-V4.1-Flash", "backend": port}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


class TestXFlareConsole4x2(unittest.TestCase):
    def test_1_single_4x2_card_and_defaults(self):
        self.assertEqual(len(cc.CARDS), 1)
        card = cc.get_card(cc.CARD_DS41_4X2_ID)
        self.assertIsNotNone(card)
        self.assertEqual(card["backend_ports"], [30001, 30002])
        self.assertEqual(len(card["instances"]), 2)
        defs = cc.get_default_options(cc.CARD_DS41_4X2_ID)
        self.assertEqual(defs["core_profile"], "tp4_12m")
        self.assertEqual(defs["host_kv_gib"], "512")

    def test_2_ui_templates(self):
        self.assertIn("4+4", ui.HTML_PAGE)
        self.assertIn("TP4+4", ui.HTML_PAGE)

    def test_3_tp8_router_sticky_keepalive_streaming_and_hotkey_reload(self):
        b1 = ThreadingHTTPServer(("127.0.0.1", 0), _MockBackendHandler)
        b2 = ThreadingHTTPServer(("127.0.0.1", 0), _MockBackendHandler)
        p1, p2 = b1.server_port, b2.server_port
        threading.Thread(target=b1.serve_forever, daemon=True).start()
        threading.Thread(target=b2.serve_forever, daemon=True).start()

        with tempfile.TemporaryDirectory() as td:
            mf = Path(td) / "router.key"
            mf.write_text("sk-xf-master-secret\n", encoding="utf-8")
            os.chmod(mf, 0o600)
            kf = Path(str(mf) + ".keys.json")
            store = pk.ProxyKeyStore(td, master_file=mf, keys_file=kf)

            probe = dp.BackendModeProbe(host="127.0.0.1", tp8_port=0, hf_ports=(p1, p2), cache_ttl_s=2.0)
            router = dp.HyperFlareDualRouter(ports=(p1, p2), max_inflight=24, max_skew=10)
            handler = sr.make_streaming_router_handler(probe, router, api_key="sk-xf-master-secret", api_keys_file=kf)
            srv = sr.StreamingRouterHTTPServer(("127.0.0.1", 0), handler)
            rport = srv.server_port
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                conn.request("GET", "/health")
                resp = conn.getresponse()
                hdata = json.loads(resp.read())
                self.assertEqual(resp.status, 200)
                self.assertTrue(hdata["backend_online"])
                self.assertEqual(hdata["backend_ports"], [p1, p2])

                conn.request("GET", "/v1/models")
                resp = conn.getresponse()
                resp.read()
                self.assertEqual(resp.status, 401)
                conn.close()

                # Hot-create sub-key -> immediately accepted over Keep-Alive!
                sub = store.create(name="sticky-test", days=7, max_requests=0)
                conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                hdrs = {"Authorization": f"Bearer {sub['key']}", "Content-Type": "application/json"}

                m1 = [
                    {"role": "system", "content": "Shared system prompt"},
                    {"role": "user", "content": "Session Alpha turn 1"},
                ]
                conn.request("POST", "/v1/chat/completions", body=json.dumps({"model": "DeepSeek-V4.1-Flash-1214", "messages": m1}), headers=hdrs)
                r1 = conn.getresponse()
                port_turn1 = int(r1.getheader("X-HF-Backend-Port"))
                d1 = json.loads(r1.read())
                self.assertEqual(r1.status, 200)
                self.assertEqual(d1["model"], "DeepSeek-V4.1-Flash-1214")

                # Turn 2 MUST hit the same TP4 backend with sticky_hit & SSE chunked streaming!
                m2 = m1 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "Session Alpha turn 2"}]
                conn.request("POST", "/v1/chat/completions", body=json.dumps({"model": "DeepSeek-V4.1-Flash-1214", "messages": m2, "stream": True}), headers=hdrs)
                r2 = conn.getresponse()
                port_turn2 = int(r2.getheader("X-HF-Backend-Port"))
                raw_sse = r2.read().decode()
                self.assertEqual(r2.status, 200)
                self.assertEqual(port_turn1, port_turn2)
                self.assertEqual(r2.getheader("X-HF-Route"), "sticky_hit")
                self.assertIn("DeepSeek-V4.1-Flash-1214", raw_sse)
                self.assertIn("[DONE]", raw_sse)

                conn.request("GET", "/health")
                h2 = json.loads(conn.getresponse().read())
                self.assertEqual(h2["router"]["hits"], 1)
                self.assertEqual(h2["router"]["misses"], 1)
                self.assertEqual(h2["auth_extra_keys"], 1)

                # Hot-delete sub-key -> instant 401 without router restart!
                store.delete(sub["id"])
                conn.request("GET", "/v1/models", headers={"Authorization": f"Bearer {sub['key']}"})
                r3 = conn.getresponse()
                r3.read()
                self.assertEqual(r3.status, 401)
                conn.close()
            finally:
                srv.shutdown()
                srv.server_close()
                b1.shutdown()
                b1.server_close()
                b2.shutdown()
                b2.server_close()

    def test_4_option_whitelist_and_matrix_schema(self):
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td) / "run"
            rd.mkdir()
            mgr = con.XFlareConsoleManager(
                repo_dir=ROOT,
                env_dir=Path(td),
                xflare_repo=Path(td),
                handover_dir=ROOT / "docs",
                run_dir=rd,
                router_key_file=rd / "router.key",
            )
            with self.assertRaises(ValueError):
                mgr._validate_options(cc.CARD_DS41_4X2_ID, {"lanes": "96; rm -rf /"})
            mx = mgr.load_ds41_matrix()
            self.assertGreaterEqual(len(mx["summary_rows"]), 10)
            self.assertEqual(mx["summary_rows"][1]["tp1"], "9,556")
            self.assertIn("待实测", mx["summary_rows"][1]["tp4"])

    def test_5_master_key_delete_blocked_via_manager(self):
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td) / "run"
            rd.mkdir()
            mf = rd / "router.key"
            mf.write_text("sk-xf-master\n", encoding="utf-8")
            mgr = con.XFlareConsoleManager(
                repo_dir=ROOT,
                env_dir=Path(td),
                xflare_repo=Path(td),
                run_dir=rd,
                router_key_file=mf,
            )
            with self.assertRaises(ValueError):
                mgr.delete_router_key("master")



    def test_6_base64_image_does_not_inflate_est_tokens_or_big_warm(self):
        fake_b64 = "A" * 800_000  # 800 KB Base64 image (~200K naive raw_len//4!)
        openai_vis = {
            "model": "DeepSeek-V4.1-Flash",
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "What color is this image?"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{fake_b64}"}},
                ]}
            ],
        }
        anth_vis = {
            "model": "DeepSeek-V4.1-Flash",
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "Describe this screenshot."},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": fake_b64}},
                ]}
            ],
        }
        est_oa = dp.estimate_text_tokens(openai_vis, len(json.dumps(openai_vis)))
        est_an = dp.estimate_text_tokens(anth_vis, len(json.dumps(anth_vis)))
        self.assertLess(est_oa, 2000)
        self.assertGreaterEqual(est_oa, 1024)
        self.assertLess(est_an, 2000)
        self.assertGreaterEqual(est_an, 1024)

        # Verify pure big text still triggers skew_exempt_tokens (>= 32K)
        big_text = {"messages": [{"role": "user", "content": "x" * 200_000}]}
        self.assertGreaterEqual(dp.estimate_text_tokens(big_text, 200_050), 49_000)

        # Verify Base64 multimodal warm hit STILL obeys max_skew (not falsely big_warm!)
        router = dp.HyperFlareDualRouter(ports=(30001, 30002), max_inflight=24, max_skew=4, skew_exempt_tokens=32_000)
        l0 = router.acquire("/v1/chat/completions", openai_vis, healthy_ports=[30001, 30002], raw_len=800_500)
        router.release(l0, ok=True)
        # Pile 5 requests on home backend so skew = 5 >= 4 while still below max_inflight=24
        home_idx = l0.index
        router._inflight_reqs[home_idx] = 5
        router._inflight_reqs[1 - home_idx] = 0
        l1 = router.acquire("/v1/chat/completions", openai_vis, healthy_ports=[30001, 30002], raw_len=800_500)
        self.assertEqual(l1.reason, "overload_fallback")
        self.assertEqual(l1.index, 1 - home_idx)
        router.release(l1, ok=True)

    def test_7_dynamic_system_prompt_nosys_fallback_and_short_turn1_guard(self):
        router = dp.HyperFlareDualRouter(ports=(30001, 30002), max_inflight=24, max_skew=10)
        long_u1 = "Please analyze the distributed consensus protocol in our production cluster and suggest concrete fault-tolerance improvements for 2026."

        # Turn 1 with timestamped system prompt v1
        p1 = {"messages": [{"role": "system", "content": "Time: 00:01:00"}, {"role": "user", "content": long_u1}]}
        l1 = router.acquire("/v1/chat/completions", p1, healthy_ports=[30001, 30002])
        home = l1.port
        router.release(l1, ok=True)

        # Parallel brand-new Turn 1 with SAME long_u1 but different system must NOT trigger nosys lookup!
        p1_other = {"messages": [{"role": "system", "content": "Other system prompt"}, {"role": "user", "content": long_u1}]}
        l1b = router.acquire("/v1/chat/completions", p1_other, healthy_ports=[30001, 30002])
        self.assertNotEqual(l1b.reason, "sticky_hit")
        router.release(l1b, ok=True)

        # Turn 2 of original session with MUTATED system prompt v2 -> rescued by nosys fallback!
        p2 = {"messages": [
            {"role": "system", "content": "Time: 00:02:15 (mutated)"},
            {"role": "user", "content": long_u1},
            {"role": "assistant", "content": "Here is my detailed consensus analysis..."},
            {"role": "user", "content": "Now explain Raft vs Paxos under network partition."},
        ]}
        l2 = router.acquire("/v1/chat/completions", p2, healthy_ports=[30001, 30002])
        self.assertEqual(l2.port, home)
        self.assertEqual(l2.reason, "sticky_hit")
        self.assertEqual(router.stats()["nosys_fallback_hits"], 1)
        router.release(l2, ok=True)

        # Short generic Turn 1 ("hi") must NOT hash at position 0, yet Turn 3 after unique assistant reply DOES stick!
        s1 = {"messages": [{"role": "system", "content": "Sys A t=1"}, {"role": "user", "content": "hi"}]}
        ls1 = router.acquire("/v1/chat/completions", s1, healthy_ports=[30001, 30002])
        router.release(ls1, ok=True)
        s2 = {"messages": [
            {"role": "system", "content": "Sys A t=2"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Unique assistant greeting #88219 for session A"},
            {"role": "user", "content": "Follow up question"},
        ]}
        ls2 = router.acquire("/v1/chat/completions", s2, healthy_ports=[30001, 30002])
        home_short = ls2.port
        router.release(ls2, ok=True)
        s3 = {"messages": s2["messages"] + [
            {"role": "assistant", "content": "Answer 2"},
            {"role": "user", "content": "Follow up 3"},
        ]}
        s3["messages"][0] = {"role": "system", "content": "Sys A t=3"}
        ls3 = router.acquire("/v1/chat/completions", s3, healthy_ports=[30001, 30002])
        self.assertEqual(ls3.port, home_short)
        self.assertEqual(ls3.reason, "sticky_hit")
        router.release(ls3, ok=True)

    def test_8_backend_metrics_kv_tiebreak_and_cost_aware_spill(self):
        now_box = [100.0]
        router = dp.HyperFlareDualRouter(
            ports=(30001, 30002), max_inflight=24, max_skew=10, skew_exempt_tokens=32_000, clock=lambda: now_box[0]
        )
        # Equal load (5 vs 5), but 30001 has 30% reclaimable KV vs 30002 only 1% -> new miss prefers 30001!
        router.update_backend_metrics(30001, active=5, pending=0, free_kv_tokens=1_500_000, cached_kv_tokens=2_000_000, total_kv_tokens=11_700_000)
        router.update_backend_metrics(30002, active=5, pending=0, free_kv_tokens=50_000, cached_kv_tokens=100_000, total_kv_tokens=11_700_000)
        for k in range(3):
            lk = router.acquire("/v1/chat/completions", {"messages": [{"role": "user", "content": f"fresh session {k}"}]}, healthy_ports=[30001, 30002])
            self.assertEqual(lk.port, 30001)
            router.release(lk, ok=True)

        # Warm 200K prefix on 30001: when 30001 has mild queue (active=24, pending=3 -> wait~1.8s < 8.0s recompute), STAY on 30001!
        big_200k = {"messages": [{"role": "user", "content": "B" * 800_000}]}
        lb = router.acquire("/v1/chat/completions", big_200k, healthy_ports=[30001, 30002], raw_len=800_100)
        self.assertEqual(lb.port, 30001)
        router.release(lb, ok=True)

        router.update_backend_metrics(30001, active=24, pending=3, free_kv_tokens=1_000_000, cached_kv_tokens=1_000_000, total_kv_tokens=11_700_000)
        router.update_backend_metrics(30002, active=10, pending=0, free_kv_tokens=5_000_000, cached_kv_tokens=2_000_000, total_kv_tokens=11_700_000)
        lb2 = router.acquire("/v1/chat/completions", big_200k, healthy_ports=[30001, 30002], raw_len=800_100)
        self.assertEqual(lb2.port, 30001)
        self.assertEqual(lb2.reason, "sticky_hit")
        router.release(lb2, ok=True)

        # Warm 35K prefix on 30001: wait~1.8s > 1.4s recompute -> Cost-Aware Spill to 30002!
        med_35k = {"messages": [{"role": "user", "content": "M" * 140_000}]}
        # Pin med_35k to 30001 first under balanced load
        router.update_backend_metrics(30001, active=1, pending=0, free_kv_tokens=5_000_000, cached_kv_tokens=2_000_000, total_kv_tokens=11_700_000)
        router.update_backend_metrics(30002, active=5, pending=0, free_kv_tokens=5_000_000, cached_kv_tokens=2_000_000, total_kv_tokens=11_700_000)
        lm1 = router.acquire("/v1/chat/completions", med_35k, healthy_ports=[30001, 30002], raw_len=140_100)
        self.assertEqual(lm1.port, 30001)
        router.release(lm1, ok=True)

        router.update_backend_metrics(30001, active=24, pending=3, free_kv_tokens=1_000_000, cached_kv_tokens=1_000_000, total_kv_tokens=11_700_000)
        router.update_backend_metrics(30002, active=10, pending=0, free_kv_tokens=5_000_000, cached_kv_tokens=2_000_000, total_kv_tokens=11_700_000)
        lm2 = router.acquire("/v1/chat/completions", med_35k, healthy_ports=[30001, 30002], raw_len=140_100)
        self.assertEqual(lm2.port, 30002)
        self.assertEqual(lm2.reason, "overload_fallback")
        self.assertGreaterEqual(router.stats()["cost_aware_spills"], 1)
        router.release(lm2, ok=True)

        # Dual-saturated skew: BOTH >= 24 (30001 has 24+15=39 vs 30002 24+2=26, delta=13 >= 10) -> small warm spills!
        small_warm = {"messages": [{"role": "user", "content": "small session pinned to 30001"}]}
        router.update_backend_metrics(30001, active=1, pending=0, free_kv_tokens=5_000_000, cached_kv_tokens=2_000_000, total_kv_tokens=11_700_000)
        router.update_backend_metrics(30002, active=5, pending=0, free_kv_tokens=5_000_000, cached_kv_tokens=2_000_000, total_kv_tokens=11_700_000)
        ls = router.acquire("/v1/chat/completions", small_warm, healthy_ports=[30001, 30002])
        self.assertEqual(ls.port, 30001)
        router.release(ls, ok=True)

        router.update_backend_metrics(30001, active=24, pending=15, free_kv_tokens=500_000, cached_kv_tokens=500_000, total_kv_tokens=11_700_000)
        router.update_backend_metrics(30002, active=24, pending=2, free_kv_tokens=2_000_000, cached_kv_tokens=2_000_000, total_kv_tokens=11_700_000)
        ls2 = router.acquire("/v1/chat/completions", small_warm, healthy_ports=[30001, 30002])
        self.assertEqual(ls2.port, 30002)
        self.assertEqual(ls2.reason, "overload_fallback")
        router.release(ls2, ok=True)

    def test_9_idle_keepalive_reset_active_disconnect_and_admin_drain(self):
        b1 = ThreadingHTTPServer(("127.0.0.1", 0), _MockBackendHandler)
        b2 = ThreadingHTTPServer(("127.0.0.1", 0), _MockBackendHandler)
        b1.mock_metrics = {
            "flare_active_requests": 2,
            "flare_pending_requests": 0,
            "flare_free_kv_tokens": 5_000_000,
            "flare_cached_kv_tokens": 2_000_000,
            "flare_total_kv_tokens": 11_700_000,
        }
        b2.mock_metrics = {
            "flare_active_requests": 2,
            "flare_pending_requests": 0,
            "flare_free_kv_tokens": 5_000_000,
            "flare_cached_kv_tokens": 2_000_000,
            "flare_total_kv_tokens": 11_700_000,
        }
        b1.client_abort_event = threading.Event()
        b2.client_abort_event = threading.Event()
        p1, p2 = b1.server_port, b2.server_port
        threading.Thread(target=b1.serve_forever, daemon=True).start()
        threading.Thread(target=b2.serve_forever, daemon=True).start()

        with tempfile.TemporaryDirectory() as td:
            mf = Path(td) / "router.key"
            mf.write_text("sk-master-admin\n", encoding="utf-8")
            kf = Path(str(mf) + ".keys.json")
            store = pk.ProxyKeyStore(td, master_file=mf, keys_file=kf)
            sub = store.create(name="non-admin-sub", days=1, max_requests=0)

            probe = dp.BackendModeProbe(host="127.0.0.1", tp8_port=0, hf_ports=(p1, p2), cache_ttl_s=2.0)
            router = dp.HyperFlareDualRouter(ports=(p1, p2), max_inflight=24, max_skew=10)
            handler = sr.make_streaming_router_handler(probe, router, api_key="sk-master-admin", api_keys_file=kf)
            srv = sr.StreamingRouterHTTPServer(("127.0.0.1", 0), handler)
            poller = sr._BackendMetricsPoller(host="127.0.0.1", ports=(p1, p2), router=router, interval_s=0.3)
            srv._metrics_poller = poller
            poller.poll_once()
            poller.start()
            rport = srv.server_port
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                # 1. Idle Keep-Alive RST -> silently absorbed & counted!
                s = socket.create_connection(("127.0.0.1", rport), timeout=5)
                s.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n")
                resp_raw = s.recv(8192)
                self.assertIn(b"200 OK", resp_raw)
                s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                s.close()
                time.sleep(0.15)

                # 2. Active mid-stream disconnect -> upstream closes & inflight drops to 0!
                s2 = socket.create_connection(("127.0.0.1", rport), timeout=5)
                req_body = json.dumps({
                    "model": "DeepSeek-V4.1-Flash",
                    "messages": [{"role": "user", "content": "stream abort test"}],
                    "stream": True,
                    "_mock_stream_delay_s": 2.0,
                }).encode()
                s2.sendall(
                    f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                    f"Authorization: Bearer sk-master-admin\r\n"
                    f"Content-Type: application/json\r\nContent-Length: {len(req_body)}\r\n\r\n".encode()
                    + req_body
                )
                first_chunk = s2.recv(4096)
                self.assertIn(b"200 OK", first_chunk)
                s2.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                s2.close()
                time.sleep(0.25)
                self.assertTrue(b1.client_abort_event.is_set() or b2.client_abort_event.is_set())

                # 3. Admin drain: sub-key must get 401; master key succeeds; draining last backend gets 409!
                c = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                c.request("POST", f"/admin/drain?port={p1}", headers={"Authorization": f"Bearer {sub['key']}"})
                r_unauth = c.getresponse()
                r_unauth.read()
                self.assertEqual(r_unauth.status, 401)

                m_hdrs = {"Authorization": "Bearer sk-master-admin", "Content-Type": "application/json"}
                c.request("POST", "/admin/drain", body=json.dumps({"port": p1}), headers=m_hdrs)
                r_dr = c.getresponse()
                d_dr = json.loads(r_dr.read())
                self.assertEqual(r_dr.status, 200)
                self.assertEqual(d_dr["drained_ports"], [p1])

                # Draining last healthy backend p2 without force -> 409 Conflict!
                c.request("POST", "/admin/drain", body=json.dumps({"port": p2}), headers=m_hdrs)
                r_409 = c.getresponse()
                r_409.read()
                self.assertEqual(r_409.status, 409)

                # All new traffic routes exclusively to p2 while p1 is drained
                for i in range(4):
                    c.request("POST", "/v1/chat/completions", body=json.dumps({
                        "model": "DeepSeek-V4.1-Flash",
                        "messages": [{"role": "user", "content": f"during drain {i}"}],
                    }), headers=m_hdrs)
                    rr = c.getresponse()
                    rr.read()
                    self.assertEqual(rr.status, 200)
                    self.assertEqual(int(rr.getheader("X-HF-Backend-Port")), p2)

                # Undrain p1
                c.request("POST", "/admin/undrain", body=json.dumps({"port": p1}), headers=m_hdrs)
                r_un = c.getresponse()
                d_un = json.loads(r_un.read())
                self.assertEqual(r_un.status, 200)
                self.assertEqual(d_un["drained_ports"], [])

                c.request("GET", "/health")
                h = json.loads(c.getresponse().read())
                self.assertEqual(h["router"]["inflight_reqs"], [0, 0])
                self.assertGreaterEqual(h["connection_stats"]["idle_keepalive_resets"], 1)
                self.assertGreaterEqual(h["connection_stats"]["active_client_disconnects"], 1)
                self.assertIn(str(p1), h["router"]["backend_metrics"])
                c.close()
            finally:
                srv.shutdown()
                srv.server_close()
                b1.shutdown()
                b1.server_close()
                b2.shutdown()
                b2.server_close()

    def test_10_console_kv_snapshot_backing_pages_128x(self):
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td) / "run"
            rd.mkdir()
            mgr = con.XFlareConsoleManager(
                repo_dir=ROOT,
                env_dir=Path(td),
                xflare_repo=Path(td),
                handover_dir=ROOT / "docs",
                run_dir=rd,
                router_key_file=rd / "router.key",
            )
            fake_scalars = {
                "flare_total_kv_tokens": 11_709_056.0,
                "flare_free_kv_tokens": 2_000_000.0,
                "flare_cached_kv_tokens": 2_500_000.0,
                "flare_snapshot_backing_pages": 50_000.0,
                "flare_kv_page_tokens": 128.0,
                "flare_active_requests": 4.0,
                "flare_free_request_slots": 20.0,
                "flare_pending_requests": 0.0,
            }
            mgr._detect_runtime_state = lambda: {
                "running_card": cc.CARD_DS41_4X2_ID,
                "router_health": {"online": True, "router": {"ports": [30001, 30002], "inflight_reqs": [4, 4]}},
                "p30001": True,
                "p30002": True,
            }
            mgr._parse_prometheus_metrics = lambda _port: {"scalars": dict(fake_scalars), "spec_depth": {}}
            mgr.gpu_telemetry = lambda: []
            snap = mgr._sample_monitor_once(persist=False)
            # 2 nodes x 50,000 pages x 128 tok/page = 12.80M snap_m; active = 2*(11.709-2.0-2.5-6.4) = 1.62M!
            self.assertAlmostEqual(snap["kv"]["snap_m"], 12.8, places=2)
            self.assertAlmostEqual(snap["kv"]["active_m"], 1.62, places=2)
            self.assertAlmostEqual(snap["kv"]["cached_m"], 5.0, places=2)
            self.assertAlmostEqual(snap["kv"]["free_m"], 4.0, places=2)

    def test_11_simulated_64_client_gateway_stress(self):
        b1 = ThreadingHTTPServer(("127.0.0.1", 0), _MockBackendHandler)
        b2 = ThreadingHTTPServer(("127.0.0.1", 0), _MockBackendHandler)
        b1.mock_metrics = {"flare_active_requests": 0, "flare_pending_requests": 0, "flare_free_kv_tokens": 6_000_000, "flare_cached_kv_tokens": 2_000_000, "flare_total_kv_tokens": 11_700_000}
        b2.mock_metrics = {"flare_active_requests": 0, "flare_pending_requests": 0, "flare_free_kv_tokens": 6_000_000, "flare_cached_kv_tokens": 2_000_000, "flare_total_kv_tokens": 11_700_000}
        p1, p2 = b1.server_port, b2.server_port
        threading.Thread(target=b1.serve_forever, daemon=True).start()
        threading.Thread(target=b2.serve_forever, daemon=True).start()

        probe = dp.BackendModeProbe(host="127.0.0.1", tp8_port=0, hf_ports=(p1, p2), cache_ttl_s=5.0)
        router = dp.HyperFlareDualRouter(ports=(p1, p2), max_inflight=24, max_skew=10)
        handler = sr.make_streaming_router_handler(probe, router, api_key="sk-sim-stress")
        srv = sr.StreamingRouterHTTPServer(("127.0.0.1", 0), handler)
        rport = srv.server_port
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            b64_img = "B" * 200_000

            def worker(wid: int) -> tuple[int, int]:
                c = http.client.HTTPConnection("127.0.0.1", rport, timeout=15)
                hdrs = {"Authorization": "Bearer sk-sim-stress", "Content-Type": "application/json"}
                u1 = f"Worker-{wid:03d}: deeply analyze multi-turn agent state caching and kv reuse across dual TP4 instances."
                ports_seen = []
                # Turn 1 (normal or multimodal)
                content1 = (
                    [{"type": "text", "text": u1}, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}}]
                    if wid % 4 == 0
                    else u1
                )
                m1 = [{"role": "system", "content": f"Sys v1 w={wid}"}, {"role": "user", "content": content1}]
                c.request("POST", "/v1/chat/completions", body=json.dumps({"model": "DeepSeek-V4.1-Flash", "messages": m1}), headers=hdrs)
                r1 = c.getresponse()
                r1.read()
                assert r1.status == 200
                ports_seen.append(int(r1.getheader("X-HF-Backend-Port")))

                # Turn 2: half mutate system prompt (tests nosys rescue!), half keep system prompt, SSE streaming!
                sys2 = f"Sys v2 mutated w={wid}" if wid % 2 == 0 else f"Sys v1 w={wid}"
                m2 = [{"role": "system", "content": sys2}, {"role": "user", "content": content1}, {"role": "assistant", "content": f"Reply {wid}"}, {"role": "user", "content": "Turn 2"}]
                c.request("POST", "/v1/chat/completions", body=json.dumps({"model": "DeepSeek-V4.1-Flash", "messages": m2, "stream": True}), headers=hdrs)
                r2 = c.getresponse()
                raw2 = r2.read()
                assert r2.status == 200 and b"[DONE]" in raw2
                ports_seen.append(int(r2.getheader("X-HF-Backend-Port")))
                c.close()
                return ports_seen[0], ports_seen[1]

            with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
                results = list(ex.map(worker, range(64)))

            # Every single one of 64 sessions stuck to its home backend on Turn 2 (even mutated system & Base64 vision!)
            same_home = sum(1 for a, b in results if a == b)
            self.assertGreaterEqual(same_home, 60)

            # Check A/B balance & 0 inflight leak
            cnt_p1 = sum(1 for a, _ in results if a == p1)
            cnt_p2 = sum(1 for a, _ in results if a == p2)
            self.assertLessEqual(abs(cnt_p1 - cnt_p2), 16)

            c = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
            c.request("GET", "/health")
            h = json.loads(c.getresponse().read())
            c.close()
            self.assertEqual(h["router"]["inflight_reqs"], [0, 0])
            self.assertGreaterEqual(h["router"]["nosys_fallback_hits"], 28)
            self.assertEqual(h["router"]["miss_reasons"]["multi_turn_miss"], 0)
        finally:
            srv.shutdown()
            srv.server_close()
            b1.shutdown()
            b1.server_close()
            b2.shutdown()
            b2.server_close()


if __name__ == "__main__":
    unittest.main()
