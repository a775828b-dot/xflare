import concurrent.futures
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import socket
import struct
import sys
import tempfile
import threading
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
            body = json.dumps({"path": self.path, "backend": self.server.server_port}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if getattr(self.server, "drop_post", False):
            self.close_connection = True
            try:
                self.connection.close()
            except OSError:
                pass
            return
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
        self.assertIn("XFlare Ops Console", ui.HTML_PAGE)

    def test_3_xflare_router_sticky_keepalive_streaming_and_hotkey_reload(self):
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
                port_turn1 = int(r1.getheader("X-XFlare-Backend-Port"))
                d1 = json.loads(r1.read())
                self.assertEqual(r1.status, 200)
                self.assertEqual(d1["model"], "DeepSeek-V4.1-Flash-1214")

                # Turn 2 MUST hit the same TP4 backend with sticky_hit & SSE chunked streaming!
                m2 = m1 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "Session Alpha turn 2"}]
                conn.request("POST", "/v1/chat/completions", body=json.dumps({"model": "DeepSeek-V4.1-Flash-1214", "messages": m2, "stream": True}), headers=hdrs)
                r2 = conn.getresponse()
                port_turn2 = int(r2.getheader("X-XFlare-Backend-Port"))
                raw_sse = r2.read().decode()
                self.assertEqual(r2.status, 200)
                self.assertEqual(port_turn1, port_turn2)
                self.assertEqual(r2.getheader("X-XFlare-Route"), "sticky_hit")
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
        fake_b64 = "A" * 800_000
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

        big_text = {"messages": [{"role": "user", "content": "x" * 200_000}]}
        self.assertGreaterEqual(dp.estimate_text_tokens(big_text, 200_050), 49_000)

        router = dp.HyperFlareDualRouter(ports=(30001, 30002), max_inflight=24, max_skew=4, skew_exempt_tokens=32_000)
        l0 = router.acquire("/v1/chat/completions", openai_vis, healthy_ports=[30001, 30002], raw_len=800_500)
        router.release(l0, ok=True)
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

        p1 = {"messages": [{"role": "system", "content": "Time: 00:01:00"}, {"role": "user", "content": long_u1}]}
        l1 = router.acquire("/v1/chat/completions", p1, healthy_ports=[30001, 30002])
        home = l1.port
        router.release(l1, ok=True)

        p1_other = {"messages": [{"role": "system", "content": "Other system prompt"}, {"role": "user", "content": long_u1}]}
        l1b = router.acquire("/v1/chat/completions", p1_other, healthy_ports=[30001, 30002])
        self.assertNotEqual(l1b.reason, "sticky_hit")
        router.release(l1b, ok=True)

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
        router.update_backend_metrics(30001, active=5, pending=0, free_kv_tokens=1_500_000, cached_kv_tokens=2_000_000, total_kv_tokens=11_700_000)
        router.update_backend_metrics(30002, active=5, pending=0, free_kv_tokens=50_000, cached_kv_tokens=100_000, total_kv_tokens=11_700_000)
        for k in range(3):
            lk = router.acquire("/v1/chat/completions", {"messages": [{"role": "user", "content": f"fresh session {k}"}]}, healthy_ports=[30001, 30002])
            self.assertEqual(lk.port, 30001)
            router.release(lk, ok=True)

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

        med_35k = {"messages": [{"role": "user", "content": "M" * 140_000}]}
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
                s = socket.create_connection(("127.0.0.1", rport), timeout=5)
                s.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n")
                resp_raw = s.recv(8192)
                self.assertIn(b"200 OK", resp_raw)
                s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                s.close()
                time.sleep(0.15)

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

                c = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                c.request("POST", f"/admin/drain?port={p1}", headers={"Authorization": f"Bearer {sub['key']}"})
                r_unauth = c.getresponse()
                r_unauth.read()
                self.assertEqual(r_unauth.status, 401)
                c.close()

                c = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                m_hdrs = {"Authorization": "Bearer sk-master-admin", "Content-Type": "application/json"}
                c.request("POST", "/admin/drain", body=json.dumps({"port": p1}), headers=m_hdrs)
                r_dr = c.getresponse()
                d_dr = json.loads(r_dr.read())
                self.assertEqual(r_dr.status, 200)
                self.assertEqual(d_dr["drained_ports"], [p1])

                c.request("POST", "/admin/drain", body=json.dumps({"port": p2}), headers=m_hdrs)
                r_409 = c.getresponse()
                r_409.read()
                self.assertEqual(r_409.status, 409)

                for i in range(4):
                    c.request("POST", "/v1/chat/completions", body=json.dumps({
                        "model": "DeepSeek-V4.1-Flash",
                        "messages": [{"role": "user", "content": f"during drain {i}"}],
                    }), headers=m_hdrs)
                    rr = c.getresponse()
                    rr.read()
                    self.assertEqual(rr.status, 200)
                    self.assertEqual(int(rr.getheader("X-XFlare-Backend-Port")), p2)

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
                ports_seen.append(int(r1.getheader("X-XFlare-Backend-Port")))

                sys2 = f"Sys v2 mutated w={wid}" if wid % 2 == 0 else f"Sys v1 w={wid}"
                m2 = [{"role": "system", "content": sys2}, {"role": "user", "content": content1}, {"role": "assistant", "content": f"Reply {wid}"}, {"role": "user", "content": "Turn 2"}]
                c.request("POST", "/v1/chat/completions", body=json.dumps({"model": "DeepSeek-V4.1-Flash", "messages": m2, "stream": True}), headers=hdrs)
                r2 = c.getresponse()
                raw2 = r2.read()
                assert r2.status == 200 and b"[DONE]" in raw2
                ports_seen.append(int(r2.getheader("X-XFlare-Backend-Port")))
                c.close()
                return ports_seen[0], ports_seen[1]

            with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
                results = list(ex.map(worker, range(64)))

            same_home = sum(1 for a, b in results if a == b)
            self.assertGreaterEqual(same_home, 60)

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

    def test_12_non_ascii_query_value_error_returns_400_without_inflight_leak(self):
        b1 = ThreadingHTTPServer(("127.0.0.1", 0), _MockBackendHandler)
        b2 = ThreadingHTTPServer(("127.0.0.1", 0), _MockBackendHandler)
        p1, p2 = b1.server_port, b2.server_port
        threading.Thread(target=b1.serve_forever, daemon=True).start()
        threading.Thread(target=b2.serve_forever, daemon=True).start()

        probe = dp.BackendModeProbe(host="127.0.0.1", tp8_port=0, hf_ports=(p1, p2), cache_ttl_s=5.0)
        router = dp.HyperFlareDualRouter(ports=(p1, p2), max_inflight=4, max_skew=2)
        handler = sr.make_streaming_router_handler(probe, router, api_key="sk-leak-test")
        srv = sr.StreamingRouterHTTPServer(("127.0.0.1", 0), handler)
        rport = srv.server_port
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            # Send 6 raw HTTP requests with non-ASCII UTF-8 bytes in the query string (> max_inflight=4).
            for _ in range(6):
                s = socket.create_connection(("127.0.0.1", rport), timeout=5)
                raw_req = (
                    "GET /v1/models?tag=中文测试 HTTP/1.1\r\n"
                    "Host: 127.0.0.1\r\n"
                    "Authorization: Bearer sk-leak-test\r\n\r\n"
                ).encode("utf-8")
                s.sendall(raw_req)
                resp = s.recv(4096)
                s.close()
                self.assertIn(b"400 ", resp)

            # Verify zero inflight request/token leaks!
            self.assertEqual(router._inflight_reqs, [0, 0])
            self.assertEqual(router._inflight_tokens, [0, 0])
        finally:
            srv.shutdown()
            srv.server_close()
            b1.shutdown()
            b1.server_close()
            b2.shutdown()
            b2.server_close()

    def test_13_fail_closed_authorizer_and_max_requests_quota(self):
        with tempfile.TemporaryDirectory() as td:
            missing_kf = Path(td) / "missing.keys.json"
            # Auth configured via keys_file with no master_key MUST fail closed when missing, empty, or corrupt!
            auth_missing = sr.ApiKeyAuthorizer(master_key=None, keys_file=missing_kf)
            self.assertTrue(auth_missing.enabled)
            self.assertFalse(auth_missing.verify(""))
            self.assertFalse(auth_missing.verify("sk-anything"))

            missing_kf.write_text('{"version": 1, "keys": []}\n', encoding="utf-8")
            self.assertFalse(auth_missing.verify("sk-anything"))

            missing_kf.write_text("{corrupt-json", encoding="utf-8")
            self.assertFalse(auth_missing.verify("sk-anything"))

            # Enforce max_requests quota over HTTP router
            b1 = ThreadingHTTPServer(("127.0.0.1", 0), _MockBackendHandler)
            threading.Thread(target=b1.serve_forever, daemon=True).start()
            mf = Path(td) / "router.key"
            mf.write_text("sk-master-q\n", encoding="utf-8")
            kf = Path(str(mf) + ".keys.json")
            store = pk.ProxyKeyStore(td, master_file=mf, keys_file=kf)
            limited = store.create(name="quota-2", days=1, max_requests=2)

            probe = dp.BackendModeProbe(host="127.0.0.1", tp8_port=0, hf_ports=(b1.server_port,), cache_ttl_s=5.0)
            router = dp.HyperFlareDualRouter(ports=(b1.server_port,), max_inflight=16, max_skew=4)
            handler = sr.make_streaming_router_handler(probe, router, api_key="sk-master-q", api_keys_file=kf)
            srv = sr.StreamingRouterHTTPServer(("127.0.0.1", 0), handler)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                for idx in range(2):
                    c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
                    c.request("GET", "/v1/models", headers={"Authorization": f"Bearer {limited['key']}"})
                    r = c.getresponse()
                    r.read()
                    c.close()
                    self.assertEqual(r.status, 200, f"request {idx + 1} should pass")

                # 3rd request exceeds max_requests=2 -> rejected with 429 (or 402)!
                c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
                c.request("GET", "/v1/models", headers={"Authorization": f"Bearer {limited['key']}"})
                r3 = c.getresponse()
                r3.read()
                c.close()
                self.assertIn(r3.status, (402, 429))

                # Master key remains unaffected
                c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
                c.request("GET", "/v1/models", headers={"Authorization": "Bearer sk-master-q"})
                rm = c.getresponse()
                rm.read()
                c.close()
                self.assertEqual(rm.status, 200)
            finally:
                srv.shutdown()
                srv.server_close()
                b1.shutdown()
                b1.server_close()

    def test_14_retry_exclude_ports_failover_and_stale_while_revalidate(self):
        b1 = ThreadingHTTPServer(("127.0.0.1", 0), _MockBackendHandler)
        b2 = ThreadingHTTPServer(("127.0.0.1", 0), _MockBackendHandler)
        p1, p2 = b1.server_port, b2.server_port
        threading.Thread(target=b1.serve_forever, daemon=True).start()
        threading.Thread(target=b2.serve_forever, daemon=True).start()

        probe = dp.BackendModeProbe(
            host="127.0.0.1", tp8_port=0, hf_ports=(p1, p2), cache_ttl_s=10.0, fail_threshold=2
        )
        router = dp.HyperFlareDualRouter(ports=(p1, p2), max_inflight=24, max_skew=10)
        handler = sr.make_streaming_router_handler(probe, router, api_key="sk-failover", upstream_timeout_s=1.0)
        srv = sr.StreamingRouterHTTPServer(("127.0.0.1", 0), handler)
        rport = srv.server_port
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            hdrs = {"Authorization": "Bearer sk-failover", "Content-Type": "application/json"}
            c = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
            msgs = [{"role": "user", "content": "Pin session to one backend before simulating drop_post"}]
            c.request("POST", "/v1/chat/completions", body=json.dumps({"model": "DeepSeek-V4.1-Flash", "messages": msgs}), headers=hdrs)
            r1 = c.getresponse()
            home_port = int(r1.getheader("X-XFlare-Backend-Port"))
            r1.read()
            self.assertEqual(r1.status, 200)

            # Break POST on the pinned home backend while its /health & /v1/models remain 200 OK!
            # Without `exclude_ports=tried_ports`, probe.detect() still returns [p1, p2] and attempt==1
            # would hit the broken sticky home backend a second time and fail with 502!
            broken_srv = b1 if home_port == p1 else b2
            surviving_port = p2 if home_port == p1 else p1
            broken_srv.drop_post = True

            msgs2 = msgs + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "Turn 2 failover"}]
            c.request("POST", "/v1/chat/completions", body=json.dumps({"model": "DeepSeek-V4.1-Flash", "messages": msgs2}), headers=hdrs)
            r2 = c.getresponse()
            r2.read()
            c.close()
            self.assertEqual(r2.status, 200)
            self.assertEqual(int(r2.getheader("X-XFlare-Backend-Port")), surviving_port)
            self.assertEqual(router._inflight_reqs, [0, 0])

            # Verify probe.invalidate() preserves `_cached` for stale-while-revalidate while refreshing!
            probe.invalidate()
            self.assertIsNotNone(probe._cached)
            self.assertEqual(probe._cached_at, 0.0)
            with probe._lock:
                probe._refreshing = True
            try:
                swr = probe.detect()
                self.assertTrue(swr["online"])
                self.assertEqual(swr["ports"], [p1, p2])
            finally:
                with probe._lock:
                    probe._refreshing = False
        finally:
            srv.shutdown()
            srv.server_close()
            b1.shutdown()
            b1.server_close()
            b2.shutdown()
            b2.server_close()

    def test_15_http_framing_smuggling_chunked_eof_traversal_and_rewriter_hygiene(self):
        b1 = ThreadingHTTPServer(("127.0.0.1", 0), _MockBackendHandler)
        p1 = b1.server_port
        threading.Thread(target=b1.serve_forever, daemon=True).start()

        probe = dp.BackendModeProbe(host="127.0.0.1", tp8_port=0, hf_ports=(p1,), cache_ttl_s=5.0)
        router = dp.HyperFlareDualRouter(ports=(p1,), max_inflight=16, max_skew=4)
        handler = sr.make_streaming_router_handler(probe, router, api_key="sk-frame")
        srv = sr.StreamingRouterHTTPServer(("127.0.0.1", 0), handler)
        rport = srv.server_port
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        dp_srv, _, dp_port = dp.start_standalone_dual_proxy(probe, router, api_key="sk-frame")
        try:
            # 1. Both Content-Length and Transfer-Encoding -> 400 Bad Request + Connection: close
            s = socket.create_connection(("127.0.0.1", rport), timeout=5)
            s.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Authorization: Bearer sk-frame\r\n"
                b"Content-Length: 2\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
                b"0\r\n\r\n"
            )
            raw_cl_te = s.recv(4096)
            s.close()
            self.assertIn(b"400 ", raw_cl_te)
            self.assertIn(b"connection: close", raw_cl_te.lower())

            # 2. Multiple conflicting Content-Length headers -> 400 Bad Request
            s = socket.create_connection(("127.0.0.1", rport), timeout=5)
            s.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Authorization: Bearer sk-frame\r\n"
                b"Content-Length: 2\r\n"
                b"Content-Length: 5\r\n\r\n{}"
            )
            raw_dup_cl = s.recv(4096)
            s.close()
            self.assertIn(b"400 ", raw_dup_cl)

            # 3. Incomplete chunked body (EOF after `0\r\n` without terminating `\r\n`) -> 400
            s = socket.create_connection(("127.0.0.1", rport), timeout=5)
            s.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Authorization: Bearer sk-frame\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
                b"2\r\n{}\r\n0\r\n"
            )
            s.shutdown(socket.SHUT_WR)
            raw_trunc_chunk = s.recv(4096)
            s.close()
            self.assertIn(b"400 ", raw_trunc_chunk)

            # 4. Path traversal `/v1/%2e%2e/metrics` rejected on BOTH routers!
            for port in (rport, dp_port):
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", "/v1/%2e%2e/metrics", headers={"Authorization": "Bearer sk-frame"})
                rt = c.getresponse()
                rt.read()
                c.close()
                self.assertEqual(rt.status, 404)

            # 5. Standard non-aliased 200 OK JSON preserves Content-Length & avoids duplicate Date/Server headers
            c = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
            c.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps({"model": "DeepSeek-V4.1-Flash", "messages": [{"role": "user", "content": "hi"}]}),
                headers={"Authorization": "Bearer sk-frame", "Content-Type": "application/json"},
            )
            rj = c.getresponse()
            body_j = rj.read()
            self.assertEqual(rj.status, 200)
            self.assertEqual(rj.getheader("Content-Length"), str(len(body_j)))
            self.assertIsNone(rj.getheader("Transfer-Encoding"))
            self.assertEqual(len(rj.msg.get_all("Server") or []), 1)
            self.assertEqual(len(rj.msg.get_all("Date") or []), 1)

            # 6. /healthz + auth-gated /status and /metrics
            c.request("GET", "/healthz")
            rhz = c.getresponse()
            rhz.read()
            self.assertEqual(rhz.status, 200)

            c.request("GET", "/status")
            rst_unauth = c.getresponse()
            rst_unauth.read()
            self.assertEqual(rst_unauth.status, 401)
            c.close()

            c = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
            c.request("GET", "/status", headers={"Authorization": "Bearer sk-frame"})
            rst = c.getresponse()
            st_data = json.loads(rst.read())
            self.assertEqual(rst.status, 200)
            self.assertTrue(st_data["ok"])

            c.request("GET", "/metrics", headers={"Authorization": "Bearer sk-frame"})
            rmet = c.getresponse()
            met_txt = rmet.read().decode()
            c.close()
            self.assertEqual(rmet.status, 200)
            self.assertIn("xflare_router_hits_total", met_txt)

            # 7. LineBufferedModelRewriter quote-injection safety, control-char rejection, & buffer cap
            inj = 'evil","injected":true,"x":"'
            rew = dp.LineBufferedModelRewriter("DeepSeek-V4.1-Flash", inj, max_buf_bytes=512)
            out = rew.feed(b'{"id":"1","model":"DeepSeek-V4.1-Flash","pad":"' + (b"a" * 700)) + rew.flush() + b'"}'
            parsed_out = json.loads(out)
            self.assertNotIn("injected", parsed_out)
            self.assertEqual(parsed_out["model"], inj)

            ctrl_rew = dp.LineBufferedModelRewriter("DeepSeek-V4.1-Flash", "bad\nmodel")
            self.assertFalse(ctrl_rew.active)

            # 8. 512-message hash cap
            many_msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}" * 20} for i in range(1500)]
            self.assertLessEqual(len(dp.extract_prefix_hashes({"messages": many_msgs}, "/v1/chat/completions")), 512)
            nosys, _ = dp.extract_nosys_fallback_hashes({"messages": many_msgs}, "/v1/chat/completions")
            self.assertLessEqual(len(nosys), 512)
        finally:
            dp_srv.shutdown()
            dp_srv.server_close()
            srv.shutdown()
            srv.server_close()
            b1.shutdown()
            b1.server_close()

    def test_16_console_dns_rebinding_host_csrf_and_body_cap(self):
        old_no_auth = os.environ.pop("XFLARE_CONSOLE_NO_AUTH", None)
        old_mon = os.environ.get("XFLARE_MONITOR_AUTOSTART")
        os.environ["XFLARE_MONITOR_AUTOSTART"] = "0"
        try:
            with tempfile.TemporaryDirectory() as td:
                rd = Path(td) / "run"
                rd.mkdir()
                mgr = con.XFlareConsoleManager(
                    repo_dir=ROOT,
                    env_dir=Path(td),
                    xflare_repo=Path(td),
                    handover_dir=ROOT / "docs",
                    console_bind_host="127.0.0.1",
                    run_dir=rd,
                )
                self.assertTrue(mgr.auth_enabled)
                srv = con.ReusableThreadingHTTPServer(("127.0.0.1", 0), con.make_console_handler(mgr))
                cport = srv.server_port
                threading.Thread(target=srv.serve_forever, daemon=True).start()
                try:
                    tok = mgr.auth_token()

                    # 1. DNS Rebinding Host header -> 403 Forbidden (even with valid token!)
                    c = http.client.HTTPConnection("127.0.0.1", cport, timeout=5)
                    c.putrequest("GET", "/api/proxy", skip_host=True)
                    c.putheader("Host", f"evil-rebind.attacker.example:{cport}")
                    c.putheader("Authorization", f"Bearer {tok}")
                    c.endheaders()
                    r_rebind = c.getresponse()
                    r_rebind.read()
                    c.close()
                    self.assertEqual(r_rebind.status, 403)

                    # 2. Cross-Origin POST -> 403 Forbidden
                    c = http.client.HTTPConnection("127.0.0.1", cport, timeout=5)
                    c.request(
                        "POST",
                        "/api/monitor/reset",
                        body="{}",
                        headers={
                            "Authorization": f"Bearer {tok}",
                            "Content-Type": "application/json",
                            "Origin": "http://evil.attacker.example",
                        },
                    )
                    r_origin = c.getresponse()
                    r_origin.read()
                    c.close()
                    self.assertEqual(r_origin.status, 403)

                    # 3. Cross-site Sec-Fetch-Site POST -> 403 Forbidden
                    c = http.client.HTTPConnection("127.0.0.1", cport, timeout=5)
                    c.request(
                        "POST",
                        "/api/monitor/reset",
                        body="{}",
                        headers={
                            "Authorization": f"Bearer {tok}",
                            "Content-Type": "application/json",
                            "Sec-Fetch-Site": "cross-site",
                        },
                    )
                    r_sfs = c.getresponse()
                    r_sfs.read()
                    c.close()
                    self.assertEqual(r_sfs.status, 403)

                    # 4. Simple-POST CSRF with Content-Type: text/plain -> blocked (415)
                    c = http.client.HTTPConnection("127.0.0.1", cport, timeout=5)
                    c.request(
                        "POST",
                        "/api/monitor/reset",
                        body="{}",
                        headers={"Authorization": f"Bearer {tok}", "Content-Type": "text/plain"},
                    )
                    r_ct = c.getresponse()
                    r_ct.read()
                    c.close()
                    self.assertIn(r_ct.status, (403, 415))

                    # 5. Pre-auth oversized Content-Length (> 1 MiB) -> 413
                    s = socket.create_connection(("127.0.0.1", cport), timeout=5)
                    s.sendall(
                        f"POST /auth/login HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{cport}\r\n"
                        f"Content-Type: application/json\r\n"
                        f"Content-Length: 2097152\r\n\r\n".encode("ascii")
                    )
                    raw_413 = s.recv(4096)
                    s.close()
                    self.assertIn(b"413 ", raw_413)

                    # 6. Legitimate Same-Origin JSON POST succeeds with 200 OK
                    c = http.client.HTTPConnection("127.0.0.1", cport, timeout=5)
                    c.request(
                        "POST",
                        "/api/monitor/reset",
                        body="{}",
                        headers={
                            "Authorization": f"Bearer {tok}",
                            "Content-Type": "application/json",
                            "Origin": f"http://127.0.0.1:{cport}",
                            "Sec-Fetch-Site": "same-origin",
                        },
                    )
                    r_ok = c.getresponse()
                    r_ok.read()
                    c.close()
                    self.assertEqual(r_ok.status, 200)
                finally:
                    srv.shutdown()
                    srv.server_close()
        finally:
            if old_no_auth is not None:
                os.environ["XFLARE_CONSOLE_NO_AUTH"] = old_no_auth
            if old_mon is None:
                os.environ.pop("XFLARE_MONITOR_AUTOSTART", None)
            else:
                os.environ["XFLARE_MONITOR_AUTOSTART"] = old_mon

    def test_17_ui_esc_single_quote_xss_and_no_inline_onclick(self):
        escaped = ui.esc_html("x'y\"z`w<a>&b")
        self.assertEqual(escaped, "x&#39;y&quot;z&#96;w&lt;a&gt;&amp;b")

        # Verify JS `esc` escapes `&`, `<`, `>`, `"`, `'` (`&#39;`), and `` ` `` (`&#96;`)
        self.assertIn("&#39;", ui.HTML_PAGE)
        self.assertIn("&#96;", ui.HTML_PAGE)
        self.assertNotIn("onclick=", ui.HTML_PAGE)
        self.assertIn('<code id="pa-base-url">http://127.0.0.1:8000/v1</code>', ui.HTML_PAGE)
        self.assertIn("window.location.hostname", ui.HTML_PAGE)
        ipv4s = set(re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", ui.HTML_PAGE))
        self.assertTrue(ipv4s.issubset({"127.0.0.1", "0.0.0.0"}), f"unexpected IPv4s in UI: {ipv4s}")

        # ProxyKeyStore.create rejects XSS/quote metacharacters in key names
        with tempfile.TemporaryDirectory() as td:
            store = pk.ProxyKeyStore(td)
            for bad_name in ("x');alert(1)//", "<img src=x onerror=1>", "bad`tick`name"):
                with self.assertRaises(ValueError):
                    store.create(name=bad_name, days=1)

    def test_18_unified_router_key_init_and_shell_defaults(self):
        old_mon = os.environ.get("XFLARE_MONITOR_AUTOSTART")
        old_rkf = os.environ.pop("ROUTER_API_KEY_FILE", None)
        os.environ["XFLARE_MONITOR_AUTOSTART"] = "0"
        try:
            with tempfile.TemporaryDirectory() as td:
                rd = Path(td) / "fresh_run"
                # Do NOT pre-create router.key: manager must atomically initialize `<run_dir>/router.key`!
                mgr = con.XFlareConsoleManager(
                    repo_dir=ROOT,
                    env_dir=Path(td),
                    xflare_repo=Path(td),
                    handover_dir=ROOT / "docs",
                    proxy_bind_host="127.0.0.1",
                    run_dir=rd,
                )
                expected_rk = rd / "router.key"
                self.assertEqual(mgr.router_key_file, expected_rk)
                self.assertEqual(mgr.key_store.master_file, expected_rk)
                self.assertTrue(expected_rk.is_file())
                master_val = expected_rk.read_text(encoding="utf-8").strip()
                self.assertTrue(master_val.startswith(pk.KEY_PREFIX))
                self.assertEqual(mgr.proxy_status()["router_key"], master_val)

                # Sub-key created via console is written to `<router.key>.keys.json` and accepted by router!
                sub_res = mgr.create_router_key(name="unified-key-test", days=1, max_requests=5)
                sub_key = sub_res["created"]["key"]
                self.assertTrue(mgr.router_keys_file.is_file())
                auth = sr.ApiKeyAuthorizer(master_key=master_val, keys_file=mgr.router_keys_file)
                self.assertTrue(auth.verify(master_val))
                self.assertTrue(auth.verify(sub_key))

                # Preflight check requires env.sh before starting backend
                res_start = mgr.start_backend()
                self.assertFalse(res_start["ok"])
                self.assertIn("env.sh", res_start["error"])

            # Verify start_console.sh defaults auth ON (`XFLARE_CONSOLE_NO_AUTH:-0`) and LF line endings
            sc_bytes = (ROOT / "start_console.sh").read_bytes()
            sr_bytes = (ROOT / "start_router.sh").read_bytes()
            self.assertNotIn(b"\r\n", sc_bytes)
            self.assertNotIn(b"\r\n", sr_bytes)
            self.assertIn(b'CONSOLE_NO_AUTH="${XFLARE_CONSOLE_NO_AUTH:-0}"', sc_bytes)
            self.assertIn(b"xflare_ops_console.py", sc_bytes)
        finally:
            if old_rkf is not None:
                os.environ["ROUTER_API_KEY_FILE"] = old_rkf
            if old_mon is None:
                os.environ.pop("XFLARE_MONITOR_AUTOSTART", None)
            else:
                os.environ["XFLARE_MONITOR_AUTOSTART"] = old_mon


if __name__ == "__main__":
    unittest.main()
