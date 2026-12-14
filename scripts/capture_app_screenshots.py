"""Capture README screenshots of the running local app with headless Microsoft Edge (Chrome DevTools Protocol).

Standard library only (tiny WebSocket client). The app must already be running on 127.0.0.1:7860.
Each shot opens  /?example=N&__theme=light , waits (real time) until the segmentation result is rendered,
optionally clicks a result tab, and saves a PNG to reports/phase5/screenshots/.
Edge runs with a throw-away profile under data/tmp (never the user's profile).

Usage: python -I scripts/capture_app_screenshots.py
"""
import base64
import json
import os
import socket
import struct
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "phase5", "screenshots")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PORT, APP = 9333, "http://127.0.0.1:7860/"
SHOTS = [  # (file, example index, tab to click or None, viewport height)
    ("app_overview.png", 1, None, 1900),
    ("app_sand_view.png", 0, "Sand highlighted", 1900),
    ("app_mask_view.png", 3, "Predicted mask", 1900),
    ("app_input_check.png", 6, None, 1700),        # non-Mars photo: results hidden by the input guard
]


class WS:
    def __init__(self, url):
        host, rest = url[len("ws://"):].split("/", 1)
        h, p = host.split(":")
        self.s = socket.create_connection((h, int(p)), timeout=60)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall((f"GET /{rest} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.s.recv(4096)
        assert b" 101 " in buf.split(b"\r\n")[0], buf[:200]
        self.pending, self.i = buf.split(b"\r\n\r\n", 1)[1], 0

    def _recv(self, n):
        while len(self.pending) < n:
            self.pending += self.s.recv(1 << 20)
        d, self.pending = self.pending[:n], self.pending[n:]
        return d

    def send(self, obj):
        data, mask = json.dumps(obj).encode(), os.urandom(4)
        n = len(data)
        hdr = bytes([0x81]) + (bytes([0x80 | n]) if n < 126 else bytes([0x80 | 126]) + struct.pack(">H", n)
                                if n < 65536 else bytes([0x80 | 127]) + struct.pack(">Q", n))
        self.s.sendall(hdr + mask + bytes(b ^ mask[k % 4] for k, b in enumerate(data)))

    def recv(self):
        msg = b""
        while True:
            b0, b1 = self._recv(2)
            n = b1 & 0x7F
            n = struct.unpack(">H", self._recv(2))[0] if n == 126 else struct.unpack(">Q", self._recv(8))[0] if n == 127 else n
            msg += self._recv(n)
            if b0 & 0x80:
                return json.loads(msg)

    def call(self, method, **params):
        self.i += 1
        self.send({"id": self.i, "method": method, "params": params})
        while True:
            r = self.recv()
            if r.get("id") == self.i:
                if "error" in r:
                    raise RuntimeError(r["error"])
                return r.get("result", {})


def js(ws, expr):
    return ws.call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)["result"].get("value")


def main():
    os.makedirs(OUT, exist_ok=True)
    prof = os.path.join(ROOT, "data", "tmp", "edge_profile")
    edge = subprocess.Popen([EDGE, "--headless=new", "--disable-gpu", "--no-first-run", "--hide-scrollbars",
                             f"--remote-debugging-port={PORT}", f"--user-data-dir={prof}", "--window-size=1440,1900",
                             "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/list"))
                page = [p for p in pages if p["type"] == "page"][0]
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        ws = WS(page["webSocketDebuggerUrl"])
        ws.call("Page.enable")
        for name, ex, tab, height in SHOTS:
            ws.call("Emulation.setDeviceMetricsOverride", width=1440, height=height, deviceScaleFactor=1, mobile=False)
            ws.call("Page.navigate", url=f"{APP}?example={ex}&__theme=light")
            t0 = time.time()
            while time.time() - t0 < 120:  # done = distribution chart rendered and nothing still processing
                if js(ws, "(document.querySelectorAll('.dist-row').length === 4 || "
                          "document.querySelector('.scope-bad') !== null) && "
                          "!document.body.innerText.includes('processing')"):
                    break
                time.sleep(0.5)
            else:
                raise TimeoutError(f"{name}: result not rendered within 120 s")
            if tab:
                js(ws, f"[...document.querySelectorAll('button[role=tab]')].find(b => b.innerText.trim() === "
                       f"{json.dumps(tab)}).click()")
            t1 = time.time()  # every <img> fully loaded and decoded (slider/overlay images arrive after the chart)
            while time.time() - t1 < 30 and not js(ws, "[...document.images].filter(i => i.offsetParent !== null)"
                                                              ".every(i => i.complete && i.naturalWidth > 0)"):
                time.sleep(0.3)
            js(ws, "Promise.race([Promise.all([...document.images].filter(i => i.offsetParent !== null)"
                   ".map(i => i.decode().catch(() => null))), new Promise(r => setTimeout(r, 5000))]).then(() => true)")
            time.sleep(2.0)
            shot = ws.call("Page.captureScreenshot", format="png", captureBeyondViewport=False)
            with open(os.path.join(OUT, name), "wb") as f:
                f.write(base64.b64decode(shot["data"]))
            print(f"saved {name} ({time.time() - t0:.1f} s)", flush=True)
    finally:
        edge.terminate()
        try:
            edge.wait(10)
        except subprocess.TimeoutExpired:
            edge.kill()


if __name__ == "__main__":
    sys.exit(main())
