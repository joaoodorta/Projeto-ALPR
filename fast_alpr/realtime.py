"""
Realtime browser camera server for ALPR.
"""

from __future__ import annotations

import argparse
import base64
import json
import ssl
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from statistics import mean
from typing import Any

import cv2
import numpy as np

from fast_alpr.alpr import ALPR, ALPRResult


INDEX_HTML = r"""<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ALPR em tempo real</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #101216;
      --panel: #191d23;
      --text: #f5f7fb;
      --muted: #aab2c0;
      --accent: #25d366;
      --danger: #ff6b6b;
      --line: #303743;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--text);
      font-family: Arial, Helvetica, sans-serif;
    }

    main {
      width: min(1120px, 100%);
      margin: 0 auto;
      padding: 16px;
    }

    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 14px;
    }

    h1 {
      margin: 0;
      font-size: clamp(22px, 5vw, 36px);
      line-height: 1.05;
    }

    .status {
      min-width: 112px;
      color: var(--muted);
      text-align: right;
      font-size: 14px;
    }

    .grid {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 320px;
      gap: 14px;
      align-items: start;
    }

    .viewer {
      overflow: hidden;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #050608;
      aspect-ratio: 16 / 9;
      display: grid;
      place-items: center;
    }

    #output {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }

    .side {
      display: grid;
      gap: 12px;
    }

    .plate {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      padding: 16px;
    }

    .label {
      color: var(--muted);
      font-size: 13px;
      margin-bottom: 8px;
    }

    #plate {
      min-height: 54px;
      display: flex;
      align-items: center;
      overflow-wrap: anywhere;
      font-size: clamp(30px, 8vw, 46px);
      font-weight: 800;
      letter-spacing: 0;
    }

    #confidence {
      min-height: 20px;
      color: var(--muted);
      font-size: 14px;
    }

    .controls {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }

    button {
      min-height: 46px;
      border: 0;
      border-radius: 8px;
      color: #08110c;
      background: var(--accent);
      font-size: 15px;
      font-weight: 700;
    }

    button.secondary {
      color: var(--text);
      background: #2a313b;
    }

    button:disabled {
      opacity: 0.55;
    }

    .error {
      color: var(--danger);
      min-height: 20px;
      font-size: 14px;
    }

    video,
    canvas {
      display: none;
    }

    @media (max-width: 820px) {
      main { padding: 12px; }
      header { align-items: flex-start; }
      .grid { grid-template-columns: 1fr; }
      .viewer { aspect-ratio: 3 / 4; }
      .side { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Leitura de placas</h1>
      <div id="status" class="status">parado</div>
    </header>

    <section class="grid">
      <div class="viewer">
        <img id="output" alt="camera anotada">
      </div>

      <aside class="side">
        <div class="plate">
          <div class="label">Placa</div>
          <div id="plate">--</div>
          <div id="confidence"></div>
        </div>

        <div class="controls">
          <button id="start">Iniciar</button>
          <button id="stop" class="secondary" disabled>Parar</button>
        </div>

        <div id="error" class="error"></div>
      </aside>
    </section>

    <video id="video" autoplay muted playsinline></video>
    <canvas id="canvas"></canvas>
  </main>

  <script>
    const video = document.getElementById("video");
    const canvas = document.getElementById("canvas");
    const output = document.getElementById("output");
    const plate = document.getElementById("plate");
    const confidence = document.getElementById("confidence");
    const statusEl = document.getElementById("status");
    const errorEl = document.getElementById("error");
    const startBtn = document.getElementById("start");
    const stopBtn = document.getElementById("stop");

    let stream = null;
    let running = false;
    let busy = false;
    let timer = null;

    function setStatus(value) {
      statusEl.textContent = value;
    }

    function setError(value) {
      errorEl.textContent = value || "";
    }

    function bestPlate(results) {
      return results
        .filter((item) => item.text)
        .sort((a, b) => (b.confidence || 0) - (a.confidence || 0))[0];
    }

    async function sendFrame() {
      if (!running || busy || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
        return;
      }

      busy = true;
      const maxWidth = 960;
      const scale = Math.min(1, maxWidth / video.videoWidth);
      canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
      canvas.height = Math.max(1, Math.round(video.videoHeight * scale));

      const ctx = canvas.getContext("2d", { alpha: false });
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const image = canvas.toDataURL("image/jpeg", 0.78);

      try {
        const response = await fetch("/api/read", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image }),
        });
        if (!response.ok) {
          throw new Error("Falha na leitura");
        }

        const data = await response.json();
        output.src = data.image;
        const found = bestPlate(data.results || []);
        if (found) {
          plate.textContent = found.text;
          confidence.textContent = `${Math.round((found.confidence || 0) * 100)}%`;
        } else {
          plate.textContent = "--";
          confidence.textContent = "";
        }
        setStatus("ao vivo");
        setError("");
      } catch (err) {
        setStatus("erro");
        setError(err.message || "Erro ao processar imagem");
      } finally {
        busy = false;
      }
    }

    function loop() {
      if (!running) {
        return;
      }
      sendFrame();
      timer = window.setTimeout(loop, 350);
    }

    async function start() {
      setError("");
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      video.srcObject = stream;
      await video.play();

      running = true;
      startBtn.disabled = true;
      stopBtn.disabled = false;
      setStatus("iniciando");
      loop();
    }

    function stop() {
      running = false;
      window.clearTimeout(timer);
      if (stream) {
        stream.getTracks().forEach((track) => track.stop());
      }
      stream = null;
      busy = false;
      startBtn.disabled = false;
      stopBtn.disabled = true;
      setStatus("parado");
    }

    startBtn.addEventListener("click", () => {
      start().catch((err) => {
        setStatus("erro");
        setError(err.message || "Camera indisponivel");
        stop();
      });
    });
    stopBtn.addEventListener("click", stop);
  </script>
</body>
</html>
"""


VIEWER_HTML = r"""<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Monitor ALPR</title>
  <style>
    :root { color-scheme: dark; --bg: #101216; --panel: #191d23; --text: #f5f7fb; --muted: #aab2c0; --accent: #25d366; --danger: #ff6b6b; --line: #303743; }
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; background: var(--bg); color: var(--text); font-family: Arial, Helvetica, sans-serif; }
    main { width: min(1280px, 100%); margin: 0 auto; padding: 16px; }
    header { display: flex; align-items: center; justify-content: space-between; gap: 16px; margin-bottom: 14px; }
    h1 { margin: 0; font-size: clamp(24px, 4vw, 40px); line-height: 1.05; }
    #status { color: var(--muted); font-size: 14px; text-align: right; }
    .layout { display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: 14px; align-items: start; }
    .screen { overflow: hidden; border: 1px solid var(--line); border-radius: 8px; background: #050608; aspect-ratio: 16 / 9; display: grid; place-items: center; }
    #frame { width: 100%; height: 100%; object-fit: contain; display: block; }
    .plate { border: 1px solid var(--line); border-radius: 8px; background: var(--panel); padding: 16px; }
    .label { color: var(--muted); font-size: 13px; margin-bottom: 8px; }
    #plate { min-height: 64px; display: flex; align-items: center; overflow-wrap: anywhere; font-size: clamp(36px, 7vw, 58px); font-weight: 800; letter-spacing: 0; }
    #confidence { min-height: 22px; color: var(--muted); font-size: 15px; }
    #error { color: var(--danger); min-height: 20px; margin-top: 12px; font-size: 14px; }
    @media (max-width: 900px) { main { padding: 12px; } header { align-items: flex-start; } .layout { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Monitor ALPR</h1>
      <div id="status">aguardando celular</div>
    </header>
    <section class="layout">
      <div class="screen"><img id="frame" alt="transmissao da camera do celular"></div>
      <aside class="plate">
        <div class="label">Placa</div>
        <div id="plate">--</div>
        <div id="confidence"></div>
        <div id="error"></div>
      </aside>
    </section>
  </main>
  <script>
    const frame = document.getElementById("frame");
    const plate = document.getElementById("plate");
    const confidence = document.getElementById("confidence");
    const statusEl = document.getElementById("status");
    const errorEl = document.getElementById("error");
    let lastTimestamp = 0;
    function bestPlate(results) { return results.filter((item) => item.text).sort((a, b) => (b.confidence || 0) - (a.confidence || 0))[0]; }
    async function refresh() {
      try {
        const response = await fetch("/api/latest", { cache: "no-store" });
        if (!response.ok) throw new Error("Falha ao buscar imagem");
        const data = await response.json();
        if (!data.image) { statusEl.textContent = "aguardando celular"; return; }
        if (data.timestamp !== lastTimestamp) { lastTimestamp = data.timestamp; frame.src = data.image; }
        const age = Math.max(0, (Date.now() / 1000) - data.timestamp);
        statusEl.textContent = age > 3 ? "sem atualizacao recente" : "ao vivo";
        const found = bestPlate(data.results || []);
        if (found) { plate.textContent = found.text; confidence.textContent = `${Math.round((found.confidence || 0) * 100)}%`; }
        else { plate.textContent = "--"; confidence.textContent = ""; }
        errorEl.textContent = "";
      } catch (err) {
        statusEl.textContent = "erro";
        errorEl.textContent = err.message || "Erro ao atualizar monitor";
      }
    }
    refresh();
    window.setInterval(refresh, 350);
  </script>
</body>
</html>
"""


def _result_to_dict(result: ALPRResult) -> dict[str, Any]:
    bbox = result.detection.bounding_box
    ocr = result.ocr
    confidence = 0.0
    if ocr is not None and ocr.confidence:
        confidence = mean(ocr.confidence) if isinstance(ocr.confidence, list) else ocr.confidence

    return {
        "text": ocr.text if ocr is not None else "",
        "confidence": confidence,
        "region": ocr.region if ocr is not None else None,
        "region_confidence": ocr.region_confidence if ocr is not None else None,
        "box": {"x1": bbox.x1, "y1": bbox.y1, "x2": bbox.x2, "y2": bbox.y2},
    }


def _decode_data_url(data_url: str) -> np.ndarray:
    _, _, encoded = data_url.partition(",")
    payload = base64.b64decode(encoded or data_url, validate=True)
    buffer = np.frombuffer(payload, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Imagem invalida")
    return frame


def _encode_jpeg_data_url(frame: np.ndarray) -> str:
    success, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not success:
        raise ValueError("Falha ao codificar imagem")
    payload = base64.b64encode(encoded).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"


class RealtimeRequestHandler(BaseHTTPRequestHandler):
    alpr: ALPR
    latest_lock = threading.Lock()
    latest_payload: dict[str, Any] = {"image": None, "results": [], "timestamp": 0.0}

    def do_GET(self) -> None:  # noqa: N802
        if self.path in {"/", "/index.html"}:
            self._send_html(INDEX_HTML)
            return
        if self.path in {"/viewer", "/viewer.html"}:
            self._send_html(VIEWER_HTML)
            return
        if self.path == "/health":
            self._send_json({"status": "ok"})
            return
        if self.path == "/api/latest":
            handler_type = type(self)
            with handler_type.latest_lock:
                payload = handler_type.latest_payload.copy()
            self._send_json(payload)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_common_headers("application/json")
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/read":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            payload = json.loads(body)
            frame = _decode_data_url(payload["image"])
            drawn = self.alpr.draw_predictions(frame)
            response_payload = {
                "image": _encode_jpeg_data_url(drawn.image),
                "results": [_result_to_dict(result) for result in drawn.results],
                "timestamp": time.time(),
            }
            handler_type = type(self)
            with handler_type.latest_lock:
                handler_type.latest_payload = response_payload
            self._send_json(response_payload)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_common_headers(self, content_type: str) -> None:
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send_html(self, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self._send_common_headers("text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self._send_common_headers("application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve_realtime(args: argparse.Namespace) -> None:
    alpr = ALPR(
        detector_model=args.detector_model,
        ocr_model=args.ocr_model,
    )
    RealtimeRequestHandler.alpr = alpr
    server = ThreadingHTTPServer((args.host, args.port), RealtimeRequestHandler)

    scheme = "http"
    if args.cert_file and args.key_file:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile=args.cert_file, keyfile=args.key_file)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        scheme = "https"

    print(f"Servidor ALPR em tempo real: {scheme}://{args.host}:{args.port}")
    print("Pressione Ctrl+C para encerrar.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor encerrado.")
    finally:
        server.server_close()
