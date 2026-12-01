"""Serve the iPhone app and keep collection separate from demo inference."""

from contextlib import ExitStack
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
from io import BytesIO
import json
from pathlib import Path
from secrets import token_urlsafe
import ssl
from threading import Event, Lock, Thread
from time import monotonic
from urllib.parse import parse_qs, urlsplit

from .collection import FRAME_LIMIT, RECORDING_LIMIT, RECORDING_TYPE, RecordingStore

from .protocol import DECISION_FRAMES, DECISION_SECONDS, RESET_SECONDS

WEB_FILES = Path(__file__).parent / "web"
STATIC_ROUTES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/main.css": ("main.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/collection.mjs": ("collection.mjs", "text/javascript; charset=utf-8"),
    "/presentation.mjs": ("presentation.mjs", "text/javascript; charset=utf-8"),
}


class Inference:
    def __init__(self, args):
        import cv2
        import numpy as np
        from PIL import Image
        from .vision import FACE_CROP_SCALE, FaceDetector, face_crop

        self.cv2, self.np, self.crop, self.image = cv2, np, face_crop, Image
        cv2.setNumThreads(2)
        self.detector = FaceDetector(args.detector)
        self.lock = Lock()
        self.threshold = None
        self.provisional = False
        self.crop_scale = FACE_CROP_SCALE
        self.context_scale = None
        if not args.preflight:
            import torch
            from .model import get_device, load_checkpoint, probabilities, transform

            self.torch, self.probabilities, self.preprocess = torch, probabilities, transform()
            self.device = get_device(args.device)
            self.model, self.threshold, self.provisional = load_checkpoint(args.checkpoint, self.device)
            self.crop_scale = self.model.crop_scale
            self.context_scale = getattr(self.model, "context_crop_scale", None)
            with torch.inference_mode():
                empty = torch.zeros((1, 3, 224, 224), device=self.device)
                probabilities(self.model, empty, empty if self.context_scale is not None else None)

    def tensor(self, crop):
        rgb = self.cv2.cvtColor(crop, self.cv2.COLOR_BGR2RGB)
        return self.preprocess(rgb).unsqueeze(0).to(self.device)

    def predict(self, jpeg):
        cv2 = self.cv2
        if jpeg[:2] != b"\xff\xd8":
            raise ValueError("A JPEG frame is required.")
        try:
            with self.image.open(BytesIO(jpeg)) as image:
                if image.format != "JPEG" or max(image.size) > 1600:
                    raise ValueError("Invalid image dimensions or format.")
        except (OSError, self.image.DecompressionBombError) as exc:
            raise ValueError("Unreadable JPEG.") from exc
        frame = cv2.imdecode(self.np.frombuffer(jpeg, dtype=self.np.uint8), cv2.IMREAD_COLOR)
        if frame is None or max(frame.shape[:2]) > 1600:
            raise ValueError("Invalid frame or image dimensions.")
        width, height = frame.shape[1], frame.shape[0]
        with self.lock:
            box = self.detector.face(frame)
            if box is None:
                return {"box": None, "scoreReal": None}
            crop = self.crop(frame, box, self.crop_scale)
            if crop is None:
                return {"box": None, "scoreReal": None}
            normalized = [box[0] / width, box[1] / height, box[2] / width, box[3] / height]
            score = None
            if self.threshold is not None:
                sample = self.tensor(crop)
                context = self.tensor(self.crop(frame, box, self.context_scale)) if self.context_scale is not None else None
                with self.torch.inference_mode():
                    score = float(self.probabilities(self.model, sample, context).item())
        return {"box": normalized, "scoreReal": score}


class LocalServer(ThreadingHTTPServer):
    tls = None

    def get_request(self):
        socket, address = super().get_request()
        socket.settimeout(4)
        if self.tls is None:
            return socket, address
        try:
            return self.tls.wrap_socket(socket, server_side=True, do_handshake_on_connect=False), address
        except OSError:
            socket.close()
            raise

    def finish_request(self, request, client_address):
        if self.tls is not None:
            try:
                request.do_handshake()
            except (OSError, ssl.SSLError):
                return
        super().finish_request(request, client_address)


class PrivateHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def reply(self, status, body=b"", mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "camera=(self), microphone=()")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self';"
            " connect-src 'self'; media-src 'self' blob:; img-src 'self' data:;"
            " base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
        )
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ssl.SSLError):
            pass

    def data(self, status, value):
        self.reply(status, json.dumps(value, allow_nan=False).encode("utf-8"))

    def authorized(self):
        provided = self.headers.get("Authorization", "").encode("utf-8")
        if compare_digest(provided, b"Bearer " + self.server.token.encode("ascii")):
            return True
        self.close_connection = True
        self.data(401, {"error": "Open the full phone link printed by the inference server."})
        return False

    def do_GET(self):
        if self.path in STATIC_ROUTES:
            name, mime = STATIC_ROUTES[self.path]
            self.reply(200, (WEB_FILES / name).read_bytes(), mime)
        elif self.path == "/api/config":
            if self.authorized():
                self.data(200, {
                    "collection": self.server.recordings is not None,
                    "threshold": self.server.inference.threshold if self.server.inference else None,
                    "provisional": self.server.inference.provisional if self.server.inference else False,
                    "decisionFrames": DECISION_FRAMES,
                    "decisionMs": DECISION_SECONDS * 1000, "resetMs": RESET_SECONDS * 1000,
                })
        else:
            self.reply(404)

    def do_POST(self):
        route = urlsplit(self.path)
        if route.path == "/api/frame" and self.server.inference is not None:
            if self.authorized():
                self.process_frame()
        elif route.path == "/api/recordings" and self.server.recordings is not None:
            if self.authorized():
                self.save_recording(route.query)
        else:
            self.close_connection = True
            self.reply(404)

    def rejected(self, status, reason):
        self.close_connection = True
        self.data(status, {"error": reason})

    def request_body(self, limit, timeout):
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            size = 0
        if not 0 < size <= limit:
            self.rejected(413, "Upload is missing or too large.")
            return None
        self.connection.settimeout(timeout)
        payload = self.rfile.read(size)
        if len(payload) != size:
            raise ValueError("Incomplete upload.")
        return payload

    def process_frame(self):
        if self.headers.get_content_type() != "image/jpeg":
            self.rejected(415, "Send an image/jpeg frame.")
            return
        try:
            frame = self.request_body(FRAME_LIMIT, 2.5)
            if frame is None:
                return
            result = self.server.inference.predict(frame)
            if not self.server.frame_received:
                self.server.frame_received = True
                print("Phone feed received.", flush=True)
            self.data(200, result)
        except (ValueError, TimeoutError):
            self.rejected(422, "Could not read the phone frame.")

    def save_recording(self, query):
        media_type = self.headers.get_content_type()
        if media_type != RECORDING_TYPE:
            self.rejected(415, "Send a phone capture sequence.")
            return
        try:
            options = parse_qs(query, max_num_fields=3, strict_parsing=True)
            if set(options) != {"subject", "kind", "id"} or any(len(values) != 1 for values in options.values()):
                raise ValueError("Add one participant, one presentation label, and one recording ID.")
            payload = self.request_body(RECORDING_LIMIT, 18)
            if payload is not None:
                result = self.server.recordings.save(
                    options["subject"][0], options["kind"][0], options["id"][0], payload,
                )
                self.data(201, result)
        except ValueError as exc:
            self.rejected(422, str(exc))
        except (OSError, TimeoutError):
            self.rejected(503, "The upload was interrupted. Retry the save.")


def local_address(value):
    address = IPv4Address(value)
    if not address.is_loopback and (not address.is_private or address.is_unspecified or address.is_link_local):
        raise ValueError("Use a private IPv4 address on your laptop, such as its hotspot address.")
    return address


def serve(args):
    address = local_address(args.host)
    https = not args.local_http
    if not https and not address.is_loopback:
        raise ValueError("Plain HTTP is available for loopback testing only. Use TLS for the iPhone.")
    ctx = None
    if args.setup:
        from .tls import create_tls
        create_tls(args)
    if https:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(args.tls_dir / "server.pem", args.tls_dir / "server-key.pem")

    recordings = RecordingStore(args.collect) if args.collect else None
    inference = None if recordings else Inference(args)
    with ExitStack() as stack:
        server = stack.enter_context(LocalServer((str(address), args.port), PrivateHandler))
        if args.setup:
            provision, route = create_certificate_server(address, args.tls_dir, 0)
            stopped = Event()

            def offer_profile():
                with provision:
                    run_certificate_share(provision, stopped)

            worker = Thread(target=offer_profile, daemon=True)
            worker.start()
            stack.callback(worker.join, 2)
            stack.callback(stopped.set)
            advertise_certificate(provision, address, route, args.tls_dir)

        server.tls = ctx
        server.inference = inference
        server.recordings = recordings
        server.frame_received = False
        server.token = token_urlsafe(18)
        port = server.server_address[1]
        url = f"{'https' if https else 'http'}://{address}:{port}/#key={server.token}"
        if https:
            qr = "collection-link.png" if recordings else "phone-link.png"
            print_link(url, args.tls_dir / qr)
        else:
            print(f"Loopback check: {url}", flush=True)
        if recordings:
            print(f"Collection mode. Labeled camera clips will be saved under {recordings.folder}.", flush=True)
        elif args.preflight:
            print("Camera preflight. A trained checkpoint is required for REAL/FAKE.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def print_link(url, path):
    print(f"Open on the iPhone: {url}", flush=True)
    try:
        import qrcode
        path.parent.mkdir(parents=True, exist_ok=True)
        qrcode.make(url).save(path)
        print(f"Or scan {path.resolve()} with the iPhone Camera app.", flush=True)
    except (ImportError, OSError):
        pass


def create_certificate_server(address, tls_dir, port):
    profile = (tls_dir / "iphone-trust.mobileconfig").read_bytes()
    route = f"/{token_urlsafe(12)}/iphone-trust.mobileconfig"

    class ProfileDownload(PrivateHandler):
        def do_GET(self):
            if self.path == route:
                self.reply(200, profile, "application/x-apple-aspen-config")
            else:
                self.reply(404)

        def do_POST(self):
            self.close_connection = True
            self.reply(404)

    return LocalServer((str(address), port), ProfileDownload), route


def advertise_certificate(server, address, route, tls_dir):
    print("First install the iPhone trust profile:", flush=True)
    url = f"http://{address}:{server.server_address[1]}{route}"
    print_link(url, tls_dir / "certificate-link.png")
    print("The profile link closes after 3 minutes. Set full trust in iPhone Settings.", flush=True)


def run_certificate_share(server, stopped):
    end = monotonic() + 180
    server.timeout = 0.25
    while not stopped.is_set() and monotonic() < end:
        server.handle_request()


def share_certificate(args):
    address = local_address(args.host)
    server, route = create_certificate_server(address, args.tls_dir, args.port)
    with server:
        advertise_certificate(server, address, route, args.tls_dir)
        try:
            run_certificate_share(server, Event())
        except KeyboardInterrupt:
            pass
