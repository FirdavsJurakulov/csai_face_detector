import { Presentation } from "./presentation.mjs";
import { connectCollection } from "./collection.mjs";

const preview = document.querySelector("#preview");
const capture = document.querySelector("#capture");
const outline = document.querySelector("#outline");
const prompt = document.querySelector("#camera-prompt");
const start = document.querySelector("#start");
const stop = document.querySelector("#stop");
const result = document.querySelector("#result");
const verdict = document.querySelector("#verdict");
const detail = document.querySelector("#detail");
const connection = document.querySelector("#connection");
const mode = document.querySelector("#capture-mode");

const encodeCanvas = document.createElement("canvas");
const encoder = encodeCanvas.getContext("2d", { alpha: false });
const context = outline.getContext("2d");
const intervalMs = 190;
let stream, wakeLock, presentation, config, box, request, timer, verdictTimer, collector;
let generation = 0;
let lastSuccessfulFrame = 0;
let key = new URLSearchParams(window.location.hash.slice(1)).get("key");

if (key) {
  try { sessionStorage.setItem("csai-demo-key", key); } catch { /* A full link still works. */ }
} else {
  try { key = sessionStorage.getItem("csai-demo-key"); } catch { /* Link is required. */ }
}

function show(label, copy, tone = "waiting") {
  if (verdict.textContent !== label) verdict.textContent = label;
  if (detail.textContent !== copy) detail.textContent = copy;
  result.dataset.verdict = tone;
}

function showConnection(label, kind) {
  connection.textContent = label;
  connection.dataset.kind = kind;
}

function paint() {
  const availableWidth = capture.clientWidth;
  const availableHeight = capture.clientHeight;
  const { videoWidth, videoHeight } = preview;
  const scale = videoWidth && videoHeight
    ? Math.min(availableWidth / videoWidth, availableHeight / videoHeight) : 0;
  const width = Math.round(videoWidth * scale);
  const height = Math.round(videoHeight * scale);
  if (outline.width !== width || outline.height !== height) {
    outline.width = width;
    outline.height = height;
    capture.style.setProperty("--picture-width", `${width}px`);
    capture.style.setProperty("--picture-height", `${height}px`);
  }
  context.clearRect(0, 0, width, height);
  if (!box || !width || !height) return;
  const [x, y, w, h] = box;
  context.lineWidth = 2;
  context.strokeStyle = "#d4f6c1";
  context.strokeRect(x * width, y * height, w * width, h * height);
}

function render(answer, seeingFace) {
  if (config.threshold === null) {
    show("Camera ready", seeingFace ? "Face detected · inference preflight" : "Show one face to verify detection.");
  } else if (answer) {
    show(answer, "First decision", answer.toLowerCase());
  } else if (seeingFace) {
    show("Checking…", "Reading the presentation.");
  } else {
    show("Ready", "Present one face to the rear camera.");
  }
}

async function fetchConfig() {
  if (!key) {
    showConnection("Link needed", "error");
    show("Open the phone link", "Use the full URL printed by the laptop, including the part after #.");
    return;
  }
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    showConnection("HTTPS needed", "error");
    show("Camera unavailable", "Open the trusted HTTPS link in Safari.");
    return;
  }
  try {
    const response = await fetch("/api/config", {
      headers: { Authorization: "Bearer " + key },
      cache: "no-store",
    });
    if (!response.ok) throw new Error("Open the current phone link printed by the laptop.");
    config = await response.json();
    presentation = new Presentation(config);
    showConnection("Laptop connected", "ok");
    start.disabled = false;
    show("Camera off", "Start the rear camera to begin.");
    if (config.collection) {
      mode.textContent = "Private collection";
      document.querySelector("main").classList.add("collection-mode");
      collector = connectCollection({
        getStream: () => stream, getKey: () => key, show,
        getFrame: () => preview.readyState >= 2 && preview.videoWidth ? frameImage() : null,
      });
    } else if (config.threshold === null) mode.textContent = "Camera preflight";
    else if (config.provisional) mode.textContent = typeof config.provisional === "string"
      ? config.provisional : "Public-data rehearsal";
  } catch (error) {
    showConnection("Laptop unavailable", "error");
    show("Connection needed", error.message || "Check the laptop and reload this page.");
  }
}

async function holdScreen() {
  if (!stream || document.visibilityState !== "visible" || !navigator.wakeLock?.request) return;
  if (wakeLock && !wakeLock.released) return;
  try {
    const lock = await navigator.wakeLock.request("screen");
    if (stream) wakeLock = lock;
    else await lock.release();
  } catch { /* Some Safari versions do not expose screen wake locks. */ }
}

function cameraStopped(message = "Start the rear camera to begin.") {
  generation += 1;
  clearTimeout(timer);
  clearTimeout(verdictTimer);
  request?.abort();
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  collector?.cameraChanged();
  wakeLock?.release().catch(() => {});
  wakeLock = null;
  preview.srcObject = null;
  box = null;
  paint();
  presentation?.reset();
  prompt.hidden = false;
  start.disabled = !config;
  stop.hidden = true;
  show("Camera off", message);
}

async function requestRearCamera() {
  const video = { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 24, max: 30 } };
  const rear = () => navigator.mediaDevices.getUserMedia({
    audio: false, video: { ...video, facingMode: { exact: "environment" } },
  });
  const initial = await rear();
  const [selected] = initial.getVideoTracks();
  if (!selected || !/ultra|dual|triple/i.test(selected.label) || !navigator.mediaDevices.enumerateDevices) return initial;
  const candidates = await navigator.mediaDevices.enumerateDevices().catch(() => []);
  const main = candidates.find(device => device.kind === "videoinput"
    && /^(back|rear)( wide( angle)?)? camera$/i.test(device.label) && device.deviceId);
  if (!main) return initial;
  initial.getTracks().forEach(track => track.stop());
  try {
    return await navigator.mediaDevices.getUserMedia({ audio: false, video: { ...video, deviceId: { exact: main.deviceId } } });
  } catch {
    return rear();
  }
}

async function startCamera() {
  if (!config || stream) return;
  start.disabled = true;
  const activeGeneration = ++generation;
  show("Starting camera", "Allow access when Safari asks.");
  try {
    const camera = await requestRearCamera();
    if (activeGeneration !== generation) {
      camera.getTracks().forEach(track => track.stop());
      return;
    }
    stream = camera;
    const [track] = stream.getVideoTracks();
    track.addEventListener("ended", () => cameraStopped("The camera disconnected. Start it again."), { once: true });
    preview.srcObject = stream;
    await preview.play();
    if (activeGeneration !== generation) return;
    paint();
    prompt.hidden = true;
    stop.hidden = false;
    lastSuccessfulFrame = performance.now();
    void holdScreen();
    if (collector) {
      collector.cameraChanged();
      show("Camera ready", "Set the participant and presentation, then record.");
    } else {
      render(null, false);
      void sendFrame(activeGeneration);
    }
  } catch (error) {
    if (activeGeneration !== generation) return;
    const message = error.name === "NotAllowedError"
      ? "Allow camera access in Safari settings, then try again."
      : "Safari could not open a rear camera. Open this page on the iPhone.";
    cameraStopped(message);
    show("Camera unavailable", message);
  }
}

function frameImage() {
  const scale = Math.min(1, 960 / Math.max(preview.videoWidth, preview.videoHeight));
  const width = Math.max(1, Math.round(preview.videoWidth * scale));
  const height = Math.max(1, Math.round(preview.videoHeight * scale));
  if (encodeCanvas.width !== width || encodeCanvas.height !== height) {
    encodeCanvas.width = width;
    encodeCanvas.height = height;
  }
  encoder.drawImage(preview, 0, 0, width, height);
  return new Promise(resolve => encodeCanvas.toBlob(resolve, "image/jpeg", .92));
}

function scheduleVerdict(activeGeneration) {
  clearTimeout(verdictTimer);
  if (presentation.firstSeen === null || presentation.verdict) return;
  const remaining = presentation.firstSeen + config.decisionMs - performance.now();
  if (remaining <= 0) return;
  verdictTimer = setTimeout(() => {
    if (activeGeneration !== generation || !stream) return;
    const now = performance.now();
    if (now - lastSuccessfulFrame >= config.resetMs || now - presentation.lastSeen >= config.resetMs) return;
    const answer = presentation.expire(now);
    if (answer) render(answer, Boolean(box));
  }, remaining + 8);
}

async function sendFrame(activeGeneration) {
  if (!stream || generation !== activeGeneration) return;
  const started = performance.now();
  try {
    if (preview.readyState < 2 || !preview.videoWidth) return;
    const image = await frameImage();
    if (!stream || generation !== activeGeneration) return;
    if (!image) throw new Error("Frame was unavailable");
    const controller = new AbortController();
    request = controller;
    const timeout = setTimeout(() => controller.abort(), 950);
    let sample;
    try {
      const response = await fetch("/api/frame", {
        method: "POST",
        headers: { "Content-Type": "image/jpeg", Authorization: "Bearer " + key },
        body: image,
        signal: controller.signal,
        cache: "no-store",
      });
      if (!response.ok) throw new Error("The laptop could not score the frame");
      sample = await response.json();
    } finally {
      clearTimeout(timeout);
    }
    if (!stream || generation !== activeGeneration) return;
    lastSuccessfulFrame = performance.now();
    box = sample.box;
    const answer = presentation.update(sample, started);
    showConnection("Laptop connected", "ok");
    render(answer, Boolean(box));
    scheduleVerdict(activeGeneration);
  } catch {
    if (!stream || generation !== activeGeneration) return;
    box = null;
    if (performance.now() - lastSuccessfulFrame >= config.resetMs) {
      presentation.reset();
      clearTimeout(verdictTimer);
      showConnection("Reconnecting", "error");
      show("Connection delayed", "Check that the phone and laptop are still on the same network.");
    }
  } finally {
    if (stream && generation === activeGeneration) {
      paint();
      timer = setTimeout(() => void sendFrame(activeGeneration), Math.max(0, intervalMs - (performance.now() - started)));
    }
  }
}

start.addEventListener("click", () => void startCamera());
stop.addEventListener("click", () => cameraStopped());
window.addEventListener("pagehide", () => cameraStopped());
window.addEventListener("resize", paint);
preview.addEventListener("resize", paint);
document.addEventListener("visibilitychange", () => void holdScreen());
void fetchConfig();
