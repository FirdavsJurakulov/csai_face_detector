const CLIP_MS = 5000;
const SAMPLE_MS = 250;
const participantPattern = /^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$/;

export function connectCollection({ getStream, getFrame, getKey, show }) {
  const panel = document.querySelector("#collector");
  const participant = document.querySelector("#participant");
  const presentation = document.querySelector("#presentation-type");
  const consent = document.querySelector("#consent");
  const record = document.querySelector("#record");
  const discard = document.querySelector("#discard");
  const saved = document.querySelector("#collection-counts");

  let current, pending, uploading;
  panel.hidden = false;

  function updateControls() {
    const busy = Boolean(current || pending || uploading);
    participant.disabled = busy;
    presentation.disabled = busy;
    consent.disabled = busy;
    record.disabled = busy
      ? Boolean(current || uploading)
      : !getStream() || !participantPattern.test(participant.value.trim()) || !consent.checked;
    record.textContent = uploading ? "Saving…" : pending ? "Retry save" : "Record 5 seconds";
    discard.hidden = !pending || Boolean(uploading);
  }

  function cameraChanged() {
    if (!getStream()) current = null;
    updateControls();
  }

  function showCounts(counts) {
    saved.textContent = Array.from(presentation.options)
      .map(option => option.text + " " + (counts[option.value] || 0)).join(" · ");
  }

  async function upload() {
    if (!pending || uploading) return;
    uploading = new AbortController();
    const timer = setTimeout(() => uploading.abort(), 20000);
    show("Saving recording", "Keep Safari open until the clip is saved.");
    updateControls();
    let errorMessage = "Check the laptop connection, then retry the save.";
    try {
      const query = new URLSearchParams({
        id: pending.id, subject: pending.subject, kind: pending.kind,
      });
      const response = await fetch("/api/recordings?" + query, {
        method: "POST",
        headers: { Authorization: "Bearer " + getKey() },
        body: pending.blob,
        signal: uploading.signal,
      });
      const outcome = await response.json();
      if (!response.ok) {
        errorMessage = outcome.error || errorMessage;
        throw new Error(errorMessage);
      }
      showCounts(outcome.counts);
      pending = null;
      show("Clip saved", "Choose the next presentation and record again.");
    } catch {
      show("Recording still on phone", errorMessage);
    } finally {
      clearTimeout(timer);
      uploading = null;
      updateControls();
    }
  }

  async function startClip() {
    if (pending) {
      await upload();
      return;
    }
    if (current || !getStream() || !participantPattern.test(participant.value.trim()) || !consent.checked) return;
    const attempt = {
      id: crypto.randomUUID(), subject: participant.value.trim(), kind: presentation.value,
    };
    current = attempt;
    show("Recording", "Keep the face in view for 5 seconds.");
    updateControls();

    const parts = [];
    let firstStamp, lastStamp;
    try {
      const started = performance.now();
      let nextSample = started;
      while (current === attempt && performance.now() - started < CLIP_MS) {
        const stamp = Math.round(performance.now() - started);
        const image = await getFrame();
        if (current !== attempt) return;
        if (image?.size) {
          const header = new DataView(new ArrayBuffer(8));
          header.setUint32(0, stamp);
          header.setUint32(4, image.size);
          parts.push(header.buffer, image);
          firstStamp ??= stamp;
          lastStamp = stamp;
        }
        nextSample = Math.max(nextSample + SAMPLE_MS, performance.now());
        await new Promise(resolve => setTimeout(resolve, Math.max(0, nextSample - performance.now())));
      }
      if (current !== attempt) return;
      if (parts.length < 12 || lastStamp - firstStamp < 3400) {
        show("Recording too short", "Keep Safari open and record the full five seconds.");
        return;
      }
      pending = { ...attempt, blob: new Blob(parts, { type: "application/octet-stream" }) };
      await upload();
    } catch {
      if (current === attempt) show("Recording failed", "Try again or use the iPhone Camera app.");
    } finally {
      if (current === attempt) current = null;
      updateControls();
    }
  }

  participant.addEventListener("input", () => {
    consent.checked = false;
    saved.textContent = "";
    updateControls();
  });
  consent.addEventListener("change", updateControls);
  record.addEventListener("click", () => void startClip());
  discard.addEventListener("click", () => {
    pending = null;
    show("Clip discarded", "Record another presentation when ready.");
    updateControls();
  });
  updateControls();
  return { cameraChanged };
}
