import assert from "node:assert/strict";
import test from "node:test";
import { Presentation } from "../liveness/web/presentation.mjs";

const cameraBox = [0.28, 0.24, 0.35, 0.43];
const config = { threshold: 0.6, decisionFrames: 3, decisionMs: 1250, resetMs: 600 };

test("the first answer uses the median and holds through later scores", () => {
  const trial = new Presentation(config);
  assert.equal(trial.update({ box: cameraBox, scoreReal: 0.95 }, 0), null);
  assert.equal(trial.update({ box: cameraBox, scoreReal: 0.1 }, 200), null);
  assert.equal(trial.update({ box: cameraBox, scoreReal: 0.75 }, 400), "REAL");
  assert.equal(trial.update({ box: cameraBox, scoreReal: 0.03 }, 600), "REAL");
  assert.equal(trial.update({ box: null, scoreReal: null }, 800), "REAL");
  assert.equal(trial.update({ box: null, scoreReal: null }, 1250), null);
  assert.equal(trial.update({ box: cameraBox, scoreReal: 0.1 }, 1300), null);
  assert.equal(trial.update({ box: cameraBox, scoreReal: 0.3 }, 1500), null);
  assert.equal(trial.update({ box: cameraBox, scoreReal: 0.2 }, 1700), "FAKE");
});

test("a clearly different face location starts a new answer", () => {
  const trial = new Presentation(config);
  const first = { box: [0.05, 0.05, 0.15, 0.2], scoreReal: 0.9 };
  for (const time of [0, 200, 400]) trial.update(first, time);
  assert.equal(trial.verdict, "REAL");
  assert.equal(trial.update({ box: [0.7, 0.6, 0.15, 0.2], scoreReal: 0.01 }, 500), null);
});

test("seven frames tolerate early scores that would have made a premature FAKE decision", () => {
  const trial = new Presentation({ threshold: 0.65, decisionFrames: 7, decisionMs: 1800, resetMs: 750 });
  const samples = [0.2, 0.4, 0.8, 0.75, 0.72, 0.71, 0.83];
  for (let index = 0; index < samples.length - 1; index += 1) {
    assert.equal(trial.update({ box: cameraBox, scoreReal: samples[index] }, index * 200), null);
  }
  assert.equal(trial.update({ box: cameraBox, scoreReal: samples.at(-1) }, 1200), "REAL");
  assert.equal(trial.update({ box: cameraBox, scoreReal: 0.02 }, 1400), "REAL");
});
