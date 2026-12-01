function changedFace(first, second) {
  const [x1, y1, w1, h1] = first;
  const [x2, y2, w2, h2] = second;
  return Math.max(
    Math.abs(x1 + w1 / 2 - x2 - w2 / 2) / Math.max(w1, w2),
    Math.abs(y1 + h1 / 2 - y2 - h2 / 2) / Math.max(h1, h2),
  ) > 0.8;
}

export class Presentation {
  constructor(config) {
    this.config = config;
    this.reset();
  }

  reset() {
    this.lastSeen = null;
    this.lastBox = null;
    this.firstSeen = null;
    this.scores = [];
    this.verdict = null;
  }

  update(sample, time) {
    if (this.lastSeen !== null && time - this.lastSeen >= this.config.resetMs) {
      this.reset();
    }
    const { box, scoreReal } = sample;
    if (box && Number.isFinite(scoreReal)) {
      if (this.lastBox && changedFace(this.lastBox, box)) this.reset();
      this.lastSeen = time;
      this.lastBox = box;
      if (this.firstSeen === null) this.firstSeen = time;
      if (!this.verdict && time - this.firstSeen < this.config.decisionMs) {
        this.scores.push(scoreReal);
      }
    }
    return this.expire(time);
  }

  expire(time) {
    if (!this.verdict && this.scores.length && (
      this.scores.length >= this.config.decisionFrames
      || (time - this.firstSeen >= this.config.decisionMs && time - this.lastSeen < this.config.resetMs)
    )) {
      const sorted = [...this.scores].sort((first, second) => first - second);
      const middle = Math.floor(sorted.length / 2);
      const score = sorted.length % 2 === 0 ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle];
      this.verdict = score >= this.config.threshold ? "REAL" : "FAKE";
    }
    return this.verdict;
  }
}
