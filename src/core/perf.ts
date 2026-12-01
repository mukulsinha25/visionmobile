export class PerfMonitor {
  private frameTimes: number[] = [];
  private inferTimes: number[] = [];

  record(inferMs: number, now = performance.now()) {
    this.frameTimes.push(now);
    this.inferTimes.push(inferMs);
    if (this.frameTimes.length > 30) { this.frameTimes.shift(); this.inferTimes.shift(); }
  }
  get fps(): number {
    const n = this.frameTimes.length;
    if (n < 2) return 0;
    return ((n - 1) * 1000) / (this.frameTimes[n - 1] - this.frameTimes[0]);
  }
  get inferMs(): number {
    const n = this.inferTimes.length;
    return n ? this.inferTimes.reduce((a, b) => a + b, 0) / n : 0;
  }
  reset() { this.frameTimes = []; this.inferTimes = []; }
}
