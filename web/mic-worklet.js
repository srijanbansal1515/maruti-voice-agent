// Runs on the browser's audio thread. Converts the mic from the device's own rate
// (usually 48,000 samples a second) to the 16,000 that the server expects, by averaging
// neighbouring samples, then sends it on in 100 ms pieces of 16-bit integers.
const TARGET_RATE = 16000; // must match MIC_RATE in app/serializer.py

registerProcessor("mic", class extends AudioWorkletProcessor {
  constructor() {
    super();
    this.out = new Int16Array(TARGET_RATE / 10);
    this.filled = 0;
    this.sum = 0; this.count = 0; // samples being averaged
    this.phase = 0; // tells us when it's time for the next output sample
  }

  process([input]) {
    for (const sample of input[0] || []) {
      this.sum += sample; this.count++;
      this.phase += TARGET_RATE;
      if (this.phase < sampleRate) continue; // sampleRate: provided by the browser
      this.phase -= sampleRate;
      const average = this.sum / this.count;
      this.sum = this.count = 0;
      this.out[this.filled++] = Math.max(-1, Math.min(1, average)) * 32767;
      if (this.filled === this.out.length) {
        this.port.postMessage(this.out.slice().buffer);
        this.filled = 0;
      }
    }
    return true; // keep running
  }
});
