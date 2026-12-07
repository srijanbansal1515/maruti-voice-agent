// Microphone and speaker.
const SPEAKER_RATE = 24000; // must match app/serializer.py

export class CallAudio {
  // Call this directly from a tap: iPhones only allow sound that a tap started.
  constructor() {
    this.context = new AudioContext(); // at the device's own rate, which Safari needs
    this.context.resume();
    // iPhones pause audio for things like a phone call; carry on when it's over.
    this.context.onstatechange = () => this.wake();
    this.meter = this.context.createAnalyser(); // measures loudness for the animation
    this.meter.fftSize = 512;
    this.samples = new Uint8Array(this.meter.fftSize);
    this.playing = new Set();
    this.nextTime = 0;
  }

  wake() {
    if (this.context.state !== "running" && this.context.state !== "closed") {
      this.context.resume().catch(() => {});
    }
  }

  async openMic() {
    // Echo cancellation stops the bot's own voice from interrupting it.
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    if (this.closed) return stream.getTracks().forEach((t) => t.stop()); // stopped meanwhile
    this.stream = stream;
  }

  async startMic(onChunk) {
    // Not in openMic: this comes from the server, which may have been asleep then.
    await this.context.audioWorklet.addModule("/static/mic-worklet.js");
    if (this.closed) return;
    const mic = this.context.createMediaStreamSource(this.stream);
    const worklet = new AudioWorkletNode(this.context, "mic");
    worklet.port.onmessage = (e) => onChunk(e.data);
    mic.connect(worklet).connect(this.context.destination); // it outputs silence
    mic.connect(this.meter);
  }

  // Queue each piece of audio to begin exactly when the previous one ends.
  play(data) {
    const pcm = new Int16Array(data);
    const buffer = this.context.createBuffer(1, pcm.length, SPEAKER_RATE);
    buffer.getChannelData(0).set(Float32Array.from(pcm, (v) => v / 32768));
    const source = this.context.createBufferSource();
    source.buffer = buffer;
    source.connect(this.context.destination);
    source.connect(this.meter);
    this.nextTime = Math.max(this.nextTime, this.context.currentTime + 0.08); // cushion for jitter
    source.start(this.nextTime);
    this.nextTime += buffer.duration;
    this.playing.add(source);
    source.onended = () => this.playing.delete(source);
  }

  // Barge-in: drop everything already queued.
  stopPlayback() {
    this.playing.forEach((source) => source.stop());
    this.playing.clear();
    this.nextTime = 0;
  }

  // How much queued speech is still to play.
  secondsLeft() {
    return Math.max(0, this.nextTime - this.context.currentTime);
  }

  // How loud it is right now, from 0 to 1.
  level() {
    this.meter.getByteTimeDomainData(this.samples);
    let sum = 0;
    for (const v of this.samples) sum += ((v - 128) / 128) ** 2;
    return Math.min(1, Math.sqrt(sum / this.samples.length) * 5);
  }

  close() {
    this.closed = true;
    this.stopPlayback();
    this.stream?.getTracks().forEach((t) => t.stop()); // turns off the mic light
    if (this.context.state !== "closed") this.context.close();
  }
}
