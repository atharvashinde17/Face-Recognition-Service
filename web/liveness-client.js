/*
 * Liveness client shared by verify_live.html and public_verify.html.
 *
 * A blink lasts 100-400 ms, so the camera has to be sampled often. This script captures small
 * frames at a steady ~12 fps into a queue and, independently, uploads them to
 * POST /liveness/frame in batches (one request in flight at a time). A slow server or network
 * therefore never lowers the sampling rate: frames simply travel in bigger batches.
 *
 *   const run = new LivenessRun({ video, apiBase, onUpdate });
 *   const status = await run.start();   // 'PASSED', 'TIMEOUT', 'SPOOF_DETECTED', 'FAILED', ...
 *   run.sessionId                       // send with the verification request
 */
(function () {
  const TERMINAL = ['PASSED', 'FAILED', 'TIMEOUT', 'SPOOF_DETECTED'];

  class LivenessRun {
    // 640 px wide frames: at lower resolutions the eye opening is only a few pixels tall and
    // the eye measurement becomes too noisy to separate blinks from noise.
    constructor({ video, apiBase, onUpdate = () => {}, fps = 12, width = 640, quality = 0.7,
                  maxBatch = 12, maxQueue = 36 }) {
      Object.assign(this, { video, apiBase, onUpdate, fps, width, quality, maxBatch, maxQueue });
      this.canvas = document.createElement('canvas');
      this.queue = [];
      this.stopped = false;
      this.sessionId = null;
    }

    cameraReady() {
      return this.video.readyState >= 2 && this.video.videoWidth > 0 && this.video.videoHeight > 0;
    }

    captureFrame() {
      if (!this.cameraReady()) return null;
      const scale = Math.min(1, this.width / this.video.videoWidth);
      this.canvas.width = Math.round(this.video.videoWidth * scale);
      this.canvas.height = Math.round(this.video.videoHeight * scale);
      this.canvas.getContext('2d').drawImage(this.video, 0, 0, this.canvas.width, this.canvas.height);
      return this.canvas.toDataURL('image/jpeg', this.quality).split(',')[1];
    }

    async start() {
      const res = await fetch(`${this.apiBase}/liveness/start`, { method: 'POST' });
      if (!res.ok) throw new Error(`Could not start liveness session (HTTP ${res.status})`);
      const start = await res.json();
      this.sessionId = start.sessionId;
      this.onUpdate({ status: 'PENDING', blinkCount: 0, blinksRequired: start.blinksRequired,
                      message: start.instruction, eyeOpenness: null });

      // Producer: steady capture, independent of the network.
      this.timer = setInterval(() => {
        const image = this.captureFrame();
        if (!image) return;
        this.queue.push({ image, t: performance.now() });
        if (this.queue.length > this.maxQueue) this.queue.splice(0, this.queue.length - this.maxQueue);
      }, Math.round(1000 / this.fps));

      try {
        return await this.uploadLoop();
      } finally {
        this.stop();
      }
    }

    async uploadLoop() {
      while (!this.stopped) {
        if (this.queue.length === 0) {
          await new Promise(r => setTimeout(r, 40));
          continue;
        }
        const batch = this.queue.splice(0, this.maxBatch);
        let data;
        try {
          const res = await fetch(`${this.apiBase}/liveness/frame`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              sessionId: this.sessionId,
              images: batch.map(f => f.image),
              timestamps: batch.map(f => f.t),
            }),
          });
          if (!res.ok) return 'FAILED';
          data = await res.json();
        } catch (err) {
          return 'FAILED';
        }
        this.onUpdate(data);
        if (TERMINAL.includes(data.status)) return data.status;
      }
      return 'FAILED';
    }

    stop() {
      this.stopped = true;
      clearInterval(this.timer);
      this.queue = [];
    }
  }

  /* Small status widget: blink dots plus an eye-openness bar. */
  function renderBlinkMeter(container, data) {
    if (!container) return;
    const required = data.blinksRequired || 2;
    const count = Math.min(data.blinkCount || 0, required);
    let dots = '';
    for (let i = 0; i < required; i++) {
      dots += `<span class="blink-dot${i < count ? ' done' : ''}"></span>`;
    }
    const open = data.eyeOpenness == null ? null : Math.max(0, Math.min(1.2, data.eyeOpenness));
    const bar = open == null ? 0 : Math.round((open / 1.2) * 100);
    container.style.display = 'block';
    container.innerHTML = `
      <div class="blink-row"><span>Blinks</span>${dots}<span class="blink-count">${count}/${required}</span></div>
      <div class="eye-row"><span>Eyes</span>
        <div class="eye-bar"><div class="eye-fill${open != null && open < 0.78 ? ' closed' : ''}" style="width:${bar}%"></div></div>
      </div>`;
  }

  window.LivenessRun = LivenessRun;
  window.renderBlinkMeter = renderBlinkMeter;
})();
