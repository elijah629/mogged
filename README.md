# Mogged

Private, browser-based facial analysis with Omoggle, Mogwars, and Eli scoring.
Eli performs a guided seven-pose 3D scan using MediaPipe and 3DDFA through
WebGPU or WebAssembly. Images and measurements stay on the device.

## Run

```bash
bun install
bun dev
```

Use `bun run build` and `bun start` for production.

Eli is research software, not a medical or objective assessment. Its modified
BFM2009 decoder data is academic-use-only; see
[`public/models/eli/BFM_NOTICE.md`](public/models/eli/BFM_NOTICE.md).
