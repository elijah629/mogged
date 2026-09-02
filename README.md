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

## Credits

AI was used to help reverse engineer the compressed JS bundles from Omoggle
and Mogwars. I then wrote the landmark code from examples from Google, wrote
the scoring based on AI's research, and made an initial mock UI with Google
Stitch which Codex used shadcn to replicate a bit. 

AI was also used to help research the "Eli" backend I designed. I implemented it
however. AI also wrote the prep scripts and stuff to upll the model files.

Codex was primarily used.