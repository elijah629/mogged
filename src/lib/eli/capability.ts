export type EliRuntime = "webgpu" | "wasm";

export type EliCapability =
  | { supported: true; benchmarkMs: number; runtime: EliRuntime }
  | { supported: false; reason: string };

type NavigatorWithGpu = Navigator & {
  gpu?: {
    requestAdapter(): Promise<{
      requestDevice(): Promise<{ destroy(): void }>;
    } | null>;
  };
};

let selectedRuntime: EliRuntime | undefined;

export function getEliRuntime(): EliRuntime {
  return selectedRuntime ?? (isAppleMobile() ? "wasm" : "webgpu");
}

export async function checkEliCapability(): Promise<EliCapability> {
  if (!navigator.mediaDevices?.getUserMedia) {
    return { supported: false, reason: "Eli requires browser camera access." };
  }
  if (typeof WebAssembly !== "object") {
    return { supported: false, reason: "Eli requires WebAssembly support." };
  }

  const startedAt = performance.now();
  const browser = navigator as NavigatorWithGpu;
  if (!isAppleMobile() && browser.gpu) {
    try {
      const adapter = await browser.gpu.requestAdapter();
      if (adapter) {
        const device = await adapter.requestDevice();
        device.destroy();
        selectedRuntime = "webgpu";
        return {
          supported: true,
          benchmarkMs: performance.now() - startedAt,
          runtime: selectedRuntime,
        };
      }
    } catch {
      // WebGPU is optional. WASM remains browser-local and broadly supported.
    }
  }

  selectedRuntime = "wasm";
  return {
    supported: true,
    benchmarkMs: performance.now() - startedAt,
    runtime: selectedRuntime,
  };
}

function isAppleMobile() {
  return (
    /iPad|iPhone|iPod/.test(navigator.userAgent) ||
    (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1)
  );
}
