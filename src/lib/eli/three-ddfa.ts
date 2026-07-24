import { clamp, median, scoreCanonicalFace68 } from "@/lib/scoring/math";
import { type EliRuntime, getEliRuntime } from "./capability";

const MODEL_URL = "/models/eli/mb1_120x120.onnx";
const DECODER_URL = "/models/eli/3ddfa_sparse.bin";
const WEBGPU_WASM_URL = "/models/eli/ort-wasm-simd-threaded.jsep.wasm";
const CPU_WASM_URL = "/models/eli/ort-wasm-simd-threaded.wasm";
const PARAMETER_COUNT = 62;
const SHAPE_COUNT = 40;
const LANDMARK_VALUE_COUNT = 68 * 3;
const EXPECTED_DECODER_FLOATS =
  PARAMETER_COUNT * 2 +
  LANDMARK_VALUE_COUNT +
  LANDMARK_VALUE_COUNT * SHAPE_COUNT +
  LANDMARK_VALUE_COUNT * 10;

type OrtModule = typeof import("onnxruntime-web");

type ThreeDdfaModel = {
  ort: OrtModule;
  session: import("onnxruntime-web").InferenceSession;
  parameterMean: Float32Array;
  parameterStd: Float32Array;
  meanFace: Float32Array;
  shapeBasis: Float32Array;
  runtime: EliRuntime;
};

export type ThreeDdfaReconstruction = {
  modelVersion: string;
  identityConsistency: number;
  structure: ReturnType<typeof scoreCanonicalFace68>;
};

let modelPromise: Promise<ThreeDdfaModel> | undefined;

export async function prepareThreeDdfa() {
  await getModel();
}

export async function reconstructThreeDdfa(
  inputs: readonly Float32Array[],
): Promise<ThreeDdfaReconstruction> {
  if (!inputs.length) throw new Error("3DDFA received no scan frames.");
  const model = await getModel();
  const normalizedParameters: Float32Array[] = [];

  for (const values of inputs) {
    if (values.length !== 3 * 120 * 120) {
      throw new Error("3DDFA received an invalid input tensor.");
    }
    const input = new model.ort.Tensor("float32", values, [1, 3, 120, 120]);
    const outputs = await model.session.run({ input });
    const output = outputs.output ?? Object.values(outputs)[0];
    if (!output || output.data.length !== PARAMETER_COUNT) {
      input.dispose();
      output?.dispose();
      throw new Error("3DDFA returned invalid parameters.");
    }
    normalizedParameters.push(
      Float32Array.from(output.data as ArrayLike<number>),
    );
    input.dispose();
    output.dispose();
  }

  const shape = new Float32Array(SHAPE_COUNT);
  const deviations: number[] = [];
  for (let component = 0; component < SHAPE_COUNT; component++) {
    const values = normalizedParameters.map(
      (parameters) => parameters[12 + component],
    );
    const center = median(values);
    shape[component] =
      center * model.parameterStd[12 + component] +
      model.parameterMean[12 + component];
    deviations.push(...values.map((value) => Math.abs(value - center)));
  }

  const points = new Float32Array(LANDMARK_VALUE_COUNT);
  for (let coordinate = 0; coordinate < LANDMARK_VALUE_COUNT; coordinate++) {
    let value = model.meanFace[coordinate];
    const basisOffset = coordinate * SHAPE_COUNT;
    for (let component = 0; component < SHAPE_COUNT; component++) {
      value += model.shapeBasis[basisOffset + component] * shape[component];
    }
    points[coordinate] = value;
  }

  return {
    modelVersion: `eli-3ddfa-v2-mb1-${model.runtime}-2`,
    identityConsistency: clamp(Math.exp(-median(deviations) / 0.45), 0, 1),
    structure: scoreCanonicalFace68(points),
  };
}

function getModel() {
  modelPromise ??= loadModel().catch((error) => {
    modelPromise = undefined;
    throw error;
  });
  return modelPromise;
}

async function loadModel(): Promise<ThreeDdfaModel> {
  const preferredRuntime = getEliRuntime();
  let runtime = preferredRuntime;
  let initialized: Awaited<ReturnType<typeof initializeRuntime>>;
  try {
    initialized = await initializeRuntime(runtime);
  } catch (error) {
    if (runtime !== "webgpu") throw error;
    runtime = "wasm";
    initialized = await initializeRuntime(runtime);
  }

  const decoderResponse = await fetch(DECODER_URL);
  if (!decoderResponse.ok) {
    throw new Error(
      `Unable to load 3DDFA decoder (${decoderResponse.status}).`,
    );
  }
  const decoder = new Float32Array(await decoderResponse.arrayBuffer());
  if (decoder.length !== EXPECTED_DECODER_FLOATS) {
    throw new Error("3DDFA decoder has an invalid size.");
  }

  let offset = 0;
  const take = (length: number) => {
    const values = decoder.subarray(offset, offset + length);
    offset += length;
    return values;
  };
  return {
    ...initialized,
    parameterMean: take(PARAMETER_COUNT),
    parameterStd: take(PARAMETER_COUNT),
    meanFace: take(LANDMARK_VALUE_COUNT),
    shapeBasis: take(LANDMARK_VALUE_COUNT * SHAPE_COUNT),
    runtime,
  };
}

async function initializeRuntime(runtime: EliRuntime) {
  const ort: OrtModule =
    runtime === "webgpu"
      ? await import("onnxruntime-web/webgpu")
      : await import("onnxruntime-web/wasm");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = {
    wasm: runtime === "webgpu" ? WEBGPU_WASM_URL : CPU_WASM_URL,
  };
  const session = await ort.InferenceSession.create(MODEL_URL, {
    executionProviders: [runtime],
    executionMode: "sequential",
    graphOptimizationLevel: "all",
  });
  return { ort, session };
}
