import { useCallback, useEffect, useRef, useState } from "react";
import { Landmarker } from "@/lib/landmarker";
import type { Delegate } from "@/lib/landmarker/types";
import type { ModelState } from "./types";

type PendingLandmarker = {
  delegate: Delegate;
  extended: boolean;
  landmarker: Landmarker;
  promise: Promise<Landmarker>;
};

export function useLandmarker() {
  const [selectedDelegate, setSelectedDelegate] = useState<Delegate>("GPU");
  const [modelState, setModelState] = useState<ModelState>("idle");
  const [modelProgress, setModelProgress] = useState(0);
  const [activeDelegate, setActiveDelegate] = useState<Delegate | null>(null);
  const landmarkerRef = useRef<Landmarker | null>(null);
  const pendingRef = useRef<PendingLandmarker | null>(null);
  const selectedDelegateRef = useRef<Delegate>("GPU");
  const activeDelegateRef = useRef<Delegate | null>(null);
  const extendedRef = useRef(false);
  const generationRef = useRef(0);

  const disposeLandmarker = useCallback(() => {
    generationRef.current += 1;
    pendingRef.current?.landmarker.close();
    pendingRef.current = null;
    landmarkerRef.current?.close();
    landmarkerRef.current = null;
    activeDelegateRef.current = null;
    extendedRef.current = false;
    setActiveDelegate(null);
    setModelProgress(0);
    setModelState("idle");
  }, []);

  const selectDelegate = useCallback(
    (delegate: Delegate) => {
      if (delegate === selectedDelegateRef.current) return;
      selectedDelegateRef.current = delegate;
      setSelectedDelegate(delegate);
      disposeLandmarker();
    },
    [disposeLandmarker],
  );

  const ensureLandmarker = useCallback(
    async (delegate: Delegate, extended = false) => {
      if (delegate !== selectedDelegateRef.current) {
        throw new Error(
          "Selected delegate changed before model initialization.",
        );
      }
      if (
        landmarkerRef.current &&
        activeDelegateRef.current === delegate &&
        extendedRef.current === extended
      ) {
        return landmarkerRef.current;
      }
      if (
        pendingRef.current?.delegate === delegate &&
        pendingRef.current.extended === extended
      ) {
        return pendingRef.current.promise;
      }

      disposeLandmarker();
      const generation = generationRef.current;
      setModelState("loading");
      const landmarker = new Landmarker({
        delegate,
        numFaces: 1,
        minTrackingConfidence: 0.5,
        outputFaceBlendshapes: extended,
        outputFacialTransformationMatrixes: extended,
        minFaceDetectionConfidence: 0.35,
        minFacePresenceConfidence: 0.35,
        onLoadProgress: ({ ratio }) => {
          if (generation === generationRef.current && ratio !== undefined) {
            setModelProgress(Math.round(ratio * 100));
          }
        },
      });

      const promise = landmarker
        .initialize()
        .then(() => {
          if (
            generation !== generationRef.current ||
            delegate !== selectedDelegateRef.current
          ) {
            landmarker.close();
            throw new Error("Delegate changed while face model was loading.");
          }
          landmarkerRef.current = landmarker;
          activeDelegateRef.current = delegate;
          extendedRef.current = extended;
          setActiveDelegate(delegate);
          setModelProgress(100);
          setModelState("ready");
          return landmarker;
        })
        .catch((reason) => {
          landmarker.close();
          if (generation === generationRef.current) setModelState("idle");
          throw reason;
        })
        .finally(() => {
          if (pendingRef.current?.promise === promise)
            pendingRef.current = null;
        });

      pendingRef.current = { delegate, extended, landmarker, promise };
      return promise;
    },
    [disposeLandmarker],
  );

  useEffect(() => disposeLandmarker, [disposeLandmarker]);

  return {
    activeDelegate,
    ensureLandmarker,
    modelProgress,
    modelState,
    selectDelegate,
    selectedDelegate,
  };
}
