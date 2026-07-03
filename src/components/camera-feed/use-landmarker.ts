import { useCallback, useEffect, useRef, useState } from "react";

import { type Delegate, Landmarker } from "@/lib/landmarker";

import type { ModelState } from "./types";

export function useLandmarker() {
  const [modelState, setModelState] = useState<ModelState>("idle");
  const [modelProgress, setModelProgress] = useState(0);
  const [activeDelegate, setActiveDelegate] = useState<Delegate | null>(null);
  const landmarkerRef = useRef<Landmarker | null>(null);
  const landmarkerPromiseRef = useRef<Promise<Landmarker> | null>(null);
  const activeDelegateRef = useRef<Delegate | null>(null);
  const forceCpuRef = useRef(false);

  const ensureLandmarker = useCallback(async () => {
    if (landmarkerRef.current) return landmarkerRef.current;
    if (landmarkerPromiseRef.current) return landmarkerPromiseRef.current;

    setModelState("loading");
    setModelProgress(0);
    const initialize = async () => {
      const initializeDelegate = async (delegate: Delegate) => {
        const landmarker = new Landmarker({
          delegate,
          onLoadProgress: ({ ratio }) => {
            if (ratio !== undefined) setModelProgress(Math.round(ratio * 100));
          },
        });
        try {
          await landmarker.initialize();
          return landmarker;
        } catch (reason) {
          landmarker.close();
          throw reason;
        }
      };

      let delegate: Delegate = forceCpuRef.current ? "CPU" : "GPU";
      let landmarker: Landmarker;
      try {
        landmarker = await initializeDelegate(delegate);
      } catch (reason) {
        if (delegate !== "GPU") throw reason;
        forceCpuRef.current = true;
        delegate = "CPU";
        landmarker = await initializeDelegate(delegate);
      }

      landmarkerRef.current = landmarker;
      activeDelegateRef.current = delegate;
      setActiveDelegate(delegate);
      setModelProgress(100);
      setModelState("ready");
      return landmarker;
    };

    landmarkerPromiseRef.current = initialize();
    try {
      return await landmarkerPromiseRef.current;
    } catch (reason) {
      setModelState("idle");
      throw reason;
    } finally {
      landmarkerPromiseRef.current = null;
    }
  }, []);

  const fallBackToCpu = useCallback(() => {
    if (activeDelegateRef.current !== "GPU") return false;
    landmarkerRef.current?.close();
    landmarkerRef.current = null;
    landmarkerPromiseRef.current = null;
    activeDelegateRef.current = null;
    forceCpuRef.current = true;
    setActiveDelegate(null);
    setModelState("idle");
    return true;
  }, []);

  useEffect(
    () => () => {
      landmarkerRef.current?.close();
    },
    [],
  );

  return {
    activeDelegate,
    ensureLandmarker,
    fallBackToCpu,
    modelProgress,
    modelState,
  };
}
