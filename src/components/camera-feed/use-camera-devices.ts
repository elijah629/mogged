import {
  type Dispatch,
  type RefObject,
  type SetStateAction,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";

import { cameraErrorMessage } from "./analysis-utils";
import type { CameraState } from "./types";

type CameraDevicesOptions = {
  videoRef: RefObject<HTMLVideoElement | null>;
  beforeStart: () => void;
  onUnavailable: () => void;
  setError: Dispatch<SetStateAction<string | null>>;
};

export function useCameraDevices({
  videoRef,
  beforeStart,
  onUnavailable,
  setError,
}: CameraDevicesOptions) {
  const [cameraAvailable, setCameraAvailable] = useState<boolean | null>(null);
  const [cameras, setCameras] = useState<MediaDeviceInfo[]>([]);
  const [cameraId, setCameraId] = useState("");
  const [cameraState, setCameraState] = useState<CameraState>("idle");
  const streamRef = useRef<MediaStream | null>(null);

  const stopCamera = useCallback(() => {
    for (const track of streamRef.current?.getTracks() ?? []) track.stop();
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraState("idle");
  }, [videoRef]);

  const refreshCameras = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) {
      setCameraAvailable(false);
      setCameras([]);
      onUnavailable();
      return;
    }

    try {
      const devices = (await navigator.mediaDevices.enumerateDevices()).filter(
        (device) => device.kind === "videoinput",
      );
      setCameras(devices);
      setCameraAvailable(devices.length > 0);
      if (!devices.length) onUnavailable();
      setCameraId((current) =>
        devices.some((device) => device.deviceId === current)
          ? current
          : (devices[0]?.deviceId ?? ""),
      );
    } catch {
      setCameraAvailable(false);
      setCameras([]);
      onUnavailable();
    }
  }, [onUnavailable]);

  const startCamera = useCallback(
    async (requestedCameraId?: string) => {
      stopCamera();
      beforeStart();
      setCameraState("requesting");

      try {
        const deviceId = requestedCameraId || cameraId;
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: deviceId
            ? { deviceId: { exact: deviceId } }
            : { facingMode: "user" },
        });
        streamRef.current = stream;
        const video = videoRef.current;
        if (!video) throw new Error("Camera preview is unavailable.");
        video.srcObject = stream;
        await video.play();
        setCameraState("live");
        const activeId = stream.getVideoTracks()[0]?.getSettings().deviceId;
        if (activeId) setCameraId(activeId);
        await refreshCameras();
      } catch (reason) {
        stopCamera();
        setError(cameraErrorMessage(reason));
      }
    },
    [beforeStart, cameraId, refreshCameras, setError, stopCamera, videoRef],
  );

  const handleCameraChange = useCallback(
    (value: string) => {
      setCameraId(value);
      if (cameraState === "live") void startCamera(value);
    },
    [cameraState, startCamera],
  );

  useEffect(() => {
    void refreshCameras();
    const mediaDevices = navigator.mediaDevices;
    mediaDevices?.addEventListener("devicechange", refreshCameras);
    return () =>
      mediaDevices?.removeEventListener("devicechange", refreshCameras);
  }, [refreshCameras]);

  useEffect(
    () => () => {
      for (const track of streamRef.current?.getTracks() ?? []) track.stop();
    },
    [],
  );

  return {
    cameraAvailable,
    cameraId,
    cameraState,
    handleCameraChange,
    selectableCameras: cameras.filter((camera) => camera.deviceId),
    startCamera,
    stopCamera,
  };
}
