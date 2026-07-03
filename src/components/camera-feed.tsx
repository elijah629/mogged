"use client";

import { FaceInputCard } from "@/components/camera-feed/face-input-card";
import { ScoreCard } from "@/components/camera-feed/score-card";
import { useFaceAnalysis } from "@/components/camera-feed/use-face-analysis";

export function CameraFeed() {
  const analysis = useFaceAnalysis();

  return (
    <main className="mx-auto flex w-full max-w-6xl flex-1 flex-col gap-6 px-4 py-6 sm:px-6 lg:py-10">
      <header className="flex flex-col gap-1">
        <h1 className="text-2xl font-semibold tracking-tight">Mogged</h1>
        <p className="text-sm text-muted-foreground">Face ranking</p>
      </header>

      <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,1fr)_22rem]">
        <FaceInputCard analysis={analysis} />
        <ScoreCard analysis={analysis} />
      </div>
    </main>
  );
}
