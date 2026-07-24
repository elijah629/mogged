import { CameraIcon, ImageIcon } from "lucide-react";

import {
  Field,
  FieldDescription,
  FieldGroup,
  FieldLabel,
} from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import type { Delegate } from "@/lib/landmarker/types";
import type { Backend } from "./types";
import type { FaceAnalysisController } from "./use-face-analysis";

export function InputControls({
  analysis,
}: {
  analysis: FaceAnalysisController;
}) {
  const {
    backend,
    cameraAvailable,
    cameraId,
    handleCameraChange,
    handleDelegateChange,
    handleImage,
    handleModeChange,
    mode,
    selectableCameras,
    selectedDelegate,
    setBackend,
    setSkipValidation,
    skipValidation,
  } = analysis;

  return (
    <FieldGroup className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
      <Field>
        <FieldLabel>Input mode</FieldLabel>
        <ToggleGroup
          type="single"
          value={mode}
          onValueChange={handleModeChange}
          variant="outline"
          spacing={0}
          className="w-full"
          aria-label="Input mode"
        >
          <ToggleGroupItem
            value="image"
            className="flex-1"
            disabled={backend === "eli"}
          >
            <ImageIcon data-icon="inline-start" />
            Image
          </ToggleGroupItem>
          <ToggleGroupItem
            value="camera"
            className="flex-1"
            disabled={cameraAvailable === false}
          >
            <CameraIcon data-icon="inline-start" />
            Camera
          </ToggleGroupItem>
        </ToggleGroup>
        {cameraAvailable === false && (
          <FieldDescription>No camera found.</FieldDescription>
        )}
      </Field>

      <Field>
        <FieldLabel htmlFor="backend">Scoring backend</FieldLabel>
        <Select
          value={backend}
          onValueChange={(value: Backend) => setBackend(value)}
        >
          <SelectTrigger id="backend" className="w-full">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectGroup>
              <SelectItem value="omoggle">Omoggle</SelectItem>
              <SelectItem value="mogwars">Mogwars</SelectItem>
              <SelectItem value="eli">Eli</SelectItem>
            </SelectGroup>
          </SelectContent>
        </Select>
      </Field>

      <Field data-disabled={backend === "eli"}>
        <FieldLabel htmlFor="delegate">Processor</FieldLabel>
        <Select
          value={selectedDelegate}
          disabled={backend === "eli"}
          onValueChange={(value: Delegate) => handleDelegateChange(value)}
        >
          <SelectTrigger id="delegate" className="w-full">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectGroup>
              <SelectItem value="GPU">GPU</SelectItem>
              <SelectItem value="CPU">CPU</SelectItem>
            </SelectGroup>
          </SelectContent>
        </Select>
      </Field>

      {backend !== "eli" && (
        <Field orientation="horizontal" className="sm:col-span-2 lg:col-span-4">
          <div className="flex-1">
            <FieldLabel htmlFor="skip-validation">Skip validation</FieldLabel>
            <FieldDescription>
              Score faces without pose, motion, framing, or quality checks.
            </FieldDescription>
          </div>
          <Switch
            id="skip-validation"
            checked={skipValidation}
            onCheckedChange={setSkipValidation}
            aria-label="Skip validation"
          />
        </Field>
      )}

      {mode === "camera" ? (
        <Field data-disabled={!selectableCameras.length}>
          <FieldLabel htmlFor="camera">Camera</FieldLabel>
          <Select
            value={cameraId}
            disabled={!selectableCameras.length}
            onValueChange={handleCameraChange}
          >
            <SelectTrigger id="camera" className="w-full">
              <SelectValue placeholder="Select camera" />
            </SelectTrigger>
            <SelectContent>
              <SelectGroup>
                {selectableCameras.map((camera, index) => (
                  <SelectItem
                    key={camera.deviceId || index}
                    value={camera.deviceId}
                  >
                    {camera.label || `Camera ${index + 1}`}
                  </SelectItem>
                ))}
              </SelectGroup>
            </SelectContent>
          </Select>
        </Field>
      ) : (
        <Field>
          <FieldLabel htmlFor="face-image">Image</FieldLabel>
          <Input
            id="face-image"
            type="file"
            accept="image/*"
            onChange={handleImage}
          />
        </Field>
      )}
    </FieldGroup>
  );
}
