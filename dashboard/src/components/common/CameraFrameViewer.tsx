"use client";

import { useEffect, useState } from "react";
import { AlertTriangle, Camera, EyeOff } from "lucide-react";
import { api } from "@/lib/api";
import type { FrameKind } from "@/types/api";

interface CameraFrameViewerProps {
  sessionId: string;
  kind: FrameKind;
  step: number;
  resetGeneration?: number;
  availableKinds: FrameKind[];
  unavailableReason?: string;
  title: string;
  badgeText?: string;
  nonMetricNotice?: boolean;
  className?: string;
}

export function CameraFrameViewer({
  sessionId,
  kind,
  step,
  resetGeneration = 0,
  availableKinds,
  unavailableReason,
  title,
  badgeText,
  nonMetricNotice = false,
  className = "",
}: CameraFrameViewerProps) {
  const isAvailable = availableKinds.includes(kind);
  const [imgError, setImgError] = useState<string | null>(null);
  const [loadedSrc, setLoadedSrc] = useState<string | null>(null);

  const targetUrl = isAvailable
    ? api.frameUrl(sessionId, kind, step, resetGeneration)
    : null;

  useEffect(() => {
    setImgError(null);
    if (!targetUrl) {
      setLoadedSrc(null);
      return;
    }
    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (!cancelled) {
        setLoadedSrc(targetUrl);
        setImgError(null);
      }
    };
    img.onerror = () => {
      if (!cancelled) {
        setImgError(
          unavailableReason ||
            `Frame layer '${kind}' unavailable at step ${step}.`
        );
      }
    };
    img.src = targetUrl;
    return () => {
      cancelled = true;
    };
  }, [targetUrl, kind, step, unavailableReason]);

  return (
    <div
      data-testid={`camera-frame-${kind}`}
      className={`studio-panel flex flex-col overflow-hidden ${className}`}
    >
      <div className="studio-panel-header">
        <div className="flex items-center gap-1.5 min-w-0">
          <Camera className="w-3.5 h-3.5 text-aurora shrink-0" />
          <span className="studio-label truncate">{title}</span>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          {nonMetricNotice && (
            <span className="px-1.5 py-0.5 text-[10px] font-mono-num font-semibold bg-amber-950/90 text-amber-200 border border-amber-600/70 rounded-xs">
              NON-METRIC RELATIVE DEPTH
            </span>
          )}
          {badgeText && (
            <span className="px-1.5 py-0.5 text-[10px] font-mono-num bg-studio-graphite text-arctic-muted border border-studio-border rounded-xs">
              {badgeText}
            </span>
          )}
          <span className="text-[10px] font-mono-num text-arctic-dim">
            step #{step}
          </span>
        </div>
      </div>

      <div className="relative bg-studio-obsidian aspect-[4/3] w-full flex items-center justify-center overflow-hidden">
        {!isAvailable ? (
          <div
            data-testid={`frame-unavailable-${kind}`}
            className="flex flex-col items-center justify-center text-center px-4 py-6 gap-2"
          >
            <EyeOff className="w-6 h-6 text-arctic-dim" />
            <div className="text-xs font-semibold text-arctic-muted uppercase tracking-wider">
              Layer Unavailable ({kind})
            </div>
            <p className="text-[11px] text-arctic-dim max-w-xs leading-relaxed">
              {unavailableReason ||
                `Layer '${kind}' is not produced in the current operating mode or replay record. No placeholder imagery is fabricated.`}
            </p>
          </div>
        ) : imgError ? (
          <div className="flex flex-col items-center justify-center text-center px-4 py-6 gap-2">
            <AlertTriangle className="w-5 h-5 text-amber-400" />
            <p className="text-[11px] text-amber-200 max-w-xs">{imgError}</p>
          </div>
        ) : loadedSrc ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img
            src={loadedSrc}
            alt={`${title} frame ${step}`}
            className="w-full h-full object-contain select-none"
          />
        ) : (
          <div className="text-[11px] font-mono-num text-arctic-dim">
            Fetching real frame #{step}...
          </div>
        )}
      </div>
    </div>
  );
}
