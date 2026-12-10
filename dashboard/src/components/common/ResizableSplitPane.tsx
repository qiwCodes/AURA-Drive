"use client";

import { useCallback, useEffect, useRef, useState } from "react";

interface ResizableSplitPaneProps {
  left: React.ReactNode;
  right: React.ReactNode;
  initialLeftPercent?: number;
  minLeftPercent?: number;
  maxLeftPercent?: number;
  className?: string;
}

export function ResizableSplitPane({
  left,
  right,
  initialLeftPercent = 64,
  minLeftPercent = 40,
  maxLeftPercent = 78,
  className = "",
}: ResizableSplitPaneProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [leftPct, setLeftPct] = useState(initialLeftPercent);
  const draggingRef = useRef(false);

  const onMouseDown = useCallback(() => {
    draggingRef.current = true;
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";
  }, []);

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (!draggingRef.current || !containerRef.current) return;
      const rect = containerRef.current.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = ((e.clientX - rect.left) / rect.width) * 100;
      setLeftPct(Math.max(minLeftPercent, Math.min(maxLeftPercent, pct)));
    };
    const onUp = () => {
      if (!draggingRef.current) return;
      draggingRef.current = false;
      document.body.style.cursor = "";
      document.body.style.userSelect = "";
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [minLeftPercent, maxLeftPercent]);

  return (
    <div
      ref={containerRef}
      className={`flex flex-col lg:flex-row w-full h-full min-h-0 gap-2 lg:gap-0 ${className}`}
    >
      <div
        className="min-w-0 min-h-0 flex flex-col lg:pr-1"
        style={{ flexBasis: `${leftPct}%`, flexGrow: 0, flexShrink: 0 }}
      >
        {left}
      </div>
      <div
        role="separator"
        aria-orientation="vertical"
        title="Drag to resize research panels"
        onMouseDown={onMouseDown}
        className="hidden lg:flex w-2 cursor-col-resize items-center justify-center group shrink-0"
      >
        <div className="w-[2px] h-16 bg-studio-hairline group-hover:bg-aurora transition-colors rounded-full" />
      </div>
      <div className="min-w-0 min-h-0 flex-1 flex flex-col lg:pl-1">
        {right}
      </div>
    </div>
  );
}
