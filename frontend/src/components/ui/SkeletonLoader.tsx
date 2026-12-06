import React from "react";

export function SkeletonLoader({ className = "h-56" }: { className?: string }) {
  return (
    <div
      className={`w-full rounded-xl bg-white/5 border border-white/10 animate-pulse ${className}`}
    />
  );
}
