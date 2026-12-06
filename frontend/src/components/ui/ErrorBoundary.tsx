"use client";

import React from "react";
import { AlertCircle } from "lucide-react";

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  ErrorBoundaryState
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, message: error.message };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="rounded-xl bg-rose-950/50 border border-rose-500/40 p-4 text-xs text-rose-200 space-y-2">
          <div className="flex items-center gap-2 font-orbitron font-semibold">
            <AlertCircle className="w-4 h-4 text-rose-400" />
            Dashboard Panel Error
          </div>
          <p>{this.state.message}</p>
          <p className="font-mono text-[11px] text-slate-300 bg-black/40 p-2 rounded">
            uvicorn backend.app.main:app --reload --port 8000
          </p>
        </div>
      );
    }
    return this.props.children;
  }
}
