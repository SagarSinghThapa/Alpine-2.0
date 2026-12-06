import React from "react";

interface GlassCardProps {
  title?: string;
  subtitle?: string;
  icon?: React.ReactNode;
  className?: string;
  action?: React.ReactNode;
  children: React.ReactNode;
}

export function GlassCard({
  title,
  subtitle,
  icon,
  className = "",
  action,
  children,
}: GlassCardProps) {
  return (
    <section
      className={`bg-slate-900/75 backdrop-blur-md border border-slate-700/40 rounded-xl p-4 shadow-lg transition-colors duration-200 ${className}`}
    >
      {(title || action) && (
        <header className="flex items-start justify-between gap-3 mb-3 pb-2.5 border-b border-slate-700/40">
          <div className="flex items-center gap-2.5 min-w-0">
            {icon && <span className="text-sky-400 shrink-0">{icon}</span>}
            <div className="min-w-0">
              {title && (
                <h2 className="text-sm font-semibold tracking-tight text-slate-100 truncate">
                  {title}
                </h2>
              )}
              {subtitle && (
                <p className="text-xs text-slate-400 truncate mt-0.5">
                  {subtitle}
                </p>
              )}
            </div>
          </div>
          {action && <div className="shrink-0">{action}</div>}
        </header>
      )}
      {children}
    </section>
  );
}
