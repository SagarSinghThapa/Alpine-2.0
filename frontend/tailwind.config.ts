import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        "alpine-bg": "#0b1120",
        "alpine-surface": "#111827",
        "alpine-card": "rgba(17, 24, 39, 0.78)",
        "alpine-border": "rgba(148, 163, 184, 0.16)",
        "alpine-accent": "#38bdf8",
        "alpine-safe": "#2a9d8f",
        "alpine-caution": "#e9c46a",
        "alpine-hazardous": "#e76f51",
        "alpine-insufficient": "#94a3b8",
      },
      fontFamily: {
        sans: ["var(--font-inter)", "system-ui", "sans-serif"],
        inter: ["var(--font-inter)", "system-ui", "sans-serif"],
      },
    },
  },
  plugins: [],
};

export default config;
