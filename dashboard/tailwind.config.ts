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
        studio: {
          obsidian: "#070B10",
          graphite: "#0D131C",
          navy: "#131C28",
          panel: "#111925",
          elevated: "#182334",
          hairline: "#223044",
          border: "#2A3B52",
        },
        arctic: {
          DEFAULT: "#F1F5F9",
          muted: "#94A3B8",
          dim: "#64748B",
        },
        aurora: {
          DEFAULT: "#14B8A6",
          bright: "#2DD4BF",
          deep: "#0F766E",
        },
        signal: {
          ok: "#10B981",
          warn: "#F59E0B",
          danger: "#F43F5E",
          info: "#38BDF8",
          gt: "#A78BFA",
        },
      },
      fontFamily: {
        sans: ['"IBM Plex Sans"', "system-ui", "sans-serif"],
        mono: ['"JetBrains Mono"', "ui-monospace", "monospace"],
      },
      borderRadius: {
        xs: "2px",
        sm: "4px",
        md: "6px",
      },
    },
  },
  plugins: [],
};

export default config;
