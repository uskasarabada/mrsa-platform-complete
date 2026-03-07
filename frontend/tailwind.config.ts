import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        navy:  { DEFAULT: "#0a0e1a", 800: "#0f1628", 700: "#141d35", 600: "#1a2545" },
        teal:  { DEFAULT: "#0d9488", 400: "#2dd4bf", 300: "#5eead4" },
        cyan:  { DEFAULT: "#06b6d4", 400: "#22d3ee" },
        indigo:{ DEFAULT: "#6366f1", 400: "#818cf8" },
        violet:{ DEFAULT: "#8b5cf6", 400: "#a78bfa" },
        emerald:{ DEFAULT: "#10b981", 400: "#34d399" },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "Fira Code", "monospace"],
      },
      boxShadow: {
        glow:        "0 0 20px rgba(13,148,136,0.25)",
        "glow-lg":   "0 0 40px rgba(13,148,136,0.35)",
        "glow-indigo":"0 0 24px rgba(99,102,241,0.30)",
      },
      backgroundImage: {
        "grid-pattern":
          "linear-gradient(rgba(255,255,255,0.03) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.03) 1px, transparent 1px)",
        "hero-gradient":
          "radial-gradient(ellipse 80% 50% at 50% -20%, rgba(13,148,136,0.15) 0%, transparent 60%), radial-gradient(ellipse 60% 40% at 80% 100%, rgba(99,102,241,0.10) 0%, transparent 60%)",
      },
    },
  },
  plugins: [],
};

export default config;
