/// <reference types="vitest" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Served from https://<user>.github.io/adaptive-instruction-profiles/
export default defineConfig({
  base: "/adaptive-instruction-profiles/",
  plugins: [react()],
  build: {
    rollupOptions: { output: { manualChunks: { recharts: ["recharts"], react: ["react", "react-dom", "react-router-dom"] } } },
  },
  test: { environment: "node", include: ["src/**/*.test.ts"] },
});
