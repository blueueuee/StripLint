import { fileURLToPath, URL } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": fileURLToPath(new URL("./src", import.meta.url)),
      "@shared": fileURLToPath(new URL("../shared/schemas/generated", import.meta.url)),
      "@fixtures": fileURLToPath(new URL("../shared/schemas/fixtures", import.meta.url)),
    },
  },
  server: {
    port: 5173,
    fs: {
      allow: [".", "../shared/schemas"],
    },
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
  build: {
    rollupOptions: {
      output: {
        manualChunks: {
          "vendor-three": ["three", "@react-three/fiber", "@react-three/drei"],
          "vendor-motion": ["gsap", "lenis"],
          "vendor-router": ["react", "react-dom", "react-router-dom"],
        },
      },
    },
  },
});
