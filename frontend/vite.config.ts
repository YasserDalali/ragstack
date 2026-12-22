import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { fileURLToPath } from 'node:url';

// The FastAPI app serves the build from /static, so the build lives in the Python package.
export default defineConfig({
  base: '/static/',
  plugins: [react()],
  resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
  build: { outDir: '../src/ragstack/interfaces/viz/web', emptyOutDir: true, sourcemap: false },
  server: {
    port: 5173,
    // `npm run dev` talks to a running `ragstack viz`. Pages are one SPA, so every page path serves index.html.
    proxy: { '/api': { target: process.env.RAGSTACK_VIZ ?? 'http://127.0.0.1:8090', changeOrigin: true } },
  },
  test: { environment: 'node' },
});
