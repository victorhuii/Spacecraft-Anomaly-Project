
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Prevent a successful Pages build that still points at the local-only /api proxy.
if (process.env.CF_PAGES === '1') {
  const value = process.env.VITE_API_BASE_URL;
  if (!value) throw new Error('Set VITE_API_BASE_URL to the public HTTPS backend before building Pages.');
  const api = new URL(value);
  if (api.protocol !== 'https:' || api.username || api.password) {
    throw new Error('VITE_API_BASE_URL must be a public HTTPS URL without credentials.');
  }
}

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
})
