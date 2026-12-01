import { defineConfig } from 'vite';
import { VitePWA } from 'vite-plugin-pwa';
import { execSync } from 'node:child_process';

// Shown in the app menu so it is clear which version a phone is running.
let commit = 'dev';
try { commit = execSync('git rev-parse --short HEAD').toString().trim(); } catch { /* not a git checkout */ }
const BUILD = `${new Date().toISOString().slice(0, 16).replace('T', ' ')} UTC · ${commit}`;

export default defineConfig({
  base: './',
  define: { __BUILD__: JSON.stringify(BUILD) },
  build: { target: 'es2022' },
  plugins: [
    VitePWA({
      registerType: 'autoUpdate',
      injectRegister: false, // registered in src/main.ts so the page reloads itself when a new version is ready
      includeAssets: ['icon.svg'],
      manifest: {
        name: 'VisionKit',
        short_name: 'VisionKit',
        description: 'On-device manufacturing vision AI. Nothing leaves your phone.',
        theme_color: '#f3f5fb',
        background_color: '#f3f5fb',
        display: 'standalone',
        start_url: './',
        scope: './',
        icons: [
          { src: 'icon-192.png', sizes: '192x192', type: 'image/png' },
          { src: 'icon-512.png', sizes: '512x512', type: 'image/png', purpose: 'any maskable' },
        ],
      },
      workbox: {
        globPatterns: ['**/*.{js,css,html,svg,png}'],
        maximumFileSizeToCacheInBytes: 5 * 1024 * 1024,
        // Large model + runtime files are cached on first use, not precached.
        runtimeCaching: [
          {
            urlPattern: ({ url }) => /\/models\/|\.wasm$/.test(url.pathname),
            handler: 'CacheFirst',
            options: {
              cacheName: 'visionkit-assets',
              cacheableResponse: { statuses: [200] },
              rangeRequests: true,
            },
          },
        ],
      },
    }),
  ],
});
