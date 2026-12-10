import { defineConfig } from 'vite';
import { VitePWA } from 'vite-plugin-pwa';
import { execSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readdirSync, readFileSync } from 'node:fs';

// Content hash of every file in public/models. The app adds it to the model URL (?v=...), so a retrained model with the same
// file name gets a new URL and phones download it, instead of the offline cache serving the old copy forever.
const MODEL_HASHES: Record<string, string> = {};
for (const f of readdirSync('public/models')) {
  MODEL_HASHES[f] = createHash('sha256').update(readFileSync(`public/models/${f}`)).digest('hex').slice(0, 12);
}

// When each model file was last committed (ISO time), shown on the camera screen as "Model dd-mm-hh:mm".
// Needs the full git history (deploy.yml checks out with fetch-depth: 0); uncommitted files get no date.
const MODEL_DATES: Record<string, string> = {};
for (const f of Object.keys(MODEL_HASHES)) {
  try { const d = execSync(`git log -1 --format=%cI -- "public/models/${f}"`).toString().trim(); if (d) MODEL_DATES[f] = d; } catch { /* no git */ }
}
// Shown in the app menu so it is clear which version a phone is running.
let commit = 'dev';
try { commit = execSync('git rev-parse --short HEAD').toString().trim(); } catch { /* not a git checkout */ }
const BUILD = `${new Date().toISOString().slice(0, 16).replace('T', ' ')} UTC · ${commit}`;

export default defineConfig({
  base: './',
  define: { __BUILD__: JSON.stringify(BUILD), __MODEL_HASHES__: JSON.stringify(MODEL_HASHES), __MODEL_DATES__: JSON.stringify(MODEL_DATES) },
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
        // A new version takes over as soon as it is downloaded. Without these it waited until every tab of the app was
        // closed, which on a phone (installed app kept in memory) meant practically never: phones stayed on old versions.
        skipWaiting: true,
        clientsClaim: true,
        cleanupOutdatedCaches: true,
        globPatterns: ['**/*.{js,css,html,svg,png}'],
        maximumFileSizeToCacheInBytes: 5 * 1024 * 1024,
        // Large model + runtime files are cached on first use, not precached.
        runtimeCaching: [
          {
            urlPattern: ({ url }) => /\/models\/|\.wasm$/.test(url.pathname),
            handler: 'CacheFirst',
            options: {
              // New name: drops the old cache, whose model entries had no version in the URL and could never update.
              cacheName: 'visionkit-assets-v2',
              cacheableResponse: { statuses: [200] },
              rangeRequests: true,
              // Old versions of a model stay in the cache until pushed out; keep the cache bounded.
              expiration: { maxEntries: 24, purgeOnQuotaError: true },
            },
          },
        ],
      },
    }),
  ],
});
