// THAMAN service worker — installability + offline fallback only.
// Network-first for everything: a deploy must reach returning visitors on their
// next load (the previous cache-first worker kept serving the old page).
const CACHE = 'thaman-v5';
const SHELL = ['/ui', '/ui/app.bundle.css', '/ui/vendor/leaflet/leaflet-1.9.4.js', '/ui/shared/brand/favicon.svg'];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL).catch(() => {})));
  self.skipWaiting();
});

self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (e) => {
  const req = e.request;
  const url = new URL(req.url);
  if (req.method !== 'GET' || url.origin !== self.location.origin) return;
  // API responses are never cached
  if (!url.pathname.startsWith('/ui') && url.pathname !== '/') return;
  e.respondWith(
    fetch(req)
      .then((res) => {
        if (res.ok) { const copy = res.clone(); caches.open(CACHE).then((c) => c.put(req, copy)); }
        return res;
      })
      .catch(() => caches.match(req))
  );
});
