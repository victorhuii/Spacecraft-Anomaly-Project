# Deployment

## Current public demo

**Mode:** Live historical telemetry dashboard.

Existing deployment responded HTTP 200 during this audit.

[Open existing demo](https://spacecraft-anomaly-project.pages.dev)

## Cloudflare Pages settings

| Setting | Value |
| --- | --- |
| Repository | `victorhuii/Spacecraft-Anomaly-Project` |
| Production branch | `main` |
| Framework | None / custom |
| Root directory | Repository root |
| Build command | `npm ci --prefix frontend && npm run build --prefix frontend` |
| Output directory | `frontend/dist` |

Connect this repository in Workers & Pages, select Pages and import the Git repository. The committed `wrangler.jsonc` records the output directory; no credentials or account IDs are committed. Cloudflare supplies the deployed URL after a successful build. Do not add a guessed `pages.dev` URL to the profile.

The committed Wrangler `vars` explicitly preserves the public backend URL; Wrangler is the configuration source of truth. Set the Pages build environment variable `VITE_API_BASE_URL=https://spacecraft-anomaly-project.onrender.com` for the current demo. The lightweight backend exposes `/channels`, `/models`, etc. at its root; `/api` is only the local Vite proxy prefix. Set `MISSIONGUARD_ALLOWED_ORIGINS` on the backend to the exact deployed Pages origin, with no wildcard.

Backend start command: `uvicorn api.demo:app --host 0.0.0.0 --port $PORT`. Install `requirements-demo.txt`, preserve the public `demo_data/` directory, and monitor `/health`, `/channels`, and `/models`. This serves frozen historical predictions without PyTorch. Full local training/inference has different dependencies. Free-host cold starts remain a deployment limitation.

## Full application hosting

**Backend:** Existing FastAPI demo API; PyTorch only for full local research/inference.

**Storage/jobs:** Precomputed demo_data files for the public demo; no database required.

**Remaining public-service work:** Pages serves React, not FastAPI. Configure VITE_API_BASE_URL to the backend root (without /api for api/demo.py), allow the exact Pages origin through MISSIONGUARD_ALLOWED_ORIGINS, and monitor backend availability/cold starts.

Static Pages does not execute the existing Python HTTP server or native C++ binaries. Reusing the local server with a public bind address is not sufficient production hardening. Use a supervised/containerized service for those runtimes, keep any secrets server-side, and enforce application-specific input/work limits. A Workers port would be a separate implementation and validation effort, not an automatic setting.

## Release checks

- Build/check the exact output directory; deploy only that directory.
- Preserve ownership, source credits and historical/synthetic labels.
- Verify returned HTTPS URL, expected assets, security headers and actual user paths after publishing.
- For API-backed demos, test health, a real data request, exact-origin CORS and visible network errors.
- Keep model artifacts, databases, raw datasets, credentials and private uploads outside the public static bundle.
- Browser visual/audio/device QA was unavailable in this session. Automated checks do not establish that testing.

References: [Cloudflare static HTML](https://developers.cloudflare.com/pages/framework-guides/deploy-anything/), [build settings](https://developers.cloudflare.com/pages/configuration/build-configuration/), [headers](https://developers.cloudflare.com/pages/configuration/headers/), [asset limits](https://developers.cloudflare.com/pages/platform/limits/).
