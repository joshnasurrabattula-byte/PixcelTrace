# PIXELTRACE 2.0 — Phase 0 Repository Audit (Read-Only)

**Audit Date:** 2026-12-23  
**Commit Audited:** `850d04d03f119323d8cb0009f49ba9412326663b` (`850d04d chore: rename remaining VERITAS references to PIXELTRACE`)  
**Scope:** Read-only architecture, frontend, manipulation detection, forensics, and API contract audit. No source, config, dependency, or test files were edited.

---

## 1. Summary

PIXELTRACE has a **working, well-separated FastAPI + React 19 + TruFor + OpenFake SwinV2 + C2PA + SQLite foundation** (`38/38` backend tests pass, frontend `tsc` and `vite build` pass, and real CPU TruFor inference was executed and verified in this audit). However, several concrete engineering gaps should be addressed before and during the PIXELTRACE 2.0 upgrade:

1. **EXIF orientation mismatch (High):** TruFor (`member2/src/preprocessing.py:105`), the highlight renderer (`manipulation_detector.py:122`), `models/ai_detector/predictor.py:66`, and OpenCV `cv2.imread` (`noise.py:136`, `compression.py:15`) auto-rotate JPEGs with EXIF Orientation flags, while `ela.py:21`, `image_service.py:32`, and `metadata.py:306` do **not**. On rotated phone JPEGs (Orientation `6`/`8`), `ela.png` and `image_info` dimensions are swapped relative to TruFor masks and noise maps.
2. **Lossy JET-heatmap inversion for highlights (Medium):** `manipulation_detector.py:73-98,139-144` re-reads the saved 8-bit `COLORMAP_JET` PNG and brute-force inverts every pixel against a 256-entry RGB LUT instead of receiving the exact float32 `prob_map` directly from `TruForDetector.run_raw()`.
3. **3D viewer resource leak & full rebuilds (Medium):** `ForensicSurface3D.tsx:138-145` returns its `window` resize cleanup function from `img.onload` (ignored by React), leaking listeners, and rebuilds the entire `WebGLRenderer`/scene whenever `elevation` or `wireframe` changes.
4. **Missing side-by-side comparison & C2PA/noise gaps in reports/UI (Medium):** There is no original-vs-mask/heatmap comparison slider in `InvestigationResultsPage.tsx`; `ModelPredictionRecord` lacks `overlay_path` (`database.py:66-81`); `analysis_store.py:186-190` advertises `manipulation_overlay`/`manipulation_highlight` without checking disk existence; `report_service.py:157-168` omits the 4 newer noise maps and structured C2PA summary; `RetentionService` (`retention.py`) is never wired into app startup/scheduling.
5. **Test & evaluation gaps (Medium):** `member2/` bare `pytest -v` fails collection on vendored `TruFor_repo/test_docker/src/trufor_test.py` (`SystemExit: 2`); `member2/tests/` lacks `sklearn` and `matplotlib` in `backend/.venv` (3 failures + 1 collection error); there is no frontend test runner/lint config; and there is no labeled end-to-end benchmark dataset/report for the fused pipeline (only `copy_move_test.jpg` + mask and 4 mask-less GRIP-UNINA demo images are present locally).
6. **Model/license & calibration reality (Important):** TruFor runs on **CPU** with `cpu_max_inference_side=768` and divisor-16 floor truncation (`preprocessing.py:143-149`). Its global `det_score` is an **uncalibrated** sigmoid output (`0.5` cutoff); `evidence_fusion.py` applies a heuristic `0.55` cutoff. Both TruFor (GRIP-UNINA research license) and `openfake-swinv2-base` (`CC-BY-NC-4.0`) carry **non-commercial** restrictions.

---

## 2. Architecture & Data Flow

```text
React 19 + TS + Vite SPA (frontend/, Vercel via vercel.json)
  │  axios (frontend/src/services/api.ts, VITE_API_BASE_URL)
  ▼
FastAPI (backend/app/main.py, CORS via CORS_ORIGINS / FRONTEND_ORIGIN / CORS_ORIGIN_REGEX)
  ├── GET  /api/health, /api/models/status               (api/routes/health.py)
  ├── POST /api/analyze[?async_mode=true]                (api/routes/analysis.py)
  │     ├── chunked 64 KB upload read (MAX_UPLOAD_SIZE_MB=15)
  │     ├── ImageService.ingest -> validate_image_bytes + sha256_bytes + FileStore.save_upload
  │     │     └── saves data/uploads/{id}/original.{ext} & working.{ext}
  │     ├── _execute_pipeline (threadpool for sync; BackgroundTasks for async)
  │     │     ├── ModelService.run_all(working_path, id)
  │     │     │     ├── AIDetector -> models/ai_detector/predictor.py (openfake-swinv2-base T=2.0)
  │     │     │     └── ManipulationDetector -> member2/src/inference.py (TruFor, CPU max 768px)
  │     │     │           ├── saves manipulation_{mask,heatmap,overlay,confidence}.png
  │     │     │           └── ManipulationDetector._render_highlight_image -> manipulation_highlight.png
  │     │     ├── ForensicService.analyze(working_path, id)
  │     │     │     ├── hashing.py (SHA-256)
  │     │     │     ├── metadata.py (EXIF + c2pa-python + PNG chunks / JPEG APP1 XMP)
  │     │     │     ├── ela.py -> ela.png
  │     │     │     ├── noise.py -> noise.png, noise_residual.png, local_noise_variance.png,
  │     │     │     │               noise_inconsistency_map.png, frequency_analysis.png
  │     │     │     └── compression.py (JPEG Q-tables + 8x8 blockiness)
  │     │     ├── EvidenceFusionEngine.fuse(ai, manip, findings)
  │     │     ├── AnalysisStore.save -> SQLite WAL (data/pixeltrace.db, 6 tables)
  │     │     └── finally: FileStore.cleanup_working_copy
  ├── GET  /api/analysis?limit=&offset=                  (AnalysisStore.list_analyses)
  ├── GET  /api/analysis/{id} (legacy: /api/results/{id})
  ├── GET  /api/analysis/{id}/artifacts/{name} (legacy: /api/results/{id}/heatmap)
  └── GET  /api/analysis/{id}/report (legacy: /api/results/{id}/report)
        └── ReportService.generate_pdf (lock + cache + atomic os.replace, JPEG max 1000px)
```

---

## 3. Baseline Test Results

### Git & Runtime Environment
- **Git status (`git status --short`):** Clean (no modified or untracked files before creating this audit file).
- **HEAD commit:** `850d04d03f119323d8cb0009f49ba9412326663b` (`850d04d chore: rename remaining VERITAS references to PIXELTRACE`).
- **Node / npm:** `v22.23.5` / `11.14.1`.
- **Backend venv Python:** `3.14.6` (`c:\PROJECTS\Infinity Hackathon\backend\.venv\Scripts\python.exe`).
- **Key libraries:** `torch 2.16.0+cpu` (`cuda: False`), `torchvision 0.29.2+cpu`, `cv2 5.1.0`, `Pillow 13.0.0`, `numpy 2.5.5`, `fastapi 0.168.4`, `pydantic 2.14.4`, `sqlalchemy 2.1.10`, `reportlab 5.1.3`, `transformers 4.49.0`, `c2pa-python` SDK `0.92.9`.
- **Note:** Global `member2/.venv` was not used; all Python checks used `backend/.venv`.

### Test & Build Commands Executed
| Scope | Command | Result | Details |
|---|---|---|---|
| Backend unit/E2E/integration | `cd backend && .\.venv\Scripts\python.exe -m pytest -v` | **38 passed, 0 failed, 0 skipped** (`8.88s`) | Exit `0`. Covers API, security, DB, fusion, C2PA, noise, mocked/stub TruFor adapter, and retention. |
| Frontend typecheck | `cd frontend && npm run typecheck` (`tsc -b --noEmit`) | **0 errors** | Exit `0`. |
| Frontend production build | `cd frontend && npm run build` (`tsc -b && vite build`) | **Built cleanly** (`7.51s`) | `dist/index.html 0.47 kB`, `index-CxkXTPDq.css 28.00 kB`, `index-CxzLlMrk.js 966.69 kB` (warning: chunk > 500 kB; Three.js not split). |
| Frontend unit/E2E tests | *(none configured in `frontend/package.json`)* | **NOT IMPLEMENTED** | Only scripts: `dev`, `build`, `typecheck`, `preview`. |
| `member2` bare pytest | `cd member2 && ..\backend\.venv\Scripts\python.exe -m pytest -v` | **BROKEN collection** (`SystemExit: 2`) | Collects vendored `member2/model/TruFor_repo/test_docker/src/trufor_test.py`, which calls `parser.parse_args()` at import time (line 42). |
| `member2/tests/` | `cd member2 && ..\backend\.venv\Scripts\python.exe -m pytest tests/ -v` | **Collection error** (`1 error`) | `tests/test_cross_dataset.py:17` -> `ModuleNotFoundError: No module named 'sklearn'`. |
| `member2/tests/` (ignoring cross-dataset) | `cd member2 && ..\backend\.venv\Scripts\python.exe -m pytest tests/ --ignore=tests/test_cross_dataset.py -v` | **14 passed, 3 failed** (`25.63s`, 1 `timm` warning) | Failures: `test_evaluation_metrics_exactness` (`roc_auc` returned `None`, missing `sklearn`), `test_visualization_plots_generated` (`No module named 'matplotlib'`), `test_gpu_training_update_resume_eval_and_finetuned_inference` (`train.py:177`, `No module named 'matplotlib'`). `test_real_model_inference_and_response_schema` **PASSED**. |
| Standalone real TruFor forward pass | `backend\.venv\Scripts\python.exe scratch\audit_trufor_pass.py` | **PASSED** (`load_ms=6485.1`, `infer_ms=956`) | Real checkpoint `trufor.pth.tar` (`281,496,429` bytes) on `tampered2.png` (`256×256`, CPU). See Section 7. |
| EXIF orientation reproduction | Same script (`exif6_test.jpg`, `64×32`, tag `274=6`) | **Confirmed mismatch** | `PIL raw: (64, 32)`, `PIL exif_transpose: (32, 64)`, `cv2.imread: (64, 32, 3)` (`H×W×C`). |

*(Scratch script lives in artifact scratch directory, outside repo; `git status` remains clean except `docs/PIXELTRACE_AUDIT.md`.)*

---

## 4. Feature Status Table

| Feature | Status | Evidence |
|---|---|---|
| FastAPI server, CORS, exception handling | **VERIFIED** (via `TestClient` tests; live daemon not restarted in this audit) | `backend/app/main.py:1-34`, `core/exceptions.py:1-51`, `tests/test_pixeltrace.py` (`38 passed`). |
| Upload validation (JPEG/PNG magic bytes, 15 MB, 25 MP, path traversal) | **VERIFIED** | `api/routes/analysis.py:143-157`, `utils/image_validation.py:21-67`, `core/security.py:1-30`, `tests/test_pixeltrace.py`. |
| SHA-256 chain-of-custody hashing | **VERIFIED** | `forensics/hashing.py:1-32`, `services/image_service.py:29`. |
| Real TruFor loading & forward pass (CPU) | **VERIFIED** | `audit_trufor_pass.py` (`281,496,429` bytes, `det_score=0.997858`, `prob_map (256, 256) float32`), `member2/tests/test_inference.py::test_real_model_inference_and_response_schema` PASSED. |
| TruFor CUDA/GPU execution | **UNVERIFIED** | No CUDA GPU on host (`torch.cuda.is_available() == False`). |
| TruFor multi-tier highlight rendering (`manipulation_highlight.png`) | **PARTIAL** | Implemented (`manipulation_detector.py:100-274`), but uses lossy JET PNG inversion (`:73-98,139-144`) and swallows exceptions silently (`:273`). Not exercised on real TruFor image inside `backend/tests/`. |
| OpenFake SwinV2 AI detector | **UNVERIFIED** *(in this read-only audit pass)* | `models/ai_detector/predictor.py:1-120`, `backend/app/detectors/ai_detector.py:1-31`. Code and `openfake_swinv2` adapter tests passed (mocked), but no real forward pass was rerun during Phase 0. |
| C2PA Content Credentials extraction & multi-manifest walk | **VERIFIED** | `forensics/metadata.py:72-182`, `tests/test_metadata_provenance.py::test_c2pa_real_openai_rose_portrait_and_fusion` PASSED on real OpenAI PNG `3918a66d`. |
| C2PA external root CA trust verification | **NOT IMPLEMENTED** | `signature_trusted` is `False` whenever `signingCredential.untrusted` appears (`metadata.py:98-100`); no trust-anchor file configured. |
| XMP (`APP1`) & PNG text chunk extraction | **VERIFIED** | `forensics/metadata.py:185-296`, `tests/test_metadata_provenance.py` PASSED. |
| Error Level Analysis (ELA) | **PARTIAL** | `forensics/ela.py:1-72` runs and saves `ela.png` (unit-tested), **but omits `ImageOps.exif_transpose`**. |
| Noise & FFT forensics (5 maps) | **VERIFIED** | `forensics/noise.py:1-294`, `tests/test_noise_forensics.py` (5 tests PASSED incl. API persistence). |
| JPEG compression & 8×8 blockiness | **PARTIAL** | `forensics/compression.py:1-67` runs (unit-tested); only measures **horizontal** boundaries (misses vertical 8-px grid), uses `cv2.imread` (auto-rotated). |
| Evidence fusion (conflict detection, composite C2PA, EXIF fix) | **VERIFIED** | `services/evidence_fusion.py:1-505`, `tests/test_pixeltrace.py`, `tests/test_metadata_provenance.py` PASSED. Minor bug in `trufor_conflict_regions_count`. |
| SQLite WAL persistence & pagination | **VERIFIED** | `models/database.py:1-159`, `storage/analysis_store.py:1-303`. Missing `overlay_path` column and disk-existence check. |
| Automated storage retention (`RetentionService`) | **PARTIAL** | Class works & passes unit test (`storage/retention.py:1-52`, `test_retention_policy_purges_only_expired_non_active`), **but is never invoked by `main.py` or a scheduler**. |
| PDF report generation & caching | **VERIFIED** | `services/report_service.py:1-196` (thread lock, atomic `os.replace`, `max_side=1000` JPEG, XML escaping); `test_end_to_end_analyze_persistence_artifacts_and_pdf` PASSED. Omits C2PA card summary & 4 noise maps; logs duplicate `ReportRecord` on cached reads. |
| Async analysis mode (`?async_mode=true`) | **PARTIAL** | Backend queues `BackgroundTasks` (`api/routes/analysis.py:160-204`, unit-tested), **but frontend never passes `async_mode` or polls status**. |
| Frontend pages (Dashboard, New, Results, History, Report, Models) | **UNVERIFIED** *(compiled only)* | `tsc` + `vite build` passed. Not opened in a browser during Phase 0. |
| Frontend visual compare slider (Original ↔ Overlay/Heatmap) | **NOT IMPLEMENTED** | Only separate static cards + expand modal (`InvestigationResultsPage.tsx:660-780`). |
| Frontend automated tests & linting | **NOT IMPLEMENTED** | No Vitest/Playwright/ESLint scripts in `frontend/package.json`. |
| Rate limiting / auth | **NOT IMPLEMENTED** | No middleware or dependency in `backend/app/main.py` or routes. |
| Deployment config (`frontend/vercel.json`, `docs/DEPLOYMENT.md`) | **UNVERIFIED** | Files exist; external Vercel/Cloudflare deployment not re-tested in Phase 0. |

---

## 5. Ranked Bugs & Defects

| # | Severity | Issue | Location | Reproduction / Evidence |
|---|---|---|---|---|
| 1 | **High** | **EXIF orientation mismatch across pipeline.** TruFor, highlight renderer, `predictor.py`, and `cv2.imread` (`noise.py`, `compression.py`) auto-rotate JPEGs, while `ela.py`, `image_service.py`, `image_validation.py`, and `metadata.py` do **not**. | `ela.py:21`, `image_service.py:32`, `image_validation.py:37`, `metadata.py:306` vs `preprocessing.py:105`, `noise.py:136` | Upload a `64×32` JPEG with EXIF tag `274=6`. Script `audit_trufor_pass.py` printed: `PIL raw: (64, 32)`, `exif_transpose: (32, 64)`, `cv2.imread: (64, 32, 3)`. `ela.png` & `image_info` are rotated 90° relative to TruFor & noise maps. |
| 2 | **Medium** | **3D viewer resize-listener leak & redundant WebGL rebuilds.** `return () => window.removeEventListener("resize", onResize)` sits inside `img.onload`, not `useEffect`. Changing `elevation` or `wireframe` destroys and recreates `WebGLRenderer`, `Scene`, `OrbitControls`, and re-fetches/draws the image. | `frontend/src/components/ForensicSurface3D.tsx:138-145,162` | Drag the `Scale` slider or toggle `Wireframe`; each tick triggers the effect teardown/setup and leaves the old `resize` listener attached. |
| 3 | **Medium** | **Lossy JET PNG inversion in highlight renderer.** Re-reads 8-bit `manipulation_heatmap.png` and brute-force matches RGB against a 256-entry LUT (downscaling if `>1.5 MP`), adding quantization error and CPU/memory waste instead of using the raw float32 `prob_map`. Exceptions are silently swallowed returning `None`. | `backend/app/detectors/manipulation_detector.py:73-98,139-144,273-274` | Trace `ManipulationDetector.predict`: `adapter.predict` saves heatmap PNG and discards `prob_map`, then `_render_highlight_image` reloads and inverts it. |
| 4 | **Medium** | **Unchecked `manipulation_overlay` / `manipulation_highlight` paths in `AnalysisStore.get()` + missing `overlay_path` DB column.** `AnalysisStore.get()` always inserts both keys when `localization_available && heatmap_path`, even if highlight rendering failed (`None`). Meanwhile `ModelPredictionRecord` has no `overlay_path` column, so `manipulation_detection.overlay_path` is always `null` after reload. | `backend/app/storage/analysis_store.py:186-190,273-295`, `backend/app/models/database.py:66-81` | Delete `manipulation_highlight.png` for a completed analysis: `GET /api/analysis/{id}` still lists it in `artifacts`, and `GET .../artifacts/manipulation_highlight` returns `404`. |
| 5 | **Medium** | **`trufor_conflict_regions_count` miscounts agreeing regions.** Calls `_find_localized_conflict_regions()` unconditionally even when TruFor's global prediction is already `"manipulated"`. | `backend/app/services/evidence_fusion.py:330-337` | Run on `tampered2.png` (`global="manipulated"`): `evidence_summary.localized_forensic_evidence.trufor_conflict_regions_count` reports `1` despite zero conflict. |
| 6 | **Medium** | **Normalization mismatch vs official TruFor (`255.0` vs `256.0`) & floor-truncation resizing.** Official `data_core.py:39` divides by `256.0`; `preprocessing.py:161` divides by `255.0` (~0.39% shift). `resize_for_inference` (`preprocessing.py:143-149`) floors each dimension to a multiple of `16`, introducing slight aspect distortion (up to 15 px) before stretching back. | `member2/src/preprocessing.py:143-149,161` vs `TruFor_repo/test_docker/src/data_core.py:39` | Compare lines directly; e.g. `1115×1410` at `max_side=768` becomes `607×768` → floored to `592×768` (aspect error ~2.5%). |
| 7 | **Low** | **Misleading `ModelStatusPage` & `ModelService` metadata.** Hardcodes `models/{weights_dir}/` (TruFor actually loads from `member2/model/weights/trufor.pth.tar`), hardcodes `"Auto (CUDA if available, else CPU)"` instead of actual runtime device, and `ai_detector.model_version` stays `"unloaded"` until inference runs. | `frontend/src/pages/ModelStatusPage.tsx:35,117`, `backend/app/services/model_service.py:21-26`, `backend/app/detectors/ai_detector.py:11` | Inspect `/api/models/status` JSON and `ModelStatusPage.tsx`. |
| 8 | **Low** | **`member2` test discovery & missing optional dev deps.** Bare `pytest -v` in `member2/` crashes importing vendored `trufor_test.py`. `test_cross_dataset.py` fails import (`sklearn`), and 3 tests fail without `sklearn`/`matplotlib`. | `member2/model/TruFor_repo/test_docker/src/trufor_test.py:42`, `member2/tests/test_cross_dataset.py:17`, `member2/tests/test_localization.py:92,106`, `member2/training/train.py:177` | See Section 3 exact command outputs. |
| 9 | **Low** | **Duplicate `ReportRecord` rows on cached PDF hits.** `reports.py` records a new DB row every time the cached PDF is served. | `backend/app/api/routes/reports.py:25-30` | Request `/api/analysis/{id}/report` twice; two `report_records` rows exist for one file. |
| 10 | **Low** | **Compression blockiness only inspects horizontal diffs & `RetentionService` is unused.** Vertical 8-px boundaries are ignored in `compression.py:25-32`. `RetentionService` is never invoked in `main.py` or a cron/startup hook. | `backend/app/forensics/compression.py:25-32`, `backend/app/storage/retention.py:1-52`, `backend/app/main.py` | Code inspection; grep found zero callers of `RetentionService` outside `tests/test_e2e_scenarios.py`. |
| 11 | **Low** | **Frontend error & mobile viewer gaps.** `api.ts:27` conflates Axios timeouts (`ECONNABORTED`) with offline backend; `ReportViewerPage.tsx:77` has no non-iframe fallback; `NewInvestigationPage.tsx:6-7` hardcodes `15 MB` and lacks client-side dimension hint; `InvestigationResultsPage.tsx:167` shows no loading/error wrapper on the Tab 1 & Tab 2 highlight/overlay `<img>` tags; `frontend/src/types/api.ts:82` leaves `metadata` as `Record<string, unknown>`. | `frontend/src/services/api.ts:27`, `ReportViewerPage.tsx:77`, `NewInvestigationPage.tsx:6-7`, `InvestigationResultsPage.tsx:582,684,714`, `types/api.ts:82` | Direct inspection of each cited line. |
| 12 | **Low** | **Residual `VeritasError` alias & no `pytest` `testpaths` / `pyproject.toml`.** Unused alias left for compat; `backend` + `member2` lack shared `pytest.ini` config. | `backend/app/core/exceptions.py:14`, repo root | `git grep -in veritas` shows `VeritasError` is unreferenced. |

---

## 6. Frontend Component Reuse List

| File | Decision | Reason |
|---|---|---|
| `frontend/src/services/api.ts` | **Reuse + Improve** | Clean centralized Axios layer using `VITE_API_BASE_URL`. Improve: distinguish timeouts (`ECONNABORTED`) from offline backend, add optional `async_mode` polling helper and `AbortSignal` support. |
| `frontend/src/types/api.ts` | **Improve** | Add typed `MetadataPayload` (`c2pa`, `container_metadata`, `exif_tags`), `EvidenceSummary`, and `runtime_device` fields (additive, backward-compatible). |
| `frontend/src/App.tsx` | **Reuse** | Clean 6-route React Router structure. |
| `frontend/src/index.css` | **Improve** | Currently only 7 lines (`@import "tailwindcss"` + font stack). Add forensic design tokens (CSS custom properties for surface, border, severity, and mono typography). |
| `frontend/src/components/Layout.tsx` | **Improve** | Solid responsive sidebar + mobile drawer (`aria-label` present). Upgrade visual hierarchy, keyboard focus rings, and live backend health indicator. |
| `frontend/src/components/Badges.tsx` | **Reuse + Improve** | Consistent badges; unify `SeverityBadge` wording with `ForensicCard`'s plain-English pills (`Normal`/`Minor Note`/`Needs Review`/`Strong Flag`). |
| `frontend/src/components/ForensicCard.tsx` | **Reuse + Improve** | Clean progressive-disclosure card with raw-data toggle. Add optional artifact thumbnail link. |
| `frontend/src/components/ForensicSurface3D.tsx` | **Replace / Major Refactor** | Fix `resize` listener leak, decouple `elevation`/`wireframe` updates from renderer recreation, lazy-load Three.js (`React.lazy`) to split the `967 kB` bundle, and match original image aspect ratio instead of fixed `6×6` square mesh. |
| `frontend/src/pages/DashboardPage.tsx` | **Improve** | Uses real API counts (good). Add quick filter/search, retry button, and clearer empty/partial-error states (e.g., if `getAnalysis(latest)` fails). |
| `frontend/src/pages/NewInvestigationPage.tsx` | **Reuse + Improve** | Good drag-drop, preview, upload bar, MIME/ext/size checks, keyboard support. Add optional image dimension preview, better timeout message, and `async_mode` progress support when desired. |
| `frontend/src/pages/InvestigationResultsPage.tsx` | **Replace / Refactor into components** | Monolithic (`~860` lines with `C2PACard`, `DetectorPanel`, `ForensicArtifactCard`, tabs, and modal in one file). Extract `C2PACard`, `CompareSlider` (**new**), `ArtifactViewerModal` (with keyboard `Esc` + zoom/pan), and `HighlightPanel`; add loading/error wrappers to all images; show single primary pill (`AI-Edited / Composite`) when both C2PA labels exist. |
| `frontend/src/pages/HistoryPage.tsx` | **Improve** | Working pagination (`PAGE_SIZE=10`). Add client/server search/filter by verdict and filename, and thumbnail preview if added later. |
| `frontend/src/pages/ReportViewerPage.tsx` | **Improve** | Add `<object>` / download fallback for mobile browsers where PDF `<iframe>` fails. |
| `frontend/src/pages/ModelStatusPage.tsx` | **Improve** | Stop hardcoding `models/{weights_dir}/` and `"Auto (CUDA...)"`; consume real device/path/license metadata once exposed. |

---

## 7. Manipulation Detection & Forensic Module Findings

### A. Manipulation Detection (TruFor) Trace
- **Path:** `POST /api/analyze` → `ModelService.run_all` (`model_service.py:15`) → `ManipulationDetector.predict` (`manipulation_detector.py:276-333`) → `ManipulationDetectorAdapter.predict` (`member2/src/inference.py:478-509`) → `detect_manipulation` (`:345-468`) → `TruForDetector.run_raw` (`:268-315`) → `save_localization_outputs` (`localization.py:130-194`) → `_render_highlight_image` (`manipulation_detector.py:100-274`).
- **Checkpoint & real execution proof:**
  - Location: `c:\PROJECTS\Infinity Hackathon\member2\model\weights\trufor.pth.tar` (`281,496,429` bytes = `268.5 MB`), architecture source `member2/model/TruFor_repo/test_docker/src/models/cmx/builder_np_conf.py`.
  - Loading: `torch.load(..., weights_only=False)` with **`strict=True`** (`member2/src/inference.py:224-230`), `model.eval()`, `torch.no_grad()` (`:251`).
  - Dependencies: `torch 2.16.0+cpu`, `torchvision 0.29.2+cpu`, `timm`, `yacs`, `einops`, `scipy`, `cv2 5.1.0`, `Pillow 13.0.0`.
  - Real forward pass (`audit_trufor_pass.py`, `tampered2.png`, `256×256`, `device=cpu`):
    - Cold load: **`6,485.1 ms`**; Inference: **`956 ms`** (`was_resized=False`, `inf_size=(256, 256)`).
    - `det_score` (`P(manipulated)`): **`0.997858`**.
    - `prob_map`: shape `(256, 256)`, `float32`, range **`[0.000400, 0.999454]`**, mean **`0.713484`**.
    - `conf_map`: shape `(256, 256)`, `float32`, range **`[0.648397, 0.995338]`**, mean **`0.950468`**.
- **Fallback / mock audit:**
  - **No silent mock fallback** exists. If `trufor.pth.tar` or `TruFor_repo` is missing, `is_available()` returns `False` and `predict()` returns `status="unavailable"` (`confidence=None`).
  - One internal head fallback exists (`inference.py:263-264`): if `det is None`, uses `np.percentile(pred_map, 99.5)`. Official `trufor.pth.tar` includes the `det` head, so this branch is unused on official weights.
  - Note: `ManipulationDetector.predict` checks `super().is_available()` first (`models/manipulation_detector/`), which is currently empty (`.gitkeep` only), so Member 2 TruFor always handles inference.
- **Coordinate mapping / resizing / padding / EXIF:**
  - `load_and_validate_image` (`preprocessing.py:105`) applies `ImageOps.exif_transpose(img)`.
  - `resize_for_inference` (`preprocessing.py:124-154`) limits max side to `768 px` on CPU (`1024 px` CUDA), floors to multiples of `16`, and uses `BILINEAR` interpolation (no zero-padding).
  - `align_map_to_size` (`preprocessing.py:167-182`) stretches `prob_map` and `conf_map` back to exact `(original_width, original_height)` with `BILINEAR` and clamps `[0, 1]`.
  - Bounding boxes (`localization.py:67-98`) use half-open pixel `[x_min, y_min, x_max, y_max]` on the aligned `(H, W)` mask (`>= 0.5`), filtering `<16 px`, sorted descending by `area_pixels`.
  - **Caveat:** Floor-truncation to `16` creates slight aspect drift before stretching back, and `cpu_max_inference_side=768` attenuates subtle high-frequency traces on large images (2048 px+). No tiling is implemented.
- **Confidence meaning & calibration:**
  - `member2/src/inference.py:261` outputs `torch.sigmoid(det)` = raw global `P(manipulated)`.
  - `backend/app/detectors/manipulation_detector.py:292-297` flips it to **`1.0 - score`** when `prediction == "authentic"` so `ModelOutput.confidence` means **predicted-class confidence**.
  - **Not calibrated** on an independent target dataset (no temperature scaling or Platt scaling fitted; `0.5` model cutoff and `0.55` fusion cutoff are heuristic).
- **License limits:**
  - `TruFor_repo/README.md:49-56` specifies GRIP-UNINA copyright (`LICENSE.txt`, referenced in repo README; **non-profit research/informational use**, not commercial).
  - `models/ai_detector/openfake_swinv2` (`bendavidsteel/openfake-swinv2-base`) is **`CC-BY-NC-4.0`** (non-commercial).

### B. Other Forensic & Support Modules
| Module | Inputs / Outputs | Callers / Tests | Key Limitations / Over-Claim Audit |
|---|---|---|---|
| `forensics/hashing.py` | `bytes \| Path` → `(sha256, ForensicFinding)` | `image_service.py`, `forensic_service.py`; `test_pixeltrace.py` | Honest wording (states hash verifies post-upload integrity only). |
| `forensics/metadata.py` | `Path` → `(metadata_dict, list[ForensicFinding])` (EXIF, dimensions, ICC, `c2pa`, `container_metadata`) | `forensic_service.py`; `test_metadata_provenance.py`, `test_pixeltrace.py` | Missing `exif_transpose` on header `img.size` (`:306`). Reads raw bytes cleanly (skips `IDAT`/`SOS`). C2PA honestly discloses `signingCredential.untrusted`. Still uses `medium` for unverified XMP keyword hits — acceptable with clear `"unverified"` disclaimer. |
| `forensics/ela.py` | `Path, id, outputs_dir` → `ForensicFinding` + `ela.png` | `forensic_service.py`; `test_pixeltrace.py` | **Missing `ImageOps.exif_transpose` (`:21`).** Re-encodes whole image at fixed `q=90`; sensitive to edges, resizing, and non-JPEG inputs (properly restricts `medium` to `orig_fmt == "JPEG"`). |
| `forensics/noise.py` | `Path, id, outputs_dir` → `ForensicFinding` + 5 PNGs | `forensic_service.py`; `test_noise_forensics.py` (5 tests) | Honest (`not PRNU`, independent of Noiseprint++). Uses `cv2.imread` (`:136`). Extreme synthetic noise (`σ=14`) still partially exceeds smoothed-Sobel `p85` edge mask. Peak Python RAM ~184 MB on 3.6 MP. No duplicated logic vs `ela.py`/`compression.py`. |
| `forensics/compression.py` | `Path` → `ForensicFinding` (no image artifact) | `forensic_service.py`; `test_pixeltrace.py` | Horizontal 8-px boundary ratio only (`:25-32`; misses vertical boundaries). Uses `cv2.imread` (auto-rotated). Honest wording. |
| `services/evidence_fusion.py` | `(ai, manip, findings)` → `EvidenceFusionSummary` | `analysis.py`; `test_pixeltrace.py`, `test_metadata_provenance.py`, `test_noise_forensics.py` | Cleanly separates ML, C2PA, metadata, and noise; avoids double-counting `ela`+`compression`. Minor bug: `trufor_conflict_regions_count` (`:330`) counts agreeing regions when `prediction == "manipulated"`. Wording `"likely_manipulated"` on untrusted C2PA + corroborating pixels is honest **only because** limitations explicitly note untrusted CA and moderate uncertainty. |
| `storage/analysis_store.py` | SQLAlchemy `AnalysisResponse` CRUD (SQLite WAL) | `analysis.py`, `health.py`, `reports.py`, `retention.py` | `get()` unconditionally inserts `manipulation_overlay`/`manipulation_highlight` (`:186-190`); `ModelPredictionRecord` lacks `overlay_path` and `confidence_map_path`; `list_analyses` returns full `sha256` cleanly. |
| `services/report_service.py` | `AnalysisResponse` → `(Path, bytes)` PDF | `reports.py`; `test_pixeltrace.py` | Thread-safe lock, atomic `os.replace`, `max_side=1000` JPEG, XML escaping. Omits the 4 new noise maps and dedicated C2PA summary table. |
| `storage/retention.py` | `Settings, AnalysisStore` → purged count | `test_e2e_scenarios.py` only | **No runtime caller** in `main.py` or CLI script. |

*(No cross-module duplication found across `noise.py`/`ela.py`/`compression.py`; minor duplication exists in `manipulation_detector.py` rebuilding `overlay_path` and re-decoding `heatmap_path` because `ManipulationDetectorAdapter.predict` strips `overlay_path` and `prob_map`.)*

---

## 8. API Contract Reference & Mismatch Audit

| Method & Path | Request | Response Schema | Errors | Frontend Caller (`services/api.ts`) |
|---|---|---|---|---|
| `GET /api/health` | — | `HealthResponse` (`status`, `app_name`, `version`, `database`, `models: {ai_detector, manipulation_detector}`) | `500` | `getHealth()` (`:36`) |
| `GET /api/models/status` | — | `ModelsStatusResponse` (`ai_detector`, `manipulation_detector` as `ModelStatusDetail`) | `500` | `getModelsStatus()` (`:41`) |
| `POST /api/analyze` | `multipart/form-data` `file` (JPEG/PNG, ≤15 MB, ≤25 MP), query `?async_mode=bool` | `AnalysisResponse` | `400 invalid_image`, `413 payload_too_large`, `500 internal_error` | `analyzeImage(file, onUploadProgress)` (`:46`, never sends `async_mode`) |
| `GET /api/analysis` | `?limit=1..100&offset>=0` | `AnalysisListResponse` (`items`, `total`, `limit`, `offset`) | `422` | `listAnalyses(limit, offset)` (`:69`) |
| `GET /api/analysis/{id}` *(legacy `/api/results/{id}`)* | path `analysis_id` (`^[A-Za-z0-9_-]{8,64}$`) | `AnalysisResponse` | `400`, `404 analysis_not_found` | `getAnalysis(analysisId)` (`:64`) |
| `GET /api/analysis/{id}/artifacts/{name}` *(legacy `/api/results/{id}/heatmap`)* | path `analysis_id`, `artifact_name` | `image/png` (`FileResponse`) | `400`, `404` | `getArtifactUrl(id, name)` (`:76`) |
| `GET /api/analysis/{id}/report` *(legacy `/api/results/{id}/report`)* | path `analysis_id` | `application/pdf` (`attachment`) | `400`, `404`, `409` (if `processing`) | `getReportUrl(id)` (`:80`), `fetchReportBlob(id)` (`:84`) |

### Exact Result Structures (Summary)
- **`AnalysisResponse`:** `analysis_id`, `status`, `progress_percent`, `overall_assessment`, `ai_assessment`, `manipulation_assessment`, `uncertainty_level`, `image_info` (`original_filename`, `stored_format`, `size_bytes`, `width`, `height`, `color_mode`, `color_profile`, `sha256`), `ai_detection` (`ModelOutput`), `manipulation_detection` (`ModelOutput`), `metadata` (`format`, `width`, `height`, `megapixels`, `color_mode`, `color_profile`, `has_exif`, `exif_tag_count`, `camera_make`, `camera_model`, `software`, `datetime`, `has_gps`, `exif_tags`, `c2pa`, `container_metadata`), `forensic_findings[]`, `artifacts` (`ela`, `noise`, `noise_residual`, `local_noise_variance`, `noise_inconsistency_map`, `frequency_analysis`, `manipulation_heatmap`, `manipulation_mask`, `manipulation_overlay`, `manipulation_highlight`), `evidence_fusion` (`overall_assessment`, `ai_assessment`, `manipulation_assessment`, `uncertainty_level`, `supporting_indicators[]`, `contradictory_indicators[]`, `investigation_limitations[]`, `reasoning[]`, `evidence_summary` with `ml_predictions`, `c2pa_provenance`, `metadata_claims`, `localized_forensic_evidence`, `final_assessment`), `created_at`, `completed_at`, `error_message`.
- **`ModelOutput`:** `model_name`, `model_version`, `task`, `status` (`success|unavailable|failed`), `prediction`, `confidence` (`[0,1]`, finite), `processing_time_ms`, `localization_available`, `modification_regions[]` (`x_min,y_min,x_max,y_max,area_pixels,area_ratio,mean_score`), `mask_path`, `heatmap_path`, `overlay_path`, `error`.

### Contract Mismatches Found
1. **`manipulation_detection.overlay_path`:** Returned after `POST /api/analyze`, **dropped to `null` after `GET /api/analysis/{id}`** because `ModelPredictionRecord` lacks the column (frontend works around it by reading `artifacts.manipulation_overlay`).
2. **`artifacts.manipulation_highlight` / `manipulation_overlay`:** Synthesized blindly in `analysis_store.py:186-190` without checking file existence on disk (risk of `404`).
3. **`ModelStatusDetail`:** Does not expose `device`, actual `weights_path`/source, or `license` — forcing `ModelStatusPage.tsx` to hardcode inaccurate text. *(Backward-compatible fix: add optional fields with defaults.)*
4. **`metadata` TS type:** `types/api.ts:82` types `metadata` as `Record<string, unknown>` instead of a typed interface containing optional `c2pa` and `container_metadata`.
5. **Upload validation:** Backend enforces `JPEG/PNG` magic bytes, `MAX_UPLOAD_SIZE_MB=15`, `MAX_IMAGE_PIXELS=25_000_000`, `sanitize_filename`, `validate_analysis_id`, and `resolve_safe_path`. Client (`NewInvestigationPage.tsx`) mirrors format + 15 MB only (no pixel-count warning).

---

## 9. Proposed Changes (File by File)

*(Do NOT implement until approved.)*

| File | Proposed Change | Effort | Priority | Dependencies | Regression Risk |
|---|---|---|---|---|---|
| `backend/app/forensics/ela.py`, `backend/app/services/image_service.py`, `backend/app/forensics/metadata.py` | Apply `ImageOps.exif_transpose` consistently so dimensions and `ela.png` match TruFor & noise maps on rotated phone JPEGs (store original raw orientation flag in `metadata`). | **S** | **P0** | None | Low (add EXIF-6 orientation test) |
| `backend/app/forensics/compression.py` | Measure both horizontal **and** vertical 8-px block boundaries. | **S** | **P2** | None | Low |
| `member2/src/preprocessing.py` | Align normalization with official TruFor (`/ 256.0`) **after** validating impact on test set; consider reflection/replicate pad-to-16 instead of floor truncation. | **S–M** | **P1** | Evaluation baseline (Section 10) | Medium (slightly shifts raw scores) |
| `member2/src/inference.py` & `backend/app/detectors/manipulation_detector.py` | Return `prob_map` internally (or pass directly to `_render_highlight_image`) to remove lossy `_recover_prob_from_jet`; preserve `overlay_path`, `confidence_map_path`, and `metadata` in adapter; log highlight render errors instead of silent `None`. | **M** | **P1** | None | Low–Med |
| `backend/app/models/database.py` & `backend/app/storage/analysis_store.py` | Auto-migrate `overlay_path` column (optional) and check disk file existence before adding `manipulation_overlay` / `manipulation_highlight` in `get()`. | **S** | **P1** | None | Low |
| `backend/app/services/evidence_fusion.py` | Fix `trufor_conflict_regions_count` so it is `0` when global prediction is already positive. | **S** | **P1** | None | Low |
| `backend/app/api/routes/reports.py` & `backend/app/services/report_service.py` | Skip duplicate `ReportRecord` on cache hit; add C2PA summary row + optional `noise_inconsistency_map`. | **S** | **P2** | None | Low |
| `backend/app/detectors/base.py`, `backend/app/models/schemas.py`, `backend/app/services/model_service.py` | Add optional `device`, `weights_source`, `license` fields to `ModelStatusDetail` (backward-compatible) and accurate notes. | **S** | **P2** | None | Low |
| `backend/app/main.py` | Optional startup/periodic call to `RetentionService.purge_expired()` + lightweight per-IP rate limiter on `POST /api/analyze`. | **S–M** | **P2** | Env var opt-in | Low |
| `backend/app/forensics/metadata.py` | Load official C2PA root CA trust anchor list (when file provided via config env var) to distinguish real trusted vs untrusted issuers. | **M** | **P1** | User-approved trust-list download | Low |
| `member2/pytest.ini` (or `pyproject.toml`) | Set `testpaths = tests` and skip/mark optional `sklearn`/`matplotlib` tests cleanly. | **S** | **P2** | None | None |
| `frontend/src/components/ForensicSurface3D.tsx` | Fix `resize` listener leak, update geometry/material in place (no WebGL rebuild on slider/wireframe), preserve image aspect ratio, lazy-load Three.js. | **M** | **P1** | None | Low |
| `frontend/src/components/CompareSlider.tsx` *(new)* | Accessible draggable before/after slider comparing original uploaded image (via new read-only `original` artifact or client object URL — note: original artifact endpoint requires **backward-compatible additive** key `artifacts["original"]`!) vs TruFor highlight/heatmap/overlay/ELA/noise. | **M** | **P1** | Additive `original` artifact exposure (optional) | Low |
| `frontend/src/pages/InvestigationResultsPage.tsx` | Split into modular components (`C2PACard`, `HighlightPanel`, `ArtifactModal` with `Esc`/zoom/pan, `EvidenceSummary`); show single primary `AI-Edited / Composite` pill when both C2PA labels exist; add loading/error states to all `<img>` tags; integrate `CompareSlider`. | **L** | **P1** | `CompareSlider` | Medium |
| `frontend/src/index.css` & `Layout.tsx` & `DashboardPage.tsx` & `ModelStatusPage.tsx` & `ReportViewerPage.tsx` | Forensic design tokens, keyboard focus polish, live device/model info, timeout vs offline error distinction (`api.ts`), PDF mobile fallback. | **M** | **P2** | `ModelStatusDetail` additive fields | Low |
| `backend/app/forensics/copy_move.py` *(optional new)* | ORB/keypoint clone detector as independent traditional forensic module (never standalone verdict). | **M** | **P3** | Benchmark set | Low |

*(Backward-compatible API note for `CompareSlider`: exposing `"original"` via `GET /api/analysis/{id}/artifacts/original` from `data/uploads/{id}/original.{ext}` avoids breaking any existing field or contract while keeping all `resolve_safe_path` security guards intact.)*

---

## 10. Before-and-After Detection Quality Evaluation Plan

Before altering any preprocessing (`/256`, padding, tiling), threshold, or model:

1. **Assemble a fixed, documented benchmark set (never tune thresholds on test split):**
   - **Authentic set (`n ≥ 100`):** ordinary camera photos (incl. EXIF-rotated phone JPEGs), messaging-app recompressed photos (WhatsApp-style), high-texture natural scenes (foliage/skylines), screenshots/graphics. Include `pristine1.jpg`, `pristine2.jpg`.
   - **Manipulated set with ground-truth masks (`n ≥ 100`):** splicing, copy-move (`member2/test_fixtures/copy_move_test.jpg` + mask as sanity check), localized AI inpainting (`compositeWithTrainedAlgorithmicMedia`), and small edits (<5% area) — e.g., subsets of `COVERAGE`, `CASIA 2.0`, `Columbia`.
   - **Fully AI-generated set (`n ≥ 100`):** held-out samples across multiple modern generators (separate from `OpenFake` training sources where documented) + stripped/recompressed variants.
   - Record provenance, license, exact SHA-256, and deduplicate splits.
2. **Metrics to measure identically BEFORE and AFTER each change:**
   - **Image-level classification** (AI & Manipulation separately + Fused): Accuracy, Precision, Recall, F1, Specificity, **FPR on authentic photos**, ROC-AUC, and confusion matrix (broken out by **original vs WhatsApp-recompressed** and **small `<5%` vs large `≥5%` edit**).
   - **Pixel-level localization** (only where GT masks exist): **Pixel F1 / Dice**, **IoU**, pixel Precision/Recall, ignoring padded/invalid pixels.
   - **Calibration:** Brier score and reliability diagram (5-bin or 10-bin ECE) for TruFor `det_score` and `openfake-swinv2-base`.
   - **Operational:** median/p95 CPU latency (ms) and peak RSS memory (MB) by image resolution (`≤512`, `768–1280`, `2048+`).

---

## 11. Phased Execution Order & Acceptance Criteria

1. **Phase 1 — Correctness & Foundation Fixes (P0/P1 backend)**
   - EXIF orientation unification (`ela.py`, `image_service.py`, `metadata.py`), raw `prob_map` pass-through (remove JET inversion), `overlay_path` DB/store disk check, `trufor_conflict_regions_count` fix, duplicate `ReportRecord` fix, `member2/pytest.ini`.
   - *Accept when:* EXIF-6 synthetic JPEG test yields identical `(W, H)` across `image_info`, `ela.png`, `noise.png`, and TruFor `mask.png`; zero 404s on advertised artifacts; all backend + `member2` inference tests pass.
2. **Phase 2 — Evaluation Harness & Detection/Localization Upgrade (P1 ML)**
   - Run baseline benchmark (Section 10), test `/256.0` + pad-to-16 + optional overlapping CPU tiling on high-res images (accept only if F1/IoU improves without FPR regression), evaluate C2PA trust-anchor config and optional second-opinion detector.
   - *Accept when:* Before/after report shows real metrics on identical splits with no unverified accuracy claims.
3. **Phase 3 — Frontend Architecture & Forensic Visualization Redesign (P1/P2 UI)**
   - Design tokens (`index.css`), split `InvestigationResultsPage.tsx`, add `CompareSlider` + keyboard-accessible zoom modal, fix `ForensicSurface3D.tsx` leak/rebuilds + `React.lazy`, fix `ModelStatusPage` / `api.ts` timeout handling / PDF mobile fallback, add C2PA + noise map to PDF report.
   - *Accept when:* `npm run typecheck` = 0 errors, `npm run build` succeeds with Three.js split into its own chunk, manual/browser check verifies every tab, slider, zoom modal, and mobile layout.
4. **Phase 4 — Hardening & Automated UI Verification (P2/P3)**
   - Per-IP rate limiter, opt-in `RetentionService` startup hook, Vitest/Playwright smoke tests (upload → results → compare slider → PDF).
   - *Accept when:* E2E UI smoke tests pass against live backend; rate limit returns `429` cleanly under burst test.

---

## 12. Open Questions for You

1. **Non-commercial licenses:** Both `trufor.pth.tar` and `openfake-swinv2-base` are non-commercial research licenses (`CC-BY-NC-4.0` / GRIP-UNINA). Is PIXELTRACE 2.0 strictly academic/hackathon, or do we need commercially permissive replacement candidates?
2. **C2PA root CA trust list:** Do you approve downloading the official C2PA / Content Authenticity root CA trust anchor list in Phase 2 so certificates can actually report `Trusted` vs `Untrusted`?
3. **Evaluation dataset:** Should I use local samples + a public dataset download (e.g., `COVERAGE` / `CASIA 2.0` / `OpenFake`), and what disk budget should we respect (current free space ~12 GB on `C:`)?
4. **Hardware target:** Will PIXELTRACE 2.0 stay CPU-only (laptop + Cloudflare Tunnel), or will you move the backend to a CUDA GPU host (which unlocks full-res/faster TruFor + tiling)?
5. **Original image artifact endpoint:** Do you approve adding the additive `GET /api/analysis/{id}/artifacts/original` entry so the `CompareSlider` can overlay TruFor masks/heatmaps on the exact original upload (respecting EXIF orientation)?
6. **Frontend testing tool:** Do you want Vitest (unit/component) or Playwright (browser E2E) — or both — added in Phase 4?

---

*Audit complete. No source, config, dependency, or test files were modified. Waiting for your approval before starting Phase 1.*
