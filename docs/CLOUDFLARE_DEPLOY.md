# Cloudflare Pages Deployment (`Kulambo` Static Web Prototype)

Zero-backend deployment configuration for `web/` at PHP 0/month on Cloudflare Pages.

## Exact Build Settings (4 Fields)

1. **Root directory:** `web`
2. **Build command:** `pnpm build`
3. **Build output directory:** `dist`
4. **Environment variable:** `NODE_VERSION=22`

## Notes

- `pnpm build` automatically triggers `prebuild` (`node scripts/sync-data.mjs`), copying strictly the 8 allowlisted non-reconstructing JSON files from `../artifacts/` into `web/public/data/` (never copying raw UPRI-NOAH archives or `data/processed/qc_barangay_descriptive_local.json`).
- `web/public/models/kulambo_tl_holdout_seed42.onnx` (`749,204` bytes) is tracked directly via `!web/public/models/*.onnx` in `.gitignore`.
- Security and immutable cache headers for `/assets/*` and `/models/*` are served via `web/public/_headers`.
- No API keys, server secrets, or backend bindings are required.
