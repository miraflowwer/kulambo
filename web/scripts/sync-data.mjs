#!/usr/bin/env node
/**
 * Repeatable allowlist-only data sync for Kulambo Phase 4C static web build.
 * Copies strictly 8 non-reconstructing model/evaluation JSON files from
 * ../artifacts/ into web/public/data/. Never copies ODC-ODbL v1.0 raw or
 * derived UPRI-NOAH barangay tables.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(__dirname, "..");
const repoRoot = path.resolve(webRoot, "..");
const outDir = path.join(webRoot, "public", "data");

const ALLOWED_SOURCES = [
  {
    src: path.join(repoRoot, "artifacts", "holdout_2024_2025", "holdout_scorecard.json"),
    dest: "holdout_scorecard.json",
  },
  {
    src: path.join(repoRoot, "artifacts", "holdout_2024_2025", "holdout_run_manifest.json"),
    dest: "holdout_run_manifest.json",
  },
  {
    src: path.join(repoRoot, "artifacts", "holdout_2024_2025", "feb2025_replay_trace.json"),
    dest: "feb2025_replay_trace.json",
  },
  {
    src: path.join(repoRoot, "artifacts", "holdout_2024_2025", "holdout_snapshot_2025w52.json"),
    dest: "holdout_snapshot_2025w52.json",
  },
  {
    src: path.join(repoRoot, "artifacts", "phase3_web", "lightgbm_winner_bundle.json"),
    dest: "lightgbm_winner_bundle.json",
  },
  {
    src: path.join(repoRoot, "artifacts", "phase3_web", "ridge_lite_bundle.json"),
    dest: "ridge_lite_bundle.json",
  },
  {
    src: path.join(repoRoot, "artifacts", "phase3_web", "kulambo_tl_onnx_meta.json"),
    dest: "kulambo_tl_onnx_meta.json",
  },
  {
    src: path.join(repoRoot, "artifacts", "phase4_eval", "colab_llm_scorecard.json"),
    dest: "colab_llm_scorecard.json",
  },
];

const allowedNames = new Set(ALLOWED_SOURCES.map((item) => item.dest));

fs.mkdirSync(outDir, { recursive: true });

// Remove any stray files in public/data/ outside the strict 8-file allowlist.
for (const entry of fs.readdirSync(outDir)) {
  if (!allowedNames.has(entry)) {
    fs.rmSync(path.join(outDir, entry), { recursive: true, force: true });
  }
}

let totalBytes = 0;
for (const item of ALLOWED_SOURCES) {
  if (!fs.existsSync(item.src)) {
    console.error(`[sync-data] Missing required artifact: ${item.src}`);
    process.exit(1);
  }
  const destPath = path.join(outDir, item.dest);
  fs.copyFileSync(item.src, destPath);
  const size = fs.statSync(destPath).size;
  totalBytes += size;
  console.log(`[sync-data] ${item.dest} (${(size / 1024).toFixed(1)} KB)`);
}

// Guard against accidental ODC-ODbL barangay overlay presence.
const forbidden = path.join(outDir, "qc_barangay_descriptive_local.json");
if (fs.existsSync(forbidden)) {
  fs.rmSync(forbidden, { force: true });
  console.error("[sync-data] Forbidden ODC-ODbL overlay detected and removed.");
  process.exit(1);
}

console.log(
  `[sync-data] Synced ${ALLOWED_SOURCES.length} allowlisted files (${(totalBytes / (1024 * 1024)).toFixed(3)} MB total) -> web/public/data/`
);
