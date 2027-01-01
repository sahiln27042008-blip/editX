#!/usr/bin/env node
/**
 * Single-bundle Remotion batch renderer.
 * Bundles each unique entry_point once via @remotion/bundler, then loops
 * renderMedia() over all cache-missed overlay jobs to avoid repeated Chromium
 * and Webpack startup overhead.
 */

import fs from "node:fs";
import path from "node:path";
import { bundle } from "@remotion/bundler";
import { renderMedia, selectComposition } from "@remotion/renderer";

async function main() {
  const manifestPath = process.argv[2];
  if (!manifestPath) {
    console.error("Usage: node batch_render.mjs <jobs.json>");
    process.exit(2);
  }

  const payload = JSON.parse(fs.readFileSync(manifestPath, "utf-8"));
  const concurrency = payload.concurrency ?? null;
  const jobs = payload.jobs ?? [];

  // Group jobs by resolved entry_point so we bundle each Remotion project once.
  const groups = new Map();
  for (const job of jobs) {
    const ep = path.resolve(job.entry_point);
    if (!groups.has(ep)) groups.set(ep, []);
    groups.get(ep).push(job);
  }

  for (const [entryPoint, groupJobs] of groups.entries()) {
    const serveUrl = await bundle({ entryPoint });

    for (const job of groupJobs) {
      const composition = await selectComposition({
        serveUrl,
        id: job.composition_id,
        inputProps: job.props,
      });

      const isProRes = job.alpha_format === "prores4444";
      await renderMedia({
        composition: {
          ...composition,
          width: job.width,
          height: job.height,
          fps: job.fps,
          durationInFrames: job.duration_in_frames,
        },
        serveUrl,
        codec: isProRes ? "prores" : "vp9",
        ...(isProRes ? { proResProfile: "4444" } : {}),
        pixelFormat: isProRes ? "yuva444p10le" : "yuva420p",
        imageFormat: "png",
        muted: true,
        outputLocation: job.output_path,
        inputProps: job.props,
        frameRange: [0, Math.max(0, job.duration_in_frames - 1)],
        ...(concurrency !== null ? { concurrency } : {}),
      });
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
