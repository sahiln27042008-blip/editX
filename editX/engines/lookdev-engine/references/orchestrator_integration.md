# `hybrid-render-orchestrator` Integration Guide

## 1. Fast Zero-Reencode Post-Composite Hook (`timeline.json`)
Generate the bundle:
```bash
PYTHONPATH=. python3 -m lookdev_engine emit-postfx \
  --preset amber_trailer \
  --grain-loop assets/grain_35mm_rgb_plate.mp4 \
  --out-dir out_postfx/
```
Drop the returned `post_fx` object directly into `timeline.json`:
```json
{
  "post_fx": {
    "enabled": true,
    "preset": "amber_trailer",
    "lut_path": "/abs/path/to/amber_trailer.cube",
    "ffmpeg_vf": "lut3d=file='/abs/path/to/amber_trailer.cube':interp=tetrahedral,vignette=angle=0.445",
    "above_lut_micro_grain": 0.02,
    "tier4_filter_complex": "[0:v]lut3d=file='...':interp=tetrahedral,vignette=angle=0.445,format=gbrp[base];[1:v][base]scale2ref[graw][bref];[graw]format=gbrp[grain];[bref][grain]blend=all_mode=softlight:all_opacity=0.200:shortest=1,format=yuv420p[vout]"
  }
}
```

## 2. Applying Real 3-Layer RGB Grain Plate in FFmpeg (No Synthetic `noise=`)
Always pass `-stream_loop -1` on the grain plate input; `tier4_filter_complex` includes `:shortest=1` on `blend` so FFmpeg terminates cleanly at the end of `[0:v]`:
```bash
ffmpeg -y \
  -i assembled.mp4 \
  -stream_loop -1 -i engines/lookdev-engine/assets/grain_35mm_rgb_plate.mp4 \
  -filter_complex "$(cat out_postfx/tier4_grain_filtergraph.txt)" \
  -map "[vout]" -map "0:a?" \
  -c:v libx264 -crf 18 -pix_fmt yuv420p10le -c:a copy \
  final_10bit.mp4
```

## 3. Protecting `above_lut: true` Brand Overlays / Titles / HUDs
Use `out_postfx/above_lut_filtergraph.txt` so RGBA titles/captions stay color-accurate above the creative LUT (with optional 2% micro-grain glue):
```bash
ffmpeg -y \
  -i base_video.mp4 \
  -i brand_hud_rgba.mov \
  -filter_complex "$(cat out_postfx/above_lut_filtergraph.txt)" \
  -map "[vout]" -map "0:a?" \
  -c:v libx264 -crf 18 -pix_fmt yuv420p10le -c:a copy \
  final_with_brand_hud.mp4
```

## 4. Recommended Pipeline Order in `editX`
1. **Pre-composite:** Run `lookdev-engine match-clip` on mismatched `base_tracks[]` B-roll clips against a single hero reference frame.
2. **Assemble:** Let `engines/hybrid-render-orchestrator` assemble timeline, motion, layouts, and audio.
3. **Post-composite:**
   - Fast CPU path (100+ fps): apply `post_fx.ffmpeg_vf` (or `tier4_filter_complex` with `assets/grain_35mm_rgb_plate.mp4`).
   - Hero cinema path (full FFT/pre-LUT halation + 2383 dye crosstalk + optical-flow skin guard + 10-bit): run `lookdev-engine grade --tier 4`.
4. **QA Gate:** Run `lookdev-engine audit --video final.mp4 --before raw.mp4 --out-dir qa_out/` and fail/warn CI if `status == "FAIL"`.
