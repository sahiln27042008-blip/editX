# camera

Reusable Fern-style documentary camera movement engine supporting still images and video clips.

## Files
- `engine.py` — Python/OpenCV camera engine implementing 16 moves (2D, 2D+blur, damped dynamics, 2.5D depth parallax & rack focus, 3D perspective plane, and Fern signature silence-lock + atmosphere) with automatic edge-overshoot clamp protection.
- `remotion_camera.ts` — Ready-to-use TypeScript/Remotion companion mirroring the exact move IDs, easing curves, and edge-clamp math.
- `render_showcase.py` — Renders all 16 labeled moves back-to-back onto any image or video clip (`--image` or `--video`, plus optional `--depth` grayscale PNG).

## Usage
```bash
# On a still image
python3 camera/render_showcase.py --image path/to/image.png --out camera/outputs/showcase.mp4

# On a video clip (with optional depth map)
python3 camera/render_showcase.py --video path/to/clip.mp4 --depth path/to/depth.png --out camera/outputs/clip_showcase.mp4
```
