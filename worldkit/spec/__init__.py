"""One YAML spec per video. load (YAML + lines + includes + $refs) -> validate (schema + registry + licences)
-> compile (video.resolved.json, job.json, reel.json, video_scene.py) -> project (a worldkit.shot project in
Blender). Everything but project.py is pure Python; Blender never parses YAML. CLI: scripts/video.py."""
