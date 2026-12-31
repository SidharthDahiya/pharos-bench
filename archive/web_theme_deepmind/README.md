# DeepMind Dual-Mode Theme Archive (`v1`)

This folder preserves the complete previous **DeepMind Dual-Mode** SwarmGlass UI (`templates/`, `static/css/editorial.css`, `static/js/visualizer.js`, `static/js/audit.js`, and `ui_reference_deepmind.md`) before switching to the **Trident Security Studio** theme.

## How to Switch Back Anytime
From `/Users/sidharth/.gemini/antigravity/scratch/swarm-glass`:

```bash
cp -R archive/web_theme_deepmind/templates/* src/swarm_glass/web/templates/
cp -R archive/web_theme_deepmind/static/* src/swarm_glass/web/static/
uv run pytest tests/test_web_app.py -v
```
