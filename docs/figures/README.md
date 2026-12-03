# Maintained study diagrams

The `.dot` files are editable sources; `.svg` and `.png` are committed renders.
Colours follow the existing cream/purple/teal reference style. No external
reference repository is modified. Labels describe supported operations, not a
required agent runtime or forced execution sequence.

```sh
dot -Tsvg docs/figures/capabilities.dot -o docs/figures/capabilities.svg
dot -Tpng docs/figures/capabilities.dot -o docs/figures/capabilities.png
dot -Tsvg docs/figures/architecture.dot -o docs/figures/architecture.svg
dot -Tpng docs/figures/architecture.dot -o docs/figures/architecture.png
neato -n2 -Tsvg docs/figures/lar-lifecycle.dot -o docs/figures/lar-lifecycle.svg
neato -n2 -Tpng docs/figures/lar-lifecycle.dot -o docs/figures/lar-lifecycle.png
```

LAr uses fixed node positions to keep the optional recovery branch legible.
Node dimensions are derived from rendered text plus padding.

`study-capability-map.svg` is exported from the video series' capability scene by
`python scripts/video_series/export_svg.py` (support dots generated from
`docs/contracts/study-capabilities.json`); edit `scripts/video_series/capabilities.py`, not the SVG.
