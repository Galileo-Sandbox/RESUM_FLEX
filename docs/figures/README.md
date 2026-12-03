# Maintained study diagrams

`capabilities.svg` is the editable source of the framework and study-skills
overview; `capabilities.png` is its documentation export. Keep the two consistent
when updating supported operations or application examples.

For the architecture and LAr lifecycle diagrams, `.dot` files are editable sources
and `.svg` and `.png` are committed renders. No external
reference repository is modified. Labels describe supported operations, not a
required agent runtime or forced execution sequence.

```sh
dot -Tsvg docs/figures/architecture.dot -o docs/figures/architecture.svg
dot -Tpng docs/figures/architecture.dot -o docs/figures/architecture.png
neato -n2 -Tsvg docs/figures/lar-lifecycle.dot -o docs/figures/lar-lifecycle.svg
neato -n2 -Tpng docs/figures/lar-lifecycle.dot -o docs/figures/lar-lifecycle.png
```

LAr uses fixed node positions to keep the optional recovery branch legible.
Node dimensions are derived from rendered text plus padding.

`study-capability-map.svg` is a maintained documentation SVG. Its support markers
follow `docs/contracts/study-capabilities.json`; update the SVG when that contract
changes. Video production tools are maintained outside this repository.
