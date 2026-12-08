# Development

Use the top-level launcher for portable execution and run:

```bash
python -m unittest discover -s tests -v
```

Tests use synthetic records and cached fixture language features; they are software
regressions, not measures of generalization or task success. The original language
adapter test constructs a tiny local MPNet and does not download model weights.
The overlay test checks source-frame count, timing, and moving-camera projection.

Keep `backends/` Python snapshots unchanged. Checkpoint source identities include
every Python filename and byte in the selected backend. Add new functionality in
top-level tools, or create a deliberately versioned backend for changed model or
loss behavior. Do not disable source checks to load an incompatible checkpoint.
`backends/SOURCE_SNAPSHOTS.json` records the imported source identities.

Preserve original data, splits, anchors, validity masks, and label provenance.
Any changed supervision, static-scene assumption, filtering, coordinate conversion,
or checkpoint-selection criterion must be explicit in configuration and documentation.
Do not commit data, weights, recordings, runtime environments, credentials, or local
machine configurations. The ignore rules cover common research artifacts.

Current action/grasp experiments remain outside this repository snapshot. Integrate
them as separately documented experiments when their interfaces and validation are
ready; keep trajectory-only baselines reproducible.
