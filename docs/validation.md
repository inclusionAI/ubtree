# Validation scope

The release integration checks cover:

- Published training/inference files against their recorded Git blobs and modes.
- Publication-only edits and omitted deployment files.
- Public-file scans, including binary asset strings and tracked additions.
- Model-specific launch flags, checkpoint selection, environment isolation,
  path quoting, and standalone Qwen launch-script consistency.
- CLI parsing and checkpoint configuration parsing by the bundled SGLang source.
- Source archive contents and separation from model weights.

Checkpoint identity is recorded by size and SHA256.
The Qwen release has 65 BF16 tensors, including seven selector tensors;
its config and weight bytes are preserved. The published HF snapshot's LFS
weight SHA256 and downloaded config bytes match the catalog identities.
The default Qwen launcher now selects the published draft at its fixed
revision, with local downloads taking precedence.

These package checks do not claim a fresh dependency installation, GPU
generation, performance measurement, or accuracy evaluation on the latest
unified runtime. Historical model-card results retain their original runtime
and configuration scope.

For basic runtime prerequisites:

```bash
python scripts/doctor.py ling3-tiny
python scripts/doctor.py ling3-flash
python scripts/doctor.py qwen38-27b
```

On hardware that satisfies the selected profile, start its server and run
`examples/chat.py` as described in the README. Runtime logs should confirm
FA3, native UBTree, the selected tree budget, decode Graph capture, and
applicable optimization paths before reporting new performance numbers.
