# Validation

Run the lightweight checks from the project directory:

```bash
python scripts/verify.py
python -m unittest discover -s tests -v
```

They require no model downloads or GPU runtime. They cover source hashes and
file modes, model-specific launch options, checkpoint selection, environment
isolation, request options, and the standalone Qwen launch script. They also
check source archive contents and website asset handling.

Checkpoint sizes and SHA256 hashes are recorded in `models.json`. The
checkpoint downloader verifies the selected files before making them
available to the serving launcher. To verify an existing local checkpoint:

```bash
python scripts/verify.py --skip-sources \
  --checkpoint checkpoints/Qwen3.8-27B-UBTree --model qwen38-27b
```

## Runtime validation

Activate the inference environment and check the selected profile:

```bash
python scripts/doctor.py ling3-tiny
python scripts/doctor.py ling3-flash
python scripts/doctor.py qwen38-27b
```

Start the server and send a request using the [serving guide](serving.md).
Confirm the selected target, draft, tensor parallelism, tree budget, FA3
backend, and CUDA Graph settings in the startup log.

The lightweight checks do not execute GPU inference or rerun benchmarks.
The model cards document the reported performance and its configuration.
