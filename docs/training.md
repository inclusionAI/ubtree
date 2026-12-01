# Training

Install the SpecForge component in a dedicated environment:

```bash
python3.12 -m venv .venv-training
source .venv-training/bin/activate
python -m pip install --upgrade pip
python scripts/install.py training
cd training
```

All commands below run from `training/`.
The training implementation and model code are preserved from the supplied
UBTree branch. The public export omits deployment-specific submission adapters;
it uses the native SpecForge CLI and your own scheduler.
[Source provenance](source.md) records the exact publication-only edits.

## Supported recipes

| Target / mode | Proposer config | Joint UBTree config |
| --- | --- | --- |
| Qwen3-4B instruct | `qwen3-4b-dflash-proposer-instruct.yaml` | `qwen3-4b-ubtree-instruct.yaml` |
| Qwen3-8B instruct | `qwen3-8b-dflash-proposer-instruct.yaml` | `qwen3-8b-ubtree-instruct.yaml` |
| Qwen3-4B reasoning | `qwen3-4b-dflash-proposer-reasoning.yaml` | `qwen3-4b-ubtree-reasoning.yaml` |

These files live in `examples/configs/online/colocated/`.
They use a frozen Transformers target in the training process.
Prepare target-regenerated training JSONLs for the corresponding target and
mode; update `data.train_data_path` to point to your own data.
The [UBTree method guide](../training/docs/sections/benchmarks/ubtree.md)
describes the objective, data contract, and evaluation protocol.

The shipped recipes default to four nodes with eight processes per node.
Use `--plan` before a run to inspect the process topology. This prints a plan
and starts no workers:

```bash
specforge train \
  --config examples/configs/online/colocated/qwen3-4b-dflash-proposer-instruct.yaml \
  --role all --node-rank 0 --plan
```

For a single-node, single-process plan with global batch 32:

```bash
specforge train \
  --config examples/configs/online/colocated/qwen3-4b-dflash-proposer-instruct.yaml \
  --role all --node-rank 0 --plan \
  deployment.trainer.nnodes=1 \
  deployment.trainer.nproc_per_node=1 \
  deployment.trainer.master_addr=127.0.0.1 \
  training.accumulation_steps=32
```

Overrides change the resource configuration. A plan does not establish
full-model memory requirements. Remove `--plan` to start an actual run on
appropriate hardware. For multiple nodes, launch one command per node with
a distinct `--node-rank` and the same master address.

## Proposer, selector initialization, and joint training

Complete the proposer recipe first. Export a completed proposer checkpoint:

```bash
specforge export --to hf \
  --checkpoint /path/to/completed-proposer-checkpoint \
  --draft-config configs/qwen3-4b-dflash.json \
  --output-dir ./outputs/qwen3-4b-proposer-hf
```

Initialize the UBTree selector while retaining the proposer weights:

```bash
python -m specforge.export.ubtree_init \
  --proposer ./outputs/qwen3-4b-proposer-hf \
  --draft-config configs/qwen3-4b-ubtree.json \
  --output-dir ./outputs/qwen3-4b-ubtree-instruct-init
```

Then use the joint recipe with your chosen topology and the same audited data:

```bash
specforge train \
  --config examples/configs/online/colocated/qwen3-4b-ubtree-instruct.yaml \
  --role all --node-rank 0 --plan
```

The joint recipe points to the initialized selector folder above. Change
`model.draft_checkpoint_path` if you choose another output directory.

## Training and serving model formats

The training recipes cover full-attention Qwen3. They do not add hybrid-target
training recipes for Ling3 or Qwen3.8. The three released serving checkpoints
have separate training lineage and native SGLang export contracts.
This project supplies their existing inference format; an arbitrary new
SpecForge export is not asserted to be directly loadable by that runtime.

For other SpecForge features, see the [upstream training README](../training/README.md).
