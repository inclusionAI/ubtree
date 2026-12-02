# Source provenance

| Component | Upstream project | Source revision |
| --- | --- | --- |
| Training | [SpecForge](https://github.com/sgl-project/SpecForge) | `541605cc2c3d1163ae861406d906d21fc7e31a4e` |
| Inference | [SGLang fork](https://github.com/AsaHIXx/sglang/tree/xiaoqiu/ubtree_qwen38_recent) | `329c30b65946a51c46c60bb197419cbf3c44ecf6` |

Both components are vendored source snapshots. The training snapshot comes
from the maintainers' UBTree branch, built upon SpecForge. Its upstream link
identifies the base project; the UBTree revision is not a commit on that
project's public default branch.

The inference snapshot comes from the selected SGLang fork. The installer
registers `inference/sglang/python` as an editable Python package, and the
serving launchers select that copy.

## Packaging

The standalone project uses the native SpecForge training CLI. Examples use
portable model and data paths, and source attribution uses public upstream
links. Upstream `.github/` directories are omitted; the two project workflows
provide CI and website deployment.

Training algorithms, model implementations, and inference computations retain
their pinned source content. Original copyright and license notices remain
with each component; see [third-party notices](../THIRD_PARTY_NOTICES.md).

`sources.lock.json` records the source revisions and distributed file counts.
The two `manifests/*.files.json` files record each distributed Git blob and
file mode. `manifests/source_modifications.json` records upstream and vendored
hashes for adjusted documentation, examples, and attribution.

Verify the distributed source files with:

```bash
python scripts/verify.py
```
