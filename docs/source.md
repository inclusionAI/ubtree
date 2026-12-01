# Source provenance

| Component | Upstream project | Pinned source commit |
| --- | --- | --- |
| Training | [SpecForge](https://github.com/sgl-project/SpecForge) | `541605cc2c3d1163ae861406d906d21fc7e31a4e` |
| Inference | [SGLang fork](https://github.com/AsaHIXx/sglang/tree/xiaoqiu/ubtree_qwen38_recent) | `329c30b65946a51c46c60bb197419cbf3c44ecf6` |

The training snapshot comes from a maintainer-supplied UBTree branch.
Its upstream link identifies the base project; it does not assert that the
snapshot commit exists on that project's public default branch.

The inference snapshot uses the selected public branch head. Publication-only
changes are separate from those pinned source identities:

- Deployment-specific submission adapters, job wrappers, and their dedicated
  tests are omitted from the training export.
- UBTree training documentation uses the native CLI and portable example paths.
- Inference examples, manual tests, and documentation use portable paths.
- One inference source attribution points to the public upstream project.
  Its computational code and original copyright notice are unchanged.

Training algorithms, model implementations, inference computations, dependency
pins, and released checkpoint weights are unchanged.

`sources.lock.json` records source commits and published file counts.
`manifests/*.files.json` records each published Git blob and mode.
`manifests/release_changes.json` records edited/omitted files and original
hashes without retaining private deployment values.

Verify the public snapshot with:

```bash
python scripts/verify.py
python scripts/check_public_release.py
```
