# prostate-heatmap-mask on the RationAI test deployment, 2026-12-14

`prostate-heatmap-mask` joined the rationai-test pipeline list (`d07132f1`).
It carries over the original service's workflow: upstream's only heatmap
builder (`builders/heatmap_builder.py`, `e8a4fc6c`) required a
`tissue_mask_path` and skipped tiles whose mask area was empty.

## Deploy

Helm revision 68. Against the live release, the only object that changed was the
`model-service-model-catalog` ConfigMap, compared without Secrets. The control plane
picked up the new catalog without a restart: `GET /v1/pipelines` listed
`prostate-heatmap-mask` right after the upgrade.

## Live run

- Slide `67df0411` (positional golden slide) with a mask marking the left
  half of the slide's 8 µm/px tissue level (2789 x 6398 px). Both were read
  from shared storage.
- Execution `a34726c3`: queued 23:04:24 UTC, succeeded 23:08:40 on the
  first attempt. There were no rejections; the GPU worker scaled up from zero.
- Output: a 400 x 175 grid. All 34,800 cells of the left half were scored. On
  the right, only column 88 was scored, because tiles that start left of the
  middle reach one column past it. Every left-half cell holds 0.2815, the
  model's score for blank glass, because this slide's tissue lies in columns
  84-143.
- Compared with the 2026-12-13 `prostate-heatmap` output of the same slide,
  the two runs share scored cells only in columns 84-88. All 18 left-half cells
  that the Otsu run scored are also scored in the masked run. Values differ
  there because each run stitches a different set of overlapping tiles.
