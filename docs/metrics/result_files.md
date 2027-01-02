---
icon: lucide/box
---

# Result files

A detection or tracking validation or test writes its results to Parquet files and computes the
metrics from them. Matching runs on every rank for its own frames only, and no rank holds the boxes
of another.

## How an evaluation runs

1. Every rank evaluates its own frames.
2. At the end of the epoch it matches the predictions of its frames with the ground truth, once per
   suite, filter slice and range window, and writes the outcome to its own files. A tracking suite
   matches every stream once per score threshold and writes its counts.
3. Rank 0 waits until every rank has written its files. Then it checks that they hold every frame
   of the split, and computes the metrics. It reads the files only, its own included.
4. Rank 0 hands the metrics to every rank, and every rank logs the same values.

An error on one rank, such as a full disk, stops every rank with its message. A rank that does not
answer within `evaluation.sync_timeout_minutes` is named in the error, see
[`evaluation`](../user-guide/configuration.md#evaluation).

The files go through the run folder, so the nodes of a multi-node run need a shared file system.

A suite takes this path at a stage when all metrics it runs there read stored results, which every
[detection metric](detection_3d.md) and [tracking metric](tracking_3d.md) does. With a custom metric
that reads the boxes themselves the suite gathers its state over the ranks, as the segmentation
suites do.

## Folders

```text
<run artifacts>/eval/
├── best.json                                  # validation behind every best checkpoint
└── val_step_55215/                            # <stage>_step_<optimizer step>
    ├── frames_val_rank_0.parquet              # <table>_<stage>_rank_<rank>.parquet
    ├── frames_val_rank_1.parquet
    ├── detection_matches_val_rank_0.parquet
    ├── detection_matches_val_rank_1.parquet
    ├── rank_0.json                            # written last, the files of rank 0 are complete
    └── rank_1.json
```

The sanity check before a training writes to `sanity_step_<step>`, which the first validation
deletes. `evaluation.keep_validation_files` sets which validations are kept.

`rank_<n>.json` holds the format version, the epoch, the optimizer step, the number of ranks and
the number of rows of every table.

## Tables

| Table               | One row per                                             | Written                                                      |
| ------------------- | ------------------------------------------------------- | ------------------------------------------------------------ |
| `frames`            | evaluated frame                                         | with any other table                                         |
| `detection_matches` | box, per suite, slice and window                        | when a suite stores results                                  |
| `tracking_counts`   | class of a stream, per suite and score threshold        | when a tracking suite stores results                         |
| `tracking_matches`  | matched pair or box without a match, per tracking suite | with `tracking_counts`, at the `evaluation.box_table_stages` |
| `bbox_predictions`  | predicted box, before any filter of a suite             | at the `evaluation.box_table_stages`                         |
| `bbox_gt`           | ground truth box, before any filter of a suite          | at the `evaluation.box_table_stages`                         |

Every table is a class in the `schemas.py` of its task, `metrics/detection3d/schemas.py` and
`metrics/tracking3d/schemas.py`. `metrics/results/schemas.py` holds their base classes and `frames`.

Every table but `tracking_counts` starts with the same columns, so each file can be read on its
own:

| Column      | Meaning                                                            |
| ----------- | ------------------------------------------------------------------ |
| `frame_id`  | index of the frame in the evaluated split                          |
| `scene`     | scene identifier, null without frame metadata                      |
| `stream_id` | stream the frame belongs to, null for a model that does not stream |
| `timestamp` | sample time in seconds, null without frame metadata                |

A frame without a box has a row in `frames` and none in the other tables. The plain distributed
sampler repeats up to `world_size - 1` frames, so the same `frame_id` can be in the files of two
ranks. Rank 0 counts the copy of the lowest rank. The counts of a stream cannot leave a frame out,
so a tracking suite refuses repeated frames. The sampler of a `StreamingDataModule` repeats none.

A stream is the run of frames over which the model keeps its memory, see
[Boxes a stream has not observed](detection_3d.md#boxes-a-stream-has-not-observed).

### `frames`

| Column                      | Meaning                                                      |
| --------------------------- | ------------------------------------------------------------ |
| `scored`                    | false for a frame between key frames, which no metric counts |
| `num_predictions`, `num_gt` | boxes of the frame, before any filter of a suite             |
| `covered_slices`            | filtered slices that cover the frame, as `<suite>/<slice>`   |
| `ttc_suites`                | suites whose collision provider has a map of the scene       |
| `ego_pose`                  | row-major 4x4 pose of the frame in the map                   |
| `map_path`                  | lanelet map of the scene, null for a scene without one       |

### `detection_matches`

| Column                             | Meaning                                                                   |
| ---------------------------------- | ------------------------------------------------------------------------- |
| `suite`                            | prefix of the suite                                                       |
| `slice`, `window`                  | filter and range window, empty for the whole scene and for every distance |
| `label`, `class_name`              | class of the box                                                          |
| `kind`                             | `pred` or `gt`                                                            |
| `pred_id`, `gt_id`                 | row of the box among the predictions or the ground truth of its frame     |
| `score`                            | score of a prediction                                                     |
| `ttc`                              | time-to-collision to ego in seconds, infinite when unreachable            |
| `status_<t>`                       | outcome at threshold `<t>`, e.g. `status_0p5m`                            |
| `matched_id_<t>`                   | id of the box on the other side of the match, null without one            |
| `matched_score_<t>`                | on a ground truth box, score of the prediction matched with it            |
| `<error>_<t>`                      | error of a true positive, see below                                       |
| `class_agnostic_<column>`          | status, id and score of the matching that ignores the classes             |
| `class_agnostic_matched_label_<t>` | class of the box on the other side of a class-agnostic match              |

`status_<t>` is `TP`, `FP` or `ignored` for a prediction, and `matched` or `FN` for a ground truth
box. An ignored prediction lies on a ground truth box the suite leaves out, for example one with too
few lidar points, and counts neither way. The same box has one row in every suite, slice and window
it falls into, so select one of each before counting.

The errors are `translation_error`, `orientation_error`, `scale_error`, `velocity_error`,
`corner_error` and `nearest_surface_error`, in meters, radians and meters per second. The
class-agnostic matching has no score floor. A prediction below a floor claims after the ones above
it, so a metric with a floor drops the predictions below it and takes a box matched with one of
them as missed.

A column exists only when a metric of the evaluation reads it. Validation holds the status, id and
score of the matches, and test the rest as well. To list the misses of a class:

```python
from pathlib import Path

import pyarrow.parquet as pq

matches = pq.read_table(
    sorted(Path("eval/val_step_55215").glob("detection_matches_val_rank_*.parquet")),
    filters=[("suite", "=", "det3d"), ("slice", "=", ""), ("window", "=", "")],
    columns=["scene", "frame_id", "class_name", "kind", "gt_id", "status_2m"],
).to_pandas()
missed = matches[matches["status_2m"] == "FN"]
```

### `tracking_counts`

| Column                                                          | Meaning                                                            |
| --------------------------------------------------------------- | ------------------------------------------------------------------ |
| `scene`, `stream_id`, `num_frames`                              | the stream and its scored frames                                   |
| `suite`                                                         | prefix of the suite                                                |
| `label`, `class_name`                                           | class of the boxes, a class without a box in the stream has no row |
| `score_threshold`                                               | score from which a tracked box counts                              |
| `tp`, `fp`, `fn`, `num_gt`                                      | matches, false positives, misses and ground truth boxes of `Mota`  |
| `id_switches`, `fragmentations`                                 | events of `Mota`                                                   |
| `num_gt_tracks`                                                 | objects                                                            |
| `match_distance_sum`                                            | sum of the distances of the matches in meters                      |
| `idtp`, `idfp`, `idfn`                                          | identity matches, false positives and misses of `Idf1`             |
| `hota_tp`, `hota_fp`, `hota_fn`                                 | matches, false positives and misses of `Hota`, one per threshold   |
| `hota_association_sum`, `hota_similarity_sum`                   | sums over the matches, one per threshold                           |
| `hota_association_recall_sum`, `hota_association_precision_sum` | the same for `assre` and `asspr`                                   |

The `hota_` columns are lists over the 19 localization thresholds 0.05 to 0.95. They and the
identity columns hold values at the `score_threshold` of the suite alone, and only when a metric
reads them. The rows at the `sweep_score_thresholds` are there for `mota_best`. Every count adds up
over streams and classes, so the metrics of one scene follow from its rows:

```python
from pathlib import Path

import pyarrow.parquet as pq

counts = pq.read_table(
    sorted(Path("eval/test_step_0").glob("tracking_counts_test_rank_*.parquet")),
    filters=[("suite", "=", "track"), ("score_threshold", "=", 0.3)],
).to_pandas()
scenes = counts.groupby("scene", observed=True)[["fn", "fp", "id_switches", "num_gt"]].sum()
mota = 1 - (scenes["fn"] + scenes["fp"] + scenes["id_switches"]) / scenes["num_gt"]
```

### `tracking_matches`

The CLEAR MOT match at the `score_threshold` of the suite. No metric reads it, it shows where the
tracks fail.

| Column                       | Meaning                                                                                 |
| ---------------------------- | --------------------------------------------------------------------------------------- |
| `suite`                      | prefix of the suite                                                                     |
| `label`, `class_name`        | class of the boxes                                                                      |
| `status`                     | `TP` for a matched pair, `FN`, `FP`, or `ignored` for a track on an ignored box         |
| `gt_id`, `pred_id`           | rows of the boxes among the ground truth and the predictions of their frame             |
| `instance_id`, `track_id`    | identity of the object and of the track                                                 |
| `score`                      | score of the tracked box                                                                |
| `distance`                   | BEV center distance of a matched pair in meters                                         |
| `id_switch`, `fragmentation` | whether the match is an ID switch, and whether it ends a gap in the track of its object |

A column about a box the row does not have is null. Ground truth boxes the suite ignores and tracked
boxes below the score threshold have no row.
