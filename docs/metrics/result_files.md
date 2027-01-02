---
icon: lucide/box
---

# Result files

A validation or test writes its results to Parquet files and computes the metrics from them. Every
rank matches the boxes and counts the points of its own frames only, and no rank holds those of
another.

## How an evaluation runs

1. Every rank evaluates its own frames.
2. At the end of the epoch it matches the predictions of its frames with the ground truth, once per
   suite, filter slice and range window, and writes the outcome to its own files. A tracking suite
   matches every stream once per score threshold and writes its counts. A segmentation suite counts
   the points of every frame during the epoch and writes the counts.
   With `evaluation.num_eval_workers` the rank matches its boxes and streams, and counts the points
   for the point metrics, in worker processes.
   The process of the rank still writes the files, in the same order, so they come out the same.
3. Rank 0 waits until every rank has written its files. Then it checks that they hold every frame
   of the split, and computes the metrics. It reads the files only, its own included.
4. Rank 0 hands the metrics to every rank, and every rank logs the same values.

An error on one rank, such as a full disk, stops every rank with its message. A rank that does not
answer within `evaluation.sync_timeout_minutes` is named in the error, see
[`evaluation`](../user-guide/configuration.md#evaluation).

The files go through the run folder, so the nodes of a multi-node run need a shared file system.

Every suite takes this path, for the [detection](detection_3d.md), the [tracking](tracking_3d.md)
and the [segmentation metrics](segmentation_3d.md). A custom metric that reads something the files
do not hold, such as the boxes of a frame, raises an error, see
[Writing a custom metric](design.md#writing-a-custom-metric).

The files tell the slices of a suite apart by the name of their filter, so a suite refuses two
different filters of the same name.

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

| Table                 | One row per                                                          | Written                                                      |
| --------------------- | -------------------------------------------------------------------- | ------------------------------------------------------------ |
| `frames`              | evaluated frame                                                      | with any other table                                         |
| `detection_matches`   | box, per suite, slice and window                                     | when a suite stores results                                  |
| `tracking_counts`     | class of a stream, per suite and score threshold                     | when a tracking suite stores results                         |
| `tracking_matches`    | matched pair or box without a match, per tracking suite              | with `tracking_counts`, at the `evaluation.box_table_stages` |
| `bbox_predictions`    | predicted box, before any filter of a suite                          | at the `evaluation.box_table_stages`                         |
| `bbox_gt`             | ground truth box, before any filter of a suite                       | at the `evaluation.box_table_stages`                         |
| `segmentation_counts` | cell of the confusion matrix of a frame, per suite, slice and window | when a confusion matrix suite stores results                 |
| `segmentation_stats`  | sum of a point metric, per suite, slice and window                   | when a point cloud suite stores results                      |
| `segmentation_points` | point of a scene in `evaluation.point_table_scenes`                  | at the `evaluation.box_table_stages`                         |

Every table is a class in the `schemas.py` of its task, `metrics/detection3d/schemas.py`,
`metrics/tracking3d/schemas.py` and `metrics/segmentation3d/schemas.py`.
`metrics/results/schemas.py` holds their base classes and `frames`.

Every table but `tracking_counts` and `segmentation_stats` starts with the same columns, so each
file can be read on its own:

| Column      | Meaning                                                            |
| ----------- | ------------------------------------------------------------------ |
| `frame_id`  | index of the frame in the evaluated split                          |
| `scene`     | scene identifier, null without frame metadata                      |
| `stream_id` | stream the frame belongs to, null for a model that does not stream |
| `timestamp` | sample time in seconds, null without frame metadata                |

A frame without a box or a point has a row in `frames` and none in the other tables. The plain
distributed sampler repeats up to `world_size - 1` frames, so the same `frame_id` can be in the
files of two ranks. Rank 0 counts the copy of the lowest rank. The counts of a stream cannot leave a
frame out, so a tracking suite refuses repeated frames. The sampler of a `StreamingDataModule`
repeats none. The sampler can only repeat the last frame of a rank, so `segmentation_stats` holds
the sums of that frame apart. A point cloud suite refuses a frame repeated anywhere else.

A stream is the run of frames over which the model keeps its memory, see
[Boxes a stream has not observed](detection_3d.md#boxes-a-stream-has-not-observed).

### `frames`

| Column                      | Meaning                                                                               |
| --------------------------- | ------------------------------------------------------------------------------------- |
| `scored`                    | false for a frame between key frames, which no metric counts                          |
| `num_predictions`, `num_gt` | boxes of the frame, before any filter of a suite, null for a model that predicts none |
| `num_points`                | evaluated points of the frame, null for a model that segments none                    |
| `covered_slices`            | filtered slices that cover the frame, as `<suite>/<slice>`                            |
| `ttc_suites`                | suites whose collision provider has a map of the scene                                |
| `ego_pose`                  | row-major 4x4 pose of the frame in the map                                            |
| `map_path`                  | lanelet map of the scene, null for a scene without one                                |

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

### `segmentation_counts`

| Column                     | Meaning                                                                   |
| -------------------------- | ------------------------------------------------------------------------- |
| `suite`                    | prefix of the suite                                                       |
| `slice`, `window`          | filter and range window, empty for the whole scene and for every distance |
| `gt_label`, `gt_class`     | true class of the points                                                  |
| `pred_label`, `pred_class` | predicted class of the points                                             |
| `num_points`               | points of the frame with these two classes, ignored points left out       |

A cell without a point has no row. A suite that reports behaviour groups writes the trained classes
as well, the metrics group them. The counts add up over frames, so the IoU of every scene follows
from its rows:

```python
from pathlib import Path

import pyarrow.parquet as pq

counts = pq.read_table(
    sorted(Path("eval/test_step_0").glob("segmentation_counts_test_rank_*.parquet")),
    filters=[("suite", "=", "seg3d"), ("slice", "=", ""), ("window", "=", "")],
).to_pandas()
# A frame the sampler gave to two ranks counts once
counts = counts.drop_duplicates(["frame_id", "gt_label", "pred_label"])
hits = counts[counts["gt_label"] == counts["pred_label"]]
tp = hits.groupby(["scene", "gt_class"], observed=True)["num_points"].sum()
gt = counts.groupby(["scene", "gt_class"], observed=True)["num_points"].sum()
pred = counts.groupby(["scene", "pred_class"], observed=True)["num_points"].sum()
pred.index.names = gt.index.names
iou = tp.reindex(gt.index, fill_value=0) / (
    gt + pred.reindex(gt.index, fill_value=0) - tp.reindex(gt.index, fill_value=0)
)
```

### `segmentation_stats`

What the metrics of the point cloud suite add up over the frames, such as the points per confidence
bin of `CalibrationError`. Its size does not depend on the number of points or frames.

| Column            | Meaning                                                                        |
| ----------------- | ------------------------------------------------------------------------------ |
| `frame_id`        | last frame of the rank, null for the sum over all its frames before            |
| `suite`           | prefix of the suite                                                            |
| `view`            | `grouped` for the behaviour groups, empty for the trained classes              |
| `slice`, `window` | as in `segmentation_counts`                                                    |
| `metric`          | class of the metric, a second one of the same class with `_2` behind it        |
| `statistic`       | name of the sum, a field of the metric's `PointStats`                          |
| `shape`, `values` | shape of the sum, empty for a single number, and its values in row-major order |

### `segmentation_points`

Every evaluated point of the scenes in `evaluation.point_table_scenes`, to look at where a model
fails. No metric reads it.

| Column                     | Meaning                                                  |
| -------------------------- | -------------------------------------------------------- |
| `point_id`                 | row of the point among the evaluated points of its frame |
| `x`, `y`, `z`              | position in the frame of the points in meters            |
| `gt_label`, `gt_class`     | true class, the name is null for an ignored point        |
| `pred_label`, `pred_class` | predicted class                                          |
| `confidence`               | probability of the predicted class                       |
