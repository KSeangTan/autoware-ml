# Copyright 2026 TIER IV, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""What the stream of a temporal model has observed so far, as the temporal metrics count it.

A temporal model only knows the objects it has seen in its stream. The temporal metrics count a
ground truth object from the first frame of the stream in which it holds enough lidar points,
and leave it out before. A stream is the run of frames a batch position serves of one scene, in
time order, for as long as the model keeps its memory. The streaming sampler can split a scene
between two batch positions, and a scene can have a gap in time. In both cases the model starts a
new stream, with a fresh memory and new track ids, and so do the metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from jaxtyping import Bool

from autoware_ml.dataclasses.batch.frame_meta import FrameMetaSample
from autoware_ml.metrics.eval_output import Detection3DEvalFrame
from autoware_ml.models.detection3d.task_modules.streaming import StreamContinuity


@dataclass(frozen=True)
class _LaneFrame:
    """Last frame of one batch position.

    Attributes:
        scene_token: Scene of the frame.
        timestamp: Sample time of the frame in seconds.
        stream_id: Stream the frame belongs to.
    """

    scene_token: str
    timestamp: float
    stream_id: int


class StreamIds:
    """Numbers the streams of a streaming evaluation.

    A batch position streams the frames of one scene after the other. A new scene on a position
    starts a new stream, and so does a gap in time after which the model forgets its memory. The
    numbers are interleaved over the ranks, so none repeats.
    """

    def __init__(self, continuity: StreamContinuity) -> None:
        """Start without a stream.

        Args:
            continuity: Rule by which the model keeps its memory from one frame to the next.
        """
        self._continuity = continuity
        self._lanes: dict[int, _LaneFrame] = {}
        self._num_streams = 0

    def advance(self, lane: int, frame_meta: FrameMetaSample) -> int:
        """Move a batch position on by one frame.

        Every frame the model sees has to pass here, the ones between key frames included. The gap
        between two key frames alone can be longer than the model ever sees.

        Args:
            lane: Batch position.
            frame_meta: Scene and sample time of the frame.

        Returns:
            The identity of the stream the frame belongs to.

        Raises:
            ValueError: If the frame is not later than the previous frame of its scene on the
                position.
        """
        scene_token, timestamp = frame_meta.scene_token, float(frame_meta.timestamp)
        previous = self._lanes.get(lane)
        if (
            previous is not None
            and previous.scene_token == scene_token
            and timestamp <= previous.timestamp
        ):
            raise ValueError(
                f"Batch position {lane} serves a frame of scene {scene_token!r} at {timestamp} s "
                f"after one at {previous.timestamp} s. The frames of a stream have to come in time "
                "order, every frame later than the one before."
            )
        if previous is not None and self._continues(previous, scene_token, timestamp):
            stream_id = previous.stream_id
        else:
            stream_id = self._next_stream_id()
        self._lanes[lane] = _LaneFrame(scene_token, timestamp, stream_id)
        return stream_id

    def _continues(self, previous: _LaneFrame, scene_token: str, timestamp: float) -> bool:
        """Whether the model keeps its memory from the previous frame of a position."""
        step = self._continuity.compare(
            [previous.scene_token],
            torch.tensor([previous.timestamp], dtype=torch.float64),
            [scene_token],
            torch.tensor([timestamp], dtype=torch.float64),
        )
        return bool(step.prev_exists[0])

    def _next_stream_id(self) -> int:
        """Number of a new stream, unique across the ranks."""
        rank, world_size = (
            (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
        )
        stream_id = self._num_streams * world_size + rank
        self._num_streams += 1
        return stream_id


@dataclass
class _LaneObservation:
    """Instances one batch position has observed in its current stream.

    Attributes:
        stream_id: Identity of the stream, unique across the ranks of the evaluation.
        seen: Instance ids observed so far.
    """

    stream_id: int
    seen: set[int] = field(default_factory=set)


class StreamObserver:
    """Follow the objects every batch position of a streaming evaluation has observed.

    A batch position streams the frames of one scene after the other, in time order, and a new
    scene on a position starts a new stream. A scene the sampler splits between two positions is
    two streams, and so is a scene with a gap the memory of the model does not survive. An object counts as observed from the first frame of its stream in which its box
    holds at least ``min_observed_points`` lidar points.
    """

    def __init__(
        self, min_observed_points: int, continuity: StreamContinuity | None = None
    ) -> None:
        """Initialize the observer.

        Args:
            min_observed_points: Lidar points a box needs in one frame for its object to count
                as observed.
            continuity: Rule by which the model keeps its memory from one frame to the next,
                ``None`` for a model whose memory survives any gap.

        Raises:
            ValueError: If the point threshold is negative.
        """
        if min_observed_points < 0:
            raise ValueError(
                f"min_observed_points must be non-negative, got {min_observed_points}."
            )
        self.min_observed_points = min_observed_points
        self._continuity = StreamContinuity() if continuity is None else continuity
        self.reset()

    def follow_model(self, continuity: StreamContinuity) -> None:
        """Forget every stream and start new ones where the model does.

        Args:
            continuity: Rule by which the model keeps its memory from one frame to the next.
        """
        self._continuity = continuity
        self.reset()

    def reset(self) -> None:
        """Forget every stream."""
        self._lanes: dict[int, _LaneObservation] = {}
        self._stream_ids = StreamIds(self._continuity)

    def stream_id(self, lane: int) -> int:
        """Identity of the stream a batch position serves, as of its last frame.

        Args:
            lane: Batch position.

        Returns:
            The stream identity, unique across the ranks of the evaluation.

        Raises:
            KeyError: If the position has served no frame yet.
        """
        return self._lanes[lane].stream_id

    def follow(self, lane: int, frame: Detection3DEvalFrame) -> None:
        """Move a batch position on by a frame whose boxes are not observed.

        The frames between key frames carry no annotations, yet the memory of the model passes
        through them.

        Args:
            lane: Batch position of the frame.
            frame: The frame, with its scene and time. Not a padding slot.

        Raises:
            ValueError: If the frame lacks its scene, or is not later than the frame before it.
        """
        if frame.frame_meta is None:
            raise ValueError("Following a stream needs the scene and the time of every frame.")
        stream_id = self._stream_ids.advance(lane, frame.frame_meta)
        state = self._lanes.get(lane)
        if state is None or state.stream_id != stream_id:
            self._lanes[lane] = _LaneObservation(stream_id)

    def observe(self, lane: int, frame: Detection3DEvalFrame) -> Bool[torch.Tensor, " num_gts"]:
        """Add the objects a frame shows and tell which of its boxes are observed.

        Args:
            lane: Batch position of the frame.
            frame: The frame, with the identities and point counts of its boxes and its scene.

        Returns:
            Whether the object of every ground truth box was observed in the stream so far.

        Raises:
            ValueError: If the frame lacks the identities, the point counts or the scene of its
                boxes, or is not later than the frame before it.
        """
        if frame.gt_instance_ids is None or frame.gt_num_points is None or frame.frame_meta is None:
            raise ValueError(
                "Observing a stream needs the instance ids and the point counts of the boxes and "
                "the scene of every frame."
            )
        self.follow(lane, frame)
        state = self._lanes[lane]
        ids = frame.gt_instance_ids
        state.seen.update(ids[frame.gt_num_points >= self.min_observed_points].tolist())
        return torch.tensor(
            [value in state.seen for value in ids.tolist()], dtype=torch.bool, device=ids.device
        )
