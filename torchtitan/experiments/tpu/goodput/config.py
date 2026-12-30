"""Goodput options for TorchTitan on TPU (`--goodput.*`).

Kept apart from `goodput.py` so the job config can expose these options without
depending on the ML Goodput Measurement library, whose transitive dependencies
(Cloud Monitoring, TensorBoardX, boto3, ...) are only needed by the trainer.
"""

import dataclasses
from typing import Optional


@dataclasses.dataclass
class GoodputConfig:
  """Goodput options, exposed on the CLI as `--goodput.*`."""

  # Record goodput events to Cloud Logging from the lead process.
  enable_goodput_recording: bool = False

  # Compute goodput from the recorded events and upload it to TensorBoard and
  # Google Cloud Monitoring from the lead process.
  enable_goodput_monitoring: bool = False

  # Goodput job name; events go to the Cloud Logging log `goodput_<job_name>`.
  # Use a new name for every run, and the same name when a run restarts or
  # resumes. Defaults to a timestamped name, which can't track restarts.
  job_name: str = ""

  # How often, in seconds, the monitor recomputes and uploads goodput.
  upload_interval_seconds: int = 30

  # Optional, as it defaults to a subfolder of TorchTitan's TensorBoard folder,
  # `<dump_folder>/<metrics.save_tb_folder>` (set in train.py).
  tensorboard_dir: str = ""

  # Optional ideal step time, in seconds, used for step time deviation.
  configured_ideal_step_time: Optional[float] = None

  # Upload goodput metrics to Google Cloud Monitoring.
  enable_gcp_goodput_metrics: bool = True

  # Also upload goodput over rolling windows (`interval_goodput` etc.).
  enable_rolling_window_goodput: bool = False

  # Rolling window sizes, in seconds.
  rolling_windows_seconds: tuple[int, ...] = (3600, 86400)

  # How long, in seconds, the monitor's final upload may wait for the
  # `job_end_time` entry to become readable from Cloud Logging, so that it
  # credits the last step. Counts against `final_flush_timeout_seconds`. The
  # default, 0, doesn't wait.
  wait_for_job_end_seconds: float = 0.0

  # Longest time, in seconds, the final flush of each goodput uploader may take
  # at shutdown, including the wait for the job end.
  final_flush_timeout_seconds: float = 10.0

  # Shortest step time, in seconds, that counts toward the ideal step time
  # used for step time deviation. Use 0 for models with sub-second steps.
  # Ignored when `configured_ideal_step_time` is set.
  min_step_time: float = 1.0

  # Longest time, in seconds, shutdown waits for buffered events to be
  # written to Cloud Logging.
  flush_timeout_seconds: float = 10.0
