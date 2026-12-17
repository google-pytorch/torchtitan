---
name: tpu_goodput
description: Run and monitor TorchTitan TPU training jobs with ML Goodput Measurement (`ml-goodput-measurement`). Use when enabling goodput recording or monitoring (`--goodput.*`) for TpuGraphTrainer or TPUTrainer, configuring cumulative or rolling-window goodput, inspecting goodput output in the training log, Cloud Logging, Metrics Explorer and the Cloud Monitoring dashboard, rendering a job's optional goodput timeline page, or running the goodput unit tests. Not for changing the ml-goodput-measurement library itself.
---

# Goodput measurement (TPU lane)

Reference docs:
- [`ml-goodput-measurement` README](https://github.com/AI-Hypercomputer/ml-goodput-measurement/blob/main/README.md): API, badput categories, uploaded metrics.
- Integration: `torchtitan/experiments/tpu/goodput/` (`goodput.py` recorder and
  monitor wiring, `config.py` the `--goodput.*` options, `checkpointer.py`
  checkpoint badput), hooks in `train.py` (TPUTrainer) and
  `graph_trainer/tpu_graph_trainer.py` (TpuGraphTrainer).
- Tests: `python -m torchtitan.experiments.tpu.tests.test_goodput`.

## 1. Overview

- **Goodput** is the share of a job's wall-clock time spent on productive
  training steps. **Badput** is the rest, by cause: TPU initialization,
  training preparation, program startup (compilation), synchronous data
  loading, blocking checkpoint save / restore, disruptions (recovery time and
  steps redone after a restart), custom events (eval) and other.
- Two halves, both on the lead process only (rank 0):
  1. **Record** (`--goodput.enable-goodput-recording`): a `GoodputRecorder`
     writes job, step, data loading, checkpoint and eval timestamps to the Cloud
     Logging log `goodput_<job_name>`.
  2. **Monitor** (`--goodput.enable-goodput-monitoring`): a `GoodputMonitor`
     reads that log in background processes and uploads cumulative (and
     optionally rolling-window) goodput / badput to TensorBoard and Google Cloud
     Monitoring (GCM). Stopping it flushes the final metrics.
- Instrumented trainers: `TpuGraphTrainer` and the regular `TPUTrainer` (same
  hooks: `init_distributed`, `batch_generator`, `train_step`, checkpointer and
  validator). `FluxTrainer` is not instrumented; goodput stays off there, with a
  warning.

## 2. Run training with goodput on

Prerequisites:
- **A new `--goodput.job-name` for every run, and the same name when that run
  restarts or resumes.** Reusing a name mixes earlier runs into the cumulative
  goodput; a new name on restart hides the disruption. Without a name, a
  timestamped default is used, which can't track restarts.
- The VM's credentials need Cloud Logging write and read access (the
  `cloud-platform` scope) and Cloud Monitoring write access.
- The library version is pinned in `torchtitan/experiments/tpu/requirements.txt`
  (`ml-goodput-measurement==0.3.0`); the optional timeline page (section 3E)
  needs its `timeline` extra, best in a separate environment.

Example (llama3 debug model on the regular TPUTrainer, 8 TPU chips):

```bash
RUN_NAME=goodput-$(date +%Y%m%d%H%M)
python -m torch.distributed.run --nproc_per_node=8 \
  -m torchtitan.experiments.tpu.train \
  --module=torchtitan.experiments.tpu.llama3 --config=llama3_debugmodel \
  --dump_folder=/tmp/torchtitan_outputs/${RUN_NAME} \
  --training.steps=200 --metrics.log_freq=10 \
  --checkpoint.enable --checkpoint.interval=50 \
  --goodput.enable-goodput-recording \
  --goodput.enable-goodput-monitoring \
  --goodput.job-name=${RUN_NAME} \
  --goodput.enable-rolling-window-goodput
```

For TpuGraphTrainer, use e.g. `--config=graph_trainer_llama3_debugmodel
--compile.optimizer_compile=in_graph`; the goodput flags are the same.

### Flags (`--goodput.*`, `goodput/config.py`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--goodput.enable-goodput-recording` | off | Record goodput events to Cloud Logging (`goodput_<job_name>`). |
| `--goodput.enable-goodput-monitoring` | off | Upload goodput to TensorBoard and GCM from background processes. |
| `--goodput.job-name` | timestamped | Job name of the log and the metrics (`workload_id`). |
| `--goodput.upload-interval-seconds` | `30` | How often the monitor recomputes and uploads. |
| `--goodput.tensorboard-dir` | `<dump_folder>/<metrics.save_tb_folder>/goodput` | TensorBoard folder of the goodput scalars (can be `gs://`). |
| `--goodput.configured-ideal-step-time` | none | Ideal step time (s) for the step time deviation metric. |
| `--goodput.no-enable-gcp-goodput-metrics` | upload on | Turn off the GCM upload (TensorBoard only). |
| `--goodput.enable-rolling-window-goodput` | off | Also upload rolling-window goodput / badput. |
| `--goodput.rolling-windows-seconds` | `3600 86400` | Rolling window sizes (s). |
| `--goodput.final-flush-delay-seconds` | `0` | Wait before the monitor's final flush so entries written just before (notably `job_end_time`) are readable by its last upload. |

## 3. Where to find the output

### A. Training log

- Startup: `Goodput: created GoodputRecorder for job <name>`, `Goodput: started
  cumulative goodput upload to TensorBoard and GCM for job <name>.` and, with
  rolling windows, `Goodput: started rolling window goodput upload ...`.
- Periodic upload: `gcp_metrics ... 'Sent Goodput metrics to GCM Monitoring.'`.
- Shutdown: `Goodput: flushed final metrics and stopped cumulative goodput
  monitoring.` (and the rolling-window one). The `tensorboardX` `ImportError:
  sys.meta_path is None` traceback at interpreter exit is harmless.

### B. Cloud Logging (Logs Explorer)

```
logName="projects/<PROJECT_ID>/logs/goodput_<RUN_NAME>"
timestamp >= "<start>" AND timestamp <= "<end>"
```

Each `jsonPayload` holds one event: `job_start_time`, `tpu_init_*`,
`training_prep_*`, `data_loading_*`, `step_count` + `step_start_time`,
checkpoint save / restore events (`event_type`, blocking durations),
`custom_badput_event_type: eval`, `job_end_time`.

### C. Metrics Explorer (PromQL)

```promql
label_replace(compute_googleapis_com:workload_goodput_time{workload_id="<RUN_NAME>"}, "m", "goodput_time", "", "")
or label_replace(compute_googleapis_com:workload_badput_time{workload_id="<RUN_NAME>"}, "m", "badput_time", "", "")
or label_replace(compute_googleapis_com:workload_total_elapsed_time{workload_id="<RUN_NAME>"}, "m", "total_elapsed_time", "", "")
or label_replace(compute_googleapis_com:workload_max_productive_steps{workload_id="<RUN_NAME>"}, "m", "max_productive_steps", "", "")
or label_replace(compute_googleapis_com:workload_disruptions{workload_id="<RUN_NAME>"}, "m", "disruptions", "", "")
or label_replace(compute_googleapis_com:workload_interval_goodput{workload_id="<RUN_NAME>"}, "m", "interval_goodput", "", "")
or label_replace(compute_googleapis_com:workload_interval_badput{workload_id="<RUN_NAME>"}, "m", "interval_badput", "", "")
```

### D. Cloud Monitoring dashboard

Import [`goodput_dashboard.json`](https://github.com/AI-Hypercomputer/ml-goodput-measurement/blob/main/ml_goodput_measurement/dashboards/goodput_dashboard.json)
in Monitoring > Dashboards and filter by `workload_id: <RUN_NAME>`.

### E. (Optional) Goodput timeline page

To visualize a job as a standalone HTML timeline (Goodput, disruptions, MTTR
breakdown, lost progress, a Gantt chart of every run), pull its goodput log from
Cloud Logging with the `ml-goodput-measurement` timeline tool: see
[timeline.md](timeline.md).
