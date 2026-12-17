# (Optional) Goodput timeline page

Besides Metrics Explorer and the Cloud Monitoring dashboard, a finished (or
running) job can be visualized as a **goodput timeline page**: the timeline
tool of `ml-goodput-measurement`
([README](https://github.com/AI-Hypercomputer/ml-goodput-measurement/blob/main/ml_goodput_measurement/timeline/README.md))
pulls the job's goodput log (`goodput_<job_name>`) from Cloud Logging and writes
one self-contained HTML page:

- Goodput %, disruptions and MTBI, MTTR and its 10 recovery sub-phases, lost
  progress (steps redone after a restart).
- A Gantt chart of every run of the job (startup, stepping, interruptions,
  checkpoint saves, evals), step time vs. the steady-state baseline, and one
  section per run.

It needs no console login, so the page can be opened locally, screenshotted or
shared as a file, and it shows *when* each overhead happened, not only how much.

## 1. Install the timeline tool

The tool needs the `timeline` extra (plotly, pandas). Install it in a separate
virtual environment so the training environment stays unchanged:

```bash
python3 -m venv ~/timeline_venv
~/timeline_venv/bin/pip install "ml-goodput-measurement[timeline]"
```

It reads Cloud Logging with Application Default Credentials (on a TPU VM, its
service account; elsewhere `gcloud auth application-default login`), which need
read access to the project's logs.

## 2. Render the page of a job

Use the job's `--goodput.job-name` and a time range that covers it, padded by a
few minutes. Always give a start time: without one, Cloud Logging only returns
the last 24 hours.

```bash
TIMELINE_PY=~/timeline_venv/bin/python PROJECT=<PROJECT_ID> \
bash torchtitan/experiments/tpu/.claude/skills/tpu_goodput/scripts/render_timeline.sh \
  <JOB_NAME> 2026-12-17T20:03:00Z 2026-12-17T20:20:00Z $PWD/timeline_out
```

This runs `python -m ml_goodput_measurement.timeline --command=export` and
writes `timeline_out/<JOB_NAME>_timeline.html`.

- The log entries are cached in `timeline_out/cache/<JOB_NAME>.json`; a later
  render with a time range inside the cached one reuses it. Add
  `--refresh_cache` to the command to read Cloud Logging again, e.g. for a job
  that was still running.
- To put several jobs side by side, use `--command=compare` with a JSON config;
  see the timeline README.
- A job that never restarted only shows a startup and stepping; the recovery
  sections fill in when the same job name restarted after a failure.
- The step time panel is noisy on TPU: steps are dispatched asynchronously
  (tens of ms) and synchronize every `--metrics.log_freq` steps, so the baseline
  is the dispatch time and many steps are marked slow. Read it for gaps, not for
  per-step times.
