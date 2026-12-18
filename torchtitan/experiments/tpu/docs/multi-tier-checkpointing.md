# Running TorchTitan on TPU with Multi-Tier Checkpointing

This guide describes how to configure, launch, resume, and verify a TorchTitan
TPU training job on Google Kubernetes Engine (GKE) with Multi-Tier
Checkpointing enabled.

## How Multi-Tier Checkpointing Works

Multi-Tier Checkpointing stores checkpoints across three tiers so training does
not block on Cloud Storage writes and failed hosts can recover in-cluster
without any host holding an unsharded checkpoint:

1. **Node-local RAMDisk:** At each checkpoint step, every host writes only its
   own local shard files (one per local process/chiplet on that host) to a
   node-local RAMDisk (`/local`), optionally staged asynchronously via
   `/dev/shm`.
2. **In-cluster peer recovery (`dp_replicate >= 2`):** A GKE DaemonSet pairs
   each host with peer hosts in other data-parallel replicas that hold the exact
   same shard. Rather than copying checkpoint payloads across host DRAM, peers
   verify bit-for-bit parity via small content-hash metadata; if a host or slice
   is replaced, the replacement pulls its missing shard directly from a
   surviving peer's RAMDisk.
3. **Asynchronous Cloud Storage backup:** Every backup interval, the DaemonSet
   asynchronously uploads one copy of each unique shard from RAMDisk to Cloud
   Storage out-of-band as a durable fallback.

For more background, see the
[Multi-Tier Checkpointing blog post](https://cloud.google.com/blog/products/ai-machine-learning/using-multi-tier-checkpointing-for-large-ai-training-jobs).

## How Multi-Tier Checkpointing Interacts with Multi-Slice, FSDP, and HSDP

Multi-Tier Checkpointing works with both pure FSDP (`dp_replicate=1`) and
replicated data parallelism (`dp_replicate >= 2`); the difference is whether
recovery after a host failure reads from an in-cluster peer's RAMDisk or from
Cloud Storage:

- **Pure FSDP (`dp_replicate=1`, no data-parallel replication) is supported:**
  You still get fast node-local RAMDisk saves (avoiding Cloud Storage write
  stalls during training) and asynchronous Cloud Storage backups. The only
  trade-off is that there is no in-cluster peer recovery: because each shard
  lives on only one host, recovering from a host failure falls back to the
  latest Cloud Storage backup.
- **HSDP or DDP (`dp_replicate >= 2`, with data-parallel replication):** The
  model is sharded within each replica (`dp_shard`) and replicated across
  `dp_replicate` replicas. Peer hosts at the same shard index across replicas
  hold identical weights and optimizer state, enabling zero-copy in-cluster peer
  recovery (`assume-data-parallelism`) and deduplicated Cloud Storage uploads
  (one copy per unique shard). Each host must belong to a single `dp_replicate`
  replica (`num_nodes % dp_replicate == 0`), so `dp_replicate >= 2` must span
  multiple hosts—multiple replicas cannot be split within a single multi-chip
  host (for example, `dp_shard=1` with `dp_replicate >= 2` requires 1-chip hosts
  or intra-host TP/CP).
- **TPU generation & failure domains:** On older TPUs (before TPU v7), a TPU
  slice is the failure domain, so multiple slices are required for in-cluster
  peer recovery (one slice can survive and serve checkpoints to a replacement
  slice). On TPU v7, the failure domain is smaller than a slice, so data
  parallelism (`dp_replicate >= 2`) works for in-cluster peer recovery on both
  single-slice and multi-slice jobs—multiple slices are not required.

TorchTitan enforces `--parallelism.enable_tpu_topo_mesh` whenever Multi-Tier
Checkpointing is enabled (even for `dp_replicate=1`) so scaling up with
data-parallel replication keeps identical shard layouts and floating-point
reduction order across peer hosts.

## Prerequisites

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->
- **GKE cluster with Multi-Tier Checkpointing enabled:** Follow the
  [GKE Multi-Tier Checkpointing documentation](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/machine-learning/training/multi-tier-checkpointing)
  to enable the Multi-Tier Checkpointing CSI driver, configure the backup
  bucket, and create a `CheckpointConfiguration` on your cluster.
- **Container image:** A TorchTitan TPU Docker image built from this repository
  (see
  [Build the TorchTitan TPU-enabled Docker image](../README.md#build-the-torchtitan-tpu-enabled-docker-image)).
- **Launcher:** [Cluster Toolkit (`gcluster`)](https://github.com/GoogleCloudPlatform/cluster-toolkit)
  or `kubectl` configured for your GKE cluster (see
  [Multi-slice model training on GKE](../README.md#multi-slice-model-training-on-gke)).

> [!NOTE]
> Multi-Tier Checkpointing is supported with `TPUTrainer` and `TpuGraphTrainer`
> (`--module=torchtitan.experiments.tpu.*`). `FluxTrainer` does not support
> `--mtc.enable`.

## Required and Key Flags

| Component | Flag | Notes |
| --- | --- | --- |
| `gcluster` | `--gke-mtc-enabled` | Injects the Multi-Tier Checkpointing CSI volume into the `JobSet`. |
| `gcluster` | `--gke-mtc-ramdisk-dir=/local` | Any container mount path chosen at job submission (not configured in `CheckpointConfiguration`); must match `--mtc.ramdisk-dir`. Omit `--service-account` to keep `hostNetwork: true` for ICI/MegaScale performance (the DaemonSet uploads to Cloud Storage out-of-band). |
| Parallelism | `--parallelism.enable_tpu_topo_mesh` | **Required** whenever `--mtc.enable` is set so peer hosts maintain identical shard layouts and reduction order. |
| Parallelism | `--parallelism.data_parallel_replicate_degree=<N>` | Set `>= 2` (with each host belonging to a single `dp_replicate` replica, e.g., HSDP or `dp_shard=1` with 1-chip hosts / intra-host TP or CP) for zero-copy in-cluster peer recovery; `1` (pure FSDP) is allowed without peer redundancy (see [How Multi-Tier Checkpointing Interacts with Multi-Slice, FSDP, and HSDP](#how-multi-tier-checkpointing-interacts-with-multi-slice-fsdp-and-hsdp)). |
| Checkpointer | `--checkpointer.interval=<S>` | Checkpoint cadence in training steps. Requires a `--config` with `checkpointer` enabled (non-`None`, such as `llama3_debugmodel_checkpoint`). |
| Checkpointer | `--checkpointer.async_mode` | Use `async_with_pinned_mem` (recommended) or `disabled` (sync). Leave `--checkpointer.load_step=-1` (default); `last_save_in_hf=True` is not supported. |
| Checkpointer | `--checkpointer.no-last_save_model_only` | Recommended so the final checkpoint stays resumable if `--training.steps` is later increased (`last_save_model_only=True` also works with a warning). |
| MTC | `--mtc.enable` | Enables `MTCCheckpointManager`. |
| MTC | `--mtc.ramdisk-dir=/local` | Local RAMDisk path; must match `--gke-mtc-ramdisk-dir`. |
| MTC | `--mtc.job-name=<MTC_JOB_NAME>` | Stable logical job ID across restarts and resumes so Multi-Tier Checkpointing locates prior RAMDisk and Cloud Storage checkpoints. Defaults to `WORKLOAD_NAME` or `JOBSET_NAME` when unset. |
| MTC | `--mtc.backup-interval-minutes=<M>` | Periodic Cloud Storage backup interval in minutes. Set **exactly one** of this or `--mtc.backup-interval-steps`. |
| MTC | `--mtc.backup-interval-steps=<K>` | Periodic Cloud Storage backup interval in steps (`K >= checkpointer.interval`). Set **exactly one** of this or `--mtc.backup-interval-minutes`. |

## Host RAM and OOM Considerations

Multi-Tier Checkpointing uses host DRAM, so host OOM is the main resource risk
to size for—especially when combined with CPU activation offloading or
multi-slice MegaScale buffers:

- **Multi-Tier Checkpointing RAMDisk:** Configured via the cluster
  `CheckpointConfiguration` and mounted at `--mtc.ramdisk-dir`. Holds the
  local host's checkpoint files in memory.
- **Async staging in `/dev/shm`:** Under
  `--checkpointer.async_mode=async_with_pinned_mem` (recommended), PyTorch DCP
  stages ~1x the host's checkpoint size in `/dev/shm` alongside the RAMDisk.
  Size `/dev/shm` and the RAMDisk jointly within allocatable host RAM (e.g.,
  ~111 GiB staging + RAMDisk on `tpu7x-standard-4t` with ~945 GiB RAM), or
  switch to `--checkpointer.async_mode=disabled` to remove the `/dev/shm` copy
  at the cost of synchronous save stalls.
- **Shared host memory consumers:** Leave headroom for MegaScale pre-mapped DCN
  buffers (reduced to 4 GiB/process via the `libtpu` flags below) and any CPU
  activation offloading.

## 1. Launch a Multi-Slice Job with Cluster Toolkit (`gcluster`)

Compared to the standard
[Multi-slice model training on GKE](../README.md#multi-slice-model-training-on-gke)
command, enabling Multi-Tier Checkpointing makes two changes (isolated in
`MTC_GCLUSTER_FLAGS` and `MTC_TORCHTITAN_FLAGS` below):

- **`gcluster`:** Add `--gke-mtc-enabled` and `--gke-mtc-ramdisk-dir="/local"`
  (and omit `--service-account` / `--mount` so pods keep `hostNetwork: true`).
- **TorchTitan:** Select a checkpoint-enabled `--config` (e.g.
  `llama3_debugmodel_checkpoint`) and add `--parallelism.enable_tpu_topo_mesh`,
  `--checkpointer.*`, and `--mtc.*` flags.

The example below launches a 4-slice `4x8` TPU v5e HSDP run (`dp_replicate=4`,
`dp_shard=32`, 32 hosts / 128 chips, 4 processes/host) with periodic Cloud
Storage backups every 1 minute. For TPU v7x (`tpu7x-standard-4t`, e.g. `2x2x2`
or `2x(2x2x2)`), pass `--gke-disable-parallel-containers` to
`gcluster job submit`, set `--compute-type=tpu7x-standard-4t`,
`--topology=2x2x2`, and `--nproc_per_node=8`, and set
`--parallelism.data_parallel_shard_degree=16` (or omit it to use the `-1`
default, matching 2 hosts x 8 cores = 16 processes per `2x2x2` slice).

```bash
export PROJECT_ID="YOUR_PROJECT_ID"
export REGION="YOUR_REGION"
export CLUSTER_NAME="YOUR_CLUSTER_NAME"
export IMAGE="us-central1-docker.pkg.dev/${PROJECT_ID}/YOUR_REPOSITORY/torchtitan-container:latest"
export WORKLOAD_NAME="torchtitan-mtc-run1-$(date -u +%H%M%S)"
export NUM_SLICES=4

# --- Multi-Tier Checkpointing flags (added to standard multi-slice launch) ---
# Keep MTC_JOB_NAME identical across restarts/resumes; vary WORKLOAD_NAME per JobSet.
export MTC_JOB_NAME="torchtitan-mtc-$(date -u +%m%d-%H%M%S)"
MTC_GCLUSTER_FLAGS=(
  --gke-mtc-enabled
  --gke-mtc-ramdisk-dir="/local"
)
MTC_TORCHTITAN_FLAGS=(
  --parallelism.enable_tpu_topo_mesh
  --checkpointer.interval=30
  --checkpointer.async_mode=async_with_pinned_mem
  --checkpointer.no-last_save_model_only
  --mtc.enable
  --mtc.ramdisk-dir=/local
  --mtc.job-name="${MTC_JOB_NAME}"
  --mtc.backup-interval-minutes=1
)
# -----------------------------------------------------------------------------

gcluster job submit \
  --name="${WORKLOAD_NAME}" \
  --project="${PROJECT_ID}" \
  --location="${REGION}" \
  --cluster="${CLUSTER_NAME}" \
  --compute-type="ct5lp-hightpu-4t" \
  --topology="4x8" \
  --num-slices="${NUM_SLICES}" \
  --image="${IMAGE}" \
  "${MTC_GCLUSTER_FLAGS[@]}" \
  --env="WORKERS_0_HOSTNAME=${WORKLOAD_NAME}-main-job-0-0.${WORKLOAD_NAME}" \
  --env="MEGASCALE_NUM_SLICES=${NUM_SLICES}" \
  --env="MEGASCALE_COORDINATOR_ADDRESS=${WORKLOAD_NAME}-main-job-0-0.${WORKLOAD_NAME}:8080" \
  --env="PYTHONUNBUFFERED=1" \
  --command='VMS=$(echo "$TPU_WORKER_HOSTNAMES" | awk -F, "{print NF}") && \
    POD_DNS=${TPU_WORKER_HOSTNAMES%%,*} && POD=${POD_DNS%%.*} && JOB=${POD%-*} && SLICE=${JOB##*-} && \
    torchrun \
      --nnodes=$(( MEGASCALE_NUM_SLICES * VMS )) \
      --nproc_per_node=4 \
      --rdzv_backend=static \
      --rdzv_endpoint="${WORKERS_0_HOSTNAME}:29501" \
      --node_rank=$(( SLICE * VMS + TPU_WORKER_ID )) \
      -m torchtitan.experiments.tpu.train \
      --module=torchtitan.experiments.tpu.llama3 \
      --config=llama3_debugmodel_checkpoint \
      --training.steps=150 \
      --training.max_context_length=2048 \
      --training.num_tokens_per_microbatch_per_dp_rank=16384 \
      --metrics.log_freq=10 \
      --parallelism.use_simple_fsdp \
      --parallelism.enable_min_cost_redistribute \
      --parallelism.data_parallel_replicate_degree="${MEGASCALE_NUM_SLICES}" \
      --parallelism.data_parallel_shard_degree=32 \
      --libtpu-init-flags="megascale_grpc_premap_memory_bytes=4294967296 megascale_use_numa_aware_block_allocator=false" '"${MTC_TORCHTITAN_FLAGS[*]}"
```

> [!TIP]
> On shared clusters, you can render the manifest first and apply it directly
> with `kubectl` by adding `--dry-run-out=jobset.yaml` to `gcluster job submit`,
> then running `kubectl apply -f jobset.yaml`.

## 2. Pod Spec Requirements (Direct Kubernetes `JobSet`)

If you author a Kubernetes `JobSet` manifest directly instead of using
`gcluster --gke-mtc-enabled`, ensure each worker pod includes the Multi-Tier
Checkpointing CSI volume (mounted at `--mtc.ramdisk-dir`) and a memory-backed
`/dev/shm` volume for `async_with_pinned_mem` staging (see
[Host RAM and OOM Considerations](#host-ram-and-oom-considerations) for sizing):

```yaml
volumeMounts:
  - name: dshm
    mountPath: /dev/shm
  - name: cache
    mountPath: /local
volumes:
  - name: dshm
    emptyDir:
      medium: Memory
  - name: cache
    csi:
      driver: multitier-checkpoint.csi.storage.gke.io
```

## 3. Resuming a Job (In-Cluster RAMDisk or Cloud Storage Backup)

To resume from the latest in-cluster RAMDisk checkpoint (or automatically fall
back to the latest Cloud Storage backup if RAMDisks are empty), submit a new
`JobSet` with only two changes from the launch command:

- Set a fresh Kubernetes workload name (`RESUME_WORKLOAD_NAME`) and increase
  `--training.steps`.
- Keep `MTC_JOB_NAME` (and both `MTC_GCLUSTER_FLAGS` / `MTC_TORCHTITAN_FLAGS`,
  including the default `--checkpointer.load_step=-1`) unchanged.

```bash
export RESUME_WORKLOAD_NAME="torchtitan-mtc-run2-$(date -u +%H%M%S)"

# Reuse MTC_JOB_NAME, MTC_GCLUSTER_FLAGS, and MTC_TORCHTITAN_FLAGS from step 1.
gcluster job submit \
  --name="${RESUME_WORKLOAD_NAME}" \
  --project="${PROJECT_ID}" \
  --location="${REGION}" \
  --cluster="${CLUSTER_NAME}" \
  --compute-type="ct5lp-hightpu-4t" \
  --topology="4x8" \
  --num-slices="${NUM_SLICES}" \
  --image="${IMAGE}" \
  "${MTC_GCLUSTER_FLAGS[@]}" \
  --env="WORKERS_0_HOSTNAME=${RESUME_WORKLOAD_NAME}-main-job-0-0.${RESUME_WORKLOAD_NAME}" \
  --env="MEGASCALE_NUM_SLICES=${NUM_SLICES}" \
  --env="MEGASCALE_COORDINATOR_ADDRESS=${RESUME_WORKLOAD_NAME}-main-job-0-0.${RESUME_WORKLOAD_NAME}:8080" \
  --env="PYTHONUNBUFFERED=1" \
  --command='VMS=$(echo "$TPU_WORKER_HOSTNAMES" | awk -F, "{print NF}") && \
    POD_DNS=${TPU_WORKER_HOSTNAMES%%,*} && POD=${POD_DNS%%.*} && JOB=${POD%-*} && SLICE=${JOB##*-} && \
    torchrun \
      --nnodes=$(( MEGASCALE_NUM_SLICES * VMS )) \
      --nproc_per_node=4 \
      --rdzv_backend=static \
      --rdzv_endpoint="${WORKERS_0_HOSTNAME}:29501" \
      --node_rank=$(( SLICE * VMS + TPU_WORKER_ID )) \
      -m torchtitan.experiments.tpu.train \
      --module=torchtitan.experiments.tpu.llama3 \
      --config=llama3_debugmodel_checkpoint \
      --training.steps=180 \
      --training.max_context_length=2048 \
      --training.num_tokens_per_microbatch_per_dp_rank=16384 \
      --metrics.log_freq=10 \
      --parallelism.use_simple_fsdp \
      --parallelism.enable_min_cost_redistribute \
      --parallelism.data_parallel_replicate_degree="${MEGASCALE_NUM_SLICES}" \
      --parallelism.data_parallel_shard_degree=32 \
      --libtpu-init-flags="megascale_grpc_premap_memory_bytes=4294967296 megascale_use_numa_aware_block_allocator=false" '"${MTC_TORCHTITAN_FLAGS[*]}"
```

- **Dataloader reseeding:** Dataloader state is excluded from Multi-Tier
  Checkpointing checkpoints; on restore, `MTCCheckpointManager`
  deterministically rebuilds `GrainDataLoader` with
  `(seed + restore_step) & 0x7FFFFFFF`.
- **Restoring a specific Cloud Storage backup version:** Follow the
  `restore.version` instructions in the
  [GKE Multi-Tier Checkpointing documentation](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/machine-learning/training/multi-tier-checkpointing).

## 4. Verifying and Cleaning Up

```bash
# 1. Watch pod status
kubectl get pods -l "jobset.sigs.k8s.io/jobset-name=${WORKLOAD_NAME}" -o wide

# 2. Check trainer logs for Multi-Tier Checkpointing restore, staging, and atomic commits
POD0=$(kubectl get pods -l "jobset.sigs.k8s.io/jobset-name=${WORKLOAD_NAME}" --no-headers \
  | grep -- "-main-job-0-0-" | awk '{print $1}' | head -n1)
kubectl logs "${POD0}" | grep -E "Selected Multi-Tier|Stage Multi-Tier|Save Multi-Tier|Load Multi-Tier|Committed Multi-Tier|step:"

# 3. Check Multi-Tier Checkpointing DaemonSet logs on POD0's node
#    (confirm assume-data-parallelism, 0 peer .data copies, no DataMismatchError)
NODE0=$(kubectl get pod "${POD0}" -o jsonpath='{.spec.nodeName}')
MTC_POD=$(kubectl get pods -n gke-managed-checkpointing --field-selector "spec.nodeName=${NODE0}" \
  --no-headers | awk '{print $1}' | head -n1)
kubectl logs -n gke-managed-checkpointing "${MTC_POD}" -c replication-worker --since=15m \
  | grep -E "${MTC_JOB_NAME}|assume-data-parallelism|Copying \.meta|Copying \.data|DataMismatchError"

# 4. Inspect Cloud Storage backups (expect 1x unique .data dirs + N .meta files per backup)
export MTC_BACKUP_BUCKET="YOUR_MTC_BACKUP_BUCKET"
gcloud storage ls -r "gs://${MTC_BACKUP_BUCKET}/${MTC_JOB_NAME}/"

# 5. Clean up finished JobSets
kubectl delete jobset "${WORKLOAD_NAME}"
```
