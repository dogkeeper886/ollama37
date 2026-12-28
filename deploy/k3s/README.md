# Kubernetes / k3s Deployment & Multi-GPU CD

These example Kustomize manifests run the unified `dogkeeper886/ollama37` image (`sm_37`–`sm_86` native CUBINs) behind per-GPU-tier cluster `Service` endpoints (`<tier>.llm.svc.cluster.local:11434`), serving Ollama's native API and OpenAI-compatible `/v1` endpoints (#743).

## Layout

| Path | Role |
|---|---|
| [`base/`](base/) | Pin-free `Deployment` (`strategy: Recreate`, `/api/tags` probes, `11434/tcp`, `hostPath` placeholder) and `ClusterIP` `Service` |
| [`overlays/gpu-tier/`](overlays/gpu-tier/) | Example per-card overlay (`RuntimeClass: nvidia`, deterministic `NVIDIA_VISIBLE_DEVICES=<GPU-UUID>`, `gpu=true:NoSchedule` toleration, local SSD `hostPath`) for Pascal–Ampere cards (e.g. P100, P40, GTX 1080 Ti, RTX 3060) |
| [`overlays/k80-external/`](overlays/k80-external/) | Selector-less `Service` + `EndpointSlice` routing to a host-managed Tesla K80 server pinned to NVIDIA driver `470` |

## Why Hybrid Runtime + UUID Pinning

- **Mixed-GPU nodes (e.g. GTX 1080 Ti + RTX 3060, or P100 + P40):** The standard NVIDIA Kubernetes device plugin advertises heterogeneous cards as identical `nvidia.com/gpu: 1` slots and cannot guarantee card-to-service affinity. Registering the `nvidia` containerd handler (`RuntimeClass` `nvidia`) and pinning each overlay with `NVIDIA_VISIBLE_DEVICES=<GPU-UUID>` isolates both VRAM and compute-capability code paths per tier.
- **Local SSD model storage:** Keep `/root/.ollama/models` on a node-local `hostPath` (or read-only NFS mount) rather than replicating large GGUF stores over distributed cluster storage.
- **Driver-470 Tesla K80 hosts:** Keeping K80 behind `Service` + `EndpointSlice` preserves host-managed `ollama.service` / standalone Docker setups without colliding with K80 benchmark runners or driver-470 container UVM quirks (#459).

### Opt-in Containerized K80 Note (#459)

If you dedicate a driver-470 Tesla K80 host exclusively to k3s pods:

1. Ensure the host creates `/dev/nvidia-uvm` and `/dev/nvidia-uvm-tools` at boot (`nvidia-modprobe -u -c=0`) before containers start; otherwise `nvidia-smi` succeeds while CUDA reports 0 GPUs.
2. On SELinux-enforcing hosts (e.g. Rocky Linux 8), grant the pod `seLinuxOptions: { type: spc_t }` or mount `/dev/nvidia-uvm*` explicitly.

## Prerequisites on GPU k3s Agents

1. Install the NVIDIA Container Toolkit and register the `nvidia` handler in k3s containerd (`nvidia-ctk runtime configure --runtime=containerd`).
2. Create the cluster `RuntimeClass`:
   ```yaml
   apiVersion: node.k8s.io/v1
   kind: RuntimeClass
   metadata:
     name: nvidia
   handler: nvidia
   ```
3. Taint dedicated GPU nodes (`gpu=true:NoSchedule`) so general cluster workloads do not land on them.
4. Copy [`overlays/gpu-tier/`](overlays/gpu-tier/) once per GPU card, replace the placeholder service name, node hostname, `hostPath`, immutable `newTag`, and `NVIDIA_VISIBLE_DEVICES` UUID (`nvidia-smi -L`), and apply with `kubectl apply -k <overlay>`.

## Staged CD Rollout

The repository's CI/CD workflows follow a **candidate → multi-GPU verify → zero-rebuild digest promote** flow ([`cicd/README.md`](../../cicd/README.md)):

1. `build.yml` compiles once and pushes a candidate tag (`vars.CANDIDATE_REPO:<rc-tag>`).
2. `deploy.yml` + `verify.yml` validate the candidate per architecture (`sm37`, `sm61`, `sm86`). On k3s GPU nodes, set `OLLAMA37_YIELD_K8S_DEPLOY`, `OLLAMA37_YIELD_K8S_NS`, and `OLLAMA37_GPU_DEVICES` in the runner `.env` ([`cicd/runner.env.example`](../../cicd/runner.env.example)) so CI scales down only the tested card's Deployment and leaves sibling cards serving live traffic.
3. `release.yml` (`promote_image: true`) promotes the verified digest to `<release_tag>` + `:latest` on Docker Hub (and optional `vars.MIRROR_REPO`) with no rebuild.
4. Roll out the immutable tag in your cluster git repo one tier at a time (e.g. `3060` → `1080ti` → `k80`), checking `GET /v1/models` and a short `POST /v1/chat/completions` probe at each tier.
