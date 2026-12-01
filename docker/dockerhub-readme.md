# Ollama37

**Ollama for the Tesla K80.** A fork of [Ollama](https://github.com/ollama/ollama) that runs
modern models on the 2014 Tesla K80 (CUDA compute capability 3.7), which upstream no longer
supports. Only the K80 is tested. The image also holds code for other NVIDIA cards with
compute capability 5.0 to 8.6; those are untested.

## Run

You need an NVIDIA driver (470 or newer; 470 is the last that supports the K80) and Docker
with the NVIDIA Container Runtime on the host.

```bash
docker run -d --name ollama37 --runtime=nvidia --gpus all \
  -p 11434:11434 -v ollama-data:/root/.ollama dogkeeper886/ollama37:latest
```

The `ollama-data` volume keeps your models. Then pull and run one:

```bash
docker exec ollama37 ollama pull gemma3:4b
docker exec ollama37 ollama run gemma3:4b "Why is the sky blue?"
```

If `nvidia-smi` works but Ollama finds 0 GPUs, run this on the host and restart the
container:

```bash
nvidia-modprobe -u -c=0
```

## More

- [Docker Compose, settings and troubleshooting](https://github.com/dogkeeper886/ollama37/blob/main/docker/README.md)
- [Models CI tests on the K80](https://github.com/dogkeeper886/ollama37#tested-models)
- [Source, issues and releases](https://github.com/dogkeeper886/ollama37)

Same license as Ollama (MIT).
