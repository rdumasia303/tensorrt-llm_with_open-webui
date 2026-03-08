# TensorRT-LLM + Open WebUI

A Docker-based solution for running NVIDIA TensorRT-LLM optimized models with Open WebUI. Originally created to enable **RTX 5090** and other Blackwell-architecture GPUs to run **FP4 quantized models** efficiently, this setup works on **any NVIDIA GPU with compute capability 8.0+** (Ampere, Ada Lovelace, Hopper, Blackwell).

## 🚀 Why This Project?

- **Broad GPU Support**: Works on RTX 30-series (Ampere), RTX 40-series (Ada), RTX 50-series (Blackwell), and datacenter GPUs
- **FP4 Model Support**: Run FP4 quantized models on Blackwell GPUs
- **FP16/INT8/AWQ Support**: Run standard models on Ampere and Ada GPUs
- **Easy Setup**: Get up and running with just a few commands
- **OpenAI-Compatible API**: Works with Open WebUI and other OpenAI-compatible clients

### The Origin Story

**Born out of pure frustration at 2am!** 🌙☕

After spending hours trying to get VLLM working on Blackwell with FP4 models (and failing spectacularly), I had an epiphany: "There MUST be an alternative!" And there was—NVIDIA's own TensorRT-LLM. Sometimes the solution is hiding in plain sight, you just need enough sleep deprivation to find it.

If you've been wrestling with VLLM on Blackwell GPUs, you're not alone. This project exists so you don't have to stay up till 2am like I did!

## 🎯 Quick Start

### Prerequisites

- Docker & Docker Compose
- NVIDIA GPU with compute capability 8.0+ (RTX 3090, RTX 4090, RTX 5090, A100, etc.)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- Hugging Face account and token (only required for **gated models** like Llama; public models work without it)

### Setup

1. **Clone or navigate to this repository**

2. **Create your environment file**
   ```bash
   cp .env.example .env
   ```

3. **Edit `.env` and set your Hugging Face token**
   ```bash
   nano .env  # or use your preferred editor
   ```
   
   Get your token from: https://huggingface.co/settings/tokens

4. **Choose your model** (optional)
   
   Edit the `MODEL_NAME` in `.env`. Choose a model appropriate for your GPU:
   
   | GPU Generation | VRAM | Recommended Models |
   |---|---|---|
   | **Blackwell** (RTX 5090) | 32GB | `nvidia/Qwen3-30B-A3B-FP4` (FP4 quantized) |
   | **Ada** (RTX 4090) | 24GB | `nvidia/Qwen2.5-7B-Instruct` (FP16) |
   | **Ampere** (RTX 3090) | 24GB | `nvidia/Qwen2.5-7B-Instruct` (FP16) |
   
   Browse more models at **🔍 https://huggingface.co/nvidia**
   
   > **Note:** FP4 models require Blackwell GPUs with native FP4 hardware.
   > Ampere/Ada GPUs should use FP16, INT8, or AWQ quantized models.

5. **Start the services**
   ```bash
   docker-compose up -d
   ```

6. **Access Open WebUI**
   
   Open your browser and navigate to: **http://localhost:3000**

## 📁 Project Structure

```
tensorrt-openwebui/
├── docker-compose.yaml           # Service configuration
├── .env                          # Your environment variables (create from .env.example)
├── .env.example                  # Template for environment variables
├── extra-llm-api-config.yml     # Multimodal model configuration
├── data/                         # Persistent data (auto-created)
│   ├── hf/                      # Hugging Face model data
│   ├── hf-cache/                # Hugging Face cache
│   └── trtllm/                  # TensorRT-LLM engine cache
└── README.md                    # This file
```

## 🔧 Configuration

### Environment Variables

Edit `.env` to customize your setup:

| Variable | Description | Default |
|----------|-------------|---------|
| `HUGGING_FACE_HUB_TOKEN` | Your HF token (required for gated models) | _(empty)_ |
| `MODEL_NAME` | The Hugging Face model to serve | `nvidia/Qwen3-30B-A3B-FP4` |
| `MULTIMODAL_CONFIG` | Enable multimodal model support (set to `true` for vision/audio models) | _(empty)_ |
| `TRTLLM_PORT` | Port for TensorRT-LLM API | `8000` |
| `WEBUI_PORT` | Port for Open WebUI | `3000` |
| `TLLM_LOG_LEVEL` | Logging level (DEBUG, INFO, WARNING, ERROR) | `INFO` |
| `WEBUI_AUTH` | Enable/disable WebUI authentication | `false` |

### Multimodal Models (Vision, Audio, etc.) - ⚠️ Work in Progress

**Status:** Multimodal support is still being investigated and is not fully working yet.

According to [NVIDIA's documentation](https://nvidia.github.io/TensorRT-LLM/1.0.0/commands/trtllm-serve/trtllm-serve.html), multimodal models require special configuration:
- TRT-LLM multimodal is **not compatible** with `kv_cache_reuse`
- Multimodal models require `chat_template` (only Chat API supported)

**Current setup (not yet working):**

1. Set `MULTIMODAL_CONFIG=true` in your `.env` file
2. The config file `extra-llm-api-config.yml` disables block reuse as required
3. Restart the services

However, in testing, multimodal models like `nvidia/Qwen2-VL-7B-Instruct` and `nvidia/Phi-4-multimodal-instruct-FP4` still don't work properly. Additional configuration or compatibility fixes are needed.

**Help wanted!** If you figure out how to get multimodal models working with TensorRT-LLM, please open a PR or issue!

### Changing Models

To switch models:

1. Update `MODEL_NAME` in `.env`
2. Restart the services:
   ```bash
   docker-compose down
   docker-compose up -d
   ```

## 🔍 Finding Models

Browse NVIDIA's TensorRT-LLM optimized models:

**https://huggingface.co/nvidia**

### Recommended Model Types by GPU

| Quantization | Best For | Example |
|---|---|---|
| **FP4** | Blackwell (RTX 5090+) — native hardware FP4 | `nvidia/Qwen3-30B-A3B-FP4` |
| **FP16** | Any GPU with enough VRAM (universal) | `nvidia/Qwen2.5-7B-Instruct` |
| **AWQ/INT4** | Fitting larger models in limited VRAM | Various AWQ checkpoints |
| **INT8** | Good balance of speed and memory | Various GPTQ/INT8 checkpoints |

> **Rule of thumb:** FP16 models need ~2x the parameter count in GB of VRAM (e.g., 8B params ≈ 16GB).
> Quantized models (AWQ/INT4/INT8) typically need ~1x or less.

### Model Naming

TensorRT-LLM uses Hugging Face model identifiers:
```
<organization>/<model-name>
```

Examples:
- `nvidia/Qwen3-30B-A3B-FP4` (Blackwell FP4)
- `nvidia/Qwen2.5-7B-Instruct` (FP16, any GPU)
- `nvidia/Qwen2.5-14B-Instruct` (FP16, 32GB+ VRAM)

## 🧪 Models Tested

### RTX 5090 — Blackwell (32GB VRAM)

| Model | Status | Notes |
|-------|--------|-------|
| `nvidia/Qwen3-30B-A3B-FP4` | ✅ **Works** | Recommended for Blackwell! Solid performance |
| `nvidia/Qwen2.5-VL-7B-Instruct-FP4` | ❌ Didn't work | Multimodal - not working yet despite config attempts |
| `nvidia/Llama-4-Scout-17B-16E-Instruct-FP4` | ⚠️ Too large | **56GB VRAM required!** Don't let the "17B" fool you—MoE models are HUGE. Requires HF token. |
| `nvidia/Phi-4-multimodal-instruct-FP4` | ❌ Didn't work | Multimodal - not working yet despite config attempts |

### RTX 3090 — Ampere (24GB VRAM)

| Model | Status | Notes |
|-------|--------|-------|
| `nvidia/Qwen2.5-7B-Instruct` | ✅ **Works** | FP16, ~18GB VRAM used. Fast streaming via PyTorch backend |

**💡 Pro Tips:**
- **Text-only models work great!** Stick with these for now
- **Multimodal models are a work in progress** - configuration needs more investigation
- MoE (Mixture of Experts) models like Llama-Scout have massive VRAM requirements despite "small" parameter counts
- FP4 models only work on Blackwell GPUs — use FP16/AWQ on older hardware
- Always check the model card for actual memory requirements!

Tested your own model? Open a PR and add it to the table!

## 🖥️ Usage

### First Run

The first time you start the services:

1. **Model Download**: TensorRT-LLM will download the model from Hugging Face (can take several minutes depending on model size)
2. **Engine Building**: TensorRT will build optimized engines for your GPU (can take 10-30 minutes)
3. **Service Ready**: Once complete, the API and WebUI will be available

**Monitor the logs:**
```bash
docker-compose logs -f trtllm
```

### Accessing Services

- **Open WebUI**: http://localhost:3000
- **TensorRT-LLM API**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs

### API Usage

The TensorRT-LLM server exposes an OpenAI-compatible API:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer tensorrt_llm" \
  -d '{
    "model": "nvidia/Qwen3-30B-A3B-FP4",
    "messages": [
      {"role": "user", "content": "Hello! How are you?"}
    ]
  }'
```

## 🛠️ Troubleshooting

### Installing NVIDIA Drivers on Ubuntu (Blackwell/RTX 5090)

**Note:** Getting NVIDIA drivers working on Blackwell GPUs can be a pain! Here's what worked:

The key requirements for RTX 5090 on Ubuntu 24.04:
1. **Use the open-source driver** (`nvidia-driver-570-open` or newer, like `nvidia-driver-580-open`)
2. **Upgrade to kernel 6.11+** (6.14+ recommended for best stability)
3. **Enable Resize Bar in BIOS/UEFI** (critical!)

#### Step-by-Step Instructions

**1. Install NVIDIA Open Driver (580 or newer)**
```bash
sudo add-apt-repository ppa:graphics-drivers/ppa
sudo apt update
sudo apt remove --purge nvidia*
sudo nvidia-installer --uninstall  # If you have it
sudo apt autoremove
sudo apt install nvidia-driver-580-open
```

**2. Upgrade Linux Kernel to 6.11+ (for Ubuntu 24.04 LTS)**
```bash
sudo apt install --install-recommends linux-generic-hwe-24.04 linux-headers-generic-hwe-24.04
sudo update-initramfs -u
sudo apt autoremove
```

**3. Reboot**
```bash
sudo reboot
```

**4. Enable Resize Bar in UEFI/BIOS**
- Restart and enter UEFI (usually F2, Del, or F12 during boot)
- Find and enable "Resize Bar" or "Smart Access Memory"
- This will also enable "Above 4G Decoding" and disable "CSM" (Compatibility Support Module)—that's expected!
- Save and exit

**5. Verify Installation**
```bash
nvidia-smi
```

You should see your RTX 5090 listed!

**💡 Why open drivers?** I dunno, but the open drivers have better support for Blackwell GPUs. Without Resize Bar enabled, you'll get a black screen even with correct drivers!

**Credit:** Solution adapted from [this Reddit thread](https://www.reddit.com/r/Ubuntu/comments/1jbgfaw/comment/mr6ishj/).

### Model Download Issues

- Ensure your `HUGGING_FACE_HUB_TOKEN` is set in `.env`
- Check that you have access to the model on Hugging Face
- For gated models, accept the model terms on HF website first

### Out of Memory

- Try a smaller model or one with more aggressive quantization
- Increase Docker's shared memory: edit `shm_size` in `docker-compose.yaml`
- Check GPU memory usage: `nvidia-smi`

### Slow First Startup

**This is normal!** Engine building can take 10-30 minutes on first run. Subsequent starts will be much faster as engines are cached in `./data/trtllm/`.

### Multimodal Models Not Working

**Known issue:** Multimodal models (vision, audio) are not currently working with this setup, despite following NVIDIA's documentation.

If you want to experiment:

1. **Enable multimodal config**: Set `MULTIMODAL_CONFIG=true` in `.env`
2. **Clear engine cache**: Multimodal models need fresh engines
   ```bash
   docker-compose down
   rm -rf ./data/trtllm/*
   docker-compose up -d
   ```
3. **Check logs**: Look for specific error messages
   ```bash
   docker-compose logs -f trtllm
   ```

**For now, stick with text-only models** which work reliably. If you solve multimodal support, please share your solution!

### Check Logs

```bash
# All services
docker-compose logs -f

# Just TensorRT-LLM
docker-compose logs -f trtllm

# Just Open WebUI
docker-compose logs -f openwebui
```

## 🔄 Maintenance

### Update Images

```bash
docker-compose pull
docker-compose up -d
```

### Clean Engine Cache

If you switch models or update TensorRT, clear the engine cache:

```bash
# Stop services
docker-compose down

# Remove engine cache
rm -rf ./data/trtllm/*

# Restart
docker-compose up -d
```

### Backup Your Data

Your model cache and engines are stored in `./data/`. To backup:

```bash
tar -czf tensorrt-backup-$(date +%Y%m%d).tar.gz data/
```

## 📊 Performance Notes

### GPU Architecture Support

| Architecture | GPUs | FP4 | FP16 | INT8/AWQ | Notes |
|---|---|---|---|---|---|
| **Blackwell** (SM 100+) | RTX 5090 | ✅ Native | ✅ | ✅ | Best FP4 performance |
| **Ada Lovelace** (SM 89) | RTX 4090, 4080 | ❌ | ✅ | ✅ | Great FP16/INT8 performance |
| **Ampere** (SM 86/80) | RTX 3090, A100 | ❌ | ✅ | ✅ | Widely tested, solid support |

`trtllm-serve` automatically detects your GPU and builds optimized kernels for your specific architecture. The PyTorch backend uses `torch.compile` with CUDA graphs for maximum throughput.

### Why Not VLLM?

While VLLM is excellent, it can have compatibility issues with:
- Newer GPU architectures (like Blackwell)
- Certain quantization formats (especially FP4)
- Rapid driver/CUDA version changes

TensorRT-LLM is NVIDIA's official inference solution and generally has better support for the latest hardware.

## 💻 Tested Rigs

**Rig 1 (Original):**
- GPU: NVIDIA GeForce RTX 5090 (32GB VRAM)
- Driver: 580.95.05 (Open Source)
- CUDA: 13.0
- OS: Ubuntu 24.04.3 LTS
- Kernel: 6.14.0-33-generic
- Docker with NVIDIA Container Toolkit

**Rig 2 (Community):**
- GPU: NVIDIA GeForce RTX 3090 (24GB VRAM)
- Driver: 581.95
- CUDA (container): 12.9
- OS: Windows 11 + Docker Desktop (WSL2)
- Model: `nvidia/Qwen2.5-7B-Instruct` (FP16)

## 🤝 Contributing

Found a better model configuration? Have optimization tips? Tested more models? PRs welcome!

## 📝 License

This configuration is provided as-is. Respect the licenses of:
- TensorRT-LLM (NVIDIA)
- Open WebUI
- Individual models you download

## 🙏 Credits

**Project Creation:**
- Docker Compose configuration: GPT-5 (OpenAI)
- Documentation & packaging: Claude 4.5 Sonnet (Anthropic)
- Late-night frustration & vision: The human who refused to give up at 2am!

Built to provide a working alternative to VLLM for Blackwell GPUs and FP4 models. Because sometimes the best solutions come from pure stubbornness! 😤

---

**Happy inferencing! 🚀**
