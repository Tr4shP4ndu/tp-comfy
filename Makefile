# ComfyUI Workspace Makefile
# Uses UV for fast Python package management

.PHONY: help setup install sync download-models download-nodes download-lipsync download-all run run-cpu update clean reset \
	lipsync-setup lipsync-check lipsync-test download-bgreplace bgreplace-setup bgreplace-check bgreplace-test run-bgreplace

# Configuration
PYTHON_VERSION := 3.12
COMFY_REPO := https://github.com/comfyanonymous/ComfyUI.git
COMFY_DIR := comfy
DATA_DIR := data
PORT := 7860

# Python via UV (ensures correct version and dependencies)
# Use venv python directly to avoid uv run syncing and overwriting PyTorch
PYTHON := .venv/bin/python

# Colors for output
GREEN := $(shell printf '\033[0;32m')
YELLOW := $(shell printf '\033[0;33m')
RED := $(shell printf '\033[0;31m')
NC := $(shell printf '\033[0m') # No Color

help: ## Show this help message
	@echo "ComfyUI Workspace - UV + Makefile Setup"
	@echo ""
	@echo "Usage: make <target>"
	@echo ""
	@echo "Targets:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  $(GREEN)%-20s$(NC) %s\n", $$1, $$2}'

# ============================================================================
# SETUP & INSTALLATION
# ============================================================================

check-uv: ## Check if UV is installed
	@if command -v uv >/dev/null 2>&1; then \
		echo "$(GREEN)✓ UV is installed:$(NC) $$(uv --version)"; \
	else \
		echo "$(RED)✗ UV is not installed. Installing...$(NC)"; \
		curl -LsSf https://astral.sh/uv/install.sh | sh; \
		echo "$(YELLOW)Please restart your shell or run: source ~/.bashrc$(NC)"; \
	fi

check-aria2: ## Check if aria2c is installed
	@if command -v aria2c >/dev/null 2>&1; then \
		echo "$(GREEN)✓ aria2c is installed:$(NC) $$(aria2c --version | head -1)"; \
	else \
		echo "$(RED)✗ aria2c is not installed.$(NC)"; \
		echo "Install with:"; \
		echo "  macOS: brew install aria2"; \
		echo "  Ubuntu: sudo apt install aria2"; \
		echo "  Fedora: sudo dnf install aria2"; \
		echo "  Arch/Manjaro: sudo pacman -S aria2"; \
		exit 1; \
	fi

check-deps: check-uv check-aria2 ## Check all dependencies

detect-gpu: ## Detect GPU and show recommended PyTorch
	@$(PYTHON) setup/detect_gpu.py

setup: check-uv ## Initial setup: create venv, clone ComfyUI, install deps
	@echo "$(GREEN)Setting up ComfyUI workspace...$(NC)"
	
	@# Create data directories
	@mkdir -p $(DATA_DIR)/{config,workflows,input,output}
	@mkdir -p $(DATA_DIR)/models/{checkpoints,clip,clip_vision,configs,controlnet,controlnet/flux}
	@mkdir -p $(DATA_DIR)/models/{diffusers,diffusion_models,embeddings,gligen,hypernetworks}
	@mkdir -p $(DATA_DIR)/models/{loras,photomaker,style_models,unet,upscale_models,vae,vae_approx}
	@mkdir -p $(DATA_DIR)/models/{sam2,mmdets,onnx,liveportrait}
	@mkdir -p $(DATA_DIR)/models/{text_encoders,latent_upscale_models,detection,background_removal}
	@mkdir -p $(DATA_DIR)/models/ultralytics/{bbox,segm}
	@mkdir -p $(DATA_DIR)/custom_nodes
	
	@# Clone ComfyUI if not exists
	@if [ ! -d "$(COMFY_DIR)" ]; then \
		echo "$(GREEN)Cloning ComfyUI...$(NC)"; \
		git clone --depth=1 $(COMFY_REPO) $(COMFY_DIR); \
	else \
		echo "$(YELLOW)ComfyUI already exists, pulling latest...$(NC)"; \
		cd $(COMFY_DIR) && git pull --ff-only || true; \
	fi
	
	@# Create symlinks for input/output folders
	@echo "$(GREEN)Setting up input/output folder links...$(NC)"
	@# comfy/input -> data/input (data/input is the parent)
	@rm -rf $(COMFY_DIR)/input 2>/dev/null || true
	@ln -sf ../$(DATA_DIR)/input $(COMFY_DIR)/input
	@# data/output -> comfy/output (comfy/output is the parent)
	@rm -rf $(DATA_DIR)/output 2>/dev/null || true
	@mkdir -p $(COMFY_DIR)/output
	@ln -sf ../$(COMFY_DIR)/output $(DATA_DIR)/output
	@# comfy/custom_nodes -> data/custom_nodes
	@rm -rf $(COMFY_DIR)/custom_nodes 2>/dev/null || true
	@ln -sf ../$(DATA_DIR)/custom_nodes $(COMFY_DIR)/custom_nodes
	
	@# Create virtual environment and install dependencies
	@echo "$(GREEN)Creating virtual environment with UV...$(NC)"
	@uv venv --python $(PYTHON_VERSION)
	
	@# Install base dependencies first
	@echo "$(GREEN)Installing base dependencies...$(NC)"
	@uv pip install pyyaml structlog
	
	@# Detect GPU and install appropriate PyTorch
	@echo "$(GREEN)Detecting GPU and installing PyTorch...$(NC)"
	@$(PYTHON) setup/detect_gpu.py --install
	
	@# Install remaining dependencies
	@echo "$(GREEN)Installing ComfyUI dependencies...$(NC)"
	@uv pip install -r $(COMFY_DIR)/requirements.txt
	@uv pip install .
	
	@# Copy extra_model_paths.yaml to ComfyUI
	@cp extra_model_paths.yaml $(COMFY_DIR)/extra_model_paths.yaml
	
	@echo ""
	@echo "$(GREEN)Setup complete!$(NC)"
	@echo "Next steps:"
	@echo "  1. make download-nodes  - Download custom nodes"
	@echo "  2. make download-models - Download AI models"
	@echo "  3. make run             - Start ComfyUI"
	@echo ""
	@echo "$(YELLOW)If you have GPU issues, try:$(NC)"
	@echo "  make run-fp32     - Force 32-bit precision"
	@echo "  make run-lowvram  - Low VRAM mode"
	@echo "  make run-cpu      - CPU only mode"

install: check-uv ## Install/reinstall Python dependencies
	@echo "$(GREEN)Installing dependencies...$(NC)"
	@uv pip install -r $(COMFY_DIR)/requirements.txt
	@uv pip install .
	@echo "$(GREEN)Dependencies installed!$(NC)"

install-pytorch: ## Auto-detect GPU and install correct PyTorch
	@echo "$(GREEN)Installing PyTorch for your GPU...$(NC)"
	@$(PYTHON) setup/detect_gpu.py --install

check-pytorch: ## Check current PyTorch installation and GPU detection
	@$(PYTHON) setup/detect_gpu.py --check

install-pytorch-nightly: ## Install PyTorch nightly (latest CUDA support)
	@echo "$(GREEN)Installing PyTorch nightly...$(NC)"
	@$(PYTHON) setup/detect_gpu.py --install --nightly

install-pytorch-cu130: ## Install PyTorch with CUDA 13.0
	@printf "$(GREEN)Installing PyTorch with CUDA 13.0...$(NC)\n"
	@uv pip install --reinstall torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu130

install-pytorch-cu128: ## Install PyTorch with CUDA 12.8
	@printf "$(GREEN)Installing PyTorch with CUDA 12.8...$(NC)\n"
	@uv pip install --reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

install-pytorch-cu126: ## Install PyTorch with CUDA 12.6
	@printf "$(GREEN)Installing PyTorch with CUDA 12.6...$(NC)\n"
	@uv pip install --reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

install-pytorch-cu124: ## Install PyTorch with CUDA 12.4
	@printf "$(GREEN)Installing PyTorch with CUDA 12.4...$(NC)\n"
	@uv pip install --reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

install-pytorch-cu118: ## Install PyTorch with CUDA 11.8
	@printf "$(GREEN)Installing PyTorch with CUDA 11.8...$(NC)\n"
	@uv pip install --reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

install-pytorch-cpu: ## Install PyTorch CPU-only
	@printf "$(GREEN)Installing PyTorch (CPU only)...$(NC)\n"
	@uv pip install --reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

install-cuda: install ## Install with CUDA support (cupy)
	@echo "$(GREEN)Installing CUDA dependencies...$(NC)"
	@uv pip install ".[cuda]"

sync: check-uv ## Sync dependencies (fast update)
	@uv pip sync

# ============================================================================
# DOWNLOAD MODELS & NODES
# ============================================================================

download-nodes: ## Download/update custom nodes
	@$(PYTHON) setup/download_nodes.py $(DATA_DIR)/custom_nodes setup/nodes.yaml

download-models: check-aria2 ## Download AI models (checkpoints, VAE, etc.)
	@$(PYTHON) setup/download_models.py $(DATA_DIR)/models setup/models.yaml

download-lipsync: check-aria2 ## Download LipSync (LTX-2.3 Dub-It) nodes + models (~50GB, needs HF_TOKEN)
	@$(PYTHON) setup/download_nodes.py $(DATA_DIR)/custom_nodes setup/nodes-lipsync.yaml
	@$(PYTHON) setup/download_models.py $(DATA_DIR)/models setup/models-lipsync.yaml

download-bgreplace: check-aria2 ## Download BG Replace (matte + comp) nodes + models (~41GB, needs HF_TOKEN)
	@$(PYTHON) setup/download_nodes.py $(DATA_DIR)/custom_nodes setup/nodes-bgreplace.yaml
	@$(PYTHON) setup/download_models.py $(DATA_DIR)/models setup/models-bgreplace.yaml

download-all: download-nodes download-models ## Download everything (nodes + models)
	@echo "$(GREEN)All downloads complete!$(NC)"

# ============================================================================
# LIPSYNC (LTX-2.3 Dub-It)
# ============================================================================
# 1. make lipsync-setup   - everything the workflow needs (run once, after 'make setup')
# 2. make run-lipsync     - start ComfyUI with RAM headroom for video (leave it running)
# 3. make lipsync-check   - preflight: GPU, nodes, models, and what the server sees
# 4. make lipsync-test CLIP=~/clip.mp4 PROMPT='... speaking in English saying: "..."'
#
# lipsync-test options: TRIM=5 (seconds to keep, 0 = full clip), PRESET=32gb|24gb|preview, SEED=<n>
# Recorded audio mode: AUDIO=~/voice.wav keeps that recording as the soundtrack and re-animates the lips to it
# Face crop: CROP=1 tracks the face and dubs a crop around it (for wide shots; the output is the crop)
# Remote GPU box: add COMFY_URL=http://<ip>:7860 to check/test; results download to OUT (default ~/Downloads)

LIPSYNC_WORKFLOW := LipSync - LTX-2.3 Dub-It.json
LIPSYNC_NODES := ComfyUI-LTXVideo ComfyUI-KJNodes ComfyUI-VideoHelperSuite
TRIM ?= 5
PRESET ?= 32gb
# Point at another machine to run from here, e.g. COMFY_URL=http://192.168.1.50:7860
COMFY_URL ?= http://127.0.0.1:$(PORT)
# The full .venv is only needed on the GPU machine; elsewhere uv fetches the two packages the script uses
LIPSYNC_PY := $(if $(wildcard $(PYTHON)),$(PYTHON),uv run --no-project --with pyyaml --with structlog python)

lipsync-setup: check-aria2 ## LipSync: update core, download nodes + models (~50GB), install deps, add workflow
	@if [ -z "$$HF_TOKEN" ]; then \
		echo "$(RED)✗ HF_TOKEN is not set.$(NC) The Dub-It LoRA is gated:"; \
		echo "  1. Accept the license at https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-DubIt"; \
		echo "  2. Create a read token at https://huggingface.co/settings/tokens"; \
		echo "  3. export HF_TOKEN=hf_... and run this again"; \
		exit 1; \
	fi
	@echo "$(GREEN)Updating ComfyUI core (LTXV audio/video nodes live there)...$(NC)"
	@cd $(COMFY_DIR) && git pull --ff-only
	@uv pip install -r $(COMFY_DIR)/requirements.txt
	@mkdir -p $(DATA_DIR)/models/{text_encoders,latent_upscale_models,detection} $(DATA_DIR)/input
	@cp extra_model_paths.yaml $(COMFY_DIR)/extra_model_paths.yaml
	@$(MAKE) --no-print-directory download-lipsync
	@echo "$(GREEN)Installing LipSync node dependencies...$(NC)"
	@for node in $(LIPSYNC_NODES); do \
		if [ -f "$(DATA_DIR)/custom_nodes/$$node/requirements.txt" ]; then \
			echo "Installing deps for $$node..."; \
			uv pip install -r "$(DATA_DIR)/custom_nodes/$$node/requirements.txt"; \
		fi \
	done
	@# Show the workflow in ComfyUI's Workflows sidebar
	@mkdir -p $(COMFY_DIR)/user/default/workflows
	@cp "$(LIPSYNC_WORKFLOW)" "$(COMFY_DIR)/user/default/workflows/"
	@# Silent placeholder for Load Recorded Audio: ComfyUI validates it even in text mode
	@$(PYTHON) -c "import wave; f = wave.open('$(DATA_DIR)/input/no_audio.wav', 'wb'); f.setnchannels(1); f.setsampwidth(2); f.setframerate(44100); f.writeframes(bytes(88200)); f.close()"
	@echo ""
	@echo "$(GREEN)LipSync ready!$(NC) Next: make run, then make lipsync-check"

lipsync-check: ## LipSync: preflight check (GPU, nodes, models; server too if running)
	@$(LIPSYNC_PY) setup/lipsync.py --url $(COMFY_URL) check

lipsync-test: ## LipSync: run the workflow on a clip: CLIP=file PROMPT='...' [AUDIO=file CROP=1 TRIM=5 PRESET=32gb SEED=n]
	@if [ -z "$$CLIP" ]; then \
		echo "$(RED)✗ CLIP is required.$(NC) Example:"; \
		echo "  make lipsync-test CLIP=~/clips/actor.mp4 PROMPT='A man at a desk, looking at the camera, speaking in English saying: \"Hello there.\"'"; \
		exit 1; \
	fi
	@$(LIPSYNC_PY) setup/lipsync.py --url $(COMFY_URL) test \
		--clip "$$CLIP" --prompt "$$PROMPT" --seconds $(TRIM) --preset $(PRESET) \
		$(if $(SEED),--seed $(SEED)) $(if $(OUT),--out "$(OUT)") $(if $(AUDIO),--audio "$$AUDIO") $(if $(filter 1 yes true,$(CROP)),--crop)

# ============================================================================
# BG REPLACE (matte + comp)
# ============================================================================
# 1. make bgreplace-setup   - everything both workflows need (run once, after 'make setup')
# 2. make run-bgreplace     - start ComfyUI with RAM headroom for video frames (leave it running)
# 3. make bgreplace-check   - preflight: GPU, nodes, models, and what the server sees
# 4. make bgreplace-test CLIP=~/recording.mp4 BG=~/wood.png
#
# bgreplace-test options: START=0 FRAMES=200 (the chunk; FRAMES=0 = to the end), MODEL=birefnet|ltx,
#   CROP=x,y,width,height (the speaker in a split-screen) or CROP=off (default: the workflow's crop), LTX_SIZE=768
# Remote GPU box: add COMFY_URL=http://<ip>:7860 to check/test; results download to OUT (default ~/Downloads)

BGREPLACE_WORKFLOWS := "BGReplace - Matte.json" "BGReplace - Comp.json"
BGREPLACE_NODES := ComfyUI-LTXVideo ComfyUI-VideoHelperSuite
START ?= 0
FRAMES ?= 200
MODEL ?= birefnet

bgreplace-setup: check-aria2 ## BG Replace: update core, download nodes + models (~41GB), install deps, add workflows
	@if [ -z "$$HF_TOKEN" ]; then \
		echo "$(RED)✗ HF_TOKEN is not set.$(NC) LTX-2.5 and the Alpha-Gen LoRA are gated:"; \
		echo "  1. Accept the licenses at https://huggingface.co/Lightricks/LTX-2.5"; \
		echo "     and https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen"; \
		echo "  2. Create a read token at https://huggingface.co/settings/tokens"; \
		echo "  3. export HF_TOKEN=hf_... and run this again"; \
		exit 1; \
	fi
	@echo "$(GREEN)Updating ComfyUI core (BiRefNet, GLSL and loop nodes live there)...$(NC)"
	@cd $(COMFY_DIR) && git pull --ff-only
	@uv pip install -r $(COMFY_DIR)/requirements.txt
	@mkdir -p $(DATA_DIR)/models/{background_removal,diffusion_models,text_encoders,vae,loras} $(DATA_DIR)/input
	@cp extra_model_paths.yaml $(COMFY_DIR)/extra_model_paths.yaml
	@$(MAKE) --no-print-directory download-bgreplace
	@echo "$(GREEN)Installing BG Replace node dependencies...$(NC)"
	@for node in $(BGREPLACE_NODES); do \
		if [ -f "$(DATA_DIR)/custom_nodes/$$node/requirements.txt" ]; then \
			echo "Installing deps for $$node..."; \
			uv pip install -r "$(DATA_DIR)/custom_nodes/$$node/requirements.txt"; \
		fi \
	done
	@# Show the workflows in ComfyUI's Workflows sidebar
	@mkdir -p $(COMFY_DIR)/user/default/workflows
	@cp $(BGREPLACE_WORKFLOWS) "$(COMFY_DIR)/user/default/workflows/"
	@echo ""
	@echo "$(GREEN)BG Replace ready!$(NC) Next: make run-bgreplace, then make bgreplace-check"

bgreplace-check: ## BG Replace: preflight check (GPU, nodes, models; server too if running)
	@$(LIPSYNC_PY) setup/bgreplace.py --url $(COMFY_URL) check

bgreplace-test: ## BG Replace: matte + comp a chunk: CLIP=file BG=image [START=0 FRAMES=200 CROP=x,y,w,h|off MODEL=birefnet|ltx]
	@if [ -z "$$CLIP" ] || [ -z "$$BG" ]; then \
		echo "$(RED)✗ CLIP and BG are required.$(NC) Example:"; \
		echo "  make bgreplace-test CLIP=~/clips/podcast.mp4 BG=~/clips/wood_wall.png CROP=0,0,960,1080"; \
		exit 1; \
	fi
	@$(LIPSYNC_PY) setup/bgreplace.py --url $(COMFY_URL) test \
		--clip "$$CLIP" --bg "$$BG" --start $(START) --frames $(FRAMES) --model $(MODEL) \
		$(if $(CROP),--crop $(CROP)) $(if $(LTX_SIZE),--ltx-size $(LTX_SIZE)) $(if $(OUT),--out "$(OUT)")

# ============================================================================
# ADD MODELS & NODES
# ============================================================================

add-model: ## Add a model to download list (interactive)
	@$(PYTHON) setup/add_model.py

add-node: ## Add a custom node to download list (interactive)
	@$(PYTHON) setup/add_node.py

list-models: ## List all models in download config
	@echo "$(GREEN)Models in setup/models.yaml:$(NC)"
	@$(PYTHON) -c "import yaml; config=yaml.safe_load(open('setup/models.yaml')); [print(f'  {folder}/{m[\"name\"]}') for folder, models in config.items() for m in models if isinstance(m, dict)]"

list-nodes: ## List all custom nodes in download config
	@echo "$(GREEN)Custom nodes in setup/nodes.yaml:$(NC)"
	@$(PYTHON) -c "import yaml; config=yaml.safe_load(open('setup/nodes.yaml')); [print(f'  [{cat}] {url.split(\"/\")[-1]}') for cat, urls in config.items() for url in urls if isinstance(urls, list)]"

# ============================================================================
# RUNNING COMFYUI
# ============================================================================

run: ## Start ComfyUI (GPU, auto-detect)
	@echo "$(GREEN)Starting ComfyUI on port $(PORT)...$(NC)"
	@cd $(COMFY_DIR) && ../.venv/bin/python main.py \
		--listen 0.0.0.0 \
		--port $(PORT) \
		--extra-model-paths-config extra_model_paths.yaml

run-cpu: ## Start ComfyUI (CPU only)
	@echo "$(GREEN)Starting ComfyUI on CPU...$(NC)"
	@cd $(COMFY_DIR) && ../.venv/bin/python main.py \
		--listen 0.0.0.0 \
		--port $(PORT) \
		--cpu \
		--extra-model-paths-config extra_model_paths.yaml

run-fp32: ## Start ComfyUI with FP32 (fixes vGPU/compatibility issues)
	@echo "$(GREEN)Starting ComfyUI with FP32 precision...$(NC)"
	@echo "$(YELLOW)Using 32-bit precision for better GPU compatibility$(NC)"
	@cd $(COMFY_DIR) && ../.venv/bin/python main.py \
		--listen 0.0.0.0 \
		--port $(PORT) \
		--force-fp32 \
		--extra-model-paths-config extra_model_paths.yaml

run-lowvram: ## Start ComfyUI with low VRAM mode
	@echo "$(GREEN)Starting ComfyUI in low VRAM mode...$(NC)"
	@cd $(COMFY_DIR) && ../.venv/bin/python main.py \
		--listen 0.0.0.0 \
		--port $(PORT) \
		--lowvram \
		--extra-model-paths-config extra_model_paths.yaml

run-lipsync: ## Start ComfyUI for LipSync: cache keeps 16GB RAM free for video frames (default is ~10%)
	@echo "$(GREEN)Starting ComfyUI for LipSync on port $(PORT)...$(NC)"
	@cd $(COMFY_DIR) && ../.venv/bin/python main.py \
		--listen 0.0.0.0 \
		--port $(PORT) \
		--cache-ram 16 \
		--extra-model-paths-config extra_model_paths.yaml

run-bgreplace: ## Start ComfyUI for BG Replace: cache keeps 16GB RAM free for video frames (default is ~10%)
	@echo "$(GREEN)Starting ComfyUI for BG Replace on port $(PORT)...$(NC)"
	@cd $(COMFY_DIR) && ../.venv/bin/python main.py \
		--listen 0.0.0.0 \
		--port $(PORT) \
		--cache-ram 16 \
		--extra-model-paths-config extra_model_paths.yaml

run-lowvram-fp32: ## Start with low VRAM + FP32 (safest for problematic GPUs)
	@echo "$(GREEN)Starting ComfyUI in low VRAM + FP32 mode...$(NC)"
	@echo "$(YELLOW)Safest mode for GPUs with compatibility issues$(NC)"
	@cd $(COMFY_DIR) && ../.venv/bin/python main.py \
		--listen 0.0.0.0 \
		--port $(PORT) \
		--lowvram \
		--force-fp32 \
		--disable-cuda-malloc \
		--extra-model-paths-config extra_model_paths.yaml

run-highvram: ## Start ComfyUI with high VRAM mode (faster)
	@echo "$(GREEN)Starting ComfyUI in high VRAM mode...$(NC)"
	@cd $(COMFY_DIR) && ../.venv/bin/python main.py \
		--listen 0.0.0.0 \
		--port $(PORT) \
		--highvram \
		--extra-model-paths-config extra_model_paths.yaml

run-debug: ## Start ComfyUI with debug options
	@echo "$(GREEN)Starting ComfyUI in debug mode...$(NC)"
	@cd $(COMFY_DIR) && CUDA_LAUNCH_BLOCKING=1 ../.venv/bin/python main.py \
		--listen 0.0.0.0 \
		--port $(PORT) \
		--force-fp32 \
		--verbose \
		--extra-model-paths-config extra_model_paths.yaml

# ============================================================================
# MAINTENANCE
# ============================================================================

fix-links: ## Fix/recreate symlinks for input, output, custom_nodes
	@echo "$(GREEN)Fixing folder symlinks...$(NC)"
	@# comfy/input -> data/input (data/input is the parent)
	@rm -rf $(COMFY_DIR)/input 2>/dev/null || true
	@ln -sf ../$(DATA_DIR)/input $(COMFY_DIR)/input
	@echo "  ✓ $(COMFY_DIR)/input -> $(DATA_DIR)/input"
	@# data/output -> comfy/output (comfy/output is the parent)
	@rm -rf $(DATA_DIR)/output 2>/dev/null || true
	@mkdir -p $(COMFY_DIR)/output
	@ln -sf ../$(COMFY_DIR)/output $(DATA_DIR)/output
	@echo "  ✓ $(DATA_DIR)/output -> $(COMFY_DIR)/output"
	@# comfy/custom_nodes -> data/custom_nodes
	@rm -rf $(COMFY_DIR)/custom_nodes 2>/dev/null || true
	@ln -sf ../$(DATA_DIR)/custom_nodes $(COMFY_DIR)/custom_nodes
	@echo "  ✓ $(COMFY_DIR)/custom_nodes -> $(DATA_DIR)/custom_nodes"
	@echo "$(GREEN)Symlinks fixed!$(NC)"

update: ## Update ComfyUI and custom nodes
	@echo "$(GREEN)Updating ComfyUI...$(NC)"
	@cd $(COMFY_DIR) && git pull --ff-only
	
	@echo "$(GREEN)Updating custom nodes...$(NC)"
	@$(PYTHON) setup/download_nodes.py $(DATA_DIR)/custom_nodes
	
	@echo "$(GREEN)Updating dependencies...$(NC)"
	@uv pip install -r $(COMFY_DIR)/requirements.txt
	@uv pip install .
	
	@echo "$(GREEN)Update complete!$(NC)"

update-nodes: ## Update only custom nodes
	@echo "$(GREEN)Updating custom nodes...$(NC)"
	@$(PYTHON) setup/download_nodes.py $(DATA_DIR)/custom_nodes

install-node-deps: ## Install dependencies for all custom nodes
	@echo "$(GREEN)Installing custom node dependencies...$(NC)"
	@for dir in $(DATA_DIR)/custom_nodes/*/; do \
		if [ -f "$$dir/requirements.txt" ]; then \
			echo "Installing deps for $$(basename $$dir)..."; \
			uv pip install -r "$$dir/requirements.txt" || true; \
		fi \
	done
	@echo "$(GREEN)Custom node dependencies installed!$(NC)"

clean: ## Clean cache and temporary files
	@echo "$(YELLOW)Cleaning cache files...$(NC)"
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@rm -rf .pytest_cache .ruff_cache 2>/dev/null || true
	@echo "$(GREEN)Clean complete!$(NC)"

reset: ## Full reset (remove venv and ComfyUI, keep data)
	@echo "$(RED)This will remove the virtual environment and ComfyUI installation.$(NC)"
	@echo "$(YELLOW)Your models and outputs in $(DATA_DIR)/ will be preserved.$(NC)"
	@read -p "Are you sure? [y/N] " confirm && [ "$$confirm" = "y" ] || exit 1
	@rm -rf .venv $(COMFY_DIR)
	@echo "$(GREEN)Reset complete. Run 'make setup' to reinstall.$(NC)"

# ============================================================================
# INFO & DEBUGGING
# ============================================================================

info: ## Show environment information
	@echo "$(GREEN)Environment Information$(NC)"
	@echo "========================"
	@echo "Python: $$(uv run python --version 2>/dev/null || echo 'Not installed')"
	@echo "UV: $$(uv --version 2>/dev/null || echo 'Not installed')"
	@echo "ComfyUI: $(COMFY_DIR)"
	@echo "Data: $(DATA_DIR)"
	@echo "Port: $(PORT)"
	@echo ""
	@echo "Directories:"
	@echo "  Models: $(DATA_DIR)/models/"
	@echo "  Custom Nodes: $(DATA_DIR)/custom_nodes/"
	@echo "  Output: $(DATA_DIR)/output/"
	@echo "  Input: $(DATA_DIR)/input/"

gpu-info: ## Show GPU information
	@echo "$(GREEN)GPU Information$(NC)"
	@uv run python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'Device count: {torch.cuda.device_count()}'); [print(f'  {i}: {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else None" 2>/dev/null || echo "PyTorch not installed or no GPU available"
