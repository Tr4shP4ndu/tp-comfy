# ComfyUI workspace. The logic lives in comfyctl.py; workflows live in workflows/<name>/.
# Per-machine settings go in .env (see .env.example).

-include .env
PORT ?= 7860
# uv's installer puts it here, and a non-interactive ssh shell (make up) doesn't add it to PATH
PATH := $(HOME)/.local/bin:$(PATH)
export

CTL := uv run --quiet --script comfyctl.py

.PHONY: help setup install run update check up down logs

help: ## Show the commands
	@echo "Usage: make <command> [W=<workflow>]    workflows: $(notdir $(wildcard workflows/*))"
	@echo ""
	@grep -hE '^[a-z]+:.*## ' Makefile | awk 'BEGIN {FS = ":.*## "}; {printf "  \033[32m%-9s\033[0m %s\n", $$1, $$2}'

# --- On the GPU machine -----------------------------------------------------

setup: ## ComfyUI + PyTorch for this GPU, data/ and the Workflows sidebar (TORCH=cu130 forces CUDA 13)
	@$(CTL) setup

install: ## A workflow's nodes and models from its deps.yaml: W=lipsync (no W = all)
	@$(CTL) install $(W)

run: ## Start ComfyUI on the network (ARGS=--lowvram etc. go to ComfyUI)
	@$(CTL) run -- $(ARGS)

update: ## Pull ComfyUI and the installed custom nodes, reinstall their deps
	@$(CTL) update

# --- From anywhere: on the GPU machine, or another computer with GPU_HOST/COMFY_URL in .env

check: ## GPU and ComfyUI; W=lipsync also checks that workflow's nodes and models
	@$(CTL) check $(W)

up: ## Start ComfyUI in the background (tmux) and open it in the browser
	@$(CTL) up

down: ## Stop the background ComfyUI
	@$(CTL) down

logs: ## Show the background ComfyUI's console (Ctrl-b d to detach)
	@$(CTL) logs
