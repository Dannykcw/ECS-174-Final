# ECS 174 artwork restoration.
#
# Every target runs locally against ./.venv, on the machine that holds the
# datasets. Paths are relative to this file, so the targets work from any
# clone, under any user, wherever the repo lives. Override variables on the
# command line, e.g. make damage RECIPE=heavy.

BIN           := .venv/bin
PY            := $(BIN)/python
DATA          ?= data
RECIPE        ?= medium
# Set RECIPES to sample a severity per patch, e.g. RECIPES=light,medium,heavy.
# Overrides RECIPE. Each patch records the one it drew, so evaluation can group
# by damage level instead of assuming a single one.
RECIPES       ?=
PATCHES       ?= 4
CROP          ?= 256
SEED          ?= 42
# Linux + CUDA pins by default; override on another platform, e.g.
# make venv REQUIREMENTS=requirements.txt
REQUIREMENTS  ?= requirements-linux.txt
LIMIT         ?= 0
NGA_LIMIT     ?= 200
WIKIART_LIMIT ?= 800
ROOTS         ?= nga=$(DATA)/raw/nga wikiart=$(DATA)/raw/wikiart kaggle=$(DATA)/raw/kaggle
# split_data.py refuses to overwrite fixed evaluation splits; pass
# SPLIT_FLAGS=--force deliberately when the sources have changed.
SPLIT_FLAGS   ?=
DAMAGE_FLAGS  ?=
# Files this half of the project owns; lint and typecheck stay scoped to them
# so a teammate's work in progress never fails our checks.
OWNED         := src/augmentation.py src/dataset.py scripts/make_damaged.py tests

.PHONY: help venv check format lint lint-all typecheck typecheck-all test \
        gpu data nga wikiart kaggle splits damage sample clean distclean

help: ## list the targets
	@grep -hE '^[a-z][a-z-]*:.*##' $(MAKEFILE_LIST) | sed -E 's/:[^#]*## /\t/' | expand -t24

venv: ## create .venv and install dependencies
	@if command -v uv >/dev/null 2>&1; then \
		uv venv .venv && uv pip install -r $(REQUIREMENTS); \
	else \
		python3 -m venv .venv && $(PY) -m pip install -q --upgrade pip && \
		$(PY) -m pip install -r $(REQUIREMENTS); \
	fi
	@$(PY) -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

check: lint typecheck test ## everything that must pass before committing

format: ## reformat the files we own
	$(BIN)/ruff format $(OWNED)

lint: ## ruff over the files we own
	$(BIN)/ruff check $(OWNED)

lint-all: ## ruff over the whole repo, teammates' files included
	$(BIN)/ruff check src scripts tests

typecheck: ## mypy over the files we own
	$(BIN)/mypy $(OWNED)

typecheck-all: ## mypy over the whole repo
	$(BIN)/mypy src scripts

test: ## run the test suite
	$(BIN)/pytest tests -q

gpu: ## report what torch sees
	@$(PY) -c "import torch; d=torch.cuda.is_available(); \
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', d); \
print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory // 2**20, 'MiB') if d else None"

data: nga wikiart splits ## download the open sources and build the splits

nga: ## download NGA open-access paintings
	$(PY) scripts/download_nga.py --output $(DATA)/raw/nga --cache $(DATA)/cache/nga --limit $(NGA_LIMIT)

wikiart: ## stream a WikiArt subset from Hugging Face
	$(PY) scripts/download_wikiart.py --output $(DATA)/raw/wikiart --limit $(WIKIART_LIMIT)

kaggle: ## download the damaged/undamaged Kaggle set (needs ~/.kaggle/kaggle.json)
	# download_kaggle.py shells out to the kaggle CLI, which lives in the venv.
	PATH="$(CURDIR)/.venv/bin:$$PATH" $(PY) scripts/download_kaggle.py --output $(DATA)/raw/kaggle

# Kaggle and a verified pairs CSV join the splits only once they exist on disk.
KAGGLE_ARGS = $(if $(wildcard $(DATA)/raw/kaggle),--kaggle $(DATA)/raw/kaggle) \
              $(if $(wildcard $(DATA)/kaggle_pairs.csv),--kaggle-pairs $(DATA)/kaggle_pairs.csv)

splits: ## build painting-level train/val/test manifests
	$(PY) scripts/split_data.py --nga $(DATA)/raw/nga --wikiart $(DATA)/raw/wikiart \
		$(KAGGLE_ARGS) --output $(DATA)/splits $(SPLIT_FLAGS)

damage: ## generate the damaged/clean/mask corpus
	$(PY) scripts/make_damaged.py --manifest $(DATA)/splits/all.csv --roots $(ROOTS) \
		--output $(DATA)/damaged --recipe $(RECIPE) $(if $(RECIPES),--recipes $(RECIPES)) \
		--patches-per-image $(PATCHES) --crop-size $(CROP) --seed $(SEED) \
		--limit $(LIMIT) $(DAMAGE_FLAGS)

sample: ## regenerate a 6-image sample for eyeballing
	$(PY) scripts/make_damaged.py --manifest $(DATA)/splits/all.csv --roots $(ROOTS) \
		--output $(DATA)/sample --recipe $(RECIPE) --patches-per-image 2 --limit 6 --force

clean: ## drop caches and half-written files
	find . -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
	find $(DATA) -name '*.part' -delete 2>/dev/null || true
	rm -rf .ruff_cache .mypy_cache .pytest_cache

distclean: clean ## also remove the virtualenv
	rm -rf .venv
