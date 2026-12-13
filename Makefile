PY ?= python
TEST_START ?= 2026-01-01
TRAIN_START ?= 2022-01-01
TRAIN_END ?= 2024-06-01
CE_MODELS = ce:ce_base ce:ce_base_reply_only ce:ce_small
BASELINES = random length earliest upvotes_posthoc features_lr tfidf_lr
REWRITE_MODELS = length features_lr tfidf_lr $(CE_MODELS) llm:qwen3-4b

.DEFAULT_GOAL := help
.PHONY: help setup test lint format data ids pdf crawl crawl-train pools train baselines eval-ce eval-llm ensemble rewrites report app all clean-results

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup:  ## Install the package with all extras (editable)
	$(PY) -m pip install -e ".[ml,app,viz,dev]"

test:  ## Run unit tests
	$(PY) -m pytest

lint:  ## Lint and check formatting
	$(PY) -m ruff check src tests app && $(PY) -m ruff format --check src tests app

format:  ## Auto-format and fix lint issues
	$(PY) -m ruff format src tests app && $(PY) -m ruff check --fix src tests app

# ----------------------------------------------------------------------------- data
crawl:  ## Crawl r/changemyview posts >= TEST_START via the Reddit API (needs .env)
	$(PY) -m deltacoach.data.crawl list --sources new,search-delta,top-year
	$(PY) -m deltacoach.data.crawl threads --after $(TEST_START)
	$(PY) -m deltacoach.data.crawl parse

crawl-train:  ## Crawl Δ-flaired training posts [TRAIN_START, TRAIN_END) (Arctic Shift ids + Reddit API threads)
	$(PY) -m deltacoach.data.crawl list-arctic --tag train --flair "Delta(s) from OP" --after $(TRAIN_START) --before $(TRAIN_END) --resume
	$(PY) -m deltacoach.data.crawl threads --tag train --flair Delta --min-comments 10 --after $(TRAIN_START) --before $(TRAIN_END)
	$(PY) -m deltacoach.data.crawl parse --tag train
	$(PY) -m deltacoach.data.train_pairs --after $(TRAIN_START) --before $(TRAIN_END)

pools:  ## Build 1+9 ranking pools from crawled posts
	$(PY) -m deltacoach.data.pools --after $(TEST_START)

data: crawl crawl-train pools  ## Full data pipeline

ids:  ## Export the dataset ids (no text) to data_ids/
	$(PY) -m deltacoach.data.export_ids

# ---------------------------------------------------------------------------- train
train:  ## Train the three cross-encoders (GPU)
	$(PY) -m deltacoach.models.train_cross_encoder --run-name ce_base --model microsoft/deberta-v3-base --batch-pairs 8 --grad-accum 2 --epochs 2
	$(PY) -m deltacoach.models.train_cross_encoder --run-name ce_base_reply_only --model microsoft/deberta-v3-base --batch-pairs 8 --grad-accum 2 --epochs 2 --no-post
	$(PY) -m deltacoach.models.train_cross_encoder --run-name ce_small --model microsoft/deberta-v3-small --batch-pairs 16 --epochs 2

# ----------------------------------------------------------------------------- eval
baselines:  ## Evaluate non-neural baselines
	$(PY) -m deltacoach.eval.evaluate --models $(BASELINES)

eval-ce:  ## Evaluate cross-encoders
	$(PY) -m deltacoach.eval.evaluate --models $(CE_MODELS)

eval-llm:  ## Evaluate the zero-shot LLM judge on all test sets (GPU, ~45 min)
	$(PY) -m deltacoach.eval.evaluate --models llm:qwen3-4b

ensemble:  ## Fuse DeBERTa-base and LLM scores (weights fit on val; needs eval-ce, eval-llm, rewrites)
	$(PY) -m deltacoach.eval.ensemble --models ce_ce_base llm_qwen3-4b

rewrites:  ## Build the controlled-edit test set and score it
	$(PY) -m deltacoach.data.rewrites build
	$(PY) -m deltacoach.data.rewrites llm
	$(PY) -m deltacoach.data.rewrites eval --models $(REWRITE_MODELS)

report:  ## Summary tables + figures
	$(PY) -m deltacoach.eval.evaluate --report
	$(PY) -m deltacoach.eval.figures
	$(PY) -m deltacoach.eval.analysis --model ce_ce_base

all: data train baselines eval-ce eval-llm rewrites ensemble report  ## Everything, end to end

pdf:  ## Render docs/report.md to docs/report.pdf (needs pandoc + xelatex)
	cd docs && pandoc report.md -o report.pdf --pdf-engine=xelatex -V geometry:margin=2cm -V mainfont="Liberation Serif" -V sansfont="Liberation Sans" -V monofont="Liberation Mono" -V fontfamily=fontspec -V fontsize=10pt -V colorlinks=true

app:  ## Launch the Gradio demo
	$(PY) app/app.py

clean-results:  ## Delete generated predictions/metrics (keeps data and checkpoints)
	rm -rf results/predictions results/metrics
