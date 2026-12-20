.PHONY: install lock style quality test slow_test evaluate

# make sure to test the local checkout in scripts and not the pre-installed one (don't use quotes!)
export PYTHONPATH = src

check_dirs := src tests
VENV_DIR ?= env/openr1
PYTHON ?= 3.14
WHEEL_CACHE_DIR ?= /data/horse/ws/chou-env/wheels

install:
	UV_PROJECT_ENVIRONMENT=$(VENV_DIR) uv sync --locked --no-extra flash-attn --python $(PYTHON)
	if ls $(WHEEL_CACHE_DIR)/flash_attn-2.8.3.post2-*.whl >/dev/null 2>&1; then \
		uv pip install --python $(VENV_DIR)/bin/python --no-deps --no-build-isolation --find-links $(WHEEL_CACHE_DIR) flash-attn==2.8.3.post2; \
	else \
		UV_PROJECT_ENVIRONMENT=$(VENV_DIR) uv sync --locked --extra flash-attn --python $(PYTHON); \
	fi

lock:
	uv lock

style:
	ruff format --line-length 119 --target-version py310 $(check_dirs)
	isort $(check_dirs)

quality:
	ruff check --line-length 119 --target-version py310 $(check_dirs)
	isort --check-only $(check_dirs)
	flake8 --max-line-length 119 $(check_dirs)

test:
	pytest -sv --ignore=tests/slow/ tests/

slow_test:
	pytest -sv -vv tests/slow/

# Evaluation

evaluate:
	$(eval PARALLEL_ARGS := $(if $(PARALLEL),$(shell \
		if [ "$(PARALLEL)" = "data" ]; then \
			echo "data_parallel_size=$(NUM_GPUS)"; \
		elif [ "$(PARALLEL)" = "tensor" ]; then \
			echo "tensor_parallel_size=$(NUM_GPUS)"; \
		fi \
	),))
	$(if $(filter tensor,$(PARALLEL)),export VLLM_WORKER_MULTIPROC_METHOD=spawn &&,) \
	MODEL_ARGS="pretrained=$(MODEL),dtype=bfloat16,$(PARALLEL_ARGS),max_model_length=32768,gpu_memory_utilization=0.8,generation_parameters={max_new_tokens:32768,temperature:0.6,top_p:0.95}" && \
	if [ "$(TASK)" = "lcb" ]; then \
		lighteval vllm $$MODEL_ARGS "extended|lcb:codegeneration|0|0" \
			--use-chat-template \
			--output-dir data/evals/$(MODEL); \
	else \
		lighteval vllm $$MODEL_ARGS "lighteval|$(TASK)|0|0" \
			--use-chat-template \
			--output-dir data/evals/$(MODEL); \
	fi
