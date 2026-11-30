.PHONY: help build run stop clean shell test logs

IMAGE := propensity-score-workshop
COMPOSE := docker compose

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

build: ## Build the workshop Docker image
	docker build -t $(IMAGE) .

run: ## Start JupyterLab (tokenless) on http://localhost:8888
	$(COMPOSE) up -d
	@echo ""
	@echo "JupyterLab is starting at http://localhost:8888"
	@echo "Stop it with: make stop"

stop: ## Stop and remove the running container
	$(COMPOSE) down

clean: ## Remove container, volumes, and the built image
	-$(COMPOSE) down -v --remove-orphans
	-docker rmi $(IMAGE)
	-docker image prune -f
	@echo "Cleaned containers, volumes, and images."

shell: ## Open an interactive bash shell inside the container
	$(COMPOSE) run --rm jupyter bash

test: ## Run the unit test suite inside the container
	$(COMPOSE) run --rm jupyter pytest tests/ -v

logs: ## Follow container logs
	$(COMPOSE) logs -f
