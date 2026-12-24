# ============================================================
#  RAG Document Intelligence — developer shortcuts
# ============================================================
PYTHON ?= python
PORT_API ?= 8000
PORT_UI ?= 8501

.PHONY: help install ingest api ui test eval notebook docker-up docker-down docker-logs clean

help:  ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## install runtime + dev dependencies
	$(PYTHON) -m pip install torch --index-url https://download.pytorch.org/whl/cpu
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt

ingest:  ## (re)build the vector index from data/sample_docs
	$(PYTHON) src/ingest.py --docs data/sample_docs --save data/vector_store

api:  ## run the FastAPI backend on port 8000
	$(PYTHON) -m uvicorn api.main:app --host 0.0.0.0 --port $(PORT_API) --reload

ui:  ## run the Streamlit UI on port 8501
	API_URL=http://localhost:$(PORT_API) $(PYTHON) -m streamlit run app/streamlit_app.py \
		--server.port $(PORT_UI) --server.address 0.0.0.0

test:  ## run the test suite
	$(PYTHON) -m pytest -v

eval:  ## run the benchmark (with the chunk-size comparison)
	$(PYTHON) evaluation/evaluate.py --k 5 --threshold 0.3 --compare-chunks 700

notebook:  ## rebuild and execute the walkthrough notebook
	$(PYTHON) scripts/build_notebook.py
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/rag_walkthrough.ipynb

docker-up:  ## build and start api + ui + mongo
	docker compose up --build -d

docker-down:  ## stop the stack
	docker compose down

docker-logs:  ## tail the stack logs
	docker compose logs -f --tail=100

clean:  ## remove caches and the persisted index (keeps sample docs)
	rm -rf .pytest_cache **/__pycache__ */__pycache__ data/vector_store/* data/history.db
