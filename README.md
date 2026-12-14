# LLMOps Assignment 3: Deploying and Operating an LLM Service

This assignment builds on PromptOps and ModelOps by turning a lightweight Hugging Face model into a small, testable inference service.

## Objective

You will practice the operational lifecycle:

```text
Model -> Inference Application -> API -> Testing -> Container -> Health/Metrics
```

The goal is an understandable local service, not a production-scale platform. The instructor-selected model is configured as `sshleifer/tiny-gpt2` in `src/config.py`.

## Setup

Use Python 3.11, matching the version used by CI and the Docker image. The pinned
PyTorch version is not available for your Python 3.14 environment.
On macOS with Homebrew, install it first with `brew install python@3.11`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
make install
```

## Test-Driven Workflow

The starter repository contains real tests and incomplete functions marked `# TODO: STUDENT IMPLEMENT`. Run the tests first; they should fail meaningfully before the TODOs are completed.

```bash
make test
```

For each failure, find the related TODO, ask GitHub Copilot for help, implement and review the change, and run the tests again. Model tests use fakes so ordinary unit tests do not download or execute the Hugging Face model.

## Commands

```bash
make install
make test
make lint
make check
make run
make build
```

Run `make check` and `make build` before submitting. The Docker image can be started with:

```bash
docker run -p 8000:8000 llmops-assignment-3
```

## Local API Checks

With `make run` running in another terminal:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"The database connection is failing."}'
curl http://localhost:8000/metrics
```

## Assignment Tasks

Complete the TODOs in configuration, model loading and inference, service validation, FastAPI endpoints, request handling, and metrics. Load the model once at application lifetime rather than once per request. Keep model logic in `src/model.py`, application behavior in `src/service.py`, and HTTP concerns in `src/api.py`.

## Operational Analysis

1. **Why load the model once?** Loading is expensive in time and memory. Reusing the cached model avoids repeating initialization for every request, though the first prediction can still have a cold-start delay.
2. **Why have a health endpoint?** It gives operators and container orchestrators a quick way to check whether the service is responding. This demo's endpoint reports that the API is up; a production readiness check should also verify that required model resources are available.
3. **What should happen when inference fails?** The service should return an appropriate error without exposing internal details, log enough information to diagnose the failure, and record it in metrics. Invalid input should be rejected as a client error; inference failures should be server errors.
4. **Why separate application logic from the API layer?** Keeping validation and inference orchestration in the service layer makes them independently testable and reusable. The API layer can focus on HTTP requests, responses, and status codes.
5. **What production metrics matter?** Track request volume, error rate, and latency percentiles, along with input/output token counts, generation throughput, resource use, and cost. This demo tracks only request count and average latency in memory.
6. **What are this service's limitations?** It uses a tiny demonstration model and simple synchronous generation. Metrics are in-memory and reset on restart, and the service lacks production features such as authentication, rate limiting, durable monitoring, batching, and autoscaling.

## Copilot Policy

GitHub Copilot may help with FastAPI, Pydantic, mocking, error handling, Docker, debugging, and Ruff. You remain responsible for understanding, reviewing, and testing the generated code.
