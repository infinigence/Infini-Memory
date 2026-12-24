"""Opt-in integration tests for Infini Memory."""


def pytest_addoption(parser):
    group = parser.getgroup("mem-flow")
    group.addoption("--mem-flow-real-llm", action="store_true", help="Use a live LLM")
    group.addoption("--mem-flow-real-s3", action="store_true", help="Use live S3 storage")
    group.addoption("--mem-flow-real-demo", action="store_true", help="Run live demo tests")
    group.addoption("--mem-flow-demo-config", help="Path to the demo configuration")
