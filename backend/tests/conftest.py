import pytest


@pytest.fixture(autouse=True)
def configured_test_officer_credentials(monkeypatch):
    monkeypatch.setenv("DEMO_OFFICER_USERNAME", "test-officer")
    monkeypatch.setenv("DEMO_OFFICER_PASSWORD", "Officer-Tests-Password-21!")
    monkeypatch.setenv("DEMO_SUPERVISOR_USERNAME", "test-supervisor")
    monkeypatch.setenv("DEMO_SUPERVISOR_PASSWORD", "Supervisor-Tests-Password-21!")
