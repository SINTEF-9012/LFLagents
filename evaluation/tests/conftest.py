"""Shared test setup: load .env and make src/ importable for all unit tests."""

from lfl_eval import env

env.setup()
