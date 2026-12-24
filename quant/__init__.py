"""Forecasts, season simulator and decision engine. See DESIGN.md. Needs numpy and friends, unlike the fhockey service."""


def load_tests(loader, tests, pattern):
    """`python3 -m unittest` runs under the service's bare Python: leave quant's own tests to its environment
    (.venv/bin/python -m quant.tests_skaters, ...)."""
    return loader.suiteClass()
