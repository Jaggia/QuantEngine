import logging

import pytest
from unittest.mock import patch

from src.utils.logging_config import setup_logging


class TestSetupLogging:
    def setup_method(self):
        self._saved_level = logging.root.level

    def teardown_method(self):
        logging.root.setLevel(self._saved_level)

    def test_adds_handler(self):
        with patch.object(logging.root, "handlers", []):
            assert len(logging.root.handlers) == 0
            setup_logging()
            assert len(logging.root.handlers) >= 1

    def test_idempotent(self):
        fresh_handlers: list = []
        with patch.object(logging.root, "handlers", fresh_handlers):
            setup_logging()
            n = len(fresh_handlers)
            setup_logging()
            assert len(fresh_handlers) == n

    def test_custom_level_applied(self):
        setup_logging(logging.DEBUG)
        assert logging.root.level == logging.DEBUG
