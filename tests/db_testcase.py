"""Shared base class for tests that use the PostgreSQL test database.

- Skips (with a clear message) when the test database is not running.
- Applies Alembic migrations, so tests use the real production schema.
- Wraps every test in a transaction that is rolled back afterwards, so the
  test database stays empty. Code under test may call session.commit():
  that only releases a savepoint inside the outer transaction.
"""

import os
import unittest
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


class DatabaseTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        url = os.getenv("TEST_DATABASE_URL", "").strip()
        if not url:
            raise unittest.SkipTest("TEST_DATABASE_URL not set")
        cls.engine = create_engine(url)
        try:
            cls.engine.connect().close()
        except OperationalError:
            raise unittest.SkipTest("Test database not reachable; run `docker compose up -d`")

        from alembic import command
        from alembic.config import Config

        config = Config(str(ROOT / "alembic.ini"))
        config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
        command.upgrade(config, "head")

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()
        super().tearDownClass()

    def setUp(self):
        super().setUp()
        self.connection = self.engine.connect()
        self.transaction = self.connection.begin()
        self.session = Session(
            bind=self.connection,
            join_transaction_mode="create_savepoint",
            expire_on_commit=False,
        )

    def tearDown(self):
        self.session.close()
        self.transaction.rollback()
        self.connection.close()
        super().tearDown()
