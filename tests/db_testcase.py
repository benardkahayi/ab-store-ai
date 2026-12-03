"""Shared base class for tests that use the business database.

- By default uses a throwaway SQLite file with the same tables the app creates
  at startup (app.db.database.init_database), like production on Railway.
- With TEST_DATABASE_URL set (e.g. the PostgreSQL in docker-compose.yml), runs
  against that instead and applies the Alembic migrations; skips with a clear
  message if it is not reachable.
- Wraps every test in a transaction that is rolled back afterwards, so the
  test database stays empty. Code under test may call session.commit():
  that only releases a savepoint inside the outer transaction.
"""

import os
import tempfile
import unittest
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, event
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _sqlite_test_engine(path: Path):
    """SQLite engine whose savepoints work, so each test can be rolled back.

    Python's sqlite3 module manages transactions itself and breaks SAVEPOINT;
    this hands that job to SQLAlchemy (recipe from the SQLAlchemy SQLite docs).
    """
    engine = create_engine(f"sqlite:///{path}")

    @event.listens_for(engine, "connect")
    def _connect(dbapi_connection, _record):
        dbapi_connection.isolation_level = None
        dbapi_connection.execute("PRAGMA foreign_keys=ON")

    @event.listens_for(engine, "begin")
    def _begin(connection):
        connection.exec_driver_sql("BEGIN")

    return engine


class DatabaseTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        url = os.getenv("TEST_DATABASE_URL", "").strip()
        if not url:
            cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
            cls.engine = _sqlite_test_engine(Path(cls._tmp.name) / "business_test.db")
            from app.db.models import Base

            Base.metadata.create_all(cls.engine)
            return
        cls._tmp = None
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
        if cls._tmp is not None:
            cls._tmp.cleanup()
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
