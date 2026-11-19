from logging.config import fileConfig

from sqlalchemy import engine_from_config
from sqlalchemy import pool

from alembic import context

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
# This line sets up loggers basically.
if config.config_file_name is not None:
    # Keep loggers created before migrations (e.g. the API's error logger) enabled.
    fileConfig(config.config_file_name, disable_existing_loggers=False)

from app.db.database import get_database_url  # noqa: E402
from app.db.models import Base  # noqa: E402

# Tables Alembic compares against when autogenerating migrations.
target_metadata = Base.metadata

from app.rag.chat_store import CHECKPOINT_TABLES  # noqa: E402


def include_name(name, type_, parent_names):
    """Never touch chat-memory tables: they belong to langgraph-checkpoint-postgres.

    Without this, autogenerate would see them as unknown and emit DROP TABLE,
    deleting every stored conversation.
    """
    if type_ == "table":
        return name not in CHECKPOINT_TABLES
    return True


# Use DATABASE_URL from .env unless a caller (e.g. tests) set a URL explicitly.
if not config.get_main_option("sqlalchemy.url"):
    # "%" must be escaped because Alembic config values support interpolation.
    config.set_main_option("sqlalchemy.url", get_database_url().replace("%", "%%"))

# other values from the config, defined by the needs of env.py,
# can be acquired:
# my_important_option = config.get_main_option("my_important_option")
# ... etc.


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well.  By skipping the Engine creation
    we don't even need a DBAPI to be available.

    Calls to context.execute() here emit the given string to the
    script output.

    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        include_name=include_name,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode.

    In this scenario we need to create an Engine
    and associate a connection with the context.

    """
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            include_name=include_name,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
