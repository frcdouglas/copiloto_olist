"""Quick diagnostic utility to verify PostgreSQL connectivity and Medallion tables."""

from __future__ import annotations

import psycopg

from src.config.settings import get_settings


def _list_databases(dsn: str) -> list[str]:
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT datname FROM pg_database "
            "WHERE datistemplate = false ORDER BY datname;"
        )
        return [row[0] for row in cur.fetchall()]


def check_postgres() -> None:
    """Verify PostgreSQL connectivity and list databases, schemas, tables, and row counts."""
    settings = get_settings()
    admin_dsn = settings.postgres_dsn.rsplit("/", 1)[0] + "/postgres"

    dbs = _list_databases(admin_dsn)
    print(f"Available databases on {settings.postgres_host}:{settings.postgres_port}: {', '.join(dbs)}")

    if settings.postgres_db not in dbs:
        print(f"WARNING: Configured POSTGRES_DB='{settings.postgres_db}' does not exist yet.")
        return

    with psycopg.connect(settings.postgres_dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT version(), current_database();")
        version, current_db = cur.fetchone()
        print(f"Connected to PostgreSQL: {version}")
        print(f"Current database: {current_db}")

        cur.execute(
            """
            SELECT table_schema, table_name
            FROM information_schema.tables
            WHERE table_type = 'BASE TABLE'
              AND table_schema NOT IN ('pg_catalog', 'information_schema')
            ORDER BY
                CASE table_schema
                    WHEN 'bronze' THEN 1
                    WHEN 'silver' THEN 2
                    WHEN 'gold' THEN 3
                    ELSE 4
                END,
                table_schema,
                table_name;
            """
        )
        tables = cur.fetchall()

        if not tables:
            print("Tables in current database: (none found)")
            return

        print("Tables in current database:")
        for schema_name, table_name in tables:
            cur.execute(f'SELECT COUNT(*) FROM "{schema_name}"."{table_name}";')
            count = cur.fetchone()[0]
            print(f"  - {schema_name}.{table_name}: {count:,} rows")


if __name__ == "__main__":
    check_postgres()
