"""Prints feature-related tables available in the public PostgreSQL schema."""

from app.database import postgres_connection


QUERY = """
SELECT table_name
FROM information_schema.tables
WHERE table_schema = 'public'
  AND (
      table_name ILIKE '%user_features%'
      OR table_name ILIKE '%post_features%'
      OR table_name ILIKE '%similarity%'
      OR table_name ILIKE '%features%'
  )
ORDER BY table_name;
"""


def main() -> None:
    conn = postgres_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(QUERY)
            rows = cur.fetchall()
    finally:
        conn.close()

    print("Найденные таблицы:")
    for row in rows:
        print(row[0])


if __name__ == "__main__":
    main()
