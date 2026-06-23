from typing import List, Optional
from psycopg2.extensions import connection
from psycopg2.extras import DictCursor

from .models import User, Post, Feed

def get_user(conn: connection, user_id: int) -> Optional[User]:
    """
    Загружает одного пользователя из базы данных по его Id.
    Возвращает объект User, если пользователь найден.
    Если пользователь с таким id отсутствует — возвращает None.
    """
    query ="""
        SELECT *
        FROM "user" 
        WHERE id = %s
    """


    with conn.cursor(cursor_factory=DictCursor) as cur:
        cur.execute(query, (user_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return User(**row)

def get_post(conn: connection, post_id: int) -> Optional[Post]:
    """
    Загружает один пост из базы данных по его Id.
    Возвращает объект Post, если пост найден.
    Если пост с таким id отсутствует — возвращает None.
    """
    query = """
        SELECT *
        FROM "post" 
        WHERE id = %s
    """

    with conn.cursor(cursor_factory=DictCursor) as cur:
        cur.execute(query, (post_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return Post(**row)


def get_feed(
    conn: connection, user_id: int = None, post_id: int = None, limit: int = 10
) -> List[Feed]:
    """
    Получает список действий пользователей с постами, включая данные о пользователях и постах.

    - Необходимо указать хотя бы один фильтр: user_id или post_id.
    - Возвращает не более `limit` записей.
    - Действия сортируются по времени: от самых свежих к более старым.
    - Используется для получения последних активностей пользователя или взаимодействий с постом.
    """
    if user_id is None and post_id is None:
        raise ValueError("Необходимо указать хотя бы user_id или post_id")

    result = []
    with conn.cursor(cursor_factory=DictCursor) as cur:
        if user_id is not None:
            # Запрос для фильтрации по пользователю (user_id)
            query_by_user = """
                   SELECT 
                       fa.action,
                       fa.post_id,
                       fa.time as action_time,
                       fa.user_id,
                       u.id as user_table_id,
                       u.age,
                       u.city,
                       u.country,
                       u.exp_group,
                       u.gender,
                       u.os,
                       u.source,
                       p.id as post_table_id,
                       p.text,
                       p.topic
                   FROM feed_action fa
                   JOIN "user" u ON fa.user_id = u.id
                   JOIN "post" p ON fa.post_id = p.id
                   WHERE fa.user_id = %s
                   ORDER BY fa.time DESC
                   LIMIT %s
                   """
            cur.execute(query_by_user, (user_id, limit))
        elif post_id is not None:
            query_by_post = """
                               SELECT 
                                   fa.action,
                                   fa.post_id,
                                   fa.time as action_time,
                                   fa.user_id,
                                   u.id as user_table_id,
                                   u.age,
                                   u.city,
                                   u.country,
                                   u.exp_group,
                                   u.gender,
                                   u.os,
                                   u.source,
                                   p.id as post_table_id,
                                   p.text,
                                   p.topic
                               FROM feed_action fa
                               JOIN "user" u ON fa.user_id = u.id
                               JOIN "post" p ON fa.post_id = p.id
                               WHERE fa.post_id = %s
                               ORDER BY fa.time DESC
                               LIMIT %s
                               """
            cur.execute(query_by_post, (post_id, limit))
        rows = cur.fetchall() # возвращаем список строк ( строки в виде словарей )
    for row in rows:
        user = User(
            id=row['user_table_id'],  # Из таблицы user
            age=row['age'],
            city=row['city'],
            country=row['country'],
            exp_group=row['exp_group'],
            gender=row['gender'],
            os=row['os'],
            source=row['source']
        )
        post = Post(
            id=row['post_table_id'],
            text=row['text'],
            topic=row['topic']
        )

        feed = Feed(
            action=row['action'],
            user_id=row['user_id'],
            post_id=row['post_id'],
            time=row['action_time'],
            user=user,
            post=post
        )
        result.append(feed)

    return result


def get_recommended_feed(conn: connection, id: int, limit: int) -> List[Post]:
    """
    Возвращает список top-N постов с наибольшим числом лайков.

    Это базовая реализация рекомендательной системы (baseline),
    которая не учитывает индивидуальные предпочтения, а показывает
    одинаковые популярные посты всем пользователям.

    Параметры:
        conn (connection): подключение к базе данных.
        id (int): ID пользователя (в этой версии не используется,
                  но оставлен для совместимости с будущей логикой).
        limit (int): количество постов в выдаче.

    Возвращает:
        List[Post]: список объектов Post, отсортированных по убыванию популярности.
    """
    query = """
        SELECT p.id,p.text,p.topic, COUNT(fa.action) as likes_count
        FROM post p
        JOIN feed_action fa ON p.id = fa.post_id AND fa.action = 'like'
        GROUP BY p.id, p.text, p.topic
        ORDER BY likes_count DESC
        LIMIT %s 
    """
    result = []
    with conn.cursor(cursor_factory=DictCursor) as cur:
        cur.execute(query, (limit,))
        rows = cur.fetchall()
        for row in rows:
            post = Post(
                id=row['id'],
                text=row['text'],
                topic=row['topic']
            )
            result.append(post)
        return result