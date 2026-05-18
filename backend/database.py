import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg2://raguser:ragpass@localhost:5432/whcc_rag")

engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=5, max_overflow=10)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def init_db():
    from . import models  # noqa: F401
    Base.metadata.create_all(bind=engine)

    # 创建默认用户（无鉴权阶段用作兜底）
    session = SessionLocal()
    try:
        if not session.query(models.User).filter(models.User.username == "default").first():
            session.add(models.User(username="default", password_hash="", role="user"))
            session.commit()
    finally:
        session.close()
