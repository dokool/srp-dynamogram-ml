from datetime import UTC, datetime

from backend.database.base import Base
from sqlalchemy import Column, DateTime, Integer, String, Text


class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True, autoincrement=True)
    model = Column(String, nullable=False)
    probabilities = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.now(UTC))

class Feedback(Base):
    __tablename__ = "feedback"
    id = Column(Integer, primary_key=True, autoincrement=True)
    prediction_id = Column(Integer, nullable=False)
    like = Column(Integer, nullable=False)
    comment = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.now(UTC))
