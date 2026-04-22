import json

from backend.database.models import Feedback, Prediction
from sqlalchemy.orm import Session


class PredictionRepo:
    @staticmethod
    def create(db: Session, model: str, probabilities: list[float]) -> Prediction:
        pred = Prediction(model=model, probabilities=json.dumps(probabilities))
        db.add(pred)
        db.commit()
        db.refresh(pred)
        return pred

    @staticmethod
    def exists(db: Session, pred_id: int) -> bool:
        return db.query(Prediction.id).filter(Prediction.id == pred_id).first() is not None

    @staticmethod
    def count(db: Session) -> int:
        return db.query(Prediction).count()

class FeedbackRepo:
    @staticmethod
    def create(db: Session, prediction_id: int, like: int, comment: str | None) -> Feedback:
        fb = Feedback(prediction_id=prediction_id, like=like, comment=comment)
        db.add(fb)
        db.commit()
        return fb

    @staticmethod
    def count(db: Session) -> int:
        return db.query(Feedback).count()

    @staticmethod
    def exists(db: Session, pred_id: int) -> bool:
        return db.query(Feedback.id).filter(Feedback.prediction_id == pred_id).first() is not None

    @staticmethod
    def delete(db: Session, prediction_id: int) -> bool:
        fb = db.query(Feedback).filter(Feedback.prediction_id == prediction_id).first()
        if fb:
            db.delete(fb)
            db.commit()
            return True
        return False
