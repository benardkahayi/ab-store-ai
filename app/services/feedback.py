"""Store customer ratings of assistant answers."""

import logging
from datetime import timedelta

from sqlalchemy import func, or_, update
from sqlalchemy.orm import Session

from app.db.models import Feedback

logger = logging.getLogger("ab_store.feedback")


def create_feedback(
    session: Session,
    *,
    session_id: str,
    helpful: bool,
    comment: str | None,
    question: str | None,
    answer: str | None,
    language: str,
) -> Feedback:
    """Save one rating and commit.

    question/answer are supplied by the website, so treat them as
    unverified when analysing feedback.
    """
    feedback = Feedback(
        session_id=session_id,
        helpful=helpful,
        comment=comment,
        question=question,
        answer=answer,
        language=language,
    )
    session.add(feedback)
    session.commit()
    logger.info("Feedback %s saved (helpful=%s)", feedback.id, helpful)
    return feedback


def redact_old_feedback(session: Session, days: int) -> int:
    """Remove chat text (question/answer) from feedback older than `days`; keep the rating.

    Chats are deleted after the retention period, so the copies stored with
    feedback must go too. Returns the number of rows redacted.
    """
    result = session.execute(
        update(Feedback)
        .where(
            Feedback.created_at < func.now() - timedelta(days=days),
            or_(Feedback.question.is_not(None), Feedback.answer.is_not(None)),
        )
        .values(question=None, answer=None)
    )
    session.commit()
    return result.rowcount
