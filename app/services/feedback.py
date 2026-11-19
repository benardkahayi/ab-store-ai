"""Store customer ratings of assistant answers."""

import logging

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
