import time
import uuid
import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy.orm import Session
from app.core.database import SessionLocal
from app.models.span import Span

logger = logging.getLogger(__name__)


@contextmanager
def trace_span_isolated(
    trace_id: uuid.UUID,
    span_name: str,
    span_type: str,
    model_name: Optional[str] = None
):
    start_time = time.perf_counter()

    log_db: Session = SessionLocal()
    span_id = None

    try:
        db_span = Span(
            trace_id=trace_id,
            name=span_name,
            type=span_type,
            model=model_name,
            status="running",
            started_at=datetime.now(timezone.utc)
        )
        log_db.add(db_span)
        log_db.commit()
        span_id = db_span.id
    except Exception as err:
        logger.error(f"Failed to initialize trace span: {err}")
    finally:
        log_db.close()

    span_data = {
        "input": None,
        "output": None,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost_usd": 0.0
    }

    try:
        yield span_data
        status = "success"
    except Exception as e:
        status = "error"
        span_data["output"] = {"error": str(e)}
        raise e
    finally:
        if span_id:
            log_db = SessionLocal()
            try:
                db_span = log_db.get(Span, span_id)
                if db_span:
                    db_span.status = status
                    db_span.input = span_data["input"]
                    db_span.output = span_data["output"]
                    db_span.prompt_tokens = span_data["prompt_tokens"]
                    db_span.completion_tokens = span_data["completion_tokens"]
                    db_span.total_tokens = span_data["prompt_tokens"] + span_data["completion_tokens"]
                    db_span.cost_usd = span_data["cost_usd"]
                    db_span.ended_at = datetime.now(timezone.utc)
                    db_span.duration_ms = int((time.perf_counter() - start_time) * 1000)
                    log_db.commit()
            except Exception as update_err:
                logger.error(f"Failed to finalize trace span: {update_err}")
            finally:
                log_db.close()
