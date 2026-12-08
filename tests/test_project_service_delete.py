import uuid

import pytest
from sqlalchemy import text

from app.core.database import SessionLocal
from app.core.unit_of_work import UnitOfWork
from app.models.user import User
from app.services.project.project_service import ProjectService


@pytest.fixture
def db_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def test_user(db_session):
    user = User(
        username=f"project_del_user_{uuid.uuid4().hex[:8]}",
        email=f"project_del_{uuid.uuid4().hex[:8]}@example.com",
        hashed_password="hashedpassword123",
        is_active=True,
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    yield user
    db_session.delete(user)
    db_session.commit()


def _create_project(db, user_id, name):
    project_id = uuid.uuid4()
    db.execute(
        text(
            "INSERT INTO projects (id, owner_user_id, name, status, settings) "
            "VALUES (:id, :owner, :name, 'active', '{}'::jsonb)"
        ),
        {"id": project_id, "owner": user_id, "name": name},
    )
    db.commit()
    return project_id


def test_hard_delete_project_persists_and_writes_audit_log(db_session, test_user):
    """Hard delete xoá hẳn row projects, audit log phải được ghi trước khi xoá."""
    project_name = f"del_test_{uuid.uuid4().hex[:8]}"
    project_id = _create_project(db_session, test_user.id, project_name)

    with UnitOfWork(db_session) as uow:
        service = ProjectService(repository=uow.projects, uow=uow)
        assert service.delete(id=project_id, user_id=test_user.id, hard=True) is True

    db_session.expire_all()
    remaining = db_session.execute(
        text("SELECT count(*) FROM projects WHERE id = :id"), {"id": project_id}
    ).scalar()
    assert remaining == 0

    audit = db_session.execute(
        text(
            "SELECT status, project_id, context->>'name' FROM audit_logs "
            "WHERE action = 'project.delete' AND context->>'name' = :name"
        ),
        {"name": project_name},
    ).fetchone()
    assert audit is not None
    assert audit[0] == "success"
    assert audit[1] is None
    assert audit[2] == project_name


def test_soft_delete_project_keeps_row_and_audit_project_link(db_session, test_user):
    project_name = f"del_test_{uuid.uuid4().hex[:8]}"
    project_id = _create_project(db_session, test_user.id, project_name)

    with UnitOfWork(db_session) as uow:
        service = ProjectService(repository=uow.projects, uow=uow)
        assert service.delete(id=project_id, user_id=test_user.id, hard=False) is True

    db_session.expire_all()
    row = db_session.execute(
        text("SELECT is_deleted FROM projects WHERE id = :id"), {"id": project_id}
    ).fetchone()
    assert row is not None
    assert row[0] is True

    audit = db_session.execute(
        text(
            "SELECT status, project_id FROM audit_logs "
            "WHERE action = 'project.delete' AND context->>'name' = :name"
        ),
        {"name": project_name},
    ).fetchone()
    assert audit is not None
    assert audit[0] == "success"
    assert audit[1] == project_id
