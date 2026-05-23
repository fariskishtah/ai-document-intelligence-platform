from __future__ import annotations

from app.auth import authenticate_user, create_user, verify_password
from app.database import Base, get_engine, get_session_factory, reset_database_caches
from app.language_utils import detect_language, normalize_arabic, normalize_for_retrieval


def test_auth_helpers_create_and_authenticate_user(tmp_path) -> None:
    database_url = f"sqlite:///{tmp_path / 'auth.db'}"
    reset_database_caches()
    engine = get_engine(database_url)
    Base.metadata.create_all(bind=engine)
    session = get_session_factory(database_url)()
    try:
        user = create_user(session, "analyst", "secret", role="user")
        assert user.id
        assert verify_password("secret", user.password_hash)
        assert not verify_password("wrong", user.password_hash)
        assert authenticate_user(session, "analyst", "secret") is not None
        assert authenticate_user(session, "analyst", "wrong") is None
    finally:
        session.close()


def test_arabic_normalization_and_language_detection() -> None:
    text = "إدارة الـمستندات باللغة العربية و English"
    normalized = normalize_arabic(text)
    assert "ادارة" in normalized
    assert "ـ" not in normalized
    assert detect_language("ما هي سياسة الاسترداد؟") == "arabic"
    assert detect_language("What is the refund policy?") == "english"
    assert detect_language(text) == "mixed"
    assert normalize_for_retrieval("أين سياسة الإسترداد؟") == "اين سياسة الاسترداد؟"

