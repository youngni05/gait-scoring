from datetime import datetime, timedelta, timezone
from hashlib import sha256
import hmac
from secrets import token_urlsafe

from fastapi import Request, Response
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import JWT_SECRET_KEY
from app.models import BrowserSession, User


COOKIE = "__Host-happywalk-session"
HEADER = "X-HappyWalk-Session"
START = "web"
LIFETIME = timedelta(days=30)


def _cookie_hash(request: Request) -> str | None:
    token = request.cookies.get(COOKIE, "")
    return sha256(token.encode()).hexdigest() if len(token) == 43 else None


def _credential_stamp(user: User) -> str:
    data = ("happywalk-browser-session:" + user.password_hash).encode()
    return hmac.digest(JWT_SECRET_KEY.encode(), data, "sha256").hex()


def start_browser_session(db: Session, request: Request, response: Response, user: User) -> None:
    now = datetime.now(timezone.utc)
    db.execute(delete(BrowserSession).where(BrowserSession.expires_at <= now))
    previous = _cookie_hash(request)
    if previous is not None:
        db.execute(delete(BrowserSession).where(BrowserSession.token_hash == previous))
    token = token_urlsafe(32)
    db.add(BrowserSession(
        token_hash=sha256(token.encode()).hexdigest(),
        user_id=user.id,
        credential_stamp=_credential_stamp(user),
        expires_at=now + LIFETIME,
    ))
    db.commit()
    response.set_cookie(COOKIE, token, max_age=int(LIFETIME.total_seconds()),
                        secure=True, httponly=True, samesite="strict")


def browser_user(db: Session, request: Request, account: str) -> User | None:
    token_hash = _cookie_hash(request)
    if token_hash is None:
        return None
    row = db.execute(
        select(User, BrowserSession.credential_stamp)
        .join(BrowserSession, BrowserSession.user_id == User.id)
        .where(BrowserSession.token_hash == token_hash,
               BrowserSession.expires_at > datetime.now(timezone.utc))
    ).one_or_none()
    if row is None:
        return None
    user, stamp = row
    if (account != START and account != str(user.id)) or not hmac.compare_digest(stamp, _credential_stamp(user)):
        return None
    return user


def end_browser_session(db: Session, request: Request, response: Response, account: str) -> bool:
    token_hash = _cookie_hash(request)
    if token_hash is not None:
        session = db.get(BrowserSession, token_hash)
        if session is not None:
            if str(session.user_id) != account:
                return False
            db.execute(delete(BrowserSession).where(BrowserSession.token_hash == token_hash))
            db.commit()
    response.delete_cookie(COOKIE, secure=True, httponly=True, samesite="strict")
    return True
