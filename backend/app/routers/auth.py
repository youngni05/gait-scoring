from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import User
from app.security import verify_password, create_access_token
from app.deps import get_current_user
from app.browser_session import HEADER, START, end_browser_session, start_browser_session


router = APIRouter(
    prefix="/auth",
    tags=["Auth"],
)


@router.post("/login")
def login(
    request: Request,
    response: Response,
    form: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    user = db.scalar(
        select(User).where(User.login_id == form.username)
    )

    if user is None or not verify_password(
        form.password, user.password_hash
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    response.headers["Cache-Control"] = "no-store"
    if request.headers.get(HEADER) == START:
        start_browser_session(db, request, response, user)
        return {"id": str(user.id), "login_id": user.login_id}

    return {
        "access_token": create_access_token(user.id),
        "token_type": "bearer",
    }


@router.get("/me")
def get_me(
    response: Response,
    current_user: User = Depends(get_current_user),
):
    response.headers["Cache-Control"] = "no-store"
    return {
        "id": str(current_user.id),
        "login_id": current_user.login_id,
    }


@router.post("/logout", status_code=204)
def logout(request: Request, db: Session = Depends(get_db)):
    account = request.headers.get(HEADER)
    if not account or account == START:
        raise HTTPException(status_code=403, detail="Missing browser session account")
    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    if not end_browser_session(db, request, response, account):
        raise HTTPException(status_code=401, detail="Browser session account changed")
    return response
