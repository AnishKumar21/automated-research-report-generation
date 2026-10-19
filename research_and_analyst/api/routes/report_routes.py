import secrets

from fastapi import APIRouter, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.orm import Session

from research_and_analyst.database.db_config import (
    SessionLocal,
    User,
    hash_password,
    verify_password,
)
from research_and_analyst.api.services.report_service import ReportService


router = APIRouter()

# In-memory sessions: suitable for local development only.
# Sessions are cleared whenever the server restarts.
SESSIONS = {}


# ------------------ DATABASE HELPERS ------------------ #

def get_db():
    """Create and safely close a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ------------------ AUTH HELPERS ------------------ #

def create_session(username: str) -> str:
    """Create a random session ID for an authenticated user."""
    session_id = secrets.token_urlsafe(32)
    SESSIONS[session_id] = username
    return session_id


def get_logged_in_user(request: Request):
    """Return the authenticated username or None."""
    session_id = request.cookies.get("session_id")

    if not session_id:
        return None

    return SESSIONS.get(session_id)


def login_redirect():
    """Redirect unauthenticated users to the login page."""
    return RedirectResponse(url="/", status_code=303)


# ------------------ LOGIN ROUTE ------------------ #

@router.get("/", response_class=HTMLResponse)
async def show_login(request: Request):
    """Display the login page."""
    if get_logged_in_user(request):
        return RedirectResponse(url="/dashboard", status_code=303)

    return request.app.templates.TemplateResponse(
        "login.html",
        {"request": request},
    )


@router.post("/login", response_class=HTMLResponse)
async def login(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
):
    """Authenticate a user and redirect to the dashboard."""
    username = username.strip()
    db = SessionLocal()

    try:
        user = (
            db.query(User)
            .filter(User.username == username)
            .first()
        )

        if user is None or not verify_password(password, user.password):
            return request.app.templates.TemplateResponse(
                "login.html",
                {
                    "request": request,
                    "error": "Invalid username or password.",
                },
                status_code=401,
            )

        session_id = create_session(user.username)

        response = RedirectResponse(
            url="/dashboard",
            status_code=303,
        )
        response.set_cookie(
            key="session_id",
            value=session_id,
            httponly=True,
            samesite="lax",
            secure=False,  # Set True when using HTTPS in production.
            max_age=60 * 60 * 8,
        )

        return response

    finally:
        db.close()


# ------------------ SIGNUP ROUTES ------------------ #

@router.get("/signup", response_class=HTMLResponse)
async def show_signup(request: Request):
    """Display the signup page."""
    if get_logged_in_user(request):
        return RedirectResponse(url="/dashboard", status_code=303)

    return request.app.templates.TemplateResponse(
        "signup.html",
        {"request": request},
    )


@router.post("/signup", response_class=HTMLResponse)
async def signup(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
):
    """Create a new account and log the user in."""
    username = username.strip()

    if not username or not password:
        return request.app.templates.TemplateResponse(
            "signup.html",
            {
                "request": request,
                "error": "Username and password are required.",
            },
            status_code=400,
        )

    db = SessionLocal()

    try:
        existing_user = (
            db.query(User)
            .filter(User.username == username)
            .first()
        )

        if existing_user:
            return request.app.templates.TemplateResponse(
                "signup.html",
                {
                    "request": request,
                    "error": "Username already exists. Please log in.",
                },
                status_code=400,
            )

        hashed_pw = hash_password(password)

        new_user = User(
            username=username,
            password=hashed_pw,
        )

        db.add(new_user)
        db.commit()
        db.refresh(new_user)

        # Automatically log in after successful signup.
        session_id = create_session(new_user.username)

        response = RedirectResponse(
            url="/dashboard",
            status_code=303,
        )
        response.set_cookie(
            key="session_id",
            value=session_id,
            httponly=True,
            samesite="lax",
            secure=False,  # Set True when using HTTPS in production.
            max_age=60 * 60 * 8,
        )

        return response

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


# ------------------ LOGOUT ROUTE ------------------ #

@router.post("/logout")
async def logout(request: Request):
    """Clear the current login session."""
    session_id = request.cookies.get("session_id")

    if session_id:
        SESSIONS.pop(session_id, None)

    response = RedirectResponse(url="/", status_code=303)
    response.delete_cookie("session_id")
    return response


# ------------------ DASHBOARD ROUTE ------------------ #

@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    """Display the dashboard to authenticated users."""
    username = get_logged_in_user(request)

    if not username:
        return login_redirect()

    return request.app.templates.TemplateResponse(
        "dashboard.html",
        {
            "request": request,
            "user": username,
        },
    )


# ------------------ REPORT GENERATION ------------------ #

@router.post("/generate_report", response_class=HTMLResponse)
async def generate_report(
    request: Request,
    topic: str = Form(...),
):
    """Start report generation for the logged-in user."""
    username = get_logged_in_user(request)

    if not username:
        return login_redirect()

    topic = topic.strip()

    if not topic:
        return request.app.templates.TemplateResponse(
            "dashboard.html",
            {
                "request": request,
                "user": username,
                "error": "Please enter a research topic.",
            },
            status_code=400,
        )

    service = ReportService()
    result = service.start_report_generation(topic, 3)
    thread_id = result["thread_id"]

    return request.app.templates.TemplateResponse(
        "report_progress.html",
        {
            "request": request,
            "topic": topic,
            "feedback": "",
            "thread_id": thread_id,
            "user": username,
        },
    )


# ------------------ HUMAN FEEDBACK ------------------ #

@router.post("/submit_feedback", response_class=HTMLResponse)
async def submit_feedback(
    request: Request,
    topic: str = Form(...),
    feedback: str = Form(...),
    thread_id: str = Form(...),
):
    """Submit feedback for a report-generation workflow."""
    username = get_logged_in_user(request)

    if not username:
        return login_redirect()

    service = ReportService()
    service.submit_feedback(thread_id, feedback)

    result = service.get_report_status(thread_id) or {}

    return request.app.templates.TemplateResponse(
        "report_progress.html",
        {
            "request": request,
            "topic": topic,
            "feedback": feedback,
            "doc_path": result.get("docx_path"),
            "pdf_path": result.get("pdf_path"),
            "thread_id": thread_id,
            "user": username,
        },
    )


# ------------------ REPORT DOWNLOAD ------------------ #

@router.get("/download/{file_name}")
async def download_report(
    request: Request,
    file_name: str,
):
    """Download a generated report for authenticated users."""
    username = get_logged_in_user(request)

    if not username:
        return login_redirect()

    # Avoid path traversal attempts in file names.
    if (
        "/" in file_name
        or "\\" in file_name
        or file_name in {".", ".."}
    ):
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="Invalid file name")

    service = ReportService()
    file_response = service.download_file(file_name)

    if file_response:
        return file_response

    from fastapi import HTTPException
    raise HTTPException(status_code=404, detail="Report file not found")
