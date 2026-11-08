from fastapi import APIRouter
from app.api.v1 import health, auth, user, documents, collections, search, chat, agent, jobs

api_router = APIRouter()

# v1 routes
api_router.include_router(health.router, prefix="/health", tags=["health"])

api_router.include_router(auth.router, prefix="/auth", tags=["Authentication"])

api_router.include_router(user.router, prefix="/users", tags=["Users"])

api_router.include_router(documents.router, prefix="/documents", tags=["Documents"])

api_router.include_router(
    collections.router, prefix="/collections", tags=["Collections"]
)

api_router.include_router(search.router, prefix="/search", tags=["Search"])

api_router.include_router(chat.router, prefix="/chat", tags=["Chat"])

api_router.include_router(agent.router, prefix="/agent", tags=["Agent"])

api_router.include_router(jobs.router, prefix='/jobs', tags=["Jobs"])