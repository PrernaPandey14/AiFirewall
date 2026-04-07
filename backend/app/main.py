from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import router
from backend.app.core.state import app_state
from services.common.database import Base
from services.common.profanity import hydrate_profanity_cache, seed_profanity_terms


@asynccontextmanager
async def lifespan(app: FastAPI):
    await app_state.start()
    async with app_state.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await seed_profanity_terms(app_state.sessionmaker)
    await hydrate_profanity_cache(app_state.sessionmaker)
    yield
    await app_state.stop()


app = FastAPI(title="AI Firewall Gateway", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost",
        "http://127.0.0.1",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)
