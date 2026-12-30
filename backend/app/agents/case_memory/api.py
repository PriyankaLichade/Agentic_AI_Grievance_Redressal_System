"""FastAPI router. The host app MUST supply real authentication."""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .contracts import CaseQuery


class SearchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    original_text: str = Field(min_length=1, max_length=4000)
    english_text: str = Field(default="", max_length=4000)
    category_id: str | None = Field(default=None, max_length=20)
    taluka: str = Field(default="", max_length=80)
    locality: str = Field(default="", max_length=120)
    safety_flags: list[str] = Field(default_factory=list, max_length=20)


def create_router(memory, get_principal, get_policy):
    router = APIRouter(prefix="/memory", tags=["case-memory"])

    @router.post("/search")
    def search(body: SearchBody, principal=Depends(get_principal), policy=Depends(get_policy)):
        data = body.model_dump()
        data["safety_flags"] = tuple(data["safety_flags"])
        try:
            return memory.search(CaseQuery(**data), policy, principal)
        except PermissionError:
            raise HTTPException(403, "Not allowed")
        except ValueError:
            raise HTTPException(422, "Invalid complaint")

    return router
