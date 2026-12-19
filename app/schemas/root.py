"""Root endpoint response schema."""

from pydantic import BaseModel


class RootResponse(BaseModel):
    name: str
    api_prefix: str
    docs_url: str | None
