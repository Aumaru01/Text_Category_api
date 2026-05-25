from typing import Any

from pydantic import BaseModel


class SingleRequest(BaseModel):
    text: str


class BatchRequest(BaseModel):
    texts: list[str]


class PredictResponse(BaseModel):
    result: Any
