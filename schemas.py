from enum import Enum
from typing import Any

from pydantic import BaseModel


class JobStatus(str, Enum):
    pending = "pending"
    processing = "processing"
    done = "done"
    error = "error"


class SingleRequest(BaseModel):
    text: str


class BatchRequest(BaseModel):
    texts: list[str]


class JobResponse(BaseModel):
    job_id: str
    status: JobStatus


class ResultResponse(BaseModel):
    job_id: str
    status: JobStatus
    result: Any = None
    error: str | None = None
