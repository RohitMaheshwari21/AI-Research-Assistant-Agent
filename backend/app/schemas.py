from typing import Literal

from pydantic import BaseModel, Field


class TaskRequest(BaseModel):
    task: str = Field(min_length=3, max_length=4000)
    mode: Literal["auto", "answer", "search", "summarize", "compare", "literature_review"] = "auto"


class Paper(BaseModel):
    paper_id: str
    title: str
    authors: list[str] = []
    year: int | None = None
    abstract: str = ""
    arxiv_id: str | None = None
    url: str | None = None
    pdf_url: str | None = None


class UploadResult(BaseModel):
    filename: str
    title: str
    pages: int
    chunks_added: int
    paper_id: str


class PaperImportRequest(BaseModel):
    paper_id: str = Field(min_length=3, max_length=160)
    title: str = Field(min_length=1, max_length=500)
    pdf_url: str = Field(min_length=8, max_length=2000)
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    arxiv_id: str | None = None
