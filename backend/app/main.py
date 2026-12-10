from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import sqlalchemy
from app.config import settings
from app.graph import agent_graph
from app.llm import LLMClient
from app.llm import llm_client as _default_llm_client
from app.tools.datasource import (
    SnowflakeDataSource,
    PostgresDataSource,
    _assert_readonly_sql,
)
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR.parent / "outputs"
UPLOAD_DIR = DATA_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Autonomous Data Analyst Agent — Backend Core",
    version="0.3.0",
)
app.mount("/files", StaticFiles(directory=str(OUTPUTS_DIR)), name="files")


# State store — Postgres-backed when APP_STATE_DATABASE_URL is set,
# otherwise falls back to in-memory dicts (single-worker / dev mode).


def _make_state_engine() -> sqlalchemy.Engine | None:
    url = settings.app_state_database_url
    if not url:
        return None
    engine = sqlalchemy.create_engine(url, pool_pre_ping=True)
    with engine.begin() as conn:
        conn.execute(sqlalchemy.text("""
            CREATE TABLE IF NOT EXISTS app_datasets (
                id TEXT PRIMARY KEY,
                data JSONB NOT NULL
            )
        """))
        conn.execute(sqlalchemy.text("""
            CREATE TABLE IF NOT EXISTS app_analyses (
                id TEXT PRIMARY KEY,
                data JSONB NOT NULL
            )
        """))
    return engine


_STATE_ENGINE = _make_state_engine()


class _PgStore:
    """Thin dict-like wrapper backed by a Postgres JSONB table.
    Survives restarts and works across multiple worker processes.
    """

    def __init__(self, engine: sqlalchemy.Engine, table: str) -> None:
        self._engine = engine
        self._table = table

    def _decode(self, val: Any) -> dict:
        return val if isinstance(val, dict) else json.loads(val)

    def get(self, key: str, default=None):
        with self._engine.connect() as conn:
            row = conn.execute(
                sqlalchemy.text(f"SELECT data FROM {self._table} WHERE id = :id"),
                {"id": key},
            ).fetchone()
        return self._decode(row[0]) if row else default

    def __setitem__(self, key: str, value: dict) -> None:
        with self._engine.begin() as conn:
            conn.execute(
                sqlalchemy.text(f"""
                    INSERT INTO {self._table} (id, data) VALUES (:id, :val::jsonb)
                    ON CONFLICT (id) DO UPDATE SET data = EXCLUDED.data
                """),
                {"id": key, "val": json.dumps(value)},
            )

    def __delitem__(self, key: str) -> None:
        with self._engine.begin() as conn:
            conn.execute(
                sqlalchemy.text(f"DELETE FROM {self._table} WHERE id = :id"),
                {"id": key},
            )

    def __contains__(self, key: str) -> bool:
        return self.get(key) is not None

    def values(self):
        with self._engine.connect() as conn:
            rows = conn.execute(
                sqlalchemy.text(f"SELECT data FROM {self._table}")
            ).fetchall()
        for row in rows:
            yield self._decode(row[0])


if _STATE_ENGINE:
    DATASETS: Any = _PgStore(_STATE_ENGINE, "app_datasets")
    ANALYSES: Any = _PgStore(_STATE_ENGINE, "app_analyses")
else:
    DATASETS: dict[str, dict[str, Any]] = {}
    ANALYSES: dict[str, dict[str, Any]] = {}


class AnalyzeRequest(BaseModel):
    question: str
    dataset_id: str
    dataset_name: Optional[str] = None
    table: Optional[str] = None
    extra_sources: list[dict] = []  # [{"dataset_id": str, "table_name": str}]
    llm_provider: str = "anthropic"
    llm_api_key: Optional[str] = None
    llm_model: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    anthropic_model: Optional[str] = None


class ConnectDatabaseRequest(BaseModel):
    # common
    name: str
    db_type: str = "postgres"  # "postgres" | "snowflake"
    database: str
    user: str
    password: str
    table: Optional[str] = None
    query: Optional[str] = None
    db_schema: str = "public"
    # postgres-only
    host: Optional[str] = None
    port: int = 5432
    # snowflake-only
    account: Optional[str] = None
    warehouse: Optional[str] = None
    role: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok", "llm_provider": _default_llm_client.provider}


@app.get("/datasets")
def list_datasets():
    safe = []
    for ds in DATASETS.values():
        entry = {"id": ds["id"], "name": ds["name"]}
        src = ds.get("source", {})
        if src.get("type") == "postgres":
            entry["host"] = src.get("host")
            entry["database"] = src.get("database")
            entry["table"] = src.get("table") or src.get("query")
        safe.append(entry)
    return {"datasets": safe}


@app.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    safe_name = Path(file.filename).name  # strip any path components
    suffix = Path(safe_name).suffix.lower()
    if suffix not in (".csv", ".xlsx", ".xls", ".json", ".parquet"):
        raise HTTPException(400, f"Unsupported file type: {suffix}")
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex[:10]}{suffix}"
    dest.write_bytes(await file.read())
    dataset_id = uuid.uuid4().hex[:10]
    source = {"type": "file", "path": str(dest)}
    DATASETS[dataset_id] = {"id": dataset_id, "name": safe_name, "source": source}
    return {"dataset_id": dataset_id, "name": safe_name, "source": source}


@app.post("/connect-database")
def connect_database(req: ConnectDatabaseRequest):
    if req.table and req.query:
        raise HTTPException(400, "Provide only one of 'table' or 'query', not both.")
    if not req.table and not req.query:
        raise HTTPException(400, "Provide either 'table' or 'query'.")
    if req.query:
        try:
            _assert_readonly_sql(req.query)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    if req.db_type == "snowflake":
        if not req.account:
            raise HTTPException(400, "'account' is required for Snowflake connections.")
        source_obj = (
            SnowflakeDataSource(
                account=req.account,
                user=req.user,
                password=req.password,
                database=req.database,
                db_schema=req.db_schema,
                warehouse=req.warehouse,
                role=req.role,
                table=req.table or "_placeholder_",  # tested before table is chosen
                query=req.query,
            )
            if req.table or req.query
            else None
        )
        source_descriptor: dict[str, Any] = {
            "type": "snowflake",
            "account": req.account,
            "database": req.database,
            "db_schema": req.db_schema,
            "warehouse": req.warehouse,
            "role": req.role,
            "user": req.user,
            "password": req.password,
            "table": req.table,
            "query": req.query,
        }
    else:
        if not req.host:
            raise HTTPException(400, "'host' is required for Postgres connections.")
        source_obj = (
            PostgresDataSource(
                host=req.host,
                port=req.port,
                database=req.database,
                user=req.user,
                password=req.password,
                table=req.table or "_placeholder_",
                query=req.query,
                db_schema=req.db_schema,
            )
            if req.table or req.query
            else None
        )
        source_descriptor = {
            "type": "postgres",
            "host": req.host,
            "port": req.port,
            "database": req.database,
            "db_schema": req.db_schema,
            "user": req.user,
            "password": req.password,
            "table": req.table,
            "query": req.query,
        }

    # Test connectivity using a minimal source (SELECT 1)
    try:
        _test_source = (
            SnowflakeDataSource(
                account=req.account,
                user=req.user,
                password=req.password,
                database=req.database,
                db_schema=req.db_schema,
                warehouse=req.warehouse,
                role=req.role,
                table="_test_",
            )
            if req.db_type == "snowflake"
            else PostgresDataSource(
                host=req.host,
                port=req.port,
                database=req.database,
                user=req.user,
                password=req.password,
                table="_test_",
                db_schema=req.db_schema,
            )
        )
        _test_source.test_connection()
    except Exception as e:
        raise HTTPException(400, f"Could not connect: {e}") from e

    dataset_id = uuid.uuid4().hex[:10]
    DATASETS[dataset_id] = {
        "id": dataset_id,
        "name": req.name,
        "source": source_descriptor,
    }
    return {"dataset_id": dataset_id, "name": req.name, "status": "connected"}


@app.get("/connections/{dataset_id}/tables")
def list_connection_tables(dataset_id: str):
    """Return all tables visible in the connected database schema."""
    ds = DATASETS.get(dataset_id)
    if not ds:
        raise HTTPException(404, "Dataset not found")
    from app.tools.datasource import build_data_source

    src = ds["source"]
    # Need a valid table/query to build the source; use a dummy for list_tables
    probe = {**src, "table": src.get("table") or "_probe_", "query": None}
    try:
        source = build_data_source(probe)
        tables = source.list_tables()
    except Exception as e:
        raise HTTPException(400, f"Could not list tables: {e}") from e
    return {"tables": tables}


@app.patch("/connections/{dataset_id}/table")
def set_connection_table(dataset_id: str, body: dict = None):
    """Update the active table (or query) for an existing connection."""
    ds = DATASETS.get(dataset_id)
    if not ds:
        raise HTTPException(404, "Dataset not found")
    body = body or {}
    table = body.get("table")
    query = body.get("query")
    if not table and not query:
        raise HTTPException(400, "Provide 'table' or 'query'.")
    if query:
        try:
            _assert_readonly_sql(query)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
    updated = {**ds, "source": {**ds["source"], "table": table, "query": query}}
    DATASETS[dataset_id] = updated
    return {"dataset_id": dataset_id, "table": table, "query": query}


@app.post("/datasets/{dataset_id}/refresh")
def refresh_dataset(dataset_id: str):
    ds = DATASETS.get(dataset_id)
    if not ds:
        raise HTTPException(404, "Dataset not found")
    from app.nodes.discovery import invalidate_cache

    invalidate_cache(ds["source"])
    return {"status": "cache invalidated", "dataset_id": dataset_id}


@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    ds = DATASETS.get(req.dataset_id)
    if not ds:
        raise HTTPException(404, f"Dataset '{req.dataset_id}' not found")

    analysis_id = uuid.uuid4().hex[:10]
    t0 = time.time()

    llm = LLMClient(
        provider=req.llm_provider,
        api_key=req.llm_api_key or req.anthropic_api_key,
        model=req.llm_model or req.anthropic_model,
    )

    # Resolve extra_sources: look up each dataset_id and attach its source descriptor
    resolved_extras = []
    for ex in req.extra_sources:
        ex_ds = DATASETS.get(ex["dataset_id"])
        if not ex_ds:
            raise HTTPException(404, f"Extra dataset '{ex['dataset_id']}' not found")
        ex_source = {**ex_ds["source"]}
        if ex.get("table"):
            ex_source["table"] = ex["table"]
            ex_source["query"] = None
        resolved_extras.append({"table_name": ex["table_name"], "source": ex_source})

    initial_state = {
        "question": req.question,
        "dataset_source": {
            **ds["source"],
            **(({"table": req.table, "query": None}) if req.table else {}),
        },
        "dataset_name": req.dataset_name or ds["name"],
        "extra_sources": resolved_extras,
        "llm_client": llm,
        "trace": [],
        "retries": 0,
    }

    try:
        final_state = await agent_graph.ainvoke(initial_state)
    except Exception as e:
        raise HTTPException(400, f"Analysis failed: {e}") from e

    elapsed = round(time.time() - t0, 2)
    record = {
        "id": analysis_id,
        "question": req.question,
        "dataset_id": req.dataset_id,
        "dataset_name": req.dataset_name or ds["name"],
        "elapsed_seconds": elapsed,
        "llm_provider": llm.provider,
        "sql_query": final_state.get("sql_query"),
        "insights": final_state.get("insights"),
        "charts": [
            {**c, "url": f"/files/charts/{Path(c['path']).name}"}
            for c in final_state.get("charts", [])
        ],
        "cleaning_report": final_state.get("cleaning_report"),
        "report_path": final_state.get("report_path"),
        "report_url": (
            f"/analysis/{analysis_id}/report"
            if final_state.get("report_path")
            else None
        ),
        "trace": final_state.get("trace"),
    }
    ANALYSES[analysis_id] = record
    return record


@app.post("/chat")
async def chat(req: AnalyzeRequest):
    return await analyze(req)


@app.get("/history")
def history():
    return {
        "analyses": [
            {
                "id": a["id"],
                "question": a["question"],
                "dataset_id": a["dataset_id"],
                "dataset_name": a["dataset_name"],
                "elapsed_seconds": a["elapsed_seconds"],
            }
            for a in ANALYSES.values()
        ]
    }


@app.get("/analysis/{analysis_id}")
def get_analysis(analysis_id: str):
    record = ANALYSES.get(analysis_id)
    if not record:
        raise HTTPException(404, "Analysis not found")
    return record


@app.get("/analysis/{analysis_id}/report")
def get_report(analysis_id: str):
    record = ANALYSES.get(analysis_id)
    if not record or not record.get("report_path"):
        raise HTTPException(404, "Report not found")
    return FileResponse(record["report_path"], media_type="text/markdown")


@app.delete("/analysis/{analysis_id}")
def delete_analysis(analysis_id: str):
    if analysis_id not in ANALYSES:
        raise HTTPException(404, "Analysis not found")
    del ANALYSES[analysis_id]
    return {"deleted": analysis_id}
