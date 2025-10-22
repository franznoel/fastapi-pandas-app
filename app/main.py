from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator
from typing import Optional, List, Dict, Any
import pandas as pd
from io import BytesIO
import os

app = FastAPI(title="FastAPI + pandas demo", version="1.0.0")

# ---- In-memory "dataset" store (one active DataFrame) ----
DF: Optional[pd.DataFrame] = None

# ---- Helpers ----
def ensure_df() -> pd.DataFrame:
    if DF is None:
        raise HTTPException(status_code=409, detail="No dataset loaded yet. Upload a CSV at /upload.")
    return DF

# ---- Models ----
class FilterRequest(BaseModel):
    # Example: {"where": "sepal_length > 5 and species == 'setosa'", "columns": ["sepal_length","species"], "limit": 10}
    where: Optional[str] = None
    columns: Optional[List[str]] = None
    limit: int = 100

    @field_validator("limit")
    @classmethod
    def valid_limit(cls, v: int):
        if v <= 0 or v > 10_000:
            raise ValueError("limit must be between 1 and 10,000")
        return v

class ReplaceMissingRequest(BaseModel):
    # Example: {"strategy":"value","value":0} or {"strategy":"mean","columns":["colA","colB"]}
    strategy: str
    value: Optional[Any] = None
    columns: Optional[List[str]] = None

# ---- Startup: optionally load sample.csv if present ----
@app.on_event("startup")
def startup():
    global DF
    sample_path = os.path.join(os.path.dirname(__file__), "sample.csv")
    if os.path.exists(sample_path):
        try:
            DF = pd.read_csv(sample_path)
        except Exception:
            DF = None

# ---- Routes ----
@app.get("/", tags=["meta"])
def root():
    return {"ok": True, "message": "FastAPI + pandas is running.", "endpoints": ["/upload","/info","/preview","/stats","/filter","/columns","/missing/replace"]}

@app.post("/upload", tags=["data"])
async def upload_csv(file: UploadFile = File(...), encoding: str = "utf-8"):
    """
    Upload a CSV and set it as the active dataset.
    """
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")
    content = await file.read()
    try:
        df = pd.read_csv(BytesIO(content), encoding=encoding)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read CSV: {e}")

    global DF
    DF = df
    return {"ok": True, "rows": int(df.shape[0]), "cols": int(df.shape[1]), "columns": list(df.columns)}

@app.get("/info", tags=["data"])
def info():
    """
    Basic dataset info (shape, dtypes, memory).
    """
    df = ensure_df()
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
    # memory_usage(index=True).sum() gives bytes; convert to MB
    mem_mb = float(df.memory_usage(index=True, deep=True).sum()) / (1024**2)
    return {"rows": int(df.shape[0]), "cols": int(df.shape[1]), "dtypes": dtypes, "memory_mb": round(mem_mb, 3)}

@app.get("/columns", tags=["data"])
def columns():
    df = ensure_df()
    return {"columns": list(df.columns)}

@app.get("/preview", tags=["data"])
def preview(limit: int = Query(10, ge=1, le=500)):
    """
    Return the first N rows.
    """
    df = ensure_df()
    return JSONResponse(df.head(limit).to_dict(orient="records"))

@app.get("/stats", tags=["analysis"])
def stats(columns: Optional[List[str]] = Query(None, description="Subset of numeric columns")):
    """
    Return describe() for numeric columns (optionally subset).
    """
    df = ensure_df()
    sub = df if not columns else df[columns]
    try:
        desc = sub.describe(include="all").convert_dtypes().to_dict()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Statistics failed: {e}")
    return {"describe": desc}

@app.post("/filter", tags=["analysis"])
def filter_rows(req: FilterRequest):
    """
    Pandas query-style filtering.
    Example where syntax uses pandas.DataFrame.query rules.
    """
    df = ensure_df()

    # Select columns if requested (but validate)
    if req.columns:
        missing = [c for c in req.columns if c not in df.columns]
        if missing:
            raise HTTPException(status_code=400, detail=f"Unknown columns: {missing}")
        work = df[req.columns]
    else:
        work = df

    # Apply a .query() filter if provided
    if req.where:
        try:
            work = work.query(req.where, engine="python")  # safer than numexpr for mixed dtypes
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid filter expression: {e}")

    return JSONResponse(work.head(req.limit).to_dict(orient="records"))

@app.post("/missing/replace", tags=["transform"])
def replace_missing(req: ReplaceMissingRequest):
    """
    Replace missing values by strategy:
      - "value": use provided 'value'
      - "mean" | "median" | "mode": for numeric columns (or subset)
    """
    global DF
    df = ensure_df().copy()

    cols = req.columns or list(df.columns)

    if req.strategy == "value":
        if req.value is None:
            raise HTTPException(status_code=400, detail="strategy 'value' requires 'value'.")
        df[cols] = df[cols].fillna(req.value)
    elif req.strategy in ("mean", "median"):
        for c in cols:
            if pd.api.types.is_numeric_dtype(df[c]):
                val = getattr(df[c], req.strategy)()
                df[c] = df[c].fillna(val)
    elif req.strategy == "mode":
        for c in cols:
            mode_series = df[c].mode(dropna=True)
            if not mode_series.empty:
                df[c] = df[c].fillna(mode_series.iloc[0])
    else:
        raise HTTPException(status_code=400, detail="Unknown strategy. Use 'value', 'mean', 'median', or 'mode'.")

    DF = df
    return {"ok": True}
