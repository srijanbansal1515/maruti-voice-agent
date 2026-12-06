from fastapi import FastAPI

app = FastAPI(title="Maruti Suzuki Voice Agent")


@app.get("/health")
def health():
    """Simple check that the server is up."""
    return {"status": "ok"}
