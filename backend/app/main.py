from fastapi import FastAPI

app = FastAPI(title="TomatoVision API", version="0.1.0")

@app.get("/")
def trang_chu():
    return {"message": "TomatoVision API"}

@app.get("/api/v1/health")
def kiem_tra():
    return {"status": "ok"}