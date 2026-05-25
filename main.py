import asyncio
import uuid
from contextlib import asynccontextmanager
import yaml

from fastapi import FastAPI, HTTPException
from wordbreak import custom_wordbreak
from cat_backend import category
from schemas import BatchRequest, JobResponse, JobStatus, ResultResponse, SingleRequest


with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

MODEL_PATH = config["path"]["models_path"]
WORD_LIST_PATH = config["path"]["word_list_path"]
WORD_BREAK_ENGINE = config["word_break_engine"]
HOST = config["api"]["host"]
PORT = config["api"]["port"]


text_preprocessor: custom_wordbreak = None
cat_model: category = None
job_queue: asyncio.Queue = None
job_results: dict[str, dict] = {}



async def worker():
    while True:
        job_id, job_type, payload, Only_Main_Category = await job_queue.get()
        job_results[job_id]["status"] = JobStatus.processing
        try:
            if job_type == "single":
                processed_text = text_preprocessor.word_break(payload)
                result = cat_model.single_predict(processed_text, Only_Main_Category)
                job_results[job_id]["result"] = str(result)
            else:
                processed_texts = [text_preprocessor.word_break(text) for text in payload]
                result = cat_model.list_predict(processed_texts, Only_Main_Category)
                job_results[job_id]["result"] = str(result)
            job_results[job_id]["status"] = JobStatus.done
        except Exception as exc:
            job_results[job_id]["status"] = JobStatus.error
            job_results[job_id]["error"] = str(exc)
        finally:
            job_queue.task_done()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global text_preprocessor, cat_model, job_queue
    text_preprocessor = custom_wordbreak(WORD_LIST_PATH, WORD_BREAK_ENGINE)
    text_preprocessor.build_engine()
    cat_model = category(MODEL_PATH)
    cat_model.load_model()
    job_queue = asyncio.Queue()
    asyncio.create_task(worker())
    yield


app = FastAPI(title="Category API", lifespan=lifespan)


def _enqueue(job_type: str, payload, Only_Main_Category: bool) -> str:
    job_id = str(uuid.uuid4())
    job_results[job_id] = {"status": JobStatus.pending, "result": None, "error": None}
    job_queue.put_nowait((job_id, job_type, payload, Only_Main_Category))
    return job_id


@app.post("/predict/single", response_model=JobResponse, status_code=202)
async def predict_single(req: SingleRequest, Only_Main_Category: bool = True):
    job_id = _enqueue("single", req.text, Only_Main_Category)
    return JobResponse(job_id=job_id, status=JobStatus.pending)


@app.post("/predict/batch", response_model=JobResponse, status_code=202)
async def predict_batch(req: BatchRequest, Only_Main_Category: bool = True):
    if not req.texts:
        raise HTTPException(status_code=422, detail="texts must not be empty")
    job_id = _enqueue("batch", req.texts, Only_Main_Category)
    return JobResponse(job_id=job_id, status=JobStatus.pending)


@app.get("/jobs/{job_id}", response_model=ResultResponse)
async def get_job(job_id: str):
    if job_id not in job_results:
        raise HTTPException(status_code=404, detail="job not found")
    data = job_results[job_id]
    return ResultResponse(
        job_id=job_id,
        status=data["status"],
        result=data["result"],
        error=data["error"],
    )


@app.get("/health")
async def health():
    return {"status": "ok", "queue_size": job_queue.qsize()}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT)