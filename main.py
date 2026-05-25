import asyncio
from contextlib import asynccontextmanager
import yaml

from fastapi import FastAPI, HTTPException
from wordbreak import custom_wordbreak
from cat_backend import category
from schemas import BatchRequest, PredictResponse, SingleRequest


with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

MODEL_PATH = config["path"]["models_path"]
WORD_LIST_PATH = config["path"]["word_list_path"]
WORD_BREAK_ENGINE = config["word_break_engine"]
HOST = config["api"]["host"]
PORT = config["api"]["port"]


text_preprocessor: custom_wordbreak = None
cat_model: category = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global text_preprocessor, cat_model
    text_preprocessor = custom_wordbreak(WORD_LIST_PATH, WORD_BREAK_ENGINE)
    text_preprocessor.build_engine()
    cat_model = category(MODEL_PATH)
    cat_model.load_model()
    yield


app = FastAPI(title="Category API", lifespan=lifespan)


@app.post("/predict/single", response_model=PredictResponse)
async def predict_single(req: SingleRequest, Only_Main_Category: bool = True):
    def run():
        processed_text = text_preprocessor.word_break(req.text)
        return cat_model.single_predict(processed_text, Only_Main_Category)

    result = await asyncio.to_thread(run)
    return PredictResponse(result=result)


@app.post("/predict/batch", response_model=PredictResponse)
async def predict_batch(req: BatchRequest, Only_Main_Category: bool = True):
    if not req.texts:
        raise HTTPException(status_code=422, detail="texts must not be empty")

    def run():
        processed_texts = [text_preprocessor.word_break(text) for text in req.texts]
        return cat_model.list_predict(processed_texts, Only_Main_Category)

    result = await asyncio.to_thread(run)
    return PredictResponse(result=result)


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT)
