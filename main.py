import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

app = FastAPI(title="Multimodal QA API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Request(BaseModel):
    image_base64: str
    question: str


@app.get("/")
def root():
    return {"status": "running"}


@app.post("/answer-image")
def answer(req: Request):

    image_url = f"data:image/png;base64,{req.image_base64}"

    response = client.responses.create(
        model="gpt-5.5",
        input=[{
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": req.question
                },
                {
                    "type": "input_image",
                    "image_url": image_url
                }
            ]
        }]
    )

    answer = response.output_text.strip()

    return {"answer": answer}
